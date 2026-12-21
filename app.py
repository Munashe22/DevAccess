"""Web page for DevAccess: a Swahili chat that shows how each answer was produced.

Run it:
    uv run --extra ui --group retrieval python app.py

Two methods can answer. Translation RAG translates the question, retrieves once and
answers with one more model call; it had the highest pass rate of the four methods on
the frozen held-out set and treats every question on its own. The Supervisor checks
claims and keeps conversation context, so follow-up questions need it.

A spoken question is transcribed by ElevenLabs Scribe into the question box, where the
user checks it before asking. Without an ElevenLabs key the page offers typing only.

Settings come from the environment or .env:
    DEVACCESS_MODEL        answer model (default: the model used in the held-out run)
    DEVACCESS_UI_PASSWORD  access code; set it before the page is reachable by others
    DEVACCESS_UI_MAX_TURNS questions this process will answer before refusing
    ELEVENLABS_API_KEY     turns on voice input
    DEVACCESS_UI_MAX_RECORDINGS recordings this process will transcribe before refusing
"""

import base64
import importlib.util
import logging
import os
import secrets
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import gradio as gr
from dotenv import find_dotenv, load_dotenv

from devaccess.agents.contracts import ConversationState
from devaccess.agents.model import LiteLLMClient
from devaccess.agents.supervisor import run_supervisor
from devaccess.speech import API_KEY_ENV, TranscriptionError, transcribe_swahili
from evals.baseline import RetrievalPlan, run_comparison_baseline

logging.basicConfig(
    level=logging.INFO,  # Set the log level to INFO
    # Define log message format
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)

UI_MODEL: str = "gemini/gemini-3.5-flash-lite"
RAG: str = "Translation RAG"
SUPERVISOR: str = "Supervisor (follow-ups and claim checks)"
MAX_BUDGET_USD: float = 0.05
MAX_QUESTION_CHARS: int = 500
DEFAULT_MAX_TURNS: int = 200
DEFAULT_MAX_RECORDINGS: int = 200
EXAMPLES: list[str] = [
    "Je, upatikanaji wa umeme ni mkubwa zaidi Kenya au Tanzania?",
    "Ni asilimia ngapi ya watoto wa Tanzania walipata dozi tatu za chanjo ya DTP?",
    "Joto huwa kali kiasi gani Dodoma katika mwaka mzima?",
    'Mradi wa "Backbone Transmission Investment Project" nchini Tanzania ulijifunza nini?',
]

LOGO_DIR: Path = Path(__file__).parent / "assets" / "logos"
# File name to (label, height in pixels). Heights differ so the lettering reads evenly.
SOURCE_LOGOS: dict[str, tuple[str, int]] = {
    "un-sdg": ("UN Sustainable Development Goals", 40),
    "wb": ("World Bank Group", 27),
    "wb-climate-change-portal": ("World Bank Climate Change Knowledge Portal", 60),
    "iati": ("International Aid Transparency Initiative", 40),
}

_used: dict[str, int] = {"turns": 0, "recordings": 0}
_used_lock = threading.Lock()


def _logo_strip() -> str:
    """Build the data source logos, inlined so the page needs no file route."""
    images = []
    for name, (label, height) in SOURCE_LOGOS.items():
        data = base64.b64encode((LOGO_DIR / f"{name}.png").read_bytes()).decode()
        images.append(
            f'<img src="data:image/png;base64,{data}" alt="{label}" title="{label}" '
            f'style="height:{height}px;width:auto;margin:0">'
        )
    # A white card keeps the dark lettering readable in dark mode.
    card = "display:flex;flex-wrap:wrap;gap:12px;align-items:center;"
    card += "justify-content:flex-end;background:#fff;"
    return (
        '<div style="display:flex;flex-direction:column;align-items:flex-end;gap:4px">'
        "<small>Vyanzo vya data (data sources)</small>"
        f'<div style="{card}padding:8px 10px;border-radius:8px">{"".join(images)}</div></div>'
    )


def _take(
    kind: str,
    limit_env: str,
    default_limit: int,
) -> bool:
    """Count one use of a paid service against its process-wide cap."""
    limit = int(os.getenv(limit_env, default_limit))
    with _used_lock:
        if _used[kind] >= limit:
            return False
        _used[kind] += 1
        return True


def _take_turn() -> bool:
    """Count one question against the process-wide cap."""
    return _take("turns", "DEVACCESS_UI_MAX_TURNS", DEFAULT_MAX_TURNS)


def _question_from_inputs(
    text: str,
) -> str:
    """Turn the question box into the question text.

    Spoken questions reach this point as text too: the recording is transcribed into
    the box, the user corrects it there, and it is submitted like typed text.
    """
    return (text or "").strip()[:MAX_QUESTION_CHARS]


def _transcribe(
    audio_path: str | None,
    current_text: str,
) -> str:
    """Put the transcript of a recording into the question box.

    On any failure the box keeps what it had and the page shows a warning.
    """
    if not audio_path:
        return current_text
    if not _take("recordings", "DEVACCESS_UI_MAX_RECORDINGS", DEFAULT_MAX_RECORDINGS):
        gr.Warning("This demo has reached its recording limit. Please type your question.")
        return current_text
    try:
        text = transcribe_swahili(Path(audio_path), os.getenv(API_KEY_ENV, ""))
    except TranscriptionError as exc:
        gr.Warning(f"Sikuweza kuandika sauti. {exc}")
        return current_text
    return text[:MAX_QUESTION_CHARS]


def _data_citations(
    values: list[dict[str, Any]],
) -> list[str]:
    """One line per SDG value, and one per climate series rather than per month."""
    lines: dict[str, None] = {}
    for value in values:
        if value.get("source") == "cckp":
            place = value["country"] if value["region"] == "national" else value["region"]
            kind = "rainfall" if value["variable"] == "pr" else "temperature"
            lines[f"World Bank climate portal: {place} monthly {kind}, {value['period']}"] = None
            continue
        lines[
            f"UN SDG {value.get('series')}: {value.get('country')} {value.get('year')}, "
            f"{value.get('value')} {value.get('units', '')}".strip()
        ] = None
    return list(lines)


def _answer_with_citations(
    result: dict[str, Any],
) -> str:
    """Append the cited data and documents to a Translation RAG answer."""
    answer = result["answer_sw"]
    if not answer:
        return "Sikuweza kupata jibu. (No answer was produced. See 'How it answered'.)"
    cited = _data_citations(result["values"])
    docs = {s["doc_id"]: s for s in [*result["passages"], *result["sources"]]}
    cited += [
        f"{d['title']} ({d.get('date', '')}), World Bank document {doc_id}"
        for doc_id, d in docs.items()
    ]
    if not cited:
        return f"{answer}\n\n_Hakuna chanzo kilichotajwa. (No source was cited.)_"
    return answer + "\n\n**Vyanzo (sources)**\n" + "\n".join(f"- {line}" for line in cited)


def _rag_details(
    result: dict[str, Any],
) -> list[str]:
    """Show the translation, the planned lookups and the passages used."""
    plan = result.get("plan") or {}
    lines = [f"**English request:** {plan.get('request_en', 'not produced')}"]
    for kind in ("sdg", "climate", "documents"):
        for lookup in plan.get(kind, []):
            fields = ", ".join(f"{key}={value}" for key, value in lookup.items())
            lines.append(f"- Looked up {kind}: {fields}")
    for passage in result["passages"]:
        excerpt = " ".join(passage["text"].split())[:300]
        lines.append(f"> {excerpt}...  \n> _{passage['title']}, {passage.get('section', '')}_")
    lines.append("_Translation RAG does not check its claims against the evidence._")
    return lines


def _supervisor_details(
    result: dict[str, Any],
) -> list[str]:
    """Show the plan, each claim's verdict and the tools called."""
    plan = result.get("plan") or {}
    lines = [f"**English request:** {plan.get('request_en', 'not produced')}"]
    lines += [f"- Task ({task['kind']}): {task['request_en']}" for task in plan.get("tasks", [])]
    verdicts = result["verification"]["verdicts"]
    reasons = result["verification"]["reasons"]
    for claim in result["claims"]:
        key = claim["claim_id"]
        lines.append(
            f"- **{verdicts.get(key, 'not checked')}**: {claim['text_sw']} {reasons.get(key, '')}"
        )
    # The trace holds one entry per task, with that worker's tool calls inside it.
    tools = [call["name"] for task in result["tool_trace"] for call in task.get("tool_trace", [])]
    lines.append(f"**Tools called:** {', '.join(tools) or 'none'}")
    return lines


def _details(
    result: dict[str, Any],
    method: str,
) -> str:
    """Build the 'How it answered' panel."""
    lines = _rag_details(result) if method == RAG else _supervisor_details(result)
    tokens = result["prompt_tokens"] + result["completion_tokens"]
    lines += [
        f"**Method:** {method}  |  **Model:** {os.environ['DEVACCESS_MODEL']}",
        f"**Stopped because:** {result['stop_reason']}  |  **Errors:** {len(result['errors'])}",
        f"**Model calls:** {result['steps']}  |  **Tokens:** {tokens:,}  |  "
        f"**Estimated cost:** ${result['cost_usd']:.4f}  |  "
        f"**Time:** {result['latency_s']:.1f} s",
    ]
    return "\n\n".join(lines)


def _run(
    question: str,
    method: str,
    state: ConversationState | None,
) -> tuple[str, str, ConversationState | None]:
    """Answer one question and return the reply, the details and the new state."""
    if method == RAG:
        plan = RetrievalPlan()
        result = run_comparison_baseline(
            "translation-rag", question, LiteLLMClient(), MAX_BUDGET_USD, shared_plan=plan
        )
        result["plan"] = plan.report
        return _answer_with_citations(result), _details(result, method), None
    outcome = run_supervisor(
        question,
        state=state or ConversationState(uuid.uuid4().hex),
        max_budget_usd=MAX_BUDGET_USD,
    )
    result = outcome.to_dict()
    return outcome.answer_sw, _details(result, method), outcome.state


def _respond(
    text: str,
    history: list[dict[str, Any]],
    method: str,
    state: ConversationState | None,
) -> Iterator[tuple[str, list[dict[str, Any]], ConversationState | None, str]]:
    """Handle one submitted question, updating the page while it runs."""
    question = _question_from_inputs(text)
    if not question:
        yield "", history, state, ""
        return
    history = [*history, {"role": "user", "content": question}]
    if not _take_turn():
        full = "This demo has reached its question limit."
        yield "", [*history, {"role": "assistant", "content": full}], state, ""
        return
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run, question, method, state)
        while not future.done():
            wait = f"Inatafuta majibu... ({time.monotonic() - started:.0f} s)"
            yield "", [*history, {"role": "assistant", "content": wait}], state, ""
            time.sleep(1)
    try:
        reply, details, state = future.result()
    except Exception as exc:
        # The message may carry request details, so only its type reaches the page.
        logger.exception("question failed")
        reply, details = "Samahani, hitilafu imetokea. (Something went wrong.)", ""
        details = f"Error type: {type(exc).__name__}. See the server log."
    yield "", [*history, {"role": "assistant", "content": reply}], state, details


def _reset() -> tuple[list[dict[str, Any]], None, str]:
    return [], None, ""


def _voice_input(
    box: gr.Textbox,
) -> None:
    """Add the recorder that fills the question box, or say why there is none."""
    if not os.getenv(API_KEY_ENV):
        gr.Markdown(f"_Voice input is off: set `{API_KEY_ENV}` in .env to turn it on._")
        return
    audio = gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="Uliza kwa sauti (ask by voice)",
    )
    gr.Markdown(
        "_Sauti yako inatumwa kwa ElevenLabs ili iandikwe. Hakikisha maandishi kabla ya "
        "kuuliza. (Your recording is sent to ElevenLabs for transcription. Check the text "
        "before asking.)_"
    )
    audio.stop_recording(_transcribe, [audio, box], box)
    audio.upload(_transcribe, [audio, box], box)


def build_page() -> gr.Blocks:
    """Lay out the chat, the method choice, the examples and the details panel."""
    with gr.Blocks(title="DevAccess", analytics_enabled=False) as page:
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                gr.Markdown(
                    "# DevAccess\nUliza kwa Kiswahili kuhusu maendeleo nchini Tanzania na Kenya. "
                    "(Ask in Swahili about development in Tanzania and Kenya.)\n\n"
                    "Research prototype. Answers can be wrong: check the cited sources."
                )
            with gr.Column(scale=1, min_width=500):
                gr.HTML(_logo_strip())
        if importlib.util.find_spec("sentence_transformers") is None:
            gr.Markdown(
                "**Report passage ranking is not installed.** Restart with "
                "`--group retrieval` for questions about project reports."
            )
        method = gr.Radio([RAG, SUPERVISOR], value=RAG, label="Method")
        # Gradio 6 only has the messages format; Gradio 5 (Intel Macs) must be told to use it.
        old = {"type": "messages"} if gr.__version__.startswith("5.") else {}
        chat = gr.Chatbot(label="Mazungumzo (conversation)", height=420, **old)
        box = gr.Textbox(label="Swali lako (your question)", max_length=MAX_QUESTION_CHARS)
        _voice_input(box)
        with gr.Row():
            send = gr.Button("Uliza (ask)", variant="primary")
            clear = gr.Button("Anza upya (start over)")
        gr.Examples(EXAMPLES, inputs=box, label="Mifano (examples)")
        with gr.Accordion("How it answered", open=False):
            details = gr.Markdown()
        state = gr.State(None)
        inputs, outputs = [box, chat, method, state], [box, chat, state, details]
        send.click(_respond, inputs, outputs)
        box.submit(_respond, inputs, outputs)
        clear.click(_reset, None, [chat, state, details])
        method.change(_reset, None, [chat, state, details])
    return page


def main() -> None:
    """Load settings and serve the page."""
    load_dotenv(find_dotenv(usecwd=True))
    os.environ.setdefault("DEVACCESS_MODEL", UI_MODEL)
    password = os.getenv("DEVACCESS_UI_PASSWORD")
    auth = None
    if password:

        def auth(_user: str, given: str) -> bool:
            return secrets.compare_digest(given.encode(), password.encode())

    page = build_page()
    # One question at a time: the tool caches and the embedder are not thread safe.
    page.queue(default_concurrency_limit=1, max_size=8)
    page.launch(auth=auth)


if __name__ == "__main__":
    main()
