# DevAccess

Applied Generative AI for AI Developers (DSAN 6725), Fall 2026, Georgetown University.
Team 3: Munashe Mhlanga, Yanmin Gui, Jing Tan, Bo Zhu.

DevAccess answers Swahili questions about development in Tanzania and Kenya. It draws on
UN SDG indicators, World Bank climate data, World Bank project reports and, optionally,
IATI project results. A LangGraph Supervisor resolves follow-up questions, sends each
request to a Data Agent, an Evidence Agent or both, checks the draft claims against the
retrieved evidence and returns a cited Swahili answer. The paper title is
*Uliza: Cited Swahili Answers from English Development Data*.

## Results

Four methods ran on 50 held-out questions against frozen sources (December 7, 2026
rerun, all with Gemini 3.5 Flash-Lite). A question passes when the Swahili answer meets
every applicable evidence check. Intervals are 95% Wilson.

| Method | Passed | Rate (95% CI) | p50 latency | Model calls | Cost per question |
|---|---|---|---|---|---|
| Direct answer | 2/50 | 4.0% (1.1-13.5) | 5.3 s | 1.0 | $0.0004 |
| Translation RAG | 36/50 | 72.0% (58.3-82.5) | 59.0 s | 2.0 | $0.0022 |
| Multilingual RAG | 36/50 | 72.0% | 5.3 s | 2.0 | $0.0022 |
| Supervisor | 43/50 | 86.0% (73.8-93.0) | 41.0 s | 7.8 | $0.0113 |

Against Translation RAG, 11 questions passed only with the Supervisor and 4 only with the
baseline (exact McNemar test, p = 0.12), so one run does not establish a reliable gain.
Limits: the final run reused questions whose first results informed the fix, the scorer
checks structured fields rather than full answer correctness, and conversations were
scored before the fix (8 of 15 passed). The paper has the full discussion. Result files
are in [evals/results/](evals/results/).

## Setup

Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --all-extras
cp -n .env.example .env
```

Edit `.env` and set one model provider key and `DEVACCESS_MODEL`, for example
`GEMINI_API_KEY` with `DEVACCESS_MODEL=gemini/gemini-3.5-flash-lite`. `.env` is ignored by
git. `IATI_API_KEY` is optional. The first document search downloads the BGE-M3
embedding model (5 to 10 GB of disk; 16 GB of RAM recommended).

Check the install:

```bash
uv run pytest
uv run ruff check .
```

The tests run offline with scripted model replies, so they need no keys.

## Usage

Ask one question from the command line, or start a conversation:

```bash
uv run python -m devaccess.main --help
uv run python -m devaccess.main --chat
```

Start the web page, which shows the four source logos, lets you pick Translation RAG or
the Supervisor, and shows how each answer was produced:

```bash
uv run --extra ui --group retrieval python app.py
```

Open the address it prints (usually `http://127.0.0.1:7860`). Settings, all optional:

| Variable | Effect |
|---|---|
| `DEVACCESS_MODEL` | Answer model |
| `DEVACCESS_UI_PASSWORD` | Access code. Set it before anyone else can reach the page |
| `DEVACCESS_UI_MAX_TURNS` | Questions one process answers before refusing (default 200) |
| `ELEVENLABS_API_KEY` | Turns on voice input. Without it the page accepts typing only |
| `DEVACCESS_UI_MAX_RECORDINGS` | Recordings one process transcribes before refusing (default 200) |

Voice input sends the recording to ElevenLabs Scribe v3 with the language fixed to
Swahili. The transcript fills the question box so you can correct it before asking.
Recordings leave your machine, so do not speak personal details. See
[docs/decisions/0006-voice-input.md](docs/decisions/0006-voice-input.md).

## Reproduce the evaluation

```bash
uv run python -m evals.compare --split validation --model gemini/gemini-3.5-flash-lite
uv run python -m evals.harness --agent supervisor --split validation
uv run python -m benchmarks.run --concurrency 4 --model gemini/gemini-3.5-flash-lite
```

The first command runs all four methods on the same questions. The held-out split is
`--split test`; run it only on a frozen configuration and frozen sources.

[evals/README.md](evals/README.md) explains the held-out split, the frozen sources, the
judge and the scorers. [evals/dataset/README.md](evals/dataset/README.md) logs every
change to the eval set. [benchmarks/README.md](benchmarks/README.md) covers latency,
throughput and cost per task. Live runs call hosted models and cost money.

## Repository layout

```text
.
├── app.py                  # Gradio web page with voice input
├── src/devaccess/
│   ├── agents/             # Supervisor, Query, Data, Evidence and Verification agents
│   ├── tools/              # SDG, climate, report and IATI tools
│   ├── speech.py           # ElevenLabs transcription
│   └── main.py             # command-line entry point
├── evals/                  # eval set, harness, baselines, judge, results
├── benchmarks/             # latency, throughput, cost per task
├── docs/
│   ├── architecture.md     # system design
│   ├── supervisor.md       # operating guide and current limits
│   └── decisions/          # one record per significant choice
├── deliverables/           # paper, poster, slides, demo
├── tests/
├── DELIVERABLES.md         # the course deliverables
└── EVALUATION.md           # the course evaluation bar
```

## Deliverables

| Deliverable | Location |
|---|---|
| Paper (Quarto source and PDF) | [deliverables/paper/](deliverables/paper/) |
| Slides | [deliverables/slides/](deliverables/slides/) |
| Poster | [deliverables/poster/](deliverables/poster/) |
| Demo video | [Google Drive folder](https://drive.google.com/drive/folders/1_n_oRSlRrCQxQ0F9z9DpE-9yecmHJNRK?usp=drive_link), also linked from [deliverables/demo/](deliverables/demo/) |

## Limits

- Regional climate data covers Dodoma only, and only the prompts stop a regional question
  from getting a national figure.
- The verifier uses the same model that drafts, so it is not an independent check. We
  make no groundedness claim.
- Translation RAG, the web page default, does not verify claims or keep memory.
- Conversation memory is the last three question and answer pairs, held in the process.
- IATI results and voice transcription accuracy were not evaluated.
- Questions and recent history go to the hosted model provider, and search terms go to
  the source APIs. Do not enter personal data.

## Team workflow

Branch per piece of work, pull request into `main`. See [AGENTS.md](AGENTS.md) for the
conventions that AI coding assistants follow in this repository.

## Honor code

We used AI coding assistants on this project. The team owns what it shipped and can
explain it. See the generative AI policy in the course syllabus.
