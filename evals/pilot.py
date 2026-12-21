"""Generate the frozen Swahili pilot and assign anonymous response IDs."""

import argparse
import hashlib
import json
import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from devaccess.agents.model import LiteLLMClient

logger = logging.getLogger(__name__)
DEFAULT_CONFIG = Path("evals/swahili_pilot.json")


def _write_results(
    path: Path,
    results: dict[str, Any],
) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_run(
    config_path: Path,
    output: Path,
    max_output_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = config_path.read_text(encoding="utf-8")
    config = json.loads(raw)
    settings = {
        "config_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "max_output_tokens": max_output_tokens,
        "reasoning_effort": {
            model: "none" if model.startswith(("openai/", "deepseek/")) else None
            for model in config["models"]
        },
    }
    if output.exists():
        results = json.loads(output.read_text(encoding="utf-8"))
        if results["settings"] != settings:
            raise ValueError("Pilot settings changed. Choose a new output file.")
        return config, results
    return config, {
        "settings": settings,
        "started_at": datetime.now(UTC).isoformat(),
        "answers": [],
    }


def _answer(
    client: LiteLLMClient,
    system_prompt: str,
    question: dict[str, Any],
    max_output_tokens: int,
) -> dict[str, Any]:
    reply = client.complete(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question["user_prompt"]},
        ],
        tools=None,
        max_output_tokens=max_output_tokens,
    )
    answer = reply.message.get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Empty pilot answer")
    if reply.finish_reason == "length":
        raise ValueError("Pilot answer reached the output limit")
    return {
        "question_id": question["id"],
        "model": client.model,
        "answer_sw": answer.strip(),
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "estimated_cost_usd": round(reply.cost_usd, 9),
        "finish_reason": reply.finish_reason,
    }


def _generate_remaining(
    config: dict[str, Any],
    results: dict[str, Any],
    output: Path,
    saved: set[tuple[str, str]],
) -> None:
    lock = threading.Lock()

    def run_model(model: str) -> None:
        remaining = [
            question for question in config["questions"] if (model, question["id"]) not in saved
        ]
        if not remaining:
            return
        client = LiteLLMClient(model=model)
        client.reasoning_effort = results["settings"]["reasoning_effort"][model]
        for index, question in enumerate(remaining, start=1):
            try:
                record = _answer(
                    client,
                    config["system_prompt"],
                    question,
                    results["settings"]["max_output_tokens"],
                )
            except Exception as error:
                logger.error(
                    "%s stopped on %s (%s, HTTP %s)",
                    model,
                    question["id"],
                    type(error).__name__,
                    getattr(error, "status_code", None),
                )
                return
            with lock:
                results["answers"].append(record)
                _write_results(output, results)
            if index % 5 == 0 or index == len(remaining):
                logger.info("%s saved %d/%d remaining answers", model, index, len(remaining))

    with ThreadPoolExecutor(max_workers=len(config["models"])) as executor:
        list(executor.map(run_model, config["models"]))


def _assign_response_ids(
    config: dict[str, Any],
    answers: list[dict[str, Any]],
) -> None:
    if all("response_id" in answer for answer in answers):
        return
    by_pair = {(answer["model"], answer["question_id"]): answer for answer in answers}
    shuffle = random.SystemRandom()
    slot = 1
    for question in config["questions"]:
        group = [by_pair[model, question["id"]] for model in config["models"]]
        shuffle.shuffle(group)
        for answer in group:
            answer["response_id"] = f"P{slot:03d}"
            slot += 1
    answers.sort(key=lambda answer: answer["response_id"])


def _run(
    config_path: Path,
    output: Path,
    max_output_tokens: int,
) -> None:
    config, results = _read_run(config_path, output, max_output_tokens)
    models = config["models"]
    questions = config["questions"]
    expected = {(model, question["id"]) for model in models for question in questions}
    if not expected or len(expected) != len(models) * len(questions):
        raise ValueError("Pilot models and question IDs must be nonempty and unique.")
    answers = results["answers"]
    saved = {(answer["model"], answer["question_id"]) for answer in answers}
    if len(saved) != len(answers) or not saved <= expected:
        raise ValueError("Existing pilot answers contain duplicate or unexpected entries.")
    _generate_remaining(config, results, output, saved)
    if len(answers) != len(expected):
        raise SystemExit(
            f"Saved {len(answers)} of {len(expected)} answers. Resume with the same command."
        )
    _assign_response_ids(config, answers)
    _write_results(output, results)
    logger.info("Saved %d complete answers and their response IDs in %s", len(answers), output)


def main() -> None:
    """Run the pilot and save each successful answer for resuming."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive")

    lock_path = args.out.with_name(f".{args.out.name}.lock")
    with lock_path.open("x", encoding="utf-8"):
        pass
    try:
        _run(args.config, args.out, args.max_output_tokens)
    finally:
        lock_path.unlink()


if __name__ == "__main__":
    main()
