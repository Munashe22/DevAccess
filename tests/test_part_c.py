"""Offline coverage for the Part C entry points and source replay."""

import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchmarks import run as benchmark
from devaccess.agents.contracts import SupervisorResult
from devaccess.agents.data_agent import run_data_agent
from devaccess.agents.model import ModelReply
from devaccess.tools import data, documents, iati
from devaccess.tools.snapshot import SourceSnapshot, source_tool_enabled
from devaccess.turn_runtime import measure
from evals import baseline, compare, harness, judge
from tests.stubs import (
    DATA,
    FlowClient,
    RecordingEmbedder,
    ScriptedClient,
    data_worker,
    evidence_worker,
    tool_call_reply,
)
from tests.test_document_tools import DOC_TEXT, WDS_BODY


def _validation_singles() -> list[dict[str, Any]]:
    return [row for row in harness.load_dataset(split="validation") if row["type"] == "single"]


def test_comparison_matches_all_validation_singles_with_one_plan_per_rag_pair(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    question_en = "Tanzania food insecurity and project lessons"
    calls: Counter[str] = Counter()

    class Client(FlowClient):
        model = "gemini/fixture"

        def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
        ) -> ModelReply:
            name = tools[0]["function"]["name"] if tools else ""
            if name not in ("report_baseline", "plan_baseline_retrieval"):
                return super().complete(messages, tools)
            calls[name] += 1
            question = json.loads(messages[-1]["content"])
            assert set(question) <= {"question_sw", "evidence"}
            if name == "plan_baseline_retrieval":
                return tool_call_reply(
                    name,
                    {
                        "request_en": question_en,
                        "sdg": [{"query": "food insecurity", "country": "Tanzania"}],
                        "climate": [],
                        "documents": [{"country": "Tanzania", "query": "agriculture"}],
                    },
                )
            report = {"answer_sw": "Jibu la Kiswahili.", "data_missing": False, "sources": []}
            if "evidence" in question:
                evidence = question["evidence"]
                values = [r["evidence_id"] for r in evidence if r["kind"] == "data"]
                passages = [r["payload"]["passage_id"] for r in evidence if r["kind"] == "passage"]
                report.update(value_ids=values, passage_ids=passages)
            else:
                report.update(values=[], passage_ids=[])
            return tool_call_reply(name, report)

    embedder = RecordingEmbedder()
    monkeypatch.setattr(compare, "LiteLLMClient", lambda model: Client())
    monkeypatch.setattr(
        compare,
        "run_comparison_baseline",
        partial(baseline.run_comparison_baseline, get_embedder=lambda: embedder),
    )
    monkeypatch.setattr(
        harness,
        "run_supervisor",
        partial(harness.run_supervisor, data_runner=data_worker, evidence_runner=evidence_worker),
    )
    monkeypatch.setattr(
        data,
        "search_sdg_series",
        lambda query, limit: {"matches": [{"code": DATA["series"]}]},
    )
    monkeypatch.setattr(data, "get_sdg_data", lambda *args: DATA)
    monkeypatch.setattr(documents, "_fetch_json", lambda url, params: WDS_BODY)
    monkeypatch.setattr(documents, "_fetch_text", lambda url: DOC_TEXT)
    path = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", ["compare", "--out", str(path)])
    compare.main()

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["summary"]["complete"]
    rows = _validation_singles()
    assert len(rows) == saved["summary"]["n_per_method"] == 50
    assert calls == {"plan_baseline_retrieval": 50, "report_baseline": 150}
    assert embedder.queries == [question_en] * 50 + [row["question_sw"] for row in rows]
    for method, summary in saved["summary"]["methods"].items():
        assert {key: result["n"] for key, result in summary["by_evidence"].items()} == {
            "data": 19,
            "documents": 18,
            "data+documents": 13,
        }
        records = [record for record in saved["records"] if record["method"] == method]
        assert [record["id"] for record in records] == [row["id"] for row in rows]
        assert all("score" in record["output"] for record in records)
        if method.endswith("-rag"):
            assert all(record["output"]["steps"] == 2 for record in records)

    completed = {"direct", "translation-rag"}
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(
        json.dumps(
            saved
            | {
                "summary": saved["summary"]
                | {
                    "complete": False,
                    "methods": {
                        method: saved["summary"]["methods"][method] for method in completed
                    },
                },
                "records": [record for record in saved["records"] if record["method"] in completed],
            }
        ),
        encoding="utf-8",
    )
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["compare", "--out", str(path), "--resume", str(checkpoint)])
    compare.main()
    resumed = json.loads(path.read_text(encoding="utf-8"))
    assert resumed["summary"]["complete"]
    assert resumed["summary"]["resumed"]["methods"] == ["direct"]
    assert calls == {"plan_baseline_retrieval": 50, "report_baseline": 100}
    assert len(resumed["records"]) == 200


def test_snapshot_replays_in_langgraph_and_workers_without_live_or_cache_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for module in (data, documents, iati):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path / module.__name__.split(".")[-1])
    climate_url = data.CCKP_URL.format(variable="pr", code="KEN")

    def http_get(url: str, **kwargs: Any) -> httpx.Response:
        request = httpx.Request("GET", url)
        if url.endswith(".txt"):
            return httpx.Response(200, text=DOC_TEXT, request=request)
        if url == climate_url:
            body = {"data": {"KEN": {"1991-01": 45.0}}}
        else:
            body = {"second": 2, "first": 1}
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx, "get", http_get)
    path = tmp_path / "sources.json"
    capture = SourceSnapshot(path, replay=False)
    with capture.activate():
        assert data.get_climate_monthly("Kenya")["months"] == {"01": 45.0}
        documents._fetch_json(documents.WDS_URL, {"qterm": "rice"})
        documents._fetch_text("https://documents.worldbank.org/fixture.txt")
        iati._fetch_iati({"q": "rice"}, "fixture-subscription")
        assert source_tool_enabled("iati", True)
    captured = capture.finish()
    assert captured["complete"] and captured["responses"] == 4
    assert "fixture-subscription" not in path.read_text(encoding="utf-8")
    # This request is present in the ordinary cache but missing from the snapshot.
    data._fetch_json(climate_url, {"uncaptured": True}, 1)

    def fail_http(*args: Any, **kwargs: Any) -> None:
        pytest.fail("replay must not call HTTP")

    def runner(row: dict) -> tuple[dict, bool]:
        client = ScriptedClient(
            [
                tool_call_reply("get_climate_monthly", {"place": "Kenya", "variable": "pr"}),
                tool_call_reply(
                    "report_findings",
                    {
                        "answer_sw": "Mvua.",
                        "values": [],
                        "data_missing": False,
                    },
                ),
            ]
        )
        result = run_data_agent(row["question_sw"], client=client)
        tool_message = client.seen[-1][-1]
        assert "45.0" in tool_message["content"]
        return result.to_dict() | {"score": {}}, result.stop_reason == "reported"

    monkeypatch.setattr(httpx, "get", fail_http)
    replay = SourceSnapshot(path, replay=True)
    with replay.activate():
        rows = [{"id": str(i), "question_sw": "Mvua nchini Kenya?"} for i in range(2)]
        summary, _ = harness.evaluate(rows, runner, workers=2)
        assert summary["score"] == 1
        assert list(documents._fetch_json(documents.WDS_URL, {"qterm": "rice"})) == [
            "second",
            "first",
        ]
        assert documents._fetch_text("https://documents.worldbank.org/fixture.txt") == DOC_TEXT
        assert source_tool_enabled("iati", False)
        assert iati._fetch_iati({"q": "rice"}, "") == {"second": 2, "first": 1}
        with pytest.raises(RuntimeError, match="no frozen response"):
            data._fetch_json(climate_url, {"uncaptured": True}, 1)
    replayed = replay.finish()
    assert not replayed["complete"]
    assert replayed["sha256"] == captured["sha256"]
    assert replayed["hits"] == 5 and len(replayed["misses"]) == 1


def test_benchmark_counts_retries_usage_and_warmup_separately(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class Client:
        provider_attempts = 3
        rate_limit_retries = 1
        usage_reports = 2

        def __init__(self, model: str | None, *, max_rpm: int, sdk_retries: int) -> None:
            assert model == "gemini/fixture"
            assert max_rpm == sdk_retries == 0

    monkeypatch.setattr(benchmark, "LiteLLMClient", Client)

    def supervisor(question: str, **kwargs: Any) -> SupervisorResult:
        with measure("draft_s"):
            return SupervisorResult(
                answer_sw="Jibu",
                steps=2,
                prompt_tokens=8,
                completion_tokens=2,
                cost_usd=0.005,
            )

    monkeypatch.setattr(harness, "run_supervisor", supervisor)
    path = tmp_path / "benchmark.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--limit",
            "3",
            "--warmup",
            "1",
            "--model",
            "gemini/fixture",
            "--out",
            str(path),
        ],
    )
    benchmark.main()
    saved = json.loads(path.read_text(encoding="utf-8"))
    summary = saved["summary"]
    assert summary["n"] == summary["reported_answers"] == len(saved["records"]) == 3
    assert summary["warmup_summary"]["n"] == 1
    assert summary["estimated_cost_per_turn_usd"] == pytest.approx(0.005)
    assert summary["provider_attempts"] == 9
    assert summary["rate_limit_retries"] == summary["unpriced_provider_attempts"] == 3
    assert summary["prompt_tokens"] == 24 and summary["completion_tokens"] == 6
    assert summary["latency_p50_s"] <= summary["latency_p95_s"]
    assert summary["turns_per_min"] == pytest.approx(180 / summary["elapsed_s"])
    assert all(record["output"]["timings_s"]["draft_s"] >= 0 for record in saved["records"])


def test_judge_reuses_validation_references_and_requires_independent_human_verdicts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    saved = tmp_path / "saved.json"
    review = tmp_path / "review.jsonl"
    failed_id = _validation_singles()[0]["id"]
    saved.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "id": row["id"],
                        "input": row["question_sw"],
                        "output": {
                            "answer_sw": "Jibu.",
                            "stop_reason": "error" if row["id"] == failed_id else "reported",
                            "verification": "excluded",
                            "configuration": {"model": "gemini/fixture"},
                        },
                    }
                    for row in _validation_singles()
                ]
            }
        ),
        encoding="utf-8",
    )
    judge.export_review(
        saved, review, dataset=harness.DATASET_PATH, method=None, size=30, seed=6725
    )
    rows = [json.loads(line) for line in review.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len({item["id"] for item in rows}) == 30
    assert failed_id not in {item["id"] for item in rows}
    assert not any("verification" in row["output"] for row in rows)
    assert all(row["human_pass"] is None for row in rows)
    with pytest.raises(ValueError, match="boolean human_pass"):
        judge.check_agreement(review, "openai/judge")
    for index, row in enumerate(rows):
        row["human_pass"] = index % 2 == 0
    reviewed = "\n".join(json.dumps(row) for row in rows)
    changed = rows[0] | {"reference": rows[0]["reference"] | {"expected_facts": ["A stale fact."]}}
    review.write_text("\n".join(json.dumps(row) for row in [changed, *rows[1:]]), encoding="utf-8")
    with pytest.raises(ValueError, match="review reference differs"):
        judge.check_agreement(review, "openai/judge")
    review.write_text(reviewed, encoding="utf-8")
    with pytest.raises(ValueError, match="different providers"):
        judge.check_agreement(review, "gemini/judge")
    reply = tool_call_reply(
        "report_judgment",
        {
            "correct": True,
            "correctness_reason": "The answer matches.",
            "grounding": "supported",
            "grounding_reason": "Test verdict.",
        },
    )
    client = ScriptedClient([], fallback=reply)
    monkeypatch.setattr(judge, "LiteLLMClient", lambda model: client)
    summary, records = judge.check_agreement(review, "openai/judge")
    assert summary["n"] == len(client.seen) == 30 and summary["agreement"] == 0.5
    assert summary["both_pass"] == summary["judge_too_generous"] == 15
    assert all(record["judge"]["grounding"] == "unverifiable" for record in records)
