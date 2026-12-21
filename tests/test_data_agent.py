"""Tests for the Data Agent, its tools and its scorer. They run offline.

The model is a scripted stub and the HTTP layer is monkeypatched, so these tests check
the agent's control flow (tool execution, ceilings, recovery) and the scorer, not the
model's quality. Live behaviour is measured by the eval harness.

    uv run pytest tests/test_data_agent.py
"""

import json
from typing import Any

import pytest

from devaccess.agents import data_agent
from devaccess.agents.model import ModelReply
from devaccess.tools import data
from devaccess.tools.registry import call_tool, data_tool_schemas
from evals.data_scoring import score_data_row


def _call(
    name: str,
    arguments: dict[str, Any] | str,
    call_id: str = "c1",
) -> ModelReply:
    """Build a scripted model reply that makes one tool call."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}
        ],
    }
    calls = [{"id": call_id, "name": name, "arguments": raw}]
    return ModelReply(
        message=message, prompt_tokens=100, completion_tokens=10, cost_usd=0.001, tool_calls=calls
    )


def _text(
    content: str,
) -> ModelReply:
    return ModelReply(
        message={"role": "assistant", "content": content},
        prompt_tokens=100,
        completion_tokens=10,
        cost_usd=0.001,
    )


class ScriptedClient:
    """A model client that replays a fixed list of replies and records the prompts."""

    def __init__(
        self,
        replies: list[ModelReply],
    ) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> ModelReply:
        self.seen.append(list(messages))
        return self.replies.pop(0) if self.replies else self.replies_exhausted()

    def replies_exhausted(self) -> ModelReply:
        return _call("lookup_place", {"name": "Kenya"}, "loop")


REPORT = {
    "answer_sw": "Kiwango ni 38.8 mwaka 2024.",
    "data_missing": False,
    "values": [
        {
            "source": "sdg",
            "series": "SH_DYN_MORT",
            "country": "Kenya",
            "year": 2024,
            "value": 38.85,
            "units": "PER_1000_LIVE_BIRTHS",
        }
    ],
}


@pytest.fixture(autouse=True)
def _fake_sdg(monkeypatch, tmp_path):
    """Serve SDG and climate data from memory instead of the network."""
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)

    def fake_fetch(url, params, timeout_s):
        if url.endswith("/Series/List"):
            return [
                {"code": "SH_DYN_MORT", "description": "Under-five mortality rate"},
                {"code": "EG_ACS_ELEC", "description": "Access to electricity"},
            ]
        if "cckpapi" in url:
            return {"data": {"KEN": {f"1991-{m:02d}": float(m) for m in range(1, 13)}}}
        rows = [
            {
                "seriesDescription": "Under-five mortality",
                "timePeriodStart": year,
                "value": str(value),
                "dimensions": {"Sex": sex, "Reporting Type": "G"},
                "attributes": {"Units": "PER_1000_LIVE_BIRTHS"},
            }
            for year, value in ((2023, 40.0), (2024, 38.85))
            for sex in ("BOTHSEX", "FEMALE")
        ]
        rows.append(
            {
                "seriesDescription": "x",
                "timePeriodStart": 2022,
                "value": "NaN",
                "dimensions": {"Sex": "BOTHSEX"},
                "attributes": {},
            }
        )
        return {"data": rows if params["seriesCode"] == "SH_DYN_MORT" else []}

    monkeypatch.setattr(data, "_fetch_json", fake_fetch)


class TestTools:
    """The tools return values, not exceptions, and pick national totals."""

    def test_sdg_returns_latest_national_total(self):
        result = data.get_sdg_data("SH_DYN_MORT", "Kenya")
        assert result["latest"] == {"year": 2024, "value": 38.85, "units": "PER_1000_LIVE_BIRTHS"}
        assert result["filters_applied"] == {"Sex": "BOTHSEX"}
        assert result["gap"] is False

    def test_nan_rows_are_dropped(self):
        assert 2022 not in data.get_sdg_data("SH_DYN_MORT", "Kenya")["years_available"]

    def test_missing_year_is_a_gap_with_available_years(self):
        result = data.get_sdg_data("SH_DYN_MORT", "Kenya", year=2015)
        assert result["gap"] is True
        assert result["years_available"] == [2023, 2024]

    def test_unknown_series_is_a_gap_not_an_exception(self):
        assert data.get_sdg_data("NOPE", "Kenya")["gap"] is True

    def test_regional_sdg_is_refused(self):
        assert "error" in data.get_sdg_data("SH_DYN_MORT", "Dodoma")

    def test_unsupported_place_lists_supported(self):
        result = data.lookup_place("Arusha")
        assert result["found"] is False
        assert "Dodoma" in result["supported"]

    def test_place_lookup_accepts_swahili_prefix(self):
        assert data.lookup_place("Mkoa wa Dodoma")["geography_code"] == "TZA.25748359"

    def test_climate_months_are_keyed_by_month(self):
        months = data.get_climate_monthly("Kenya", "pr")["months"]
        assert months["01"] == 1.0
        assert len(months) == 12

    def test_series_search_ranks_by_keywords(self):
        assert data.search_sdg_series("under-five mortality")["matches"][0]["code"] == "SH_DYN_MORT"

    def test_ambiguous_subgroups_are_reported(self, monkeypatch):
        rows = [
            {
                "seriesDescription": "x",
                "timePeriodStart": 2020,
                "value": str(v),
                "dimensions": {"Education level": level},
                "attributes": {},
            }
            for v, level in ((1, "PRIMAR"), (2, "LOWSEC"))
        ]
        monkeypatch.setattr(data, "_fetch_json", lambda *a: {"data": rows})
        result = data.get_sdg_data("SE_TOT_CPLR", "Kenya")
        assert result["ambiguous_dimensions"] == {"Education level": ["LOWSEC", "PRIMAR"]}
        chosen = data.get_sdg_data(
            "SE_TOT_CPLR", "Kenya", dimension_filters={"Education level": "PRIMAR"}
        )
        assert chosen["latest"]["value"] == 1.0


class TestRegistry:
    """Schemas come from signatures and docstrings; bad calls become errors."""

    def test_schema_uses_docstring_and_signature(self):
        schema = {s["function"]["name"]: s["function"] for s in data_tool_schemas()}
        sdg = schema["get_sdg_data"]
        assert "national totals" in sdg["description"]
        assert sdg["parameters"]["required"] == ["series_code", "country"]
        assert sdg["parameters"]["properties"]["year"]["type"] == "integer"
        assert sdg["parameters"]["properties"]["dimension_filters"]["type"] == "object"
        assert sdg["parameters"]["properties"]["country"]["description"].startswith('"Tanzania"')

    def test_unknown_tool_returns_error(self):
        assert "error" in call_tool("nope", {})

    def test_bad_arguments_return_error(self):
        assert "error" in call_tool("get_sdg_data", {"wrong": 1})


class TestAgentLoop:
    """Control flow of the LangGraph loop with a scripted model."""

    def test_runs_tools_then_reports(self):
        client = ScriptedClient(
            [
                _call("get_sdg_data", {"series_code": "SH_DYN_MORT", "country": "Kenya"}),
                _call("report_findings", REPORT, "c2"),
            ]
        )
        result = data_agent.run_data_agent("swali", client=client)
        assert result.stop_reason == "reported"
        assert result.answer_sw == REPORT["answer_sw"]
        assert result.values == REPORT["values"]
        assert result.steps == 2
        assert [t["name"] for t in result.tool_trace] == ["get_sdg_data"]
        tool_message = client.seen[1][-1]
        assert tool_message["role"] == "tool"
        assert json.loads(tool_message["content"])["latest"]["year"] == 2024

    def test_step_ceiling_stops_a_looping_model(self):
        result = data_agent.run_data_agent("swali", max_iterations=3, client=ScriptedClient([]))
        assert result.stop_reason == "step_limit"
        assert result.steps == 3
        assert result.answer_sw == ""

    def test_budget_ceiling_stops_the_run(self):
        result = data_agent.run_data_agent(
            "swali", max_iterations=8, max_budget_usd=0.0025, client=ScriptedClient([])
        )
        assert result.stop_reason == "budget"
        assert result.steps == 3

    def test_last_step_is_told_to_report(self):
        client = ScriptedClient(
            [_call("lookup_place", {"name": "Kenya"}), _call("report_findings", REPORT, "c2")]
        )
        data_agent.run_data_agent("swali", max_iterations=2, client=client)
        assert "Last step" in client.seen[1][-1]["content"]

    def test_text_reply_is_nudged_to_report(self):
        client = ScriptedClient([_text("Jibu ni 38"), _call("report_findings", REPORT)])
        result = data_agent.run_data_agent("swali", client=client)
        assert result.stop_reason == "reported"
        assert "report_findings" in client.seen[1][-1]["content"]

    def test_tool_error_is_returned_to_the_model_which_recovers(self):
        client = ScriptedClient(
            [
                _call("get_sdg_data", {"series_code": "SH_DYN_MORT", "country": "Arusha"}),
                _call("report_findings", {**REPORT, "data_missing": True, "values": []}, "c2"),
            ]
        )
        result = data_agent.run_data_agent("swali", client=client)
        assert result.tool_trace[0]["error"]
        assert result.data_missing is True
        assert "error" in json.loads(client.seen[1][-1]["content"])

    def test_malformed_arguments_do_not_crash(self):
        client = ScriptedClient(
            [_call("get_sdg_data", "{not json"), _call("report_findings", REPORT, "c2")]
        )
        result = data_agent.run_data_agent("swali", client=client)
        assert result.tool_trace[0]["error"] == "arguments were not a JSON object"
        assert result.stop_reason == "reported"

    def test_cost_and_tokens_accumulate(self):
        client = ScriptedClient(
            [_call("lookup_place", {"name": "Kenya"}), _call("report_findings", REPORT, "c2")]
        )
        result = data_agent.run_data_agent("swali", client=client)
        assert result.cost_usd == pytest.approx(0.002)
        assert result.prompt_tokens == 200


def _sdg_row(
    value: float | None,
    year: int | None,
    **extra: Any,
) -> dict:
    entry = {
        "api": "sdg",
        "series": "SH_DYN_MORT",
        "country": "Kenya",
        "year": year,
        "value": value,
        "units": "x",
    }
    return {"expected_data": [{**entry, **extra}]}


def _reported(
    value: float,
    year: int,
    series: str = "SH_DYN_MORT",
    country: str = "Kenya",
) -> dict:
    return {"source": "sdg", "series": series, "country": country, "year": year, "value": value}


class TestScorer:
    """The scorer reads structured values and says what failed."""

    def test_exact_match_is_correct(self):
        score = score_data_row(_sdg_row(38.85, 2024), [_reported(38.85, 2024)], False)
        assert score["correct"] and score["indicator_ok"] and score["gap_ok"] is None

    def test_wrong_year_fails_value_but_not_indicator(self):
        score = score_data_row(_sdg_row(38.85, 2024), [_reported(38.85, 2023)], False)
        assert score["indicator_ok"] and not score["value_ok"] and not score["correct"]

    def test_wrong_series_fails_indicator(self):
        score = score_data_row(_sdg_row(38.85, 2024), [_reported(38.85, 2024, "OTHER")], False)
        assert not score["indicator_ok"]

    def test_wrong_country_fails(self):
        score = score_data_row(
            _sdg_row(38.85, 2024), [_reported(38.85, 2024, country="Tanzania")], False
        )
        assert not score["correct"]

    def test_gap_requires_flag_and_no_value(self):
        row = _sdg_row(None, None)
        assert score_data_row(row, [], True)["correct"]
        assert not score_data_row(row, [], False)["correct"]
        assert not score_data_row(row, [_reported(50.0, 2020)], True)["correct"]
        assert score_data_row(row, [], True)["gap_ok"] is True

    def test_year_specific_gap_allows_a_labelled_other_year(self):
        row = _sdg_row(None, 2015)
        assert score_data_row(row, [_reported(40.0, 2009)], True)["correct"]
        assert not score_data_row(row, [_reported(40.0, 2015)], True)["correct"]

    def test_trend_needs_both_ends(self):
        entry = {
            "api": "sdg",
            "series": "SH_DYN_MORT",
            "country": "Kenya",
            "first": {"year": 2000, "value": 10.0},
            "latest": {"year": 2024, "value": 5.0},
        }
        row = {"expected_data": [entry]}
        both = [_reported(10.0, 2000), _reported(5.0, 2024)]
        assert score_data_row(row, both, False)["correct"]
        assert not score_data_row(row, both[:1], False)["correct"]

    def test_climate_needs_every_month(self):
        entry = {"api": "cckp", "code": "KEN", "variable": "pr", "months": {"01": 1.0, "02": 2.0}}
        row = {"expected_data": [entry]}

        def month(m, v):
            return {
                "source": "cckp",
                "place_code": "KEN",
                "variable": "pr",
                "country": "Kenya",
                "month": m,
                "value": v,
            }

        assert score_data_row(row, [month("01", 1.0), month("02", 2.0)], False)["correct"]
        assert not score_data_row(row, [month("01", 1.0)], False)["correct"]
        assert not score_data_row(row, [month("01", 1.0), month("02", 9.0)], False)["correct"]


class TestRateLimiting:
    """The model client paces calls and waits out provider rate-limit errors."""

    def test_retry_wait_reads_the_provider_delay(self):
        from devaccess.agents.model import _retry_wait

        assert _retry_wait(Exception("Please retry in 28.4s.")) == pytest.approx(29.4)
        assert _retry_wait(Exception("no hint")) == 30.0
        assert _retry_wait(Exception("retry in 500s")) == 90.0

    def test_pacer_spaces_calls(self, monkeypatch):
        from devaccess.agents import model

        slept: list[float] = []
        monkeypatch.setattr(model.time, "sleep", slept.append)
        pacer = model._Pacer(max_rpm=30)
        pacer.wait()
        pacer.wait()
        assert len(slept) == 1
        assert slept[0] == pytest.approx(2.0, abs=0.2)

    def test_pacer_can_be_turned_off(self, monkeypatch):
        from devaccess.agents import model

        slept: list[float] = []
        monkeypatch.setattr(model.time, "sleep", slept.append)
        pacer = model._Pacer(max_rpm=0)
        pacer.wait()
        pacer.wait()
        assert slept == []
