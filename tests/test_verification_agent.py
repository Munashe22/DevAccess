"""Verification, citation safety and independent numeric regression checks. Offline."""

import json

import pytest

from devaccess.agents.contracts import Claim, EvidenceRecord, QueryPlan
from devaccess.agents.loop import InvalidReport
from devaccess.agents.verification_agent import _check_calculations as check_calculations
from devaccess.agents.verification_agent import run_verification_agent
from tests.stubs import ScriptedClient, tool_call_reply

PLAN = QueryPlan("query", [], "Tanzania", "health", "mortality")


EVIDENCE = [EvidenceRecord("e1", "data", {"year": 2024, "value": 57})]


def _client(
    checks: list[dict[str, str]],
) -> ScriptedClient:
    return ScriptedClient(
        [
            tool_call_reply(
                "report_verification",
                {
                    "checks": checks,
                    "retry_tasks": [],
                },
            )
        ]
    )


def test_unknown_citations_override_model_approval_and_omissions_fail_closed() -> None:
    claims = [Claim("a", "Dai.", ["fake"]), Claim("b", "Dai lingine.", ["e1"])]
    client = _client([{"claim_id": "a", "status": "supported", "reason": "looks good"}])
    result = run_verification_agent("swali", PLAN, claims, EVIDENCE, client)
    assert result.verdicts == {"a": "unsupported", "b": "unsupported"}


def test_verifier_receives_raw_values_and_structured_rating_assertions() -> None:
    claim = Claim("a", "Dai.", ["e1"], {"doc-1": "unsatisfactory"})
    client = _client([{"claim_id": "a", "status": "unsupported", "reason": "wrong source"}])
    result = run_verification_agent("swali", PLAN, [claim], EVIDENCE, client)
    payload = json.loads(client.seen[0][1]["content"])
    assert payload["evidence"][0]["payload"]["year"] == 2024
    assert payload["claims"][0]["ratings"] == claim.ratings
    assert result.verdicts["a"] == "unsupported"


def test_outcome_rating_cannot_be_lost_between_text_and_structured_output() -> None:
    claim = Claim("a", "Matokeo: Moderately Unsatisfactory.", ["doc"])
    evidence = [EvidenceRecord("doc", "document", {"doc_id": "123"})]
    result = run_verification_agent(
        "swali",
        PLAN,
        [claim],
        evidence,
        _client([{"claim_id": "a", "status": "supported", "reason": "rating in source"}]),
    )
    assert result.verdicts["a"] == "unsupported"
    assert "structured ratings mapping" in result.reasons["a"]


@pytest.mark.parametrize("denominator,supported", [(100000, True), (100001, False)])
def test_numeric_unit_codes_supply_only_their_actual_denominator(
    denominator: int,
    supported: bool,
) -> None:
    evidence = [
        EvidenceRecord(
            "data",
            "data",
            {
                "value": 378.79578,
                "year": 2023,
                "units": "PER_100000_LIVE_BIRTHS",
            },
        )
    ]
    claim = Claim(
        "a",
        f"378.79578 kwa {denominator:,}, mwaka 2023.",
        ["data"],
        calculations=[
            {
                "operation": "value",
                "evidence_ids": ["data"],
                "value": 378.79578,
                "subject_id": "",
            }
        ],
    )
    result = run_verification_agent(
        "swali",
        PLAN,
        [claim],
        evidence,
        _client([{"claim_id": "a", "status": "supported", "reason": "matches source"}]),
    )
    assert (result.verdicts["a"] == "supported") is supported


@pytest.mark.parametrize(
    "checks",
    [
        [{"claim_id": "invented", "status": "supported", "reason": "yes"}],
        [{"claim_id": "a", "status": "supported", "reason": "yes"}] * 2,
    ],
)
def test_unknown_or_duplicate_verdict_ids_are_rejected(checks: list[dict[str, str]]) -> None:
    with pytest.raises(InvalidReport):
        run_verification_agent(
            "swali", PLAN, [Claim("a", "Dai.", ["e1"])], EVIDENCE, _client(checks)
        )


def test_duplicate_verdicts_receive_the_same_bounded_report_recovery() -> None:
    check = {"claim_id": "a", "status": "supported", "reason": "quoted text"}
    client = ScriptedClient(
        [
            tool_call_reply("report_verification", {"checks": [check, check], "retry_tasks": []}),
            tool_call_reply("report_verification", {"checks": [check], "retry_tasks": []}),
        ]
    )
    evidence = [EvidenceRecord("doc", "document", {"doc_id": "123", "abstract": "text"})]
    result = run_verification_agent("swali", PLAN, [Claim("a", "Dai.", ["doc"])], evidence, client)
    assert result.verdicts["a"] == "supported"
    assert len(client.seen) == 2


def test_conflicting_structured_ratings_are_rejected_even_if_model_approves() -> None:
    claims = [
        Claim("a", "Dai.", ["e1"], {"doc-1": "satisfactory"}),
        Claim("b", "Dai.", ["e1"], {"doc-1": "unsatisfactory"}),
    ]
    evidence = [EvidenceRecord("e1", "document", {"doc_id": "doc-1", "abstract": "text"})]
    checks = [{"claim_id": c.claim_id, "status": "supported", "reason": "approved"} for c in claims]
    result = run_verification_agent("swali", PLAN, claims, evidence, _client(checks))
    assert result.verdicts == {"a": "conflict", "b": "conflict"}


def test_python_overrides_model_approval_of_wrong_arithmetic() -> None:
    evidence = [
        EvidenceRecord("e1", "data", {"value": 20, "units": "degrees C"}),
        EvidenceRecord("e2", "data", {"value": 24, "units": "degrees C"}),
    ]
    claim = Claim(
        "a",
        "Wastani ni 23.",
        ["e1", "e2"],
        calculations=[
            {
                "operation": "mean",
                "evidence_ids": ["e1", "e2"],
                "value": 23,
                "subject_id": "e1",
            }
        ],
    )
    client = _client([{"claim_id": "a", "status": "supported", "reason": "model approved"}])
    result = run_verification_agent("swali", PLAN, [claim], evidence, client)
    assert result.verdicts["a"] == "unsupported"
    assert result.reasons["a"] == "calculation does not match tool values: expected 22"


def _records(
    values: list[float],
) -> list[EvidenceRecord]:
    return [
        EvidenceRecord(
            str(i),
            "data",
            {
                "source": "cckp",
                "place_code": "KEN",
                "variable": "pr",
                "period": "1991-2020 average",
                "units": "mm",
                "month": str(i + 1).zfill(2),
                "value": v,
            },
        )
        for i, v in enumerate(values)
    ]


def _claim(
    operation: str,
    value: float,
    records: list[EvidenceRecord],
    subject: str = "0",
    text: str = "Dai.",
) -> Claim:
    ids = [r.evidence_id for r in records]
    return Claim(
        "c",
        text,
        ids,
        calculations=[
            {
                "operation": operation,
                "evidence_ids": ids,
                "value": value,
                "subject_id": subject,
            }
        ],
    )


@pytest.mark.parametrize(
    "text,reported,valid",
    [
        ("Kiwango ni 45.2%.", 45.23, True),
        ("Kiwango ni 45.2%.", 45.2, True),
        ("Kiwango ni 45,2%.", 45.2, True),
        ("Kiwango ni 45.3%.", 45.3, False),
        ("Kiwango ni 45.20%.", 45.23, False),
        ("Kiwango ni 45%.", 45, False),
        ("Kiwango ni takriban 45%.", 45, True),
    ],
)
def test_rounding_follows_displayed_precision_not_a_global_tolerance(
    text: str,
    reported: float,
    valid: bool,
) -> None:
    records = _records([45.23])
    claim = _claim("value", reported, records, text=text)
    assert (check_calculations(claim, records) == "") is valid


def test_rounding_preserves_sign_and_uses_decimal_half_up() -> None:
    records = _records([-2.55])
    assert check_calculations(_claim("value", -2.6, records, text="Joto ni -2.6."), records) == ""
    assert check_calculations(_claim("value", 2.6, records, text="Joto ni 2.6."), records)
    assert check_calculations(_claim("value", -2.5, records, text="Joto ni -2.5."), records)


def test_live_wrong_dodoma_mean_is_rejected_and_correct_mean_passes() -> None:
    records = _records(
        [23.33, 23.44, 23.26, 22.68, 21.86, 20.44, 19.67, 20.51, 21.91, 23.42, 24.24, 23.94]
    )
    assert check_calculations(_claim("mean", 22.78, records), records)
    assert check_calculations(_claim("mean", 22.39, records), records) == ""


def test_live_november_april_rank_reversal_is_rejected() -> None:
    records = _records([106.43, 108.83])
    assert check_calculations(_claim("rank_descending", 1, records, "0"), records)
    assert check_calculations(_claim("rank_descending", 2, records, "0"), records) == ""
    assert check_calculations(_claim("maximum", 106.43, records), records)


def test_climate_ranks_cannot_hide_other_months_and_ties_share_rank() -> None:
    records = _records([20, 20, 30])
    assert check_calculations(_claim("rank_ascending", 1, records), records) == ""
    assert check_calculations(_claim("minimum", 30, records[2:], "2"), records)


def test_literal_numbers_cannot_appear_without_source_or_calculation_support() -> None:
    records = _records([57])
    claim = _claim("value", 57, records, text="Idadi ni 57 mwaka 2024.")
    assert check_calculations(claim, records) == "claim contains an ungrounded literal number"
    claim.text_sw = "Idadi ni 57 kwa kipindi cha 1991–2020."
    assert check_calculations(claim, records) == ""


def test_missing_checks_invalid_operands_and_unit_mismatch_fail_closed() -> None:
    records = _records([2, 3])
    assert check_calculations(Claim("c", "Dai", ["0"]), records)
    assert check_calculations(_claim("difference", -1, records), records) == ""
    records[1].payload["units"] = "degrees C"
    assert check_calculations(_claim("mean", 2.5, records), records)


def test_negative_temperatures_decimal_commas_and_indicator_names() -> None:
    records = _records([-2.5])
    claim = _claim("value", -2.5, records, text="DTP3: -2,5.")
    assert check_calculations(claim, records) == ""
    claim.text_sw = "Joto ni 2.5."
    # The calculation can be right while the natural-language number is wrong.
    assert check_calculations(claim, records)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_nonfinite_operands_are_rejected(value: float) -> None:
    records = _records([value])
    assert check_calculations(_claim("value", value, records), records)


def test_literal_age_threshold_can_be_grounded_in_source_description() -> None:
    record = EvidenceRecord(
        "e1", "data", {"value": 50, "year": 2024, "description": "Under-five mortality rate"}
    )
    claim = Claim(
        "c",
        "Watoto chini ya miaka 5: 50 mwaka 2024.",
        ["e1"],
        calculations=[
            {
                "operation": "value",
                "evidence_ids": ["e1"],
                "subject_id": "e1",
                "value": 50,
            }
        ],
    )
    assert check_calculations(claim, [record]) == ""
