# 0004. Supervise workers with shared limits and evidence-bound claims

Date: 2026-11-21
Status: implemented locally; development validation recorded; scoring review needed

## Context

The entry point called only the Data Agent. The Evidence Agent exposes the interface
in decision 0003, but neither worker resolves conversation context or checks a combined
answer. Worker reports are model output and must not be treated as original evidence.

## Decision

- Add a LangGraph supervisor with query, retrieval, draft and verification nodes.
  A verifier can request targeted retrieval; only the supervisor dispatches it.
- Keep memory and tool-evidence handling in the Supervisor, numeric checks in the
  Verification Agent, and shared report/meter logic in the existing loop module.
  The new runtime modules are the three agents, their shared contracts and answer
  generation; small helpers do not need independent modules.
- Pass only the current user question and prior application state into planning.
  Expected values, English rewrites and other evaluation labels stay in the scorer.
- Share one metered ModelClient across all nodes and workers. The global default is
  16 model decisions per turn and an estimated $0.05 ceiling. Existing workers retain
  their own 8-call defaults. The supervisor reserves calls for drafting and checking,
  plus 25% of the estimated turn budget by default. The fraction is configurable via
  completion_budget_fraction; the remaining retrieval allowance is shared among pending
  workers. Single-call overruns can consume the reserve, so it is not a billing guarantee.
  The new default accounts for orchestration overhead; it is not a measured optimum.
- Keep the existing worker interfaces. Tool nodes publish actual replies directly to
  the shared meter, including a worker's last tool call. Observation on subsequent model
  calls remains as an idempotent fallback for custom workers. Normalize SDG
  values, climate normals, explicit gaps, document abstracts, passages and IATI results.
  A worker's prose, claimed numeric values and claimed ratings are not source evidence.
- Draft atomic Swahili claims with evidence IDs and explicit structured project ratings.
  Validate finish reports against JSON Schema at runtime. Missing verifier verdicts and
  nonexistent citation IDs fail closed. Ratings must cite the relevant document.
  OpenAI finish-only calls explicitly select their function. Invalid schema reports
  receive at most one corrective attempt, counted against the same global ceilings.
- Require explicit calculation records for numeric claims. Python independently checks
  direct values, means, differences, extrema and ranks. Climate ranks compare all
  available months for the same place, variable and period. Contradictory structured
  ratings and ungrounded literal numbers are rejected even if the model approves.
- Render accepted claims verbatim with source labels. Do not run a final model rewrite
  after verification. Drop unsupported claims and add a fixed partial-answer notice.
- Store explicit process-local context for each conversation ID. Keep at most 3 pairs
  of historical messages, 4,000 characters per message and 30 source IDs. Old answers
  help interpret follow-ups but never become evidence for a new answer.
- Add a supervisor evaluation runner. Compose the existing data and evidence scorers
  without modifying their checks. Conversations pass only if every turn passes.
- Provide an opt-in concurrent validation runner. Share one serialized embedder and
  lock existing tool-cache fetchers inside that runner process. Conversations remain
  sequential; rows can overlap network/model calls. Incremental files are marked
  incomplete until all rows finish. Record concurrency beside timing measurements.

## Model selection and accounting

DEVACCESS_MODEL continues to select any compatible LiteLLM chat/tool model. A teammate
can use an OpenAI key without registering a Gemini key. No model is selected by the
pilot in this change. Configure a model that the account can access.

Resolve model-specific input/output prices from LiteLLM metadata before making calls,
or require both explicit price overrides. Do not price OpenAI calls at Gemini rates.
These are estimates, not provider invoices: caching discounts, context tiers, changing
prices and billable failures may differ. One completed call can overshoot the ceiling.
Failed calls count as steps; missing usage cannot be priced. SDK transport retries are
inside a model decision, not separate supervisor steps. Reconcile invoices for final
cost claims. Process-local pacing is shared across turns for the same model/RPM.

Wall latency includes tools, pacing and retry waits. model_latency_s records time inside
provider calls, excluding explicit pacing and rate-limit sleeps on successful calls.
It includes SDK-internal retry time and excludes tool time. On a failed provider call
without a reply, the meter falls back to elapsed time, which can include waits. Do not
report this as total unpaced turn latency; use C's benchmark for that measurement.

## Evaluation limits

The composed score measures structured evidence and rating checks, not full semantic
answer correctness. The context proxy compares token sets of place, domain and topic;
it ignores order, case, punctuation and 'and/the', but synonyms can fail. It does not
judge the meaning of rewritten_en. Coverage and claim support remain model decisions
that require independent human/judge evaluation. The production verifier is not that
independent judge. evals/judge.py remains C's unfinished work.

No dataset, source snapshot, existing scorer or baseline was changed. The test split
stays reserved until the team's configuration freeze. An offline scripted run proves
control flow, not Swahili fluency or retrieval quality with a real model.

The first live smoke run requested unnecessary clarifications on 3/3 questions. Source
defaults were added to query planning. Subsequent 3-question runs passed the structured
scorer, but manual inspection found arithmetic and rank errors in the minimal-reasoning
answers that the verifier approved. This motivated the independent calculation checks.
These small development runs are diagnostics, not final quality estimates; their
result files are retained. A structured pass does not prove semantic correctness.

## Consequences

- There is no persistent LangGraph checkpointer or database. Process restart clears
  CLI memory. Use a separate state per conversation, and serialize concurrent turns
  within a conversation if a future server is added.
- Tool observation does not spend an additional model call. Tool errors remain excluded
  from evidence even when their messages are captured.
- Exact repeated retrieval requests are not retried. Changed requests are still capped
  by the shared call ceiling. Tool failures do not establish that data does not exist.
- Replacing a draft clears its earlier verdicts. Revision feedback is consumed once;
  retrieval followed by a fresh draft does not carry old correction instructions.
- These controls cannot guarantee a language model's semantic judgments are correct.
  Live validation and independent checking remain required before performance claims.
- Numeric checks validate declared operations and literal numbers; they do not prove
  that the prose describes the declared operation, or interpret all number words and
  numeric formats. Decimal literals may round to their displayed precision using decimal
  half-up rounding. Integer rounding requires explicit approximation wording. Wrong
  signs, incompatible units and unsupported numbers remain rejected. The semantic
  verifier and independent human review still matter.
