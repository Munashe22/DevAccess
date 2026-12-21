# Part B implementation and local verification

## Files to read in order

| File | Role |
|---|---|
| `agents/contracts.py` | Typed plans, claims, evidence records and turn results |
| `agents/loop.py` (existing) | Shared schema validation, bounded report recovery and call/spend meter |
| `agents/query_agent.py` | Standalone requests, task splitting, ambiguity and scope |
| `agents/answer_generation.py` | Draft claims and deterministic final rendering |
| `agents/verification_agent.py` | Claim verdicts, numeric checks, conflicts and retry requests |
| `agents/supervisor.py` | Graph, memory, tool evidence, worker dispatch and termination |
| `main.py` | Single-question and interactive conversation entry points |
| `evals/system_scoring.py` | Composition of unchanged worker scores and context proxy |
| `evals/harness.py` | Single and conversation runners, separate turn summaries |

Agent paths in this table are under `src/devaccess/`. Each component has offline tests
under `tests/`. `test_supervisor.py` runs both existing worker graphs inside
the real supervisor with scripted model replies and substituted API responses.
Tests are grouped into query/accounting, verification, supervisor/entry point and
system-evaluation modules. Small helpers stay with their owning component.

## PR 6 review follow-up, 2026-11-22

Four review bugs are fixed locally, and budget reservation is added: last-step tool
replies are captured immediately; retrieval reserves 25% of the estimated turn budget
for drafting and verification;
revision feedback is consumed once; numeric checks allow displayed decimal precision
and explicitly stated integer rounding; comparisons handle an empty prior place and
include both countries in document tasks too. The reserve fraction is configurable
through run_supervisor(completion_budget_fraction=...), and a single provider call can
still overrun it. No worker result interface, scorer or dataset was changed.

All 260 tests pass. Fourteen focused regressions pass on the fixed source; the PR's
pre-fix source passes three and fails eleven of those same checks. These are controlled
software regressions, not model accuracy estimates.

The [new complete validation run](../evals/results/supervisor-pr6-review-fixes-20261122T160437Z.json)
passed 48/50 singles (96.0%, n=50, 95% CI 86.5-98.9), 9/15 conversations (60.0%, n=15,
95% CI 35.7-80.2), and 29/38 individual turns. The pre-review run below passed 49/50,
11/15 and 34/38 respectively. This run is lower; no scorer or label was adjusted.
The two single failures were q-034 (document retrieval) and q-098 (the numeric part of a
mixed request). Failed conversation rows were c-002, c-003, c-015, c-019, c-022 and c-025.
All failed records remain in the result. One c-003 turn still stopped on budget after
an estimated $0.05329 against a $0.05 ceiling. Thus reservation improves allocation
but does not solve single-call overruns. These findings require review before merging;
the focused regressions do not prove improved model accuracy, and one stochastic run
does not establish which change caused a score difference.

## Pre-review validation, 2026-11-22

The final local candidate passed both development targets on one complete validation
run. These targets are working acceptance criteria, not course requirements.

| Metric | Initial system | Development target | Latest candidate |
|---|---|---|---|
| Single questions | 18/50 | 35/50 | 49/50 |
| Complete conversations | 0/15 | 8/15 | 11/15 |
| Individual conversation turns | 2/38 | No separate target | 34/38 |

Singles scored 98.0% (n=50, 95% CI 89.5-99.6); complete conversations scored 73.3%
(n=15, 95% CI 48.0-89.1). See the
[complete result and source hashes](../evals/results/supervisor-openai-validation-context-fixed-20261122T052813Z.json).
Every turn must pass for a whole conversation to pass. The model was OpenAI gpt-5-mini
with low reasoning and medium verification, 16 shared calls and an estimated $0.05
ceiling per turn. BGE-M3 used CPU batches of 1, four rows ran concurrently, and explicit
model pacing was disabled. Source hashes matched before and after the run.

Ruff passed and pytest passed 242 tests. The original Data/Evidence scorers and dataset
were not changed. The test split was not run. These are structured development scores;
the labels remain draft, and independent answer and Swahili-language review remain
necessary before a paper claim about answer accuracy.

The validation split was used repeatedly during development. Its failures and reference
state vocabulary informed prompt changes, including standard topic names and Swahili
phrase interpretation rules. This is validation-informed tuning, not a blind evaluation;
the context proxy is particularly sensitive to that vocabulary alignment. At runtime,
the Supervisor receives the current question and its own conversation state, not
expected values, sources, reference translations or expected states. No question-ID
answer lookup is implemented. The reported validation scores must not be presented as
unseen-test accuracy. Use a separately held-out evaluation after freezing configuration.

Five rows still failed:

| Row | Remaining issue |
|---|---|
| q-095 | A numeric claim contained an ungrounded literal number and was withheld |
| c-002 | The project-lessons draft still violated its finish schema after bounded recovery |
| c-003 | Expected project document was not retrieved; one rating cited the wrong document |
| c-015 | Expected completion report was not found before the shared call ceiling |
| c-025 | Project document selection and context did not match the reference |

The failed turns and verdicts remain in the result. Earlier full runs and selected
regressions are preserved below; their scores are not substituted for this full run.

## Recovery candidate experiment, 2026-11-22

After API credits were replenished, the recovery candidate was evaluated with the same
model, reasoning levels, 16-call/$0.05 limits and four workers as the saved checkpoint.
The run was stopped after 25 completed rows: q-034 and q-053 had already failed, so the
best possible single-question result was 48/50, below the checkpoint's 49/50. This is
an upper bound, not a completed score. No conversation score was measured in that run.

The conservative retention rule required no drop in either headline metric and an
improvement in at least one. The candidate was reverted; the saved runtime and tests
were restored, and Ruff plus all 242 tests passed. Candidate patches and partial results
were preserved. See the [decision record](../evals/results/recovery-candidate-decision.json).
This one stochastic run does not establish statistical inferiority; the rollback follows
the chosen acceptance rule. The latest complete scores above still belong to the saved
checkpoint, which is again the active implementation.

## Earlier local verification, 2026-11-21

The initial complete validation run recorded
18/65 strict matches, 27.7% (n=65, 95% CI 18.3-39.6). Singles passed 18/50;
whole conversations passed 0/15, with individual turns passing 2/38 under the current
strict scorer. These are development checks, not validated semantic answer accuracy.

The run used OpenAI gpt-5-mini, minimal reasoning except medium for verification,
16 shared calls and an estimated $0.05 ceiling per turn, BGE-M3 on CPU with batch size
1, four concurrent rows and local model pacing disabled. Timing includes serialized
cache/embedding access. The test split was not run.

The result contains 15 candidate wording mismatches where evidence checks passed but
the context proxy failed. Their expected and actual state fields are listed for human
review; none were re-scored as passes. Two rows still ended with invalid verifier
reports. Source retrieval and outcome-rating matching also remain weak.
Person C should review the context metric and draft labels before any paper claim.

Subsequent development fixes distinguish project lessons from training, preserve both
countries in comparison memory, restrict calculation references to numeric API records,
and search named projects before optional follow-up questions. A rejected draft can be
revised once against the same evidence and must pass verification again. This revision
uses the shared call and spend limits. An outcome rating stated in English also needs
its structured document-to-rating mapping so it is not lost in the final output.

Development targets are 35/50 single questions and 8/15 complete conversations on the
validation split. These are working targets, not course requirements or achieved scores.
Targeted regression cohorts are diagnostic and cannot replace the full validation run.

The same 14-row regression cohort recorded 5/14 with minimal reasoning, 10/14 with low
reasoning, and 12/14 after routing and draft-revision fixes (85.7%, n=14, 95% CI
60.1-96.0). Both conversations passed in the last cohort. It still contained one invalid
verification report and one call-limit failure. Duplicate-verdict validation was then
moved inside the existing bounded report recovery before starting the next full run.
These selected rows are not a representative accuracy estimate. Ruff passed and pytest
passed 237 offline tests after that change.

The next complete validation run used low reasoning, with medium verification and the
same 16-call/$0.05 limits. It passed 43/50 singles (86.0%, n=50, 95% CI 73.8-93.0) and
5/15 complete conversations (33.3%, n=15, 95% CI 15.2-58.3), with 25/38 turns passing.
The [full result](../evals/results/supervisor-validation-remediated.json) preserves all
failures and source hashes. This met the single-question target but missed the
conversation target. Subsequent fixes restore the old country in comparison tasks,
include numeric API unit codes in literal-number checks, and search contextual project
lessons before asking for a project name. Those changes passed 241 offline tests.
Eight affected conversations were re-run and seven passed. The remaining case cited
related water-sector reports without the expected document. A further regression test
checks explicit topic changes during comparisons; pytest then passed 242 tests.

See the [complete run and local checks](../evals/results/supervisor-openai-validation-20261122T033444Z.json).
Earlier diagnostic runs, including the interrupted initial run, remain in results.

## Configure your own provider

Install dependencies with `uv sync --all-extras`. If `.env` does not exist, copy
`.env.example` to `.env`. Keep keys local and never paste them into a PR or results file.

For OpenAI, set OPENAI_API_KEY and set DEVACCESS_MODEL to `openai/` followed by the
tool-calling model ID available to your account. For Gemini, set GEMINI_API_KEY and
use the appropriate `gemini/` model ID. The default model is still the team's Gemini
configuration; an OpenAI key alone does not override that default.

DEVACCESS_REASONING_EFFORT optionally sets a reasoning level supported by the chosen
model. Leave it unset for provider defaults. OpenAI GPT-5 and o-series requests omit
the legacy temperature=0 parameter because reasoning models can reject it. Other
model families retain temperature=0. These settings must stay fixed across comparisons.
DEVACCESS_VERIFICATION_REASONING_EFFORT optionally overrides only the verifier's effort.
OpenAI finish-only decisions explicitly select their finish tool. A malformed report
gets at most one corrective attempt, charged to the same global step/spend limits.

If LiteLLM does not know the selected model's prices, configure both
DEVACCESS_INPUT_USD_PER_M and DEVACCESS_OUTPUT_USD_PER_M from your provider's current
rates. These values are dollars per million tokens. A missing or invalid price stops
initialization rather than silently assigning a different model's price.

Install `uv sync --all-extras --group retrieval` before reading document passages
with BGE-M3. Its first use may download weights outside the repository. IATI is
optional and enabled only when IATI_API_KEY is set. World Bank search does not need it.

On a memory-limited laptop set DEVACCESS_EMBED_DEVICE=cpu and
DEVACCESS_EMBED_BATCH_SIZE=1 to keep the same BGE-M3 weights with smaller inference
batches. The defaults remain automatic device selection and batches of 16.

## Run

```bash
uv run python -m devaccess.main --help
uv run python -m devaccess.main --task "Uhaba wa chakula nchini Tanzania ni kiasi gani?"
uv run python -m devaccess.main --chat --max-iterations 16 --max-budget-usd 0.05
```

If a macOS sandbox skips the editable installation's hidden `.pth` file and reports
`ModuleNotFoundError: devaccess`, prefix the command with `PYTHONPATH=src`. This uses the
same source directory as pytest and does not change application behavior. Reinstalling
the environment outside that sandbox can also restore the normal command path.

In chat mode use `/quit` or EOF to finish. The step and estimated spend ceilings reset
per turn, while conversation context persists until the process ends. Each independent
API call should pass its own state; the application does not maintain a global user
history. Programmatic use:

```python
from devaccess.agents.supervisor import run_supervisor

first = run_supervisor("Uhaba wa chakula nchini Tanzania ni kiasi gani?")
second = run_supervisor("Na Kenya ikoje ikilinganishwa?", state=first.state)
```

Use `SupervisorResult.to_dict()` for the plan, checked claims, cited values and sources,
worker trace, stop reason, model configuration, tokens, cost estimate and timings.
Budget errors and unsupported claims result in abstention or a partial answer, not a
worker's unchecked draft. Clarifications and scope refusals do not call retrieval tools.

## Validate before a PR

```bash
uv run ruff check .
uv run pytest
uv run python -m evals.harness --agent supervisor --split validation --limit 3
uv run python -m evals.harness --agent supervisor --split validation
```

For an explicit concurrent validation run, use
`uv run python -m evals.harness --agent supervisor --split validation --workers 4`.
This preserves turn order within each conversation, uses one serialized embedder and
serializes existing tool-cache reads/writes. It writes incremental results with
`execution.complete=false` until every row finishes. The final file records concurrency;
these timings must not be compared with sequential runs as if conditions were equal.
It is an execution option for development, not C's throughput benchmark.

First inspect the small real run for authentication, model compatibility, API errors
and costs. Then run all validation rows with the same fixed configuration. Save and
commit the timestamped result JSON with the eventual implementation PR. Do not run the
test split before configuration freeze, and do not change labels or scorers to improve
results. Lower scores and failed API calls are findings to report.

The harness supports all 30 conversation rows, but development uses only the validation
subset. It passes each question_sw sequentially and carries only state returned by the
application. Reference English, rewritten_en, expected values and expected states stay
outside the application. Each conversation starts with empty state.

The headline denominator is dataset rows: a single question or a whole conversation.
Every turn must pass for a conversation to pass. `conversation_turns` separately reports
turn-level counts and Wilson intervals. Never combine these two denominators into one
unlabelled rate. Context matching is a strict lexical proxy; human checking is needed
to distinguish valid paraphrases from actual context errors.

This does not implement C's independent judge, human label audit, new baselines, Swahili
pilot, final frozen-snapshot runner or Langfuse integration. See decision 0004 for the
limits of model-based verification, cost accounting and timing fields.

## PR review follow-up summary

Title: Add query planning, claim verification and multi-turn supervision

Route Swahili questions to the existing Data and Evidence agents, including mixed
requests and follow-up country comparisons. The Supervisor carries bounded conversation
state, shares call and estimated spend limits across agents, and renders only verified
claims backed by observed tool results. Numeric checks cover arithmetic and API units;
one bounded draft revision can correct rejected claims without repeating retrieval.

Validation: `uv run ruff check .` passed; `uv run pytest` passed 260 tests. Full validation
passed 48/50 singles and 9/15 conversations, below the earlier 49/50 and 11/15. Include
both runs, the focused regression results, and the remaining single-call budget overrun
when updating PR 6. These local changes have not been committed or pushed. Model
verification still needs independent human and judge review.
