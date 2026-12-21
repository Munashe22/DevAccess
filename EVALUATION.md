# Evaluation

Local integration note: the Supervisor runner and its current scoring limits are
documented in [docs/supervisor.md](docs/supervisor.md) and
[decision 0004](docs/decisions/0004-supervisor-orchestration.md). Its production
Verification Agent is not the independent evaluation judge described below.

**Evaluations carry more weight than any other part of the build.** Any claim that your
system works needs numbers behind it. Hand us the eval set, the harness that runs it,
the scores, and what you changed after reading them.

We would rather read a project that measured an honest failure than one that claims
success with no numbers behind it.

Read this before you write much code, because two of the five requirements below are
expensive to retrofit.

## The five things that make an evaluation credible

### 1. A baseline

Something simpler than your system, run on the same test set. BM25, a keyword filter,
one prompt and no agents.

Without a baseline, 73 percent means nothing, and it may be worse than grep.

Put yours in [evals/baseline.py](evals/baseline.py). Keep it simple, and run it. A
baseline you assert in the paper without running is not a baseline.

### 2. Ground truth, and who made it

Say how you produced the labels and how many you produced. Hand-labeling 200 examples
is real work, so budget for it in week one rather than discovering it in week seven.

Document it in [evals/dataset/README.md](evals/dataset/README.md):

- Where the inputs came from
- Who wrote the labels, and when
- The instructions the labellers followed
- How you handled disagreement between labellers
- How many examples, and how they split across the cases you care about

If an LLM produced your labels, say so and check a sample by hand. Until someone has
read them, you do not know what they say.

### 3. Metrics that measure what you claim

Check this before you commit to a metric. Cosine similarity between a document and its
summary rewards copying the document, so it tells you nothing about faithfulness.

**If you cannot say what the metric shows when your system fails, pick a different
metric.** Write that sentence down for each metric in `evals/dataset/README.md`.

### 4. Sample size

Report n beside every rate, with a confidence interval. Twenty questions cannot
separate 80 percent from 60 percent.

The harness in [evals/harness.py](evals/harness.py) computes a Wilson interval for you.
Use it, and put the interval in the paper next to the number.

### 5. A judge you checked

If an LLM scores your output, score a sample yourself and report how often you and the
judge agree. Until you check it, you do not know what its scores mean.

[evals/judge.py](evals/judge.py) has the agreement check. Score at least 30 examples by
hand, run the comparison, and report the agreement rate in the paper. An agreement rate
below about 0.8 means your judge is measuring something other than what you think.

### Judge rubric

For answer correctness, read the Swahili response and check whether it answers
every material part of the question. Check factual meaning, values, units, place,
period, requested project ratings, and explicit disclosures of known data gaps.
Accept accurate paraphrases and reasonable rounding. Mark an empty, materially
incomplete, or contradictory answer as failing. The review file uses this verdict
in `human_pass`. Fluency and terminology use the separate Swahili pilot ratings.
For questions flagged in the source audit, consult the full report and record
any disagreement with the reference excerpt.
[Source audit](evals/dataset/README.md#first-pass-source-review).

For evidence support, check each material claim against the cited observations or
document excerpts the system actually saw. Record `supported`, `unsupported`, or
`unverifiable` when there is no source evidence to review. The current agreement
check measures answer correctness. Evidence-support judgments have their own
status and require a separate human check before reporting a groundedness claim.
The rubric and structured output are in [evals/judge.py](evals/judge.py).

## Swahili pilot result

Deng Akech rated all 60 blind responses from the three models on 20 matched
validation questions. On the 1 to 5 scales, Gemini 3.5 Flash-Lite averaged
5.00 for fluency and 5.00 for terminology. GPT-5.6 Luna and DeepSeek Flash each
averaged 4.90 and 4.85, respectively. The difference came from one question.
Gemini is the selected answer model for the first validation comparison.
[Rating record](evals/results/swahili-pilot-review-20261129.json).

## Validation label review

PR #7 tracks the two 15-question assignments that Bo and Munashe completed.
The reviewed numeric values and outcome ratings matched their sources.
Munashe flagged four truncated lessons and the existing verification markers.
The detailed source notes cover 15 questions with supported main answers and
15 with an open wording, reference, or scoring issue. The first validation
comparison uses the existing labels and scorer. Any label changes will be
recorded in a new dataset revision.
[Source audit and rainfall findings](evals/dataset/README.md#first-pass-source-review).

## First validation comparison

Each method uses Gemini 3.5 Flash-Lite on the same 50 single questions across
19 data, 18 document, and 13 mixed cases. The shared scorer checks structured
data, source IDs, and requested ratings. Human correctness and evidence support
use the judge rubric above. [Run records and per-slice intervals](evals/results/comparison-gemini-validation-20261129.json).

- Direct LLM passed 0 of 50 (0%, 95% Wilson CI 0.0–7.1%).
- Translation RAG passed 14 of 50 (28%, 95% Wilson CI 17.5–41.7%).
- Multilingual RAG passed 14 of 50 (28%, 95% Wilson CI 17.5–41.7%).
- The Supervisor passed 33 of 50 (66%, 95% Wilson CI 52.2–77.6%).

The two RAG routes agreed on 48 of the 50 row verdicts and each passed 0 of 13
mixed rows (95% Wilson CI 0.0–22.8%). Translation RAG included the exact outcome
rating on `q-011`. Multilingual RAG included the required SDG value on `q-027`.
The World Bank document search for `q-034` returned HTTP 400 and both RAG routes
missed the reference document.

The Supervisor passed 19 of 19 data questions (95% Wilson CI 83.2–100%),
7 of 18 document questions (20.3–61.4%), and 7 of 13 mixed questions
(29.1–76.8%). Fifteen runs stopped with an invalid structured report, including
14 at the drafting stage. All 50 attempts contribute to the overall score.

## Validation checks

The strict source replay for `q-023` passed the scorer with two recorded UN SDG
responses and zero missing requests.

### Frozen source coverage

The December 1 catalogue replay uses the October 28 numeric snapshot and the
existing World Bank catalogue. It contains 36 UN SDG country-series pairs, six
CCKP geography-variable pairs and 357 report texts across 360 catalogue records.
The two links for World Bank documents `19706058` and `19579891` returned HTTP
404 for both plain text and PDF. Their metadata remains in search. IATI is
disabled.

The offline validation check resolved all 81 numeric and 39 report references
across 50 single questions and 38 turns in 15 conversations. It exercised 122
source requests with zero misses. The check measured source coverage. The
four-way comparison measures whether each method finds and uses that evidence
to answer the questions. [Source manifest](evals/results/source-snapshot-catalogue-20261201.json)
and [validation coverage](evals/results/source-coverage-validation-20261201.json).

### Frozen validation comparison

All four methods ran on the same 50 validation single questions. The run served
591 source requests in replay with zero misses.
[Frozen validation records](evals/results/comparison-gemini-frozen-validation-20261201.json).

- Direct LLM passed 0 of 50 (0%, 95% Wilson CI 0.0–7.1%).
- Translation RAG passed 40 of 50 (80%, 95% Wilson CI 67.0–88.8%).
- Multilingual RAG passed 38 of 50 (76%, 95% Wilson CI 62.6–85.7%).
- The Supervisor passed 27 of 50 (54%, 95% Wilson CI 40.4–67.0%).

The Supervisor passed 18 of 19 data-only, 3 of 18 document-only, and 6 of 13
mixed questions. Invalid structured reports accounted for 22 failures, with
21 at drafting and one at query planning. The frozen run uses local catalogue
search and curated numeric observations. The earlier validation run used live
retrieval, so the two sets of results characterize different retrieval conditions.

### Held-out configuration freeze

The December 1 manifest pins the dataset, source archive, runner and scorer
files, and package versions. The run uses Gemini 3.5 Flash-Lite, the translated
Supervisor route, BGE-M3 at the recorded revision, four workers, and 45 model
requests per minute. The Supervisor has an estimated budget ceiling of USD 0.05
and a 16-call limit per turn. All reference rainfall months still count toward
the numeric score. After freezing, the source audit resolved 80 numeric and 42
report references from the test split with zero misses before the first model call.
[Held-out freeze manifest](evals/results/heldout-freeze-20261201.json).

### Held-out single questions

Each method attempted the same 50 single questions in one pass. The
comparison replayed 614 source requests with zero misses.
[Held-out single-question records](evals/results/comparison-gemini-heldout-20261201.json).

- Direct LLM passed 2 of 50 (4%, 95% Wilson CI 1.1–13.5%).
- Translation RAG passed 38 of 50 (76%, 95% Wilson CI 62.6–85.7%).
- Multilingual RAG passed 33 of 50 (66%, 95% Wilson CI 52.2–77.6%).
- The Supervisor passed 26 of 50 (52%, 95% Wilson CI 38.5–65.2%).

The Supervisor passed 18 of 18 data-only, 2 of 17 document-only, and 6 of 15
mixed questions. It stopped on an invalid structured draft for 21 of the
50 questions. The Supervisor passed both held-out rainfall questions,
`q-001` and `q-002`, under the frozen month requirements.

### Supervisor improvements and held-out rerun

Commit `18e6cc8` switched Gemini draft generation to JSON mode. The
Supervisor validates drafts against the existing schema and checks for
duplicate claim IDs during draft validation. Document retrieval can reuse
precomputed BGE-M3 passage vectors and encode uncached passages on demand.
The Supervisor also supports per-stage timing and an optional turn deadline.

All four methods reran the same 50 held-out single questions with the original
frozen source archive, scoring rules, four workers, and 45 model requests per
minute. The persistent passage-vector cache and turn deadline were disabled
for this comparison. The run scored 200 question attempts and replayed 621
source requests with zero misses.
[Rerun records](evals/results/comparison-gemini-heldout-18e6cc8-20261208T042456Z.json).

- Direct LLM passed 2 of 50 (4%, 95% Wilson CI 1.1–13.5%).
- Translation RAG passed 36 of 50 (72%, 95% Wilson CI 58.3–82.5%).
- Multilingual RAG passed 36 of 50 (72%, 95% Wilson CI 58.3–82.5%).
- The updated Supervisor passed 43 of 50 (86%, 95% Wilson CI 73.8–93.0%).

The updated Supervisor passed 17 more questions than in the original
comparison. Invalid structured draft stops fell from 21 of 50 to 0 of 50.
In this paced, frozen comparison, Supervisor latency per question went from
44.38 to 40.97 seconds at p50 and from 88.94 to 80.74 seconds at p95.

### Held-out conversations

The Supervisor passed 8 of 15 conversations (53.3%, 95% Wilson CI
30.1–75.2%) and 31 of 38 individual turns (81.6%, 95% Wilson CI 66.6–90.8%).
A conversation passes when every turn passes the evidence checks and the
context-token check. Six turns stopped on an invalid structured draft. This
run replayed 116 source requests with zero misses.
[Held-out conversation records](evals/results/supervisor-gemini-heldout-conversations-20261201.json).

### Independent judge agreement

OpenAI GPT-5.6 Luna evaluated 30 saved Gemini 3.5 Flash-Lite Supervisor answers
from the validation split. The judge received each original answer, its reference,
and the cited evidence. The scorer compared its correctness verdict with the
human verdict after judging.

The sample contained 14 data, 7 document, and 9 mixed cases. The human reviewer
marked all 30 as passing. The judge passed 24, giving **80.0% agreement**
(24 of 30, 95% Wilson CI 62.7–90.5%). This estimate covers answers the human
reviewer approved.
[Human ratings](evals/dataset/human_scores.jsonl) and
[per-question judge results](evals/results/judge-agreement-gemini-validation-20261130.json).

The judge flagged `q-015`, `q-056`, and `q-098` because the answers omitted the
requested project content. For `q-031`, `q-033`, and `q-053`, it flagged details
listed in the references, including the role of sector-wide financing, county-level
implementation, and results-based financing and monitoring of learning outcomes.

## Running the evals

```bash
# the three baselines and the Supervisor on matching validation single questions
uv run python -m evals.compare --split validation --model gemini/gemini-3.5-flash-lite

# your system
uv run python -m evals.harness

# judge agreement against your hand-scored sample, with an independent provider
uv run python -m evals.judge --check-agreement --judge-model "$JUDGE_MODEL"
```

Results land in `evals/results/` as timestamped JSON. Commit them. Your score history over the
semester is evidence of the work, and it gives you the "what we changed after reading
the numbers" section.

## What to report

For every claim in the paper and the slides:

| Report | Not |
|---|---|
| "68.5% (n=200, 95% CI 61.8-74.5), baseline 41.0%" | "68.5%" |
| "judge agreement 0.84 on 30 hand-scored examples" | "we used an LLM judge" |
| "p50 2.1s, p95 6.8s at 4 concurrent" | "it is fast" |
| "$0.019 per report, 1,100 input and 400 output tokens" | "cheap" |

## The failure mode we see most

Teams build for seven weeks, then evaluate in the last one. The evaluation comes out
thin, no baseline exists to compare against, and measuring changes nothing because no
time remains to act on it.

Build the eval set before the system instead. Twenty examples with real labels in week
one, grown to a few hundred by check-in 1, give you something to steer by all semester.
They also make the paper easier to write, because you will have the numbers and the
story of how they moved.

## Benchmarks are separate

`evals/` answers "is the output any good?". [benchmarks/](benchmarks/) answers "how fast
and how expensive?". Both are required. See
[benchmarks/README.md](benchmarks/README.md).

The 12-turn validation benchmark at concurrency four measured p50 49.71 s,
p95 231.20 s, and 3.11 finished turns per minute. The estimated provider cost
was $0.00997 per submitted turn. Langfuse reconciled tokens and estimated cost
for all 12 turns. [Benchmark report](benchmarks/README.md#what-to-record).
