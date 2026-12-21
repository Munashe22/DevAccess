# Evals

## Integrated system

Run `uv run python -m evals.harness --agent supervisor --split validation` for the
Supervisor. Unlike individual-worker runners, this includes mixed questions and
conversations. The application receives only user turns and its own prior state.
Every conversation starts empty. The default is 16 shared model calls per turn.

`system_scoring.py` composes the unchanged worker scorers and a strict context-token
proxy on conversation turns. It does not independently judge Swahili answer meaning
or claim support. A conversation passes only if every turn passes; the result file
also reports a separate `conversation_turns` summary. See
[the operating guide](../docs/supervisor.md) before reporting these numbers.

`evals/` answers "is the output any good?". [benchmarks/](../benchmarks/) answers "how
fast and how expensive?". Both are required.

Read [EVALUATION.md](../EVALUATION.md) for the bar you are being held to. This file is
just the mechanics.

## Part C workflow

1. **Check model access.** Keep keys in the local `.env`. Select a first-round model
   with `DEVACCESS_MODEL` and verify that a short request returns a tool call.

   - `gemini/gemini-3.5-flash-lite` uses `GEMINI_API_KEY`.
   - `openai/gpt-5.6-luna` uses `OPENAI_API_KEY`.
   - `deepseek/deepseek-flash` uses `DEEPSEEK_API_KEY`.

   On 2026-11-22, the one-question smoke test covered these three models and
   `gemini/gemini-3.1-flash-lite`. Each returned `Nairobi` in the requested tool call
   and reported token usage.

2. **Run the Swahili pilot.** Use [swahili_pilot.json](swahili_pilot.json). It fixes
   the three models above and 20 single questions from `validation`, four per domain.
   Each model answers all 20 questions, yielding 60 answers. Send the shared
   `system_prompt` and each `user_prompt` to every candidate once. The user prompts
   pair the Swahili questions with the same local source excerpts so the reviewer can
   focus on language. Record model settings and token usage with the raw answers.
   For each question, shuffle the three answers into the review sheet's
   anonymous response slots. Keep the response ID to model mapping with the raw results.
   Ask Deng Akech or another Swahili speaker to score fluency and terminology on the
   review sheet's 1 to 5 scales. Use those ratings to select the answer model.

   Generate or resume the first round with:

   ```bash
   uv run python -m evals.pilot --out evals/results/swahili-pilot-round1-20261122.json
   ```

   The runner caps each answer at 256 output tokens and saves each completed answer
   before requesting the next one. The [run record](results/swahili-pilot-round1-20261122.json)
   contains the 60 responses, token counts, estimated costs, and the model behind each
   anonymous ID. Keep the run record with the evaluation team during blind review.

   Deng returned all ratings on 2026-11-29. The first Part C validation comparison
   uses `gemini/gemini-3.5-flash-lite` based on those ratings. See the
   [rating record](results/swahili-pilot-review-20261129.json) and
   [model decision](../docs/decisions/0005-swahili-answer-model.md).

3. **Review labels and the rubric.** Collect the two teammates' notes for the
   30 assigned validation questions. Audit how the month requirements
   for `q-001`, `q-002`, and `q-003` affect scoring. Record the findings and any team
   decision about the dataset in [dataset/README.md](dataset/README.md). Document the
   rubric and review results in [EVALUATION.md](../EVALUATION.md).

4. **Compare the three baselines with the Supervisor.** Run
   `uv run python -m evals.compare --split validation --model gemini/gemini-3.5-flash-lite`.
   The default workload includes the 19 data, 18 document, and 13 mixed single
   questions in validation. The runner saves
   the same IDs in the same order for each method, structured scores, sample sizes,
   and Wilson confidence intervals overall and by evidence type. The existing
   `evals.baseline` command still runs the original data-only comparison.
   To resume an interrupted live comparison, pass `--resume` with its JSON path
   and repeat the same settings. The two RAG methods resume together so they
   share one plan per question.

   The direct baseline answers from memory in one model decision. The two RAG methods
   share one retrieval plan per question, the same SDG and climate lookups, and the
   World Bank search and BM25 shortlist. Translation RAG ranks that shortlist by
   embedding similarity to the English request. Multilingual RAG uses the original
   Swahili question for embedding similarity. Each route makes its own answer call.
   Each route's usage estimate includes the shared plan so it reflects the cost of
   running that route on its own. All four methods use `score_system_row`; reference
   translations, expected values, and expected sources stay outside the answer prompts.

5. **Check answer meaning and benchmark the chosen configuration.** Use the
   [judge rubric](../EVALUATION.md#judge-rubric) and at least 30 hand-scored answers
   before reporting agreement. Run [the benchmark](../benchmarks/README.md) to
   measure end-to-end latency, throughput, retries, and usage at a stated
   concurrency. Verify Langfuse traces before using any trace numbers in the
   budget table.

## Layout

| Path | What it is |
|---|---|
| `dataset/eval_set.jsonl` | Your eval set. One JSON object per line |
| `dataset/human_scores.jsonl` | Your hand-scored sample, for the judge agreement check |
| `dataset/README.md` | **Provenance.** Who made the labels, how many, and how |
| `harness.py` | Runs the eval set against your system. Computes the interval |
| `compare.py` | Runs the three baselines and Supervisor on the same single questions |
| `baseline.py` | Baseline implementations and the original data-only CLI |
| `judge.py` | The LLM judge, and the agreement check that validates it |
| `results/` | Timestamped JSON, one file per run. Commit these |

## Running

```bash
uv run python -m evals.compare --split validation --limit 1  # one question through all four
uv run python -m evals.compare --split validation --model gemini/gemini-3.5-flash-lite
uv run python -m evals.baseline --split validation            # original data-only comparison
uv run python -m evals.harness --agent data --split validation # matched Data Agent run
uv run python -m evals.harness --agent supervisor --split validation  # includes conversations
```

To prepare a 30-answer sample, use `--export-review` with a saved validation run.
For a four-way result, add `--method supervisor` or choose one of the baseline
methods. The sample covers returned answer text and excludes pipeline-error
fallbacks. Those failures still count in the full structured results. Read each
saved answer against its reference and fill in `human_pass` with a JSON boolean.
Keep the original Swahili response and use English for submitted review notes.
The judge checks each exported reference against the selected dataset before
calculating agreement.
Set `JUDGE_MODEL` to the independent judge's `provider/model` identifier before
the agreement run.

```bash
uv run python -m evals.judge \
  --export-review evals/results/supervisor-pr6-review-fixes-20261122T160437Z.json \
  --out evals/dataset/human_scores.jsonl
uv run python -m evals.judge --check-agreement --judge-model "$JUDGE_MODEL"
```

## Source snapshot

Capture and replay use the normal retrieval tools. Capture pins the first successful
body the tools consume for each request, including existing cache hits, from UN SDG,
CCKP, World Bank Documents, and IATI when enabled. Use a new `DEVACCESS_CACHE_DIR`
set in the shell before capture if you need fresh API responses. Replay reads the
frozen file only for those sources. Hosted model calls still use the configured
provider; load the embedding weights locally before a frozen run.

```bash
uv run python -m evals.compare --split validation --record-snapshot .cache/validation-sources.json
uv run python -m evals.compare --split validation --replay-snapshot .cache/validation-sources.json
```

The Supervisor harness and benchmark accept the same snapshot flags. Result files
include the snapshot hash and request coverage. A missing request gives a failed
run with details in the result file, even if the ordinary cache has that response.
An unresolved source fetch error prevents publication of a capture. Check coverage
for the frozen configuration before the held-out run. A validation capture covers
only the requests made during capture, so a different search query can still miss.
The Supervisor and four-way comparison require `--replay-snapshot` for `--split test`.

### Catalogue replay for the final evaluation

This replay uses the October 28 numeric snapshot and the existing World Bank
catalogue. It searches the archived titles, project IDs, abstracts, and topics
with BM25, putting exact project-title matches first. The two RAG variants and
the Supervisor use this same search backend. Passage ranking still uses BGE-M3.
SDG data covers the recorded years and subgroup filters for 18 series in Kenya
and Tanzania. CCKP supplies all 12 months for three geographies and two
variables. IATI is disabled for this run.

To build a catalogue replay, archive the report texts by their original URLs,
then package them with the numerical sources. The download step lists missing
URLs and exits with a nonzero status when one is unavailable. The packer
records confirmed HTTP 404 or 410 responses in the manifest and blocks
publication on other download failures.

```bash
uv run python -m evals.builders.fetch_report_texts --directory .cache/final-report-texts
uv run python -m evals.builders.freeze_catalogue --reports .cache/final-report-texts \
  --out .cache/final-sources.json.gz --manifest .cache/final-sources-manifest.json
uv run python -m evals.check_frozen_sources --replay-snapshot .cache/final-sources.json.gz \
  --out .cache/final-source-coverage.json
```

The source coverage check uses validation references and makes no model calls.
For exact replay, use the original archive and compare its gzip SHA-256 with
the run manifest. Rebuilding can pick up changes to published report texts.
The [December 1 source manifest](results/source-snapshot-catalogue-20261201.json)
identifies the 11.7 MB archive kept in the local evaluation cache.

The [held-out run manifest](results/heldout-freeze-20261201.json) records the
model, dataset, source archive, scoring code, and runtime settings. Its file
hashes use the Windows working-tree bytes from the run. Git may normalize line
endings on checkout.

The comparison runner evaluates the 50 single questions with `--split test`.
The Supervisor harness evaluates the 15 held-out conversations when
`--ids` selects every conversation in that split. Use the same archive for
both runs.

## Commit your results

`results/` is version controlled on purpose. Your score history is evidence of the work,
and it gives you the "what we changed after reading the numbers" section of the paper. A project with one results file dated the day before the deadline
tells us when you started evaluating.
