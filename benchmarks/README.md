# Benchmarks

`evals/` answers "is the output any good?". This directory answers "how fast and how
expensive?". Both are required deliverables.

Three numbers, measured on your real system, not estimated:

| Number | How to report it |
|---|---|
| **Latency** | p50 and p95, at a stated concurrency. Never a bare average |
| **Throughput** | Tasks or requests per minute, at the same concurrency |
| **Cost per task** | Dollars for one unit of work, with the token counts behind it |

## Pick your unit of work

Cost per token cannot be compared across systems, so report cost per task instead.
Define your unit and use it everywhere: one report generated, one question answered,
one document processed.

One task is one submitted user question turn to the Supervisor with empty
conversation state. The default workload uses the 50 validation single questions.

```bash
uv run python -m benchmarks.run --concurrency 1 --model gemini/gemini-3.5-flash-lite
uv run python -m benchmarks.run --concurrency 4 --model gemini/gemini-3.5-flash-lite
```

Use `--model` to select the answer model or set `DEVACCESS_MODEL`. Use `--limit`
for a smoke test or `--ids` to record a fixed subset. `--warmup` runs that many
workload turns before measurement,
while `--cache-state` records whether the measured run started cold, warm, or mixed.
Use `--replay-snapshot` to measure frozen-source execution and label it separately
from runs with live source APIs.

## Why percentiles

LLM latency is long-tailed, and an agent makes several calls per task, so the tails
compound. With five sequential calls at p90 each, the chance that at least one is slow
is about even. An average hides that.

Measure under realistic concurrency, not one sequential client. Tail latency gets worse
under load, which is the condition anyone using your system will be in.

## What to record

Put raw runs in `results/` and the summary in this file.

| Config | Concurrency | p50 | p95 | Throughput | Cost/task | Date |
|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite, translated Supervisor, 12 validation turns | 4 | 49.71 s | 231.20 s | 3.11 turns/min | $0.00997 | 2026-11-29 |

The run used four data, four document, and four mixed validation questions. It
ran on Windows 11 with a 16-logical-CPU AMD machine and eight OpenMP threads.
BGE-M3 ran on CPU at revision `5617a9f61b028005a4858fdac845db406aefb181`.
Source disk caches were populated by prior validation runs. This benchmark used
a new process with no warmup for the embedding model or vector cache. Provider
prompt-cache state was unspecified. [Per-turn results](results/gemini-validation-c4-20261129.json).

Six turns reported answers, five stopped with invalid model reports, and one
stopped with insufficient evidence. Latency, throughput, and cost use all 12
submitted turns. The median exceeded the 30-second target. The longest turn,
`q-018`, took 231.20 seconds and stopped on an invalid draft.

Record enough of the config to re-run it: model and version, quantization, hardware,
prompt-cache state, and whether the run was warm or cold.

Latency measures each dispatched turn through the final response. Throughput
counts finished turns over the measured wall time at that concurrency, and the
results record errors and stop reasons separately. The runner disables local model
pacing and requests zero SDK retries. Explicit rate-limit backoff stays active and
its retry count is recorded.

The per-turn `timings_s` includes graph stages, source reads, encoding and waits
for shared locks when used. Graph stages include the retrieval work they call.
Use `--turn-timeout SECONDS` to trial a time budget with network timeouts capped
by the remaining time. Local encoding may finish its current batch before the
turn stops. A timed-out turn still contributes to the benchmark.

To trial precomputed report vectors, pin `DEVACCESS_EMBED_REVISION` and run
`python -m devaccess.retrieval.precompute --cache .cache/passages.sqlite report.txt`.
Set `DEVACCESS_PASSAGE_VECTORS` to that file for the benchmark and reuse the same
embedding model and revision. Missing vectors are computed during retrieval.

### Verify Langfuse traces

Install the locked retrieval and tracing dependencies with
`uv sync --all-extras --group retrieval`. Set the three `LANGFUSE_*` variables in
`.env.example` for the tracing instance and pass `--langfuse`. Each measured
turn records one root observation. Its model decisions record returned token
counts and the local cost estimate. The runner reads those observations back
and checks their counts and totals against the saved run. Warmup turns are
excluded from trace verification.

The 2026-11-29 run reconciled all 12 turns and 94 model generations in local
Langfuse. The traces matched 269,876 input tokens, 15,476 output tokens, and
$0.1196528 in estimated provider cost. The run recorded zero rate-limit retries
and zero attempts missing usage.

[Langfuse Lite](https://langfuse.com/docs/langfuse-lite) can verify the traces
locally. Bind the service to loopback and keep its database in the ignored
cache directory.

```bash
DO_NOT_TRACK=1 uvx --from langfuse-lite==0.1.1 langfuse-lite serve \
  --host 127.0.0.1 --port 31917 --db .cache/langfuse-benchmark.db
```

Use `http://127.0.0.1:31917` as the base URL and `pk-lf-local` and `sk-lf-local`
as the local placeholder keys. Traces contain question IDs, usage, cost, and
attempt counts. Prompt and answer text are omitted.

## Cost accounting

Count every call the task makes, including the ones you forget: retries, the judge, any
sub-agents, and embedding calls. An agent that makes 25 calls at $0.01 is a $0.25 agent.

The results include per-turn model token counts, observed provider attempts,
unpriced attempts without usage, and embedding calls and text counts. BGE-M3
embeddings run locally, and recent text vectors are cached within the run. The
cost estimate uses returned token usage and the
configured model rates. The independent judge runs after answer generation.

| Component | Calls per task | Input tokens | Output tokens | Cost |
|---|---|---|---|---|
| Hosted Gemini model | 7.83 | 22,490 | 1,290 | $0.00997 per submitted turn |

The run made 10 local embedding requests covering 469 input texts, with vector
reuse within the process. The hosted model estimate covers answer generation.
Local CPU time and the subsequent independent judge have separate costs.

If you self-host, cost is GPU-hours amortized over throughput, not zero. Say which
instance and what it costs per hour.
