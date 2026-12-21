# 0003. Evidence retrieval: API search, BM25 shortlist, BGE-M3 ranking

Date: 2026-11-17
Status: accepted

## Context

The Evidence Agent answers the document part of a Swahili question from English World
Bank completion reports and reviews. The architecture compares two retrieval routes
that share one document pool and differ only in the query that ranks passages.

## Decision

- Documents are found through the World Bank Documents API with English keywords that
  the agent chooses. The API is keyword search, so a Swahili query finds almost
  nothing. Both routes share this step.
- Found documents are downloaded as plain text, split by section into passages of at
  most 1,200 characters, and shortlisted to 50 passages with BM25 on the English focus.
- A passage is ranked on its section heading followed by its text, for both BM25 and
  the embeddings, so a passage under "LESSONS LEARNED" matches a question about lessons.
- The shortlist is ordered by BGE-M3 cosine similarity. Route `translated` embeds the
  English focus; route `swahili` embeds the original question. Only this differs.
- Passages are ranked in memory per call. No vector database yet: a few documents per
  question do not need one. A pre-warmed index and the bge-reranker-v2-m3 reranker are
  deferred until latency and scores say they are needed.
- sentence-transformers sits in the `retrieval` dependency group so CI does not install
  torch. Install it with `uv sync --all-extras --group retrieval`.

## Interface for the Supervisor

Call `run_evidence_agent(question_sw, request_en=None, route="translated",
max_iterations=8, max_budget_usd=0.05)`. The Supervisor sets both ceilings.

It returns `EvidenceAgentResult`:

| Field | Meaning |
|---|---|
| `answer_sw` | Draft answer in Swahili. The Supervisor writes the final answer |
| `passages` | Evidence: `passage_id`, `doc_id`, `title`, `doc_type`, `date`, `section`, `text`, `score`. Only passages the tools returned in this run |
| `sources` | Documents relied on: `doc_id`, `title`, `doc_type`, `date`, `rating` |
| `evidence_missing`, `missing_reason` | `none`, `not_found`, `not_relevant`, `tool_error` or `stopped` (a ceiling ended the run before a report). `evidence_missing` is true unless the model said false and at least one cited passage or source survived checking |
| `unknown_passage_ids`, `unknown_source_ids` | Citations the model made that the tools never returned. Dropped from the evidence |
| `stop_reason`, `steps`, `cost_usd`, tokens, `latency_s`, `tool_trace` | Run record |

The agent does not decide whether to retrieve again. It reports thin or missing
evidence, and the Supervisor decides.

## Limits

The IATI key is on the Exploratory tier: at most 1 request per second and 500 requests
per day. `src/devaccess/tools/iati.py` keeps the process under both:

- A pacer waits before every live request so consecutive requests are at least 1.1
  seconds apart. Cache hits do not wait.
- Live requests are counted per UTC day in `quota.json` in the IATI cache directory. At
  450 the tool refuses before sending and returns an error the model can read. The
  count resets when the date changes. Cache hits do not count.
- An HTTP 429 is never retried. The tool returns an error saying the rate limit was hit.

The count is kept in a file, so it holds across runs on one machine. It cannot see
requests from other machines that share the key.

## Consequences

- Route `swahili` is not a translation-free system: if the English search misses the
  document, both routes fail. The comparison measures ranking only.
- The budget ceiling is checked before each model call, so one call can overshoot it by
  that call's cost. Set `max_budget_usd` with that margin in mind.
- Every passage the Verification Agent sees is real text from a real document.
- First use downloads about 2.3 GB of model weights to the Hugging Face cache.
