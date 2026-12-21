# 0002. Hosted models through LiteLLM, agents on team laptops

Date: 2026-10-28
Status: accepted

## Context

The system needs a language model that writes and reads Swahili, calls tools reliably,
and costs about one cent per answered turn under a $100 project budget. The agents run
on team laptops. The proposal fixes the primary model and backups; this record says why
the models are hosted and how they are called. The course template prefers local models
and asks for a reason when a project uses a hosted one.

## Options considered

| Option | Pros | Cons |
|---|---|---|
| Local model (Ollama or llama.cpp) | No key, no per-token cost, nothing leaves the machine | Open models small enough for a laptop are weaker in Swahili and in tool calling. Slower on CPU. Every teammate needs the weights |
| Hosted `gemini-3.1-flash-lite` | Cheapest current model that outlives the course (listed shutdown 2027-05-07). Free tier covers development. Tool calling works. Teammates need only a key | Prompts go to Google, and free-tier prompts may be used to improve its products. Needs network. Price and availability are set by Google |
| Hosted backups `gpt-5.6-luna`, `deepseek-flash` | Different providers, so the judge can differ from the answer writer and a retired model can be swapped | Cost and Swahili quality unmeasured so far |

## Decision

Call hosted models through LiteLLM, with `gemini/gemini-3.1-flash-lite` as the default
(set by `DEVACCESS_MODEL`), and run the agents on team laptops. Only the embedding model
and reranker, added later, run locally.

## Consequences

- Hosted is acceptable because every source is public and no personal data enters a
  prompt. If a question ever carried personal data, this decision would need to change.
- Cost is measured per call from token counts at the proposal's prices (`$0.25` input,
  `$1.50` output per million tokens), the same way for every model, so a budget ceiling
  means the same thing across runs. A model with different prices needs those constants
  updated before its cost numbers mean anything.
- Swahili quality of the primary model is not yet measured. The proposal's week-one
  pilot of four models is still to do. The Data Agent evaluation gives a first read only.
- The first model call in a process took about 26 s on 2026-10-28, and later calls in the
  same process about 1 s each. The first-call delay has not been traced (LiteLLM setup
  is the likely cause, not the model). Latency per turn is to be measured properly in
  `benchmarks/`, with that start-up cost reported separately.
- The free tier allows 15 requests per minute per model. The Data Agent makes about 3
  calls per question, so a first evaluation run hit 429 errors on 12 of 19 questions.
  The model client now spaces calls (`DEVACCESS_MAX_RPM`, default 12) and waits out
  rate-limit errors. Latency numbers from a paced run include those waits, so they say
  nothing about the model's speed. A paid key removes the limit.
- The key lives in `.env`, which git ignores. `.env.example` lists the variable name only.
- Deployment is local: `uv sync`, copy `.env.example` to `.env`, add the key.
