# Architecture

## Local implementation status, 2026-11-21

The entry point now calls a LangGraph Supervisor. Query planning, isolated process-local
memory, shared call/spend accounting, evidence capture, claim drafting, verification,
targeted retrieval retries and deterministic final rendering are implemented locally.
The global default is 16 model decisions per turn, replacing the earlier proposed
8-step integrated cap; it remains configurable. The dollar ceiling remains an estimate
checked before calls. Both existing worker interfaces are reused; their tool nodes
publish results to the shared meter before the next model step can stop.
The evaluation runner now accepts mixed questions and sequential conversations.

See [decision 0004](decisions/0004-supervisor-orchestration.md) and
[the operating guide](supervisor.md) for actual interfaces, limits and commands.
Development validation ran first with a locally configured OpenAI model. The final
held-out comparison on frozen sources (December 7, 2026, Gemini 3.5 Flash-Lite) passed
43/50 for the Supervisor (86%, 95% CI 73.8-93.0) and 36/50 for each RAG baseline. See
the paper and `evals/results/`. Offline control-flow tests alone support no performance
or Swahili quality claim.
Part C runners support a matched baseline comparison, independent judging, and
source capture and replay. Commands and remaining evaluation steps are in
[evals/README.md](../evals/README.md). Persistent conversation checkpoints,
and pre-warmed indexing remain planned. The Gradio web page with voice input is built
(`app.py`). The benchmark supports
optional usage-only Langfuse traces.
Model names and provider lifecycle claims below are proposal assumptions.

Sources: the approved proposal (`team-03(2nd).md`) and the full design document
(`Agentic-Cross-lingual-RAG-system.md`). Status of each section is marked where the
design is not yet built or not yet decided. Keep this file in step with the code.

## The problem

Development evidence about East Africa is public but hard to use. Almost all of it is
written in English, which excludes people more comfortable in Swahili. It is also split
between long reports (World Bank completion reports, UN project results) and separate
statistical and climate datasets, so a user has to know which portal holds which piece.
The World Bank's AVA assistant answers only from reports, so it cannot tell a farmer
which months are dry in Dodoma. That is a number in a climate dataset, not a sentence in
a report.

DevAccess is a conversational multi-agent system for Swahili speakers. It takes a Swahili
question or follow-up, decides what kind of evidence the turn needs, retrieves it from
documents and live data for Tanzania and Kenya, verifies each claim, and answers in
Swahili with citations to the English sources.

Research question: can an agentic cross-lingual system combine English development
documents and structured data to produce grounded, cited Swahili answers, including
across multi-turn conversations?

## System diagram

![DevAccess architecture: a Swahili turn flows through the Supervisor to the Query, Data, Evidence and Verification agents, then to grounded answer generation](img/architecture.png)

The editable source is `img/architecture.svg`. The same flow as text:

```text
                     SWAHILI QUESTION OR FOLLOW-UP
                                  |
                                  v
                      +-----------------------+
                      |      SUPERVISOR       | <------------------+
                      | conversation state,   |                    |
                      | routing, shared cap  |                    |
                      +-----------+-----------+                    |
                                  |                                |
        +-------------+-----------+-----------+-------------+      |
        v             v                       v             v      |
     Query          Data                  Evidence    Verification |
     Agent          Agent                  Agent         Agent     |
   Swahili to    climate and           World Bank     checks each  |
   English,      SDG indicator         documents,     claim -------+
   follow-ups,   APIs                  IATI project   (thin evidence:
   hypotheses                          results         retrieve again)
                                                            |
                                                            | verified claims
                                                            v
                                               GROUNDED ANSWER GENERATION
                                                            |
                                                            v
                                                    SWAHILI ANSWER
                                                     + CITATIONS
```

Retrieval comparison that sits inside the Evidence Agent and the evaluation. Both routes
rank passages from the same downloaded documents, so only the ranking query differs:

```text
Swahili question -> English translation -> World Bank Documents API search
        -> top documents downloaded, chunked, embedded (shared pool)
              |                                   |
   Route A: English translation          Route B: original Swahili question
   ranks the passages                    ranks the passages (multilingual
                                         embeddings)
              |                                   |
              +--- same model, same prompt -> Swahili answer -> same judge
```

## The agents

| Agent | What it decides | Tools it can call | Model | Why that model |
|---|---|---|---|---|
| Supervisor | Which agents a turn needs, whether to loop for more evidence, when to stop; keeps conversation state (place, period, domain, sources cited); keeps 2 to 3 interpretations alive | Calls the four agents; reads and writes conversation state | `gemini-3.1-flash-lite` | Cheapest current model that outlives the course (shutdown May 7, 2027). Subject to the week-1 Swahili pilot |
| Query Agent | The information need, place, domain, time frame, terminology and ambiguity; rewrites follow-ups into standalone English requests; proposes alternative interpretations | Translation (LLM), place and domain extraction | `gemini-3.1-flash-lite` | Same model, switchable by configuration |
| Data Agent | Which place code and which indicator answer the numeric part; whether to keep national totals or a subgroup; what to do on gaps or `"NaN"` | Climate portal (CCKP) call, SDG call, region-code lookup, cached SDG series list | `gemini-3.1-flash-lite` | Same |
| Evidence Agent | Which documents and projects to fetch; which passages to keep | World Bank Documents search and fetch, IATI query, hybrid retrieval (BGE-M3 plus BM25), reranker (bge-reranker-v2-m3) | `gemini-3.1-flash-lite` for query and parsing; BGE-M3 and reranker are local | Free multilingual embeddings handle Swahili queries against English passages |
| Verification Agent | Whether each claim is supported, at the stated place and year, specific enough, and consistent across sources; whether to retrieve again, broaden, narrow, or drop the claim | Reads claims and evidence; can ask the Supervisor for more retrieval | `gemini-3.1-flash-lite` | Same. Verification quality is the main model risk (see Known risks) |

Why agents and not functions. Each of these makes a decision that depends on what it
sees, which a fixed pipeline cannot do:

- The Data Agent faces APIs where a wrong series code returns zero rows instead of an
  error, rows are split by subgroup, and missing values are the text `"NaN"`. It has to
  recover and say when the data does not exist.
- The Verification Agent changes what happens next: retrieve again, broaden, narrow,
  try another interpretation, or drop the claim.
- The Query Agent and Supervisor decide how a follow-up changes the filter, for example
  loosening the country filter for "what are others using" and tightening it again for
  "has Tanzania tried those".

The evaluation includes a fixed-workflow ablation to test whether the agentic routing
earns its cost. If it does not, the paper reports that.

## How they coordinate

One Supervisor holds the plan and the conversation state. It routes each turn to the
four worker agents, which return results to the Supervisor rather than to each other. The
Verification Agent decides whether evidence is sufficient, but only the Supervisor
decides to loop again or finish.

Flow of one turn:

1. The Query Agent turns the Swahili turn into a standalone English request, using
   conversation state for follow-ups.
2. The Supervisor decides which evidence the turn needs: data, documents, or both.
3. The Data and Evidence Agents retrieve.
4. A draft answer is made and the Verification Agent checks each important claim.
5. On thin evidence the Supervisor loops back. Unsupported claims are dropped and the
   answer says so.
6. Grounded answer generation writes the final Swahili answer with citations.

The Supervisor keeps 2 to 3 interpretations alive for ambiguous questions (for example,
"success of irrigation projects" may mean infrastructure, financing, institutional
capacity, farmer adoption or project management) and lets the verifier results decide
which ones carry into the answer.

Orchestration is LangGraph, with LiteLLM routing every model call. Conversation state is
`{place, season or period, domain, sources already cited}`.

## Tools and data

| Tool or source | Kind | Auth | Confirmed reachable? |
|---|---|---|---|
| World Bank Climate Change Knowledge Portal (CCKP): monthly rainfall and temperature, national and regional | HTTP | None | Yes, tested 2026-10-06 for Tanzania and Kenya, about 0.1 s |
| UN SDG Global Database: development indicators (713 series) | HTTP | None | Yes, tested 2026-10-06; 0.5 to 14 s per call, 12 parallel calls half timed out |
| World Bank Documents & Reports: about 380 completion reports and reviews for Tanzania and Kenya (98 and 102 completion reports; 91 and 88 reviews) | HTTP | None | Yes, tested 2026-10-06; 0.1 to 0.4 s; plain-text versions available |
| IATI Datastore: UN agency projects with baseline, target and actual results | HTTP | Free key (keyless community mirror for development) | Yes, tested 2026-10-06 via the mirror; 1 to 4 s. Official key still to register |
| Region-code lookup (31 Tanzanian regions; Kenya still to collect) | Local file | None | Tanzania yes; Kenya not yet |
| Cached SDG series list | Local file | None | To build |
| Local vector store (Chroma or LanceDB) | Local | None | Not used: passages are ranked in memory per call (decision 0003) |
| BGE-M3 embeddings | Local model via sentence-transformers | None | Yes, `retrieval` dependency group |
| bge-reranker-v2-m3 | Local model | None | Deferred until scores and latency call for it |

Why these are tools the model chooses rather than hardcoded steps:

- The Data Agent chooses the source, the indicator and the region from the question. A
  fixed call cannot, because the right series depends on the question and a guessed code
  fails silently.
- The Evidence Agent chooses search terms, document types and how many documents to
  fetch, based on the English request and the hypotheses in play.
- Retrieval is on demand: documents are fetched and indexed when a question needs them
  (see Context strategy).

API caveats the tools must handle:

- CCKP monthly averages are keyed `1991-01` to `1991-12` but are 30-year averages per
  month. Historical data ends in 2022, so it supports "typical season" questions only.
- SDG calls run one at a time and are cached. Results are filtered to national totals,
  and `"NaN"` and empty results count as missing.
- Document text links redirect from `documents.worldbank.org` to `documents1.worldbank.org`.
  Results are deduplicated by document ID, and multi-country reports are tagged regional.
- IATI actual values are partly free text and are parsed by the model. Results are
  filtered by date and the answer states how recent the evidence is.

Confirm the Kenya region codes, the SDG series for Kenya water, electricity and
education, and the official IATI key in the first build week.

## Context strategy

Every call carries: the agent's system prompt, the conversation state, and the current
standalone English request.

Fetched just in time through tools: SDG values, rainfall values, document passages and
project results. No corpus is loaded into the prompt.

- **Just-in-time indexing.** The Evidence Agent searches the API, fetches the top few
  plain-text documents, chunks them by section (headings such as Lessons and Outcome stay
  with each chunk), embeds them with BGE-M3, stores them locally and caches them.
- **Pre-warmed cache.** The completion reports and reviews for both countries are
  embedded overnight so most turns skip embedding at answer time.
- **Keyword pre-filter.** BM25 picks about 50 promising passages and only those are
  embedded, to hold embedding time down on a laptop CPU.
- **Passing evidence on.** Only top-ranked chunks reach the model, never whole documents.
- **Conversation growth.** Each turn carries earlier state. Evaluation conversations are
  capped at 3 turns.
- **Frozen snapshot.** Before the final test, every API response and document the test set
  touches is frozen, and the held-out run uses only the snapshot.

## Guardrails

| What you constrain | How | How you show it working |
|---|---|---|
| No unsupported claims | Verification Agent checks each important claim for a supporting passage or data value at the stated place and year; unsupported claims are dropped and the answer says so | Groundedness metric on the eval set; a test slice of questions with no available evidence that must abstain |
| Citations match claims | Every cited source is checked against the claim attached to it | Citation accuracy metric, judged and hand-checked on a sample |
| Missing data is not guessed | Data Agent treats `"NaN"` and empty results as missing and reports that no data exists | Gap-honesty metric; tests with known empty country and indicator pairs (for example Kenya safely managed water) |
| Year and place are stated | Every number is reported with its year and region; national figures are not passed off as regional | Tests on Dodoma versus Tanzania average |
| Conflicting sources are surfaced | Verifier compares sources, for example a World Bank figure against a UN figure, or a promoted practice against an evaluation that found it failed | Eval slice with known conflicts |
| Answer language and form | Final answer is always Swahili with English-source citations; sources stay on screen | Swahili fluency and terminology rated by a Swahili speaker on a subset |
| Scope | Tanzania and Kenya, five domains only; out-of-scope questions are declined | Out-of-scope eval slice |
| Loop and spend | Hard step and budget ceilings passed as arguments | Unit tests that the loop stops at the ceiling |
| Privacy | All sources are public; no personal data enters prompts | Review of prompts and logs; Langfuse traces checked |

"Shown working" means a test or an eval slice. Offline tests now cover routing, memory
isolation, unknown citations, arithmetic, ratings consistency and shared ceilings.
Semantic support, language quality and coverage still need independent checks before
the paper claims them.

## Termination and budget

- **Steps.** Each integrated turn defaults to 16 shared model decisions. The cap is an
  argument (see `MAX_ITERATIONS` in `src/devaccess/agents/supervisor.py`), so the harness
  and benchmarks can set it. Existing individual workers retain an 8-call default.
- **Budget.** A per-run dollar ceiling (`MAX_BUDGET_USD`, default $0.05) stops the loop. Target is about one cent and under 30 seconds per answered turn,
  assuming roughly 25,000 input and 3,000 output tokens. Spending limits are also set on
  each provider console. The project budget is about $66 against a $100 cap.
- **Timeouts.** SDG calls are slow (up to 14 s) and are made one at a time. Each external
  call has its own timeout in the code: UN SDG 60 s, CCKP 30 s, World Bank Documents
  search 30 s, report text download 60 s, IATI 30 s, and 60 s for each model request.
  These values are set but have not been benchmarked.
- **Tool failure.** The Data Agent tries a fallback indicator, then reports that the data
  does not exist. The Evidence Agent can broaden or narrow the search. When evidence stays
  thin at the cap, the system abstains on that claim rather than guessing.
- **Model failure.** LiteLLM lets any agent switch to `gpt-5.6-luna` or `deepseek-flash`
  by configuration.

## Deployment

- **Where it runs.** LangGraph agents on team laptops, with language models called over
  APIs.
- **Local work.** BGE-M3 embedding and reranking run on one machine (16 GB RAM
  recommended, 5 to 10 GB disk, Apple M-series or NVIDIA GPU preferred). Teammates
  working on agents, prompts and the test set need only Python and API keys.
- **Models.** The CLI defaults to `gemini-3.1-flash-lite`. The Part C validation runs
  use `gemini/gemini-3.5-flash-lite` based on the blind Swahili pilot. The planned judge
  uses `gpt-5.6-luna` from a separate provider.
  [Model decision](decisions/0005-swahili-answer-model.md).
- **Tracing.** Results record tokens, estimated model-specific cost and timings.
  The benchmark reads optional Langfuse observations back to reconcile token
  and cost totals. [Benchmark tracing](../benchmarks/README.md#verify-langfuse-traces).
- **Interface.** A command-line entry point with process-local chat
  (`python -m devaccess.main --chat`) and a Gradio web page (`app.py`). The page lets the
  user pick Translation RAG or the Supervisor, shows how each answer was produced and
  accepts spoken Swahili through ElevenLabs Scribe, with caps on questions and recordings
  per process and an optional access code
  ([decision 0006](decisions/0006-voice-input.md)). It runs locally and is not deployed
  to Hugging Face Spaces. Spoken answers (text to speech) are not built.
- **How someone else starts it.** `uv sync`, copy `.env.example` to `.env` with API keys,
  then `uv run python -m devaccess.main`, or `uv run --extra ui --group retrieval python app.py` for the web page.

## Known risks

| Risk | Likelihood | What you do about it |
|---|---|---|
| Primary model's Swahili or verification is too weak (biggest risk) | Medium | Week-1 pilot of 4 models with a Swahili speaker; move the weak step to the best-rated model |
| No Swahili speaker available for validation | Medium | Recruit in week 1; without one, drop Swahili quality claims |
| SDG API slow or times out | High | One call at a time, cached responses, frozen snapshot for the final test |
| Embedding too slow for the 30-second target | Medium | Pre-warmed cache, keyword pre-filter, GPU where available; time real turns in week 1 |
| Community IATI mirror goes down | Low | Register a free official key in week 1 |
| Documents too long for the context window | Medium | Chunk by section; pass only top-ranked chunks |
| A model is retired mid-project | Low | Three providers behind LiteLLM; check deprecation pages |
| Agent loops run up cost | Medium | 8-step cap, token cap, spending limits on each console |
