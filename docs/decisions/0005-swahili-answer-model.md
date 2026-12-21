# 0005. Answer model for Part C validation

Date: 2026-11-29
Status: accepted for validation

## Context

The four-way comparison needs one answer model for all methods. Deng Akech
blind-rated 60 answers to the same 20 validation questions on two 1 to 5 scales.
We matched every response ID, question ID, and answer to the original pilot
before joining the ratings to model names.

## Options considered

- Gemini 3.5 Flash-Lite averaged 5.00 for fluency and 5.00 for terminology.
- GPT-5.6 Luna averaged 4.90 for fluency and 4.85 for terminology.
- DeepSeek Flash averaged 4.90 for fluency and 4.85 for terminology.

The three models tied on 19 questions. The only deductions occurred on `q-011`,
where the reviewer flagged English terms in the GPT-5.6 Luna and DeepSeek Flash
answers. The [review results](../../evals/results/swahili-pilot-review-20261129.json)
contain the 60 paired ratings and the [pilot run](../../evals/results/swahili-pilot-round1-20261122.json)
maps their anonymous IDs to models.

## Decision

Use `gemini/gemini-3.5-flash-lite` as the shared answer model for the first
Part C validation comparison. It had the highest mean on both review scales.
Pass the model explicitly to the comparison and benchmark commands.

## Consequences

The choice uses one reviewer and a one-question difference. Assess factual
correctness and evidence support in the validation comparison. Measure
end-to-end latency and cost separately. Freeze the held-out configuration
after reviewing the validation results.
