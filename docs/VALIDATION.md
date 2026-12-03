# Validation record

## Checks completed locally

The current suite has **27 passing tests and one skipped test**. Source modules compile, and the offline RAG CLI completed with nine mock answers.

Test coverage includes:

- Deterministic generation of 456 synthetic answers, 2,280 simulated LLM ratings, and 135 simulated physician ratings.
- Unique answer/rater keys, score bounds, and valid rank permutations.
- Evaluation response parsing, including malformed JSON, missing fields, out-of-range scores, and booleans.
- Deterministic RAG ingestion and generation, overlapping chunk coverage, prompt differences, and output preservation.
- Dense/sparse candidate union, reranking, and explicit rejection of nonfinite scores.
- Invalid method settings, malformed manifests, changed embedding dimensions, resource/config compatibility, and duplicate question IDs.
- Mocked Azure query payloads, complete upload acknowledgments, malformed embeddings, and truncated completions.
- Bounded HTTP throttling retries, retry exhaustion, nonretryable requests, ambiguous network failures, and credential-free service errors.
- Successful and failed run status, partial answer counts, and retrieval/generation error logs.

The cleanup preserves the synthetic fixture's answer CSV compared with the preceding implementation. Source evaluator prompts remain unchanged; the answer-generation prompts retain the supplementary wording.

## Checks unavailable locally

The cluster-resampling test is skipped because scientific analysis dependencies are unavailable. A prior package installation attempt failed because the package server could not be resolved. The full statistical analysis demo and live Azure/neural model calls have not been executed locally. The GitHub Actions configuration runs the offline RAG suite separately and installs analysis dependencies for the broader suite; its result has not yet been observed.

Known metric limitations remain: ordinal AC2 receives fractional physician means with integer categories, and the kappa helper returns an empty value when either rater is constant, including some cases where kappa is defined. These need validation before interpreting analysis output. See [implementation assumptions](PROVENANCE.md) and [RAG configuration notes](RAG_PIPELINE.md) for details.
