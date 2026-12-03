# Implementation provenance and analysis assumptions

The source project is `llm_multi_dims_eval`.

| New module | Source | Changes |
| --- | --- | --- |
| prompts.py | evaluation_ris_code/multi_dim_llm_eval.py | Prompt builders and base system prompt extracted unchanged; removed unused imports and server paths |
| agreement.py | evaluation_ris_code/llm_human_agreement.ipynb | Functions extracted from final question-cluster bootstrap analysis cell; dependencies made explicit |
| cli.py | New integration of extracted functions | Long-form inputs, explicit physician mean, validation, CSV outputs |
| evaluate.py | New runner around extracted prompts | Explicit model/host/temperature, validated JSON, separate raw logs per dimension |
| rag/ | Supplementary Section S1 and Table S1 | New reconstruction of documented generation methods; original generation source unavailable |
| synthetic.py | New | Fictional text and seeded simulated ratings; reads no source data |

The original notebook's Gwet calculation passes physician means directly to irrCAC with ordinal weights and categories [1,2,3,4,5]. This behavior is preserved, including its handling of fractional physician means. It needs methodological verification before claiming exact reproduction: category handling for fractional means may affect estimates. No new rounding rule is introduced. The source helper returns NaN if a statistic fails. Missing AC2 output must be investigated, not interpreted as zero. Bootstrap helper discards failed draws; confidence intervals can be unstable with many failed draws.

Question-level resampling retains all configurations together and uses percentile 95% intervals (default 1,000 replicates, seed 2026). Ordinal AC2, within-one-point agreement, Spearman correlation, ICC(2,1), and binary Gwet agreement have bootstrap intervals. Other binary metrics are point estimates. Mean physician scores are the reference for acceptability (>=4). No LLM consensus, physician inter-rater analysis, hypothesis testing, adjudicated safety agreement, or full manuscript figure pipeline is implemented in this release.

The synthetic rankings are random permutations. Synthetic text describes invented conditions and must not be used as medical information. Readability statistics merely exercise the code.

Local validation: see VALIDATION.md. No claim of full statistical equivalence to the original manuscript tables is made.

The RAG reconstruction and its distinct offline and live paths are described in [RAG_PIPELINE.md](RAG_PIPELINE.md). No original medical documents or credentials were copied into the repository.

## Research context

The evaluation prompts and agreement functions were organized from work for **Evaluating LLM-Based Evaluators for Reference-Free, Multi-Dimensional Assessment of Generated Medical Answers with Physician Validation**. The repository contains synthetic examples rather than original study inputs; these examples cannot reproduce the reported numerical findings. Original-data access is described separately in the manuscript's Data Availability statement.

The [related rare-disease evaluation repository](https://github.com/Min-Zhao/llm-eval-rare-disease) informed the initial repository organization. Software citation metadata is available in [CITATION.cff](../CITATION.cff).
