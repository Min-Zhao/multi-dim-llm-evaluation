# Multi-dimensional LLM evaluation

Code companion for **Evaluating LLM-Based Evaluators for Reference-Free, Multi-Dimensional Assessment of Generated Medical Answers with Physician Validation**.

This repository organizes the reference-free evaluator rubrics and agreement analyses used in the CLA question-answering study, and includes an answer-generation RAG implementation reconstructed from the supplementary methods. It includes completely synthetic data for demonstrating the workflow. **Bundled data and outputs cannot reproduce the manuscript's numerical findings.** No original questions, generated medical answers, physician comments, or manuscript files are included.

## Overview

Included components:

- Full reference-free accuracy, completeness, relevance, safety, and ranking prompt templates.
- Optional live scoring through a user-supplied Ollama model.
- Physician-reference agreement analysis and question-level bootstrap intervals.
- Answer-generation RAG code reconstructed from the supplementary methods, with offline mock and optional Azure backends.
- Seeded synthetic questions, answers, and ratings for running the example without study records.

The public companion-repository format follows [llm-eval-rare-disease](https://github.com/Min-Zhao/llm-eval-rare-disease), with documented code, prompt templates, and synthetic example inputs.

## Answer-generation RAG pipeline

The repository includes ingestion, chunking, dense/sparse retrieval, candidate deduplication, cross-encoder reranking, and the three answer-generation prompts. The Azure path follows the documented pipeline. Method settings are validated in one configuration object; ingestion, retrieval, model adapters, and run logging are separate modules. An offline mock path runs with only Python:

```bash
PYTHONPATH=src python3 -m cla_eval.rag demo
```

This produces standalone, domain-restricted, and domain-augmented mock answers plus retrieval and generation logs. See [RAG pipeline instructions and methods mapping](docs/RAG_PIPELINE.md) for live Azure setup, dependencies, and settings that require confirmation. This is a reconstructed implementation; the original generation source was not found locally.

## Quick start

Requires Python 3.10 or newer. Clone the public repository, then run:

```bash
git clone https://github.com/Min-Zhao/multi-dim-llm-evaluation.git
cd multi-dim-llm-evaluation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cla-eval demo --data outputs/example_inputs --output outputs/example_analysis --bootstrap 10
python -m unittest discover -s tests -v
```

The demo regenerates 152 fictional questions with three answers each, five simulated LLM evaluators, and three simulated physician reviewers for a 15-question subset. Names label simulated raters; no model is called. All text and ratings are created independently of the research dataset. The command above uses 10 bootstrap draws for a smoke run and writes newly generated inputs under `outputs/example_inputs/`. For the documented analysis setting, use `--bootstrap 1000` with an appropriate output location.

Example outputs under `outputs/example_analysis/`: score summaries; ordinal and binary agreement; question-cluster bootstrap confidence intervals; answer length and readability; safety flag counts; and best-rank proportions. Undefined metrics appear as empty CSV cells.

## Example data and study-data availability

All files under [`data/synthetic/`](data/synthetic/README.md) are example fixtures. The analysis example contains 456 fictional answers, 2,280 simulated LLM ratings, and 135 simulated physician ratings. The separate RAG example contains three fictional source documents and three questions. No live model is called by either demo.

To analyze the bundled ratings without regenerating them:

```bash
cla-eval analyze --data data/synthetic --output outputs/bundled_example --bootstrap 10
```

Use these files to inspect the schema and exercise the software. Their scores, rankings, prevalence, and generated summaries do not represent observed study performance. Original study-data access is addressed separately in the manuscript's Data Availability statement.

The repository is a code companion with a runnable synthetic example. It does not currently reproduce every manuscript table or figure. Known statistical limitations, including ordinal AC2 handling of fractional physician means, are recorded in [provenance](docs/PROVENANCE.md) and [validation](docs/VALIDATION.md).

## Repository contents

| Path | Purpose |
| --- | --- |
| `src/cla_eval/rag/` | RAG generation, backend adapters, and generation prompts |
| `configs/rag.json` | Reported retrieval settings and explicit unknowns |
| `data/synthetic/rag_documents/` | Fictional retrieval documents |
| `src/cla_eval/prompts.py` | Original accuracy, completeness, relevance, safety, and ranking rubrics |
| `src/cla_eval/evaluate.py` | Optional live dimension scoring with raw JSONL response logs |
| `src/cla_eval/agreement.py` | Extracted study agreement and cluster-bootstrap functions |
| `src/cla_eval/cli.py` | Standalone analysis entry point |
| `src/cla_eval/synthetic.py` | Seeded fictional-data generator |
| `data/synthetic/` | Demonstration inputs |
| `docs/` | Schema, provenance, and publication instructions |
| `tests/` | Synthetic integrity, parser, and resampling checks |

## Optional live scoring

With an Ollama server running and an appropriate model already installed:

```bash
python -m cla_eval.evaluate --model YOUR_INSTALLED_MODEL --output outputs/live.jsonl
```

This makes four separate calls per answer at temperature 0. Responses, validation failures, and network errors are logged per dimension; failures are never converted to scores. The ranking prompt is provided for transparency but the live runner does not execute rankings. Live JSONL logs require deliberate review and conversion to the ratings schema before analysis. Live scoring is optional and is not needed for the synthetic demo.

## Analyze other data

```bash
cla-eval analyze --data data/private --output outputs/private --bootstrap 1000
```

Prepare `answers.csv` and `ratings.csv` using [the schema](docs/DATA_SCHEMA.md). Original inputs are not bundled. See [provenance and limitations](docs/PROVENANCE.md) before interpreting results. The demonstration is an organized code companion, not a validated reproduction of every manuscript table or figure.

## Development checks

Run the dependency-free RAG tests from the repository root:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_rag*.py' -v
```

With all analysis dependencies installed, run the full suite with `python -m unittest discover -s tests -v`. After installation, `cla-rag` is also available as an alternative to `python -m cla_eval.rag`.

## Citation

For this study, cite **Evaluating LLM-Based Evaluators for Reference-Free, Multi-Dimensional Assessment of Generated Medical Answers with Physician Validation**. Publication details are pending.

Software citation metadata is provided in [CITATION.cff](CITATION.cff). Cite the exact software version used. Add the DOI of an archived release when available.

## License

The code and independently generated synthetic fixtures are distributed under the [MIT License](LICENSE), following the reference repository's licensing approach. External packages, model checkpoints, and any separately supplied documents or study data retain their own licenses and access terms.

See [release instructions and suggested code-availability wording](docs/RELEASE.md) before publishing.
