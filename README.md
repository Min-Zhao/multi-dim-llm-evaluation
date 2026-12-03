# Multi-dimensional LLM evaluation

Python tools for scoring and analyzing LLM-generated answers across accuracy, completeness, relevance, and safety. Includes evaluator prompts, physician-reference agreement metrics, question-level bootstrap intervals, and an optional RAG pipeline.

This study evaluates LLMs as reference-free assessors of answers to patient questions about complex lymphatic anomalies (CLAs). It examines accuracy, completeness, relevance, safety, and overall answer rankings, with physician assessments used to validate the automated evaluations. The aim is to characterize agreement with physicians and identify strengths and limitations of LLM-based evaluation in a rare-disease question-answering setting.

## Features

- Reference-free scoring and ranking prompt templates.
- Live dimension scoring through Ollama, with raw JSONL response logs.
- Score summaries, ordinal and binary agreement, readability metrics, safety flag counts, and ranking proportions.
- Dense/sparse retrieval, cross-encoder reranking, and three answer-generation modes.
- Deterministic synthetic inputs and an offline RAG demo.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Min-Zhao/multi-dim-llm-evaluation.git
cd multi-dim-llm-evaluation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Quick start

Generate synthetic inputs and run the analysis:

```bash
cla-eval demo --data outputs/example_inputs --output outputs/example_analysis --bootstrap 10
```

The example generates 152 fictional questions with three answers each, five simulated evaluators, and three simulated physician reviewers for a 15-question subset. It runs locally without model calls. Use `--bootstrap 1000` for more bootstrap draws.

Results are written under `outputs/example_analysis/`:

| File | Contents |
| --- | --- |
| `score_summary.csv` | Score means, standard deviations, and counts |
| `agreement.csv` | Agreement estimates and bootstrap intervals |
| `answer_characteristics.csv` | Word counts and readability summaries |
| `paired_safety_flags.csv` | Evaluator and physician-reference flags |
| `safety_contingency.csv`, `safety_flags.csv` | Safety counts and proportions |
| `best_rank_proportion.csv` | Best-ranked answer proportions |
| `run_metadata.json` | Seed, bootstrap count, and input counts |

Undefined metrics are written as empty CSV cells. See [validation and known limitations](docs/VALIDATION.md) for metric caveats.

## Usage

### Analyze existing ratings

```bash
cla-eval analyze --data data/synthetic --output outputs/bundled_example --bootstrap 10
```

For your own inputs, provide `answers.csv` and `ratings.csv` using the [input schema](docs/DATA_SCHEMA.md):

```bash
cla-eval analyze --data data/private --output outputs/private --bootstrap 1000
```

### Score answers with Ollama

Start an Ollama server and install the model you want to use, then run:

```bash
python -m cla_eval.evaluate \
  --input data/synthetic/answers.csv \
  --model YOUR_INSTALLED_MODEL \
  --output outputs/live.jsonl
```

The runner makes four calls per answer at temperature 0 and logs results and errors per dimension. Review and convert the JSONL results to the ratings schema before analysis. Ranking templates are included; the live runner executes dimension scoring only.

### Run the RAG demo

The offline retrieval and generation demo requires only Python:

```bash
PYTHONPATH=src python3 -m cla_eval.rag demo
```

It produces nine labeled mock answers plus retrieval and generation logs. For another run, use new `--index` and `--output` paths. See the [RAG guide](docs/RAG_PIPELINE.md) for configuration, Azure setup, and optional neural dependencies.

## Example data

[`data/synthetic/`](data/synthetic/README.md) contains fictional questions, answers, simulated ratings, and retrieval documents. The analysis and RAG fixtures are separate examples. Their values illustrate software behavior and do not represent measured model performance.

## Project structure

```text
src/cla_eval/
  cli.py          Analysis commands
  agreement.py    Agreement metrics and cluster bootstrap
  evaluate.py     Ollama scoring runner
  prompts.py      Evaluation prompt templates
  synthetic.py    Seeded example-data generator
  rag/            Ingestion, retrieval, reranking, and generation
configs/          RAG configuration
data/            Synthetic example inputs
docs/            Input schema, pipeline guide, and implementation notes
tests/           Unit and workflow tests
```

## Development

Run the full suite after installing the package:

```bash
python -m unittest discover -s tests -v
```

Run the dependency-free RAG tests without installing the package:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_rag*.py' -v
```

See [release instructions](docs/RELEASE.md) for maintainer tasks and [implementation provenance](docs/PROVENANCE.md) for source history and analysis assumptions.

## License

[MIT](LICENSE). External packages, model checkpoints, and separately supplied data retain their own terms.
