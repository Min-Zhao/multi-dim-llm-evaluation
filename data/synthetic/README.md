# Synthetic demonstration inputs

The analysis fixtures are generated with seed 2026. Questions concern fictional conditions, and ratings are simulated. These files exercise the software and illustrate its input schema.

| Input | Contents |
| --- | --- |
| `answers.csv` | 152 fictional questions, three answer configurations each: 456 answers |
| `ratings.csv` | 2,280 simulated LLM ratings and 135 simulated physician ratings; three score dimensions, a safety flag, and a ranking |
| `rag_questions.csv` | Three fictional questions for the separate RAG demonstration |
| `rag_documents/` | Three fictional source documents for offline retrieval |

Evaluator names identify simulated raters. Neither demonstration makes live model calls. The analysis fixtures and RAG fixtures are separate examples; their question IDs must not be used to join them.

Analyze the bundled answers and ratings after installing the package:

```bash
cla-eval analyze --data data/synthetic --output outputs/bundled_example --bootstrap 10
```

Generate a fresh copy of the analysis fixtures without external dependencies:

```bash
PYTHONPATH=src python3 -m cla_eval.synthetic --data outputs/example_inputs --seed 2026
```

This generator writes `answers.csv` and `ratings.csv`; it does not regenerate the hand-authored RAG documents or questions. To regenerate the checked-in analysis fixtures deliberately, use `--data data/synthetic`.

See [the input schema](../../docs/DATA_SCHEMA.md) for column definitions and [the RAG instructions](../../docs/RAG_PIPELINE.md) for the separate retrieval example.

The fixtures are synthetic examples; their scores and outputs do not represent measured evaluator or physician performance.
