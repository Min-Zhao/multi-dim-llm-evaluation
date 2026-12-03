# Release workflow

## Validation

From a fresh environment, install the package and run:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
cla-eval demo --data outputs/release_inputs --output outputs/release_analysis --bootstrap 10
PYTHONPATH=src python -m cla_eval.rag demo --index outputs/release_index.json --output outputs/release_rag
```

Use fresh output paths for the RAG demo. Check [known limitations](VALIDATION.md) and confirm both GitHub Actions jobs pass. Live Azure and neural inference require separate validation.

## Versioning

1. Update the version in `pyproject.toml` and `CITATION.cff` together.
2. Review dependency ranges, CLI examples, and the input schema.
3. Check that tracked data are the intended synthetic fixtures and that credentials and private inputs are excluded.
4. Commit the release changes and push `main` to [Min-Zhao/multi-dim-llm-evaluation](https://github.com/Min-Zhao/multi-dim-llm-evaluation).
5. Create a Git tag and GitHub release matching the package version. Summarize changes and known limitations in the release notes.
6. If archiving the release with a DOI, add the identifier to `CITATION.cff`.

The default remote is `origin`. With GitHub authentication configured:

```bash
git push origin main
```

See [provenance](PROVENANCE.md) for source history and research context.
