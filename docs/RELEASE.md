# Publishing this code companion

## Release scope

This repository follows the public companion-code pattern used by [llm-eval-rare-disease](https://github.com/Min-Zhao/llm-eval-rare-disease): code, full prompt templates, installation instructions, synthetic example inputs, citation information, and an MIT license. It is a separate software project for the multidimensional evaluator study. Do not copy the reference repository's paper citation, data-availability claims, or results into this release.

Synthetic examples are sufficient to demonstrate how to run the code. They do not replace access to the study records underlying published results. Keep the manuscript's original-data availability statement separate and accurate.

## Before public release

1. Check the code, provenance, input schema, and final manuscript methods for consistency. Resolve the statistical issues recorded in the validation/provenance documentation before relying on the analysis output.
2. Review the included MIT license and author metadata for consistency with contributor and institutional ownership. External dependencies and model/data assets retain their own terms.
3. Run the tests and analysis example in a fresh environment with all analysis dependencies. Confirm the GitHub Actions jobs succeed. The offline mock tests do not validate live Azure inference or manuscript numerical reproduction.
4. The public destination is [Min-Zhao/multi-dim-llm-evaluation](https://github.com/Min-Zhao/multi-dim-llm-evaluation). To push subsequent local commits:

```bash
git remote set-url origin https://github.com/Min-Zhao/multi-dim-llm-evaluation.git
git push -u origin main
```

5. Verify that the published repository is accessible without signing in. The repository URL is included in `CITATION.cff`; use the same URL in the manuscript. Finalize the paper citation when available; do not invent publication details.
6. Create a versioned release matching `pyproject.toml` and `CITATION.cff`. Preferably archive the release with a DOI and add that DOI to the software citation metadata.
7. Check the manuscript's Data Availability statement and dataset citations against the actual archived study inputs. If AI assisted code preparation, check the journal's disclosure requirements for the manuscript and cover letter.

## Suggested code-availability statement

After verifying public access, use this wording:

> Evaluation prompts, analysis code, and an answer-generation RAG implementation reconstructed from the documented methods are available at [https://github.com/Min-Zhao/multi-dim-llm-evaluation](https://github.com/Min-Zhao/multi-dim-llm-evaluation). The repository includes independently generated synthetic example questions, answers, and ratings to demonstrate software use. These examples do not reproduce the study findings. Availability of the original study data is described separately in the Data Availability statement.

State the released version or archived DOI alongside the URL when available. Do not describe the reconstructed RAG code as the original generation implementation or claim that all manuscript tables and figures can be reproduced by this release.

## Journal guidance

[JAMIA Open's author instructions](https://academic.oup.com/jamiaopen/pages/general_instructions) encourage public code for Research and Applications articles and require a public code-repository link for Application Notes. They require a Data Availability statement and address repeatability using archived data. A synthetic example demonstrates software use; article-level data compliance needs a separate check against the actual manuscript and study-data archive.
