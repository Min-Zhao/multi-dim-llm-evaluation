# Answer-generation RAG pipeline

This is a new implementation reconstructed from **Supplementary Section S1 and Table S1** in `revised_supplementary_materials_11292026.docx`. The available local RAG files contained answer evaluation code, not the original Azure/Databricks generation implementation. The code here must not be described as recovered original pipeline code or an exact numerical reproduction.

## Methods mapping

| Stage | Supplementary method | Included implementation |
| --- | --- | --- |
| Corpus | 85 physician-curated CLA documents | Three fictional TXT documents; private corpus supplied separately |
| Extraction | Documents imported via Azure Databricks | Local UTF-8 TXT/MD, text PDF, or DOCX paragraph/table extraction; no Databricks infrastructure or OCR |
| Chunking | Recursive Character Text Splitter, 1,500 characters, overlap 150 | `RecursiveCharacterTextSplitter` in live mode; simple character windows in dependency-free demo |
| Dense embedding | text-embedding-ada-002 | Azure embedding deployment supplied through environment |
| Dense retrieval | Azure AI Search approximate nearest neighbors, cosine, top 15 | HNSW cosine vector index and vector-only query, top 15 |
| Sparse embedding | SPLADE | Masked-language-model SPLADE max pooling with explicit checkpoint/revision |
| Sparse retrieval | Cosine similarity, top 15 | Local cosine search across stored sparse vectors |
| Candidate merge | Combine results and remove duplicates | Union by stable chunk ID |
| Reranking | cross-encoder/ms-marco-MiniLM-L12-v2 | Sentence Transformers CrossEncoder, highest five scores |
| Generation | GPT-4 0125-preview | User-supplied Azure chat deployment, three prompting conditions |

Source chunk IDs are hashes of relative source path, text offset, and content. Dense and sparse candidates are deduplicated by chunk ID. Retrieved chunks are shared between both RAG prompting conditions; standalone GPT-4 receives only the original question. Prompt wording is transcribed from Table S1; context packaging and message formatting are implementation choices.

## Code organization

| Module | Responsibility |
| --- | --- |
| `config.py` | Immutable, validated method settings and environment-based Azure settings |
| `documents.py` | Extraction, chunking, and source IDs |
| `backends.py` | Backend interface, vector utilities, and offline test doubles |
| `azure.py` | Azure operations and lazily loaded neural model adapters |
| `transport.py` | Bounded HTTP retries and sanitized service errors |
| `retrieval.py` | Candidate union, score validation, reranking, and context assembly |
| `storage.py` | Validated, versioned index manifests and JSON persistence |
| `pipeline.py` | Index building, answer generation, and run lifecycle logging |
| `prompts.py` | Published answer-generation prompt wording |
| `__main__.py` | Command-specific CLI options and user-facing errors |

Prompt wording, retrieval cutoffs, and the three generation conditions are preserved. Configuration rejects invalid types, unknown fields, and nonfinite values. The CLI loads generation settings from the index manifest; a conflicting `--config` option is rejected. Backend, method settings, embedding dimensions, and Azure resource identity are checked before retrieval.

## Run the offline example

From the repository root, with no external packages, accounts, or model downloads:

```bash
PYTHONPATH=src python3 -m cla_eval.rag demo
```

The demo uses deterministic hashed word-count vectors for its dense test double, word counts for its sparse test double, lexical cosine for its reranker, and explicitly labeled mock answers made from retrieved excerpts. **It does not execute Azure, ada-002, SPLADE, a cross-encoder, or GPT-4.** Its purpose is to exercise file ingestion, candidate merging, context assembly, prompt differences, and output contracts.

Default outputs are ignored by Git:

| Output | Contents |
| --- | --- |
| `outputs/rag_index.json` | Chunks and test vectors, with backend and config |
| `outputs/rag_demo/answers.csv` | Nine mock answers, using the evaluator's five-column input schema |
| `outputs/rag_demo/retrieval.jsonl` | Dense/sparse hits, candidate union, and final context chunks per question |
| `outputs/rag_demo/generation.jsonl` | Exact messages, completion status, and answer for each condition |
| `outputs/rag_demo/run_metadata.json` | Configuration, backend/resource identity, input hashes, runtime versions, completion status, and answer counts |

For a second run, supply new locations: `--index outputs/rag_index2.json --output outputs/rag_demo2`. An output directory must be new, and existing results are not overwritten. Index manifests are versioned; indexes created before this cleanup must be rebuilt using new output paths. The three-question fixture demonstrates generation only; the evaluation analysis demo separately includes synthetic ratings for 152 questions. The original evaluation runner can consume the generated `answers.csv`, but live scores still require conversion to the analysis ratings schema.

## Run with Azure and neural models

Install the optional dependencies:

```bash
python -m pip install -e '.[rag]'
```

Copy `configs/rag.json` to a private configuration file, then explicitly set:

- `splade_model`: the actual SPLADE masked-language-model checkpoint.
- `splade_revision`: a model revision, preferably a commit hash.
- `temperature`: the original generation value if available, otherwise a clearly documented new value.
- `reranker_revision`: preferably a model commit hash for reproducibility.

The supplement reports neither the exact SPLADE checkpoint/revision nor generation temperature. `splade_max_tokens=512` is an implementation default, not a reported study setting. Recursive splitter separator defaults, PDF/DOCX extraction behavior, HNSW defaults, API versions, and context formatting likewise need confirmation against the original deployment before asserting equivalence. The configured API versions are interface choices for this implementation, not recovered historical settings.

Export the variables listed in `.env.example` into your shell. That file is a template and is not automatically loaded. The embedding and chat variables are **Azure deployment names**, not model-family identifiers. Deployment naming cannot verify the underlying model: confirm it separately. GPT-4 0125-preview may not be available in your environment; a substitute model is a new experiment.

```bash
PYTHONPATH=src python3 -m cla_eval.rag build --backend azure \
  --config data/private/rag_config.json \
  --documents data/private/documents \
  --index outputs/private_rag_index.json

PYTHONPATH=src python3 -m cla_eval.rag generate --backend azure \
  --index outputs/private_rag_index.json \
  --questions data/private/questions.csv \
  --output outputs/private_generation
```

The questions file requires unique `question_id` and nonempty `question` columns. Index creation and document upload occur only during explicit live `build`. Use a fresh `AZURE_SEARCH_INDEX` name: creation rejects an existing index. A failed build can leave a partially populated remote index; use a fresh index or inspect and clean up the failed index yourself before retrying. These commands do not provision Azure resources, manage secrets, configure HIPAA compliance, or migrate Databricks storage. They use an already provisioned Azure OpenAI resource and Azure AI Search service.

The local index file stores the vectors and chunk records needed to match remote dense results. Keep the remote index and local manifest together. Generation uses the stored configuration and checks the method configuration, backend, search endpoint, index name, Azure OpenAI endpoint, and embedding deployment. The actual chat deployment name is recorded in run metadata. The live path does not silently substitute the demo if a dependency, credential, or model call fails. Interrupted runs leave partial logs and no automatic resume. Metadata records `running`, `completed`, or `failed`, together with expected and written answer counts. Generation failures and retrieval failures are logged separately; no scores or answers are invented for failed calls.

The JSON HTTP client has a 60-second request timeout and up to three retries for HTTP 429, 502, 503, and 504, using numeric `Retry-After` or exponential delays capped at 30 seconds. Index creation is not retried. Ambiguous network failures are not automatically repeated. Server error bodies and keys are excluded from service exception text. Azure upload results must acknowledge every expected chunk ID; an empty result list is an error.

Neural checkpoints load when first used. DOCX extraction includes paragraphs and table cells, with tables appended after the paragraphs; it does not preserve the original page layout.

## Validation and limits

The offline end-to-end test checks deterministic outputs, valid three-condition schemas, and candidate deduplication. A controlled retrieval test verifies that dense and sparse retrieval each contribute candidates and that reranking determines the final context. Adapter tests inspect Azure vector query payloads and failed-upload handling without making network calls. Error tests verify that a failed generation is logged and produces no fabricated answer.

Live Azure calls, neural model downloads, true SPLADE pooling, recursive splitting, and real GPT-4 generation have not been executed in this environment. Original corpus files and original model outputs are not included. Historical environment lockfiles, original extraction behavior, and Azure deployment details were not recovered.

## API references

- [Azure AI Search: vector queries](https://learn.microsoft.com/en-us/azure/search/vector-search-how-to-query)
- [Azure AI Search: create index REST reference, 2024-07-01](https://learn.microsoft.com/en-us/rest/api/searchservice/indexes/create?view=rest-searchservice-2024-07-01)
- [Azure AI Search: search documents REST reference, 2024-07-01](https://learn.microsoft.com/en-us/rest/api/searchservice/documents/search-post?view=rest-searchservice-2024-07-01)
- [Azure OpenAI REST API reference](https://learn.microsoft.com/en-us/azure/foundry/openai/reference)
