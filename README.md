# rag-lab

A reproducible lab for building and evaluating retrieval-augmented generation (RAG) pipelines.

Every stage is pluggable and named in a YAML config, so a benchmark run is a config file and a command:

| Stage | Implementations (planned) |
|---|---|
| Datasets | BEIR (FiQA, SciFact) from a local cache, synthetic fixtures |
| Chunking | fixed-size, recursive, semantic |
| Embedding | bge-m3, e5-large-v2 (local), OpenAI text-embedding-3 |
| Retrieval | BM25, dense (cosine), hybrid with reciprocal rank fusion |
| Reranking | bge-reranker-v2-m3 (local), Cohere |
| Generation | Anthropic, OpenAI, any OpenAI-compatible local endpoint (vLLM) |
| Evaluation | recall@k, MRR, nDCG; faithfulness and answer relevance via an LLM judge; EM / F1 |
| Agentic mode | query decomposition, iterative retrieval, citation self-check, step traces |

## Status

Early development (December 2026). See `ROADMAP.md` for what exists and what is next; results will appear in `docs/results.md` as they are produced.

## Quickstart

```bash
uv sync --all-groups
uv run rag-lab version
uv run pytest
```

## License

MIT
