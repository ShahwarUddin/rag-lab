# rag-lab

A reproducible lab for building and evaluating retrieval-augmented generation (RAG) pipelines.

Every stage is pluggable and named in a YAML config, so a benchmark run is a config file and a command:

| Stage | Implementations (planned) |
|---|---|
| Datasets | BEIR (FiQA, SciFact) from a local cache, synthetic fixtures |
| Chunking | fixed-size, recursive, semantic |
| Embedding | bge-m3, e5-large-v2 (local), OpenAI text-embedding-3 |
| Retrieval | BM25, dense (cosine), hybrid with reciprocal rank fusion |
| Reranking | bge-reranker-v2-m3 (local) |
| Generation | OpenAI, Groq (gpt-oss-120b/20b, qwen3.8-27b), Qwen2.5-32B-Instruct-AWQ and Qwen2.5-7B-Instruct served locally with vLLM; all through the OpenAI client |
| Evaluation | recall@k, MRR, nDCG; faithfulness and answer relevance via an LLM judge (local vLLM or Groq); EM / F1; paired significance tests |
| Agentic mode | query decomposition, iterative retrieval, citation self-check, step traces |

## Status

Early development (December 2026). See `ROADMAP.md` for what exists and what is next; results will appear in `docs/results.md` as they are produced.

## Quickstart

```bash
uv sync --all-groups
uv run rag-lab version
uv run pytest
# offline smoke run of the retrieval benchmark (no models needed)
uv run rag-lab eval retrieval --config configs/retrieval_synthetic.yaml
# the real benchmark (models and datasets from the local Hugging Face cache)
uv run rag-lab eval retrieval --config configs/retrieval_fiqa.yaml
# a whole RAG experiment: retrieve, generate, judge (needs the local vLLM server named in the config)
uv run rag-lab run --config configs/rag_scifact_smoke.yaml
```

## Demo app

```bash
uv run streamlit run apps/demo.py
```

Pick any experiment config under `configs/` (`rag_*.yaml`), a retriever, a generator and plain or agent mode, then ask a dataset query or your own question. The page shows the answer with the verdict of the citation check, the passages it was generated from (cited, rejected and relevant passages are marked; relevance from the qrels is shown only for dataset queries) and the agent trace with tokens and latency per step. The generators in the configs are local vLLM servers; start the ones the config names first (commands in each config's header). `RAG_LAB_DEMO_CONFIGS` points the app at another folder of configs. All logic lives in `rag_lab.demo`; `apps/demo.py` only draws it.

## License

MIT
