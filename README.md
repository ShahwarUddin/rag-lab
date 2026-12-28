# rag-lab

A reproducible lab for building and evaluating retrieval-augmented generation (RAG) pipelines.

Every stage is pluggable and named in a YAML config, so a benchmark run is a config file and a command:

| Stage | Implementations | Module |
|---|---|---|
| Datasets | BEIR FiQA and SciFact from the local Hugging Face cache, a six-document synthetic set for tests | `rag_lab.datasets` |
| Chunking | fixed-size and recursive (paragraph > sentence > fixed), tokens or characters, document titles prepended | `rag_lab.chunking` |
| Embedding | bge-m3 and e5-large-v2 (local, GPU when available), OpenAI text-embedding-3, a model-free hashing embedder; disk cache keyed by model and text | `rag_lab.embedding` |
| Retrieval | BM25 (own implementation), dense cosine index, hybrid with weighted reciprocal rank fusion | `rag_lab.index` |
| Reranking | bge-reranker-v2-m3 cross-encoder (local), a model-free overlap reranker, optional fusion with the first-stage rank | `rag_lab.rerank` |
| Generation | one OpenAI-compatible generator for OpenAI, Groq and local vLLM (Qwen2.5-32B-Instruct-AWQ, Qwen2.5-7B-Instruct); versioned prompts with citation markers | `rag_lab.generate` |
| Evaluation | recall@k, MRR@k, nDCG@k; LLM-judge faithfulness and relevance (versioned prompts); exact match, token F1; abstention and citation rates; paired bootstrap / randomization tests | `rag_lab.eval` |
| Experiments | one YAML file per experiment, runs cached by config hash and request content, JSON and markdown reports | `rag_lab.experiment` |
| Agentic mode | query decomposition, iterative retrieve-read loop with a stopping rule, citation self-check, JSONL step traces | `rag_lab.agent` |

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline, once per corpus"]
        D[BEIR dataset<br/>local HF cache] --> C[Chunker]
        C --> E[Embedder<br/>bge-m3 / e5]
        C --> B[BM25 index]
        E --> V[Dense index]
    end
    subgraph query["Per question"]
        Q[Question] --> R{{Retriever}}
        B --> R
        V --> R
        R -->|RRF hybrid| RR[Reranker<br/>bge-reranker-v2-m3]
        RR --> G[Generator<br/>vLLM / Groq / OpenAI]
        G --> A[Answer with citations]
    end
    subgraph agent["Agent mode"]
        Q --> P[Decompose] --> R
        RR --> DEC[Decide: enough evidence?]
        DEC -->|follow-up query| R
        DEC -->|yes| G
        A --> VER[Verify citations]
    end
    A --> J[Judge and metrics<br/>faithfulness, relevance,<br/>nDCG, abstention]
    VER --> T[(Trace JSONL)]
    J --> O[(runs/: JSON + markdown)]
```

Each box is a small protocol in `src/rag_lab/<stage>/base.py` with implementations beside it and a registry, so configs refer to implementations by name.

## Status

The retrieval, reranking, generation, evaluation and agent stages are implemented and benchmarked (December 2026). `ROADMAP.md` tracks what exists and what is next. `docs/results.md` records every experiment, including the negative results, with configs to reproduce them. `docs/agent.md` describes the agent loop.

## Limitations

- **Two English BEIR datasets only.** FiQA (financial questions) and SciFact (scientific claims) are the test bed. Nothing has been measured on other domains or on a private document set yet.
- **The faithfulness judge cannot rank generators.** Checked against 100 hand-labelled SciFact answers, both judge prompts score Qwen2.5-32B and Qwen2.5-7B within 2 points of each other, although by hand they differ by 16. Generator faithfulness is therefore not reported as a headline number.
- **SciFact abstentions are not scored for correctness.** A third or more of SciFact claims end in "I don't know" (33-41% across the end-to-end pipelines). BEIR drops the original claim labels, so the honest abstentions (on "not enough info" claims) cannot be told apart from missed answers.
- **The agent costs more than it gains so far.** In the first comparison (BM25 top 5, Qwen2.5-32B, 100 SciFact and 100 FiQA questions), the agent loop did not significantly improve the evidence hit rate or the abstention rate, at about 2.3x the tokens and 4x the latency of the plain pipeline.
- **Benchmark latency columns include queueing.** The end-to-end benchmarks shared one GPU between the generators and the judge. Unloaded, one query at a time, every pipeline answers in about 1-2 s (`docs/results.md`); the agent's unloaded cost is not measured on `main` yet.
- **Local inference assumes one large GPU.** Generators and the judge run on vLLM servers that are started separately; hosted providers (Groq, OpenAI) need keys in `.env` and are skipped when a key is missing.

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

Pick any experiment config under `configs/` (`rag_*.yaml`), a retriever, a generator and plain or agent mode, then ask a dataset query or your own question. The page shows the answer with the verdict of the citation check (citations the check rejects are removed from the answer; the draft stays viewable), the passages it was generated from (cited, rejected and relevant passages are marked; relevance from the qrels is shown only for dataset queries) and the agent trace with tokens and latency per step. The generators in the configs are local vLLM servers; start the ones the config names first (commands in each config's header). `RAG_LAB_DEMO_CONFIGS` points the app at another folder of configs. All logic lives in `rag_lab.demo`; `apps/demo.py` only draws it.

## License

MIT
