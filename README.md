# rag-lab

A reproducible lab for building and evaluating retrieval-augmented generation (RAG) pipelines.

Every stage is pluggable and named in a YAML config, so a benchmark run is a config file and a command:

| Stage | Implementations | Module |
|---|---|---|
| Datasets | BEIR FiQA and SciFact from the local Hugging Face cache, a six-document synthetic set for tests | `rag_lab.datasets` |
| Chunking | fixed-size and recursive (paragraph > sentence > fixed), tokens or characters, document titles prepended; a semantic chunker (bge-m3 sentence similarity), kept as a negative result | `rag_lab.chunking` |
| Embedding | bge-m3 and e5-large-v2 (local, GPU when available), OpenAI text-embedding-3, a model-free hashing embedder; disk cache keyed by model and text | `rag_lab.embedding` |
| Retrieval | BM25 (own implementation), dense cosine index, hybrid with weighted reciprocal rank fusion | `rag_lab.index` |
| Reranking | bge-reranker-v2-m3 cross-encoder (local), a model-free overlap reranker, optional fusion with the first-stage rank | `rag_lab.rerank` |
| Generation | one OpenAI-compatible generator for OpenAI, Groq and local vLLM (Qwen2.5-32B-Instruct-AWQ, Qwen2.5-7B-Instruct); versioned prompts with citation markers | `rag_lab.generate` |
| Evaluation | recall@k, MRR@k, nDCG@k; LLM-judge faithfulness and relevance (versioned prompts); exact match, token F1; abstention and citation rates; SciFact verdict accuracy against the original claim labels; paired bootstrap / randomization tests | `rag_lab.eval` |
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

The retrieval, reranking, generation, evaluation and agent stages are implemented and benchmarked; `v0.1.0` (December 2026) is the first release, described in `CHANGELOG.md`. `ROADMAP.md` tracks what exists and lists the open ideas under "Post v0.1". `docs/results.md` records every experiment, including the negative results, with configs to reproduce them. `docs/agent.md` describes the agent loop.

## Results

All numbers are on BEIR test splits, from runs reproducible with the configs under `configs/`; details, significance tests and the negative results are in `docs/results.md`. A few side analyses there (unloaded latency, judge variants, the agent's evidence-pool sweep) used scratch scripts that are not part of the repository; the docs say so where it applies.

**Retrieval** (nDCG@10, full test sets):

| retriever | FiQA | SciFact |
|---|---:|---:|
| BM25 | 0.232 | 0.662 |
| e5-large-v2 | 0.411 | 0.722 |
| BM25 + e5-large-v2, tuned RRF | 0.436 | 0.732 |
| cross-encoder rerank of 256-token chunks, fused with the first stage (e5 on FiQA, the hybrid on SciFact) | **0.473** | **0.756** |

**End to end** (100 test questions per dataset, top 5 chunks, local vLLM, answer prompt `v2`). On SciFact the answer is scored against the original SUPPORT / CONTRADICT / NOT ENOUGH INFO labels: an abstention is a correct "not enough info" verdict when the claim is unlabelled in the corpus, so no judge is involved. On FiQA there are no such labels; the table shows the answer rate and the judged relevance of the answers given (Qwen2.5-32B judge, 1-5 rescaled to 0-1).

| SciFact pipeline | generator | verdict accuracy | abstained | wrong abstentions |
|---|---|---:|---:|---:|
| BM25 | Qwen2.5-32B | 0.78 | 41% | 13 |
| BM25 + e5 hybrid | Qwen2.5-32B | 0.85 | 33% | 7 |
| BM25 + e5 hybrid, reranked | Qwen2.5-32B | 0.86 | 35% | 7 |
| BM25, reranked | Qwen2.5-32B | **0.87** | 34% | 5 |
| BM25 + e5 hybrid, reranked | Qwen2.5-7B | 0.73 | 34% | 10 |

| FiQA pipeline | generator | answered | relevance (answered) |
|---|---|---:|---:|
| BM25 | Qwen2.5-32B | 57% | 0.72 |
| BM25 + e5 hybrid | Qwen2.5-32B | 66% | 0.77 |
| e5, reranked | Qwen2.5-32B | 69% | 0.77 |
| BM25 + e5 hybrid | Qwen2.5-7B | 92% | 0.70 |
| e5, reranked | Qwen2.5-7B | 93% | 0.68 |

In short:

- Dense and hybrid retrieval beat BM25 clearly on FiQA, and the fused cross-encoder adds about +0.02-0.04 nDCG@10 on top. Semantic chunking, 128-token chunks and the agent's extra searches did not help.
- On SciFact about a third of the claims end in "I don't know". With the original labels, 68-85% of those abstentions fall on claims the corpus cannot decide, so that rate is mostly correct behaviour. With the reranked retrievers Qwen2.5-32B is more accurate than Qwen2.5-7B (+0.12 to +0.14, p <= 0.005), mostly on refuted claims.
- On FiQA the 7B model answers far more questions, but the answers it gives are rated less relevant. Which is better depends on what a wrong answer costs compared with a refusal.
- The agent mode (query decomposition, iterative retrieval, citation checks) is opt-in and not in these tables. With the tuned retrievers it changed no answer metric significantly (SciFact verdict accuracy 0.85 vs 0.85-0.86) and cost 2.6-2.9x the tokens and 2.8-3.6x the latency (`docs/agent.md`).

## Limitations

- **Two English BEIR datasets only.** FiQA (financial questions) and SciFact (scientific claims) are the test bed. Nothing has been measured on other domains or on a private document set yet.
- **The faithfulness judge cannot rank generators.** Checked against 100 hand-labelled SciFact answers, both judge prompts score Qwen2.5-32B and Qwen2.5-7B within 2-4 points of each other, although by hand they differ by 16. Generator faithfulness is therefore not reported as a headline number. Judge prompt `v2` (the default) fixes the older prompt's bias against answers that refute a claim, but it still misses most subtle errors.
- **FiQA has no answer labels.** FiQA answers are scored by an LLM judge only (relevance, faithfulness near the ceiling); the SciFact verdict accuracy has no FiQA counterpart. The SciFact stance of each answer is read by rules, checked by hand on a sample of 72 answers (one error).
- **Small end-to-end samples.** The end-to-end grids use 100 questions per dataset, so differences below about 0.05 are not significant.
- **The agent costs more than it gains.** On these datasets the agent loop has not improved any answer metric over a tuned plain pipeline, at 2.6-2.9x the tokens. Unloaded, one query at a time, a plain answer takes about 1-2 s and an agent answer 4-5 s; the latency columns of the end-to-end benchmarks include queueing on a shared GPU.
- **Local inference assumes one large GPU.** Generators and the judge run on vLLM servers that are started separately; hosted providers (Groq, OpenAI) need keys in `.env` and are skipped when a key is missing.

## Quickstart

```bash
uv sync --all-groups
cp .env.example .env   # optional: OpenAI / Groq keys; providers without a key are skipped
uv run rag-lab version
make check             # lint, types and the offline unit tests, exactly as CI runs them
# offline smoke run of the retrieval benchmark (no models needed)
uv run rag-lab eval retrieval --config configs/retrieval_synthetic.yaml
# the real benchmark (models and datasets from the local Hugging Face cache)
uv run rag-lab eval retrieval --config configs/retrieval_fiqa.yaml
# a whole RAG experiment: retrieve, generate, judge (start the local vLLM server first;
# the `vllm serve` command is in the config's header comment)
uv run rag-lab run --config configs/rag_scifact_smoke.yaml
# score a saved SciFact run against the original claim labels (no model is called)
uv run rag-lab eval verdicts runs/rag_scifact_smoke-<hash>
```

## Demo app

```bash
uv run streamlit run apps/demo.py
```

Pick any experiment config under `configs/` (`rag_*.yaml`), a retriever, a generator and plain or agent mode, then ask a dataset query or your own question. The page shows the answer with the verdict of the citation check (citations the check rejects are removed from the answer; the draft stays viewable), the passages it was generated from (cited, rejected and relevant passages are marked; relevance from the qrels is shown only for dataset queries) and the agent trace with tokens and latency per step. The generators in the configs are local vLLM servers; start the ones the config names first (commands in each config's header). `RAG_LAB_DEMO_CONFIGS` points the app at another folder of configs. All logic lives in `rag_lab.demo`; `apps/demo.py` only draws it.

## License

MIT
