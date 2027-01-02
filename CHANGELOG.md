# Changelog

## v0.1.0 (December 2026)

The first release: every stage of a RAG pipeline is implemented, configurable from YAML and benchmarked on two public datasets, with the negative results recorded alongside the positive ones. Details, configs and significance tests are in `docs/results.md` and `docs/agent.md`.

### What works

- **Datasets:** BEIR FiQA and SciFact from the local Hugging Face cache, plus the original SciFact claim labels (SUPPORT / CONTRADICT / NOT ENOUGH INFO) for scoring answers; a tiny synthetic dataset for offline tests.
- **Chunking:** fixed-size and recursive chunkers (tokens or characters, overlap, document titles prepended); a semantic chunker, documented as a negative result.
- **Embedding and retrieval:** bge-m3, e5-large-v2, OpenAI text-embedding-3 and a model-free hashing embedder with a disk cache; an in-house BM25, a dense cosine index and hybrid retrieval with weighted reciprocal rank fusion.
- **Reranking:** the bge-reranker-v2-m3 cross-encoder and a model-free overlap reranker, optionally fused with the first-stage rank.
- **Generation:** one OpenAI-compatible generator for local vLLM, Groq and OpenAI, with versioned answer prompts, citation markers and retries; providers without a key are skipped.
- **Evaluation:** recall@k, MRR@k and nDCG@k; LLM-judge faithfulness and relevance with versioned prompts (`v2` is the default); exact match and token F1; abstention and citation rates; SciFact verdict accuracy (`rag-lab eval verdicts`); paired bootstrap and randomization tests.
- **Experiment runner:** `rag-lab run --config ...` runs a whole grid from one YAML file, caches runs by config hash and model calls by request content, and writes JSON and markdown reports.
- **Agentic mode (opt-in):** query decomposition, an iterative retrieve-read loop with a stopping rule, a citation self-check that can drop rejected citations (rewording a citation used as a noun so the sentence still reads), and JSONL traces.
- **Demo:** a Streamlit app (`apps/demo.py`) showing the answer, its passages, the citation verdicts and the agent trace. It drops rejected citations by default.

### Benchmark numbers

Retrieval, nDCG@10 on the full BEIR test sets:

| retriever | FiQA | SciFact |
|---|---:|---:|
| BM25 | 0.232 | 0.662 |
| e5-large-v2 | 0.411 | 0.722 |
| BM25 + e5-large-v2, tuned RRF | 0.436 | 0.732 |
| cross-encoder rerank of 256-token chunks, fused with the first stage | **0.473** | **0.756** |

End to end, 100 test questions per dataset, top 5 chunks, local vLLM:

- **SciFact verdict accuracy** against the original labels: 0.78 (BM25) to 0.87 (BM25, reranked) with Qwen2.5-32B; Qwen2.5-7B reaches 0.73 with the reranked hybrid (32B vs 7B: +0.12 to +0.14, p <= 0.005). About a third of the claims end in "I don't know", and 68-85% of those abstentions fall on claims the corpus cannot decide.
- **FiQA:** Qwen2.5-32B answers 57-69% of the questions, with a judged relevance of 0.72-0.77 on the questions it answers; Qwen2.5-7B answers 92-93% at 0.68-0.70.
- **Agent mode:** no significant change in any answer metric over the tuned plain pipeline, at 2.6-2.9x the tokens and 2.8-3.6x the latency.

### Known limits

- Only two English BEIR datasets have been measured; there is no private or long-document corpus yet.
- The faithfulness judge cannot rank generators: both judge prompts score Qwen2.5-32B and 7B within 2-4 points of each other, while hand labels put them 16 points apart. Generator faithfulness is not a headline number.
- FiQA has no answer labels, so its answers are scored by an LLM judge only. The SciFact stance of an answer is read by rules (one error in a hand-checked sample of 72).
- End-to-end grids use 100 questions per dataset, so differences below about 0.05 are not significant.
- The agent loop costs more than it gains on these datasets.
- Local inference expects one large GPU running separately started vLLM servers. Hosted providers need keys in `.env`.
