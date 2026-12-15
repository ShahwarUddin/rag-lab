# Roadmap

Checkboxes are the task queue. Tick them when done; add sub-tasks you discover. Keep finished milestones for history.

## M0: housekeeping (Dec 2026)
- [x] `CONTRIBUTING.md` with the check commands and the branch/commit rules
- [x] `Makefile` with `install`, `lint`, `fmt`, `type`, `test`, `check` targets wrapping the `uv run` commands

## M1: core and retrieval (week of Dec 12)
- [x] `rag_lab.datasets`: BEIR loader reading corpus/queries/qrels from the offline HF cache (`BeIR/fiqa`, `BeIR/scifact`), with a `--limit` for fast runs and a tiny synthetic dataset for tests (PR #2)
- [x] `rag_lab.chunking`: `Chunker` protocol; `FixedSizeChunker` (tokens or chars, overlap), `RecursiveChunker` (paragraph > sentence > fixed), tests on edge cases (empty, shorter than window, unicode) (PR #3)
- [x] `rag_lab.embedding`: `Embedder` protocol; `SentenceTransformerEmbedder` (bge-m3, e5-large-v2 from the offline cache, GPU if available), `OpenAIEmbedder` (text-embedding-3-small/large, skipped without key); batching, normalisation, caching of embeddings to disk keyed by model + text hash (PR #4)
- [x] `rag_lab.index`: in-memory dense index (numpy cosine) with save/load; `BM25Index` (own implementation); `HybridRetriever` with reciprocal rank fusion
  - [x] index, BM25 and hybrid merged (PR #5)
  - [x] `DenseRetriever` adapter (embedder + `DenseIndex` -> `Retriever`) and a model-free `hashing` embedder (PR #6)
- [x] `rag_lab.eval.retrieval`: recall@k, MRR@k, nDCG@k against qrels; unit tests against hand-computed values (PR #1)
- [x] CLI: `rag-lab eval retrieval --config configs/retrieval_fiqa.yaml` producing a markdown table under `runs/<timestamp>/`
  - [x] writes `results.json`, `results.md`, per-query `rankings.json`; plus `rag-lab eval fusion` to sweep RRF weights on saved rankings (PR #6)
- [x] First retrieval benchmark on fiqa and scifact: BM25 vs bge-m3 vs e5 vs hybrid; record the table in `runs/` and a short write-up in `docs/results.md`
  - [x] sanity run across the unmerged branches reproduces published numbers (BM25 scifact 0.662 / fiqa 0.232; e5-large-v2 0.722 / 0.411 nDCG@10); scratch table in `runs/2026-12-12-sanity/`
  - [x] tune RRF weights on fiqa dev / scifact train: BM25 weight 0.5 / 0.4 with `rrf_k=10`; tuned BM25 + e5 reaches nDCG@10 0.436 on fiqa test (e5 alone 0.411, p < 0.001) and 0.732 on scifact (0.722, not significant)
  - [x] `docs/results.md` and configs (PR #6)
- [ ] Follow-ups found while benchmarking
  - [ ] paired significance test (randomization or bootstrap over per-query scores) as a library function and a column in `rag-lab eval` reports; so far it was computed with a scratch script
    - [x] `rag_lab.eval.significance` (randomization test, bootstrap CI), a `significance` config section, and `rag-lab eval compare` on saved rankings, on branch `feat/significance` (awaiting review); tick when merged
  - [x] speed up BM25 search: postings as precomputed numpy arrays plus partial top-k sort; fiqa test search 17.2 s -> 0.6 s with identical rankings (on `main`)
  - [ ] chunked-corpus benchmark (recursive chunker, 256 tokens) to check whether chunking changes the ranking of retrievers before M2 uses chunks for generation
    - [x] run on both datasets on branch `feat/significance` (awaiting review): the ranking of retrievers is unchanged. Found and fixed on the way: chunks dropped document titles (`prepend_title`, default on). 128-token chunks hurt BM25; tick when merged
    - [ ] re-tune RRF weights on chunked dev/train splits (the whole-document weights were reused)

## M2: generation and evaluation (week of Dec 19)
- [ ] `rag_lab.rerank`: `Reranker` protocol; `CrossEncoderReranker` (bge-reranker-v2-m3 offline), `CohereReranker` (skipped without key)
  - [x] protocol, `RerankingRetriever`, `CrossEncoderReranker`, a model-free `overlap` reranker, a `rerank` retriever type in eval configs, and a FiQA/SciFact benchmark in `docs/results.md`, on branch `feat/rerank` (stacked on `feat/significance`, awaiting review); tick when merged
  - [ ] `CohereReranker`: deferred, because no `COHERE_API_KEY` is configured and it needs the `cohere` package
  - [ ] fuse the reranker rank with the first-stage rank (tuned on dev/train); on FiQA, reranking the hybrid's candidates scored lower than reranking e5's
- [ ] `rag_lab.generate`: `Generator` protocol with a common prompt template and citation markers; one `OpenAICompatibleGenerator` on the `openai` client covering OpenAI, Groq (`base_url=https://api.groq.com/openai/v1`; `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) and a local vLLM server for Qwen2.5-7B-Instruct, configurable by base URL; providers without a key are skipped
- [ ] `rag_lab.eval.answers`: LLM-as-judge faithfulness and answer relevance (judge model configurable; OpenAI or Groq), exact-match / token-F1 where gold answers exist; judge prompts versioned under `src/rag_lab/eval/prompts/`
- [ ] Experiment runner: YAML config describes the whole pipeline; runs are cached by config hash; outputs JSON + markdown; `rag-lab run --config ...`
- [ ] End-to-end benchmark: 3 retrieval setups x reranker on/off x 2 generators on a fixed query subset; results table in `docs/results.md` and summary in README

## M3: agentic mode and demo (week of Dec 26)
- [ ] `rag_lab.agent`: query decomposition, iterative retrieve-read loop with a stopping rule, self-verification of citations, trace logging of every step
- [ ] Agentic vs plain pipeline on the same benchmark; cost and latency columns; analysis in `docs/results.md`
- [ ] Streamlit app (`apps/demo.py`): pick dataset/config, ask a question, see retrieved chunks, answer with citations, and the agent trace
- [ ] README: architecture diagram (Mermaid), results table, quickstart, limitations
- [ ] Tag `v0.1.0`

## Later
- Semantic chunking, ColBERT-style late interaction, evaluation on a private document set, HF Space for the demo
