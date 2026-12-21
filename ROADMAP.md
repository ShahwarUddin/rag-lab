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
  - [x] paired significance test (randomization or bootstrap over per-query scores) as a library function and a column in `rag-lab eval` reports: `rag_lab.eval.significance`, a `significance` config section and `rag-lab eval compare` (PR #10)
  - [x] speed up BM25 search: postings as precomputed numpy arrays plus partial top-k sort; fiqa test search 17.2 s -> 0.6 s with identical rankings (on `main`)
  - [ ] chunked-corpus benchmark (recursive chunker, 256 tokens) to check whether chunking changes the ranking of retrievers before M2 uses chunks for generation
    - [x] run on both datasets: the ranking of retrievers is unchanged; chunks now keep document titles (`prepend_title`, default on); 128-token chunks hurt BM25 (PR #10)
    - [x] re-tune RRF weights on chunked dev/train splits: the sweep now fuses chunk rankings exactly as the hybrid does; the whole-document weights transfer (only FiQA BM25 + e5 moves 0.5 -> 0.4, -0.002 on test, p = 0.28), on branch `feat/chunk-fusion` (awaiting review)
    - [ ] 128-token chunks: re-tune fusion with the chunk-level sweep (the FiQA fusion gain vanished with whole-document weights)

## M2: generation and evaluation (week of Dec 19)
- [x] `rag_lab.rerank`: `Reranker` protocol, `RerankingRetriever`, `CrossEncoderReranker` (bge-reranker-v2-m3 offline), a model-free `overlap` reranker, a `rerank` retriever type in eval configs, FiQA/SciFact benchmark in `docs/results.md` (PR #9). The Cohere reranker is dropped (no key).
  - [x] fuse the reranker rank with the first-stage rank (tuned on dev/train): +0.020 / +0.030 nDCG@10 over reranking alone on FiQA (p < 0.001), about +0.01 on SciFact (n.s.); best 0.473 FiQA, 0.756 SciFact, on branch `feat/chunk-fusion` (awaiting review)
  - [ ] use the fused reranked retrievers in the end-to-end benchmark
- [x] `rag_lab.generate`: `Generator` protocol, versioned answer prompt with citation markers, one `OpenAICompatibleGenerator` for OpenAI, Groq and local vLLM by base URL, own retries with `latency_s` / `retries` / `retry_wait_s`; providers without a key are skipped (PR #8)
  - [x] local Qwen2.5-32B-Instruct-AWQ and Qwen2.5-7B-Instruct on vLLM from a separate tool environment (not in `uv.lock`)
  - [x] answer prompt `v2`: a contradiction of the question is an answer; SciFact abstentions 54% -> 28% at the same faithfulness, on branch `feat/experiment-runner` (awaiting review); tick when merged
- [ ] `rag_lab.eval.answers`: LLM-as-judge faithfulness and answer relevance, exact-match / token-F1, judge prompts versioned under `src/rag_lab/eval/prompts/`
  - [x] `LLMJudge`, exact match, token F1, prompts `v1`, first judge scores (PR #7)
  - [x] check the judge against a second model: local Qwen2.5-32B vs Groq gpt-oss-120b on 30 SciFact answers agree on "fully faithful" for 80%; disagreements adjudicated by hand (`docs/results.md`, on `feat/experiment-runner`)
  - [x] faithfulness prompt `v2`: 100 hand-labelled SciFact answers (60 dev, 40 held out, half refutations) as a fixture; a stance-based reply format (asserted/rejected x support/contradict/silent) lifts agreement on refutations from 0.55 to 0.70 on held-out answers, with both the local 32B judge and gpt-oss-120b; opt-in, on branch `feat/judge-v2` (awaiting review)
  - [ ] decide the default judge prompt after review (v2 recommended for SciFact; its stricter handling of advice on FiQA is not validated by hand labels)
  - [ ] faithfulness cannot rank generators yet: by hand 32B is fully faithful on 82% of labelled answers vs 66% for 7B, but both judge prompts score them within 2 points, and the 12-pipeline grid's generator order flips between v1 and v2. Try a stronger or multi-sample judge against the fixture before reporting generator faithfulness
  - [x] abstention detection: answers that start with the fixed "I don't know" sentence and then answer anyway now count as answered (`classify_abstention`, 230 hand-labelled continuations as a fixture: no false answers, 9 of 12 recovered); prompt `v1` SciFact abstentions 54% -> 44%, prompt `v2` runs change by at most one answer per pipeline
    - [ ] the runner's answer cache stores the old `abstained` flag: re-derive it from the text when summarising (on `feat/experiment-runner` after merge)
- [x] Experiment runner: YAML config describes the whole pipeline; runs are cached by config hash; outputs JSON + markdown; `rag-lab run --config ...`, on branch `feat/experiment-runner` (awaiting review); tick when merged
  - [x] per-dataset question template (SciFact claims asked as "supported or refuted?")
  - [x] relevance on non-abstained answers next to the abstention rate; citation rate; answer and judgement caches keyed by request content
  - [x] paired significance tests on faithfulness, relevance and answer rate against a baseline pipeline
- [x] End-to-end benchmark: 3 retrieval setups x reranker on/off x 2 generators on 100 SciFact claims, plus a 4 x 2 grid on 100 FiQA questions, all on local vLLM; tables and findings in `docs/results.md` (on `feat/experiment-runner`)
  - [ ] README summary table once the judge prompt question above is settled (leave generator faithfulness out until a judge separates the generators)
  - [ ] latency in an unloaded run (the benchmark shared the GPU between generators and judge)
  - [ ] lower the abstention rate: about a third of SciFact claims end in "I don't know" with every retriever (recall@5 about 0.8); the improved detector confirms these are real abstentions, not detection errors; the agent's extra searches do not lower it either (56% vs 57%), so the lever is the answer prompt or the generator, not retrieval

## M3: agentic mode and demo (week of Dec 26)
- [x] `rag_lab.agent`: query decomposition, iterative retrieve-read loop with a stopping rule, self-verification of citations, trace logging of every step (versioned prompts, RRF evidence pool, `AgentTrace` as JSONL; `docs/agent.md`), on branch `feat/agent` (awaiting review); tick when merged
  - [ ] act on failed citation checks (re-answer without unsupported passages, or drop the citation); today the checks are only reported
  - [ ] agent mode in the experiment runner (`rag-lab run`) once `feat/experiment-runner` is merged, so the comparison gets cached answers and LLM-judge scores
- [ ] Agentic vs plain pipeline on the same benchmark; cost and latency columns; analysis in `docs/results.md`
  - [x] first run, BM25 top-5 and local Qwen2.5-32B on 100 SciFact + 100 FiQA questions: no significant gain in evidence hit rate (+0.04 / +0.03) or abstention, at 2.3x the tokens and 4x the latency; most SciFact abstentions happen with a relevant abstract already in context (`docs/agent.md`, on `feat/agent`)
  - [ ] repeat with the tuned hybrid / fused reranked retrievers and the chosen judge prompt
- [ ] Streamlit app (`apps/demo.py`): pick dataset/config, ask a question, see retrieved chunks, answer with citations, and the agent trace
- [ ] README: architecture diagram (Mermaid), results table, quickstart, limitations
- [ ] Tag `v0.1.0`

## Later
- Semantic chunking, ColBERT-style late interaction, evaluation on a private document set, HF Space for the demo
