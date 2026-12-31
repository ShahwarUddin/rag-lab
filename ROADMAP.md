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
- [x] Follow-ups found while benchmarking
  - [x] paired significance test (randomization or bootstrap over per-query scores) as a library function and a column in `rag-lab eval` reports: `rag_lab.eval.significance`, a `significance` config section and `rag-lab eval compare` (PR #10)
  - [x] speed up BM25 search: postings as precomputed numpy arrays plus partial top-k sort; fiqa test search 17.2 s -> 0.6 s with identical rankings (on `main`)
  - [x] chunked-corpus benchmark (recursive chunker, 256 tokens) to check whether chunking changes the ranking of retrievers before M2 uses chunks for generation
    - [x] run on both datasets: the ranking of retrievers is unchanged; chunks now keep document titles (`prepend_title`, default on); 128-token chunks hurt BM25 (PR #10)
    - [x] re-tune RRF weights on chunked dev/train splits: the sweep now fuses chunk rankings exactly as the hybrid does; the whole-document weights transfer (only FiQA BM25 + e5 moves 0.5 -> 0.4, -0.002 on test, p = 0.28) (PR #11)
    - [x] 128-token chunks: re-tune fusion with the chunk-level sweep: the optimum moves (FiQA BM25 0.5 -> 0.2, SciFact 0.4 -> 0.3) but test nDCG@10 changes by +0.001 / +0.004 (n.s.); the FiQA gain is lost to weaker BM25 on short chunks, 256 tokens stays the default (on `main`)

## M2: generation and evaluation (week of Dec 19)
- [x] `rag_lab.rerank`: `Reranker` protocol, `RerankingRetriever`, `CrossEncoderReranker` (bge-reranker-v2-m3 offline), a model-free `overlap` reranker, a `rerank` retriever type in eval configs, FiQA/SciFact benchmark in `docs/results.md` (PR #9). The Cohere reranker is dropped (no key).
  - [x] fuse the reranker rank with the first-stage rank (tuned on dev/train): +0.020 / +0.030 nDCG@10 over reranking alone on FiQA (p < 0.001), about +0.01 on SciFact (n.s.); best 0.473 FiQA, 0.756 SciFact (PR #11)
  - [x] use the fused reranked retrievers in the end-to-end benchmark: hybrid + rerank + fused feeding Qwen2.5-32B on 100 SciFact / 100 FiQA queries, judge v2 (`configs/rag_*_agent.yaml`); best plain nDCG@5 (0.797 / 0.432) but answer metrics not significantly different from the tuned hybrid, (PR #15)
- [x] `rag_lab.generate`: `Generator` protocol, versioned answer prompt with citation markers, one `OpenAICompatibleGenerator` for OpenAI, Groq and local vLLM by base URL, own retries with `latency_s` / `retries` / `retry_wait_s`; providers without a key are skipped (PR #8)
  - [x] local Qwen2.5-32B-Instruct-AWQ and Qwen2.5-7B-Instruct on vLLM from a separate tool environment (not in `uv.lock`)
  - [x] answer prompt `v2`: a contradiction of the question is an answer; SciFact abstentions 54% -> 28% at the same faithfulness (PR #14)
- [x] `rag_lab.eval.answers`: LLM-as-judge faithfulness and answer relevance, exact-match / token-F1, judge prompts versioned under `src/rag_lab/eval/prompts/`
  - [x] `LLMJudge`, exact match, token F1, prompts `v1`, first judge scores (PR #7)
  - [x] check the judge against a second model: local Qwen2.5-32B vs Groq gpt-oss-120b on 30 SciFact answers agree on "fully faithful" for 80%; disagreements adjudicated by hand (`docs/results.md`, PR #14)
  - [x] faithfulness prompt `v2`: 100 hand-labelled SciFact answers (60 dev, 40 held out, half refutations) as a fixture; a stance-based reply format (asserted/rejected x support/contradict/silent) lifts agreement on refutations from 0.55 to 0.70 on held-out answers, with both the local 32B judge and gpt-oss-120b; opt-in (PR #12)
  - [x] decide the default judge prompt: v2 is the code default after review, v1 stays selectable; the judgement cache key now resolves the effective prompt version, and the published v1 configs pin `prompt_version: v1` (on `main`)
  - [x] the runner's answer cache is keyed by the prompt version, not its text: every released prompt file is now pinned by its SHA-256 (`tests/test_prompt_files.py`), so an in-place edit fails the tests; new wordings get a new version file (on `main`)
  - [x] faithfulness cannot rank generators yet: by hand 32B is fully faithful on 82% of labelled answers vs 66% for 7B, but both judge prompts score them within 2 points, and the 12-pipeline grid's generator order flips between v1 and v2. Try a stronger or multi-sample judge against the fixture before reporting generator faithfulness
    - [x] 7-sample voting, a per-statement check field, a quote field (with and without quote verification) and a partial gpt-oss-120b high-reasoning run: none separates the generators (all within 0.08), the 32B judge catches 8 of 26 unfaithful answers whatever the sampling, none beats `v2` on held-out agreement; generator faithfulness stays out of reports (`docs/results.md`, on `main`)
  - [x] abstention detection: answers that start with the fixed "I don't know" sentence and then answer anyway now count as answered (`classify_abstention`, 230 hand-labelled continuations as a fixture: no false answers, 9 of 12 recovered); prompt `v1` SciFact abstentions 54% -> 44%, prompt `v2` runs change by at most one answer per pipeline
    - [x] the runner's answer cache stores the old `abstained` flag: it is now re-derived from the text on every cache hit (on `main`)
- [x] Experiment runner: YAML config describes the whole pipeline; runs are cached by config hash; outputs JSON + markdown; `rag-lab run --config ...` (PR #14)
  - [x] per-dataset question template (SciFact claims asked as "supported or refuted?")
  - [x] relevance on non-abstained answers next to the abstention rate; citation rate; answer and judgement caches keyed by request content
  - [x] paired significance tests on faithfulness, relevance and answer rate against a baseline pipeline
- [x] End-to-end benchmark: 3 retrieval setups x reranker on/off x 2 generators on 100 SciFact claims, plus a 4 x 2 grid on 100 FiQA questions, all on local vLLM; tables and findings in `docs/results.md` (PR #14)
  - [x] README summary table: retrieval nDCG@10, SciFact verdict accuracy, FiQA answer rate and relevance; no generator faithfulness, no agent rows (PR #21)
  - [x] latency in an unloaded run (the benchmark shared the GPU between generators and judge)
    - [x] Qwen2.5-32B alone, one query at a time, 30 queries per dataset: plain 1.4-1.5 s per answer, agent 4.1-5.2 s (`runs/agent_latency.py`, PR #15)
    - [x] the 7B generator and the full 12-pipeline grid: one query at a time on 30 queries per dataset every pipeline answers in 1-2 s; the 7B is 1.1-1.6x faster than the 32B; the reranker adds 0.19-0.24 s (`docs/results.md`, on `main`)
  - [x] lower the abstention rate: about a third of SciFact claims end in "I don't know" with every retriever (recall@5 about 0.8); the improved detector confirms these are real abstentions, not detection errors; the agent's extra searches do not lower it either (56% vs 57%), so the lever is the answer prompt or the generator, not retrieval
    - [x] answer prompt `v3` (answer what follows directly from the passages; background knowledge for terms only) on 100 SciFact train claims: 42% vs 43% abstained, n.s.; gpt-oss-120b abstains on 42% of 60 claims, mostly the same ones as Qwen2.5-32B (kappa 0.76); 29 of 32 abstentions with a relevant hit saw the whole abstract; `v3` not adopted (PR #16)
    - [x] the detector counted "I don't know ... but none provide ..." as an answer (on `main`)
    - [x] BEIR's SciFact keeps every original claim, including the "not enough info" ones: scored against the original labels (`allenai/scifact` parquet), 68-85% of abstentions fall on NEI claims, so the rate is mostly correct and is not optimised further. New `rag-lab eval verdicts` (rule-based stance reader, hand-checked on 72 answers) gives SciFact verdict accuracy, which separates Qwen2.5-32B from 7B with the reranked retrievers (+0.12 to +0.14, p <= 0.005) where no judge could (PR #21)

## M3: agentic mode and demo (week of Dec 26)
- [x] `rag_lab.agent`: query decomposition, iterative retrieve-read loop with a stopping rule, self-verification of citations, trace logging of every step (versioned prompts, RRF evidence pool, `AgentTrace` as JSONL; `docs/agent.md`) (PR #13)
  - [x] act on failed citation checks: `on_unsupported` = `report` (default) / `drop` / `reanswer`; on 100 SciFact + 100 FiQA (tuned hybrid, Qwen2.5-32B) 7% of answers carry a rejected citation; by hand the verifier is right on 10 of 17 rejections, borderline on 4, wrong on 3; re-answering touches 5 answers and does not improve them, so `drop` is the useful mode (PR #17)
    - [x] the demo drops rejected citations by default (plain and agent mode) and shows the draft; live check on 100 SciFact claims: 5 answers repaired; the runner's `agent:` section already accepts `on_unsupported` (on `main`)
    - [x] dropping a citation used as a noun leaves a dangling phrase ("passages [1] and [2]" -> "passages [1] and,"): `rag_lab.agent.citations` re-joins lists, makes a plural noun left with one marker singular (verb agreement for common verbs), and turns a reference that loses every marker into "a passage" / "some passages". About a third of the marker groups in cached answers are nouns. Sentence splitting no longer gives a sentence-initial subject marker ("context. [4] discusses X") to the previous sentence. Dropping each single citation of 1654 cached answers: 625 broken phrases before, 0 after (on `main`)
      - [x] check whether the splitting fix changes published citation numbers: re-splitting all 601 verified answers in stored traces (PR #13, #15, #17) gives identical statement/passage pairs; the pattern occurs only in abstentions and plain answers, which are never verified, so no re-run is needed (`docs/agent.md`, on `main`)
  - [x] agent mode in the experiment runner: an `agent:` section on a pipeline, whole agent runs cached, `traces.jsonl`, LLM-call / token / latency columns for every pipeline, (PR #15)
  - [x] the evidence pool's unweighted RRF ranks the answer passages below the tuned retriever alone (nDCG@5 -0.015 SciFact, -0.03 FiQA): weight the first search in the pool's fusion, tune on dev/train
    - [x] `first_search_weight` on `AgentConfig`; offline re-fusion of 400 new SciFact train / FiQA dev traces: nDCG@5 rises with the weight up to the plain top 5, no intermediate weight beats plain retrieval, default stays 1.0 (`docs/agent.md`, PR #19)
    - [x] extending instead of replacing (plain top 5 + the pool's best new passages) is no better than retrieving 8 or 10 plain passages (all p > 0.14): the sub-queries buy no better evidence on SciFact or FiQA (PR #19)
- [x] Agentic vs plain pipeline on the same benchmark; cost and latency columns; analysis in `docs/results.md`
  - [x] first run, BM25 top-5 and local Qwen2.5-32B on 100 SciFact + 100 FiQA questions: no significant gain in evidence hit rate (+0.04 / +0.03) or abstention, at 2.3x the tokens and 4x the latency; most SciFact abstentions happen with a relevant abstract already in context (`docs/agent.md`, PR #13)
  - [x] repeat with the tuned hybrid / fused reranked retrievers and judge prompt v2: no significant change in answer rate, relevance or faithfulness (all p > 0.08), at 2.6-2.9x the tokens and 2.8-3.6x the unloaded latency, (PR #15)
- [x] Streamlit app (`apps/demo.py`): pick dataset/config, ask a question, see retrieved chunks, answer with citations, and the agent trace; logic in `rag_lab.demo` (plain = one-round agent, citation verdicts and qrels relevance per passage), `streamlit` in a `demo` dependency group, offline AppTest; smoke-tested against local Qwen2.5-32B on SciFact and FiQA (PR #18)
- [x] README: architecture diagram (Mermaid), results table, quickstart, limitations
  - [x] Mermaid architecture, stage table with modules, status, limitations (on `main`); demo quickstart (PR #18)
  - [x] results table and short results summary (PR #21)
- [x] Tag `v0.1.0` with a release note: what works, the benchmark numbers, the known limits (`CHANGELOG.md`, PR #22; tagged and published as a GitHub release on 2026-12-30)
  - [x] release-quality pass (2026-12-31): `make check`, `rag-lab --help`, the README quickstart (synthetic smoke run, `rag-lab run` smoke config, `eval verdicts`) and the demo (plain and agent mode, against local Qwen2.5-32B) all work as documented; stale wording and numbers in README, `docs/results.md`, `docs/agent.md` and `.env.example` fixed (on `main`)
- [x] Semantic chunking (an extra, shipped in v0.1.0): `SemanticChunker` (bge-m3 sentence embeddings, cuts at a corpus-wide similarity percentile, 32-256 tokens). On FiQA it is worse than recursive 256-token chunks (-0.009 to -0.014 nDCG@10, p <= 0.02), and on SciFact it is no different. Random cuts at the same rate score the same, so on these short documents only the number of cuts matters. Recursive stays the default (`docs/results.md`, PR #20)

## Post v0.1

From January 2027 the project runs at a lighter cadence. Nothing here is scheduled; each item needs a decision or an asset first.

- [ ] Evaluation on a private document set (needs the corpus; none exists yet)
  - [ ] re-test semantic chunking on long multi-topic documents from that set
- [ ] ColBERT-style late interaction retriever (needs a model approved into the offline cache)
- [ ] Host the demo as a Hugging Face Space (needs a hosted generator and a publishing decision)
