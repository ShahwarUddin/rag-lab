# Results

## Retrieval on BEIR FiQA and SciFact (2026-12-14)

**Setup.** Full BEIR test splits from the local Hugging Face mirror (FiQA: 648 queries,
57,638 documents; SciFact: 300 queries, 5,183 documents). Each document is indexed whole as
`"title text"`, with no chunking, as in the BEIR baselines. Every retriever returns its top 100.
BM25 is the in-repo Lucene-style implementation (k1 = 0.9, b = 0.4). The dense models run
through sentence-transformers in fp16 (512 tokens max, e5 with its `query:` / `passage:`
prefixes) over an exact cosine index. Hybrids use reciprocal rank fusion (RRF) of the BM25
and dense top-100 lists.

**Tuning protocol.** RRF has two knobs: the BM25 weight (the dense weight is fixed at 1) and
`rrf_k`. They were swept on splits that are *not* the test split: FiQA dev (500 queries) and
SciFact train (809 queries; SciFact has no dev split). The grid was BM25 weight 0.0-1.0 in
steps of 0.1 and `rrf_k` in {10, 30, 60, 100}, with nDCG@10 as the target. The best setting
was then evaluated once on test.

| split used for tuning | fusion | best BM25 weight | best rrf_k | tuning-split nDCG@10 (dense alone) |
|---|---|---:|---:|---|
| FiQA dev | BM25 + e5-large-v2 | 0.5 | 10 | 0.462 (0.438) |
| FiQA dev | BM25 + bge-m3 | 0.1 | 10 | 0.426 (0.423) |
| SciFact train | BM25 + e5-large-v2 | 0.4 | 10 | 0.763 (0.750) |
| SciFact train | BM25 + bge-m3 | 0.8 | 10 | 0.740 (0.711) |

### Test results

| retriever | FiQA nDCG@10 | FiQA R@100 | FiQA MRR@10 | SciFact nDCG@10 | SciFact R@100 | SciFact MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.232 | 0.494 | 0.287 | 0.662 | 0.885 | 0.631 |
| bge-m3 (dense) | 0.411 | 0.709 | 0.502 | 0.642 | 0.904 | 0.609 |
| e5-large-v2 | 0.411 | 0.745 | 0.499 | 0.722 | 0.963 | 0.688 |
| BM25 + bge-m3, RRF 1:1, k=60 | 0.356 | 0.696 | 0.435 | 0.689 | 0.947 | 0.658 |
| BM25 + e5-large-v2, RRF 1:1, k=60 | 0.380 | 0.722 | 0.451 | 0.711 | 0.969 | 0.679 |
| BM25 + bge-m3, tuned | 0.415 | 0.711 | 0.506 | 0.697 | 0.944 | 0.658 |
| **BM25 + e5-large-v2, tuned** | **0.436** | **0.746** | **0.524** | **0.732** | **0.973** | **0.699** |

The single-retriever numbers match the published ones (BEIR paper BM25: 0.236 / 0.665;
MTEB e5-large-v2: 0.411 / 0.722), which checks the loader, the metrics and the indexes.

### Findings

- **Equal-weight RRF hurts when one retriever is much weaker.** On FiQA, BM25 scores about
  half of the dense models, and the textbook fusion (weights 1:1, k = 60) loses to dense
  alone: 0.380 vs 0.411 for e5 (-0.031, paired randomization test p = 0.003) and 0.356 vs
  0.411 for bge-m3. On SciFact, where BM25 is competitive, equal-weight fusion helps bge-m3
  (+0.047) but still trails e5 alone (-0.011, not significant).
- **Down-weighting BM25 and a sharper `rrf_k` fix it.** Every one of the four sweeps picked
  `rrf_k = 10`. A smaller k concentrates each list's vote on its top ranks, so a strong dense
  ranking is not diluted by BM25's long tail. With BM25 weighted 0.5, BM25 + e5 reaches 0.436 on
  FiQA test, +0.025 over e5 alone (p < 0.001, 20k-permutation paired test on per-query nDCG@10).
  On SciFact the tuned hybrid is +0.010 over e5 (0.732 vs 0.722), which is not significant
  (p = 0.10) on 300 queries.
- **bge-m3 dense vs e5-large-v2.** On FiQA they tie at nDCG@10, but e5 has higher recall@100
  (0.745 vs 0.709). On SciFact, bge-m3 dense is clearly behind (0.642 vs 0.722) and below BM25.
  These are bge-m3's dense vectors only; its sparse and multi-vector heads are not used.
- **Cost.** With cached embeddings, these runs were dominated by BM25 search: about 17 s for
  the 648 FiQA queries over 57k documents. The vectorised BM25 on `main` brings this down to
  0.6 s with identical rankings. Dense search is about 2 s. Embedding the FiQA corpus once takes
  about 65 s per model on one GPU.

**Defaults going forward:** e5-large-v2 is the dense baseline. The hybrid is BM25 + e5-large-v2
with BM25 weight 0.5 and `rrf_k = 10` on FiQA, and 0.4 / 10 on SciFact.

### Reproduce

```bash
uv run rag-lab eval retrieval --config configs/retrieval_fiqa_dev.yaml
uv run rag-lab eval fusion runs/<timestamp>-retrieval_fiqa_dev -c bm25 -c e5-large-v2 \
    --rrf-k 10 --rrf-k 30 --rrf-k 60 --rrf-k 100
uv run rag-lab eval retrieval --config configs/retrieval_fiqa.yaml   # likewise for scifact
```

Embeddings are cached under `runs/cache/embeddings`. Each run directory keeps `results.json`,
`results.md` and the per-query `rankings.json`.

## Generation smoke test (2026-12-16)

A first check of `rag_lab.generate` before the experiment runner exists: the first 20 SciFact
test claims, BM25 top-5 whole documents (title + abstract), answer prompt `v1`, temperature 0,
all three Groq chat models (gpt-oss with `reasoning_effort=low`). 60 requests in total; this is
a sanity check, not a benchmark.

| model | answered and cited | cites a qrels-relevant doc | invalid citations | abstained | mean prompt / completion tokens |
|---|---:|---:|---:|---:|---:|
| openai/gpt-oss-20b | 8 / 9 | 8 | 0 | 11 | 1839 / 81 |
| openai/gpt-oss-120b | 10 / 10 | 10 | 0 | 10 | 1839 / 76 |
| qwen/qwen3.8-27b | 12 / 12 | 11 | 0 | 8 | 1875 / 59 |

A qrels-relevant document was in the top 5 for 15 of the 20 claims.

### Findings

- **Citation syntax differs by model.** gpt-oss-120b cites as `【1】` rather than `[1]`; with
  only square brackets parsed, 7 of its 10 answers looked uncited. The parser now also accepts
  lenticular and fullwidth brackets, and the table above is re-scored with it.
- **Citations are precise.** Every cited answer but one cites a document judged relevant, and
  no model cited a passage number that was not in the context.
- **SciFact claims are not questions.** Models abstain on 8-11 of 20 claims, including some
  where a relevant document was retrieved, because the prompt asks a question and gets a
  statement. The end-to-end benchmark should phrase SciFact claims as a question (for example
  "Is the following claim supported by the passages?") or use FiQA, whose queries are questions.
- **Latency was hidden back-off.** The median request took 13-15 s in this run, but a single
  request takes about 0.3 s; the `openai` client was sleeping through Groq's 429 responses
  (about 1,800 prompt tokens per request against a tokens-per-minute limit). The generator now
  retries itself and reports `latency_s`, `retries` and `retry_wait_s` separately.

### First LLM-judge scores (2026-12-16)

The same smoke answers judged by `rag_lab.eval.answers` (gpt-oss-120b on Groq,
`reasoning_effort=low`, judge prompts `v1`; two requests per answer). Groq's on-demand tier
allows gpt-oss-120b only 100 requests per day, and the quota ran out after 38 of the 60 answers,
so the qwen3.8-27b answers are not judged yet.

| generator | answers judged | faithfulness (answers with claims) | relevance, non-abstained | relevance, abstained |
|---|---:|---:|---:|---:|
| openai/gpt-oss-20b | 20 | 0.80 (11; 3 below 1.0) | 0.94 (9) | 0.00 (11) |
| openai/gpt-oss-120b | 18 | 0.80 (11; 3 below 1.0) | 0.97 (9) | 0.00 (9) |

- All 76 judge replies were valid JSON in the requested shape; no judge errors.
- Abstentions get relevance 0 by design, so mean relevance over all answers mostly measures
  the abstention rate. Reports should show relevance on non-abstained answers next to the
  abstention rate.
- **Quota is the constraint for M2.** The end-to-end benchmark (3 retrieval setups x reranker
  on/off x 2 generators, plus two judge calls per answer) needs several thousand requests,
  far beyond 100 per day per model on gpt-oss-120b. Groq reports the limit in its headers
  (`x-ratelimit-limit-requests`, `retry-after`). Since commit 45a321f on `feat/generate`, the
  retry code gives up at once when the server asks for a wait longer than `max_delay`.
