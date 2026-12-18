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
  FiQA test, +0.025 over e5 alone (p < 0.001, paired randomization test on per-query nDCG@10).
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
uv run rag-lab eval compare runs/<timestamp>-retrieval_fiqa --baseline e5-large-v2
```

The test configs now include a `significance` section, so the report has a paired-test table
against e5-large-v2 (10k-sample randomization test and bootstrap CI, seed 0). The p-values
above came from a 20k-sample scratch script before this existed; `rag-lab eval compare`
gives the same conclusions on the saved rankings (FiQA tuned BM25 + e5 vs e5: p < 0.001;
SciFact: p = 0.098).

Embeddings are cached under `runs/cache/embeddings`. Each run directory keeps `results.json`,
`results.md` and the per-query `rankings.json`.

## Chunked corpus vs whole documents (2026-12-15)

**Question.** M2 will generate answers from chunks, but the benchmark above indexes whole
documents. Does chunking the corpus change which retriever wins?

**Setup.** Same test splits, retrievers and tuned fusion settings as above (fusion weights
are reused from the whole-document tuning, not re-tuned). The corpus is split by the
`recursive` chunker (paragraphs, then sentences, then fixed windows) at 256 whitespace tokens
with 32 tokens of fallback overlap, and the document title is prepended to every chunk. A
document's rank is the rank of its best chunk. Each retriever returns 200 chunks per query, and
every query still gets at least 145 distinct documents, enough for recall@100. At 256 tokens, about 11% of
FiQA and 27% of SciFact documents are split: FiQA has 65,882 chunks from 57,638 documents,
SciFact 6,240 from 5,183. Configs: `configs/retrieval_{fiqa,scifact}_chunked.yaml`.

Whole -> chunked nDCG@10, with paired tests over the same queries (chunked - whole, 95%
bootstrap CI, randomization p):

| retriever | FiQA whole | FiQA chunked | delta [95% CI], p | SciFact whole | SciFact chunked | delta [95% CI], p |
|---|---:|---:|---|---:|---:|---|
| BM25 | 0.232 | 0.232 | -0.001 [-0.009, +0.007], 0.89 | 0.662 | 0.663 | +0.001 [-0.008, +0.010], 0.78 |
| bge-m3 (dense) | 0.411 | 0.402 | -0.008 [-0.015, -0.002], 0.015 | 0.642 | 0.650 | +0.008 [-0.004, +0.022], 0.22 |
| e5-large-v2 | 0.411 | 0.421 | +0.010 [+0.002, +0.018], 0.024 | 0.722 | 0.725 | +0.003 [-0.004, +0.010], 0.39 |
| BM25 + e5-large-v2, tuned | 0.436 | 0.440 | +0.004 [-0.004, +0.013], 0.36 | 0.732 | 0.737 | +0.005 [-0.002, +0.012], 0.19 |

Within the chunked runs, against e5-large-v2: the tuned BM25 + e5 hybrid is +0.020 on FiQA
(p < 0.001) and +0.012 on SciFact (p = 0.051). Recall@100 of the four retrievers in the table changes by at
most 0.006.

**Ablations** (nDCG@10, chunked, scratch runs not kept as configs):

| variant | FiQA BM25 | FiQA bge-m3 | FiQA e5 | FiQA tuned hybrid | SciFact BM25 | SciFact bge-m3 | SciFact e5 | SciFact tuned hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 tokens, title prepended | 0.232 | 0.402 | 0.421 | 0.440 | 0.663 | 0.650 | 0.725 | 0.737 |
| 256 tokens, no title | (no titles) | | | | 0.636 | 0.627 | 0.704 | 0.731 |
| 128 tokens, title prepended | 0.216 | 0.389 | 0.420 | 0.422 | 0.647 | 0.676 | 0.724 | 0.732 |

### Findings

- **Chunking at 256 tokens does not change the ranking of retrievers.** Tuned BM25 + e5 is
  still first and e5 alone second on both datasets. BM25 is unchanged. The only significant
  single-retriever changes are on FiQA, and they are small. e5-large-v2 gains +0.010,
  plausibly because the long FiQA answers no longer get truncated at the 512-token encoder
  limit. bge-m3 loses -0.008, so it no longer ties e5 on FiQA.
- **Titles have to travel with the chunks.** Chunkers only see the document body. Dropping
  titles costs SciFact 0.02-0.03 nDCG@10 for each single retriever (e5: 0.725 -> 0.704; BM25:
  0.663 -> 0.636). This is larger than any chunking effect, so `prepend_title` is now on by
  default for chunked runs.
- **Smaller chunks hurt BM25 and erase the FiQA fusion gain.** At 128 tokens, BM25 falls to
  0.216 on FiQA and the tuned hybrid's lead over e5 shrinks from +0.020 to +0.003 (p = 0.60).
  The fusion weights were tuned on whole documents and may need re-tuning for short chunks.
  bge-m3 benefits on SciFact (0.676) but not on FiQA.

**Defaults for M2:** recursive chunks of 256 tokens with the title prepended. Retrieve with
BM25 + e5-large-v2 (the tuned whole-document fusion settings carry over) and fetch 200 chunks,
which gives at least 145 distinct documents per query, so the reranker gets enough
candidates.

### Re-tuning fusion on chunks (2026-12-18)

**Question.** Do the RRF weights tuned on whole documents still hold for 256-token chunks?

**Method fix first.** On a chunked corpus the hybrid fuses *chunk* rankings and then ranks
each document by its best fused chunk. `rag-lab eval fusion` used to sweep over the saved
*document* rankings, which is a different function. Chunked runs now also save
`chunk_rankings.json`, and the sweep fuses chunks exactly as the hybrid does. A unit test
checks that the sweep reproduces the hybrid's metrics. On 256-token chunks the old shortcut
was close: on the dev/train splits it misjudged nDCG@10 by at most 0.0008. It picked a different
weight in one of four cases (SciFact BM25 + e5: 0.5 instead of 0.4, a 0.002 loss on train).

**Setup.** `configs/retrieval_fiqa_dev_chunked.yaml` and
`configs/retrieval_scifact_train_chunked.yaml` (same chunker and depth as the test configs),
swept with `-c bm25 -c <dense> --rrf-k 10 --rrf-k 60`.

| pair | whole-document weights (BM25, `rrf_k`) | chunk-tuned weights | dev/train nDCG@10 |
|---|---|---|---:|
| FiQA BM25 + bge-m3 | 0.1, 10 | 0.1, 10 | 0.422 |
| FiQA BM25 + e5-large-v2 | 0.5, 10 | **0.4**, 10 | 0.460 (0.456 at 0.5) |
| SciFact BM25 + bge-m3 | 0.8, 10 | 0.8, 10 | 0.738 |
| SciFact BM25 + e5-large-v2 | 0.4, 10 | 0.4, 10 | 0.764 |

**Test.** The one changed setting, evaluated once on FiQA test (chunked): 0.438 nDCG@10 against
0.440 for the whole-document weights. The difference is -0.002 [-0.006, +0.002], p = 0.28.

**Finding.** The whole-document fusion weights transfer to 256-token chunks. Re-tuning
moves one weight by 0.1 on a flat optimum and changes nothing measurable on test, so the M2
defaults stay as they are. The 128-token question above (where the FiQA fusion gain vanished)
remains open. The exact chunk-level sweep is now available for it.

## Cross-encoder reranking (2026-12-15)

**Setup.** Chunked corpus as above (recursive, 256 tokens, titles prepended), full test splits.
`bge-reranker-v2-m3` (fp16, 512 tokens max) rescores the top 100 *chunks* of a first-stage
retriever. Chunks below 100 keep their first-stage order, so recall@100 equals the first
stage. Fusion weights are the whole-document tuned ones. Configs:
`configs/retrieval_{fiqa,scifact}_rerank.yaml`.

| retriever | FiQA nDCG@10 | FiQA MRR@10 | SciFact nDCG@10 | SciFact MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.232 | 0.287 | 0.663 | 0.632 |
| e5-large-v2 | 0.421 | 0.504 | 0.725 | 0.691 |
| BM25 + e5-large-v2, tuned RRF | 0.440 | 0.526 | 0.737 | 0.704 |
| BM25 -> rerank | 0.369 | 0.467 | 0.727 | 0.703 |
| e5-large-v2 -> rerank | **0.454** | **0.540** | 0.737 | 0.709 |
| BM25 + e5-large-v2 tuned -> rerank | 0.438 | 0.523 | **0.745** | **0.716** |

Paired tests on nDCG@10 (delta [95% bootstrap CI], randomization p):

| comparison | FiQA | SciFact |
|---|---|---|
| e5 -> rerank vs e5 | +0.033 [+0.012, +0.055], 0.003 | +0.012 [-0.014, +0.038], 0.35 |
| e5 -> rerank vs tuned hybrid | +0.014 [-0.005, +0.033], 0.16 | +0.001 [-0.024, +0.026], 0.97 |
| tuned hybrid -> rerank vs tuned hybrid | -0.002 [-0.022, +0.018], 0.83 | +0.008 [-0.021, +0.036], 0.58 |
| BM25 -> rerank vs BM25 | +0.137, < 0.001 | +0.064, < 0.001 |

### Findings

- **Reranking helps weak first stages a lot and strong ones a little.** It lifts BM25 by
  +0.137 (FiQA) and +0.064 (SciFact). On SciFact, BM25 -> rerank (0.727) catches up with e5. On
  top of e5 it adds +0.033 on FiQA (significant) and +0.012 on SciFact (not significant).
- **Reranking the hybrid's candidates is not better than reranking e5's.** On FiQA, the
  reranker sees the two candidate lists, which have almost the same recall@100 (0.747 vs
  0.749), yet it ends at 0.438 after the hybrid and 0.454 after e5. A possible explanation, not
  yet tested: the cross-encoder ranks some lexically matching but non-relevant FiQA chunks
  high, and the BM25 part of the hybrid feeds it more of them. Once the reranker
  is in, the fusion step no longer pays for itself on FiQA.
- **No reranked setup beats the tuned hybrid significantly on 300-648 queries.** The best
  numbers (e5 -> rerank on FiQA, hybrid -> rerank on SciFact) are within 0.015 of the tuned
  hybrid, which needs no extra model.
- **Cost.** Reranking 100 chunks per query takes about 0.2 s per query on one GPU (FiQA:
  130 s for 648 queries; SciFact: 75 s for 300). Dense retrieval and RRF take milliseconds.

**Implications for M2:** e5-large-v2 -> rerank (top 100 chunks) is the strongest single
pipeline on FiQA and ties on SciFact. The tuned BM25 + e5 hybrid without a reranker stays the
cheap default. Combining the reranker score with the first-stage rank, tuned on a dev split,
is the obvious next experiment.

```bash
uv run rag-lab eval retrieval --config configs/retrieval_fiqa_rerank.yaml
uv run rag-lab eval compare runs/<timestamp>-retrieval_fiqa_rerank --baseline e5-large-v2
```

### Fusing the reranked order with the first stage (2026-12-18)

**Setup.** A reranked list is fused with its own first-stage list by RRF: a `hybrid` over
`[first stage, first stage -> rerank]`. The weights were tuned on the chunked FiQA dev and
SciFact train splits (`configs/retrieval_{fiqa_dev,scifact_train}_rerank.yaml`) with the
chunk-level sweep. Each list's weight was swept from 0 to 1 with the other fixed at 1, for
`rrf_k` 10 and 60. Chosen settings (first stage, reranked, `rrf_k`): FiQA e5 0.8 / 1 / 10,
FiQA hybrid 1 / 1 / 10, SciFact e5 1 / 1 / 10, SciFact hybrid 1 / 0.8 / 60. Near equal
weights the optimum is flat. Lowering the reranked list's weight costs more (FiQA e5: 0.480
at 0.5 vs 0.499 at the best). In every sweep, either list alone scores lowest. They were evaluated
once on test (`+fused` rows in `configs/retrieval_{fiqa,scifact}_rerank.yaml`).

nDCG@10 on test, and the paired test of the fused pipeline against the same reranked pipeline
without fusion:

| pipeline | FiQA | fused vs reranked only | SciFact | fused vs reranked only |
|---|---:|---|---:|---|
| BM25 + e5 tuned (no reranker) | 0.440 | | 0.737 | |
| e5 -> rerank | 0.454 | | 0.737 | |
| e5 -> rerank, fused with e5 | **0.473** | +0.020 [+0.008, +0.031], p < 0.001 | 0.749 | +0.011 [-0.006, +0.029], p = 0.21 |
| hybrid -> rerank | 0.438 | | 0.745 | |
| hybrid -> rerank, fused with hybrid | 0.468 | +0.030 [+0.018, +0.043], p < 0.001 | **0.756** | +0.012 [-0.009, +0.032], p = 0.26 |

Against the tuned hybrid without a reranker, the best fused pipeline gains +0.033 on FiQA
(p < 0.001) and +0.019 on SciFact (p = 0.017). Before fusion, no reranked setup beat it
significantly.

**Findings.**
- **Fusing the reranker with the first stage beats either alone.** On FiQA it adds +0.020 to
  e5 -> rerank and +0.030 to hybrid -> rerank, both significant. On SciFact it adds about +0.01,
  in the same direction but not significant on 300 queries. The first stage carries signal
  that the cross-encoder throws away.
- **It repairs the hybrid case.** Reranking the hybrid's candidates used to lose to reranking
  e5's on FiQA (0.438 vs 0.454). With fusion the two are close (0.468 vs 0.473), which fits
  the earlier guess that the reranker over-promotes some lexically matching chunks. That is
  not tested directly.
- **No extra cost.** The reranker runs once, and fusion takes milliseconds. (The test runs
  above rerank twice only because the config builds the fused hybrid from scratch.)

**Implications for M2:** for reranked pipelines, use the fused variant. On FiQA that is e5 ->
rerank fused with e5 (0.473); on SciFact, hybrid -> rerank fused with the hybrid (0.756).
At the tuned `rrf_k`, equal weights come within 0.005 of the tuned weights in all four
dev/train sweeps, so they are a reasonable default elsewhere.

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
