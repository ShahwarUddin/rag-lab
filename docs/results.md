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
  the 648 FiQA queries over 57k documents. The vectorised BM25 in v0.1.0 brings this down to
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

**Ablations** (nDCG@10, chunked; the no-title row is a scratch run, the 128-token rows come from `configs/retrieval_*_chunked_128.yaml`):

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
  The fusion weights were tuned on whole documents, but re-tuning them on 128-token chunks
  does not restore the gain (see "Re-tuning fusion on 128-token chunks" below).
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
is answered in the next section with the exact chunk-level sweep.

### Re-tuning fusion on 128-token chunks (2026-12-24)

**Question.** At 128 tokens the FiQA fusion gain over e5 fell from +0.020 to +0.003. Is that
just a matter of weights tuned for whole documents?

**Setup.** Recursive chunks of 128 tokens (overlap 32, title prepended), as in the ablation
above. Weights swept with the chunk-level sweep on FiQA dev / SciFact train
(`configs/retrieval_{fiqa_dev,scifact_train}_chunked_128.yaml`, `-c bm25 -c <dense>
--rrf-k 10 --rrf-k 60`), then evaluated once on test (`configs/retrieval_{fiqa,scifact}_chunked_128.yaml`).

| pair | whole-document weights (BM25, `rrf_k`) | 128-token tuned weights | dev/train nDCG@10 |
|---|---|---|---:|
| FiQA BM25 + bge-m3 | 0.1, 10 | 0.1, 10 | 0.408 |
| FiQA BM25 + e5-large-v2 | 0.5, 10 | **0.2**, 10 | 0.451 (0.443 at 0.5; e5 alone 0.442) |
| SciFact BM25 + bge-m3 | 0.8, 10 | 0.8, 10 | 0.735 |
| SciFact BM25 + e5-large-v2 | 0.4, 10 | **0.3**, 10 | 0.761 (0.760 at 0.4; e5 alone 0.753) |

**Test** (nDCG@10, 128-token chunks; paired tests over all test queries):

| | FiQA | SciFact |
|---|---:|---:|
| e5-large-v2 alone | 0.420 | 0.724 |
| BM25 + e5, whole-document weights | 0.422 | 0.732 |
| BM25 + e5, 128-token weights | 0.424 | 0.736 |
| 128-token weights vs e5 alone | +0.004 [-0.002, +0.009], p = 0.17 | +0.013 [+0.001, +0.024], p = 0.027 |
| 128-token weights vs whole-document weights | +0.001 [-0.005, +0.008], p = 0.71 | +0.004 [-0.004, +0.012], p = 0.31 |
| for reference: BM25 + e5 on 256-token chunks | 0.440 | 0.737 |

**Finding.** Re-tuning does not bring back the FiQA fusion gain. The dev optimum moves to a
smaller BM25 weight (0.2), and on test the hybrid then just about matches e5 alone. So the gain
disappears because BM25 gets weaker on short chunks (0.232 -> 0.216 on FiQA test), not because
the weights are wrong. On SciFact the re-tuned hybrid is marginally better than e5 alone, but
no better than the whole-document weights. Both hybrids at 128 tokens stay below the 256-token
hybrid, so 256-token chunks remain the default and the 128-token weights are kept in the
configs only for reference.

### Semantic chunking (2026-12-26)

**Question.** Does cutting documents where the topic shifts give better chunks than the
recursive chunker's structural cuts?

**Setup.** The `semantic` chunker splits each document into sentences, embeds them with
bge-m3, and marks a cut between two adjacent sentences when their cosine similarity is at or
below the `percentile`-th percentile of all adjacent pairs in the corpus. It then merges
sentences greedily into chunks of 32 to 256 tokens, with the title prepended as before. The
percentile was chosen from 5 / 10 / 20 on SciFact train and from 5 / 10 on FiQA dev. Both
pick 5, the setting with the fewest cuts. Test configs:
`configs/retrieval_{fiqa,scifact}_semantic.yaml`. Embedding every sentence once takes
about 2 minutes for FiQA (422k sentences) and 17 s for SciFact (48k), both on the GPU.

| chunks per document, mean tokens | FiQA | SciFact |
|---|---|---|
| recursive, 256 tokens | 1.14, 116 | 1.20, 168 |
| semantic, percentile 5 | 1.29, 103 | 1.42, 142 |
| semantic, percentile 10 | 1.44, 92 | 1.64, 123 |
| semantic, percentile 20 | 1.71, 78 | 2.06, 98 |
| recursive, 128 tokens | 1.58, 84 | 2.17, 93 |

**Tuning** (nDCG@10 on dev/train, delta vs recursive 256 tokens):

| | FiQA dev BM25 | FiQA dev e5 | SciFact train BM25 | SciFact train e5 |
|---|---:|---:|---:|---:|
| recursive, 256 tokens | 0.238 | 0.444 | 0.662 | 0.754 |
| semantic, p5 | -0.002 | -0.005 | -0.004 | -0.002 |
| semantic, p10 | -0.003 | -0.008 | -0.006 | -0.006 |
| semantic, p20 | | | -0.010 (p = 0.02) | -0.004 |

**Test** (nDCG@10, paired tests over all test queries). The random control keeps the
chunker unchanged but feeds it random sentence vectors, so it makes about as many cuts as the
p5 setting (76k vs 74k FiQA chunks, 7.6k vs 7.4k SciFact) at random places:

| | FiQA BM25 | FiQA e5 | FiQA BM25 + e5 | SciFact BM25 | SciFact e5 | SciFact BM25 + e5 |
|---|---:|---:|---:|---:|---:|---:|
| recursive, 256 tokens | 0.232 | 0.421 | 0.440 | 0.663 | 0.725 | 0.737 |
| semantic, p5 | 0.219 | 0.412 | 0.427 | 0.667 | 0.725 | 0.732 |
| semantic - recursive, p | -0.012, < 0.001 | -0.009, 0.018 | -0.014, 0.001 | +0.003, 0.44 | -0.000, 0.95 | -0.005, 0.23 |
| random cuts, same rate | 0.221 | 0.408 | 0.428 | 0.653 | 0.727 | 0.735 |
| semantic - random, p | -0.002, 0.64 | +0.004, 0.48 | -0.002, 0.78 | +0.013, 0.047 | -0.002, 0.74 | -0.003, 0.61 |

The hybrids use the fusion weights of the 256-token chunks (FiQA 0.5, SciFact 0.4).

**Findings.**

- **Semantic chunking does not help on these corpora.** On FiQA it is significantly worse than
  the recursive chunker for every retriever (-0.009 to -0.014 nDCG@10). On SciFact it is no
  different. On the tuning splits, every additional cut costs a little.
- **Where the cuts fall barely matters; how many cuts there are does.** At the same rate, random
  cuts score the same as similarity-chosen cuts in five of six comparisons. The exception is
  SciFact BM25 (+0.013, p = 0.047), which is weak evidence among six tests. The FiQA loss looks
  like the 128-token result again: more and smaller chunks weaken BM25 and the best-chunk
  document score.
- **Why:** documents in both corpora are short, and each is about one topic (a forum answer,
  an abstract). The recursive chunker already leaves 89% of FiQA and 73% of SciFact documents
  whole, so any extra cut splits up a single answer or abstract. Semantic chunking may still
  pay off on long, multi-topic documents. That needs a corpus we do not have yet (see
  "evaluation on a private document set" in the roadmap).

The recursive 256-token chunker stays the default. `semantic` remains available as a
registered chunker for longer documents.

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
is the obvious next experiment (done in the next section).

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
  (`x-ratelimit-limit-requests`, `retry-after`). Since commit 45a321f, the
  retry code gives up at once when the server asks for a wait longer than `max_delay`.

## Experiment runner and answer prompt v2 (2026-12-17)

`rag-lab run --config configs/rag_*.yaml` runs a whole pipeline from one YAML file: dataset and
chunker, retrievers (the same section as retrieval configs), generators, an optional judge and
a retriever x generator grid. Runs are written to `runs/<name>-<config hash>/` and reused unless
`--force`; answers and judgements are cached by request content, so an interrupted run resumes
and adding a pipeline only pays for the new one. All runs below used local vLLM servers
(Qwen2.5-32B-Instruct-AWQ, Qwen2.5-7B-Instruct) on 256-token chunks, top 5 chunks per answer.

SciFact claims are asked through a dataset question template ("Is the following scientific
claim supported or refuted by the passages? ... Claim: ..."). Even so, Qwen2.5-32B with answer
prompt `v1` abstained on 54% of 50 claims. Reading the answers showed why: `v1` offers only
"answer from the passages" or "I don't know", and the model chose "I don't know" when the
passages *refute* the claim, sometimes followed by the refutation itself. Prompt `v2` adds one
rule: a contradiction of the question or its premise is an answer, to be cited.

`configs/rag_scifact_prompts.yaml`, 50 claims, e5-large-v2, generator and judge Qwen2.5-32B:

| answer prompt | abstained | cited | faithfulness | relevance | relevance (answered) |
|---|---:|---:|---:|---:|---:|
| v1 | 54% | 100% | 0.888 | 0.495 | 0.924 |
| v2 | 28% | 100% | 0.907 | 0.675 | 0.938 |

13 claims moved from abstained to answered and none the other way; 12 of those 13 answers
say that the passages refute the claim. `v1` stays the default so earlier runs stay
comparable; configs opt in with `prompt_version: v2`.

### Judge cross-check (2026-12-17)

The first 30 non-abstained `v2` answers above were re-judged by gpt-oss-120b on Groq
(`reasoning_effort=low`, 60 requests) and compared with the local Qwen2.5-32B judge (judge
prompts `v1` for both).

| | local Qwen2.5-32B | Groq gpt-oss-120b |
|---|---:|---:|
| mean faithfulness | 0.922 | 0.866 |
| answers scored fully faithful | 26 / 30 | 22 / 30 |
| mean relevance | 0.933 | 0.992 |

The judges agree on "fully faithful or not" for 24 of 30 answers (80%) and give the same
relevance on 23 of 30. Per-answer correlation is low (Pearson 0.27 for faithfulness, 0.31 for
relevance), but scores cluster at 1.0, so that says little. The stored cross-check
(`judge_crosscheck.json` in the run directory) has 9 answers with different faithfulness
scores, 6 of which disagree on "fully faithful". Reading them by hand, the local judge was
more often right than Groq, and on some both were wrong; the per-answer notes were not kept,
so treat that split as indicative only.

The main failure is systematic and affects both judges: **an answer that refutes the claim
in the question gets penalised for that claim.** The faithfulness prompt sees only passages
and answer, so when the answer quotes "Basophils counteract SLE" in order to reject it, the
judge lists the quote as a claim of the answer and marks it unsupported. This lowers
faithfulness for exactly the refuting answers that prompt `v2` produces. So the `v2` vs `v1`
faithfulness gap above is, if anything, understated.

I tried three rewordings of the faithfulness prompt (rejected statements listed as their
negation; the same without a template phrase; the question added to the prompt). Each fixed
most of the adjudicated answers but turned 1-2 answers that both judges had scored 1.0 into
0.0 or 0.67. On 30 answers that is a trade, not an improvement, so no new judge prompt was
committed. Fixing this needs a larger hand-labelled set covering refuting answers.

## End-to-end benchmark on SciFact, local inference (2026-12-17)

`configs/rag_scifact_e2e.yaml`: 100 SciFact test claims, 256-token chunks, three first-stage
retrievers (BM25, e5-large-v2, the tuned BM25 + e5 hybrid), each with and without the
bge-reranker-v2-m3 cross-encoder over the top 100, top 5 chunks to Qwen2.5-32B-Instruct-AWQ
or Qwen2.5-7B-Instruct (answer prompt `v2`), judged by the 32B model (judge prompts `v1`).
1,200 answers and about 2,400 judge calls, all on local vLLM; about 13 minutes with 16
concurrent queries. No paid API was used.

| pipeline | nDCG@5 | recall@5 | abstained | faithfulness | relevance | relevance (answered) | latency s |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 -> 32b | 0.716 | 0.795 | 41% | 0.858 | 0.545 | 0.915 | 9.6 |
| bm25 -> 7b | 0.716 | 0.795 | 37% | 0.811 | 0.578 | 0.893 | 3.8 |
| e5 -> 32b | 0.750 | 0.795 | 34% | 0.859 | 0.585 | 0.886 | 7.5 |
| e5 -> 7b | 0.750 | 0.795 | 38% | 0.815 | 0.575 | 0.899 | 3.6 |
| hybrid -> 32b | 0.767 | 0.818 | 33% | 0.833 | 0.610 | 0.903 | 10.8 |
| hybrid -> 7b | 0.767 | 0.818 | 34% | 0.829 | 0.598 | 0.883 | 3.7 |
| bm25+rerank -> 32b | 0.775 | 0.828 | 34% | 0.853 | 0.613 | 0.928 | 13.9 |
| bm25+rerank -> 7b | 0.775 | 0.828 | 35% | 0.826 | 0.613 | 0.904 | 3.9 |
| e5+rerank -> 32b | 0.766 | 0.818 | 34% | 0.879 | 0.590 | 0.894 | 13.4 |
| e5+rerank -> 7b | 0.766 | 0.818 | 34% | 0.809 | 0.637 | 0.902 | 3.9 |
| hybrid+rerank -> 32b | 0.771 | 0.818 | 35% | 0.841 | 0.590 | 0.908 | 14.3 |
| hybrid+rerank -> 7b | 0.771 | 0.818 | 34% | 0.804 | 0.630 | 0.902 | 3.8 |

Every non-abstained answer but two cited a passage; no answer cited a passage number outside
the context.

Paired tests per query (randomization p; relevance and answer rate over
all 100 claims, faithfulness over claims where both answers have one):

| comparison | faithfulness delta (p) | relevance delta (p) | answered delta (p) |
|---|---:|---:|---:|
| 32b vs 7b, bm25 | +0.057 (0.28) | -0.032 (0.33) | -0.04 (0.42) |
| 32b vs 7b, hybrid | +0.013 (0.81) | +0.012 (0.75) | +0.01 (1.00) |
| 32b vs 7b, bm25+rerank | +0.038 (0.55) | +0.000 (1.00) | +0.01 (1.00) |
| bm25+rerank vs bm25, 32b | +0.068 (0.03) | +0.068 (0.04) | +0.07 (0.11) |
| hybrid vs bm25, 32b | +0.017 (0.60) | +0.065 (0.02) | +0.08 (0.04) |
| bm25+rerank vs bm25, 7b | +0.034 (0.43) | +0.035 (0.23) | +0.02 (0.72) |
| hybrid vs bm25, 7b | +0.011 (0.82) | +0.020 (0.50) | +0.03 (0.45) |

### Findings

- **The 7B generator is as good as the 32B on this task** (superseded: scored against the
  original claim labels, the 32B is more accurate with the reranked retrievers; see "SciFact
  abstentions scored with the original claim labels" below). No difference between them is
  significant on any metric or retriever; the 32B leads on mean faithfulness in all six rows
  (by 0.004-0.070) but each gap is within noise at 100 claims. The 32B is also the judge, so
  any self-preference would favour it.
- **Retrieval quality carries through, weakly.** The retrievers that rank better (nDCG@5
  0.77 vs 0.72 for BM25) give the 32B generator more relevant answers and fewer abstentions
  (p 0.02-0.04). These are 21 uncorrected tests, so treat single p-values near 0.03 as
  suggestive. Among the five stronger retrievers, no answer metric separates them.
- **A third of the claims still end in "I don't know"** with every retriever, while recall@5
  is about 0.8. Part of that is honest (the retrieved passages mention the topic but do not
  settle the claim). The abstention rate is the biggest lever left on answer relevance.
- **Latency here is not a model property.** Both generators and the judge shared one GPU
  with 16 concurrent queries, and the 32B served judge calls at the same time, so the 32B
  latencies (8-14 s) include queueing. Measure latency in a separate, unloaded run.
- **Faithfulness is a lower bound for refuting answers**, as the judge cross-check showed;
  pipelines that refute more claims are penalised slightly.

## End-to-end benchmark on FiQA, local inference (2026-12-17)

`configs/rag_fiqa_e2e.yaml`: 100 FiQA test questions (asked verbatim), 256-token chunks,
BM25, e5-large-v2, the tuned hybrid and e5 + reranker, top 5 chunks to Qwen2.5-32B-AWQ or
Qwen2.5-7B (answer prompt `v2`), judged by the 32B model. About 14 minutes on local vLLM.

| pipeline | nDCG@5 | abstained | faithfulness | relevance | relevance (answered) | latency s |
|---|---:|---:|---:|---:|---:|---:|
| bm25 -> 32b | 0.208 | 43% | 0.966 | 0.415 | 0.719 | 7.4 |
| bm25 -> 7b | 0.208 | 20% | 0.949 | 0.495 | 0.619 | 2.9 |
| e5 -> 32b | 0.418 | 35% | 0.997 | 0.505 | 0.769 | 6.0 |
| e5 -> 7b | 0.418 | 8% | 0.969 | 0.603 | 0.649 | 3.0 |
| hybrid -> 32b | 0.415 | 34% | 0.997 | 0.510 | 0.773 | 6.3 |
| hybrid -> 7b | 0.415 | 8% | 0.971 | 0.640 | 0.696 | 2.9 |
| e5+rerank -> 32b | 0.421 | 31% | 1.000 | 0.535 | 0.768 | 8.0 |
| e5+rerank -> 7b | 0.421 | 7% | 0.952 | 0.627 | 0.675 | 3.1 |

The paired tests against `bm25 -> 32b` are in `runs/rag_fiqa_e2e-9bcaaf69b664/results.md`.
Highlights: every dense or hybrid pipeline beats it on relevance (32B +0.09 to +0.12, p
0.007-0.06; 7B +0.19 to +0.23, p < 0.001); no faithfulness difference is significant.

### Findings

- **The generators trade answer rate for answer quality.** On FiQA the 7B model answers
  92-93% of questions with a dense retriever, while the 32B answers 65-69%. The 7B wins on mean
  relevance (abstentions count as 0), but its non-abstained answers are rated lower (0.65-0.70
  vs 0.77) and slightly less faithful. Which one is "better" depends on the cost of a wrong
  answer versus a refusal; reports should keep showing both columns. On SciFact the two
  abstained equally, so this is a property of open questions, not of the model alone.
- **Retrieval matters more here than on SciFact.** BM25 is far behind on FiQA (nDCG@5 0.21
  vs 0.42), and that gap carries through to the answers: the 32B abstains more and is rated
  less relevant with BM25 contexts. Among e5, the hybrid and e5 + reranker, answer metrics do
  not separate, just as their retrieval scores do not.
- **Faithfulness is near the ceiling (0.95-1.00).** FiQA answers paraphrase forum posts, and
  the judge seldom finds an unsupported claim. It is the least informative metric here.
- The 32B is also the judge, so its lead on relevance (answered) could include
  self-preference; the Groq cross-check above found the two judges close on relevance.

## Unloaded latency of the end-to-end grids (2026-12-24)

**Setup.** The pipelines of `configs/rag_scifact_e2e.yaml` and `configs/rag_fiqa_e2e.yaml` on
the first 30 queries of each, one query at a time, with no judge and no answer cache. Both vLLM
servers were up on one GPU (Qwen2.5-32B-AWQ at 0.45, Qwen2.5-7B at 0.25 of its memory), but only
one request was in flight at any moment. Generation is the duration of the successful request,
as recorded by the generator. Retrieval was timed separately, one search per query after a
warm-up, with document embeddings cached and the query embedded per search. Medians, in
seconds (scratch script `runs/grid_latency.py`).

| pipeline | SciFact generation (p90) | SciFact total | FiQA generation (p90) | FiQA total |
|---|---:|---:|---:|---:|
| bm25 -> 32b | 1.41 (2.17) | 1.41 | 0.87 (2.92) | 0.87 |
| bm25 -> 7b | 0.91 (1.63) | 0.91 | 1.04 (1.40) | 1.04 |
| e5 -> 32b | 1.25 (2.09) | 1.26 | 1.82 (3.03) | 1.83 |
| e5 -> 7b | 1.08 (1.92) | 1.08 | 1.17 (1.45) | 1.18 |
| hybrid -> 32b | 1.20 (2.16) | 1.20 | 1.81 (2.49) | 1.82 |
| hybrid -> 7b | 0.97 (1.71) | 0.97 | 1.18 (1.54) | 1.19 |
| bm25+rerank -> 32b | 1.46 (2.10) | 1.69 | | |
| bm25+rerank -> 7b | 1.03 (1.99) | 1.27 | | |
| e5+rerank -> 32b | 1.21 (2.00) | 1.45 | 2.08 (2.89) | 2.31 |
| e5+rerank -> 7b | 1.01 (1.62) | 1.25 | 1.37 (1.62) | 1.58 |
| hybrid+rerank -> 32b | 1.09 (1.84) | 1.33 | | |
| hybrid+rerank -> 7b | 0.96 (1.67) | 1.20 | | |

### Findings

- **Unloaded, every pipeline answers in about 1-2 s.** The 8-14 s of the 32B in the benchmark
  tables above was queueing behind 16 concurrent queries and the judge, not model speed.
- **The 7B is only modestly faster.** Its median is 1.1-1.6x lower than the 32B's on the same
  retriever, even though it writes longer answers (80-95 completion tokens on average against
  54-63 on SciFact). The 32B's p90 is clearly worse (1.8-3.0 s against 1.4-2.0 s). The exception is
  FiQA with BM25, where the 32B abstains on half of the questions; its fixed one-line
  abstention brings the median down to 0.87 s.
- **Retrieval is negligible except for the reranker.** BM25, e5 and the hybrid each take at
  most 0.01 s per query. The cross-encoder rescoring 100 chunks adds 0.19-0.24 s, which is 8-20%
  of an answer's total time.
- Abstention rates on these 30-query subsets (SciFact 33-47%, FiQA 7-50%) follow the full
  runs: on FiQA the 7B answers far more often than the 32B.

## Faithfulness judge prompt v2 (2026-12-19)

Judges using faithfulness prompt `v1` treat a claim that the answer *refutes* as one of the
answer's own claims and mark it unsupported. As a result, a correct refutation scores as
unfaithful. To measure this, I hand-labelled 100 SciFact answers from the end-to-end runs
(answer prompt `v2`, both generators, half of them refutations) as fully faithful or not.
An answer counts as fully faithful when the passages state or directly imply every statement
in it, including its verdict on the claim. The labels are in
`tests/fixtures/faithfulness_labels.jsonl`, each with a one-line reason; 25 are marked
borderline.

- **dev** (60 answers): used to try six prompt variants.
- **test** (40 answers): labelled after the prompt was chosen and scored once. No test answer
  comes from the same generator for the same claim as a dev answer.
- **What did not work:** rewording the instructions (showing the question, "never list the
  rejected claim") did not stop the 32B judge from listing rejected claims.
- **What worked:** changing the reply format. For each statement, `v2` asks whether the answer
  **asserts or rejects** it, and whether the passages **support it, contradict it or are
  silent** on it. Support is derived from the two answers.

The table shows, for the local Qwen2.5-32B-Instruct-AWQ judge, the share of answers judged
fully faithful and the agreement with the hand label:

| set | answers | hand: fully faithful | v1: fully faithful | v1 agreement | v2: fully faithful | v2 agreement |
|---|---:|---:|---:|---:|---:|---:|
| dev, refutations | 30 | 0.63 | 0.37 | 0.53 | 0.77 | 0.67 |
| dev, other | 30 | 0.77 | 0.97 | 0.73 | 0.93 | 0.77 |
| test, refutations | 20 | 0.75 | 0.40 | 0.55 | 0.75 | 0.70 |
| test, other | 20 | 0.85 | 1.00 | 0.85 | 0.95 | 0.80 |
| test, all | 40 | 0.80 | 0.70 | 0.70 | 0.85 | 0.75 |

### Findings

- **v2 removes the refutation bias.** Of the 50 refutations, v1 calls 38% fully faithful; v2
  calls 76%; my hand labels give 68%. This matters for comparisons, because the share of
  refutations differs between pipelines: answer prompt `v2` refutes about twice as often as
  `v1`.
- **The bias does not depend on the judge model.** I also scored the 40 test answers with
  gpt-oss-120b on Groq (`reasoning_effort=low`, 80 requests). On refutations it agrees with the
  hand label on 40% of answers with v1 (9 faithful refutations flagged) and on 70% with v2.
  Overall agreement is 0.62 with v1 and 0.78 with v2.
- **The overall gain is small and not significant.** On test, v2 agrees with the hand label on
  30 of 40 answers and v1 on 28 (exact McNemar p = 0.75). v2 wrongly flags fewer faithful
  answers (4 vs 8) but misses more unfaithful ones (6 vs 4).
- **Neither judge catches subtle errors.** Both pass most answers that misread a passage,
  present a correlation as a cause, or reason from outside knowledge.
- **The judge cannot rank the two generators.** By hand, the 32B generator is fully faithful on
  82% of its 50 labelled answers and the 7B generator on 66%. The judges see no real gap:
  v1 gives both 68%, and v2 gives 86% vs 84%.
- **Re-judging the 12-pipeline SciFact grid with v2 reverses the generator order.** Mean
  faithfulness rises by 0.07-0.15 per pipeline. With v1 the four best pipelines all use the
  32B generator; with v2, three 7B pipelines come first. Given the previous finding, neither
  order should be reported.
- **The answer-prompt comparison holds under both judges.** On e5, answer prompt `v2` scores
  above `v1` with either judge: 0.907 vs 0.888 with judge v1, 0.986 vs 0.968 with judge v2.
- **FiQA is not validated.** On 30 FiQA answers, v2 is slightly stricter than v1 (25 vs 28
  fully faithful): it flags unsupported advice such as "consider consulting a lawyer", which
  v1 ignores. There are no hand labels for FiQA.

Judge prompt `v2` became the default after review (2026-12-28). `v1` stays selectable with
`prompt_version: v1`; the end-to-end and answer-prompt configs pin it, so their tables above
are reproduced from the judgement cache.

## A stronger or multi-sample judge? (2026-12-25)

The previous section left one question open: can any judge rank the two generators on
faithfulness? By hand, Qwen2.5-32B is fully faithful on 82% of its 50 labelled answers and the
7B on 66%. I scored the same 100 hand-labelled SciFact answers (60 dev, 40 test) with several
judge variants. All but the last used the local Qwen2.5-32B judge:

- **Sampling.** Faithfulness prompt `v2`, 7 samples at temperature 0.8. An answer counts as
  fully faithful when at least *m* of the 7 samples say so; *m* was chosen on dev.
- **A "check" field.** Before each stance, the judge writes one or two sentences comparing the
  statement with the passages, with a list of typical errors (other population, correlation
  read as cause, hypothesis read as finding, detail no passage mentions).
- **A "quote" field.** For each statement, the judge copies the passage words that state it.
  Optionally, a support or contradict stance counts only if the quote really occurs in the
  passages.
- **A stronger model.** gpt-oss-120b on Groq with `reasoning_effort=high`, on the 40 test
  answers. The run stopped after 24 answers: Groq's rate limits allow about one such request
  per minute, and requests began to fail. Six of the 24 replies were empty or invalid JSON.

| judge | agreement, dev (60) | agreement, test (40) | unfaithful caught (of 26) | faithful flagged (of 74) | fully faithful, 32B / 7B |
|---|---:|---:|---:|---:|---:|
| hand labels | 1.00 | 1.00 | 26 | 0 | 0.82 / 0.66 |
| `v2`, greedy | 0.77 | 0.75 | 8 | 6 | 0.88 / 0.84 |
| `v2`, 7 samples, at least 5 agree | 0.72 | 0.75 | 8 | 9 | 0.86 / 0.80 |
| `v2`, 7 samples, all 7 agree | 0.68 | 0.72 | 8 | 12 | 0.82 / 0.78 |
| "check" field, greedy | 0.67 | 0.75 | 3 | 7 | 0.92 / 0.88 |
| "quote" field, greedy | 0.73 | 0.62 | 12 | 17 | 0.74 / 0.68 |
| "quote" field, quotes verified | 0.65 | 0.47 | 15 | 31 | 0.54 / 0.54 |
| "quote" field, 7 samples, at least 4 agree | 0.68 | 0.47 | 18 | 32 | 0.54 / 0.46 |

The `v2`, greedy row is a separate judge pass from the table in the previous section, with
the same prompt and model at temperature 0. Greedy decoding on vLLM is not bit-exact across
batches, so a few answers flip between the passes: dev agreement 0.77 here vs 0.72 there,
and 32B / 7B fully faithful 0.88 / 0.84 vs 0.86 / 0.84. Either pass leaves the generators
within a few points of each other, against 16 points by hand.

On the 24 test answers that gpt-oss-120b (reasoning high) judged, it agrees with the hand label
on 16, against 18 for the greedy `v2` 32B judge on the same answers. It catches 1 of the 5
unfaithful answers there; the 32B judge catches 2.

### Findings

- **No variant ranks the generators.** Every judge puts the two generators within 0.08 of
  each other, while the hand labels separate them by 0.16. On the 40 held-out answers, every
  variant rates the 7B at least as high as the 32B; by hand the 32B is ahead there by 0.10.
- **The judge misses most unfaithful answers.** Greedy `v2` catches 8 of 26, and sampling
  does not catch a single extra one. Of the 18 that greedy `v2`, the "check" variant and
  sampled `v2` all miss, 8 are clear errors and 10 are borderline:
  - misreadings of a passage (a confidence interval that includes 1 read as an association;
    an activator-inhibitor pair read as its denial);
  - facts from outside knowledge;
  - a passage on one topic presented as evidence for another.
  These are the errors that require reading the passage closely, and the 32B judge reads them
  the way the generator did.
- **Strictness only trades one error for another.** The quote prompt and its sampled
  version catch more unfaithful answers (12-18), but they also flag 17-32 faithful ones, and
  test agreement drops to 0.47-0.62. Verifying the quotes makes it worse: the judge often
  paraphrases or joins quotes with "...", so correct support gets rejected.
- **Asking for reasoning makes the judge more lenient.** The "check" field catches only 3
  unfaithful answers: the judge talks itself into support.
- **Sampling adds no signal.** As a score, the share of samples that call an answer fully
  faithful separates faithful from unfaithful answers barely better than chance: AUC 0.58 for
  `v2` and 0.64 for the quote prompt, on all 100 answers.
- **Decision.** Generator faithfulness stays out of the reports. Judge prompt `v2` stays the
  recommended prompt for SciFact; none of the variants beats it on held-out agreement. A judge
  that could rank these generators would need to be clearly stronger than the generators
  themselves, and Groq's daily limits do not allow running such a judge over a full grid.

Scripts: `runs/judge_multi.py` (conditions and cached replies), `runs/judge_multi_report.py`,
`runs/judge_multi_misses.py`, `runs/judge_groq_partial.py`.

## Agentic vs plain pipeline with the tuned retrievers (2026-12-22)

The agent (`docs/agent.md`) now runs inside `rag-lab run`: a pipeline with an `agent:`
section runs the loop over its retriever. Its answers are judged against the passages the
agent answered from, and whole agent runs are cached. The first comparison
(2026-12-21) used BM25. This one uses the two tuned retrievers:
- **hybrid**: BM25 + e5-large-v2, with RRF weights tuned on dev/train.
- **fused**: that hybrid reranked by bge-reranker-v2-m3, then fused with its first-stage
  order, also tuned on dev/train.

Setup:
- 100 test queries per dataset, 256-token chunks, top 5 passages per answer.
- Qwen2.5-32B-Instruct-AWQ on local vLLM writes the answers (answer prompt `v2`), plans the
  agent's searches and judges (judge prompt `v2`).
- Agent defaults: up to 3 sub-queries, 3 rounds and 5 hits per search, with citation checks.
- Configs: `configs/rag_scifact_agent.yaml` and `configs/rag_fiqa_agent.yaml`.

Paired tests use plain hybrid as the baseline. The tables show the 100-query runs; the
latency columns come from a separate unloaded run (below).

| dataset | pipeline | nDCG@5 | answered | relevance | faithfulness | LLM calls | tokens | unloaded latency s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | bm25 | 0.716 | 59% | 0.545* | 0.929 | 1.0 | 1854 | 1.40 |
| SciFact | hybrid | 0.767 | 67% | 0.610 | 0.898 | 1.0 | 1760 | 1.37 |
| SciFact | hybrid, agent | 0.753 | 66% | 0.603 | 0.923 | 3.9 | 4620 | 4.09 |
| SciFact | fused | 0.797 | 64% | 0.580 | 0.933 | 1.0 | 1848 | 1.44 |
| SciFact | fused, agent | 0.780 | 67% | 0.608 | 0.889 | 3.9 | 4778 | 5.25 |
| FiQA | bm25 | 0.208 | 57% | 0.415* | 0.946 | 1.0 | 1463 | 1.45 |
| FiQA | hybrid | 0.415 | 66% | 0.510 | 0.985 | 1.0 | 1066 | 1.50 |
| FiQA | hybrid, agent | 0.384 | 68% | 0.517 | 0.967 | 3.9 | 3103 | 4.15 |
| FiQA | fused | 0.432 | 68% | 0.525 | 0.980 | 1.0 | 1224 | 1.51 |
| FiQA | fused, agent | 0.400 | 67% | 0.520 | 0.974 | 3.9 | 3514 | 5.20 |

\* significantly below plain hybrid (p < 0.05). How to read the columns:
- **nDCG@5** is computed on the passages the answer was given. For the agent, these are the
  top 5 of its evidence pool.
- **faithfulness** is a mean over answered questions only, so the pipelines are compared on
  slightly different sets.
- **LLM calls and tokens** are per query and exclude the judge.

Latency is measured in a separate unloaded run: 30 queries, one at a time, no caches, no
judge (`runs/agent_latency.py`). The 100-query runs used 16 concurrent workers, and some plain
answers came from caches written under load, so their latencies are not comparable. In those
runs the agent's 25-41 s per SciFact query mostly measures queueing.

### Findings

- **The agent does not improve any answer metric with the tuned retrievers.**
  - Against plain hybrid, the agent changes the answer rate by -0.01 to +0.02 and relevance
    by -0.007 to +0.010. All p-values are above 0.7.
  - Faithfulness, paired on the questions both pipelines answer, differs by at most 0.022
    (agent on hybrid, FiQA, p = 0.08).
  - This repeats the BM25 result of 2026-12-21. The retrievers are better now, but the
    agent still adds nothing measurable.
- **It costs about 2.6-2.9x the tokens and 2.8-3.6x the unloaded latency.** That is about
  3.9 model calls and 4.4-4.7 searches per query. With the fused retriever, each search also
  runs the cross-encoder, which is why its agent is the slowest.
- **The agent's evidence pool ranks worse than the tuned retriever alone.** nDCG@5 of the
  answer passages falls by 0.014-0.017 on SciFact and by 0.031-0.032 on FiQA. The pool fuses
  the searches with plain, unweighted RRF (`rrf_k=10`, 5 hits each), so sub-query hits push
  out lower-ranked hits of the tuned first search. Weighting the first search higher in the
  pool's fusion, tuned on dev/train, should shrink this loss. Simply keeping the first
  search's passages would not work: with 5 hits per search and 5 answer passages, that
  makes the agent identical to the plain pipeline.
- **More evidence rarely changes the outcome.**
  - The agent answers from a different passage set for 64-65% of SciFact claims and 94-97%
    of FiQA questions.
  - Yet only 5 of 100 SciFact outcomes flip between answering and abstaining, in either
    direction. On FiQA it is 9-16, which nets out to about zero.
- **The stop decision still predicts abstention.**
  - SciFact: when the agent judged the evidence sufficient (54 claims), the generator
    abstained on 3-4. When the agent gave up (no new evidence or out of rounds, 46 claims),
    it abstained on 29-31.
  - FiQA: 15 of 77 against 17 of 23 (hybrid).
  - The planner and the generator agree on what the passages lack. More searching does not
    fill that gap, which again points at the answer prompt or the generator rather than
    retrieval.
- **Citation checks pass almost always.** The verifier finds 95-98% of checked citations
  supported, and all 1,161 planning, decision and verification replies parsed.

Plain fused retrieval is the best plain pipeline on nDCG (0.797 / 0.432). Its answer metrics
are not significantly different from hybrid. Given these results, the agent is not worth its
cost on these datasets in its current form.

Runs: `runs/rag_scifact_agent-7e2d095946ea/` and `runs/rag_fiqa_agent-5dea430bd7e9/`
(`results.md`, `answers.jsonl`, `traces.jsonl`). Unloaded latency:
`runs/rag_*_agent_latency.md`.

## SciFact abstentions: answer prompt v3 and a stronger generator (2026-12-23)

About a third of SciFact claims end in "I don't know" with every retriever and both local
generators. I tried two levers on 100 SciFact *train* claims; the test claims stay untouched.
Setup: the tuned hybrid, top 5 chunks, judge prompts `v2`
(`configs/rag_scifact_train_prompts.yaml`).

**Where the abstentions happen.** With prompt `v2`, Qwen2.5-32B abstains on 43 of 100 claims:
- 32 of the 85 claims with a relevant abstract among the passages;
- 11 of the 15 without one.

In 29 of those 32 the generator saw every chunk of the relevant abstract, so a missing
chunk is not the cause. I read all 32:
- Most abstracts do not settle the claim. The claim names a number, a population or a
  mechanism the abstract never mentions (for example "90% of SIDS deaths happen before 6
  months" against an abstract on SIDS risk factors).
- A handful follow from the abstract with one step of inference or a synonym. For example,
  cold-induced "alternative activation" of macrophages is the claim's "M2-like phenotype".
  The model declined these because they are not stated in the claim's words.

**Answer prompt `v3`** (opt-in) allows answers that follow directly from the passages or
state the answer in other words. It also allows background knowledge for terms only:
synonyms and standard definitions.

| answer prompt | abstained | faithfulness | relevance | relevance (answered) |
|---|---:|---:|---:|---:|
| v2 | 43% | 0.904 | 0.525 | 0.912 |
| v3 | 42% | 0.883 | 0.527 | 0.886 |

Paired against `v2`: answered +0.01 (p = 1.0), relevance +0.002 (p = 1.0), faithfulness
+0.031 on the 58 claims both answer (p = 0.23). Four claims flip:
- two new answers that hold up (a refutation from response durations, an ATF4 claim);
- one new abstention on a claim the passages refute;
- one "I don't know ... but none provide ..." answer, which the abstention detector counted
  as answered (fixed in v0.1.0; the table counts it as an abstention).

The synonym case above still abstains under `v3`, with the reason "does not specify the
M2-like phenotype". An earlier draft without the terminology rule gave the same rates.
**The prompt is not the lever for Qwen2.5-32B; `v3` is not adopted.**

**A stronger generator abstains just as often.** On the first 60 of these train claims
(`configs/rag_scifact_train_generators.yaml`, answer prompt `v2`), gpt-oss-120b on Groq
(`reasoning_effort=low`, 60 requests) abstains on 42% against 43% for Qwen2.5-32B
(answered +0.017, p = 1.0; relevance +0.008, p = 0.92). The two models abstain on largely
the same claims: they agree on 53 of 60 (both abstain on 22, Cohen's kappa 0.76).
gpt-oss-120b cites a passage in only 91% of its answers.

**Likely explanation: many of these claims cannot be settled from their abstract.** BEIR's
SciFact keeps every claim of the original splits: the train qrels cover all 809 train claims
and the test set has all 300. As far as I know, the original data labels a sizeable share of
claims (roughly a third) "not enough info": the claim cites the document, but the abstract
neither supports nor contradicts it. On those claims "I don't know" is the right answer. That
would explain a stable one-third abstention rate across retrievers, prompts and generators.
BEIR's qrels drop the labels, so this needed the original SciFact claim files to confirm; the next section does so. A lower
SciFact abstention rate therefore does not count as an improvement.

Raw runs: `runs/rag_scifact_train_prompts-5290f7269104/`,
`runs/rag_scifact_train_generators-b5fe251a3dba/` (hand-read abstentions in
`abstentions.txt`; scripts `runs/abstain_v3_dump.py`, `runs/abstain_chunks.py`).

## SciFact abstentions scored with the original claim labels (2026-12-28)

The original SciFact labels (`allenai/scifact`, parquet conversion in the offline cache) confirm
the explanation above. BEIR's test queries are the 300 original *validation* claims and its
train queries the 809 training claims; 37% and 38% of them are "not enough info" (NEI): the
claim cites the abstract, but the abstract neither supports nor contradicts it. Among the
first 100 test claims used by every benchmark, 45 are SUPPORT, 20 CONTRADICT and 35 NEI.

**Scoring.** `rag-lab eval verdicts <run dir>` reads a saved run, no model is called. Each
answer becomes a verdict: an abstention, or an answer saying the passages neither support nor
refute the claim, is NEI; "supported" and "refuted" answers are SUPPORT and CONTRADICT;
"partially supported" answers (1-2 per pipeline) have no verdict and count as wrong. The
stance comes from a few rules on the first sentence that states one (`rag_lab.eval.verdicts`).
I read a random sample of 72 distinct answers from the SciFact runs: 15/15 "supported",
15/15 "refuted" and 12/12 "partially" stances were right; of 12 "neither" stances, one was a
refutation stated after a "do not support" opener; the 2 answers with no recognisable stance
both implied support.

**Most abstentions are correct.** On the 12-pipeline test grid (answer prompt `v2`):

| pipeline | abstained: SUPPORT | CONTRADICT | NEI | abstentions on NEI claims | NEI claims with a NEI verdict | verdict accuracy |
|---|---:|---:|---:|---:|---:|---:|
| bm25 -> qwen2.5-32b | 18% | 25% | 80% | 0.68 | 0.83 | 0.78 |
| e5 -> qwen2.5-32b | 11% | 20% | 71% | 0.74 | 0.80 | 0.82 |
| hybrid -> qwen2.5-32b | 9% | 15% | 74% | 0.79 | 0.83 | 0.85 |
| bm25+rerank -> qwen2.5-32b | 9% | 5% | 83% | 0.85 | 0.83 | **0.87** |
| e5+rerank -> qwen2.5-32b | 9% | 10% | 80% | 0.82 | 0.86 | 0.86 |
| hybrid+rerank -> qwen2.5-32b | 9% | 15% | 80% | 0.80 | 0.86 | 0.86 |
| bm25 -> qwen2.5-7b | 11% | 25% | 77% | 0.73 | 0.83 | 0.76 |
| e5 -> qwen2.5-7b | 9% | 30% | 80% | 0.74 | 0.83 | 0.78 |
| hybrid -> qwen2.5-7b | 9% | 20% | 74% | 0.76 | 0.74 | 0.77 |
| bm25+rerank -> qwen2.5-7b | 9% | 30% | 71% | 0.71 | 0.71 | 0.75 |
| e5+rerank -> qwen2.5-7b | 11% | 25% | 69% | 0.71 | 0.69 | 0.72 |
| hybrid+rerank -> qwen2.5-7b | 9% | 30% | 69% | 0.71 | 0.69 | 0.73 |

- **The one-third abstention rate is mostly right.** 68-85% of abstentions fall on NEI
  claims. With the reranked retrievers and the 32B generator, about 5-7 of 100 claims are
  wrong abstentions (4 SUPPORT, 1-3 CONTRADICT), while 80-83% of NEI claims are abstained on.
  Lowering the abstention rate further would mostly turn correct abstentions into wrong
  answers.
- **Verdict accuracy separates the generators where the faithfulness judge could not.**
  32B minus 7B, paired per retriever (randomization test): BM25 +0.02 (p = 0.80), e5 +0.04
  (p = 0.46), hybrid +0.08 (p = 0.06), and with the reranker +0.12 (p = 0.005), +0.14
  (p < 0.001), +0.13 (p = 0.002). The 7B model mostly loses on CONTRADICT claims (55-70%
  right vs 65-90%) and answers NEI claims more often. This matches the hand labels
  (fully faithful 82% vs 66%) that both judge prompts missed.
- **Better retrieval helps the 32B generator, not the 7B.** Against `hybrid+rerank ->
  qwen2.5-32b` (0.86), BM25 is -0.08 (p = 0.04); e5 and the plain hybrid are within 0.04
  (n.s.). The 7B gets no better with reranking (0.72-0.78 throughout).
- **Answer prompt `v2` is confirmed.** On the 50-claim prompt comparison, `v1` abstains on 87%
  of CONTRADICT claims and scores 0.68; `v2` scores 0.90 (+0.22, p = 0.003).
  `v3` on 100 train claims: 0.77 vs 0.81 for `v2` (p = 0.13), not adopted.
- **gpt-oss-120b is less accurate than Qwen2.5-32B** on the 60 train claims: 0.77 vs 0.88
  (p = 0.04); it answers more NEI claims (73% vs 83% NEI verdicts) and abstains on more
  SUPPORT claims.
- **The agent changes nothing.** Hybrid and fused-reranked plain pipelines score 0.85 / 0.86,
  their agent versions 0.85 / 0.85 (all p = 1.0).

Verdict accuracy is the headline SciFact answer metric from now on; it needs no judge. FiQA
has no comparable labels.

Reproduce: `uv run rag-lab eval verdicts runs/rag_scifact_e2e-<hash> --baseline
"hybrid+rerank -> qwen2.5-32b"` (and likewise for the other SciFact runs).
