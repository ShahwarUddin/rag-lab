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

Judge prompt `v2` is opt-in (`prompt_version: v2`). `v1` stays the default until this is
reviewed.
