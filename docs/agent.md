# Agentic RAG (`rag_lab.agent`)

## How it works

`Agent(retriever, generator, chat, AgentConfig(...)).run(question, query=None)` returns the
answer, the citation checks and an `AgentTrace` of every step:

1. **decompose** (`decompose=True`): the chat model writes at most `max_queries` standalone
   search queries. The question itself (or `query`, when the question wraps the raw query in a
   template such as SciFact's "supported or refuted?") is always searched first.
2. **retrieve**: each query fetches `k` hits. Every hit joins one evidence pool ranked by
   reciprocal rank fusion (`rrf_k=10`) over all searches so far, so passages that several
   queries find rise to the top. `first_search_weight` (default 1.0) multiplies the first
   search's contribution; see "Weighting the first search" below.
3. **decide**: the model reads the top `max_contexts` passages and replies
   `{"sufficient", "missing", "query"}`. The loop stops when the evidence suffices, after
   `max_rounds` rounds, when a search adds no new passage, or when the model repeats a query
   or gives none.
4. **answer**: any `Generator` answers from the top `max_contexts` passages.
5. **verify** (`verify=True`): the model checks every pair of cited sentence and cited passage.
   The verdicts are in `AgentResult.citation_checks`.
6. **repair** (`on_unsupported`, default `"report"`): what happens to citations the verifier
   rejects. `"report"` leaves the answer alone. `"drop"` removes the rejected markers and
   keeps the sentences. A marker used as a noun is rewritten so the sentence still reads:
   "Passages [1] and [2] show X" becomes "Passage [1] shows X", and "According to [2], X"
   becomes "According to a passage, X" (`rag_lab.agent.citations`). `"reanswer"` answers again without the passages that supported
   none of their citations, fills the free slots from the evidence pool, verifies the new
   answer and drops whatever still fails. A passage that supports one sentence stays, so
   `"reanswer"` falls back to `"drop"` when no passage fails everywhere. The first answer is in
   `AgentResult.draft` and the removed citations in `AgentResult.dropped`. A `repair` trace
   step records the mode, the removed passages and the final text; it is not a model call.

The prompts are versioned under `src/rag_lab/agent/prompts/` (`decompose_v1`, `decide_v1`,
`verify_v1`). A malformed reply never raises: it is stored in `TraceStep.error` and the loop
falls back (no sub-queries, stop, or no verdict). With `decompose=False, max_rounds=1` the
agent makes no planning call and answers from plain top-`max_contexts` retrieval. The
comparison below uses that setting as its baseline.

## First run (2026-12-21)

Setup:
- 100 SciFact test claims and 100 FiQA test questions (the first 100 of each).
- BM25 over whole documents.
- `k=5`, `max_contexts=5`, answer prompt `v1`.
- Local Qwen2.5-32B-Instruct-AWQ on vLLM as both the generator and the agent's chat model.
- Agent defaults: 3 sub-queries, at most 3 rounds.
- Both arms run the citation check.

Columns:
- `hit` / `recall`: a relevant document is among the 5 answer passages (`hit`), and the
  share of relevant documents there (`recall`).
- `abstain`: the generator says "I don't know" (`is_abstention`).
- `cites ok`: the verifier's share of supported citations.
- `tokens`: all calls per question, including answering.
- `s`: median summed step latency per question, 4 questions in flight on one GPU.

| dataset | arm | hit | recall | abstain | cites ok | searches | LLM calls | tokens | s |
|---|---|---|---|---|---|---|---|---|---|
| SciFact | plain | 0.81 | 0.78 | 57% | 0.99 | 1.0 | 1.4 | 2244 | 2.0 |
| SciFact | agent | 0.85 | 0.83 | 56% | 0.98 | 4.9 | 3.9 | 5360 | 8.8 |
| FiQA | plain | 0.34 | 0.22 | 49% | 0.90 | 1.0 | 1.5 | 2164 | 1.9 |
| FiQA | agent | 0.37 | 0.22 | 43% | 0.96 | 4.8 | 4.0 | 4638 | 8.1 |

Paired randomization tests, agent minus plain:

| dataset | hit | recall | abstain |
|---|---|---|---|
| SciFact | +0.04 (p = 0.29) | +0.05 (p = 0.10) | -0.01 (p = 1.0) |
| FiQA | +0.03 (p = 0.58) | -0.00 (p = 0.84) | -0.06 (p = 0.27) |

Findings:
- **No significant gain yet, at a real cost.** Every difference is within noise at n = 100.
  The agent costs about 2.3x the tokens and 4x the latency.
- **Every reply parsed.** All 683 planning, decision and verification replies were valid JSON
  (vLLM JSON mode), and no step recorded an error.
- **The stop decision predicts the answer.** On SciFact, the generator abstains on 11 of the
  50 questions where the agent judged the evidence sufficient. It abstains on 45 of the 50
  where the agent gave up, either by running out of rounds or by finding nothing new. FiQA
  shows the same pattern: 17 of 60 against 26 of 40.
- **SciFact abstentions are not a retrieval problem.** In 37 of the 50 SciFact runs where the
  agent gave up, a relevant abstract was already among the passages. Searching more rarely
  changes the answer: only 3 abstentions flip between the arms. This agrees with the M2
  finding that these abstentions are the model's own judgement.
- **Where the agent may help: FiQA.** FiQA's relevant answers are harder to reach. There the
  agent answers 6 more questions and has fewer answers with an unsupported citation (3 vs 11).
  Neither difference is significant yet.

Raw records and traces: `runs/2026-12-21-agent-smoke/` (script `runs/agent_smoke.py`).

## In the experiment runner (2026-12-22)

Any pipeline in a `rag-lab run` config can run through the agent by adding an `agent:`
section, which takes the fields of `AgentConfig`:

```yaml
pipelines:
  - {retriever: hybrid, generator: qwen2.5-32b}
  - {retriever: hybrid, generator: qwen2.5-32b, agent: {max_rounds: 3}}
```

- **Naming:** the pipeline is reported as `hybrid -> qwen2.5-32b (agent)`; `label:` overrides
  the name.
- **Chat model:** `chat:` names another generator whose model makes the planning and
  verification calls. The default is the pipeline's own generator.
- **Passages:** `max_contexts` must equal the experiment's `top_k`, so the answer and the
  retrieval metrics see as many passages as the plain pipelines.
- **Caching:** whole agent runs are cached by corpus, retriever lineage, models, loop settings
  and question.
- **Outputs:** every trace and citation check goes to `traces.jsonl`, and `results.md` adds LLM
  calls, tokens, latency, searches, stop reasons and the verifier's citation support.

The comparison with the tuned retrievers and judge prompt v2 is in `docs/results.md`
("Agentic vs plain pipeline with the tuned retrievers"). Again it finds no gain, at 2.6-2.9x
the tokens. It also finds that the evidence pool's RRF ranks the answer passages worse than
the tuned retriever alone.

Follow-ups, both done below:
- Give the first search a higher weight in the pool's fusion (tuned on dev/train), then
  re-measure ("Weighting the first search": no weight beats plain retrieval).
- Act on failed citation checks, for example by re-answering without the unsupported passages
  ("Acting on rejected citations": dropping them is the useful mode).

## Acting on rejected citations (2026-12-23)

Setup:
- 100 SciFact test claims and 100 FiQA test questions.
- The tuned BM25 + e5 hybrid over 256-token chunks (`configs/rag_*_e2e.yaml`), top 5.
- Plain mode (`decompose=False, max_rounds=1`), answer prompt `v2`.
- Local Qwen2.5-32B-Instruct-AWQ as generator and verifier, `on_unsupported="reanswer"`.
  The draft, both verdict sets and the re-answer are all in the trace, so `"drop"` is the
  draft with its rejected markers removed.
- Re-answered questions judged before and after with judge prompt `v2`.

| dataset | answered | citations | supported | answers with a rejected citation | re-answered |
|---|---|---|---|---|---|
| SciFact | 67 | 134 | 121 of 128 verdicts (95%) | 7 | 1 |
| FiQA | 66 | 240 | 229 of 239 verdicts (96%) | 7 | 4 |

Findings:
- **Rejections are rare.** 7 of 100 questions on each dataset (about 10% of the answers
  given) carry a rejected citation, which bounds any effect. All 138 verify replies parsed. The verifier gave no verdict for 7
  citations.
- **The verifier is right most of the time, not always.** I read all 17 rejected pairs.
  - In 10, the passage does not state the cited sentence. These are mostly advice
    ("cross-reference several sources") or conclusions the model drew itself.
  - 4 are borderline: an inference one step beyond the passage.
  - In 3, the verifier is wrong and the passage plainly supports the sentence. Examples:
    SciFact 384 (event rates by country income) and FiQA 6715 (who pays an IPO commission).
- **Dropping is cheap and mostly right.** It needs no extra call and keeps every sentence.
  On these 17 pairs it removes a wrong citation 10 times, a debatable one 4 times and a
  correct one 3 times.
- **Re-answering does not pay.** Only 5 answers qualify, because most rejected passages
  support another sentence and so stay. Two of the five were triggered by a wrong rejection,
  and those re-answers lost a supporting passage. Judge v2 on the five:
  - faithfulness 0.95 -> 0.87, relevance 0.80 -> 0.75;
  - no re-answer abstained;
  - n = 5, so this is anecdotal.
- **Recommendation.** Keep `"report"` as the default. Use `"drop"` when a displayed answer
  should not carry citations the verifier rejected, as in the demo. Do not use `"reanswer"`
  in benchmarks.

Raw records, traces and the reviewed pairs: `runs/2026-12-23-citation-repair/` (scripts
`runs/citation_repair.py`, `runs/citation_repair_report.py`).

**Still valid after the 2026-12-29 splitting fix.** The splitter now gives a marker after a
full stop to the next sentence when it is that sentence's subject ("context. [4] discusses
X"). That changes which statements the verifier is shown. Re-splitting every verified answer
in the stored traces gives exactly the same statement and passage pairs as before: 601 verify
steps from this section, the runner benchmark and the first agent run. So none of the
citation numbers in this document change. The pattern does occur in 58 of the 2,189 cached
generator answers, but those are either abstentions (34), which are never verified, or plain
pipeline answers (24), which never went through the verifier. Scripts:
`runs/resplit_traces.py`, `runs/resplit_pattern.py`.

## Weighting the first search (2026-12-25)

The agent benchmark showed that the pool's unweighted fusion ranks the answer passages below
the tuned retriever on its own (nDCG@5 -0.015 on SciFact, -0.03 on FiQA). The sub-queries'
hits push some of the first search's hits out of the top five. `first_search_weight` scales the
first search's RRF term. I tuned it on new agent traces:

- **Setup.** 100 SciFact train claims and 100 FiQA dev questions; the tuned hybrid and the
  fused reranked hybrid of the agent benchmark; default agent with Qwen2.5-32B, no citation
  check (`runs/pool_traces.py`).
- **Offline re-fusion.** `runs/pool_sweep.py` re-fuses every trace's searches with each weight.
  At weight 1 it reproduces the passages the agent answered from on all 400 traces (train/dev
  and the benchmark's test traces). This is an approximation: later searches were chosen after
  the model saw the weight-1 pool, and a re-run could pick other queries.
- **Weights compared.** 1 to 6. "First only" means the first search alone, which is the plain
  pipeline's top 5. With `k=5` and `rrf_k=10`, a weight above 15n/11 gives "first only" when
  there are n further searches. The default agent makes at most five (three sub-queries plus
  one per later round), so any weight above 6.8 does.

nDCG@5 of the answer passages (p: paired randomization test against weight 1):

| split | retriever | w=1 | w=2 | w=3 | w=6 | first only | first only vs w=1 |
|---|---|---:|---:|---:|---:|---:|---:|
| SciFact train | hybrid | 0.712 | 0.717 | 0.723 | 0.740 | 0.745 | +0.033 (p = 0.008) |
| SciFact train | hybrid+rerank+fused | 0.744 | 0.748 | 0.748 | 0.741 | 0.761 | +0.017 (p = 0.23) |
| FiQA dev | hybrid | 0.382 | 0.389 | 0.392 | 0.406 | 0.406 | +0.024 (p = 0.22) |
| FiQA dev | hybrid+rerank+fused | 0.433 | 0.452 | 0.444 | 0.452 | 0.450 | +0.017 (p = 0.40) |
| SciFact test | hybrid | 0.753 | 0.760 | 0.757 | 0.758 | 0.767 | +0.015 (p = 0.25) |
| SciFact test | hybrid+rerank+fused | 0.780 | 0.788 | 0.793 | 0.794 | 0.797 | +0.016 (p = 0.21) |
| FiQA test | hybrid | 0.384 | 0.410 | 0.412 | 0.406 | 0.415 | +0.030 (p = 0.08) |
| FiQA test | hybrid+rerank+fused | 0.400 | 0.426 | 0.429 | 0.437 | 0.432 | +0.032 (p = 0.05) |

### Findings

- **No intermediate weight beats plain retrieval.** On the tuning splits, nDCG@5 rises with the
  weight, roughly monotonically, up to the first search alone. The one exception is FiQA dev
  with the fused retriever: weights 2 and 6 beat "first only" by 0.002, which is noise. The
  test traces show the same.
- **The sub-queries add recall but not ranking.** At weights 2-3, recall@5 is sometimes higher
  than with the first search alone: 0.875 vs 0.855 on SciFact train (fused), 0.440 vs 0.424 on
  FiQA test (hybrid). But the extra relevant passages come in below the ones they push out,
  so nDCG@5 does not gain.
- **The tuned weight turns the agent into the plain pipeline.** The best setting is any weight
  above 6.8 (for example 8). With the default loop, the answer passages are then exactly those
  of the plain pipeline. The decide step also sees those passages in every round, so follow-up
  searches never reach the model either. What remains is plain retrieval plus planning calls.
  So the default stays 1.0. That also keeps earlier agent runs and caches reproducible.
- **This explains the flat agent-vs-plain result.** When the agent's pool replaces passages,
  it cannot beat the tuned retriever. With the default weight it answers from slightly worse
  passages than the plain pipeline. The extra searches can only help as additional passages:
  the plain top 5 kept in place (large weight) plus the best new hits, with a larger
  `max_contexts`. But retrieving deeper is just as good (below).

### Extending instead of replacing

`runs/pool_extend.py` compares two lists of the same length, on the same tuning traces:

- **plain:** the retriever's top 8 (or 10);
- **agent:** the plain top 5 followed by the 3 (or 5) best new passages from the sub-queries.

The first search of every trace matched the plain top 5.

| split | retriever | recall@8 plain / agent | recall@10 plain / agent |
|---|---|---:|---:|
| SciFact train | hybrid | 0.855 / 0.845 | 0.865 / 0.870 |
| SciFact train | hybrid+rerank+fused | 0.885 / 0.875 | 0.885 / 0.875 |
| FiQA dev | hybrid | 0.493 / 0.475 | 0.515 / 0.485 |
| FiQA dev | hybrid+rerank+fused | 0.535 / 0.537 | 0.564 / 0.553 |

None of the differences is significant (all p > 0.15). nDCG and the share of questions with
any relevant document behave the same way. **The sub-queries find no better extra evidence
than asking the tuned retriever for more passages.** On these datasets the agent's searching
does not pay for its 2.6-2.9x tokens through better evidence. Any gain would have to come from
the decide/verify steps, and the benchmark found none in the answer metrics.

Traces: `runs/pool/`; sweep tables from `runs/pool_sweep.py <dataset> <split> <traces>` (a scratch script; `runs/`
is gitignored, so neither the traces nor the script ship with the repository).
