# Agentic RAG (`rag_lab.agent`)

## How it works

`Agent(retriever, generator, chat, AgentConfig(...)).run(question, query=None)` returns the
answer, the citation checks and an `AgentTrace` of every step:

1. **decompose** (`decompose=True`): the chat model writes at most `max_queries` standalone
   search queries. The question itself (or `query`, when the question wraps the raw query in a
   template such as SciFact's "supported or refuted?") is always searched first.
2. **retrieve**: each query fetches `k` hits. Every hit joins one evidence pool ranked by
   reciprocal rank fusion (`rrf_k=10`) over all searches so far, so passages that several
   queries find rise to the top.
3. **decide**: the model reads the top `max_contexts` passages and replies
   `{"sufficient", "missing", "query"}`. The loop stops when the evidence suffices, after
   `max_rounds` rounds, when a search adds no new passage, or when the model repeats a query
   or gives none.
4. **answer**: any `Generator` answers from the top `max_contexts` passages.
5. **verify** (`verify=True`): the model checks every pair of cited sentence and cited passage.
   The verdicts are in `AgentResult.citation_checks`.
6. **repair** (`on_unsupported`, default `"report"`): what happens to citations the verifier
   rejects. `"report"` leaves the answer alone. `"drop"` removes the rejected markers and
   keeps the sentences. `"reanswer"` answers again without the passages that supported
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

Next steps:
- Give the first search a higher weight in the pool's fusion (tuned on dev/train), then
  re-measure.
- Act on failed citation checks, for example by re-answering without the unsupported passages.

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
- **Rejections are rare.** 7% of answers on each dataset carry a rejected citation, which
  bounds any effect. All 138 verify replies parsed. The verifier gave no verdict for 7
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
