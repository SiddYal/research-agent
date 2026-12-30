# Speed and cost

Where a research run spends its time and money, and what was done about it.

## Where the time went

Averages per job over the 19 benchmark questions, recorded live with three jobs at a time, before
any of the changes below (gpt-4.1-mini):

| Step | Time | Share | Model calls | Cost |
|---|---|---|---|---|
| Search | 235 s | 38% | 0 | $0 |
| Verify claims | 180 s | 29% | 71 | $0.043 |
| Follow-up search | 55 s | 9% | 2 | $0.001 |
| Extract claims | 42 s | 7% | 8 | $0.012 |
| Write | 40 s | 6% | 2 | $0.007 |
| Retrieve and rerank | 37 s | 6% | 16 | $0.015 |
| Read and clean pages | 20 s | 3% | 6 | $0.002 |
| Everything else | 17 s | 3% | 4 | $0.005 |

Search time was inflated by DuckDuckGo throttling. Most of the 71 calls in verification were one
embedding request per claim, and nearly everything ran one call after another.

## What changed

- **Independent calls run together** ([parallel.py](../research_agent/parallel.py)): searches, page
  cleaning, reranking per subquestion, extraction per subquestion, and verification per batch of
  claims. Results are used in their original order, so the output doesn't depend on which call
  finishes first. Each worker gets a copy of the caller's context, which is what keeps the job's
  cost meter and budget working across threads. `LLM_CONCURRENCY` (8) and `SEARCH_CONCURRENCY`
  (2, because DuckDuckGo throttles) apply per running job.
- **One embedding request for all claims** instead of one per claim.
- **Live progress** (`GET /research/{id}/events`, server-sent events): steps as they finish, and the
  report as it is written. Watchers must be connected to the instance running the job; several
  instances would need Redis or Postgres `LISTEN/NOTIFY`. The page also polls slowly as a backup.
- **A model per step** (`MODEL_ROUTES`), off by default. A cheaper model is worth using only if, on
  the benchmark, coverage stays within 2 points and hallucination risk within 1.
- **Page cache** (`PAGE_CACHE_HOURS`, 24): public pages fetched by one job are reused by others.
  Users' own documents never enter it, and benchmark runs bypass it.

## Decided against

- **Arranging prompts for provider caching.** OpenAI's caching guide gives a 1,024-token minimum for
  its current models and a variable one for older models such as gpt-4.1. The fixed instructions here
  are about 70 to 300 tokens per step, and the rest of each prompt differs. Calls that do repeat a
  long opening are discounted automatically; the meter now charges those tokens at the cached price,
  and `cached_tokens` is logged for every step.
- **An embedding cache.** Embedding a job's pages costs about $0.002, some 2% of a run, and a cache
  would keep vectors of private documents after their job.

## Measured effect

Measured 2026-12-29 (local time) against the reflection-loop runs in [evals.md](evals.md): the same 19
questions, saved pages, model (gpt-4.1-mini) and three jobs at a time. Three passes were planned,
but the OpenAI credit ran out late in the second, so **37 of 57 jobs completed**: all of pass 1, all
but one question of pass 2, none of pass 3. The baseline column uses the same 37 question-and-pass
pairs. No completed job had a failed step.

| | Before | After | Change |
|---|---|---|---|
| Time per job, mean | 226 s | 115 s | -49% |
| Time per job, median | 241 s | 107 s | -56% |
| Cost per job | $0.073 | $0.075 | about the same |
| Citation coverage | 88.5% | 90.4% | +1.9 points |
| Hallucination risk | 1.8% | 0.6% | -1.1 points |

Every one of the 19 questions got faster on average. Against all 57 baseline jobs the results are
much the same: 233 s to 115 s on average, and the slowest 5% of jobs take 199 s or more instead of
338 s or more. Quality is inside the limits set beforehand (coverage within 2 points, hallucination
risk within 1). The small quality gains are not claimed as an effect: nothing here was meant to
improve quality, and the judge is uncalibrated.

Where the time went, per completed job (all 57 baseline jobs against the 37):

| Step | Before | After | Model calls |
|---|---|---|---|
| Verify claims | 119 s | 37 s | 64 to 16 |
| Extract claims | 40 s | 13 s | 8 to 8 |
| Retrieve and rerank | 28 s | 10 s | 16 to 10 |
| Write | 34 s | 40 s | 2 to 2 |

Writing is now the longest step. It is one long call per draft, so running calls together can't
shorten it.

Limits:

- "Before" is the Phase 2 code and "after" has Phases 3 and 4. The benchmark uses no connectors.
- Saved pages load instantly, so this says nothing about parallel web searches or the page cache.
- Costs are at full token prices on both sides. About 13% of prompt tokens (599,040 of 4,624,424)
  came from OpenAI's cache, so the real bill was somewhat lower.

Run files: `20261230-045233-loop-on.json` and `20261230-060845-p4.json`, both in `bench/runs/`.

## Not done yet

Serving an open model with vLLM, load tests, quantization and speculative decoding: these need a
rented GPU.
