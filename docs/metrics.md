# Measured results

One page of benchmark numbers for the agent. How they were measured, and their limits in full, are
in [evals.md](evals.md) (quality) and [inference.md](inference.md) (speed and cost).

**Setup:** 19 questions, repeated three times, three jobs at a time, on 2026-12-29 and 30 (local
time). `openai/gpt-4.1-mini` writes and judges. Web searches and pages are replayed from saved
copies, so every setting reads the same web.

## Three versions compared

Means over all jobs, development and held-out questions together.

| | No reflection | Reflection loop | Reflection + Phase 4 |
|---|---|---|---|
| Jobs completed | 57 of 57 | 57 of 57 | 57 of 57 |
| Citation coverage | 72.9% | 87.9% | 91.1% |
| Hallucination risk | 7.2% | 2.3% | 0.6% |
| Must-cover recall | 90.8% | 92.1% | 91.7% |
| Time per job | 129 s | 233 s | 117 s |
| Cost per job | $0.041 | $0.074 | $0.076 |
| Model calls per job | 56 | 96 | 43 |

The Phase 4 jobs ran in two sittings because the OpenAI credit ran out after 37 of them. The other 20
ran later with the same code and setup.

## What each change did

**Reflection loop** (against no reflection):

| Questions | Coverage | Hallucination risk | Time | Cost |
|---|---|---|---|---|
| 15 development | 73.0% to 88.5% | 8.2% to 2.0% | 132 s to 233 s | $0.041 to $0.074 |
| 4 held out | 72.4% to 85.8% | 3.5% to 3.2% | 119 s to 235 s | $0.040 to $0.072 |

**Phase 4** (against the reflection loop, 57 jobs each):

| Mean time | Median time | Cost | Coverage | Hallucination risk |
|---|---|---|---|---|
| 233 s to 117 s | 246 s to 112 s | $0.074 to $0.076 | 87.9% to 91.1% | 2.3% to 0.6% |

## Reading these numbers

- **Coverage** is the share of report sentences with a citation. **Hallucination risk** is the share
  a model judges unsupported by the verified claims. **Must-cover recall** is the share of expected
  terms the report mentions.
- The judge is the same model as the writer and has not been checked against human labels, so
  hallucination risk is only good for comparing versions.
- Phase 4 was built for speed. Its quality differences are not claimed as improvements.
- Replayed pages load instantly: live jobs take longer, and gains from parallel searches and the
  page cache are not measured here.
- Only 5 of the reflection loop's 203 extra searches had a saved result, so its live effect may differ.
- Four held-out questions are too few for firm conclusions on their own.

## Raw data

One JSON file per setting, with every job's metrics:
[no reflection](../bench/runs/20261230-041115-loop-off.json),
[reflection loop](../bench/runs/20261230-045233-loop-on.json),
[reflection + Phase 4](../bench/runs/20261230-060845-p4-complete.json).
