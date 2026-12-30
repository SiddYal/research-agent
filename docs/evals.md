# Evaluation

How the agent's quality is measured, and what the reflection loop does to it. Every number in
this file comes from a saved run in `bench/runs/` or `bench/judge_results.json`, with its date,
commit and model; sections without a run say so.

## The benchmark

[`bench/questions.yaml`](../bench/questions.yaml) holds 19 questions of four kinds: comparison,
explanation, current events, and ambiguous (where the agent has to scope the question itself).
Each lists `must_cover` terms a good answer mentions. **Fifteen are for development; four are
held out** and only ever reported, never used to tune thresholds or prompts, so the reported
numbers aren't fitted to the questions they're measured on.

Per question, a run records citation coverage, hallucination risk, the score
(coverage − 2 × hallucination risk), claims verified and contradicted, unique domains cited,
must-cover recall, latency, cost, tokens, LLM calls and reflection rounds. Each configuration
runs **three times**, because model output varies: the aggregate is the mean over all runs,
and the spread is the standard deviation between the three repeats' means.

```bash
python scripts/run_bench.py --label loop-off --reflect-rounds 0 --runs 3 --web replay
python scripts/run_bench.py --label loop-on --runs 3 --web replay
python scripts/compare_runs.py bench/runs/<loop-off>.json bench/runs/<loop-on>.json
```

### Replaying the web

Search results and pages change daily, so two live runs a day apart would partly measure the
web rather than the change. `--web record` saves every search and fetched page under
`bench/snapshots/`; `--web replay` serves only those, counting anything unsaved as a miss
(an empty result) and reporting hits and misses in the run file. Changes are compared in replay
mode; only final headline numbers come from live runs. The default, `auto`, replays what it can
and records the rest, which is how a snapshot set gets built.

Replay holds the web still, not the model: the planner can still write a slightly different
search query, which then misses. The miss count in each run file shows how much that happened.

### CI gate

[`.github/workflows/bench.yml`](../.github/workflows/bench.yml) runs five dev questions live and
fails if citation coverage drops more than 5 points or hallucination risk rises more than 3
against `bench/baseline.json`. It needs the `OPENAI_API_KEY` repository secret and costs about
$0.25 a run, so it is manual for now (a nightly schedule is written in, commented out). The gate
logic is unit-tested, including a planted regression (`tests/test_bench.py`).

## The reflection loop

After scoring, a first draft below 80% citation coverage or above 5% hallucination risk goes back
for revision: a cheap call sorts each flagged sentence into *find evidence* (with a search query)
or *drop*, the evidence queries run through the normal search, read, extract and verify steps,
and the writer redrafts with that feedback. The best-scoring draft is always kept, so the loop
cannot make a report worse; it stops after two rounds, as soon as a round fails to improve, or
when the budget is too thin for another round. Follow-ups never reflect.

A final report still below 60% coverage or above 15% hallucination risk pauses for the user's
review (accept with a caveat, or reject); auto-approved jobs get the caveat without pausing.
These review thresholds are looser than the reflection targets on purpose: the checked-in
example reports score 73–79% coverage, and pausing nearly every job would make the review
meaningless.

### Results

Measured 2026-12-29 (local time) at commit `41a6274`: 19 questions x 3 repeats per setting, replay mode,
three jobs at a time, `openai/gpt-4.1-mini` as writer **and** judge. All 114 jobs completed. Values
are means; the standard deviation between the three repeats is in brackets.

| Split | Loop | Coverage | Hallucination risk | Score | Must-cover | Latency (s) | Cost ($) |
|---|---|---|---|---|---|---|---|
| dev (15) | off | 73.0% (3.5) | 8.2% (2.2) | 0.567 (0.070) | 90.0% (0.0) | 132 (8) | 0.041 |
| dev (15) | on | 88.5% (1.9) | 2.0% (0.3) | 0.845 (0.015) | 91.1% (1.0) | 233 (23) | 0.074 |
| held-out (4) | off | 72.4% (5.4) | 3.5% (3.2) | 0.655 (0.012) | 93.8% (6.3) | 119 (8) | 0.040 |
| held-out (4) | on | 85.8% (0.8) | 3.2% (3.3) | 0.793 (0.060) | 95.8% (3.6) | 235 (16) | 0.072 |

Run files: `bench/runs/20261230-041115-loop-off.json` and `bench/runs/20261230-045233-loop-on.json`.

- **Coverage rises on both splits**, by 15 points on dev (95% bootstrap interval over questions:
  12 to 19) and 13 on the four held-out questions, all four of which improved.
- **Hallucination risk falls on dev** by 6 points (interval 2 to 10). On held-out questions it did
  not measurably change, and four questions are too few to say more.
- **It costs about 1.8 times as much and takes 1.8 to 2 times as long.**
- **Must-cover recall is about the same**: the loop sources what a report says; it doesn't make it
  cover more of the topic.

Two checks on whether the gain is real, since the loop selects drafts by the score reported here:

- The loop runs' *first* drafts scored the same as the loop-off reports (dev 0.565 against 0.567;
  held-out 0.632 against 0.655), so the two settings started level. Reports did not get shorter:
  33.5 statements against 32.6, with 29.6 cited against 23.8.
- Redrafting alone and keeping the better copy would also raise the score. Estimated from the
  loop-off repeats, one redraft of each weak report gives 0.676 on dev and 0.721 held-out; two give
  0.715 and 0.766. The loop's 0.845 is well above that on dev. On held-out, 0.793 is not clearly so.

Limits:

- The judge is the writer's own model and has not been calibrated yet (below), so treat
  hallucination risk as a relative number.
- Replay misses were 122 with the loop off and 417 with it on. The loop writes new evidence
  queries each time, and only 5 of its 203 had a saved result. The gain here therefore comes mostly
  from re-reading pages already collected and redrafting. Live runs, where those searches return
  pages, may differ in quality, latency and cost.
- The dev split is also the one available for tuning, so held-out is the fairer estimate.

## Calibrating the judge

The hallucination judge is an LLM asked, for each report sentence, whether the verified claims
back it. By default it is the same model that wrote the report, which is biased toward its own
wording. `JUDGE_MODEL` makes a different model the judge.

To choose it, label about 40 report statements by hand and measure each candidate against those
labels ([`scripts/judge_labels.py`](../scripts/judge_labels.py) explains the labelling rule):

```bash
python scripts/judge_labels.py export --n 40 --runs bench/runs/<run>.json   # into bench/judge_labels.jsonl
# ... set each "label" to supported / unsupported by hand ...
python scripts/judge_labels.py score --models openai/gpt-4.1-mini anthropic/claude-haiku-5-5
```

"Unsupported" is the positive class. Cohen's kappa is agreement beyond chance: 1 is perfect,
0 is what two raters would reach by chance given how often each says "unsupported". It is the
headline number because accuracy alone looks high whenever most statements are supported.

*Not measured yet.*

| Judge model | Accuracy | Precision | Recall | Cohen's kappa | Labels |
|---|---|---|---|---|---|
| | | | | | |
