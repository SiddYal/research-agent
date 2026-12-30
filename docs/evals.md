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

*Not measured yet.* Fill this table from `compare_runs.py` output (dev split, replay mode,
3 runs each), then the held-out split the same way.

| Split | Loop | Coverage | Hallucination risk | Score | Must-cover | Latency (s) | Cost ($) | Run files |
|---|---|---|---|---|---|---|---|---|
| dev | off | | | | | | | |
| dev | on | | | | | | | |
| held-out | off | | | | | | | |
| held-out | on | | | | | | | |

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
