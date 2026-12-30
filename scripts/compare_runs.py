"""Compare two benchmark runs: aggregate deltas and the five worst per-question regressions.

python scripts/compare_runs.py bench/runs/<before>.json bench/runs/<after>.json
python scripts/compare_runs.py --gate bench/baseline.json bench/runs/<run>.json   # CI: exit 1 on regression
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.bench import METRICS, compare, gate  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="baseline / before")
    p.add_argument("b", help="candidate / after")
    p.add_argument("--gate", action="store_true", help="fail if coverage drops >5 pts or hallucination rises >3 pts")
    args = p.parse_args()
    a, b = (json.loads(Path(f).read_text(encoding="utf-8")) for f in (args.a, args.b))

    print(f"A: {a['meta']['label']} ({a['meta']['git_commit']}, {a['meta']['runs']} run(s), web {a['meta']['web']})")
    print(f"B: {b['meta']['label']} ({b['meta']['git_commit']}, {b['meta']['runs']} run(s), web {b['meta']['web']})\n")
    result = compare(a, b)
    print(f"{'metric':<22}{'A':>10}{'B':>10}{'delta':>10}  spread A / B")
    for m in METRICS:
        d = result["deltas"].get(m)
        if not d:
            continue
        sa = a["aggregate"][m]["stdev_between_repeats"]
        sb = b["aggregate"][m]["stdev_between_repeats"]
        mark = {True: "better", False: "worse", None: ""}[d["better"]]
        print(f"{m:<22}{d['a']:>10.4g}{d['b']:>10.4g}{d['delta']:>+10.4g}  {sa:.3g} / {sb:.3g}  {mark}")
    if result["worst_regressions"]:
        print("\nworst per-question score drops:")
        for r in result["worst_regressions"]:
            print(f"  {r['id']}: {r['score_delta']:+.3f}")

    if args.gate:
        failures = gate(a, b)
        for f in failures:
            print(f"GATE FAILED: {f}")
        if failures:
            return 1
        print("\ngate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
