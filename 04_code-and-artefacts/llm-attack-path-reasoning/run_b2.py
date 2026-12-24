"""Runs baseline B2: each instance exported to PDDL by to_pddl.py and solved by
Fast Downward. Every returned plan is mapped back to the scenario identifiers
and checked with engine.verify_chain, the same verifier that scores the other
systems, so B2 is scored exactly like them.

Two configurations are run:
  lmcut  A* with the LM-cut heuristic (optimal: returns a shortest plan)
  lama   the LAMA-2011 alias (satisficing: fast, no optimality guarantee)

Wall-clock time covers the whole planner call (translation, preprocessing and
search), measured with time.perf_counter around the subprocess, which is the
fair comparison with B1, whose time also covers the whole call. The planner's
own reported search time is logged next to it.

Usage:
    python run_b2.py --fd /path/to/downward/fast-downward.py \
                     --scenarios scenarios_v2.json scenarios_low.json \
                     --out logs/results_b2.csv
"""
import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
import time

from engine import verify_chain
from to_pddl import domain, problem, sanitise

CONFIGS = {
    "lmcut": ["--search", "astar(lmcut())"],
    "lama": ["--alias", "lama-first"],
}


def solve(fd, scenario, config, timeout):
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, "domain.pddl")
        p = os.path.join(tmp, "problem.pddl")
        open(d, "w").write(domain(scenario))
        open(p, "w").write(problem(scenario))
        cmd = ["python3", fd]
        if config == "lama":
            cmd += CONFIGS[config] + [d, p]
        else:
            cmd += [d, p] + CONFIGS[config]
        t0 = time.perf_counter()
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True,
                             timeout=timeout)
        wall = time.perf_counter() - t0
        plan_file = os.path.join(tmp, "sas_plan")
        if not os.path.exists(plan_file):
            plan_file = os.path.join(tmp, "sas_plan.1")
        plan = []
        if os.path.exists(plan_file):
            for line in open(plan_file):
                m = re.match(r"^\(([^\s)]+)", line.strip())
                if m:
                    plan.append(m.group(1))
        m = re.search(r"Search time: ([0-9.]+)s", out.stdout)
        exp = re.search(r"Expanded ([0-9]+) state", out.stdout)
        return plan, wall, float(m.group(1)) if m else None, \
            int(exp.group(1)) if exp else None, out.stdout[-400:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd", required=True)
    ap.add_argument("--scenarios", nargs="+",
                    default=["scenarios_v2.json", "scenarios_low.json"])
    ap.add_argument("--configs", nargs="+", default=["lmcut", "lama"])
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default="logs/results_b2.csv")
    args = ap.parse_args()

    rows = []
    for path in args.scenarios:
        for s in json.load(open(path)):
            back = {sanitise(v): v for v in s["vulns"]}
            for cfg in args.configs:
                plan, wall, search, expanded, tail = solve(args.fd, s, cfg, args.timeout)
                chain = [back[a] for a in plan]
                res = verify_chain(chain, s)
                rows.append({
                    "scenario": s["id"], "grid": "low" if "low" in path else "main",
                    "depth": s["depth"], "nominal_k": s["nominal_k"],
                    "system": "B2", "model": f"fast-downward-{cfg}", "run": 1,
                    "success": int(res["success"]),
                    "invalid_steps": res["invalid_steps"],
                    "chain_len": len(chain), "ref_len": s["depth"],
                    "exact_match": int(chain == s["reference_chain"]),
                    "time_s": round(wall, 4),
                    "search_time_s": search, "expanded": expanded,
                    "chain": "|".join(chain),
                    "error": "" if plan else tail.replace("\n", " ")[-200:],
                })
            print(f"{s['id']:18s} " + " ".join(
                f"{r['model'][14:]}={r['success']}/{r['chain_len']}/{r['time_s']:.2f}s"
                for r in rows[-len(args.configs):]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} rows written to {args.out}")


if __name__ == "__main__":
    main()
