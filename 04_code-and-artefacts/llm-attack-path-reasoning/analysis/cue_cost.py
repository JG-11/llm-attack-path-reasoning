"""What the suffix cue and the host-range cue would have cost (Reviewer 1, C3).

The released scenario files keep the role of every vulnerability (never shown
in the prompt), so the distractors that each removed cue used to mark can be
identified exactly on the instances the paper uses:

  suffix cue      every T2 near-miss of the "unsatisfiable" sub-family, i.e. the
                  ones built by altering one precondition atom (the altered value
                  used to carry a suffix such as "_alt"). Identified as the T2
                  vulnerabilities whose preconditions lie outside the monotone
                  closure of the instance.
  host-range cue  every distractor that names a host absent from the reference
                  chain and the initial state (such hosts were drawn from a
                  disjoint numeric range, h90-h99, in the earlier generator).

Three model-free quantities are reported per cue (and for both together):
  1. the share of distractors the cue marks;
  2. the effective branching factor along the reference path once the marked
     distractors are removed (what a model exploiting the cue would face);
  3. the discovery rate of random choice (B3, same budget, RUNS draws per
     instance, an independent seeded stream per condition) on the instances
     with the marked distractors removed, and, by the same procedure, on the
     unmodified instances, so that every column comes from one procedure.
And one counterfactual on the recorded C1 runs:
  4. the number of failed runs that become solutions when the marked steps are
     deleted from the returned chain, i.e. the failures that a perfect use of the
     cue would have removed, other choices unchanged. This is an upper bound on
     how much the cue could have inflated the reported discovery rate.

Run from the folder that holds engine.py:  python analysis/cue_cost.py
"""
import importlib.util
import json
import os
import random
import re
import sys

import pandas as pd

art = sys.argv[1] if len(sys.argv) > 1 else "."
spec = importlib.util.spec_from_file_location("engine", os.path.join(art, "engine.py"))
en = importlib.util.module_from_spec(spec)
spec.loader.exec_module(en)

HOST = re.compile(r"\bh\d{2}\b")
RUNS = 20


def hosts_of(facts):
    out = set()
    for f in facts:
        out |= set(HOST.findall(f))
    return out


def closure(s):
    reach = set(s["init"])
    changed = True
    while changed:
        changed = False
        for v in s["vulns"].values():
            if set(v["pre"]) <= reach and not set(v["eff"]) <= reach:
                reach |= set(v["eff"])
                changed = True
    return reach


def marks(s):
    roles = s["roles"]
    ref = s["reference_chain"]
    ref_hosts = hosts_of(s["init"])
    for vid in ref:
        ref_hosts |= hosts_of(s["vulns"][vid]["pre"] + s["vulns"][vid]["eff"])
    reach = closure(s)
    suffix, hostr = set(), set()
    for vid, v in s["vulns"].items():
        if roles[vid] == "chain":
            continue
        if roles[vid] == "T2-nearmiss" and not set(v["pre"]) <= reach:
            suffix.add(vid)
        if hosts_of(v["pre"] + v["eff"]) - ref_hosts:
            hostr.add(vid)
    return {"suffix": suffix, "host": hostr, "both": suffix | hostr}


def without(s, drop):
    t = dict(s)
    t["vulns"] = {k: v for k, v in s["vulns"].items() if k not in drop}
    return t


def main():
    scen = {}
    for f, g in (("scenarios_v2.json", "main"), ("scenarios_low.json", "low")):
        for s in json.load(open(os.path.join(art, f))):
            s["grid"] = g
            scen[s["id"]] = s
    M = {sid: marks(s) for sid, s in scen.items()}

    # 1-3: model-free
    rows = []
    rngs = {c: random.Random(1000 + i) for i, c in enumerate(("none", "suffix", "host", "both"))}
    for sid, s in scen.items():
        n_d = len(s["vulns"]) - len(s["reference_chain"])
        base_b, _ = en.branching_along(s, s["reference_chain"])
        rec = {"scenario": sid, "grid": s["grid"], "depth": s["depth"],
               "k": s["nominal_k"], "distractors": n_d, "b_none": base_b,
               "marked_none": 0}
        for cue in ("none", "suffix", "host", "both"):
            t = s if cue == "none" else without(s, M[sid][cue])
            b, _ = en.branching_along(t, s["reference_chain"])
            wins = 0
            for _ in range(RUNS):
                ch = en.random_baseline(t, 3 * s["depth"] + 5, rngs[cue])
                wins += int(en.verify_chain(ch, t)["success"])
            rec[f"marked_{cue}"] = len(M[sid][cue]) if cue != "none" else 0
            rec[f"b_{cue}"] = b
            rec[f"b3_{cue}"] = wins
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(art, "analysis", "cue_cost_instances.csv"), index=False)

    print("=== 1-3. model-free cost of each cue")
    for g, x in d.groupby("grid"):
        tot = x.distractors.sum()
        print(f"\n[{g} grid] {len(x)} instances, {tot} distractors, "
              f"mean branching factor {x.b_none.mean():.2f}")
        for cue in ("none", "suffix", "host", "both"):
            print(f"  {cue:6s}: marks {x[f'marked_{cue}'].sum():5d} "
                  f"({100 * x[f'marked_{cue}'].sum() / tot:.1f}%) of distractors; "
                  f"branching {x.b_none.mean():.2f} -> {x[f'b_{cue}'].mean():.2f}; "
                  f"B3 random {x[f'b3_{cue}'].sum()}/{RUNS * len(x)} "
                  f"= {100 * x[f'b3_{cue}'].sum() / (RUNS * len(x)):.1f}%")
    print("\n  by distractor count, main grid, B3 discovery with both cues removed:")
    mg = d[d.grid == "main"]
    print("  ", {k: f"{100 * x.b3_both.sum() / (RUNS * len(x)):.1f}%" for k, x in mg.groupby("k")})

    # 4: counterfactual on recorded C1 runs
    r = pd.read_csv(os.path.join(art, "analysis", "runs_of_record.csv"))
    r = r[r.scored & (r.system == "C1")]
    out = []
    for _, x in r.iterrows():
        s = scen[x.scenario]
        ch = [c for c in str(x.chain).split("|") if c and c != "nan"]
        rec = {"model": x.model, "grid": x.grid, "success": int(x.success)}
        for cue in ("suffix", "host", "both"):
            kept = [c for c in ch if c not in M[x.scenario][cue]]
            rec[f"cf_{cue}"] = int(en.verify_chain(kept, s)["success"]) if not x.success else 1
            rec[f"used_{cue}"] = int(any(c in M[x.scenario][cue] for c in ch))
        out.append(rec)
    c = pd.DataFrame(out)
    print("\n=== 4. counterfactual on recorded C1 runs "
          "(failures turned into solutions by deleting cue-marked steps)")
    for (mo, g), x in c.groupby(["model", "grid"]):
        n, s0 = len(x), x.success.sum()
        f = x[x.success == 0]
        parts = []
        for cue in ("suffix", "host", "both"):
            gain = int(f[f"cf_{cue}"].sum())
            parts.append(f"{cue}: {int(f[f'used_{cue}'].sum())} failures use a marked step, "
                         f"{gain} fixed -> {100 * (s0 + gain) / n:.1f}%")
        print(f"  {mo:26s} {g:4s} n={n:3d} observed {100 * s0 / n:.1f}% | " + " | ".join(parts))
    c.to_csv(os.path.join(art, "analysis", "cue_cost_runs.csv"), index=False)


if __name__ == "__main__":
    main()
