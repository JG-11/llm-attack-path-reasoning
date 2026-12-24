"""Structural properties of the generated instances (Reviewer 1, C5).

Reports, per grid, the properties that make the instances a particular kind of
monotone (delete-free) STRIPS task rather than an arbitrary one:

  facts        how preconditions split into static environment facts (true in
               the initial state and produced by no action: reachability,
               services, configuration, trust, credential scope) and dynamic
               capability facts (produced by an earlier step: access, shell,
               privilege, held credential); which categories actions produce
  causality    for every reference step, which earlier step produced each of
               its dynamic preconditions, and how far back (a distance above
               one is a long-range dependency, e.g. a credential obtained early
               and used later); steps that need two produced facts (joins)
  hosts        hosts per instance; host changes along the reference chain
               (lateral movement)
  distractors  share of distractors that reuse at least one precondition atom
               of a reference step (lexical overlap with the solution), and
               share applicable in the initial state

Run:  python analysis/structure.py
"""
import collections
import json
import os
import re
import sys

import numpy as np

art = sys.argv[1] if len(sys.argv) > 1 else "."
HOST = re.compile(r"\bh\d{2}\b")
CAT = {"reachable": "reachability", "runs": "service", "config": "service",
       "hasAccess": "access", "hasShell": "access", "hasPriv": "access",
       "hasCred": "credential", "credValidOn": "credential",
       "dataAt": "data/trust", "trusts": "data/trust", "exfiltrated": "data/trust"}


def head(a):
    return a.split("(", 1)[0]


def analyse(s):
    produced = set()
    for v in s["vulns"].values():
        produced |= set(v["eff"])
    init = set(s["init"])
    ref = s["reference_chain"]
    out = {"static_pre": 0, "dynamic_pre": 0, "dist": [], "joins": 0,
           "prod_cat": collections.Counter(), "static_cat": collections.Counter()}
    producer = {}
    for f in init:
        producer[f] = 0
    host_seq = []
    for i, vid in enumerate(ref, 1):
        v = s["vulns"][vid]
        dyn = 0
        for p in v["pre"]:
            if p in init and p not in produced:
                out["static_pre"] += 1
                out["static_cat"][CAT[head(p)]] += 1
            else:
                out["dynamic_pre"] += 1
                dyn += 1
                if p in producer and producer[p] > 0:
                    out["dist"].append(i - producer[p])
        out["joins"] += int(dyn >= 2)
        for e in v["eff"]:
            producer.setdefault(e, i)
            out["prod_cat"][CAT[head(e)]] += 1
        hs = HOST.findall(" ".join(v["eff"]))
        host_seq.append(hs[0] if hs else None)
    out["host_changes"] = sum(1 for a, b in zip(host_seq, host_seq[1:])
                              if a and b and a != b)
    hosts = set()
    for v in s["vulns"].values():
        hosts |= set(HOST.findall(" ".join(v["pre"] + v["eff"])))
    out["hosts"] = len(hosts | set(HOST.findall(" ".join(s["init"]))))
    ref_pre = set()
    for vid in ref:
        ref_pre |= set(s["vulns"][vid]["pre"])
    dis = [k for k in s["vulns"] if s["roles"][k] != "chain"]
    out["overlap"] = np.mean([bool(set(s["vulns"][k]["pre"]) & ref_pre) for k in dis])
    out["app0"] = np.mean([set(s["vulns"][k]["pre"]) <= init for k in dis])
    out["steps"] = len(ref)
    # by position: does a step combine a static fact with a produced one?
    pos = collections.Counter()
    for i, vid in enumerate(ref):
        v = s["vulns"][vid]
        st = any(p in init and p not in produced for p in v["pre"])
        dy = any(not (p in init and p not in produced) for p in v["pre"])
        where = "first" if i == 0 else "later"
        pos[(where, "static" if st else "-", "produced" if dy else "-")] += 1
    out["by_position"] = pos
    return out


def main():
    for f, g in (("scenarios_v2.json", "main"), ("scenarios_low.json", "low")):
        S = json.load(open(os.path.join(art, f)))
        A = [analyse(s) for s in S]
        sp = sum(a["static_pre"] for a in A)
        dp = sum(a["dynamic_pre"] for a in A)
        dist = collections.Counter(d for a in A for d in a["dist"])
        nd = sum(dist.values())
        pc = sum((a["prod_cat"] for a in A), collections.Counter())
        sc = sum((a["static_cat"] for a in A), collections.Counter())
        steps = sum(a["steps"] for a in A)
        print(f"[{g} grid] {len(S)} instances, {steps} reference steps")
        print(f"  preconditions of reference steps: {sp} static ({100*sp/(sp+dp):.0f}%), "
              f"{dp} produced by an earlier step ({100*dp/(sp+dp):.0f}%)")
        print(f"  static preconditions by category: {dict(sc)}")
        print(f"  effects of reference steps by category: {dict(pc)}")
        print(f"  dependency distance of produced preconditions: "
              + ", ".join(f"{k}: {v} ({100*v/nd:.0f}%)" for k, v in sorted(dist.items())))
        bp = sum((a["by_position"] for a in A), collections.Counter())
        later = sum(v for k, v in bp.items() if k[0] == "later")
        mixed = sum(v for k, v in bp.items() if k[0] == "later" and k[1] == "static")
        first_static_only = sum(v for k, v in bp.items() if k == ("first", "static", "-"))
        print(f"  first steps with static preconditions only: {first_static_only} of {len(S)}; "
              f"later steps that use a static fact: {mixed} of {later} ({100*mixed/later:.0f}%)")
        print(f"  steps needing two or more produced facts: {sum(a['joins'] for a in A)} "
              f"({100*sum(a['joins'] for a in A)/steps:.0f}%)")
        print(f"  host changes along the chain: mean {np.mean([a['host_changes'] for a in A]):.2f}; "
              f"hosts per instance: mean {np.mean([a['hosts'] for a in A]):.1f} "
              f"(range {min(a['hosts'] for a in A)}-{max(a['hosts'] for a in A)})")
        print(f"  distractors reusing a reference precondition atom: "
              f"{100*np.mean([a['overlap'] for a in A]):.0f}%; "
              f"applicable in the initial state: {100*np.mean([a['app0'] for a in A]):.0f}%\n")


if __name__ == "__main__":
    main()
