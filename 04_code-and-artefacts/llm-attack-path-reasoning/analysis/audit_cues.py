"""Surface-cue audit: does any surface token predict distractor status?

For every vulnerability of a scenario set, the audit extracts surface features
that a model could match without reasoning about preconditions and effects:
every argument value, every value suffix (text after the last "_"), every
predicate head, the numeric part of every host name (by decade), and the number
of preconditions and effects. For each feature it counts how many reference
steps and how many distractors carry it, across the whole set, and flags a
feature as a cue when it is carried by at least MIN_SUPPORT vulnerabilities and
predicts the class with precision >= 0.99 in either direction.

A second check covers the identifier leak (the first cue): identifier numbers
also fix the order in which vulnerabilities are listed, so the audit tests
whether they carry the role or the order of the reference steps.

Features that are part of the task itself are reported separately rather than
flagged: values of the goal predicate (a decoy that exfiltrates another asset
differs from the goal by design; telling them apart is the T3 check).

Run on the released sets and on the cued copies made by make_cued.py. On the
released sets the suffix and the host range are not found; the audit flags one
minor regularity, the privilege levels "admin" and "user", which occur only in
77 near-miss distractors (Section 4.5.1 of the paper). On the cued copies the
suffix and the host range are flagged.
    python analysis/audit_cues.py scenarios_v2.json scenarios_low.json
    python analysis/audit_cues.py scenarios_v2_cue_both.json
"""
import collections
import json
import re
import sys

MIN_SUPPORT = 30
HOST = re.compile(r"^h(\d{2})(_.*)?$")


def features(v):
    out = set()
    for atom in v["pre"] + v["eff"]:
        head, args = atom.split("(", 1)
        out.add(("head", head))
        for a in args.rstrip(")").split(","):
            out.add(("value", a))
            if "_" in a and not a.startswith("asset_"):
                out.add(("suffix", a.rsplit("_", 1)[1]))
            m = HOST.match(a)
            if m:
                out.add(("host-decade", m.group(1)[0] + "x"))
    out.add(("n_pre", len(v["pre"])))
    out.add(("n_eff", len(v["eff"])))
    return out


def audit(paths):
    cnt = collections.defaultdict(lambda: [0, 0])     # [chain, distractor]
    n = [0, 0]
    goal_vals = set()
    for p in paths:
        for s in json.load(open(p)):
            for g in s["goal"]:
                goal_vals |= set(g.split("(", 1)[1].rstrip(")").split(","))
            for vid, v in s["vulns"].items():
                c = 0 if s["roles"][vid] == "chain" else 1
                n[c] += 1
                for f in features(v):
                    cnt[f][c] += 1
    print(f"{' + '.join(paths)}: {n[0]} reference steps, {n[1]} distractors")
    flagged, by_design = [], []
    base = n[1] / (n[0] + n[1])
    for f, (a, b) in cnt.items():
        if a + b < MIN_SUPPORT:
            continue
        prec_d = b / (a + b)
        if prec_d >= 0.99 or prec_d <= 0.01:
            who = "distractor" if prec_d >= 0.99 else "reference step"
            rec = (f, a, b, who)
            (by_design if (f[0] in ("value", "suffix") and
                           (f[1] in goal_vals or f[1].startswith("asset")))
             else flagged).append(rec)
    for title, lst in (("CUES (perfect or near-perfect predictors)", flagged),
                       ("by design (goal-related values, the T3 check)", by_design)):
        print(f"  {title}: {len(lst)}")
        for f, a, b, who in sorted(lst, key=lambda r: -(r[1] + r[2]))[:15]:
            print(f"    {f[0]:12s} {str(f[1]):14s} on {a:5d} reference steps, "
                  f"{b:5d} distractors -> predicts {who}")
    print(f"  (base rate of distractors: {100 * base:.1f}%)\n")
    return flagged


def audit_identifiers(paths):
    """The identifier leak: do identifier numbers (which also fix the order in
    which vulnerabilities are listed in the prompt) carry the role or the order
    of the reference steps? Two checks, against what random numbering gives:
      1. mean percentile rank of reference-step identifiers within their
         instance (0.5 expected under random numbering);
      2. share of instances whose reference chain is listed in increasing
         identifier order (1/depth! expected), and in decreasing order.
    """
    import math
    ranks, inc, dec, expected = [], 0, 0, 0.0
    n = 0
    for p in paths:
        for s in json.load(open(p)):
            ids = sorted(s["vulns"], key=lambda x: int(x.split("-")[1]))
            pos = {v: i for i, v in enumerate(ids)}
            m = len(ids)
            ranks += [pos[v] / (m - 1) for v in s["reference_chain"]]
            seq = [pos[v] for v in s["reference_chain"]]
            inc += seq == sorted(seq)
            dec += seq == sorted(seq, reverse=True)
            expected += 1 / math.factorial(len(seq))
            n += 1
    mean = sum(ranks) / len(ranks)
    se = (1 / 12 / len(ranks)) ** 0.5
    print(f"identifier check on {n} instances:")
    print(f"  mean percentile rank of reference-step identifiers: {mean:.3f} "
          f"(random numbering: 0.500, s.e. {se:.3f})")
    print(f"  reference chains listed in increasing identifier order: {inc} "
          f"(expected under random numbering: {expected:.1f}); decreasing: {dec}\n")


if __name__ == "__main__":
    groups = sys.argv[1:] or ["scenarios_v2.json", "scenarios_low.json"]
    audit(groups)
    audit_identifiers(groups)
