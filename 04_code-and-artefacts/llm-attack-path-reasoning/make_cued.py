"""Puts the two removed surface cues back into the released instances, so their
effect on a model can be measured on the same logical problems (Reviewer 1, C3).

  --cue suffix  appends "_alt" to the altered value of every unsatisfiable T2
                near-miss, which is what the earlier generator did.
  --cue host    renames hosts so that the hosts of the reference chain and the
                initial state are drawn from h01-h20 and every other host from
                h21-h99: a disjoint numeric range, as in the earlier generator
                (which used h01-h89 and h90-h99; up to 65 distractor-only hosts
                per instance do not fit in ten names, so the split point moves).
  --cue both    both of the above.

Renaming is a bijection and the suffix only touches atoms that nothing produces,
so the logical problem is unchanged; this is checked for every instance (same
breadth-first solution length, same reference chain, still one shortest
solution). Identifiers, presentation order and the reference chain are kept, so
a cued instance pairs one-to-one with its clean original.

Usage:
    python make_cued.py --scenarios scenarios_v2.json --cue both \
                        --out scenarios_v2_cue_both.json
Then run C1 on it exactly as on the clean set, with a separate --transcripts
folder so that transcripts of the two sets do not overwrite each other.
"""
import argparse
import json
import random
import re

from engine import bfs_shortest, count_shortest_solutions, verify_chain

HOST = re.compile(r"\bh\d{2}\b")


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


def split(atom):
    head, args = atom.split("(", 1)
    return head, args.rstrip(")").split(",")


def add_suffix(s):
    """Returns the number of near-misses marked and the number left unmarked
    because the altered atom could not be located unambiguously."""
    reach = closure(s)
    ref_pres = [s["vulns"][v]["pre"] for v in s["reference_chain"]]
    marked = skipped = 0
    for vid, v in s["vulns"].items():
        if s["roles"][vid] != "T2-nearmiss" or set(v["pre"]) <= reach:
            continue
        hit = None
        for rp in ref_pres:
            if len(rp) != len(v["pre"]):
                continue
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(rp, v["pre"])) if a != b]
            if len(diff) != 1:
                continue
            i, a, b = diff[0]
            ha, aa = split(a)
            hb, ab = split(b)
            slots = [j for j in range(len(aa)) if ha == hb and len(aa) == len(ab) and aa[j] != ab[j]]
            if len(slots) == 1:
                hit = (i, hb, ab, slots[0])
                break
        if hit is None:
            skipped += 1
            continue
        i, hb, ab, j = hit
        ab = list(ab)
        ab[j] = ab[j] + "_alt"
        v["pre"][i] = f"{hb}({','.join(ab)})"
        marked += 1
    return marked, skipped


def rename_hosts(s, rng):
    ref = hosts_of(s["init"])
    for vid in s["reference_chain"]:
        ref |= hosts_of(s["vulns"][vid]["pre"] + s["vulns"][vid]["eff"])
    every = set(ref)
    for v in s["vulns"].values():
        every |= hosts_of(v["pre"] + v["eff"])
    low = ["h%02d" % i for i in range(1, 21)]
    high = ["h%02d" % i for i in range(21, 100)]
    rng.shuffle(low)
    rng.shuffle(high)
    others = sorted(every - ref)
    assert len(ref) <= len(low) and len(others) <= len(high)
    m = dict(zip(sorted(ref), low))
    m.update(zip(others, high))
    sub = lambda f: HOST.sub(lambda x: m[x.group(0)], f)
    s["init"] = sorted(sub(f) for f in s["init"])
    s["goal"] = [sub(f) for f in s["goal"]]
    for v in s["vulns"].values():
        v["pre"] = [sub(f) for f in v["pre"]]
        v["eff"] = [sub(f) for f in v["eff"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="scenarios_v2.json")
    ap.add_argument("--cue", choices=["suffix", "host", "both"], required=True)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data = json.load(open(args.scenarios))
    tot_m = tot_s = 0
    for s in data:
        if args.cue in ("suffix", "both"):
            m, k = add_suffix(s)
            tot_m += m
            tot_s += k
        if args.cue in ("host", "both"):
            rename_hosts(s, rng)
        # the logical problem must be unchanged
        sol, _ = bfs_shortest(s)
        assert isinstance(sol, list) and len(sol) == s["depth"], s["id"]
        assert verify_chain(s["reference_chain"], s)["success"], s["id"]
        n, exact = count_shortest_solutions(s, s["depth"])
        assert n == s["minimal_chains"], s["id"]
        s["cue"] = args.cue
    json.dump(data, open(args.out, "w"), indent=1)
    msg = f"{len(data)} instances written to {args.out}"
    if args.cue in ("suffix", "both"):
        msg += f"; {tot_m} near-misses marked with the suffix, {tot_s} not located"
    print(msg)


if __name__ == "__main__":
    main()
