"""Checks the C2 no-op fix with scripted models (no network)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run import run_c2

S = {s["id"]: s for s in json.load(open("scenarios_v2.json"))}

def looper(sid):
    """Proposes the first reference step forever: the shape of 4 of the 5 failures."""
    first = S[sid]["reference_chain"][0]
    return lambda prompt, model: ('{"next": "%s", "reasoning": "x"}' % first, 10, 5)

def stutter(sid):
    """Proposes each reference step twice in a row, then moves on."""
    seq = [v for v in S[sid]["reference_chain"] for _ in (0, 1)]
    it = iter(seq)
    return lambda prompt, model: ('{"next": "%s", "reasoning": "x"}' % next(it), 10, 5)

def after_noop_moves_on(sid):
    """Re-proposes step 1 once, and moves to the next step only after it is told
    that step 1 changed nothing. Under the legacy verifier it never hears that."""
    ref = S[sid]["reference_chain"]; state = {"i": 0, "repeated": False}
    def call(prompt, model):
        if "changes nothing" in prompt:
            state["i"] += 1
        elif state["i"] == 0 and state["repeated"]:
            pass
        elif state["i"] == 0:
            state["repeated"] = True
        else:
            state["i"] += 1
        i = min(state["i"], len(ref) - 1)
        return '{"next": "%s", "reasoning": "x"}' % ref[i], 10, 5
    return call

sid = "d7_k60_i20262252"          # one of the instances that failed by looping
d = S[sid]["depth"]; budget = 3 * d + 5

r = run_c2(S[sid], looper(sid), "m", None, legacy=True)
assert not r["success"] and r["turns"] == budget and r["valid_steps"] == budget and r["noop_rejections"] == 0
print("legacy, looper :", r["turns"], "turns,", r["valid_steps"], "accepted no-ops, success", r["success"])

r = run_c2(S[sid], looper(sid), "m", None)
assert not r["success"] and r["valid_steps"] == 1 and r["noop_rejections"] == budget - 1
print("fixed,  looper :", r["turns"], "turns,", r["noop_rejections"], "no-ops rejected, chain", r["chain"])

r = run_c2(S[sid], stutter(sid), "m", None)
assert r["success"] and r["chain"] == S[sid]["reference_chain"] and r["noop_rejections"] == d - 1
print("fixed,  stutter:", "success", r["success"], "noops", r["noop_rejections"], "exact", r["chain"] == S[sid]["reference_chain"])

r = run_c2(S[sid], stutter(sid), "m", None, legacy=True)
assert r["success"] and len(r["chain"]) == 2 * d - 1
print("legacy, stutter:", "success", r["success"], "chain length", len(r["chain"]), "(duplicates kept in the chain)")
print("all checks passed")
