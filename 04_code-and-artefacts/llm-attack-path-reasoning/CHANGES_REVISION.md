# Changes made for the first revision

All original logs, scenario files and transcripts are unchanged.
`analysis/build_runs.py` still rebuilds `analysis/runs_of_record.csv` byte for byte,
and every table of the submitted paper still reproduces from it.

## Code changes

| File | Change | Reviewer comment |
| --- | --- | --- |
| `run.py` | C2 verifier rejects a proposal whose effects are already all in the state (no-op) and tells the model why. `--legacy-c2` restores the submitted behaviour. New `--only` option. Three new CSV columns, appended: `noop_rejections`, `reasoning_tokens`, `c2_version`. | R1.1, R2.1 |
| `models.py` | The Gemini client also returns `thoughtsTokenCount` (hidden reasoning tokens), logged as `reasoning_tokens`. Clients that return three values still work. | R2.2 |
| `to_pddl.py` | `--collect` could not parse Fast Downward's current log format (two spaces before `(1)`); the regular expression is fixed. | R2.3 |
| `run_b2.py` (new) | Runs B2 (Fast Downward, A* + LM-cut and LAMA) and scores every plan with `engine.verify_chain`. | R2.3 |
| `logs/results_b2.csv` (new) | B2 results: 464 runs, all solved, every plan equal to the reference chain. | R2.3 |
| `tests/test_c2_noop.py` (new) | Scripted agents reproduce the no-op loop and check the fix. No network. | R1.1, R2.1 |
| `analysis/power_c1c2.py` (new) | Power and sample size for the paired C1 against C2 comparison (Connor 1987, and Monte Carlo of the exact test). | R1.1, R2.1 |
| `analysis/cue_cost.py` (new) | Model-free cost of the suffix and host-range cues, plus a counterfactual on recorded C1 failures (Table 7). Outputs `cue_cost_instances.csv`, `cue_cost_runs.csv`. | R1.3 |
| `analysis/audit_cues.py` (new) | The surface-cue audit that the paper says is released (it was not in the repository). | R1.3 |
| `make_cued.py` (new) | Restores either cue in copies of the released instances, verifying the logical problem is unchanged. | R1.3 |
| `analysis/structure.py` (new) | Structural properties of the instances (Table 4). | R1.5 |
| `analysis/c2_replay.csv` (new) | Output of the existing `analysis/replay_c2.py`, which classifies how each C2 run ended. | R1.1 |
| `README.md`, `requirements.txt` | Document the above. | - |

## Findings made while revising

* The paper said the surface-cue audit was part of the released code; it was not.
  It is now (`analysis/audit_cues.py`).
* The audit now also checks the identifier leak (identifier numbers carry
  neither role nor order: mean percentile rank of reference steps 0.507).
* The audit flags one minor remaining regularity: privilege levels `admin` and
  `user` occur only in 77 near-miss distractors (1.1%). It is reported in the paper.
* The generator's `--identifiers real` mode draws CVE-format identifiers at random.
  It does not implement the "authentic identifiers consistent with their
  published descriptions" described in the submitted paper; the text is corrected.
* Transcript files are named by instance, model and run, so a later attempt
  overwrites an earlier one. For 4 of the 32 scored C2 runs
  (d4_k60_i20260942, d6_k40_i20261242, d7_k20_i20261432, d7_k40_i20261825, all
  gemini-3.5-flash-lite) the transcript belongs to a later attempt; the run of
  record survives in the logs. The 20 empty transcript files are attempts cut by
  HTTP 429 at the first call. All 529 scored C1 runs match their transcripts.
  Suggested fix for future campaigns: add the attempt number or a timestamp to
  the transcript file name.
* Every capability a reference step consumes is produced by the step just before
  it, so the chains contain no long-range dependency. This is now reported as a
  limitation.

## Not done (new model runs)

The confirmatory C1 against C2 comparison, repeated runs per instance, a reasoning
model, runs on cued instances and the authentic-identifier comparison need new
model calls and were not run in this revision. The command for the confirmatory
comparison is in `README.md`.
