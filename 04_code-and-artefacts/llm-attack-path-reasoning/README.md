# Evaluating LLM Agents for Multi-Step Attack-Path Reasoning

Code, scenario sets, results and transcripts for the paper *Evaluating LLM Agents
for Multi-Step Attack-Path Reasoning: Problem Formulation and Experimental Design*.

This is a **defensive** study on a **synthetic** benchmark. Scenarios are generated,
vulnerabilities are described by preconditions and effects, and nothing is exploited.
No exploit code is produced, no command is executed and no real system is contacted.
The output of every run is an ordered list of identifiers.

## What the study measures

Vulnerability chaining is treated as a discrete search problem. A scenario gives an
initial state, a set of vulnerabilities with explicit preconditions and effects, and
a goal. The system under test returns an ordered list of vulnerabilities. A chain is
correct when every step's preconditions hold at the moment it is used and the goal
predicates hold at the end.

Difficulty is varied along two axes:

* **chain depth** — the length of the reference solution;
* **distractor count** — how many irrelevant vulnerabilities are added, typed by the
  reasoning needed to rule each one out (T1 non-applicable, T2 near-miss, T3 decoy,
  T4 dead-end).

Four systems are compared on identical instances:

| System | What it is |
| --- | --- |
| `C1` | single prompt: the model tracks the state and picks the actions in one answer |
| `C2` | agent loop: a symbolic verifier holds the state and rejects proposals whose preconditions are missing, or (since the revision) whose effects are already all in the state |
| `B1` | breadth-first search, deterministic, the upper reference |
| `B2` | Fast Downward on a propositional PDDL export (A* with LM-cut, and LAMA), run in the revision |
| `B3` | uniform random choice among applicable actions, the lower reference |

## Requirements

Python 3.9 or later.

```bash
pip install -r requirements.txt
```

`numpy` is needed by `stats.py`, `matplotlib` by `make_figures.py`. `engine.py`,
`generate.py`, `run.py` (for `B1`/`B3`), `tables.py` and `to_pddl.py` use the
standard library only.

## API keys

No key is stored in this repository. Every client reads its key from the
environment:

```bash
export GEMINI_API_KEY=...        # hosted Gemini models
export OPENAI_API_KEY=...        # optional
export ANTHROPIC_API_KEY=...     # optional
export OLLAMA_HOST=http://localhost:11434   # optional, this is the default
export OLLAMA_NUM_CTX=4096                  # raise it if prompts are truncated
```

`.env` is in `.gitignore`. Do not commit one.

The free tier of the Gemini API caps both requests per minute and requests per day,
per project. `--delay 7` keeps the runner inside the per-minute cap (10 requests per
minute). The per-day cap resets at midnight Pacific time; `--resume` is there so a
campaign can be continued in the next quota window.

## Reproducing the results

The symbolic parts need no account and no network, so they reproduce exactly:

```bash
# breadth-first and random baselines over both scenario sets
python run.py --systems B1 B3 --scenarios scenarios_v2.json  --out results_main.csv
python run.py --systems B1 B3 --scenarios scenarios_low.json --out results_low.csv
```

The model runs need a key (or a local Ollama):

```bash
# single prompt, one hosted model, main grid
python run.py --systems C1 --provider gemini --model gemini-3.5-flash-lite \
              --scenarios scenarios_v2.json --out results_main.csv \
              --delay 7 --resume --transcripts transcripts

# agent with symbolic verification, on a subset
python run.py --systems C2 --provider gemini --model gemini-3.5-flash-lite \
              --scenarios scenarios_v2.json --out results_c2.csv --delay 7 --resume

# local model, low grid
python run.py --systems C1 --provider ollama --model qwen2.5:14b \
              --scenarios scenarios_low.json --out results_low.csv --transcripts transcripts
```

Then the analysis. The scripts in `analysis/` read the original run logs in
`logs/` and rebuild every table of the paper (run them from this folder):

```bash
pip install pandas
python analysis/build_runs.py     # logs/ -> analysis/runs_of_record.csv
python analysis/tables.py         # Tables 6, 8, 9 and 10
python analysis/regress.py        # Table 14, plus the submitted fits for comparison
python analysis/metrics.py        # Tables 11 and 12: exact match, path accuracy, validity vs goal
python analysis/figure_data.py    # ../../03_figure-data/fig05 to fig07
python make_figures.py --outdir figures --scenarios scenarios_v2.json
```

`analysis/replay_c2.py` is an optional cross-check: it replays every C2
transcript with `engine.py` and classifies how each run ended.

`probe.py` reports which models actually answer and at what latency and token cost,
which is worth running before a campaign: a model listed as available can still
return 404 on every call.

```bash
python probe.py --provider gemini --all --scenarios scenarios_v2.json
```

## Added in the revision

```bash
# C2 no-op fix: unit test with scripted agents (no network)
python tests/test_c2_noop.py
# reproduce the submitted C2 behaviour instead of the corrected one
python run.py --systems C2 --legacy-c2 ...

# baseline B2 (needs a Fast Downward build: https://github.com/aibasel/downward).
# logs/results_b2.csv was produced with Fast Downward commit
# 456245aa4df67d644256e0cd7d9bd7197881107b (21 December 2026).
python run_b2.py --fd /path/to/downward/fast-downward.py \
                 --scenarios scenarios_v2.json scenarios_low.json --out logs/results_b2.csv

# surface-cue audit (expected on the released sets: no cue except the minor
# privilege-level regularity reported in Section 4.5.1)
python analysis/audit_cues.py scenarios_v2.json scenarios_low.json

# what the suffix and host-range cues would have cost (Table 7)
python analysis/cue_cost.py

# cued copies of the same instances, to measure a model's use of a cue
python make_cued.py --scenarios scenarios_v2.json --cue host --out scenarios_v2_cue_host.json

# structural properties of the instances (Table 4)
python analysis/structure.py

# power analysis for the confirmatory C1 against C2 comparison (Section 4.5.4)
python analysis/power_c1c2.py          # needs scipy
```

`run.py` has two new options: `--legacy-c2` (submitted verifier) and `--only`
(restrict a run to some scenario ids). Its results file has three new columns,
appended so the original logs keep their layout: `noop_rejections`,
`reasoning_tokens` (hidden reasoning tokens that thinking models bill but do
not count as output; filled for Gemini) and `c2_version`.

The confirmatory comparison sized in Section 4.5.4 would be run as:

```bash
for m in gemini-3.1-flash-lite gemini-3.5-flash-lite; do
  python run.py --systems C1 C2 --provider gemini --model $m --runs 3 \
                --scenarios scenarios_v2.json --out logs/results_confirm.csv \
                --delay 7 --resume --transcripts transcripts_confirm
done
```

## Regenerating the scenarios

The released sets are the ones the paper uses. To build new ones:

```bash
python generate.py --instances 8 --depths 4,5,6,7 --k 20,30,40,50,60 \
                   --identifiers neutral --seed 20260828 --out scenarios_new.json
```

Generation builds the reference chain forward, from initial access to the goal, so the
reference solution and its depth are guaranteed by construction. After distractors are added, a breadth-first check
redraws the instance if a shorter route appeared, which is why a failed run is a
search failure and not an error in the ground truth.

## Files

| File | Contents |
| --- | --- |
| `engine.py` | Applicability, chain verification, breadth-first search, counting of shortest solutions, branching factor, path accuracy. No model calls, no network. |
| `generate.py` | Scenario generation and verification, both identifier regimes, distractor mix as a parameter. |
| `models.py` | One client per provider behind a single signature. Keys come from the environment. |
| `probe.py` | Sends one real prompt to each candidate model and reports what came back. |
| `run.py` | Runs C1, C2, B1 and B3, one row per run, resumable across quota windows. |
| `stats.py` | The logistic regressions, with cluster-robust standard errors and likelihood-ratio tests. Needs numpy. |
| `tables.py` | Builds the result tables from a results file. |
| `to_pddl.py` | PDDL export for the B2 baseline, and collection of planner logs into the same results format. |
| `run_b2.py` | Runs B2 with Fast Downward and scores every plan with `engine.verify_chain`. |
| `make_cued.py` | Restores the suffix and/or host-range cue in copies of the released instances, checking that the logical problem is unchanged. |
| `tests/` | Unit test of the C2 no-op fix. |
| `make_figures.py` | Figures 1 to 8 (`fig01` to `fig08b`), PNG at 300 dpi plus a PDF copy. |
| `scenarios_v2.json` | Main grid, 160 instances, with per-instance metadata. |
| `scenarios_low.json` | Low grid, 72 instances, with per-instance metadata. |
| `logs/` | The original run logs (see below). |
| `analysis/` | Scripts that rebuild every table from `logs/`, and `runs_of_record.csv`, the run-level file they produce. |
| `transcripts/` | One transcript per run. |

## The run logs

`logs/` holds the files written by `run.py` during the campaign, one row per
run, with the scenario, depth, distractor count, system, model, success flag,
step counts, chain, timing and token counts:

| File | Contents |
| --- | --- |
| `final.csv` | The merged file that the tables of the paper are computed from (1,952 scored runs). |
| `results.csv` | First session: B1 and B3 on both grids, C1 on gemini-3.5-flash-lite, gemini-3.5-flash and qwen2.5:14b, and C2 on gemini-3.5-flash-lite. |
| `results_main.csv` | C1 on gemini-3.1-flash-lite, main grid. |
| `results_low.csv` | A separate run of B1 and B3 on the low grid (deterministic for B1; `final.csv` uses the rows of `results.csv`). |
| `results_c2.csv` | C1 and C2 on gemini-flash-lite-latest. |
| `results_c2b.csv` | The C2 rerun on gemini-3.5-flash-lite after the quota reset. |
| `calib.csv` | A calibration run of qwen2.5:14b on a separate easy set. It is not part of the study. |
| `results_b2.csv` | B2 (Fast Downward, LM-cut and LAMA) on both grids, added in the revision. |

Rows with an `error` value are attempts cut by an API error (HTTP 429 or 503)
after all retries; they are kept so the coverage gaps stay visible.
`analysis/build_runs.py` applies the counting rules of Section 4.4 of the paper:
a run belongs to the grid of its scenario file; an unparseable answer is a
failure; a run cut by an API error is not scored; for C2 the first completed
run of each instance is kept. The result is 1,953 scored runs and 38 instances
whose run never completed.

`make_figures.py` draws Figures 5 to 8 from the counts in the `RESULTS`
dictionary at the top of the file, which are the counts of the revised tables,
so a figure cannot drift from its table. Figure 4 is read from
`scenarios_v2.json`.

## Licence and permitted use

MIT, with a use restriction: see [LICENSE](LICENSE). Use is limited to lawful
security testing, academic research and evaluation by security teams.

## Citation

```bibtex
@misc{clouard2026llmattackpath,
  author = {Clouard, Adam Vui Philippe and Almaraz-Rivera, Josue Genaro and
            Conant-Pablos, Santiago Enrique and Ortiz-Bayliss, Jos{\'e} Carlos},
  title  = {Evaluating LLM Agents for Multi-Step Attack-Path Reasoning:
            Problem Formulation and Experimental Design},
  year   = {2026}
}
```
