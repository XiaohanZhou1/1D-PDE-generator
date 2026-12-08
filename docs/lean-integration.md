# Connect the PDE generator and spectral solver to a Lean proof pipeline

Your coordinator submits a batch plan and receives two outputs keyed by `case_id`. The prover receives the full PDE problem. The evaluator receives the solver's reference label and evidence. Your pipeline supplies the formal Lean statement, calls the model and checks its proof. The [Python bridge](../pde_lean_bridge.py) runs locally and can also be imported from a coordinator.

## 1. Set up the producer

Install Git and Python 3.14. Clone the cross-family branch, then run the remaining commands from the repository root.

```sh
git clone --branch generator-af-f4-pilot --single-branch https://github.com/XiaohanZhou1/1D-PDE-generator.git
cd 1D-PDE-generator
```

**Linux or macOS**

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python pde_lean_bridge.py --repo . --plan examples/public-batch-plan.json --run-dir scratch/lean-batch --exchange scratch/lean-exchange
```

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe pde_lean_bridge.py --repo . --plan examples/public-batch-plan.json --run-dir scratch/lean-batch --exchange scratch/lean-exchange
```

The [public batch plan](../examples/public-batch-plan.json) contains eight cases and runs with the bundled backends. The command prints a JSON object to stdout. Its `snapshot` field points to the completed export. Solver logs go to stderr. Rerun the same plan with the same seed and run directory to resume. Give a changed plan or seed a new run directory. [Checkpoint and replay details](resumable-batch.md)

## 2. Decide where new cases come from

| What you want | How to supply the plan |
| --- | --- |
| Reproduce the public batch | Use the command above. All eight family and parameter choices are already in the file. |
| Generate cases from an existing sampling rule | Use the stratified sampler below. It selects the parameters within its preconfigured families and ranges. |
| Control the mix or test particular coefficients | Have your coordinator write a JSON list such as `[{"family":"E3","parameters":{"gain":5}}]`. Use exact fraction strings, such as `"1/4"`, where appropriate. The bridge supports A1, B3, C2, D2, E3, F3 and F4. |

With an explicit plan the constructors instantiate the parameters in that plan. Changing only the bridge's seed does not choose a new family or redraw those coefficients. For an automatic plan, run the following command with the generator environment's Python (activate the environment or substitute its Python path).

```sh
python -m pdegen.frozen_production freeze --plan scratch/frozen-af.json
```

The sampler uses a fixed seed and selects four parameter combinations from each of two strata in A1, B3, C2, D2, E3 and F3. It excludes known specification hashes found in the repository's evidence directory. With sufficient eligible combinations it produces 48 candidates, to which the solver still has to assign labels. Repeating the sampler with the same rules and evidence gives the same selection. F4 is available via an explicit plan. [Sampling rules](../pdegen/frozen_production.py)

The frozen file contains metadata and a `cases` list. The bridge expects a plain list. This coordinator example runs the 40 sampled cases supported by the bundled backends. Execute it from the repository root with the generator environment's Python.

```python
import json
import sys
from pathlib import Path
from pde_lean_bridge import generate_and_solve, read_batch

repo = Path.cwd()
frozen = json.loads(Path("scratch/frozen-af.json").read_text(encoding="utf-8"))
rows = [
    {"family": case["family"], "parameters": case["parameters"]}
    for case in frozen["cases"] if case["family"] != "A1"
]
plan = Path("scratch/sampled-plan.json")
plan.write_text(json.dumps(rows, indent=2), encoding="utf-8")
run_dir = Path("scratch/sampled-run")
generate_and_solve(repo, plan, run_dir, python=sys.executable, seed=frozen["seed"])
tasks, evaluator_keys, skipped = read_batch(run_dir)
```

To include all 48, retain A1 in the list and pass `legacy_solver=path_to_legacy_solver` to `generate_and_solve` (CLI equivalent: `--legacy-solver`). Dispatchable A1 cases require the compatible original solver directory. New families or a different sampling policy require a corresponding constructor or sampler. [Batch plan contract](batch-workflow.md)

## 3. Connect the prover and evaluator

For any plan, a Python coordinator with the repository root on its import path can call these two functions. Supply the absolute path to the generator's Python if the coordinator uses its own environment.

```python
from pde_lean_bridge import generate_and_solve, read_batch

generate_and_solve(repo, plan, run_dir, python=generator_python, workers=2)
tasks, evaluator_keys, skipped = read_batch(run_dir)
```

To consume an existing run, call `read_batch(run_dir)` directly. For a coordinator in another language, run the CLI in section 1 and read the files under its returned snapshot directory.

| File | Consumer and contents |
| --- | --- |
| `model/tasks.jsonl` | Prover input. Each record contains only `case_id` and `x`, the complete blind problem as rendered by the generator. The public renderer currently writes the problem in Chinese. |
| `judge/keys.jsonl` | Evaluator input. Each record contains the same `case_id`, the reference `y` (`STABLE` or `UNSTABLE`), family, evidence grade, hashes and paths to the exact instance and evidence. These paths are relative to the run directory. |
| `judge/skipped.jsonl` | Intake record of excluded cases with their status or reason. |
| `snapshot.json` | Completion marker with the generator commit, plan hash, seed, counts and SHA-256 hashes of the three JSONL files. |

Send each prover only its `x` and the reviewed mathematical definitions. Keep the answer keys, solver logs, certificates and original run directory with the evaluator. Use the full specification hash (`case_id`) to deduplicate cases across batches and join each proof to its reference. Keep the run directory alongside the snapshot so the evidence paths remain usable.

The bridge admits completed, unique cases that passed the solver's label check and have evidence grade `RIGOROUSLY_CERTIFIED` or `EXACT_LINEAR_SPECTRUM`. Numerical-only evidence (`CONVERGED_NUMERICAL`) and unresolved cases (`UNCERTAIN`) go to the skipped records.

## 4. Define and check the Lean proposition

1. **Freeze the statement.** Prepare a reviewed Lean template for each supported family. Instantiate the exact parameters, specified state or wave, linearization, boundary conditions, function space and operator domain. Fix the types of `Case.Stable` and `Case.Unstable` before the proof attempt. Record a case that lacks a reviewed template as `NEEDS_FORMALIZATION`.
2. **Use the spectral object in the problem.** For a linearized evolution generator, `STABLE` excludes every spectral point with positive real part, and `UNSTABLE` requires one such point. For a temporal Floquet problem, apply the same distinction to the spectrum of the one-period evolution operator outside the unit circle. Preserve the full space and any required Bloch parameter range. A finite truncation needs a proved connection to the stated operator.
3. **Check the model's chosen conclusion.** Ask for a predicted label and `Answer.lean`. An evaluator-owned checker should verify the submitted theorem has the corresponding frozen type. Pin the Lean and Mathlib versions and inspect the theorem's transitive axiom dependencies with `#print axioms`. Reject `sorryAx` and unapproved assumptions. On retry, return the Lean diagnostics and reuse the same PDE and frozen definitions. [Lean axiom checks](https://lean-lang.org/doc/reference/latest/Axioms/)
4. **Score proof and label separately.** After the Lean check, join the prediction to the reference by `case_id`. A correct label without a checked proof counts toward classification accuracy only. If a checked theorem disagrees with the solver, retain the proof, template version and solver evidence for review. Report the numbers generated, admitted, formalized and proved.
