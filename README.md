# RCR: Minimal Reproduction Package

This package provides the Release-Conflict Route Search (RCR) policy, its
simulator, comparison policies, experiment entry points, mechanism tests, and
the recorded benchmark results behind the manuscript's tables and figure. RCR is
implemented in `code/rosr/`; the internal name `rosr` remains in filenames and
command-line method names.

This package runs and verifies the algorithm standalone. The core algorithm,
model, and comparison policies retain their original sources; scripts are
adapted to this package layout.

## Scope

The simulator generates synthetic task streams from the supplied seeds. A
single run compares RCR with the density baseline on the same stream and
checks both trajectories against the physical and action audits.

The package contains one implementation tree (`code/`, `scripts/`, `tests/`),
the supplementary analyses that import it, the recorded unified benchmark
behind every table and figure of the manuscript, the retained Hefei road-network
evidence with its 450 recorded episodes, and five per-stream result summary
tables used by the statistical reanalyses.

The retained summaries contain per-stream summaries, not the original per-event
logs or the original source fingerprints of those grid experiments. They can be
reanalysed but cannot independently establish an exact replay of every recorded
run. The Hefei evidence is separately fingerprinted and can be replayed. A new
wall-clock-limited run may differ from the recorded results.

## Benchmarked configuration

The benchmarked protocol runs the distributed core with three configuration
switches:

- `use_exposure=False` disables the Exposure rule. The benchmark also sets
  `beta=0` to disable the ready-queue score.
- `strengthen_conflicts=True` tightens small release-floor certificates by
  lowering release floors while preserving infeasibility. The cut-family
  ablation switches it off, and the `Plain floor` and `Tuple no-good` variants
  implement the two control families.
- `end_to_end_budget=True` charges the 0.1 s soft deadline from policy entry,
  so initialization and search share one budget. `enable_search=False` yields
  the matched no-search control.

`scripts/run_rosr.py --protocol eswa` selects this configuration. The default
protocol, named `historical`, keeps the earlier parameter combination
(`beta=0.25`, the Exposure rule enabled, and the additional-search budget
started after initialization).

The unified benchmark behind every table and figure of the manuscript is
distributed with the package:

- `supplement/code/analysis/eswa_unified/`: aggregated results, per-episode
  observations and the run provenance for the 30 paired streams of each
  workload (grid seeds 20463000-20463029, Hefei seeds 20464000-20464029).
- `supplement/code/analysis/render_eswa_results.py`: rebuilds the manuscript
  table macros from those results.
- `supplement/code/analysis/make_eswa_results_figure.py`: rebuilds Figure 3, the
  edge-load sweep and the value-time Pareto comparison.
- `supplement/code/analysis/run_eswa_unified.py`: reruns the unified benchmark
  with the corrected E2E baseline (`edge_adapter`) used by the manuscript. The
  archival repair that replaced the defective `e2e_insertion` arm is recorded
  in `supplement/code/analysis/eswa_unified/provenance.json`; reproducing the
  distributed results does not require the original pre-correction run.

Wall-clock limits, hardware and solver versions still change trajectories and
timings; the distributed results are the recorded run, not a promise of an
identical re-execution.

## Environment

- 64-bit CPython 3.12 and Windows 11 were used for the checks described below.
- Install the pinned NumPy and SciPy versions from `requirements.txt`. SciPy
  supplies the HiGHS optimization backend; no separate solver is required for
  the included default algorithm and tests.
- Rebuilding the manuscript figure additionally needs `matplotlib`; it is not
  required for the algorithm, the tests or the verification commands.
- A 0.1-second additional-search budget is used by default. Wall-clock limits,
  hardware, solver versions, and parallel execution can change search
  trajectories, completion values, and timings. A seed identifies the input
  stream; it does not guarantee identical measured runtimes or decisions.

## Quick start

Run these commands from this directory in PowerShell. The virtual environment
is created beside the package so that generated files stay outside it.

```powershell
python --version
python -m venv ..\rcr_venv
..\rcr_venv\Scripts\python.exe -m pip install -r requirements.txt
..\rcr_venv\Scripts\python.exe -B scripts\verify_package.py
..\rcr_venv\Scripts\python.exe -B scripts\run_rosr.py --seed 20460400 --profile tighter_deadlines
```

Add `--protocol eswa` to run the benchmarked policy (Exposure rule and
ready-queue score disabled, strengthened release-floor cuts enabled, 0.1 s
end-to-end event budget) instead of the default protocol:

```powershell
..\rcr_venv\Scripts\python.exe -B scripts\run_rosr.py --seed 20460400 --profile tighter_deadlines --protocol eswa
```

The verification command checks the retained Python source hashes, the frozen
model and policy identity, and runs 79 mechanism tests. The example episode
prints JSON; a successful comparison reports `stream_hashes_equal: true` and
`audited: true`. Values and timing need not match a previous run exactly.

On success, all 79 tests pass; in the single-episode output the stream hashes of both methods must agree and the audit result must be true.

To save the RCR task, event, decision, and summary files, choose a directory
outside the package, for example:

```powershell
..\rcr_venv\Scripts\python.exe -B scripts\run_rosr.py --seed 20460400 --profile tighter_deadlines --output ..\rcr_runs\smoke_20460400
```

A small paired batch can be run with:

```powershell
..\rcr_venv\Scripts\python.exe -B scripts\run_rosr_bench.py --seeds 20460400 --profiles tighter_deadlines --methods e2e_resource_density,rosr --workers 1 --label quick_check
```

Batch outputs default to a sibling `VCS-E2E_runs/` directory. Cached episodes
are checked against the relevant algorithm, control, and policy fingerprints;
use a new output directory or label when changing run settings to avoid mixing
results.

## Supplementary data and verification

All paths below are relative to the integrated package root. Install the same
`requirements.txt` as in the quick start.

```powershell
python -B scripts\verify_package.py
python -B supplement\code\analysis\verify_hefei_snapshot.py
python -B supplement\code\analysis\reanalyse_paired_results.py
python -B supplement\code\analysis\reanalysis_sensitivity.py
python -B supplement\code\analysis\verify_review_fixes.py
python -B supplement\code\analysis\verify_protected_nosearch.py
python -B supplement\code\analysis\run_work_budget_repro.py --seeds 20460400 --profiles coupled_primary
python -B supplement\code\analysis\run_alns_control.py --variant alnsv2 --seconds 0.1 --seeds 20423000 --profiles coupled_primary
python -B supplement\code\analysis\run_protected_nosearch.py
python -B supplement\code\analysis\run_matched_monolithic.py
```

The manuscript tables and Figure 3 are rebuilt from the distributed benchmark
results with:

```powershell
python -B supplement\code\analysis\render_eswa_results.py supplement\code\analysis\eswa_unified <output-dir>
python -m pip install matplotlib==3.10.9
python -B supplement\code\analysis\make_eswa_results_figure.py
```

`render_eswa_results.py` writes the manuscript table macros and the paired
statistics table; `make_eswa_results_figure.py` writes `fig10_results.pdf` next
to the script and needs `matplotlib` in addition to the pinned dependencies.

For a short simulation check of the whole unified matrix, run one task stream
per workload. Set `--count 30` to rerun the paper-sized matrix using its
published seeds. Use a new output directory for either run.

```powershell
python -B supplement\code\analysis\run_eswa_unified.py ../eswa_smoke --count 1 --workers 4
```

`scripts\verify_package.py` checks the retained Python source hashes, the frozen
model and policy identity, the protocol description hash, and runs the 79
mechanism tests. The Hefei command checks the retained source/data fingerprints
and 450 recorded episodes, not the original elapsed wall times. The reanalysis
commands read the retained CSV summaries rather than rerunning the experiments.
These commands write files under `supplement/code/analysis/`; run them on a copy
if you need to preserve the original package hashes. The remaining commands
verify the cross-event release-floor cut indicator and guarded acceptance
contract, the released Protected-NS observations and their paired statistics,
deterministic solver work-budget repeatability, standalone ALNS/ALNSv2 controls,
the 30-stream Protected-NS ablation, and the strictly serial matched-snapshot
monolithic MILP comparison.

- `supplement/opt/osm_hefei/`: OSM road-network snapshot and case traces.
- `supplement/code/history/step16_code_only_backup/results/`: five retained
  per-stream CSV summaries used by the statistical analyses.
- `supplement/code/history/osm_hefei_original/`: frozen source snapshot of the
  road-network case runner and auditor. Its bytes are fixed by the recorded
  evidence fingerprint, so it is replayed in an isolated staging tree by
  `supplement/code/analysis/verify_hefei_snapshot.py` rather than edited.
- `supplement/code/osm_hefei/`: layout-adapted copies of the road-network
  contract and auditor used by the supplementary runners.
- `supplement/PROVENANCE.md`: source, checksum and reproducibility limits.
- `supplement/requirements-network-optional.txt`: optional mapping and plotting
  dependencies for rebuilding the road graph or its figure. The retained graph
  and trace replay do not require rebuilding it or querying a live map service.

The complete manuscript and its editable source files are submitted separately.
This archive can be supplied as one supplementary item; a data repository link
or an explanation of unavailable data may still be required at submission.

## Contents

- `code/rosr/`: RCR policy, scheduling, optimization, and checks.
- `code/runtime/`: simulator, routing, and physical/action auditing.
- `code/baselines/`: retained comparison policies.
- `code/bootstrap.py`, `code/frozen_metadata.py`: path setup and source identity.
- `scripts/`: verification, single-run, batch, model, and scale entry points.
- `tests/`: mechanism and package-boundary tests.
- `requirements.txt`: pinned runtime dependencies.
- `supplement/code/analysis/`: supplementary experiments, the recorded unified
  benchmark, and the table and figure generators.
- `supplement/code/analysis/eswa_unified/`: recorded unified benchmark results.
- `supplement/opt/osm_hefei/`: the retained Hefei road network and its 450
  recorded case episodes.

The package ships one implementation of the algorithm: `code/`, `scripts/`, and
`tests/` are the only sources of the policy, the simulator, the comparison
policies, and the entry points, and the supplementary analyses import them from
there.

For options, run the desired entry point with `--help`. The source hashes are
integrity checks, not a signature or independent proof of experimental
provenance.

## License

The source code, simulator scripts, and synthetic experiment summaries are released under the MIT License (see `LICENSE`). Retained OpenStreetMap Hefei road-network data under `supplement/opt/osm_hefei/data/` remain subject to the Open Database License (ODbL-1.0).
