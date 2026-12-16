# Data provenance and limits

The `supplement/` subtree is derived from `RCR_Supplementary_Material.zip`, SHA-256 `29a88f192396fdbd3e15a343f0c156e596c5ca91c941b90de329fcc3284848b8`. Its frozen Hefei source snapshot, network data and confirmation episodes are retained. The five retained CSV summaries come from `code/history/step16_code_only_backup/results/` and were verified against that archive's manifest. The package keeps one implementation tree (`code/`, `scripts/`, `tests/`), and the 79 mechanism tests cover that tree.

The retained CSVs contain per-stream summaries, not the original per-event traces or recovered original experiment-source fingerprints. Reanalysis of these summaries and a new execution from fixed seeds are distinct checks. Wall-clock limits, hardware and solver behavior can change new decisions and timings. The 450 Hefei traces can be independently replay-audited with the included fingerprinted source snapshot; this does not recreate original wall timings.

## Matched controls and benchmark runners

- `supplement/code/analysis/verify_review_fixes.py`: verifies the cross-event release-floor cut indicator and guarded acceptance/baseline behavior on targeted edge cases.
- `supplement/code/analysis/run_protected_nosearch.py` and `protected_nosearch_summary.json`: paired 30-stream Protected-NS control isolating LBBD packing from continuation/guards on grid and Hefei.
- `supplement/code/analysis/run_matched_monolithic.py` and `matched_monolithic_summary.json`: strictly serial, matched-snapshot 30-stream comparison of LBBD, prefix-only monolithic MILP, and Eq. (6)-strengthened monolithic MILP.
- `supplement/code/analysis/run_alns_control.py`: standalone audited runners for `ALNSPolicy` and adaptive `ALNSv2`.
- `supplement/code/analysis/run_work_budget_repro.py` and `supplement/code/opt/work_budget.py`: deterministic solver work-budget repeatability verifier (256 MIP nodes, 16 MIP calls, 10,000 LP iterations).
- `supplement/code/analysis/rcr_upgraded.py`, `run_iotj_upgrade_experiments.py`, `verify_upgrade.py`, and `upgrade_results/`: v2.1.0 exact FB-DP release-floor lifting, 2×2 orthogonal cut ablation, full-episode monolithic MILP benchmarks, non-paused real-time compute-latency injection, and 3-RSU spatially heterogeneous Hefei V2I-TDMA runs (leaving frozen `code/rosr/` and `code/runtime/` untouched).

## Benchmarked configuration and integrity records

The distributed core is the implementation benchmarked in the manuscript. Its decision rules are selected by three switches: the Exposure rule and the ready-queue score (`use_exposure=False`, `beta=0`), the strengthened release-floor certificate (`strengthen_conflicts=True`), and the end-to-end 0.1 s event budget (`end_to_end_budget=True`); the matched no-search control uses `enable_search=False`. The protocol description is `supplement/code/MODEL_OPTIMIZATION_PROTOCOL.md`, section "基准协议".

`supplement/code/analysis/benchmark_results/` holds the recorded unified benchmark: `grid/results.json`, `grid/observations.csv`, `hefei/results.json`, `hefei/observations.csv` and `provenance.json`, covering 30 paired streams per workload with grid seeds 20463000-20463029 and Hefei seeds 20464000-20464029. `render_benchmark_tables.py` rebuilds the manuscript table macros from these files and `plot_benchmark_results.py` rebuilds Figure 3. `provenance.json` records that the `edge_adapter` arm was replayed over 150 episodes of the original run to replace a defective `e2e_insertion` arm; that archival repair needs the original pre-correction run directory, which is not distributed, and is not needed to rebuild the distributed results.

The integrity records cover every distributed file: `code/frozen_metadata.py` (expected source hashes, preserved core hashes, the frozen policy hash and the protocol-description hash) and `SHA256SUMS`, which lists every distributed file. `scripts/verify_package.py` checks those records and runs the 79 mechanism tests against the frozen policy hash `0dfb21cb434aa02a8db8fa6f5d4c15c8ba9b3ccf9793e1143e107c1aec4ffe73`. Wall-clock limits, hardware and solver behavior can still change new decisions and timings; the retained results are the recorded run, not a guaranteed identical re-execution.

Map data © OpenStreetMap contributors, Open Database License (ODbL): https://www.openstreetmap.org/copyright. The road network is real; task arrivals, service characteristics and deadlines are synthetic. The source code and synthetic summaries are released under the MIT License (see root `LICENSE`).
