# Supplementary analysis code

This directory holds the supplementary analyses of the manuscript and the
recorded unified benchmark. They import the one implementation tree of the
package (`code/`, `scripts/`, `tests/` at the package root) instead of
duplicating it. Install the pinned dependencies in the package-root
`requirements.txt` and consult the package-root `README.md`.

From the integrated package root:

    python -B scripts/verify_package.py
    python -B supplement/code/analysis/verify_hefei_snapshot.py
    python -B supplement/code/analysis/verify_review_fixes.py
    python -B supplement/code/analysis/verify_protected_nosearch.py

The manuscript benchmark tables and Figure 3 are rebuilt with:

    python -B supplement/code/analysis/render_benchmark_tables.py supplement/code/analysis/benchmark_results ../rcr_tables
    python -B supplement/code/analysis/plot_benchmark_results.py --output ../rcr_figures/fig10_results.pdf

`analysis/benchmark_results/` holds the recorded unified benchmark (30 paired
streams per workload) that every table and figure of the manuscript is built
from. The historic per-stream CSV summaries required by
`analysis/reanalyse_paired_results.py` are included at
`history/step16_code_only_backup/results/`. `history/osm_hefei_original/` is
the frozen source snapshot replayed by `analysis/verify_hefei_snapshot.py`;
its bytes are fixed by the recorded evidence fingerprint and are therefore not
edited. `opt/work_budget.py` holds the deterministic work-budget policy used by
`analysis/run_work_budget_repro.py`.

The reanalysis and Hefei replay write results in `analysis/`; run them on a copy
when preserving the package's checksums. They do not establish recovery of the
original historical per-event logs or bit-identical wall-clock behavior.
