Supplementary experiment and data subtree
=========================================

This subtree is part of the integrated RCR reproducibility package. See the package-root README.md for installation, scope, license information, and commands. It contains the supplementary analysis code that imports the package's single implementation tree, the recorded unified benchmark behind every manuscript table and figure, five historical per-stream summary CSVs, and the static OpenStreetMap Hefei network with its 450 recorded case episodes.

From the integrated package root (use a copy if preserving checksums):
  python -B scripts/verify_package.py
  python -B supplement/code/analysis/verify_hefei_snapshot.py
  python -B supplement/code/analysis/reanalyse_paired_results.py
  python -B supplement/code/analysis/verify_review_fixes.py
  python -B supplement/code/analysis/verify_protected_nosearch.py

Do not interpret the historical CSV summaries or the unit tests as the original per-event logs or as proof of identical wall-clock runs.
