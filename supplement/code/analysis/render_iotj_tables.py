"""Render IEEE IoTJ LaTeX tables and supplementary paired statistics from audited unified JSON/CSV runs.

Sources:
  - supplement/code/analysis/benchmark_results/{grid,hefei}/{results.json,observations.csv}
  - supplement/code/analysis/extended_results/{ub_summary.json,tdma_results.json,tight_cuts_results.json,monolithic_unified_summary.json}

Outputs:
  - paper/iotj_results.tex
  - paper/iotj_supp_stats.tex
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_BASE = Path(__file__).resolve().parent / "benchmark_results"
RUN_ADD = Path(__file__).resolve().parent / "extended_results"
PAPER = ROOT.parent / (ROOT.name + "_runs") / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

CORE = {
    "coupled_primary": "Primary",
    "edge_dominant": "Edge limited",
    "tighter_deadlines": "Tight deadlines",
}
REFERENCE = {**CORE, "ample_edge": "Ample edge", "low_load": "Low load"}
SWEEP = {
    "edge_m1.0": "1.0",
    "coupled_primary": "1.5",
    "edge_m2.0": "2.0",
    "edge_dominant": "2.5",
    "edge_m3.0": "3.0",
}
TDMA_LABELS = {
    "primary_tdma": "Primary ($B{=}1.0$)",
    "edge_limited_tdma": "Edge limited ($B{=}1.0$)",
    "tight_deadlines_tdma": "Tight dl. ($B{=}1.0$)",
    "burst_corr_tdma": "Burst+Corr. ($B{=}1.0$)",
}
TDMA_SENS_LABELS = {
    "tdma_rate_075": "Primary ($B{=}0.75$)",
    "tdma_rate_050": "Primary ($B{=}0.50$)",
    "tdma_hetero": "Primary (Hetero.\\ $\\delta_j$)",
}
METHOD_LABEL = {
    "rcr": "RCR",
    "density": "Layer-1 (Density)",
    "joint_dr": "Joint DR",
    "coalition": "Coalition-V",
    "dpso": "DPSO",
    "lyapunov": "Lyapunov",
    "edge_adapter": "E2E",
    "e2e_repack": "E2E-RP",
    "vehicle_repack_edf": "EDF-RP",
    "no_search": "No search",
    "tuple": "Tuple no-good",
    "plain": "Plain floor",
    "alns_100ms": "ALNS 0.1 s",
    "alns_2s": "ALNS 2.0 s",
}


def paired_entry(r):
    return f"${r['value_pp']:+.2f}$ [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"


def pvalue(p):
    if p >= 0.001:
        return f"${p:.3f}$"
    m, exp = f"{p:.2e}".split("e")
    return rf"${m}\times10^{{{int(exp)}}}$"


def load_base(network):
    rep = json.loads((RUN_BASE / network / "results.json").read_text(encoding="utf-8"))
    arms = {(a["profile"], a["method"]): a for a in rep["arms"]}
    paired = {(r["profile"], r["control"]): r for fam in rep["paired"].values() for r in fam}
    return arms, paired, rep["paired"]


def load_cut_obs_100ms():
    """Sum feasibility cuts and compute overrun% from 100ms grid observations.csv."""
    rows = list(csv.DictReader((RUN_BASE / "grid" / "observations.csv").open(encoding="utf-8")))
    out = {}
    for p in CORE:
        for m in ("rcr", "plain", "tuple"):
            sub = [r for r in rows if r["profile"] == p and r["method"] == m]
            cuts = sum(int(r["conflict_rows"]) for r in sub)
            dec = sum(int(r["decisions"]) for r in sub)
            exc = sum(int(r["exceed_budget"]) for r in sub)
            out[p, m] = dict(cuts=cuts, exceed_pct=100.0 * exc / max(1, dec))
    return out


def main():
    grid, g_paired, g_fam = load_base("grid")
    road, r_paired, r_fam = load_base("hefei")
    ub = json.loads((RUN_ADD / "ub_summary.json").read_text(encoding="utf-8"))
    tdma = json.loads((RUN_ADD / "tdma_results.json").read_text(encoding="utf-8"))
    tsens = json.loads((RUN_ADD / "tdma_wireless_sens_results.json").read_text(encoding="utf-8"))
    tight = json.loads((RUN_ADD / "tight_cuts_results.json").read_text(encoding="utf-8"))
    mono_path = RUN_ADD / "monolithic_unified_summary.json"
    mono = json.loads(mono_path.read_text(encoding="utf-8")) if mono_path.exists() else None
    cuts100 = load_cut_obs_100ms()

    t_arms = {(a["group"], a["method"]): a for a in (*tdma["arms"], *tsens["arms"])}
    t_paired = {(r["group"], r["control"]): r for r in (*tdma["paired"], *tsens["paired"])}
    t_ubs = {**ub["tdma"], **tsens["ubs"]}
    tc_arms = {(a["group"], a["method"]): a for a in tight["arms"]}
    tc_paired = {(r["group"], r["control"]): r for r in tight["paired"]}

    def val(arms, p, m):
        return f"{arms[p, m]['value_percent']:.2f}"

    def sec(arms, p, m):
        return f"{arms[p, m]['episode_seconds']:.2f}"

    # 1. Table V: External Baselines on Reference Workloads (Density moved to Ablation!)
    ref_rows = []
    for p, lbl in REFERENCE.items():
        cols = [
            lbl,
            f"\\textbf{{{val(grid, p, 'rcr')}}}",
            val(grid, p, "joint_dr"),
            val(grid, p, "coalition"),
            val(grid, p, "dpso"),
            val(grid, p, "lyapunov"),
            val(grid, p, "edge_adapter"),
            val(grid, p, "e2e_repack"),
            val(grid, p, "vehicle_repack_edf"),
            f"{ub['grid'][p]['mean']:.2f}",
        ]
        ref_rows.append(" & ".join(cols) + r" \\")
    tab_ref = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{On-Time Completed Value (\%) Against External Baselines Across Reference Workloads (Fixed Delay)}" "\n"
        r"\label{tab:reference}" "\n"
        r"\setlength{\tabcolsep}{5pt}" "\n"
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule" "\n"
        r"Workload & \textbf{RCR} & Joint DR & Coal.-V & DPSO & Lyap. & E2E & E2E-RP & EDF-RP & Clair. UB \\ \midrule" "\n"
        + "\n".join(ref_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Mean value over 30 paired streams (0.1\,s soft budget). Clair.\ UB is the offline clairvoyant energetic LP bound; Layer-1 and \textit{No search} appear in Table~\ref{tab:m_transition}.}" "\n"
        r"\end{table*}"
    )

    # 2. Table VI: Unified Reserved TDMA Uplink Performance + Wireless Rate & Payload Sensitivity
    tdma_rows = []
    for block_idx, mapping in enumerate((TDMA_LABELS, TDMA_SENS_LABELS)):
        if block_idx == 1:
            tdma_rows.append(r"\midrule")
        for w, lbl in mapping.items():
            rcr_s = sec(t_arms, w, "rcr")
            jdr_s = sec(t_arms, w, "joint_dr")
            cols = [
                lbl,
                f"\\textbf{{{val(t_arms, w, 'rcr')}}} ({rcr_s}\\,s)",
                val(t_arms, w, "density"),
                val(t_arms, w, "no_search"),
                f"{val(t_arms, w, 'joint_dr')} ({jdr_s}\\,s)",
                val(t_arms, w, "dpso"),
                val(t_arms, w, "lyapunov"),
                f"{t_ubs[w]['mean']:.2f}",
                paired_entry(t_paired[w, "dpso"]),
            ]
            tdma_rows.append(" & ".join(cols) + r" \\")
    tab_tdma = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{On-Time Completed Value (\%) and Planning Time Under Reserved TDMA Uplink ($N=8$, $h=0.025$\,min, $T=0.2$\,min)}" "\n"
        r"\label{tab:tdma}" "\n"
        r"\setlength{\tabcolsep}{3.8pt}" "\n"
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule" "\n"
        r"TDMA Regime & \textbf{RCR} (Plan) & Layer-1 & No search & Joint DR (Plan) & DPSO & Lyap. & Clair. UB & RCR $-$ DPSO (pp) \\ \midrule" "\n"
        + "\n".join(tdma_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} 30 paired streams (0.1\,s budget, audited TDMA FIFO). Lower block varies uplink rate $B$ and payloads ($\delta_j\in\{0.1,0.2,0.4\}$\,min). Joint DR breaches 0.1\,s on up to 43.1\% of events vs.\ 0.0--5.3\% for RCR. All RCR vs.\ DPSO/Lyapunov contrasts satisfy $p_{\rm Holm}\le 5.73\times 10^{-4}$; all lower-block contrasts satisfy $p_{\rm Holm}\le 0.0048$.}" "\n"
        r"\end{table*}"
    )

    # 3. Table VII: Internal Ablation (Layer-1 Density, No search, Layer-2 RCR, Joint DR across edge load m)
    sweep_rows = []
    for p, mlbl in SWEEP.items():
        ns_str = val(grid, p, "no_search") if (p, "no_search") in grid else "--"
        ub_val = ub["grid"][p]["mean"] if p in ub["grid"] else ub["sweep"][p]["mean"]
        cols = [
            mlbl,
            f"\\textbf{{{val(grid, p, 'rcr')}}}",
            val(grid, p, "density"),
            ns_str,
            val(grid, p, "joint_dr"),
            sec(grid, p, "rcr"),
            paired_entry(g_paired[p, "density"]),
            paired_entry(g_paired[p, "joint_dr"]),
            f"{ub_val:.2f}",
        ]
        sweep_rows.append(" & ".join(cols) + r" \\")
    tab_sweep = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{Internal Ablation Across Edge Processing Multiplier $m$: Full RCR vs.\ Standalone Layer-1 (\textit{Density}), \textit{No Search}, and Joint DR}" "\n"
        r"\label{tab:m_transition}" "\n"
        r"\setlength{\tabcolsep}{4.5pt}" "\n"
        r"\begin{tabular}{@{}crrrrrrrr@{}}\toprule" "\n"
        r"$m$ & \textbf{RCR} & Layer-1 & No search & Joint DR & RCR (s) & $\Delta$ Layer-1 (pp) & $\Delta$ Joint DR (pp) & Clair. UB \\ \midrule" "\n"
        + "\n".join(sweep_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Mean completed value (\%) over 30 paired streams; brackets give 95\% CIs. \textit{No search} adds incumbent continuation to Layer-1 without Layer-2 packing.}" "\n"
        r"\end{table*}"
    )

    # 4. Table VIII: Cut-Family Ablation (compact: all 3 variants on Edge ltd. 0.1s & 0.05s; RCR vs Tuple on Primary/Tight/0.03s)
    cut_rows = []
    for p, lbl in CORE.items():
        variants = ("rcr", "plain", "tuple") if p == "edge_dominant" else ("rcr", "tuple")
        for c in variants:
            ci = cuts100[p, c]
            cols = [
                f"{lbl} (0.1\\,s)" if c == "rcr" else "",
                "RCR (Str. floor)" if c == "rcr" else METHOD_LABEL[c],
                f"\\textbf{{{val(grid, p, c)}}}" if c == "rcr" else val(grid, p, c),
                sec(grid, p, c),
                f"{ci['cuts']}",
                f"{ci['exceed_pct']:.2f}\\%",
                "--" if c == "rcr" else paired_entry(g_paired[p, c]),
            ]
            cut_rows.append(" & ".join(cols) + r" \\")
    cut_rows.append(r"\midrule")
    for b in ("50ms", "30ms"):
        blbl = "0.05\\,s" if b == "50ms" else "0.03\\,s"
        variants = ("rcr", "plain", "tuple") if b == "50ms" else ("rcr", "tuple")
        for c in variants:
            a = tc_arms[b, c]
            cols = [
                f"Edge ltd. ({blbl})" if c == "rcr" else "",
                "RCR (Str. floor)" if c == "rcr" else METHOD_LABEL[c],
                f"\\textbf{{{a['value_percent']:.2f}}}" if c == "rcr" else f"{a['value_percent']:.2f}",
                f"{a['episode_seconds']:.2f}",
                f"{a['total_conflict_rows']}",
                f"{a['exceed_percent']:.2f}\\%",
                "--" if c == "rcr" else paired_entry(tc_paired[b, c]),
            ]
            cut_rows.append(" & ".join(cols) + r" \\")
    tab_cuts = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{Cut-Family Ablation Under Standard (0.1\,s) and Tightened (0.05\,s, 0.03\,s) Real-Time Event Budgets}" "\n"
        r"\label{tab:cut_ablation}" "\n"
        r"\setlength{\tabcolsep}{5pt}" "\n"
        r"\begin{tabular}{@{}llrrrrr@{}}\toprule" "\n"
        r"Workload (Budget) & Cut Variant & Value (\%) & Plan (s) & Feas.\ Cuts & $>$Budget & $\Delta$ RCR vs.\ Var.\ (pp) \\ \midrule" "\n"
        + "\n".join(cut_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} All variants share Eq.~\eqref{eq:capacity-row} rows over 30 paired streams. Feas.\ Cuts: total oracle cuts; $>$Budget: share of events over clock. Full Plain-floor rows appear in Table~S1.}" "\n"
        r"\end{table*}"
    )

    # 5. Table IX: Unified Matched-Snapshot Monolithic MILP Comparison
    if mono is not None:
        mono_rows = []
        for p, lbl in CORE.items():
            m = mono[p]
            cols = [
                lbl,
                f"{m['snapshots']:,}",
                f"{m['lbbd_mean_ms']:.1f} / {100*m['lbbd_timeout_rate']:.2f}\\%",
                f"{m['mono_eq6']['mean_total_ms']:.1f} / {100*m['mono_eq6']['timeout_rate']:.1f}\\%",
                f"{m['mono_prefix_only']['mean_total_ms']:.1f} / {100*m['mono_prefix_only']['timeout_rate']:.1f}\\%",
            ]
            mono_rows.append(" & ".join(cols) + r" \\")
        mono_body = "\n".join(mono_rows)
    else:
        mono_body = r"\multicolumn{5}{l}{Monolithic MILP benchmark running...} \\"
    tab_mono = (
        r"\begin{table}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{Matched-Snapshot Solver Comparison (0.1\,s Remaining Budget, Single-Thread HiGHS)}" "\n"
        r"\label{tab:mono}" "\n"
        r"\setlength{\tabcolsep}{3.5pt}" "\n"
        r"\begin{tabular}{@{}lrrrr@{}}\toprule" "\n"
        r"Workload & Snaps & RCR LBBD & Mono+Eq.\,(11) & Mono (Prefix) \\" "\n"
        r" & & (ms / TO\%) & (ms / TO\%) & (ms / TO\%) \\ \midrule" "\n"
        + mono_body + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{2pt}\par\noindent\parbox{\columnwidth}{\footnotesize \textit{Notes.} Evaluated on the exact search snapshots, curated path pools, incumbent cutoffs, and remaining budgets encountered by unified RCR across 30 streams (seeds 20463000--20463029). TO\% is the share of snapshots terminating without certified optimality.}" "\n"
        r"\end{table}"
    )

    # 6. Table X: Strengthened ALNS Comparison
    alns_rows = []
    for p, lbl in CORE.items():
        for c in ("rcr", "alns_100ms", "alns_2s"):
            cols = [
                lbl if c == "rcr" else "",
                METHOD_LABEL[c],
                f"\\textbf{{{val(grid, p, c)}}}" if c == "rcr" else val(grid, p, c),
                sec(grid, p, c),
                f"{grid[p, c]['event_p99_ms']:.1f}",
                "--" if c == "rcr" else paired_entry(g_paired[p, c]),
                "--" if c == "rcr" else pvalue(g_paired[p, c]["p_holm"]),
            ]
            alns_rows.append(" & ".join(cols) + r" \\")
    tab_alns = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{Comparison With Strengthened Adaptive Large Neighborhood Search (ALNS) Under Matched (0.1\,s) and Extended (2.0\,s) Budgets}" "\n"
        r"\label{tab:probes}" "\n"
        r"\setlength{\tabcolsep}{5pt}" "\n"
        r"\begin{tabular}{@{}llrrrrr@{}}\toprule" "\n"
        r"Workload & Method & Value (\%) & Plan (s) & P99 (ms) & $\Delta$ RCR vs.\ ALNS (pp) & $p_{\rm Holm}$ \\ \midrule" "\n"
        + "\n".join(alns_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{2pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} RCR and ALNS 0.1\,s share the same 0.1\,s soft event deadline; ALNS 2.0\,s receives 20$\times$ the per-event budget. Plan is mean cumulative planning time per episode; P99 is the 99th-percentile single-event latency.}" "\n"
        r"\end{table*}"
    )

    # 7. Table XI: Hefei 3,113-Node Directed Road Network Case Study
    osm_rows = []
    for p, lbl in CORE.items():
        cols = [
            lbl,
            f"\\textbf{{{val(road, p, 'rcr')}}}",
            val(road, p, "density"),
            val(road, p, "no_search"),
            val(road, p, "joint_dr"),
            val(road, p, "coalition"),
            val(road, p, "dpso"),
            f"{ub['hefei'][p]['mean']:.2f}",
            paired_entry(r_paired[p, "coalition"]),
            paired_entry(r_paired[p, "density"]),
        ]
        osm_rows.append(" & ".join(cols) + r" \\")
    tab_osm = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{On-Time Completed Value (\%) on the 3,113-Node Directed Hefei Urban Road Network (30 Paired Streams per Workload)}" "\n"
        r"\label{tab:osm}" "\n"
        r"\setlength{\tabcolsep}{3.5pt}" "\n"
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule" "\n"
        r"Workload & \textbf{RCR} & Layer-1 & No search & Joint DR & Coal.-V & DPSO & Clair. UB & RCR $-$ Coal.-V (pp) & RCR $-$ Layer-1 (pp) \\ \midrule" "\n"
        + "\n".join(osm_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Hefei OSM graph (3,113 nodes, 4,710 directed edges; seeds 20464000--20464029). Against Coalition-V, $p_{\rm Holm}=1.46\times 10^{-4}$ (Primary) and $8.61\times 10^{-7}$ (Edge ltd.); against Layer-1, $p_{\rm Holm}=0.012$ and $0.002$.}" "\n"
        r"\end{table*}"
    )

    macros = (
        "% Auto-generated by code/analysis/render_iotj_tables.py -- do not hand-edit.\n"
        "\\newcommand{\\IOTJReferenceTable}{%\n" + tab_ref + "\n}\n"
        "\\newcommand{\\IOTJTdmaTable}{%\n" + tab_tdma + "\n}\n"
        "\\newcommand{\\IOTJSweepTable}{%\n" + tab_sweep + "\n}\n"
        "\\newcommand{\\IOTJCutTable}{%\n" + tab_cuts + "\n}\n"
        "\\newcommand{\\IOTJMonoTable}{%\n" + tab_mono + "\n}\n"
        "\\newcommand{\\IOTJAlnsTable}{%\n" + tab_alns + "\n}\n"
        "\\newcommand{\\IOTJOsmTable}{%\n" + tab_osm + "\n}\n"
    )
    (PAPER / "iotj_results.tex").write_text(macros, encoding="ascii")

    # Supplementary unified paired statistics table (ALL families: fixed-delay grid, ALNS, cuts, tight cuts, TDMA, Hefei)
    supp_lines = [
        r"\begin{longtable}{@{}llrrrr@{}}",
        r"\caption{Complete Paired Statistical Comparisons for the Unified IEEE IoTJ Benchmark (30 Paired Streams per Workload).}\label{tab:supp_paired}\\",
        r"\toprule Workload & Control & $\Delta$ (pp), 95\% CI & W/T/L & Raw $p$ & $p_{\rm Holm}$ \\ \midrule",
        r"\endfirsthead",
        r"\toprule Workload & Control & $\Delta$ (pp), 95\% CI & W/T/L & Raw $p$ & $p_{\rm Holm}$ \\ \midrule",
        r"\endhead",
    ]
    family_titles = {
        "reference_and_sweep": "Grid reference workloads and edge-load sweep (fixed delay, 0.1 s)",
        "alns": "Strengthened ALNS comparison (fixed delay)",
        "cuts": "Cut-family ablation (fixed delay, 0.1 s)",
        "roads": "Hefei 3,113-node directed road network (0.1 s)",
    }
    for fam, tests in {**g_fam, **r_fam}.items():
        supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{" + family_titles.get(fam, fam) + r"}} \\")
        for r in tests:
            name = REFERENCE.get(r["profile"], "$m=" + SWEEP.get(r["profile"], "") + "$")
            fields = [name, METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                      pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
            supp_lines.append(" & ".join(fields) + r" \\")
    # Append TDMA unified family
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{Reserved TDMA uplink workloads (nominal $B=1.0$, 0.1 s soft budget)}} \\")
    for r in tdma["paired"]:
        fields = [TDMA_LABELS[r["group"]], METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    # Append TDMA wireless bandwidth & heterogeneous payload stress family
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{TDMA wireless rate degradation ($B\in\{0.75,0.50\}$) and heterogeneous payloads ($\delta_j\in\{0.1,0.2,0.4\}$)}} \\")
    for r in tsens["paired"]:
        fields = [TDMA_SENS_LABELS[r["group"]], METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    # Append tightened-budget cut-family ablation
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{Tightened-budget cut-family ablation (Edge limited, 0.05 s and 0.03 s)}} \\")
    for r in tight["paired"]:
        blbl = "Edge ltd. (0.05 s)" if r["group"] == "50ms" else "Edge ltd. (0.03 s)"
        fields = [blbl, METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    supp_lines += [r"\bottomrule", r"\end{longtable}"]
    (PAPER / "iotj_supp_stats.tex").write_text("\n".join(supp_lines) + "\n", encoding="ascii")
    print("Generated paper/iotj_results.tex and paper/iotj_supp_stats.tex")


if __name__ == "__main__":
    main()
