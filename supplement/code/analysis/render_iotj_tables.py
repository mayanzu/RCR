"""Render upgraded IEEE IoTJ LaTeX tables and supplementary paired statistics from audited JSON/CSV runs.

Sources:
  - opt/runs/eswa_e2e_corrected_20261204/{grid,hefei}/{results.json,observations.csv}
  - opt/runs/iotj_unified_additions_20261215/{ub_summary.json,tdma_results.json,tdma_wireless_sens_results.json,tight_cuts_results.json,monolithic_unified_summary.json}
  - opt/runs/iotj_upgrade_20261216/{cut_ortho_results.json,closures_results.json,hefei_v2i_results.json}

Outputs:
  - paper/iotj_results.tex
  - paper/iotj_supp_stats.tex
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_BASE = Path(__file__).resolve().parent / "benchmark_results"
RUN_ADD = Path(__file__).resolve().parent / "extended_results"
RUN_UP = Path(__file__).resolve().parent / "upgrade_results"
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
    "primary_tdma": "Primary ($\\beta{=}1.0$)",
    "edge_limited_tdma": "Edge limited ($\\beta{=}1.0$)",
    "tight_deadlines_tdma": "Tight dl. ($\\beta{=}1.0$)",
    "burst_corr_tdma": "Burst+Corr. ($\\beta{=}1.0$)",
}
TDMA_SENS_LABELS = {
    "tdma_rate_075": "Primary ($\\beta{=}0.75$)",
    "tdma_rate_050": "Primary ($\\beta{=}0.50$)",
    "tdma_hetero": "Primary (Hetero.\\ $\\delta_j$)",
}
METHOD_LABEL = {
    "rcr": "RCR",
    "rcr_fb_lazy": "RCR (FB-DP)",
    "density": "Density",
    "joint_dr": "Joint DR",
    "coalition": "Coalition-V",
    "dpso": "DPSO",
    "lyapunov": "Lyapunov",
    "edge_adapter": "E2E",
    "e2e_repack": "E2E-RP",
    "vehicle_repack_edf": "EDF-RP",
    "no_search": "No search",
    "tuple": "Tuple",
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


def main():
    grid, g_paired, g_fam = load_base("grid")
    road, r_paired, r_fam = load_base("hefei")
    ub = json.loads((RUN_ADD / "ub_summary.json").read_text(encoding="utf-8"))
    tdma = json.loads((RUN_ADD / "tdma_results.json").read_text(encoding="utf-8"))
    tsens = json.loads((RUN_ADD / "tdma_wireless_sens_results.json").read_text(encoding="utf-8"))
    tight = json.loads((RUN_ADD / "tight_cuts_results.json").read_text(encoding="utf-8"))
    mono = json.loads((RUN_ADD / "monolithic_unified_summary.json").read_text(encoding="utf-8"))

    cut_ortho = json.loads((RUN_UP / "cut_ortho_results.json").read_text(encoding="utf-8"))
    closures = json.loads((RUN_UP / "closures_results.json").read_text(encoding="utf-8"))
    hefei_v2i = json.loads((RUN_UP / "hefei_v2i_results.json").read_text(encoding="utf-8"))

    t_arms = {(a["group"], a["method"]): a for a in (*tdma["arms"], *tsens["arms"])}
    t_paired = {(r["group"], r["control"]): r for r in (*tdma["paired"], *tsens["paired"])}
    t_ubs = {**ub["tdma"], **tsens["ubs"]}
    tc_arms = {(a["group"], a["method"]): a for a in tight["arms"]}
    tc_paired = {(r["group"], r["control"]): r for r in tight["paired"]}

    co_arms = {(a["group"], a["method"]): a for a in cut_ortho["arms"]}
    fb_eager = {a["group"]: a for a in closures["rcr_fb_eager"]}
    v2i_arms = {(a["group"], a["method"]): a for a in hefei_v2i["arms"]}
    v2i_paired = {(r["group"], r["control"]): r for r in hefei_v2i["paired"]}

    def val(arms, p, m):
        return f"{arms[p, m]['value_percent']:.2f}"

    def sec(arms, p, m):
        return f"{arms[p, m]['episode_seconds']:.2f}"

    # 1. Table V: Reference Workloads (Fixed Delay) — now includes Density cleanly!
    ref_rows = []
    for p, lbl in REFERENCE.items():
        cols = [
            lbl,
            val(grid, p, "rcr"),
            val(grid, p, "density"),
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
        r"\caption{On-Time Completed Value (\%) Against External Baselines Across Reference Workloads (Fixed Delay, 0.1\,s Budget)}" "\n"
        r"\label{tab:reference}" "\n"
        r"\setlength{\tabcolsep}{4.2pt}" "\n"
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule" "\n"
        r"Workload & \textbf{RCR} & Density & Joint DR & Coal.-V & DPSO & Lyap. & E2E & E2E-RP & EDF-RP & Clair. UB \\ \midrule" "\n"
        + "\n".join(ref_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Means use 30 paired streams and a 100\,ms soft budget per decision. Clair.\ UB denotes the offline energetic LP upper bound. Table~\ref{tab:m_transition} reports \textit{No search} across the full edge-load sweep; Supplementary Table~S1 reports all paired Wilcoxon and Holm-adjusted $p$-values.}" "\n"
        r"\end{table*}"
    )

    # 2. Table VI: Unified Reserved TDMA Uplink Performance + Rate/Payload Sensitivity
    tdma_rows = []
    for block_idx, mapping in enumerate((TDMA_LABELS, TDMA_SENS_LABELS)):
        if block_idx == 1:
            tdma_rows.append(r"\midrule")
        for w, lbl in mapping.items():
            rcr_s = sec(t_arms, w, "rcr")
            jdr_s = sec(t_arms, w, "joint_dr")
            cols = [
                lbl,
                f"{val(t_arms, w, 'rcr')} ({rcr_s}\\,s)",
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
        r"TDMA Regime & \textbf{RCR} (Plan) & Density & No search & Joint DR (Plan) & DPSO & Lyap. & Clair. UB & RCR $-$ DPSO (pp) \\ \midrule" "\n"
        + "\n".join(tdma_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Means over 30 paired streams. Parentheses give mean planning time per episode; brackets give paired 95\% CIs. Under nominal $\beta=1.0$, RCR significantly beats DPSO/Lyapunov in all four regimes ($p_{\rm Holm}\le 5.7\times10^{-4}$), beats Density in Edge ltd.\ ($p_{\rm Holm}=0.019$) and No search in Burst+Corr.\ ($p_{\rm Holm}=0.023$), and is statistically indistinguishable from Joint DR ($p_{\rm Holm}\ge 0.249$). Under degraded/heterogeneous links (bottom three rows), RCR significantly beats every baseline including Density, No search, and Joint DR ($p_{\rm Holm}\le 0.005$; Supplementary Table~S1).}" "\n"
        r"\end{table*}"
    )

    # 3. Table VII: Complete Edge-Load Sweep (ALL 5 No search rows filled + OGR!)
    ns_new = closures["no_search_sweep"]
    sweep_rows = []
    for p, mlbl in SWEEP.items():
        rcr_v = grid[p, "rcr"]["value_percent"]
        den_v = grid[p, "density"]["value_percent"]
        ub_val = ub["grid"][p]["mean"] if p in ub["grid"] else ub["sweep"][p]["mean"]
        ogr = 100.0 * (rcr_v - den_v) / max(1e-9, ub_val - den_v)
        if (p, "no_search") in grid:
            ns_str = val(grid, p, "no_search")
            dns_str = paired_entry(g_paired[p, "no_search"])
        else:
            ns_info = ns_new[p]
            ns_str = f"{ns_info['no_search_mean']:.2f}"
            dns_str = f"${ns_info['delta_pp']:+.2f}$ [{ns_info['ci_lo']:+.2f}, {ns_info['ci_hi']:+.2f}]"
        cols = [
            mlbl,
            f"{rcr_v:.2f}",
            f"{den_v:.2f}",
            ns_str,
            val(grid, p, "joint_dr"),
            f"{ub_val:.2f}",
            f"{ogr:.1f}\\%",
            paired_entry(g_paired[p, "density"]),
            dns_str,
        ]
        sweep_rows.append(" & ".join(cols) + r" \\")
    tab_sweep = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{Completed Value, Optimality Gap Reduction (OGR), and Pure Layer-2 Search Gain Across Edge Load Multiplier $m$}" "\n"
        r"\label{tab:m_transition}" "\n"
        r"\setlength{\tabcolsep}{3.8pt}" "\n"
        r"\begin{tabular}{@{}crrrrrrrr@{}}\toprule" "\n"
        r"$m$ & \textbf{RCR} & Density & No search & Joint DR & Clair. UB & OGR & $\Delta$ Density (pp) & $\Delta$ No search (pp) \\ \midrule" "\n"
        + "\n".join(sweep_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Paired 95\% CIs over 30 streams. $\mathrm{OGR}=100\times(\mathrm{RCR}-\mathrm{Density})/(\mathrm{Clair.\,UB}-\mathrm{Density})$ measures the share of remaining optimality gap closed over \textit{Density}. \textit{No search} retains continuation without Layer-2 search; RCR beats \textit{No search} at every load ($p\le 0.008$, peaking at $+1.31$\,pp, $p=2.09\times10^{-6}$ at $m=2.0$).}" "\n"
        r"\end{table*}"
    )

    # 4. Table VIII: 2x2 Orthogonal Cut Synergy + Exact FB-DP + Tighter-Budget Cut Ablation
    e_fb = fb_eager["edge_dominant_100ms"]
    e_orig = co_arms["edge_dominant_100ms", "rcr_orig"]
    e_pl = co_arms["edge_dominant_100ms", "plain_lazy"]
    e_tup = co_arms["edge_dominant_100ms", "tuple_energy"]
    e_fb_ne = co_arms["edge_dominant_100ms", "rcr_fb_no_energy"]
    e_tup_ne = co_arms["edge_dominant_100ms", "tuple_no_energy"]
    cut_rows = [
        rf"Edge ltd.\ (0.1\,s) & \textbf{{RCR (FB-DP + \eqref{{eq:capacity-row}})}} & \textbf{{{e_fb['value_percent']:.2f}}} & \textbf{{{e_fb['episode_seconds']:.2f}}} & \textbf{{{e_fb['total_conflict_rows']:,}}} & {e_fb['total_interval_rows']:,} & {e_fb['exceed_percent']:.2f}\% \\",
        rf" & RCR (Midpoint + \eqref{{eq:capacity-row}}) & {e_orig['value_percent']:.2f} & {e_orig['episode_seconds']:.2f} & {e_orig['total_conflict_rows']:,} & {e_orig['total_interval_rows']:,} & \textbf{{{e_orig['exceed_percent']:.2f}\%}} \\",
        rf" & Tuple + \eqref{{eq:capacity-row}} & {e_tup['value_percent']:.2f} & {e_tup['episode_seconds']:.2f} & {e_tup['total_conflict_rows']:,} & {e_tup['total_interval_rows']:,} & {e_tup['exceed_percent']:.2f}\% \\",
        r"\midrule",
        rf"Edge ltd.\ (0.1\,s, no \eqref{{eq:capacity-row}}) & \textbf{{RCR (FB-DP, no \eqref{{eq:capacity-row}})}} & \textbf{{{e_fb_ne['value_percent']:.2f}}} & \textbf{{{e_fb_ne['episode_seconds']:.2f}}} & \textbf{{{e_fb_ne['total_conflict_rows']:,}}} & 0 & {e_fb_ne['exceed_percent']:.2f}\% \\",
        rf" & Tuple (no \eqref{{eq:capacity-row}}) & {e_tup_ne['value_percent']:.2f} & {e_tup_ne['episode_seconds']:.2f} & {e_tup_ne['total_conflict_rows']:,} & 0 & {e_tup_ne['exceed_percent']:.2f}\% \\",
        r"\midrule",
    ]
    for b in ("50ms", "30ms"):
        blbl = "0.05\\,s" if b == "50ms" else "0.03\\,s"
        for c in ("rcr", "plain", "tuple"):
            a = tc_arms[b, c]
            cols = [
                f"Edge ltd.\\ ({blbl})" if c == "rcr" else "",
                "RCR (Midpoint + \\eqref{eq:capacity-row})" if c == "rcr" else f"{METHOD_LABEL[c]} + \\eqref{{eq:capacity-row}}",
                f"{a['value_percent']:.2f}",
                f"{a['episode_seconds']:.2f}",
                f"{a['total_conflict_rows']:,}",
                "--",
                f"{a['exceed_percent']:.2f}\\%",
            ]
            cut_rows.append(" & ".join(cols) + r" \\")
    tab_cuts = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{Orthogonal Cut-Mechanism Synergy ($2\times 2$ Ablation), Exact FB-DP Floor Lifting, and Tighter-Budget Sensitivity}" "\n"
        r"\label{tab:cut_ablation}" "\n"
        r"\setlength{\tabcolsep}{4.5pt}" "\n"
        r"\begin{tabular}{@{}llrrrrr@{}}\toprule" "\n"
        r"Workload (Budget) & Cut Variant & Value (\%) & Plan (s) & Feas.\ Cuts & Eq.\,\eqref{eq:capacity-row} Rows & $>$Budget \\ \midrule" "\n"
        + "\n".join(cut_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} All rows use the unified 30 paired streams (seeds 20463000--20463029) under full-decision timing. Without \eqref{eq:capacity-row}, release-floor cuts reduce feasibility cuts by 71.1\% (6,431 vs.\ 22,236), cut planning time by $0.88$\,s/ep.\ ($p=0.0011$), and gain $+0.51$\,pp ($p=0.092$) over Tuple. Combined with \eqref{eq:capacity-row}, exact FB-DP lifting achieves the highest value (74.86\%), fastest planning (3.76\,s, lift overhead $0.007$\,s/ep.), and 79\% fewer feasibility cuts than Tuple (182 vs.\ 855). Supplementary Table~S2 reports full profiling across Primary, Edge limited, and Tight deadlines.}" "\n"
        r"\end{table*}"
    )

    # 5. Table IX: Matched-Snapshot AND End-to-End 30-Stream Monolithic MILP Comparison
    me2e = closures["monolithic_e2e"]
    mono_rows = []
    for p, lbl in CORE.items():
        m = mono[p]
        if p in me2e:
            e2e_rcr = f"{grid[p, 'rcr']['value_percent']:.2f}\\% ({grid[p, 'rcr']['episode_seconds']:.2f}\\,s)"
            e2e_m = f"{me2e[p]['mono_e2e_mean']:.2f}\\% ({me2e[p]['mono_plan_s']:.2f}\\,s, {me2e[p]['mono_exceed_pct']:.0f}\\%)"
        else:
            e2e_rcr = f"{grid[p, 'rcr']['value_percent']:.2f}\\% ({grid[p, 'rcr']['episode_seconds']:.2f}\\,s)"
            e2e_m = "--"
        cols = [
            lbl,
            f"{m['snapshots']:,}",
            f"{m['lbbd_mean_ms']:.1f} ({100*m['lbbd_timeout_rate']:.1f}\\%)",
            f"{m['mono_eq6']['mean_total_ms']:.1f} ({100*m['mono_eq6']['timeout_rate']:.1f}\\%)",
            f"{m['mono_prefix_only']['mean_total_ms']:.1f} ({100*m['mono_prefix_only']['timeout_rate']:.1f}\\%)",
            f"{m['lbbd_mean_vars']:.0f}/{m['lbbd_mean_rows']:.0f} vs.\\ {m['mono_eq6']['mean_vars']:.0f}/{m['mono_eq6']['mean_rows']:.0f}",
            e2e_m,
        ]
        mono_rows.append(" & ".join(cols) + r" \\")
    tab_mono = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{LBBD Versus Monolithic Disjunctive MILP: Matched-Snapshot Solver Speed/Timeouts and Full-Episode 30-Stream Execution}" "\n"
        r"\label{tab:mono}" "\n"
        r"\setlength{\tabcolsep}{2.6pt}" "\n"
        r"\begin{tabular}{@{}lrrrrrr@{}}\toprule" "\n"
        r"Workload & Calls & LBBD ms (TO\%) & MILP+\eqref{eq:capacity-row} ms (TO\%) & MILP (prefix) ms (TO\%) & Vars/Rows (LBBD / MILP) & Mono E2E Val (Plan, $>$0.1\,s) \\ \midrule" "\n"
        + "\n".join(mono_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{2pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Matched-snapshot columns give mean elapsed ms (including model build) and solver timeout rate (TO\%) across identical candidate pools and remaining 100\,ms budgets; \textit{MILP (prefix)} includes deadline-prefix rows \eqref{eq:prefix-filter} only, while \textit{MILP+\eqref{eq:capacity-row}} adds critical interval rows. In full-episode 30-stream execution (rightmost column), RCR beats Monolithic E2E by $+0.30$\,pp ($p=0.020$, 93.21\% vs.\ 92.91\%, 3.22 vs.\ 5.53\,s) in Primary and $+0.15$\,pp ($p=0.352$, 74.77\% vs.\ 74.62\%, 4.83 vs.\ 8.02\,s) in Edge limited, with 8--11$\times$ fewer budget overruns.}" "\n"
        r"\end{table*}"
    )

    # 6. Table X: Strengthened ALNS Comparison
    alns_rows = []
    for p, lbl in CORE.items():
        for c in ("rcr", "alns_100ms", "alns_2s"):
            cols = [
                lbl if c == "rcr" else "",
                METHOD_LABEL[c],
                val(grid, p, c),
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
        r"\vspace{2pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} RCR and ALNS 0.1\,s share a 100\,ms soft budget per decision; ALNS 2.0\,s receives 2\,s. $p_{\rm Holm}$ adjusts across the 6-test ALNS family (pooling into the 55-test fixed-delay grid family yields $p_{\rm Holm}\approx 0.063$ for Edge limited vs.\ ALNS 0.1\,s).}" "\n"
        r"\end{table*}"
    )

    # 7. Table XI: Hefei 3,113-Node Urban Road Network — Fixed Delay AND 3-RSU Spatially Heterogeneous V2I-TDMA
    hf_alns = hefei_v2i["hefei_fixed_alns"]
    osm_rows = []
    for p, lbl in CORE.items():
        alns_str = f"{hf_alns[p]['alns_mean']:.2f}" if p in hf_alns else "--"
        cols = [
            f"{lbl} (Fixed)",
            val(road, p, "rcr"),
            val(road, p, "density"),
            val(road, p, "no_search"),
            val(road, p, "joint_dr"),
            alns_str,
            val(road, p, "dpso"),
            f"{ub['hefei'][p]['mean']:.2f}",
            paired_entry(r_paired[p, "density"]),
        ]
        osm_rows.append(" & ".join(cols) + r" \\")
    osm_rows.append(r"\midrule")
    for wkey, wlbl in (("hefei_v2i_primary", "Primary (3-RSU V2I)"), ("hefei_v2i_edge", "Edge ltd.\\ (3-RSU V2I)")):
        r_a = v2i_arms[wkey, "rcr_fb_lazy"]
        j_a = v2i_arms[wkey, "joint_dr"]
        a_a = v2i_arms[wkey, "alns_100ms"]
        cols = [
            wlbl,
            f"{r_a['value_percent']:.2f} ({r_a['episode_seconds']:.2f}\\,s)",
            f"{v2i_arms[wkey, 'density']['value_percent']:.2f}",
            f"{v2i_arms[wkey, 'no_search']['value_percent']:.2f}",
            f"{j_a['value_percent']:.2f} ({j_a['episode_seconds']:.2f}\\,s)",
            f"{a_a['value_percent']:.2f} ({a_a['episode_seconds']:.2f}\\,s)",
            f"{v2i_arms[wkey, 'dpso']['value_percent']:.2f}",
            f"{hefei_v2i['ubs'][wkey]['mean']:.2f}",
            paired_entry(v2i_paired[wkey, "density"]),
        ]
        osm_rows.append(" & ".join(cols) + r" \\")
    tab_osm = (
        r"\begin{table*}[!t]" "\n"
        r"\centering\footnotesize" "\n"
        r"\caption{On-Time Completed Value (\%) on the 3,113-Node Directed Hefei Road Network Under Fixed Delays and 3-RSU Spatially Heterogeneous V2I-TDMA}" "\n"
        r"\label{tab:osm}" "\n"
        r"\setlength{\tabcolsep}{3.2pt}" "\n"
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule" "\n"
        r"Hefei Workload & \textbf{RCR} & Density & No search & Joint DR & ALNS 0.1\,s & DPSO & Clair. UB & RCR $-$ Density (pp) \\ \midrule" "\n"
        + "\n".join(osm_rows) + "\n"
        r"\bottomrule\end{tabular}" "\n"
        r"\vspace{1pt}\par\noindent\parbox{\textwidth}{\footnotesize \textit{Notes.} Hefei OSM graph (3,113 nodes, 4,710 directed links; 30 paired streams, seeds 20464000--20464029). Fixed-delay Coalition-V means are 86.32\% (Primary, $\Delta=+3.22$\,pp, $p_{\rm Holm}=1.46\times10^{-4}$), 66.36\% (Edge ltd., $+3.72$\,pp, $p_{\rm Holm}=8.61\times10^{-7}$), and 53.45\% (Tight dl., $+1.43$\,pp, $p_{\rm Holm}=0.102$); fixed-delay RCR vs.\ Density gives $p_{\rm Holm}=0.012$ (Primary), $0.002$ (Edge ltd.), and $0.122$ (Tight dl.). Under 3-RSU V2I-TDMA ($\beta(x_j)\in[0.35,1.00]$), Lyapunov scores 74.25\% (Primary) and 55.97\% (Edge ltd.); in Edge ltd.\ V2I-TDMA, RCR significantly beats Density ($p_{\rm Holm}=9.54\times10^{-5}$), No search ($p_{\rm Holm}=0.0012$), Joint DR ($+0.82$\,pp, $p_{\rm Holm}=0.0018$), DPSO ($+4.13$\,pp), and Lyapunov ($+9.25$\,pp), while matching ALNS 0.1\,s ($+0.11$\,pp) at half the runtime (3.86 vs.\ 7.59\,s) and $10\times$ fewer overruns (2.1\% vs.\ 20.2\%).}" "\n"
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

    # Supplementary Table S1 (append new Hefei 3-RSU V2I-TDMA & No-search m-sweep comparisons)
    supp_lines = [
        r"\begin{longtable}{@{}llrrrr@{}}",
        r"\caption{Paired Comparisons for the Main Experiments (30 Paired Streams per Workload).}\label{tab:supp_paired}\\",
        r"\toprule Workload & Control & $\Delta$ (pp), 95\% CI & W/T/L & Raw $p$ & $p_{\rm Holm}$ \\ \midrule",
        r"\endfirsthead",
        r"\multicolumn{6}{c}{\textit{Table~\thetable\ (continued)}}\\",
        r"\toprule Workload & Control & $\Delta$ (pp), 95\% CI & W/T/L & Raw $p$ & $p_{\rm Holm}$ \\ \midrule",
        r"\endhead",
    ]
    family_titles = {
        "reference_and_sweep": "Grid reference workloads and edge-load sweep (fixed delay, 0.1 s)",
        "alns": "Strengthened ALNS comparison (fixed delay)",
        "cuts": "Cut rules with fixed delays (100 ms)",
        "roads": "Hefei 3,113-node directed road network (fixed delay, 0.1 s)",
    }
    for fam, tests in {**g_fam, **r_fam}.items():
        supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{" + family_titles.get(fam, fam) + r"}} \\")
        for r in tests:
            name = REFERENCE.get(r["profile"], "$m=" + SWEEP.get(r["profile"], "") + "$")
            fields = [name, METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                      pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
            supp_lines.append(" & ".join(fields) + r" \\")
    # Append newly completed No-search sweep rows (m=1.0, 2.0, 3.0)
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{Completed No-search ablation across edge-load sweep ($m\in\{1.0,2.0,3.0\}$, 0.1 s)}} \\")
    ns_list = []
    for p, mlbl in (("edge_m1.0", "$m=1.0$"), ("edge_m2.0", "$m=2.0$"), ("edge_m3.0", "$m=3.0$")):
        info = ns_new[p]
        ns_list.append(dict(label=mlbl, value_pp=info["delta_pp"], ci_lo=info["ci_lo"], ci_hi=info["ci_hi"],
                            wtl=info["wtl"], p_unadjusted=info["p_raw"]))
    # Holm across 3 supplementary sweep rows
    ord_ns = sorted(range(len(ns_list)), key=lambda i: ns_list[i]["p_unadjusted"])
    rm = 0.0
    for rk, i in enumerate(ord_ns):
        rm = max(rm, min(1.0, ns_list[i]["p_unadjusted"] * (len(ns_list) - rk)))
        ns_list[i]["p_holm"] = rm
    for r in ns_list:
        fields = [r["label"], "No search", paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    # Append TDMA nominal family
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{Reserved TDMA uplink workloads (nominal $\beta=1.0$, 0.1 s soft budget)}} \\")
    for r in tdma["paired"]:
        fields = [TDMA_LABELS[r["group"]], METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    # Append TDMA wireless rate degradation & hetero family
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{TDMA wireless rate degradation ($\beta\in\{0.75,0.50\}$) and heterogeneous payloads ($\delta_j\in\{0.1,0.2,0.4\}$)}} \\")
    for r in tsens["paired"]:
        fields = [TDMA_SENS_LABELS[r["group"]], METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    # Append Hefei 3-RSU V2I-TDMA family
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{Hefei 3,113-node road network with 3-RSU spatially heterogeneous V2I-TDMA (0.1 s)}} \\")
    v2i_lbls = {"hefei_v2i_primary": "Primary (3-RSU V2I)", "hefei_v2i_edge": "Edge ltd.\\ (3-RSU V2I)"}
    for r in hefei_v2i["paired"]:
        fields = [v2i_lbls[r["group"]], METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    # Append tightened-budget cut-family ablation
    supp_lines.append(r"\midrule")
    supp_lines.append(r"\multicolumn{6}{@{}l}{\textit{Cut rules under edge congestion (50 ms and 30 ms)}} \\")
    for r in tight["paired"]:
        blbl = "Edge ltd. (0.05 s)" if r["group"] == "50ms" else "Edge ltd. (0.03 s)"
        fields = [blbl, METHOD_LABEL[r["control"]], paired_entry(r), r["wtl"],
                  pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
        supp_lines.append(" & ".join(fields) + r" \\")
    supp_lines += [r"\bottomrule", r"\end{longtable}"]
    (PAPER / "iotj_supp_stats.tex").write_text("\n".join(supp_lines) + "\n", encoding="ascii")
    print("Generated upgraded paper/iotj_results.tex and paper/iotj_supp_stats.tex")


if __name__ == "__main__":
    main()
