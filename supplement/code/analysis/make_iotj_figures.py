"""Generate publication-grade IEEE IoTJ two-column figures (7.16 in, Times New Roman, >=7.5 pt).

Produces:
  1. paper/fig10_results_iotj.pdf  - Edge-load sweep + Pareto value-time frontier
  2. paper/fig_tdma_iotj.pdf       - Unified reserved TDMA uplink performance & gains
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[3]
RUN_GRID = Path(__file__).resolve().parent / "benchmark_results"
RUN_IOTJ = Path(__file__).resolve().parent / "extended_results"
PAPER = ROOT.parent / (ROOT.name + "_runs") / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

# Exact IEEEtran two-column text width = 7.16 in (515.5 pt)
WIDTH_IN = 7.16

TEXT = "#1a1f24"
GRID = "#e6eaed"
EDGE = "#6c767d"
BAR = "#b7bec2"

SWEEP = [
    ("edge_m1.0", 1.0),
    ("coupled_primary", 1.5),
    ("edge_m2.0", 2.0),
    ("edge_dominant", 2.5),
    ("edge_m3.0", 3.0),
]
PANELS = [("coupled_primary", "Primary ($m=1.5$)"), ("edge_dominant", "Edge limited ($m=2.5$)")]
METHODS = [
    ("rcr", "RCR (Full)", "#176b78", "o"),
    ("density", "Density", "#a0552e", "s"),
    ("joint_dr", "Joint DR", "#3d5a80", "^"),
    ("alns_100ms", "ALNS 0.1 s", "#6ba3ad", "D"),
    ("alns_2s", "ALNS 2.0 s", "#8c6a5d", "v"),
]


def setup_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": EDGE,
        "axes.linewidth": 0.7,
    })


def style_ax(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=7.8, length=3.0, width=0.7)


def frontier(points):
    keep = []
    for t, v, _ in points:
        dominated = any((t2 <= t and v2 >= v) and (t2 < t or v2 > v) for t2, v2, _ in points)
        if not dominated:
            keep.append((t, v))
    return sorted(keep)


def make_results_fig():
    report = json.loads((RUN_GRID / "grid" / "results.json").read_text(encoding="utf-8"))
    arms = {(a["profile"], a["method"]): a for a in report["arms"]}
    paired = {(r["profile"], r["control"]): r for fam in report["paired"].values() for r in fam}

    setup_rc()
    fig = plt.figure(figsize=(WIDTH_IN, 2.52))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], hspace=0.42, wspace=0.34,
                            left=0.075, right=0.975, top=0.86, bottom=0.16)
    left = fig.add_subplot(grid[:, 0])
    upper = fig.add_subplot(grid[0, 1])
    lower = fig.add_subplot(grid[1, 1], sharex=upper)

    # Panel (a)
    m = [val for _, val in SWEEP]
    for key, label, color, marker in METHODS[:3]:
        left.plot(m, [arms[p, key]["value_percent"] for p, _ in SWEEP],
                  color=color, marker=marker, markersize=4.2, linewidth=1.5, label=label, zorder=3)
    left.set_xlabel("Edge processing multiplier $m$", fontsize=8.5, color=TEXT)
    left.set_ylabel("Completed value (%)", fontsize=8.5, color=TEXT)
    left.set_xticks(m)
    left.set_ylim(64, 102)
    left.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=7.6,
                frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)

    twin = left.twinx()
    gain = [paired[p, "density"]["value_pp"] for p, _ in SWEEP]
    low = [g - paired[p, "density"]["ci_lo"] for g, (p, _) in zip(gain, SWEEP)]
    high = [paired[p, "density"]["ci_hi"] - g for g, (p, _) in zip(gain, SWEEP)]
    twin.bar(m, gain, width=0.16, color=BAR, edgecolor=EDGE, linewidth=0.6, alpha=0.55, zorder=1)
    twin.errorbar(m, gain, yerr=[low, high], fmt="none", ecolor="#4d565b",
                  elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=2)
    twin.set_ylabel("RCR $-$ Density (pp)", fontsize=8.5, color=TEXT)
    twin.set_ylim(0, 2.65)
    twin.tick_params(colors=TEXT, labelsize=7.8, length=3.0, width=0.7)
    twin.spines["top"].set_visible(False)
    twin.spines["left"].set_visible(False)
    twin.spines["right"].set_color(EDGE)
    twin.spines["bottom"].set_color(EDGE)
    style_ax(left)

    # Panel (b)
    offsets = [
        {"RCR (Full)": (0, 6, "center"), "Density": (5, -2, "left"),
         "Joint DR": (0, -11, "center"), "ALNS 0.1 s": (0, -11, "center"),
         "ALNS 2.0 s": (-2, 6, "right")},
        {"RCR (Full)": (0, 6, "center"), "Density": (5, -3, "left"),
         "Joint DR": (-5, -3, "right"), "ALNS 0.1 s": (4, -10, "left"),
         "ALNS 2.0 s": (0, 6, "center")},
    ]
    for ax, (profile, title), offset in zip([upper, lower], PANELS, offsets):
        pts = [(arms[profile, k]["episode_seconds"], arms[profile, k]["value_percent"], lbl)
               for k, lbl, _, _ in METHODS]
        for (t, v, lbl), (_, _, col, mk) in zip(pts, METHODS):
            ax.plot([t], [v], marker=mk, markersize=4.8, color=col, linestyle="none", zorder=3)
        line = frontier(pts)
        ax.plot([t for t, _ in line], [v for _, v in line], color="#4d565b",
                linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(0.25, 130)
        vals = [v for _, v, _ in pts]
        span = max(vals) - min(vals)
        ax.set_ylim(min(vals) - 0.72 * span, max(vals) + 0.78 * span)
        ax.set_ylabel("Value (%)", fontsize=8.2, color=TEXT)
        ax.text(0.0, 1.03, title, transform=ax.transAxes, fontsize=8.0, color=TEXT, ha="left", va="bottom")
        ax.xaxis.set_minor_formatter(NullFormatter())
        style_ax(ax)
        for t, v, lbl in pts:
            dx, dy, ha = offset[lbl]
            ax.annotate(lbl, (t, v), textcoords="offset points", xytext=(dx, dy),
                        fontsize=7.2, color=TEXT, ha=ha)

    upper.tick_params(labelbottom=False)
    lower.set_xlabel("Episode planning time (s, log scale)", fontsize=8.5, color=TEXT)

    fig.text(left.get_position().x0, 0.945, "(a) Completed value and gain over Density",
             fontsize=8.8, color=TEXT, ha="left", va="bottom", fontweight="bold")
    fig.text(upper.get_position().x0, 0.945, "(b) Value against episode planning time",
             fontsize=8.8, color=TEXT, ha="left", va="bottom", fontweight="bold")

    out = PAPER / "fig10_results_iotj.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out}")


def make_tdma_fig():
    tdma = json.loads((RUN_IOTJ / "tdma_results.json").read_text(encoding="utf-8"))
    tsens = json.loads((RUN_IOTJ / "tdma_wireless_sens_results.json").read_text(encoding="utf-8"))
    ub = json.loads((RUN_IOTJ / "ub_summary.json").read_text(encoding="utf-8"))["tdma"]
    t_ubs = {**ub, **tsens["ubs"]}
    arms = {(a["group"], a["method"]): a for a in (*tdma["arms"], *tsens["arms"])}

    workloads = [
        ("primary_tdma", "Primary\n($\\beta{=}1$)"),
        ("edge_limited_tdma", "Edge ltd.\n($\\beta{=}1$)"),
        ("tight_deadlines_tdma", "Tight dl.\n($\\beta{=}1$)"),
        ("burst_corr_tdma", "Burst+C.\n($\\beta{=}1$)"),
        ("tdma_rate_075", "Degrad.\n($\\beta{=}0.75$)"),
        ("tdma_rate_050", "Severe\n($\\beta{=}0.5$)"),
        ("tdma_hetero", "Hetero.\n($\\delta_j$)"),
    ]
    bar_methods = [
        ("rcr", "RCR", "#176b78"),
        ("density", "Density", "#6ba3ad"),
        ("joint_dr", "Joint DR", "#3d5a80"),
        ("dpso", "DPSO", "#a0552e"),
        ("lyapunov", "Lyapunov", "#8c6a5d"),
    ]

    setup_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.32),
                                   gridspec_kw={"width_ratios": [1.14, 1.12], "wspace": 0.21,
                                                "left": 0.066, "right": 0.990, "top": 0.78, "bottom": 0.23})

    # Panel (a): Grouped bars + UB diamond markers
    x = np.arange(len(workloads))
    w = 0.152
    for idx, (mkey, mlbl, col) in enumerate(bar_methods):
        vals = [arms[wk, mkey]["value_percent"] for wk, _ in workloads]
        ax1.bar(x + (idx - 2) * w, vals, width=w * 0.90, color=col, label=mlbl, zorder=3)

    ub_vals = [t_ubs[wk]["mean"] for wk, _ in workloads]
    ax1.scatter(x, ub_vals, marker="D", s=20, color="#111111", zorder=5, label="Clair. UB")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in workloads], fontsize=6.0)
    ax1.set_ylabel("On-time completed value (%)", fontsize=8.3, color=TEXT)
    ax1.set_ylim(48, 100)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=6, fontsize=6.6,
               frameon=False, handlelength=0.95, columnspacing=0.55, handletextpad=0.25)
    style_ax(ax1)
    ax1.set_title("(a) Completed value across all seven TDMA regimes", fontsize=8.3,
                  fontweight="bold", color=TEXT, pad=22, loc="left")

    # Panel (b): Episode planning time & >0.1 s overrun rate (RCR vs Joint DR vs DPSO)
    x2 = np.arange(len(workloads))
    w2 = 0.26
    t_rcr = [arms[wk, "rcr"]["episode_seconds"] for wk, _ in workloads]
    t_jdr = [arms[wk, "joint_dr"]["episode_seconds"] for wk, _ in workloads]
    t_dpso = [arms[wk, "dpso"]["episode_seconds"] for wk, _ in workloads]
    ov_rcr = [arms[wk, "rcr"]["exceed_percent"] for wk, _ in workloads]
    ov_jdr = [arms[wk, "joint_dr"]["exceed_percent"] for wk, _ in workloads]

    ax2.bar(x2 - w2, t_rcr, width=w2 * 0.86, color="#176b78", label="RCR", zorder=3)
    ax2.bar(x2, t_jdr, width=w2 * 0.86, color="#3d5a80", label="Joint DR", zorder=3)
    ax2.bar(x2 + w2, t_dpso, width=w2 * 0.86, color="#a0552e", label="DPSO", zorder=3)
    for i in range(len(workloads)):
        lbl_r = f"{ov_rcr[i]:.1f}%"
        lbl_j = f"{ov_jdr[i]:.1f}%"
        ax2.text(x2[i] - w2, t_rcr[i] + 0.18, lbl_r, ha="center", va="bottom",
                 rotation=90, fontsize=6.1, color="#176b78", fontweight="bold")
        ax2.text(x2[i], t_jdr[i] + 0.18, lbl_j, ha="center", va="bottom",
                 rotation=90, fontsize=6.1, color="#3d5a80", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in workloads], fontsize=6.0)
    ax2.set_ylabel("Episode planning time (s)", fontsize=8.3, color=TEXT)
    ax2.set_ylim(0, 12.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, fontsize=7.0,
               frameon=False, handlelength=1.1, columnspacing=0.9)
    style_ax(ax2)
    ax2.set_title("(b) Planning time (bar labels: >0.1 s overrun)", fontsize=8.3,
                  fontweight="bold", color=TEXT, pad=22, loc="left")

    out = PAPER / "fig_tdma_iotj.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_results_fig()
    make_tdma_fig()
