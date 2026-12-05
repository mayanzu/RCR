"""Render the Section 6 results figure from the recorded unified benchmark.

Panel (a) uses the edge-multiplier sweep of Table 6 (tab:m_transition); panel (b)
uses the value/time pairs of Tables 5 and 8 (tab:reference, tab:probes).  Both are
read from the run results so the figure cannot drift from the reported tables.

    python -B supplement/code/analysis/plot_benchmark_results.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

HERE = Path(__file__).resolve().parent
RUN = HERE / "benchmark_results"
OUT = HERE / "fig10_results.pdf"

# Sweep profiles in the order of increasing edge processing multiplier.
SWEEP = [("edge_m1.0", 1.0), ("coupled_primary", 1.5), ("edge_m2.0", 2.0),
         ("edge_dominant", 2.5), ("edge_m3.0", 3.0)]
PANELS = [("coupled_primary", "Primary"), ("edge_dominant", "Edge limited")]
METHODS = [("rcr", "RCR", "#176b78", "o"),
           ("density", "Density", "#a0552e", "s"),
           ("joint_dr", "Joint DR", "#3d5a80", "^"),
           ("alns_100ms", "ALNS 0.1 s", "#6ba3ad", "D"),
           ("alns_2s", "ALNS 2.0 s", "#8c6a5d", "v")]
TEXT = "#20262a"
GRID = "#e9ecee"
BAR = "#b7bec2"
EDGE = "#7a868c"

WIDTH_PT, HEIGHT_PT = 532.8, 214.0


def load():
    report = json.loads((RUN / "grid" / "results.json").read_text(encoding="utf-8"))
    if report["stage"] != "confirm":
        raise ValueError("The unified benchmark is incomplete.")
    arms = {(a["profile"], a["method"]): a for a in report["arms"]}
    paired = {(r["profile"], r["control"]): r
              for family in report["paired"].values() for r in family}
    return arms, paired


def frontier(points):
    """Non-dominated points, minimising time and maximising value."""
    keep = []
    for t, v, _ in points:
        dominated = any((t2 <= t and v2 >= v) and (t2 < t or v2 > v)
                        for t2, v2, _ in points)
        if not dominated:
            keep.append((t, v))
    return sorted(keep)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT, labelsize=6.2, length=2.5, width=0.6)


def panel_a(ax, arms, paired):
    m = [value for _, value in SWEEP]
    for key, label, color, marker in METHODS[:3]:
        ax.plot(m, [arms[p, key]["value_percent"] for p, _ in SWEEP], color=color,
                marker=marker, markersize=3.4, linewidth=1.3, label=label, zorder=3)
    ax.set_xlabel("Edge processing multiplier $m$", fontsize=7, color=TEXT)
    ax.set_ylabel("Completed value (%)", fontsize=7, color=TEXT)
    ax.set_xticks(m)
    ax.set_ylim(64, 101)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.55), fontsize=6.2,
              frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)

    twin = ax.twinx()
    gain = [paired[p, "density"]["value_pp"] for p, _ in SWEEP]
    low = [g - paired[p, "density"]["ci_lo"] for g, (p, _) in zip(gain, SWEEP)]
    high = [paired[p, "density"]["ci_hi"] - g for g, (p, _) in zip(gain, SWEEP)]
    twin.bar(m, gain, width=0.16, color=BAR, edgecolor=EDGE, linewidth=0.5,
             alpha=0.55, zorder=1)
    twin.errorbar(m, gain, yerr=[low, high], fmt="none", ecolor="#4d565b",
                  elinewidth=0.7, capsize=2.2, capthick=0.7, zorder=2)
    twin.set_ylabel("RCR $-$ Density (pp)", fontsize=7, color=TEXT)
    twin.set_ylim(0, 2.6)
    twin.tick_params(colors=TEXT, labelsize=6.2, length=2.5, width=0.6)
    for side in ("top", "left"):
        twin.spines[side].set_visible(False)
    for side in ("right", "bottom"):
        twin.spines[side].set_color(EDGE)
        twin.spines[side].set_linewidth(0.6)

    peak = max(range(len(m)), key=lambda i: gain[i])
    # U+2013 en dash in plain text (outside the math spans) instead of a literal "--".
    twin.annotate("peak gain at $m=2.0$–$2.5$", xy=(m[peak] + 0.25, gain[peak] + 0.62),
                  fontsize=6.0, color=TEXT, ha="center")
    style(ax)


def panel_b(axes, arms):
    offsets = [
        {"RCR": (-3, 7), "Density": (2, -10), "Joint DR": (-4, 7),
         "ALNS 0.1 s": (3, -10), "ALNS 2.0 s": (-6, -11)},
        {"RCR": (-3, 7), "Density": (2, -10), "Joint DR": (-4, 7),
         "ALNS 0.1 s": (3, -10), "ALNS 2.0 s": (-4, 7)},
    ]
    for ax, (profile, title), offset in zip(axes, PANELS, offsets):
        points = [(arms[profile, key]["episode_seconds"],
                   arms[profile, key]["value_percent"], label)
                  for key, label, _, _ in METHODS]
        for (time, value, label), (_, _, color, marker) in zip(points, METHODS):
            ax.plot([time], [value], marker=marker, markersize=4.2, color=color,
                    linestyle="none", zorder=3)
        line = frontier(points)
        ax.plot([t for t, _ in line], [v for _, v in line], color="#4d565b",
                linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(0.28, 110)
        values = [v for _, v, _ in points]
        span = max(values) - min(values)
        ax.set_ylim(min(values) - 0.55 * span, max(values) + 0.55 * span)
        ax.set_ylabel("Completed value (%)", fontsize=6.8, color=TEXT)
        ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=6.8, color=TEXT,
                ha="left", va="bottom")
        ax.xaxis.set_minor_formatter(NullFormatter())
        style(ax)

        for time, value, label in points:
            dx, dy = offset[label]
            ax.annotate(label, (time, value), textcoords="offset points",
                        xytext=(dx, dy), fontsize=5.8, color=TEXT,
                        ha="right" if dx < 0 else "left")

    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("Episode planning time (s, log scale)", fontsize=7, color=TEXT)


def make_figure(run=RUN, out=OUT):
    global RUN
    RUN = Path(run)
    arms, paired = load()

    plt.rcParams.update({
        "font.family": "Cambria",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Cambria",
        "mathtext.it": "Cambria:italic",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(WIDTH_PT / 72, HEIGHT_PT / 72))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.0], hspace=0.42, wspace=0.30,
                            left=0.075, right=0.945, top=0.845, bottom=0.135)
    left = fig.add_subplot(grid[:, 0])
    upper = fig.add_subplot(grid[0, 1])
    lower = fig.add_subplot(grid[1, 1], sharex=upper)
    panel_a(left, arms, paired)
    panel_b([upper, lower], arms)

    for ax, text in ((left, "a  Completed value and search gain across edge load"),
                     (upper, "b  Value against planning time")):
        fig.text(ax.get_position().x0, 0.945, text, fontsize=7.6, color=TEXT,
                 ha="left", va="bottom", fontweight="bold")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A fixed creation date keeps the file hash reproducible for the checksum list.
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN, help="Directory with recorded or rerun results")
    parser.add_argument("--output", type=Path, default=OUT, help="Destination PDF")
    args = parser.parse_args()
    print(make_figure(args.run, args.output))
