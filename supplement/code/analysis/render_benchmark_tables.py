"""Build LaTeX tables and claims from the recorded unified benchmark."""
import argparse
import csv
import json
from pathlib import Path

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
METHOD = {
    "rcr": "RCR", "density": "Density", "joint_dr": "Joint DR",
    "coalition": "Coalition-V", "dpso": "DPSO", "lyapunov": "Lyapunov",
    "edge_adapter": "E2E", "e2e_repack": "E2E-RP", "vehicle_repack_edf": "EDF-RP",
    "no_search": "No search", "tuple": "Tuple no-good", "plain": "Plain floor",
    "alns_100ms": "ALNS 0.1 s", "alns_2s": "ALNS 2.0 s",
}
DESIGN = {
    "reference": ("Reference completed value (\\%).",
                  "Workload;RCR;Density;Joint DR;Coal.-V;DPSO;Lyap.;E2E;E2E-RP;EDF-RP", ""),
    "m_transition": ("Effect of edge processing time.",
                     "$m$;RCR;Density;Joint DR;RCR (s);$\\Delta$ Density (pp);$\\Delta$ Joint DR (pp)",
                     "Completed value is in percent. Differences include paired 95\\% intervals."),
    "cut_ablation": ("Cut-family comparison.",
                     "Workload;Variant;Value (\\%);Plan (s);$\\Delta$ RCR vs. variant (pp)",
                     "Times are mean seconds per episode. Differences include paired 95\\% intervals."),
    "probes": ("Comparison with strengthened ALNS.",
               "Workload;Method;Value (\\%);Plan (s);P99 (ms);$\\Delta$ RCR vs. ALNS (pp);Holm $p$",
               "RCR and the matched ALNS arm use a 0.1 s soft deadline. Plan is mean total planning time per episode. P99 is measured across individual events."),
    "osm": ("Hefei completed value (\\%).",
            "Workload;RCR;Density;Joint DR;Coal.-V;DPSO;No search;RCR $-$ Density (pp)",
            "Differences include paired 95\\% intervals."),
}


def table(label, rows=None):
    title, header, note = DESIGN[label]
    cells = header.split(";")
    body = f"\\begin{{tabular}}{{@{{}}l{'r' * (len(cells) - 1)}@{{}}}}\\toprule\n"
    body += " & ".join(cells) + r" \\ \midrule" + "\n"
    if rows is None:
        body += r"\multicolumn{" + str(len(cells)) + r"}{l}{Unified benchmark in progress.}" + r" \\" + "\n"
    else:
        for row in rows:
            if len(row) != len(cells):
                raise ValueError(f"Bad row in {label}: {row}")
            body += " & ".join(row) + r" \\" + "\n"
    body += r"\bottomrule\end{tabular}" + "\n"
    if note:
        body += f"\\tablenote{{{note}}}\n"
    return (r"\begin{table}[pos=!htbp]\centering\setlength{\tabcolsep}{3pt}"
            + f"\n\\caption{{{title}}}\\label{{tab:{label}}}\n" + body + "\\end{table}\n")


def paired_entry(r):
    return f"${r['value_pp']:+.2f}$ [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"


def pvalue(p):
    if p >= 0.001:
        return f"${p:.3f}$"
    m, exp = f"{p:.2e}".split("e")
    return rf"${m}\times10^{{{int(exp)}}}$"


def load(run, network):
    report = json.loads((run / network / "results.json").read_text(encoding="utf-8"))
    if report["stage"] != "confirm" or any(a["n"] != 30 for a in report["arms"]):
        raise ValueError(f"Incomplete confirmatory run: {network}")
    arms = {(a["profile"], a["method"]): a for a in report["arms"]}
    paired = {(r["profile"], r["control"]): r for family in report["paired"].values()
              for r in family}
    if any(n < 30 for n in (r["n"] for r in paired.values())):
        raise ValueError(f"Incomplete pairing: {network}")
    return arms, paired, report["paired"]


def results(run):
    grid, paired, g_families = load(run, "grid")
    road, road_paired, r_families = load(run, "hefei")

    def val(arms, p, m):
        return f"{arms[p, m]['value_percent']:.2f}"

    def timing(arms, p, m, key="episode_seconds"):
        return f"{arms[p, m][key]:.2f}"

    refs = [[label, *[val(grid, p, m) for m in
             ("rcr", "density", "joint_dr", "coalition", "dpso", "lyapunov",
              "edge_adapter", "e2e_repack", "vehicle_repack_edf")]]
            for p, label in REFERENCE.items()]
    sweep = [[label, *[val(grid, p, m) for m in ("rcr", "density", "joint_dr")],
              timing(grid, p, "rcr"), paired_entry(paired[p, "density"]),
              paired_entry(paired[p, "joint_dr"])] for p, label in SWEEP.items()]
    cuts = [[label if c == "rcr" else "", METHOD[c], val(grid, p, c),
             timing(grid, p, c), "--" if c == "rcr" else paired_entry(paired[p, c])]
            for p, label in CORE.items() for c in ("rcr", "plain", "tuple")]
    alns = [[label if c == "rcr" else "", METHOD[c], val(grid, p, c),
             timing(grid, p, c), timing(grid, p, c, "event_p99_ms"),
             "--" if c == "rcr" else paired_entry(paired[p, c]),
             "--" if c == "rcr" else pvalue(paired[p, c]["p_holm"])]
            for p, label in CORE.items() for c in ("rcr", "alns_100ms", "alns_2s")]
    osm = [[label, *[val(road, p, c) for c in
            ("rcr", "density", "joint_dr", "coalition", "dpso", "no_search")],
            paired_entry(road_paired[p, "density"])] for p, label in CORE.items()]

    primary = "coupled_primary"
    edge = "edge_dominant"
    edge_alns = paired[edge, "alns_100ms"]
    edge_support = (edge_alns["value_pp"] > 0 and edge_alns["ci_lo"] > 0
                    and edge_alns["p_holm"] < 0.05)
    ratios = {p: grid[p, "alns_2s"]["episode_seconds"] / grid[p, "rcr"]["episode_seconds"] for p in CORE}
    range_ratio = f"{min(ratios[primary], ratios[edge]):.1f}--{max(ratios[primary], ratios[edge]):.1f}"
    if edge_support:
        headline = (f"At the shared 0.1 s soft deadline, RCR completed {edge_alns['value_pp']:.2f} "
                    "percentage points more released value than strengthened ALNS under edge limitation. ")
    else:
        headline = ("Under edge limitation, the mean difference between RCR and strengthened ALNS "
                    "at the 0.1 s soft deadline was " + f"${edge_alns['value_pp']:+.2f}$ percentage points. ")
    abstract = headline + (f"In the primary and edge-limited workloads, the 2.0 s ALNS arm used "
                           f"{range_ratio} times as much episode planning time as RCR.")
    continuation = [paired[p, "no_search"]["value_pp"] for p in CORE]
    reference_text = ("In the edge-limited workload, RCR differed from Density by "
                      + paired_entry(paired[edge, "density"]) + r"\,pp and from Joint DR by "
                      + paired_entry(paired[edge, "joint_dr"]) + r"\,pp.")
    sweep_text = ("Across the three core workloads, the paired mean RCR minus no-search effects were "
                  + ", ".join(f"${d:+.2f}$" for d in continuation)
                  + r"\,pp in the primary, edge-limited and tight-deadline settings, respectively.")
    cut_ratios = [grid[p, "tuple"]["episode_seconds"] / grid[p, "rcr"]["episode_seconds"] for p in CORE]
    cut_text = ("The tuple no-good variant used "
                + ", ".join(f"{ratio:.2f}" for ratio in cut_ratios)
                + " times the RCR episode planning time in the primary, edge-limited and tight-deadline workloads, respectively.")
    if all(0.95 < ratio < 1.05 for ratio in cut_ratios[:2]):
        cut_text += (" In the primary and edge-limited workloads, the two variants had nearly the same"
                     " mean planning time.")
    with (run / "grid" / "observations.csv").open(newline="", encoding="utf-8") as stream:
        observations = list(csv.DictReader(stream))
    checked_arms = [[r for r in observations if r["method"] == method]
                    for method in ("alns_100ms", "alns_2s")]
    if any(len(arm) != 90 for arm in checked_arms):
        raise ValueError("Expected 90 episodes per ALNS budget")
    novel = [sum(int(r["alns_diverse_events"]) > 0 for r in arm) for arm in checked_arms]
    changed = [sum(int(r["alns_changed_routes"]) > 0 for r in arm) for arm in checked_arms]
    alns_text = (f"Under edge limitation, the completed-value difference against the 0.1 s ALNS arm was "
                 + paired_entry(edge_alns) + r"\,pp (Holm $p$=" + pvalue(edge_alns["p_holm"]) + "). "
                 + "Against the 2.0 s arm, the paired differences were "
                 + ", ".join(paired_entry(paired[p, "alns_2s"]) for p in CORE)
                 + r"\,pp in primary, edge-limited and tight-deadline workloads, respectively. The 2.0 s arm used "
                 + ", ".join(f"{ratios[p]:.2f}" for p in CORE)
                 + " times the episode planning time of RCR in those workloads. "
                 + f"At 0.1 and 2.0 s, ALNS explored a feasible alternative on {novel[0]}/90 and "
                 + f"{novel[1]}/90 streams and returned a changed vehicle route on {changed[0]}/90 "
                 + f"and {changed[1]}/90 streams, respectively.")
    road_text = ("The mean RCR minus Density effects were "
                 + ", ".join(paired_entry(road_paired[p, "density"]) for p in CORE)
                 + r"\,pp in the primary, edge-limited and tight-deadline settings, respectively.")
    content = {
        "Abstract": abstract,
        "Reference": reference_text + "\n" + table("reference", refs),
        "Sweep": sweep_text + "\n" + table("m_transition", sweep),
        "Cut": cut_text + "\n" + table("cut_ablation", cuts),
        "Alns": alns_text + "\n" + table("probes", alns),
        "Road": road_text + "\n" + table("osm", osm),
        "Conclusion": headline + "The quality and latency trade-off varied with processor load and deadline slack."
    }
    lines = [
        r"\begin{longtable}{@{}llrrrr@{}}",
        r"\caption{Paired comparisons for the unified benchmark.}\\",
        r"\toprule Workload & Control & $\Delta$ (pp), 95\% CI & W/T/L & Raw $p$ & Holm $p$ \\ \midrule",
        r"\endfirsthead",
        r"\toprule Workload & Control & $\Delta$ (pp), 95\% CI & W/T/L & Raw $p$ & Holm $p$ \\ \midrule",
        r"\endhead",
    ]
    for family, tests in {**g_families, **r_families}.items():
        lines.append(r"\multicolumn{6}{@{}l}{\textit{" + family.replace("_", " ") + r"}} \\")
        for r in tests:
            name = REFERENCE.get(r["profile"], "$m=" + SWEEP.get(r["profile"], "") + "$")
            fields = [name, METHOD[r["control"]], paired_entry(r), r["wtl"],
                      pvalue(r["p_unadjusted"]), pvalue(r["p_holm"])]
            lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    return content, "\n".join(lines) + "\n"


def render(run, dest, macro_prefix="RCR"):
    if not macro_prefix.isascii() or not macro_prefix.isalpha():
        raise ValueError("The LaTeX macro prefix must contain only ASCII letters.")
    dest.mkdir(parents=True, exist_ok=True)
    if all((run / net / "results.json").exists() for net in ("grid", "hefei")):
        content, supplementary = results(run)
        (dest / "benchmark_paired_stats.tex").write_text(supplementary, encoding="ascii")
    else:
        content = dict(Abstract="", Reference=table("reference"), Sweep=table("m_transition"),
                       Cut=table("cut_ablation"), Alns=table("probes"),
                       Road=table("osm"), Conclusion="")
    output = "".join(f"\\newcommand{{\\{macro_prefix}{key}Result}}{{%\n{value}\n}}\n"
                     for key, value in content.items())
    (dest / "benchmark_tables.tex").write_text(output, encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--macro-prefix", default="RCR", help="LaTeX macro prefix (ASCII letters)")
    args = parser.parse_args()
    try:
        render(args.run, args.dest, macro_prefix=args.macro_prefix)
    except ValueError as exc:
        parser.error(str(exc))
