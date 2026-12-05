"""Agentic load, aggregated vs disaggregated (PD): latency vs throughput per agent level.

Reads each ramp_agents.sh run's per-level harness.log ("Full run" summary: calls, output tok/s,
TTFT and TPOT percentiles) and writes a 2 x 2 figure: TTFT and TPOT (p50 top, p90 bottom) against
output tok/s, one line per run, points labeled by the number of agents. All runs use one 4-GPU
node, so tok/s is per node. Also writes the numbers to <out>.csv.

    python3 inference-bench/analysis/plot_agentic_pd_pareto.py \\
        --ramp "Aggregated (TP4 x EP4)=<dir>" --ramp "PD 2+2=<dir>" --ramp "PD 2+2, prefill sync=<dir>" \\
        --out inference-bench/analysis/agentic_prefill/pd_pareto.png
"""

import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (as in plot_pd_interference.py), slots 1-3.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GPUS = 4  # GPUs per run, for per-GPU throughput (--gpus)
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLES = [(BLUE, "o", "-"), (ORANGE, "^", "--"), (AQUA, "s", ":")]


def style_for(label, index):
    """Color follows the serving mode (aggregated blue, PD orange); line style follows the Mamba
    LRU fix (dashed before, solid after)."""
    lowered = label.lower()
    color, marker = (BLUE, "o") if lowered.startswith("aggregated") else (ORANGE, "s")
    if "tp1" in lowered:
        color, marker = AQUA, "^"
    line = "--" if "before" in lowered else "-"
    return (color, marker, line)


def level(path):
    """Per-level numbers from a harness.log's Full run summary, or None if it has none."""
    text = open(path).read()
    if "=== Full run ===" not in text:
        return None
    full = text.split("=== Full run ===", 1)[1].split("=== Throughput by", 1)[0]
    out = {
        "calls": int(re.search(r"Calls\s*:\s*(\d+)", full).group(1)),
        "tok_s": float(re.search(r"Throughput\s*:\s*([\d.]+)", full).group(1)),
        "tokens_out": int(re.search(r"Tokens out\s*:\s*(\d+)", full).group(1)),
    }
    m = re.search(r"^E2E latency \(s\)\s*\|\s*\d+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", full, re.M)
    out["e2e_mean_s"], out["e2e_p50_s"] = float(m.group(1)), float(m.group(2))
    for name in ("TTFT", "TPOT"):
        m = re.search(rf"^{name} \(ms\)\s*\|\s*\d+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)"
                      rf"\s*\|\s*([\d.]+)", full, re.M)
        out.update({f"{name.lower()}_mean": float(m.group(1)), f"{name.lower()}_p50": float(m.group(2)),
                    f"{name.lower()}_p90": float(m.group(3)), f"{name.lower()}_p99": float(m.group(4))})
    return out


def plot_interactivity(runs, out, title, e2e_only=False):
    """Throughput per GPU against tokens/s per user: decode-only (1000 / TPOT p50) and end to end
    (mean output tokens per call / mean call latency, so TTFT counts). e2e_only draws just the
    end-to-end panel, with the x axis fit to the data."""
    fig, axes = plt.subplots(1, 1 if e2e_only else 2, figsize=(6.5 if e2e_only else 12.5, 5),
                             squeeze=False)
    axes = axes[0]
    e2e = (lambda s: (s["tokens_out"] / s["calls"]) / s["e2e_mean_s"],
           "tok/s per user (mean output tokens / mean call latency)")
    if e2e_only:
        panels = [(e2e[0], "End-to-end interactivity (TTFT included)", e2e[1])]
    else:
        panels = [(lambda s: 1000.0 / s["tpot_p50"], "(a) Decode interactivity",
                   "tok/s per user (1000 / TPOT p50)"),
                  (e2e[0], "(b) End-to-end interactivity (TTFT included)", e2e[1])]
    for ax, (xfn, ptitle, xlabel) in zip(axes, panels):
        for i, (label, levels) in enumerate(runs):
            color, marker, line = style_for(label, i)
            xs = [xfn(s) for s in levels]
            ys = [s["tok_s"] / GPUS for s in levels]
            ax.plot(xs, ys, color=color, marker=marker, linestyle=line, linewidth=2, markersize=7,
                    label=label)
            for s, x, y in zip(levels, xs, ys):
                ax.annotate(str(s["agents"]), (x, y), textcoords="offset points", xytext=(5, 5),
                            fontsize=7, color=MUTED)
        ax.set_title(ptitle, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel("output tok/s per GPU", color=MUTED)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED)
        if not e2e_only:
            ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(title + "\n(point labels: concurrent agents; upper-right is better)", fontsize=12,
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def plot_summary(runs, out, title):
    """(a) throughput per GPU, (b) TPOT, (c) TTFT (p50 filled, p90 hollow markers) and (d) prefix-cache
    hit rate, each against concurrent agents."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.2))
    ax = axes[0]
    for i, (label, levels) in enumerate(runs):
        color, marker, line = style_for(label, i)
        ax.plot([s["agents"] for s in levels], [s["tok_s"] / GPUS for s in levels], color=color,
                marker=marker, linestyle=line, linewidth=2, markersize=7, label=label)
    finish(ax, "(a) Throughput vs concurrency", "concurrent agents", "output tok/s per GPU")
    ax.set_xticks(sorted({s["agents"] for _, levels in runs for s in levels}))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for ax, key, ptitle, ylabel, log in (
        (axes[1], "tpot", "(b) TPOT vs concurrency", "ms per output token", False),
        (axes[2], "ttft", "(c) TTFT vs concurrency", "ms (log scale)", True),
    ):
        for i, (label, levels) in enumerate(runs):
            color, marker, line = style_for(label, i)
            agents = [s["agents"] for s in levels]
            ax.plot(agents, [s[f"{key}_p50"] for s in levels], color=color, marker=marker,
                    linestyle=line, linewidth=2, markersize=7, label=f"{label}, p50")
            ax.plot(agents, [s[f"{key}_p90"] for s in levels], color=color, marker=marker,
                    linestyle=line, linewidth=1.2, markersize=6, markerfacecolor="white",
                    alpha=0.8, label=f"{label}, p90 (hollow)")
        finish(ax, ptitle, "concurrent agents", ylabel, log=log)
        ax.set_xticks(sorted({s["agents"] for _, levels in runs for s in levels}))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[3]
    for i, (label, levels) in enumerate(runs):
        color, marker, line = style_for(label, i)
        ax.plot([s["agents"] for s in levels], [s["hit_pct"] for s in levels], color=color,
                marker=marker, linestyle=line, linewidth=2, markersize=7, label=label)
    finish(ax, "(d) Prefix-cache hit rate vs concurrency",
           "concurrent agents", "% of prompt tokens served from cache")
    ax.set_ylim(70, 100)
    ax.set_xticks(sorted({s["agents"] for _, levels in runs for s in levels}))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def plot_three(runs, out, title):
    """Throughput, TTFT (p50 filled, p90 hollow markers; log scale) and prefix-cache hit rate, each
    against concurrent agents."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    agents = sorted({s["agents"] for _, levels in runs for s in levels})
    ax = axes[0]
    for i, (label, levels) in enumerate(runs):
        color, marker, line = style_for(label, i)
        ax.plot([s["agents"] for s in levels], [s["tok_s"] / GPUS for s in levels], color=color,
                marker=marker, linestyle=line, linewidth=2, markersize=7, label=label)
    finish(ax, "(a) Throughput vs concurrency", "concurrent agents", "output tok/s per GPU")
    ax = axes[1]
    for i, (label, levels) in enumerate(runs):
        color, marker, line = style_for(label, i)
        x = [s["agents"] for s in levels]
        ax.plot(x, [s["ttft_p50"] for s in levels], color=color, marker=marker, linestyle=line,
                linewidth=2, markersize=7, label=f"{label}, p50")
        ax.plot(x, [s["ttft_p90"] for s in levels], color=color, marker=marker, linestyle=line,
                linewidth=1.2, markersize=6, markerfacecolor="white", alpha=0.8,
                label=f"{label}, p90 (hollow)")
    finish(ax, "(b) TTFT vs concurrency", "concurrent agents", "ms (log scale)", log=True)
    ax = axes[2]
    for i, (label, levels) in enumerate(runs):
        color, marker, line = style_for(label, i)
        ax.plot([s["agents"] for s in levels], [s["hit_pct"] for s in levels], color=color,
                marker=marker, linestyle=line, linewidth=2, markersize=7, label=label)
    finish(ax, "(c) Prefix-cache hit rate vs concurrency", "concurrent agents",
           "% of prompt tokens served from cache")
    ax.set_ylim(70, 100)
    for ax in axes:
        ax.set_xticks(agents)
        ax.legend(frameon=False, fontsize=8, loc="lower left" if ax is axes[2] else "upper left")
    fig.suptitle(title, fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


def finish(ax, title, xlabel, ylabel, log=False):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.grid(color=GRID, linewidth=0.8, which="both")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def level_hit_rate(level_dir):
    """Prefix-cache hit rate (%) of a level from the server's step_mix.jsonl: cached / (cached +
    computed) prompt tokens summed over the level's windows, dropping the first (cache warmup) and
    the drain windows (fewer than half the level's peak requests running)."""
    import json
    path = os.path.join(level_dir, "step_mix.jsonl")
    if not os.path.exists(path):
        return float("nan")
    rows = [json.loads(line) for line in open(path)][1:]
    peak = max((r["running"] for r in rows), default=0)
    rows = [r for r in rows if r["running"] >= 0.5 * peak and "prompt_tokens_cached" in r]
    cached = sum(r["prompt_tokens_cached"] for r in rows)
    computed = sum(r["prompt_tokens_computed"] for r in rows)
    return 100.0 * cached / (cached + computed) if cached + computed else float("nan")


def style_axis(ax, title, ylabel, log=False):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(f"output tok/s ({GPUS} GPUs)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, linewidth=0.8, which="both")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ramp", action="append", required=True, help="LABEL=<ramp_agents.sh dir>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--three-panel", action="store_true",
                    help="write only the throughput / TTFT / hit-rate figure to --out")
    ap.add_argument("--gpus", type=int, default=4, help="GPUs per run (per-GPU throughput)")
    ap.add_argument("--summary-only", action="store_true",
                    help="write only the four-panel summary figure to --out")
    ap.add_argument("--min-agents", type=int, default=0, help="drop levels below this many agents")
    ap.add_argument("--interactivity-only", action="store_true",
                    help="write only the throughput vs end-to-end interactivity figure to --out")
    ap.add_argument("--title", default="Agentic SWE load on one GB200 node (Nemotron 3.5 Lightning "
                    "30B-A3B): aggregated vs prefill/decode disaggregated")
    args = ap.parse_args()
    global GPUS
    GPUS = args.gpus

    runs = []
    for spec in args.ramp:
        label, path = spec.split("=", 1)
        levels = []
        for d in glob.glob(os.path.join(path, "w*")):
            stats = level(os.path.join(d, "harness.log"))
            if stats and int(os.path.basename(d)[1:]) >= args.min_agents:
                levels.append({"agents": int(os.path.basename(d)[1:]), **stats,
                               "hit_pct": level_hit_rate(d)})
        runs.append((label, sorted(levels, key=lambda s: s["agents"])))

    if args.three_panel:
        plot_three(runs, args.out, args.title)
        return
    if args.summary_only:
        plot_summary(runs, args.out, args.title)
        return
    if args.interactivity_only:
        plot_interactivity(runs, args.out, args.title, e2e_only=True)
        return

    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["run"] + list(runs[0][1][0].keys()))
        writer.writeheader()
        for label, levels in runs:
            for s in levels:
                writer.writerow({"run": label, **s})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    panels = [(axes[0][0], "ttft_p50", "(a) TTFT p50", "ms", True),
              (axes[0][1], "tpot_p50", "(b) TPOT p50", "ms per output token", False),
              (axes[1][0], "ttft_p90", "(c) TTFT p90", "ms", True),
              (axes[1][1], "tpot_p90", "(d) TPOT p90", "ms per output token", False)]
    for ax, key, title, ylabel, log in panels:
        for i, (label, levels) in enumerate(runs):
            color, marker, line = style_for(label, i)
            xs = [s["tok_s"] for s in levels]
            ys = [s[key] for s in levels]
            ax.plot(xs, ys, color=color, marker=marker, linestyle=line, linewidth=2, markersize=7,
                    label=label)
            for s in levels:
                ax.annotate(str(s["agents"]), (s["tok_s"], s[key]), textcoords="offset points",
                            xytext=(5, 5), fontsize=7, color=MUTED)
        style_axis(ax, title, ylabel, log)
        ax.set_xlim(left=0)
        if not log:
            ax.set_ylim(bottom=0)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(args.title + "\n(point labels: concurrent agents; lower-right is better)",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")
    plot_interactivity(runs, os.path.splitext(args.out)[0] + "_interactivity.png", args.title)
    plot_summary(runs, os.path.splitext(args.out)[0] + "_summary.png", args.title)
    for label, levels in runs:
        for s in levels:
            print(f"{label:>28} {s['agents']:>4} tok/s={s['tok_s']:>7.0f} TTFT p50/p90/p99="
                  f"{s['ttft_p50']:.0f}/{s['ttft_p90']:.0f}/{s['ttft_p99']:.0f} "
                  f"TPOT p50/p90={s['tpot_p50']:.1f}/{s['tpot_p90']:.1f}")


if __name__ == "__main__":
    main()
