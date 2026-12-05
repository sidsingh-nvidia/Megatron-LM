"""Minute-by-minute timeline of agentic ramps: one row per agent level, one column per metric.

Reads each level's step_mix.jsonl (written by inference-bench/server/step_mix_watch.py from the
server's /metrics counters, one row per 60 s window) and plots, against minutes since the level
started: prefix-cache hit rate, requests running and waiting, prompt tokens per prefill step
(against the 8,192-token step budget) and generated tokens per second. Columns share their y axis, so a column
compares levels and a row reads one level across metrics. The drain after a level's harness stops
(under half the level's peak requests in flight) is dropped.

    python3 inference-bench/analysis/plot_ramp_timeline.py <ramp dir> [<ramp dir> ...] --out <png>
"""

import argparse
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Gill Sans", "Gill Sans MT", "URW Gothic", "Open Sans", "DejaVu Sans"]
BLUE, ORANGE, GREEN, VERMILION = "#0072B2", "#E69F00", "#009E73", "#D55E00"


def level_rows(path):
    """The level's windows while agents are active: at least half its peak requests in flight."""
    rows = [json.loads(line) for line in open(path)]
    peak = max((r["running"] + r["waiting"] for r in rows), default=0)
    return [r for r in rows if peak > 0 and r["running"] + r["waiting"] >= 0.5 * peak]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ramps", nargs="+", help="ramp directories; levels are merged, a level that "
                    "appears in several is labeled with its ramp's position (run #1, #2, ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Agentic SWE load: minute-by-minute per level")
    ap.add_argument("--step-time-out", help="also write a prefill step time vs tokens-per-step "
                    "scatter (one point per minute, all levels) to this png")
    args = ap.parse_args()

    found = [(int(os.path.basename(d)[1:]), k, d) for k, ramp in enumerate(args.ramps, 1)
             for d in glob.glob(os.path.join(ramp, "w*"))
             if os.path.exists(os.path.join(d, "step_mix.jsonl"))]
    repeated = {a for a, _, _ in found if sum(b == a for b, _, _ in found) > 1}
    levels = [(f"{a} agents" + (f"\n(run #{k})" if a in repeated else ""), d) for a, k, d in sorted(found)]

    cols = [("Prefix-cache\nhit rate (%)", (0, 100)),
            ("Requests running (green) and\nwaiting (red, dashed), log scale", "log"),
            ("Prefill tokens per step (k),\ndotted: 8,192-token step budget", None),
            ("Generated\ntokens/s (k)", None)]
    fig, axes = plt.subplots(len(levels), len(cols), figsize=(14, 1.55 * len(levels) + 1.2),
                             sharex=True, sharey="col", squeeze=False)
    for row, (label, d) in enumerate(levels):
        rows = level_rows(os.path.join(d, "step_mix.jsonl"))
        t, elapsed = [], 0.0
        for r in rows:
            elapsed += r["seconds"] / 60
            t.append(elapsed)
        kw = dict(marker="o", markersize=3, linewidth=1.6)
        a_hit, a_q, a_pre, a_gen = axes[row]
        a_hit.plot(t, [100 * r["cache_hit_rate"] if not math.isnan(r["cache_hit_rate"]) else math.nan
                       for r in rows], color=BLUE, **kw)
        # Log axis: a zero count is a gap, not a dive to the axis floor.
        positive = lambda v: v if v > 0 else math.nan  # noqa: E731
        a_q.plot(t, [positive(r["running"]) for r in rows], color=GREEN, **kw)
        a_q.plot(t, [positive(r["waiting"]) for r in rows], color=VERMILION, linestyle="--", **kw)
        a_pre.plot(t, [r["prefill_tokens_per_step"] / 1e3 if r["prefill_steps"] else math.nan
                       for r in rows], color=ORANGE, **kw)
        a_pre.axhline(8.192, color="#999999", linestyle=":", linewidth=1)  # per-step token budget
        a_gen.plot(t, [r["gen_tok_s"] / 1e3 for r in rows], color=BLUE, **kw)
        a_hit.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, fontweight="bold")
        for ax in axes[row]:
            ax.grid(color="#e5e5e5")
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=8)
    for c, (title, ylim) in enumerate(cols):
        axes[0][c].set_title(title, fontsize=10, loc="left")
        axes[-1][c].set_xlabel("minutes since the level started", fontsize=9)
        if ylim == "log":
            # Shared y across the column; zero counts (nothing waiting) fall off the log axis.
            axes[0][c].set_yscale("log")
            axes[0][c].set_ylim(1, 3000)
        elif ylim:
            axes[0][c].set_ylim(*ylim)
        else:
            axes[0][c].set_ylim(bottom=0)
    fig.suptitle(args.title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(args.out)
    if args.step_time_out:
        plot_step_time(levels, args.step_time_out, args.title)


def plot_step_time(levels, out, title):
    """Mean prefill step time against mean prompt tokens per prefill step, one point per minute.

    A step's time is the gap since the previous step ended (step_time_metrics.py), so short idle
    gaps between steps count toward it: at low load the points overstate the step's own time."""
    counts = sorted({int(label.split()[0]) for label, _ in levels})
    cmap = plt.get_cmap("viridis_r")
    shade = {a: cmap(0.12 + 0.88 * i / max(1, len(counts) - 1)) for i, a in enumerate(counts)}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for label, d in levels:
        rows = [r for r in level_rows(os.path.join(d, "step_mix.jsonl")) if r["prefill_steps"]]
        agents = int(label.split()[0])
        ax.scatter([r["prefill_tokens_per_step"] / 1e3 for r in rows],
                   [r["prefill_step_ms"] for r in rows], s=28, color=shade[agents],
                   edgecolor="white", linewidth=0.5, label=label.replace("\n", " "))
    ax.axvline(8.192, color="#999999", linestyle=":", linewidth=1)
    ax.text(8.15, ax.get_ylim()[0], "8,192-token\nstep budget", ha="right", va="bottom", fontsize=8,
            color="#666666")
    ax.set_xlabel("prompt tokens per prefill step (k), per-minute mean")
    ax.set_ylabel("prefill step time (ms), per-minute mean")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(color="#e5e5e5")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right", title="concurrent agents",
              title_fontsize=8)
    ax.set_title(title + "\nPrefill step time vs tokens per step; one point per minute "
                 "(at low load, idle gaps between steps inflate the time)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
