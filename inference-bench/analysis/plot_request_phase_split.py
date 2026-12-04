"""Per-request time split, before vs after the first token, from the agent harness's calls.jsonl.

For each ramp level of each run, every completed call's wall time splits into time to first token
(t_first - t_start: queueing, prefill and, under PD, the KV handoff) and decode time
(t_end - t_first). Draws mean seconds per call as stacked bars, with the TTFT share of a call's
time printed above each bar.

    python3 inference-bench/analysis/plot_request_phase_split.py \\
        --ramp "Aggregated=<ramp dir>" --ramp "PD=<ramp dir>" --out <png>
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def level_split(level_dir):
    """Mean TTFT and decode seconds per completed call, and the number of calls."""
    ttft, decode = [], []
    for path in glob.glob(os.path.join(level_dir, "osb_*", "shard-*", "calls.jsonl")):
        for line in open(path):
            call = json.loads(line)
            if call.get("t_first") is None or not call.get("tokens_out"):
                continue
            ttft.append(call["t_first"] - call["t_start"])
            decode.append(call["t_end"] - call["t_first"])
    if not ttft:
        return None
    return sum(ttft) / len(ttft), sum(decode) / len(decode), len(ttft)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ramp", action="append", required=True, help="LABEL=<ramp_agents.sh dir>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Where a request's time goes")
    args = ap.parse_args()

    runs = []
    for spec in args.ramp:
        label, path = spec.split("=", 1)
        levels = {}
        for d in glob.glob(os.path.join(path, "w*")):
            split = level_split(d)
            if split:
                levels[int(os.path.basename(d)[1:])] = split
        runs.append((label, levels))
    agents = sorted({a for _, levels in runs for a in levels})

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(runs)
    for i, (label, levels) in enumerate(runs):
        color = BLUE if label.lower().startswith("aggregated") else ORANGE
        xs = [j + (i - (len(runs) - 1) / 2) * width for j, a in enumerate(agents) if a in levels]
        ttft = [levels[a][0] for a in agents if a in levels]
        decode = [levels[a][1] for a in agents if a in levels]
        if color == BLUE:
            # Aggregated runs prefill and decode on the same GPUs: show the whole call only.
            ax.bar(xs, [t + d for t, d in zip(ttft, decode)], width, color=color, alpha=0.75,
                   label=f"{label}: whole call")
        else:
            # Runs labeled "before" are drawn fainter with a dashed outline.
            before = "before" in label.lower()
            fade = 0.5 if before else 1.0
            outline = dict(linestyle="--", linewidth=1.2) if before else {}
            ax.bar(xs, ttft, width, color=color, alpha=fade, hatch="///", edgecolor="white",
                   label=f"{label}: time to first token")
            ax.bar(xs, decode, width, bottom=ttft, color=color, alpha=0.45 * fade,
                   label=f"{label}: decode")
            if before:
                ax.bar(xs, [t + d for t, d in zip(ttft, decode)], width, fill=False,
                       edgecolor=color, **outline)
            for x, t, d in zip(xs, ttft, decode):
                ax.annotate(f"{100 * t / (t + d):.0f}%", (x, t + d), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=8, color=MUTED)
        print(label, {a: tuple(round(v, 2) for v in levels[a][:2]) for a in sorted(levels)})
    ax.set_xticks(range(len(agents)))
    ax.set_xticklabels([str(a) for a in agents])
    ax.set_xlabel("concurrent agents", color=MUTED)
    ax.set_ylabel("mean seconds per call", color=MUTED)
    ax.set_title(args.title + "\n(label above each PD bar: share of the call spent before the first token)",
                 loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
