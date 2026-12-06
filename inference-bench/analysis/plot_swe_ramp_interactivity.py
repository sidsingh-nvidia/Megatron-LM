"""Throughput vs interactivity for CLIENT=swe_ramp runs, one line per run, one point per agent level.

Per level (from the per-call records, as swe_ramp_summary.py): output tok/s per GPU against
end-to-end interactivity, mean output tokens per
call / mean call latency (so TTFT counts), or with --metric decode, 1000 / TPOT p50 (TTFT excluded). Only levels the harness finished are drawn (bench.log
"level wN: harness exited"). Also writes the numbers to <out>.csv.

    python3 inference-bench/analysis/plot_swe_ramp_interactivity.py --gpus 64 \\
        --run "MInf hybrid=<exp dir>" --run "MInf DeepEP=<exp dir>" --out <png>
"""

import argparse
import csv
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Gill Sans", "Gill Sans MT", "URW Gothic", "Open Sans", "DejaVu Sans"]
# Okabe-Ito; marker and line style repeat the identity for print.
STYLES = [("#0072B2", "o", "-"), ("#D55E00", "^", "--"), ("#009E73", "s", ":"), ("#CC79A7", "D", "-."),
          ("#E69F00", "v", (0, (5, 1, 1, 1)))]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def finished_levels(exp):
    log = os.path.join(exp, "bench.log")
    text = open(log).read() if os.path.exists(log) else ""
    return sorted(int(n) for n in re.findall(r"level w(\d+): harness exited", text))


def level_stats(exp, agents):
    recs = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{agents}", "osb_*", "shard-*", "calls.jsonl")):
        with open(path) as f:
            recs += [json.loads(line) for line in f if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    span = max(r["t_end"] for r in ok) - min(r["t_start"] for r in ok)
    tokens = sum(r["tokens_out"] for r in ok)
    tpot = [(r["t_end"] - r["t_first"]) * 1e3 / (r["tokens_out"] - 1) for r in ok if r["tokens_out"] > 1]
    ttft = [(r["t_first"] - r["t_start"]) * 1e3 for r in ok]
    latency = sum(r["t_end"] - r["t_start"] for r in ok) / len(ok)
    # Requests between first token and end of call, time-averaged over the middle 60% of the level.
    t0, t1 = min(r["t_start"] for r in ok), max(r["t_end"] for r in ok)
    a, b = t0 + 0.2 * (t1 - t0), t0 + 0.8 * (t1 - t0)
    decoding = sum(max(0.0, min(r["t_end"], b) - max(r["t_first"], a)) for r in ok) / (b - a)
    return dict(agents=agents, calls=len(recs), tok_s=tokens / span, tpot_p50=pct(tpot, 0.5),
                tpot_p90=pct(tpot, 0.9), ttft_p50=pct(ttft, 0.5), ttft_p90=pct(ttft, 0.9), decoding=decoding, e2e_tok_s_user=(tokens / len(ok)) / latency,
                e2e_ms_per_token=1000.0 * latency / (tokens / len(ok)))


def style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_ylim(bottom=0)


def plot_split(runs, args):
    """Side-by-side Pareto curves, one panel per framework, shared axes. With --latency, two rows
    below: end-to-end time per output token and TTFT p50 against concurrent agents."""
    groups, variants = {}, []
    for label, levels in runs:
        group, variant = (s.strip() for s in label.split(":", 1))
        groups.setdefault(group, []).append((variant, levels))
        # Style by the dispatcher (text before " + "), so it matches across frameworks.
        if variant.split(" + ")[0] not in variants:
            variants.append(variant.split(" + ")[0])
    nrows = 3 if args.latency else 1
    fig, axes = plt.subplots(nrows, len(groups), figsize=(6.5 * len(groups), 5.2 * nrows),
                             sharey="row", squeeze=False)
    for ax in axes[0][1:]:
        ax.sharex(axes[0][0])
    for ax, (group, members) in zip(axes[0], groups.items()):
        for i, (variant, levels) in enumerate(members):
            color, marker, line = STYLES[variants.index(variant.split(" + ")[0])]
            xs = [s["e2e_tok_s_user"] for s in levels]
            ys = [s["tok_s"] / args.gpus for s in levels]
            ax.plot(xs, ys, color=color, marker=marker, linestyle=line, linewidth=2, markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=variant)
            for s, x, y in zip(levels, xs, ys):
                ax.annotate(str(s["agents"]), (x, y), textcoords="offset points",
                            xytext=(6, 4 if i % 2 == 0 else -12), fontsize=8, color=MUTED)
        for slo in args.slo:
            ax.axvline(slo, color=MUTED, linewidth=1, linestyle=(0, (2, 3)), zorder=0)
            ax.annotate(f"SLO {slo:g}", (slo, 1), xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=MUTED)
        ax.set_title(group, loc="left", fontsize=12, color=TEXT, pad=14 if args.slo else 6)
        ax.set_xlabel("end-to-end tok/s per user (TTFT included)", color=MUTED)
        style(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    # Shared y: style() fixed the limits from the first panel alone; refit to every panel's data.
    top = max(s["tok_s"] / args.gpus for _, levels in runs for s in levels)
    axes[0][0].set_ylim(0, top * 1.06)
    axes[0][0].set_ylabel("output tok/s per GPU", color=MUTED)
    if args.latency:
        agents = sorted({s["agents"] for _, levels in runs for s in levels})
        for row, key, ylabel in ((1, "e2e_ms_per_token",
                                  "end-to-end ms per output token\n(mean call latency / mean output tokens)"),
                                 (2, "ttft_p50", "TTFT p50 (ms)")):
            for ax, (group, members) in zip(axes[row], groups.items()):
                for variant, levels in members:
                    color, marker, line = STYLES[variants.index(variant.split(" + ")[0])]
                    ax.plot([s["agents"] for s in levels], [s[key] for s in levels], color=color,
                            marker=marker, linestyle=line, linewidth=2, markersize=7,
                            markeredgecolor="white", markeredgewidth=1.2, label=variant)
                ax.set_title(f"{group}: {ylabel.splitlines()[0]}", loc="left", fontsize=11, color=TEXT)
                ax.set_xlabel("concurrent agents", color=MUTED)
                ax.set_xticks(agents)
                style(ax)
            top = max(s[key] for _, levels in runs for s in levels)
            axes[row][0].set_ylim(0, top * 1.08)
            axes[row][0].set_ylabel(ylabel + " (lower is better)", color=MUTED)
    fig.suptitle(f"{args.title}\n(point labels: concurrent agents; {args.gpus} GPUs per run; "
                 "upper-right is better)", fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=<exp dir>[,<exp dir>...] (levels of all dirs merged)")
    ap.add_argument("--gpus", type=int, required=True, help="GPUs per run (prefill + decode)")
    ap.add_argument("--title", default="SWE agents: throughput vs interactivity")
    ap.add_argument("--metric", choices=["e2e", "decode"], default="e2e",
                    help="x axis: e2e (TTFT included) or decode (1000 / TPOT p50, TTFT excluded)")
    ap.add_argument("--split", action="store_true",
                    help="one throughput-vs-interactivity panel per framework, from labels "
                         "'<framework>: <variant>'; a dispatcher (variant text before ' + ') keeps its style")
    ap.add_argument("--latency", action="store_true",
                    help="add end-to-end ms per token, TTFT p50 and average decoding requests vs agents panels")
    ap.add_argument("--slo", type=float, nargs="+", default=[],
                    help="interactivity SLOs (tok/s per user): dotted vertical lines (--split only)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, exps = spec.split("=", 1)
        levels = [level_stats(exp, n) for exp in exps.split(",") for n in finished_levels(exp)]
        runs.append((label, sorted(levels, key=lambda s: s["agents"])))

    if args.split:
        plot_split(runs, args)
        return
    if args.latency:
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        axes = axes.flatten()
        ax = axes[0]
    else:
        fig, ax = plt.subplots(figsize=(7, 5))
    for i, ((label, levels), (color, marker, line)) in enumerate(zip(runs, STYLES)):
        xs = [s["e2e_tok_s_user"] if args.metric == "e2e" else 1000.0 / s["tpot_p50"] for s in levels]
        ys = [s["tok_s"] / args.gpus for s in levels]
        ax.plot(xs, ys, color=color, marker=marker, linestyle=line, linewidth=2, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        for s, x, y in zip(levels, xs, ys):
            ax.annotate(str(s["agents"]), (x, y), textcoords="offset points", xytext=(6, 4 if i % 2 == 0 else -12),
                        fontsize=8, color=MUTED)
    ax.set_xlabel("end-to-end tok/s per user (mean output tokens / mean call latency, TTFT included)"
                  if args.metric == "e2e" else "decode tok/s per user (1000 / TPOT p50, TTFT excluded)",
                  color=MUTED)
    ax.set_ylabel("output tok/s per GPU", color=MUTED)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    if args.latency:
        ax.set_title("(a) Throughput vs interactivity (upper-right is better)", loc="left", fontsize=11,
                     color=TEXT)
        agents = sorted({s["agents"] for _, levels in runs for s in levels})
        for ax, key, title, ylabel in (
                (axes[1], "e2e_ms_per_token",
                 "(b) End-to-end time per output token (TTFT included) vs concurrency",
                 "ms (mean call latency / mean output tokens)"),
                (axes[2], "ttft_p50", "(c) TTFT p50 vs concurrency", "ms"),
                (axes[3], "decoding", "(d) Average requests decoding (decode pool, all DP ranks)",
                 "requests between first token and end of call")):
            for (label, levels), (color, marker, line) in zip(runs, STYLES):
                x = [s["agents"] for s in levels]
                ax.plot(x, [s[key] for s in levels], color=color, marker=marker, linestyle=line,
                        linewidth=2, markersize=7, label=label)
            ax.set_title(title, loc="left", fontsize=11, color=TEXT)
            ax.set_xlabel("concurrent agents", color=MUTED)
            ax.set_ylabel(ylabel, color=MUTED)
            ax.set_xticks(agents)
            style(ax)
    fig.suptitle(f"{args.title}\n(point labels: concurrent agents; {args.gpus} GPUs per run"
                 + ("" if args.latency else "; upper-right is better") + ")", fontsize=12, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")

    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "agents", "calls", "out_tok_s", "out_tok_s_per_gpu", "tpot_p50_ms",
                    "ttft_p50_ms", "decode_tok_s_user", "e2e_tok_s_user"])
        for label, levels in runs:
            for s in levels:
                w.writerow([label, s["agents"], s["calls"], f"{s['tok_s']:.0f}",
                            f"{s['tok_s'] / args.gpus:.1f}", f"{s['tpot_p50']:.2f}",
                            f"{s['ttft_p50']:.0f}", f"{1000 / s['tpot_p50']:.1f}",
                            f"{s['e2e_tok_s_user']:.1f}"])


if __name__ == "__main__":
    main()
