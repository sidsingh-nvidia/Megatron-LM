#!/usr/bin/env python3
"""Prefill-pool dispatcher comparison under PD: TTFT and prefill step size / time vs concurrency.

Reads steady-client runs of a disaggregated server (steady.jsonl, steady.requests.jsonl and
config.env in each experiment directory) that differ only in the prefill pool's MoE dispatcher,
and writes, into --out:
  summary.csv            one row per run and concurrency level (its windows pooled)
  ttft.png               TTFT p50 (solid) and p90 (dashed) vs concurrency, one panel per config
  tpot.png               decode TPOT (after the first token) p50 / p90 vs concurrency
  throughput.png         output tok/s per GPU (both pools) vs concurrency
  prefill_step_size.png  computed prompt tokens per prefill step vs concurrency; with several
                         engines per EP group also the tokens per MoE collective (dotted), and
                         the all-gather / all-to-all crossover band shaded
  prefill_step_time.png  mean prefill step time vs concurrency
  prefill_busy.png       share of each prefill engine's time spent in prefill steps

    python3 inference-bench/analysis/plot_prefill_dispatch.py \
        narrow:nvls=<exp dir> narrow:nvl_a2a=<exp dir> balanced:nvls=<exp dir> ... \
        --out inference-bench/analysis/prefill_dispatch

Step-mix definitions (megatron/core/inference/engines/step_time_metrics.py): a prefill step is
an engine step of class prefill_only or mixed; its time is host wall time since the engine's
previous step, idle gaps excluded. ep_dummy steps are forwards an engine runs only to join its
EP peers' collectives. TTFT is request start to the first streamed token, from the client.
"""

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict

PREFILL_CLASSES = ("prefill_only", "mixed")
DUMMY_CLASS = "ep_dummy"
# All-gather / all-to-all crossover, in tokens per MoE collective, from the hybrid-dispatcher
# microbenchmarks (Super rows, GB200: ~1.4k at EP64 up to ~4k at EP4; EP8 / EP32 in between).
CROSSOVER_BAND = (1448, 4096)

# Reference palette slots 1 and 2 (dataviz skill); chart chrome from the same reference.
ARM_COLORS = {"nvls": "#257de0", "nvl_a2a": "#f47230"}
ARM_LABELS = {"nvls": "prefill all-gather (nvls)", "nvl_a2a": "prefill all-to-all (nvl_a2a)"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def percentile(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def read_config(exp_dir):
    """KEY=VALUE pairs of config.env (several per line)."""
    cfg = {}
    for line in open(os.path.join(exp_dir, "config.env")):
        if line.startswith("CMD="):
            continue
        for key, value in re.findall(r"(\w+)=(\S*)", line):
            cfg.setdefault(key, value)
    return cfg


def engines_per_ep_group(cfg):
    """Prefill engines sharing one EP group: EP x ETP / TP of the prefill shard (1 when EP = TP)."""
    for shard in cfg.get("SHARDS", "").split("+"):
        spec = dict(kv.split("=", 1) for kv in shard.split(",") if "=" in kv)
        if spec.get("role") == "prefill":
            return max(1, int(spec["ep"]) * int(spec.get("expt_tp", 1)) // int(spec["tp"]))
    return 1


def summarize_run(config, arm, exp_dir):
    cfg = read_config(exp_dir)
    epg = engines_per_ep_group(cfg)
    gpus = int(cfg.get("GPUS", 0)) + int(cfg.get("PREFILL_GPUS", 0))
    windows = defaultdict(list)
    for line in open(os.path.join(exp_dir, "steady.jsonl")):
        rec = json.loads(line)
        windows[rec["concurrency"]].append(rec)
    requests = [json.loads(line) for line in open(os.path.join(exp_dir, "steady.requests.jsonl"))]

    rows = []
    for c, recs in sorted(windows.items()):
        span_s = sum(r["window_s"] for r in recs)
        bounds = [(r["window_t0"], r["window_t1"]) for r in recs]
        done = [q for q in requests if any(t0 <= q["end"] <= t1 for t0, t1 in bounds)]
        ttft = [1e3 * (q["first_token"] - q["start"]) for q in done if q["first_token"] is not None]
        decode_tpot = [1e3 * (q["end"] - q["first_token"]) / (q["output_tokens"] - 1)
                       for q in done if q["first_token"] is not None and q["output_tokens"] > 1]

        mix = defaultdict(lambda: defaultdict(float))
        engines = set()
        for r in recs:
            for scope, classes in r["step_mix"].items():
                if scope.startswith(("prefill_", "prefill/")):
                    engines.add(scope)
            for step_class, d in r["step_mix"].get("prefill", {}).items():
                for f in ("steps", "tokens", "wall_ms"):
                    mix[step_class][f] += d[f]
        n_eng = max(1, len(engines))
        p_steps = sum(mix[k]["steps"] for k in PREFILL_CLASSES)
        p_tokens = sum(mix[k]["tokens"] for k in PREFILL_CLASSES)
        p_wall = sum(mix[k]["wall_ms"] for k in PREFILL_CLASSES)
        d_steps, d_wall = mix[DUMMY_CLASS]["steps"], mix[DUMMY_CLASS]["wall_ms"]
        nan = float("nan")
        rows.append({
            "config": config,
            "arm": arm,
            "concurrency": c,
            "windows": len(recs),
            "gpus": gpus,
            "prefill_engines": n_eng,
            "engines_per_ep_group": epg,
            "requests_s": sum(r["requests_finished"] for r in recs) / span_s,
            "prompt_tok_s": sum(r["prompt_tok_s"] * r["window_s"] for r in recs) / span_s,
            "cached_prompt_tok_s": sum(r["cached_prompt_tok_s"] * r["window_s"] for r in recs) / span_s,
            "output_tok_s_per_gpu": (sum(r["output_tok_s"] * r["window_s"] for r in recs) / span_s
                                     / gpus if gpus else nan),
            "client_finished": len(done),
            "ttft_ms_p50": percentile(ttft, 0.5),
            "ttft_ms_p90": percentile(ttft, 0.9),
            "ttft_ms_p99": percentile(ttft, 0.99),
            "decode_tpot_ms_p50": percentile(decode_tpot, 0.5),
            "decode_tpot_ms_p90": percentile(decode_tpot, 0.9),
            "output_tokens_p50": percentile([q["output_tokens"] for q in done], 0.5),
            "prompt_tokens_p50": percentile([q["prompt_tokens"] for q in done], 0.5),
            "prefill_steps_s": p_steps / span_s,
            "prefill_tokens_per_step": p_tokens / p_steps if p_steps else nan,
            # Engines of one EP group step together; dummy forwards fill in for idle ones.
            "prefill_tokens_per_collective": (p_tokens * epg / (p_steps + d_steps)
                                              if p_steps + d_steps else nan),
            "prefill_step_ms": p_wall / p_steps if p_steps else nan,
            "prefill_busy": p_wall / (span_s * 1e3 * n_eng),
            "prefill_dummy_share": d_steps / (p_steps + d_steps) if p_steps + d_steps else nan,
            "prefill_dummy_ms": d_wall / d_steps if d_steps else nan,
            "waiting_at_end_max": max(r["waiting_at_end"] for r in recs),
            "errors": max(r["errors"] for r in recs),
        })
    return rows


def style_axes(ax, xlabel, ylabel, title, xticks=None):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(NullFormatter())
    for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "log":  # labelled 1-2-5 ticks, not a lone power of ten
            axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    if xticks:
        ax.set_xticks(sorted(set(xticks)))
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.tick_params(which="both", colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def panels(plt, configs, title):
    fig, axes = plt.subplots(1, len(configs), figsize=(4.6 * len(configs), 3.8), squeeze=False)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    return fig, axes[0]


def finish(fig, axes, path):
    handles, labels = [], []
    for ax in axes:  # every panel's series, once each
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(2, len(labels)), frameon=False,
               fontsize=9, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0.06 + 0.045 * math.ceil(len(labels) / 2), 1, 0.94))
    fig.savefig(path, dpi=160)


def plot(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = list(dict.fromkeys(r["config"] for r in rows))
    by = defaultdict(list)
    for r in rows:
        by[(r["config"], r["arm"])].append(r)
    arms = [a for a in ARM_COLORS if any(k[1] == a for k in by)]
    line = dict(linewidth=2, markersize=8 / 1.6)

    def concurrency_ticks(config):
        return [r["concurrency"] for r in rows if r["config"] == config]

    def series(config, arm, x, y):
        pts = sorted(by[(config, arm)], key=lambda r: r[x])
        return [p[x] for p in pts], [p[y] for p in pts]

    fig, axes = panels(plt, configs, "WildChat under PD: time to first token")
    for ax, config in zip(axes, configs):
        for arm in arms:
            xs, p50 = series(config, arm, "concurrency", "ttft_ms_p50")
            _, p90 = series(config, arm, "concurrency", "ttft_ms_p90")
            ax.plot(xs, p50, marker="o", color=ARM_COLORS[arm], label=f"{ARM_LABELS[arm]}, p50", **line)
            ax.plot(xs, p90, marker="o", linestyle="--", color=ARM_COLORS[arm], alpha=0.8,
                    label=f"{ARM_LABELS[arm]}, p90", **line)
        ax.set_xscale("log", base=2)
        style_axes(ax, "concurrent users", "TTFT (ms)", config, concurrency_ticks(config))
    finish(fig, axes, os.path.join(out, "ttft.png"))

    fig, axes = panels(plt, configs, "WildChat under PD: decode TPOT (time per output token after the first)")
    for ax, config in zip(axes, configs):
        for arm in arms:
            xs, p50 = series(config, arm, "concurrency", "decode_tpot_ms_p50")
            _, p90 = series(config, arm, "concurrency", "decode_tpot_ms_p90")
            ax.plot(xs, p50, marker="o", color=ARM_COLORS[arm], label=f"{ARM_LABELS[arm]}, p50", **line)
            ax.plot(xs, p90, marker="o", linestyle="--", color=ARM_COLORS[arm], alpha=0.8,
                    label=f"{ARM_LABELS[arm]}, p90", **line)
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
        style_axes(ax, "concurrent users", "TPOT (ms)", config, concurrency_ticks(config))
    finish(fig, axes, os.path.join(out, "tpot.png"))

    fig, axes = panels(plt, configs, "WildChat under PD: output throughput per GPU (prefill + decode GPUs)")
    for ax, config in zip(axes, configs):
        for arm in arms:
            xs, ys = series(config, arm, "concurrency", "output_tok_s_per_gpu")
            ax.plot(xs, ys, marker="o", color=ARM_COLORS[arm], label=ARM_LABELS[arm], **line)
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
        style_axes(ax, "concurrent users", "output tok/s per GPU", config, concurrency_ticks(config))
    finish(fig, axes, os.path.join(out, "throughput.png"))

    fig, axes = panels(plt, configs, "Prefill step size (computed prompt tokens)")
    for ax, config in zip(axes, configs):
        ax.axhspan(*CROSSOVER_BAND, color=GRID, alpha=0.7, linewidth=0,
                   label="all-gather / all-to-all crossover")
        for arm in arms:
            xs, ys = series(config, arm, "concurrency", "prefill_tokens_per_step")
            ax.plot(xs, ys, marker="o", color=ARM_COLORS[arm], label=f"{ARM_LABELS[arm]}, per engine step", **line)
            if by[(config, arm)][0]["engines_per_ep_group"] > 1:
                _, yc = series(config, arm, "concurrency", "prefill_tokens_per_collective")
                ax.plot(xs, yc, marker="o", linestyle=":", color=ARM_COLORS[arm],
                        label=f"{ARM_LABELS[arm]}, per MoE collective", **line)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        style_axes(ax, "concurrent users", "tokens per step", config, concurrency_ticks(config))
    finish(fig, axes, os.path.join(out, "prefill_step_size.png"))

    fig, axes = panels(plt, configs, "Mean prefill step time")
    for ax, config in zip(axes, configs):
        for arm in arms:
            xs, ys = series(config, arm, "concurrency", "prefill_step_ms")
            ax.plot(xs, ys, marker="o", color=ARM_COLORS[arm], label=ARM_LABELS[arm], **line)
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
        style_axes(ax, "concurrent users", "mean prefill step (ms)", config,
                   concurrency_ticks(config))
    finish(fig, axes, os.path.join(out, "prefill_step_time.png"))

    fig, axes = panels(plt, configs, "Prefill pool busy fraction (per engine)")
    for ax, config in zip(axes, configs):
        for arm in arms:
            xs, ys = series(config, arm, "concurrency", "prefill_busy")
            ax.plot(xs, ys, marker="o", color=ARM_COLORS[arm], label=ARM_LABELS[arm], **line)
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1)
        style_axes(ax, "concurrent users", "share of time in prefill steps", config,
                   concurrency_ticks(config))
    finish(fig, axes, os.path.join(out, "prefill_busy.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="<config>:<arm>=<experiment dir>, arm = nvls | nvl_a2a")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for spec in args.runs:
        label, exp_dir = spec.split("=", 1)
        config, arm = label.split(":", 1)
        rows += summarize_run(config, arm, exp_dir)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.out)
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
