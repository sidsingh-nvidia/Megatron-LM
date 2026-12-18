"""ISC paper figures in the PSSG style (https://github.com/hpcgroup/pssg-plots).

  pd_swe_pareto_e2e.pdf    output tok/s per GPU vs 1000 / median end-to-end TPOT (TTFT included),
                           Megatron Inference (left) and vLLM (right), SLO lines with the speedup
                           of nvl_hybrid over the baseline at each SLO (interpolated between levels);
  pd_swe_robustness.pdf    nvl_hybrid improvement over the baseline per metric and load level.

Metrics as plot_swe_ramp_interactivity.level_stats: minutes 1-10 of each level, per-call metrics
over the calls that finish in that window. Needs pssgplot (pip install -e pssg-plots) and seaborn.

    python3 inference-bench/analysis/paper_figures_pssg.py --out-dir isc-paper/figures
"""

import argparse
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
from pssgplot import BarPlot, LinePlot, PlotEnvironment  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_swe_ramp_interactivity import finished_levels, level_stats, value_at  # noqa: E402

E = "inference-bench/experiments"
# Panel -> [(dispatcher, run dirs)], nvl_hybrid first (the reference for speedups).
PANELS = {
    # mlsys-disagg d9c69a433: the decode-turnover fixes (#57-#62), 12 to 400 agents. nvl_hybrid:
    # siddharth/nvl-hybrid-local-rule (e15920ead), the prefill pool on the 'local' mode rule
    # (decode pool 'global'); the 12/09 'global'-only runs were 20261209_120129 / _122714.
    "Megatron Inference": [
        ("nvl_hybrid", [f"{E}/20261214_122745_ultra_pd_swe_hybrid_local",
                        f"{E}/20261214_141650_ultra_pd_swe_hybrid_local_w12_25_300_400"]),
        ("DeepEP", [f"{E}/20261209_094755_ultra_pd_swe_deepep_allfixes",
                    f"{E}/20261209_111433_ultra_pd_swe_deepep_allfixes_w12_25_300_400"]),
    ],
    "vLLM": [
        # 12/15 reruns: Megatron's padding mask and per-flag mode rule (local on the prefill pool).
        ("nvl_hybrid", [f"{E}/20261215_165150_ultra_pd_swe_vllm_hyb_v3a",
                        f"{E}/20261215_165346_ultra_pd_swe_vllm_hyb_v3b"]),
        # vLLM's --all2all-backend flashinfer_nvlink_one_sided.
        ("FlashInfer NVLink one-sided", [f"{E}/20261207_152509_ultra_pd_swe_vllm_fi_a2a_v2a",
                            f"{E}/20261207_154346_ultra_pd_swe_vllm_fi_a2a_v2b"]),
    ],
}
GPUS = 64
# Figure 1 (time of an agent turn): Megatron Inference with the decode-turnover fixes (mlsys-disagg
# #57-#62), nvl_a2a dispatcher, same deployment and SWE-agent ramp as PANELS.
DECODE_SHARE_RUN = ("nvl_hybrid", [f"{E}/20261214_122745_ultra_pd_swe_hybrid_local",
                                    f"{E}/20261214_141650_ultra_pd_swe_hybrid_local_w12_25_300_400"])
# Stock vLLM (no plugins; FlashInfer NVLink one-sided all-to-all, SP_SHARED_TP=0), same deployment and
# agents, drawn in the SWE Pareto figure as a third line (speedup labels stay nvl_hybrid over DeepEP).
VLLM_BASELINE = ("vLLM", [f"{E}/20261209_105554_ultra_pd_swe_vllm_stock_routerfix",
                          f"{E}/20261209_131641_ultra_pd_swe_vllm_stock_routerfix_w12_25_300_400"])
# vLLM in the same PD deployment with the dispatcher swapped: our nvl_hybrid collectives vs vLLM's
# FlashInfer one-sided NVLink all-to-all, both with the SP_SHARED_TP shared-expert plugin (the only
# difference is the dispatcher). 12/07 reruns with the router's KV events fixed; 12 to 250 agents.
VLLM_DISPATCH = [
    ("vLLM + nvl_hybrid", [f"{E}/20261215_165150_ultra_pd_swe_vllm_hyb_v3a",
                           f"{E}/20261215_165346_ultra_pd_swe_vllm_hyb_v3b"]),
    ("vLLM + FlashInfer", [f"{E}/20261207_152509_ultra_pd_swe_vllm_fi_a2a_v2a",
                           f"{E}/20261207_154346_ultra_pd_swe_vllm_fi_a2a_v2b"]),
]
VLLM_DISPATCH_XLIM = (64, 100)
# SWE figure on end-to-end interactivity (pd_swe_turns): x range and SLOs, tokens/s per user.
SWE_TURNS_XLIM = (20, 80)
SWE_TURNS_SLOS = (40, 50, 60, 65)
VLLM_TURNS_XLIM = (15, 60)
VLLM_TURNS_SLOS = (30, 40, 50)
VLLM_DISPATCH_SLOS = (75, 80, 85)
# Latency-vs-throughput figures: SLOs as P90 TPOT (ms), round values that both curves of a panel
# cross (the label also gives the equivalent tokens/s per user).
SWE_TPOT_SLOS = {"Megatron Inference": (13, 14, 15, 16), "vLLM": (12, 13, 14)}
# Only targets that both curves cross at load levels meeting the TTFT SLO (vLLM's chat curves end at
# 1024 requests; nvl_hybrid's aggregated curve at 512).
CHAT_TPOT_SLOS = {"Megatron Inference": (13, 16, 20), "vLLM": (12, 16, 20, 30)}
AGG_TPOT_SLOS = (12.5, 13, 14)
# Loads of the call-latency bars under the SWE Paretos (pd_swe_paretos): a low, a mid and a high load
# that both engines ran (Megatron Inference 1.20 / 1.11 / 1.12x call-latency speedup of nvl_hybrid,
# vLLM 1.09 / 1.05 / 1.04x).
SWE_CALL_LOADS = (25, 100, 250)
# The side-by-side SWE Paretos (pd_swe_paretos): each panel's interactivity range.
SWE_PARETOS_XLIM = {"Megatron Inference": (54, 100), "vLLM": (64, 105)}
# Panels of the paper's figures.
PAPER_PANELS = ("Megatron Inference",)
# On the P90-TPOT axis, 60 tokens/s per user is beyond nvl_hybrid's highest load (400 agents).
SLOS = (65, 70, 75, 80)
# Interactivity as AgentX defines it: 1000 / P90 of the per-call decode TPOT (TTFT excluded).
XKEY = "decode_tok_s_user"
# NVIDIA's official checkpoint name, and the deployment.
TITLE = "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 on 64 GB200 GPUs (NVL-64)"
# Figure headings: model | benchmark | hardware.
SWE_TITLE = ("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16  |  SWE-bench Verified agents (mini-SWE-agent)  |  "
             "64 GB200 GPUs, disaggregated (32 prefill + 32 decode)")
DECODE_SHARE_TITLE = ("NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16\nSWE-bench Verified agents  |  64 GB200 GPUs, disaggregated, nvl_hybrid")
# x-axis (tokens/s per user) range of each Pareto panel.
XLIM = {"Megatron Inference": (54, 100), "vLLM": (30, 80)}
# y-axis (output tokens/s per GPU, log scale) of both Pareto panels.
YLIM = (8, 300)
YTICKS = (10, 20, 50, 100, 200)


# Aggregated deployment, reasoning (math) prompts: one instance on all 64 GPUs (TP8 x DP8, EP64),
# closed-loop steady client, one 5-minute window per concurrency level after a 4-minute warmup.
AGG_PANELS = {
    "Megatron Inference": [("nvl_hybrid", [f"{E}/20261207_224516_ultra_agg_math_mcore_hybrid"]),
                           ("DeepEP", [f"{E}/20261207_224851_ultra_agg_math_mcore_deepep"])],
    "vLLM": [("nvl_hybrid", [f"{E}/20261207_214905_ultra_agg_math_vllm_hybrid"]),
             ("FlashInfer NVLink one-sided", [f"{E}/20261207_215225_ultra_agg_math_vllm_fi_a2a"])],
}
AGG_TITLE = "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16\nreasoning (math)  |  64 GB200 GPUs, aggregated"
AGG_XLIM = {"Megatron Inference": (40, 105), "vLLM": (40, 105)}
AGG_YLIM = (50, 1000)
AGG_YTICKS = (50, 100, 200, 500, 1000)
AGG_SLOS = (60, 70, 80, 90)

# Disaggregated deployment (as PANELS), chat prompts (WildChat-1M first turns): closed-loop
# steady client, two 5-minute windows per concurrency level after a 2-minute warmup.
WC_PANELS = {
    # Megatron Inference: nvl_hybrid with the 'local' rule on the prefill pool, as the SWE runs (12/15
    # 64-2048, 12/16 12-100); DeepEP 12/16 12-100, 12/10 64-128, 12/09 256-4096.
    "Megatron Inference": [("nvl_hybrid", [f"{E}/20261216_113912_ultra_pd_wildchat_hybrid_local_c12_100",
                                           f"{E}/20261215_140030_ultra_pd_wildchat_hybrid_local"]),
                           ("DeepEP", [f"{E}/20261216_115440_ultra_pd_wildchat_deepep_allfixes_c12_100",
                                       f"{E}/20261210_090808_ultra_pd_wildchat_deepep_allfixes_c64_128",
                                       f"{E}/20261209_150843_ultra_pd_wildchat_deepep_allfixes"])],
    # vLLM: nvl_hybrid with the 12/15 integration (padding mask, local prefill rule), 12/16 12-2048;
    # FlashInfer 12/16 12-128, 12/08 256-4096.
    "vLLM": [("nvl_hybrid", [f"{E}/20261216_123439_ultra_pd_wildchat_vllm_hyb_v3a",
                             f"{E}/20261216_125042_ultra_pd_wildchat_vllm_hyb_v3b"]),
             ("FlashInfer NVLink one-sided", [f"{E}/20261216_134546_ultra_pd_wildchat_vllm_fi_a2a_c12_128",
                                              f"{E}/20261208_010820_ultra_pd_wildchat_vllm_fi_a2a"])],
}
WC_TITLE = "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16\nchat (WildChat-1M)  |  64 GB200 GPUs, disaggregated (32 prefill + 32 decode)"
WC_XLIM = {"Megatron Inference": (25, 75), "vLLM": (0, 75)}
WC_YLIM = (200, 1000)
WC_YTICKS = (200, 300, 500, 700, 1000)
# 20 tokens/s per user is beyond the highest load of both dispatchers.
WC_SLOS = (30, 40, 50, 60)
# The side-by-side chat Paretos (pd_chat_paretos): each panel's interactivity range and SLOs
# (vLLM's decode is slower: 15-62 tokens/s per user against Megatron Inference's 27-71).
WC_PARETOS_XLIM = {"Megatron Inference": (25, 75), "vLLM": (10, 65)}
WC_PARETOS_SLOS = {"Megatron Inference": WC_SLOS, "vLLM": (20, 30, 40, 50)}
# Highest chat load drawn: up to 1024 requests the P90 TTFT stays at 0.1-0.7 s and no request waits
# for admission (the TPOT rise is the growing decode batch); at 2048 the P90 TTFT jumps to 1.3-28 s.
WC_MAX_LOAD = 1024


def steady_levels(dirs):
    """One point per concurrency level of the steady client (steady.jsonl), the mean over the
    level's windows. Interactivity is 1000 / the window's P90 decode TPOT (TTFT excluded), as
    AgentX defines it. A window in which no request finished (the server died) has no
    measurement and is skipped."""
    windows = {}
    for d in dirs:
        for r in map(json.loads, open(os.path.join(d, "steady.jsonl"))):
            if r["output_tok_s"] > 0 and r["user_tok_s_p50"] == r["user_tok_s_p50"]:
                windows.setdefault((d, r["concurrency"]), []).append(r)
    return [{XKEY: sum(1000.0 / r["decode_tpot_ms_p90"] for r in rs) / len(rs),
             "tok_s": sum(r["output_tok_s"] for r in rs) / len(rs), "agents": n,
             "ttft_p90": sum(r["ttft_ms_p90"] for r in rs) / len(rs)}
            for (_, n), rs in sorted(windows.items(), key=lambda kv: kv[0][1])]


def steady_overview_levels(dirs):
    """steady_levels plus the per-level medians that swe_overview plots (mean over the level's
    windows): decode TPOT p50 (TTFT excluded) and TTFT p50."""
    out = steady_levels(dirs)
    windows = {}
    for d in dirs:
        for r in map(json.loads, open(os.path.join(d, "steady.jsonl"))):
            if r["output_tok_s"] > 0:
                windows.setdefault(r["concurrency"], []).append(r)
    for s in out:
        rs = windows[s["agents"]]
        s["tpot_p50"] = sum(r["decode_tpot_ms_p50"] for r in rs) / len(rs)
        s["ttft_p50"] = sum(r["ttft_ms_p50"] for r in rs) / len(rs)
    return out


def levels(dirs):
    out = [level_stats(d, n) for d in dirs for n in finished_levels(d)]
    for s in out:
        s[XKEY] = 1000.0 / s["tpot_p90"]
    return out


def call_latency_pcts(dirs, n):
    for exp in dirs:
        paths = glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl"))
        if not paths:
            continue
        recs = [json.loads(line) for p in paths for line in open(p) if line.strip()]
        ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
        t0 = min(r["t_start"] for r in ok)
        lat = sorted(r["t_end"] - r["t_start"] for r in ok if t0 + 60 <= r["t_end"] <= t0 + 600)
        return lat[len(lat) // 2], lat[min(len(lat) - 1, int(0.9 * len(lat)))]
    return None


def level_start(exp, n):
    """Wall-clock start (seconds of day) of level wN, from bench.log ("HH:MM:SS level wN: start")."""
    for line in open(os.path.join(exp, "bench.log")):
        if line.endswith(f"level w{n}: start\n"):
            h, m, sec = (int(v) for v in line.split()[0].split(":"))
            return h * 3600 + m * 60 + sec
    return None


def decode_shares(exp, n):
    """(share of LLM-call time after the first token, share of engine steps that are decode steps)
    over minutes 1-10 of level wN. Calls: client records, as level_stats. Steps: the server's
    one-minute step_mix windows (summed over both PD pools) that end between 2 and 10 minutes after
    the level start, so the cold first minute and the drain after the level are excluded."""
    recs = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl")):
        recs += [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    t0 = min(r["t_start"] for r in ok)
    w0, w1 = t0 + 60, t0 + 600
    overlap = lambda a, b: max(0.0, min(b, w1) - max(a, w0))
    pre = sum(overlap(r["t_start"], r["t_first"]) for r in ok)
    dec = sum(overlap(r["t_first"], r["t_end"]) for r in ok)
    start = level_start(exp, n)
    decode_steps = prefill_steps = 0.0
    for line in open(os.path.join(exp, "ramp", f"w{n}", "step_mix.jsonl")):
        r = json.loads(line)
        h, m, sec = (int(v) for v in r["time"].split(":"))
        end = h * 3600 + m * 60 + sec - start
        if not 120 - 5 <= end <= 600 + 5:
            continue
        decode_steps += r["decode_steps"] or 0
        prefill_steps += r["prefill_steps"] or 0
    return dec / (pre + dec), decode_steps / (decode_steps + prefill_steps)


def turn_breakdown(exp, n, window=(60.0, 600.0)):
    """Mean seconds per agent turn over minutes 1-10 of level wN, split three ways:
    (time to first token, decoding, outside the LLM call). The agents' time in the window,
    n x 540 s, is split into time inside LLM calls before the first token, inside them after it, and
    the rest (tool execution, sandbox, the agent's own processing); each part is divided by the
    number of calls started in the window."""
    recs = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl")):
        recs += [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    t0 = min(r["t_start"] for r in ok)
    w0, w1 = t0 + window[0], t0 + window[1]
    overlap = lambda a, b: max(0.0, min(b, w1) - max(a, w0))
    first = sum(overlap(r["t_start"], r["t_first"]) for r in ok)
    dec = sum(overlap(r["t_first"], r["t_end"]) for r in ok)
    outside = n * (w1 - w0) - first - dec
    calls = sum(1 for r in ok if w0 <= r["t_start"] < w1)
    return first / calls, dec / calls, outside / calls


def decode_share(out):
    """Megatron Inference (DECODE_SHARE_RUN): the mean time of an agent turn, in seconds, split into
    the time to first token, decoding, and the time outside the LLM call, per load level."""
    from pssgplot.pssgplot import HATCHES, PALETTE
    name, dirs = DECODE_SHARE_RUN
    rows = sorted((n, *turn_breakdown(d, n)) for d in dirs for n in finished_levels(d))
    labels = [str(r[0]) for r in rows]
    # Stacked bottom to top: tools, decoding, time to first token (the legend lists them top down).
    parts = [("outside the LLM call (tools)", 3, PALETTE[2], HATCHES[2]),
             ("decoding", 2, PALETTE[1], HATCHES[1]),
             ("time to first token", 1, PALETTE[0], HATCHES[0])]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bottom = [0.0] * len(rows)
    for label, k, color, hatch in parts:
        vals = [r[k] for r in rows]
        ax.bar(labels, vals, bottom=bottom, color=color, hatch=hatch, edgecolor="white",
               linewidth=0, zorder=3, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xlabel("concurrent agents")
    ax.set_ylabel("seconds per agent turn")
    ax.yaxis.grid(linestyle="dotted", zorder=0)
    ax.spines["left"].set_color("#606060")
    ax.spines["bottom"].set_color("#606060")
    ax.tick_params(axis="both", direction="in", color="#606060")
    ax.tick_params(axis="x", labelsize=7)  # ten load levels
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], frameon=False, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, 1.25), ncol=3)
    ax.set_title(DECODE_SHARE_TITLE, fontsize=7.5, pad=24)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}", [tuple(round(v, 2) for v in r) for r in rows])


def pareto_panel(fig, ax, runs, xlim, ylim, yticks, slos, title=None, label_loads=False, log_y=True,
                 line_kw=None, slo_labels_top=False, legend_loc="lower left"):
    """One Pareto panel: throughput per GPU vs end-to-end interactivity for the panel's runs (the
    reference dispatcher first), SLO lines with the speedup of the reference at each SLO.
    log_y: log-scale throughput, so equal speedups are equal vertical gaps, at the
    low-throughput tight SLOs too. label_loads: label every point with its load (concurrent
    agents or requests), the reference's above-left of its points and the baseline's below."""
    df = pd.DataFrame([dict(x=s[XKEY], y=s["tok_s"] / GPUS, dispatcher=name)
                       for name, lv in runs for s in lv])
    LinePlot().plot(data=df, x="x", y="y", hue="dispatcher", style="dispatcher", ax=ax,
                    xlim=xlim, ylim=ylim, tight_layout=False, **(line_kw or {}),
                    xlabel="tokens/s per user (1000 / P90 TPOT)",
                    ylabel="output tokens/s per GPU", title=title)
    plt.close(plt.gcf()) if plt.gcf() is not fig else None
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks, [str(t) for t in yticks])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # Speedups and load labels compare the first run (the reference) with the second (the baseline);
    # further runs are drawn without labels.
    (ref_name, ref_lv), (base_name, base_lv) = runs[0], runs[1]
    if label_loads:
        # Reference above-left (the speedup labels sit above-right), baseline below.
        for lv, xy, ha, va in ((ref_lv, (-4, 5), "right", "bottom"), (base_lv, (0, -7), "center", "top")):
            for s in lv:
                ax.annotate(str(s["agents"]), (s[XKEY], s["tok_s"] / GPUS), textcoords="offset points",
                            xytext=xy, ha=ha, va=va, fontsize=6, color="#404040")
    for i, slo in enumerate(slos):
        ax.axvline(slo, color="#606060", linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)
        ref, rb = value_at(ref_lv, slo, XKEY, lambda s: s["tok_s"] / GPUS)
        base, bb = value_at(base_lv, slo, XKEY, lambda s: s["tok_s"] / GPUS)
        if ref and base and not (rb or bb):
            if slo_labels_top:  # right of each SLO line, staggered down from the top, above the curves
                ax.annotate(f"{ref / base:.2f}$\\times$", (slo, 0.97 - 0.08 * i),
                            xycoords=("data", "axes fraction"), textcoords="offset points",
                            xytext=(2, 0), ha="left", va="top", fontsize=6.5, fontweight="bold")
            else:
                ax.annotate(f"{ref / base:.2f}$\\times$", (slo, ref), textcoords="offset points",
                            xytext=(3, 5), fontsize=9, fontweight="bold")
    ax.legend(title=None, frameon=False, loc=legend_loc, fontsize=8)


def save(fig, out):
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def pareto(data, out, title=TITLE, xlim=XLIM, ylim=YLIM, yticks=YTICKS, slos=SLOS, label_loads=False,
           log_y=True, legend_loc="lower left"):
    """One panel per framework in `data`. One panel: a single IEEE column, with the model and
    deployment in the caption instead of a title. Two panels: the full page width."""
    single = len(data) == 1
    fig, axes = plt.subplots(1, len(data), figsize=(3.5, 2.4) if single else (7.16, 2.6),
                             sharey=True, squeeze=False)
    for ax, (panel, runs) in zip(axes[0], data.items()):
        pareto_panel(fig, ax, runs, xlim[panel], ylim, yticks, slos,
                     title=None if single else panel, label_loads=label_loads, log_y=log_y,
                     legend_loc=legend_loc)
    if title:
        fig.suptitle(title, fontsize=7.5 if single else 11)
    save(fig, out)


def vs_load(fig, ax, runs, key, ylabel, line_kw=None, xlabel="concurrent agents"):
    """One metric of each dispatcher's levels against the load (concurrent agents), with the
    dispatchers' colors and markers of the Pareto panels."""
    df = pd.DataFrame([dict(x=s["agents"], y=key(s), dispatcher=name) for name, lv in runs for s in lv])
    LinePlot().plot(data=df, x="x", y="y", hue="dispatcher", style="dispatcher", ax=ax,
                    tight_layout=False, xlabel=xlabel, ylabel=ylabel, **(line_kw or {}))
    plt.close(plt.gcf()) if plt.gcf() is not fig else None
    ticks = sorted(df.x.unique())
    ticks = [t for t in ticks if t != 25] if 12 in ticks else ticks  # 25 sits too close to 12
    ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    ax.legend(title=None, frameon=False, loc="upper left", fontsize=8)


def pctl(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else float("nan")


def call_latency_stats(exp, n, skip=60.0, duration=600.0):
    """Seconds from request to last token of each LLM call finished in minutes 1-10 of level wN
    (the window of level_stats): (mean, median, p90)."""
    recs = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl")):
        recs += [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    t0 = min(r["t_start"] for r in ok)
    lat = [r["t_end"] - r["t_start"] for r in ok if t0 + skip <= r["t_end"] <= t0 + duration]
    return sum(lat) / len(lat), pctl(lat, 0.5), pctl(lat, 0.9)


def call_split_stats(exp, n, skip=60.0, duration=600.0):
    """Mean seconds to the first token and from the first to the last token of the LLM calls of
    call_latency_stats (same calls and window): (mean TTFT, mean decode); they sum to its mean."""
    recs = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl")):
        recs += [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    t0 = min(r["t_start"] for r in ok)
    w = [r for r in ok if t0 + skip <= r["t_end"] <= t0 + duration]
    return (sum(r["t_first"] - r["t_start"] for r in w) / len(w),
            sum(r["t_end"] - r["t_first"] for r in w) / len(w))


def call_latencies(exp, n, skip=60.0, duration=600.0):
    """Seconds from request to last token of every LLM call of call_latency_stats (same calls)."""
    recs = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl")):
        recs += [json.loads(line) for line in open(path) if line.strip()]
    ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
    t0 = min(r["t_start"] for r in ok)
    return sorted(r["t_end"] - r["t_start"] for r in ok if t0 + skip <= r["t_end"] <= t0 + duration)


def call_cdfs(rows, out, loads):
    """CDFs of LLM call latency (request to last token), one row per inference engine and one
    column per load, the reference dispatcher first. rows: [(engine, [(name, dirs)])]."""
    from pssgplot.pssgplot import LINESTYLES, PALETTE

    fig, axes = plt.subplots(len(rows), len(loads), figsize=(7.16, 2.0 * len(rows)), sharex=True,
                             sharey=True, squeeze=False)
    for r, (engine, runs) in enumerate(rows):
        for c, n in enumerate(loads):
            ax = axes[r][c]
            for i, (name, dirs) in enumerate(runs):
                d = next((d for d in dirs if n in finished_levels(d)), None)
                if d is None:
                    continue
                lat = call_latencies(d, n)
                ys = [(k + 1) / len(lat) for k in range(len(lat))]
                ax.plot(lat, ys, color=PALETTE[i], linestyle=(0, LINESTYLES[i]) if LINESTYLES[i] else "-",
                        linewidth=1.3, label=name)
                p50, p90 = pctl(lat, 0.5), pctl(lat, 0.9)
                print(f"{engine:20s} {name:12s} {n:4d} agents: calls {len(lat):6d} "
                      f"p50 {p50:5.2f} p90 {p90:5.2f} p99 {pctl(lat, 0.99):5.2f} s")
            ax.set_xscale("log")
            ax.set_xlim(0.3, 60)
            ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            ax.tick_params(axis="both", labelsize=7)
            if r == 0:
                ax.set_title(f"{n} agents", fontsize=9)
            if r == len(rows) - 1:
                ax.set_xlabel("LLM call latency (s, log scale)", fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{engine}\nfraction of calls", fontsize=8)
                ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def turn_time_stats(exp, n, skip=60.0, duration=600.0):
    """Seconds per agent turn, one LLM call plus the tool run that follows it: the time between
    consecutive tool results of one agent (mini-SWE-agent's trajectory records each tool result's
    wall-clock completion time), over the turns that end in minutes 1-10 of level wN, counted from
    the level's start in bench.log. Returns (mean, median, p90)."""
    import time as _time

    start = level_start(exp, n)
    turns = []
    for path in glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "*", "*.traj.json")):
        stamps = [m["extra"]["timestamp"] for m in json.load(open(path))["messages"]
                  if m.get("role") == "tool" and (m.get("extra") or {}).get("timestamp")]
        for a, b in zip(stamps, stamps[1:]):
            lt = _time.localtime(b)
            end = lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec + (b % 1) - start
            if skip <= end <= duration:
                turns.append(b - a)
    return sum(turns) / len(turns), pctl(turns, 0.5), pctl(turns, 0.9)


def e2e_levels(dirs):
    """levels(dirs) with the Pareto x value (XKEY) replaced by the end-to-end interactivity,
    1000 / P90 end-to-end TPOT (call latency / output tokens, TTFT included), and each level's
    call-latency and turn-time statistics."""
    out = []
    for d in dirs:
        for n in finished_levels(d):
            st = level_stats(d, n)
            st[XKEY] = 1000.0 / st["e2e_ms_per_token_p90"]
            st["call_s"] = call_latency_stats(d, n)
            st["call_split_s"] = call_split_stats(d, n)
            st["turn_s"] = turn_time_stats(d, n)
            out.append(st)
    return out


def swe_turns_overview(rows, out, title=None):
    """SWE results, one row per inference engine (rows: [(engine, runs, xlim, slos)], the reference
    dispatcher first in runs): the Pareto of throughput per GPU against the end-to-end
    interactivity, 1000 / P90 end-to-end TPOT (left); the mean latency of an LLM call (middle) and
    of an agent turn, call plus tool (right), against concurrent agents."""
    from pssgplot.pssgplot import PALETTE

    fig, axes = plt.subplots(len(rows), 3, figsize=(7.16, 2.3 * len(rows)), squeeze=False)
    for r, (engine, runs, xlim, slos) in enumerate(rows):
        ax_row = axes[r]
        tput = [s["tok_s"] / GPUS for _, lv in runs for s in lv]
        pareto_panel(fig, ax_row[0], runs, xlim, (0, max(tput) * 1.08), None, slos, log_y=False,
                     slo_labels_top=True, legend_loc="lower left")
        ax_row[0].set_xlabel("tokens/s per user (1000 / P90 end-to-end TPOT)", fontsize=7)
        ax_row[0].set_title(engine, fontsize=9, loc="left")
        for ax, key, ylabel in ((ax_row[1], "call_s", "mean LLM call latency (s)"),
                                (ax_row[2], "turn_s", "mean agent turn: call + tool (s)")):
            for i, (name, lv) in enumerate(runs):
                lv = sorted(lv, key=lambda s: s["agents"])
                ax.plot([s["agents"] for s in lv], [s[key][0] for s in lv], "-", color=PALETTE[i],
                        marker=("o", "^")[i % 2], markersize=3.5, linewidth=1.4, label=name)
            ticks = sorted({s["agents"] for _, lv in runs for s in lv})
            ticks = [t for t in ticks if t != 25] if 12 in ticks else ticks
            ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7)
            ax.set_xlabel("concurrent agents")
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_ylim(0, max(s[key][0] for _, lv in runs for s in lv) * 1.15)
            ax.grid(axis="y", alpha=0.3)
        ax_row[1].legend(frameon=False, fontsize=7, loc="lower right")
    if title:
        fig.suptitle(title, fontsize=9)
    save(fig, out)


def swe_turns_ratio(rows, out, title=None):
    """Per engine row: the mean latency of the second run (baseline) over that of the first
    (reference) for an LLM call (left) and an agent turn (right) against concurrent agents; above
    1: the reference is faster."""
    from pssgplot.pssgplot import PALETTE

    fig, axes = plt.subplots(len(rows), 2, figsize=(7.16, 2.2 * len(rows)), squeeze=False)
    for r, (engine, runs, _, _) in enumerate(rows):
        (ref_name, ref), (base_name, base) = runs
        rb = {s["agents"]: s for s in ref}
        bb = {s["agents"]: s for s in base}
        loads = sorted(set(rb) & set(bb))
        for ax, key, label in ((axes[r][0], "call_s", "mean LLM call latency"),
                               (axes[r][1], "turn_s", "mean agent turn (call + tool)")):
            ax.plot(loads, [bb[n][key][0] / rb[n][key][0] for n in loads], "-", marker="o",
                    color=PALETTE[2], markersize=3.5, linewidth=1.4)
            ax.axhline(1.0, color="0.4", linewidth=0.8)
            ticks = [t for t in loads if t != 25] if 12 in loads else loads
            ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7)
            ax.set_xlabel("concurrent agents")
            ax.set_title(f"{engine}: {label}", fontsize=9)
            ax.set_ylim(0.9, 1.3)
            ax.grid(axis="y", alpha=0.3)
        axes[r][0].set_ylabel(f"{base_name} / {ref_name}", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=9)
    save(fig, out)


def pareto_overview(runs, out, xlim, ylim_log, yticks, ylim_linear, slos):
    """One framework's runs: the Pareto with each point labeled with its load, log-scale (top
    left) and linear (top right) throughput; median end-to-end TPOT (bottom left) and
    throughput (bottom right) against the load."""
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))
    pareto_panel(fig, axes[0][0], runs, xlim, ylim_log, yticks, slos, title="log scale", label_loads=True)
    pareto_panel(fig, axes[0][1], runs, xlim, ylim_linear, None, slos, title="linear scale",
                 label_loads=True, log_y=False)
    vs_load(fig, axes[1][0], runs, lambda s: s["e2e_ms_per_token"], "end-to-end TPOT, median (ms)")
    vs_load(fig, axes[1][1], runs, lambda s: s["tok_s"] / GPUS, "output tokens/s per GPU")
    save(fig, out)


def swe_overview(runs, out, xlim, ylim, yticks, slos, title=None, log_load=False,
                 load_label="concurrent agents", log_tpot=False):
    """The SWE results figure, full page width: the Pareto of throughput per GPU (linear) against
    1000 / P90 TPOT (left), and median TPOT (middle) and median TTFT (right, log scale) against the
    number of concurrent agents (linear; log_load for a log scale), with the speedup of the first run over the second at each
    SLO. One legend (middle panel) serves all three."""
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    tput = [s["tok_s"] / GPUS for _, lv in runs for s in lv]
    pareto_panel(fig, axes[0], runs, xlim, (0, max(tput) * 1.08), None, slos, log_y=False,
                 slo_labels_top=True)
    vs_load(fig, axes[1], runs, lambda s: s["tpot_p50"], "median TPOT (ms)", xlabel=load_label)
    vs_load(fig, axes[2], runs, lambda s: s["ttft_p50"], "median TTFT (ms)", xlabel=load_label)
    loads = sorted({s["agents"] for _, lv in runs for s in lv})
    for ax in axes[1:]:
        if log_load:
            ax.set_xscale("log")
            ticks = [t for t in (12, 25, 50, 100, 200, 400) if t in loads] or loads
            ax.set_xlim(min(loads) / 1.15, max(loads) * 1.15)
        else:
            ticks = [t for t in (12, 100, 200, 300, 400) if t in loads] or loads
            ax.set_xlim(0, max(loads) * 1.05)
        ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    tpot = [s["tpot_p50"] for _, lv in runs for s in lv]
    if log_tpot:
        axes[1].set_yscale("log")
        axes[1].set_ylim(min(tpot) / 1.1, max(tpot) * 1.1)
        axes[1].yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
            [v for v in (5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100)
             if min(tpot) / 1.1 <= v <= max(tpot) * 1.1]))
        axes[1].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[1].set_ylabel("median TPOT (ms, log scale)")
    else:
        axes[1].set_ylim(int(min(tpot)) - 1, int(max(tpot)) + 2)
        axes[1].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
    ttft = [s["ttft_p50"] for _, lv in runs for s in lv]
    axes[2].set_yscale("log")
    axes[2].set_ylim(min(ttft) / 1.3, max(ttft) * 1.3)
    axes[2].yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g} s" if v >= 1000 else f"{v:g}"))
    axes[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].set_ylabel("median TTFT (ms, log scale)")
    for ax in axes:
        for line in ax.get_lines():
            if line.get_marker() not in (None, "", "None"):
                line.set_markersize(3.5)
                line.set_markeredgewidth(0.5)
            if line.get_linestyle() != "None" and line.get_linewidth() > 1.0:
                line.set_linewidth(1.3)
        ax.tick_params(axis="both", labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    handles, labels = axes[1].get_legend_handles_labels()
    for h in handles:
        h.set_markersize(4)
        h.set_linewidth(1.3)
    for ax in axes:
        if ax.get_legend():
            ax.get_legend().remove()
    axes[1].legend(handles, labels, frameon=False, fontsize=7, loc="lower right")
    if title:
        fig.suptitle(title, fontsize=8.5)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def call_bars(ax, runs, ylabel="mean LLM call latency (s)"):
    """Grouped bars of each run's mean LLM call latency (request to last token: TTFT included,
    tool time excluded) at each load, in the Pareto panels' colors (reference first), each bar
    stacked: time to first token (bottom, light, unhatched) and decoding (top, hatched)."""
    from pssgplot.pssgplot import HATCHES, PALETTE

    loads = sorted({s["agents"] for _, lv in runs for s in lv})
    width = 0.8 / len(runs)
    for i, (name, lv) in enumerate(runs):
        by = {s["agents"]: s["call_split_s"] for s in lv}
        xs = [j + (i - (len(runs) - 1) / 2) * width for j, n in enumerate(loads) if n in by]
        ttft = [by[n][0] for n in loads if n in by]
        dec = [by[n][1] for n in loads if n in by]
        ax.bar(xs, ttft, width, label=f"{name}: TTFT", color=PALETTE[i], alpha=0.35,
               edgecolor=PALETTE[i], linewidth=0.5)
        ax.bar(xs, dec, width, bottom=ttft, label=f"{name}: decode", color=PALETTE[i],
               hatch=HATCHES[i], edgecolor="white", linewidth=0.5)
    # Speedup of the reference (first run) over the baseline (second) in mean call latency.
    ref = {s["agents"]: s["call_s"][0] for s in runs[0][1]}
    base = {s["agents"]: s["call_s"][0] for s in runs[1][1]}
    for j, n in enumerate(loads):
        if n in ref and n in base:
            ax.annotate(f"{base[n] / ref[n]:.2f}$\\times$", (j, max(base[n], ref[n])),
                        textcoords="offset points", xytext=(0, 3), ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(len(loads)), [str(n) for n in loads], fontsize=7)
    ax.set_xlabel("concurrent agents", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=len(runs))


def call_bar_panels(panels, out):
    """Mean-call-latency bars (call_bars) only, one panel per inference engine side by side, on one
    y-axis. panels: [(title, runs)] with e2e_levels runs."""
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.3), sharey=True)
    top = max(s["call_s"][0] for _, runs in panels for _, lv in runs for s in lv) * 1.5
    for ax, (title, runs) in zip(axes, panels):
        call_bars(ax, runs)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=9)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


# The TTFT half of every SLO (Section "Evaluation Metrics"): a load level whose P90 TTFT exceeds it
# meets no SLO, whatever its TPOT.
TTFT_SLO_MS = 2000.0


def meets_ttft_slo(s):
    return s.get("ttft_p90", 0.0) <= TTFT_SLO_MS


def tput_at_tpot(lv, slo_ms):
    """Throughput per GPU at P90 TPOT = slo_ms, interpolated linearly in the TPOT between the two
    load levels around it (TPOT grows with the load), over the levels that meet the TTFT SLO; None
    if the run never reaches slo_ms or is above it at every such load."""
    pts = sorted((1000.0 / s[XKEY], s["tok_s"] / GPUS) for s in lv if meets_ttft_slo(s))
    for (t0, x0), (t1, x1) in zip(pts, pts[1:]):
        if t0 <= slo_ms <= t1:
            return x0 if t1 == t0 else x0 + (x1 - x0) * (slo_ms - t0) / (t1 - t0)
    return None


def latency_tput_panel(ax, runs, slos_ms, title=None, legend_loc="upper left"):
    """Latency vs throughput (the queueing-theory hockey stick): P90 TPOT (ms, TTFT excluded) against
    output throughput per GPU, one point per load. Each SLO is a horizontal line labeled with its TPOT
    and the equivalent interactivity; the label next to it is the throughput of the reference (first
    run) divided by that of the baseline (second run) at the SLO, the horizontal distance between
    the curves. Returns {slo: (ref_tput, base_tput)}."""
    df = pd.DataFrame([dict(x=s["tok_s"] / GPUS, y=1000.0 / s[XKEY], dispatcher=name)
                       for name, lv in runs for s in lv])
    LinePlot().plot(data=df, x="x", y="y", hue="dispatcher", style="dispatcher", ax=ax,
                    tight_layout=False, xlabel="output tokens/s per GPU",
                    ylabel="P90 TPOT (ms)", title=title)
    (_, ref_lv), (_, base_lv) = runs[0], runs[1]
    # Load levels that miss the TTFT SLO: hollow markers (they meet no SLO).
    from pssgplot.pssgplot import MARKERS, PALETTE
    for i, (_, lv) in enumerate(runs):
        miss = [s for s in lv if not meets_ttft_slo(s)]
        if miss:
            ax.scatter([s["tok_s"] / GPUS for s in miss], [1000.0 / s[XKEY] for s in miss],
                       marker=MARKERS[i], s=22, facecolors="white", edgecolors=PALETTE[i],
                       linewidths=1.0, zorder=5)
    xmax = max(df.x) * 1.05
    out = {}
    for slo in slos_ms:
        ax.axhline(slo, color="#606060", linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)
        ref, base = tput_at_tpot(ref_lv, slo), tput_at_tpot(base_lv, slo)
        out[slo] = (ref, base)
        if ref and base:
            # The horizontal gap along the SLO line is the speedup: an arrow from the baseline's
            # throughput to the reference's, labeled just below the line (the curves rise to the right,
            # so the space under the line between them is clear).
            ax.annotate("", xy=(ref, slo), xytext=(base, slo),
                        arrowprops=dict(arrowstyle="->", color="#303030", lw=0.8, shrinkA=0, shrinkB=0))
            # Labeled just above the middle of the arrow, where the baseline's curve has already
            # risen past the line.
            ax.annotate(f"{ref / base:.2f}$\\times$", ((ref + base) / 2, slo), textcoords="offset points",
                        xytext=(0, 1.5), ha="center", va="bottom", fontsize=7, fontweight="bold", zorder=6,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0, xmax)
    # Cap the y-axis just above the highest point that meets the TTFT SLO, so the region where the
    # dispatchers differ stays readable (a line plot, so the axis need not start at zero; the
    # speedups are ratios on the x-axis, which does); points above it (overloaded levels, which meet
    # no SLO) are marked at the top edge with their value.
    valid = [1000.0 / s[XKEY] for _, lv in runs for s in lv if meets_ttft_slo(s)]
    ytop = max(valid) * 1.12 if valid else max(df.y) * 1.05
    ax.set_ylim(min(df.y) * 0.92, ytop)
    for i, (_, lv) in enumerate(runs):
        for s in lv:
            y = 1000.0 / s[XKEY]
            if y > ytop:
                x = s["tok_s"] / GPUS
                ax.annotate(f"{y:.0f} ms", (x, ytop), xytext=(-14 * i, -14 - 8 * i), textcoords="offset points",
                            ha="center", va="top", fontsize=6, color=PALETTE[i],
                            arrowprops=dict(arrowstyle="->", color=PALETTE[i], lw=0.8))
    # The SLOs as per-user interactivity, on a right-hand axis aligned with their lines.
    sec = ax.secondary_yaxis("right", functions=(lambda t: 1000.0 / (abs(t) + 1e-9), lambda u: 1000.0 / (abs(u) + 1e-9)))
    sec.set_yticks([1000.0 / s for s in slos_ms], [f"{1000.0 / s:.0f}" for s in slos_ms])
    sec.set_ylabel("SLO (tokens/s per user)", fontsize=7, color="#404040")
    sec.tick_params(axis="y", labelsize=6.5, colors="#404040")
    for line in ax.get_lines():
        if line.get_marker() not in (None, "", "None"):
            line.set_markersize(3.5)
            line.set_markeredgewidth(0.5)
        if line.get_linestyle() != "None" and line.get_linewidth() > 1.0:
            line.set_linewidth(1.3)
    ax.tick_params(axis="both", labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.title.set_size(9)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, fontsize=7, loc=legend_loc)
    return out


def latency_tput(panels, out):
    """latency_tput_panel side by side (full page width), or one panel (one column).
    panels: [(title, runs, slos_ms)]. Prints each SLO's throughputs and speedup."""
    single = len(panels) == 1
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5, 2.4) if single else (7.16, 2.5),
                             squeeze=False)
    for ax, (title, runs, slos) in zip(axes[0], panels):
        res = latency_tput_panel(ax, runs, slos, title=None if single else title)
        for slo, (ref, base) in res.items():
            print(f"{title:20s} SLO {slo:5g} ms ({1000 / slo:5.1f} tok/s/user): "
                  f"{runs[0][0]} {ref and round(ref, 1)}  {runs[1][0]} {base and round(base, 1)}  "
                  f"speedup {ref / base:.2f}x" if ref and base else
                  f"{title:20s} SLO {slo:5g} ms: {runs[0][0]} {ref and round(ref, 1)}  {runs[1][0]} {base}")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def swe_paretos(panels, out, calls=None):
    """The SWE Paretos of both frameworks side by side, full page width: throughput per GPU (linear)
    against 1000 / P90 TPOT, Megatron Inference (left) and vLLM (right), each panel with its own
    SLOs and the speedup of its first run over its second at each SLO. panels: [(title, runs, xlim,
    slos)]. calls: [runs] per panel (e2e_levels) for a second row of mean-call-latency bars."""
    rows = 2 if calls else 1
    fig, grid = plt.subplots(rows, len(panels), figsize=(7.16, 2.4 * rows), squeeze=False,
                             gridspec_kw={"height_ratios": [1.1, 1] if calls else [1]})
    axes = grid[0]
    if calls:
        top = max(s["call_s"][0] for runs in calls for _, lv in runs for s in lv) * 1.5
        for ax, runs in zip(grid[1], calls):
            call_bars(ax, runs)
            ax.set_ylim(0, top)
    for ax, (title, runs, xlim, slos) in zip(axes, panels):
        tput = [s["tok_s"] / GPUS for _, lv in runs for s in lv]
        pareto_panel(fig, ax, runs, xlim, (0, max(tput) * 1.08), None, slos, title=title,
                     log_y=False, slo_labels_top=True, legend_loc="lower left")
        for line in ax.get_lines():
            if line.get_marker() not in (None, "", "None"):
                line.set_markersize(3.5)
                line.set_markeredgewidth(0.5)
            if line.get_linestyle() != "None" and line.get_linewidth() > 1.0:
                line.set_linewidth(1.3)
        ax.tick_params(axis="both", labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.title.set_size(9)
        handles, labels = ax.get_legend_handles_labels()
        for h in handles:
            h.set_markersize(4)
            h.set_linewidth(1.3)
        ax.legend(handles, labels, frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def tpot_panels(panels, out, metric=lambda s: s["tpot_p50"], ylabel="median TPOT (ms)",
                load_label="concurrent agents", from_zero=False, calls=None, log_load=False):
    """Median TPOT (TTFT excluded) against the load, one panel per inference engine side by side
    (Megatron Inference left, vLLM right), on one y-axis so the engines compare directly.
    panels: [(title, runs)]. calls: [runs] per panel (e2e_levels) for a second row of
    mean-call-latency bars (call_bars). log_load: log-scale load axis."""
    rows = 2 if calls else 1
    fig, grid = plt.subplots(rows, len(panels), figsize=(7.16, 2.2 * rows), squeeze=False)
    axes = grid[0]
    for ax in axes[1:]:
        ax.sharey(axes[0])
    if calls:
        top = max(s["call_s"][0] for runs in calls for _, lv in runs for s in lv) * 1.5
        for ax, runs in zip(grid[1], calls):
            call_bars(ax, runs)
            ax.set_ylim(0, top)
    vals = [metric(s) for _, runs in panels for _, lv in runs for s in lv]
    for ax, (title, runs) in zip(axes, panels):
        vs_load(fig, ax, runs, metric, ylabel, xlabel=load_label)
        loads = sorted({s["agents"] for _, lv in runs for s in lv})
        if log_load:
            ax.set_xscale("log")
            ax.set_xlim(min(loads) / 1.15, max(loads) * 1.15)
            ticks = loads
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            ticks = [t for t in (12, 50, 100, 150, 200, 250, 300, 400) if t in loads] or loads
            ax.set_xlim(0, max(loads) * 1.05)
        ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=7)
        ax.set_title(title, fontsize=9)
        for line in ax.get_lines():
            if line.get_marker() not in (None, "", "None"):
                line.set_markersize(3.5)
                line.set_markeredgewidth(0.5)
            if line.get_linestyle() != "None" and line.get_linewidth() > 1.0:
                line.set_linewidth(1.3)
        ax.tick_params(axis="both", labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        handles, labels = ax.get_legend_handles_labels()
        for h in handles:
            h.set_markersize(4)
            h.set_linewidth(1.3)
        ax.legend(handles, labels, frameon=False, fontsize=7, loc="lower right")
    if from_zero:
        axes[0].set_ylim(0, max(vals) * 1.1)
        axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    else:
        axes[0].set_ylim(int(min(vals)) - 1, int(max(vals)) + 2)
        axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


DECODE_BREAKDOWN_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decode_breakdown",
                                    "ultra_pd_decode_breakdown.csv")
# Stack order, bottom to top; the communication the dispatchers differ in goes at the bottom.
DECODE_BREAKDOWN_GROUPS = [
    ("EP dispatch", ["EP dispatch"]),
    ("EP combine", ["EP combine"]),
    ("routed expert compute", ["Routed experts"]),
    ("rest of the step", ["Router", "Dense GEMMs", "Attention", "Mamba", "TP communication", "Other"]),
]
# Not in the paper: the rest of the step split into its parts. "Mamba" is the SSM kernels only (state
# update, conv1d, gated norm); a Mamba layer's projections are in the dense GEMMs and its TP
# collectives in TP communication.
DECODE_BREAKDOWN_GROUPS_DETAIL = DECODE_BREAKDOWN_GROUPS[:3] + [
    ("dense GEMMs", ["Dense GEMMs"]),
    ("TP communication", ["TP communication"]),
    ("Mamba SSM kernels", ["Mamba"]),
    ("attention", ["Attention"]),
    ("other", ["Router", "Other"]),
]
DECODE_BREAKDOWN_DETAIL_COLORS = ["#D55E00", "#E69F00", "#0072B2", "#56B4E9", "#CC79A7", "#009E73",
                                  "#F0E442", "#BBBBBB"]


# Panels of the decode-step breakdown: (title, CSV, [reference run, baseline run], batches drawn).
# Megatron Inference to 400 requests (its SWE sweep reaches 400 agents), vLLM to 250 (its SWE sweep
# ends at 250 agents).
DECODE_BREAKDOWN_PANELS = [
    ("Megatron Inference", DECODE_BREAKDOWN_CSV, ["nvl_hybrid", "DeepEP"], (100, 250, 400)),
    ("vLLM", DECODE_BREAKDOWN_CSV.replace(".csv", "_vllm.csv"), ["nvl_hybrid", "FlashInfer"], (100, 150, 250)),
]


def decode_breakdown(out, panels=DECODE_BREAKDOWN_PANELS, groups=DECODE_BREAKDOWN_GROUPS):
    """Kernel time per decode step (ms) on the decode GPUs, split into EP dispatch, EP combine,
    routed expert compute and the rest of the step (decode_step_breakdown.py --drop-shared-expert
    output), for static decode batches: nvl_hybrid (plain) and the engine's baseline (hatched) side by
    side at each batch size, one panel per inference engine."""
    from pssgplot.pssgplot import PALETTE

    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.4), sharey=True,
                             gridspec_kw={"width_ratios": [len(p[3]) for p in panels]})
    for ax, (title, csv_path, runs, keep) in zip(axes, panels):
        rows = list(csv.DictReader(open(csv_path)))
        batches = sorted({int(r["batch"]) for r in rows} & set(keep))
        by = {(r["run"], int(r["batch"])): r for r in rows}
        decode_breakdown_panel(ax, by, runs, batches, PALETTE, groups)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("kernel time per decode step (ms)", fontsize=8)
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.22)
    axes[0].legend(frameon=False, fontsize=7, ncol=4 if len(groups) > 4 else len(groups), loc="upper left", columnspacing=0.8, handlelength=1.2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def decode_breakdown_panel(ax, by, runs, batches, PALETTE, groups=DECODE_BREAKDOWN_GROUPS):
    """One engine's stacked bars: runs[0] plain, runs[1] hatched, at each batch size."""
    width = 0.38
    colors = ([PALETTE[0], "#E69F00", PALETTE[1], "#BBBBBB"] if groups is DECODE_BREAKDOWN_GROUPS
              else DECODE_BREAKDOWN_DETAIL_COLORS)
    for j, run in enumerate(runs):
        xs = [i + (j - 0.5) * width for i in range(len(batches))]
        bottom = [0.0] * len(batches)
        for (label, cats), color in zip(groups, colors):
            vals = [sum(float(by[(run, b)][c]) for c in cats) for b in batches]
            ax.bar(xs, vals, width, bottom=bottom, color=color, edgecolor="white", linewidth=0.4,
                   hatch="////" if j == 1 else None, label=label if j == 0 else None)
            bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(batches)), [str(b) for b in batches], fontsize=7)
    ax.set_xlabel(f"decode batch (requests); left: {runs[0]}, right: {runs[1]} (hatched)", fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def tput_vs_latency(runs, out):
    """Output tokens/s per GPU against the end-to-end latency of an LLM call (request to last
    token, TTFT included; per call, as AgentX's E2EL = TTFT + OSL x TPOT), median (left) and 90th
    percentile (right), over the calls that finish in minutes 1-10 of each level. Each point is
    labeled with its number of concurrent agents."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
    pts = [dict(dispatcher=name, agents=s["agents"], y=s["tok_s"] / GPUS,
                p50=lat[0], p90=lat[1])
           for name, dirs in runs for s in levels(dirs)
           if (lat := call_latency_pcts(dirs, s["agents"]))]
    df = pd.DataFrame(pts)
    dispatchers = [name for name, _ in runs]
    for ax, pct in zip(axes, ("p50", "p90")):
        LinePlot().plot(data=df, x=pct, y="y", hue="dispatcher", style="dispatcher", ax=ax,
                        hue_order=dispatchers, style_order=dispatchers, tight_layout=False,
                        xlabel=f"end-to-end latency of an LLM call, {'median' if pct == 'p50' else '90th percentile'} (s)",
                        ylabel="output tokens/s per GPU", title=None)
        plt.close(plt.gcf()) if plt.gcf() is not fig else None
        for (name, d), xy, va in zip(df.groupby("dispatcher", sort=False), ((0, 6), (0, -7)), ("bottom", "top")):
            for _, r in d.iterrows():
                ax.annotate(str(r.agents), (r[pct], r.y), textcoords="offset points", xytext=xy,
                            ha="center", va=va, fontsize=6, color="#404040")
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.legend(title=None, frameon=False, loc="lower right", fontsize=8)
    save(fig, out)


# AgentX's four views of an agentic run (InferenceX dashboard, agentic-traces scenario, P90):
# (key, x-axis label, value of a level), all against output tokens/s per GPU. Interactivity is
# 1 / P90 of the per-call decode TPOT (full-response ITL); E2E normalized interactivity is
# 1 / P90(E2EL / OSL); end-to-end latency (E2EL) and TTFT are per call.
AGENTX_VIEWS = (
    ("interactivity", "P90 interactivity (tok/s/user)", lambda s: 1000.0 / s["tpot_p90"]),
    ("e2e_norm", "P90 E2E normalized interactivity (tok/s/user)", lambda s: 1000.0 / s["e2e_ms_per_token_p90"]),
    ("e2el", "P90 end-to-end latency (s)", lambda s: s["lat90"]),
    ("ttft", "P90 time to first token (s)", lambda s: s["ttft_p90"] / 1000.0),
)


def window_calls(dirs, n, window=(60.0, 600.0)):
    """The calls of level wN (first run that has it) that finish in minutes 1-10, as level_stats."""
    for exp in dirs:
        paths = glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*", "shard-*", "calls.jsonl"))
        if not paths:
            continue
        recs = [json.loads(line) for p in paths for line in open(p) if line.strip()]
        ok = [r for r in recs if (r.get("tokens_out") or 0) > 0 and r.get("t_first") is not None]
        t0 = min(r["t_start"] for r in ok)
        return [r for r in ok if t0 + window[0] <= r["t_end"] <= t0 + window[1]]
    return []


def first_with(dirs, n, fn):
    for exp in dirs:
        if glob.glob(os.path.join(exp, "ramp", f"w{n}", "osb_*")):
            return fn(exp, n)
    return None


def matched_ttft_levels(ref_dirs, base_dirs):
    """MODEL, not a measurement: the reference dispatcher's levels if its TTFT matched the
    baseline's. Per level, each reference call's TTFT is replaced by the baseline's TTFT at the
    same quantile (decode time unchanged), and the throughput scales with the agents' turn time
    (TTFT + decoding + outside the call, turn_breakdown), as the agents run in a closed loop; the
    decode TPOT is assumed unchanged at the higher throughput (slightly optimistic)."""
    out = []
    for s in levels(ref_dirs):
        n = s["agents"]
        ref, base = window_calls(ref_dirs, n), window_calls(base_dirs, n)
        if not ref or not base:
            continue
        base_ttft = sorted(r["t_first"] - r["t_start"] for r in base)
        order = sorted(range(len(ref)), key=lambda i: ref[i]["t_first"] - ref[i]["t_start"])
        new_ttft = [0.0] * len(ref)
        for rank, i in enumerate(order):  # quantile matching
            new_ttft[i] = base_ttft[min(len(base_ttft) - 1, int(rank * len(base_ttft) / len(ref)))]
        lat = [r["t_end"] - r["t_first"] + t for r, t in zip(ref, new_ttft)]
        e2e = [1e3 * l / r["tokens_out"] for l, r in zip(lat, ref)]
        pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
        turn_ref = sum(first_with(ref_dirs, n, turn_breakdown))
        ttft_ref = first_with(ref_dirs, n, turn_breakdown)[0]
        ttft_base = first_with(base_dirs, n, turn_breakdown)[0]
        scale = turn_ref / (turn_ref - ttft_ref + ttft_base)
        out.append(dict(s, tok_s=s["tok_s"] * scale, lat90=pct(lat, 0.9), lat50=pct(lat, 0.5),
                        ttft_p90=1e3 * pct(new_ttft, 0.9), ttft_p50=1e3 * pct(new_ttft, 0.5),
                        e2e_ms_per_token=pct(e2e, 0.5), e2e_ms_per_token_p90=pct(e2e, 0.9),
                        e2e_tok_s_user=1000.0 / pct(e2e, 0.5), tput_scale=scale))
    return out


def swe_agentx_levels(dirs):
    """SWE ramp levels with the P90 call latency that agentx_views needs."""
    return [dict(s, lat90=call_latency_pcts(dirs, s["agents"])[1]) for s in levels(dirs)]


def steady_agentx_levels(dirs):
    """Steady-client levels (one per concurrency) with agentx_views' fields: per request that
    finishes in one of the level's measurement windows, P90 decode TPOT, end-to-end TPOT, latency
    and TTFT; throughput is the mean over the windows of output tokens/s."""
    out = []
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
    for d in dirs:
        windows = [json.loads(line) for line in open(os.path.join(d, "steady.jsonl"))]
        reqs = [json.loads(line) for line in open(os.path.join(d, "steady.requests.jsonl"))]
        for n in sorted({w["concurrency"] for w in windows}):
            ws = [w for w in windows if w["concurrency"] == n and w["output_tok_s"] > 0]
            done = [r for r in reqs if r.get("first_token") and r["output_tokens"] > 1
                    and any(w["window_t0"] <= r["end"] <= w["window_t1"] for w in ws)]
            if not done:
                continue
            out.append(dict(
                agents=n, tok_s=sum(w["output_tok_s"] for w in ws) / len(ws),
                tpot_p90=pct([1e3 * (r["end"] - r["first_token"]) / (r["output_tokens"] - 1) for r in done], 0.9),
                e2e_ms_per_token_p90=pct([1e3 * (r["end"] - r["start"]) / r["output_tokens"] for r in done], 0.9),
                lat90=pct([r["end"] - r["start"] for r in done], 0.9),
                ttft_p90=pct([1e3 * (r["first_token"] - r["start"]) for r in done], 0.9)))
    return out


def agentx_views(runs, out, mock=None, levels_of=swe_agentx_levels, load_label="agents", line_kw=None):
    """AgentX's four charts for one framework's SWE runs: output tokens/s per GPU against P90
    interactivity, P90 E2E normalized interactivity, P90 end-to-end latency and P90 TTFT, each
    point labeled with its number of concurrent agents."""
    rows = []
    for name, dirs in runs:
        for s in levels_of(dirs):
            rows.append(dict(dispatcher=name, agents=s["agents"], y=s["tok_s"] / GPUS,
                             **{key: f(s) for key, _, f in AGENTX_VIEWS}))
    # Lines join the levels in load order, not x order (TTFT is not monotonic in the load).
    df = pd.DataFrame(rows).sort_values("agents")
    dispatchers = [name for name, _ in runs]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))
    if mock is not None:  # agentx views of the modeled levels, in load order
        mock = sorted((dict(m, lat90=m["lat90"]) for m in mock), key=lambda m: m["agents"])
    for ax, (key, xlabel, f) in zip(axes.flat, AGENTX_VIEWS):
        LinePlot().plot(data=df, x=key, y="y", hue="dispatcher", style="dispatcher", ax=ax,
                        hue_order=dispatchers, style_order=dispatchers, tight_layout=False, sort=False,
                        **(line_kw or {}),
                        xlabel=xlabel, ylabel="output tokens/s per GPU")
        plt.close(plt.gcf()) if plt.gcf() is not fig else None
        # Load labels on the first dispatcher (above its points) and the last (below); the ones in
        # between would overlap.
        groups = dict(list(df.groupby("dispatcher", sort=False)))
        labeled = [(groups[dispatchers[0]], (0, 6), "bottom"), (groups[dispatchers[-1]], (0, -7), "top")]
        for d, xy, va in labeled:
            for _, r in d.iterrows():
                ax.annotate(str(r.agents), (r[key], r.y), textcoords="offset points", xytext=xy,
                            ha="center", va=va, fontsize=6, color="#404040")
        if mock is not None:
            ax.plot([f(m) for m in mock], [m["tok_s"] / GPUS for m in mock], color="#D62728",
                    linestyle=(0, (1.5, 1.5)), linewidth=1.6, marker="o", markersize=3,
                    label=f"{dispatchers[0]}, DeepEP's TTFT (model)", zorder=5)
        ax.set_ylim(0, None)
        # Interactivity: better to the right; latency and TTFT: better to the left.
        better_right = key in ("interactivity", "e2e_norm")
        ax.legend(title=None, frameon=False, loc="lower left" if better_right else "best", fontsize=7)
        ax.set_ylim(0, 1.12 * max(list(df.y) + ([m["tok_s"] / GPUS for m in mock] if mock is not None else [])))
        xs = list(df[key]) + ([f(m) for m in mock] if mock is not None else [])
        lo, hi = min(xs), max(xs)
        if lo > 0 and hi / lo > 10:  # e.g. a cold-start TTFT tail: log scale keeps the rest readable
            ax.set_xscale("log")
            ax.set_xlim(lo / 1.2, hi * 1.2)
            ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    save(fig, out)


# Per-call latency metrics against the load: (column title, y label, level_stats keys of the
# median and the 90th percentile).
LATENCY_VS_LOAD = (
    ("TTFT", "TTFT (ms)", ("ttft_p50", "ttft_p90")),
    ("TPOT (decode only)", "TPOT, excluding TTFT (ms)", ("tpot_p50", "tpot_p90")),
    ("end-to-end TPOT", "end-to-end TPOT (ms)", ("e2e_ms_per_token", "e2e_ms_per_token_p90")),
)


def latency_vs_load(runs, out, line_kw=None, log_tpot=False):
    """TTFT, decode-only TPOT and end-to-end TPOT (TTFT included) of the SWE runs against the
    number of concurrent agents, one line per dispatcher: medians (top row), 90th percentiles
    (bottom row)."""
    rows = [dict(dispatcher=name, agents=s["agents"], **{k: s[k] for _, _, ks in LATENCY_VS_LOAD for k in ks})
            for name, dirs in runs for s in levels(dirs)]
    df = pd.DataFrame(rows).sort_values("agents")
    dispatchers = [name for name, _ in runs]
    fig, axes = plt.subplots(2, len(LATENCY_VS_LOAD), figsize=(7.16, 4.6))
    for col, (title, ylabel, keys) in enumerate(LATENCY_VS_LOAD):
        for row, (key, pct) in enumerate(zip(keys, ("median", "90th percentile"))):
            ax = axes[row][col]
            LinePlot().plot(data=df, x="agents", y=key, hue="dispatcher", style="dispatcher", ax=ax,
                            hue_order=dispatchers, style_order=dispatchers, tight_layout=False,
                            **(line_kw or {}), xlabel="concurrent agents", ylabel=f"{ylabel}, {pct}" if col == 0 else ylabel,
                            title=f"{title}, {'p50' if row == 0 else 'p90'}")
            plt.close(plt.gcf()) if plt.gcf() is not fig else None
            ticks = sorted(a for a in df.agents.unique() if a != 25)  # 25 sits too close to 12
            ax.set_xticks(ticks, [str(a) for a in ticks], fontsize=7)
            if log_tpot and "TPOT" in title:
                # TPOT spans ~10-30 ms: log scale with explicit ticks (powers of ten would leave it
                # almost unlabeled); equal ratios are equal gaps.
                lo, hi = df[key].min(), df[key].max()
                ax.set_yscale("log")
                ax.set_ylim(lo / 1.08, hi * 1.08)
                yt = [t for t in (8, 10, 12, 15, 20, 25, 30, 40) if lo / 1.08 <= t <= hi * 1.08]
                ax.set_yticks(yt, [str(t) for t in yt])
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            else:
                ax.set_ylim(0, None)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
            if ax.get_legend():
                ax.get_legend().remove()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=len(labels),
               loc="upper center", bbox_to_anchor=(0.5, 1.04))
    save(fig, out)


def robustness(data, out):
    names = {"tok_s": "throughput", "lat50": "call latency p50", "lat90": "call latency p90",
             "tpot_p50": "TPOT p50", "ttft_p50": "TTFT p50"}
    rows = []
    for panel, ((_, ref_lv), (_, base_lv)) in data.items():
        (_, ref_dirs), (_, base_dirs) = PANELS[panel]
        ref = {s["agents"]: s for s in ref_lv}
        base = {s["agents"]: s for s in base_lv}
        for n in sorted(set(ref) & set(base)):
            h, b = dict(ref[n]), dict(base[n])
            h["lat50"], h["lat90"] = call_latency_pcts(ref_dirs, n)
            b["lat50"], b["lat90"] = call_latency_pcts(base_dirs, n)
            for key, label in names.items():
                f = h[key] / b[key] if key == "tok_s" else b[key] / h[key]
                rows.append(dict(panel=panel, agents=str(n), metric=label, factor=f))
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    for ax, panel in zip(axes, data):
        BarPlot().plot(data=df[df.panel == panel], x="agents", y="factor", hue="metric", ax=ax,
                       ylim=(0.7, 1.3), tight_layout=False, xlabel="concurrent agents",
                       ylabel="improvement ($\\times$)", title=panel)
        ax.axhline(1.0, color="black", linewidth=0.8, zorder=4)
        if ax.get_legend():
            ax.get_legend().remove()
    # One legend for both panels, above them; the handles are each metric's first bar, so they
    # carry the bars' hatches.
    handles = [c.patches[0] for c in axes[0].containers]
    fig.legend(handles, list(names.values()), frameon=False, fontsize=8, ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=200)  # preview
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", choices=["vllm_dispatch", "swe_overview", "swe_turns", "swe_paretos",
                                       "chat_paretos", "swe_tpot", "swe_call", "swe_call_cdf",
                                       "swe_isoload", "chat_isoload", "decode_breakdown",
                                       "decode_breakdown_detail", "decode_share"],
                    default=None,
                    help="write only this figure")
    args = ap.parse_args()
    if args.only == "swe_turns":
        with PlotEnvironment():
            runs = [(name, e2e_levels(dirs)) for name, dirs in PANELS["Megatron Inference"]]
            vllm = [(name.replace("vLLM + ", ""), e2e_levels(dirs)) for name, dirs in VLLM_DISPATCH]
            rows = [("Megatron Inference", runs, SWE_TURNS_XLIM, SWE_TURNS_SLOS),
                    ("vLLM", vllm, VLLM_TURNS_XLIM, VLLM_TURNS_SLOS)]
            title = SWE_TITLE.replace("  |  64 GB200", "\n64 GB200")
            swe_turns_overview(rows, os.path.join(args.out_dir, "pd_swe_turns.pdf"), title=title)
            swe_turns_ratio(rows, os.path.join(args.out_dir, "pd_swe_turns_ratio.pdf"), title=title)
            for name, lv in runs + vllm:
                for st in sorted(lv, key=lambda s: s["agents"]):
                    print(f"{name:10s} {st['agents']:4d} tok/s/GPU {st['tok_s'] / GPUS:6.1f} "
                          f"e2e x {st[XKEY]:5.1f} call {'/'.join(f'{v:.2f}' for v in st['call_s'])} "
                          f"turn {'/'.join(f'{v:.2f}' for v in st['turn_s'])}")
        return
    if args.only == "swe_paretos":
        with PlotEnvironment():
            vllm = [(name.replace("vLLM + ", ""), levels(dirs)) for name, dirs in VLLM_DISPATCH]
            panels = [("Megatron Inference", [(n, levels(d)) for n, d in PANELS["Megatron Inference"]],
                       SWE_PARETOS_XLIM["Megatron Inference"], SLOS),
                      ("vLLM", vllm, SWE_PARETOS_XLIM["vLLM"], VLLM_DISPATCH_SLOS)]
            swe_paretos(panels, os.path.join(args.out_dir, "pd_swe_paretos.pdf"))
            # The paper's version: latency (P90 TPOT) vs throughput, SLOs as horizontal lines.
            latency_tput([(p, runs, SWE_TPOT_SLOS[p]) for p, runs, _, _ in panels],
                         os.path.join(args.out_dir, "pd_swe_latency_tput.pdf"))
        return
    if args.only == "swe_tpot":
        with PlotEnvironment():
            panels = [("Megatron Inference", [(n, levels(d)) for n, d in PANELS["Megatron Inference"]]),
                      ("vLLM", [(n.replace("vLLM + ", ""), levels(d)) for n, d in VLLM_DISPATCH])]
            tpot_panels(panels, os.path.join(args.out_dir, "pd_swe_tpot.pdf"))
        return
    if args.only == "decode_breakdown":
        with PlotEnvironment():
            decode_breakdown(os.path.join(args.out_dir, "pd_decode_breakdown.pdf"))
        return
    if args.only == "decode_share":  # Figure 1
        with PlotEnvironment():
            decode_share(os.path.join(args.out_dir, "pd_swe_decode_share.pdf"))
        return
    if args.only == "decode_breakdown_detail":  # not in the paper: written next to the CSVs
        with PlotEnvironment():
            decode_breakdown(os.path.join(os.path.dirname(DECODE_BREAKDOWN_CSV), "pd_decode_breakdown_detail.pdf"),
                             groups=DECODE_BREAKDOWN_GROUPS_DETAIL)
        return
    if args.only == "swe_isoload":
        with PlotEnvironment():
            # Iso-load: mean LLM call latency (TTFT + decode) at SWE_CALL_LOADS, both engines. No TPOT
            # curves: per-token decode time alone leaves out the TTFT and queueing that differ
            # between the engines.
            pick = lambda lv: [s for s in lv if s["agents"] in SWE_CALL_LOADS]
            panels = [("Megatron Inference", [(n, pick(e2e_levels(d))) for n, d in PANELS["Megatron Inference"]]),
                      ("vLLM", [(n.replace("vLLM + ", ""), pick(e2e_levels(d))) for n, d in VLLM_DISPATCH])]
            call_bar_panels(panels, os.path.join(args.out_dir, "pd_swe_isoload.pdf"))
        return
    if args.only == "chat_isoload":
        with PlotEnvironment():
            # Iso-load, chat: median TPOT against concurrent requests (log), both engines.
            panels = [(panel, [(name.replace(" NVLink one-sided", ""),
                                [s for s in steady_overview_levels(dirs) if s["agents"] <= WC_MAX_LOAD])
                               for name, dirs in runs]) for panel, runs in WC_PANELS.items()]
            tpot_panels(panels, os.path.join(args.out_dir, "pd_chat_isoload.pdf"),
                        load_label="concurrent requests", log_load=True)
        return
    if args.only == "swe_call_cdf":
        with PlotEnvironment():
            rows = [("Megatron Inference", PANELS["Megatron Inference"]),
                    ("vLLM", [(n.replace("vLLM + ", ""), d) for n, d in VLLM_DISPATCH])]
            call_cdfs(rows, os.path.join(args.out_dir, "pd_swe_call_cdf.pdf"), SWE_CALL_LOADS)
        return
    if args.only == "swe_call":
        with PlotEnvironment():
            # Mean LLM call latency: request to last token (TTFT included, tool time excluded), calls
            # finished in minutes 1-10 of each level.
            panels = [("Megatron Inference", [(n, e2e_levels(d)) for n, d in PANELS["Megatron Inference"]]),
                      ("vLLM", [(n.replace("vLLM + ", ""), e2e_levels(d)) for n, d in VLLM_DISPATCH])]
            tpot_panels(panels, os.path.join(args.out_dir, "pd_swe_call.pdf"),
                        metric=lambda s: s["call_s"][0], ylabel="mean LLM call latency (s)", from_zero=True)
            for title, runs in panels:
                for n, lv in runs:
                    print(title, n, [(s["agents"], round(s["call_s"][0], 2)) for s in sorted(lv, key=lambda s: s["agents"])])
        return
    if args.only == "chat_paretos":
        with PlotEnvironment():
            panels = [(panel, [(name.replace(" NVLink one-sided", ""),
                                [s for s in steady_levels(dirs) if s["agents"] <= WC_MAX_LOAD])
                               for name, dirs in runs], WC_PARETOS_XLIM[panel], WC_PARETOS_SLOS[panel])
                      for panel, runs in WC_PANELS.items()]
            swe_paretos(panels, os.path.join(args.out_dir, "pd_chat_paretos.pdf"))
            latency_tput([(p, runs, CHAT_TPOT_SLOS[p]) for p, runs, _, _ in panels],
                         os.path.join(args.out_dir, "pd_chat_latency_tput.pdf"))
            agg = [(name, steady_levels(dirs)) for name, dirs in AGG_PANELS["Megatron Inference"]]
            latency_tput([("Megatron Inference", agg, AGG_TPOT_SLOS)],
                         os.path.join(args.out_dir, "agg_latency_tput.pdf"))
        return
    if args.only == "vllm_dispatch":
        with PlotEnvironment():
            vllm = {"vLLM": [(name, levels(dirs)) for name, dirs in VLLM_DISPATCH]}
            # Linear y, as the SWE Pareto (pd_swe_overview).
            tput = [s["tok_s"] / GPUS for _, lv in vllm["vLLM"] for s in lv]
            pareto(vllm, os.path.join(args.out_dir, "pd_swe_vllm_dispatch.pdf"), title=None,
                   xlim={"vLLM": VLLM_DISPATCH_XLIM}, ylim=(0, max(tput) * 1.08), yticks=None,
                   slos=VLLM_DISPATCH_SLOS, log_y=False, legend_loc="upper right")
        return
    data = {panel: [(name, levels(dirs)) for name, dirs in runs] for panel, runs in PANELS.items()}
    # The paper reports Megatron Inference only; the vLLM integration's runs stay listed above.
    paper = lambda d: {p: d[p] for p in PAPER_PANELS}
    with PlotEnvironment():
        # Figure 2: Megatron Inference only (vLLM has its own figure, VLLM_DISPATCH).
        swe_overview(data["Megatron Inference"], os.path.join(args.out_dir, "pd_swe_overview.pdf"),
                     XLIM["Megatron Inference"], YLIM, YTICKS, SLOS, title=SWE_TITLE)
        if args.only == "swe_overview":
            return
        # Megatron Inference's SWE runs: labeled Pareto, log and linear, and end-to-end TPOT and
        # throughput against the number of agents (not in the paper).
        pareto_overview(data["Megatron Inference"], os.path.join(args.out_dir, "pd_swe_pareto_e2e_loads.pdf"),
                          XLIM["Megatron Inference"], YLIM, YTICKS, (0, 150), SLOS)
        robustness(data, os.path.join(args.out_dir, "pd_swe_robustness.pdf"))
        agentx_views(PANELS["Megatron Inference"], os.path.join(args.out_dir, "pd_swe_agentx_views.pdf"))
        # Without the 64-request level: its first window is a cold start (P90 TTFT of 5-7 s).
        agentx_views(AGG_PANELS["Megatron Inference"], os.path.join(args.out_dir, "agg_reasoning_agentx_views.pdf"),
                     levels_of=lambda dirs: [s for s in steady_agentx_levels(dirs) if s["agents"] != 64],
                     load_label="requests")
        (_, ref_dirs), (_, base_dirs) = PANELS["Megatron Inference"]
        agentx_views(PANELS["Megatron Inference"], os.path.join(args.out_dir, "pd_swe_agentx_views_ttft_model.pdf"),
                     mock=matched_ttft_levels(ref_dirs, base_dirs))
        decode_share(os.path.join(args.out_dir, "pd_swe_decode_share.pdf"))
        agg = {panel: [(name, steady_levels(dirs)) for name, dirs in runs]
               for panel, runs in AGG_PANELS.items()}
        pareto(paper(agg), os.path.join(args.out_dir, "agg_reasoning_pareto_e2e.pdf"), title=AGG_TITLE,
               xlim=AGG_XLIM, ylim=AGG_YLIM, yticks=AGG_YTICKS, slos=AGG_SLOS)
        wc = {panel: [(name, steady_levels(dirs)) for name, dirs in runs]
              for panel, runs in WC_PANELS.items()}
        # Chat: the SWE figure's three panels, against concurrent requests (log scale: 256-4096).
        swe_overview([(name, [s for s in steady_overview_levels(dirs) if s["agents"] <= WC_MAX_LOAD])
                      for name, dirs in WC_PANELS["Megatron Inference"]],
                     os.path.join(args.out_dir, "pd_chat_overview.pdf"), WC_XLIM["Megatron Inference"],
                     None, None, WC_SLOS, title=WC_TITLE.replace("\n", "  |  "), log_load=True,
                     load_label="concurrent requests", log_tpot=True)


if __name__ == "__main__":
    main()
