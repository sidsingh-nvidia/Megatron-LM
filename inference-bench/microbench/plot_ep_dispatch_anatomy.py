"""Stacked per-MoE-layer time of dispatch + combine: DeepEP (measured in-kernel) vs ours (pending).

DeepEP components come from deepep_layer_timeline.py (every kernel of every layer stamped with
%globaltimer; kernel end = last warp of the last CTA; steady-state layers 2..15 of a 16-layer CUDA
graph; median over replays, then the median of the 4 ranks). Our rows are left empty until
ours_layer_timeline.py provides the same measured breakdown.

    python3 inference-bench/microbench/plot_ep_dispatch_anatomy.py [--split] [logs ...]
(--split: one row each for dispatch and combine, written to ep_dispatch_anatomy_split.png)
"""

import os
import re
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Gill Sans", "Gill Sans MT", "URW Gothic", "Open Sans", "DejaVu Sans"]

HERE = os.path.dirname(os.path.abspath(__file__))
# Okabe-Ito
COLORS = {
    "cross-rank barriers (+ in-flight store drain)": "#D55E00",
    "layout protocol (counts)": "#CC79A7",
    "issue loads / stores": "#0072B2",
    "copy / reduce epilogues": "#E69F00",
    "kernel boundaries": "#999999",
    "after-barrier tails": "#56B4E9",
    "routing pack (local kernel)": "#009E73",
    "CTA second wave (occupancy)": "#F0E442",
}
HATCHES = {
    "cross-rank barriers (+ in-flight store drain)": "//",
    "layout protocol (counts)": "xx",
    "issue loads / stores": "\\\\",
    "copy / reduce epilogues": "..",
    "kernel boundaries": "",
    "after-barrier tails": "--",
    "routing pack (local kernel)": "++",
    "CTA second wave (occupancy)": "oo",
}


def parse(path):
    """{(mode, backend, tokens): {segment: median over ranks}} from deepep_layer_timeline.py /
    ours_layer_timeline.py output."""
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"(instrumented|PLAIN \(uninstrumented\))(?: backend=(\w+))? tokens/rank=(\d+)", line)
        if m:
            cur = {}
            mode = "plain" if m.group(1).startswith("PLAIN") else "instr"
            out[(mode, m.group(2) or "deepep", int(m.group(3)))] = cur
            continue
        m = re.match(r"\s+(.+?)\s+((?:-?\d+\.\d+\s+){4})us\s*$", line)
        if m and cur is not None:
            cur[m.group(1).strip()] = statistics.median(float(v) for v in m.group(2).split())
    return out


def deepep_split(p):
    """(dispatch, combine) components. A kernel gap belongs to the operation whose kernel it
    leads into."""
    data_warps = p["D data warps (warp 0 of each CTA)"]
    dispatch = {
        "cross-rank barriers (+ in-flight store drain)": p["D prologue barrier"] + p["D end barrier"],
        "layout protocol (counts)": p["D work (max of notify, data warps)"] - data_warps,
        "issue loads / stores": data_warps,
        "copy / reduce epilogues": p["Dcopy copy"],
        "kernel boundaries": p["gap Creduce end -> next D start"] + p["gap D end -> Dcopy past PDL wait"],
        "after-barrier tails": p["D tail (after end barrier)"],
    }
    combine = {
        "cross-rank barriers (+ in-flight store drain)": p["C prologue barrier"] + p["C end barrier"],
        "issue loads / stores": p["C work"],
        "copy / reduce epilogues": p["Creduce reduce"],
        "kernel boundaries": p["gap Dcopy end -> C start"] + p["gap C end -> Creduce past PDL wait"],
        "after-barrier tails": p["C tail (after end barrier)"],
    }
    return dispatch, combine


def ours_split(p):
    dispatch = {
        "cross-rank barriers (+ in-flight store drain)": p["dispatch end barrier (-> last program exits)"],
        "layout protocol (counts)": META_PER_LAYER,
        "issue loads / stores": p["dispatch data (start -> last program's stores issued)"],
        "kernel boundaries": p["gap combine end -> next pack start"] + p["gap pack end -> dispatch start"],
        "routing pack (local kernel)": p["pack_routing"],
    }
    combine = {
        "cross-rank barriers (+ in-flight store drain)": p["combine start barrier (-> passed)"],
        "issue loads / stores": p["combine pull + reduce (-> last program exits)"],
        "kernel boundaries": p["gap dispatch end -> combine start"],
    }
    return dispatch, combine


def deepep_components(p):
    data_warps = p["D data warps (warp 0 of each CTA)"]
    return {
        "cross-rank barriers (+ in-flight store drain)": p["D prologue barrier"] + p["D end barrier"]
        + p["C prologue barrier"] + p["C end barrier"],
        "layout protocol (counts)": p["D work (max of notify, data warps)"] - data_warps,
        "issue loads / stores": data_warps + p["C work"],
        "copy / reduce epilogues": p["Dcopy copy"] + p["Creduce reduce"],
        "kernel boundaries": p["gap D end -> Dcopy past PDL wait"] + p["gap Dcopy end -> C start"]
        + p["gap C end -> Creduce past PDL wait"] + p["gap Creduce end -> next D start"],
        "after-barrier tails": p["D tail (after end barrier)"] + p["C tail (after end barrier)"],
    }


# The per-step metadata kernel runs in layer 1 only (outside the steady-state layers the
# timeline reports): one call costs 5.85 us (ep_dispatch_anatomy.py 'meta'), over 48 MoE layers.
META_PER_LAYER = 5.85 / 48


def ours_components(p):
    return {
        "cross-rank barriers (+ in-flight store drain)": p["dispatch end barrier (-> last program exits)"]
        + p["combine start barrier (-> passed)"],
        "layout protocol (counts)": META_PER_LAYER,
        "issue loads / stores": p["dispatch data (start -> last program's stores issued)"]
        + p["combine pull + reduce (-> last program exits)"],
        "copy / reduce epilogues": 0.0,
        "kernel boundaries": p["gap pack end -> dispatch start"] + p["gap dispatch end -> combine start"]
        + p["gap combine end -> next pack start"],
        "after-barrier tails": 0.0,
        "routing pack (local kernel)": p["pack_routing"],
    }


# FlashInfer: the combine kernel's PDL wait normally passes ~0.75 us after prepare-combine ends
# (measured at 8-128 tokens/GPU, one wave); beyond that, CTAs that could not be resident with the
# first wave (1 CTA/SM) start late.
FI_COMBINE_LAUNCH_GAP = 0.75


def flashinfer_components(p):
    pdl_gap = p["(combine PDL pass - prepare-combine end)"]
    waves = p.get("[combine CTAs starting after a CTA exited]", 0.0) > 0
    launch = min(pdl_gap, FI_COMBINE_LAUNCH_GAP) if waves else pdl_gap
    return {
        "cross-rank barriers (+ in-flight store drain)": p["dispatch end barrier (counts, flags, wait)"]
        + p["combine start barrier (incl. launch)"] - pdl_gap,
        "layout protocol (counts)": p["dispatch slot atomics (-> all CTAs)"] + p["sanitize (after dispatch end)"],
        "issue loads / stores": p["dispatch data issue (-> all CTAs)"] + p["combine pull + reduce"],
        "copy / reduce epilogues": p["prepare-combine copy (after sanitize)"],
        "kernel boundaries": p["prepare-dispatch kernel"] + p["gap -> dispatch past PDL wait"]
        + p["gap -> next prepare-dispatch past PDL wait"] + launch,
        "CTA second wave (occupancy)": pdl_gap - launch,
    }


def components(backend, p):
    if backend == "deepep":
        return deepep_components(p)
    if backend == "flashinfer":
        return flashinfer_components(p)
    return ours_components(p)


def main():
    split_view = "--split" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "--split"]
    paths = args or [os.path.join(HERE, "results", f) for f in
                     ("deepep_layers_v1.log", "ours_layers_v1.log", "fi_layers_v1.log", "fi_layers_v2.log")]
    runs = {}
    for path in paths:
        runs.update(parse(path))
    # Panels: token counts every backend was measured at.
    token_counts = sorted(set.intersection(*[{t for (m, b, t) in runs if m == "instr" and b == be}
                                              for be in ("deepep", "flashinfer", "agv", "a2a")]))
    groups = [("DeepEP", "deepep"), ("FlashInfer (as in vLLM)", "flashinfer"),
              ("ours: all-to-all", "a2a"), ("ours: multicast all-gather", "agv")]
    names, backends = [g[0] for g in groups], [g[1] for g in groups]
    if split_view:
        fig, axes = plt.subplots(1, len(token_counts), figsize=(6.0 * len(token_counts), 4.6), sharex=True)
        for ax, tokens in zip(axes, token_counts):
            yticks, ylabels = [], []
            for g, (name, backend) in enumerate(groups):
                instr = runs.get(("instr", backend, tokens))
                split = None
                if instr is not None and backend != "flashinfer":
                    split = deepep_split(instr) if backend == "deepep" else ours_split(instr)
                for j, op in enumerate(("dispatch", "combine")):
                    y = g * 2.6 + j
                    yticks.append(y)
                    ylabels.append(f"{name} | {op}" if j == 0 else op)
                    if split is None:
                        ax.text(0.5, y, "pending", va="center", fontsize=8, color="#777777", style="italic")
                        continue
                    comps = split[j]
                    left = 0.0
                    for comp in COLORS:
                        val = comps.get(comp, 0.0)
                        ax.barh(y, val, left=left, height=0.8, color=COLORS[comp], hatch=HATCHES[comp],
                                edgecolor="white", linewidth=0.6,
                                label=comp if (tokens == token_counts[0] and g == 0 and j == 0) else None)
                        if val >= 1.8:
                            ax.text(left + val / 2, y, f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
                        left += val
                    ax.text(left + 0.5, y, f"{left:.1f} µs", va="center", fontsize=8)
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels, fontsize=9)
            ax.set_ylim(yticks[-1] + 0.7, -0.7)
            ax.set_title(f"{tokens} tokens per GPU", fontsize=11)
            ax.set_xlabel("µs per MoE layer (measured in-kernel; probes add ~3 µs per layer)")
            ax.set_xlim(0, 30)
            ax.grid(axis="x", alpha=0.3)

    else:
        fig, axes = plt.subplots(1, len(token_counts), figsize=(5.8 * len(token_counts), 3.9), sharex=True)
        for ax, tokens in zip(axes, token_counts):
            for y, backend in enumerate(backends):
                instr = runs.get(("instr", backend, tokens))
                if instr is None:
                    ax.text(0.5, y, "pending", va="center", fontsize=8, color="#777777", style="italic")
                    continue
                comps = components(backend, instr)
                left = 0.0
                for comp in COLORS:
                    val = comps.get(comp, 0.0)
                    ax.barh(y, val, left=left, color=COLORS[comp], hatch=HATCHES[comp], edgecolor="white",
                            linewidth=0.6, label=comp if (tokens == token_counts[0] and y == 0) else None)
                    if val >= 2.0:
                        ax.text(left + val / 2, y, f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
                    left += val
                layer = next(v for k, v in instr.items() if k.startswith("layer ="))
                plain = runs.get(("plain", backend, tokens), {}).get("graph replay / layers")
                label = f"{layer:.1f} µs"
                if plain:
                    label += f"\n(uninstrumented {plain:.1f})"
                ax.text(left + 0.6, y, label, va="center", fontsize=8)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names)
            ax.set_ylim(len(names) - 0.4, -0.6)
            ax.set_title(f"{tokens} tokens per GPU", fontsize=11)
            ax.set_xlabel("µs per MoE layer (dispatch + combine)")
            ax.set_xlim(0, 62)
            ax.grid(axis="x", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.035))
    fig.suptitle("Nemotron 3 Ultra MoE | expert dispatch + combine | 4 GB200 GPUs (EP4), CUDA graphs",
                 fontsize=11)
    fig.text(0.5, 0.005, "Remote stores are posted: they complete during the following barrier. Our combine "
             "pulls (remote loads + reduce), so its loads complete inside 'issue loads / stores'.",
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    out = os.path.join(HERE, "results", "ep_dispatch_anatomy" + ("_split" if split_view else "") + ".png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("wrote", out)
    for tokens in token_counts:
        for name, backend in zip(names, backends):
            instr = runs.get(("instr", backend, tokens))
            if instr is None:
                continue
            comps = components(backend, instr)
            print(f"{tokens:4d} {name:28s} sum {sum(comps.values()):6.2f} | "
                  + " | ".join(f"{k} {v:.2f}" for k, v in comps.items() if v))

if __name__ == "__main__":
    main()
