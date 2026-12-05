"""CDF of prompt tokens per prefill step, one curve per agent level, from per-minute data.

The server only logs aggregates per 60 s window (step_mix.jsonl), so each point is one minute's
mean tokens per prefill step, not a single step. The drain after a level's harness stops is
dropped (same rule as plot_ramp_timeline.py).

    python3 inference-bench/analysis/plot_prefill_step_size_cdf.py <ramp dir> [<ramp dir> ...] --out <png>
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_ramp_timeline import level_rows  # noqa: E402

plt.rcParams["font.family"] = ["Gill Sans", "Gill Sans MT", "URW Gothic", "Open Sans", "DejaVu Sans"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ramps", nargs="+", help="ramp directories; a level found in several is labeled run #k")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    found = [(int(os.path.basename(d)[1:]), k, d) for k, ramp in enumerate(args.ramps, 1)
             for d in glob.glob(os.path.join(ramp, "w*"))
             if os.path.exists(os.path.join(d, "step_mix.jsonl"))]
    repeated = {a for a, _, _ in found if sum(b == a for b, _, _ in found) > 1}
    counts = sorted({a for a, _, _ in found})
    cmap = plt.get_cmap("viridis_r")
    shade = {a: cmap(0.12 + 0.88 * i / max(1, len(counts) - 1)) for i, a in enumerate(counts)}

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for agents, k, d in sorted(found):
        sizes = np.sort([r["prefill_tokens_per_step"] / 1e3
                         for r in level_rows(os.path.join(d, "step_mix.jsonl")) if r["prefill_steps"]])
        if not len(sizes):
            continue
        y = np.arange(1, len(sizes) + 1) / len(sizes)
        label = f"{agents} agents" + (f" (run #{k})" if agents in repeated else "") + \
            f", median {np.median(sizes):.1f}k, {len(sizes)} min"
        ax.step(np.r_[0, sizes], np.r_[0, y], where="post", color=shade[agents], linewidth=2,
                linestyle="--" if agents in repeated and k > 1 else "-", label=label)
    ax.axvline(8.192, color="#999999", linestyle=":", linewidth=1)
    ax.text(7.95, 0.45, "8,192-token\nstep budget", ha="right", va="center", fontsize=8, color="#666666")
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("prompt tokens per prefill step (k), per-minute mean")
    ax.set_ylabel("fraction of minutes")
    ax.grid(color="#e5e5e5")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", title="concurrent agents", title_fontsize=8)
    ax.set_title("Agentic SWE load, Ultra PD: prefill step size per level\n"
                 "Each point is one minute's mean (the server logs per-minute aggregates only)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
