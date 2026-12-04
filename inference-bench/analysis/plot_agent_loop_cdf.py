"""CDFs of an agent's tool time and server time, per agent level, from the harness trajectories.

Every message in an agent's <instance>.traj.json carries a timestamp: an assistant message when
the model's reply arrived, a tool message when the tool finished. So
    tool time   = tool message - the assistant message before it
    server time = assistant message - the tool message before it (request sent to reply received)

    python3 inference-bench/analysis/plot_agent_loop_cdf.py <level dir> [<level dir> ...] --out <png>
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.family"] = ["Gill Sans", "Gill Sans MT", "URW Gothic", "Open Sans", "DejaVu Sans"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
STYLES = ["-", "--", "-.", ":"]


def loop_times(level_dir):
    tool, server = [], []
    for f in glob.glob(os.path.join(level_dir, "osb_*", "shard-*", "*", "*.traj.json")):
        try:
            messages = json.load(open(f))["messages"]
        except (OSError, ValueError, KeyError):
            continue
        prev = None
        for m in messages:
            ts = (m.get("extra") or {}).get("timestamp")
            if ts is None:
                continue
            if prev and m["role"] == "tool" and prev[0] == "assistant":
                tool.append(ts - prev[1])
            elif prev and m["role"] == "assistant" and prev[0] == "tool":
                server.append(ts - prev[1])
            prev = (m["role"], ts)
    return np.sort(tool), np.sort(server)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("levels", nargs="+", help="level directories (w<agents>)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for i, d in enumerate(args.levels):
        agents = os.path.basename(os.path.normpath(d))[1:]
        for ax, times in zip(axes, loop_times(d)):
            y = np.arange(1, len(times) + 1) / len(times)
            ax.plot(times, y, color=COLORS[i % len(COLORS)], linestyle=STYLES[i % len(STYLES)],
                    linewidth=2, label=f"{agents} agents (median {np.median(times):.2f} s, "
                    f"mean {times.mean():.2f} s, n={len(times):,})")
    titles = ["Tool time: model reply received → tool finished",
              "Server time: tool finished → next model reply received"]
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")
        ax.set_xlabel("seconds (log scale)")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(color="#e5e5e5", which="both")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("fraction of agent turns")
    axes[0].set_ylim(0, 1)
    fig.suptitle("Agentic SWE load, Ultra PD: where an agent's loop time goes", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
