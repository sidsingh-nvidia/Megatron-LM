"""Parent side of `bench_live_opensandbox.py --procs P`: one Python process can only run
one thread at a time, which caps how many streaming agents it can time accurately. The
parent starts P child processes, each running a disjoint share of the agents and tasks
and appending one JSON line per LLM call to <output>/shard-<i>/calls.jsonl. It follows
those files for the live bucket stats and wandb, and prints the merged final report.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

import live_metrics


def _strip(args, names, takes_value):
    """Remove every occurrence of the given options (and their values) from args."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        name = a.split("=", 1)[0]
        if name in names:
            skip = takes_value and "=" not in a
            continue
        out.append(a)
    return out


class _Follower:
    """Reads complete new lines appended to a file since the last call."""

    def __init__(self, path):
        self.path, self.offset, self.partial = path, 0, b""

    def read(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        self.offset += len(data)
        data = self.partial + data
        *lines, self.partial = data.split(b"\n")
        return [live_metrics.from_json(line) for line in lines if line.strip()]


def run_parent(script, procs, workers, launcher_args, rest):
    """launcher_args: our own flags to pass to every child (e.g. --duration); rest: the
    bench_live / mini-swe-agent args. Returns the exit code."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--bucket", type=int, default=300)
    p.add_argument("--wandb-project", default="inference-bench")
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    opts, _ = p.parse_known_args(rest)

    procs = min(procs, workers)
    base = _strip(rest, {"-w", "--workers", "-o", "--output", "--wandb-project", "--wandb-run-name"}, True)
    os.makedirs(opts.output, exist_ok=True)

    import wandb
    wandb.init(entity=os.environ.get("WANDB_ENTITY", "adlr"), project=opts.wandb_project, name=opts.wandb_run_name,
               config={"bucket_s": opts.bucket, "stream": opts.stream, "procs": procs, "workers": workers})
    live_metrics.define_wandb_metrics(wandb)

    children, followers = [], []
    for i in range(procs):
        share = workers // procs + (1 if i < workers % procs else 0)
        shard_dir = os.path.join(opts.output, f"shard-{i}")
        os.makedirs(shard_dir, exist_ok=True)
        calls_log = os.path.join(shard_dir, "calls.jsonl")
        if os.path.exists(calls_log):
            os.remove(calls_log)
        args = [sys.executable, script, *launcher_args, "--shard", f"{i}/{procs}",
                *base, "--workers", str(share), "-o", shard_dir,
                "--calls-log", calls_log, "--shard-child"]
        console = open(os.path.join(shard_dir, "console.log"), "w")
        # Own session: a terminal ^C reaches only the parent, which forwards it once.
        children.append(subprocess.Popen(args, stdout=console, stderr=subprocess.STDOUT,
                                         start_new_session=True))
        followers.append(_Follower(calls_log))
    print(f"[procs] started {procs} processes for {workers} agents; logs in {opts.output}/shard-*/console.log",
          flush=True)

    interrupts = 0

    def _forward(signum, frame):
        nonlocal interrupts
        interrupts += 1
        # SIGINT: children stop gracefully (--duration mode); a second ^C or SIGTERM makes
        # them kill their sandboxes and exit. Either way the parent still reports.
        sig = signal.SIGINT if signum == signal.SIGINT and interrupts == 1 else signal.SIGTERM
        print(f"[procs] forwarding {signal.Signals(sig).name} to children", flush=True)
        for child in children:
            if child.poll() is None:
                child.send_signal(sig)

    signal.signal(signal.SIGINT, _forward)
    signal.signal(signal.SIGTERM, _forward)

    calls = []
    start = time.monotonic()
    next_tick = start + opts.bucket
    while any(child.poll() is None for child in children):
        time.sleep(1)
        for f in followers:
            calls.extend(f.read())
        now = time.monotonic()
        if now >= next_tick:
            window = [c for c in calls if next_tick - opts.bucket <= c["t_end"] < next_tick]
            if window:
                log, text = live_metrics.window_report(window, calls, opts.bucket, int(next_tick - start))
                wandb.log(log)
                print(text, flush=True)
            next_tick += opts.bucket
    for f in followers:
        calls.extend(f.read())

    codes = [child.returncode for child in children]
    print(f"[procs] children exited with codes {codes}", flush=True)
    if calls:
        full = live_metrics.final_report(calls, opts.bucket, opts.stream)
        wandb.summary.update({k: v for k, v in full.items() if v is not None})
    wandb.finish()
    return max((abs(c) for c in codes), default=0)
