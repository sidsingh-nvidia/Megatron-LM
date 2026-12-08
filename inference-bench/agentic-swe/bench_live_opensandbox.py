#!/usr/bin/env python3
"""Run bench_live.py with task environments in OpenSandbox instead of local singularity.

All bench_live.py / mini-swe-agent arguments pass through unchanged; do not pass
--environment-class. See README.md ("Running on OpenSandbox").

--duration T (e.g. 3600, 90m, 2h) switches to fixed-duration mode: --workers agents run
continuously, cycling through the selected tasks (repeats allowed), until T elapses.
After T no new LLM calls or commands start; agents stop, metrics print, and the job
exits. If it hasn't exited --grace seconds after T, sandboxes are killed and the
process exits without the final summary.

--procs P spreads the agents over P processes (see multiproc.py); use it when one
process can't keep up with the streams (it can only use one CPU core).
"""

import argparse
import itertools
import os
import runpy
import signal
import sys
import threading
import time
from collections import Counter


def _parse_duration(value: str) -> float:
    units = {"s": 1, "m": 60, "h": 3600}
    if value[-1] in units:
        return float(value[:-1]) * units[value[-1]]
    return float(value)


_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--duration", type=_parse_duration, default=None)
_pre.add_argument("--grace", type=float, default=300)
_pre.add_argument("--procs", type=int, default=1)
_pre.add_argument("--shard", default=None, help="internal: i/P, set by the --procs parent")
_args, _rest = _pre.parse_known_args()
_workers_pre = argparse.ArgumentParser(add_help=False)
_workers_pre.add_argument("-w", "--workers", type=int, default=1)
WORKERS = _workers_pre.parse_known_args(_rest)[0].workers

if _args.procs > 1:
    import multiproc
    launcher_args = []
    if _args.duration is not None:
        launcher_args += ["--duration", str(_args.duration), "--grace", str(_args.grace)]
    sys.exit(multiproc.run_parent(os.path.abspath(__file__), _args.procs, WORKERS, launcher_args, _rest))

sys.argv = [sys.argv[0]] + _rest

from minisweagent.exceptions import InterruptAgentFlow
from minisweagent.run.benchmarks import swebench

import opensandbox_env
from opensandbox_env import OpenSandboxEnvironment

ENV_CLASS = f"{OpenSandboxEnvironment.__module__}.{OpenSandboxEnvironment.__name__}"


class DurationReached(InterruptAgentFlow):
    """Raised inside an agent once the run duration has elapsed."""


_stop = threading.Event()


def _check_stop():
    if _stop.is_set():
        raise DurationReached({"role": "exit", "content": "DurationReached",
                               "extra": {"exit_status": "DurationReached", "submission": ""}})


_orig_get_sb_environment = swebench.get_sb_environment
_orig_process_instance = swebench.process_instance
_orig_filter_instances = swebench.filter_instances


def _selected_instances(*args, **kwargs):
    instances = _orig_filter_instances(*args, **kwargs)
    if _args.shard:  # child of a --procs run: take a disjoint share of the tasks
        i, n = map(int, _args.shard.split("/"))
        instances = instances[i::n]
    return instances
_orig_get_model = swebench.get_model
_task_env = threading.local()


def _get_sb_environment(config: dict, instance: dict):
    # swebench.py only injects the task image for its built-in environment classes.
    config = {**config, "environment": {**config.get("environment", {}),
                                        "environment_class": ENV_CLASS,
                                        "image": swebench.get_swebench_docker_image_name(instance)}}
    _task_env.env = env = _orig_get_sb_environment(config, instance)
    if _args.duration is not None:
        execute = env.execute

        def _execute(*a, **k):
            _check_stop()
            return execute(*a, **k)

        env.execute = _execute
    return env


def _get_model(*args, **kwargs):
    model = _orig_get_model(*args, **kwargs)
    query = model.query

    def _query(*a, **k):
        _check_stop()
        return query(*a, **k)

    model.query = _query
    return model


def _run_one(instance: dict, *args, **kwargs):
    # swebench.py never cleans up environments; kill the sandbox as soon as the task ends.
    _task_env.env = None
    try:
        return _orig_process_instance(instance, *args, **kwargs)
    finally:
        if _task_env.env is not None:
            _task_env.env.cleanup()
            _task_env.env = None


# --- fixed-duration mode -------------------------------------------------------------

_pool_lock = threading.Lock()
_pool: itertools.cycle | None = None
_repeats: Counter = Counter()
_deadline_started = threading.Event()


def _filter_instances(*args, **kwargs):
    global _pool
    instances = _selected_instances(*args, **kwargs)
    if not instances:
        return instances
    _pool = itertools.cycle(instances)
    # main() submits one future per returned instance; each slot loops until the deadline.
    return [{"instance_id": f"slot-{i:03d}", "_slot": True} for i in range(WORKERS)]


def _next_instance() -> dict:
    with _pool_lock:
        instance = next(_pool)
        _repeats[instance["instance_id"]] += 1
        rep = _repeats[instance["instance_id"]]
    # Unique id per run so output files don't collide; keep the original task image.
    return {**instance,
            "image_name": swebench.get_swebench_docker_image_name(instance),
            "instance_id": f"{instance['instance_id']}__r{rep}"}


def _deadline_watchdog():
    time.sleep(_args.duration)
    _stop.set()
    print(f"[duration] {_args.duration:.0f}s reached; stopping agents", flush=True)
    time.sleep(_args.grace)
    print(f"[duration] still running {_args.grace:.0f}s after deadline; killing sandboxes and exiting",
          flush=True)
    opensandbox_env._destroy_all()
    os._exit(1)


def _process_instance(instance: dict, *args, **kwargs):
    if not instance.get("_slot"):
        return _run_one(instance, *args, **kwargs)
    with _pool_lock:
        if not _deadline_started.is_set():
            _deadline_started.set()
            threading.Thread(target=_deadline_watchdog, daemon=True).start()
    while not _stop.is_set():
        _run_one(_next_instance(), *args, **kwargs)


def _sigint(signum, frame):
    # First ^C ends the run early but cleanly (metrics still print); second exits hard.
    if _stop.is_set():
        signal.default_int_handler(signum, frame)
    _stop.set()
    print("[duration] interrupted; stopping agents (^C again to force)", flush=True)


def _sigterm(signum, frame):
    # Python skips atexit on SIGTERM, which would leave every running sandbox behind.
    print("[sigterm] killing sandboxes and exiting", flush=True)
    opensandbox_env._destroy_all()
    os._exit(128 + signum)


signal.signal(signal.SIGTERM, _sigterm)
swebench.get_sb_environment = _get_sb_environment
if _args.duration is not None:
    signal.signal(signal.SIGINT, _sigint)
    swebench.get_model = _get_model
    swebench.filter_instances = _filter_instances
    swebench.process_instance = _process_instance
else:
    swebench.filter_instances = _selected_instances
    swebench.process_instance = _run_one

here = os.path.dirname(os.path.abspath(__file__))
sys.argv[0] = os.path.join(here, "bench_live.py")
runpy.run_path(sys.argv[0], run_name="__main__")
