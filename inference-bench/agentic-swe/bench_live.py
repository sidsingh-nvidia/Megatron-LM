#!/usr/bin/env python3
"""Minimal SWE-bench harness for live runs: captures per-request metrics and reports
full-run and steady-state throughput/interactivity. No trace recording.

Responses are streamed by default so each call records time to first token (TTFT),
true decode TPOT and inter-token latency (ITL); the agent still receives the full,
rebuilt response. --no-stream sends plain requests: TTFT/ITL are then unavailable and
TPOT falls back to end-to-end latency / output tokens (includes prefill and queueing).
Metric definitions and reports live in live_metrics.py.
"""

import argparse
import os
import sys
import time
from array import array
from threading import Lock, Thread

import litellm

import live_metrics

# Parse our flags before forwarding remaining args to minisweagent
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--bucket", type=int, default=300,
                  help="bucket width in seconds for temporal throughput table (default: 300)")
_pre.add_argument("--wandb-project", default="inference-bench",
                  help="wandb project name (default: inference-bench)")
_pre.add_argument("--wandb-run-name", default=None,
                  help="wandb run name (default: auto-generated)")
_pre.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True,
                  help="stream responses to measure TTFT, decode TPOT and ITL (default: on)")
_pre.add_argument("--calls-log", default=None,
                  help="append one JSON line per call to this file")
_pre.add_argument("--shard-child", action="store_true",
                  help="worker process of a multi-process run: only record calls (no wandb or reports)")
_our_args, _remaining = _pre.parse_known_args()
BUCKET_S = _our_args.bucket
STREAM = _our_args.stream
CHILD = _our_args.shard_child
sys.argv = [sys.argv[0]] + _remaining

_calls = []  # call records, see live_metrics
_run_start = time.monotonic()
_calls_log = open(_our_args.calls_log, "a", buffering=1) if _our_args.calls_log else None
_calls_log_lock = Lock()

if not CHILD:
    import wandb
    wandb.init(entity=os.environ.get("WANDB_ENTITY", "adlr"), project=_our_args.wandb_project,
               name=_our_args.wandb_run_name, config={"bucket_s": BUCKET_S, "stream": STREAM})
    live_metrics.define_wandb_metrics(wandb)

_orig_completion = litellm.completion


def _has_output(chunk):
    for choice in getattr(chunk, "choices", None) or []:
        delta = choice.delta
        if delta.content or getattr(delta, "reasoning_content", None) or delta.tool_calls:
            return True
    return False


def _timed_completion(*args, **kwargs):
    t0 = time.monotonic()
    t_first = None
    itl = array("f")  # gaps between successive output chunks, seconds
    if STREAM:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
        chunks = []
        t_prev = None
        for chunk in _orig_completion(*args, **kwargs):
            if _has_output(chunk):
                now = time.monotonic()
                if t_first is None:
                    t_first = now
                else:
                    itl.append(now - t_prev)
                t_prev = now
            chunks.append(chunk)
        t1 = time.monotonic()
        # Rebuild the non-streaming response so the agent sees the same object either way.
        response = litellm.stream_chunk_builder(chunks, messages=kwargs.get("messages"))
    else:
        response = _orig_completion(*args, **kwargs)
        t1 = time.monotonic()
    usage = getattr(response, "usage", None)
    tokens_in   = getattr(usage, "prompt_tokens", 0) or 0
    tokens_out  = getattr(usage, "completion_tokens", 0) or 0
    details     = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", None)
    if cached_tokens is None and isinstance(details, dict):
        cached_tokens = details.get("cached_tokens")
    cached_tokens = cached_tokens or 0
    call = {"t_start": t0, "t_end": t1, "tokens_in": tokens_in, "tokens_out": tokens_out,
            "cached_tokens": cached_tokens}
    if t_first is not None:
        call["t_first"] = t_first
        call["itl"] = itl
    _calls.append(call)
    if _calls_log:
        line = live_metrics.to_json(call)
        with _calls_log_lock:
            _calls_log.write(line + "\n")
    elapsed = t1 - _run_start
    extra = ""
    if t_first is not None:
        extra = f"  ttft={t_first-t0:.2f}s"
    tpot = live_metrics.tpot(call)
    if tpot is not None:
        extra += f"  tpot={tpot*1000:.1f}ms"
    print(f"[{elapsed:6.0f}s] call #{len(_calls):4d}  in={tokens_in:5d}  out={tokens_out:4d}  lat={t1-t0:.1f}s{extra}", flush=True)
    return response


litellm.completion = _timed_completion


def _wandb_logger():
    """Background thread: every BUCKET_S seconds log the last window to wandb."""
    while True:
        time.sleep(BUCKET_S)
        now = time.monotonic()
        t_lo = now - BUCKET_S
        all_calls = list(_calls)  # snapshot
        window = [c for c in all_calls if t_lo <= c["t_end"] <= now]
        if not window:
            continue
        log, text = live_metrics.window_report(window, all_calls, BUCKET_S, int(now - _run_start))
        wandb.log(log)
        print(text, flush=True)

if not CHILD:
    _logger = Thread(target=_wandb_logger, daemon=True)
    _logger.start()


from minisweagent.run.benchmarks.swebench import app

try:
    app(standalone_mode=True)
finally:
    if _calls_log:
        _calls_log.close()
    if not CHILD:  # a child's calls are reported by the parent
        if not _calls:
            wandb.finish()
            sys.exit(0)
        full = live_metrics.final_report(_calls, BUCKET_S, STREAM)
        # Log summary to wandb
        if full:
            wandb.summary.update({k: v for k, v in full.items() if v is not None})
        wandb.finish()
