"""Prefix-affinity probe for a P/D deployment: does the router send each conversation's next turn
to the prefill instance that already caches its prefix?

Runs C multi-turn conversations, interleaved turn by turn (turn 1 of every conversation, then
turn 2, ...), one request at a time. Turn t sends the whole conversation so far plus a new user
message, so every turn after the first shares a long prefix with the previous one. Around each
request it reads every prefill instance's /metrics (vllm:prompt_tokens_total and
vllm:prefix_cache_hits_total / queries_total) and attributes the request to the instance whose
prompt-token count grew, with that instance's prefix-cache hits for it.

A cache-aware router keeps a conversation on one instance after turn 1 and its later turns hit
most of their prompt; a router blind to the cache spreads them, and turns that land elsewhere
recompute everything.

    python3 inference-bench/server/prefix_probe.py --server http://host:5000 --exp-dir <exp dir>
"""

import argparse
import glob
import json
import os
import random
import re
import time
import urllib.request

WORDS = (
    "agent tool shell patch repository function module request token cache prefix decode "
    "prefill kernel layer expert router latency throughput memory block state commit branch "
    "test failure trace compile build merge review buffer stream schedule batch"
).split()


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode()


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def counters(instance):
    """{metric: value} of the prompt and prefix-cache counters, summed over label sets."""
    out = {}
    for line in get(f"http://{instance}/metrics").splitlines():
        m = re.match(
            r"^(vllm:(?:prompt_tokens_total|prefix_cache_hits_total|prefix_cache_queries_total))"
            r"(?:\{[^}]*\})? ([0-9.eE+-]+)$",
            line,
        )
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def text(rng, words):
    return " ".join(rng.choice(WORDS) for _ in range(words))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--exp-dir", required=True, help="has pd_hosts/prefill_<instance>_0 files (instance heads)")
    ap.add_argument("--port", type=int, default=8000, help="instance port")
    ap.add_argument("--conversations", type=int, default=5,
                    help="odd, so a round-robin router over 2 instances cannot keep affinity by accident")
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--first-words", type=int, default=6000, help="words in turn 1's prompt")
    ap.add_argument("--turn-words", type=int, default=1500, help="words each later turn adds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prefills = sorted(
        f"{open(f).read().strip()}:{args.port}"
        for f in glob.glob(os.path.join(args.exp_dir, "pd_hosts", "prefill_*_0"))
    )
    model = json.loads(get(f"{args.server}/v1/models"))["data"][0]["id"]
    print(f"prefill instances: {prefills}; model {model}", flush=True)

    rngs = [random.Random(1000 + c) for c in range(args.conversations)]
    convs = [f"Conversation {c}. " + text(rngs[c], args.first_words) for c in range(args.conversations)]
    records = []
    for turn in range(args.turns):
        for c in range(args.conversations):
            if turn:
                convs[c] += f"\nTurn {turn}. " + text(rngs[c], args.turn_words)
            before = {p: counters(p) for p in prefills}
            t0 = time.time()
            resp = post(f"{args.server}/v1/completions", {
                "model": model, "prompt": convs[c], "max_tokens": 8, "temperature": 0,
            })
            latency = time.time() - t0
            time.sleep(1.0)  # let the instances' counters settle
            after = {p: counters(p) for p in prefills}
            grew = {
                p: {k: after[p].get(k, 0) - before[p].get(k, 0) for k in after[p]}
                for p in prefills
            }
            served = [p for p in prefills if grew[p].get("vllm:prompt_tokens_total", 0) > 0]
            inst = served[0] if len(served) == 1 else ("+".join(served) or "?")
            d = grew[served[0]] if len(served) == 1 else {}
            rec = dict(
                conversation=c, turn=turn, instance=inst, latency_s=round(latency, 3),
                prompt_tokens=resp.get("usage", {}).get("prompt_tokens"),
                prefill_prompt_tokens=d.get("vllm:prompt_tokens_total"),
                prefix_queries=d.get("vllm:prefix_cache_queries_total"),
                prefix_hits=d.get("vllm:prefix_cache_hits_total"),
            )
            records.append(rec)
            hit = (rec["prefix_hits"] or 0) / max(rec["prefix_queries"] or 1, 1)
            print(f"conv {c} turn {turn}: {inst}  prompt {rec['prompt_tokens']}  "
                  f"hits {rec['prefix_hits']}/{rec['prefix_queries']} ({hit:.0%})  "
                  f"{latency:.2f}s", flush=True)

    with open(args.out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    # Summary: later turns that stayed on the conversation's previous instance, and their hit rate.
    stayed = total = 0
    hits = queries = 0
    last = {}
    for rec in records:
        if rec["turn"] > 0:
            total += 1
            stayed += rec["instance"] == last.get(rec["conversation"])
            hits += rec["prefix_hits"] or 0
            queries += rec["prefix_queries"] or 0
        last[rec["conversation"]] = rec["instance"]
    print(f"later turns on the previous turn's instance: {stayed}/{total}; "
          f"their prefix-cache hit rate {hits / max(queries, 1):.0%}", flush=True)


if __name__ == "__main__":
    main()
