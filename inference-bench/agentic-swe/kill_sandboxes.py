#!/usr/bin/env python3
"""Kill the OpenSandbox sandboxes whose ids are listed in a file (one per line).
Uses the same env vars as bench_live_opensandbox.py. Already-gone sandboxes are reported
and skipped."""

import sys
from concurrent.futures import ThreadPoolExecutor

from opensandbox.sync.manager import SandboxManagerSync

from opensandbox_env import _connection_config

ids = [line.strip() for line in open(sys.argv[1]) if line.strip()]
config = _connection_config()
manager = SandboxManagerSync.create(connection_config=config)


def kill(sandbox_id):
    try:
        manager.kill_sandbox(sandbox_id)
        return sandbox_id, "killed"
    except Exception as e:
        return sandbox_id, f"skipped ({type(e).__name__}: {str(e)[:80]})"


try:
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(kill, ids))
finally:
    manager.close()
    config.transport.close()

killed = sum(1 for _, r in results if r == "killed")
for sandbox_id, r in results:
    if r != "killed":
        print(sandbox_id, r)
print(f"{killed}/{len(ids)} killed")
