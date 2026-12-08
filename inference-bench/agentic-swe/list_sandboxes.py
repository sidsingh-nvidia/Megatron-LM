#!/usr/bin/env python3
"""List sandboxes on the OpenSandbox instance (read-only). Uses the same env vars as
bench_live_opensandbox.py. Pass --all to include terminated sandboxes."""

import sys
from datetime import datetime, timezone

from opensandbox.models.sandboxes import SandboxFilter
from opensandbox.sync.manager import SandboxManagerSync

from opensandbox_env import _connection_config

show_all = "--all" in sys.argv
config = _connection_config()
manager = SandboxManagerSync.create(connection_config=config)
now = datetime.now(timezone.utc)
infos, page = [], 1
try:
    while True:
        result = manager.list_sandbox_infos(SandboxFilter(page=page, page_size=100))
        infos += result.sandbox_infos
        if not result.pagination.has_next_page:
            break
        page += 1
finally:
    manager.close()
    config.transport.close()

if not show_all:
    infos = [i for i in infos if i.status.state.lower() not in ("terminated", "deleted", "failed")]
print(f"{len(infos)} sandboxes" + ("" if show_all else " (excluding terminated)"))
for i in sorted(infos, key=lambda i: i.created_at):
    created = i.created_at if i.created_at.tzinfo else i.created_at.replace(tzinfo=timezone.utc)
    age = int((now - created).total_seconds() // 60)
    image = i.image.image if i.image else i.snapshot_id
    print(f"{i.id}  {i.status.state:<12} age={age:>4}m  {image}")
