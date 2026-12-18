"""Summarize what an nsys report actually captured: the capture window, kernel count and span,
the CUDA runtime calls (names and span), and the top kernels. For diagnosing traces that come
out nearly empty.

    python3 inference-bench/analysis/nsys_capture_window.py <trace.sqlite> [...]
"""

import sqlite3
import sys


def summarize(path):
    c = sqlite3.connect(path)
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    print(f"== {path}")
    if "TARGET_INFO_SESSION_START_TIME" in tables:
        print("   session start:", c.execute("select * from TARGET_INFO_SESSION_START_TIME").fetchall())
    for t in ("ANALYSIS_DETAILS",):
        if t in tables:
            cols = [r[1] for r in c.execute(f"pragma table_info({t})")]
            row = c.execute(f"select * from {t}").fetchone()
            print("  ", dict(zip(cols, row)) if row else "(empty)")
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        n, t0, t1 = c.execute("select count(*), min(start), max(end) from CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()
        print(f"   runtime calls: {n}, span {((t1 or 0) - (t0 or 0)) / 1e6:.1f} ms")
        for name, cnt in c.execute(
            "select s.value, count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId "
            "group by s.value order by 2 desc limit 8"
        ):
            print(f"      {cnt:6d} {name}")
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        n, t0, t1 = c.execute("select count(*), min(start), max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        print(f"   kernels: {n}, span {(t1 - t0) / 1e6:.1f} ms")
        graph = c.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId is not null").fetchone()[0]
        print(f"   kernels from CUDA graphs: {graph}")
        for name, cnt in c.execute(
            "select s.value, count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName "
            "group by s.value order by 2 desc limit 8"
        ):
            print(f"      {cnt:6d} {name[:70]}")
    else:
        print("   no kernel table")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
