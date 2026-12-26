#!/usr/bin/env python3
"""Aggregate raw stress-test curl outputs and write a JSON summary."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def main() -> int:
    stress_dir = Path(sys.argv[1])
    expected = int(sys.argv[2])
    concurrency = int(sys.argv[3])
    wall_ms = float(sys.argv[4])
    summary_path = Path(sys.argv[5])
    raw_files = sorted((stress_dir / "raw").glob("*.out"))
    statuses: Counter[str] = Counter()
    latencies_ms: list[float] = []
    errors = 0
    for path in raw_files:
        line = path.read_text().strip().splitlines()
        if not line:
            statuses["EMPTY"] += 1
            errors += 1
            continue
        parts = line[-1].split(",")
        code = parts[0].strip()
        statuses[code] += 1
        if code.startswith("ERR") or code == "000":
            errors += 1
        elif len(parts) > 1:
            try:
                latencies_ms.append(float(parts[1]) * 1000.0)
            except ValueError:
                pass
    total = sum(statuses.values())
    rate_limited = statuses.get("429", 0)
    server_errors = sum(v for k, v in statuses.items() if k.isdigit() and 500 <= int(k) <= 599)
    successful = sum(
        v for k, v in statuses.items() if k.isdigit() and 200 <= int(k) <= 299
    )
    ok = (
        (expected == 0 or total == expected)
        and errors == 0
        and server_errors == 0
        and successful + rate_limited == total
    )
    summary = {
        "ok": ok,
        "requests": expected,
        "completed": total,
        "concurrency": concurrency,
        "wall_ms": round(wall_ms, 1),
        "statuses": dict(statuses),
        "errors": errors,
        "server_errors": server_errors,
        "rate_limited": rate_limited,
        "latency_ms": {
            "min": round(min(latencies_ms), 2) if latencies_ms else 0.0,
            "p50": round(percentile(latencies_ms, 0.50), 2) if latencies_ms else 0.0,
            "p95": round(percentile(latencies_ms, 0.95), 2) if latencies_ms else 0.0,
            "max": round(max(latencies_ms), 2) if latencies_ms else 0.0,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
