#!/usr/bin/env python3
"""Deterministic fuzz payload generator for the automated harness."""

from __future__ import annotations

import csv
import random
import sys
from datetime import date, timedelta
from io import StringIO
from pathlib import Path


def base_csv(seed: int) -> bytes:
    rng = random.Random(seed)
    start = date(2024, 1, 1)
    lines = ["date,A,B,C"]
    for i in range(60):
        d = (start + timedelta(days=i)).isoformat()
        vals = [f"{rng.uniform(-0.05, 0.06):.6f}" for _ in range(3)]
        lines.append(",".join([d, *vals]))
    return ("\n".join(lines) + "\n").encode()


def mutate(data: bytes, rng: random.Random, idx: int) -> bytes:
    choice = rng.randrange(18)
    if choice == 0:
        return data[: rng.randrange(0, max(1, len(data)))]  # random truncation
    if choice == 1:
        return b"\x00\x01\x02\xff" + data[rng.randrange(0, min(20, len(data))):]
    if choice == 2:
        return data.replace(b"A", b"A,A", 1)
    if choice == 3:
        return data.replace(b"date,A", b"date,,", 1)
    if choice == 4:
        return data.replace(b".", b",", 1)
    if choice == 5:
        return data.replace(b"\n", b";", 1)
    if choice == 6:
        pos = rng.randrange(0, len(data))
        return data[:pos] + b"\r" + data[pos:]
    if choice == 7:
        return data.replace(b"2024-01-05", b"not-a-date", 1)
    if choice == 8:
        return data.replace(b"2024-01-06", b"2024-01-01", 1)
    if choice == 9:
        return data.replace(b"0.", b"NaN,0.", 1)
    if choice == 10:
        return data.replace(b"0.", b"inf,0.", 1)
    if choice == 11:
        return data.replace(b"0.", b"-inf,0.", 1)
    if choice == 12:
        return data.replace(b"0.", b"abc,0.", 1)
    if choice == 13:
        return data.replace(b"0.", b"1e309,0.", 1)
    if choice == 14:
        return data + b"\n" + b",".join([b"x"] * rng.randrange(2, 10)) + b"\n"
    if choice == 15:
        return data.replace(b"0.", b"", 1)
    if choice == 16:
        return data.replace(b"A", b"$(touch /tmp/fuzz_pwned)", 1)
    if choice == 17:
        buf = StringIO()
        writer = csv.writer(buf)
        writer.writerow(["date", "=cmd|' /C calc'!A0", "<script>alert(1)</script>"])
        for i in range(60):
            d = (date(2024, 1, 1) + timedelta(days=i)).isoformat()
            row = [d, f"{rng.uniform(-0.01, 0.01):.6f}", f"{rng.uniform(-0.01, 0.01):.6f}"]
            writer.writerow(row)
        return buf.getvalue().encode()
    return data + bytes(rng.randrange(0, 256) for _ in range(rng.randrange(1, 12)))


def main() -> int:
    out = Path(sys.argv[1])
    cases = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1337
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    base = base_csv(seed)
    for i in range(1, cases + 1):
        payload = mutate(base, rng, i)
        (out / f"case_{i:02d}.csv").write_bytes(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
