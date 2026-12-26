#!/usr/bin/env python3
"""Generate adversarial/functional CSV payloads for the harness."""

from __future__ import annotations

import csv
import sys
from datetime import date, timedelta
from pathlib import Path


def dates(n: int = 60) -> list[str]:
    start = date(2024, 1, 1)
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


def write(name: str, header: list[str], rows: list[list[str]], out: Path) -> None:
    with open(out / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def base_rows(n: int = 60) -> list[list[str]]:
    rows = []
    for i, d in enumerate(dates(n)):
        a = 0.01 if i % 3 else -0.02
        b = -0.005 if i % 2 else 0.012
        c = 0.003 if i % 4 else -0.008
        rows.append([d, f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"])
    return rows


def main() -> int:
    out = Path(sys.argv[1])
    marker = sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)

    (out / "empty.csv").write_bytes(b"")
    write("header_only.csv", ["date", "A", "B"], [], out)
    (out / "invalid_utf8.csv").write_bytes(b"date,A,B\n2024-01-01,\xff,0.2\n")
    write(
        "ragged_extra.csv",
        ["date", "A", "B"],
        [["2024-01-01", "0.1", "0.2", "0.3"], ["2024-01-02", "0.1", "0.2"]],
        out,
    )

    valid = base_rows(60)
    incomplete = [row[:] for row in valid]
    incomplete[10][2] = ""
    write("incomplete.csv", ["date", "A", "B", "C"], incomplete, out)

    nonnumeric = [row[:] for row in valid]
    nonnumeric[10][2] = "abc"
    write("nonnumeric.csv", ["date", "A", "B", "C"], nonnumeric, out)

    for label, literal in (("nan", "NaN"), ("inf", "inf"), ("ninf", "-inf")):
        rows = [row[:] for row in valid]
        rows[10][2] = literal
        write(f"nonfinite_{label}.csv", ["date", "A", "B", "C"], rows, out)

    write("duplicate_ticker.csv", ["date", "A", "A"], [[r[0], r[1], r[2]] for r in valid], out)

    bad_date = [row[:] for row in valid]
    bad_date[10][0] = "not-a-date"
    write("bad_date.csv", ["date", "A", "B", "C"], bad_date, out)

    dup_date = [row[:] for row in valid]
    dup_date[10][0] = dup_date[0][0]
    write("duplicate_date.csv", ["date", "A", "B", "C"], dup_date, out)

    quoted_rows = []
    for i, d in enumerate(dates(60)):
        a = 0.01 if i % 2 == 0 else -0.015
        b = -0.01 if i % 2 == 0 else 0.02
        quoted_rows.append([d, f"{a:.6f}", f"{b:.6f}"])
    write("quoted_unicode.csv", ["date", "A, Inc", "Café"], quoted_rows, out)

    injection_tickers = [
        f"$(touch {marker})",
        "=cmd|' /C calc'!A0",
        "<script>alert(1)</script>",
        "semi;colon",
        "backtick`id`",
    ]
    injection_rows = []
    for i, d in enumerate(dates(60)):
        injection_rows.append(
            [d]
            + [f"{((i + j) % 5 - 2) * 0.004:.6f}" for j in range(len(injection_tickers))]
        )
    write("injection.csv", ["date", *injection_tickers], injection_rows, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
