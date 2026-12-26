#!/usr/bin/env python3
"""Validate an optimize-portfolio JSON response against the CSV dataset (stdlib only)."""

from __future__ import annotations

import csv
import json
import math
import sys


def empirical_cvar(returns: list[list[float]], weights: list[float], alpha: float = 0.05) -> float:
    port = [sum(w * r for w, r in zip(weights, row, strict=True)) for row in returns]
    losses = sorted((-x for x in port), reverse=True)
    n = len(losses)
    a_t = alpha * n
    k = int(math.floor(a_t))
    frac = a_t - k
    if k >= n:
        return sum(losses) / n
    if frac <= 1e-12:
        return sum(losses[:k]) / k
    return (sum(losses[:k]) + frac * losses[k]) / a_t


def main() -> int:
    if len(sys.argv) != 6:
        print(
            "usage: check_portfolio.py CSV JSON RISK MAX_WEIGHT EXPECTED_FALLBACK(none|any|reason)",
            file=sys.stderr,
        )
        return 2
    csv_path, json_path, risk_s, max_w_s, expected_fallback = sys.argv[1:]
    risk = float(risk_s)
    max_weight = float(max_w_s)

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    tickers = [c.strip() for c in rows[0][1:]]
    data: list[list[float]] = []
    for row in rows[1:]:
        cells = [c.strip() for c in row[1:]]
        if not any(cells):
            continue
        data.append([float(c) for c in cells])

    body = json.load(open(json_path, encoding="utf-8"))
    if not isinstance(body, dict) or "optimal_portfolio" not in body:
        raise AssertionError("missing optimal_portfolio")
    portfolio = body["optimal_portfolio"]
    if not isinstance(portfolio, dict):
        raise AssertionError("optimal_portfolio is not an object")
    if list(portfolio) != tickers:
        raise AssertionError(f"ticker order/set mismatch: got {list(portfolio)[:4]}...")
    weights = [float(v) for v in portfolio.values()]
    if len(weights) != len(tickers):
        raise AssertionError("weight count mismatch")
    if not all(math.isfinite(w) for w in weights):
        raise AssertionError("non-finite weight")
    total = sum(weights)
    if abs(total - 1.0) > 1e-6:
        raise AssertionError(f"weights sum to {total}")
    if any(w < -1e-6 or w > max_weight + 1e-6 for w in weights):
        raise AssertionError("weight outside [0, max_weight]")
    cvar = empirical_cvar(data, weights, 0.05)
    if cvar > risk + 1e-6:
        raise AssertionError(f"CVaR95 {cvar} exceeds risk_level {risk}")

    fallback = body.get("fallback")
    if expected_fallback == "none":
        if fallback is not None:
            raise AssertionError(f"unexpected fallback: {fallback}")
    elif expected_fallback != "any":
        if not isinstance(fallback, dict) or fallback.get("reason") != expected_fallback:
            raise AssertionError(f"expected fallback {expected_fallback}, got {fallback}")

    print(
        json.dumps(
            {
                "ok": True,
                "n_assets": len(tickers),
                "n_obs": len(data),
                "sum": total,
                "cvar95": cvar,
                "max_weight_observed": max(weights),
                "fallback": fallback.get("reason") if isinstance(fallback, dict) else None,
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
