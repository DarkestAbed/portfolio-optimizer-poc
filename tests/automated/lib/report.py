#!/usr/bin/env python3
"""Build summary.json and report.md for a harness run."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def main() -> int:
    log_dir = Path(sys.argv[1])
    meta: dict[str, str] = {}
    meta_path = log_dir / "meta.txt"
    if meta_path.exists():
        for line in meta_path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()

    results: list[dict[str, str]] = []
    results_path = log_dir / "results.tsv"
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t", 4)
            while len(parts) < 5:
                parts.append("")
            results.append(
                {
                    "status": parts[0],
                    "id": parts[1],
                    "category": parts[2],
                    "name": parts[3],
                    "detail": parts[4],
                }
            )
    counts = Counter(r["status"] for r in results)
    stress = None
    stress_path = log_dir / "stress-summary.json"
    if stress_path.exists():
        try:
            stress = json.loads(stress_path.read_text())
        except json.JSONDecodeError:
            stress = None
    soak = None
    soak_path = log_dir / "soak-summary.json"
    if soak_path.exists():
        try:
            soak = json.loads(soak_path.read_text())
        except json.JSONDecodeError:
            soak = None
    fails = counts.get("FAIL", 0)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "log_dir": str(log_dir),
        "meta": meta,
        "counts": {
            "PASS": counts.get("PASS", 0),
            "FAIL": fails,
            "WARN": counts.get("WARN", 0),
            "SKIP": counts.get("SKIP", 0),
            "total": len(results),
        },
        "overall": "FAIL" if fails else "PASS",
        "results": results,
        "stress": stress,
        "soak": soak,
    }
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def esc(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")

    lines = [
        "# Automated Smoke Harness Report",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        f"- **Overall:** {'FAIL' if fails else 'PASS'} "
        f"(FAIL={fails}, WARN={counts.get('WARN', 0)}, "
        f"PASS={counts.get('PASS', 0)}, SKIP={counts.get('SKIP', 0)})",
        f"- **Mode:** {meta.get('mode', 'unknown')}",
        f"- **Base URL:** {meta.get('base_url', '')}",
        f"- **Image:** {meta.get('image', '')}",
        f"- **Dataset:** {meta.get('dataset', '')}",
        f"- **Log directory:** `{log_dir}`",
        "",
        "## Test results",
        "",
        "| Status | ID | Category | Name | Detail |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {esc(r['status'])} | {esc(r['id'])} | {esc(r['category'])} | "
            f"{esc(r['name'])} | {esc(r['detail'])} |"
        )
    lines += ["", "## Stress test", ""]
    if stress:
        lat = stress.get("latency_ms", {})
        lines += [
            f"- **OK:** {stress.get('ok')}",
            f"- **Requests:** {stress.get('completed')}/{stress.get('requests')} "
            f"(concurrency {stress.get('concurrency')})",
            f"- **Wall time:** {stress.get('wall_ms')} ms",
            f"- **Statuses:** `{json.dumps(stress.get('statuses', {}))}`",
            f"- **Errors:** {stress.get('errors')} | "
            f"**Server errors:** {stress.get('server_errors')} | "
            f"**Rate limited:** {stress.get('rate_limited')}",
            f"- **Latency ms:** min={lat.get('min')} p50={lat.get('p50')} "
            f"p95={lat.get('p95')} max={lat.get('max')}",
        ]
    else:
        lines.append("- Not run or no stress summary available.")
    lines += ["", "## Soak test", ""]
    if soak:
        lat = soak.get("latency_ms", {})
        lines += [
            f"- **OK:** {soak.get('ok')}",
            f"- **Completed requests:** {soak.get('completed')} "
            f"(concurrency {soak.get('concurrency')})",
            f"- **Wall time:** {soak.get('wall_ms')} ms",
            f"- **Statuses:** `{json.dumps(soak.get('statuses', {}))}`",
            f"- **Errors:** {soak.get('errors')} | "
            f"**Server errors:** {soak.get('server_errors')} | "
            f"**Rate limited:** {soak.get('rate_limited')}",
            f"- **Latency ms:** min={lat.get('min')} p50={lat.get('p50')} "
            f"p95={lat.get('p95')} max={lat.get('max')}",
        ]
    else:
        lines.append("- Not run or no soak summary available.")
    lines += ["", "## Cyber / adversarial findings (WARN/FAIL rows)", ""]
    flagged = [r for r in results if r["status"] in {"WARN", "FAIL"}]
    if flagged:
        for r in flagged:
            lines.append(
                f"- **{r['status']}** [{r['id']}] {r['category']}: {r['name']} — {r['detail']}"
            )
    else:
        lines.append("- None.")
    lines += [
        "",
        "## Post-mortem artifacts and commands",
        "",
        f"- Full results: `{log_dir}/results.tsv` and `{log_dir}/summary.json`",
        f"- Harness console log: `{log_dir}/harness.log`",
        f"- Responses/headers: `{log_dir}/responses/`",
        f"- Payloads: `{log_dir}/payloads/`",
        f"- Container logs (local mode): `{log_dir}/logs/api.log`",
        f"- Container inspect summary: `{log_dir}/logs/container-inspect.json`",
        f"- Stress raw outputs: `{log_dir}/stress/raw/`",
        f"- Soak raw outputs: `{log_dir}/soak/raw/` (summary: `{log_dir}/soak-summary.json`)",
        f"- Fuzz payloads/results: `{log_dir}/fuzz/`",
        f"- Post-mortem helper: `bash tests/automated/postmortem.sh {log_dir}`",
        "",
    ]
    (log_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(
        f"Overall: {summary['overall']} — PASS={counts.get('PASS', 0)} "
        f"FAIL={fails} WARN={counts.get('WARN', 0)} SKIP={counts.get('SKIP', 0)}"
    )
    print(f"Report: {log_dir}/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
