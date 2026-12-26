#!/usr/bin/env bash
# Read-only post-mortem helper for an automated harness run.
set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_ROOT="$SCRIPT_DIR/logs"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 [run-log-dir]"
  echo "Defaults to the latest directory under tests/automated/logs/."
  exit 0
fi

RUN_DIR="${1:-}"
if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$(ls -1dt "$LOG_ROOT"/run-* 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
  echo "No harness run directory found under $LOG_ROOT" >&2
  exit 1
fi

echo "=== Harness post-mortem: $RUN_DIR ==="
echo "--- summary ---"
if [[ -f "$RUN_DIR/summary.json" ]]; then
  python3 - "$RUN_DIR/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("overall:", s.get("overall"), "counts:", s.get("counts"))
print("meta:", {k: v for k, v in s.get("meta", {}).items() if k != "api_keys"})
stress = s.get("stress")
if stress:
    print("stress:", {k: stress.get(k) for k in ("ok", "completed", "requests", "errors", "server_errors", "rate_limited", "latency_ms")})
PY
else
  echo "summary.json not found"
fi
echo "--- failed tests ---"
if [[ -f "$RUN_DIR/results.tsv" ]]; then
  awk -F'\t' '$1=="FAIL" {print}' "$RUN_DIR/results.tsv" || true
  echo "--- warnings/skips ---"
  awk -F'\t' '$1=="WARN" || $1=="SKIP" {print}' "$RUN_DIR/results.tsv" || true
else
  echo "results.tsv not found"
fi
echo "--- artifacts ---"
find "$RUN_DIR" -maxdepth 2 -type f | sort | sed -n '1,80p'
echo "--- API log tail (if present) ---"
if [[ -f "$RUN_DIR/logs/api.log" ]]; then tail -n 40 "$RUN_DIR/logs/api.log"; else echo "(no api.log for this mode)"; fi
echo "--- report ---"
echo "Report: $RUN_DIR/report.md"
echo "Full log: $RUN_DIR/harness.log"
echo "If stack was kept running:"
echo "  docker compose -f tests/automated/compose.yaml -p portfolio-harness logs -f api"
echo "  docker compose -f tests/automated/compose.yaml -p portfolio-harness down --remove-orphans"
