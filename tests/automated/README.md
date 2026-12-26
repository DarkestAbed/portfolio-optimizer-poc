# Automated External Smoke Harness

Bash-driven harness located at `tests/automated/harness.sh` for external/local smoke testing,
adversarial testing, stress testing, and a lightweight cyber assessment.

## Prerequisites

- `bash` (4+), `curl`, `python3` (stdlib only on the host)
- Local mode (default): `docker` with a running daemon and Docker Compose (`docker compose`)
- The solution `.env` at the repo root for local auth tests (optional; auto-loaded for the first
  user/admin keys from `API_KEYS_JSON`; keys are never printed or written to logs)
- Dataset: defaults to `../returns.csv` if present (the exercise dataset), else
  `tests/fixtures/returns.csv`; override with `RESULTS_CSV=/path/to/file.csv`

## Usage

```bash
# Default: build image, provision Compose, run all checks, tear down, save logs
bash tests/automated/harness.sh

# Keep the Compose stack running for post-mortem inspection
bash tests/automated/harness.sh --keep

# Reuse an already-built image
bash tests/automated/harness.sh --no-build

# External target (e.g. Fly.io URL later); skip build/compose
HARNESS_USER_API_KEY=... HARNESS_ADMIN_API_KEY=... \
  bash tests/automated/harness.sh --base-url https://your-app.fly.dev

# Read-only post-mortem helper (defaults to the latest run)
bash tests/automated/postmortem.sh
bash tests/automated/postmortem.sh tests/automated/logs/run-YYYYMMDD-HHMMSS-PID
```

Environment overrides: `HARNESS_PORT` (default `18080`), `HARNESS_IMAGE` (default
`portfolio-optimizer:harness`), `HARNESS_PROJECT` (default `portfolio-harness`),
`RESULTS_CSV`, `STRESS_REQUESTS` (24), `STRESS_CONCURRENCY` (6), `CURL_TIMEOUT` (55 s),
`HARNESS_USER_API_KEY`, `HARNESS_ADMIN_API_KEY`.

## What it checks

1. **Provisioning** — builds the Docker image from `Dockerfile`, provisions the `api` service via
   `tests/automated/compose.yaml` (host port -> container 8000), waits for `/health`.
2. **Functional** — `/health`, `/ready`, results dataset sample (`risk_level=1.0`,
   `max_weight=0.15`), binding CVaR caps (`0.015`, `0.013`), tighter `max_weight=0.10`,
   `application/octet-stream` CSV part content type, quoted/unicode tickers; validates JSON
   weights against CSV (ticker order, finite values, sum=1, bounds, recomputed CVaR95) and
   response headers (`X-Request-ID`, `X-Optimization-Objective`, `X-Optimization-Fallback`,
   `X-CVaR95-Achieved`).
3. **Adversarial** — non-CSV/double-extension/path-traversal filenames, empty/header-only/
   incomplete/non-numeric/NaN/±Inf/duplicate-ticker/bad-date/duplicate-date/ragged/invalid-UTF-8
   CSVs, missing/invalid form fields, infeasible caps/risk, wrong method/JSON body, oversized
   upload, shell/formula/HTML injection payloads (verifies no host/container marker file),
   API-key/override policy matrix when keys are available.
4. **Stress** — `STRESS_REQUESTS` concurrent valid requests via `xargs`/curl; reports
   statuses, errors, 5xx, 429, wall time and min/p50/p95/max latency. Passes only if no 5xx/curl
   errors and all responses are 2xx (or 429 if rate limiting is present).
5. **Cyber assessment** — sensitive paths (`/.env`, `/.git/config`, `/app/main.py`,
   `/proc/self/environ`), public `/docs`/`/openapi.json`, missing hardening headers, server
   banner, CORS origin reflection, TRACE/DELETE methods, response/log leakage scan, API key
   secrecy in logs, `.env` git ignore/tracking hygiene, container non-root UID, `.env` mode 600,
   container `.env` presence warning (POC cold-start risk), TLS/HTTP warning, rate-limit
   observation, and anonymous-access warning. Hard failures are reserved for leaks, 5xx,
   missing auth controls, tracked secrets, root container, etc.; POC design tradeoffs are WARN.

## Artifacts / post-mortem

Each run writes to `tests/automated/logs/run-<UTC timestamp>-<pid>/` (gitignored):

- `report.md` — human-readable report with results table, stress summary, findings, artifact paths
- `summary.json` — machine-readable counts/results/stress/meta
- `results.tsv` — one line per check (`status`, `id`, `category`, `name`, `detail`)
- `harness.log` — full harness console output (never API key values)
- `responses/<id>.{body,headers,curl.err,meta}` — per-test responses and metadata
- `payloads/` — generated adversarial/functional CSV payloads (small; no oversized file kept)
- `stress/raw/` — per-request status/latency/error outputs; `stress-summary.json` at run root
- `logs/docker-build.log`, `logs/compose-up.log`, `logs/api.log`, `logs/compose-ps.log`,
  `logs/container-inspect.json` (filtered to safe fields; no env values), `logs/stress.log`,
  `logs/leak-scan.log`, `logs/report-console.log`, `logs/compose-down.log`

Exit code is `0` when there are no FAIL results (WARN/SKIP allowed), `1` otherwise.
`postmortem.sh` prints summary, failed/warn/skip rows, artifacts, API log tail, and cleanup
commands. If the run used `--keep`, inspect the live stack with:

```bash
docker compose -f tests/automated/compose.yaml -p portfolio-harness logs -f api
docker compose -f tests/automated/compose.yaml -p portfolio-harness down --remove-orphans
```

## Security notes

- The harness never prints API keys or writes them to logs; local keys are read from `.env` only
  for request headers. The `.env` file itself is never copied into logs.
- Adversarial payloads contain inert strings such as `$(touch /tmp/...)`, formula strings, and
  HTML; marker file creation is checked on host and container and cleaned up.
- Container logs only contain request metadata (request ID, method/path/status/duration); the
  harness scans them for secret values and tracebacks.
- In external mode, container-level checks are SKIP and keys must be supplied via
  `HARNESS_USER_API_KEY` / `HARNESS_ADMIN_API_KEY` to enable auth/override tests.
