# Automated External Smoke Harness

Bash-driven harness at `tests/automated/harness.sh` for external/local smoke, adversarial, fuzz, stress, soak, and cyber testing of the hardened service.

## Prerequisites

- `bash` (4+), `curl`, `python3` (stdlib only on the host)
- Local mode (default): `docker` + running daemon + Docker Compose (`docker compose`)
- Dataset: defaults to `../returns.csv` if present, else `tests/fixtures/returns.csv`; override with `RESULTS_CSV=/path`
- **No `.env` file is used.** Local mode generates demo API keys and passes them to containers via environment variables; external mode reads `HARNESS_USER_API_KEY` / `HARNESS_ADMIN_API_KEY` from the environment (auth tests SKIP if unset).

## Usage

```bash
# Default: build image, provision Compose (api + api-limited), run all checks, tear down, save logs
bash tests/automated/harness.sh

# Keep the Compose stack running for post-mortem inspection
bash tests/automated/harness.sh --keep

# Reuse an existing image
bash tests/automated/harness.sh --no-build

# External target (the live Fly.io deployment); skips build/compose/limited-service tests
HARNESS_USER_API_KEY=... HARNESS_ADMIN_API_KEY=... \
  bash tests/automated/harness.sh --base-url https://portfolio-optimizer-poc.fly.dev

bash tests/automated/postmortem.sh            # latest run
bash tests/automated/postmortem.sh <run-dir>
```

Environment overrides: `HARNESS_PORT` (18080), `HARNESS_LIMITED_PORT` (18082), `HARNESS_IMAGE`
(`portfolio-optimizer:harness`), `HARNESS_PROJECT` (`portfolio-harness`), `RESULTS_CSV`,
`STRESS_REQUESTS` (24), `STRESS_CONCURRENCY` (6), `SOAK_DURATION_S` (8; `0` skips),
`SOAK_CONCURRENCY` (4), `FUZZ_CASES` (24), `CURL_TIMEOUT` (55 s),
`HARNESS_USER_API_KEY` / `HARNESS_ADMIN_API_KEY` (external mode / local overrides).

## What it checks

1. **Provisioning** — builds image, provisions `api` (generous limits) and `api-limited` (global
   `MAX_CONCURRENT_REQUESTS=1`, per-key rate/quota overrides injected for test keys) via
   `tests/automated/compose.yaml`, waits for both `/health`.
2. **Functional** — `/health`, `/ready`, legacy `/optimize-portfolio` and `/v1/optimize-portfolio`
   sample/binding-CVaR/tighter-weight/octet-stream/quoted-unicode cases, portfolio validation
   against the CSV (order, finite, sum, bounds, CVaR95), required headers (version, security,
   rate/quota, request ID, optimization), `/metrics` counters/histogram, and idempotency
   (replay body equality, `Idempotency-Replayed` false->true, 409 conflict, invalid key 422).
3. **Adversarial** — non-CSV/double-extension/path-traversal filenames, empty/header-only/
   incomplete/non-numeric/NaN/±Inf/duplicate/date/ragged/UTF-8 CSVs, missing/invalid form fields,
   infeasible constraints, wrong method/JSON body, oversized upload (ASGI 413), shell/formula/HTML
   injection payloads (host/container marker checks), API-key/override policy matrix.
4. **Fuzz** — deterministic generated CSV mutations (`FUZZ_CASES`) must return JSON 200 or
   4xx (never 5xx/000/traceback), followed by a health check.
5. **Stress** — `STRESS_REQUESTS` concurrent valid requests; statuses/errors/5xx/429/wall/latency
   stats; passes only if no 5xx/curl errors and all responses 2xx (429 allowed only if rate limited).
6. **Soak** — `SOAK_DURATION_S` sustained traffic across `SOAK_CONCURRENCY` workers; latency/status
   summary, container memory before/after recorded; passes without 5xx/errors.
7. **Limits (local limited service)** — per-key token bucket (`RL` key limit 3: 3x200 then 429
   `rate_limited` + `Retry-After`/headers), per-key daily quota (`QD` key quota 3: 3x200 then 429
   `quota_exceeded`), and global concurrency throttle (6 overlapping requests with concurrency 1:
   at least one 200 and one 429 `concurrency_limit`).
8. **Cyber assessment** — sensitive paths, docs/OpenAPI enabled check (PASS when 200), metrics
   endpoint exposure warning, missing hardening headers/server banner, CORS, TRACE/DELETE,
   response/log leak scan, API key secrecy in logs, non-root container, no `.env` in container,
   no `.env` tracked / `.env` dockerignored / no local `.env` (POC), TLS warning, rate limit
   verification, anonymous access warning.

## Artifacts / post-mortem

Each run writes to `tests/automated/logs/run-<UTC timestamp>-<pid>/` (gitignored):

- `report.md`, `summary.json`, `results.tsv`, `harness.log`
- `responses/<id>.{body,headers,curl.err,meta}` — per-test responses
- `payloads/` and `fuzz/payloads/` — generated adversarial/fuzz CSVs; `fuzz/fuzz-results.tsv`
- `stress/raw/`, `stress-summary.json`; `soak/raw/`, `soak-summary.json`
- `logs/docker-build.log`, `logs/compose-up.log`, `logs/api.log` (both services),
  `logs/compose-ps.log`, `logs/container-inspect-api.json`, `logs/container-inspect-api-limited.json`
  (safe fields only, no env values), `logs/stress.log`, `logs/soak.log`, `logs/leak-scan.log`,
  `logs/report-console.log`, `logs/compose-down.log`

Exit code `0` if no FAIL (WARN/SKIP allowed), `1` otherwise. `postmortem.sh` prints summary,
failures/warnings, artifacts, API log tail, and cleanup commands. With `--keep`:

```bash
docker compose -f tests/automated/compose.yaml -p portfolio-harness logs -f api
docker compose -f tests/automated/compose.yaml -p portfolio-harness down --remove-orphans
```

## Security notes

- No `.env` file is used or created; local demo keys are generated in-memory and passed via
  environment to Compose services; external mode uses supplied environment variables.
- Harness never prints keys or writes them to logs; container logs contain metadata only.
- Adversarial/fuzz payloads are inert strings; marker files are checked and cleaned.
- External mode SKIPs container-only and limited-service checks; container logs unavailable.
