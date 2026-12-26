# Security Hardening — Portfolio Optimization Service

**Date:** 2026-12-25
**Scope:** API v1, Docker image, Fly.io deployment target, automated harness.
**Related:** [`docs/operations/2026-12-25-observability-slo.md`](../operations/2026-12-25-observability-slo.md), [`docs/documentation/2026-12-25-api-v1.md`](2026-12-25-api-v1.md).

## 1. Threats considered

- **Abuse/DoS:** large uploads, huge CSVs, pathological LP inputs, request floods, concurrent solver saturation.
- **Injection/code execution:** CSV content, filenames, headers, formula/shell/HTML payloads, malicious tickers.
- **Credential compromise:** leaked API keys, `.env` in image/git, secrets in logs, timing attacks, admin override abuse.
- **Information disclosure:** stack traces, Polars exception snippets, raw return values, internal paths, server banner, public docs/metrics.
- **Integrity/availability:** invalid/poisoned data causing silent bad portfolios, unbounded workers, ungraceful shutdown.
- **Dependency/supply chain:** vulnerable packages, unlocked dependencies, non-root container.

## 2. Implemented controls

### Secrets and configuration

- **Environment variables only**; `python-dotenv` and `.env`/`.env.example` removed. Fly.io uses `fly secrets`/deploy env vars; no `.env` in container image (verified by harness).
- `.env` and `.env.*` remain gitignored **and** dockerignored defensively; harness verifies no `.env` tracked/docker-ignored/in workspace.
- API keys/config validated at startup; malformed `API_KEYS_JSON` fails fast without printing secrets. Raw keys never logged or echoed.

### Authentication and authorization

- Optional `X-API-Key` with constant-time comparison (`secrets.compare_digest`), role/feature model (`user`, `admin`), admin feature `admin_overrides` required for overrides.
- Anonymous access is allowed by design for the POC (documented WARN); production should require keys or OAuth at the edge.
- Admin overrides are allowlisted, request-scoped, bounded by hard floors/ceilings (`min_observations>=2`, `max_assets<=5000`, `max_observations<=100000`, `max_cells<=10M`), and cannot change timeout/alpha/solver/limits ceilings.
- Invalid key + override resolves auth first (`401`, not `403`); tested + harness.

### Input and injection defense

- Strict filename validation: `.csv` suffix required; path separators/control chars rejected -> 415.
- ASGI `MaxBodySizeMiddleware` enforces `MAX_BODY_BYTES=11534336` on Content-Length and streaming receive before multipart parsing -> 413; file part bounded by `MAX_UPLOAD_BYTES=10485760`.
- Polars strict parser: `has_header=True`, `infer_schema=False`, `truncate_ragged_lines=False`, `ignore_errors=False`; reserved duplicate-header suffix detection; ISO dates; unique dates; no partial missing values; no NaN/±Inf; no imputation; custom error classes with safe context (ticker/date/kind, counts only; no raw snippets).
- No `eval`, `exec`, `pickle`, `yaml.load`, shell, dynamic SQL, or path writes from input. Polars Rust parser treats content as data; JSON serialization escapes tickers. Shell/formula/HTML ticker payloads tested inert (host/container marker checks).
- Limits: max assets/observations/cells/min observations; 45 s deadline; HiGHS `time_limit`; Dinkelbach max 20 LP iterations; post-check every candidate.
- No `.env`/source files served; sensitive path probes (`/.env`, `/.git/config`, `/app/main.py`, `/proc/self/environ`) return 404 (harness).

### Availability / abuse controls

- Per-subject token bucket (`RATE_LIMIT_REQUESTS=60`, `RATE_LIMIT_WINDOW_S=60`), per-key overrides, UTC daily quota (`DAILY_QUOTA_REQUESTS=2000`), global in-flight concurrency throttle (`MAX_CONCURRENT_REQUESTS=8`); 429 + `Retry-After` + rate/quota headers; metrics `portfolio_rate_limited_total`.
- Concurrency lease released in worker `finally`; idempotent lease release; abandoned-on-timeout thread cannot leak a slot once started; pre-start timeout releases the lease; `ActiveWorkTracker` + lifespan `SHUTDOWN_GRACE_S=10` wait for active workers.
- Idempotency cache bounded (`IDEMPOTENCY_MAX_ENTRIES=1000`, TTL 300 s) to limit memory abuse.
- **Residual:** invalid API keys and FastAPI form-validation failures are rejected before the in-app limiter (not quota-counted); anonymous subject uses `request.client.host`, which may be the proxy address behind Fly.io. Use Fly.io edge rate limiting/WAF and a shared store for multi-machine strict limits; require API keys in production.

### Web/API hardening

- Security headers on all responses: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, restrictive `Content-Security-Policy`, `Permissions-Policy`; HSTS on HTTPS/`X-Forwarded-Proto: https`.
- Server banner removed (`uvicorn --no-server-header`); `X-Request-ID` on responses; CORS disabled (no permissive `Access-Control-Allow-Origin`).
- **Docs/OpenAPI enabled by default** for deployment documentation (`/docs`, `/redoc`, `/openapi.json`); set `DOCS_ENABLED=false` if docs must be private; restrict at the edge/gateway if needed (harness checks status).
- `/metrics` public in POC (`METRICS_ENABLED=true`); restrict to private network/scrape sidecar in production.
- Error responses: structured `detail.code/message/context`; 5xx bodies generic; server logs keep details with request id; no tracebacks/Polars snippets/internal paths in responses (harness leak scan).
- TRACE/DELETE rejected (405); GET on optimize endpoint rejected (405); JSON body on multipart endpoint rejected (422).

### Container and supply chain

- Multi-stage `python:3.14-slim`; non-root user `appuser` uid 10001; no `.env` copied; environment-only config; `PORT` configurable for Railway/Cloud Run/ECS/Azure.
- Minimal runtime deps (fastapi, uvicorn, python-multipart, polars, numpy, scipy); `uv.lock` pinned; no CVXPY/PyPortfolioOpt/Riskfolio/skfolio/pandas.
- `.dockerignore` excludes `.git`, `.venv`, `.env*`, tests/automated harness, docs, caches.
- CI runs ruff, pyflakes, pytest, shell syntax, Docker build; harness runs adversarial, fuzz, soak, cyber checks.
- **Residual roadmap:** pin base images by digest, add image/dependency CVE scanning (Trivy/OSV/pip-audit) and SBOM/signing in CI, read-only root filesystem, WAF/API gateway auth, secret rotation runbook.

### Logging and monitoring

- Structured JSON request logs: request id, method, path, status, duration; no raw returns/tickers/keys; 5xx detail only server-side.
- Metrics counters/histogram for requests, latency, outcomes/fallbacks, rate-limit/timeout/replay; alert rules/SLOs in observability doc.
- Harness scans logs for API key values and tracebacks; container inspect saved with safe fields only (no env values); artifacts gitignored.

## 3. Verification evidence

- Unit/integration tests: **109 passed** covering validation/custom errors, injection inertness, LP/CVaR/fallback, API/versioning/errors, auth/override matrix, rate/quota/concurrency, idempotency, metrics, security headers, body size, worker lease release/timeout.
- Hardened harness local Docker Compose: **80 PASS, 0 FAIL, 3 WARN** (public metrics, HTTP localhost TLS, anonymous access POC); includes fuzz (24 deterministic cases), soak, 26 adversarial, auth matrix, limited-service limits, cyber checks.
- External `--base-url` mode verified against Uvicorn with env keys: **67 PASS, 0 FAIL, 5 WARN, 9 SKIP** (container/limited-service checks skipped).
- Cyber checks passed: non-root uid 10001, no `.env` in container, no keys in logs, no `.env` tracked/dockerignored, sensitive paths 404, docs/metrics status verified, no CORS, no server banner, no traceback leaks.
- Post-mortem: every run saves `report.md`, `summary.json`, responses, logs, fuzz/soak/stress data; `bash tests/automated/postmortem.sh`.

## 4. Residual risks and production recommendations

1. **Anonymous access POC:** require API keys/OAuth at the edge for production; enforce non-open mode by config/runbook.
2. **Edge protection:** Fly.io/Railway/cloud WAF, TLS, rate limiting, request size limits, DDoS protection; in-app limits are secondary, per-process.
3. **Multi-worker state:** rate limits/idempotency are in-memory; use Redis/Upstash/shared store or sticky routing; otherwise limits/cache are per machine.
4. **Brute force on invalid keys:** add edge rate limiting/key auth monitoring; constant-time compare is implemented.
5. **Docs/metrics exposure:** enabled by default per requirement; disable/restrict via `DOCS_ENABLED=false`/edge if policy requires.
6. **Supply chain:** add CVE scanning/SBOM/signing/digest pinning; monitor Python/Polars/SciPy advisories (OSV check at research time: none for tested versions).
7. **Model risk:** see governance doc (historical CVaR, sample mean noise, single-period limitations).
