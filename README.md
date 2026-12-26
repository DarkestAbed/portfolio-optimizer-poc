# Portfolio Optimization Service

FastAPI service for the Fintual coding exercise (Pregunta 1): `POST /v1/optimize-portfolio` (legacy `/optimize-portfolio` alias retained) receives a CSV of daily returns plus `risk_level` and `max_weight` as `multipart/form-data`, and returns optimal long-only portfolio weights as JSON.

## Method and why

- **Risk metric:** empirical **CVaR95** (Conditional Value-at-Risk, tail probability `alpha = 0.05`) of daily portfolio returns, expressed as a decimal **daily loss fraction**. Coherent (Artzner et al.), convex, tail-sensitive, no covariance/normality assumption.
- **Objective:** maximize expected return / CVaR95 ratio (Dinkelbach fractional LP, `rf = 0`, max 20 iterations, tolerance `1e-9`) subject to `sum(w) = 1`, `0 <= w_i <= max_weight`, and `CVaR95(w) <= risk_level`.
- **Optimizer:** Rockafellar-Uryasev CVaR LP + Dinkelbach ratio iterations using SciPy's built-in HiGHS (`linprog`, sparse matrices, `presolve=True`, `time_limit` from the 45 s deadline). No CVXPY or heavy finance libraries at runtime.
- **Fallbacks (explicit, never silent):** primary CVaR-ratio LP -> max-return-under-CVaR LP (`degenerate_cvar_ratio`, `max_iterations`, `solver_error`) -> minimum-CVaR seed (`min_cvar_seed`); deadline always 504; infeasible constraints 422; every candidate post-checked (finite, sum=1, bounds, CVaR recomputation). Fallbacks are signalled in the `fallback` JSON object and `X-Optimization-Fallback` header.
- **Limitations:** historical CVaR is not a forecast; expected returns are noisy sample means; single-period, long-only, no costs/taxes/turnover/benchmark risk. See `docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md`.

## CSV contract (strict Polars, `has_header=True`)

- Filename must end `.csv` (case-insensitive); other files -> **415**.
- First row is always the header. First header cell labels the date/index column (may be empty, as in the sample); every remaining header cell is a ticker. Tickers are trimmed, non-empty, unique, and must not end with Polars' reserved `_duplicated_<digits>` suffix.
- Data rows: ISO date `YYYY-MM-DD` + decimal daily returns. Rows where all return cells are empty are dropped (sample's first row). Partial missing cells, non-numeric values, `NaN`/`Inf`/`-Inf`, invalid/duplicate dates, ragged rows, invalid UTF-8 are rejected with structured 422 errors. **No imputation.**
- Rows are sorted by date internally.
- Default limits: `DEFAULT_MIN_OBSERVATIONS=60`, `DEFAULT_MAX_ASSETS=500`, `DEFAULT_MAX_OBSERVATIONS=10000`, `DEFAULT_MAX_CELLS=1000000`; hard ceilings for admin overrides: `HARD_MAX_ASSETS=5000`, `HARD_MAX_OBSERVATIONS=100000`, `HARD_MAX_CELLS=10000000`, floor `HARD_MIN_OBSERVATIONS_FLOOR=2`.
- Upload limits: file part `MAX_UPLOAD_BYTES=10485760` (10 MiB); ASGI request body `MAX_BODY_BYTES=11534336` (11 MiB, enforced before multipart parsing via Content-Length and streaming receive -> 413 `file_too_large`).

## API v1

Primary route: **`POST /v1/optimize-portfolio`**. Legacy `POST /optimize-portfolio` is retained as a deprecated alias. Every response includes `X-API-Version: v1`.

```bash
curl -X POST http://localhost:8000/v1/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@../returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

Normal 200 body (exact shape; all tickers in header order, including zeros):

```json
{"optimal_portfolio": {"SPY US Equity": 0.15, "...": 0.0}}
```

Fallback 200 adds a top-level `fallback` object:

```json
{
  "optimal_portfolio": {"...": 0.0},
  "fallback": {
    "used": true, "reason": "degenerate_cvar_ratio",
    "objective": "max_return_cvar_cap", "message": "...",
    "achieved_cvar": 0.0, "risk_level": 0.02
  }
}
```

Success headers: `X-Request-ID`, `X-API-Version`, `X-Optimization-Objective`, `X-Optimization-Fallback`, `X-CVaR95-Achieved`; rate/quota headers `X-RateLimit-Limit/Remaining/Reset`, `X-Quota-Limit/Remaining/Reset`; optional idempotency headers.

Errors use `{"detail": {"code": "...", "message": "...", "context": {...}}}` (no raw values/tracebacks/keys). Codes include: 415 `unsupported_file_type`; 413 `file_too_large`; 422 `validation_error`, `invalid_csv`, `incomplete_data`, `invalid_numeric`, `non_finite_value` (names ticker/date/kind), `duplicate_ticker`, `blank_ticker`, `invalid_date`, `insufficient_data`, `limit_exceeded`, `infeasible_max_weight`, `infeasible_risk_level`, `invalid_override`, `override_limit_exceeded`; 409 `idempotency_conflict`; 401 `invalid_api_key`; 403 `admin_key_required`; 429 `rate_limited`, `quota_exceeded`, `concurrency_limit`; 504 `request_timeout`; 500 `solver_failure`/`internal_error` (generic bodies).

Other routes: `GET /health`, `GET /ready`, `GET /metrics` (Prometheus text; `METRICS_ENABLED=true` default). `/docs`, `/redoc`, `/openapi.json` are **enabled by default** for documentation (Swagger UI + OpenAPI schema); set `DOCS_ENABLED=false` to disable them in locked-down environments.

### Idempotency

Send optional header `Idempotency-Key` (1-128 printable ASCII chars) to make retries safe:

- Same key + same payload (file bytes, `risk_level`, `max_weight`, admin overrides) returns the cached 200 response with `Idempotency-Replayed: true`; first response has `Idempotency-Replayed: false` and `Idempotency-Key`.
- Same key + different payload -> **409** `idempotency_conflict`.
- Only successful 200 responses are cached; TTL `IDEMPOTENCY_TTL_S=300`, max entries `IDEMPOTENCY_MAX_ENTRIES=1000`. Store is in-memory per process (POC); use shared storage/sticky routing for multi-worker production.

### Rate limiting, quotas, throttling

- Token bucket per subject (API key id, or client IP for anonymous) with `RATE_LIMIT_REQUESTS=60` per `RATE_LIMIT_WINDOW_S=60`; daily UTC quota `DAILY_QUOTA_REQUESTS=2000`; global in-flight throttle `MAX_CONCURRENT_REQUESTS=8`.
- Exceeded -> **429** `rate_limited` / `quota_exceeded` / `concurrency_limit` with `Retry-After` and rate/quota headers. `RATE_LIMIT_ENABLED=false` disables checks (local debugging only).
- Per-key overrides via `API_KEYS_JSON`: optional `"rate_limit_requests"` and `"daily_quota_requests"` positive ints on a key entry.
- In-memory per process; for multi-machine Fly.io use edge rate limiting / shared store and set per-key quotas.

## Configuration (environment variables only — no `.env`)

All configuration is read from environment variables (`Settings.from_env`); **no `.env` file is read or shipped**. In Fly.io set variables/secrets with `fly secrets set` / `fly deploy`; the container image contains no `.env`. `.env` patterns remain gitignored and dockerignored defensively.

| Env var | Default | Purpose |
|---|---|---|
| `API_KEYS_JSON` | unset (open POC mode) | JSON map secret -> `{id, role, features[, rate_limit_requests, daily_quota_requests]}` |
| `DEFAULT_MIN_OBSERVATIONS` / `DEFAULT_MAX_ASSETS` / `DEFAULT_MAX_OBSERVATIONS` / `DEFAULT_MAX_CELLS` | 60 / 500 / 10000 / 1000000 | Default dataset limits |
| `HARD_MIN_OBSERVATIONS_FLOOR` / `HARD_MAX_ASSETS` / `HARD_MAX_OBSERVATIONS` / `HARD_MAX_CELLS` | 2 / 5000 / 100000 / 10000000 | Admin override hard bounds |
| `MAX_UPLOAD_BYTES` / `MAX_BODY_BYTES` | 10485760 / 11534336 | File part / ASGI body limits |
| `REQUEST_TIMEOUT_S` / `SOLVER_DEADLINE_MARGIN_S` / `SHUTDOWN_GRACE_S` | 45 / 1.0 / 10 | Processing deadline, margin, graceful shutdown wait |
| `RATE_LIMIT_ENABLED` / `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_S` | true / 60 / 60 | Token bucket rate limiting |
| `DAILY_QUOTA_REQUESTS` / `MAX_CONCURRENT_REQUESTS` | 2000 / 8 | Daily quota and global concurrency throttle |
| `IDEMPOTENCY_TTL_S` / `IDEMPOTENCY_MAX_ENTRIES` | 300 / 1000 | Idempotency cache |
| `DOCS_ENABLED` / `METRICS_ENABLED` | true / true | Public docs/OpenAPI; Prometheus metrics |

## API keys and admin overrides

- `X-API-Key` is optional: no header -> anonymous defaults; keys configured + invalid key -> 401 `invalid_api_key`; no keys configured -> open POC mode (header ignored); raw keys are never logged.
- `.env` is not used; configure `API_KEYS_JSON` via environment / `fly secrets`.
- Admin key feature `admin_overrides` allows optional multipart fields `min_observations`, `max_assets`, `max_observations`, `max_cells` (ints, bounded hard limits, `min_observations <= max_observations`); non-admin override -> 403; overrides are request-scoped. Example:

```bash
curl -X POST http://localhost:8000/v1/optimize-portfolio \
  -H "X-API-Key: <admin-key>" \
  -F "file=@../returns.csv" -F "risk_level=0.02" -F "max_weight=0.15" \
  -F "min_observations=10" -F "max_assets=100"
```

## Security hardening

- Security headers on every response: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, restrictive `Content-Security-Policy`, `Permissions-Policy`; HSTS added for HTTPS/`X-Forwarded-Proto: https`.
- No server banner (`uvicorn --no-server-header`); docs/OpenAPI enabled by default (disable with `DOCS_ENABLED=false`); CORS disabled; request IDs; generic 5xx bodies; no eval/exec/pickle/shell/path writes; strict CSV validation.
- Non-root container (uid 10001); no `.env` in image; `.dockerignore` excludes `.env*`, tests/harness, docs, VCS; ASGI max body size; rate limits/quotas/concurrency; 45 s deadline; graceful worker/slot release and shutdown wait.

## Observability

- `GET /metrics`: Prometheus text with request counts/latency histogram, optimization outcomes by objective/fallback, rate-limited/timeouts/idempotency-replay counters.
- Structured JSON logs: `request_id`, method, path, status, duration; 5xx details server-side only; no raw returns/keys.
- SLOs, alert rules, dashboard/runbook guidance: `docs/operations/2026-12-25-observability-slo.md`.
- Restrict `/metrics` and logs at the Fly.io edge/private network in production.

## Local development

```bash
uv sync
# optional: export API_KEYS_JSON='{"...":{"id":"user-1","role":"user","features":[]}}'
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
uv run pytest
uv run ruff check .
uv run pyflakes app tests
```

## Docker

```bash
docker build -t portfolio-optimizer:local .
docker run --rm -p 8000:8000 -e API_KEYS_JSON="$API_KEYS_JSON" portfolio-optimizer:local  # env vars only (no .env)
```

## Automated harness

`tests/automated/` contains a Bash harness that builds the image, provisions Docker Compose (`api` + `api-limited`), validates the results dataset, tests versioned/legacy API, idempotency, rate limits/quotas/concurrency, adversarial inputs, deterministic fuzz payloads, concurrent stress, soak traffic, and cyber checks; it saves reports/logs and provides `postmortem.sh`. See `tests/automated/README.md`.

```bash
bash tests/automated/harness.sh                 # default local run
HARNESS_USER_API_KEY=... HARNESS_ADMIN_API_KEY=... \
  bash tests/automated/harness.sh --base-url https://your-app.fly.dev
bash tests/automated/postmortem.sh
```

## Deployment (Fly.io)

Deployment target is **Fly.io** (`fly.toml` included); live deployment is pending Fly.io account/CLI setup. Use Fly secrets/env vars; do **not** create/commit a `.env`:

```bash
fly launch --copy-config --no-deploy      # after fly auth login / unique app name
fly secrets set API_KEYS_JSON='{"<user-key>":{"id":"user-1","role":"user","features":[]},"<admin-key>":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly secrets set RATE_LIMIT_REQUESTS=60 DAILY_QUOTA_REQUESTS=2000 MAX_CONCURRENT_REQUESTS=8
fly deploy
```

Fly HTTP service: internal port 8000, HTTPS, 1 shared CPU / 1 GiB, scale-to-zero, platform timeout 60 s (>45 s app deadline). `DOCS_ENABLED=true` and `METRICS_ENABLED=true` are set in `fly.toml`; restrict `/metrics` at the edge if needed. Add the live URL here after deployment.

## Documentation

- Model governance & model card: `docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md`
- Observability & SLOs: `docs/operations/2026-12-25-observability-slo.md`
- Research & benchmarks: `docs/research/`
- Design spec: `docs/superpowers/specs/2026-12-25-portfolio-optimization-service-design.md`
- Implementation plan: `docs/superpowers/plans/2026-12-25-portfolio-optimization-service.md`

## Pregunta 2 production architecture (summary)

- **Edge:** HTTPS/TLS, WAF/rate limiting, API auth/keys, request limits; Fly machines/private metrics.
- **API:** stateless FastAPI/Uvicorn; async route offloads parsing/LP to worker thread; concurrency throttle; 45 s deadline with HiGHS `time_limit`; graceful shutdown (`SHUTDOWN_GRACE_S`) waits for active workers; health/ready probes.
- **Data:** in-memory processing, no DB/persistence, no raw returns in logs; optional encrypted audit async.
- **Observability:** `/metrics`, structured JSON logs, SLOs/alerts, fallback/rate-limit/timeouts monitoring, dashboards/runbooks.
- **CI/CD:** GitHub Actions ruff/pyflakes/pytest + shell syntax + Docker build; Fly deploy via CLI/secrets or GitHub Action.
- **Future work:** robust CVaR/DRO, EVaR, CDaR, robust means, benchmark-relative risk, transaction costs, shared rate-limit/idempotency store for multi-machine deployments.
