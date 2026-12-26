# Portfolio Optimization Service

FastAPI service for the Fintual coding exercise (Pregunta 1): `POST /optimize-portfolio` receives a CSV of daily returns plus `risk_level` and `max_weight` as `multipart/form-data`, and returns optimal long-only portfolio weights as JSON.

## Method and why

- **Risk metric:** empirical **CVaR95** (Conditional Value-at-Risk at 95% confidence, tail probability `alpha = 0.05`) of daily portfolio returns, expressed as a decimal loss fraction. CVaR is coherent (Artzner et al.), convex, tail-sensitive, and needs no covariance or normality assumption.
- **Objective:** maximize expected return / CVaR95 **ratio** subject to:
  - `sum(w) = 1`, `0 <= w_i <= max_weight` (long-only, fully invested, cap),
  - `CVaR95(w) <= risk_level` (hard risk budget; daily loss fraction, `1.0` = 100%).
- **Optimizer:** Rockafellar-Uryasev CVaR linear program + Dinkelbach iteration for the ratio, solved by SciPy's built-in HiGHS LP solver (`scipy.optimize.linprog`, sparse matrices, `presolve`, `time_limit`). No CVXPY or heavy finance libraries at runtime.
- **Expected return:** arithmetic daily mean of each ticker's returns (ratio is scale-invariant).
- **Fallback chain (explicit, never silent):**
  1. Primary: CVaR-ratio LP (Dinkelbach, max 20 iterations, tolerance 1e-9).
  2. If the minimum achievable CVaR95 is `<= 0` (ratio undefined), or Dinkelbach hits its iteration limit / a non-timeout solver error: return the maximum-expected-return portfolio under the CVaR95 cap.
  3. If the max-return LP also fails: return the precomputed minimum-CVaR portfolio (`min_cvar_seed`).
  - Every candidate is post-checked (finite, sum=1, bounds, recomputed CVaR within tolerance).
  - Deadline/time-limit always returns HTTP 504; infeasible constraints return 422; never returns invalid weights.
- **Limitations:** historical CVaR is not a forecast guarantee; expected returns are noisy; no shorting, costs, taxes, turnover, or benchmark-relative risk. Single-period only.

## CSV contract (strict Polars, `has_header=True`)

- Uploaded filename must end `.csv` (case-insensitive); anything else is rejected with **415**.
- The first row is always the header (`has_header=True` everywhere). First header cell labels the date/index column and may be empty (as in the sample) or any label. Every remaining header cell is an asset ticker.
- Tickers are trimmed; must be non-empty, unique, and must not end with the reserved Polars de-duplication suffix `_duplicated_<digits>`.
- Data rows: ISO date `YYYY-MM-DD` plus decimal daily returns for every ticker. Rows where all return cells are empty/whitespace are dropped (the sample's first row). Any remaining null/empty cell, non-numeric value, `NaN`/`Inf`/`-Inf`, invalid/duplicate date, or ragged row is rejected with a structured 422 error. **No imputation.**
- Rows are sorted by date internally; CVaR is order-invariant.
- Limits (env-configurable defaults):
  - `DEFAULT_MIN_OBSERVATIONS=60`, `DEFAULT_MAX_ASSETS=500`, `DEFAULT_MAX_OBSERVATIONS=10000`, `DEFAULT_MAX_CELLS=1000000`
  - Hard ceilings for admin overrides: `HARD_MAX_ASSETS=5000`, `HARD_MAX_OBSERVATIONS=100000`, `HARD_MAX_CELLS=10000000`, floor `HARD_MIN_OBSERVATIONS_FLOOR=2`
  - Global upload limit `MAX_UPLOAD_BYTES=10485760` (10 MiB); process deadline `REQUEST_TIMEOUT_S=45` (solver margin 1 s).

## API

### Normal request

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@../returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

Normal 200 body (exact shape; all tickers in header order, including zeros):

```json
{"optimal_portfolio": {"SPY US Equity": 0.15, "...": 0.0}}
```

Every 200 response also has headers:
- `X-Request-ID`
- `X-Optimization-Objective`: `cvar_ratio` | `max_return_cvar_cap` | `min_cvar`
- `X-Optimization-Fallback`: `none` | `degenerate_cvar_ratio` | `max_iterations` | `solver_error` | `min_cvar_seed`
- `X-CVaR95-Achieved`: achieved daily CVaR95, 8 decimals

### Fallback 200

Fallback responses add a top-level `fallback` object:

```json
{
  "optimal_portfolio": {"...": 0.0},
  "fallback": {
    "used": true,
    "reason": "degenerate_cvar_ratio",
    "objective": "max_return_cvar_cap",
    "message": "CVaR95 ratio is undefined because ...",
    "achieved_cvar": 0.0,
    "risk_level": 0.02
  }
}
```

### Errors

All errors use `{"detail": {"code": "...", "message": "...", "context": {...}}}`. Examples: 415 `unsupported_file_type`, 413 `file_too_large`, 422 `non_finite_value` (message names ticker/date/kind up to 5 violations; context lists up to 10 + total), `incomplete_data`, `duplicate_ticker`, `invalid_date`, `invalid_numeric`, `limit_exceeded`, `infeasible_risk_level`, `infeasible_max_weight`, `validation_error`, 401 `invalid_api_key`, 403 `admin_key_required`, 504 `request_timeout`, 500 `solver_failure`/`internal_error` (generic bodies; details logged server-side only).

Other routes: `GET /health`, `GET /ready`, `/docs`, `/openapi.json`.

## API keys and admin overrides

- `.env` lives at the solution repo root, is **gitignored**, and is intentionally **not** in `.dockerignore` so it is available at container cold start (POC requirement). Copy `.env.example` to `.env` and replace placeholder keys. Security warning: copying `.env` into a Docker image bakes secrets into image layers; restrict image access, use mode 600, rotate keys, and prefer Fly.io secrets/runtime env in production.
- `API_KEYS_JSON` maps secret -> `{"id": str, "role": "user"|"admin", "features": [...]}`. Supported feature: `admin_overrides`; admin role must include it; user role must not.
- `X-API-Key` header is optional:
  - no header -> anonymous defaults (no auth required for POC);
  - no keys configured -> open POC mode (header ignored);
  - keys configured + invalid provided key -> 401 `invalid_api_key`;
  - valid user/admin key -> resolved principal; raw keys are never logged.
- **Admin overrides:** admin key may send optional multipart fields `min_observations`, `max_assets`, `max_observations`, `max_cells` (ints, bounded by hard floors/ceilings; `min_observations <= max_observations`). Non-admin override attempts -> 403. Overrides are request-scoped and never persisted. `max_upload_bytes`, timeout, alpha, and solver settings are not payload-overridable.

Example admin override:

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -H "X-API-Key: admin-key-REPLACE" \
  -F "file=@../returns.csv" -F "risk_level=0.02" -F "max_weight=0.15" \
  -F "min_observations=10" -F "max_assets=100"
```

## Local development

```bash
uv sync
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
uv run pytest
uv run ruff check .
uv run pyflakes app tests
```

## Docker

```bash
cp .env.example .env   # if not present; replace keys
docker build -t portfolio-optimizer:local .
docker run --rm -p 8000:8000 portfolio-optimizer:local
```

Localhost smoke test:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/optimize-portfolio \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
```

## Automated smoke harness

An external Bash harness lives in `tests/automated/`: it builds the image, provisions Docker Compose, runs functional/adversarial/stress/cyber checks, validates the results dataset, saves logs, and reports pass/fail/warn/skip. See `tests/automated/README.md`.

```bash
bash tests/automated/harness.sh          # build + compose + full checks + teardown
bash tests/automated/harness.sh --keep   # keep stack for post-mortem
bash tests/automated/postmortem.sh       # inspect latest run
```

## Deployment (Fly.io)

Deployment target is **Fly.io** (`fly.toml` included). Live public deployment is pending Fly.io account/CLI setup.

```bash
# after `fly auth login` and selecting a unique app name/region:
fly launch --copy-config --no-deploy   # or edit fly.toml app name
fly secrets set API_KEYS_JSON='{"<user-key>":{"id":"user-1","role":"user","features":[]},"<admin-key>":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly deploy
```

The Fly.io HTTP service uses internal port 8000, HTTPS, 1 shared CPU / 1 GiB memory, scale-to-zero, and a platform timeout of 60 s (>45 s application deadline). Add the live URL here after deployment.

## Pregunta 2 production architecture (summary)

- **Edge:** HTTPS/TLS, WAF/rate limiting, optional auth at gateway; strict upload limits.
- **API:** stateless FastAPI/Uvicorn containers; CPU-bound solver off the event loop; 45 s deadline with HiGHS `time_limit`; graceful shutdown; health/ready probes.
- **Data:** no database or persistence; uploaded returns processed in memory and never logged; optional async encrypted audit metadata in production.
- **Observability:** structured JSON logs (request id, N/T, effective limits, objective/fallback, iterations, solver status, duration, error code; no raw returns/keys); metrics/alerts for latency, 4xx/5xx, 504, fallback counts, infeasible rate.
- **CI/CD:** GitHub Actions runs ruff, pyflakes, pytest, and Docker build; Fly.io deployment via CLI/secrets (or GitHub Action with `FLY_API_TOKEN`).
- **Security:** non-root container, locked dependencies (`uv.lock`), OSV/image scans, no eval/exec/pickle/shell/path writes, constant-time API key checks, generic 5xx responses.
- **Future work:** robust/CVaR DRO, EVaR, CDaR, robust mean estimation, benchmark-relative risk, transaction costs.
