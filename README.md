# Portfolio Optimization - an honest POC

**English** | [Español](README.es.md)

This repo contains a service, built with FastAPI and Python 3.14, that aims to solve the coding exercise presented by Fintual: the API receives a CSV of historical daily returns plus `risk_level` and `max_weight` via `multipart/form-data` and returns long-only, fully invested optimal portfolio weights as JSON using an empirical CVaR95 linear program.

![Demo: returns.csv sent to the deployed service, JSON pretty-printed with jq](media/portfolio-demo.gif)

_Demo: `returns.csv` sent to the deployed service and the JSON response pretty-printed with `jq`._

**Live service:** [Swagger UI](https://portfolio-optimizer-poc.fly.dev/docs) · [ReDoc](https://portfolio-optimizer-poc.fly.dev/redoc) · `POST https://portfolio-optimizer-poc.fly.dev/optimize-portfolio`

**Quick links:** [API v1 documentation](docs/documentation/2026-12-25-api-v1.md) · [Security hardening](docs/documentation/2026-12-25-security-hardening.md) · [Model governance](docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md) · [Observability & SLOs](docs/operations/2026-12-25-observability-slo.md) · [License](LICENSE.md)

---

## Live service

Deployed on Fly.io (region `sjc`, scale-to-zero: the first request after idle may take a few seconds while the machine starts).

| | URL |
|---|---|
| Base URL | `https://portfolio-optimizer-poc.fly.dev` (no page at `/`; start at `/docs`) |
| Endpoint | `POST https://portfolio-optimizer-poc.fly.dev/optimize-portfolio` (alias of `/v1/optimize-portfolio`) |
| Swagger UI | <https://portfolio-optimizer-poc.fly.dev/docs> |
| ReDoc | <https://portfolio-optimizer-poc.fly.dev/redoc> |
| OpenAPI | <https://portfolio-optimizer-poc.fly.dev/openapi.json> |
| Health | <https://portfolio-optimizer-poc.fly.dev/health> |

Try it with the exercise's exact request (using `returns.csv`):

```bash
curl -X POST https://portfolio-optimizer-poc.fly.dev/optimize-portfolio \
    -H "Content-Type: multipart/form-data" \
    -F "file=@returns.csv" \
    -F "risk_level=1.0" \
    -F "max_weight=0.15"
```

No API key is needed for testing; requests without `X-API-Key` use the anonymous rate limits (60 req/min, 2000/day per IP).

---

## 1. Quick start

### Option A — Run locally with uv (~2 min)

Requirements: Python 3.14, `uv`, `curl`.

```bash
cd solution
uv sync
export API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/docs | head -c 200
curl -sS -X POST http://127.0.0.1:8000/v1/optimize-portfolio \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
```

You should get `200` with `optimal_portfolio` containing 12 tickers whose weights sum to 1, each `<= 0.15`.

### Option B — Docker (~5 min)

```bash
cd solution
docker build -t portfolio-optimizer:local .
docker run --rm -p 8000:8000 \
  -e DOCS_ENABLED=true \
  -e API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]}}' \
  portfolio-optimizer:local
```

Open `http://localhost:8000/docs`; run the same curl commands as Option A.

### Option C — Deploy to Fly.io (~15 min, account required)

```bash
cd solution
fly auth login
fly launch --copy-config --no-deploy     # edit APP name/region in fly.toml if needed
fly secrets set API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly deploy
fly status
SERVICE_URL="https://<your-app>.fly.dev"   # this project: https://portfolio-optimizer-poc.fly.dev
curl -sS "$SERVICE_URL/health"
curl -sS "$SERVICE_URL/docs" | head -c 200
curl -sS -X POST "$SERVICE_URL/v1/optimize-portfolio" \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
```

`fly.toml` already sets `PORT=8000`, `DOCS_ENABLED=true`, `METRICS_ENABLED=true`, internal port 8000, 1 shared CPU / 1 GiB, and scale-to-zero. Platform timeout 60 s > 45 s app deadline. This project is live at <https://portfolio-optimizer-poc.fly.dev/docs>.

---

## 2. Method and rationale

- **Risk metric:** empirical **CVaR95** (Conditional Value-at-Risk, tail probability `alpha = 0.05`) of daily portfolio returns, expressed as a **daily loss fraction**. It is coherent, convex, tail-sensitive, and requires no covariance or normality assumption. `risk_level = 0.02` means the average loss in the worst 5% of historical daily scenarios must not exceed 2% of portfolio value per day (not annualized; `1.0` is loose).
- **Objective:** maximize expected return / CVaR95 **ratio** (Dinkelbach fractional LP, `rf=0`, max 20 iterations, tolerance `1e-9`) subject to `sum(w)=1`, `0 <= w_i <= max_weight`, `CVaR95(w) <= risk_level`.
- **Solver:** Rockafellar-Uryasev CVaR LP + Dinkelbach iterations with SciPy's built-in HiGHS (`linprog`, sparse matrices, `presolve=True`, `time_limit` from the 45 s deadline). No CVXPY or heavy finance libraries at runtime.
- **Fallback chain (explicit, never silent):** primary CVaR-ratio LP -> max-return-under-CVaR LP (`degenerate_cvar_ratio`, `max_iterations`, `solver_error`) -> minimum-CVaR seed (`min_cvar_seed`); every candidate is post-checked (finite, sum=1, bounds, recomputed CVaR95); deadlines -> 504; infeasible -> 422.
- **Why:** coherent tail risk without covariance estimation error, deterministic convex LPs, tail-risk-adjusted allocation, low footprint (Polars/NumPy/SciPy), and robust out-of-sample behavior vs max-return under cap.
- **Limitations:** historical CVaR is not a forecast; expected returns are noisy sample means; single-period, long-only, no costs/taxes/turnover/benchmark risk. Full model card: [Model governance](docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md).

### How `risk_level` behaves

`risk_level` is a **ceiling, not a target**. The optimizer picks the portfolio with the best expected return / CVaR95 ratio among all portfolios with `CVaR95 <= risk_level` and every weight `<= max_weight`. This gives three cases:

1. **Below the minimum achievable risk → `422 infeasible_risk_level`.** No allowed portfolio has CVaR95 that low for the given `max_weight`. The error's `context.min_cvar` gives the smallest `risk_level` that would work.
2. **Between that minimum and the CVaR95 of the best-ratio portfolio → the cap binds.** The returned portfolio has CVaR95 exactly equal to `risk_level` (see the `X-CVaR95-Achieved` header). Lowering `risk_level` moves weight toward more defensive assets.
3. **Above the CVaR95 of the best-ratio portfolio → the cap has no effect.** Raising `risk_level` further returns **the same portfolio**. It does not move into a riskier, higher-return allocation, because the objective is risk-adjusted return, not raw return. `risk_level=1.0` (a 100% average daily tail loss) therefore means "no cap".

Measured with the sample `returns.csv` and `max_weight=0.15`:

| `risk_level` | Result | Achieved CVaR95 |
|---|---|---|
| `1.0`, `0.02`, `0.0132` | Identical portfolio: cap not binding | 0.01314 |
| `0.013` | Cap binds: QQQM 0.062 → 0.045, FLCH 0.038 → 0.055 | 0.01300 |
| `0.0128` | QQQM drops out, XLY enters (0.026), FLCH 0.074 | 0.01280 |
| `0.0126` | FLCH 0.109, VUG 0.141 | 0.01260 |
| `0.0125` | `422 infeasible_risk_level`, `min_cvar = 0.012557` | — |

`max_weight` moves both thresholds. With `max_weight=1.0` the best-ratio portfolio (mostly BIL and IAUM) has a CVaR95 of only 0.00838, so any `risk_level >= 0.00838` returns it unchanged, while `risk_level=0.008` binds and is still feasible.

**Why this design:** maximizing the ratio gives a single well-defined, risk-efficient optimum, and the cap acts as a hard risk limit on top of it. If a client should instead *spend* its whole risk budget (a higher `risk_level` always giving a riskier, higher-expected-return portfolio), the objective becomes "maximize expected return subject to `CVaR95 <= risk_level`".

---

## 3. CSV contract

The CSV file to test must meet the following requirements:

- Uploaded filename must end `.csv` (case-insensitive); no `/`, `\`, control chars.
- First row is the header: first cell labels the date/index column (may be empty, as in `returns.csv`); every remaining header cell is a ticker. Tickers are trimmed, non-empty, unique, and must not end with the reserved Polars de-duplication suffix `_duplicated_<digits>`.
- Data rows: ISO `YYYY-MM-DD` date + decimal daily returns (e.g., `-0.00668`). Rows where all return cells are empty/whitespace are structural blanks and dropped (e.g., the sample's 2023-05-15 row). Any partial missing cell, non-numeric value, `NaN`/`Inf`/`-Inf`, invalid/duplicate date, ragged row, or invalid UTF-8 returns 422 with a custom error. **No imputation.**
- Dates are unique and sorted; `T` rows, `N` assets.
- Defaults: min 60 observations, max 500 assets, max 10,000 rows, max 1,000,000 cells; upload file 10 MiB; ASGI body 11 MiB. Admin overrides bounded by hard ceilings (5,000 assets / 100,000 rows / 10M cells / min floor 2).
- Full validation/errors: [API v1 documentation §4](docs/documentation/2026-12-25-api-v1.md).

---

## 4. API v1 documentation

**Primary:** `POST /v1/optimize-portfolio` — **Legacy alias:** `POST /optimize-portfolio` (deprecated). Every response has `X-API-Version: v1`.

- **Form fields:** `file` (CSV), `risk_level` (`0 < x <= 1.0`, daily CVaR95 loss fraction; a ceiling, not a target, see [§2](#how-risk_level-behaves)), `max_weight` (`0 < x <= 1.0`); optional admin-only `min_observations`, `max_assets`, `max_observations`, `max_cells`.
- **Normal 200 body:** `{"optimal_portfolio": {"TICKER": weight, ...}}` (all tickers in header order, zeros included, finite floats, no rounding).
- **Fallback 200:** same body plus top-level `fallback` object (`used`, `reason`, `objective`, `message`, `achieved_cvar`, `risk_level`); signalled in `X-Optimization-Fallback` too.
- **Headers:** `X-Request-ID`, `X-API-Version`, `X-Optimization-Objective`, `X-Optimization-Fallback`, `X-CVaR95-Achieved`, rate/quota headers, security headers, optional `Idempotency-Key`/`Idempotency-Replayed`, `Retry-After` on 429.
- **Idempotency:** optional `Idempotency-Key` (1-128 printable ASCII): same key+payload replays cached 200 with `Idempotency-Replayed: true`; different payload -> 409 `idempotency_conflict`; TTL 300 s / 1000 entries in memory.
- **Limits:** requests per minute (60 req/60 s by default), daily quota (2000/day), global concurrency throttle (8), 45 s deadline; 429 codes `rate_limited`, `quota_exceeded`, `concurrency_limit`; per-key overrides in `API_KEYS_JSON`.
- **Errors:** `{"detail": {"code", "message", "context"}}`; 4xx codes include `unsupported_file_type`, `file_too_large`, `validation_error`, `invalid_csv`, `incomplete_data`, `invalid_numeric`, `non_finite_value`, `duplicate_ticker`, `blank_ticker`, `invalid_date`, `insufficient_data`, `limit_exceeded`, `infeasible_max_weight`, `infeasible_risk_level`, `invalid_override`, `override_limit_exceeded`, `idempotency_conflict`, `invalid_api_key`, `admin_key_required`; 5xx `request_timeout` (504), `solver_failure`/`internal_error` (500, generic).
- **Interactive docs:** `/docs` (Swagger UI), `/redoc`, `/openapi.json` — enabled by default for this POC.
- **Other routes:** `GET /health`, `GET /ready`, `GET /metrics`.

**Extensive reference (fields, CSV rules, response schemas, headers, full error table, curl examples, model semantics):** [API v1 documentation](docs/documentation/2026-12-25-api-v1.md).

---

## 5. Configuration

No `.env` file is read or shipped. Set env vars locally, via `docker run -e`, or Fly.io secrets. `.env*` remains gitignored and dockerignored defensively.

| Env var | Required? | Default | Sample value | Purpose |
|---|---|---|---|---|
| `API_KEYS_JSON` | Recommended (open POC mode if unset) | unset | `{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}` | Keys -> `{id, role, features[, rate_limit_requests, daily_quota_requests]}` |
| `PORT` | No | `8000` | `8000` | Container listen port (Fly/Railway/Cloud Run honor) |
| `DOCS_ENABLED` | No | `true` | `true` | Serve `/docs`, `/redoc`, `/openapi.json` |
| `METRICS_ENABLED` | No | `true` | `true` | Serve `/metrics` |
| `DEFAULT_MIN_OBSERVATIONS` | No | `60` | `60` | Minimum return rows |
| `DEFAULT_MAX_ASSETS` | No | `500` | `500` | Max tickers |
| `DEFAULT_MAX_OBSERVATIONS` | No | `10000` | `10000` | Max rows |
| `DEFAULT_MAX_CELLS` | No | `1000000` | `1000000` | Max `N*T` |
| `HARD_MIN_OBSERVATIONS_FLOOR` | No | `2` | `2` | Admin override lower floor |
| `HARD_MAX_ASSETS` | No | `5000` | `5000` | Admin override ceiling |
| `HARD_MAX_OBSERVATIONS` | No | `100000` | `100000` | Admin override ceiling |
| `HARD_MAX_CELLS` | No | `10000000` | `10000000` | Admin override ceiling |
| `MAX_UPLOAD_BYTES` | No | `10485760` | `10485760` | File part limit (10 MiB) |
| `MAX_BODY_BYTES` | No | `11534336` | `11534336` | ASGI request body limit (11 MiB) |
| `REQUEST_TIMEOUT_S` | No | `45` | `45` | Processing deadline |
| `SOLVER_DEADLINE_MARGIN_S` | No | `1.0` | `1.0` | Solver time margin |
| `SHUTDOWN_GRACE_S` | No | `10` | `10` | Graceful shutdown wait for active workers |
| `RATE_LIMIT_ENABLED` | No | `true` | `true` | Token bucket/daily quota enforcement |
| `RATE_LIMIT_REQUESTS` | No | `60` | `60` | Requests per window per subject |
| `RATE_LIMIT_WINDOW_S` | No | `60` | `60` | Rate-limit window seconds |
| `DAILY_QUOTA_REQUESTS` | No | `2000` | `2000` | Daily UTC quota per subject |
| `MAX_CONCURRENT_REQUESTS` | No | `8` | `8` | Global in-flight throttle |
| `IDEMPOTENCY_TTL_S` | No | `300` | `300` | Idempotency cache TTL |
| `IDEMPOTENCY_MAX_ENTRIES` | No | `1000` | `1000` | Idempotency cache capacity |

Sample Fly.io secrets:

```bash
fly secrets set API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly secrets set RATE_LIMIT_REQUESTS=60 DAILY_QUOTA_REQUESTS=2000 MAX_CONCURRENT_REQUESTS=8
```

---

## 6. API keys and admin overrides

- `X-API-Key` is optional: no header -> anonymous defaults; keys configured + invalid key -> `401 invalid_api_key`; no keys configured -> open POC mode (header ignored); raw keys are never logged or echoed.
- Entry roles: `user` or `admin`; supported feature `admin_overrides` (admin role must include it, user must not). Optional per-key `rate_limit_requests` and `daily_quota_requests` positive ints.
- Admin key may send optional form fields `min_observations`, `max_assets`, `max_observations`, `max_cells`; validated against hard ceilings and `min_observations <= max_observations`; request-scoped, never persisted. Non-admin override attempts -> `403 admin_key_required`; invalid key resolves first -> 401.
- Example:

```bash
curl -sS -X POST http://localhost:8000/v1/optimize-portfolio \
  -H "X-API-Key: admin-key-example" \
  -F "file=@../returns.csv" -F "risk_level=0.02" -F "max_weight=0.15" \
  -F "min_observations=10" -F "max_assets=100"
```

---

## 7. Applied security hardening

- Env-only secrets; no `.env` in repo or image; non-root container; `.dockerignore` excludes `.env*`, tests/harness, docs, VCS.
- Strict `.csv` extension/path filename validation; ASGI max body size before multipart parsing; bounded upload/dataset limits; strict Polars parsing/no imputation; no eval/exec/pickle/shell/path writes; formula/shell/HTML ticker payloads inert.
- Rate limiting, per-key daily quotas, concurrency throttle, 45 s deadline, HiGHS `time_limit`, bounded idempotency cache, graceful worker/lease/shutdown handling.
- Security headers (`nosniff`, `DENY`, `no-referrer`, CSP, Permissions-Policy, HSTS on HTTPS), no server banner, CORS off, generic 5xx, safe error contexts, request IDs.
- Docs/OpenAPI enabled by default for deployment documentation; set `DOCS_ENABLED=false` or restrict at the edge if needed. `/metrics` public in POC; restrict at edge/private network.
- In-memory rate limits/idempotency are per process; multi-machine production needs edge limits/shared store; anonymous access is POC-only; add edge/WAF/auth for production.

**Extensive security reference (threat model, controls, residual risks, verification evidence):** [Security hardening](docs/documentation/2026-12-25-security-hardening.md).

---

## 8. Observability

- `GET /metrics` — Prometheus text: request counters by method/path/status, latency histogram, optimization outcomes by objective/fallback, rate-limited/timeout/idempotency-replay counters.
- Structured JSON logs: `request_id`, method, path, status, duration; 5xx details server-side only; no raw returns/tickers/keys.
- SLOs: 99.9% availability, warm p95 < 2 s, timeout rate < 0.5%, fallback-spike alerts, error budget; Prometheus alert examples and runbook: [Observability & SLOs](docs/operations/2026-12-25-observability-slo.md).
- `X-Request-ID` response header correlates client reports with logs.

---

## 9. Local development

### Requirements

- Python 3.14 and [`uv`](https://docs.astral.sh/uv/) (`.python-version` pins 3.14; `uv.lock` committed)
- `curl` and `bash` for smoke tests
- Docker + Docker Compose for container/harness work
- Optional: Fly CLI (`flyctl`), Railway/GCP/AWS/Azure CLIs for deployment

### Setting up the workspace

```bash
cd solution
uv sync
export API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

No `.env` file is needed/read. For local overrides export env vars inline; for production use Fly secrets.

### Docker setup and configuration

```bash
docker build -t portfolio-optimizer:local .
docker run --rm -p 8000:8000 \
  -e PORT=8000 -e DOCS_ENABLED=true -e METRICS_ENABLED=true \
  -e API_KEYS_JSON="$API_KEYS_JSON" \
  portfolio-optimizer:local
```

- Multi-stage `python:3.14-slim`, non-root uid 10001, runtime deps only, `PORT` configurable; `.dockerignore` excludes `.env*`, tests/harness, docs, VCS.
- Local Compose for harness: `tests/automated/compose.yaml` defines `api` and `api-limited`; no `.env` baked.

---

## 10. Testing

### Unit tests

```bash
uv run pytest                      # 109 tests
uv run ruff check .
uv run pyflakes app tests
```

Covers strict CSV/error classes/injection, CVaR reference math, LP/Dinkelbach/fallback chain, API v1 + legacy routes, idempotency, API keys/admin overrides, limits/quotas/concurrency, metrics, security headers, ASGI body limit, worker/lease/timeout behavior.

### Test harness

Bash harness in [`tests/automated/`](tests/automated/README.md): builds image, provisions `api` + `api-limited` via Compose, executes CURL functional/adversarial/idempotency/rate-limit/quota/concurrency checks against the returns dataset, deterministic fuzz, stress, soak, and cyber assessment; saves reports/logs for post-mortem.

```bash
bash tests/automated/harness.sh                     # full local build/compose/run/teardown
bash tests/automated/harness.sh --keep              # keep stack for post-mortem
HARNESS_USER_API_KEY=... HARNESS_ADMIN_API_KEY=... \
  bash tests/automated/harness.sh --base-url https://portfolio-optimizer-poc.fly.dev
bash tests/automated/postmortem.sh                  # inspect latest run
```

Outputs: `tests/automated/logs/run-*/{report.md,summary.json,results.tsv,harness.log,responses/,fuzz/,soak/,stress/,logs/}` (gitignored). Latest local hardened run: **80 PASS, 0 FAIL, 3 WARN**; external mode verified **67 PASS, 0 FAIL, 5 WARN, 9 SKIP**. See [harness README](tests/automated/README.md).

---

## 11. Deployment

The Docker image honors `$PORT` (default 8000), runs non-root, reads env vars only, serves `/docs` by default, and exposes `/health`/`/ready`/`/metrics`.

### Fly.io (primary)

Live deployment: <https://portfolio-optimizer-poc.fly.dev/docs> (app `portfolio-optimizer-poc`, region `sjc`). If the remote Depot builder rejects the build (seen on trial accounts without a payment method), use `fly deploy --local-only` to build with local Docker.

```bash
fly auth login
fly launch --copy-config --no-deploy       # set unique app name/region in fly.toml
fly secrets set API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly secrets set RATE_LIMIT_REQUESTS=60 DAILY_QUOTA_REQUESTS=2000 MAX_CONCURRENT_REQUESTS=8
fly deploy
fly status
```

`fly.toml`: internal port 8000, `PORT=8000`, `DOCS_ENABLED=true`, `METRICS_ENABLED=true`, 1 shared CPU / 1 GiB, scale-to-zero, HTTPS. Set Fly platform/service timeout to 60 s (>45 s app deadline). Restrict `/metrics` at the edge if desired.

### Railway

1. Create a Railway project from the `solution` GitHub repo (or `railway up`); Railway builds the `Dockerfile`.
2. Variables: add `API_KEYS_JSON` (use Railway secrets/variables), `RATE_LIMIT_REQUESTS=60`, `DAILY_QUOTA_REQUESTS=2000`, `MAX_CONCURRENT_REQUESTS=8`, `DOCS_ENABLED=true`, `METRICS_ENABLED=true`.
3. Networking: generate a public domain; Railway injects `PORT` — the container listens on `${PORT:-8000}`. Healthcheck path `/health`; set healthcheck timeout consistent with 45 s processing.
4. Deploy and smoke test:
   ```bash
   curl -sS https://<railway-domain>/health
   curl -sS -X POST https://<railway-domain>/v1/optimize-portfolio \
     -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
   ```

### GCP / AWS / Azure

- **Google Cloud Run:** build/push image to Artifact Registry (`gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/REPO/portfolio-optimizer:latest`) or `gcloud run deploy --source .`; deploy with `--port 8000`/container `PORT`, `--timeout 60`, `--memory 1Gi --cpu 1`, `--min-instances 0 --max-instances N`, `--set-env-vars DOCS_ENABLED=true,METRICS_ENABLED=true,RATE_LIMIT_REQUESTS=60,...`, and `--set-secrets API_KEYS_JSON=...`; allow unauthenticated for POC or use IAM/IAP.
- **AWS ECS Fargate:** push image to ECR; create task definition (container port 8000, env/secrets from Secrets Manager/SSM, 1 vCPU/1 GiB, non-root image), ECS service behind ALB target group with health check `/health`; set ALB idle timeout 60 s; CloudWatch Logs; Application Auto Scaling; store `API_KEYS_JSON` in Secrets Manager (not task def plaintext).
- **Azure Container Apps:** `az containerapp up --source .` or deploy ACR image; set ingress target port 8000 / `PORT`, secrets for `API_KEYS_JSON`, env `DOCS_ENABLED=true`, `METRICS_ENABLED=true`, `RATE_LIMIT_REQUESTS=60`, min/max replicas, health probes `/health`, Log Analytics.

All portable deployments rely on the same image; enforce TLS, edge rate limiting/WAF, secret management, and restrict `/metrics`/docs per policy. Live Fly.io deployment: <https://portfolio-optimizer-poc.fly.dev/docs>.

---

## 12. Documentation

- [API v1 reference](docs/documentation/2026-12-25-api-v1.md) — endpoints, fields, CSV contract, responses, headers, error table, examples.
- [Security hardening](docs/documentation/2026-12-25-security-hardening.md) — threat model, controls, residual risks, verification evidence.
- [Model governance / model card](docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md) — methodology, validation evidence, fallback policy, limitations, approval matrix.
- [Observability & SLOs](docs/operations/2026-12-25-observability-slo.md) — metrics, SLOs, alert rules, runbooks.
- [Research report v3](docs/research/20261225-portfolio-optimization-techniques-v3.md) ([v2](docs/research/20261225-portfolio-optimization-techniques-v2.md), [v1](docs/research/20261225-portfolio-optimization-techniques.md)) — CVaR/Polars/benchmarks.
- [Design specification](docs/superpowers/specs/2026-12-25-portfolio-optimization-service-design.md) and [implementation plan](docs/superpowers/plans/2026-12-25-portfolio-optimization-service.md).
- [Automated test harness](tests/automated/README.md) — fuzz, soak, stress, cyber, post-mortem.
- [License](LICENSE.md) — MIT + No Capture License (MITNC-1.1).
- [README en Español](README.es.md).

---

## 13. Suggested production architecture

- **Edge:** HTTPS/TLS (Fly/Railway/cloud), WAF/DDoS protection, API gateway with OAuth/JWT/API keys, edge rate limiting and request body limits, restricted `/metrics` and docs per policy, optional Cloud Armor/CloudFront/API Management.
- **API/orchestration:** stateless FastAPI/Uvicorn containers across ≥2 instances/zones; one CPU-bound worker thread per request off the event loop; global concurrency throttle; 45 s deadline with HiGHS `time_limit`; graceful shutdown wait; `/health` + `/ready` probes; rolling/canary deploys with rollback.
- **Shared state:** Redis/Upstash (or equivalent) for distributed rate limits, daily quotas, idempotency records, and request dedupe across machines; sticky sessions only as fallback. In-memory POC stores are single-process.
- **Compute/model:** LP solver in-process for sample-sized universes; enforce asset/row/cell limits; for large/batch rebalances add a queue + worker pool (Cloud Tasks/PubSub/SQS) and object storage for inputs/outputs. Pin model/service versions; model governance sign-off and change control.
- **Data/privacy:** no persistence for synchronous requests; process in memory; no raw returns/keys in logs; optional encrypted audit metadata/retention if required; never store uploaded CSVs without policy/consent.
- **Observability:** Prometheus scrape of `/metrics` from private network/sidecar; structured logs shipped to Cloud Logging/CloudWatch/Log Analytics; SLO alerts (5xx, p95 latency, timeouts, fallback spikes, rate limiting); dashboards; tracing/request IDs; post-mortem artifact workflow.
- **CI/CD/IaC:** GitHub Actions: ruff, pyflakes, pytest, harness/static checks, Docker build, dependency/image CVE scanning, SBOM/signing; Terraform/Platform config; staged deploy with smoke tests (`/health`, sample optimize, docs), automatic rollback on failure.
- **Security:** secret manager + rotation (`fly secrets`, GSM/Secrets Manager), least-privilege IAM, non-root/read-only container filesystem, digest-pinned images, network policies, dependency updates, WAF/rate limits at edge, API key/OAuth enforcement, docs/metrics access controls.
- **Reliability/scaling:** SLO 99.9% availability, warm p95 < 2 s; autoscale on CPU/concurrency; load shedding with 429 under saturation; multi-region failover for critical use; regular fuzz/soak/load/security tests; capacity planning for worst-case near-limit LP solves (<45 s).
- **Future:** robust/DRO CVaR, EVaR/CDaR, robust mean estimation, benchmark-relative risk, transaction costs, async batch optimization, user accounts/quotas.

---

## 14. License

This project is licensed under the **MIT + No Capture License (MITNC-1.1)** — see [LICENSE.md](LICENSE.md) and <https://github.com/the-shop/mitnc>. MIT-style rights for non-Excluded Parties; **NC means No Capture, not NonCommercial** — commercial use, forks, and resale are allowed for non-Excluded Parties; certain AI labs matching the Excluded Party conduct lose the grant. Read the full text in [LICENSE.md](LICENSE.md).
