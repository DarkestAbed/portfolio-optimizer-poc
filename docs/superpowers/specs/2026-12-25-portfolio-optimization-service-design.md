# Portfolio Optimization Service — Design Specification

**Date:** 2026-12-25
**Status:** Proposed — awaiting human approval. No product code is written until this design is approved (Superpowers brainstorming gate).
**Software repo:** `/home/javi/Code/interviews/fintual-remote-r1/solution` (git, user "The Darkest Abed <thedarkestabed@gmail.com>")
**Research input:** `docs/research/20261225-portfolio-optimization-techniques.md` (in this repo; identical copy at workspace root `docs/research/`)
**Source exercise:** `20261225-fintual-problem.md`, Pregunta 1 (plus the production deployment/architecture expectations of Pregunta 2)

---

## 1. Intent and why

Fintual's exercise asks for a Python REST service that estimates an optimal portfolio from daily asset returns and publishes it publicly:

- `POST /optimize-portfolio`, `multipart/form-data`
- `file`: CSV of daily returns (tickers in header columns, dates in rows — matching `returns.csv`)
- `risk_level`: float, maximum allowed risk
- `max_weight`: float, maximum weight per asset
- Response: `{"optimal_portfolio": {"ticker": weight, ...}}`

The exercise leaves the risk metric, objective, and optimization model to us, and requires a repository with a README explaining the choice plus a publicly accessible deployed URL. Pregunta 2 asks for a scalable production architecture.

**Why this design:** we want a model that is financially defensible, numerically reliable, easy for a client to interpret, testable with TDD, and deployable as a small stateless service. The sample universe is 12 ETFs with 501 daily observations; the model must also behave correctly for arbitrary valid CSVs and clearly reject invalid or infeasible inputs.

**Success looks like:**

1. The exact sample `curl` returns HTTP 200 with all 12 tickers and finite weights satisfying the constraints.
2. The model uses `risk_level` and `max_weight` meaningfully (not silently ignored), and clearly reports infeasibility.
3. `pytest`, `ruff check`, and `pyflakes` pass in CI; tests follow TDD (failing test first).
4. README explains the method, units, formulas, assumptions, limitations, API, and how to run/test/deploy; includes the live URL.
5. The service is deployed to a public HTTPS URL with a tested Docker image, health checks, structured logging, and a reproducible CI/CD path.

---

## 2. Goals, non-goals, anti-goals

### Goals

- Implement the endpoint and contract below with strict input validation and deterministic output.
- Optimize a long-only, fully invested portfolio: maximum Sharpe ratio subject to an annualized volatility budget and a per-asset weight cap.
- Handle the sample CSV edge cases (unnamed first header cell, all-empty leading row, decimal returns, CRLF/BOM, whitespace).
- Report infeasible constraints as HTTP 422 with a machine-readable error code and useful message (e.g., minimum achievable volatility or required `max_weight >= 1/N`).
- Provide unit tests for parsing, math/optimizer, and API integration tests with `TestClient` on real solver code (no solver mocks).
- Provide `README.md`, `Dockerfile`, GitHub Actions CI, and deployment instructions/configuration for Cloud Run (primary) with Fly.io as an exercise fallback.
- Keep the code small, layered by responsibility (HTTP vs domain parsing vs optimization), and easy to hold in context.

### Non-goals (v1)

- Authentication, API keys, user accounts, multi-tenancy, billing, quotas (gateway-level future work).
- Persistence/database, historical audit storage, client data retention.
- Frontend, dashboard, batch/bulk optimization, scheduled rebalancing.
- Short selling, leverage, transaction costs, taxes, turnover constraints, liquidity constraints.
- Benchmark-relative risk (beta/tracking error), Black-Litterman views, factor models, robust optimization.
- CVaR/VaR risk metric in v1 (documented extension; see research report).
- Real-time market data ingestion; the only input is the uploaded CSV.
- A full separate Pregunta 2 deliverable document (the spec includes the production architecture summary; Pregunta 2 can expand it later).

### Anti-goals (failure modes we must prevent)

- Returning weights that violate `sum=1`, `w >= 0`, `w <= max_weight`, or `vol <= risk_level` beyond tolerance.
- Silently ignoring `risk_level` or `max_weight`, or accepting an infeasible problem without a clear error.
- Returning `NaN`, `Infinity`, missing tickers, or duplicate ticker keys.
- HTTP 500 for malformed client input; leaking stack traces or raw client return data in responses/logs.
- Hand-rolling a general-purpose LP/QP/SOCP solver in production.
- Nondeterministic outputs for identical inputs (e.g., unseeded randomness).
- Over-engineering (microservices, queues, databases, Kubernetes) for one stateless synchronous endpoint.

---

## 3. Constraints and project-wide requirements

- **Language/runtime:** Python 3.14 (existing `.venv` via `uv`, `.python-version` = 3.14). Lock with `uv.lock`; CI and Docker use `uv sync --frozen`.
- **Existing bootstrap:** `solution/` has FastAPI, Uvicorn, PyTest, httpx, ruff, pyflakes as dependencies/dev-dependencies. Follow established `pyproject.toml` config (`py314`, line length 100, ruff rules `E,F,I,UP,B`, pytest `testpaths=["tests"]`).
- **Runtime dependencies to add:** `python-multipart` (FastAPI Form/File parsing), `numpy`, `cvxpy`. Keep `fastapi`, `uvicorn`. No pandas/PyPortfolioOpt/Riskfolio-Lib/skfolio in runtime.
- **Dev dependencies:** existing `pytest`, `httpx`, `ruff`, `pyflakes`; no additional test framework required.
- **Numeric conventions:**
  - Returns in CSV are decimal daily simple returns (e.g., `-0.00668`), not percentages.
  - `TRADING_DAYS = 252`.
  - Expected returns: arithmetic annualized mean `mu = mean(R, axis=0) * 252`.
  - Covariance: sample covariance `cov = np.cov(R, rowvar=False, ddof=1) * 252` (for `N=1`, `R[:,0].var(ddof=1)*252` as a 1x1 matrix). No shrinkage in v1 (documented future work).
  - Risk: annualized portfolio volatility `sqrt(w^T cov w)` (decimal; `0.15` = 15%).
  - Risk-free rate: `rf = 0.0` (not supplied by the contract; documented).
  - Constraints: `sum(w)=1`, `0 <= w_i <= max_weight`, `sqrt(w^T cov w) <= risk_level`.
  - Objective: maximum Sharpe `mu^T w / sqrt(w^T cov w)` subject to the constraints (see section 5.3).
- **Numeric tolerances:** `FEASIBILITY_TOL = 1e-6` for final post-checks (sum, bounds, risk); `WEIGHT_CLAMP_EPS = 1e-9`; Dinkelbach `SHARPE_TOL = 1e-9`, `MAX_ITER = 50`; solver `CLARABEL`.
- **Determinism:** same input bytes and form values produce numerically identical weights. Solver settings fixed; no randomness.
- **Pytest import path:** add `pythonpath = ["."]` to `[tool.pytest.ini_options]` in `pyproject.toml` (alongside existing `testpaths = ["tests"]` and `addopts = "-ra"`) so `import app...` works without packaging the project.
- **Limits/defaults (env-configurable, document in README):** `MAX_UPLOAD_BYTES=5_242_880` (5 MiB), `MAX_ASSETS=500`, `MAX_OBSERVATIONS=100_000`; reject beyond limits with 422 (file size 413).
- **API response shape:** top-level key `optimal_portfolio` only; all CSV tickers present, in header order, including zero weights. Do not add extra top-level keys to the 200 response.
- **No secrets required** by the service; deployment uses platform IAM/OIDC in CI (no long-lived cloud keys committed).
- **Git:** work happens in `solution/` on a feature branch (not `master`) once implementation starts; commits by "The Darkest Abed <thedarkestabed@gmail.com>".

---

## 4. Approaches considered and chosen

The risk metric and objective are free choices in the exercise. We evaluated four real alternatives (details, formulas, and benchmarks in the research report):

| Approach | Risk metric | Objective | Pros | Cons | Verdict |
|---|---|---|---|---|---|
| **A (chosen)** | Annualized volatility | Max Sharpe under vol cap + weight cap | Uses `risk_level` as hard budget; standard "optimal portfolio"; convex SOCP via Dinkelbach; more diversified than max-return; best OOS Sharpe in our illustrative split | Sharpe ratio needs zero-vol edge handling; estimation error still applies | **Recommended** |
| B | Annualized volatility | Max expected return under vol cap + weight cap | Simplest convex QP; `risk_level` binds meaningfully; easy to explain | Concentrates in high historical-mean assets; worst OOS Sharpe/risk in split; estimation-error sensitive | Good fallback; not default |
| C | CVaR at 95% (daily) | Min CVaR or max return under CVaR cap | Coherent; convex LP; captures fat tails | Less intuitive units (daily tail loss vs annualized vol); sample `risk_level=1.0` meaningless; alpha/horizon contract complexity | Documented extension |
| D | Annualized volatility | Min variance only | Most robust OOS risk; no expected-return estimation | `risk_level` does not change weights (only feasibility); ignores client's risk budget; always same portfolio for given universe/cap | Rejected |

**Decision:** Approach A. `risk_level` is annualized volatility in decimal (sample `1.0` is a loose cap; documented). The objective is constrained max Sharpe with `rf=0`. When the risk cap binds, the Dinkelbach SOCP optimum lies on the risk-budget boundary and coincides with the maximum-return portfolio at that volatility (verified: `risk_level=0.095` matched max-return-at-0.095 to `1.1e-5`; `risk_level=0.05` infeasible; `risk_level=1.0` matched PyPortfolioOpt max-Sharpe). If the cap is non-binding, the result is the tangency portfolio under the weight cap.

**Why not CVaR now:** stronger tail-risk story, but the contract's scalar `risk_level` and intuitive units favor volatility for v1; CVaR can be added later as an explicit metric option (e.g., a query/form parameter with fixed 95% confidence and clear units).

**Open confirmation for the human partner:** approve the risk metric/units and objective (Approach A). If the user prefers B, C, or D, the contract math and tests change before implementation.

---

## 5. Design decisions

### 5.1 API contract

**Endpoint:** `POST /optimize-portfolio`

- Content type: `multipart/form-data`.
- Form fields (FastAPI `Form`/`UploadFile`):
  - `file`: required file upload; CSV bytes.
  - `risk_level`: required float; `0 < risk_level <= 10.0`. Semantics: maximum annualized portfolio volatility, decimal (e.g., `0.15` = 15%, `1.0` = 100%).
  - `max_weight`: required float; `0 < max_weight <= 1.0`. Semantics: maximum weight of any single asset.
- Validation errors for form fields/missing fields produce HTTP 422 with normalized structured body (see 5.2).

**Success response:** HTTP 200, `Content-Type: application/json`:

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.15,
    "FTEC US Equity": 0.0,
    "...": 0.0
  }
}
```

- All tickers from the CSV header appear as keys, in CSV header order, including zero weights.
- All values are finite JSON numbers (no NaN/Infinity); weights satisfy constraints within `FEASIBILITY_TOL`.
- No rounding to a fixed number of decimals is applied (rounding could break `sum=1` or `max_weight`); tests compare with tolerance. (A future UI can format.)
- No extra top-level keys in this endpoint's response.

**Other endpoints:**

- `GET /health` -> `200 {"status": "ok"}` (liveness; no solver dependency).
- `GET /ready` -> `200 {"status": "ready"}` (readiness).
- `/docs` and `/openapi.json` from FastAPI (enabled; note in README; can be restricted at the gateway in production).

**Example (must work in acceptance test):**

```bash
curl -X POST http://<URL>/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

**Error contract:**

- Structured domain/validation error body:
  ```json
  {"detail": {"code": "infeasible_risk_level", "message": "risk_level 0.05 is below the minimum achievable annualized volatility 0.0949 for max_weight=0.15"}}
  ```
- HTTP status mapping:
  - `422` — form validation, malformed/invalid CSV, insufficient/degenerate data, limits exceeded, infeasible constraints.
  - `413` — upload exceeds `MAX_UPLOAD_BYTES` (`code: "file_too_large"`).
  - `500` — unexpected internal failure or solver failure not attributable to input (`code: "internal_error"` or `"solver_failure"`); details only in server logs, never in the response.
- Error codes (stable strings, pinned in tests):
  - `validation_error` — missing/invalid form field or type (including FastAPI `RequestValidationError`, normalized via exception handler).
  - `invalid_csv` — empty file, undecodable/non-CSV structure, wrong row width, blank/duplicate ticker, non-numeric value, partial missing cell.
  - `non_finite_value` — `NaN`/`Inf`/`-Inf` numeric value.
  - `insufficient_data` — fewer than 2 return rows or no assets.
  - `limit_exceeded` — exceeds `MAX_ASSETS` or `MAX_OBSERVATIONS`.
  - `degenerate_returns` — minimum achievable annualized volatility is zero (`<= ZERO_VOL_EPS`), so the Sharpe ratio is undefined (for example, all assets have constant returns or a riskless combination exists); see 5.3.
  - `infeasible_max_weight` — `N * max_weight < 1` (with tolerance); message states `max_weight must be at least 1/N = ...`.
  - `infeasible_risk_level` — `risk_level` below the minimum achievable volatility under the weight bounds; message includes the computed minimum achievable annualized volatility.
  - `file_too_large` — 413.
  - `solver_failure` / `internal_error` — 500 (including Dinkelbach non-convergence and final post-check failure).
- FastAPI-generated `RequestValidationError` must be caught and normalized to the structured `validation_error` shape so clients see one error format. `HTTPException` raised by domain mapping uses the structured shape too.

### 5.2 CSV parsing and validation

Use stdlib `csv` (no pandas). Input is bytes from `UploadFile`:

1. Read in chunks up to `MAX_UPLOAD_BYTES + 1`; if exceeded, raise `file_too_large` (413). Decode with `utf-8-sig` (accepts BOM); on decode failure raise `invalid_csv`.
2. Parse with `csv.reader`. Strip whitespace from ticker header cells; ignore an optional blank first cell (date/index header). Tickers = header cells from index 1 onward.
   - Must have at least 1 ticker; no blank ticker after strip; no duplicate tickers (case-sensitive, as in the file); otherwise `invalid_csv`.
   - More than `MAX_ASSETS` -> `limit_exceeded`.
3. Data rows:
   - Skip rows where every cell after the first is empty/whitespace (handles the sample's 2023-05-15 all-empty row). Also skip completely empty rows.
   - For any non-empty row: row length must equal `N + 1`; date/index cell (column 0) is not parsed as a date, but must be present as a cell (empty index cell is tolerated); all return cells must be non-empty, parse as finite floats; otherwise `invalid_csv` (non-numeric/empty) or `non_finite_value` (`nan`/`inf`).
   - Preserve row order (assumed chronological; dates are not used in the math).
   - More than `MAX_OBSERVATIONS` -> `limit_exceeded`.
   - Fewer than 2 return rows -> `insufficient_data`.
4. Return a domain object: `tickers: list[str]` (header order), `returns: np.ndarray` shape `(T, N)`, dtype `float64`.
5. Sample-compatibility acceptance: parsing `returns.csv` yields `N=12`, `T=501`, first ticker `"SPY US Equity"`, last `"CEMB US Equity"`, no missing rows. CRLF, UTF-8 BOM, surrounding whitespace in tickers/cells, and an all-empty leading row are accepted.

Orientation: implement the sample orientation (dates as rows, tickers as columns). Transposed/ticker-rows CSV support is out of scope and documented as unsupported (return `invalid_csv` if it cannot be parsed).

### 5.3 Optimization model and algorithm

**Inputs:** `R` `(T, N)`, `risk_level`, `max_weight`.

**Estimated inputs:**

- `mu = R.mean(axis=0) * 252`
- `cov = sample covariance (ddof=1) * 252`; symmetrize `cov = (cov + cov.T) / 2`; for `N=1`, `cov = [[R[:,0].var(ddof=1) * 252]]`.
- All values must be finite (otherwise `non_finite_value` / `invalid_csv`).

**Feasibility checks (before optimization):**

1. `max_weight * N >= 1 - FEASIBILITY_TOL`; else `infeasible_max_weight` (422) with message `"max_weight must be at least 1/N = {1/N:.6f}"`.
2. Solve GMV QP: `min w^T cov w` s.t. `sum(w)=1`, `0 <= w <= max_weight`, using CVXPY/CLARABEL.
   - If status is not `optimal`/`optimal_inaccurate`: `solver_failure` (500), unless clearly input-infeasible (then `infeasible_max_weight`).
   - Compute `min_vol = sqrt(max(gmv_w^T cov gmv_w, 0))`.
   - If `min_vol > risk_level + FEASIBILITY_TOL`: `infeasible_risk_level` (422) with message containing `min_vol` rounded to at least 4 decimals.
   - This GMV solve also supplies the initial feasible point and handles `N=1`.
3. For `N=1`: if feasible (`max_weight >= 1`, `risk_level >= asset vol`), return `[1.0]` directly (after `risk_level` check). No Dinkelbach needed.

**Zero-volatility/degenerate handling:**

- Define `ZERO_VOL_EPS = 1e-12`.
- If `min_vol <= ZERO_VOL_EPS` (all feasible portfolios effectively riskless, e.g., all-zero/constant returns, or a riskless combination satisfies the weight bounds, including a single zero-vol asset), the Sharpe ratio is undefined. Reject with `DomainError(code="degenerate_returns", status_code=422)` and message `"minimum achievable annualized volatility is zero; Sharpe ratio is undefined"`. Do not invent an arbitrary fallback allocation.
- This check runs after the GMV solve and before Dinkelbach. Because every feasible portfolio has volatility `>= min_vol > ZERO_VOL_EPS`, a Dinkelbach candidate cannot have vol `<= ZERO_VOL_EPS`; if it does due to numerical error, treat it as `solver_failure` (500) rather than returning an unverified portfolio.

**Dinkelbach constrained max-Sharpe algorithm (`rf = 0`):**

- Feasible set `F = {w: sum(w)=1, 0 <= w_i <= max_weight, sqrt(w^T cov w) <= risk_level}`; verified non-empty by GMV check.
- Build a PSD factor `F_mat` such that `cov ≈ F_mat @ F_mat.T` (use `np.linalg.eigh(cov)`, clip negative eigenvalues to 0, `F_mat = eigvecs * sqrt(clipped_eigvals)`; this handles singular/rank-deficient covariance; do not use raw Cholesky which fails on singular matrices).
- Initialize `k = mu^T w_gmv / sqrt(w_gmv^T cov w_gmv)` (GMV point; if vol <= eps use 0.0).
- For up to `MAX_ITER = 50`:
  - Solve SOCP with CVXPY/CLARABEL:
    `maximize mu^T w - k * ||F_mat^T w||_2`
    subject to `sum(w) == 1`, `w >= 0`, `w <= max_weight`, `||F_mat^T w||_2 <= risk_level`.
    Note: `||F_mat^T w||_2 = sqrt(w^T cov w)`; do not use `||F_mat w||_2` unless the factor is symmetric (a verified bug source).
  - If status not in `("optimal", "optimal_inaccurate")`: `solver_failure` (500); if status is `infeasible`, `infeasible_risk_level` (422) (should be pre-empted by GMV check).
  - Extract `w_candidate = np.clip(np.asarray(w.value, dtype=float).ravel(), 0.0, None)`; compute `vol = sqrt(max(w_candidate @ cov @ w_candidate, 0.0))`.
  - If `vol <= ZERO_VOL_EPS`: `solver_failure` (500) (numerical anomaly; pre-checked `min_vol > ZERO_VOL_EPS`).
  - `k_new = float(mu @ w_candidate / vol)`.
  - If `abs(k_new - k) <= SHARPE_TOL`: set final weights = `w_candidate`, stop.
  - `k = k_new`.
- If max iterations (`MAX_ITER = 50`) are reached without convergence: raise `solver_failure` (500); do not silently return a suboptimal iterate. (On the sample dataset, convergence occurs in well under 10 iterations.)

**Post-processing and post-conditions (always applied before response):**

1. Clamp `w_i < WEIGHT_CLAMP_EPS` to `0.0`; clamp any `w_i > max_weight` only if within `FEASIBILITY_TOL`, else fail.
2. If `abs(sum(w) - 1) <= FEASIBILITY_TOL`, renormalize `w = w / sum(w)`; else `solver_failure`.
3. Recompute with NumPy on the original `R`:
   - `abs(sum(w) - 1) <= FEASIBILITY_TOL`
   - `all(w >= 0)` and `all(w <= max_weight + FEASIBILITY_TOL)`
   - `sqrt(w @ cov @ w) <= risk_level + FEASIBILITY_TOL`
   - all weights finite.
   If any check fails -> `solver_failure` (500) (never return invalid weights).
4. Map to `{ticker: float(weight)}` in header order; include zeros.

**Why these choices:** convex SOCP with a single solver, deterministic initialization, explicit feasibility diagnostics, and an independent NumPy post-check. The Dinkelbach transformation avoids non-convex fractional objectives; the risk cap is a convex SOC constraint; the weight cap and budget are linear.

### 5.4 Code structure and responsibilities

Keep a modular monolith in `solution/`:

```
app/
  __init__.py
  main.py                  # create_app(settings), FastAPI wiring, exception handlers, health routes
  config.py                # Settings dataclass + from_env()
  errors.py                # DomainError(code, message, status_code) and mappings
  api/
    __init__.py
    routes.py              # POST /optimize-portfolio (sync def -> threadpool), GET /health, /ready
    schemas.py             # OptimizePortfolioResponse pydantic model
  domain/
    __init__.py
    csv_parser.py          # parse_returns_csv(raw: bytes, settings) -> ReturnsData(tickers, returns)
    optimizer.py           # optimize_portfolio(returns, risk_level, max_weight, settings) -> weights
                           # helpers: compute_mu_cov, solve_gmv, solve_max_sharpe_dinkelbach, post_check
tests/
  conftest.py              # app/test client fixtures, settings override factory, CSV builders
  fixtures/returns.csv     # copy of the exercise CSV for API/golden tests
  domain/test_csv_parser.py
  domain/test_optimizer.py
  api/test_api.py
```

- **`app/main.py`:** `create_app(settings: Settings | None = None) -> FastAPI`; registers routes and exception handlers (`DomainError`, `RequestValidationError`, fallback 500 handler). Route `optimize_portfolio` is a regular `def` (FastAPI runs it in a threadpool; solver is CPU-bound).
- **`app/config.py`:** frozen dataclass `Settings` with fields: `max_upload_bytes`, `max_assets`, `max_observations`, `trading_days=252`, `solver_max_iter=50`, `sharpe_tol=1e-9`, `feasibility_tol=1e-6`, `weight_clamp_eps=1e-9`; `Settings.from_env()` reads `MAX_UPLOAD_BYTES`, `MAX_ASSETS`, `MAX_OBSERVATIONS` (defaults above). Inject into app factory for tests (e.g., tiny upload limit).
- **`app/domain/csv_parser.py`:** pure function; no FastAPI imports; raises `DomainError` with codes above; returns dataclass `ReturnsData(tickers: list[str], returns: np.ndarray)`.
- **`app/domain/optimizer.py`:** pure function on NumPy arrays; no FastAPI imports; raises `DomainError`; returns `np.ndarray` weights in input order. Keep solver calls in small helpers for unit testing. Remove the uv-init placeholder `main.py` (do not ship it alongside `app/`).
- **`app/errors.py`:** `class DomainError(Exception)` with `code: str`, `message: str`, `status_code: int = 422`.
- **No DI framework, no repository/service layer, no database.** The app has no global mutable state; settings are read per app instance.
- **README** at `solution/README.md` (replace placeholder): method explanation and why, formulas and units, CSV format, API/curl/response, error codes, local run/test/lint commands, deployment/live URL, limitations, Pregunta 2 architecture link/summary.
- **Docker/CI files:** `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`, optional `.github/workflows/deploy.yml` (see 5.7).

### 5.5 TDD and testing strategy

Follow Superpowers TDD strictly: for every behavior, write one failing test, run it and verify the expected failure, write minimal code to pass, rerun, refactor, commit. Tests use real code and the real CVXPY solver; no mocks of parsing/math/solver. Pure-Python metric helpers in tests (or a small test utility) may independently recompute volatility/return from returned weights.

**Unit tests — CSV parser (`tests/domain/test_csv_parser.py`):**

- Valid small CSV with dates rows/tickers columns returns correct tickers and float matrix.
- Sample-shaped CSV edge cases: unnamed first header cell, all-empty leading row skipped, CRLF, UTF-8 BOM, whitespace around tickers/values.
- Error cases with exact codes: empty file; header only (no data); non-numeric cell; partial missing cell; `nan`/`inf`/`-inf`; blank ticker; duplicate ticker; wrong row width; no ticker columns; `< 2` return rows; > max assets/observations; upload byte limit.
- Dates are preserved as optional metadata or ignored; optimization order is file order.

**Unit tests — optimizer (`tests/domain/test_optimizer.py`):**

- 2 uncorrelated assets, diagonal covariance, `max_weight=1`, high `risk_level`: analytic tangency weights `w_i ∝ mu_i / cov_ii` (when both positive) — verify weights and Sharpe.
- Identical assets (same mu/variance, correlation 1): equal weights when `max_weight=0.5`; singular covariance handled by PSD factor; constraints hold.
- Weight cap binding: 3 assets, `max_weight=0.4`; every weight `<= 0.4 + tol`, sum 1.
- Risk cap non-binding (`risk_level=1.0`, sample CSV): result matches unconstrained max-Sharpe under weight cap (cross-check with independent SciPy SLSQP implementation of the fractional objective or known analytic case).
- Risk cap binding (`risk_level=0.095`, sample CSV): vol ≈ 0.095 within tolerance, and result matches max-return-at-0.095 (cross-check via an independent CVXPY max-return model in the test or synthetic case).
- Infeasible `max_weight=0.05` on 12 assets -> `DomainError(code="infeasible_max_weight")`.
- Infeasible `risk_level=0.05` on sample -> `DomainError(code="infeasible_risk_level")` with minimum vol in message; `risk_level=0.10` feasible.
- `N=1`: `max_weight=1.0`, `risk_level >= vol` -> `[1.0]`; `max_weight=0.5` -> `infeasible_max_weight`.
- Zero-volatility/degenerate returns: all-constant/all-zero returns and a single zero-vol asset -> 422 `degenerate_returns` (minimum achievable volatility is zero; Sharpe undefined).
- Post-conditions on every returned portfolio in tests: finite, sum=1 within 1e-6, `0 <= w <= max_weight + 1e-6`, `vol <= risk_level + 1e-6`; recomputed with pure-Python reference functions (`portfolio_vol` etc.) agrees with NumPy within 1e-9.
- Determinism: same inputs twice -> arrays equal (`np.array_equal` or allclose with 0 tolerance/tight).
- Validation guards in optimizer: non-finite mu/cov, non-positive risk_level/max_weight (if called directly), malformed shapes -> `DomainError`/`ValueError` as pinned by implementation.

**Integration tests — API (`tests/api/test_api.py`, `TestClient`):**

- `GET /health`, `GET /ready` -> 200 and expected JSON.
- Sample `returns.csv` + `risk_level=1.0`, `max_weight=0.15` -> 200; `optimal_portfolio` has exactly the 12 tickers in order; all values finite; constraints hold; repeated request gives same JSON.
- Binding caps: `risk_level=0.15`, `risk_level=0.10`, `max_weight=0.10` -> 200 and constraints hold; `risk_level=0.095` -> 200 vol≈0.095.
- Infeasible: `max_weight=0.05` -> 422 `infeasible_max_weight`; `risk_level=0.05` -> 422 `infeasible_risk_level`.
- Missing `file`/`risk_level`/`max_weight` -> 422 `validation_error`; invalid form values (`risk_level=0`, negative, >10, non-numeric; `max_weight=0`, negative, >1, non-numeric) -> 422 `validation_error`.
- Malformed uploads: empty file, garbage text, non-numeric, NaN/Inf, partial missing, duplicate ticker, insufficient rows -> 422 with correct structured code; response never contains Python tracebacks.
- Oversized file: app instance with `max_upload_bytes` small -> 413 `file_too_large`.
- `max_weight` cap and `risk_level` behavior verified through the HTTP response (not just domain tests).
- BOM/CRLF/whitespace/leading-empty-row sample variant -> 200.
- OpenAPI includes `/optimize-portfolio` (optional smoke test).

**Verification commands (must be green before completion):**

```bash
uv run ruff check .
uv run pyflakes app tests
uv run pytest
```

**Performance:** no flaky timing assertions in the test suite; optionally record a local benchmark in README (sample solve is milliseconds warm; cold start dominated by imports).

### 5.6 README and documentation requirements

`solution/README.md` must include:

- Project summary and live service URL (once deployed).
- Chosen model: risk metric = annualized volatility (decimal units), objective = max Sharpe under risk budget and `max_weight` cap, long-only fully invested; formulas for `mu`, `cov`, volatility, Sharpe, constraints; `rf=0`; `TRADING_DAYS=252`; solver CVXPY/CLARABEL + Dinkelbach.
- Why this model vs alternatives (short version of research report section 4).
- CSV format and assumptions (dates rows, tickers columns, decimal returns, all-empty rows skipped, unordered dates not checked).
- API contract, curl example, success response, error codes, limits.
- Local development: `uv sync`, `uv run uvicorn app.main:app --reload`, `uv run pytest`, `uv run ruff check .`, `uv run pyflakes app tests`.
- Limitations: historical estimate not a forecast; single-period, no transaction costs/taxes/shorting; estimation error; CVaR/Black-Litterman/robust methods as future work.
- Deployment instructions and URL (Cloud Run primary; Fly.io fallback).
- Brief Pregunta 2 production architecture summary (or link to a separate doc if added later).

### 5.7 Deployment and production architecture

**Docker image:**

- Multi-stage or slim base using Python 3.14 (`python:3.14-slim` or official uv Python image), pinned; copy `pyproject.toml` + `uv.lock`; `uv sync --frozen --no-dev` (runtime deps only); copy `app/`; run as non-root user; set `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; expose 8000; CMD `uvicorn app.main:app --host 0.0.0.0 --port 8000` from the venv.
- `.dockerignore`: `.venv`, `.git`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `tests`? (tests can be excluded from runtime image or kept; keep image small), docs, local caches.
- Healthcheck using `/health` (platform-level probe; Dockerfile HEALTHCHECK optional).
- Test image build and container locally (`docker build`, `docker run -p 8000:8000`, curl sample) before deploy.

**Primary deployment target: Google Cloud Run** (managed containers, HTTPS, scale-to-zero, IAM, Cloud Logging/Monitoring, simple autoscaling; good fit for a stateless single endpoint). Document exact commands in README:

- Enable Artifact Registry/Cloud Run APIs; create repo; build/push image (Cloud Build or GitHub Actions); `gcloud run deploy portfolio-optimizer --image ... --region ... --allow-unauthenticated --port 8000 --memory 1Gi --cpu 1 --min-instances 0 --max-instances N --timeout 30s --set-env-vars MAX_UPLOAD_BYTES=...,MAX_ASSETS=...,MAX_OBSERVATIONS=...`.
- Configure Cloud Run request timeout/concurrency; start with 1 vCPU/1 GiB, measure memory/latency, tune; scale-to-zero acceptable for demo; min-instances >=1 for production latency.
- Fallback for the exercise URL if GCP credentials are unavailable: **Fly.io** (`fly launch` with Dockerfile, `fly deploy`, public HTTPS URL) or Render/Railway; document whichever is used and put URL in README. If actual deployment credentials are unavailable at implementation time, deliver a verified local Docker build plus exact deploy commands and flag the missing credential as the only blocker; still target a public URL.

**CI/CD (GitHub Actions):**

- `ci.yml` on push/PR: checkout; install uv; Python 3.14; `uv sync --frozen`; `uv run ruff check .`; `uv run pyflakes app tests`; `uv run pytest`; optional `docker build` smoke.
- `deploy.yml` on `master` (after CI): authenticate to GCP via Workload Identity Federation (OIDC, no long-lived keys), build/push to Artifact Registry, `gcloud run deploy`, then smoke test `/health` and a sample `POST /optimize-portfolio` (using `tests/fixtures/returns.csv` or a small fixture) asserting 200 and constraints. Branch protection requires CI checks.
- If deploying to Fly.io instead, use `superfly/flyctl-actions` with a `FLY_API_TOKEN` secret; document setup.

**Production architecture (Pregunta 2 summary):**

- **Edge:** HTTPS/TLS terminated by platform; WAF/rate limiting (Cloud Armor/API Gateway/Cloudflare); API auth (API key/OAuth/JWT) for real clients; request size limits; CORS disabled by default.
- **API layer:** stateless FastAPI/Uvicorn containers behind managed load balancer; autoscaling by CPU/concurrency; rolling/revision traffic splitting; readiness/liveness probes; timeouts; one CPU-bound solver per request off the event loop (threadpool/multiple workers).
- **Compute:** small CPU instances; CVXPY/NumPy in-process. For large universes/batch rebalancing, offload to a queue + worker pool (Cloud Tasks/PubSub/SQS) — not needed for synchronous 12-asset calls.
- **Data:** no database/persistence for v1; client returns processed in memory and not logged. If audit/analytics are required later, store metadata/results asynchronously in encrypted object storage/warehouse with retention policy.
- **Observability:** structured JSON logs with request id, endpoint, status, asset/observation counts, solver status, duration, error code (no raw returns); metrics: request count, latency p50/p95/p99, 4xx/5xx, solver duration, infeasible rate, payload size; alerts on 5xx rate/latency/availability; optional OpenTelemetry tracing; cloud-native dashboards.
- **Security:** non-root container, pinned lockfile, dependency/image vulnerability scanning in CI, no stack traces to clients, strict input parsing and limits, no secrets in repo; platform IAM for deploy.
- **SLOs (proposal to measure):** 99.9% availability; p95 warm latency < 2 s for a 12-asset/501-row request; timeout 30 s; error budget excludes 4xx client errors. Tune after load testing.
- **IaC/ops:** Terraform (or gcloud scripts) for Artifact Registry, Cloud Run service, IAM, monitoring; rollback via Cloud Run revisions; cost controls max instances; scale-to-zero for demo.

### 5.8 What is left to the builder / plan

The implementation plan (created with `superpowers:writing-plans` after this spec is approved) will specify exact task order, file names, function signatures, test code, and commit boundaries. The spec leaves to the plan/builder:

- Exact internal helper names/signatures beyond the module boundaries above, and exact test function names.
- Exact CI YAML and Terraform/Cloud Run scripts; choice of deployment provider based on credentials (Cloud Run primary, Fly.io fallback).
- How to copy the research report into `solution/docs/research/` for the deliverable repo.
- Minor style choices consistent with `pyproject.toml` (ruff/pyflakes/pytest); delete/replace the uv-init placeholder `main.py` and README placeholder; add `pythonpath = ["."]` to pytest options.

**Planned execution flow after approval:**

1. Invoke `superpowers:writing-plans` to write `docs/superpowers/plans/2026-12-25-portfolio-optimization-service.md` with bite-sized TDD tasks (parser -> optimizer -> API -> README -> Docker/CI/deploy).
2. Execute on a feature branch in `solution/` using Superpowers TDD/executing-plans (no product code before failing tests; commit per task; run full suite/lint).
3. Add dependencies via `uv add` (`python-multipart`, `numpy`, `cvxpy`), update `uv.lock`.
4. Build/test Docker image, deploy to public URL, verify sample curl, update README.
5. Final verification: `ruff check`, `pyflakes`, `pytest`, live smoke test, README accuracy, git status clean.

---

## 6. Open confirmation items (for the human partner)

These are decisions that materially change what gets built; they are proposed with a recommendation and are pending the approval that gates the plan:

1. **Risk metric and units:** annualized portfolio volatility, decimal (`0.15` = 15%, `1.0` = 100%). Confirm, or switch to CVaR95 daily loss (Approach C) or another metric.
2. **Objective:** maximum Sharpe ratio (`rf=0`) subject to `vol <= risk_level` and `w_i <= max_weight`, long-only fully invested. Confirm, or choose max return under risk cap (B) or min variance (D).
3. **Production deployment target:** Cloud Run primary / Fly.io fallback (subject to available credentials). Confirm or specify another platform (AWS ECS Fargate, etc.).

Everything else above is a designer/builder call recorded so the plan can be written without further questions.

---

## 7. Traceability to research report

- Dataset facts, formulas, metric comparison, library versions/API gotchas, benchmarks, and backtest: `docs/research/20261225-portfolio-optimization-techniques.md` sections 1-4.
- Service/API/deployment research: research report section 5.
- Superpowers workflow: brainstorming -> this spec -> (after approval) writing-plans -> TDD execution -> verification-before-completion -> deployment.
