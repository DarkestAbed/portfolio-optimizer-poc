# Portfolio Optimization Service — Design Specification (v2)

**Date:** 2026-12-25
**Version:** 2.0 — supersedes v1 of this file. All v1 approach decisions are replaced by the v2/v3 research and the confirmed decisions below.
**Status:** Design updated from user-confirmed decisions; ready for final review, then `superpowers:writing-plans`. No product code is written until implementation begins under TDD.
**Software repo:** `/home/javi/Code/interviews/fintual-remote-r1/solution` (git, user "The Darkest Abed <thedarkestabed@gmail.com>")
**Research inputs:** `docs/research/20261225-portfolio-optimization-techniques-v3.md` (authoritative), plus v2 and v1 for metric/package background.
**Confirmed decisions (user, 2026-12-25):** Polars `has_header=True` pipeline + reserved duplicate handling; custom error classes incl. explicit NaN/Inf alerts; admin-key runtime overrides; runtime `.env` API-key validation/roles; fallback chain and response signalling; CVaR95 empirical risk metric + max return/CVaR95 ratio LP objective.

---

## 1. Intent and why

Fintual's Pregunta 1 asks for a Python REST service that receives daily asset returns (CSV), `risk_level`, and `max_weight` via multipart form data on `POST /optimize-portfolio`, returns optimal portfolio weights as JSON, includes a README explaining the model, and is deployed to a public URL. Pregunta 2 asks for a scalable production architecture.

This v2 design is production-oriented rather than fitted to the sample `returns.csv`:

- **Risk model:** empirical CVaR95 (Rockafellar-Uryasev LP), which is coherent, convex, tail-sensitive, and needs no covariance/normality assumption.
- **Objective:** maximum expected return / CVaR95 ratio under the CVaR95 budget (`risk_level`), full investment, long-only, and per-asset cap (`max_weight`), solved by Dinkelbach LPs with SciPy's built-in HiGHS solver.
- **I/O:** Polars with `has_header=True` strictly; all headers are tickers (after the date/index column); exhaustive validation; custom error classes; no pandas.
- **Guardrails:** strict CSV extension, upload/size/shape limits, 45 s deadline -> 504, safe error mapping/no code execution, optional runtime API keys with roles/features, admin-only payload overrides with hard ceilings.
- **Fallbacks:** deterministic, explicitly signalled chain (CVaR ratio -> max-return-under-cap LP -> min-CVaR seed); never silent; never used for invalid input, auth, or timeout.

**Success criteria:**

1. The sample `curl` (`risk_level=1.0`, `max_weight=0.15`) returns 200 with all 12 tickers in header order and weights satisfying sum=1, `0 <= w <= max_weight`, and CVaR95 <= `risk_level`.
2. Invalid/unsafe/incomplete inputs return structured 4xx errors with custom codes/messages; NaN/Inf errors name offending tickers/dates; non-CSV files return 415.
3. Admin API key overrides are applied at runtime within hard ceilings; regular/anonymous overrides are rejected; invalid keys are rejected; no key secret is logged.
4. Fallback paths are computed, tested, and surfaced in `fallback` response JSON and headers; deadlines return 504.
5. `pytest`, `ruff check`, `pyflakes` pass; tests follow TDD (failing test first); README documents model/units/limits/headers/keys/fallbacks/errors/deployment; service is live at a public HTTPS URL.
6. Runtime dependencies stay minimal: fastapi, uvicorn, python-multipart, polars, numpy, scipy, python-dotenv. No CVXPY/PyPortfolioOpt/Riskfolio/skfolio/pandas in production.

---

## 2. Goals, non-goals, anti-goals

### Goals

- Implement the contract, validation, CVaR95 LP model, Dinkelbach fallback chain, Polars strict parser, custom error classes, API-key resolution, and admin overrides described below.
- Be dataset-agnostic: dynamic N/T, configurable default limits and hard ceilings, ISO date validation/sorting, no hard-coded sample values.
- Deterministic output for identical input + same service version/settings; pinned dependencies.
- Clear user communication: explicit error bodies/context, fallback metadata/headers, README/OpenAPI.
- Dockerized, CI-tested, deployed publicly with health checks, structured logs, and metrics.

### Non-goals (v2)

- Authentication requirement for the POC (API key header is optional; invalid provided keys are rejected when keys are configured).
- User accounts, billing, rate limiting in-app (gateway/edge concern), persistence/database, frontend.
- Short selling, leverage, transaction costs/taxes, turnover constraints, liquidity constraints.
- Benchmark-relative risk (beta/tracking error), Black-Litterman views, factor models, robust/DRO CVaR, EVaR, CDaR, multi-period rebalancing.
- Real-time market data; only uploaded CSV is used.
- Arbitrary algorithm-parameter overrides (alpha, solver, timeout) via payload; admin overrides are limited to four dataset limits.
- Full separate Pregunta 2 document (this spec includes the production architecture section).

### Anti-goals

- Reading CSV with `has_header=False` or treating the header row as data.
- Silent data imputation, silent fallback, silent constraint violations, or accepting NaN/Inf.
- Returning weights that fail sum/bounds/CVaR/finite post-checks.
- 500s for malformed client input; raw Polars exception text/data values in responses/logs; API key secrets in logs.
- Letting admin overrides exceed hard ceilings or raise the 45 s timeout.
- Hand-rolled LP solvers; runtime inclusion of heavy finance libraries; nondeterministic randomness.
- Returning a fallback result after the deadline instead of 5xx.

---

## 3. Confirmed decisions and project-wide constraints

### 3.1 Confirmed decisions (user, 2026-12-25)

1. **Header duplicate handling:** always read CSV with `has_header=True`; reject Polars reserved de-duplication suffix `_duplicated_\d+$`; catch `DuplicateError`; strip ticker names then reject blank/duplicates; document that tickers must not end with `_duplicated_<digits>`. No `has_header=False` anywhere.
2. **Admin overrides:** allowlisted optional multipart form fields `min_observations`, `max_assets`, `max_observations`, `max_cells`; only for keys with `admin_overrides` feature; validated against hard ceilings/floors; `max_upload_bytes` stays a global middleware/gateway limit, not a form override; timeout not overridable.
3. **API-key policy:** `X-API-Key` optional header; no header -> anonymous defaults; keys configured + provided invalid key -> 401; no keys configured -> open POC mode (header ignored); regular keys have configured features (POC none extra); admin key has `admin_overrides`. Keys/env loaded from non-committed `.env`/platform env at cold start.
4. **Fallback response shape:** normal 200 body is exactly `{"optimal_portfolio": {...}}`; fallback 200 body adds top-level `fallback` object; all 200 responses include `X-Optimization-Objective`, `X-Optimization-Fallback`, `X-CVaR95-Achieved` (plus `X-Request-ID`); errors use `{"detail": {"code", "message", "context"}}`; deadline/time-limit -> 504 `request_timeout`.
5. **Model:** empirical CVaR95 (RU, `alpha=0.05`, daily loss fraction) + max expected return / CVaR95 ratio via Dinkelbach LP; fallback chain as section 5.5; SciPy HiGHS only.

### 3.2 Dependencies and tooling

- **Python:** 3.14 (uv, `.venv`, `.python-version`); lock with `uv.lock`; CI/Docker `uv sync --frozen`.
- **Runtime dependencies to add:** `python-multipart`, `polars`, `numpy`, `scipy`, `python-dotenv`. Existing: `fastapi`, `uvicorn`. Explicitly excluded from runtime: `cvxpy`, `pyportfolioopt`, `riskfolio-lib`, `skfolio`, `pandas`, `arch`, `quantstats`, `pydantic-settings`.
- **Dev dependencies:** existing `pytest`, `ruff`, `pyflakes`; `httpx` currently installed but Starlette 1.11.2 `TestClient` emitted `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead`. Plan should add `httpx2` (PyPI 2.18.2 exists) and verify tests import/use `TestClient` without warnings; keep `httpx` only if required by tooling. No other test framework required.
- **Lint/test config:** ruff `py314`, line length 100, rules `E,F,I,UP,B`; pytest `testpaths=["tests"]`, `addopts="-ra"`, and add `pythonpath=["."]` so `import app...` works without packaging. Remove uv placeholder `main.py`; replace README placeholder.
- **Numeric constants (module-level, not env-overridable unless listed):**
  - `CVAR_ALPHA = 0.05` (tail probability; confidence 95%)
  - `CVAR_ZERO_EPS = 1e-12`
  - `FEASIBILITY_TOL = 1e-6`
  - `WEIGHT_CLAMP_EPS = 1e-9`
  - `DINKELBACH_MAX_ITER = 20`
  - `DINKELBACH_TOL = 1e-9`
  - `TRADING_DAYS = 252` (display/diagnostics only; CVaR model stays per-period)
  - `SOLVER_METHOD = "highs"`, `SOLVER_PRESOLVE = True`; no unknown HiGHS options.
- **Env defaults (exact names/values):**
  - `ENV_FILE=.env`
  - `DEFAULT_MIN_OBSERVATIONS=60`
  - `DEFAULT_MAX_ASSETS=500`
  - `DEFAULT_MAX_OBSERVATIONS=10000`
  - `DEFAULT_MAX_CELLS=1000000`
  - `HARD_MIN_OBSERVATIONS_FLOOR=2`
  - `HARD_MAX_ASSETS=5000`
  - `HARD_MAX_OBSERVATIONS=100000`
  - `HARD_MAX_CELLS=10000000`
  - `MAX_UPLOAD_BYTES=10485760` (10 MiB; global hard, not admin form override)
  - `REQUEST_TIMEOUT_S=45`
  - `SOLVER_DEADLINE_MARGIN_S=1.0`
  - `API_KEYS_JSON` (unset/empty => open POC mode)
  - `X-API-Key` header name fixed; optional.
- **Input form fields:**
  - Required: `file` (UploadFile), `risk_level` (float Form, `0 < x <= 1.0`; daily CVaR95 loss fraction), `max_weight` (float Form, `0 < x <= 1.0`).
  - Admin-only optional overrides: `min_observations`, `max_assets`, `max_observations`, `max_cells` (ints; bounds below).
- **Git:** implement on a feature branch (not `master`) after spec approval; commits by configured user; `.env` gitignored; `.env.example` committed; research/spec docs committed by path.

---

## 4. Approaches considered (summary)

| Approach | Decision | Reason |
|---|---|---|
| A (selected): CVaR95 RU + max return/CVaR95 ratio, Dinkelbach LP, SciPy HiGHS | **Selected** | Coherent/tail-aware/convex; no covariance/normal assumption or conditioning; sample 5-10 ms; deterministic; robust OOS behavior (matched max-Sharpe, avoided max-return tail-budget breach). |
| B: CVaR95 + single-LP max return under cap | Fallback (Fallback A) | Fastest/simplest; concentrates; less robust OOS; used when ratio is degenerate or primary fails. |
| C: Min CVaR only | Feasibility seed (Fallback B) | Robust but ignores `risk_level` in objective; used as guaranteed feasible fallback. |
| D: Volatility + max Sharpe (v1) | Superseded | Sample-covariance dependent (condition ~2,269); v1 proposal overfit sample; CVXPY/heavier runtime. |
| EVaR / robust DRO / CDaR / HRP / Black-Litterman | Out of scope/roadmap | Extra solvers/calibration/inputs not in contract; documented in v3 research. |

---

## 5. Design details

### 5.1 API contract

**`POST /optimize-portfolio`** — `multipart/form-data`.

Required form parts:
- `file`: CSV file upload; filename must end `.csv` (case-insensitive); extension/path-separator/control-character validation before processing. Hard upload limit enforced by ASGI middleware/gateway and bounded read.
- `risk_level`: required float Form; `0 < risk_level <= 1.0`; maximum allowed empirical CVaR95 **daily loss fraction** (e.g., `0.02` = 2% worst-5%-day average loss; `1.0` = 100%, loose). Not annualized.
- `max_weight`: required float Form; `0 < max_weight <= 1.0`; per-asset cap. Long-only, fully invested (`sum(w)=1`).

Optional form parts (admin feature only):
- `min_observations`, `max_assets`, `max_observations`, `max_cells`: integer overrides; allowed bounds:
  - `min_observations`: `HARD_MIN_OBSERVATIONS_FLOOR (2) <= min_observations <= HARD_MAX_OBSERVATIONS (100000)`, and `min_observations <= max_observations` (effective).
  - `max_assets`: `1 <= max_assets <= HARD_MAX_ASSETS (5000)`.
  - `max_observations`: `2 <= max_observations <= HARD_MAX_OBSERVATIONS (100000)`.
  - `max_cells`: `1 <= max_cells <= HARD_MAX_CELLS (10000000)`.
  - Booleans/non-integers/wrong types -> 422 validation errors. Unknown fields are ignored by FastAPI; document only this allowlist is honored.

Optional header: `X-API-Key` (see 5.4).

**Success response (normal), HTTP 200** — exact body:

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.15,
    "...": 0.0
  }
}
```

- All tickers from the CSV header (in header order) appear; zero weights included; finite JSON floats; no rounding.
- No extra top-level keys on normal success.

**Success response (fallback), HTTP 200** — same body plus a top-level `fallback` object:

```json
{
  "optimal_portfolio": {"...": 0.0},
  "fallback": {
    "used": true,
    "reason": "degenerate_cvar_ratio",
    "objective": "max_return_cvar_cap",
    "message": "CVaR95 ratio is undefined because the minimum achievable CVaR95 is zero or negative. Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits.",
    "achieved_cvar": 0.0,
    "risk_level": 0.02
  }
}
```

- `reason` values: `degenerate_cvar_ratio`, `max_iterations`, `solver_error`, `min_cvar_seed`.
- `objective` values: `cvar_ratio`, `max_return_cvar_cap`, `min_cvar`.
- Fallback body is present only when `fallback is not None`; normal body must not contain `fallback`.

**Response headers on every 200** (both normal and fallback):
- `X-Request-ID`: unique request/trace id (UUID4 hex; generated per request; logged; not used in optimization).
- `X-Optimization-Objective`: `cvar_ratio` | `max_return_cvar_cap` | `min_cvar`.
- `X-Optimization-Fallback`: `none` | `degenerate_cvar_ratio` | `max_iterations` | `solver_error` | `min_cvar_seed`.
- `X-CVaR95-Achieved`: achieved empirical CVaR95 of returned weights, formatted `f"{achieved:.8f}"`.

**Error response (all non-2xx):**

```json
{"detail": {"code": "non_finite_value", "message": "...", "context": {...}}}
```

- `context` is always present (may be `{}`); never contains raw return values or API keys.
- FastAPI `RequestValidationError` normalized to `code="validation_error"`; include field location + reason only (no `input` echo).
- Status/code mapping per section 5.3. Timeout is HTTP **504** (`request_timeout`), 5xx as required.
- Non-CSV/other file types: **415** `unsupported_file_type`; oversized upload: **413** `file_too_large`; invalid auth: **401** `invalid_api_key`; insufficient feature: **403** `admin_key_required`.

**Other endpoints:** `GET /health` -> `200 {"status":"ok"}`; `GET /ready` -> `200 {"status":"ready"}`; `/docs` and `/openapi.json` (document header/fields/limits/fallback schema; can be restricted at gateway in production).

**Examples (acceptance):**

```bash
# normal sample
curl -X POST http://<URL>/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"

# admin override (admin key from .env)
curl -X POST http://<URL>/optimize-portfolio \
  -H "X-API-Key: <admin-key>" \
  -F "file=@small.csv" -F "risk_level=0.02" -F "max_weight=0.15" \
  -F "min_observations=10" -F "max_assets=100"
```

### 5.2 Polars CSV pipeline (`has_header=True` only)

**Header contract (document in README/OpenAPI):**

> The first CSV row is always the header row and is never treated as data (`has_header=True` everywhere). The first header cell labels the date/index column; it may be empty (as in the sample) or any label. Every remaining header cell is an asset ticker. Tickers are trimmed of surrounding whitespace and must be non-empty, unique, and must not end with the reserved Polars de-duplication suffix `_duplicated_<digits>`. Data rows contain an ISO date in the first column and decimal daily returns for every ticker.

**Implementation (verified in v3 research):**

```python
df = pl.read_csv(
    raw,                       # bytes read from UploadFile (bounded)
    has_header=True,           # mandatory; never has_header=False
    infer_schema=False,        # read all cells as strings; validate explicitly
    truncate_ragged_lines=False,
    ignore_errors=False,
)
```

- Catch `pl.exceptions.NoDataError` -> `EmptyFileError`; `ComputeError` -> `CSVValidationError`/`EncodingError` (invalid UTF-8/ragged/malformed); `DuplicateError` -> `DuplicateTickerError`.
- If `df.width < 2` -> `BlankTickerError` (`blank_ticker`).
- `raw_tickers = list(df.columns[1:])`; if any matches `_duplicated_\d+$` -> `DuplicateTickerError` (Polars renames exact duplicates before Python sees them; this also catches conflicts). Document reserved suffix.
- `tickers = [name.strip() for name in raw_tickers]`; blank -> `BlankTickerError`; duplicate after strip -> `DuplicateTickerError`.
- Check `len(tickers) <= effective.max_assets` -> `LimitExceededError`.
- Rename columns `["date"] + tickers` (first header label ignored/renamed internally).
- Strip whitespace from every cell.
- Drop rows where **all return cells** are null/empty (`pl.all_horizontal([is_null | == "" ...])`). This drops the sample's 2023-05-15 row (date present, returns empty) and any structural blank rows.
- Check `df.height` against `effective.min_observations` and `effective.max_observations`, and `N * T <= effective.max_cells`; failures -> `InsufficientDataError` / `LimitExceededError`.
- Completeness: any remaining null/empty cell in any column (including date) -> `IncompleteDataError` with `context={"columns": {col: count}}`; no imputation.
- Dates: strict ISO `YYYY-MM-DD` via `str.strptime(pl.Date, strict=True)`; invalid -> `InvalidDateError`; duplicates (n_unique != height) -> `InvalidDateError`; sort ascending by date for deterministic scenario order (CVaR itself is order-invariant).
- Numeric validation per ticker:
  - cast with `strict=False` to `Float64`; any null -> `InvalidNumericError` with `context={"columns": {ticker: count}}`.
  - check `is_finite()`; collect violations with `{"ticker", "date", "kind": "NaN"|"Infinity"|"-Infinity"}` (first 10 returned, `total_violations` counts all). Any -> `NonFiniteValueError` with message naming up to 5 locations (e.g., `"NaN/Infinity values are not allowed in returns: NaN at ticker 'B', date '2024-01-01'"`). Never include raw cell strings.
  - cast final numeric columns to `Float64`.
- Return `ReturnsData(tickers: list[str], returns: np.ndarray float64 shape (T, N), dates: list[date])`.
- **Never** use `with_column_names` for validation: v3 probe showed it receives already-renamed headers, and raising inside it panics a Rust thread (`PanicException`).
- Keep Polars `POLARS_MAX_THREADS` set to container CPU allocation before import; `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- **Dict writing:** `weights_dict = pl.DataFrame([weights], schema=tickers, orient="row").to_dicts()[0]`; cast values to `float`; verify finite before JSON. Do not use `to_dict(as_series=False)` for the mapping (it is column-oriented).

**Validation/error precedence (pinned for tests):**

1. Extension (415) and global upload size (413) before parsing.
2. Polars read errors -> custom CSV errors.
3. Header width/ticker validation/max_assets -> custom errors.
4. Blank-return row drop -> row/limit/min-observations checks.
5. Completeness -> dates -> numeric -> non-finite.
6. Feasibility checks (`N*max_weight >= 1`, CVaR min vs `risk_level`).

### 5.3 Custom error classes and handler

All errors derive from `APIError(Exception)` with `status_code`, `code`, `message`, `context: dict`. One FastAPI handler serializes `{"detail": {"code", "message", "context"}}`; unexpected exceptions -> 500 `internal_error` generic body plus logged stack/request id. Never return/log raw Polars error strings (they include input snippets).

| Class | HTTP | `code` | Notes / context |
|---|---:|---|---|
| `UnsupportedFileTypeError` | 415 | `unsupported_file_type` | filename missing/not `.csv`/path/control chars |
| `UnauthorizedError` | 401 | `invalid_api_key` | provided key doesn't match configured set |
| `AdminKeyRequiredError` | 403 | `admin_key_required` | override fields without `admin_overrides` feature |
| `FileTooLargeError` | 413 | `file_too_large` | `{"limit": bytes, "observed": bytes}` |
| `ValidationAPIError` | 422 | `validation_error` | form field errors; `{"loc": [...], "msg": ...}` sanitized |
| `EmptyFileError` | 422 | `invalid_csv` | empty bytes (`NoDataError`) |
| `EncodingError` / `MalformedCSVError` | 422 | `invalid_csv` | invalid UTF-8, ragged extra, malformed |
| `BlankTickerError` | 422 | `blank_ticker` | no tickers/blank header/blank after strip |
| `DuplicateTickerError` | 422 | `duplicate_ticker` | exact (suffix/`DuplicateError`), after strip, reserved suffix |
| `IncompleteDataError` | 422 | `incomplete_data` | `{"columns": {col: count}}` |
| `InvalidNumericError` | 422 | `invalid_numeric` | `{"columns": {col: count}}` |
| `NonFiniteValueError` | 422 | `non_finite_value` | message lists locations; `{"violations": [...<=10], "total_violations": n}` |
| `InvalidDateError` | 422 | `invalid_date` | non-ISO or duplicate dates |
| `InsufficientDataError` | 422 | `insufficient_data` | `{"rows": actual, "required_min": n}`; header-only -> rows=0 |
| `LimitExceededError` | 422 | `limit_exceeded` | `{"limit_name", "observed", "allowed"}` |
| `OverrideValidationError` | 422 | `invalid_override` / `override_limit_exceeded` | field/reason/allowed |
| `InfeasibleMaxWeightError` | 422 | `infeasible_max_weight` | message states `max_weight >= 1/N` |
| `InfeasibleRiskLevelError` | 422 | `infeasible_risk_level` | message includes `min_cvar`; context `min_cvar`, `risk_level` |
| `DegenerateReturnsError` | 422 | `degenerate_returns` | only if configured strict; default uses fallback chain |
| `RequestTimeoutError` | 504 | `request_timeout` | deadline/HiGHS time limit |
| `SolverFailureError` | 500 | `solver_failure` | non-timeout solver/post-check failure; generic body, logs details |
| `InternalError` | 500 | `internal_error` | unexpected; generic body, logs details |

### 5.4 Configuration, `.env`, API keys, and admin overrides

**Startup loading:**

- Call `load_dotenv(dotenv_path=env_file, override=False)` before constructing settings; platform env vars win over `.env`; `ENV_FILE` default `.env`.
- Build immutable `Settings` dataclass from env with defaults above; validate types/ranges at startup (fail fast).
- Parse `API_KEYS_JSON` if non-empty: JSON object mapping secret string -> `{"id": str, "role": "user"|"admin", "features": list[str]}`:
  - Required non-empty `id`, unique across entries; secret non-empty.
  - `role` in `{"user", "admin"}`; supported features set currently `{"admin_overrides"}`; unknown feature/role -> startup error.
  - `admin` role must include `admin_overrides`; `user` role must not include `admin_overrides` (POC explicit).
  - Malformed JSON/invalid schema -> fail fast at startup with clear log (no secrets logged).
  - Empty/unset `API_KEYS_JSON` -> open POC mode (no auth; header ignored).
- `.env` is gitignored; commit `.env.example` with placeholders/defaults; `.dockerignore` must **not** exclude `.env` per POC cold-start directive; document image-layer secret risk and prefer runtime env-file/secrets manager in production. `python-dotenv` (~180 KB) chosen over `pydantic-settings` (~8.3 MB).

**Per-request principal resolution:**

```python
@dataclass(frozen=True)
class Principal:
    role: str                 # "anonymous" | "user" | "admin"
    features: frozenset[str]
    key_id: str | None        # non-secret id for audit logs
```

- Header absent -> `Principal("anonymous", frozenset(), None)`, regardless of configured keys.
- Header present:
  - If `API_KEYS_JSON` empty/unset -> open POC mode: anonymous; header ignored (do not 401).
  - If keys configured -> constant-time compare (`secrets.compare_digest`) against configured secrets; match -> Principal with role/features/id; no match -> 401 `invalid_api_key`.
- Overrides present require `"admin_overrides" in principal.features`; else 403 `admin_key_required` (anonymous/user).
- Never log/pass the raw key; audit log key_id only.

**Effective settings:**

- Base `Settings` -> apply admin overrides (only if feature) -> validate bounds/consistency -> `EffectiveSettings` frozen dataclass with fields: `min_observations`, `max_assets`, `max_observations`, `max_cells`, `max_upload_bytes`, `request_timeout_s`, `solver_deadline_margin_s`, `cvar_alpha`, `zero_eps`, `feasibility_tol`, `dinkelbach_max_iter`, `dinkelbach_tol`.
- Admin override bounds:
  - `min_observations`: `HARD_MIN_OBSERVATIONS_FLOOR (2) <= v <= HARD_MAX_OBSERVATIONS`; `v <= effective.max_observations`.
  - `max_assets`: `1 <= v <= HARD_MAX_ASSETS`.
  - `max_observations`: `2 <= v <= HARD_MAX_OBSERVATIONS`.
  - `max_cells`: `1 <= v <= HARD_MAX_CELLS`.
  - Also if `min_observations > max_observations` -> `OverrideValidationError` 422.
- Timeout, alpha, solver settings, and upload bytes cannot be overridden by payload; `MAX_UPLOAD_BYTES` enforced in middleware/gateway/bounded read. Admin override does not disable validation; effective limits are passed unchanged to parser, optimizer, fallback, and error messages.
- Startup `Settings.from_env()` and `create_app(settings=...)` injection for tests; `EffectiveSettings` resolved per request; no global mutation.

### 5.5 Optimization model, LP, fallback chain, and post-check

**Inputs:** `R` daily returns `(T,N)` float64; `risk_level`; `max_weight`; `EffectiveSettings`; `deadline` (`time.monotonic()` based).

**CVaR convention:** empirical CVaR95 at `alpha = CVAR_ALPHA = 0.05` (tail loss), Rockafellar-Uryasev:
`CVaR_alpha(w) = min_t [ t + (1/(alpha*T)) * sum_i max(-r_i^T w - t, 0) ]`.
Daily loss fraction; not annualized. Use this convention in solver, post-check, tests, README.

**LP construction (sparse):**

- Variables `x = [w (N), t (1), u (T)]`, total `nvar = N + T + 1`.
- Base inequalities `T` rows: `-R w - t - u <= 0` (`A_ub` base `(T, nvar)`).
- Budget equality `1` row: `ones^T w = 1`.
- Bounds: `w_i in [0, max_weight]`; `t in (None, None)`; `u_i in (0, None)`.
- For risk-bounded LPs append row `[0_N, 1, (1/(alpha*T))*ones_T] <= risk_level` (making `A_ub` `(T+1, nvar)`).
- Objective vectors:
  - Min CVaR: `c = [0_N, 1, (1/(alpha*T))*ones_T]`; no risk row needed (or inactive; spec uses base matrix without risk row).
  - Max expected return under CVaR cap: `c = [-mu, 0, 0]`; with risk row.
  - CVaR-ratio subproblem at `k`: `c = [-mu, k, (k/(alpha*T))*ones_T]`; with risk row.
  - `mu = R.mean(axis=0)` (daily arithmetic mean; scaling by 252 cancels in ratio and argmax).
- Build with NumPy + `scipy.sparse.coo_matrix(...).tocsc()`; no dense matrices.

**Solver wrapper:** `solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s)` calls:
`scipy.optimize.linprog(c, A_ub=..., b_ub=..., A_eq=..., b_eq=..., bounds=..., method="highs", options={"presolve": True, "time_limit": time_limit_s})`.
- Do not pass unknown options (`threads` caused status 4 in research).
- Status mapping: `0` optimal; `1` time/iteration limit -> `RequestTimeoutError` (504); `2` infeasible -> domain-specific infeasibility/fallback; `3`/`4` -> `SolverFailureError`/fallback trigger; never return unvalidated.

**Optimization sequence (deterministic fallback chain):**

1. **Feasibility precheck:** if `N * max_weight < 1 - FEASIBILITY_TOL` -> `InfeasibleMaxWeightError` (422).
2. **Min-CVaR LP** (base constraints + budget) -> `(w_min, min_cvar)`. Status 2 -> `InfeasibleMaxWeightError`; status 1 -> 504; status 3/4 -> `SolverFailureError` (500). If `min_cvar > risk_level + FEASIBILITY_TOL` -> `InfeasibleRiskLevelError` (422; context `min_cvar`, `risk_level`, message includes both).
3. **Max-return LP** under CVaR cap (risk row, `b_ub` risk = `risk_level`) -> `(w_maxret, cvar_maxret)` if status 0; status 1 -> 504; status 2/3/4 after the feasibility prechecks passed -> record fallback-A unavailable (trigger `solver_error`), keep `w_min` (do not return 422 here: feasibility was already established by steps 1-2).
4. **Degenerate ratio:** if `min_cvar <= CVAR_ZERO_EPS`:
   - If `w_maxret` available -> trigger `degenerate_cvar_ratio` -> outcome `objective="max_return_cvar_cap"`, `fallback=FallbackInfo("degenerate_cvar_ratio", "max_return_cvar_cap", message)`, weights `w_maxret`, `achieved_cvar=cvar_maxret`.
   - Else -> trigger `degenerate_cvar_ratio`, but fallback A is unavailable -> return fallback B: outcome `objective="min_cvar"`, `fallback=FallbackInfo("min_cvar_seed", "min_cvar", message)`, weights `w_min`, `achieved_cvar=min_cvar`.
5. **Dinkelbach ratio (primary, `min_cvar > CVAR_ZERO_EPS`):**
   - Initial `k`: from `w_maxret` if available (`k = mu@w_maxret / cvar_maxret`); else from `w_min` (`k = mu@w_min / min_cvar`).
   - Loop up to `DINKELBACH_MAX_ITER = 20`:
     - Check remaining deadline; if none -> `RequestTimeoutError`.
     - Solve ratio LP (risk row, objective `c=[-mu, k, k/(alpha*T)*ones_T]`) with `time_limit = remaining`.
     - Status 1 -> `RequestTimeoutError`; status 2/3/4 -> trigger fallback (see below).
     - Extract `w_candidate` (clip tiny negatives to 0 if within tolerance), compute `cvar_candidate` via RU formula; if `cvar_candidate <= CVAR_ZERO_EPS` -> fallback trigger (should not happen when min_cvar > eps).
     - `k_new = mu@w_candidate / cvar_candidate`; if `abs(k_new - k) <= DINKELBACH_TOL` -> converged: outcome `objective="cvar_ratio"`, `fallback=None`, weights `w_candidate`, `achieved_cvar=cvar_candidate`, `iterations=iteration_count`.
     - Else `k=k_new`, continue.
   - If max iterations exhausted -> fallback trigger `max_iterations`.
6. **Fallback trigger handling** (for non-degenerate Dinkelbach failures; trigger is `max_iterations` or `solver_error`):
   - **Deterministic mapping:** if `w_maxret` is available -> outcome `objective="max_return_cvar_cap"`, weights `w_maxret`, `achieved_cvar=cvar_maxret`, `fallback=FallbackInfo(trigger_reason, "max_return_cvar_cap", message)` (the reason is the trigger that stopped the primary: `degenerate_cvar_ratio`, `max_iterations`, or `solver_error`).
   - If `w_maxret` is unavailable (max-return LP failed/status 2/3/4) -> outcome `objective="min_cvar"`, weights `w_min`, `achieved_cvar=min_cvar`, `fallback=FallbackInfo("min_cvar_seed", "min_cvar", message)` (the fallback reason is `min_cvar_seed`; the message includes the underlying trigger).
   - If the chosen candidate fails post-check, try the other fallback candidate (`w_maxret` then `w_min`); if none passes -> `SolverFailureError` (500).
7. **Deadline policy (always):** `request_start_monotonic` is captured at handler entry (after the multipart upload is received; the platform timeout is set to 60 s to cover upload + processing); `deadline = request_start_monotonic + effective.request_timeout_s`. Before each LP compute `remaining = deadline - now - solver_deadline_margin_s`; if `remaining <= 0` -> `RequestTimeoutError`; pass `time_limit=remaining` to HiGHS. Any status 1 or elapsed deadline -> 504 `request_timeout`. Never return a fallback portfolio after the deadline. Outer route guard uses `asyncio`/`anyio` timeout around the offloaded work as defense in depth.
8. **Post-check (every returned candidate):**
   - clamp weights with `abs(w) < WEIGHT_CLAMP_EPS` to `0.0`; clamp values > `max_weight` only if within `FEASIBILITY_TOL`, else fail;
   - if `abs(sum(w)-1) <= FEASIBILITY_TOL`, renormalize `w /= sum(w)`; else fail;
   - recompute with NumPy: `abs(sum-1) <= FEASIBILITY_TOL`, `0 <= w <= max_weight + FEASIBILITY_TOL`, finite, and RU `CVaR95(w) <= risk_level + FEASIBILITY_TOL` (independent reference implementation, not raw LP objective);
   - failure -> try next fallback or `SolverFailureError` (500); never return invalid weights.
9. **Return types (pinned):**

```python
@dataclass(frozen=True)
class FallbackInfo:
    reason: str          # degenerate_cvar_ratio | max_iterations | solver_error | min_cvar_seed
    objective: str       # max_return_cvar_cap | min_cvar
    message: str         # user-facing explanation

@dataclass(frozen=True)
class OptimizationOutcome:
    weights: list[float]       # header order, plain finite floats
    objective: str             # cvar_ratio | max_return_cvar_cap | min_cvar
    achieved_cvar: float
    min_cvar: float
    iterations: int            # Dinkelbach iterations; 0 if skipped/fallback before loop
    solver_status: int
    fallback: FallbackInfo | None
```

- **Exact reason/objective rules (pinned for tests):** `reason` is `degenerate_cvar_ratio`, `max_iterations`, or `solver_error` when returning `w_maxret` (objective `max_return_cvar_cap`); `reason` is `min_cvar_seed` whenever returning `w_min` as fallback B (objective `min_cvar`). `objective` is `cvar_ratio` and `fallback` is `None` only on the converged primary path. `iterations` counts Dinkelbach LP solves (0 if Dinkelbach is skipped).
- User-facing messages (README/OpenAPI/tests):
  - `degenerate_cvar_ratio`: `"CVaR95 ratio is undefined because the minimum achievable CVaR95 is zero or negative. Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits."`
  - `max_iterations`: `"The CVaR95-ratio optimization reached its iteration limit. Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits."` (or minimum-CVaR portfolio if `w_maxret` unavailable).
  - `solver_error`: `"The primary optimization did not complete. Returned a feasible fallback portfolio that satisfies all constraints."`
  - `min_cvar_seed`: `"The fallback optimization did not complete. Returned the minimum-CVaR portfolio, which satisfies all constraints."`

**Determinism:** fixed solver method/options, fixed matrix/column/date ordering, no randomness; repeated solves verified bit-identical; pin NumPy/SciPy/Polars versions via lockfile/image. LP tie vertices: same input+service version yields same output; tests assert repeated equality.

### 5.6 Code structure and responsibilities

```
app/
  __init__.py
  main.py                  # create_app(settings=None): middleware/bounded upload, FastAPI wiring,
                           # exception handlers, health/ready routes, load_dotenv at startup
  config.py                # Settings, EffectiveSettings, HardLimits, OverrideFields,
                           # load_dotenv startup, API_KEYS_JSON parsing + startup validation
  auth.py                  # Principal, APIKeyEntry, resolve_principal (compare_digest)
  errors.py                # APIError hierarchy, codes/status/context, exception handlers
  api/
    __init__.py
    routes.py              # POST /optimize-portfolio (async route, deadline, threadpool offload),
                           # GET /health, GET /ready; response/header building
    schemas.py             # Response models (normal/fallback) + error docs
  domain/
    __init__.py
    csv_parser.py          # parse_returns_csv(raw, effective) -> ReturnsData; Polars strict pipeline
    optimizer.py           # LP builder, solver wrapper, min-CVaR/max-return/Dinkelbach,
                           # fallback chain, post-check, OptimizationOutcome/FallbackInfo
    cvar.py                # reference RU CVaR + constraint/feasibility checks (NumPy)
tests/
  conftest.py              # app factory fixtures, Settings test injection, CSV builders, TestClient
  fixtures/returns.csv     # copy of exercise CSV
  domain/test_csv_parser.py
  domain/test_optimizer.py
  domain/test_cvar.py
  api/test_api.py
  api/test_auth_overrides.py
```

- `parse_returns_csv(raw: bytes, settings: EffectiveSettings) -> ReturnsData`
- `optimize_portfolio(returns: np.ndarray, risk_level: float, max_weight: float, settings: EffectiveSettings, deadline: float) -> OptimizationOutcome`
- `resolve_principal(api_key: str | None, api_keys: Mapping[str, APIKeyEntry], open_mode: bool) -> Principal`
- `resolve_effective_settings(base: Settings, principal: Principal, overrides: OverrideFields | None) -> EffectiveSettings`
- `create_app(settings: Settings | None = None) -> FastAPI` (tests inject small limits/timeouts).
- No global mutable settings/keys; no database; no DI framework; no placeholder `main.py`.

### 5.7 TDD and testing strategy

Follow Superpowers TDD strictly: write one failing test, run to verify expected failure, write minimal code, rerun, refactor, commit. Real code/real solver; no mocks of parsing/math/solver except a thin injectable solver callable for deterministic error/timeout fallback unit tests (production uses SciPy adapter). Full suite/lint green before task completion.

**CSV parser tests (`tests/domain/test_csv_parser.py`):**
- Sample fixture parses to 12 tickers, 501 rows, dates 2023-05-16..2025-05-14; first empty-return row dropped; no `has_header=False` in code.
- Header compliance: blank first header cell accepted; label first header accepted; `has_header=True` behavior; exact duplicate / 3 duplicate / suffix collision / whitespace duplicate / reserved `_duplicated_0` -> `DuplicateTickerError`; blank ticker / no tickers -> `BlankTickerError`.
- Whitespace around tickers/cells, BOM, CRLF accepted; dates sorted; unsorted valid dates accepted and sorted.
- Blank return rows (leading/interior) dropped; header-only -> `InsufficientDataError`; empty bytes -> `EmptyFileError`; garbage text -> `BlankTickerError`; invalid UTF-8 / ragged extra -> `CSVValidationError`/`EncodingError`.
- Incomplete cells (incl. empty date with returns) -> `IncompleteDataError` context columns; non-numeric -> `InvalidNumericError`; `NaN`, `inf`, `-inf` -> `NonFiniteValueError` with ticker/date/kind, cap on returned violations, total count; bad/duplicate dates -> `InvalidDateError`.
- Limits: effective `min_observations`, `max_assets`, `max_observations`, `max_cells`; admin overrides change effective parsing behavior; no imputation.

**CVaR/LP/optimizer tests (`tests/domain/test_cvar.py`, `test_optimizer.py`):**
- Reference RU CVaR matches hand-computed fractional tail examples; naive tail-mean difference pinned.
- 2-asset diagonal/synthetic known cases; min CVaR; max-return under cap; binding vs non-binding CVaR cap; Dinkelbach ratio convergence; when cap binds, ratio solution matches max-return-at-cap within tolerance; sample full expected approximations (constraints, achieved CVaR ~1.314%, objective/headers).
- Feasibility: `N*max_weight < 1` -> `InfeasibleMaxWeightError`; `risk_level` below min CVaR (e.g., sample 0.0125) -> `InfeasibleRiskLevelError` with min_cvar; sample `risk_level=0.015`, `0.02`, `1.0`, `max_weight=0.10` feasible.
- N=1; duplicate/singular series (CVaR LP doesn't need covariance; works); all-constant/zero returns -> degenerate tail path -> fallback A (or configured error); all-positive tail.
- Fallback chain unit tests with injected solver callable: degenerate ratio -> max-return fallback; max iterations -> fallback reason; solver error -> max-return then min-CVaR seed; max-return failure -> min-CVaR seed; post-check failure -> next fallback/500; deadline/status 1 -> `RequestTimeoutError` (504).
- Determinism: repeated optimization identical weights; constraints/post-check on every result; all weights finite; sum/bounds/CVaR tolerances.
- Admin EffectiveSettings passed into optimizer limits/timeout behavior (e.g., smaller timeout triggers timeout).

**API/auth/override tests (`tests/api/test_api.py`, `test_auth_overrides.py`, `TestClient`):**
- `/health`, `/ready`; OpenAPI includes endpoint/fields.
- Sample multipart request -> 200; exact body only `optimal_portfolio`; all tickers in order; weights finite, sum≈1, bounds, CVaR<=risk_level; headers `X-Optimization-Objective: cvar_ratio`, `X-Optimization-Fallback: none`, `X-CVaR95-Achieved` formatted; repeat request same weights.
- Risk/max_weight validation: missing/invalid/0/negative/>1/wrong type -> 422 `validation_error` structured; binding risk levels (0.015, 0.02) and max_weight 0.10 -> constraints hold; infeasible 0.0125 / max_weight 0.05 -> 422 custom codes/messages.
- CSV errors through API: `.txt`/no suffix/path/control chars -> 415 `unsupported_file_type`; oversized file with injected small `MAX_UPLOAD_BYTES` -> 413 `file_too_large`; NaN/Inf -> 422 `non_finite_value` with message/context; incomplete/duplicate/bad date/nonnumeric/empty -> 422 correct codes; no tracebacks/raw values.
- Fallback API: degenerate synthetic CSV -> 200 with `fallback` object + headers; injected solver failure (test app/optimizer dependency) -> fallback object/headers; normal body no `fallback` key; timeout (small `REQUEST_TIMEOUT_S` + slow/injected solver or tiny deadline) -> 504 `request_timeout`, body structured.
- API keys: `.env`/env parsing with `API_KEYS_JSON`: unset -> open mode (header ignored); valid user key -> anonymous/default features; invalid provided key -> 401; admin key -> role admin/feature; overrides from anonymous/user -> 403; overrides admin -> 200 effective settings applied (e.g., `min_observations=10` accepts 5-row data; `max_assets=2` rejects 3 assets; `max_observations`/`max_cells`); out-of-range/consistency violations -> 422 `override_limit_exceeded`/`invalid_override`; bad startup config (malformed JSON, duplicate id, unknown role/feature, admin role missing feature) fails fast; keys never appear in response/logs.
- `.env`/config: `load_dotenv(override=False)` behavior; `.env` gitignored, `.env.example` present; Docker copy/security documented.

**Verification commands:** `uv run ruff check .`, `uv run pyflakes app tests`, `uv run pytest` (clean output; httpx2 chosen so TestClient has no deprecation warning).

### 5.8 README requirements

- Method: empirical CVaR95 (RU formula, alpha=0.05, daily loss fraction), max return/CVaR95 ratio via Dinkelbach LP, SciPy HiGHS; why chosen, assumptions/limitations (historical estimate not future guarantee; mean estimate noise; no shorting/costs).
- Header contract (`has_header=True`, first cell date/index, remaining cells tickers, reserved `_duplicated_<digits>` suffix), CSV format, ISO dates, blank-row rule, no imputation, limits/defaults/hard ceilings.
- API contract, curl examples (normal, admin override, API key), response normal/fallback schemas, headers, error codes/messages, fallback semantics, timeout 45 s/504.
- API keys: `.env`/`API_KEYS_JSON` format, roles/features, optional header policy, open POC mode, admin override allowlist/bounds, `.env.example`, security warning about image-baked `.env` vs runtime secrets, rotation.
- Local dev: `uv sync`, `uv run uvicorn app.main:app --reload`, tests/lint commands.
- Deployment/live URL/instructions (Fly.io primary; account setup pending), platform timeout 60 s (>45 s app deadline), thread env vars.
- Limitations/future work (robust CVaR/DRO, EVaR, CDaR, robust mean, benchmark inputs) and Pregunta 2 architecture summary.

### 5.9 Deployment, CI/CD, and production architecture

- **Docker:** Python 3.14 slim multi-stage; copy `pyproject.toml`, `uv.lock`; `uv sync --frozen --no-dev`; copy `app/`; copy `.env` into final runtime stage per POC cold-start directive (`.env` gitignored, NOT `.dockerignore`; document image-layer secret risk; prefer runtime env-file/secrets manager; permissions 600; non-root). Env: threads=1 (`OMP/OPENBLAS/MKL`), `POLARS_MAX_THREADS` set to CPU allocation, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`; port 8000; healthcheck `/health`.
- **Fly.io primary:** deploy from Dockerfile (`fly deploy`), internal port 8000, HTTPS, platform timeout 60 s (>45 s app deadline), memory 1 GiB / 1 shared CPU; env vars/secrets for API keys; scale-to-zero for POC. Live deployment is deferred until the Fly.io account is available; localhost/container smoke tests cover development acceptance.
- **CI/CD:** GitHub Actions: `uv sync --frozen`; `uv run ruff check .`; `uv run pyflakes app tests`; `uv run pytest`; Docker build; deploy workflow with OIDC/Workload Identity Federation (no long-lived keys), smoke test `/health` + sample upload + constraints; branch protection. `.env`/secrets not in CI logs.
- **Observability:** structured JSON logs (request id, status, N/T, effective limits, objective/fallback, iterations, solver status, duration, error code; never raw returns/tickers? tickers maybe avoid; never keys); metrics: request count, latency p50/p95/p99, 4xx/5xx/504, solver duration, fallback counts by reason, infeasible rate, upload size; alerts on 5xx/timeout; optional tracing.
- **Security:** extension/content validation, hard upload limit middleware/gateway, no eval/exec/pickle/shell/path writes, safe error mapping, constant-time API keys, no secrets logged, non-root container, locked deps + OSV/image scans, CORS off by default, HTTPS at platform, no persistence.
- **SLOs (proposal):** 99.9% availability; p95 warm latency < 2 s for sample; 45 s hard processing deadline -> 504; tune after load test.
- **Pregunta 2 mapping:** edge WAF/rate limit/auth; stateless API replicas; no DB; async audit storage optional; CI/CD/IaC; observability; scale-to-zero demo / min instances production.

---

## 6. What is left to the builder / plan

The implementation plan (`superpowers:writing-plans` after this spec is approved) will pin exact task order, file/function names, test code, and commits. The spec leaves to the plan:

- Exact helper decomposition inside `app/domain/optimizer.py` / `cvar.py`; exact test function names.
- `httpx2` addition/version for warning-free TestClient (verify first task).
- CI YAML and Fly.io deploy configuration (`fly.toml`; live deploy deferred until account exists).
- Concrete `.env.example` placeholder values; Dockerfile copy details (`.env` present).
- Minor style consistent with ruff/pyflakes/pytest.

**After approval:** invoke `superpowers:writing-plans` -> write `docs/superpowers/plans/...` -> implement on a feature branch with TDD, run verification gates, build/test Docker image, deploy public URL, smoke test, README completion.

---

## 7. Traceability

- Decisions/experiments: `docs/research/20261225-portfolio-optimization-techniques-v3.md` (authoritative), v2 (CVaR LP, Polars benchmarks, package footprint), v1 (metric background/references).
- Superpowers workflow: brainstorming/spec (this document) -> writing-plans -> TDD execution -> verification-before-completion -> deploy.
- All open decisions from v3 §7 are confirmed and incorporated in section 3.1; no unresolved product choices remain for the plan.


---

## 8. Addendum — Production Hardening Implemented (2026-12-25)

The following hardening supersedes the earlier `.env`-based configuration notes in this spec:

- **Configuration:** environment variables only; python-dotenv and `.env`/`.env.example` removed. Fly.io uses `fly secrets` / deploy env vars; `.env*` remains gitignored and dockerignored defensively. No `.env` in the container image.
- **API versioning/idempotency:** primary `POST /v1/optimize-portfolio`, legacy `POST /optimize-portfolio` (deprecated alias); `X-API-Version: v1`; optional `Idempotency-Key` (1-128 printable ASCII) with in-memory TTL cache, `Idempotency-Replayed` header, 409 `idempotency_conflict` on payload mismatch.
- **Rate limiting/quotas/throttling:** token bucket (`RATE_LIMIT_REQUESTS`/`RATE_LIMIT_WINDOW_S`), daily UTC quota (`DAILY_QUOTA_REQUESTS`), global concurrency throttle (`MAX_CONCURRENT_REQUESTS`), per-key limits in `API_KEYS_JSON`, 429 with `Retry-After`/rate/quota headers; in-memory per process (documented multi-machine limitation).
- **ASGI max body size:** `MaxBodySizeMiddleware` enforces `MAX_BODY_BYTES` on Content-Length and streaming receive before multipart parsing -> 413 `file_too_large`.
- **Security:** security headers (nosniff/DENY/referrer/CSP/Permissions-Policy/HSTS on HTTPS), no Uvicorn server banner, docs/OpenAPI enabled by default (`DOCS_ENABLED=true`; disable with `false`), CORS off, generic 5xx, no `.env`; non-root container.
- **Observability:** `GET /metrics` Prometheus text counters/histogram/outcomes/rate-limit/timeout/replay metrics, structured JSON logs, SLO/alert/runbook docs in `docs/operations/`.
- **Worker/timeout handling:** concurrency lease released in worker `finally`; idempotent leases; timeout/cancel-safe; `ActiveWorkTracker` + lifespan graceful shutdown wait (`SHUTDOWN_GRACE_S`).
- **Model governance:** model card/governance in `docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md` (copied at repo root `docs/model-governance/`).
- **Harness:** local `api` + `api-limited` Compose services, versioned/idempotency/metrics/limits/fuzz/soak/cyber checks, env-generated demo keys (no `.env`).
