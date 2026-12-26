# Portfolio Optimization Research v3: Polars `has_header=True` Compliance, Custom Errors, Admin Overrides, Model Fallbacks, and Runtime API-Key Resolution

**Date:** 2026-12-25
**Status:** Supersedes v2 (`20261225-portfolio-optimization-techniques-v2.md`) for implementation decisions. v1/v2 remain as history and metric/reference background.
**Context:** Fintual coding exercise, Pregunta 1, production-oriented iteration. This v3 responds to four directives: (1) headers are always tickers, so `has_header=False` is forbidden; (2) NaN/Inf rejection must be surfaced through custom error classes; (3) dataset defaults must be overridable at execution time via an admin API key; (4) the CVaR model needs an explicit fallback design, and API keys must be validated at runtime from an env/.env key set.
**Verification environment:** CPython 3.14.10, Linux, 8-thread Polars pool. Polars 2.2.0, NumPy 2.5.5, SciPy 1.18.1, FastAPI 0.168.5, Uvicorn 0.58.0, python-multipart 0.0.37, httpx 0.29.0 (TestClient), python-dotenv 1.2.4, pydantic-settings 2.16.4 (assessed only). All probe code below was executed on 2026-12-25.

---

## 0. Executive summary and directive compliance

### 0.1 Polars header directive — compliant and tested

- **Directive:** The CSV header row is always the ticker row. Reading with `has_header=False` is a no-go, and this must be documented.
- **Compliance:** v3 uses `has_header=True` everywhere for reading uploaded CSVs. The first header cell is the date/index column label (empty in the sample; any label accepted), and every remaining header cell is an asset ticker. The pipeline is documented as such in README/OpenAPI.
- **Tested fact:** Polars 2.2.0 renames exact duplicate headers **before** exposing them (`A,A,A` becomes `A`, `A_duplicated_0`, `A_duplicated_1`). If a ticker already has that suffixed name, Polars raises `DuplicateError`. The `with_column_names` callback also receives already-renamed names, and raising an exception inside that callback **panics a Rust thread** (`PanicException: python function failed`) — so the callback must not be used for validation.
- **v3 solution:** Read with `has_header=True, infer_schema=False`; validate the returned column names: reject columns matching the reserved Polars de-duplication suffix `_duplicated_\d+$` (this also catches exact duplicates), catch `DuplicateError`, strip whitespace, then reject blank/duplicate tickers after stripping. Document that ticker names must not end with `_duplicated_<digits>` (reserved/ambiguous). The sample (blank first header cell) passes unchanged. See section 1.
- **Performance:** strict v3 parse (all validation + custom errors) measured: 12x501 sample ~4.5 ms; 100x2000 (4.35 MB) ~49 ms; 300x5000 (32.5 MB) ~173 ms.

### 0.2 Custom error classes — required and designed

- `NonFiniteValueError` is a dedicated 422 error with code `non_finite_value`; its message and structured `context` tell the user exactly which ticker/date/kind is invalid (e.g., `"NaN at ticker 'B', date '2024-01-01'"`), without echoing raw cell contents. `-Infinity` is reported with its sign in the final implementation.
- A full exception hierarchy covers every edge case: file type/size, encoding/format, header/tickers, incomplete data, non-numeric, non-finite, dates, insufficient data, limits, admin overrides, infeasibility, auth, timeout, solver failure. All map through one FastAPI handler to `{"detail": {"code", "message", "context"}}`. See section 2.
- Polars exceptions (`NoDataError`, `ComputeError`, `DuplicateError`) contain raw input snippets; they are caught and mapped to custom errors, never returned/logged verbatim.

### 0.3 Admin overrides — possible and verified

- **Yes.** Optional multipart form fields (`min_observations`, `max_assets`, `max_observations`, `max_cells`) are accepted only for an exact admin API key and resolved into an immutable `EffectiveSettings` object per request, then passed downstream to parser, optimizer, and fallback logic.
- Hard ceilings/floors and the 45 s timeout are enforced even for admins. Overrides from anonymous/regular keys return 403; invalid keys return 401; out-of-range overrides return 422 `override_limit_exceeded`.
- A FastAPI `TestClient` proof of concept verified: anonymous 200 defaults; regular key 200; invalid key 401; regular key + override 403; admin + override 200 with changed effective settings; admin + too-high override 422; bad file extension 415.
- **Caveat:** multipart parsing happens before the route handler; `max_upload_bytes` cannot be protected by a form-field override. Enforce the hard upload limit in ASGI middleware/gateway (or via an admin header intercepted by middleware); keep form overrides for post-parse dataset limits. See section 3.

### 0.4 API keys at runtime — env/.env and roles — verified

- Keys are configured in a non-committed `.env` file (and/or platform env vars), loaded at cold start with `python-dotenv` (`load_dotenv(override=False)`; 180 KB venv, ~35 ms import, BSD-3). `pydantic-settings` was assessed and rejected for the core (8.3 MB, ~327 ms import, extra cloud optional deps).
- Per request: `X-API-Key` header (optional) -> constant-time lookup -> `Principal(role, features)`. No header = anonymous with defaults; provided invalid key = 401; regular key = configured features (no admin overrides); exact admin key = `admin_overrides` feature. Keys map to roles/features in env, so adding keys or enabling features for a key does not require code changes (existing feature checks only).
- The raw key never travels downstream or into logs; only `Principal`/`AuthContext` (role, feature set, key id for audit) and `EffectiveSettings` are passed to parser/optimizer.
- `.env` is gitignored but intentionally not dockerignored per POC requirement so it exists at cold start. Security tradeoff documented in section 3.2 (image baking risk; prefer runtime env-file/secrets manager where possible).

### 0.5 Model fallbacks — explicit chain, verified behavior

- Fallbacks are **not** silent and **not** used for validation/auth/timeout errors.
- Pre-check min-CVaR LP produces a guaranteed feasible seed `w_min` and `min_cvar`.
- Primary: Dinkelbach CVaR-ratio LP.
- Fallback A: single-LP max expected return under the CVaR cap (triggered when `min_cvar <= ZERO_EPS` so the ratio is undefined/negative, or when Dinkelbach hits its iteration cap / non-timeout solver error).
- Fallback B: the precomputed `w_min` minimum-CVaR seed (triggered if fallback A fails non-timeout and time remains).
- Timeout/deadline or HiGHS time-limit status -> 504 `request_timeout` (no fallback result after the deadline). Infeasibility -> 422. Post-check failure -> 500 (never return invalid weights).
- Every outcome is an `OptimizationOutcome` carrying objective, fallback reason, achieved CVaR, iterations, solver status. Normal responses keep `{"optimal_portfolio": ...}`; fallback responses add a top-level `fallback` object, and all success responses include machine-readable headers (`X-Optimization-Objective`, `X-Optimization-Fallback`, `X-CVaR95-Achieved`). See section 4.

### 0.6 What does not change from v2

- **Risk metric/objective recommendation:** empirical CVaR95 (Rockafellar-Uryasev, `alpha=0.05`, daily loss fraction) and max expected-return / CVaR95 ratio under the CVaR cap and per-asset cap, solved by Dinkelbach with SciPy HiGHS sparse LP. v1/v2 benchmarks remain valid (sample 5-10 ms solves; OOS robustness; deterministic repeated solves; package footprint/core stack).
- Runtime Python packages remain `fastapi`, `uvicorn`, `python-multipart`, `polars`, `numpy`, `scipy`, plus optional `python-dotenv` for `.env`. No CVXPY/PyPortfolioOpt/Riskfolio/skfolio/pandas in production.

---

## 1. Polars pipeline v3 (`has_header=True` only)

### 1.1 Documented header contract

Document in README/OpenAPI and enforce in code:

> The first CSV row is the header row and is never treated as data. The first header cell identifies the date/index column; it may be empty (as in the sample) or contain a label such as `Date`. Every remaining header cell is an asset ticker. Tickers are trimmed of surrounding whitespace and must be non-empty, unique, and must not end with the reserved Polars de-duplication suffix `_duplicated_<digits>`. Data rows contain a date in the first column and one decimal daily return per ticker.

- `has_header=True` is mandatory in every CSV read. No `has_header=False` call exists in the v3 pipeline or tests.
- The first header cell is accepted as empty or any label (renamed internally to `date`); it is not returned as a ticker.

### 1.2 Compliance test results (`has_header=True`, Polars 2.2.0)

Probe code used `pl.read_csv(..., has_header=True, infer_schema=False, truncate_ragged_lines=False, ignore_errors=False)`:

| Input | Observed result with `has_header=True` | v3 handling |
|---|---|---|
| Sample `returns.csv` | shape `(502, 13)`, columns `['', 'SPY US Equity', ...]`, first data row `('2023-05-15', None, ...)` | Header consumed; blank first label accepted; empty-return leading row dropped; result `(501, 12)` returns |
| Exact duplicate tickers `date,A,A` | Columns renamed `['date', 'A', 'A_duplicated_0']` (no error) | Detect `_duplicated_\d+$` -> `DuplicateTickerError` |
| Three duplicates `A,A,A` | `['date', 'A', 'A_duplicated_0', 'A_duplicated_1']` | Detect suffix -> `DuplicateTickerError` |
| Ticker already named `A_duplicated_0` plus duplicate `A,A` | Raises `DuplicateError` ("de-duplication ... failed") | Catch `DuplicateError` -> `DuplicateTickerError` |
| Legitimate ticker `A_duplicated_0` (no duplicates) | Reads normally with that name | Rejected by reserved-suffix rule; documented reserved pattern |
| Whitespace duplicate `' A ', 'A'` | Distinct columns `' A '` and `'A'` | Strip names, then duplicate check -> `DuplicateTickerError` |
| Blank ticker `date,,B` | Column name `''` | `BlankTickerError` |
| Whitespace around tickers/cells, BOM, CRLF | Columns/data contain whitespace; BOM/CRLF handled by Polars | Strip strings; accept |
| Header only `date,A,B` | shape `(0, 3)` (no exception) | `InsufficientDataError` |
| Empty file | `NoDataError: empty CSV` | `CSVValidationError` (`invalid_csv`) |
| `hello world` | 1 column, 0 rows | `BlankTickerError` (needs date + >=1 ticker) |
| Ragged extra cell | `ComputeError` | `CSVValidationError` (`invalid_csv`) |
| Invalid UTF-8 | `ComputeError` | `CSVValidationError` (`invalid_csv`) |

**`with_column_names` callback test (why not to use it):**

- Callback observed `['', 'SPY US Equity', ...]` for the sample, but for duplicates it received **already-renamed** names `['date', 'A', 'A_duplicated_0']`.
- Raising `ValueError('blank ticker')` inside the callback produced a Rust panic:
  `thread '<unnamed>' panicked ... PanicException: python function failed: PyErr { type: <class 'ValueError'>, value: ValueError('blank ticker') }`.
- **Ruling:** never raise inside `with_column_names`; do not use it for validation. Validate after `read_csv` using the rules above.

### 1.3 Verified strict parser (v3 code shape)

```python
import re
import polars as pl

DUP_SUFFIX = re.compile(r"_duplicated_\d+$")

def parse_returns_csv(raw: bytes) -> tuple[list[str], pl.DataFrame]:
    try:
        # Header row is ALWAYS the ticker row: no has_header=False anywhere.
        df = pl.read_csv(
            raw,
            has_header=True,
            infer_schema=False,
            truncate_ragged_lines=False,
            ignore_errors=False,
        )
    except pl.exceptions.NoDataError as exc:
        raise EmptyFileError("CSV file is empty") from exc
    except pl.exceptions.DuplicateError as exc:
        raise DuplicateTickerError("Duplicate ticker header detected") from exc
    except pl.exceptions.ComputeError as exc:
        raise CSVValidationError("Malformed CSV row or encoding") from exc

    if df.width < 2:
        raise BlankTickerError("CSV must contain a date column and at least one ticker column")

    raw_tickers = list(df.columns[1:])
    if any(DUP_SUFFIX.search(name) for name in raw_tickers):
        raise DuplicateTickerError(
            "Duplicate ticker header detected (Polars reserved _duplicated_N suffix)"
        )

    tickers = [name.strip() for name in raw_tickers]
    if any(t == "" for t in tickers):
        raise BlankTickerError("Ticker header cannot be blank")
    if len(set(tickers)) != len(tickers):
        raise DuplicateTickerError("Duplicate ticker header after trimming whitespace")
    if len(tickers) > effective_settings.max_assets:
        raise LimitExceededError(...)

    df.columns = ["date"] + tickers
    df = df.with_columns([pl.col(c).str.strip_chars() for c in df.columns])

    # Rows where all return cells are empty/blank are structural and dropped.
    all_blank_returns = pl.all_horizontal(
        [pl.col(c).is_null() | (pl.col(c) == "") for c in tickers]
    )
    df = df.filter(~all_blank_returns)
    if df.height < effective_settings.min_observations:
        raise InsufficientDataError(...)

    # Completeness: no null/empty cells anywhere (dates included).
    nulls = df.null_count().row(0)
    if any(n > 0 for n in nulls):
        bad = {c: n for c, n in zip(df.columns, nulls) if n > 0}
        raise IncompleteDataError("CSV contains empty/missing cells", columns=bad)
    for c in df.columns:
        if df.select((pl.col(c) == "").any()).item():
            raise IncompleteDataError("CSV contains empty cells", column=c)

    # Dates: ISO YYYY-MM-DD, unique, sorted for deterministic scenario order.
    try:
        dates = df.select(pl.col("date").str.strptime(pl.Date, strict=True))
    except Exception as exc:
        raise InvalidDateError("Dates must be valid ISO YYYY-MM-DD values") from exc
    if dates["date"].null_count():
        raise InvalidDateError("Dates must be valid ISO YYYY-MM-DD values")
    if dates["date"].n_unique() != df.height:
        raise InvalidDateError("Duplicate dates are not allowed")
    df = df.sort("date")

    # Numeric validation with location context; custom NonFiniteValueError alerts user.
    bad_numeric: dict[str, int] = {}
    violations: list[dict[str, str]] = []
    for ticker in tickers:
        casted = df.select(pl.col(ticker).cast(pl.Float64, strict=False).alias("v"))["v"]
        if casted.is_null().any():
            bad_numeric[ticker] = int(casted.is_null().sum())
            continue
        if not casted.is_finite().all():
            bad_rows = (
                df.with_row_index("idx")
                .with_columns(casted.alias("v"))
                .filter(~casted.is_finite())
            )
            for row in bad_rows.iter_rows(named=True):
                val = row["v"]
                if isinstance(val, float) and val != val:
                    kind = "NaN"
                elif val > 0:
                    kind = "Infinity"
                else:
                    kind = "-Infinity"
                violations.append({"ticker": ticker, "date": str(row["date"]), "kind": kind})
    if bad_numeric:
        raise InvalidNumericError("Non-numeric values in return columns", columns=bad_numeric)
    if violations:
        summary = "; ".join(
            f"{v['kind']} at ticker '{v['ticker']}', date '{v['date']}'" for v in violations[:5]
        )
        raise NonFiniteValueError(
            f"NaN/Infinity values are not allowed in returns: {summary}",
            violations=violations[:10],
            total_violations=len(violations),
        )

    df = df.with_columns([pl.col(c).cast(pl.Float64).alias(c) for c in tickers])
    return tickers, df
```

Observed outputs on the same cases as section 1.2:

| Case | Result |
|---|---|
| Sample | `(501, 13)` after blank return row drop; 12 tickers; dates 2023-05-16..2025-05-14 |
| Duplicate exact / 3 duplicates / suffix collision / whitespace duplicate / reserved suffix | `DuplicateTickerError` (`duplicate_ticker`) |
| `NaN` ticker B, date 2024-01-01 | `NonFiniteValueError`: `"NaN/Infinity values are not allowed in returns: NaN at ticker 'B', date '2024-01-01'"`, context violations `[{"ticker":"B","date":"2024-01-01","kind":"NaN"}]` |
| `inf` / `-inf` ticker A, date 2024-01-01 | `NonFiniteValueError`; message includes `Infinity` / `-Infinity` and ticker/date (v3 code distinguishes sign; the initial probe collapsed signs and that was corrected) |
| Non-numeric (`abc`) | `InvalidNumericError` context `{"columns": {"B": 1}}` |
| Missing cell | `IncompleteDataError` context `{"columns": {"B": 1}}` |
| Bad date / duplicate date | `InvalidDateError` (`invalid_date`) |
| Whitespace, BOM, CRLF, blank leading return row | Accepted |
| Header only | `InsufficientDataError` (`rows=0`) |
| Empty / garbage text | `CSVValidationError` / `BlankTickerError` |

**Strict parse performance with `has_header=True` (v3 parser):** 12x501 sample: **4.5 ms**; 100x2000 (4.35 MB): **49.0 ms**; 300x5000 (32.5 MB): **172.7 ms**. The `has_header=True` path is in the same millisecond/sub-second class as the v2 measurements and remains far below the 45 s budget.

**Performance note:** the per-ticker loop for non-finite detection is acceptable at these sizes; for large N it can be vectorized (`df.select(tickers)` + finite masks) while preserving the same error context. Keep `POLARS_MAX_THREADS` set to container CPU allocation before import, as in v2.

### 1.4 Dict writing (unchanged, Polars-based)

```python
weights_dict = pl.DataFrame([weights], schema=tickers, orient="row").to_dicts()[0]
weights_dict = {k: float(v) for k, v in weights_dict.items()}
```

Measured ~25 us (12 assets), ~600 us (500 assets), ~2.6 ms (2,000 assets). `to_dict(as_series=False)` is column-oriented; not used for `optimal_portfolio`. JSON encoding remains FastAPI/Pydantic with finite floats only.

---

## 2. Custom error classes and user-facing alerts

### 2.1 Exception hierarchy

All domain errors derive from `APIError` and are mapped by one FastAPI exception handler:

```json
{
  "detail": {
    "code": "non_finite_value",
    "message": "NaN/Infinity values are not allowed in returns: NaN at ticker 'B', date '2024-01-01'",
    "context": {
      "violations": [{"ticker": "B", "date": "2024-01-01", "kind": "NaN"}],
      "total_violations": 1
    }
  }
}
```

| Class | HTTP | `code` | When / user message |
|---|---:|---|---|
| `UnsupportedFileTypeError` | 415 | `unsupported_file_type` | Filename not `.csv`, missing, path separators/control chars |
| `UnauthorizedError` | 401 | `invalid_api_key` | Provided `X-API-Key` does not match configured keys |
| `AdminKeyRequiredError` | 403 | `admin_key_required` | Override fields sent without admin key/feature |
| `FileTooLargeError` | 413 | `file_too_large` | Upload exceeds global `MAX_UPLOAD_BYTES` |
| `APIError` / `ValidationAPIError` | 422 | `validation_error` | Form field missing/wrong type/bad range (normalized FastAPI errors) |
| `EmptyFileError` | 422 | `invalid_csv` | Empty CSV (`NoDataError`) |
| `EncodingError` | 422 | `invalid_csv` | Invalid UTF-8 / malformed CSV (`ComputeError`) |
| `InvalidHeaderError` / `BlankTickerError` | 422 | `invalid_csv` / `blank_ticker` | No date+ticker columns, blank ticker, bad header |
| `DuplicateTickerError` | 422 | `duplicate_ticker` | Exact duplicate (Polars suffix/`DuplicateError`), duplicate after strip, reserved `_duplicated_N` ticker |
| `RaggedRowError` | 422 | `invalid_csv` | Wrong row width / extra fields |
| `IncompleteDataError` | 422 | `incomplete_data` | Null/empty cell in a data row (incl. empty date with returns); context lists columns/counts |
| `InvalidNumericError` | 422 | `invalid_numeric` | Non-numeric return cell; context lists columns/counts |
| `NonFiniteValueError` | 422 | `non_finite_value` | Explicit NaN/±Infinity alert with ticker/date/kind; first 10 violations + total |
| `InvalidDateError` | 422 | `invalid_date` | Non-ISO or duplicate dates; message states ISO `YYYY-MM-DD` and uniqueness |
| `InsufficientDataError` | 422 | `insufficient_data` | `T < effective min_observations` / < 2 rows; context has `rows`, `required` |
| `LimitExceededError` | 422 | `limit_exceeded` | `N`, `T`, or `N*T` exceeds effective limits; context has limit/observed/allowed |
| `OverrideValidationError` | 422 | `invalid_override` / `override_limit_exceeded` | Bad override type/range exceeding hard floor/ceiling |
| `InfeasibleMaxWeightError` | 422 | `infeasible_max_weight` | `N * max_weight < 1`; message states required `max_weight >= 1/N` |
| `InfeasibleRiskLevelError` | 422 | `infeasible_risk_level` | `risk_level` below computed minimum CVaR95; message includes `min_cvar` |
| `DegenerateReturnsError` | 422 | `degenerate_returns` | Strict mode only; otherwise fallback chain applies |
| `RequestTimeoutError` | 504 | `request_timeout` | 45 s deadline / HiGHS time limit reached |
| `SolverFailureError` / unexpected | 500 | `solver_failure` / `internal_error` | Non-timeout solver/post-check failure; generic message + request id |

### 2.2 Alerting rules

- **NaN/Inf:** `NonFiniteValueError` message explicitly says `NaN/Infinity values are not allowed in returns`, names up to 5 `(kind, ticker, date)` locations, and includes a structured `context.violations` list (capped at 10) plus `total_violations`. It never includes raw cell text. Status 422.
- **Incomplete data:** `IncompleteDataError` reports columns and missing counts; no imputation; 422.
- **Duplicate tickers:** `DuplicateTickerError` explains the reserved suffix caveat when triggered by `_duplicated_N`; clients should rename the ticker.
- **All errors:** one handler; no tracebacks/raw Polars messages; logs contain request id, error code, counts/context metadata (no raw returns, no API keys).
- **Form validation:** FastAPI `RequestValidationError` normalized to `validation_error`; include field name and reason, not raw file bytes.

---

## 3. Runtime API-key resolution, `.env`, and admin overrides

### 3.1 Can admin overrides work at execution time? — Yes (verified)

A FastAPI `TestClient` proof of concept (multipart upload + optional override form fields + `X-API-Key` dependency) produced:

| Request | Result |
|---|---|
| No header, default fields | 200, anonymous, defaults `min_observations=60, max_assets=500, max_observations=10000, max_cells=1000000` |
| Regular user key | 200, principal role `user`, defaults |
| Invalid key | 401 `invalid_api_key` |
| Regular key + `min_observations=10` | 403 `admin_key_required` |
| Admin key + `min_observations=10, max_assets=100` | 200, effective settings updated, role `admin` |
| Admin key + `max_assets=9999` (above hard ceiling 5000) | 422 `override_limit_exceeded` |
| Non-CSV filename | 415 `unsupported_file_type` |

This confirms FastAPI can carry optional form fields alongside the file/`risk_level`/`max_weight` and resolve the principal at execution time before parsing the file bytes.

### 3.2 `.env` configuration and key storage

- `.env` is **not committed** (`.gitignore`), has a committed `.env.example` with placeholders, and per POC directive is **not dockerignored** so it is available at cold start. Load at startup with `load_dotenv(override=False)` (platform env vars take precedence).
- Recommended loader: `python-dotenv` 1.2.4 — BSD-3, ~180 KB venv, ~35 ms import, one package. `pydantic-settings` 2.16.4 adds ~8.3 MB venv and ~327 ms import (plus optional cloud SDK extras in metadata) for no needed benefit; use a small `Settings` dataclass + `python-dotenv` (or a 20-line stdlib parser) instead.
- Proposed `.env` shape (keys map to role + features; fail fast at startup on malformed JSON, duplicate keys, unknown role/feature):

```dotenv
# .env — gitignored; copied/mounted for POC cold start; never commit real secrets
API_KEYS_JSON={"user-key-0001":{"role":"user","features":[]},"admin-key-0001":{"role":"admin","features":["admin_overrides"]}}
DEFAULT_MIN_OBSERVATIONS=60
DEFAULT_MAX_ASSETS=500
DEFAULT_MAX_OBSERVATIONS=10000
DEFAULT_MAX_CELLS=1000000
HARD_MIN_OBSERVATIONS_FLOOR=2
HARD_MAX_ASSETS=5000
HARD_MAX_OBSERVATIONS=100000
HARD_MAX_CELLS=10000000
MAX_UPLOAD_BYTES=10485760
REQUEST_TIMEOUT_S=45
```

- **Feature model:** `Principal(role, features, key_id)`. Anonymous has empty features. Regular keys have configured features (POC: `[]`, same as anonymous). Admin key has `admin_overrides`. Future keys can be granted existing features by env change; new features require code checks. No implicit admin based on role name alone; check explicit feature.
- **Security caveat (must document):** `.dockerignore` only controls what enters the Docker build context. If `.env` is not ignored and the Dockerfile runs `COPY . .`, the secrets are baked into an image layer and readable by anyone with image access. Safer alternatives that still work at cold start: `docker run --env-file .env ...`, Cloud Run/Fly secrets/env vars, or a mounted secret. If the POC requires the `.env` inside the image, copy it only in the final runtime stage, restrict registry/image access, set file mode 600, never log, and rotate keys. Do not commit `.env`.
- API keys should be long random values, rotated; no keys in query strings; keys compared with `secrets.compare_digest`; duplicate key values across entries rejected at startup.

### 3.3 Runtime validation flow

```
STARTUP
  load .env (override=False) -> parse API_KEYS_JSON -> validate roles/features/duplicates
  build immutable BaseSettings (defaults) + HardLimits

PER REQUEST
  1. Validate filename extension (.csv) -> 415  [before file read]
  2. Read bounded upload bytes -> 413
  3. Resolve X-API-Key (optional header) -> Principal:
       - header absent: anonymous, empty features
       - no keys configured: anonymous (POC open mode; header ignored)
       - header present + keys configured: constant-time match -> Principal, else 401
  4. Parse optional admin override form fields; if present:
       - require feature "admin_overrides" -> else 403
       - validate allowlist/types/bounds -> else 422
  5. EffectiveSettings = BaseSettings overridden (admin only) and clamped to HardLimits
  6. Pass (tickers, returns, risk_level, max_weight, EffectiveSettings, deadline) downstream
  7. Optimization -> OptimizationOutcome -> response (body + headers)
  8. Audit log: request id, key_id (if any), role, effective limits, outcome/fallback; never key secret
```

- **Ordering note:** FastAPI/Starlette parse multipart form parts before the route handler; the auth dependency cannot prevent a huge body from being parsed. Enforce the global hard upload limit in gateway/ASGI middleware (and platform request-size limits), then apply per-key/effective checks. This is why `max_upload_bytes` is not a payload override: use the global hard limit for all requests; if an admin needs higher upload during POC, use a per-key limit resolved from the header in middleware or a separate deployment config, not a form field.
- **Form overrides allowlist (recommended):** `min_observations` (int, floor 2, default 60), `max_assets` (int, 1..hard max 5000), `max_observations` (int, 2..hard max 100000), `max_cells` (int, 1..hard max 10000000). Unknown form fields: FastAPI ignores them by default; document that only the allowlist is honored (or add strict form-key validation in a later iteration). Do not allow admin to raise `risk_level`/`max_weight` validation bounds, change `alpha`, or exceed the 45 s deadline. If future admin overrides include algorithm defaults (e.g., `cvar_alpha`), add them explicitly with bounds and tests.
- **Downstream propagation:** the same immutable `EffectiveSettings` object goes to `parse_returns_csv`, `optimize_portfolio`, fallback selection, and response logging. No global mutation; concurrent requests with different admin overrides do not interfere.
- **Errors:** `min_observations` override > T -> `InsufficientDataError` with effective required value; `max_*` lower than uploaded N/T -> `LimitExceededError`; override > hard max -> 422; user override -> 403; bad key -> 401.

---

## 4. Model fallbacks: computation, propagation, and user communication

### 4.1 Fallback trigger matrix

| Condition | Action | HTTP | User signal |
|---|---|---:|---|
| Valid input; `min_cvar > ZERO_EPS`; Dinkelbach converges within iteration/deadline | Return ratio optimum | 200 | No fallback; objective `cvar_ratio` |
| Valid input; `min_cvar <= ZERO_EPS` (tail loss zero/negative; ratio undefined/negative) | Skip Dinkelbach; solve max-return-under-CVaR LP | 200 | fallback reason `degenerate_cvar_ratio`; objective `max_return_cvar_cap`; message explains |
| Dinkelbach reaches `MAX_ITER` (20) without convergence | Solve max-return-under-CVaR LP with remaining budget | 200 | fallback reason `max_iterations`; objective `max_return_cvar_cap` |
| Dinkelbach returns non-timeout solver error (status 4/3) | Try max-return LP; if that fails, use min-CVaR seed | 200 | fallback reason `solver_error`; objective `max_return_cvar_cap` or `min_cvar` |
| Max-return fallback returns non-timeout solver error | Use precomputed min-CVaR seed `w_min` | 200 | fallback reason `min_cvar_seed`; objective `min_cvar` |
| Deadline reached / HiGHS status 1 (time limit) at any stage | Stop; return no portfolio | 504 | `request_timeout` error body; requirement is 5xx |
| `max_weight * N < 1` or `min_cvar > risk_level` | Reject | 422 | `infeasible_max_weight` / `infeasible_risk_level`; no fallback |
| Validation/auth/size/extension error | Reject | 4xx | custom error; no fallback |
| Final post-check fails (sum/bounds/CVaR/finite) | Reject | 500 | `solver_failure`; never return invalid weights |

### 4.2 How fallbacks are computed and passed over

```python
@dataclass(frozen=True)
class FallbackInfo:
    reason: str          # degenerate_cvar_ratio | max_iterations | solver_error | min_cvar_seed
    objective: str       # max_return_cvar_cap | min_cvar
    message: str

@dataclass(frozen=True)
class OptimizationOutcome:
    weights: list[float]
    objective: str       # cvar_ratio | max_return_cvar_cap | min_cvar
    achieved_cvar: float
    min_cvar: float
    iterations: int
    solver_status: int
    fallback: FallbackInfo | None = None
```

Sequence inside `optimize_portfolio(returns, risk_level, max_weight, settings, deadline)`:

1. Check `N * max_weight >= 1 - tol`; else `InfeasibleMaxWeightError`.
2. Solve min-CVaR LP -> `(w_min, min_cvar)`. If status 2 -> infeasible; status 1/deadline -> `RequestTimeoutError`; other -> `SolverFailureError`. If `min_cvar > risk_level + tol` -> `InfeasibleRiskLevelError` (context includes `min_cvar`).
3. If `min_cvar <= ZERO_EPS`: compute max-return-under-CVaR LP. If optimal -> `OptimizationOutcome(..., objective="max_return_cvar_cap", fallback=FallbackInfo("degenerate_cvar_ratio", ...))`. If non-timeout solver error and time remains -> use `w_min` with `FallbackInfo("min_cvar_seed", "min_cvar", ...)`. If deadline/time limit -> 504.
4. Otherwise run Dinkelbach ratio iterations. Each LP gets `time_limit = deadline - now - margin`; check `now >= deadline` -> 504. On convergence -> outcome `cvar_ratio`; `iterations` recorded.
5. On max iterations or non-timeout solver error: try max-return LP (remaining budget). If optimal -> outcome `max_return_cvar_cap` with trigger reason (`max_iterations`/`solver_error`). If that fails non-timeout -> use `w_min` as `min_cvar` with `min_cvar_seed`. If deadline -> 504.
6. Post-check every candidate with NumPy (`abs(sum-1)<=1e-6`, `0<=w<=max_weight+1e-6`, recomputed RU CVaR <= `risk_level + 1e-6`, finite). Failure -> `SolverFailureError`; never return a failed candidate. Return `OptimizationOutcome`.

- The precomputed `w_min` seed is the guaranteed-safe fallback because it is feasible by construction when `min_cvar <= risk_level`; no extra LP is needed.
- Pass the `OptimizationOutcome` from the domain layer to the API layer; the API layer maps it to JSON/headers and logs. The raw weights never go through fallback logic again.
- Determinism: no randomness; tie-breaking fixed by solver/version; fallbacks are pure deterministic functions of inputs and effective settings.
- Admin overrides affect limits/settings, not the fallback chain semantics; deadline 45 s is not overridable.
- Why not fallback on timeouts: the directive requires a 5xx when the service cannot reply within 45 s; returning a fallback after the deadline would violate it. Why not fallback on invalid data/auth: those are client/security errors, not optimization outcomes.

### 4.3 What we tell the user

**Recommended response shape (backward compatible):**

- **Normal 200:** body remains exactly the required shape:
  ```json
  {"optimal_portfolio": {"SPY US Equity": 0.15, "...": 0.0}}
  ```
  Headers:
  - `X-Optimization-Objective: cvar_ratio`
  - `X-Optimization-Fallback: none`
  - `X-CVaR95-Achieved: 0.01314` (example)
- **Fallback 200:** body keeps `optimal_portfolio` and adds a top-level `fallback` object (documented as optional in OpenAPI):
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
  Headers carry the same objective/fallback/achieved values. If strict response-schema compatibility is required (only `optimal_portfolio` allowed), move the fallback object to headers only; confirm before implementation.
- **Error responses:** structured `{"detail": {"code", "message", "context"}}`; examples:
  - `NonFiniteValueError` (422): message and violations as in section 2.
  - `InfeasibleRiskLevelError` (422): `"risk_level 0.01 is below the minimum achievable CVaR95 0.01256 for max_weight=0.15"`.
  - `RequestTimeoutError` (504): `"Request exceeded the 45-second processing limit"`.
  - `SolverFailureError` (500): generic message + request id; no internals.
- **User-facing fallback messages:** all state the objective actually used, why the fallback occurred, and that constraints were checked. Never claim the CVaR-ratio optimum was returned when a fallback was used. Tests must assert both body/headers and the absence of fallback fields/headers (`none`) on normal responses.

**What needs to happen to have this (implementation checklist):**

1. Domain `OptimizationOutcome`/`FallbackInfo` dataclasses and a solver wrapper that returns status codes/iteration counts/achieved CVaR.
2. Feasibility min-CVaR seed precomputation; Dinkelbach loop with per-LP deadline/time_limit; fallback functions as deterministic steps.
3. Custom exceptions and central FastAPI exception handler; response schema/headers; Pydantic models or JSONResponse.
4. Tests: synthetic degenerate-tail returns (all non-negative / constant) -> fallback; injected solver stub for max-iterations and solver-error paths; binding/non-binding cap; infeasible max_weight/risk; timeout using tiny deadline / time_limit; post-check failure; normal path has no fallback fields; admin override changes effective min_observations etc.; API key 401/403/200 matrices.

---

## 5. Consolidated guardrails and defaults (v3)

| Guardrail | Default / rule | Enforced by | Failure |
|---|---|---|---|
| Extension | Filename must end `.csv` (case-insensitive); reject path separators/control chars | Route/dependency before file processing | 415 `unsupported_file_type` |
| Upload size | `MAX_UPLOAD_BYTES=10 MiB` (global hard; not a form override) | ASGI middleware/gateway + bounded `UploadFile.read` | 413 `file_too_large` |
| Header reading | `has_header=True` always; first header cell date/index; rest tickers; reserved `_duplicated_\d+$` rejected | Polars strict parser | 422 `duplicate_ticker`/`invalid_csv` |
| Header/ticker validation | Non-empty, unique after strip, N bounds | Parser | 422 custom errors |
| Data completeness | Drop all-empty-return rows; reject null/empty cells, non-numeric, NaN/±Inf, bad/duplicate dates | Parser | 422 `incomplete_data` / `invalid_numeric` / `non_finite_value` / `invalid_date` |
| Limits | Defaults: min obs 60, max assets 500, max obs 10,000, max cells 1,000,000; admin overrides clamped to hard ceilings (e.g., 5,000 assets, 100,000 obs, 10M cells; min-obs floor 2) | EffectiveSettings | 422 `limit_exceeded` / `override_limit_exceeded` |
| Timeout | 45 s processing deadline; solver `time_limit`; deadline check between LPs | Optimizer | 504 `request_timeout` |
| Auth | Optional `X-API-Key`; env-configured key set; anonymous default; invalid provided key 401; admin feature for overrides | Dependency + EffectiveSettings resolver | 401/403 |
| Injection | No eval/exec/pickle/shell/dynamic SQL/path from filename; safe exception mapping; no raw returns/keys in logs; ticker control-char/length checks | Parser/route/logging | sanitized errors |
| Determinism | Pinned versions; fixed matrix/column/date ordering; no randomness; repeated-solve tests | Code/tests | test failure |
| Fallbacks | CVaR ratio -> max-return LP -> min-CVaR seed; never on timeout/invalid/infeasible; explicit metadata | Optimizer/API | 200 with fallback signal; 504/422/500 as specified |

**Admin-override form fields (only with explicit `admin_overrides` feature):** `min_observations`, `max_assets`, `max_observations`, `max_cells`. All integers, validated within hard floors/ceilings. Not allowed: changing `risk_level`/`max_weight` validation bounds, algorithm alpha, or the 45 s deadline. `max_upload_bytes` remains a global middleware/gateway concern.

**`.env` / Docker:** `.env` gitignored, present at cold start; not in `.dockerignore` per POC requirement; document the image-layer secret risk and prefer runtime env-file/secret manager for production. Provide `.env.example` with placeholders and startup validation (fail fast on malformed keys/roles/features/duplicates).

---

## 6. Unchanged v2 model/package findings (recap)

The v2 research remains authoritative for the model math, benchmarks, and package footprints; summary:

- CVaR95 (RU, alpha=0.05, daily loss fraction) is selected: coherent, convex, LP, no covariance/normal assumption.
- Objective: max expected return / CVaR95 ratio under `CVaR95 <= risk_level`, `sum(w)=1`, `0<=w<=max_weight`, solved by Dinkelbach LP with SciPy HiGHS (`linprog`, sparse `A_ub`, `presolve=True`, `time_limit`). Sample full: ret 14.93%, vol 9.66%, Sharpe 1.546, CVaR95 1.314%, 4 iterations; max-return-under-CVaR caps 2.0%/1.5% give 20.87%/16.72% return; min CVaR gives 13.68% return/1.256% CVaR. Out-of-sample 70/30: CVaR-ratio matched robust max-Sharpe (test Sharpe 0.60, CVaR 1.89%), while max-return breached the tail budget.
- SciPy HiGHS deterministic on repeated solves (bit-identical); statuses 0/1/2/3/4; time_limit supported; avoid unknown options (`threads` caused status 4). Sample LP ~5-10 ms; 300x3000 ~4.6-4.7 s; 500x5000 ~6.3 s (max-return) / ~31 s (min CVaR) on synthetic data; hard limits + time_limit required.
- Runtime core stack: FastAPI/Uvicorn/python-multipart/Polars/NumPy/SciPy; optionally `python-dotenv`. Core venv ~344 MB; CVXPY +275 MB, PyPortfolioOpt +362 MB, skfolio +207 MB, Riskfolio-Lib +856 MB, QuantStats +194 MB, arch +101 MB — rejected for runtime. OSV check on 2026-12-25: 0 advisories for tested versions.
- Guardrails from v2 remain (no imputation, strict CSV, structured errors, safe logging, thread pool config, Cloud Run/Fly deployment).

---

## 7. Decisions to confirm before revising the design spec

1. **Header duplicate handling:** accept the v3 solution — `has_header=True`, reject Polars reserved `_duplicated_<digits>` suffix and catch `DuplicateError` — and document that tickers must not end with that suffix. (Alternative would require a non-Polars raw-header pre-parse, which conflicts with the Polars-only directive.)
2. **Admin overrides:** confirm the allowlist (`min_observations`, `max_assets`, `max_observations`, `max_cells`), default/hard values, and that `max_upload_bytes` stays a global middleware/gateway limit (not a form override). Confirm that regular keys have no extra features in POC and the admin feature name is `admin_overrides`.
3. **API key policy:** no header = anonymous defaults; invalid header = 401; when no keys are configured, open POC mode (header ignored); confirm `.env`/image security caveat handling.
4. **Fallback response shape:** fallback 200 adds a top-level `fallback` object (plus headers for all 200s), or headers-only if strict body schema is required. Confirm fallback chain order and that timeouts always return 504.
5. **Model:** CVaR95 RU daily loss fraction + ratio Dinkelbach (as in v2) remains the selected model; confirm.

After confirmation, the next step is to revise `solution/docs/superpowers/specs/2026-12-25-portfolio-optimization-service-design.md` to v2 (or create a v2 spec) and then run `superpowers:writing-plans`. No product code is written until the revised spec is approved.

---

## 8. References (v3 additions)

1. Polars `read_csv` API (header, schema, errors, duplicate behavior): https://docs.pola.rs/api/python/stable/reference/api/polars.read_csv.html
2. Polars documentation: https://docs.pola.rs/
3. FastAPI API key security (header dependencies, `APIKeyHeader`): https://fastapi.tiangolo.com/tutorial/security/api-key/
4. FastAPI file uploads / forms: https://fastapi.tiangolo.com/tutorial/request-files/ and https://fastapi.tiangolo.com/tutorial/request-forms-and-files/
5. python-dotenv: https://pypi.org/project/python-dotenv/
6. OWASP File Upload Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html
7. OWASP CSV Injection: https://owasp.org/www-community/attacks/CSV_Injection
8. SciPy `linprog` (HiGHS options/statuses/time_limit): https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html
9. Rockafellar & Uryasev (2000), Artzner et al. (1999), Dinkelbach (1967), CVaR/EVaR/robust references: as listed in v2 report section 8.

---

## Appendix A: v3 reproduction artifacts (scratch, not committed)

- `/tmp/fintual-research/polars_header_probe.py` — `has_header=True` and `with_column_names` callback tests (callback panic observed).
- `/tmp/fintual-research/polars_header_probe2.py` — duplicate suffix/collision/whitespace/BOM/blank header cases.
- `/tmp/fintual-research/polars_v3_parse.py` and `polars_v3_defs.py` — strict v3 parser and custom errors for NaN/Inf/date/completeness; benchmarked sample 4.5 ms, 4.35 MB 49.0 ms, 32.5 MB 172.7 ms.
- `/tmp/fintual-research/api_key_poc.py` — FastAPI TestClient proof for optional `X-API-Key`, roles, admin overrides, hard limits, extension 415.
- `/tmp/fp-dotenv` / `/tmp/fp-settings` — python-dotenv vs pydantic-settings footprint/import comparison.
