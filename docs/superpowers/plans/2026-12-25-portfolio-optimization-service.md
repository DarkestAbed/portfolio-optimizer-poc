# Portfolio Optimization Service Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and deploy a production-oriented FastAPI service that optimizes long-only portfolios with empirical CVaR95 constraints and a CVaR95-ratio objective from uploaded CSV returns, with Polars strict I/O, custom errors, runtime API keys/admin overrides, and a deterministic fallback chain.

**Architecture:** A modular monolith in `solution/`: FastAPI routes resolve auth/effective settings and offload CSV parsing + LP optimization to a worker thread under a 45 s deadline. Polars (`has_header=True`) parses/validates and returns NumPy arrays; `domain/optimizer.py` builds sparse CVaR LPs, solves with SciPy HiGHS, runs Dinkelbach ratio iterations, and applies explicit fallbacks (`w_maxret`, then `w_min`). Results are mapped to the required JSON body/headers via Pydantic and Polars dict writing.

**Tech Stack:** Python 3.14, uv, FastAPI, Uvicorn, python-multipart, Polars, NumPy, SciPy (HiGHS), python-dotenv, PyTest, httpx2, ruff, pyflakes, Docker, GitHub Actions, Cloud Run (Fly.io fallback).

**Spec:** `docs/superpowers/specs/2026-12-25-portfolio-optimization-service-design.md` (v2). Research: `docs/research/20261225-portfolio-optimization-techniques-v3.md` (authoritative), v2, v1.

## Global Constraints

- Work in `solution/`; Python 3.14 (`.venv` via uv, `.python-version` = 3.14); lock with `uv.lock`; CI/Docker `uv sync --frozen`.
- Runtime dependencies exactly: `fastapi`, `uvicorn`, `python-multipart`, `polars`, `numpy`, `scipy`, `python-dotenv`. Never add `cvxpy`, `pyportfolioopt`, `riskfolio-lib`, `skfolio`, `pandas`, `pydantic-settings` to runtime.
- Dev dependencies: `pytest`, `ruff`, `pyflakes`, `httpx2` (remove `httpx`; Starlette 1.11.2 TestClient requires httpx2 to avoid deprecation warning).
- CSV read directive: **always** `pl.read_csv(..., has_header=True, infer_schema=False, truncate_ragged_lines=False, ignore_errors=False)`. Never use `has_header=False` anywhere in code/tests. Never use `with_column_names` for validation (raising inside it panics Rust).
- Header contract: first header cell is date/index (may be empty or any label); every remaining header cell is a ticker; strip whitespace; non-empty, unique; reject Polars reserved suffix `_duplicated_\d+$`; catch `DuplicateError`; document reserved suffix.
- Numeric constants: `CVAR_ALPHA=0.05`, `CVAR_ZERO_EPS=1e-12`, `FEASIBILITY_TOL=1e-6`, `WEIGHT_CLAMP_EPS=1e-9`, `DINKELBACH_MAX_ITER=20`, `DINKELBACH_TOL=1e-9`, `TRADING_DAYS=252` (display only).
- Env defaults: `ENV_FILE=.env`, `DEFAULT_MIN_OBSERVATIONS=60`, `DEFAULT_MAX_ASSETS=500`, `DEFAULT_MAX_OBSERVATIONS=10000`, `DEFAULT_MAX_CELLS=1000000`, `HARD_MIN_OBSERVATIONS_FLOOR=2`, `HARD_MAX_ASSETS=5000`, `HARD_MAX_OBSERVATIONS=100000`, `HARD_MAX_CELLS=10000000`, `MAX_UPLOAD_BYTES=10485760`, `REQUEST_TIMEOUT_S=45`, `SOLVER_DEADLINE_MARGIN_S=1.0`.
- Form fields: required `file`, `risk_level` (`0 < x <= 1.0`, daily CVaR95 loss fraction), `max_weight` (`0 < x <= 1.0`); optional admin-only `min_observations`, `max_assets`, `max_observations`, `max_cells` (ints; bounds in spec §5.4). Header `X-API-Key` optional.
- API-key policy: no header -> anonymous defaults; keys configured + header present non-matching -> 401 `invalid_api_key`; no keys configured -> open POC mode (header ignored); override fields require feature `admin_overrides` else 403 `admin_key_required`. Never log/pass raw keys.
- Error shape: `{"detail": {"code": str, "message": str, "context": dict}}`; context always present; never raw return values/keys/tracebacks/Polars snippets. Timeout is HTTP 504 `request_timeout`.
- Success shape: normal 200 body exactly `{"optimal_portfolio": {ticker: float}}`; fallback 200 adds top-level `fallback` object; every 200 has `X-Request-ID`, `X-Optimization-Objective`, `X-Optimization-Fallback`, `X-CVaR95-Achieved` (`f"{achieved:.8f}"`).
- Fallback rules: `reason` in `degenerate_cvar_ratio|max_iterations|solver_error` when returning `w_maxret` (objective `max_return_cvar_cap`); `reason="min_cvar_seed"` whenever returning `w_min` (objective `min_cvar`); `objective="cvar_ratio"` and `fallback=None` only on converged primary; deadline/status 1 -> 504; post-check failure -> next fallback or 500; never return invalid weights.
- TDD: write failing test first, run to verify expected failure, minimal code, run full suite, refactor, commit. Verification gates: `uv run ruff check .`, `uv run pyflakes app tests`, `uv run pytest` (clean output).
- Git: implement on a feature branch (not `master`); commits by "The Darkest Abed <thedarkestabed@gmail.com>"; `.env` gitignored, `.env.example` committed; `.dockerignore` must not exclude `.env`.

## Review Focus

- Admin overrides must not leak between requests: request-scoped `EffectiveSettings` only (test in Task 9).
- Invalid API key + override fields must resolve auth first and return 401, not 403 (test in Task 9).
- Boundary `max_weight = 1/N` floating-point edge (e.g., 1/12) must be feasible within tolerance (test in Task 6).
- Quoted ticker with comma/unicode must round-trip through CSV header and JSON response keys (tests in Tasks 2 and 8).
- `.csv` file with non-`text/csv` part content type must be accepted when content is valid; invalid UTF-8 with `.csv` extension must return safe 422 without raw bytes (tests in Task 8).

---

### Task 1: Project setup, error hierarchy, config dataclasses, valid Polars CSV parsing

**Files:**
- Modify: `pyproject.toml` (dependencies via uv, pytest `pythonpath`)
- Delete: `main.py`
- Create: `app/__init__.py`, `app/errors.py`, `app/config.py`, `app/domain/__init__.py`, `app/domain/csv_parser.py`
- Test: `tests/domain/test_csv_parser.py`, `tests/fixtures/returns.csv` (copy of `../returns.csv`)

**Interfaces:**
- Consumes: none.
- Produces: `EffectiveSettings` (exact fields/defaults below), `ReturnsData(tickers: list[str], returns: np.ndarray, dates: list[date])`, `parse_returns_csv(raw: bytes, settings: EffectiveSettings) -> ReturnsData`, error hierarchy from spec §5.3.

- [ ] **Step 1: Add dependencies, test config, fixture**

Run in `solution/`:

```bash
uv add python-multipart polars numpy scipy python-dotenv
uv remove --dev httpx
uv add --dev httpx2
mkdir -p tests/fixtures app/domain app/api
cp ../returns.csv tests/fixtures/returns.csv
git rm main.py
```

Add `pythonpath = ["."]` under `[tool.pytest.ini_options]` in `pyproject.toml` (keep `testpaths = ["tests"]`, `addopts = "-ra"`). Verify:

```bash
uv run python -c "import polars, numpy, scipy, dotenv, httpx2; print('ok')"
```
Expected: `ok`.

- [ ] **Step 2: Write failing parser tests**

`tests/domain/test_csv_parser.py`:

```python
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from app.config import EffectiveSettings
from app.domain.csv_parser import parse_returns_csv
from app.errors import BlankTickerError, EmptyFileError, InsufficientDataError


def test_sample_csv_parses_with_header_as_tickers():
    raw = (Path(__file__).parents[1] / "fixtures" / "returns.csv").read_bytes()
    data = parse_returns_csv(raw, EffectiveSettings())
    assert len(data.tickers) == 12
    assert data.tickers[0] == "SPY US Equity"
    assert data.tickers[-1] == "CEMB US Equity"
    assert data.returns.shape == (501, 12)
    assert data.returns.dtype == np.float64
    assert data.dates[0] == date(2023, 5, 16)
    assert data.dates[-1] == date(2025, 5, 14)


def test_blank_first_header_cell_is_date_column_not_ticker():
    raw = b",A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    data = parse_returns_csv(raw, EffectiveSettings())
    assert data.tickers == ["A", "B"]
    np.testing.assert_allclose(data.returns, [[0.1, 0.2], [0.3, 0.4]])


def test_whitespace_bom_crlf_blank_return_row_and_unsorted_dates_accepted():
    raw = "\ufeff Date , A , B \r\n,,\r\n 2024-01-02 , 0.3 , 0.4 \r\n 2024-01-01 , 0.1 , 0.2 \r\n".encode()
    data = parse_returns_csv(raw, EffectiveSettings())
    assert data.tickers == ["A", "B"]
    assert data.dates == [date(2024, 1, 1), date(2024, 1, 2)]
    np.testing.assert_allclose(data.returns, [[0.1, 0.2], [0.3, 0.4]])


def test_empty_file_raises_empty_file_error():
    with pytest.raises(EmptyFileError) as exc:
        parse_returns_csv(b"", EffectiveSettings())
    assert exc.value.status_code == 422


def test_header_only_raises_insufficient_data():
    with pytest.raises(InsufficientDataError) as exc:
        parse_returns_csv(b"date,A,B\n", EffectiveSettings())
    assert exc.value.status_code == 422


def test_garbage_raises_blank_ticker_error():
    with pytest.raises(BlankTickerError) as exc:
        parse_returns_csv(b"hello world", EffectiveSettings())
    assert exc.value.code == "blank_ticker"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/domain/test_csv_parser.py -v`
Expected: collection/import failure because `app.config` / `app.domain.csv_parser` do not exist.

- [ ] **Step 4: Implement `app/errors.py`, `app/config.py`, `app/domain/csv_parser.py`**

- `app/errors.py`: `class APIError(Exception)` with class attrs `status_code: int`, `code: str`, `message`, `context`; `__init__(self, message: str, *, context: dict[str, Any] | None = None)`. Define subclasses with exact status/code from spec §5.3 (all classes: `UnsupportedFileTypeError`, `UnauthorizedError`, `AdminKeyRequiredError`, `FileTooLargeError`, `ValidationAPIError`, `EmptyFileError`, `EncodingError`, `MalformedCSVError`, `BlankTickerError`, `DuplicateTickerError`, `IncompleteDataError`, `InvalidNumericError`, `NonFiniteValueError`, `InvalidDateError`, `InsufficientDataError`, `LimitExceededError`, `OverrideValidationError`, `OverrideLimitExceededError`, `InfeasibleMaxWeightError`, `InfeasibleRiskLevelError`, `DegenerateReturnsError`, `RequestTimeoutError`, `SolverFailureError`, `InternalError`). Error message/status/code table is normative in spec §5.3; context defaults to `{}`.
- `app/config.py`: frozen dataclass `EffectiveSettings` with defaults:
  `min_observations=60`, `max_assets=500`, `max_observations=10_000`, `max_cells=1_000_000`, `max_upload_bytes=10_485_760`, `request_timeout_s=45.0`, `solver_deadline_margin_s=1.0`, `cvar_alpha=0.05`, `zero_eps=1e-12`, `feasibility_tol=1e-6`, `dinkelbach_max_iter=20`, `dinkelbach_tol=1e-9`.
- `app/domain/csv_parser.py`: `@dataclass(frozen=True) class ReturnsData: tickers: list[str]; returns: np.ndarray; dates: list[date]`. Implement `parse_returns_csv(raw, settings)`:
  - `pl.read_csv(raw, has_header=True, infer_schema=False, truncate_ragged_lines=False, ignore_errors=False)`; map `NoDataError` -> `EmptyFileError("CSV file is empty")`.
  - If `df.width < 2`: `raise BlankTickerError("CSV must contain a date column and at least one ticker column")`.
  - `tickers = [c.strip() for c in df.columns[1:]]`; blank -> `BlankTickerError`; rename `df.columns = ["date"] + tickers`.
  - Strip all string cells; drop rows where all return cells are null/empty (`is_null | == ""`); if `df.height < settings.min_observations`: `raise InsufficientDataError(..., context={"rows": df.height, "required_min": settings.min_observations})`.
  - Parse dates strict ISO `%Y-%m-%d` (`pl.col("date").str.strptime(pl.Date, strict=True)`; null/invalid -> `InvalidDateError`), sort ascending; convert to `list[date]`.
  - Cast return columns to `pl.Float64`; convert to `np.ndarray` dtype `float64` via `df.select(tickers).to_numpy()`.
  - Do NOT yet implement duplicate-header suffix checks, completeness/null checks, non-finite checks, numeric-error checks, or extra limits; those arrive in Task 2 (keep tests red until then).

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/domain/test_csv_parser.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock app tests/domain/test_csv_parser.py tests/fixtures/returns.csv
git commit -m "Add strict Polars CSV reader foundation and error hierarchy"
```

---

### Task 2: Full CSV validation, custom NaN/Inf alerts, header duplicate policy, limits

**Files:**
- Modify: `app/domain/csv_parser.py`
- Test: `tests/domain/test_csv_parser.py` (extend)

**Interfaces:**
- Consumes: `parse_returns_csv`, `EffectiveSettings`, error classes.
- Produces: complete parser behavior from spec §5.2/§5.3; no signature changes.

- [ ] **Step 1: Write failing validation tests**

Append to `tests/domain/test_csv_parser.py`:

```python
from app.errors import (
    DuplicateTickerError, IncompleteDataError, InvalidDateError, InvalidNumericError,
    LimitExceededError, MalformedCSVError, NonFiniteValueError,
)


@pytest.mark.parametrize("raw", [
    b"date,A,A\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n",
    b"date,A,A,A\n2024-01-01,0.1,0.2,0.3\n2024-01-02,0.1,0.2,0.3\n",
    b"date, A ,A\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n",
    b"date,A_duplicated_0,A,A\n2024-01-01,0.1,0.2,0.3\n",
    b"date,A_duplicated_0,B\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n",
])
def test_duplicate_or_reserved_tickers_rejected(raw):
    with pytest.raises(DuplicateTickerError) as exc:
        parse_returns_csv(raw, EffectiveSettings())
    assert exc.value.code == "duplicate_ticker"


def test_blank_ticker_header_rejected():
    raw = b"date,,B\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n"
    with pytest.raises(BlankTickerError):
        parse_returns_csv(raw, EffectiveSettings())


def test_incomplete_cell_reports_columns():
    raw = b"date,A,B\n2024-01-01,0.1,\n2024-01-02,0.1,0.2\n"
    with pytest.raises(IncompleteDataError) as exc:
        parse_returns_csv(raw, EffectiveSettings())
    assert exc.value.code == "incomplete_data"
    assert exc.value.context == {"columns": {"B": 1}}


def test_empty_date_with_returns_is_incomplete():
    raw = b"date,A,B\n,0.1,0.2\n2024-01-02,0.1,0.2\n"
    with pytest.raises(IncompleteDataError):
        parse_returns_csv(raw, EffectiveSettings())


def test_invalid_numeric_reports_columns():
    raw = b"date,A,B\n2024-01-01,0.1,abc\n2024-01-02,0.1,0.2\n"
    with pytest.raises(InvalidNumericError) as exc:
        parse_returns_csv(raw, EffectiveSettings())
    assert exc.value.code == "invalid_numeric"
    assert exc.value.context == {"columns": {"B": 1}}


@pytest.mark.parametrize("literal,kind", [(b"NaN", "NaN"), (b"inf", "Infinity"), (b"-inf", "-Infinity")])
def test_non_finite_value_alerts_with_ticker_date_and_kind(literal, kind):
    raw = b"date,A,B\n2024-01-01,0.1," + literal + b"\n2024-01-02,0.1,0.2\n"
    with pytest.raises(NonFiniteValueError) as exc:
        parse_returns_csv(raw, EffectiveSettings())
    assert exc.value.code == "non_finite_value"
    assert kind in exc.value.message
    assert "ticker 'B'" in exc.value.message
    assert "date '2024-01-01'" in exc.value.message
    assert exc.value.context["violations"] == [
        {"ticker": "B", "date": "2024-01-01", "kind": kind}
    ]
    assert exc.value.context["total_violations"] == 1


def test_non_finite_violations_are_capped():
    rows = "".join(f"2024-01-{i:02d},NaN,NaN\n" for i in range(1, 13))
    raw = ("date,A,B\n" + rows + "2024-01-13,0.1,0.2\n2024-01-14,0.1,0.2\n").encode()
    with pytest.raises(NonFiniteValueError) as exc:
        parse_returns_csv(raw, EffectiveSettings(min_observations=2))
    assert len(exc.value.context["violations"]) == 10
    assert exc.value.context["total_violations"] == 24


@pytest.mark.parametrize("raw", [
    b"date,A,B\nnot-a-date,0.1,0.2\n2024-01-02,0.1,0.2\n",
    b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-01,0.1,0.2\n",
])
def test_invalid_or_duplicate_dates_rejected(raw):
    with pytest.raises(InvalidDateError) as exc:
        parse_returns_csv(raw, EffectiveSettings())
    assert exc.value.code == "invalid_date"


def test_malformed_extra_cell_and_invalid_utf8_rejected():
    with pytest.raises(MalformedCSVError):
        parse_returns_csv(b"date,A,B\n2024-01-01,0.1,0.2,0.3\n2024-01-02,0.1,0.2\n", EffectiveSettings())
    with pytest.raises(MalformedCSVError):
        parse_returns_csv(b"date,A,B\n2024-01-01,\xff,0.2\n2024-01-02,0.1,0.2\n", EffectiveSettings())


def test_limits_honored_from_effective_settings():
    raw = b"date,A,B,C\n2024-01-01,0.1,0.2,0.3\n2024-01-02,0.1,0.2,0.3\n2024-01-03,0.1,0.2,0.3\n"
    with pytest.raises(LimitExceededError) as exc:
        parse_returns_csv(raw, EffectiveSettings(max_assets=2))
    assert exc.value.context["limit_name"] == "max_assets"
    with pytest.raises(LimitExceededError):
        parse_returns_csv(raw, EffectiveSettings(min_observations=2, max_observations=2))
    with pytest.raises(LimitExceededError):
        parse_returns_csv(raw, EffectiveSettings(min_observations=2, max_cells=6))
    with pytest.raises(InsufficientDataError):
        parse_returns_csv(raw, EffectiveSettings(min_observations=4))


def test_quoted_ticker_with_comma_and_unicode_round_trips():
    raw = 'date,"A, Inc","Café"\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n'.encode()
    data = parse_returns_csv(raw, EffectiveSettings(min_observations=2))
    assert data.tickers == ["A, Inc", "Café"]
    np.testing.assert_allclose(data.returns, [[0.1, 0.2], [0.3, 0.4]])
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/domain/test_csv_parser.py -v`
Expected: new tests fail (`DuplicateTickerError` not raised, non-finite accepted, missing context, etc.).

- [ ] **Step 3: Complete `parse_returns_csv`**

Implement spec §5.2 exactly:

- Catch `NoDataError` -> `EmptyFileError`; `DuplicateError` -> `DuplicateTickerError`; `ComputeError` -> `MalformedCSVError("Malformed CSV row or encoding")`.
- Width check, suffix regex `re.compile(r"_duplicated_\d+$")` on `df.columns[1:]` -> `DuplicateTickerError`, strip/blank/duplicate checks, max_assets check (`LimitExceededError` with `{"limit_name":"max_assets","observed":len(tickers),"allowed":settings.max_assets}`).
- Blank-return-row drop; min_observations check; max_observations and max_cells checks with exact `limit_name` values (`max_observations`, `max_cells`).
- Null/empty completeness check: any null -> `IncompleteDataError(context={"columns": {col:count}})`; empty string after strip -> `IncompleteDataError(context={"column": col})`.
- Date strict parse/null/unique checks -> `InvalidDateError`; sort ascending; convert `df["date"].to_list()` to `list[date]`.
- Per ticker: `cast(pl.Float64, strict=False)` null check -> `InvalidNumericError(context={"columns": {ticker: count}})`; non-finite detection with `is_nan`/`is_infinite` and sign for `kind`; collect up to 10 violations for context + `total_violations`; message: `"NaN/Infinity values are not allowed in returns: " + "; ".join(f"{kind} at ticker '{ticker}', date '{date}'" for first 5)` -> `NonFiniteValueError`.
- Final cast Float64; `df.select(tickers).to_numpy()` float64; dates list.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/domain/test_csv_parser.py -v`
Expected: all parser tests pass.

- [ ] **Step 5: Commit**

```bash
git add app/domain/csv_parser.py tests/domain/test_csv_parser.py
git commit -m "Add complete CSV validation, custom NaN/Inf errors, and limits"
```

---

### Task 3: Configuration from env/.env, API key parsing/resolution, effective overrides

**Files:**
- Create: `app/auth.py`
- Modify: `app/config.py`
- Test: `tests/api/test_auth_overrides.py` (unit/config tests; API integration added in Task 9)

**Interfaces:**
- Consumes: `APIError` subclasses, `EffectiveSettings`.
- Produces:
  - `app/auth.py`: `APIKeyEntry(id: str, role: str, features: frozenset[str])`, `Principal(role: str, features: frozenset[str], key_id: str | None)`, `ANONYMOUS`, `SUPPORTED_FEATURES = frozenset({"admin_overrides"})`, `parse_api_keys(raw: str | None) -> dict[str, APIKeyEntry]`, `resolve_principal(api_key: str | None, api_keys: Mapping[str, APIKeyEntry]) -> Principal`.
  - `app/config.py`: `Settings` frozen dataclass (fields/defaults below), `OverrideFields` frozen dataclass (`min_observations`, `max_assets`, `max_observations`, `max_cells` all `int | None = None`; property `is_empty: bool`), `Settings.from_env(env_file: str | None = None) -> Settings`, `resolve_effective_settings(base: Settings, principal: Principal, overrides: OverrideFields | None) -> EffectiveSettings`.

- [ ] **Step 1: Write failing config/auth tests**

`tests/api/test_auth_overrides.py`:

```python
import json

import pytest

from app.auth import APIKeyEntry, Principal, parse_api_keys, resolve_principal
from app.config import OverrideFields, Settings, resolve_effective_settings
from app.errors import AdminKeyRequiredError, OverrideLimitExceededError, OverrideValidationError, UnauthorizedError


def test_parse_api_keys_empty_and_valid():
    assert parse_api_keys(None) == {}
    assert parse_api_keys("") == {}
    raw = json.dumps({
        "user-secret": {"id": "u1", "role": "user", "features": []},
        "admin-secret": {"id": "a1", "role": "admin", "features": ["admin_overrides"]},
    })
    keys = parse_api_keys(raw)
    assert keys["admin-secret"] == APIKeyEntry("a1", "admin", frozenset({"admin_overrides"}))
    assert keys["user-secret"].features == frozenset()


@pytest.mark.parametrize("raw", [
    "not-json",
    json.dumps({"k": {"id": "u1", "role": "root", "features": []}}),
    json.dumps({"k": {"id": "u1", "role": "user", "features": ["unknown"]}}),
    json.dumps({"k": {"id": "a1", "role": "admin", "features": []}}),
    json.dumps({"k": {"id": "u1", "role": "user", "features": ["admin_overrides"]}}),
    json.dumps({"k1": {"id": "dup", "role": "user", "features": []}, "k2": {"id": "dup", "role": "user", "features": []}}),
])
def test_parse_api_keys_rejects_invalid_config(raw):
    with pytest.raises(ValueError):
        parse_api_keys(raw)


def test_resolve_principal_policies():
    keys = {
        "user-secret": APIKeyEntry("u1", "user", frozenset()),
        "admin-secret": APIKeyEntry("a1", "admin", frozenset({"admin_overrides"})),
    }
    assert resolve_principal(None, keys).role == "anonymous"
    assert resolve_principal("user-secret", keys).key_id == "u1"
    assert resolve_principal("admin-secret", keys).features == frozenset({"admin_overrides"})
    with pytest.raises(UnauthorizedError) as exc:
        resolve_principal("wrong", keys)
    assert exc.value.status_code == 401 and exc.value.code == "invalid_api_key"
    assert resolve_principal("anything", {}).role == "anonymous"  # open POC mode


def test_settings_from_env_reads_dotenv_and_env_precedence(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text('DEFAULT_MIN_OBSERVATIONS=5\nREQUEST_TIMEOUT_S=10\nAPI_KEYS_JSON={"k":{"id":"u1","role":"user","features":[]}}\n')
    monkeypatch.setenv("ENV_FILE", str(dotenv))
    monkeypatch.delenv("DEFAULT_MIN_OBSERVATIONS", raising=False)
    monkeypatch.delenv("REQUEST_TIMEOUT_S", raising=False)
    monkeypatch.delenv("API_KEYS_JSON", raising=False)
    s = Settings.from_env()
    assert s.default_min_observations == 5
    assert s.request_timeout_s == 10.0
    assert "k" in s.api_keys
    monkeypatch.setenv("DEFAULT_MIN_OBSERVATIONS", "7")
    assert Settings.from_env().default_min_observations == 7  # env wins over .env


def test_resolve_effective_settings_overrides_and_bounds():
    base = Settings()
    admin = Principal("admin", frozenset({"admin_overrides"}), "a1")
    user = Principal("user", frozenset(), "u1")
    default = resolve_effective_settings(base, user, None)
    assert default.min_observations == 60 and default.max_assets == 500
    eff = resolve_effective_settings(base, admin, OverrideFields(min_observations=10, max_assets=100))
    assert eff.min_observations == 10 and eff.max_assets == 100
    with pytest.raises(AdminKeyRequiredError):
        resolve_effective_settings(base, user, OverrideFields(min_observations=10))
    with pytest.raises(OverrideLimitExceededError):
        resolve_effective_settings(base, admin, OverrideFields(min_observations=1))
    with pytest.raises(OverrideLimitExceededError):
        resolve_effective_settings(base, admin, OverrideFields(max_assets=9999))
    with pytest.raises(OverrideValidationError):
        resolve_effective_settings(base, admin, OverrideFields(min_observations=100, max_observations=50))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/api/test_auth_overrides.py -v`
Expected: failure because `app.auth`, `Settings`, `OverrideFields`, `resolve_effective_settings` do not exist.

- [ ] **Step 3: Implement `app/auth.py` and extend `app/config.py`**

- `parse_api_keys`: `None`/empty -> `{}`; `json.loads`; must be object; each secret non-empty; entry must have exact keys `id`, `role`, `features`; id non-empty str unique; role in `{"user","admin"}`; features list[str]; unknown feature or wrong role -> `ValueError`; admin requires `admin_overrides`; user forbids it. Do not log secret values in errors.
- `resolve_principal`: `api_key is None` or `not api_keys` -> `ANONYMOUS`; else iterate all entries with `secrets.compare_digest(api_key, secret)` (no early exit required); match -> `Principal(entry.role, entry.features, entry.id)`; no match -> `UnauthorizedError("Invalid API key")`.
- `Settings`: frozen dataclass with exact env-backed fields and defaults (Global Constraints): `env_file`, `default_min_observations`, `default_max_assets`, `default_max_observations`, `default_max_cells`, `hard_min_observations_floor`, `hard_max_assets`, `hard_max_observations`, `hard_max_cells`, `max_upload_bytes`, `request_timeout_s`, `solver_deadline_margin_s`, `api_keys: Mapping[str, APIKeyEntry] = field(default_factory=dict)`.
- `Settings.from_env(env_file=None)`: determine path from arg or `os.environ.get("ENV_FILE", ".env")`; call `load_dotenv(dotenv_path=path, override=False)` (if file exists); read env names, parse ints/floats with clear `ValueError` on bad values; positive checks; `parse_api_keys(os.environ.get("API_KEYS_JSON"))`; return `Settings`.
- `resolve_effective_settings`: if `overrides` non-empty and `"admin_overrides" not in principal.features` -> `AdminKeyRequiredError`; values start from base defaults; apply non-None overrides; validate bounds: `min_observations` in `[hard_min_observations_floor, hard_max_observations]`, `max_assets` in `[1, hard_max_assets]`, `max_observations` in `[2, hard_max_observations]`, `max_cells` in `[1, hard_max_cells]`; failures -> `OverrideLimitExceededError` with context `{"field","value","min"/"max"}`; `min_observations > max_observations` -> `OverrideValidationError` context `{"field":"min_observations","message":...}`; return `EffectiveSettings(...)` including base upload/timeout/margin/constants.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/api/test_auth_overrides.py tests/domain/test_csv_parser.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/auth.py app/config.py tests/api/test_auth_overrides.py
git commit -m "Add env/.env settings, API key resolution, and admin overrides"
```

---

### Task 4: Reference CVaR95 math and weight post-checks

**Files:**
- Create: `app/domain/cvar.py`
- Test: `tests/domain/test_cvar.py`

**Interfaces:**
- Consumes: `EffectiveSettings` constants, `SolverFailureError`.
- Produces:
  - `empirical_cvar(returns: np.ndarray, weights: np.ndarray, alpha: float = 0.05) -> float`
  - `post_check_weights(returns: np.ndarray, weights: np.ndarray, risk_level: float, max_weight: float, *, alpha: float = 0.05, tol: float = 1e-6) -> tuple[np.ndarray, float]`

- [ ] **Step 1: Write failing CVaR/post-check tests**

`tests/domain/test_cvar.py`:

```python
import numpy as np
import pytest

from app.domain.cvar import empirical_cvar, post_check_weights
from app.errors import SolverFailureError


def test_empirical_cvar_fractional_and_integer_tail_hand_computed():
    returns = np.array([[0.01], [0.02], [-0.01], [-0.03], [-0.02]])
    weights = np.array([1.0])
    # losses sorted desc: 0.03, 0.02, 0.01, -0.01, -0.02
    assert empirical_cvar(returns, weights, alpha=0.4) == pytest.approx(0.025)  # top 2 mean
    assert empirical_cvar(returns, weights, alpha=0.3) == pytest.approx((0.03 + 0.5 * 0.02) / 1.5)
    assert empirical_cvar(returns, weights, alpha=0.05) == pytest.approx(0.03)  # alpha*T < 1 -> max loss


def test_empirical_cvar_uses_portfolio_weights():
    returns = np.array([[-0.02, 0.0], [-0.01, 0.0], [0.01, 0.0], [0.02, 0.0], [0.0, 0.0]])
    weights = np.array([0.5, 0.5])
    # portfolio: -0.01,-0.005,0.005,0.01,0; losses desc: .01,.005,0,-.005,-.01
    assert empirical_cvar(returns, weights, alpha=0.4) == pytest.approx(0.0075)


def test_post_check_passes_valid_weights_and_reports_cvar():
    returns = np.array([[-0.02, 0.0], [-0.01, 0.0], [0.01, 0.0], [0.02, 0.0]])
    w, cvar = post_check_weights(returns, np.array([0.5, 0.5]), risk_level=0.02, max_weight=0.6, alpha=0.4)
    np.testing.assert_allclose(w, [0.5, 0.5])
    assert cvar == pytest.approx(0.0075)


def test_post_check_clamps_tiny_negative_and_renormalizes():
    returns = np.array([[-0.02, 0.0], [0.01, 0.0], [0.02, 0.0]])
    w, _ = post_check_weights(returns, np.array([-5e-10, 1.0 + 5e-10]), risk_level=1.0, max_weight=1.0)
    assert w[0] == 0.0
    assert w.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("bad_w", [
    [0.5, 0.6],
    [0.5, 0.5 + 2e-5],
    [-1e-4, 1.0 + 1e-4],
    [np.nan, 1.0],
])
def test_post_check_rejects_invalid_weights(bad_w):
    returns = np.array([[-0.02, 0.0], [0.01, 0.0]])
    with pytest.raises(SolverFailureError):
        post_check_weights(returns, np.array(bad_w), risk_level=1.0, max_weight=0.6)


def test_post_check_rejects_cvar_violation():
    returns = np.array([[-0.05, 0.0], [-0.04, 0.0], [0.01, 0.0], [0.02, 0.0]])
    with pytest.raises(SolverFailureError):
        post_check_weights(returns, np.array([1.0, 0.0]), risk_level=0.03, max_weight=1.0)
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/domain/test_cvar.py -v`
Expected: import failure because `app.domain.cvar` does not exist.

- [ ] **Step 3: Implement `app/domain/cvar.py`**

- `empirical_cvar`: `losses = -(np.asarray(returns) @ np.asarray(weights))`; sort descending; `aT = alpha * T`; `k = floor(aT)`; `frac = aT - k`; if `k >= T`: mean all; if `frac <= 1e-12`: mean top k; else `(losses[:k].sum() + frac * losses[k]) / aT`; for `k == 0` this returns `losses[0]` (max loss). Return `float`.
- `post_check_weights`: exact algorithm from spec §5.5 step 8: finite/shape check, clamp `abs(w) < 1e-9` to 0, reject `w < -tol` or `w > max_weight + tol`, clip to `[0,max_weight]`, require `abs(sum-1) <= tol`, renormalize, recheck max bound + tol, compute `empirical_cvar`, reject `> risk_level + tol` or non-finite; raise `SolverFailureError("Portfolio post-check failed: ...")`; return `(w, cvar)`. Use constants `WEIGHT_CLAMP_EPS=1e-9`, `FEASIBILITY_TOL=1e-6`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/domain/test_cvar.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/domain/cvar.py tests/domain/test_cvar.py
git commit -m "Add empirical CVaR95 reference math and portfolio post-checks"
```

---

### Task 5: Sparse CVaR LP builder, SciPy HiGHS solver wrapper, min-CVaR/max-return helpers

**Files:**
- Create: `app/domain/optimizer.py` (LP mechanics + helpers; full `optimize_portfolio` starts in Task 6)
- Test: `tests/domain/test_optimizer.py`

**Interfaces:**
- Consumes: `EffectiveSettings`, `empirical_cvar`, `InfeasibleMaxWeightError`, `InfeasibleRiskLevelError`, `RequestTimeoutError`, `SolverFailureError`.
- Produces:
  - `LPResult(status: int, x: np.ndarray | None, message: str)`
  - `LPsolver` callable type: `(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s) -> LPResult`
  - `build_cvar_lp(returns: np.ndarray, alpha: float) -> tuple[sparse.csc_matrix, sparse.csc_matrix]`
  - `add_risk_constraint(A_ub: sparse.csc_matrix, alpha: float, n_obs: int) -> sparse.csc_matrix`
  - `solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s: float) -> LPResult`
  - `solve_min_cvar(returns, max_weight, settings, deadline, *, solver=solve_lp) -> tuple[np.ndarray, float]`
  - `solve_max_return(returns, risk_level, max_weight, settings, deadline, *, solver=solve_lp) -> tuple[np.ndarray, float]`

- [ ] **Step 1: Write failing LP/helper tests**

`tests/domain/test_optimizer.py`:

```python
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from app.config import EffectiveSettings
from app.domain.csv_parser import parse_returns_csv
from app.domain.optimizer import (
    LPResult, add_risk_constraint, build_cvar_lp, solve_max_return, solve_min_cvar,
)
from app.errors import InfeasibleMaxWeightError, InfeasibleRiskLevelError, RequestTimeoutError


def sample_returns():
    raw = (Path(__file__).parents[1] / "fixtures" / "returns.csv").read_bytes()
    return parse_returns_csv(raw, EffectiveSettings()).returns


def test_build_cvar_lp_shapes_and_risk_row():
    returns = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    A_ub, A_eq = build_cvar_lp(returns, alpha=0.05)
    assert A_ub.shape == (3, 6) and A_eq.shape == (1, 6)
    assert A_ub.nnz == 3 * (2 + 2)  # -R, -t, -u per row
    assert A_eq.nnz == 2
    A_risk = add_risk_constraint(A_ub, alpha=0.05, n_obs=3)
    assert A_risk.shape == (4, 6)
    assert A_risk.nnz == A_ub.nnz + 4  # t + three u entries in risk row
    last = A_risk.getrow(3).toarray().ravel()
    np.testing.assert_allclose(last[2], 1.0)          # t coefficient
    np.testing.assert_allclose(last[3:], 1 / (0.05 * 3))  # u coefficients


def test_solve_min_cvar_sample():
    returns = sample_returns()
    settings = EffectiveSettings()
    w, cvar = solve_min_cvar(returns, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10)
    assert w.shape == (12,)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= -1e-6) and np.all(w <= 0.15 + 1e-6)
    assert cvar == pytest.approx(0.0125567, abs=2e-5)


def test_solve_max_return_sample_binding_caps():
    returns = sample_returns()
    settings = EffectiveSettings()
    w15, c15 = solve_max_return(
        returns, risk_level=0.015, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    assert w15.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w15 >= -1e-6) and np.all(w15 <= 0.15 + 1e-6)
    assert c15 == pytest.approx(0.015, abs=5e-6)
    assert (returns @ w15).mean() * 252 == pytest.approx(0.1672, abs=2e-3)
    _, c20 = solve_max_return(
        returns, risk_level=0.02, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    assert c20 == pytest.approx(0.02, abs=5e-6)


def test_helpers_map_infeasible_and_timeout_statuses():
    returns = sample_returns()
    settings = EffectiveSettings()
    with pytest.raises(InfeasibleMaxWeightError):
        solve_min_cvar(returns, max_weight=0.05, settings=settings, deadline=time.monotonic() + 10)
    with pytest.raises(InfeasibleRiskLevelError) as exc:
        solve_max_return(returns, risk_level=0.0125, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10)
    assert exc.value.code == "infeasible_risk_level"
    with pytest.raises(RequestTimeoutError):
        solve_min_cvar(returns, max_weight=0.15, settings=settings, deadline=time.monotonic() - 1)

    def timeout_solver(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        return LPResult(status=1, x=None, message="Time limit reached")

    with pytest.raises(RequestTimeoutError):
        solve_max_return(
            returns, risk_level=0.015, max_weight=0.15, settings=settings,
            deadline=time.monotonic() + 10, solver=timeout_solver,
        )
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/domain/test_optimizer.py -v`
Expected: import failure because `app.domain.optimizer` does not exist.

- [ ] **Step 3: Implement LP mechanics and helpers**

- `build_cvar_lp`: variables `[w (N), t (1), u (T)]`, `nvar=N+T+1`; base `A_ub` `(T, nvar)` with per-row `[-R[i,:], -1, -e_i]`; `A_eq = [1...1, 0...0]` shape `(1, nvar)`; build with NumPy arrays + `scipy.sparse.coo_matrix(...).tocsc()`.
- `add_risk_constraint`: `sparse.vstack([A_ub, row])` where row `[0_N, 1, 1/(alpha*T)*ones_T]`; return csc.
- `solve_lp`: call `scipy.optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options={"presolve": True, "time_limit": float(time_limit_s)})`; return `LPResult(int(res.status), np.asarray(res.x, dtype=float) if res.x is not None else None, str(res.message))`; no unknown options.
- Internal `_remaining_time(deadline, settings)`: `remaining = deadline - time.monotonic() - settings.solver_deadline_margin_s`; if `remaining <= 0`: `raise RequestTimeoutError("Request exceeded the 45-second processing limit")`.
- `solve_min_cvar`: bounds `[(0,max_weight)]*N + [(None,None)] + [(0,None)]*T`; `c=[0_N, 1, 1/(alpha*T)*ones_T]`; base `A_ub` (no risk row); `b_ub=zeros(T)`; `b_eq=[1.0]`; call solver with `_remaining_time`; map status: 0 -> `x[:N]`, `cvar=empirical_cvar(returns, w, alpha)`; 1 -> `RequestTimeoutError`; 2 -> `InfeasibleMaxWeightError("max_weight must be at least 1/N = ...")`; other -> `SolverFailureError("Minimum-CVaR LP failed: {message}")`. If result finite check? Return.
- `solve_max_return`: same bounds; risk row via `add_risk_constraint`; `b_ub=zeros(T+1)` with `b_ub[T]=risk_level`; `c=[-mu, 0, 0]` with `mu=returns.mean(axis=0)`; call solver; map 0 -> weights + empirical cvar; 1 -> `RequestTimeoutError`; 2 -> `InfeasibleRiskLevelError("risk_level ... is infeasible for the weight constraints", context={"risk_level": risk_level})`; other -> `SolverFailureError`.
- Note: tests only require helper behavior; do not implement `optimize_portfolio` yet.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/domain/test_optimizer.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add app/domain/optimizer.py tests/domain/test_optimizer.py
git commit -m "Add sparse CVaR LP builder, HiGHS wrapper, and min/max helpers"
```

---

### Task 6: Primary CVaR-ratio optimizer, feasibility, N=1, exact cap boundary, determinism

**Files:**
- Modify: `app/domain/optimizer.py` (add fallback/outcome dataclasses + `optimize_portfolio` primary path)
- Test: `tests/domain/test_optimizer.py` (extend)

**Interfaces:**
- Consumes: `solve_min_cvar`, `solve_max_return`, `post_check_weights`, `empirical_cvar`.
- Produces:
  - `FallbackInfo(reason: str, objective: str, message: str)` frozen dataclass
  - `OptimizationOutcome(weights: list[float], objective: str, achieved_cvar: float, min_cvar: float, iterations: int, solver_status: int, fallback: FallbackInfo | None)` frozen dataclass
  - `optimize_portfolio(returns: np.ndarray, risk_level: float, max_weight: float, settings: EffectiveSettings, deadline: float, *, solver: LPsolver = solve_lp) -> OptimizationOutcome` (primary path; fallback branches added in Task 7)

- [ ] **Step 1: Write failing primary optimizer tests**

Append to `tests/domain/test_optimizer.py`:

```python
from app.domain.cvar import empirical_cvar
from app.domain.optimizer import OptimizationOutcome, optimize_portfolio


def test_sample_ratio_primary_outcome():
    returns = sample_returns()
    out = optimize_portfolio(
        returns, risk_level=1.0, max_weight=0.15,
        settings=EffectiveSettings(), deadline=time.monotonic() + 10,
    )
    assert isinstance(out, OptimizationOutcome)
    assert out.objective == "cvar_ratio"
    assert out.fallback is None
    assert len(out.weights) == 12
    w = np.asarray(out.weights)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= 0) and np.all(w <= 0.15 + 1e-6)
    assert out.min_cvar == pytest.approx(0.0125567, abs=2e-5)
    assert out.achieved_cvar == pytest.approx(0.01314, abs=2e-4)
    assert out.achieved_cvar == pytest.approx(empirical_cvar(returns, w), abs=1e-9)
    assert out.iterations >= 1 and out.iterations <= 20


def test_cap_binding_ratio_matches_max_return_boundary():
    returns = sample_returns()
    settings = EffectiveSettings()
    deadline = time.monotonic() + 10
    out = optimize_portfolio(returns, risk_level=0.013, max_weight=0.15, settings=settings, deadline=deadline)
    w_max, cvar_max = solve_max_return(
        returns, risk_level=0.013, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    assert out.objective == "cvar_ratio" and out.fallback is None
    assert out.achieved_cvar == pytest.approx(0.013, abs=5e-6)
    np.testing.assert_allclose(out.weights, w_max, atol=1e-4)
    assert out.achieved_cvar == pytest.approx(cvar_max, abs=5e-6)


def test_infeasible_constraints_raise_domain_errors():
    returns = sample_returns()
    settings = EffectiveSettings()
    with pytest.raises(InfeasibleMaxWeightError) as exc:
        optimize_portfolio(returns, 1.0, 0.05, settings, time.monotonic() + 10)
    assert exc.value.code == "infeasible_max_weight"
    with pytest.raises(InfeasibleRiskLevelError) as exc:
        optimize_portfolio(returns, 0.0125, 0.15, settings, time.monotonic() + 10)
    assert exc.value.code == "infeasible_risk_level"
    assert exc.value.context["min_cvar"] == pytest.approx(0.0125567, abs=2e-5)
    assert "0.0125" in exc.value.message


def test_single_asset_feasible_and_infeasible():
    returns = np.array([[0.01], [0.02], [-0.01], [0.03], [-0.02]])
    settings = EffectiveSettings(min_observations=2)
    out = optimize_portfolio(returns, 1.0, 1.0, settings, time.monotonic() + 10)
    assert out.weights == pytest.approx([1.0])
    assert out.objective in {"cvar_ratio", "max_return_cvar_cap", "min_cvar"}
    with pytest.raises(InfeasibleMaxWeightError):
        optimize_portfolio(returns, 1.0, 0.5, settings, time.monotonic() + 10)
    with pytest.raises(InfeasibleRiskLevelError):
        optimize_portfolio(returns, 0.001, 1.0, settings, time.monotonic() + 10)


def test_exact_min_cap_boundary_one_over_n_feasible():
    returns = sample_returns()
    out = optimize_portfolio(
        returns, risk_level=1.0, max_weight=1 / 12,
        settings=EffectiveSettings(), deadline=time.monotonic() + 10,
    )
    np.testing.assert_allclose(out.weights, np.full(12, 1 / 12), atol=1e-6)
    assert out.achieved_cvar <= 1.0 + 1e-6


def test_optimizer_is_deterministic():
    returns = sample_returns()
    settings = EffectiveSettings()
    out1 = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10)
    out2 = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10)
    assert out1.weights == out2.weights
    assert out1.achieved_cvar == out2.achieved_cvar
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/domain/test_optimizer.py -v`
Expected: failures because `optimize_portfolio`/`OptimizationOutcome` do not exist.

- [ ] **Step 3: Implement primary `optimize_portfolio` (no fallbacks yet)**

- Add `FallbackInfo`/`OptimizationOutcome` dataclasses and `optimize_portfolio`:
  - `N, T = returns.shape`; validate `risk_level`/`max_weight` shapes? trust API; if `N * max_weight < 1 - FEASIBILITY_TOL`: `raise InfeasibleMaxWeightError("max_weight must be at least 1/N = ...")`.
  - `w_min, min_cvar = solve_min_cvar(returns, max_weight, settings, deadline, solver=solver)`.
  - If `min_cvar > risk_level + settings.feasibility_tol`: `raise InfeasibleRiskLevelError(f"risk_level {risk_level} is below the minimum achievable CVaR95 {min_cvar} for max_weight={max_weight}", context={"min_cvar": min_cvar, "risk_level": risk_level})`.
  - For Task 6 only: if `min_cvar <= settings.zero_eps`: `raise DegenerateReturnsError("minimum achievable CVaR95 is zero or negative")` (Task 7 replaces with fallback).
  - `w_max, cvar_max = solve_max_return(returns, risk_level, max_weight, settings, deadline, solver=solver)`; in Task 6 let errors propagate (Task 7 adds fallback); initial `mu=returns.mean(axis=0)`; `k = float(mu @ w_max / cvar_max)` if `cvar_max > zero_eps` else `float(mu @ w_min / min_cvar)`.
  - Dinkelbach loop `for iteration in range(1, settings.dinkelbach_max_iter + 1)`: build risk LP `A_ub=add_risk_constraint(base, alpha, T)`; `b_ub=zeros(T+1); b_ub[T]=risk_level`; objective `c=[-mu, k, k/(alpha*T)*ones_T]`; solve with remaining time (helper `_solve_lp_with_deadline` mapping statuses: 1 -> timeout, 2/3/4 -> SolverFailureError in Task 6; Task 7 adds fallback); compute `candidate=np.clip(x[:N],0,None)`; `cvar_candidate=empirical_cvar`; if `cvar_candidate <= zero_eps`: raise SolverFailureError (Task7 fallback); `k_new=mu@candidate/cvar_candidate`; if `abs(k_new-k)<=tol`: post-check `w, cvar=post_check_weights(returns,candidate,risk_level,max_weight,alpha=settings.cvar_alpha,tol=settings.feasibility_tol)`; return `OptimizationOutcome(weights=[float(v) for v in w], objective="cvar_ratio", achieved_cvar=cvar, min_cvar=min_cvar, iterations=iteration, solver_status=0, fallback=None)`; else `k=k_new`.
  - If loop ends: raise `SolverFailureError("Dinkelbach iteration limit reached")` in Task 6 (Task 7 replaces with fallback).
  - Also ensure `w_min`/`w_max` aren't returned as un-post-checked in Task 6; only final candidate.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/domain/test_optimizer.py -v`
Expected: all pass (Task 5 + Task 6 tests).

- [ ] **Step 5: Commit**

```bash
git add app/domain/optimizer.py tests/domain/test_optimizer.py
git commit -m "Add primary CVaR-ratio optimizer with feasibility and post-checks"
```

---

### Task 7: Deterministic fallback chain and timeout handling in optimizer

**Files:**
- Modify: `app/domain/optimizer.py`
- Test: `tests/domain/test_optimizer.py` (extend)

**Interfaces:**
- Consumes: Task 6 optimizer helpers; `solver` injection.
- Produces: full `optimize_portfolio` fallback semantics from spec §5.5 (exact reason/objective rules).

- [ ] **Step 1: Write failing fallback tests**

Append to `tests/domain/test_optimizer.py`:

```python
from app.domain.optimizer import LPResult, solve_lp


def test_degenerate_non_negative_returns_fall_back_to_max_return():
    returns = np.tile([0.01, 0.02, 0.005], (60, 1))
    settings = EffectiveSettings()
    out = optimize_portfolio(
        returns, risk_level=0.02, max_weight=0.4,
        settings=settings, deadline=time.monotonic() + 10,
    )
    assert out.fallback is not None
    assert out.fallback.reason == "degenerate_cvar_ratio"
    assert out.fallback.objective == "max_return_cvar_cap"
    assert out.objective == "max_return_cvar_cap"
    assert out.min_cvar <= settings.zero_eps
    w = np.asarray(out.weights)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w <= 0.4 + 1e-6)
    np.testing.assert_allclose(w, [0.4, 0.4, 0.2], atol=1e-6)


def test_max_iterations_falls_back_to_max_return():
    returns = sample_returns()
    settings = replace(EffectiveSettings(), dinkelbach_max_iter=1)
    out = optimize_portfolio(returns, 1.0, 0.15, settings, time.monotonic() + 10)
    assert out.fallback is not None
    assert out.fallback.reason == "max_iterations"
    assert out.fallback.objective == "max_return_cvar_cap"
    assert out.objective == "max_return_cvar_cap"
    assert out.iterations == 1
    w_max, cvar_max = solve_max_return(
        returns, risk_level=1.0, max_weight=0.15,
        settings=EffectiveSettings(), deadline=time.monotonic() + 10,
    )
    np.testing.assert_allclose(out.weights, w_max, atol=1e-5)
    assert out.achieved_cvar == pytest.approx(cvar_max, abs=1e-6)


def test_dinkelbach_solver_error_falls_back_to_max_return():
    returns = sample_returns()
    settings = EffectiveSettings()
    calls = {"n": 0}

    def fail_third(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        calls["n"] += 1
        if calls["n"] == 3:
            return LPResult(status=4, x=None, message="injected solver error")
        return solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s)

    out = optimize_portfolio(
        returns, 1.0, 0.15, settings, time.monotonic() + 10, solver=fail_third
    )
    assert out.fallback is not None
    assert out.fallback.reason == "solver_error"
    assert out.fallback.objective == "max_return_cvar_cap"
    assert out.objective == "max_return_cvar_cap"
    w_max, cvar_max = solve_max_return(
        returns, risk_level=1.0, max_weight=0.15,
        settings=settings, deadline=time.monotonic() + 10,
    )
    np.testing.assert_allclose(out.weights, w_max, atol=1e-5)
    assert out.achieved_cvar == pytest.approx(cvar_max, abs=1e-6)


def test_max_return_failure_falls_back_to_min_cvar_seed():
    returns = sample_returns()
    settings = EffectiveSettings()
    calls = {"n": 0}

    def fail_after_min(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s):
        calls["n"] += 1
        if calls["n"] == 1:
            return solve_lp(c, A_ub, b_ub, A_eq, b_eq, bounds, time_limit_s)
        return LPResult(status=4, x=None, message="injected solver error")

    out = optimize_portfolio(
        returns, 1.0, 0.15, settings, time.monotonic() + 10, solver=fail_after_min
    )
    assert out.fallback is not None
    assert out.fallback.reason == "min_cvar_seed"
    assert out.fallback.objective == "min_cvar"
    assert out.objective == "min_cvar"
    w_min, min_cvar = solve_min_cvar(
        returns, max_weight=0.15, settings=settings, deadline=time.monotonic() + 10
    )
    np.testing.assert_allclose(out.weights, w_min, atol=1e-6)
    assert out.achieved_cvar == pytest.approx(min_cvar, abs=1e-6)

```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/domain/test_optimizer.py -v`
Expected: new fallback tests fail (degenerate raises `DegenerateReturnsError`, max-iter raises `SolverFailureError`, injected errors raise, etc.).

- [ ] **Step 3: Implement fallback chain**

Modify `optimize_portfolio` per spec §5.5 steps 4-9:

- Compute `w_min, min_cvar` (status mapping unchanged).
- Compute `w_max, cvar_max`:
  - if solver returns status 2/3/4 after feasibility precheck -> set `w_max=None, cvar_max=None, maxret_failed=True` (do not raise); status 1 -> `RequestTimeoutError`.
  - `solve_max_return` currently raises `InfeasibleRiskLevelError` on status 2; catch that (and `SolverFailureError`) when called from optimize and set fallback A unavailable; `RequestTimeoutError` propagates.
- If `min_cvar <= settings.zero_eps`:
  - if `w_max is not None`: post-check `w_max`; return outcome objective `max_return_cvar_cap`, fallback `FallbackInfo("degenerate_cvar_ratio", "max_return_cvar_cap", DEGENERATE_MESSAGE)`, iterations=0, solver_status=0.
  - else: post-check `w_min`; return objective `min_cvar`, fallback `FallbackInfo("min_cvar_seed", "min_cvar", MIN_CVAR_SEED_MESSAGE)`, iterations=0.
- Else primary Dinkelbach:
  - Determine initial `k` from `w_max/cvar_max` if available else `w_min/min_cvar`.
  - Each iteration: remaining time; build risk LP; call solver via helper that maps status 1 -> `RequestTimeoutError`, status 2/3/4 -> mark primary failure (not raise) with trigger `solver_error`, status 0 -> candidate. If candidate cvar <= zero_eps -> trigger `solver_error` (or solver failure); break.
  - On convergence: post-check candidate; return normal outcome.
  - On loop exhaustion: trigger `max_iterations`.
  - On trigger: if `w_max` available -> post-check `w_max`; return objective `max_return_cvar_cap`, fallback reason = trigger (`max_iterations`/`solver_error`), iterations = number of Dinkelbach solves completed (1 if max_iter=1; 0 if failed before first? For injected third call fails: iterations=0? In test only reason/objective checked), solver_status = last status; else post-check `w_min`; return objective `min_cvar`, fallback `min_cvar_seed`, iterations=completed.
  - Post-check each candidate; if chosen candidate fails post-check, try the other (`w_max` then `w_min`); if none pass -> `SolverFailureError`. Note for trigger solver_error with w_max available, test expects w_max; post-check valid.
  - Define message constants:
    - `DEGENERATE_MESSAGE = "CVaR95 ratio is undefined because the minimum achievable CVaR95 is zero or negative. Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits."`
    - `MAX_ITER_MESSAGE = "The CVaR95-ratio optimization reached its iteration limit. Returned the maximum expected-return portfolio that satisfies the CVaR95 budget and weight limits."`
    - `SOLVER_ERROR_MESSAGE = "The primary optimization did not complete. Returned a feasible fallback portfolio that satisfies all constraints."`
    - `MIN_CVAR_SEED_MESSAGE = "The fallback optimization did not complete. Returned the minimum-CVaR portfolio, which satisfies all constraints."`
- Ensure all returned weights are `[float(v) for v in postchecked_weights]`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/domain/test_optimizer.py tests/domain/test_cvar.py tests/domain/test_csv_parser.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/domain/optimizer.py tests/domain/test_optimizer.py
git commit -m "Add deterministic CVaR-ratio fallback chain and timeout mapping"
```

---

### Task 8: FastAPI app, normal endpoint, health routes, error handlers, extension/size guards

**Files:**
- Create: `app/api/__init__.py`, `app/api/schemas.py`, `app/api/routes.py`, `app/main.py`
- Create: `tests/conftest.py`
- Test: `tests/api/test_api.py`

**Interfaces:**
- Consumes: `Settings`, `EffectiveSettings`, `ANONYMOUS`, `resolve_effective_settings`, `parse_returns_csv`, `optimize_portfolio`, error classes.
- Produces:
  - `create_app(settings: Settings | None = None) -> FastAPI`; module-level `app = create_app()` in `app/main.py` for `uvicorn app.main:app`.
  - Routes: `POST /optimize-portfolio`, `GET /health`, `GET /ready`.
  - `OptimizePortfolioResponse(optimal_portfolio: dict[str, float])` (fallback field added in Task 10).
  - Exception handlers: `APIError` -> structured body; `RequestValidationError` -> 422 `validation_error` sanitized; unexpected -> 500 `internal_error` generic.
  - Request middleware setting `request.state.request_id` (UUID4 hex) and `X-Request-ID` response header.

- [ ] **Step 1: Write failing API tests and fixtures**

`tests/conftest.py`:

```python
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def sample_csv_bytes():
    return (Path(__file__).parent / "fixtures" / "returns.csv").read_bytes()


@pytest.fixture
def client():
    return TestClient(create_app(Settings()))


@pytest.fixture
def fast_client():
    return TestClient(create_app(replace(Settings(), default_min_observations=2)))
```

`tests/api/test_api.py` (initial tests; auth/override/fallback tests added in Tasks 9-10):

```python
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import EffectiveSettings, Settings
from app.domain.csv_parser import parse_returns_csv
from app.domain.cvar import empirical_cvar
from app.errors import SolverFailureError
from app.main import create_app

TICKERS = [
    "SPY US Equity", "FTEC US Equity", "KOMP US Equity", "QQQM US Equity",
    "SOXX US Equity", "FLCH US Equity", "VUG US Equity", "IAUM US Equity",
    "FLIN US Equity", "XLY US Equity", "BIL US Equity", "CEMB US Equity",
]


def post_sample(client, raw, risk="1.0", max_weight="0.15", filename="returns.csv", content_type="text/csv", headers=None):
    return client.post(
        "/optimize-portfolio",
        files={"file": (filename, raw, content_type)},
        data={"risk_level": risk, "max_weight": max_weight},
        headers=headers or {},
    )


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


def test_sample_request_contract_body_headers_and_constraints(client, sample_csv_bytes):
    resp = post_sample(client, sample_csv_bytes)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"optimal_portfolio"}
    portfolio = body["optimal_portfolio"]
    assert list(portfolio) == TICKERS
    w = np.array(list(portfolio.values()), dtype=float)
    assert np.all(np.isfinite(w))
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= 0) and np.all(w <= 0.15 + 1e-6)
    data = parse_returns_csv(sample_csv_bytes, EffectiveSettings())
    assert empirical_cvar(data.returns, w) <= 1.0 + 1e-6
    assert resp.headers["X-Request-ID"]
    assert resp.headers["X-Optimization-Objective"] == "cvar_ratio"
    assert resp.headers["X-Optimization-Fallback"] == "none"
    assert float(resp.headers["X-CVaR95-Achieved"]) == pytest.approx(0.01314, abs=2e-4)
    resp2 = post_sample(client, sample_csv_bytes)
    assert resp2.json()["optimal_portfolio"] == portfolio


@pytest.mark.parametrize("risk,max_weight", [("0.015", "0.15"), ("0.10", "0.15"), ("1.0", "0.10")])
def test_binding_risk_and_weight_caps_enforced(fast_client, sample_csv_bytes, risk, max_weight):
    resp = post_sample(fast_client, sample_csv_bytes, risk=risk, max_weight=max_weight)
    assert resp.status_code == 200
    w = np.array(list(resp.json()["optimal_portfolio"].values()))
    data = parse_returns_csv(sample_csv_bytes, EffectiveSettings())
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w >= 0) and np.all(w <= float(max_weight) + 1e-6)
    assert empirical_cvar(data.returns, w) <= float(risk) + 1e-6


def test_default_min_observations_rejects_small_csv(client):
    raw = b"date,A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    resp = post_sample(client, raw)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["code"] == "insufficient_data"
    assert detail["context"]["required_min"] == 60


@pytest.mark.parametrize("files,data", [
    (None, {"risk_level": "1.0", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "1.0"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "0", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "1.1", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "abc", "max_weight": "0.15"}),
    ({"file": ("returns.csv", b"date,A\n2024-01-01,0.1\n2024-01-02,0.2\n", "text/csv")}, {"risk_level": "1.0", "max_weight": "1.1"}),
])
def test_missing_or_invalid_form_fields_return_validation_error(fast_client, files, data):
    resp = fast_client.post("/optimize-portfolio", files=files, data=data)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["code"] == "validation_error"
    assert isinstance(detail["context"], dict)


@pytest.mark.parametrize("filename", ["returns.txt", "returns", "returns.csv.exe", "../returns.csv", "dir/returns.csv"])
def test_non_csv_or_unsafe_filename_returns_415(fast_client, sample_csv_bytes, filename):
    resp = post_sample(fast_client, sample_csv_bytes, filename=filename)
    assert resp.status_code == 415
    assert resp.json()["detail"]["code"] == "unsupported_file_type"


def test_oversized_upload_returns_413(sample_csv_bytes):
    small = TestClient(create_app(replace(Settings(), max_upload_bytes=10)))
    resp = post_sample(small, sample_csv_bytes)
    assert resp.status_code == 413
    detail = resp.json()["detail"]
    assert detail["code"] == "file_too_large"
    assert detail["context"]["limit"] == 10


def test_csv_validation_errors_through_api_are_structured(fast_client):
    cases = [
        (b"date,A\n2024-01-01,NaN\n2024-01-02,0.2\n", "non_finite_value"),
        (b"date,A\n2024-01-01,\n2024-01-02,0.2\n", "incomplete_data"),
        (b"date,A,A\n2024-01-01,0.1,0.2\n2024-01-02,0.1,0.2\n", "duplicate_ticker"),
        (b"date,A\nnot-a-date,0.1\n2024-01-02,0.2\n", "invalid_date"),
        (b"date,A\n2024-01-01,abc\n2024-01-02,0.2\n", "invalid_numeric"),
        (b"", "invalid_csv"),
    ]
    for raw, code in cases:
        resp = post_sample(fast_client, raw)
        assert resp.status_code == 422, (code, resp.text)
        detail = resp.json()["detail"]
        assert detail["code"] == code
        assert "Traceback" not in resp.text
        assert "\\xff" not in resp.text


def test_valid_csv_with_octet_stream_content_type_accepted(fast_client, sample_csv_bytes):
    resp = post_sample(fast_client, sample_csv_bytes, content_type="application/octet-stream")
    assert resp.status_code == 200


def test_invalid_utf8_with_csv_extension_returns_safe_422(fast_client):
    raw = b"date,A,B\n2024-01-01,\xff,0.2\n2024-01-02,0.1,0.2\n"
    resp = post_sample(fast_client, raw)
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] in {"invalid_csv", "malformed_csv"}
    assert "Traceback" not in resp.text
    assert "\\xff" not in resp.text


def test_quoted_comma_and_unicode_tickers_round_trip(fast_client):
    raw = 'date,"A, Inc","Café"\n2024-01-01,-0.02,0.01\n2024-01-02,0.01,-0.01\n'.encode()
    resp = post_sample(fast_client, raw, risk="0.02", max_weight="0.8")
    assert resp.status_code == 200
    assert list(resp.json()["optimal_portfolio"]) == ["A, Inc", "Café"]


def test_solver_failure_returns_generic_500_without_leaking_details(monkeypatch, client, sample_csv_bytes):
    def boom(*args, **kwargs):
        raise SolverFailureError("internal solver detail that must not leak")

    monkeypatch.setattr("app.api.routes.optimize_portfolio", boom)
    resp = post_sample(client, sample_csv_bytes)
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert detail["code"] == "solver_failure"
    assert "internal solver detail" not in resp.text
    assert "Traceback" not in resp.text
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/api/test_api.py -v`
Expected: import failure because `app.main`/`app.api` do not exist.

- [ ] **Step 3: Implement API layer**

- `app/api/schemas.py`: `class OptimizePortfolioResponse(BaseModel): optimal_portfolio: dict[str, float]`.
- `app/api/routes.py`:
  - `router = APIRouter()`; `_validate_filename(filename: str | None) -> None` raising `UnsupportedFileTypeError` if missing, not `.csv` lowercase suffix, contains `/` or `\`, or contains chars with `ord < 32`.
  - `POST /optimize-portfolio` (async): get `settings = request.app.state.settings`; `effective = resolve_effective_settings(settings, ANONYMOUS, None)` (Task 9 adds auth/overrides); `deadline = time.monotonic() + effective.request_timeout_s`; validate filename; `raw = await file.read(effective.max_upload_bytes + 1)`; if `len(raw) > effective.max_upload_bytes`: `raise FileTooLargeError(..., context={"limit": effective.max_upload_bytes, "observed": len(raw)})`.
  - Offload to thread: `await anyio.to_thread.run_sync(_parse_and_optimize, raw, effective, risk_level, max_weight, deadline)` where `_parse_and_optimize` calls `parse_returns_csv` then `optimize_portfolio`; (outer timeout added Task 10).
  - Build `weights_dict = pl.DataFrame([outcome.weights], schema=data.tickers, orient="row").to_dicts()[0]`; cast values `float`; response model.
  - Set headers via `response.headers`: `X-Optimization-Objective=outcome.objective`, `X-Optimization-Fallback=outcome.fallback.reason if outcome.fallback else "none"`, `X-CVaR95-Achieved=f"{outcome.achieved_cvar:.8f}"`.
  - Query parameters: `file: UploadFile = File(...)`, `risk_level: float = Form(..., gt=0, le=1.0)`, `max_weight: float = Form(..., gt=0, le=1.0)`; do not declare auth/override params yet (Task 9).
  - `GET /health`, `GET /ready`.
- `app/main.py`:
  - `create_app(settings: Settings | None = None) -> FastAPI`: `settings = settings or Settings.from_env()`; `app = FastAPI(...)`; `app.state.settings = settings`; request-id middleware (`uuid.uuid4().hex`, `request.state.request_id`, response header `X-Request-ID`); include router; register exception handlers:
    - `APIError` -> `JSONResponse(status_code=exc.status_code, content={"detail": {"code": exc.code, "message": exc.message, "context": exc.context}})`; set `X-Request-ID` header if available.
    - `RequestValidationError` -> 422 `{"detail": {"code": "validation_error", "message": "Invalid request", "context": {"errors": [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]}}}`; never include `input`.
    - `Exception` -> log traceback server-side; 500 `{"detail": {"code": "internal_error", "message": "Internal server error", "context": {}}}`.
  - Configure JSON structured logging (request id, method, path, status, duration; never keys/raw returns). Module-level `app = create_app()`.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/api/test_api.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/main.py app/api tests/conftest.py tests/api/test_api.py
git commit -m "Add FastAPI endpoint, health routes, structured errors, and upload guards"
```

---

### Task 9: Runtime API keys and admin override application in the endpoint

**Files:**
- Modify: `app/api/routes.py` (add `X-API-Key` header, override Form fields, resolve principal/effective settings)
- Test: `tests/api/test_auth_overrides.py` (append API integration tests)

**Interfaces:**
- Consumes: `resolve_principal`, `parse_api_keys`, `Settings`, `OverrideFields`, `resolve_effective_settings`, `EffectiveSettings`.
- Produces: route resolves `Principal` then `EffectiveSettings`; admin override fields applied per request; 401/403/422 policies.

- [ ] **Step 1: Write failing API auth/override tests**

Append to `tests/api/test_auth_overrides.py`:

```python
from dataclasses import replace

from fastapi.testclient import TestClient

from app.auth import parse_api_keys
from app.config import Settings
from app.main import create_app

KEYS_JSON = json.dumps({
    "user-secret-key": {"id": "u1", "role": "user", "features": []},
    "admin-secret-key": {"id": "a1", "role": "admin", "features": ["admin_overrides"]},
})


def make_client(keys_json=KEYS_JSON, **overrides):
    base = Settings(api_keys=parse_api_keys(keys_json) if keys_json else {})
    return TestClient(create_app(replace(base, **overrides)))


def small_csv(n_assets=2, n_rows=5):
    patterns = [
        [0.01, -0.02, 0.015, -0.005, 0.0],
        [-0.005, 0.01, -0.01, 0.02, 0.005],
        [0.002, -0.003, 0.004, -0.001, 0.0],
    ]
    head = "date," + ",".join(f"A{i}" for i in range(n_assets))
    rows = [
        f"2024-01-{i+1:02d}," + ",".join(f"{patterns[j % len(patterns)][i]:.6f}" for j in range(n_assets))
        for i in range(n_rows)
    ]
    return ("\n".join([head] + rows) + "\n").encode()


def post(client, raw, key=None, filename="returns.csv", **form):
    data = {"risk_level": "1.0", "max_weight": "0.9", **{k: str(v) for k, v in form.items()}}
    headers = {"X-API-Key": key} if key is not None else {}
    return client.post(
        "/optimize-portfolio",
        files={"file": (filename, raw, "text/csv")},
        data=data,
        headers=headers,
    )


def test_api_key_policy_anonymous_user_admin_invalid():
    c = make_client()
    raw = small_csv()
    assert post(c, raw).status_code == 200
    assert post(c, raw, key="user-secret-key").status_code == 200
    assert post(c, raw, key="admin-secret-key").status_code == 200
    bad = post(c, raw, key="wrong")
    assert bad.status_code == 401 and bad.json()["detail"]["code"] == "invalid_api_key"
    assert "wrong" not in bad.text


def test_invalid_key_with_overrides_returns_401_not_403():
    c = make_client()
    resp = post(c, small_csv(), key="wrong", min_observations=2)
    assert resp.status_code == 401
    assert resp.json()["detail"]["code"] == "invalid_api_key"


def test_overrides_require_admin_feature():
    c = make_client(default_min_observations=2)
    raw = small_csv()
    anon = post(c, raw, min_observations=2)
    assert anon.status_code == 403 and anon.json()["detail"]["code"] == "admin_key_required"
    user = post(c, raw, key="user-secret-key", min_observations=2)
    assert user.status_code == 403 and user.json()["detail"]["code"] == "admin_key_required"


def test_admin_override_min_observations_applied_per_request():
    c = make_client()  # default min_observations=60
    raw = small_csv(n_rows=5)
    rejected = post(c, raw)
    assert rejected.status_code == 422 and rejected.json()["detail"]["code"] == "insufficient_data"
    accepted = post(c, raw, key="admin-secret-key", min_observations=5)
    assert accepted.status_code == 200
    body = accepted.json()
    assert "optimal_portfolio" in body
    assert len(body["optimal_portfolio"]) == 2


def test_admin_overrides_do_not_leak_to_next_request():
    c = make_client()
    raw = small_csv(n_rows=5)
    assert post(c, raw, key="admin-secret-key", min_observations=5).status_code == 200
    resp = post(c, raw)
    assert resp.status_code == 422
    assert resp.json()["detail"]["code"] == "insufficient_data"


def test_admin_override_max_assets_and_limits_errors():
    c = make_client(default_min_observations=2)
    raw = small_csv(n_assets=3, n_rows=5)
    too_many = post(c, raw, key="admin-secret-key", max_assets=2)
    assert too_many.status_code == 422
    detail = too_many.json()["detail"]
    assert detail["code"] == "limit_exceeded"
    assert detail["context"]["limit_name"] == "max_assets"
    assert post(c, raw, key="admin-secret-key", max_assets=3).status_code == 200
    over_hard = post(c, raw, key="admin-secret-key", max_assets=99999)
    assert over_hard.status_code == 422 and over_hard.json()["detail"]["code"] == "override_limit_exceeded"
    inconsistent = post(c, raw, key="admin-secret-key", min_observations=50, max_observations=10)
    assert inconsistent.status_code == 422 and inconsistent.json()["detail"]["code"] == "invalid_override"
    bad_type = post(c, raw, key="admin-secret-key", min_observations="abc")
    assert bad_type.status_code == 422 and bad_type.json()["detail"]["code"] == "validation_error"


def test_open_mode_ignores_unknown_header_when_no_keys_configured():
    c = make_client(keys_json=None, default_min_observations=2)
    assert post(c, small_csv(), key="anything").status_code == 200
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/api/test_auth_overrides.py -v`
Expected: API tests fail (route does not accept `X-API-Key`/override behavior; `min_observations` ignored or validation errors).

- [ ] **Step 3: Wire auth and effective settings into the route**

- Add route params: `x_api_key: str | None = Header(default=None, alias="X-API-Key")`, optional `min_observations: int | None = Form(None)`, `max_assets: int | None = Form(None)`, `max_observations: int | None = Form(None)`, `max_cells: int | None = Form(None)`.
- At route entry (after file received; before processing): resolve `principal = resolve_principal(x_api_key, settings.api_keys)`; build `overrides = OverrideFields(min_observations=..., ...)`; if `overrides.is_empty`: pass `None`; `effective = resolve_effective_settings(settings, principal, overrides if not overrides.is_empty else None)`.
- Order: resolve principal (401) before override permission check (403); filename check before reading bytes; overrides validated before parsing.
- Pass `effective` to parser/optimizer; deadline from `effective.request_timeout_s`; upload limit from `settings.max_upload_bytes` (or effective max_upload_bytes; base same; not overridable).
- Audit log: key_id/role/effective limits only; never raw key.
- `resolve_effective_settings` already raises `AdminKeyRequiredError`, `OverrideLimitExceededError`, `OverrideValidationError`; handlers return structured JSON.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/api/test_auth_overrides.py tests/api/test_api.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/api/routes.py tests/api/test_auth_overrides.py
git commit -m "Wire runtime API keys and admin overrides into endpoint"
```

---

### Task 10: Fallback response schema/headers and outer request timeout guard

**Files:**
- Modify: `app/api/schemas.py`, `app/api/routes.py`
- Test: `tests/api/test_api.py` (append)

**Interfaces:**
- Consumes: `OptimizationOutcome`, `FallbackInfo`, `RequestTimeoutError`.
- Produces:
  - `FallbackResponse(used: bool, reason: str, objective: str, message: str, achieved_cvar: float, risk_level: float)`
  - `OptimizePortfolioResponse(optimal_portfolio: dict[str,float], fallback: FallbackResponse | None = None)`
  - Route returns `response_model_exclude_none=True`; outer `asyncio.timeout(effective.request_timeout_s)` around thread work -> 504 `request_timeout`.

- [ ] **Step 1: Write failing fallback/timeout API tests**

Append to `tests/api/test_api.py`:

```python
import time as std_time

from app.domain.optimizer import FallbackInfo, OptimizationOutcome


def test_degenerate_returns_api_returns_fallback_body_and_headers(fast_client):
    raw = "date,A,B,C\n" + "".join(
        f"2024-01-{i:02d},0.01,0.02,0.005\n" for i in range(1, 7)
    ).encode()
    resp = post_sample(fast_client, raw, risk="0.02", max_weight="0.4")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"optimal_portfolio", "fallback"}
    fb = body["fallback"]
    assert fb["used"] is True
    assert fb["reason"] == "degenerate_cvar_ratio"
    assert fb["objective"] == "max_return_cvar_cap"
    assert "CVaR95 ratio is undefined" in fb["message"]
    assert fb["risk_level"] == pytest.approx(0.02)
    assert isinstance(fb["achieved_cvar"], float)
    assert resp.headers["X-Optimization-Fallback"] == "degenerate_cvar_ratio"
    assert resp.headers["X-Optimization-Objective"] == "max_return_cvar_cap"
    w = np.array(list(body["optimal_portfolio"].values()))
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(w <= 0.4 + 1e-6)


def test_fallback_outcome_rendered_in_body_and_headers(monkeypatch, fast_client, sample_csv_bytes):
    def fake_optimizer(*args, **kwargs):
        return OptimizationOutcome(
            weights=[1 / 12] * 12,
            objective="max_return_cvar_cap",
            achieved_cvar=0.02,
            min_cvar=0.0125,
            iterations=0,
            solver_status=0,
            fallback=FallbackInfo("max_iterations", "max_return_cvar_cap", "iteration limit"),
        )

    monkeypatch.setattr("app.api.routes.optimize_portfolio", fake_optimizer)
    resp = post_sample(fast_client, sample_csv_bytes)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"optimal_portfolio", "fallback"}
    assert body["fallback"]["reason"] == "max_iterations"
    assert body["fallback"]["objective"] == "max_return_cvar_cap"
    assert body["fallback"]["message"] == "iteration limit"
    assert resp.headers["X-Optimization-Fallback"] == "max_iterations"


def test_outer_timeout_returns_504_request_timeout(monkeypatch):
    raw = b",A,B\n2024-01-01,0.1,0.2\n2024-01-02,0.3,0.4\n"
    slow_client = TestClient(create_app(replace(
        Settings(), default_min_observations=2, request_timeout_s=0.05,
    )))

    def slow_optimizer(*args, **kwargs):
        std_time.sleep(0.3)
        return OptimizationOutcome(
            weights=[0.5, 0.5], objective="cvar_ratio", achieved_cvar=0.005,
            min_cvar=0.005, iterations=1, solver_status=0, fallback=None,
        )

    monkeypatch.setattr("app.api.routes.optimize_portfolio", slow_optimizer)
    resp = post_sample(slow_client, raw, risk="1.0", max_weight="1.0")
    assert resp.status_code == 504
    detail = resp.json()["detail"]
    assert detail["code"] == "request_timeout"
    assert "Traceback" not in resp.text
```

- [ ] **Step 2: Run tests to verify failures**

Run: `uv run pytest tests/api/test_api.py -v`
Expected: degenerate/fake fallback responses fail (no `fallback` key; schema rejects), outer timeout test does not return 504 in time/returns 200.

- [ ] **Step 3: Implement fallback schema and timeout guard**

- `app/api/schemas.py`: add `FallbackResponse` with exact fields `used`, `reason`, `objective`, `message`, `achieved_cvar`, `risk_level`; `OptimizePortfolioResponse` adds `fallback: FallbackResponse | None = None`.
- `app/api/routes.py`:
  - Route uses `response_model=OptimizePortfolioResponse, response_model_exclude_none=True`.
  - Set deadline at handler entry (`deadline = time.monotonic() + effective.request_timeout_s`); wrap `await anyio.to_thread.run_sync(...)` in `async with asyncio.timeout(effective.request_timeout_s):`; catch `TimeoutError` -> `raise RequestTimeoutError("Request exceeded the 45-second processing limit")` (504). If inner optimizer raises `RequestTimeoutError`, propagate.
  - Build response: if `outcome.fallback is not None`: `fallback = FallbackResponse(used=True, reason=outcome.fallback.reason, objective=outcome.fallback.objective, message=outcome.fallback.message, achieved_cvar=outcome.achieved_cvar, risk_level=risk_level)`; else `fallback=None`; return `OptimizePortfolioResponse(optimal_portfolio=weights_dict, fallback=fallback)`.
  - Header `X-Optimization-Fallback`: `outcome.fallback.reason if outcome.fallback else "none"`; objective from outcome; achieved from outcome.
- Note: outer timeout guard cancels the waiting coroutine; the optimizer's HiGHS `time_limit` ensures the worker also stops around the deadline.

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/api/test_api.py tests/api/test_auth_overrides.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add app/api/schemas.py app/api/routes.py tests/api/test_api.py
git commit -m "Add fallback response metadata and 45s request timeout guard"
```

---

### Task 11: README, environment files, Docker, CI

**Files:**
- Modify: `README.md`, `.gitignore`
- Create: `.env.example`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: all code from Tasks 1-10.
- Produces: documented, containerized, CI-tested project.

- [ ] **Step 1: Write `.env.example`, update `.gitignore`, README, Docker, CI**

- `.env.example` (committed placeholders; `.env` stays gitignored and NOT dockerignored):

```dotenv
ENV_FILE=.env
API_KEYS_JSON={"user-key-REPLACE":{"id":"user-1","role":"user","features":[]},"admin-key-REPLACE":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}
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
SOLVER_DEADLINE_MARGIN_S=1.0
```

- `.gitignore`: ensure `.env` is ignored (keep `.env.example` tracked).
- `README.md`: include method (CVaR95 RU alpha=0.05 daily loss fraction; CVaR-ratio Dinkelbach LP under cap; SciPy HiGHS), why chosen, limitations, header contract (`has_header=True`, first cell date/index, remaining cells tickers, reserved `_duplicated_<digits>` suffix), CSV/completeness/no-imputation rules, limits/defaults/hard ceilings, API contract + curl examples (normal, admin override, API key), normal/fallback response schemas, headers, error codes, fallback semantics, timeout 45 s/504, API key/.env instructions/security warning, local run/test/lint commands, Docker/deployment instructions (Cloud Run primary, Fly.io fallback; platform timeout 60 s), Pregunta 2 architecture summary.
- `Dockerfile`: multi-stage Python 3.14 slim; copy `pyproject.toml`/`uv.lock`; `uv sync --frozen --no-dev`; copy `app/`, copy `.env` into final runtime stage (POC cold-start requirement; document image-layer secret risk); non-root user; env `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; expose 8000; `CMD [".venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]`.
- `.dockerignore`: exclude `.venv`, `.git`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, tests/docs optional; **do not exclude `.env`**.
- `.github/workflows/ci.yml`: checkout, setup uv, Python 3.14, `uv sync --frozen`, `uv run ruff check .`, `uv run pyflakes app tests`, `uv run pytest`, Docker build (no deploy secrets).

- [ ] **Step 2: Verify files and full gates**

Run:

```bash
test -f .env.example && grep -q API_KEYS_JSON .env.example
grep -qxF '.env' .gitignore
test -f Dockerfile && test -f .dockerignore && test -f .github/workflows/ci.yml
grep -q 'has_header=True' app/domain/csv_parser.py
grep -R "has_header=False" app tests && exit 1 || true
uv run ruff check .
uv run pyflakes app tests
uv run pytest
```

Expected: all checks pass; no matches for `has_header=False`; tests green.

- [ ] **Step 3: Build and smoke-test container locally (if Docker is available)**

```bash
docker build -t portfolio-optimizer:test .
docker run --rm -d --name po-test -p 8000:8000 portfolio-optimizer:test
curl -fsS http://127.0.0.1:8000/health
curl -fsS -X POST http://127.0.0.1:8000/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15" | head -c 300
docker stop po-test
```

Expected: health returns `{"status":"ok"}`; optimize returns 200 JSON with `optimal_portfolio`. If Docker is not installed, record that in the report and continue to Task 12 after platform setup.

- [ ] **Step 4: Commit**

```bash
git add README.md .gitignore .env.example Dockerfile .dockerignore .github/workflows/ci.yml
git commit -m "Add README, env example, Docker image, and CI workflow"
```

---

### Task 12: Deploy to a public URL and run acceptance smoke tests

**Files:**
- Modify: `README.md` (live URL + deployment notes if needed)
- Test: live smoke checks (no unit test files)

**Interfaces:**
- Consumes: container image + CI from Task 11; Cloud Run or Fly.io credentials; `.env` keys.
- Produces: public HTTPS URL serving the API; verified sample request; README updated.

- [ ] **Step 1: Choose deployment target and configure**

- Check available CLI/credentials (`gcloud` for Cloud Run preferred; `flyctl` for Fly.io fallback). If neither credentials nor CLI is available, stop and report the exact blocker to the human partner; do not fake a URL.
- Cloud Run: ensure Artifact Registry repo; build/push image (`gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/REPO/portfolio-optimizer:latest`); deploy with `--allow-unauthenticated --port 8000 --timeout 60s --memory 1Gi --cpu 1 --set-env-vars ...` or env-file/secrets for API keys per spec. Fly.io: `fly launch --dockerfile Dockerfile --internal-port 8000`, `fly deploy`, set secrets/env.
- Platform timeout must be 60 s (> app 45 s deadline).

- [ ] **Step 2: Live acceptance smoke tests**

Run against `$SERVICE_URL`:

```bash
curl -fsS "$SERVICE_URL/health"
curl -fsS -X POST "$SERVICE_URL/optimize-portfolio" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15" \
  -o /tmp/live_response.json -D /tmp/live_headers.txt
python3 - <<'PY'
import json, math
body = json.load(open('/tmp/live_response.json'))
w = list(body['optimal_portfolio'].values())
assert len(w) == 12
assert abs(sum(w) - 1.0) <= 1e-6
assert all(0 <= x <= 0.15 + 1e-6 and math.isfinite(x) for x in w)
print('live response OK', len(w), 'weights; sum=', sum(w))
PY
# non-csv guard on live service
curl -sS -o /tmp/live_bad.json -w '%{http_code}\n' -X POST "$SERVICE_URL/optimize-portfolio" \
  -F "file=@../returns.csv;type=text/plain;filename=returns.txt" -F "risk_level=1.0" -F "max_weight=0.15"
```

Expected: health 200; optimize 200 with 12 finite weights sum≈1 and max≤0.15; non-csv returns 415. Also verify headers (`X-Optimization-Objective: cvar_ratio`, `X-Optimization-Fallback: none`, `X-Request-ID`, `X-CVaR95-Achieved`).

- [ ] **Step 3: Update README and commit**

Add the live URL, deployment date, platform, and any operational notes to `README.md`. Run `uv run pytest` and `git status --short` one final time. Commit:

```bash
git add README.md
git commit -m "Document deployed service URL and smoke test"
```

---

## Self-review notes (author)

- Spec coverage: Tasks 1-2 cover Polars `has_header=True`, header/duplicate contract, custom errors incl. NaN/Inf, completeness/dates/limits; Task 3 covers env/.env, API keys, overrides; Task 4 CVaR reference/post-check; Tasks 5-7 LP/optimizer/fallback/timeout; Tasks 8-10 API, auth/overrides, fallback/timeout; Task 11 README/Docker/CI; Task 12 deployment.
- Type consistency: `EffectiveSettings`, `Settings`, `OverrideFields`, `Principal`, `APIKeyEntry`, `ReturnsData`, `LPResult`, `OptimizationOutcome`, `FallbackInfo`, `OptimizePortfolioResponse`/`FallbackResponse` names/fields match across tasks.
- Review Focus mapped to tasks 9, 9, 6, 2/8, 8.
- Plan intentionally leaves exact internal helper decomposition/CI YAML/deploy scripts to the implementer within the pinned interfaces/values above.
