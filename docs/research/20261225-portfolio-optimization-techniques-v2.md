# Portfolio Optimization Research v2: Production-Oriented CVaR95, Polars I/O, and Endpoint Guardrails

**Date:** 2026-12-25
**Status:** Supersedes v1 (`20261225-portfolio-optimization-techniques.md`) for implementation decisions. The v1 design spec is not current until revised against this report.
**Context:** Fintual coding exercise, Pregunta 1 (`20261225-fintual-problem.md`), iterated for production use beyond the sample dataset.
**Verification environment:** CPython 3.14.10, Linux, 8-thread Polars pool. Core scratch venv: Polars 2.2.0, NumPy 2.5.5, SciPy 1.18.1, FastAPI 0.168.5, Uvicorn 0.58.0, python-multipart 0.0.37. pandas 3.1.2 used only for benchmark comparison. All code, timings, and edge-case behaviors below were executed; timings are hardware-dependent and are relative guidance.

---

## 0. Executive summary

1. **Accept the overfitting critique of v1.** `returns.csv` (12 ETFs, 501 rows, specific dates, specific covariance) was used too directly to fix assumptions. v2 treats it as one fixture among many and specifies generic validation, configurable limits, scale-aware solver budgets, and a model that does not depend on covariance estimation.
2. **Recommended risk metric: empirical CVaR at 95% confidence (daily loss fraction).** CVaR is coherent, convex, tail-sensitive, and needs no normality or covariance-matrix assumption. It is represented as an LP with `T + N + 1` variables and scales with scenarios.
3. **Recommended objective: maximize expected return / CVaR95 ratio under the CVaR95 budget and per-asset cap.** Solve by Dinkelbach fractional programming as a sequence of LPs. On the sample it converges in 1-4 LPs; when the risk cap binds it coincides with the maximum-return portfolio at that CVaR (verified to `6e-16`); out-of-sample it behaved like the robust maximum-Sharpe portfolio (test Sharpe 0.60, CVaR 1.89%), while maximum-return-under-CVaR breached its tail budget out-of-sample.
   - If the CVaR-ratio denominator is degenerate (minimum achievable CVaR <= ~0, e.g., all tail returns are non-negative), fall back to the single-LP maximum expected return under the CVaR cap. Document this branch.
   - Alternative simpler objective: single LP maximum expected return under the CVaR cap. Fastest and simplest, but concentrates in high-mean assets and is less robust out of sample. Keep as fallback/configurable mode.
4. **Recommended solver stack: SciPy `linprog` with built-in HiGHS only.** `method="highs"`, sparse `A_ub`, `presolve=True`, `time_limit=remaining_budget`. It solves the 12x501 sample CVaR LP in ~5-10 ms, matches CVXPY/PyPortfolioOpt/skfolio results, is deterministic across repeated solves (bit-identical weights), and supports `time_limit` and feasibility statuses directly. Do not add CVXPY, PyPortfolioOpt, Riskfolio-Lib, or skfolio to the runtime image.
5. **Recommended runtime stack:** `fastapi`, `uvicorn`, `python-multipart`, `polars`, `numpy`, `scipy` only. Measured core venv: ~344 MB, 19 packages; cold-process imports are ~0.2-0.5 s for the main modules and ~0.3-0.9 s for `scipy.optimize` (warm OS page cache). In contrast: CVXPY adds ~275 MB and ~1.2 s import; PyPortfolioOpt adds ~362 MB and ~2.5 s; skfolio adds ~207 MB and ~3.7 s; Riskfolio-Lib adds ~856 MB and ~7.9 s; QuantStats adds ~194 MB and ~4.7 s; arch adds ~101 MB and ~3.8 s.
6. **Recommended I/O layer: strict Polars pipeline.** Read bytes directly (`pl.read_csv(raw, ...)`); never trust default inference. Use two lightweight reads: raw header with `has_header=False, n_rows=1, infer_schema=False` (so duplicate/blank tickers are visible; Polars does not rename them in this mode), then data with `has_header=False, skip_rows=1, infer_schema=False` (all strings), strip whitespace, drop fully blank return rows, validate completeness/dates/numerics, and cast explicitly. Benchmarks: strict validated parse is ~1-2 ms for the sample, ~41 ms for 4.3 MB (100x2000), ~137 ms for 32.5 MB (300x5000); raw all-string parse scales from 125 ms (1 thread) to 41 ms (8 threads) on 54 MB. Convert final weights to the response dict with Polars (`to_dicts()[0]`): ~25 us for 12 assets, ~600 us for 500 assets.
7. **Guardrails required at the endpoint:** strict `.csv` extension (415 on other files); bounded upload bytes and row/column/cell limits; timeout budget 45 s with HiGHS `time_limit` and structured HTTP 504 (5xx) on expiry; no `eval`/`exec`/`pickle`/shell/path writes and safe error mapping (Polars exceptions contain raw input snippets, so map them to codes without echoing values); no imputation for incomplete data (422); optional `X-API-Key` header accepted and enforced only if configured; no raw return logging.
8. **Data completeness policy:** rows where all return cells are empty are structurally blank and ignored (the sample's 2023-05-15 row); any row with a partial missing/empty/non-numeric/non-finite cell or an empty/invalid/duplicate date is a 422; duplicate or blank tickers are 422; minimum observations recommended 60 (configurable; 95% CVaR with 501 rows uses ~25 tail scenarios); no forward-fill/imputation in v2.

---

## 1. What changes from v1, and why

| Area | v1 (sample-oriented) | v2 (production-oriented) |
|---|---|---|
| Risk metric | Annualized volatility from sample covariance | Empirical CVaR95 (daily tail loss); no covariance or normality assumption |
| Objective | Max Sharpe subject to volatility cap (SOCP/Dinkelbach with CVXPY) | Max return / CVaR95 ratio subject to CVaR95 cap (LP Dinkelbach with SciPy HiGHS); fallback max-return-under-CVaR LP |
| Solver runtime | CVXPY + CLARABEL (+ NumPy/SciPy) | SciPy HiGHS built-in only; no CVXPY runtime |
| DataFrame/CSV | pandas in research; stdlib CSV proposed | Polars for reading, validation, and dict writing; no pandas runtime |
| Dataset assumptions | 12 assets, 501 rows, annualization 252, sample empty row behavior | Dynamic N/T; configurable min/max observations, assets, cells, bytes; date validation/sorting; no fixed N/T |
| Data quality | Basic validation | Strict completeness policy (no imputation), duplicate dates, ISO dates, finite values, limits, blank-row semantics |
| Risk units | Annualized volatility decimal | Daily CVaR95 loss fraction (per-period; sample `risk_level=1.0` is loose) |
| Endpoint guardrails | Size limits, structured errors proposed | Extension security, 45 s timeout to 504, safe error mapping/no injection, optional API key, thread/limit controls, deterministic solver config |
| Dependencies | Considered CVXPY/PyPortfolioOpt/Riskfolio/skfolio | Core only: FastAPI/Uvicorn/multipart/Polars/NumPy/SciPy; other packages assessed and rejected for runtime |

V1 research remains useful for metric definitions, formulas, references, and benchmark baselines (volatility, max Sharpe, min variance). V2 replaces the recommendation and production design.

---

## 2. Dataset generalization and data completeness

### 2.1 What the sample does and does not tell us

`returns.csv` is only one valid input shape:

- 12 tickers, 501 daily return rows, 2023-05-16 to 2025-05-14, decimal returns, ISO dates.
- First data row (2023-05-15) has a date but all return cells empty; it is a structural blank row, not a partial-missing row.
- Average pairwise correlation 0.444; sample covariance condition number ~2,269 (motivated covariance concerns in v1, but CVaR LP does not need a covariance matrix).

A production API can receive different universes (1 to hundreds of assets), different histories (months to years), different date ranges, unsorted rows, CRLF/BOM files, files with whitespace, missing exports, duplicate tickers, non-ISO dates, or malformed/partial rows. The model and validation must not hard-code sample values.

### 2.2 Proposed input contract and validation rules

| Check | Policy | Failure outcome |
|---|---|---|
| File name extension | Must end in `.csv` (case-insensitive). Reject missing/other suffixes, path separators, and control characters in the filename. Never write the upload to a path derived from the filename. | 415 `unsupported_file_type` (4xx) |
| Upload size | Read bounded bytes from `UploadFile`; reject if exceeding `MAX_UPLOAD_BYTES` (proposed default 10 MiB). Read bytes in memory; no temp file needed. | 413 `file_too_large` |
| Encoding | UTF-8/UTF-8 BOM; CRLF/LF accepted; invalid UTF-8 rejected. | 422 `invalid_csv` |
| Format | Comma-separated CSV only; no semicolon/TSV auto-detection; strict row widths; no ragged lines. | 422 `invalid_csv` |
| Header | First row is header: first cell is date/index (name may be empty; strip whitespace); remaining cells are tickers after strip. At least 1 ticker; no blank ticker; no duplicate ticker (case-sensitive exact duplicates). | 422 `invalid_csv` |
| Data rows | Ignore rows where **all return cells** are empty/whitespace (structural blanks; includes the sample's first row and interior blank Excel rows). Any remaining row must have a non-empty date cell, exactly `N` return cells, no empty/whitespace cell. | 422 `incomplete_data` / `invalid_csv` |
| Dates | Require parseable ISO date `YYYY-MM-DD`; duplicate dates rejected; sort ascending by date for determinism (CVaR is order-invariant, sorting makes future drawdown metrics possible). | 422 `invalid_date` / `incomplete_data` |
| Numeric values | Trim whitespace; decimal/scientific notation floats only (no `%`, no thousands separators, no comma decimal); reject non-numeric strings; reject `NaN`, `Inf`, `-Inf`. | 422 `invalid_numeric` / `non_finite_value` |
| Minimum data | `T >= MIN_OBSERVATIONS` (proposed default 60; configurable); `N >= 1`; require `T >= 2` at minimum for statistics. For 95% CVaR, `T=60` gives only 3 tail observations; production deployments may choose 120+. | 422 `insufficient_data` |
| Size limits | `N <= MAX_ASSETS` (proposed 500), `T <= MAX_OBSERVATIONS` (proposed 10,000), `N*T <= MAX_CELLS` (proposed 1,000,000). All env-configurable. | 422 `limit_exceeded` |
| Weight feasibility | Long-only fully invested: `N * max_weight >= 1` within tolerance. | 422 `infeasible_max_weight` |
| Risk feasibility | Compute minimum achievable CVaR95; if `min_cvar > risk_level + tol`, reject. | 422 `infeasible_risk_level` (message includes min CVaR) |
| Degenerate tail | If `min_cvar <= ZERO_EPS` (no tail loss; ratio undefined/negative), use the deterministic max-return-under-CVaR-cap LP fallback; document. If all returns are constant/zero, LP still yields a feasible capped allocation; define deterministic tie-break/fallback. | 200 fallback or 422 `degenerate_returns` if configured strict |
| Form fields | `risk_level`: float, `0 < risk_level <= 1.0` (daily loss fraction; `1.0` = 100% daily tail loss, loose). `max_weight`: float, `0 < max_weight <= 1.0`. | 422 `validation_error` |

**No imputation policy:** v2 rejects incomplete rows instead of forward-filling or dropping assets. Forward-fill can create artificial zero returns and understate tail risk; dropping assets silently changes the client's universe. A future opt-in imputation mode would need an explicit request parameter and documentation.

**Minimum observations rationale:** empirical CVaR95 uses the worst 5% of scenarios. At `T=60`, only ~3 scenarios define the tail; at `T=501`, ~25. `MIN_OBSERVATIONS=60` is a permissive floor; high-stakes production should set 120-250. The limit is configurable so a POC can lower it, but the default must not produce misleading tail estimates.

### 2.3 Risk-level units for CVaR

- Define `risk_level` as the **maximum allowed empirical CVaR95 loss per period, as a decimal fraction of portfolio value** (e.g., `0.02` = worst-5% average daily loss of 2%). The input is daily returns, so the period is daily.
- Do not silently annualize CVaR by `sqrt(252)`: CVaR time scaling is not exact and depends on rebalancing/i.i.d. assumptions. If an annualized display is desired, document it separately as an approximation.
- The sample's `risk_level=1.0` is a 100% daily loss cap and is effectively non-binding. Document this in README/OpenAPI. Clients wanting a binding risk budget should send values like `0.015` or `0.02`.
- `risk_level <= 0` rejected. Values > 1 are rejected because a long-only simple-return portfolio cannot lose more than 100% in one period.

### 2.4 Feasibility and degenerate cases

1. Check `N * max_weight >= 1 - tol`; otherwise 422 before solving.
2. Solve the minimum-CVaR LP (objective `min CVaR95`, same budget/weight constraints with a non-binding risk row or no risk row). If infeasible/unexpected status -> domain error mapping.
3. If `min_cvar > risk_level + tol` -> 422 `infeasible_risk_level`, message includes `min_cvar`.
4. If `min_cvar <= ZERO_EPS`:
   - The tail loss is zero or negative (all worst-case returns are non-negative), so a return/CVaR ratio is undefined or negative.
   - Use the single-LP maximum-return-under-CVaR-cap objective; the CVaR budget is satisfied with slack. If even that is degenerate (e.g., all returns identical), return a deterministic feasible capped allocation (e.g., greedy equal fill in ticker order) or reject with `degenerate_returns`; pin behavior in tests.
5. N=1: feasible if `max_weight >= 1`; risk check is the asset's CVaR95 vs `risk_level`; return `{ticker: 1.0}` after checks (or fallback if CVaR <= 0).
6. The sample universe passes: `12*0.15=1.8 >= 1`; min CVaR95 is ~1.256% daily (RU convention) so `risk_level=0.015` and `0.02` are feasible; `risk_level=0.0125` is infeasible.

---

## 3. Polars: strict CSV reading, validation, multithreading, and dict writing

### 3.1 Production-readiness

- Polars 2.2.0 (released 2026-11-24; requires Python >= 3.11; MIT license; Rust engine with Python bindings; platform wheels; active release cadence; OSV query returned 0 known vulnerabilities for 2.2.0 on 2026-12-25).
- Accepts bytes/file-like/path sources; the API should pass the uploaded `bytes` directly (`pl.read_csv(raw, ...)`), avoiding disk and path handling.
- Multithreaded CSV reader with a global thread pool; `POLARS_MAX_THREADS` environment variable (set before importing Polars) controls it; `pl.thread_pool_size()` reports it.
- No formula evaluation, macro execution, or Python code evaluation on CSV content; it parses data in Rust. This helps the no-code-injection guardrail, but parser exceptions can contain raw input snippets (observed: `could not parse 'abc' ...`) so map exceptions to safe error codes.

### 3.2 Default inference hazards observed (must use strict mode)

Probed with Polars 2.2.0 on Python 3.14.10:

| Input problem | Default `pl.read_csv` behavior | Risk |
|---|---|---|
| Duplicate ticker headers (`A,A`) | Renames second column to `A_duplicated_0` | Duplicate not visible from `df.columns`; response keys could silently change |
| Blank ticker header (`,,B`) | Accepted as empty column name | Bad JSON keys/ambiguous output |
| Non-numeric value (`abc`) in a numeric column | Infers column as `String` instead of failing | Silent type drift; failures later or wrong math |
| Missing cell / ragged short row | Becomes `null` (or short row null) | Silent incomplete data |
| Ragged extra cell | `ComputeError` (good, must map) | Raw error includes data snippets; map to 422 |
| `NaN`/`inf` | Parses as float NaN/Inf, no error | Invalid JSON/risk math; must reject |
| Whitespace around numeric (` 0.1 `) | Default inference may infer String; typed override raises `ComputeError` | Rejecting harmless whitespace is over-strict; strip strings first |
| Semicolon-delimited file | Parses as 1 column | Must reject (not a valid ticker matrix) |
| Text (`hello world`) | Parses as header-only-ish 1-column frame | Must reject (no tickers/rows) |
| Invalid UTF-8 | `ComputeError` | Map to `invalid_csv` |
| BOM/CRLF | Handled by Polars | Accept |

**Conclusion:** do not rely on default schema inference. Read raw header and data as strings, strip, validate, then cast explicitly.

### 3.3 Recommended strict pipeline (verified)

```python
import polars as pl

def parse_returns_csv(raw: bytes) -> tuple[list[str], pl.DataFrame]:
    # 1) Raw header row: has_header=False keeps duplicate names visible.
    head = pl.read_csv(raw, has_header=False, n_rows=1, infer_schema=False,
                       truncate_ragged_lines=False, ignore_errors=False)
    if head.height < 1:
        raise ValueError("invalid_csv: empty_file")
    header = [str(x).strip() if x is not None else "" for x in head.row(0)]
    tickers = header[1:]
    if not tickers or any(t == "" for t in tickers):
        raise ValueError("invalid_csv: missing_or_blank_ticker")
    if len(set(tickers)) != len(tickers):
        raise ValueError("invalid_csv: duplicate_ticker")

    # 2) Data rows as strings (no inference). Ragged rows raise; map to 422.
    df = pl.read_csv(raw, has_header=False, skip_rows=1, infer_schema=False,
                     truncate_ragged_lines=False, ignore_errors=False)
    if df.height < 2:
        raise ValueError("insufficient_data")
    df.columns = ["date"] + tickers

    # 3) Strip whitespace; drop rows whose return cells are all empty/blank.
    df = df.with_columns([pl.col(c).str.strip_chars() for c in df.columns])
    all_blank_returns = pl.all_horizontal(
        [pl.col(c).is_null() | (pl.col(c) == "") for c in tickers]
    )
    df = df.filter(~all_blank_returns)
    if df.height < 2:
        raise ValueError("insufficient_data")

    # 4) Completeness: no null/empty cells remain (dates included).
    if any(n > 0 for n in df.null_count().row(0)):
        raise ValueError("incomplete_data")
    for c in df.columns:
        if df.select((pl.col(c) == "").any()).item():
            raise ValueError("incomplete_data")

    # 5) Dates: strict ISO, unique, sorted for deterministic scenario order.
    dates = df.select(pl.col("date").str.strptime(pl.Date, strict=True))
    if dates["date"].null_count() or dates["date"].n_unique() != df.height:
        raise ValueError("invalid_date")
    df = df.sort("date")

    # 6) Numeric validation: strict=False -> null on bad text; then reject nulls;
    #    then reject non-finite (NaN/Inf) and cast to Float64.
    num = df.select([pl.col(c).cast(pl.Float64, strict=False).alias(c) for c in tickers])
    if any(n > 0 for n in num.null_count().row(0)):
        raise ValueError("invalid_numeric")
    finite = num.select([pl.col(c).is_finite().all().alias(c) for c in tickers]).row(0)
    if not all(finite):
        raise ValueError("non_finite_value")
    df = df.with_columns([pl.col(c).cast(pl.Float64).alias(c) for c in tickers])
    return tickers, df
```

Observed outcomes (all mapped to structured 422 codes in the API):

| Case | Result |
|---|---|
| Sample `returns.csv` | 12 tickers, 501 rows, dates 2023-05-16..2025-05-14, first row dropped |
| BOM, CRLF, whitespace around cells/tickers | Accepted |
| All-empty return row at start or interior (date empty or present) | Dropped as structural blank |
| Duplicate tickers / blank ticker | `invalid_csv` |
| Non-numeric / ragged short / ragged extra / semicolon / garbage text / empty / invalid UTF-8 | `invalid_csv` or `invalid_numeric` (mapped; no raw values echoed) |
| `NaN`, `inf`, `-inf` | `non_finite_value` |
| Missing return cell, empty date with returns | `incomplete_data` |
| Bad date / duplicate date | `invalid_date` |
| 0 or 1 data row | `insufficient_data` |
| Unsorted valid dates | Accepted; sorted ascending |

### 3.4 Performance and multithreading (measured)

Parsing (bytes in memory; medians of repeated runs):

| Data shape | Size | Polars all-string raw | Polars strict validated | pandas `read_csv` | stdlib `csv` |
|---|---:|---:|---:|---:|---:|
| 12 x 501 (sample) | 0.14 MB | 0.5-1.3 ms | ~1-2 ms | 1.3 ms | 1.7 ms |
| 100 x 2000 | 4.35 MB | 5.0 ms | 40.8 ms | 14.5 ms | 48.4 ms |
| 300 x 5000 | 32.5 MB | 19.4 ms | 137.1 ms | 87.0 ms | not measured (seconds) |

Thread scaling on 500 x 5000 (~54 MB), all-string raw read:

| `POLARS_MAX_THREADS` | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| all-string parse | 124.7 ms | 79.4 ms | 54.7 ms | 41.1 ms |
| default inferred parse | 143.8 ms | 98.0 ms | 73.2 ms | 56.8 ms |

- Polars scales with threads; all-string parsing was faster than inferred parsing on these files.
- In containers, set `POLARS_MAX_THREADS` to the CPU allocation (e.g., 1-2) before import to prevent oversubscription; concurrent requests share the global pool. Also set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` to keep solver/BLAS threads predictable.
- Strict validation adds explicit checks but remains far below the 45 s budget and upload limits keep memory bounded. At 32.5 MB it is ~137 ms versus ~19 ms raw; most cost is validation/casting, not I/O.

### 3.5 Dict writing with Polars

- Response mapping (ticker -> weight) via Polars:
  ```python
  weights_dict = pl.DataFrame([weights], schema=tickers, orient="row").to_dicts()[0]
  # ensure plain finite Python floats
  weights_dict = {k: float(v) for k, v in weights_dict.items()}
  ```
  Measured: ~24.8 us (12 assets), ~599 us (500 assets), ~2.58 ms (2,000 assets). Negligible relative to solving; satisfies "Polars for dict writing."
- `pl.DataFrame.to_dict(as_series=False)` is **column-oriented** (`{"ticker": [...], "weights": [...]}`), useful for diagnostics/tabular responses, not for the required `optimal_portfolio` mapping directly.
- Keep the final JSON encoding in FastAPI/Pydantic; Polars only builds the Python dict. Pure `dict(zip(tickers, weights))` is faster, but Polars is fast enough and meets the specified stack constraint. Ensure all values are finite before serialization.

### 3.6 Security notes for Polars usage

- Pass bytes to `read_csv`; never construct paths from the uploaded filename, never write uploads to disk under user-controlled names.
- Pin Polars version in `uv.lock`/image digest; CI vulnerability scan (OSV/Trivy); tested 2.2.0 has no OSV advisories as of 2026-12-25.
- Catch `polars.exceptions.PolarsError` subclasses (`NoDataError`, `ComputeError`, `InvalidOperationError`, etc.) and map to fixed error codes/messages; do not return or log raw exception strings that include cell values.
- Do not use Polars SQL/query evaluation on user-provided strings; do not pass user data into `eval`/`exec`/`pickle`/shell.

---

## 4. CVaR95 risk model and LP formulation

### 4.1 Why CVaR95

- **Coherent** (Artzner et al. 1999): satisfies monotonicity, translation invariance, positive homogeneity, subadditivity; unlike VaR, it does not punish diversification.
- **Tail-sensitive:** averages losses in the worst `alpha` fraction (alpha = 0.05 for 95% confidence), capturing fat tails and skewness without a normal assumption.
- **Convex and LP-representable** via Rockafellar-Uryasev (2000), using the empirical return scenarios directly; no covariance matrix, no Cholesky/PSD handling, no matrix conditioning issues (v1's sample covariance condition number was ~2,269).
- **Generalizes across N/T:** scenario-based LP works for arbitrary asset counts and histories; only LP size grows.
- **Limitations:** less intuitive units than volatility; tail estimate depends on alpha and sample size; historical scenarios do not predict future tails; mean returns remain noisy; not a market-risk beta measure. Document all.

### 4.2 Convention pinned

- `alpha = 0.05` tail probability (95% confidence). Some libraries call `beta = 0.95` confidence.
- Loss of scenario `i`: `L_i(w) = -r_i^T w` (using daily simple returns).
- Empirical CVaR (Rockafellar-Uryasev):
  `CVaR_alpha(w) = min_t [ t + (1/(alpha*T)) * sum_{i=1}^T max(L_i(w) - t, 0) ]`
- For discrete scenarios, this equals the fractional average of the worst `alpha*T` losses:
  with losses sorted descending `L_(1) >= ... >= L_(T)`, `k = floor(alpha*T)`, `f = alpha*T - k`:
  `CVaR = (sum_{i=1}^k L_(i) + f * L_(k+1)) / (alpha*T)` (if `f=0`, average of top k). This differs slightly from naive `mean(returns <= quantile)`; pin RU in implementation and tests. Example full-sample equal weight: RU 2.110% vs naive tail mean 2.086%.
- `risk_level` is the maximum allowed CVaR95 loss **per period** (daily), decimal fraction. It is not annualized. The sample `risk_level=1.0` is loose.

### 4.3 LP formulation (verified with SciPy HiGHS)

Variables: `w` (N), `t` (free scalar), `u` (T, >= 0). Total `N + T + 1`.

Constraints:
- For each scenario `i = 1..T`: `-r_i^T w - t - u_i <= 0` (i.e., `u_i >= L_i(w) - t`).
- Risk budget: `t + (1/(alpha*T)) sum_i u_i <= risk_level`.
- Budget equality: `sum_i w_i = 1`.
- Bounds: `0 <= w_i <= max_weight`, `t` free, `u_i >= 0`.

Sparse `A_ub` dimensions `(T+1) x (N+T+1)`; nonzeros `T*(N+2) + (T+1)` (verified: N=12,T=501 -> 7,516 nnz). Build directly with NumPy arrays + `scipy.sparse.coo_matrix(...).tocsc()` (no dense matrix).

Objectives:
- **Min CVaR:** `min t + (1/(alpha*T)) sum u` (risk feasibility pre-check; ignores returns).
- **Max expected return under CVaR cap:** `min -mu^T w` with the risk-budget row; a single LP.
- **CVaR ratio (recommended):** maximize `mu^T w / CVaR_alpha(w)` subject to `CVaR_alpha(w) <= risk_level`, budget, bounds. Dinkelbach iteration:
  1. Solve max-return LP (with cap) to get a feasible starting portfolio; set `k = mu^T w / CVaR(w)` (if `CVaR <= eps`, use fallback max-return LP).
  2. Solve LP: `min -mu^T w + k * t + (k/(alpha*T)) * sum u` with the same constraints.
  3. Update `k_new = mu^T w / CVaR(w)`; stop when `|k_new - k| <= 1e-9` (or max 20 iterations); `w` is optimal.
  - `mu` can be daily mean; scaling by 252 cancels in the ratio; using daily keeps units aligned with daily CVaR.
  - `r_f = 0` (not supplied); document.
  - When the risk cap binds, this reduces to the max-return-at-cap LP (verified to `6.1e-16` difference at cap 1.3% daily on the sample).

SciPy call details verified:
- `scipy.optimize.linprog(c, A_ub=..., b_ub=..., A_eq=..., b_eq=..., bounds=..., method="highs", options={"presolve": True, "time_limit": remaining_s})`.
- Supported HiGHS options via SciPy 1.18.1 include `time_limit`, `presolve`, `dual_feasibility_tolerance`, `primal_feasibility_tolerance`, `ipm_optimality_tolerance`, `maxiter`, `disp`. Unknown options (e.g., `threads`) emit a warning and caused status 4 in testing; do not pass unknown options.
- Statuses: 0 optimal; 1 iteration/time limit reached (map to 504 timeout when time limit exhausted); 2 infeasible (map to 422 domain error); 3 unbounded (500; should not occur with bounded weights); 4 solver error (500). `time_limit=1e-6` returned status 1 in 34 ms; infeasible risk cap returned status 2.
- Determinism: repeated solves on N=12..500 produced bit-identical weights (`maxdiff=0.0`). Pin SciPy/NumPy versions and matrix construction order. LP optimal vertices can be non-unique if ties exist; fixed solver version/options make the returned vertex deterministic for the same input; add a tiny deterministic objective tie-break only if cross-version consistency is required.

### 4.4 Full-sample results (`returns.csv`, cap 0.15)

All values annualized except CVaR95 (daily, Rockafellar-Uryasev convention). Sharpe uses `rf=0`.

| Strategy | Ann. return | Ann. vol | Sharpe | CVaR95 (RU) daily |
|---|---:|---:|---:|---:|
| Equal weight | 17.69% | 15.14% | 1.168 | 2.110% |
| Min CVaR95 (LP) | 13.68% | 9.53% | 1.435 | 1.256% |
| Max return, CVaR95 <= 1.0 (loose) | 24.69% | 20.00% | 1.235 | 2.837% |
| Max return, CVaR95 <= 2.0% | 20.87% | 14.48% | 1.441 | 2.000% |
| Max return, CVaR95 <= 1.5% | 16.72% | 10.81% | 1.546 | 1.500% |
| **CVaR-ratio (recommended)** | **14.93%** | **9.66%** | **1.546** | **1.314%** |
| (v1 reference) Min variance | 13.94% | 9.49% | 1.469 | 1.255%* |
| (v1 reference) Max Sharpe (vol model) | 15.48% | 9.92% | 1.560 | 1.351%* |

\* v1 table used naive empirical tail mean; compare with the RU column only as approximate. Min-CVaR LP weights match CVXPY/PyPortfolioOpt `EfficientCVaR(beta=0.95)` results; max-return-under-CVaR results match skfolio `MeanRisk(max_cvar=...)`; ratio model solved in 4 Dinkelbach iterations at risk_level=1.0 and 1-2 at binding caps. Full-sample ratio weights: SPY 0.15, QQQM 0.0615, FLCH 0.0385, VUG 0.15, IAUM 0.15, FLIN 0.15, BIL 0.15, CEMB 0.15.

### 4.5 Out-of-sample comparison (single 70/30 chronological split)

Train: 350 rows (2023-05-16..2024-10-04); test: 151 rows (2024-10-07..2025-05-14); cap 0.15; parameters estimated on train; weights held over test; no transaction costs/rebalancing. CVaR in this table is the historical tail-mean estimate on each period (illustrative; optimizer uses RU convention).

| Strategy (trained on train) | Train ret/vol/Sharpe | Train CVaR95 | Test ret/vol/Sharpe | Test CVaR95 | Test MDD |
|---|---|---|---:|---|---:|
| Equal weight | 21.81% / 12.56% / 1.74 | 1.72% | 8.15% / 19.92% / 0.41 | 2.80% | -16.26% |
| Min variance | 17.54% / 7.89% / 2.22 | 1.04% | 7.31% / 12.55% / 0.58 | 1.75% | -8.91% |
| Max Sharpe (vol) | 18.72% / 8.09% / 2.32 | 1.09% | 7.97% / 13.26% / 0.60 | 1.89% | -9.64% |
| Min CVaR95 | 16.55% / 8.21% / 2.02 | 1.01% | 5.82% / 12.46% / 0.47 | 1.71% | -8.33% |
| Max return, CVaR<=2.0% | 29.00% / 14.67% / 1.98 | 1.99% | 10.80% / 23.68% / 0.46 | 3.44% | -17.98% |
| Max return, CVaR<=1.5% | 24.06% / 11.08% / 2.17 | 1.49% | 10.44% / 18.44% / 0.57 | 2.66% | -13.94% |
| **CVaR-ratio** | 18.72% / 8.09% / 2.32 | 1.09% | **7.97% / 13.26% / 0.60** | **1.89%** | **-9.64%** |

Takeaways:

- Maximum-return-under-CVaR breached the CVaR budget out-of-sample (2.0% cap -> 3.44% realized; 1.5% cap -> 2.66%). In-sample tail budgets are not future guarantees.
- CVaR-ratio and max-Sharpe behaved identically on this split (same weights on train) and were the most robust on test Sharpe/CVaR/drawdown; min CVaR had lower risk but lower return/Sharpe.
- This is one illustrative split, not a backtest study; do not tune on it. It supports ratio objective plus caps, not a guarantee.

### 4.6 Scalability and timeout implications (measured)

Synthetic fat-tailed returns (Student-t(5) scaled + normal drift), `alpha=0.05`, max-weight cap `max(0.02, 2/N)`, risk cap ~1.15x min CVaR; HiGHS presolve on. "Min CVaR" and "max return under cap" are single LPs; Dinkelbach multiplies by 1-4 iterations on sample (could be more on other data).

| N | T | LP vars | `A_ub` nnz | Matrix build | Min CVaR LP | Max-return LP | Determinism |
|---:|---:|---:|---:|---:|---:|---:|---|
| 12 | 501 | 514 | 7,516 | 0.7 ms | 10.6 ms | 6.4-7.0 ms | exact |
| 100 | 1,000 | 1,101 | 103,001 | 4.3 ms | 158 ms | 85-98 ms | exact |
| 300 | 3,000 | 3,301 | 909,001 | 23.8 ms | 4,735 ms | 4,611-4,678 ms | exact |
| 500 | 5,000 | 5,501 | 2,515,001 | 50.6 ms | 30,935 ms | 6,300-6,353 ms | exact |

- LP time grows faster than linearly in N*T; a 5,000-scenario, 500-asset problem can take seconds per LP, and a multi-iteration Dinkelbach could approach the 45 s budget. Upload/cell limits and a hard solver `time_limit` are mandatory; do not rely on the 45 s platform timeout alone.
- Sample and typical POC inputs (tens of assets, hundreds of rows) solve in milliseconds; the recommended core stack keeps cold imports low.

### 4.7 Advanced / alternative mathematical methods

| Method | Formulation | Pros | Costs / limitations | v2 decision |
|---|---|---|---|---|
| **CVaR95 LP (Rockafellar-Uryasev)** | LP; scenario matrix | Coherent, convex, tail-aware, deterministic, no covariance | Tail depends on alpha/T; historical scenarios; mean estimation error | **Selected risk metric** |
| **CVaR-ratio via Dinkelbach LP** | Sequence of LPs | Tail-risk-adjusted optimum; respects cap; robust OOS; LP-only | Multiple solves; degenerate if CVaR<=0 (fallback) | **Selected objective** |
| Max return under CVaR cap | Single LP | Fastest, simplest; exact cap; uses risk_level | Concentrates; OOS breaches budget | Fallback + configurable mode |
| Min CVaR | Single LP | Most robust tail risk; ignores mean | Ignores risk_level; low return; not "optimal" per client budget | Feasibility check only |
| **CDaR (drawdown)** | LP with cumulative wealth/drawdown variables | Directly controls drawdowns; LP | Path-dependent; requires ordered dates (we validate/sort); more variables; alpha convention | Good future metric; not v2 default |
| **EVaR (entropic)** | Exponential-cone convex program | Coherent, tighter than CVaR; tail-sensitive | Exponential cone solver, more complex tuning/derivatives, less transparent | Future extension |
| **Robust CVaR / DRO** | Worst-case CVaR over Wasserstein/phi-divergence ambiguity set | Addresses estimation error/uncertainty; convex (SOCP/SDP/LP variants) | Choosing ambiguity radius; heavier solver; calibration | Future extension (roadmap) |
| MAD (Konno-Yamazaki) | LP | Simple, no covariance, outlier-robust relative to variance | Symmetric; not coherent; less tail-sensitive | Not selected |
| Semi-variance / Sortino | Convex/SOCP | Downside focus | Covariance/scenario quadratic; not coherent; extra complexity | Not selected |
| VaR optimization | Non-convex generally | Intuitive threshold | Not coherent; non-convex; hard | Not selected (display only) |
| Black-Litterman | QP + views | Blends equilibrium and views | Requires market caps/benchmark/views not in contract | Out of scope |
| Risk parity / HRP | Convex/log-barrier or clustering | Robust allocations, no mean forecast | No scalar risk budget; HRP needs correlation clustering | Out of scope/future |
| Mean shrinkage / robust means | Ledoit-Wolf/Winsorization/shrinkage | Reduces return forecast noise | No covariance needed for CVaR LP; shrinkage of means is a separate calibration choice | Future (document sample-mean caveat) |

**Why not EVaR/robust DRO now:** they add solver complexity and calibration requirements without input support (no confidence/ambiguity parameter in the contract); CVaR LP is already coherent, convex, fast, deterministic, and accepted in industry. Robust CVaR/EVaR/CDaR are natural roadmap items once the POC stabilizes.

---

## 5. Package assessment: production-readiness and footprint

Measured on 2026-12-25 with fresh Python 3.14 venvs. Sizes include the whole venv (`site-packages` dominates); import times are cold-process imports with warm OS page cache; treat as relative guidance. Core baseline: `fastapi`, `uvicorn`, `python-multipart`, `polars`, `numpy`, `scipy`.

| Stack / package | Version tested | Added to core | Total venv | Packages | Cold import time | License | Python 3.14 | Role / verdict |
|---|---|---:|---:|---:|---:|---|---|---|
| **Core stack** | fastapi 0.168.5, uvicorn 0.58.0, python-multipart 0.0.37, polars 2.2.0, numpy 2.5.5, scipy 1.18.1 | baseline | **344 MB** | 19 | fastapi 0.2-0.5 s, uvicorn 0.07 s, multipart 0.04 s, polars 0.12 s, numpy 0.09-0.25 s, scipy 0.11-0.14 s, scipy.optimize 0.33-0.88 s | MIT/BSD/Apache | Yes | **Recommended runtime** |
| CVXPY | 1.10.0 | +275 MB | 619 MB | 33 | ~1.19 s | Apache-2.0 | Yes | Great modeling for prototypes/verification; not needed for LP via SciPy; exclude runtime |
| PyPortfolioOpt | 1.6.0 | +362 MB | 706 MB | 42 | ~2.46 s | MIT | Yes (needed explicit `packaging`) | High-level prototypes; API drift; exclude runtime |
| skfolio | 1.18.4 | +207 MB | 551 MB | 36 | ~3.70 s | BSD-3 | Yes | Modern sklearn-style; cross-check/research only |
| Riskfolio-Lib | 8.0.2 | +856 MB | 1.2 GB | 109 | ~7.94 s | BSD-3 | Yes | Broad analytics; too heavy for small API |
| arch | 9.0.0 | +101 MB | 445 MB | 30 | ~3.76 s | BSD-3 | Yes | GARCH/volatility modeling; out of scope |
| quantstats | 0.0.86 | +194 MB | 538 MB | 49 | ~4.67 s | Apache-2.0 | Yes | Reporting/plots; out of scope |
| highspy (direct HiGHS) | 1.16.1 | not installed separately | - | - | - | MIT | Yes | Direct HiGHS options; SciPy's built-in HiGHS with `time_limit` is sufficient |
| orjson | 3.13.0 | not needed | - | - | - | Apache-2.0/MIT | Yes | Fast JSON; response is tiny; FastAPI default is fine |
| pandas | 3.1.2 | scratch only | - | - | - | BSD-3 | Yes | Research/benchmark only; not runtime |
| statsmodels / empyrical / numba / pyarrow | current | not needed | - | - | - | permissive | Yes | Not required for this endpoint |

- **OSV vulnerability check (2026-12-25):** 0 known advisories for the tested versions of polars 2.2.0, numpy 2.5.5, scipy 1.18.1, cvxpy 1.10.0, fastapi 0.168.5, starlette 1.11.2, python-multipart 0.0.37, pyportfolioopt 1.6.0, skfolio 1.18.4, riskfolio-lib 8.0.2, highspy 1.16.1, clarabel 0.11.1, uvicorn 0.58.0. This is a point-in-time check; CI must rerun it.
- **Production-readiness:** core packages are mature, actively maintained, permissively licensed, ship wheels for Python 3.14, and are pinned via `uv.lock`. Polars 2.2.0 is recent (2026-11-24); pin the exact version and image digest, and rebuild on security updates. HiGHS via SciPy is a well-tested C++ LP solver; SciPy exposes `time_limit` and feasibility statuses. Avoid unknown HiGHS options (`threads` caused status 4).
- **Footprint decision:** keep runtime to the core stack. Each high-level finance package adds 200-856 MB and 1-8 s cold import for functionality already covered by a ~70-line LP builder + SciPy. Use CVXPY/PyPortfolioOpt/Riskfolio/skfolio only in research/verification scripts if needed.
- **Cold-start note:** imports dominate warm solve time (sample LP ~5-10 ms; cold imports ~0.5-1.5 s with page cache; container cold start also includes runtime/image startup). Pre-import modules at container startup; `scipy.optimize` is the heaviest core import (~0.3-0.9 s).

---

## 6. Endpoint guardrails and service design (v2)

### 6.1 Strict file and content security

- **Extension guardrail:** accept only `.csv` suffix (case-insensitive) on the multipart filename; reject missing/other extensions, path separators (`/`, `\`), NUL/control characters with HTTP **415** (4xx) and code `unsupported_file_type`. Do not trust filename beyond this check; never write uploads to a filesystem path derived from it.
- **Content-Type:** multipart part content type cannot be trusted; curl sends `text/csv`, browsers may send `application/vnd.ms-excel` or `application/octet-stream`. Use a permissive allowlist only as a secondary check; extension + strict Polars content validation is the real gate. Reject binary/archive/polyglot content via UTF-8/CSV validation.
- **Size and shape limits (configurable env, proposed defaults):**
  - `MAX_UPLOAD_BYTES = 10 MiB` (sample is ~0.13 MB)
  - `MAX_ASSETS = 500`
  - `MAX_OBSERVATIONS = 10,000`
  - `MAX_CELLS = N*T = 1,000,000` (enforced after header; sample 6,012)
  - `MIN_OBSERVATIONS = 60` (95% CVaR tail has ~3 scenarios; raise to 120+ for production quality)
  - Reject over-limit with 413 (`file_too_large`) or 422 (`limit_exceeded`/`insufficient_data`).
  - Read `UploadFile` in chunks up to `MAX_UPLOAD_BYTES + 1`; do not call unbounded `await file.read()`.
- **No code injection:**
  - Never call `eval`, `exec`, `compile`, `pickle`, `yaml.load`, `subprocess`, `os.system`, or dynamic imports on uploaded or form data.
  - Polars treats content as data; do not use Polars SQL or expression strings from user input; all column expressions are fixed code.
  - Reject control characters/newlines in tickers; cap ticker length (e.g., 128 chars); preserve Unicode letters/digits. JSON serialization escapes keys/values; Pydantic response uses plain finite floats.
  - Never construct shell commands, SQL, file paths, or log format strings from input. Use structured JSON logging with fixed fields; sanitize/omit user strings from logs.
  - Map Polars/Python exceptions to fixed `detail.code`/`message`; Polars errors contain raw cell snippets (observed), so never return or log raw exception text. Do not include submitted return values in errors.
  - CSV formula injection (`=`, `+`, `-`, `@`) is not executed by the server; it matters only if results are exported to spreadsheet software. Note in documentation; do not alter ticker keys silently.
  - Dependency supply chain: lockfile pinning, CI `uv sync --frozen`, OSV/Trivy/image scan, non-root container, no build tools in runtime image, read-only filesystem where supported.
  - Memory/CPU abuse: upload/asset/row/cell limits, bounded solver time, no decompression, no regex on unbounded data, fixed worker/concurrency limits, container memory limits.

### 6.2 45-second timeout -> 5xx

- Document a **45-second hard deadline per request** (measured from when the handler starts; platform upload/network time is controlled by the gateway and must be set above 45 s, e.g., Cloud Run timeout 60 s).
- Implementation plan:
  - `deadline = time.monotonic() + REQUEST_TIMEOUT_S` (45 s; leave a margin, e.g., 40 s solver budget).
  - Parsing is bounded by upload/row/asset limits and is sub-second for allowed inputs; cannot be cancelled mid-Rust-call, but limits prevent long parses.
  - Before each LP (including each Dinkelbach iteration), set `remaining = deadline - time.monotonic() - safety_margin`; if `remaining <= 0`, stop and return **504** `{"detail":{"code":"request_timeout","message":"..."}}`. Pass `options={"time_limit": remaining, "presolve": True}` to HiGHS.
  - Map HiGHS status 1 (time limit/iteration limit) to 504 `request_timeout`; status 2 (infeasible) to 422 domain error; status 3/4 or unexpected to 500 `solver_failure`.
  - Run CPU-bound parse+solve off the event loop (`anyio.to_thread.run_sync` / Starlette threadpool, or a regular `def` route with a deadline check; if using async wrapper, `asyncio.wait_for` guards response timing). HiGHS `time_limit` is what actually stops solver work; the wrapper alone does not kill a thread.
  - Check remaining time between parse and each LP iteration; cap Dinkelbach iterations (e.g., 20) and set `max_iter`/`time_limit`.
  - Return 504 (5xx) before the platform's 60 s timeout cuts the connection; document 504 in README/OpenAPI and include `Retry-After` only if appropriate (POC: omit).
  - Note: if a client hangs while uploading the body, ASGI/server/gateway timeouts govern; document that the 45 s SLA applies to processing after receipt and configure platform timeout accordingly.

### 6.3 Optional API key

- POC: no auth required. Accept optional header `X-API-Key: <value>` (document in OpenAPI; `api_key: str | None = Header(default=None, alias="X-API-Key")`).
- If `API_KEY` env is set (non-empty), compare with `secrets.compare_digest`; missing/mismatched -> 401 `unauthorized`. If unset, accept requests with or without the header; do not fail.
- Never log or echo the key; limit header size at gateway; use HTTPS only. `Authorization: Bearer`/OAuth can be added later at the gateway.

### 6.4 Service flow and architecture (updated for v2)

1. Validate filename extension (`415`) -> bounded `UploadFile.read` (`413`) -> optional API key (`401`) -> `deadline`.
2. Polars strict parse/validate (all-string header/data reads, whitespace strip, blank-return drop, completeness/numeric/date checks, sort, `to_numpy()`); map failures to 422 codes.
3. Validate form limits and feasibility: `N*max_weight >= 1`; compute min CVaR LP; compare with `risk_level`; handle degenerate tail fallback.
4. Build sparse CVaR LP; run Dinkelbach (or fallback max-return LP) with HiGHS `time_limit` = remaining budget; map statuses; 504 on timeout.
5. Post-check with NumPy: `abs(sum(w)-1) <= 1e-6`, `0 <= w <= max_weight + 1e-6`, recomputed RU CVaR <= `risk_level + 1e-6`, finite; clamp tiny negatives; fail closed with 500 if violated.
6. Build response dict with Polars (`pl.DataFrame([w], schema=tickers).to_dicts()[0]`), cast floats, return Pydantic/JSON.
7. Log metadata only: request id, status, N, T, solver status, iterations, duration, error code; no tickers/returns/keys.

Runtime/deployment:

- **Dependencies:** core stack only (`fastapi`, `uvicorn`, `python-multipart`, `polars`, `numpy`, `scipy`); pin via `uv.lock`; Docker `python:3.14-slim` multi-stage, non-root, no dev deps, `uv sync --frozen --no-dev`.
- **Container env:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `POLARS_MAX_THREADS` set to CPU allocation (e.g., 1-2), `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`; expose 8000; Uvicorn worker(s) per CPU; platform request timeout 60 s (>45 s app deadline); memory 512 MiB-1 GiB (measure core stack; ~344 MB venv + runtime), 1-2 vCPU.
- **Endpoints:** `POST /optimize-portfolio`; `GET /health` (liveness), `GET /ready`; OpenAPI `/docs` (document optional `X-API-Key`; disable/restrict docs at gateway in production if desired).
- **Deployment:** Cloud Run primary (HTTPS, scale-to-zero, Artifact Registry, Cloud Logging/Monitoring, timeout 60 s) or Fly.io fallback; GitHub Actions CI: ruff, pyflakes, pytest, image build, deploy + smoke test (health + sample request) with OIDC/no long-lived keys.
- **Observability:** structured JSON logs (no raw data/keys), metrics (latency, 4xx/5xx incl. 504, solver duration, Dinkelbach iterations, infeasible rate, upload size, N/T), alerts on 5xx/timeout rate; trace optional.
- **Pregunta 2 alignment:** edge WAF/rate limit/auth; stateless API replicas; no database (in-memory processing; optional encrypted audit async); CI/CD; IaC; SLOs; scale-to-zero demo / min-instances for production.

---

## 7. Recommendations summary and decisions to confirm

### Recommended v2 design

- **Risk metric:** empirical CVaR at 95% confidence (`alpha=0.05`), daily loss fraction, Rockafellar-Uryasev convention; `risk_level` is the max per-period CVaR95 loss (`0 < risk_level <= 1.0`, decimal). Sample `1.0` is loose.
- **Objective:** maximize expected return / CVaR95 ratio (`rf=0`) subject to `CVaR95 <= risk_level`, `sum(w)=1`, `0 <= w <= max_weight`; solve via Dinkelbach LPs (max ~20 iterations, tolerance `1e-9`) with SciPy HiGHS (`linprog`, sparse, `presolve=True`, `time_limit`).
- **Fallback/edge:** if min achievable CVaR95 <= ~0, use max-return-under-CVaR LP; if min CVaR > risk_level -> 422; max_weight infeasible -> 422; infeasible/timeout statuses mapped as above.
- **I/O:** Polars strict all-string pipeline; no pandas; dict via Polars `to_dicts()[0]`.
- **Guardrails:** `.csv` extension only (415), 10 MiB/500 assets/10k rows/1M cells/60 obs defaults (configurable), no imputation (422), ISO dates unique/sorted, no eval/injection, safe error mapping, optional `X-API-Key`, 45 s deadline -> 504, HiGHS `time_limit`.
- **Runtime:** FastAPI/Uvicorn/python-multipart/Polars/NumPy/SciPy only; exclude CVXPY/PyPortfolioOpt/Riskfolio/skfolio/pandas/arch/quantstats.
- **Deployment:** Docker slim non-root; Cloud Run primary / Fly.io fallback; CI + deploy + smoke tests; structured logs/metrics; documented 45 s timeout and limits.

### Decisions to confirm before revising the design spec

1. **CVaR95 convention/units:** daily loss fraction, empirical RU convention, `alpha=0.05`; or do you want an annualized approximation or a different alpha?
2. **Objective:** CVaR-ratio Dinkelbach (recommended) vs single-LP max return under CVaR cap (faster/simpler) vs min CVaR; confirm.
3. **Guardrail defaults:** 10 MiB, 500 assets, 10k rows, 1M cells, 60 min observations, 45 s deadline, optional `X-API-Key` enforced only if `API_KEY` is set; confirm/tune.
4. **Deployment target:** Cloud Run primary / Fly.io fallback; confirm based on credentials.
5. **Advanced roadmap:** robust CVaR/DRO, EVaR, CDaR, robust mean estimation; confirm priority.

### Implementation follow-up

- The existing design spec (`solution/docs/superpowers/specs/2026-12-25-portfolio-optimization-service-design.md`) reflects v1 (volatility/CVXPY/vol-cap, pandas-free stdlib, 5 MiB, etc.) and must be revised to this v2 research before invoking `writing-plans`. No product code is written until the revised spec is approved.

---

## 8. References

New / v2-specific (DOIs/URLs verified 2026-12-25 where noted):

1. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*. The Journal of Risk, 2(3), 21-41. https://doi.org/10.21314/JOR.2000.038
2. Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). *Coherent Measures of Risk*. Mathematical Finance, 9(3), 203-228. https://doi.org/10.1111/1467-9965.00068
3. Dinkelbach, W. (1967). *On Nonlinear Fractional Programming*. Management Science, 13(7), 492-498. https://doi.org/10.1287/mnsc.13.7.492
4. Ahmadi-Javid, A. (2012). *Entropic Value-at-Risk: A New Coherent Risk Measure*. Journal of Optimization Theory and Applications, 155, 1105-1123; addendum: https://doi.org/10.1007/s10957-012-0014-9 ; portfolio application: https://doi.org/10.1016/j.ejor.2019.02.007
5. Bertsimas, D., & Sim, M. (2004). *The Price of Robustness*. Operations Research, 52(1), 35-53. https://doi.org/10.1287/opre.1030.0065
6. Chekhlov, A., Uryasev, S., & Zabarankin, M. (2005). *Drawdown Measure in Portfolio Optimization*. IJTAF, 8(1), 13-58. https://doi.org/10.1142/S0219024905002767
7. Konno, H., & Yamazaki, H. (1991). *Mean-Absolute Deviation Portfolio Optimization Model and Its Applications to Tokyo Stock Market*. Management Science, 37(5), 519-531. https://doi.org/10.1287/mnsc.37.5.519
8. Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2), 365-411. https://doi.org/10.1016/S0047-259X(03)00096-4
9. Polars documentation: https://docs.pola.rs/ (verified 200); Polars project: https://pola.rs/
10. SciPy `linprog` (HiGHS options, `time_limit`, statuses): https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html
11. HiGHS: https://highs.dev/
12. FastAPI file uploads: https://fastapi.tiangolo.com/tutorial/request-files/
13. OWASP File Upload Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html
14. OWASP CSV Injection: https://owasp.org/www-community/attacks/CSV_Injection
15. OSV vulnerability database: https://osv.dev/ (queried 2026-12-25; 0 advisories for tested versions listed in section 5)
16. PyPI metadata used for versions/licenses: https://pypi.org/ (queried 2026-12-25)

V1 references (metrics, variance/shrinkage, Black-Litterman, HRP, risk parity, etc.) remain in the v1 report and are not repeated here.

---

## Appendix A: Reproduction artifacts (scratch, not committed)

- Scratch scripts under `/tmp/fintual-research/`: `polars_probe.py`, `polars_probe2.py`, `polars_perf.py`, `polars_strict.py`, `thread_perf.py`, `cvar_scipy.py`, `cvar_scale.py`, `cvar_backtest.py`.
- Scratch venvs: `/tmp/v2-research-venv` (core + pandas for benchmarks), `/tmp/fp-core`, `/tmp/fp-cvxpy`, `/tmp/fp-pypfopt`, `/tmp/fp-skfolio`, `/tmp/fp-riskfolio`, `/tmp/fp-arch`, `/tmp/fp-quantstats`.
- All figures are reproducible on the same package versions; solver/LP timings depend on CPU, memory, and dataset distribution.
