# Model Governance — CVaR95 Portfolio Optimization Service

**Model ID:** cvar95-ratio-lp-v1
**Service version:** API v1 (`/v1/optimize-portfolio`; legacy `/optimize-portfolio`)
**Date:** 2026-12-25
**Owner:** The Darkest Abed (POC owner); production model owner/reviewer to be assigned by Fintual
**Status:** Approved for controlled POC/testing (2026-12-25). Production use requires model-risk, security, and compliance sign-off recorded below.

## 1. Purpose and scope

The service produces long-only, fully invested portfolio weights from an uploaded CSV of historical daily returns, a maximum risk budget (`risk_level`), and a per-asset cap (`max_weight`). It is a single-period quantitative allocation aid, not investment advice, a guarantee of future performance, or an execution/rebalancing system.

## 2. Model definition (frozen for v1)

- **Input:** daily decimal returns `R` with `T` observations and `N` assets; `risk_level` in `(0, 1.0]`; `max_weight` in `(0, 1.0]`.
- **Risk metric:** empirical **CVaR95** (Conditional Value-at-Risk, tail probability `alpha = 0.05`), expressed as a **daily loss fraction**. Rockafellar-Uryasev convention:
  `CVaR_alpha(w) = min_t [ t + (1/(alpha*T)) * sum_i max(-r_i^T w - t, 0) ]`.
  It uses the worst 5% of historical scenarios with fractional boundary weight; it is coherent, convex, and requires no covariance/normality assumption.
- **Objective:** maximize expected return / CVaR95 ratio (Dinkelbach fractional LP, `rf = 0`, max 20 iterations, tolerance `1e-9`) subject to:
  - `sum(w) = 1`, `0 <= w_i <= max_weight`;
  - `CVaR95(w) <= risk_level`.
- **Expected return:** arithmetic mean of daily returns (daily units; ratio is scale-invariant).
- **Solver:** SciPy's built-in HiGHS (`linprog`, sparse matrices, `presolve=True`, `time_limit` from the 45 s request deadline).
- **Determinism:** fixed matrix/column/date ordering, pinned dependencies (`uv.lock`), no randomness; repeated solves verified bit-identical.

### Risk budget semantics (client-facing)

`risk_level = 0.02` means "the average loss in the worst 5% of historical daily scenarios must not exceed 2% of portfolio value per day." It is **not annualized** and is not a volatility number. `risk_level = 1.0` is a 100% daily tail-loss cap and is effectively non-binding. The sample request uses `1.0`, which is valid but loose.

### Fallback policy (explicit, deterministic)

1. Feasibility pre-check: `N * max_weight >= 1` and minimum achievable CVaR95 `<= risk_level`; otherwise HTTP 422.
2. Primary: Dinkelbach CVaR-ratio LP.
3. Fallback A (`max_return_cvar_cap`): single LP maximizing expected return under the CVaR95 budget. Used when the ratio is undefined (minimum achievable CVaR95 `<= 0`, reason `degenerate_cvar_ratio`), when Dinkelbach reaches its iteration cap (`max_iterations`), or on a non-timeout solver error (`solver_error`).
4. Fallback B (`min_cvar`): precomputed minimum-CVaR portfolio (`min_cvar_seed`), used if the max-return fallback is unavailable or fails post-check.
5. Deadline/time-limit always returns HTTP 504; infeasible constraints return 422; post-check failures return 500. Every fallback is signalled in the `fallback` body object and `X-Optimization-Fallback` header; it is never silent.
6. Every returned candidate is independently post-checked (finite, sum=1, bounds, recomputed CVaR95 within `1e-6`).

## 3. Data governance

- Input is processed in memory; no persistence/database; no raw returns or API keys in logs/logs artifacts.
- Required properties: CSV header is the ticker row (`has_header=True`); first header cell is date/index; ISO `YYYY-MM-DD` dates unique; decimal returns; no partial missing values; no NaN/±Inf; no imputation; duplicate/reserved tickers rejected; rows where all returns are empty are dropped (structural blank, e.g., sample's first row); limits: default min 60 observations, max 500 assets, max 10,000 rows, max 1,000,000 cells, 10 MiB upload.
- Admin overrides are allowlisted (`min_observations`, `max_assets`, `max_observations`, `max_cells`), bounded by hard ceilings (5,000 assets; 100,000 observations; 10M cells; floor 2), request-scoped, and never bypass risk/weight validation.

## 4. Validation evidence (summary)

All figures are historical and illustrative; full details are in `docs/research/20261225-portfolio-optimization-techniques-v3.md` and v2.

- **Sample dataset (`returns.csv`):** 12 ETFs, 501 daily returns (2023-05-16..2025-05-14). CVaR-ratio portfolio in-sample: annualized return 14.93%, annualized volatility 9.66%, Sharpe 1.546, empirical CVaR95 1.314%, max weight 0.15. Min-CVaR portfolio: 13.68% return, 9.53% vol, CVaR95 1.256%. Max-return under CVaR95 caps 2.0%/1.5%: 20.87%/16.72% return, with caps binding.
- **Out-of-sample check (single chronological 70/30 split, no rebalancing/costs):** CVaR-ratio matched robust max-Sharpe behavior: test Sharpe 0.60, CVaR95 1.89%, max drawdown -9.64%; max-return-under-CVaR breached its budget out-of-sample (2.0% cap -> 3.44% realized). Treat as a warning about historical risk budgets, not a backtest study.
- **Hardening test suite:** 107+ deterministic tests covering CSV validation (including NaN/Inf, duplicates, dates, injection payloads), LP/CVaR reference math, Dinkelbach/fallback chain, API contract/versioning/errors, idempotency, API keys/admin overrides, rate limits/quotas/concurrency, metrics, security headers, timeout/worker release.
- **External harness (`tests/automated/`):** functional, adversarial, fuzz, stress, soak, and cyber checks; logs stored per run for post-mortem.

## 5. Known limitations and model risk

- Historical CVaR95 is backward-looking; it does not predict future tail risk and can understate regime changes. Out-of-sample risk budgets may be breached.
- Expected returns are naive sample arithmetic means and are noisy; the ratio objective is sensitive to estimation error. Weight caps and fallbacks mitigate but do not eliminate this.
- Daily loss fraction is less familiar to clients than annualized volatility; client education and API docs are required to prevent misinterpretation of `risk_level`.
- Single-period, long-only, fully invested; no shorting, leverage, transaction costs, taxes, turnover, liquidity, or benchmark-relative risk.
- Empirical tail depends on `alpha` and sample size; 95% CVaR with 501 rows uses ~25 scenarios; small histories (<60 observations) are rejected by default.
- In-memory idempotency and rate limiting are per-process (single-worker POC); Fly.io multi-machine/multi-worker deployments require a shared store/gateway policy.
- Not investment advice; no fiduciary suitability assessment.

## 6. Monitoring and controls

- **Metrics (`/metrics`, Prometheus text):** request counts/latency histograms by route/status, optimization outcomes by objective/fallback, rate-limited/quota/concurrency/timeout counters, idempotency replay counters.
- **SLOs and alerting:** see `docs/operations/2026-12-25-observability-slo.md` (availability 99.9%, warm p95 latency < 2 s, 504 rate, error budget, fallback-rate watch, rate-limit spikes).
- **Logs:** structured JSON with request ID, method/path/status/duration; no raw returns or API keys. 5xx errors logged server-side with details hidden from clients.
- **Fallback monitoring:** track `fallback` reason rates (`degenerate_cvar_ratio`, `max_iterations`, `solver_error`, `min_cvar_seed`); investigate any sustained non-zero fallback rate.
- **Security controls:** API keys optional in POC; admin override feature restricted; security headers; docs/OpenAPI enabled by default for documentation (`DOCS_ENABLED=true`; disable with `false` if required); rate limits, daily quotas, global concurrency throttle, ASGI max body size, non-root container, no `.env` in image, no server banner, 45 s deadline, generic 5xx responses.

## 7. Change control and approval

- Any change to risk metric, objective, fallback order, `alpha`, risk-level semantics, solver, or constraints requires: updated research/governance note, tests (TDD), OOS validation, security review, and documented sign-off below.
- Model and parameter versions must be recorded with API releases; pin NumPy/SciPy/Polars via `uv.lock` and container image digest.
- Review cadence: quarterly model review, after material data/regime changes, and after any production incident.

| Role | Name | Decision | Date |
|---|---|---|---|
| POC owner | The Darkest Abed | Approved for controlled POC/testing | 2026-12-25 |
| Model risk reviewer | _Pending Fintual_ | _Pending_ | |
| Security reviewer | _Pending Fintual_ | _Pending_ | |
| Compliance / legal | _Pending Fintual_ | _Pending_ | |

**Production readiness statement:** This document completes the model-governance documentation for the POC. Production use is not approved until the pending reviewers sign off, the Fly.io deployment is live over HTTPS with production secrets, and the observability/SLO controls are verified against the deployed service.
