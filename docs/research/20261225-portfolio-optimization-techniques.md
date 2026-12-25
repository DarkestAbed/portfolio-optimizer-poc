# Portfolio Optimization Research: Risk Metrics, Python Implementations, and Service Provision

**Date:** 2026-12-25
**Context:** Fintual coding exercise, Pregunta 1 (`20261225-fintual-problem.md`)
**Repository state:** `solution/` exists with Python 3.14.10 (uv), FastAPI, PyTest, ruff, pyflakes. No product code has been written yet. This document is research input for the design spec.
**Verification environment:** CPython 3.14.10 on Linux; scratch venv installed from PyPI on 2026-12-25. All code snippets and benchmark figures below were executed against `returns.csv`; they are historical in-sample illustrations, not investment advice.

---

## 0. Executive summary

1. **The contract leaves the model open.** The endpoint receives a CSV of daily returns, a `risk_level` float, and a `max_weight` float, and must return weights. It does not define the risk metric, its units, the objective, whether weights are long-only, or whether they must sum to 1. We must pin those choices explicitly in the API contract and README.
2. **Dataset shape matters.** `returns.csv` has 12 ETFs, 501 daily return rows (2023-05-16 to 2025-05-14), no partial missing values, and an initial all-empty row that must be ignored. With `max_weight=0.15`, the universe is feasible (`12 * 0.15 = 1.80 >= 1`). With `max_weight=0.05`, it is infeasible (`0.60 < 1`). With long-only full investment, the minimum feasible `max_weight` is `1/N`.
3. **Recommended risk metric for v1: annualized portfolio volatility** (sample standard deviation of daily portfolio returns multiplied by `sqrt(252)`), with `risk_level` expressed as a decimal maximum annualized volatility (`0.15` = 15%, `1.0` = 100%). It is convex in weights, has a closed-form gradient, is intuitive to clients, and admits exact convex optimization. The sample request (`risk_level=1.0`) is a loose cap for this universe.
4. **Recommended optimization criterion: maximum Sharpe ratio subject to a hard volatility budget and per-asset cap**:
   - maximize `(mu^T w - r_f) / sqrt(w^T Sigma w)` with `r_f = 0` (no risk-free rate is supplied),
   - subject to `sum(w) = 1`, `0 <= w_i <= max_weight`, and `sqrt(w^T Sigma w) <= risk_level`.
   - If the risk cap binds, the optimum lies on the risk-budget boundary and coincides with the maximum-expected-return portfolio at that volatility; the Dinkelbach SOCP formulation handles both cases in one algorithm.
   - If constraints are infeasible (for example `N * max_weight < 1` or `risk_level` below the minimum-variance volatility), return HTTP 422 with a machine-readable reason.
5. **Alternative risk metric worth considering: CVaR at 95%** (Rockafellar-Uryasev LP). It is coherent, convex, and captures fat tails, and it is easy to optimize with CVXPY/SciPy. Its units are a daily tail loss (or an explicitly annualized approximation), less intuitive than volatility; the sample `risk_level=1.0` would be almost meaningless. We recommend CVaR as a documented extension, not the v1 contract.
6. **Pure Python is viable for metrics and for a small educational QP, not for production optimization.** All risk/return metrics (variance, volatility, semi-deviation, MAD, historical and parametric VaR/CVaR, beta, drawdown, HHI) are simple stdlib code. A pure-Python projected-gradient minimum-variance optimizer matched CVXPY weights to `1.2e-7` but took about `2.44 s` for 20,000 iterations versus `9.3 ms` for CVXPY/CLARABEL on this 12-asset dataset. Implementing a robust LP/QP/SOCP solver from scratch is not justified.
7. **Recommended production stack:** FastAPI + `python-multipart` for the endpoint; NumPy for returns/covariance; CVXPY + CLARABEL for convex optimization; SciPy as an optional fallback/test cross-check. Avoid pandas in the runtime path (stdlib `csv` is enough for this file). High-level libraries (PyPortfolioOpt, Riskfolio-Lib, skfolio) are useful for research and cross-validation, but add dependency weight and API churn without adding value to this narrow endpoint.
8. **Estimation error is the real risk.** In a single 70/30 chronological split, portfolios calibrated to maximize in-sample return/Sharpe breached their in-sample volatility budgets out-of-sample, while minimum variance held up best on risk. Weight caps and shrinkage (Ledoit-Wolf reduced sample covariance condition number from ~2,269 to ~201) are sensible safeguards. The spec should document that `risk_level` applies to the historical estimate, not to future realized volatility.
9. **Service shape:** stateless single endpoint, no database, synchronous CPU-bound solver in a threadpool, bounded upload size, strict CSV validation, deterministic results, health endpoints, OpenAPI docs, containerized deployment on a managed container platform (Cloud Run / Fly.io / Render/Railway for the exercise URL; ECS Fargate or Cloud Run for production), CI with ruff + pyflakes + pytest, structured logs and basic metrics.

---

## 1. Problem and input analysis

### 1.1 Requirements restated

- HTTP method/endpoint: `POST /optimize-portfolio`.
- Content type: `multipart/form-data`.
- Inputs:
  - `file`: CSV of daily returns, tickers as header columns (matching `returns.csv`), dates as rows.
  - `risk_level` (`float`): maximum allowed risk.
  - `max_weight` (`float`): maximum weight per asset.
- Output (expected JSON):
  ```json
  {
    "optimal_portfolio": {
      "ticker_1": weight_1,
      "ticker_2": weight_2
    }
  }
  ```
- Free choices: risk metric, optimality criterion, optimization model.
- Deliverables: source repository with README explaining the method and why, plus a publicly accessible deployed URL.
- Pregunta 2 asks for a production architecture (components, technologies, justifications); the service design below covers both the deployed exercise and the production path.

### 1.2 `returns.csv` findings (pure-Python and NumPy verified)

- Shape: **12 tickers x 501 daily return observations**.
- Header: first column is unnamed (date index in the row label); remaining 12 columns are tickers:
  `SPY US Equity`, `FTEC US Equity`, `KOMP US Equity`, `QQQM US Equity`, `SOXX US Equity`, `FLCH US Equity`, `VUG US Equity`, `IAUM US Equity`, `FLIN US Equity`, `XLY US Equity`, `BIL US Equity`, `CEMB US Equity`.
- Dates: rows run 2023-05-15 to 2025-05-14; the first row (2023-05-15) is entirely empty and must be dropped. First actual return row is 2023-05-16. There are 502 raw data rows, 501 valid return rows.
- Missing values: **zero** partial-missing rows after dropping the empty row.
- Returns are decimal simple returns (e.g., `-0.00668` = -0.668%), not percentages.

| Ticker | Annualized mean (arithmetic, x252) | Annualized volatility (x sqrt(252)) | Daily min | Daily max |
|---|---:|---:|---:|---:|
| SPY US Equity | 19.10% | 16.53% | -5.85% | 10.50% |
| FTEC US Equity | 26.51% | 25.15% | -7.23% | 13.83% |
| KOMP US Equity | 13.35% | 23.20% | -5.96% | 9.74% |
| QQQM US Equity | 25.43% | 21.20% | -6.11% | 11.74% |
| SOXX US Equity | 27.98% | 37.15% | -10.09% | 18.57% |
| FLCH US Equity | 11.24% | 29.61% | -11.25% | 8.75% |
| VUG US Equity | 26.54% | 20.96% | -6.06% | 11.63% |
| IAUM US Equity | 23.90% | 15.23% | -3.55% | 3.66% |
| FLIN US Equity | 15.25% | 14.64% | -6.21% | 3.88% |
| XLY US Equity | 21.52% | 21.92% | -6.04% | 10.89% |
| BIL US Equity | -0.01% | 1.39% | -0.45% | 0.07% |
| CEMB US Equity | 1.48% | 4.85% | -1.45% | 1.37% |

Equal-weight portfolio diagnostics (pure Python, verified):

- Annualized arithmetic return: **17.69%**; annualized volatility: **15.14%**; Sharpe with `r_f=0`: **1.168**.
- Annualized downside deviation (MAR=0): **10.11%**; daily MAD 0.664% (linear x252 = 167.3%, or x sqrt(252) = 10.54% for scale comparison with volatility).
- Historical 95% daily VaR/CVaR: **1.439% / 2.086%**; parametric normal 95% VaR/CVaR: **1.499% / 1.898%**.
- Beta of FTEC vs SPY: **1.409**. Max drawdown (equal weight, daily rebalanced): **-16.26%**. HHI: 0.0833 (effective N = 12).

Correlation and conditioning:

- Average pairwise correlation: **0.444**.
- Highest correlations: QQQM/VUG 0.987, FTEC/QQQM 0.976, FTEC/VUG 0.968, SPY/VUG 0.957, SPY/QQQM 0.952.
- Lowest correlations involve BIL: FLCH/BIL -0.029, IAUM/BIL -0.032, FLIN/BIL -0.052.
- Sample annual covariance condition number: **2,269** (min eigenvalue 1.71e-4). Ledoit-Wolf shrinkage: **201** (min eigenvalue 1.87e-3). Both are well-defined; shrinkage improves numerical conditioning but did not change the min-variance weights materially in our split (see section 4.4).

Feasibility facts (important for tests and validation):

- Long-only, fully invested, per-asset cap `c`: feasible iff `c >= 1/N`; for `N=12`, `max_weight < 1/12 = 0.08333...` is infeasible. `max_weight=0.15` gives cap headroom `1.80`, feasible; `max_weight=0.05` gives `0.60`, infeasible.
- With `max_weight=0.15`, the minimum-variance portfolio has annualized volatility **9.49%** (weights in section 4.4). Therefore any `risk_level < ~0.0949` is infeasible under that cap (the exact threshold is covariance-dependent and must be computed, not hard-coded).
- Under annualized-volatility semantics, the sample request `risk_level=1.0` is **non-binding** (100% annualized volatility); all caps `0.10`, `0.15`, `0.20`, `0.25`, `1.0` were feasible and produced sensible portfolios. This must be documented because a client could mistake `1.0` for a 1% risk budget.

### 1.3 Implications for implementation

- Small universe (12 assets, 501 days): pure Python is fast enough for metrics, but constrained optimization still benefits from a real convex solver; solver overhead is milliseconds.
- High correlation among US equity ETFs means the covariance matrix is ill-conditioned relative to its size; shrinkage, weight caps, and deterministic solver settings are prudent.
- BIL (T-bill ETF, 1.39% vol) and CEMB (4.85% vol) dominate min-variance portfolios; the 0.15 cap binds on them, which is expected. A client who wants higher return must raise `risk_level` above the minimum-variance threshold; the objective then trades return against risk.
- The first empty row, unnamed first header cell, and decimal return scale are the main CSV parsing edge cases.

---

## 2. Risk metrics: theory, formulas, trade-offs

### 2.1 Notation

- `T` observations, `N` assets.
- `R` is the `T x N` matrix of daily simple returns; row `t` is `r_t` (N-vector).
- `w` is the N-vector of portfolio weights; `r_p = R w` is the portfolio return series.
- `mu = E[r]` (N-vector), `Sigma = Cov(r)` (N x N sample covariance with `ddof=1`).
- Annualization factor `A = 252` trading days; volatility scales by `sqrt(A)`, returns by `A`.
- For tail metrics, `alpha` is the **tail probability** (e.g., `alpha = 0.05` for 95% VaR/CVaR); some libraries call `beta = 0.95` the confidence level (`alpha = 1 - beta`). This naming is a common source of bugs (see section 4.3).

### 2.2 Dispersion and downside metrics

#### Variance and volatility (standard deviation)

- Portfolio variance: `Var_p = w^T Sigma w`; volatility: `sigma_p = sqrt(w^T Sigma w)`.
- Annualized: `sigma_annual = sqrt(252) * sigma_daily`; covariance annualized as `252 * Sigma_daily`.
- Sample covariance: `Sigma = (1/(T-1)) * sum_t (r_t - r_bar)(r_t - r_bar)^T`.
- Markowitz mean-variance uses variance as risk. Volatility is in return units, familiar to clients, and convex in `w` (`Sigma` PSD).
- Limitations: symmetric, penalizes upside and downside equally, assumes second moments are sufficient, and is sensitive to estimation error and outliers. Standard deviation is convex but not a coherent risk measure in general (fails monotonicity; coherent axioms: monotonicity, translation invariance, positive homogeneity, subadditivity).
- Python optimization: QP; pure-Python evaluation trivial; optimizer needs QP/SOCP or a custom projected-gradient solver.

#### Semi-variance, semi-deviation, and Sortino ratio

- Semi-deviation (downside deviation) relative to minimum acceptable return `MAR`:
  `DD = sqrt((1/T) * sum_t min(r_pt - MAR, 0)^2)`; annualize by `sqrt(252)`.
- Semi-variance is `DD^2`; Sortino ratio is `(mean(r_p) - MAR) / DD` (annualized consistently).
- Advantages: only penalizes downside, aligns with client loss aversion; no need for symmetric distribution.
- Limitations: still uses squared deviations, sensitive to tail magnitudes; depends on `MAR` choice; sample-size convention (`1/T` vs `1/(T-1)`) must be pinned; optimizing empirical semi-variance is not a simple QP (can be formulated with auxiliary variables/solver; PyPortfolioOpt `EfficientSemivariance` uses CVXPY).
- Pure Python evaluation: trivial; optimization: dependency needed for reliability.

#### Mean absolute deviation (MAD)

- `MAD = (1/T) * sum_t |r_pt - mean(r_p)|`. Scale by `sqrt(252)` if used alongside volatility (or `252` if annualizing additive return units; document which).
- Konno-Yamazaki (1991) mean-MAD model: minimize MAD subject to a return target; linearizable with auxiliary variables `u_t >= ±(r_t - mu)^T w`, so it becomes an LP.
- Advantages: linear program, less sensitive to squared outliers than variance; no covariance matrix needed (uses scenario matrix directly).
- Limitations: symmetric around the mean; not coherent; less common in client communication; optimization needs LP solver.
- Pure Python evaluation: trivial; optimization: LP (SciPy HiGHS/CVXPY).

#### Drawdown family: maximum drawdown, average drawdown, CDaR

- Wealth index `W_t = prod_{s<=t}(1 + r_ps)`; drawdown series `DD_t = 1 - W_t / max_{s<=t} W_s` (or negative form).
- Maximum drawdown `MDD = max_t DD_t`; average drawdown; Conditional Drawdown-at-Risk (CDaR) is the average of the worst `alpha` fraction of drawdowns (alpha tail probability; some libraries use confidence `beta`).
- Advantages: directly matches investor experience ("peak-to-trough loss"), path-dependent so captures sequence risk; CDaR admits an LP formulation (Chekhlov-Uryasev-Zabarankin 2005).
- Limitations: MDD is non-convex in weights for multi-period problems; CDaR/average drawdown are convex/LP-representable but require scenario variables and careful conventions; sample path dependence; no closed form.
- Pure Python evaluation: easy for a given weight vector; optimization: LP/convex solver (`EfficientCDaR`, skfolio CDaR, Riskfolio CDaR).

### 2.3 Tail-risk metrics

#### Value at Risk (VaR)

- Definition for loss `L = -r_p`: `VaR_alpha = inf{x : P(L <= x) >= 1 - alpha}`; equivalently, for returns, `VaR_alpha = -q_alpha(r_p)` where `q_alpha` is the lower `alpha` quantile.
- Historical VaR: empirical quantile of portfolio returns (linear interpolation or order-statistic convention must be fixed).
- Parametric normal VaR: `VaR_alpha = -(mu_p + z_alpha * sigma_p)`, `z_alpha = Phi^{-1}(alpha)` (for alpha=0.05, `z = -1.64485`).
- Cornish-Fisher VaR: adjusts the normal quantile for skewness `S` and excess kurtosis `K`:
  `z_CF = z + (z^2 - 1) S / 6 + (z^3 - 3z) K / 24 - (2 z^3 - 5 z) S^2 / 36`, then `VaR = -(mu_p + z_CF * sigma_p)`. It is an approximation and can behave poorly for extreme skew/kurtosis.
- Monte Carlo VaR: simulate returns from a fitted model; not needed for this exercise.
- Advantages: intuitive loss threshold; common regulatory language.
- Limitations: **VaR is not coherent** — it can violate subadditivity (diversification can appear to increase VaR), ignores the size of losses beyond the threshold, unstable for small samples/fat tails; optimizing VaR directly is generally non-convex.
- Pure Python: easy to evaluate (sort + quantile; normal via `statistics.NormalDist().inv_cdf`); optimization: not recommended directly.

#### Conditional Value at Risk / Expected Shortfall (CVaR/ES)

- `CVaR_alpha = E[L | L >= VaR_alpha] = -E[r_p | r_p <= q_alpha]` (average loss in the worst `alpha` tail).
- Rockafellar-Uryasev (2000) convex representation:
  `CVaR_alpha(w) = min_t [ t + (1/(alpha*T)) * sum_{i=1}^T max(-r_i^T w - t, 0) ]`
  which linearizes with auxiliary variables `u_i >= -r_i^T w - t`, `u_i >= 0`, and objective `t + (1/(alpha*T)) sum u_i`. This gives an LP in `(w, t, u)` for long-only budgeted portfolios.
- Parametric normal ES: `ES_alpha = -(mu_p - sigma_p * phi(z_alpha) / alpha)` where `phi` is the standard normal pdf (`phi(-1.64485) = 0.10314`); for alpha=0.05 the multiplier is 2.0627.
- Advantages: **coherent** (Artzner et al. 1999), convex, captures tail magnitude, LP-optimizable, works with empirical scenarios without a covariance matrix.
- Limitations: less intuitive units (daily tail loss vs annualized volatility), depends on alpha and sample tail size (with 501 days, alpha=0.05 uses ~25 observations; alpha=0.01 only ~5), does not capture diversification well if tail scenarios are sparse, and annualizing CVaR is not exact (square-root scaling is a rough convention). CVaR at 99% or 95% should be fixed in the contract if chosen.
- Pure Python: evaluation straightforward; optimization requires LP (`scipy.optimize.linprog` or CVXPY/PyPortfolioOpt/Riskfolio/skfolio).
- Verified on equal-weight `returns.csv`: historical CVaR95 daily 2.086%; parametric normal 1.898%. CVXPY LP min-CVaR95 with cap 0.15 produced annualized return 13.68%, volatility 9.53%, daily CVaR 1.240% (see section 4.4).

#### Entropic Value at Risk (EVaR) and others

- EVaR is a coherent, convex upper bound on VaR/CVaR based on the moment-generating function; available in Riskfolio-Lib/skfolio; requires exponential cone/exponential solver, heavier and less standard for a small ETF exercise. Mention as future extension.

### 2.4 Relative/systematic risk metrics

#### Beta

- `beta_i = Cov(r_i, r_m) / Var(r_m)`; portfolio beta `beta_p = sum_i w_i beta_i` (linear in weights for a fixed benchmark).
- CAPM/systematic risk; useful for equity portfolios and factor hedging.
- Limitations: the challenge input has no benchmark; choosing SPY from the CSV makes the result dependent on the universe and creates a different notion of risk than total risk. Beta ignores idiosyncratic risk, so a portfolio of high-beta low-vol assets could have high beta but low total volatility. Not recommended as the sole `risk_level` metric.
- Pure Python: easy; optimization: linear constraint if `beta_p <= risk_level` is chosen (LP/QP).

#### Tracking error / active risk

- `TE = sqrt(Var(r_p - r_b)) * sqrt(252)`; relative to a benchmark. Same benchmark-input issue; not in contract. Mention as extension if the product later accepts a benchmark ticker or weights.

### 2.5 Concentration and diversification diagnostics

- HHI = `sum_i w_i^2`; effective number of assets = `1/HHI`; entropy = `-sum_i w_i ln(w_i) / ln(N)`.
- These are not risk measures in P&L terms; they are useful diagnostics and optional constraints (concentration limits). In this exercise `max_weight` already provides a hard concentration cap.
- Risk parity / equal risk contribution (ERC): choose weights so each asset contributes equally to portfolio volatility: `w_i (Sigma w)_i` equal across assets. It is an allocation rule, not a risk budget cap; requires covariance; can be solved via convex optimization; Maillard et al. (2010). Not selected because `risk_level` is a maximum, not an equal-contribution target.
- Hierarchical Risk Parity (HRP; Lopez de Prado 2016): clustering + recursive bisection; no QP; robust to ill-conditioned covariance; a useful alternative/backup if the client prioritizes robustness. Not selected for v1 because it does not natively consume a numerical `risk_level` budget.

### 2.6 Comparison matrix

| Metric | Convex in w? | Coherent? | Tail-sensitive? | Data needed | Pure-Python eval | Optimizer needed | Main libraries | Fit for this API |
|---|---|---|---|---|---|---|---|---|
| Variance / volatility | Yes | No (standard dev. not coherent in general) | No | Covariance | Trivial | QP/SOCP | NumPy, SciPy, CVXPY, PyPortfolioOpt, Riskfolio, skfolio | **Best v1**; interpretable units and convex |
| Semi-variance / semi-deviation | Convex objective | No | Downside only | Return scenarios | Trivial | Convex solver/CVXPY | PyPortfolioOpt, skfolio | Good alternative if downside focus |
| MAD | Yes (LP) | No | Mild | Return scenarios | Trivial | LP | SciPy, CVXPY, skfolio | Good LP alternative; less familiar units |
| Max drawdown | Non-convex (MDD) | No | Path-dependent | Return path | Trivial | Hard (non-convex) | - | Not as primary |
| CDaR / average drawdown | Yes (LP) | Not in general | Path + tail | Return path | Moderate | LP | PyPortfolioOpt, Riskfolio, skfolio | Good extension |
| VaR (historical/parametric/CF) | Generally non-convex | No (fails subadditivity) | Threshold only | Returns/quantile | Easy | Hard | SciPy stats, custom | Evaluate, do not optimize |
| CVaR / ES | Yes (LP) | Yes | Yes | Returns (empirical) | Easy | LP | SciPy linprog, CVXPY, PyPortfolioOpt, Riskfolio, skfolio | **Best alternative**; tail-risk product |
| Beta | Linear in w | No | No | Returns + benchmark | Easy | LP/QP | NumPy/SciPy | Needs benchmark, not in contract |
| Tracking error | Convex | No | No | Returns + benchmark | Easy | QP | NumPy/SciPy | Needs benchmark, not in contract |
| HHI/entropy | Diagnostic (HHI convex) | N/A | No | Weights | Trivial | QP/LP if constrained | Custom | Diagnostic only |
| Risk parity (ERC) | Convex formulation | N/A | No | Covariance | Harder | Convex solver | Riskfolio, custom | Allocation rule, not max-risk cap |

### 2.7 Risk-level semantics: options and recommendation

The statement says `risk_level` is the "nivel máximo de riesgo permitido" but provides no units. The sample sends `risk_level=1.0`. Options:

1. **Maximum annualized volatility as a decimal** (`0.15` = 15%, `1.0` = 100%). Recommended. Easy to explain, matches Markowitz, sample value is valid though loose. Document units in README/OpenAPI; validate `0 < risk_level <= 10` (or a narrower practical bound such as `<= 2.0`; avoid rejecting legitimate requests silently).
2. Maximum daily volatility decimal (`0.01` = 1% daily; `1.0` = 100% daily). Sample 1.0 is effectively infinite; less intuitive than annualized.
3. Daily CVaR95 loss decimal (`0.02` = 2% expected shortfall on worst 5% days; `1.0` = 100% daily loss). Good if CVaR is chosen; sample 1.0 is loose. Need to state confidence level and daily vs annualized scaling.
4. Normalized 0–1 risk score mapped to an internal frontier point. Flexible for UX, but arbitrary and hard to audit; not appropriate for a raw API without a published mapping.

**Decision for v1:** option 1, annualized volatility in decimal, with `risk_level` enforced as a hard constraint. Document that it is estimated from historical daily returns in the uploaded file and is not a forecast guarantee.

---

## 3. Optimality criteria and portfolio models

### 3.1 Markowitz mean-variance family

- **Global minimum variance (GMV):** `min_w w^T Sigma w` subject to `sum w = 1`, `0 <= w_i <= max_weight`. Does not use expected returns; robust; risk_level is only a feasibility check unless combined with another objective (risk_level does not change the solution if GMV volatility <= risk_level). Verified result: 9.49% annualized volatility on the sample with cap 0.15.
- **Efficient frontier / target risk:** for a given risk budget `sigma_target`, `max_w mu^T w` subject to `w^T Sigma w <= sigma_target^2`, budget, bounds. This is the classic "maximum return for a risk budget" and uses `risk_level` as the budget. Convex (SOCP/QP). On the sample, `risk_level=0.15` produced 21.60% return at 15.00% vol; `risk_level=0.10` produced 15.60% return at 10.00% vol; `risk_level=1.0` is non-binding and produced the unconstrained-under-cap max-return portfolio (24.69% return, 20.00% vol).
- **Maximum Sharpe ratio (tangency):** `max_w (mu^T w - r_f) / sqrt(w^T Sigma w)` subject to budget and bounds. With no risk-free input, use `r_f = 0` or expose it as an optional future parameter (do not silently use BIL unless documented; BIL is an investable asset in the universe). The solution is scale-invariant, diversified relative to max-return, and is the standard "optimal portfolio" in mean-variance. Under a hard risk cap, solve the ratio problem with the cap included; Dinkelbach's algorithm reduces each subproblem to a convex SOCP:
  - Initialize `k` (e.g., Sharpe of equal weight).
  - Solve `max_w (mu - r_f)^T w - k * ||L^T w||_2` subject to `sum w = 1`, `0 <= w <= max_weight`, `||L^T w||_2 <= risk_level`, where `Sigma = L L^T` (Cholesky). Note the transpose: `||L^T w||_2 = sqrt(w^T Sigma w)`; using `L w` is wrong when `L` is not symmetric (a bug caught during research).
  - Update `k = (mu - r_f)^T w / sqrt(w^T Sigma w)`; repeat until `|k_new - k| < 1e-9` (or max iterations). Verified to match PyPortfolioOpt to ~1e-8 on the full sample and to coincide with the max-return boundary solution when the cap binds.
- **Mean-variance utility:** `max_w mu^T w - (lambda/2) w^T Sigma w`; maps risk aversion `lambda` to a frontier point. Not directly usable because the API supplies a risk cap, not risk aversion; could map risk_level to lambda internally, but the mapping is arbitrary.

### 3.2 CVaR models

- **Minimum CVaR:** LP from Rockafellar-Uryasev; does not use expected returns; robust to fat tails. On the sample, min-CVaR95 with cap 0.15 yielded 13.68% return, 9.53% vol, daily CVaR 1.240%.
- **Maximum return subject to CVaR cap:** LP: `max mu^T w` subject to CVaR_alpha(w) <= risk_level, budget, bounds. On the sample with daily CVaR caps: cap 2.0% -> 20.87% return, 14.48% vol; cap 1.5% -> 16.72% return, 10.81% vol.
- **Max return / CVaR ratio** (CVaR-adjusted return) is possible via fractional programming but adds complexity; not needed.
- CVaR is the strongest alternative if the product wants tail-risk language. Its main drawbacks are the less intuitive risk unit and the need to fix alpha and daily/annual convention.

### 3.3 Other approaches (evaluated, not selected for v1)

- **MAD / CDaR / semi-variance:** viable LP/convex alternatives with different downside semantics; higher model risk; all supported by libraries. Not chosen because volatility is simpler to communicate and matches the sample's likely expectation.
- **Risk parity / HRP:** robust allocation rules that do not use expected returns, but do not naturally consume a scalar `risk_level` cap. Could be added as an allocation strategy later; ERC also needs per-asset cap handling.
- **Black-Litterman:** combines market equilibrium returns with investor views; needs market caps/benchmark/views not present in the API; out of scope for v1 (could be a future endpoint with a views payload).
- **Robust optimization:** e.g., uncertainty sets for `mu` or `Sigma` (box/ellipsoidal), minimax return; directly addresses estimation error; more complex; future work.
- **Equal weight (1/N):** strong simple baseline (DeMiguel et al. 2009) and our out-of-sample comparison shows it is not dominated on Sharpe in one split; however, it ignores both `risk_level` and `max_weight` (except that caps might force renormalization) and is not an optimizer. Keep as a test benchmark/fallback.

### 3.4 Estimation of inputs

- `mu_annual = mean(R, axis=0) * 252` (arithmetic), `Sigma_annual = cov(R, rowvar=False, ddof=1) * 252`.
- Historical sample means are noisy; historical covariance is noisy and can be ill-conditioned. Options:
  - sample covariance (transparent, verified, baseline);
  - Ledoit-Wolf shrinkage (verified: condition number 2,269 -> 201; package API note in section 4.3; our split weights were nearly unchanged, but conditioning is materially better);
  - diagonal/constant-correlation shrinkage (simpler custom implementation);
  - geometric returns/compounded returns for return forecasts (slightly different ranking; document convention).
- The challenge is a single-shot optimization; no look-ahead is possible because only the uploaded CSV is used. If the service is later used in production with rolling windows, use only data available at the decision date, and consider shrinkage/robust estimators.
- Risk-free rate: no input. Use `r_f=0` for Sharpe; document it. Do not subtract BIL by default because BIL is an asset in the input universe and would create inconsistencies if it is missing from another CSV.
- Weight constraints: `sum(w)=1` (fully invested), `w_i >= 0` (long-only), `w_i <= max_weight`, and `risk_level` applied to annualized volatility. Clamp tiny negative solver values to 0 and renormalize only after verifying feasibility tolerances; return weights that satisfy constraints within a documented tolerance (e.g., 1e-6).

### 3.5 Feasibility and edge cases

- `N * max_weight < 1 - eps` -> infeasible (422) before solving.
- `risk_level <= 0` or `max_weight <= 0` or `max_weight > 1` -> validation error (422).
- Minimum achievable volatility under the weight bounds: solve the GMV QP first (or rely on solver infeasibility); if `min_vol > risk_level + eps` -> infeasible (422) with a message including the minimum achievable volatility (useful for the client). Note: computing GMV adds one small QP; solver infeasibility status can also be mapped, but explicit precheck gives better errors and deterministic behavior.
- One asset (`N=1`): feasible only if `max_weight >= 1`; output `{ticker: 1.0}`; volatility is that asset's volatility; risk check still applies. Decide whether to allow N=1 or require N>=2; allowing it is trivial and avoids an arbitrary rejection, but tests must cover it.
- Zero variance / all-constant return columns: covariance may be zero; Sharpe ratio denominator `vol < eps`; define fallback (e.g., maximize return under bounds with deterministic tie-break, or return equal-weight feasible allocation after checking constraints). Avoid division by zero; return finite JSON numbers only (reject `NaN`/`Inf` inputs).
- Duplicate ticker names or empty ticker header: reject with 422 (response keys would collide).
- Non-finite entries (`nan`, `inf`, empty cells in a non-empty row, strings): reject with 422 and row/column context (do not leak arbitrary data; keep message concise).
- Too few observations (`T < 2`): reject; covariance with `ddof=1` needs at least 2. At least 3-5 observations recommended; could set a configurable minimum (e.g., 2 for math, 5 for stability). Start with `T >= 2` and document; tests cover T=1 rejection.
- All-empty rows (as in the sample's first row): ignore rows where all return cells are empty; if the entire file has no returns, reject. Preserve date order for diagnostics; optimization does not need dates (assumes rows are already in chronological order).
- CSV orientation: the sample has dates as rows and tickers as columns; the problem says "ticker/fecha" and "header is the ticker". Implement the sample orientation (dates index, tickers columns); optionally detect and support transposed files later, not in v1. Explicitly document in README.

### 3.6 Chosen model (summary)

For v1, assuming the design spec is approved:

- **Risk metric:** annualized historical portfolio volatility, decimal units.
- **Objective:** maximum Sharpe ratio with `r_f=0`, subject to full investment, long-only, `w_i <= max_weight`, and annualized volatility `<= risk_level`.
- **Solver:** CVXPY + CLARABEL with Dinkelbach iterations for the fractional objective; Cholesky SOCP `||L^T w||_2 <= risk_level`; pre-check `N*max_weight >= 1` and minimum-variance feasibility; deterministic tie-breaking; verify final weights by recomputing volatility/return with NumPy and clamping/validating within tolerance.
- **Why not min-variance only:** `risk_level` would be nearly unused and the output would always be the same GMV portfolio regardless of the client's risk budget.
- **Why not max-return under risk cap only:** uses `risk_level` well but concentrates in high historical-mean assets and had worse out-of-sample Sharpe in our split; max-Sharpe is more defensible as "optimal portfolio" while still respecting the cap. When the cap binds, both coincide on the boundary.
- **Why not CVaR v1:** stronger tail semantics but less intuitive units and a more complex contract (alpha/horizon); keep as a documented extension and as a library/benchmark alternative.

---

## 4. Python implementations

### 4.1 Pure Python first (standard library only)

Verified modules used: `csv`, `math`, `statistics` (Python 3.14). No NumPy/pandas needed for evaluation.

```python
"""Pure-stdlib portfolio risk/return metrics (verified on returns.csv)."""
import csv
import math
import statistics


def load_returns(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    tickers = rows[0][1:]
    data, dates = [], []
    for row in rows[1:]:
        if not any(cell != "" for cell in row[1:]):
            continue  # skip the sample's all-empty leading row
        data.append([float(x) for x in row[1:]])
        dates.append(row[0])
    return tickers, dates, data


def mean(xs):
    return sum(xs) / len(xs)


def sample_var(xs):
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def cov(xs, ys):
    mx, my = mean(xs), mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)


def portfolio_vol_annual(assets, weights, periods=252):
    n = len(assets)
    var_d = sum(
        weights[i] * weights[j] * cov(assets[i], assets[j])
        for i in range(n) for j in range(n)
    )
    return math.sqrt(max(var_d, 0.0) * periods)


def sharpe_annual(port_returns, rf_daily=0.0, periods=252):
    excess = [r - rf_daily for r in port_returns]
    sd = math.sqrt(sample_var(excess))
    return (mean(excess) / sd) * math.sqrt(periods) if sd > 0 else 0.0


def semideviation_annual(xs, mar=0.0, periods=252):
    return math.sqrt(sum(min(x - mar, 0.0) ** 2 for x in xs) / len(xs) * periods)


def historical_var_cvar(xs, alpha=0.05):
    s = sorted(xs)
    k = (len(s) - 1) * alpha
    lo, hi = math.floor(k), math.ceil(k)
    q = s[lo] + (s[hi] - s[lo]) * (k - lo)  # linear-interpolated quantile
    tail = [x for x in s if x <= q]
    return -q, -mean(tail) if tail else -q


def parametric_var_cvar(xs, alpha=0.05):
    mu, sd = mean(xs), math.sqrt(sample_var(xs))
    z = statistics.NormalDist().inv_cdf(alpha)
    phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return -(mu + z * sd), -(mu - sd * phi / alpha)


def beta(asset, market):
    return cov(asset, market) / sample_var(market)


def max_drawdown(xs):
    wealth = peak = 1.0
    mdd = 0.0
    for r in xs:
        wealth *= 1.0 + r
        peak = max(peak, wealth)
        mdd = min(mdd, wealth / peak - 1.0)
    return mdd


def hhi(weights):
    return sum(w * w for w in weights)
```

Pure-Python constrained minimum-variance optimizer (educational; verified 9.4879% annualized vol with `max_weight=0.15`, 20,000 projected-gradient iterations, 2.44 s):

```python
def project_capped_simplex(v, cap):
    """Euclidean projection onto {w: sum(w)=1, 0 <= w_i <= cap} by bisection."""
    lo, hi = min(v) - cap, max(v)
    for _ in range(100):
        lam = (lo + hi) / 2
        s = sum(min(max(x - lam, 0.0), cap) for x in v)
        if s > 1.0:
            lo = lam
        else:
            hi = lam
    lam = (lo + hi) / 2
    return [min(max(x - lam, 0.0), cap) for x in v]


def min_variance_pure(assets, cap=0.15, iterations=20_000, tol=1e-11):
    n = len(assets)
    C = [[cov(assets[i], assets[j]) for j in range(n)] for i in range(n)]
    def obj(w):
        return sum(w[i] * C[i][j] * w[j] for i in range(n) for j in range(n))
    def grad(w):
        return [2 * sum(C[i][j] * w[j] for j in range(n)) for i in range(n)]
    x = project_capped_simplex([1 / n] * n, cap)
    step = 1e-4
    for _ in range(iterations):
        g = grad(x)
        cand = project_capped_simplex([x[i] - step * g[i] for i in range(n)], cap)
        if obj(cand) > obj(x):
            step *= 0.5
            continue
        if max(abs(cand[i] - x[i]) for i in range(n)) < tol:
            x = cand
            break
        x = cand
        step *= 1.001
    return x
```

**Pure-Python assessment**

- Metrics: simple, transparent, exact enough for tests/reference calculations. `statistics.NormalDist` supplies the inverse normal CDF without SciPy. Historical quantiles and `ddof` conventions must be pinned in tests.
- Optimization: projected gradient works for min-variance on small N, but step-size tuning, convergence tolerance, performance (`2.44 s` vs `9.3 ms` CVXPY on 12 assets), and lack of a native SOCP/LP solver make it unsuitable for production. A robust active-set/interior-point implementation from scratch is out of scope.
- Performance measured: covariance row computation x100 pure Python 39.8 ms vs NumPy 4.7 ms; full metric suite dominated by the 20k-iteration optimizer, not metric math.
- What pure Python is good for in the final product: CSV reading/validation (stdlib `csv`), deterministic post-checks of returned weights (risk/return recomputation in tests), and independent reference implementations for TDD hand-computed cases.

### 4.2 Dependency-based implementations (verified versions on Python 3.14)

| Package | Version tested | Role | Notes from 2026-12-25 test |
|---|---:|---|---|
| NumPy | 2.5.5 | arrays, covariance, linear algebra, post-checks | Fast, PSD eigendecomposition/Cholesky |
| SciPy | 1.18.1 | `optimize.minimize` (SLSQP), `optimize.linprog` (HiGHS), stats | SLSQP agreed with CVXPY to ~1e-6 or better; HiGHS can solve CVaR LP |
| CVXPY | 1.10.0 | convex QP/SOCP/LP modeling | Solvers installed: CLARABEL 0.11.1, OSQP, SCS, HiGHS via highspy; `prob.status` must be checked |
| pandas | 3.1.2 | research/dataframe convenience | Not needed in runtime; stdlib CSV is sufficient |
| PyPortfolioOpt | 1.6.0 | high-level efficient frontier, CVaR, semivariance, CDaR, shrinkage | Needed `packaging` installed explicitly in a clean venv; API changes noted below |
| Riskfolio-Lib | 8.0.1 | broad risk measures and models | Pulls heavy transitive deps; `assets_stats` signature changed; constraint API broader |
| skfolio | 1.18.4 | sklearn-style estimators, many risk measures/constraints | Modern API; `weights_` + `predict()` in tested version; `portfolio_` attribute was None |

All installed and imported successfully under CPython 3.14.10 in `/tmp/fintual-research-venv`.

#### NumPy (core calculations and post-checks)

```python
import numpy as np

R = df.values                         # T x N daily returns
mu_annual = R.mean(axis=0) * 252
cov_annual = np.cov(R, rowvar=False, ddof=1) * 252
w = np.asarray(weights, dtype=float)
port_ret = R @ w
ann_vol = float(np.sqrt(w @ cov_annual @ w))
ann_ret = float(mu_annual @ w)
hist_cvar95 = -float(np.mean(port_ret[port_ret <= np.quantile(port_ret, 0.05)]))
```

#### SciPy `minimize` (SLSQP) for max return under volatility cap

```python
from scipy.optimize import minimize

res = minimize(
    lambda w: -(mu_annual @ w),
    np.full(n, 1 / n),
    method="SLSQP",
    bounds=[(0, max_weight)] * n,
    constraints=[
        {"type": "eq", "fun": lambda w: w.sum() - 1},
        {"type": "ineq", "fun": lambda w: risk_level**2 - w @ cov_annual @ w},
    ],
    options={"ftol": 1e-12, "maxiter": 1000},
)
```

Verified: SLSQP matched CVXPY for min-variance (max weight diff `5.5e-7`) and for max-return at risk caps 1.0/0.25/0.20/0.15/0.10 (weight diff `1e-10` to `8e-6`). SLSQP is easier to add than CVXPY but can be sensitive to scaling/starting point and does not provide a proof of global optimality; CVXPY is preferred for the convex constraints used here.

#### CVXPY: min variance, max return under volatility budget, CVaR LP

```python
import cvxpy as cp
import numpy as np

n = len(mu_annual); L = np.linalg.cholesky(cov_annual)

# 1) Minimum variance (also used for feasibility pre-check)
w = cp.Variable(n)
prob = cp.Problem(cp.Minimize(cp.quad_form(w, cov_annual)),
                  [cp.sum(w) == 1, w >= 0, w <= max_weight])
prob.solve(solver=cp.CLARABEL)

# 2) Maximum expected return under volatility cap
w = cp.Variable(n)
prob = cp.Problem(cp.Maximize(mu_annual @ w),
                  [cp.sum(w) == 1, w >= 0, w <= max_weight,
                   cp.quad_form(w, cov_annual) <= risk_level**2])
prob.solve(solver=cp.CLARABEL)

# 3) CVaR LP: alpha = tail probability (0.05 for 95% CVaR)
alpha = 0.05
w = cp.Variable(n); t = cp.Variable(); u = cp.Variable(len(R))
cvar = t + cp.sum(u) / (alpha * len(R))
cons = [cp.sum(w) == 1, w >= 0, w <= max_weight,
        u >= -R @ w - t, u >= 0]
cp.Problem(cp.Minimize(cvar), cons).solve(solver=cp.CLARABEL)
# For max return with CVaR cap: add cvar <= cvar_cap and maximize mu_annual @ w
```

#### CVXPY + Dinkelbach: maximum Sharpe ratio with risk cap

```python
def max_sharpe_dinkelbach(mu, cov, max_weight, risk_level,
                          rf=0.0, max_iter=50, tol=1e-9):
    n = len(mu)
    L = np.linalg.cholesky(cov)          # cov = L @ L.T
    excess = mu - rf
    w = cp.Variable(n)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight,
        cp.norm(L.T @ w, 2) <= risk_level,   # sqrt(w^T cov w)
    ]
    x0 = np.full(n, 1.0 / n)
    k = float(excess @ x0 / np.sqrt(x0 @ cov @ x0))
    for _ in range(max_iter):
        prob = cp.Problem(cp.Maximize(excess @ w - k * cp.norm(L.T @ w, 2)),
                          constraints)
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return None, prob.status
        wn = np.clip(np.asarray(w.value).ravel(), 0.0, 1.0)
        vol = float(np.sqrt(wn @ cov @ wn))
        if vol < 1e-12:
            return wn, "zero_volatility"
        k_new = float(excess @ wn / vol)
        if abs(k_new - k) < tol:
            return wn, "optimal"
        k = k_new
    return wn, "max_iter"
```

Verified behavior on the full sample (`max_weight=0.15`):

- With `risk_level=1.0`, the unconstrained-under-cap max-Sharpe solution matches PyPortfolioOpt exactly (returns 15.48%, vol 9.92%, Sharpe 1.560, same weights).
- With `risk_level=0.095` (between GMV 9.49% and unconstrained max-Sharpe 9.92%), the cap binds and the constrained Dinkelbach weights matched the max-return-at-0.095 solution to `1.1e-5` (return 14.24%, vol 9.50%).
- With `risk_level=0.05`, the solver reports `infeasible`; map that to a 422 domain error.

#### PyPortfolioOpt 1.6.0 (prototype/reference)

```python
from pypfopt import EfficientFrontier, EfficientCVaR, risk_models

ef = EfficientFrontier(mu_annual, cov_annual, weight_bounds=(0, 0.15))
ef.max_sharpe(risk_free_rate=0.0)
weights = ef.weights                         # numpy array in ticker order
performance = ef.portfolio_performance(risk_free_rate=0.0)  # (ret, vol, sharpe)

ecv = EfficientCVaR(mu_annual, R, weight_bounds=(0, 0.15), beta=0.95)
ecv.min_cvar()                               # beta = confidence (0.95 -> tail 0.05)
shrink = risk_models.CovarianceShrinkage(df, returns_data=True).ledoit_wolf()
# NOTE: shrink is already annualized; do not multiply by 252 again
```

**Verified API gotchas (1.6.0):**

- `max_sharpe()`, `min_cvar()`, `min_semivariance()`, `min_cdar()` returned an `OrderedDict`-like result; use `ef.weights` to get the NumPy array reliably. Older tutorials unpack tuples; always check the installed version's behavior.
- `EfficientCVaR(beta=...)` takes a **confidence level** (`beta=0.95` means 5% tail), not the tail probability. Passing `beta=0.05` made it optimize the average of the worst 95% and produced misleading weights/performance. Verified corrected result matches CVXPY min-CVaR: weights and 1.240% daily CVaR95.
- `CovarianceShrinkage(...).ledoit_wolf()` returns an **annualized** covariance matrix; multiplying by 252 again made the risk cap falsely infeasible. Condition numbers are unaffected by the constant scaling, but risk-budget constraints are.
- Clean venv import failed with `ModuleNotFoundError: No module named 'packaging'`; installing `packaging` fixed it (metadata omission in that install). This is a reason to prefer direct NumPy/CVXPY dependencies over pulling a high-level library.
- `EfficientFrontier.max_sharpe` has no direct volatility-cap argument; implementing the hard cap requires `efficient_risk`-style constraints or a custom convex model (CVXPY).

#### Riskfolio-Lib 8.0.1

```python
import riskfolio as rp
port = rp.Portfolio(returns=df)
port.assets_stats(method_mu="hist", method_cov="hist")
w = port.optimization(model="Classic", rm="MV", obj="Sharpe", rf=0.0, l=0.0, hist=True)
```

- Broad coverage: MV, CVaR, MAD, CDaR, EVaR, semi-variance, drawdown, etc., plus many models and constraints (`upperCVaR`, `upperdev`, `uppermad`, `upperCDaR`, linear inequality matrices, etc.).
- Tested: MV/CVaR/MAD/CDaR MinRisk and Sharpe ran without errors. Without configuring individual caps, MinRisk concentrated up to ~98% in BIL/cash-like assets; that is expected, not a solver bug.
- 8.0.1 API drift: `Portfolio.assets_stats()` no longer accepts `d` (we had to remove it); `alpha=0.05` is a `Portfolio` constructor parameter; `portfolio_` etc. differ from older tutorials.
- Heavy dependency footprint (pulled vectorbt, statsmodels, schedule, etc. in our scratch env) and a broader constraint API; useful for research/portfolio analytics, overkill for this endpoint.

#### skfolio 1.18.4

```python
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.measures import RiskMeasure

model = MeanRisk(
    objective_function=ObjectiveFunction.MAXIMIZE_RATIO,  # or MINIMIZE_RISK
    risk_measure=RiskMeasure.VARIANCE,                     # or CVAR, ...
    min_weights=0.0,
    max_weights=0.15,
    cvar_beta=0.95,
)
model.fit(df)                 # df: returns DataFrame
weights = model.weights_      # numpy array
portfolio = model.predict(df) # skfolio Portfolio with stats
```

- Tested risk measures: VARIANCE, CVAR, SEMI_VARIANCE, MEAN_ABSOLUTE_DEVIATION; objectives MINIMIZE_RISK, MAXIMIZE_RETURN, MAXIMIZE_RATIO.
- 1.18.4 API: `model.portfolio_` was `None` after `fit`; weights live in `model.weights_`, and `model.predict(df)` returns a `Portfolio` with `annualized_mean`, `annualized_standard_deviation`, `annualized_sharpe_ratio`, `cvar`, etc.
- Supports `max_cvar`, `max_standard_deviation`, etc. constraints in `MeanRisk` (signature verified; max-CVaR runs gave 20.87% return at daily CVaR 2.0% and 16.72% at 1.5%, matching CVXPY).
- Enum names: CVaR is `RiskMeasure.CVAR`; MAD is `RiskMeasure.MEAN_ABSOLUTE_DEVIATION` (there is no `RiskMeasure.MAD`).
- Good modern alternative if we want sklearn-style pipelines, cross-validation, and many risk measures; adds a heavier dependency stack than direct CVXPY for this single endpoint.

### 4.3 Benchmark on `returns.csv` (full sample, in-sample, cap `max_weight=0.15`)

All values are annualized arithmetic return, annualized volatility, Sharpe with `r_f=0`, and daily 95% historical CVaR of the resulting weight vector on the same sample. Weights satisfy `sum=1`, `0 <= w_i <= 0.15`.

| Strategy / model | Ann. return | Ann. vol | Sharpe | CVaR95 daily | Notes |
|---|---:|---:|---:|---:|---|
| Equal weight (baseline) | 17.69% | 15.14% | 1.168 | 2.086% | No optimization |
| Min variance (CVXPY/CLARABEL) | 13.94% | 9.49% | 1.469 | 1.255% | Weights verified against pure Python (diff 1.2e-7) |
| Max Sharpe (PyPortfolioOpt) | 15.48% | 9.92% | 1.560 | 1.351% | Matches Dinkelbach SOCP |
| Max return, vol <= 1.0 | 24.69% | 20.00% | 1.235 | 2.803% | Cap non-binding; max-return-under-cap portfolio has 20% vol |
| Max return, vol <= 0.25 | 24.69% | 20.00% | 1.235 | 2.803% | Same as above |
| Max return, vol <= 0.20 | 24.69% | 20.00% | 1.235 | 2.803% | Boundary exactly at 20% |
| Max return, vol <= 0.15 | 21.60% | 15.00% | 1.440 | 2.075% | Cap binds |
| Max return, vol <= 0.10 | 15.60% | 10.00% | 1.560 | 1.363% | Cap binds; Sharpe ties max-Sharpe |
| Min CVaR95 (CVXPY LP) | 13.68% | 9.53% | 1.435 | 1.240% | Matches PyPortfolioOpt EfficientCVaR(beta=0.95) |
| Max return, daily CVaR95 <= 2.0% | 20.87% | 14.48% | 1.441 | 1.978% | CVXPY and skfolio agree |
| Max return, daily CVaR95 <= 1.5% | 16.72% | 10.81% | 1.546 | 1.482% | CVXPY and skfolio agree |
| Min semi-variance (PyPortfolioOpt) | 13.94% | 9.49% | 1.469 | 1.251% | Similar to GMV on this sample |
| Min CDaR95 (PyPortfolioOpt) | 14.79% | 9.67% | 1.529 | 1.300% | Daily beta=0.95 |
| Min MAD (skfolio) | 14.35% | 9.51% | 1.508 | - | `MEAN_ABSOLUTE_DEVIATION` |

Selected min-variance weights (CVXPY, cap 0.15): SPY 0.1500, VUG 0.0984, FLCH 0.0864, XLY 0.0652, IAUM 0.1500, FLIN 0.1500, BIL 0.1500, CEMB 0.1500; all others ~0. Sum 1.0. The 0.15 cap binds on six assets; this is a cash-heavy, low-volatility portfolio.

Selected max-Sharpe weights (PyPortfolioOpt/Dinkelbach, cap 0.15): SPY 0.15, QQQM 0.10, VUG 0.15, IAUM 0.15, FLIN 0.15, BIL 0.15, CEMB 0.15; all others ~0. This is more diversified toward lower-vol assets than the max-return portfolio.

Feasibility results: `max_weight=0.05` -> infeasible; `risk_level=0.05` with cap 0.15 -> infeasible; `risk_level=0.10` -> feasible (GMV 9.49% < 10%). All solver cross-checks agreed (CVXPY vs SLSQP vs PyPortfolioOpt vs skfolio).

### 4.4 Out-of-sample check (single chronological 70/30 split)

Illustrative only: train 350 observations (2023-05-16 to 2024-10-04), test 151 observations (2024-10-07 to 2025-05-14), parameters estimated on train, weights held over test, cap 0.15, no rebalancing. "Ret/Vol/Sharpe" are annualized; MDD and CVaR are daily test metrics.

| Strategy (trained on first 350 days) | Train ret / vol / Sharpe | Test ret / vol / Sharpe | Test MDD | Test CVaR95 daily |
|---|---|---|---|---:|---:|
| Equal weight | 21.81% / 12.56% / 1.74 | 8.15% / 19.92% / 0.41 | -16.26% | 2.80% |
| Min variance | 17.54% / 7.89% / 2.22 | 7.31% / 12.55% / 0.58 | -8.91% | 1.75% |
| Max Sharpe | 18.72% / 8.09% / 2.32 | 7.97% / 13.26% / 0.60 | -9.64% | 1.89% |
| Max return, vol <= 0.15 | 29.29% / 15.00% / 1.95 | 10.64% / 24.04% / 0.44 | -18.24% | 3.50% |
| Max return, vol <= 1.0 | 29.85% / 16.71% / 1.79 | 8.03% / 27.48% / 0.29 | -22.93% | 3.88% |
| Min variance, Ledoit-Wolf | 17.54% / 7.89% / 2.22 | 7.31% / 12.55% / 0.58 | -8.92% | 1.75% |
| Max Sharpe, Ledoit-Wolf | 18.72% / 8.09% / 2.32 | 7.97% / 13.26% / 0.60 | -9.64% | 1.89% |
| Max return <=0.15, Ledoit-Wolf | 29.39% / 15.10% / 1.95 | 10.59% / 24.15% / 0.44 | -18.32% | 3.52% |

Takeaways:

- In-sample risk budgets are **not** out-of-sample guarantees: the 15% vol-capped max-return portfolio realized 24% vol in the test period. Any service README must state this.
- Min-variance and max-Sharpe were more robust than max-return and equal weight in this split; max-Sharpe had the best test Sharpe (0.60) while staying near min-variance risk (13.26% vs 12.55%). This supports the recommended max-Sharpe objective, with caps and shrinkage as safeguards.
- Ledoit-Wolf shrinkage materially improved covariance conditioning (2,269 -> 201) but did not change weights/performance much here; it is a low-cost robustness option to consider in the spec (either implement shrinkage or document sample covariance).
- One split is not a backtest study; do not tune the model on it. If the product later offers historical validation, use walk-forward/rolling analysis with transaction costs.

### 4.5 Implementation recommendation (Python)

- **Runtime dependencies for the API:** `fastapi`, `uvicorn`, `python-multipart` (required by FastAPI for `Form`/`UploadFile`), `numpy`, `cvxpy` (pulls a solver stack; pin via `uv.lock`). Optional `scipy` only if a SLSQP fallback is desired; CVXPY already uses SciPy/NumPy.
- **Dev dependencies:** `pytest`, `httpx` (FastAPI `TestClient`), `ruff`, `pyflakes` (already present in `solution/`). Optionally `pytest-cov`, `hypothesis` later; not required by the current bootstrap.
- **Avoid in runtime:** pandas (stdlib CSV suffices; pandas adds import time and memory), PyPortfolioOpt/Riskfolio-Lib/skfolio (large transitive dependency trees, API churn, and we need only one convex model). Use them in research/evaluation scripts if desired.
- **Reference implementation for tests:** pure-Python metric functions (section 4.1) can be used in test helpers to independently verify risk/return and constraint satisfaction of solver output; keep them in `tests/` or a small `domain/metrics.py` if they also serve diagnostics. Do not duplicate the optimizer in pure Python for production.
- **Solver configuration:** `CLARABEL`; check `prob.status`; clamp tiny negatives (`abs(w) < 1e-9 -> 0`), renormalize only if needed, then verify `abs(sum(w)-1) <= 1e-6`, `w_i <= max_weight + 1e-6`, and annualized vol `<= risk_level + 1e-6`. Return finite floats. Deterministic solver options; set BLAS threads to 1 in containers (to avoid oversubscription).

---

## 5. Providing the service

### 5.1 API contract (proposed; pinned in the design spec)

- `POST /optimize-portfolio`, `Content-Type: multipart/form-data`.
- Form fields:
  - `file` (required): CSV upload, UTF-8 (accept UTF-8 BOM), max size configurable (default 5 MiB). Rows are dates; first column is date/index; header cells 1..N are tickers; cells are decimal daily returns. Ignore all-empty rows. Reject partial missing cells, non-numeric values, `NaN`/`Inf`, duplicate/blank tickers, `< 1` asset, `< 2` return rows, and files exceeding limits.
  - `risk_level` (required float `Form(...)`): maximum annualized volatility, decimal; require `0 < risk_level <= 10` (document; 1.0 accepted).
  - `max_weight` (required float `Form(...)`): per-asset cap; require `0 < max_weight <= 1`.
- Response `200 OK`:
  ```json
  {"optimal_portfolio": {"SPY US Equity": 0.15, "...": 0.1}}
  ```
  Include every ticker from the CSV in header order, including zeros; floats finite; weights satisfy constraints within tolerance. Do not add undocumented response fields to the top level unless the README/OpenAPI are updated (the exercise expects the `optimal_portfolio` object).
- Error responses:
  - `422 Unprocessable Entity` for validation/domain errors: missing form fields, invalid floats, malformed/empty CSV, insufficient data, duplicate tickers, non-finite values, infeasible constraints (`max_weight * N < 1`, `risk_level` below minimum achievable volatility), solver non-convergence mapped to a domain error if it is input-related, else 500.
  - Structured body for domain errors: `{"detail": {"code": "infeasible_constraints", "message": "..."}}` (FastAPI default validation errors may use its list `detail`; tests should pin the chosen shape and handlers should normalize if needed).
  - `413` for file too large if enforced before parsing (or 422 with code; pick one and document).
  - `500` for unexpected internal errors; log details server-side, never return stack traces or raw input data.
- Other endpoints: `GET /health` (liveness; no dependencies), `GET /ready` (readiness; process can serve), `/docs` and `/openapi.json` (FastAPI-generated; consider disabling or protecting in production).
- Example request (matching the exercise):
  ```bash
  curl -X POST "$SERVICE_URL/optimize-portfolio" \
    -H "Content-Type: multipart/form-data" \
    -F "file=@returns.csv" \
    -F "risk_level=1.0" \
    -F "max_weight=0.15"
  ```
- No authentication is requested by the exercise. For a real product, add API keys/OAuth at the gateway; document as non-goal for the exercise.

### 5.2 Processing pipeline

1. Receive multipart request; enforce file size while reading (bounded read; reject oversized uploads).
2. Decode as UTF-8 (`utf-8-sig`), parse with stdlib `csv`; extract tickers, drop all-empty rows, convert to float arrays; validate count/limits/finiteness.
3. Validate `risk_level` and `max_weight`; check `N * max_weight >= 1`.
4. Build `mu_annual` and `cov_annual` with NumPy; check finite/PSD (eigh or Cholesky; if covariance singular, `psd_wrap`/eigenvalue floor or use solver's handling; document).
5. Solve a GMV feasibility pre-check (optional but gives clear 422 messages); compare `min_vol` to `risk_level`.
6. Solve the constrained max-Sharpe model with Dinkelbach (CVXPY/CLARABEL). Check statuses; map `infeasible` to 422.
7. Clamp/renormalize only within tight tolerance; recompute vol/return/constraints in NumPy as an internal assertion/post-condition.
8. Serialize `{"optimal_portfolio": {ticker: float(weight)}}`; log only metadata (request id, asset count, observation count, solver status, duration, error code), never raw returns.
9. Return 200/4xx/5xx.

For 12 assets/501 rows the solve is a few milliseconds after import; cold start and Python/library imports dominate latency. Request timeout should be bounded (e.g., 30 s at the platform; solver `max_iter` bounded).

### 5.3 Concurrency and runtime behavior

- The solver is CPU-bound and synchronous. In FastAPI, define the endpoint as a regular `def` (Starlette runs it in a worker thread), or use `run_in_threadpool`; do not block the event loop with a long synchronous solve in an `async def` without offloading. Alternatively run multiple Uvicorn workers (one per CPU) behind the platform's load balancer.
- Set BLAS/OpenMP thread env vars to 1 (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) in containers to avoid thread oversubscription when multiple requests/workers run.
- Stateless, deterministic, no database or disk persistence. Same input should return the same weights (solver tolerance permitting); tests assert determinism.
- Bounded request size and asset/row counts prevent memory abuse (e.g., max 10,000 assets, 100,000 rows, or tighter; document in README). 5 MiB CSV is far above the sample (~130 KB).
- Health/readiness: `/health` cheap; platform probe; graceful shutdown.

### 5.4 Service architecture

For this single endpoint, a clean modular monolith is right:

```
solution/
  app/
    main.py              # create_app(), middleware, exception handlers, health routes
    config.py            # settings (max upload bytes, limits, solver settings) from env
    api/routes.py        # POST /optimize-portfolio, GET /health, GET /ready
    api/schemas.py       # Pydantic request/response models
    domain/csv_parser.py # CSV validation -> returns matrix, tickers
    domain/optimizer.py  # covariance/mu, feasibility, Dinkelbach SOCP, post-check
    domain/errors.py     # DomainError hierarchy -> HTTP mapping
  tests/                 # pytest unit/integration tests, fixtures incl. returns.csv copy
  docs/                  # research, design spec, README content
  pyproject.toml, uv.lock, Dockerfile, .dockerignore, .github/workflows/ci.yml
```

- Keep parsing, math/optimization, and HTTP concerns separate so TDD can exercise each unit independently. Inject settings/config into the app factory for tests. Avoid a service layer explosion; this is one use case.
- If the product grows (multiple models, CVaR, batch jobs, auth, rate limiting, persistence, user accounts), split into API service + optimization worker or job queue; v1 does not need it.
- Pregunta 2 production architecture (to expand in the spec):
  - **Edge:** HTTPS, WAF/rate limiting (Cloud Armor / API Gateway / Cloudflare), request/response size limits, API auth (API key/OAuth/JWT) for real clients.
  - **API layer:** stateless container replicas running FastAPI/Uvicorn; autoscaling by CPU/concurrency; rolling deployments; health checks; timeouts.
  - **Compute:** CPU-optimized small instances; NumPy/CVXPY in-process; for large universes or batch rebalancing, offload to a queue/worker pool (Cloud Tasks/PubSub/SQS + workers), not needed for 12-asset synchronous calls.
  - **Data:** no persistent storage for the exercise; for audit/analytics, store request metadata and results in object storage/warehouse asynchronously with encryption and retention policy (never raw client data without consent). No database required.
  - **Orchestration/deployment:** Docker image built in CI (multi-stage, `uv sync --frozen --no-dev`, non-root user), pushed to Artifact Registry/ECR; Cloud Run (managed) or ECS Fargate + ALB (enterprise AWS) or Kubernetes if org standard; Terraform for reproducible infra; GitHub Actions CI/CD with tests, lint, image build, deploy, smoke test.
  - **Observability:** structured JSON logs with request id; metrics (requests, latency p50/p95/p99, 4xx/5xx, solver duration, infeasible rate, payload size); distributed tracing optional (OpenTelemetry); alerts on error rate/latency/availability; dashboards.
  - **CI quality gates:** ruff, pyflakes, pytest; `uv sync --frozen`; Python 3.14; lockfile committed; maybe `pip-audit`/dependency scanning; container scan (Trivy/Grype).
  - **SLOs (proposal):** 99.9% monthly availability; p95 latency < 2 s warm for 12-asset/501-row inputs; 0 unexpected 500s under normal load; timeout 30 s. Measure and tune before promising.
  - **Cost/scale:** scale-to-zero for demo; min instances >=1 for production latency; 0.5-1 vCPU/512 MiB-1 GiB likely enough for this workload (measure image memory with CVXPY/NumPy); autoscale max based on expected QPS.

### 5.5 Deployment options for the exercise URL

| Option | Pros | Cons | Recommendation |
|---|---|---|---|
| Google Cloud Run | Docker-based, HTTPS, scale-to-zero, managed logs/metrics, IAM, simple CI with `gcloud run deploy` | Requires GCP project/billing; cold starts | **Recommended production-ish target**; easy public URL |
| Fly.io | Very fast deploy from Dockerfile, global, public HTTPS, simple CLI | Smaller org footprint; persistent state not needed; check region/latency | **Fastest fallback** for the exercise URL |
| Render / Railway | Simple GitHub deploy, free/quick public URL | Less control/enterprise features; cold starts/limits | Fine for demo |
| AWS ECS Fargate + ALB + ECR | Enterprise-grade, VPC integration, IAM, CloudWatch, autoscaling | More setup (ALB, target groups, ECR, IAM, VPC) | Choose if Fintual/team standard is AWS |
| AWS Lambda | Serverless, pay-per-use | Multipart/binary handling, package size (NumPy/CVXPY), cold start, timeout limits | Not ideal for this stack |
| Kubernetes | Standard if org runs it | Overkill for one stateless service | Only if required by platform standards |

For the coding exercise, the repo should include a tested `Dockerfile` and deployment instructions; pick one platform based on available credentials, deploy, and put the URL in README. For Pregunta 2, present Cloud Run or ECS Fargate plus the surrounding architecture above.

### 5.6 Security, privacy, and operations

- Never execute or `eval` uploaded content; parse CSV strictly. Reject non-finite and oversized inputs. Bound memory/CPU.
- Do not log return matrices or uploaded file content; log metadata and error codes. Do not return internal exception text to clients.
- Container: non-root user, minimal base image (`python:3.14-slim` or distroless/uv image), pinned `uv.lock`, no build tools in final layer, read-only filesystem if platform supports, healthcheck.
- Dependencies: pin via lockfile; CI vulnerability scan; rebuild on CVEs; keep FastAPI/NumPy/CVXPY updated. `python-multipart` is required for form/file uploads.
- CORS: not needed for a server-to-server API; if a browser frontend is added, allow-list origins, do not use `*` in production.
- Rate limiting/auth at the gateway for real clients; the exercise has no auth requirement.
- Privacy: financial data uploaded by clients should be processed in-memory and not persisted; document retention; TLS in transit handled by platform.

---

## 6. Risks, limitations, and open questions

- **Risk-level units are an API contract decision.** We recommend annualized volatility decimal; the sample `1.0` is loose. If a different definition is desired (e.g., daily CVaR loss or a 0-1 risk score), the spec must change before coding; this is the highest-impact open question for the user.
- **Objective ambiguity.** Minimum variance, max Sharpe, and max return under a risk cap are all defensible. We recommend max Sharpe under the cap; it uses `risk_level` as a hard budget, is standard, and had the best out-of-sample Sharpe in our illustrative split. The user should confirm this product choice.
- **Historical estimates != future risk.** Clearly state in README/API that risk is estimated from the uploaded historical window and can be breached out-of-sample. Mention caps and shrinkage; no guarantee.
- **Small-sample tail metrics.** `T=501` gives ~25 observations in the 5% tail; CVaR/VaR estimates are noisy. Volatility is more stable for this dataset size.
- **Correlated universe / ill-conditioning.** 12 ETFs with average correlation 0.444 and condition number ~2,269; sample covariance is usable but shrinkage (Ledoit-Wolf) improves conditioning ~11x; consider adopting shrinkage or at least documenting it. Weight caps strongly stabilize outputs.
- **Solver edge cases.** Singular covariance, zero-variance columns, single asset, all-identical returns, tiny negative weights, solver `optimal_inaccurate`, and infeasibility must have explicit tests and deterministic behavior.
- **CSV format assumptions.** The problem text says "ticker/fecha" but the sample is dates-as-rows/tickers-as-columns; we implement the sample orientation and document it. Transposed CSV support is future work.
- **Production architecture scope.** Pregunta 2 asks for a scalable production proposal; the design spec covers a concrete path, but actual cloud deployment depends on available credentials/platform choice. For the exercise URL, choose the fastest available platform and document how to reproduce the deployment.
- **No code has been written yet.** This research is input to the design spec; per the brainstorming gate and the user's instruction, implementation starts only after the design doc is approved and the plan is written.

---

## 7. References

Primary literature (DOIs verified via Crossref/OpenAlex on 2026-12-25 unless noted):

1. Markowitz, H. (1952). *Portfolio Selection*. The Journal of Finance, 7(1), 77-91. https://doi.org/10.1111/j.1540-6261.1952.tb01525.x
2. Artzner, P., Delbaen, F., Eber, J.-M., & Heath, D. (1999). *Coherent Measures of Risk*. Mathematical Finance, 9(3), 203-228. https://doi.org/10.1111/1467-9965.00068
3. Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*. The Journal of Risk, 2(3), 21-41. https://doi.org/10.21314/JOR.2000.038
4. Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2), 365-411. https://doi.org/10.1016/S0047-259X(03)00096-4
5. Konno, H., & Yamazaki, H. (1991). *Mean-Absolute Deviation Portfolio Optimization Model and Its Applications to Tokyo Stock Market*. Management Science, 37(5), 519-531. https://doi.org/10.1287/mnsc.37.5.519
6. Young, M. R. (1998). *A Minimax Portfolio Selection Rule with Linear Programming Solution*. Management Science, 44(5), 673-683. https://doi.org/10.1287/mnsc.44.5.673
7. Chekhlov, A., Uryasev, S., & Zabarankin, M. (2005). *Drawdown Measure in Portfolio Optimization*. International Journal of Theoretical and Applied Finance, 8(1), 13-58. https://doi.org/10.1142/S0219024905002767
8. Maillard, S., Roncalli, T., & Teïletche, J. (2010). *The Properties of Equally Weighted Risk Contribution Portfolios*. The Journal of Portfolio Management, 36(4), 60-70. https://doi.org/10.3905/jpm.2010.36.4.060
9. DeMiguel, V., Garlappi, L., & Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* Review of Financial Studies, 22(5), 1915-1953. https://doi.org/10.1093/rfs/hhm075
10. Michaud, R. O. (1989). *The Markowitz Optimization Enigma: Is 'Optimized' Optimal?* Financial Analysts Journal, 45(1), 31-42. https://doi.org/10.2469/faj.v45.n1.31
11. Black, F., & Litterman, R. (1992). *Global Portfolio Optimization*. Financial Analysts Journal, 48(5), 28-43. https://doi.org/10.2469/faj.v48.n5.28
12. Lopez de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out of Sample*. The Journal of Portfolio Management, 42(4), 59-69. https://doi.org/10.3905/jpm.2016.42.4.059
13. Sharpe, W. F. (1994). *The Sharpe Ratio*. The Journal of Portfolio Management, 21(1), 49-58. https://doi.org/10.3905/jpm.1994.409501
14. Sortino, F. A., & Price, L. N. (1994). *Performance Measurement in a Downside Risk Framework*. Journal of Investing, 3(3), 59-64. (No DOI verified; standard reference for Sortino ratio.)
15. Cornish, E. A., & Fisher, R. A. (1937). *Moments and Cumulants in the Specification of Distributions*. Revue de l'Institut International de Statistique, 5(4), 307-320. (Cornish-Fisher expansion; standard reference.)
16. Jorion, P. (2007). *Value at Risk: The New Benchmark for Managing Financial Risk* (3rd ed.). McGraw-Hill. (VaR background.)

Documentation and tooling links (HTTP 200 verified on 2026-12-25):

17. PyPortfolioOpt documentation: https://pyportfolioopt.readthedocs.io/en/latest/
18. Riskfolio-Lib documentation: https://riskfolio-lib.readthedocs.io/en/latest/
19. skfolio documentation: https://skfolio.org/
20. CVXPY documentation: https://www.cvxpy.org/
21. SciPy `minimize`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
22. SciPy `linprog` (HiGHS): https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html
23. FastAPI file uploads: https://fastapi.tiangolo.com/tutorial/request-files/ and forms+files: https://fastapi.tiangolo.com/tutorial/request-forms-and-files/
24. Python `statistics` (NormalDist): https://docs.python.org/3/library/statistics.html
25. Python `math` (`sumprod`, etc.): https://docs.python.org/3/library/math.html
26. Google Cloud Run docs: https://cloud.google.com/run/docs
27. Fly.io docs: https://fly.io/docs/
28. GitHub Actions docs: https://docs.github.com/en/actions

---

## Appendix A: Reproduction notes (scratch, not committed)

- Scratch venv used for verification: `/tmp/fintual-research-venv` (CPython 3.14.10); scratch scripts under `/tmp/fintual-research/` (`metrics_pure.py`, `compare.py`, `others.py`, `backtest.py`, `timing.py`).
- Commands verified: `uv venv --python 3.14`, `uv pip install numpy scipy cvxpy pandas pyportfolioopt packaging riskfolio-lib skfolio`; imports printed versions in section 4.2.
- All benchmark numbers come from deterministic solves on `returns.csv`; the backtest split is a single illustrative 70/30 chronological split with no transaction costs or rebalancing. Do not treat these as expected future returns.
