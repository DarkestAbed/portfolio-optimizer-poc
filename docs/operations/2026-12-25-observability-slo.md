# Observability and SLO Monitoring — Portfolio Optimization Service

**Date:** 2026-12-25
**Scope:** API v1 (`/v1/optimize-portfolio`, legacy `/optimize-portfolio`), Fly.io deployment target.

## SLIs and SLOs (proposed production targets)

| SLO | SLI | Target | Measurement / source | Alert |
|---|---|---|---|---|
| Availability | Non-5xx responses / all requests | 99.9% monthly | `portfolio_optimize_requests_total{status!~"5.."}` / total | 5xx ratio > 1% for 5 min (page); > 0.1% for 30 min (ticket) |
| Latency (warm) | p95 request duration for valid sample-sized requests | < 2 s | `portfolio_optimize_request_duration_seconds_bucket` | p95 > 2 s for 10 min |
| Timeout rate | 504 responses / requests | < 0.5% | `portfolio_timeouts_total` / `portfolio_optimize_requests_total` | > 0.5% for 10 min |
| Infeasible rate | 422 infeasible_* / requests | Informational (< 5%) | request status/code logs + metrics | Spike > 10% for 15 min |
| Fallback rate | Fallback responses / optimization outcomes | Informational (< 1%) | `portfolio_optimize_outcomes_total{fallback!="none"}` | Any sustained `solver_error`/`min_cvar_seed` > 0 for 10 min |
| Rate limiting | 429 responses / requests | Informational | `portfolio_rate_limited_total` | Sharp increase (abuse) > 20% for 5 min |
| Idempotency replay | Replays / keyed requests | Informational | `portfolio_idempotency_replays_total` | No alert (debugging) |

Error budget: 0.1% monthly downtime (~43 minutes/30 days). Exhaustion policy: freeze non-emergency releases, prioritize reliability fixes, review capacity/model changes.

## Metrics endpoint and names

`GET /metrics` (Prometheus text exposition, `text/plain; version=0.0.4`; enabled by `METRICS_ENABLED=true` default). Restrict at the Fly.io edge/private network in production; it is a public endpoint in the POC.

- `portfolio_optimize_requests_total{method,path,status}` — counter of HTTP requests.
- `portfolio_optimize_request_duration_seconds_bucket/ sum/count{method,path}` — histogram; buckets 0.05..60 s.
- `portfolio_optimize_outcomes_total{objective,fallback}` — optimization outcomes (`cvar_ratio`, `max_return_cvar_cap`, `min_cvar`; fallback reason or `none`).
- `portfolio_rate_limited_total{reason}` — `rate_limited`, `quota_exceeded`, `concurrency_limit`.
- `portfolio_timeouts_total` — 45 s deadline/time-limit events.
- `portfolio_idempotency_replays_total` — idempotent replays served from cache.

Example scrape config (Fly.io machine/private address or sidecar):

```yaml
scrape_configs:
  - job_name: portfolio-optimizer
    metrics_path: /metrics
    static_configs:
      - targets: ["<fly-private-ip>:8000"]
```

Example Prometheus alert rules:

```yaml
- alert: PortfolioHigh5xxRate
  expr: sum(rate(portfolio_optimize_requests_total{status=~"5.."}[5m])) / sum(rate(portfolio_optimize_requests_total[5m])) > 0.01
  for: 5m
  labels: {severity: page}
- alert: PortfolioP95LatencyHigh
  expr: histogram_quantile(0.95, sum(rate(portfolio_optimize_request_duration_seconds_bucket[5m])) by (le)) > 2
  for: 10m
  labels: {severity: ticket}
- alert: PortfolioTimeoutRate
  expr: sum(rate(portfolio_timeouts_total[5m])) / sum(rate(portfolio_optimize_requests_total[5m])) > 0.005
  for: 10m
- alert: PortfolioFallbackSpike
  expr: sum(rate(portfolio_optimize_outcomes_total{fallback!="none",fallback!="degenerate_cvar_ratio"}[10m])) > 0
  for: 10m
```

## Structured logs

JSON line per request: `request_id`, `method`, `path`, `status_code`, `duration_ms`; 5xx errors add `event`, `code`, `detail` (server-side only); shutdown logs `event: shutdown_complete`, `active_workers`. Never log raw returns, tickers, API keys, or authorization headers. Correlate with `X-Request-ID` response header.

Fly.io deployment: ship stdout/stderr to Fly logs (or a log drain/OpenTelemetry collector) and retain per environment policy. Add dashboards for request rate/status, latency heatmap, fallback reasons, rate-limit rejections, timeouts, and container memory/CPU.

## Operational runbook

- **5xx / solver errors:** check `X-Request-ID`, server logs, `portfolio_optimize_outcomes_total`/error code; verify dataset limits and recent dependency/image changes; roll back Fly release if new.
- **Timeouts:** inspect `portfolio_timeouts_total`, dataset size vs limits, HiGHS time limits, CPU/memory contention; consider reducing overrides/limits or scaling Fly machine.
- **Rate limiting/abuse:** inspect `portfolio_rate_limited_total{reason}` and API key IDs in audit logs (never raw keys); adjust key limits (`API_KEYS_JSON` per-key `rate_limit_requests`/`daily_quota_requests`) or Fly edge rate limits; rotate compromised keys via `fly secrets set`.
- **Fallback spike:** check `fallback` reason (`degenerate_cvar_ratio` is expected for positive-only/tail-less datasets; `max_iterations`/`solver_error`/`min_cvar_seed` require investigation).
- **Graceful shutdown/deploy:** `fly deploy` sends SIGTERM; FastAPI lifespan waits up to `SHUTDOWN_GRACE_S` (default 10 s) for active workers; HiGHS `time_limit` and the 45 s deadline bound worker duration; Fly platform timeout should be 60 s. Drain/scale before maintenance when possible.
- **Rollback:** `fly releases` / `fly deploy --image <previous-image>`; config/secrets changes via `fly secrets` are versioned by Fly releases.

## Capacity and resilience notes

- Stateless service; scale horizontally on Fly machines; in-memory rate limiting/idempotency are per-machine, so use Fly edge rate limiting/shared store for multi-machine production.
- Limits: 10 MiB upload, 500 assets, 10,000 rows, 1,000,000 cells, default 60 min observations, 45 s deadline, default 60 req/min, 2000 req/day, 8 concurrent requests (per-key overrides supported; admin overrides bounded).
- Container runs non-root, no `.env` in image (all configuration via Fly secrets/env vars), no server banner, docs/OpenAPI enabled by default for documentation (`DOCS_ENABLED=true`; disable with `false` if required), security headers enabled, ASGI max body size enforced (413).
- POC idempotency TTL 300 s / 1000 entries in memory; production multi-machine requires shared cache (Redis/Upstash) or sticky routing.
