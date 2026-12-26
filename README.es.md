# Optimización de Portafolios - una POC honesta

[English](README.md) | **Español**

Este repo contiene un servicio, construido con FastAPI y Python 3.14, que busca resolver el ejercicio de código presentado por Fintual: la API recibe un CSV de retornos diarios históricos junto con `risk_level` y `max_weight` vía `multipart/form-data`, y devuelve como JSON los pesos óptimos de un portafolio long-only completamente invertido usando un programa lineal de CVaR95 empírico.

![Demo: returns.csv enviado al servicio desplegado, JSON formateado con jq](media/portfolio-demo.gif)

_Demo: `returns.csv` enviado al servicio desplegado y la respuesta JSON formateada con `jq`._

**Servicio desplegado:** [Swagger UI](https://portfolio-optimizer-poc.fly.dev/docs) · [ReDoc](https://portfolio-optimizer-poc.fly.dev/redoc) · `POST https://portfolio-optimizer-poc.fly.dev/optimize-portfolio`

**Enlaces rápidos:** [Documentación API v1](docs/documentation/2026-12-25-api-v1.md) · [Endurecimiento de seguridad](docs/documentation/2026-12-25-security-hardening.md) · [Gobernanza del modelo](docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md) · [Observabilidad y SLOs](docs/operations/2026-12-25-observability-slo.md) · [Licencia](LICENSE.md)

> Nota: la documentación extensa referenciada está en inglés.

---

## Servicio desplegado

Desplegado en Fly.io (región `sjc`, scale-to-zero: la primera solicitud tras un período inactivo puede tardar unos segundos mientras la máquina arranca).

| | URL |
|---|---|
| URL base | `https://portfolio-optimizer-poc.fly.dev` |
| Endpoint | `POST https://portfolio-optimizer-poc.fly.dev/optimize-portfolio` (alias de `/v1/optimize-portfolio`) |
| Swagger UI | <https://portfolio-optimizer-poc.fly.dev/docs> |
| ReDoc | <https://portfolio-optimizer-poc.fly.dev/redoc> |
| OpenAPI | <https://portfolio-optimizer-poc.fly.dev/openapi.json> |
| Health | <https://portfolio-optimizer-poc.fly.dev/health> |

Pruébalo con la solicitud exacta del ejercicio (utilizando `returns.csv`):

```bash
curl -X POST https://portfolio-optimizer-poc.fly.dev/optimize-portfolio \
    -H "Content-Type: multipart/form-data" \
    -F "file=@returns.csv" \
    -F "risk_level=1.0" \
    -F "max_weight=0.15"
```

No se necesita API key para probar; las solicitudes sin `X-API-Key` usan los límites anónimos (60 req/min y 2000/día por IP).

---

## 1. Inicio rápido

### Opción A — Ejecutar localmente con uv (~2 min)

Requisitos: Python 3.14, `uv`, `curl`.

```bash
cd solution
uv sync
export API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

En una segunda terminal:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/docs | head -c 200
curl -sS -X POST http://127.0.0.1:8000/v1/optimize-portfolio \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
```

Debes obtener `200` y un `optimal_portfolio` con 12 tickers cuyos pesos suman 1, cada uno `<= 0.15`.

### Opción B — Docker (~5 min)

```bash
cd solution
docker build -t portfolio-optimizer:local .
docker run --rm -p 8000:8000 \
  -e DOCS_ENABLED=true \
  -e API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]}}' \
  portfolio-optimizer:local
```

Abre `http://localhost:8000/docs` y ejecuta los mismos comandos curl de la Opción A.

### Opción C — Desplegar en Fly.io (~15 min, requiere cuenta)

```bash
cd solution
fly auth login
fly launch --copy-config --no-deploy     # edita nombre/región de la app en fly.toml si es necesario
fly secrets set API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly deploy
fly status
SERVICE_URL="https://<your-app>.fly.dev"   # este proyecto: https://portfolio-optimizer-poc.fly.dev
curl -sS "$SERVICE_URL/health"
curl -sS "$SERVICE_URL/docs" | head -c 200
curl -sS -X POST "$SERVICE_URL/v1/optimize-portfolio" \
  -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
```

`fly.toml` ya define `PORT=8000`, `DOCS_ENABLED=true`, `METRICS_ENABLED=true`, puerto interno 8000, 1 CPU compartida / 1 GiB y scale-to-zero. El timeout de plataforma es 60 s (> deadline de la app de 45 s). Este proyecto está publicado en <https://portfolio-optimizer-poc.fly.dev/docs>.

---

## 2. Método y justificación

- **Métrica de riesgo:** **CVaR95** empírico (Conditional Value-at-Risk, probabilidad de cola `alpha = 0.05`) de los retornos diarios del portafolio, expresado como **fracción de pérdida diaria**. Es coherente, convexo, sensible a colas y no requiere supuestos de covarianza ni normalidad. `risk_level = 0.02` significa que la pérdida promedio en el peor 5% de los escenarios diarios históricos no puede superar el 2% del valor del portafolio por día (no anualizado; `1.0` equivale a no tener límite).
- **Objetivo:** maximizar el **ratio** retorno esperado / CVaR95 (LP fraccional de Dinkelbach, `rf=0`, máximo 20 iteraciones, tolerancia `1e-9`) sujeto a `sum(w)=1`, `0 <= w_i <= max_weight` y `CVaR95(w) <= risk_level`.
- **Solver:** LP de CVaR de Rockafellar-Uryasev + iteraciones Dinkelbach con HiGHS integrado en SciPy (`linprog`, matrices dispersas, `presolve=True`, `time_limit` a partir del deadline de 45 s). Sin CVXPY ni librerías financieras pesadas en runtime.
- **Cadena de fallback (explícita, nunca silenciosa):** LP principal de ratio CVaR -> LP de máximo retorno bajo CVaR (`degenerate_cvar_ratio`, `max_iterations`, `solver_error`) -> semilla de mínimo CVaR (`min_cvar_seed`); cada candidato se verifica de nuevo (finito, suma=1, límites, CVaR95 recalculado); deadline -> 504; infactible -> 422.
- **Por qué:** riesgo de cola coherente sin error de estimación de covarianza, LPs convexos deterministas, asignación ajustada por riesgo de cola, bajo footprint (Polars/NumPy/SciPy) y comportamiento robusto out-of-sample frente a máximo retorno bajo tope.
- **Limitaciones:** el CVaR histórico no es un pronóstico; los retornos esperados son medias muestrales ruidosas; un solo período, long-only, sin costos/impuestos/rotación/riesgo relativo a benchmark. Ficha del modelo (model card) completa: [Gobernanza del modelo](docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md).

### Cómo se comporta `risk_level`

`risk_level` es un **techo, no un objetivo**. El optimizador elige, entre todos los portafolios con `CVaR95 <= risk_level` y cada peso `<= max_weight`, el que tiene el mejor ratio retorno esperado / CVaR95. Esto da tres casos:

1. **Por debajo del riesgo mínimo alcanzable → `422 infeasible_risk_level`.** Ningún portafolio permitido tiene un CVaR95 tan bajo con ese `max_weight`. El campo `context.min_cvar` del error indica el `risk_level` más pequeño que funcionaría.
2. **Entre ese mínimo y el CVaR95 del portafolio de mejor ratio → el techo es activo.** El portafolio devuelto tiene un CVaR95 exactamente igual a `risk_level` (ver el header `X-CVaR95-Achieved`). Bajar `risk_level` desplaza peso hacia activos más defensivos.
3. **Por encima del CVaR95 del portafolio de mejor ratio → el techo no tiene efecto.** Subir más `risk_level` devuelve **el mismo portafolio**. No pasa a una asignación más riesgosa y de mayor retorno, porque el objetivo es el retorno ajustado por riesgo, no el retorno bruto. Por eso `risk_level=1.0` (una pérdida promedio de cola del 100% diario) equivale a "sin techo".

Medido con el `returns.csv` de ejemplo y `max_weight=0.15`:

| `risk_level` | Resultado | CVaR95 logrado |
|---|---|---|
| `1.0`, `0.02`, `0.0132` | Portafolio idéntico: el techo no es activo | 0.01314 |
| `0.013` | El techo es activo: QQQM 0.062 → 0.045, FLCH 0.038 → 0.055 | 0.01300 |
| `0.0128` | Sale QQQM, entra XLY (0.026), FLCH 0.074 | 0.01280 |
| `0.0126` | FLCH 0.109, VUG 0.141 | 0.01260 |
| `0.0125` | `422 infeasible_risk_level`, `min_cvar = 0.012557` | — |

`max_weight` desplaza ambos umbrales. Con `max_weight=1.0` el portafolio de mejor ratio (principalmente BIL e IAUM) tiene un CVaR95 de solo 0.00838, así que cualquier `risk_level >= 0.00838` lo devuelve sin cambios, mientras que `risk_level=0.008` es activo y sigue siendo factible.

**Por qué este diseño:** maximizar el ratio entrega un único óptimo bien definido y eficiente en riesgo, y el techo actúa como límite duro de riesgo sobre él. Si se quisiera que el cliente *consuma* todo su presupuesto de riesgo (que un `risk_level` mayor siempre entregue un portafolio más riesgoso y de mayor retorno esperado), el objetivo pasaría a ser "maximizar el retorno esperado sujeto a `CVaR95 <= risk_level`".

---

## 3. Contrato del CSV

El archivo CSV a probar debe cumplir una serie de características:

- El archivo subido debe terminar en `.csv` (sin distinguir mayúsculas); sin `/`, `\` ni caracteres de control.
- La primera fila es el header: la primera celda etiqueta la columna fecha/índice (puede estar vacía, como en `returns.csv`); cada celda restante es un ticker. Los tickers se recortan, no pueden estar vacíos ni duplicados, y no pueden terminar con el sufijo reservado de deduplicación de Polars `_duplicated_<digits>`.
- Filas de datos: fecha ISO `YYYY-MM-DD` + retornos diarios decimales (p. ej., `-0.00668`). Las filas donde todas las celdas de retorno están vacías/espacios son estructurales y se descartan (p. ej., la fila 2023-05-15 del ejemplo). Cualquier celda faltante parcial, valor no numérico, `NaN`/`Inf`/`-Inf`, fecha inválida/duplicada, fila irregular o UTF-8 inválido devuelve 422 con error personalizado. **Sin imputación.**
- Las fechas son únicas y se ordenan; `T` filas, `N` activos.
- Valores por defecto: mínimo 60 observaciones, máximo 500 activos, máximo 10.000 filas, máximo 1.000.000 celdas; archivo 10 MiB; body ASGI 11 MiB. Overrides de admin acotados por techos duros (5.000 activos / 100.000 filas / 10M celdas / piso mínimo 2).
- Validación/errores completos: [Documentación API v1 §4](docs/documentation/2026-12-25-api-v1.md).

---

## 4. Documentación API v1

**Ruta principal:** `POST /v1/optimize-portfolio` — **Alias legado:** `POST /optimize-portfolio` (obsoleto). Toda respuesta incluye `X-API-Version: v1`.

- **Campos del formulario:** `file` (CSV), `risk_level` (`0 < x <= 1.0`, fracción de pérdida diaria CVaR95; es un techo, no un objetivo, ver [§2](#cómo-se-comporta-risk_level)), `max_weight` (`0 < x <= 1.0`); opcionales solo-admin `min_observations`, `max_assets`, `max_observations`, `max_cells`.
- **Body 200 normal:** `{"optimal_portfolio": {"TICKER": peso, ...}}` (todos los tickers en orden de header, ceros incluidos, floats finitos, sin redondeo).
- **200 con fallback:** mismo body más objeto `fallback` de nivel superior (`used`, `reason`, `objective`, `message`, `achieved_cvar`, `risk_level`); también señalizado en `X-Optimization-Fallback`.
- **Headers:** `X-Request-ID`, `X-API-Version`, `X-Optimization-Objective`, `X-Optimization-Fallback`, `X-CVaR95-Achieved`, headers de rate/quota, headers de seguridad, opcionales `Idempotency-Key`/`Idempotency-Replayed`, `Retry-After` en 429.
- **Idempotencia:** `Idempotency-Key` opcional (1-128 ASCII imprimibles): misma clave+payload reproduce el 200 cacheado con `Idempotency-Replayed: true`; payload distinto -> 409 `idempotency_conflict`; TTL 300 s / 1000 entradas en memoria.
- **Límites:** requests por minuto (60 req/60 s por defecto), cuota diaria (2000/día), throttle global de concurrencia (8), deadline 45 s; códigos 429 `rate_limited`, `quota_exceeded`, `concurrency_limit`; overrides por clave en `API_KEYS_JSON`.
- **Errores:** `{"detail": {"code", "message", "context"}}`; códigos 4xx: `unsupported_file_type`, `file_too_large`, `validation_error`, `invalid_csv`, `incomplete_data`, `invalid_numeric`, `non_finite_value`, `duplicate_ticker`, `blank_ticker`, `invalid_date`, `insufficient_data`, `limit_exceeded`, `infeasible_max_weight`, `infeasible_risk_level`, `invalid_override`, `override_limit_exceeded`, `idempotency_conflict`, `invalid_api_key`, `admin_key_required`; 5xx `request_timeout` (504), `solver_failure`/`internal_error` (500, genérico).
- **Docs interactivas:** `/docs` (Swagger UI), `/redoc`, `/openapi.json` — habilitadas por defecto para esta POC.
- **Otras rutas:** `GET /health`, `GET /ready`, `GET /metrics`.

**Referencia extensa (campos, reglas CSV, esquemas de respuesta, headers, tabla completa de errores, ejemplos curl, semántica del modelo):** [Documentación API v1](docs/documentation/2026-12-25-api-v1.md).

---

## 5. Configuración

No se lee ni se incluye ningún archivo `.env`. Define variables de entorno localmente, con `docker run -e` o con secrets de Fly.io. Por precaución, `.env*` sigue excluido en `.gitignore` y `.dockerignore`.

| Variable | ¿Requerida? | Por defecto | Ejemplo | Propósito |
|---|---|---|---|---|
| `API_KEYS_JSON` | Recomendada (sin ella modo POC abierto) | unset | `{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}` | Claves -> `{id, role, features[, rate_limit_requests, daily_quota_requests]}` |
| `PORT` | No | `8000` | `8000` | Puerto de escucha del contenedor (Fly/Railway/Cloud Run) |
| `DOCS_ENABLED` | No | `true` | `true` | Sirve `/docs`, `/redoc`, `/openapi.json` |
| `METRICS_ENABLED` | No | `true` | `true` | Sirve `/metrics` |
| `DEFAULT_MIN_OBSERVATIONS` | No | `60` | `60` | Mínimo de filas de retorno |
| `DEFAULT_MAX_ASSETS` | No | `500` | `500` | Máximo de tickers |
| `DEFAULT_MAX_OBSERVATIONS` | No | `10000` | `10000` | Máximo de filas |
| `DEFAULT_MAX_CELLS` | No | `1000000` | `1000000` | Máximo `N*T` |
| `HARD_MIN_OBSERVATIONS_FLOOR` | No | `2` | `2` | Piso mínimo para override admin |
| `HARD_MAX_ASSETS` | No | `5000` | `5000` | Techo para override admin |
| `HARD_MAX_OBSERVATIONS` | No | `100000` | `100000` | Techo para override admin |
| `HARD_MAX_CELLS` | No | `10000000` | `10000000` | Techo para override admin |
| `MAX_UPLOAD_BYTES` | No | `10485760` | `10485760` | Límite de archivo (10 MiB) |
| `MAX_BODY_BYTES` | No | `11534336` | `11534336` | Límite de body ASGI (11 MiB) |
| `REQUEST_TIMEOUT_S` | No | `45` | `45` | Deadline de procesamiento |
| `SOLVER_DEADLINE_MARGIN_S` | No | `1.0` | `1.0` | Margen de tiempo del solver |
| `SHUTDOWN_GRACE_S` | No | `10` | `10` | Espera de apagado ordenado para workers activos |
| `RATE_LIMIT_ENABLED` | No | `true` | `true` | Activa token bucket/cuota diaria |
| `RATE_LIMIT_REQUESTS` | No | `60` | `60` | Requests por ventana por sujeto |
| `RATE_LIMIT_WINDOW_S` | No | `60` | `60` | Ventana de rate limit en segundos |
| `DAILY_QUOTA_REQUESTS` | No | `2000` | `2000` | Cuota diaria UTC por sujeto |
| `MAX_CONCURRENT_REQUESTS` | No | `8` | `8` | Throttle global de solicitudes en vuelo |
| `IDEMPOTENCY_TTL_S` | No | `300` | `300` | TTL de caché de idempotencia |
| `IDEMPOTENCY_MAX_ENTRIES` | No | `1000` | `1000` | Capacidad de caché de idempotencia |

Secrets de ejemplo en Fly.io:

```bash
fly secrets set API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly secrets set RATE_LIMIT_REQUESTS=60 DAILY_QUOTA_REQUESTS=2000 MAX_CONCURRENT_REQUESTS=8
```

---

## 6. API keys y overrides de admin

- `X-API-Key` es opcional: sin header -> defaults anónimos; claves configuradas + clave inválida -> `401 invalid_api_key`; sin claves configuradas -> modo POC abierto (header ignorado); las claves nunca se registran ni se devuelven.
- Roles: `user` o `admin`; feature soportada `admin_overrides` (rol admin debe incluirla, el rol user no puede incluirla). Opcionales por clave: `rate_limit_requests` y `daily_quota_requests` enteros positivos.
- La clave admin puede enviar los campos opcionales `min_observations`, `max_assets`, `max_observations`, `max_cells`; se validan contra techos duros y `min_observations <= max_observations`; aplican solo a esa solicitud y nunca se persisten. Overrides de no-admin -> `403 admin_key_required`; una clave inválida se evalúa primero -> 401.
- Ejemplo:

```bash
curl -sS -X POST http://localhost:8000/v1/optimize-portfolio \
  -H "X-API-Key: admin-key-example" \
  -F "file=@../returns.csv" -F "risk_level=0.02" -F "max_weight=0.15" \
  -F "min_observations=10" -F "max_assets=100"
```

---

## 7. Endurecimiento de seguridad aplicado

- Secrets solo por entorno; sin `.env` en repo ni imagen; contenedor no-root; `.dockerignore` excluye `.env*`, tests/harness, docs y VCS.
- Validación estricta de extensión/ruta `.csv`; tamaño máximo de body ASGI antes de parsear multipart; límites de upload/dataset; parser Polars estricto sin imputación; sin eval/exec/pickle/shell/escritura de rutas; payloads de shell/fórmulas/HTML en los tickers son inertes.
- Rate limiting, cuota diaria por clave, throttle de concurrencia, deadline 45 s, `time_limit` de HiGHS, caché de idempotencia acotada, manejo ordenado de workers/leases/shutdown.
- Headers de seguridad (`nosniff`, `DENY`, `no-referrer`, CSP, Permissions-Policy, HSTS en HTTPS), sin banner de servidor, CORS apagado, 5xx genéricos, contextos de error seguros, request IDs.
- Docs/OpenAPI habilitadas por defecto para documentación de despliegue; usa `DOCS_ENABLED=false` o restringe en el edge si es necesario. `/metrics` es público en POC; restringir en edge/red privada.
- Rate limits/idempotencia en memoria son por proceso; producción multi-máquina requiere límites en edge/store compartido; acceso anónimo es solo POC; agrega edge/WAF/auth para producción.

**Referencia extensa de seguridad (modelo de amenazas, controles, riesgos residuales, evidencia de verificación):** [Endurecimiento de seguridad](docs/documentation/2026-12-25-security-hardening.md).

---

## 8. Observabilidad

- `GET /metrics` — texto Prometheus: contadores de requests por método/ruta/estado, histograma de latencia, resultados de optimización por objetivo/fallback, contadores de rate limit/timeouts/replays.
- Logs JSON estructurados: `request_id`, método, ruta, status, duración; detalles de 5xx solo server-side; sin retornos crudos/tickers/claves.
- SLOs: 99.9% disponibilidad, p95 caliente < 2 s, tasa de timeouts < 0.5%, alertas de fallback, error budget; ejemplos de alertas Prometheus y runbook: [Observabilidad y SLOs](docs/operations/2026-12-25-observability-slo.md).
- El header de respuesta `X-Request-ID` correlaciona reportes del cliente con logs.

---

## 9. Desarrollo local

### Requisitos

- Python 3.14 y [`uv`](https://docs.astral.sh/uv/) (`.python-version` fija 3.14; `uv.lock` versionado)
- `curl` y `bash` para smoke tests
- Docker + Docker Compose para contenedor/harness
- Opcional: Fly CLI (`flyctl`) y CLIs de Railway/GCP/AWS/Azure para despliegue

### Configurar el espacio de trabajo

```bash
cd solution
uv sync
export API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

No se necesita ni se lee `.env`. Para overrides locales exporta variables inline; en producción usa secrets de Fly.

### Configuración Docker

```bash
docker build -t portfolio-optimizer:local .
docker run --rm -p 8000:8000 \
  -e PORT=8000 -e DOCS_ENABLED=true -e METRICS_ENABLED=true \
  -e API_KEYS_JSON="$API_KEYS_JSON" \
  portfolio-optimizer:local
```

- Multi-stage `python:3.14-slim`, uid no-root 10001, solo deps runtime, `PORT` configurable; `.dockerignore` excluye `.env*`, tests/harness, docs y VCS.
- Compose local para harness: `tests/automated/compose.yaml` define `api` y `api-limited`; sin `.env` en imagen.

---

## 10. Pruebas

### Tests unitarios

```bash
uv run pytest                      # 109 tests
uv run ruff check .
uv run pyflakes app tests
```

Cubre CSV estricto/clases de error/inyección, matemática CVaR, LP/Dinkelbach/fallback, rutas API v1 + legado, idempotencia, API keys/overrides admin, límites/cuotas/concurrencia, métricas, headers de seguridad, límite body ASGI, manejo de workers/leases/timeouts.

### _Harness_ de pruebas

_Harness_ Bash en [`tests/automated/`](tests/automated/README.md): construye la imagen, provisiona `api` + `api-limited` con Compose, ejecuta checks CURL funcionales/adversariales/idempotencia/límites contra el dataset de retornos, fuzz determinista, estrés, soak y evaluación cyber; guarda reportes/logs para post-mortem.

```bash
bash tests/automated/harness.sh                     # build/compose/run/teardown local completo
bash tests/automated/harness.sh --keep              # deja el stack para post-mortem
HARNESS_USER_API_KEY=... HARNESS_ADMIN_API_KEY=... \
  bash tests/automated/harness.sh --base-url https://portfolio-optimizer-poc.fly.dev
bash tests/automated/postmortem.sh                  # inspecciona la última corrida
```

Salidas: `tests/automated/logs/run-*/{report.md,summary.json,results.tsv,harness.log,responses/,fuzz/,soak/,stress/,logs/}` (ignorado por git). Última corrida local endurecida: **80 PASS, 0 FAIL, 3 WARN**; modo externo verificado: **67 PASS, 0 FAIL, 5 WARN, 9 SKIP**. Ver [harness README](tests/automated/README.md).

---

## 11. Despliegue

La imagen Docker respeta `$PORT` (default 8000), corre no-root, lee solo variables de entorno, sirve `/docs` por defecto y expone `/health`/`/ready`/`/metrics`.

### Fly.io (principal)

Despliegue publicado: <https://portfolio-optimizer-poc.fly.dev/docs> (app `portfolio-optimizer-poc`, región `sjc`). Si el builder remoto Depot rechaza el build (ocurre en cuentas de prueba sin medio de pago), usa `fly deploy --local-only` para construir con Docker local.

```bash
fly auth login
fly launch --copy-config --no-deploy       # define nombre/región únicos en fly.toml
fly secrets set API_KEYS_JSON='{"user-key-example":{"id":"user-1","role":"user","features":[]},"admin-key-example":{"id":"admin-1","role":"admin","features":["admin_overrides"]}}'
fly secrets set RATE_LIMIT_REQUESTS=60 DAILY_QUOTA_REQUESTS=2000 MAX_CONCURRENT_REQUESTS=8
fly deploy
fly status
```

`fly.toml`: puerto interno 8000, `PORT=8000`, `DOCS_ENABLED=true`, `METRICS_ENABLED=true`, 1 CPU compartida / 1 GiB, scale-to-zero, HTTPS. Configura timeout de plataforma/servicio Fly en 60 s (> deadline app 45 s). Restringe `/metrics` en edge si lo deseas.

### Railway

1. Crea un proyecto Railway desde el repo GitHub de `solution` (o `railway up`); Railway construye el `Dockerfile`.
2. Variables: agrega `API_KEYS_JSON` (como secret/variable Railway), `RATE_LIMIT_REQUESTS=60`, `DAILY_QUOTA_REQUESTS=2000`, `MAX_CONCURRENT_REQUESTS=8`, `DOCS_ENABLED=true`, `METRICS_ENABLED=true`.
3. Networking: genera dominio público; Railway inyecta `PORT` — el contenedor escucha en `${PORT:-8000}`. Healthcheck `/health`; timeout de healthcheck consistente con 45 s de procesamiento.
4. Despliega y prueba:
   ```bash
   curl -sS https://<railway-domain>/health
   curl -sS -X POST https://<railway-domain>/v1/optimize-portfolio \
     -F "file=@../returns.csv" -F "risk_level=1.0" -F "max_weight=0.15"
   ```

### GCP / AWS / Azure

- **Google Cloud Run:** construye y sube la imagen a Artifact Registry (`gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/REPO/portfolio-optimizer:latest`) o `gcloud run deploy --source .`; despliega con `--port 8000`/`PORT`, `--timeout 60`, `--memory 1Gi --cpu 1`, `--min-instances 0 --max-instances N`, `--set-env-vars DOCS_ENABLED=true,METRICS_ENABLED=true,RATE_LIMIT_REQUESTS=60,...` y `--set-secrets API_KEYS_JSON=...`; permite no autenticado para POC o usa IAM/IAP.
- **AWS ECS Fargate:** sube la imagen a ECR; task definition (puerto 8000, env/secrets desde Secrets Manager/SSM, 1 vCPU/1 GiB, imagen no-root), servicio ECS tras ALB target group con health check `/health`; ALB idle timeout 60 s; CloudWatch Logs; Application Auto Scaling; guarda `API_KEYS_JSON` en Secrets Manager (no en texto plano).
- **Azure Container Apps:** `az containerapp up --source .` o imagen ACR; ingress target port 8000 / `PORT`, secrets para `API_KEYS_JSON`, env `DOCS_ENABLED=true`, `METRICS_ENABLED=true`, `RATE_LIMIT_REQUESTS=60`, réplicas min/max, probes `/health`, Log Analytics.

Todos los despliegues usan la misma imagen portable; aplica TLS, rate limiting/WAF en edge, gestión de secretos y restringe `/metrics`/docs según política. Despliegue en Fly.io: <https://portfolio-optimizer-poc.fly.dev/docs>.

---

## 12. Documentación

- [Referencia API v1](docs/documentation/2026-12-25-api-v1.md) — endpoints, campos, contrato CSV, respuestas, headers, tabla de errores, ejemplos.
- [Endurecimiento de seguridad](docs/documentation/2026-12-25-security-hardening.md) — modelo de amenazas, controles, riesgos residuales, evidencia.
- [Gobernanza del modelo / model card](docs/model-governance/2026-12-25-cvar-portfolio-model-governance.md) — metodología, evidencia de validación, política de fallback, limitaciones, matriz de aprobación.
- [Observabilidad y SLOs](docs/operations/2026-12-25-observability-slo.md) — métricas, SLOs, reglas de alerta, runbooks.
- [Reporte de investigación v3](docs/research/20261225-portfolio-optimization-techniques-v3.md) ([v2](docs/research/20261225-portfolio-optimization-techniques-v2.md), [v1](docs/research/20261225-portfolio-optimization-techniques.md)) — CVaR/Polars/benchmarks.
- [Especificación de diseño](docs/superpowers/specs/2026-12-25-portfolio-optimization-service-design.md) y [plan de implementación](docs/superpowers/plans/2026-12-25-portfolio-optimization-service.md).
- [Harness de pruebas automatizado](tests/automated/README.md) — fuzz, soak, estrés, cyber, post-mortem.
- [Licencia](LICENSE.md) — MIT + No Capture License (MITNC-1.1).
- [README en inglés](README.md).

---

## 13. Arquitectura de producción sugerida

- **Edge:** HTTPS/TLS (Fly/Railway/cloud), WAF/DDoS, API gateway con OAuth/JWT/API keys, rate limiting de edge y límites de body, `/metrics` y docs restringidos según política, opcional Cloud Armor/CloudFront/API Management.
- **API/orquestación:** contenedores FastAPI/Uvicorn stateless en ≥2 instancias/zonas; un worker thread CPU-bound por request fuera del event loop; throttle global de concurrencia; deadline 45 s con `time_limit` de HiGHS; espera de apagado ordenado; probes `/health` + `/ready`; despliegues rolling/canary con rollback.
- **Estado compartido:** Redis/Upstash (o equivalente) para rate limits distribuidos, cuotas diarias, registros de idempotencia y dedupe entre máquinas; sticky sessions solo como fallback. Los stores en memoria POC son de un solo proceso.
- **Cómputo/modelo:** solver LP in-process para universos de tamaño muestral; aplica límites de activos/filas/celdas; para rebalanceos masivos/batch agrega cola + workers (Cloud Tasks/PubSub/SQS) y object storage para inputs/outputs. Fija versiones de modelo/servicio; aprobación de gobernanza y control de cambios.
- **Datos/privacidad:** sin persistencia para requests síncronos; procesamiento en memoria; sin retornos crudos/claves en logs; auditoría opcional cifrada/retención si se requiere; nunca guardar CSVs subidos sin política/consentimiento.
- **Observabilidad:** scrape Prometheus de `/metrics` desde red privada/sidecar; logs estructurados a Cloud Logging/CloudWatch/Log Analytics; alertas SLO (5xx, latencia p95, timeouts, picos de fallback, rate limiting); dashboards; tracing/request IDs; workflow de artefactos post-mortem.
- **CI/CD/IaC:** GitHub Actions: ruff, pyflakes, pytest, harness/static checks, build Docker, escaneo CVE de dependencias/imagen, SBOM/firma; Terraform/config de plataforma; despliegue staged con smoke tests (`/health`, optimize de ejemplo, docs), rollback automático ante falla.
- **Seguridad:** secret manager + rotación (`fly secrets`, GSM/Secrets Manager), IAM de mínimo privilegio, contenedor no-root/read-only filesystem, imágenes fijadas por digest, network policies, actualizaciones de dependencias, WAF/rate limits en edge, enforcement de API key/OAuth, control de acceso a docs/metrics.
- **Confiabilidad/escalamiento:** SLO 99.9% disponibilidad, p95 caliente < 2 s; autoscaling por CPU/concurrencia; load shedding con 429 bajo saturación; multi-región para uso crítico; fuzz/soak/load/security tests regulares; capacity planning para LP cerca de límites (<45 s).
- **Futuro:** CVaR robusto/DRO, EVaR/CDaR, estimación robusta de medias, riesgo relativo a benchmark, costos de transacción, optimización asíncrona batch, cuentas de usuario/cuotas.

---

## 14. Licencia

Este proyecto está licenciado bajo la **MIT + No Capture License (MITNC-1.1)** — ver [LICENSE.md](LICENSE.md) y <https://github.com/the-shop/mitnc>. Derechos estilo MIT para Partes no Excluidas; **NC significa No Capture, no NonCommercial** — el uso comercial, forks y reventa están permitidos para Partes no Excluidas; ciertos laboratorios de IA que coincidan con la conducta de Parte Excluida pierden la concesión. Lee el texto completo en [LICENSE.md](LICENSE.md).
