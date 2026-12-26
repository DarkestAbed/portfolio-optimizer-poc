#!/usr/bin/env bash
# External smoke-test harness for the portfolio optimization service.
# Supports local Docker Compose provisioning or an existing --base-url target.
set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOLUTION_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/compose.yaml"
RUN_ID="run-$(date -u +%Y%m%d-%H%M%S)-$$"
LOG_DIR="${HARNESS_LOG_DIR:-$SCRIPT_DIR/logs/$RUN_ID}"
RESP_DIR="$LOG_DIR/responses"
PAYLOAD_DIR="$LOG_DIR/payloads"
STRESS_DIR="$LOG_DIR/stress"
LOGS_SUBDIR="$LOG_DIR/logs"
RESULTS_TSV="$LOG_DIR/results.tsv"
META_FILE="$LOG_DIR/meta.txt"

EXTERNAL_MODE=0
LOCAL_MODE=1
KEEP_RUNNING=0
NO_BUILD=0
BASE_URL=""
LIMITED_URL=""
PROJECT_NAME="${HARNESS_PROJECT:-portfolio-harness}"
IMAGE="${HARNESS_IMAGE:-portfolio-optimizer:harness}"
HARNESS_PORT="${HARNESS_PORT:-18080}"
HARNESS_LIMITED_PORT="${HARNESS_LIMITED_PORT:-18082}"
CURL_TIMEOUT="${CURL_TIMEOUT:-55}"
STRESS_REQUESTS="${STRESS_REQUESTS:-24}"
STRESS_CONCURRENCY="${STRESS_CONCURRENCY:-6}"
SOAK_DURATION_S="${SOAK_DURATION_S:-8}"
SOAK_CONCURRENCY="${SOAK_CONCURRENCY:-4}"
FUZZ_CASES="${FUZZ_CASES:-24}"
CSV=""
USER_KEY="${HARNESS_USER_API_KEY:-}"
ADMIN_KEY="${HARNESS_ADMIN_API_KEY:-}"
RL_KEY="${HARNESS_RATE_LIMIT_KEY:-harness-rl-key}"
QUOTA_KEY="${HARNESS_QUOTA_KEY:-harness-quota-key}"
CONC_KEY="${HARNESS_CONCURRENCY_KEY:-harness-conc-key}"
AUTH_AVAILABLE=0
RATE_LIMIT_VERIFIED=0

usage() {
  cat <<'EOF'
Usage: harness.sh [--base-url URL] [--keep] [--no-build] [--help]

Modes:
  (default)            Build the Docker image, provision tests/automated/compose.yaml,
                       run tests against it, then tear it down.
  --base-url URL       Test an existing external target instead (skip build/compose).

Options:
  --keep               Leave the Compose stack running for post-mortem inspection.
  --no-build           Reuse the existing image instead of rebuilding.
  --help               Show this help.

Environment overrides:
  HARNESS_PORT         Host port mapped by Compose for api (default 18080)
  HARNESS_LIMITED_PORT Host port mapped by Compose for api-limited (default 18082)
  HARNESS_IMAGE        Image tag (default portfolio-optimizer:harness)
  RESULTS_CSV          Dataset CSV (default ../returns.csv if present, else tests/fixtures/returns.csv)
  HARNESS_USER_API_KEY / HARNESS_ADMIN_API_KEY  Keys for auth/adversarial tests
                       (local mode defaults to harness demo keys; external mode requires env keys)
  STRESS_REQUESTS      Number of stress requests (default 24)
  STRESS_CONCURRENCY   Parallel stress clients (default 6)
  SOAK_DURATION_S      Soak duration seconds (default 8; 0 skips)
  SOAK_CONCURRENCY     Soak workers (default 4)
  FUZZ_CASES           Number of fuzz payloads (default 24)
  CURL_TIMEOUT         Per-request curl timeout seconds (default 55)

Artifacts: tests/automated/logs/<run-id>/{report.md,summary.json,results.tsv,harness.log,responses/,payloads/,stress/,logs/}
Post-mortem: bash tests/automated/postmortem.sh <log-dir>
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-url)
      [[ $# -ge 2 ]] || { echo "Missing value for --base-url" >&2; exit 2; }
      EXTERNAL_MODE=1
      LOCAL_MODE=0
      BASE_URL="${2%/}"
      shift 2
      ;;
    --keep) KEEP_RUNNING=1; shift ;;
    --no-build) NO_BUILD=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

mkdir -p "$RESP_DIR" "$PAYLOAD_DIR" "$STRESS_DIR/raw" "$LOGS_SUBDIR" "$LOG_DIR/tmp"
: > "$RESULTS_TSV"
exec > >(tee -a "$LOG_DIR/harness.log") 2>&1

PASS=0
FAIL=0
WARN=0
SKIP=0

record() {
  local status="$1" id="$2" category="$3" name="$4" detail="${5:-}"
  local clean_detail="${detail//$'\n'/ }"
  clean_detail="${clean_detail//$'\t'/ }"
  clean_detail="${clean_detail//$'\r'/ }"
  printf '%s\t%s\t%s\t%s\t%s\n' "$status" "$id" "$category" "$name" "$clean_detail" >> "$RESULTS_TSV"
  case "$status" in
    PASS) PASS=$((PASS + 1)) ;;
    FAIL) FAIL=$((FAIL + 1)) ;;
    WARN) WARN=$((WARN + 1)) ;;
    SKIP) SKIP=$((SKIP + 1)) ;;
  esac
  printf '%-4s [%-10s] %-24s %s%s\n' "$status" "$category" "$id" "$name" "${clean_detail:+ — $clean_detail}"
}

write_meta() {
  local mode_name="local"
  [[ $LOCAL_MODE -eq 0 ]] && mode_name="external"
  cat > "$META_FILE" <<EOF
mode=$mode_name
base_url=$BASE_URL
limited_url=$LIMITED_URL
image=$IMAGE
dataset=$CSV
project=$PROJECT_NAME
compose_file=$COMPOSE_FILE
stress_requests=$STRESS_REQUESTS
stress_concurrency=$STRESS_CONCURRENCY
soak_duration_s=$SOAK_DURATION_S
soak_concurrency=$SOAK_CONCURRENCY
fuzz_cases=$FUZZ_CASES
auth_keys_available=$AUTH_AVAILABLE
started_utc=$(date -u +%FT%TZ)
EOF
}

compose() {
  HARNESS_IMAGE="$IMAGE" HARNESS_PORT="$HARNESS_PORT" \
    docker compose -f "$COMPOSE_FILE" -p "$PROJECT_NAME" "$@"
}

collect_logs() {
  if [[ $LOCAL_MODE -eq 1 ]]; then
    compose logs --no-color > "$LOGS_SUBDIR/api.log" 2>&1 || true
    compose ps > "$LOGS_SUBDIR/compose-ps.log" 2>&1 || true
    local svc cid
    for svc in api api-limited; do
      cid="$(compose ps -q "$svc" 2>/dev/null | head -n 1 || true)"
      [[ -n "$cid" ]] || continue
      docker inspect "$cid" 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    if isinstance(d, list) and d:
        d = d[0]
    cfg = d.get("Config", {}) or {}
    state = d.get("State", {}) or {}
    host = d.get("HostConfig", {}) or {}
    net = d.get("NetworkSettings", {}) or {}
    safe = {
        "Id": d.get("Id"),
        "Created": d.get("Created"),
        "State": {"Status": state.get("Status"), "Running": state.get("Running"), "ExitCode": state.get("ExitCode")},
        "Config": {"User": cfg.get("User"), "Image": cfg.get("Image"), "Cmd": cfg.get("Cmd"), "ExposedPorts": cfg.get("ExposedPorts")},
        "HostConfig": {"Memory": host.get("Memory"), "NetworkMode": host.get("NetworkMode"), "ReadonlyRootfs": host.get("ReadonlyRootfs")},
        "NetworkSettings": {"Ports": net.get("Ports")},
    }
    print(json.dumps(safe, indent=2))
except Exception as exc:
    print(json.dumps({"error": str(exc)}))
' > "$LOGS_SUBDIR/container-inspect-${svc}.json" 2>/dev/null || true
    done
  fi
}

cleanup() {
  local rc=$?
  trap - EXIT
  set +e
  collect_logs
  if [[ $LOCAL_MODE -eq 1 ]]; then
    if [[ $KEEP_RUNNING -eq 1 ]]; then
      echo "Keeping Compose stack running (project: $PROJECT_NAME, port: $HARNESS_PORT)"
    else
      compose down --remove-orphans > "$LOGS_SUBDIR/compose-down.log" 2>&1 || true
    fi
  fi
  python3 "$SCRIPT_DIR/lib/report.py" "$LOG_DIR" > "$LOGS_SUBDIR/report-console.log" 2>&1 || true
  cat "$LOGS_SUBDIR/report-console.log" 2>/dev/null || true
  local fails=0
  if [[ -f "$RESULTS_TSV" ]]; then
    fails="$(awk -F'\t' '$1=="FAIL"{n++} END{print n+0}' "$RESULTS_TSV")"
  fi
  if [[ $rc -eq 0 && $fails -gt 0 ]]; then
    rc=1
  fi
  echo "Logs saved to: $LOG_DIR"
  if [[ $LOCAL_MODE -eq 1 && $KEEP_RUNNING -eq 1 ]]; then
    echo "Inspect: docker compose -f $COMPOSE_FILE -p $PROJECT_NAME logs -f api"
    echo "Stop:    docker compose -f $COMPOSE_FILE -p $PROJECT_NAME down --remove-orphans"
  fi
  exit "$rc"
}
trap cleanup EXIT

get_header() {
  local headers_file="$1" name="$2"
  python3 - "$headers_file" "$name" <<'PY'
import sys
try:
    lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
except OSError:
    raise SystemExit(0)
target = sys.argv[2].lower()
for line in lines:
    if ":" in line:
        key, value = line.split(":", 1)
        if key.strip().lower() == target:
            print(value.strip())
            break
PY
}

json_code() {
  local body_file="$1"
  python3 - "$body_file" <<'PY'
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8", errors="replace"))
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, dict):
        print(detail.get("code", ""))
    else:
        print("")
except Exception:
    print("")
PY
}

http_run() {
  local id="$1"; shift
  HTTP_BODY="$RESP_DIR/$id.body"
  HTTP_HEADERS="$RESP_DIR/$id.headers"
  HTTP_STATUS="000"
  local err="$RESP_DIR/$id.curl.err"
  HTTP_STATUS="$(curl -sS --max-time "$CURL_TIMEOUT" -D "$HTTP_HEADERS" -o "$HTTP_BODY" -w '%{http_code}' "$@" 2>"$err")" || HTTP_STATUS="000"
  return 0
}

curl_case() {
  local id="$1" category="$2" name="$3" exp_status="$4" exp_code="$5"; shift 5
  http_run "$id" "$@"
  local status="$HTTP_STATUS" code
  code="$(json_code "$HTTP_BODY")"
  printf 'id=%s\ncategory=%s\nname=%s\nexpected_status=%s\nexpected_code=%s\nactual_status=%s\nactual_code=%s\n' \
    "$id" "$category" "$name" "$exp_status" "$exp_code" "$status" "$code" > "$RESP_DIR/$id.meta"
  local detail="status=$status code=${code:-none}"
  if [[ "$status" == "$exp_status" && ( "$exp_code" == "-" || "$code" == "$exp_code" ) ]]; then
    record PASS "$id" "$category" "$name" "$detail"
  else
    record FAIL "$id" "$category" "$name" "$detail (expected status=$exp_status code=$exp_code; see responses/$id.*)"
  fi
}

json_case() {
  local id="$1" category="$2" name="$3" exp_status="$4" field="$5" expected="$6"; shift 6
  http_run "$id" "$@"
  local status="$HTTP_STATUS" ok=1 actual=""
  if [[ "$status" == "$exp_status" && -f "$HTTP_BODY" ]]; then
    actual="$(python3 - "$HTTP_BODY" "$field" <<'PY'
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8", errors="replace"))
    value = data.get(sys.argv[2]) if isinstance(data, dict) else None
    print(value if isinstance(value, str) else json.dumps(value))
except Exception as exc:
    print(f"PARSE_ERROR:{exc}")
PY
)"
    [[ "$actual" == "$expected" ]] || ok=0
  else
    ok=0
  fi
  if [[ $ok -eq 1 ]]; then
    record PASS "$id" "$category" "$name" "status=$status $field=$actual"
  else
    record FAIL "$id" "$category" "$name" "status=$status expected $field=$expected actual=${actual:-<empty>} (see responses/$id.*)"
  fi
}

portfolio_case() {
  local id="$1" category="$2" name="$3" risk="$4" max_weight="$5" expected_fb="$6" data_csv="$7"; shift 7
  http_run "$id" "$@"
  local status="$HTTP_STATUS"
  local ok=1
  local detail="status=$status"
  if [[ "$status" != "200" ]]; then
    ok=0
    detail="$detail (expected 200; see responses/$id.*)"
  else
    local validation
    if validation="$(python3 "$SCRIPT_DIR/lib/check_portfolio.py" "$data_csv" "$HTTP_BODY" "$risk" "$max_weight" "$expected_fb" 2>&1)"; then
      detail="$validation"
    else
      ok=0
      detail="validation failed: $validation"
    fi
    local fb_header
    fb_header="$(get_header "$HTTP_HEADERS" "x-optimization-fallback")"
    if [[ "$expected_fb" == "none" && "$fb_header" != "none" ]]; then
      ok=0
      detail="$detail; header fallback=$fb_header"
    elif [[ "$expected_fb" != "none" && "$expected_fb" != "any" && "$fb_header" != "$expected_fb" ]]; then
      ok=0
      detail="$detail; header fallback=$fb_header"
    fi
  fi
  if [[ $ok -eq 1 ]]; then
    record PASS "$id" "$category" "$name" "$detail"
  else
    record FAIL "$id" "$category" "$name" "$detail"
  fi
}

payload_case() {
  local id="$1" category="$2" name="$3" file="$4" exp_status="$5" exp_code="$6"
  local risk="${7:-1.0}" maxw="${8:-0.15}" fname="${9:-$(basename "$file")}"
  curl_case "$id" "$category" "$name" "$exp_status" "$exp_code" \
    -X POST "$BASE_URL/optimize-portfolio" \
    -F "file=@${file};filename=${fname};type=text/csv" \
    -F "risk_level=${risk}" -F "max_weight=${maxw}"
}

header_checks() {
  local id="$1" headers_file="$2" expected_objective="$3" expected_fallback="$4"
  local out rc
  out="$(python3 - "$headers_file" "$expected_objective" "$expected_fallback" <<'PY'
import math, sys
headers = {}
for line in open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
errors = []
if not headers.get("x-request-id"):
    errors.append("missing X-Request-ID")
if headers.get("x-api-version") != "v1":
    errors.append(f"api_version={headers.get('x-api-version')}")
if headers.get("x-optimization-objective") != sys.argv[2]:
    errors.append(f"objective={headers.get('x-optimization-objective')}")
if headers.get("x-optimization-fallback") != sys.argv[3]:
    errors.append(f"fallback={headers.get('x-optimization-fallback')}")
for name, expected in {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
}.items():
    if headers.get(name) != expected:
        errors.append(f"{name}={headers.get(name)}")
if not headers.get("content-security-policy"):
    errors.append("missing content-security-policy")
if not headers.get("x-ratelimit-limit"):
    errors.append("missing x-ratelimit-limit")
if not headers.get("x-quota-limit"):
    errors.append("missing x-quota-limit")
try:
    cvar = float(headers.get("x-cvar95-achieved", "nan"))
    if not math.isfinite(cvar):
        errors.append("non-finite/absent X-CVaR95-Achieved")
except ValueError:
    errors.append("invalid X-CVaR95-Achieved")
if errors:
    print("; ".join(errors))
    raise SystemExit(1)
print(f"objective={headers.get('x-optimization-objective')} fallback={headers.get('x-optimization-fallback')} cvar={headers.get('x-cvar95-achieved')} api_version=v1 request_id=present")
PY
)" && rc=0 || rc=$?
  if [[ $rc -eq 0 ]]; then
    record PASS "$id" functional "Required response headers present and valid" "$out"
  else
    record FAIL "$id" functional "Required response headers present and valid" "$out"
  fi
}

wait_for_url() {
  local url="$1" outfile="$2" i
  for i in $(seq 1 90); do
    if curl -fsS --max-time 2 "$url" > "$outfile" 2>/dev/null; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

wait_for_health() {
  wait_for_url "$BASE_URL/health" "$LOG_DIR/tmp/health-wait.json"
}

injection_test() {
  local marker="$1"
  local payload="$PAYLOAD_DIR/injection.csv"
  http_run INJ -X POST "$BASE_URL/optimize-portfolio" \
    -F "file=@${payload};filename=injection.csv;type=text/csv" \
    -F "risk_level=1.0" -F "max_weight=0.5"
  local status="$HTTP_STATUS"
  local ok=1
  local detail="status=$status"
  if [[ -e "$marker" ]]; then
    ok=0
    detail="$detail; HOST MARKER CREATED"
  fi
  if [[ $LOCAL_MODE -eq 1 ]]; then
    if compose exec -T api sh -c "test -e '$marker'" >/dev/null 2>&1; then
      ok=0
      detail="$detail; CONTAINER MARKER CREATED"
    fi
  fi
  if [[ "$status" == "200" ]]; then
    local validation
    if validation="$(python3 "$SCRIPT_DIR/lib/check_portfolio.py" "$payload" "$HTTP_BODY" "1.0" "0.5" "any" 2>&1)"; then
      detail="$detail; $validation"
    else
      ok=0
      detail="$detail; $validation"
    fi
    if grep -q 'Traceback' "$HTTP_BODY" 2>/dev/null; then
      ok=0
      detail="$detail; traceback in response"
    fi
  elif [[ "$status" == "422" ]]; then
    detail="$detail; rejected safely code=$(json_code "$HTTP_BODY")"
  else
    ok=0
    detail="$detail; unexpected status"
  fi
  rm -f "$marker" 2>/dev/null || true
  if [[ $ok -eq 1 ]]; then
    record PASS INJ adversarial "Shell/formula/HTML injection payloads are inert and safely represented" "$detail"
  else
    record FAIL INJ adversarial "Shell/formula/HTML injection payloads are inert and safely represented" "$detail"
  fi
}

run_stress() {
  rm -f "$STRESS_DIR"/raw/*.out "$STRESS_DIR"/raw/*.err 2>/dev/null || true
  local start_ns end_ns wall_ms rc out
  start_ns="$(date +%s%N)"
  export BASE_URL CSV CURL_TIMEOUT STRESS_DIR
  seq 1 "$STRESS_REQUESTS" | xargs -P "$STRESS_CONCURRENCY" -I{} bash -c '
    out="$STRESS_DIR/raw/{}.out"
    err="$STRESS_DIR/raw/{}.err"
    code=$(curl -sS --max-time "$CURL_TIMEOUT" -o /dev/null -w "%{http_code},%{time_total}" \
      -X POST "$BASE_URL/optimize-portfolio" \
      -F "file=@$CSV;filename=returns.csv;type=text/csv" \
      -F "risk_level=1.0" -F "max_weight=0.15" 2>"$err")
    rc=$?
    if [ $rc -ne 0 ]; then printf "ERR,%s\n" "$rc" > "$out"; else printf "%s\n" "$code" > "$out"; fi
  '
  end_ns="$(date +%s%N)"
  wall_ms=$(( (end_ns - start_ns) / 1000000 ))
  out="$(python3 "$SCRIPT_DIR/lib/stress_stats.py" "$STRESS_DIR" "$STRESS_REQUESTS" "$STRESS_CONCURRENCY" "$wall_ms" "$LOG_DIR/stress-summary.json" 2>&1)" && rc=0 || rc=$?
  echo "$out" > "$LOGS_SUBDIR/stress.log"
  local detail="requests=$STRESS_REQUESTS concurrency=$STRESS_CONCURRENCY wall=${wall_ms}ms"
  if [[ $rc -eq 0 ]]; then
    record PASS STRESS stress "Concurrent valid requests succeed without 5xx" "$detail"
  else
    record FAIL STRESS stress "Concurrent valid requests succeed without 5xx" "$detail; see logs/stress.log"
  fi
}

cyber_headers() {
  local hfile="$RESP_DIR/F01.headers"
  if [[ ! -f "$hfile" ]]; then
    record SKIP CY_HEADERS cyber "HTTP security headers" "F01 response headers unavailable"
    return
  fi
  local missing
  missing="$(python3 - "$hfile" <<'PY'
import sys
headers = {}
for line in open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines():
    if ":" in line:
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
wanted = ["x-content-type-options", "x-frame-options", "content-security-policy", "referrer-policy"]
missing = [w for w in wanted if not headers.get(w)]
print(", ".join(missing))
PY
)"
  if [[ -n "$missing" ]]; then
    record WARN CY_HEADERS cyber "Hardening headers missing (POC)" "missing: $missing"
  else
    record PASS CY_HEADERS cyber "Hardening headers present" "ok"
  fi
  local server
  server="$(get_header "$hfile" "server")"
  if [[ -n "$server" ]]; then
    record WARN CY_SERVER cyber "Server header discloses software" "server=$server"
  else
    record PASS CY_SERVER cyber "No Server header" "absent"
  fi
}

cyber_checks() {
  local pair id path
  for pair in "CY_ENV:/.env" "CY_GIT:/.git/config" "CY_APP:/app/main.py" "CY_PROC:/proc/self/environ"; do
    id="${pair%%:*}"
    path="${pair#*:}"
    curl_case "$id" cyber "Sensitive path $path is not exposed" 404 - "$BASE_URL$path"
  done

  http_run CY_DOCS "$BASE_URL/docs"
  if [[ "$HTTP_STATUS" == "200" ]]; then
    record PASS CY_DOCS docs "Public /docs enabled by configuration" "status=200; Swagger UI served; protect via gateway if required"
  else
    record WARN CY_DOCS docs "Public /docs endpoint exposure" "status=$HTTP_STATUS (DOCS_ENABLED=$DOCS_ENABLED)"
  fi
  http_run CY_OPENAPI "$BASE_URL/openapi.json"
  if [[ "$HTTP_STATUS" == "200" ]]; then
    record PASS CY_OPENAPI docs "Public /openapi.json enabled by configuration" "status=200; OpenAPI schema served"
  else
    record WARN CY_OPENAPI docs "Public /openapi.json exposure" "status=$HTTP_STATUS (DOCS_ENABLED=$DOCS_ENABLED)"
  fi
  http_run CY_METRICS "$BASE_URL/metrics"
  if [[ "$HTTP_STATUS" == "200" ]]; then
    record WARN CY_METRICS cyber "Public /metrics endpoint exposed (POC)" "status=200; restrict at Fly edge/private network in production"
  else
    record PASS CY_METRICS cyber "Metrics endpoint exposure" "status=$HTTP_STATUS"
  fi

  cyber_headers

  http_run CY_CORS -H "Origin: https://evil.example" "$BASE_URL/health"
  local acao
  acao="$(get_header "$HTTP_HEADERS" "access-control-allow-origin")"
  if [[ -n "$acao" ]]; then
    record FAIL CY_CORS cyber "Wildcard/any-origin CORS must not be enabled" "Access-Control-Allow-Origin=$acao"
  else
    record PASS CY_CORS cyber "No permissive CORS header on API response" "absent"
  fi

  curl_case CY_TRACE cyber "TRACE method rejected" 405 - -X TRACE "$BASE_URL/health"
  curl_case CY_DELETE cyber "DELETE on optimize endpoint rejected" 405 - -X DELETE "$BASE_URL/optimize-portfolio"

  local leak_paths=("$RESP_DIR")
  [[ -d "$STRESS_DIR/concurrency" ]] && leak_paths+=("$STRESS_DIR/concurrency")
  if grep -R -n -E 'Traceback \(most recent|File "/app/|app\.domain|internal solver detail' "${leak_paths[@]}" > "$LOGS_SUBDIR/leak-scan.log" 2>&1; then
    record FAIL CY_LEAKS cyber "No tracebacks/internal paths leaked in responses" "matches in logs/leak-scan.log"
  else
    record PASS CY_LEAKS cyber "No tracebacks/internal paths leaked in responses" "clean"
  fi

  if [[ $LOCAL_MODE -eq 1 ]]; then
    compose logs --no-color > "$LOGS_SUBDIR/api.log" 2>&1 || true
    if grep -q -E 'Traceback \(most recent' "$LOGS_SUBDIR/api.log" 2>/dev/null; then
      record WARN CY_API_LOG cyber "Server log contains traceback text" "inspect logs/api.log"
    else
      record PASS CY_API_LOG cyber "Server log has no traceback text" "clean"
    fi
    local uid
    uid="$(compose exec -T api id -u 2>/dev/null | tr -d '[:space:]')"
    if [[ "$uid" =~ ^[0-9]+$ && "$uid" != "0" ]]; then
      record PASS CY_CONTAINER_USER cyber "Container runs as non-root" "uid=$uid"
    else
      record FAIL CY_CONTAINER_USER cyber "Container runs as non-root" "uid=${uid:-unknown}"
    fi
    if compose exec -T api test ! -f /app/.env >/dev/null 2>&1; then
      record PASS CY_CONTAINER_ENV cyber "No .env file in container (env vars/Fly secrets only)" "absent"
    else
      record FAIL CY_CONTAINER_ENV cyber "No .env file in container (env vars/Fly secrets only)" "present"
    fi
  else
    record SKIP CY_CONTAINER_USER cyber "Container runs as non-root" "external mode"
    record SKIP CY_CONTAINER_ENV cyber "Container .env check" "external mode"
  fi

  if [[ $AUTH_AVAILABLE -eq 1 && -f "$LOGS_SUBDIR/api.log" ]]; then
    local found=0
    if grep -Fq -- "$ADMIN_KEY" "$LOGS_SUBDIR/api.log" "$LOG_DIR/harness.log" 2>/dev/null; then found=1; fi
    if grep -Fq -- "$USER_KEY" "$LOGS_SUBDIR/api.log" "$LOG_DIR/harness.log" 2>/dev/null; then found=1; fi
    if [[ $found -eq 1 ]]; then
      record FAIL CY_SECRET_LOGS cyber "API key secrets are not written to logs" "secret value found in logs"
    else
      record PASS CY_SECRET_LOGS cyber "API key secrets are not written to logs" "clean"
    fi
  else
    record SKIP CY_SECRET_LOGS cyber "API key secrets are not written to logs" "logs or keys unavailable"
  fi

  if [[ -d "$SOLUTION_ROOT/.git" ]]; then
    if git -C "$SOLUTION_ROOT" ls-files | grep -qE '(^|/)\.env($|\.)'; then
      record FAIL CY_GIT_SECRETS cyber "No .env files tracked by git" "tracked .env file"
    else
      record PASS CY_GIT_SECRETS cyber "No .env files tracked by git" "clean"
    fi
    if grep -qE '^\.env($|\.\*)' "$SOLUTION_ROOT/.dockerignore" 2>/dev/null; then
      record PASS CY_DOCKERIGNORE cyber ".env files are dockerignored" "excluded from build context"
    else
      record FAIL CY_DOCKERIGNORE cyber ".env files are dockerignored" "not excluded"
    fi
    if [[ ! -e "$SOLUTION_ROOT/.env" && ! -e "$SOLUTION_ROOT/.env.example" ]]; then
      record PASS CY_NO_DOTENV cyber "No .env/.env.example files in workspace (env vars/Fly secrets only)" "absent"
    else
      record WARN CY_NO_DOTENV cyber "Local .env file present (ignored; production must use env vars)" "found .env file"
    fi
  else
    record SKIP CY_GIT_SECRETS cyber "No .env files tracked by git" "not a git repo"
  fi

  if [[ "$BASE_URL" == https://* ]]; then
    record PASS CY_TLS cyber "Target uses HTTPS" "$BASE_URL"
  else
    record WARN CY_TLS cyber "Target uses HTTP (localhost POC)" "TLS expected at Fly.io edge for production"
  fi

  if [[ "$RATE_LIMIT_VERIFIED" -eq 1 ]]; then
    record PASS CY_RATE_LIMIT cyber "Rate limiting, daily quotas, and concurrency throttling verified" "limited-service tests passed"
  elif [[ -f "$LOG_DIR/stress-summary.json" ]]; then
    local rl
    rl="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("rate_limited", 0))' "$LOG_DIR/stress-summary.json" 2>/dev/null || echo 0)"
    if [[ "$rl" == "0" ]]; then
      record WARN CY_RATE_LIMIT cyber "No rate limiting observed under stress (POC)" "0 x HTTP 429; add gateway rate limiting in production"
    else
      record PASS CY_RATE_LIMIT cyber "Rate limiting active under stress" "429 responses=$rl"
    fi
  else
    record SKIP CY_RATE_LIMIT cyber "Rate limiting check" "stress summary unavailable"
  fi

  if [[ "$AUTH_AVAILABLE" -eq 1 ]]; then
    record WARN CY_AUTH_OPEN cyber "Anonymous access allowed by design (POC)" "X-API-Key optional; no key required"
  else
    record WARN CY_AUTH_OPEN cyber "Anonymous access / API key policy" "API key tests skipped (keys not configured in harness env)"
  fi
}


metrics_test() {
  http_run METRICS "$BASE_URL/metrics"
  local status="$HTTP_STATUS"
  local ok=1
  local detail="status=$status"
  if [[ "$status" != "200" ]]; then
    ok=0
    detail="$detail; expected 200"
  else
    if ! grep -q 'portfolio_optimize_requests_total' "$HTTP_BODY"; then
      ok=0
      detail="$detail; missing request counter"
    fi
    if ! grep -q 'portfolio_optimize_outcomes_total' "$HTTP_BODY"; then
      ok=0
      detail="$detail; missing outcome counter"
    fi
    if ! grep -q 'portfolio_optimize_request_duration_seconds_bucket' "$HTTP_BODY"; then
      ok=0
      detail="$detail; missing latency histogram"
    fi
    local ctype
    ctype="$(get_header "$HTTP_HEADERS" "content-type")"
    [[ "$ctype" == text/plain* ]] || { ok=0; detail="$detail; content-type=$ctype"; }
    [[ $ok -eq 1 ]] && detail="$detail; metrics counters exported"
  fi
  if [[ $ok -eq 1 ]]; then
    record PASS METRICS observability "Prometheus-style metrics endpoint exports counters/histograms" "$detail"
  else
    record FAIL METRICS observability "Prometheus-style metrics endpoint exports counters/histograms" "$detail"
  fi
}

idempotency_tests() {
  local path="$BASE_URL/v1/optimize-portfolio" key="harness-idem-1" longkey
  longkey="$(python3 -c 'print("x" * 129)')"
  http_run IDEM1 -X POST "$path" -H "Idempotency-Key: $key" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" \
    -F "risk_level=1.0" -F "max_weight=0.15"
  local s1="$HTTP_STATUS"
  http_run IDEM2 -X POST "$path" -H "Idempotency-Key: $key" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" \
    -F "risk_level=1.0" -F "max_weight=0.15"
  local s2="$HTTP_STATUS"
  local r1 r2 keyh ok=1 detail="first=$s1 replay=$s2"
  r1="$(get_header "$RESP_DIR/IDEM1.headers" "idempotency-replayed")"
  r2="$(get_header "$RESP_DIR/IDEM2.headers" "idempotency-replayed")"
  keyh="$(get_header "$RESP_DIR/IDEM1.headers" "idempotency-key")"
  [[ "$s1" == "200" && "$s2" == "200" ]] || { ok=0; detail="$detail; expected 200/200"; }
  [[ "$r1" == "false" && "$r2" == "true" ]] || { ok=0; detail="$detail; replayed=$r1/$r2"; }
  [[ "$keyh" == "$key" ]] || { ok=0; detail="$detail; key header=$keyh"; }
  if ! cmp -s "$RESP_DIR/IDEM1.body" "$RESP_DIR/IDEM2.body"; then
    ok=0
    detail="$detail; replayed body differs"
  fi
  if [[ $ok -eq 1 ]]; then
    record PASS IDEM functional "Idempotency-Key replay returns identical body without re-solving" "$detail"
  else
    record FAIL IDEM functional "Idempotency-Key replay returns identical body without re-solving" "$detail"
  fi

  http_run IDEM3 -X POST "$path" -H "Idempotency-Key: $key" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" \
    -F "risk_level=0.015" -F "max_weight=0.15"
  local c3
  c3="$(json_code "$HTTP_BODY")"
  if [[ "$HTTP_STATUS" == "409" && "$c3" == "idempotency_conflict" ]]; then
    record PASS IDEM_CONFLICT functional "Idempotency-Key reuse with a different payload returns 409" "status=409 code=$c3"
  else
    record FAIL IDEM_CONFLICT functional "Idempotency-Key reuse with a different payload returns 409" "status=$HTTP_STATUS code=$c3"
  fi

  http_run IDEM4 -X POST "$path" -H "Idempotency-Key: $longkey" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" \
    -F "risk_level=1.0" -F "max_weight=0.15"
  local c4
  c4="$(json_code "$HTTP_BODY")"
  if [[ "$HTTP_STATUS" == "422" && "$c4" == "validation_error" ]]; then
    record PASS IDEM_KEY functional "Invalid Idempotency-Key rejected" "status=422 code=$c4"
  else
    record FAIL IDEM_KEY functional "Invalid Idempotency-Key rejected" "status=$HTTP_STATUS code=$c4"
  fi
}

limit_tests() {
  if [[ -z "$LIMITED_URL" ]]; then
    record SKIP LIMIT_RATE limits "Rate limit enforcement" "external mode / no limited service"
    record SKIP LIMIT_QUOTA limits "Daily quota enforcement" "external mode / no limited service"
    record SKIP LIMIT_CONC limits "Concurrency throttle enforcement" "external mode / no limited service"
    return
  fi
  local url="$LIMITED_URL/v1/optimize-portfolio" i status code ok detail
  local rate_ok=0 quota_ok=0 conc_ok=0

  local -a statuses=() codes=()
  for i in 1 2 3 4; do
    http_run "RL$i" -X POST "$url" -H "X-API-Key: $RL_KEY" \
      -F "file=@${CSV};filename=returns.csv;type=text/csv" \
      -F "risk_level=1.0" -F "max_weight=0.15"
    statuses[$i]="$HTTP_STATUS"
    codes[$i]="$(json_code "$HTTP_BODY")"
  done
  ok=1
  for i in 1 2 3; do [[ "${statuses[$i]}" == "200" ]] || ok=0; done
  [[ "${statuses[4]}" == "429" && "${codes[4]}" == "rate_limited" ]] || ok=0
  local retry limit_hdr
  retry="$(get_header "$RESP_DIR/RL4.headers" "retry-after")"
  limit_hdr="$(get_header "$RESP_DIR/RL4.headers" "x-ratelimit-limit")"
  [[ "$retry" =~ ^[0-9]+$ && "$retry" -ge 1 ]] || ok=0
  [[ "$limit_hdr" == "3" ]] || ok=0
  detail="statuses=${statuses[*]} codes=${codes[*]} retry_after=$retry limit=$limit_hdr"
  if [[ $ok -eq 1 ]]; then
    record PASS LIMIT_RATE limits "Per-key token bucket rate limit returns 429 + Retry-After" "$detail"
    rate_ok=1
  else
    record FAIL LIMIT_RATE limits "Per-key token bucket rate limit returns 429 + Retry-After" "$detail"
  fi

  statuses=(); codes=()
  for i in 1 2 3 4; do
    http_run "QD$i" -X POST "$url" -H "X-API-Key: $QUOTA_KEY" \
      -F "file=@${CSV};filename=returns.csv;type=text/csv" \
      -F "risk_level=1.0" -F "max_weight=0.15"
    statuses[$i]="$HTTP_STATUS"
    codes[$i]="$(json_code "$HTTP_BODY")"
  done
  ok=1
  for i in 1 2 3; do [[ "${statuses[$i]}" == "200" ]] || ok=0; done
  [[ "${statuses[4]}" == "429" && "${codes[4]}" == "quota_exceeded" ]] || ok=0
  retry="$(get_header "$RESP_DIR/QD4.headers" "retry-after")"
  local quota_hdr
  quota_hdr="$(get_header "$RESP_DIR/QD4.headers" "x-quota-limit")"
  [[ "$retry" =~ ^[0-9]+$ && "$retry" -ge 1 ]] || ok=0
  [[ "$quota_hdr" == "3" ]] || ok=0
  detail="statuses=${statuses[*]} codes=${codes[*]} retry_after=$retry quota=$quota_hdr"
  if [[ $ok -eq 1 ]]; then
    record PASS LIMIT_QUOTA limits "Per-key daily quota returns 429 quota_exceeded" "$detail"
    quota_ok=1
  else
    record FAIL LIMIT_QUOTA limits "Per-key daily quota returns 429 quota_exceeded" "$detail"
  fi

  local conc_dir="$STRESS_DIR/concurrency"
  mkdir -p "$conc_dir"
  rm -f "$conc_dir"/* 2>/dev/null || true
  for i in 1 2 3 4 5 6; do
    (
      curl -sS --max-time "$CURL_TIMEOUT" -o "$conc_dir/body$i" -D "$conc_dir/headers$i" \
        -w '%{http_code}' -X POST "$url" -H "X-API-Key: $CONC_KEY" \
        -F "file=@${CSV};filename=returns.csv;type=text/csv" \
        -F "risk_level=1.0" -F "max_weight=0.15" \
        > "$conc_dir/status$i" 2>"$conc_dir/err$i" || echo "000" > "$conc_dir/status$i"
    ) &
  done
  wait
  local ok_count=0 conc_count=0 other_count=0 c
  for i in 1 2 3 4 5 6; do
    status="$(tr -d '[:space:]' < "$conc_dir/status$i" 2>/dev/null || echo 000)"
    code="$(json_code "$conc_dir/body$i")"
    if [[ "$status" == "200" ]]; then
      ok_count=$((ok_count + 1))
    elif [[ "$status" == "429" && "$code" == "concurrency_limit" ]]; then
      conc_count=$((conc_count + 1))
    else
      other_count=$((other_count + 1))
    fi
  done
  detail="200=$ok_count concurrency_limit_429=$conc_count other=$other_count"
  if [[ $ok_count -ge 1 && $conc_count -ge 1 && $other_count -eq 0 ]]; then
    record PASS LIMIT_CONC limits "Global concurrency throttle rejects overlapping work" "$detail"
    conc_ok=1
  else
    record FAIL LIMIT_CONC limits "Global concurrency throttle rejects overlapping work" "$detail"
  fi
  if [[ $rate_ok -eq 1 && $quota_ok -eq 1 && $conc_ok -eq 1 ]]; then
    RATE_LIMIT_VERIFIED=1
  fi
}

run_fuzz() {
  local fuzz_dir="$LOG_DIR/fuzz"
  mkdir -p "$fuzz_dir/responses"
  local results_file="$fuzz_dir/fuzz-results.tsv"
  : > "$results_file"
  local ok=1 total=0 failed=0 fail_detail="" f id status case_ok reason
  for f in "$fuzz_dir"/payloads/case_*.csv; do
    [[ -f "$f" ]] || continue
    id="FUZZ_$(basename "$f" .csv)"
    http_run "$id" -X POST "$BASE_URL/v1/optimize-portfolio" \
      -F "file=@${f};filename=$(basename "$f");type=text/csv" \
      -F "risk_level=1.0" -F "max_weight=0.15"
    status="$HTTP_STATUS"
    case_ok=1
    reason=""
    total=$((total + 1))
    if [[ "$status" == "200" ]]; then
      python3 - "$HTTP_BODY" "$status" <<'PYCHECK'
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8", errors="replace"))
except Exception:
    raise SystemExit(1)
if sys.argv[2] == "200":
    if not isinstance(data, dict) or not isinstance(data.get("optimal_portfolio"), dict):
        raise SystemExit(1)
else:
    detail = data.get("detail") if isinstance(data, dict) else None
    if not isinstance(detail, dict) or not detail.get("code") or not detail.get("message"):
        raise SystemExit(1)
PYCHECK
      if [[ $? -eq 0 ]]; then case_ok=1; else case_ok=0; fi
    elif [[ "$status" =~ ^4[0-9][0-9]$ ]]; then
      python3 - "$HTTP_BODY" "$status" <<'PYCHECK'
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8", errors="replace"))
except Exception:
    raise SystemExit(1)
detail = data.get("detail") if isinstance(data, dict) else None
if not isinstance(detail, dict) or not detail.get("code") or not detail.get("message"):
    raise SystemExit(1)
PYCHECK
      if [[ $? -eq 0 ]]; then case_ok=1; else case_ok=0; fi
    else
      case_ok=0
      reason="unexpected status=$status"
    fi
    if grep -qi 'Traceback' "$HTTP_BODY" 2>/dev/null; then
      case_ok=0
      reason="traceback in body"
    fi
    printf '%s\t%s\t%s\n' "$id" "$status" "$case_ok" >> "$results_file"
    if [[ $case_ok -ne 1 ]]; then
      ok=0
      failed=$((failed + 1))
      [[ -n "$fail_detail" ]] || fail_detail="$id status=$status ${reason}"
    fi
  done
  if [[ $total -eq 0 ]]; then
    ok=0
    fail_detail="no fuzz payloads generated"
  fi
  if ! curl -fsS --max-time 5 "$BASE_URL/health" >/dev/null 2>&1; then
    ok=0
    fail_detail="$fail_detail; health failed after fuzz"
  fi
  if [[ $ok -eq 1 ]]; then
    record PASS FUZZ fuzz "Deterministic fuzz CSVs handled without 5xx, crashes, or tracebacks" "cases=$total statuses=200/4xx"
  else
    record FAIL FUZZ fuzz "Deterministic fuzz CSVs handled without 5xx, crashes, or tracebacks" "cases=$total failed=$failed first=${fail_detail:-none}"
  fi
}

run_soak() {
  if [[ "$SOAK_DURATION_S" == "0" ]]; then
    record SKIP SOAK soak "Sustained soak traffic has no 5xx/errors" "SOAK_DURATION_S=0"
    return
  fi
  local soak_dir="$LOG_DIR/soak"
  mkdir -p "$soak_dir/raw"
  rm -f "$soak_dir"/raw/* 2>/dev/null || true
  local mem_before="" mem_after=""
  if [[ $LOCAL_MODE -eq 1 ]]; then
    mem_before="$(compose stats --no-stream --format '{{.MemUsage}}' api 2>/dev/null | head -n 1 || true)"
  fi
  local start_ns end_ns wall_ms end_epoch w rc out
  start_ns="$(date +%s%N)"
  end_epoch=$(( $(date +%s) + SOAK_DURATION_S ))
  export BASE_URL CSV CURL_TIMEOUT SOAK_DIR="$soak_dir"
  for w in $(seq 1 "$SOAK_CONCURRENCY"); do
    (
      i=0
      while [[ $(date +%s) -lt $end_epoch ]]; do
        i=$((i + 1))
        out_file="$SOAK_DIR/raw/${w}-${i}.out"
        err_file="$SOAK_DIR/raw/${w}-${i}.err"
        code=$(curl -sS --max-time "$CURL_TIMEOUT" -o /dev/null -w "%{http_code},%{time_total}" \
          -X POST "$BASE_URL/v1/optimize-portfolio" \
          -F "file=@$CSV;filename=returns.csv;type=text/csv" \
          -F "risk_level=1.0" -F "max_weight=0.15" 2>"$err_file")
        rrc=$?
        if [[ $rrc -ne 0 ]]; then printf 'ERR,%s\n' "$rrc" > "$out_file"; else printf '%s\n' "$code" > "$out_file"; fi
      done
    ) &
  done
  wait
  end_ns="$(date +%s%N)"
  wall_ms=$(( (end_ns - start_ns) / 1000000 ))
  if [[ $LOCAL_MODE -eq 1 ]]; then
    mem_after="$(compose stats --no-stream --format '{{.MemUsage}}' api 2>/dev/null | head -n 1 || true)"
  fi
  out="$(python3 "$SCRIPT_DIR/lib/stress_stats.py" "$soak_dir" 0 "$SOAK_CONCURRENCY" "$wall_ms" "$LOG_DIR/soak-summary.json" 2>&1)" && rc=0 || rc=$?
  echo "$out" > "$LOGS_SUBDIR/soak.log"
  local detail="duration=${SOAK_DURATION_S}s concurrency=$SOAK_CONCURRENCY wall=${wall_ms}ms mem_before=${mem_before:-n/a} mem_after=${mem_after:-n/a}"
  if [[ $rc -eq 0 ]]; then
    record PASS SOAK soak "Sustained soak traffic has no 5xx/errors" "$detail"
  else
    record FAIL SOAK soak "Sustained soak traffic has no 5xx/errors" "$detail; see logs/soak.log"
  fi
}

# ---------------------------------------------------------------------------
# Environment checks and provisioning
# ---------------------------------------------------------------------------
for cmd in curl python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    record FAIL ENV env "Required command available" "$cmd not found"
    exit 1
  fi
done
if ! [[ "$STRESS_REQUESTS" =~ ^[1-9][0-9]*$ && "$STRESS_CONCURRENCY" =~ ^[1-9][0-9]*$ ]]; then
  record FAIL ENV env "Valid stress settings" "STRESS_REQUESTS/STRESS_CONCURRENCY must be positive integers"
  exit 1
fi

if [[ -n "${RESULTS_CSV:-}" ]]; then
  CSV="$RESULTS_CSV"
elif [[ -f "$SOLUTION_ROOT/../returns.csv" ]]; then
  CSV="$SOLUTION_ROOT/../returns.csv"
else
  CSV="$SOLUTION_ROOT/tests/fixtures/returns.csv"
fi
if [[ ! -f "$CSV" ]]; then
  record FAIL ENV env "Results dataset exists" "missing CSV: $CSV"
  exit 1
fi

if [[ $LOCAL_MODE -eq 0 && -z "$BASE_URL" ]]; then
  record FAIL ENV env "External base URL provided" "missing --base-url"
  exit 1
fi

if [[ $LOCAL_MODE -eq 1 ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    record FAIL ENV env "Docker CLI available" "docker not found"
    exit 1
  fi
  if ! docker info >/dev/null 2>&1; then
    record FAIL ENV env "Docker daemon available" "docker info failed"
    exit 1
  fi
  if ! docker compose version >/dev/null 2>&1; then
    record FAIL ENV env "Docker Compose available" "docker compose not available"
    exit 1
  fi
fi

if [[ $LOCAL_MODE -eq 1 ]]; then
  USER_KEY="${USER_KEY:-harness-user-key}"
  ADMIN_KEY="${ADMIN_KEY:-harness-admin-key}"
  API_KEYS_JSON="$(python3 - "$USER_KEY" "$ADMIN_KEY" <<'PYKEYS'
import json, sys
print(json.dumps({
    sys.argv[1]: {"id": "user-1", "role": "user", "features": []},
    sys.argv[2]: {"id": "admin-1", "role": "admin", "features": ["admin_overrides"]},
}))
PYKEYS
)"
  API_KEYS_JSON_LIMITED="$(python3 - "$RL_KEY" "$QUOTA_KEY" "$CONC_KEY" <<'PYKEYS'
import json, sys
print(json.dumps({
    sys.argv[1]: {"id": "rl-1", "role": "user", "features": [], "rate_limit_requests": 3},
    sys.argv[2]: {"id": "quota-1", "role": "user", "features": [], "daily_quota_requests": 3},
    sys.argv[3]: {"id": "conc-1", "role": "user", "features": []},
}))
PYKEYS
)"
  export API_KEYS_JSON API_KEYS_JSON_LIMITED
  export API_RATE_LIMIT_REQUESTS="${API_RATE_LIMIT_REQUESTS:-10000}"
  export API_DAILY_QUOTA_REQUESTS="${API_DAILY_QUOTA_REQUESTS:-100000}"
  export API_MAX_CONCURRENT_REQUESTS="${API_MAX_CONCURRENT_REQUESTS:-16}"
  export DOCS_ENABLED="${DOCS_ENABLED:-true}"
  export METRICS_ENABLED="${METRICS_ENABLED:-true}"
  AUTH_AVAILABLE=1
elif [[ -n "$USER_KEY" && -n "$ADMIN_KEY" ]]; then
  AUTH_AVAILABLE=1
fi
BASE_URL="${BASE_URL%/}"
write_meta

if [[ $LOCAL_MODE -eq 1 ]]; then
  if [[ $NO_BUILD -eq 0 ]]; then
    if docker build -t "$IMAGE" "$SOLUTION_ROOT" > "$LOGS_SUBDIR/docker-build.log" 2>&1; then
      record PASS BUILD build "Docker image built" "image=$IMAGE (see logs/docker-build.log)"
    else
      record FAIL BUILD build "Docker image built" "see logs/docker-build.log"
      exit 1
    fi
  else
    record SKIP BUILD build "Docker image build" "--no-build requested; using $IMAGE"
  fi
  if compose up -d > "$LOGS_SUBDIR/compose-up.log" 2>&1; then
    record PASS COMPOSE compose "Compose service provisioned" "project=$PROJECT_NAME port=$HARNESS_PORT"
  else
    record FAIL COMPOSE compose "Compose service provisioned" "see logs/compose-up.log"
    exit 1
  fi
  BASE_URL="http://127.0.0.1:${HARNESS_PORT}"
  LIMITED_URL="http://127.0.0.1:${HARNESS_LIMITED_PORT}"
  write_meta
  if wait_for_health; then
    record PASS BOOT compose "Service ready on localhost" "$BASE_URL/health"
  else
    record FAIL BOOT compose "Service ready on localhost" "health check timed out; see logs/api.log"
    exit 1
  fi
  if wait_for_url "$LIMITED_URL/health" "$LOG_DIR/tmp/health-limited-wait.json"; then
    record PASS BOOT_LIMITED compose "Limited service ready on localhost" "$LIMITED_URL/health"
  else
    record FAIL BOOT_LIMITED compose "Limited service ready on localhost" "health check timed out; see logs/api.log"
    exit 1
  fi
else
  record SKIP BUILD build "Docker image build" "external mode"
  record SKIP COMPOSE compose "Compose provisioning" "external mode"
  if curl -fsS --max-time 5 "$BASE_URL/health" >/dev/null 2>&1; then
    record PASS BOOT external "External target health check" "$BASE_URL/health"
  else
    record FAIL BOOT external "External target health check" "unreachable: $BASE_URL/health"
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Payloads
# ---------------------------------------------------------------------------
MARKER="/tmp/harness_pwned_${RUN_ID}"
FUZZ_PAYLOAD_DIR="$LOG_DIR/fuzz/payloads"
if python3 "$SCRIPT_DIR/lib/make_payloads.py" "$PAYLOAD_DIR" "$MARKER" > "$LOGS_SUBDIR/payloads.log" 2>&1 \
   && python3 "$SCRIPT_DIR/lib/make_fuzz_payloads.py" "$FUZZ_PAYLOAD_DIR" "$FUZZ_CASES" 1337 >> "$LOGS_SUBDIR/payloads.log" 2>&1; then
  record PASS PAYLOADS setup "Adversarial/fuzz CSV payloads generated" "adversarial=$(find "$PAYLOAD_DIR" -type f | wc -l | tr -d ' ') fuzz=$FUZZ_CASES"
else
  record FAIL PAYLOADS setup "Adversarial/fuzz CSV payloads generated" "see logs/payloads.log"
  exit 1
fi

# ---------------------------------------------------------------------------
# Functional tests (results dataset)
# ---------------------------------------------------------------------------
json_case F01 functional "GET /health" 200 status ok "$BASE_URL/health"
json_case F02 functional "GET /ready" 200 status ready "$BASE_URL/ready"

portfolio_case F03 functional "Sample dataset risk=1.0 max_weight=0.15" "1.0" "0.15" "none" "$CSV" \
  -X POST "$BASE_URL/optimize-portfolio" \
  -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.15"
header_checks F03H "$RESP_DIR/F03.headers" "cvar_ratio" "none"

portfolio_case F04 functional "Binding risk cap 1.5% daily max_weight=0.15" "0.015" "0.15" "none" "$CSV" \
  -X POST "$BASE_URL/optimize-portfolio" \
  -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=0.015" -F "max_weight=0.15"
portfolio_case F05 functional "Binding risk cap 1.3% daily max_weight=0.15" "0.013" "0.15" "none" "$CSV" \
  -X POST "$BASE_URL/optimize-portfolio" \
  -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=0.013" -F "max_weight=0.15"
portfolio_case F06 functional "Tighter max_weight=0.10" "1.0" "0.10" "none" "$CSV" \
  -X POST "$BASE_URL/optimize-portfolio" \
  -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.10"
portfolio_case F07 functional "CSV content-type octet-stream accepted" "1.0" "0.15" "none" "$CSV" \
  -X POST "$BASE_URL/optimize-portfolio" \
  -F "file=@${CSV};filename=returns.csv;type=application/octet-stream" \
  -F "risk_level=1.0" -F "max_weight=0.15"
portfolio_case F08 functional "Quoted/unicode tickers round-trip" "1.0" "0.8" "any" "$PAYLOAD_DIR/quoted_unicode.csv" \
  -X POST "$BASE_URL/optimize-portfolio" \
  -F "file=@${PAYLOAD_DIR}/quoted_unicode.csv;filename=quoted_unicode.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.8"

portfolio_case F03V functional "Versioned /v1/optimize-portfolio sample" "1.0" "0.15" "none" "$CSV" \
  -X POST "$BASE_URL/v1/optimize-portfolio" \
  -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.15"
metrics_test
idempotency_tests

# ---------------------------------------------------------------------------
# Adversarial tests
# ---------------------------------------------------------------------------
curl_case A01 adversarial "Non-CSV .txt extension rejected" 415 unsupported_file_type \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.txt;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.15"
curl_case A02 adversarial "Double extension .csv.exe rejected" 415 unsupported_file_type \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv.exe;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.15"
curl_case A03 adversarial "Path traversal filename rejected" 415 unsupported_file_type \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=../returns.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.15"

payload_case A04 adversarial "Empty CSV rejected" "$PAYLOAD_DIR/empty.csv" 422 invalid_csv
payload_case A05 adversarial "Header-only CSV rejected" "$PAYLOAD_DIR/header_only.csv" 422 insufficient_data
payload_case A06 adversarial "Incomplete cell rejected" "$PAYLOAD_DIR/incomplete.csv" 422 incomplete_data
payload_case A07 adversarial "Non-numeric return rejected" "$PAYLOAD_DIR/nonnumeric.csv" 422 invalid_numeric
payload_case A08 adversarial "NaN return rejected" "$PAYLOAD_DIR/nonfinite_nan.csv" 422 non_finite_value
payload_case A09 adversarial "Inf return rejected" "$PAYLOAD_DIR/nonfinite_inf.csv" 422 non_finite_value
payload_case A10 adversarial "-Inf return rejected" "$PAYLOAD_DIR/nonfinite_ninf.csv" 422 non_finite_value
payload_case A11 adversarial "Duplicate ticker rejected" "$PAYLOAD_DIR/duplicate_ticker.csv" 422 duplicate_ticker
payload_case A12 adversarial "Bad date rejected" "$PAYLOAD_DIR/bad_date.csv" 422 invalid_date
payload_case A13 adversarial "Duplicate date rejected" "$PAYLOAD_DIR/duplicate_date.csv" 422 invalid_date
payload_case A14 adversarial "Ragged extra cell rejected" "$PAYLOAD_DIR/ragged_extra.csv" 422 invalid_csv
payload_case A15 adversarial "Invalid UTF-8 rejected" "$PAYLOAD_DIR/invalid_utf8.csv" 422 invalid_csv

curl_case A16 adversarial "Missing file field rejected" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -F "risk_level=1.0" -F "max_weight=0.15"
curl_case A17 adversarial "Missing risk_level rejected" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "max_weight=0.15"
curl_case A18 adversarial "risk_level=0 rejected" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=0" -F "max_weight=0.15"
curl_case A19 adversarial "risk_level=1.1 rejected" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=1.1" -F "max_weight=0.15"
curl_case A20 adversarial "risk_level non-numeric rejected" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=abc" -F "max_weight=0.15"
curl_case A21 adversarial "max_weight=1.1 rejected" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=1.1"
curl_case A22 adversarial "Infeasible max_weight rejected" 422 infeasible_max_weight \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.05"
curl_case A23 adversarial "Infeasible risk_level rejected" 422 infeasible_risk_level \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${CSV};filename=returns.csv;type=text/csv" \
  -F "risk_level=0.012" -F "max_weight=0.15"
curl_case A24 adversarial "GET on optimize endpoint rejected" 405 - "$BASE_URL/optimize-portfolio"
curl_case A25 adversarial "JSON body rejected on multipart endpoint" 422 validation_error \
  -X POST "$BASE_URL/optimize-portfolio" -H "Content-Type: application/json" -d '{"risk_level":1.0}'

OVERSIZE="$LOG_DIR/tmp/oversized.csv"
python3 -c 'import sys; f=open(sys.argv[1], "wb"); f.truncate(11*1024*1024); f.close()' "$OVERSIZE"
curl_case A26 adversarial "Oversized upload rejected" 413 file_too_large \
  -X POST "$BASE_URL/optimize-portfolio" -F "file=@${OVERSIZE};filename=oversized.csv;type=text/csv" \
  -F "risk_level=1.0" -F "max_weight=0.15"
rm -f "$OVERSIZE"

injection_test "$MARKER"

if [[ $AUTH_AVAILABLE -eq 1 ]]; then
  curl_case AUTH01 adversarial "Invalid API key rejected" 401 invalid_api_key \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: invalid-key-harness" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15"
  curl_case AUTH02 adversarial "Invalid key + override resolves auth first (401)" 401 invalid_api_key \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: invalid-key-harness" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15" \
    -F "min_observations=10"
  portfolio_case AUTH03 adversarial "User API key accepted" "1.0" "0.15" "none" "$CSV" \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: $USER_KEY" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15"
  curl_case AUTH04 adversarial "User key override forbidden (403)" 403 admin_key_required \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: $USER_KEY" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15" \
    -F "min_observations=10"
  curl_case AUTH05 adversarial "Anonymous override forbidden (403)" 403 admin_key_required \
    -X POST "$BASE_URL/optimize-portfolio" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15" \
    -F "min_observations=10"
  portfolio_case AUTH06 adversarial "Admin override accepted" "1.0" "0.15" "any" "$CSV" \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: $ADMIN_KEY" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15" \
    -F "min_observations=10" -F "max_assets=100"
  curl_case AUTH07 adversarial "Admin override above hard ceiling rejected" 422 override_limit_exceeded \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: $ADMIN_KEY" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15" \
    -F "max_assets=99999"
  curl_case AUTH08 adversarial "Admin inconsistent override rejected" 422 invalid_override \
    -X POST "$BASE_URL/optimize-portfolio" -H "X-API-Key: $ADMIN_KEY" \
    -F "file=@${CSV};filename=returns.csv;type=text/csv" -F "risk_level=1.0" -F "max_weight=0.15" \
    -F "min_observations=100" -F "max_observations=10"
else
  for id in AUTH01 AUTH02 AUTH03 AUTH04 AUTH05 AUTH06 AUTH07 AUTH08; do
    record SKIP "$id" adversarial "API key/override policy tests" "keys not configured for harness environment"
  done
fi

# ---------------------------------------------------------------------------
# Stress, soak, fuzz, and rate/quota/concurrency tests
# ---------------------------------------------------------------------------
run_stress
run_soak
run_fuzz
limit_tests

# ---------------------------------------------------------------------------
# Cyber assessment
# ---------------------------------------------------------------------------
cyber_checks

echo
echo "Harness run finished: PASS=$(grep -c $'^PASS\t' "$RESULTS_TSV" || true) FAIL=$(grep -c $'^FAIL\t' "$RESULTS_TSV" || true) WARN=$(grep -c $'^WARN\t' "$RESULTS_TSV" || true) SKIP=$(grep -c $'^SKIP\t' "$RESULTS_TSV" || true)"
if grep -q $'^FAIL\t' "$RESULTS_TSV"; then
  exit 1
fi
exit 0
