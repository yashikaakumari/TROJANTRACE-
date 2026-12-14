#!/usr/bin/env bash
# Checks a running Compose stack from the outside: TLS, login, cookie flags,
# security headers, network isolation and container hardening.
#   docker compose -f deploy/compose.yaml up -d --build --wait
#   deploy/smoke.sh
# Creates a throwaway viewer account. Exits non-zero on the first failure.
set -euo pipefail

cd "$(dirname "$0")"
COMPOSE=(docker compose -f compose.yaml)
PORT="${TT_HTTPS_PORT:-8443}"
BASE="https://localhost:${PORT}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

pass() { printf 'ok    %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1" >&2; exit 1; }

# Trust only Caddy's local CA, never skip verification.
"${COMPOSE[@]}" exec -T proxy cat /data/caddy/pki/authorities/local/root.crt > "$WORK/root.crt"
CURL=(curl --silent --show-error --cacert "$WORK/root.crt" --max-time 10)

headers="$("${CURL[@]}" -D - -o /dev/null "$BASE/login" | tr -d '\r')"
grep -qi '^HTTP/[0-9.]* 200' <<<"$headers" || fail "login page over HTTPS"
pass "login page over HTTPS with a certificate from the stack's CA"
grep -qi '^strict-transport-security: max-age=' <<<"$headers" || fail "HSTS header"
grep -qi "^content-security-policy: default-src 'self'" <<<"$headers" || fail "CSP header"
grep -qi '^x-frame-options: DENY' <<<"$headers" || fail "X-Frame-Options header"
if grep -qi '^server:' <<<"$headers"; then fail "Server header is hidden"; fi
pass "HSTS, CSP and X-Frame-Options present; no Server header"

if curl --silent --max-time 10 -o /dev/null "$BASE/login"; then
  fail "a client without the CA must refuse the certificate"
fi
pass "a client that does not trust the CA refuses the connection"

token="$("${COMPOSE[@]}" run --rm -T api user add --name "smoke-$RANDOM" --role viewer 2>/dev/null | tail -n 1 | tr -d '\r')"
[[ "$token" =~ ^tt_[A-Za-z0-9_-]{20,}$ ]] || fail "user add printed a token"

login="$("${CURL[@]}" -D - -o /dev/null -H "Origin: $BASE" --data-urlencode "token=$token" "$BASE/session" | tr -d '\r')"
grep -qi '^HTTP/[0-9.]* 303' <<<"$login" || fail "login answers 303"
grep -qi '^location: /$' <<<"$login" || fail "login redirects home"
cookie="$(grep -i '^set-cookie: tt_session=' <<<"$login")" || fail "session cookie set"
for flag in Secure HttpOnly 'SameSite=strict'; do
  grep -qi "; $flag" <<<"$cookie" || fail "session cookie has $flag"
done
pass "login through Caddy sets a Secure, HttpOnly, SameSite=Strict cookie"

value="$(sed -E 's/^[^:]*: tt_session=([^;]*).*/\1/I' <<<"$cookie")"
page="$("${CURL[@]}" -H "Cookie: tt_session=$value" "$BASE/")"
grep -q 'data-testid="role">viewer<' <<<"$page" || fail "dashboard shows the viewer's role from the API"
grep -q 'Published results' <<<"$page" || fail "overview rendered"
pass "the dashboard reaches the API over private TLS and renders the overview"

cross="$("${CURL[@]}" -o /dev/null -w '%{http_code}' -H 'Origin: https://evil.example' --data-urlencode "token=$token" "$BASE/session")"
[[ "$cross" == 403 ]] || fail "cross-site login refused (got $cross)"
pass "a cross-site login post is refused"

for svc in setup db api dashboard; do
  bindings="$(docker inspect --format '{{json .HostConfig.PortBindings}}' "$("${COMPOSE[@]}" ps -a -q "$svc")")"
  [[ "$bindings" == '{}' || "$bindings" == null ]] || fail "$svc publishes no port (got $bindings)"
done
pass "only the proxy publishes a port"

# From inside the dashboard: the API answers only over TLS, the database is
# on another network, and there is no route to the internet.
probe() {
  "${COMPOSE[@]}" exec -T dashboard node -e "$1" 2>/dev/null
}
probe "fetch('http://api:8443/me').then(() => process.exit(1), () => process.exit(0))" \
  || fail "the API refuses plain HTTP"
probe "require('net').connect(5432, 'db').on('connect', () => process.exit(1)).on('error', () => process.exit(0))" \
  || fail "the dashboard cannot reach the database"
probe "fetch('https://example.com', {signal: AbortSignal.timeout(5000)}).then(() => process.exit(1), () => process.exit(0))" \
  || fail "the dashboard has no route to the internet"
pass "API is TLS only; dashboard cannot reach the database or the internet"

for svc in setup db api dashboard proxy; do
  id="$("${COMPOSE[@]}" ps -a -q "$svc")"
  [[ -n "$id" ]] || fail "$svc container exists"
  read -r ro caps nnp user < <(docker inspect --format \
    '{{.HostConfig.ReadonlyRootfs}} {{json .HostConfig.CapDrop}} {{json .HostConfig.SecurityOpt}} {{.Config.User}}' "$id")
  [[ "$ro" == true ]] || fail "$svc has a read-only root filesystem"
  [[ "$caps" == '["ALL"]' ]] || fail "$svc drops all capabilities (got $caps)"
  [[ "$nnp" == *no-new-privileges* ]] || fail "$svc sets no-new-privileges"
  [[ "$user" == 10001:10001 ]] || fail "$svc runs as 10001 (got $user)"
  if docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$id" | grep -qiE 'password=|secret=|token='; then
    fail "$svc has no secret in its environment"
  fi
done
pass "every container: read-only root, no capabilities, no-new-privileges, uid 10001, no secrets in env"

echo "all smoke checks passed"
