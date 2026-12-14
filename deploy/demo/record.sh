#!/usr/bin/env bash
# Records the demo video: journeys A, B and C in a real browser against the
# Compose stack, with data from the API only.
#   docker compose -f deploy/compose.yaml up -d --build --wait
#   deploy/demo/record.sh [output.webm]
# Creates two demo accounts (admin, viewer) and registers a benign demo
# model. Run it on a fresh stack: it is not meant for a production database.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out="${1:-$repo/frontend/demo-results/trojantrace-demo.webm}"
COMPOSE=(docker compose -f "$repo/deploy/compose.yaml" -f "$repo/deploy/demo.yaml")

token() {
  "${COMPOSE[@]}" run --rm -T api user add --name "demo-$1-$RANDOM" --role "$1" 2>/dev/null | tail -n 1 | tr -d '\r'
}
admin="$(token admin)"
viewer="$(token viewer)"
for t in "$admin" "$viewer"; do
  [[ "$t" =~ ^tt_[A-Za-z0-9_-]{20,}$ ]] || { echo "user add did not print a token" >&2; exit 1; }
done

printf '%s\n' "$admin" | "${COMPOSE[@]}" --profile demo run --rm -T demo-seed

cd "$repo/frontend"
rm -rf demo-results
TT_DEMO_ADMIN_TOKEN="$admin" TT_DEMO_VIEWER_TOKEN="$viewer" \
  npx playwright test --config playwright.demo.config.ts --trace off
video="$(find demo-results -name '*.webm' | head -n 1)"
[[ -n "$video" ]] || { echo "no video was recorded" >&2; exit 1; }
mkdir -p "$(dirname "$out")"
[[ "$video" -ef "$out" ]] || cp "$video" "$out"
echo "demo video: $out"
