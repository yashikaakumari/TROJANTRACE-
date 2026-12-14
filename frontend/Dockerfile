# Dashboard image: the Next.js standalone server, run as a non-root user.
# Built from this folder:
#   docker build -t trojantrace-dashboard frontend
# Behind a TLS-intercepting proxy, pass its CA as a build secret; it is used
# for downloads only and never stored in the image:
#   docker build --secret id=build_ca,src=/path/to/ca.pem ...
# deploy/compose.yaml adds the runtime limits.

# node:22-bookworm-slim, pinned by digest (multi-arch index) on 2026-12-14.
ARG NODE_IMAGE=node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070

FROM ${NODE_IMAGE} AS build
ENV NEXT_TELEMETRY_DISABLED=1 \
    TT_STANDALONE=1
WORKDIR /app
COPY package.json package-lock.json .npmrc ./
# .npmrc turns install scripts off.
RUN --mount=type=secret,id=build_ca,required=false \
    if [ -f /run/secrets/build_ca ]; then export npm_config_cafile=/run/secrets/build_ca; fi \
    && npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM ${NODE_IMAGE}
# Apply Debian security updates published after the base image was built
# (the image scan in CI fails on fixable high or critical findings).
RUN apt-get update --error-on=any \
    && apt-get upgrade --yes --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
# The server needs node only: remove npm, npx and corepack, and the image's
# default user, then add the same uid the other services use.
RUN rm -rf /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/corepack \
        /usr/local/bin/npm /usr/local/bin/npx /usr/local/bin/corepack \
    && userdel --remove node 2>/dev/null; \
    groupadd --gid 10001 tt \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin tt
WORKDIR /app
# Owned by root, so the server cannot change its own code.
COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
USER 10001:10001
EXPOSE 3000
CMD ["node", "server.js"]
