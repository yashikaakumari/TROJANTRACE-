# Control plane API image: the Model Health Passport API and its CLI, nothing
# from the ML stack (no torch). Built from the repository root:
#   docker build -f backend/Dockerfile -t trojantrace-api .
# Behind a TLS-intercepting proxy, pass its CA as a build secret; it is used
# for downloads only and never stored in the image:
#   docker build --secret id=build_ca,src=/path/to/ca.pem -f backend/Dockerfile ...
# deploy/compose.yaml adds the runtime limits (read-only root, no
# capabilities, no new privileges, memory and process limits).

# python:3.12-slim-bookworm, pinned by digest (multi-arch index) on 2026-12-14.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

FROM ${PYTHON_IMAGE} AS build
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
# The workspace needs every member's pyproject.toml to read uv.lock, but only
# the API and the shared library are installed.
COPY pyproject.toml uv.lock ./
COPY backend/pyproject.toml backend/pyproject.toml
COPY packages/common/pyproject.toml packages/common/pyproject.toml
COPY packages/ml/pyproject.toml packages/ml/pyproject.toml
COPY worker/pyproject.toml worker/pyproject.toml
COPY backend/src backend/src
COPY packages/common/src packages/common/src
RUN --mount=type=secret,id=build_ca,required=false \
    if [ -f /run/secrets/build_ca ]; then \
        export PIP_CERT=/run/secrets/build_ca SSL_CERT_FILE=/run/secrets/build_ca; \
    fi \
    && python -m pip install --no-cache-dir "uv==0.11.32" \
    && uv sync --frozen --no-dev --no-editable --package trojantrace-backend

FROM ${PYTHON_IMAGE}
# Apply Debian security updates published after the base image was built
# (the image scan in CI fails on fixable high or critical findings).
RUN apt-get update --error-on=any \
    && apt-get upgrade --yes --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
# Nothing installs packages at run time; remove the installer.
RUN python -m pip uninstall --yes pip \
    && groupadd --gid 10001 tt \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent \
        --shell /usr/sbin/nologin tt \
    && mkdir -p /quarantine /secrets /caddy-data \
    && chown 10001:10001 /quarantine /secrets /caddy-data \
    && chmod 0700 /quarantine /secrets /caddy-data
# Empty Docker volumes mounted on these folders take their owner (10001) from
# the image, so every service can run as 10001 without a root init step.
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
USER 10001:10001
WORKDIR /
ENTRYPOINT ["trojantrace-passport"]
CMD ["--help"]
