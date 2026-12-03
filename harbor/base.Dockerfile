# Shared base image for the apin Harbor Agent Benchmark v2 tasks (lanes O, C1, C2, C3).
#
# Do not build this file against the repository root. Build it with
#   uv run python scripts/build_harbor_base.py
# which stages a sealed build context (an allowlist: harness, codex, the release gate, the
# posterior lanes' documents and starting code, the panel models with their references and only
# shipped data, pyproject.toml, uv.lock) and builds apin-harbor-base:<release> from it.

ARG APIN_PYTHON_IMAGE=python:3.12-slim

# Builder: compile the panel models into BridgeStan libraries with the image's own toolchain.
# Only /opt/apin/prebuilt leaves this stage; the BridgeStan source tree and the compiler do not.
FROM ${APIN_PYTHON_IMAGE} AS builder
ENV UV_LINK_MODE=copy UV_PYTHON=3.12 UV_PYTHON_DOWNLOADS=never APIN_MAKE_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends build-essential make curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
RUN uv sync --frozen && uv run python scripts/build_harbor_base.py --prebuild-only /opt/apin/prebuilt

FROM ${APIN_PYTHON_IMAGE}

ARG APIN_BENCH_RELEASE=unset
LABEL org.numenomics.apin.bench-release=$APIN_BENCH_RELEASE

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=3.12 \
    UV_PYTHON_DOWNLOADS=never \
    APIN_BENCH_RELEASE=$APIN_BENCH_RELEASE \
    APIN_PREBUILT_DIR=/opt/apin/prebuilt

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
COPY --from=builder /opt/apin/prebuilt /opt/apin/prebuilt
# A model library names Stan Math's TBB (NEEDED libtbb.so.2) with a RUNPATH into the builder's
# BridgeStan tree, which this stage does not have. harness/stan_library.py::library() loads the
# manifest-checked copy first; installing it on the default search path also covers any other loader.
RUN cp /opt/apin/prebuilt/libtbb.so.2 /usr/local/lib/libtbb.so.2 && ldconfig

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY . .
# Install the project itself, then pin uv to the finished environment: the agent and
# verifier phases run without open network, so `uv run` must use .venv as built and
# never resolve, rebuild or download.
# Smoke: every panel model loads from the prebuilt libraries alone (no BridgeStan tree here).
RUN uv sync --frozen \
    && BRIDGESTAN=/nonexistent uv run python scripts/build_harbor_base.py --smoke-prebuilt \
    && rm -rf Dockerfile scripts build && mkdir -p /logs/verifier
ENV UV_OFFLINE=1 \
    UV_NO_SYNC=1
