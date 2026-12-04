# Architecture

Status: design only, except `packages/common`. Section G of the [Phase 0 plan](PHASE0_PLAN.md) is the source of truth until components are built; this file is updated as each one lands.

## Core rule

A trusted **control plane** (FastAPI, PostgreSQL, Next.js) never loads model weights or untrusted datasets. All model and dataset work happens in **sandboxed workers** that return structured, hashed results.

## Components

| Component | Location | Status |
| --- | --- | --- |
| Shared library: hashing, logging | `packages/common` | Implemented (M0) |
| Control plane API | `backend/` | Planned (M4, M5) |
| Sandboxed ML worker | `worker/` | Planned (M5) |
| ML research code | `ml/` | Planned (M2 onwards) |
| Dashboard | `frontend/` | Planned (M13) |

## Why a uv workspace

Each component is a separate workspace member with its own dependencies. This lets the API package be installed without torch, so model-loading code cannot be imported into the control plane by accident.

## Integrity vs. behavior

`trojantrace_common.hashing` proves that bytes are unchanged since registration. It does not and cannot show that a model is free of backdoors. Behavioral evidence comes from later modules.
