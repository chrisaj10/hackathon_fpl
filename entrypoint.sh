#!/usr/bin/env bash
# Weekly pipeline entrypoint for the Azure Container Apps Job.
# Runs inside the image; reads/writes data/ and artifacts/ on the mounted
# Azure Files share. Any non-zero exit fails the job run (visible in logs).
set -euo pipefail

echo "[fpl-bot] $(date -u) starting weekly run"

echo "[fpl-bot] refresh: fetching live FPL + FotMob data"
uv run --no-dev fpl-bot refresh

echo "[fpl-bot] predict: scoring next five fixtures"
uv run --no-dev fpl-bot predict

# The LLM strategist step (Azure OpenAI) will be added here later.

echo "[fpl-bot] $(date -u) done"
