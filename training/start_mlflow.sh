#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mlflow server \
    --host 0.0.0.0 \
    --port 5001 \
    --backend-store-uri "sqlite:///mlflow.db" \
    --default-artifact-root "./mlartifacts" \
    --allowed-hosts "*" \
    --cors-allowed-origins "*"
