#!/usr/bin/env bash
# setup_airflow.sh · One-time Airflow setup for ChurnGuard.
#
# Airflow is heavy and pins specific dependency versions, so we install
# it into its OWN virtualenv (.venv-airflow) to avoid clashing with the
# project's main .venv. The DAG calls the project's .venv python for the
# actual ML work, so the two environments stay cleanly separated.
#
# USAGE:  bash airflow/setup_airflow.sh

set -euo pipefail
cd "$(dirname "$0")/.."          # project root
PROJECT_ROOT="$(pwd)"

echo "Project root: $PROJECT_ROOT"

# ── 1. Airflow home points at our airflow/ folder ───────────
export AIRFLOW_HOME="$PROJECT_ROOT/airflow"
echo "AIRFLOW_HOME=$AIRFLOW_HOME"

# ── 2. Dedicated venv for Airflow ───────────────────────────
if [ ! -d "$PROJECT_ROOT/.venv-airflow" ]; then
    echo "Creating Airflow virtualenv..."
    python3 -m venv "$PROJECT_ROOT/.venv-airflow"
fi
source "$PROJECT_ROOT/.venv-airflow/bin/activate"

# ── 3. Install Airflow with version-matched constraints ─────
# Airflow REQUIRES the constraints file or pip resolves incompatible
# versions. This is the officially supported install method.
AIRFLOW_VERSION=2.9.1
PYTHON_VERSION="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
CONSTRAINTS="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"

echo "Installing Airflow ${AIRFLOW_VERSION} for Python ${PYTHON_VERSION}..."
pip install --quiet "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINTS}"

# ── 4. Point Airflow at our dags/ folder, disable examples ──
export AIRFLOW__CORE__DAGS_FOLDER="$AIRFLOW_HOME/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False

echo ""
echo "✓ Airflow installed."
echo ""
echo "To start Airflow, run:"
echo "    bash airflow/start_airflow.sh"
