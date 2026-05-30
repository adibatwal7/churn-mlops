#!/usr/bin/env bash
# start_airflow.sh · Launch Airflow in standalone mode.
#
# `airflow standalone` runs the scheduler + webserver + metadata DB in a
# single process — perfect for local development. It prints an admin
# username and password on first launch (also saved to
# airflow/standalone_admin_password.txt).
#
# Open the UI at http://localhost:8080
#
# USAGE:  bash airflow/start_airflow.sh

set -euo pipefail
cd "$(dirname "$0")/.."          # project root
PROJECT_ROOT="$(pwd)"

export AIRFLOW_HOME="$PROJECT_ROOT/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$AIRFLOW_HOME/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False

source "$PROJECT_ROOT/.venv-airflow/bin/activate"

echo "Starting Airflow standalone..."
echo "UI will be at http://localhost:8080"
echo "Login details print below on first run (and save to"
echo "  airflow/simple_auth_manager_passwords.json.generated)"
echo ""

airflow standalone
