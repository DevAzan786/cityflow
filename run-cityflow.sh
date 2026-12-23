#!/bin/bash

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Starting CityFlow..."

# Activate Python environment
source "$PROJECT_DIR/.venv/bin/activate"

# Run the complete simulation and benchmarks
cd "$PROJECT_DIR"
python -m cityflow.run --profile full --dataset islamabad

# Start the dashboard
cd "$PROJECT_DIR/dashboard"

echo "Starting CityFlow Dashboard..."
CITYFLOW_RESULTS_DIR="$PROJECT_DIR/outputs/local" npm run dev -- --host 0.0.0.0 --force
