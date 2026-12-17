#!/bin/bash
# Run the three studies. Usage: bash run_all.sh [python-interpreter] [study-number]
# Example: bash run_all.sh ~/venvs/vbn/bin/python 2     (only Study 2)
set -e
cd "$(dirname "$0")"
PY="${1:-python3}"
ONLY="${2:-all}"
if [ "$ONLY" = "all" ] || [ "$ONLY" = "1" ]; then "$PY" customer_lifecycle_economics.py; fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "2" ]; then "$PY" vbn_commercial_feasibility.py; fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "3" ]; then "$PY" screening_robustness.py; fi
