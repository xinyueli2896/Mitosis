#!/bin/bash
# Stage wrapper for melody_profile.py (melody dropout: silent bars, per-chunk density vs ground truth):
#   sbatch -p cscc-cpu-p -q cscc-cpu-qos --time=0:30:00 slurm/run.sbatch melody_profile.sh <samples root>... <prompts dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python scripts/melody_profile.py "$@"
