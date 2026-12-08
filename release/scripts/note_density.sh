#!/bin/bash
# Stage wrapper for note_density.py (melody/chord notes per bar vs ground truth):
#   sbatch -p cscc-cpu-p -q cscc-cpu-qos --time=0:20:00 slurm/run.sbatch note_density.sh <samples root>... <prompts dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python scripts/note_density.py "$@"
