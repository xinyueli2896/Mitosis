#!/usr/bin/env bash
# Step of each saved expert checkpoint and its validation-loss curve
# (first / min / last), to tell whether expert_mel / expert_chord
# finished learning within their schedule. CPU only.
#
#   sbatch -p <cpu partition> --time=00:20:00 slurm/run.sbatch check_experts.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
python check_experts.py
