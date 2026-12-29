#!/bin/bash
# Melody metrics of a trained Duet under several decode schedules
# (duet/decode_schedules.py):
#   sbatch --gpus=1 ... slurm/run.sbatch decode_schedules.sh <ckpt or run dir> [...]
# SCHEDULES (ctc_alt,ctc_m,ctc_c,refine), N (8 val windows), SEEDS (0).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export MELCHORD_CP=4
CK=(); for c in "$@"; do CK+=(--ckpt "$c"); done
python decode_schedules.py "${CK[@]}" --schedules "${SCHEDULES:-ctc_alt,ctc_m,ctc_c,refine}" \
    --n "${N:-8}" --seeds "${SEEDS:-0}"
