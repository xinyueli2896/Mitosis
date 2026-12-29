#!/bin/bash
# Decode-path vs forward() consistency of Duet block-diffusion checkpoints
# (dual_local wiring check, see duet/check_decode_consistency.py):
#   sbatch --gpus=1 ... slurm/run.sbatch check_decode.sh <ckpt or run dir> [...]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export MELCHORD_CP=4
nvidia-smi -L || true
CK=(); for c in "$@"; do CK+=(--ckpt "$c"); done
python check_decode_consistency.py "${CK[@]}" --frames "${FRAMES:-8,40,120,250}"
