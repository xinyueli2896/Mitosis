#!/bin/bash
# Per-stream validation diagnostics (CE and empty-frame rate, melody vs
# chord) for one or more Duet block-diffusion checkpoints or run dirs:
#   sbatch --gres=gpu:1 ... slurm/run.sbatch score_val.sh <ckpt or run dir> [...]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export MELCHORD_CP=4
echo "[score_val] host $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
nvidia-smi -L || true
python -c "import torch; print('[score_val] torch sees', torch.cuda.device_count(), 'GPU(s)')"
CK=(); for c in "$@"; do CK+=(--ckpt "$c"); done
python score_val_streams.py "${CK[@]}" --n_batches "${N_BATCHES:-25}"
