#!/usr/bin/env bash
# Per-stream validation scoring (score_val.sh) on one Colab GPU, for the
# expert-Duet checkpoints and inits that hf_upload.sh put on HF_REPO
# together with the POP909 cp4 training tensors (data/pop909_*_cp4_v2*).
#
#   export HF_REPO=<owner>/<repo>
#   bash scripts/colab_score.sh            # setup + fetch + score; log in logs/colab_score.log
#
# DRIVE=<dir> also copies the log there.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"; LOG="$REL/logs/colab_score.log"
: "${HF_REPO:?export HF_REPO=<owner>/<repo>}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$REL/logs"
[[ "${SKIP_SETUP:-0}" == 1 ]] || pip -q install lightning pytorch_lightning pretty_midi mido joblib huggingface_hub tensorboard "setuptools<81" 2>&1 | grep -v -i warning || true
[[ "${SKIP_SETUP:-0}" == 1 ]] || bash scripts/setup_transformers.sh
bash scripts/download.sh 'ckpt/*' 'data/*'
CK=()
for c in ckpt/init/duet_experts_a3_init.ckpt ckpt/init/duet_experts_init.ckpt \
         ckpt/m2c_duet_block_diffusion_v1.2_large_gnl12_duet_experts_a3_melchord_batch_32_schedule \
         ckpt/m2c_duet_block_diffusion_v1.2_large_gnl12_duet_experts_melchord_batch_8_schedule; do
    [[ -e "$D/$c" ]] && CK+=("$D/$c") || echo "[colab_score] missing $c, skipped"
done
N_BATCHES="${N_BATCHES:-25}" bash scripts/score_val.sh "${CK[@]}" 2>&1 | tee "$LOG"
[[ -n "${DRIVE:-}" ]] && mkdir -p "$DRIVE" && cp "$LOG" "$DRIVE/" || true
grep "score\]" "$LOG"
