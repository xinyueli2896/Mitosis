#!/usr/bin/env bash
# Train the cross-attention-only ablation (train.sh xattn_only, id C1) on one
# Colab GPU. Colab has no SLURM, so this stands in for slurm/run.sbatch there.
# Run from the repo's release/ folder with Google Drive mounted at /content/drive:
#
#   bash scripts/colab_xattn.sh setup    # pip deps + the bundled transformers fork
#   bash scripts/colab_xattn.sh data     # POP909 tensors + backbone (from Drive, else built/fetched, then saved to Drive)
#   bash scripts/colab_xattn.sh train    # restore last.ckpt from Drive, start training in the background
#   bash scripts/colab_xattn.sh watch    # block while training runs; status + Drive mirror every MIRROR_MIN (30) min
#   bash scripts/colab_xattn.sh status   # GPU, speed, last log lines, checkpoints
#   bash scripts/colab_xattn.sh resume   # setup + data + train + watch, for a fresh runtime
#
# Checkpoints are written to the runtime's local disk. The mirror copies only
# the run's top-k checkpoints (save_top_k, default 2, by val_loss) and
# last.ckpt to $DRIVE/ckpt/<run>/, and removes top-k files that dropped out,
# so Drive holds at most top-k + 1 checkpoints. Each copy goes through a .tmp
# name and replaces the old file in one rename.
#
# The recipe is A1's on 2 GPUs x batch 4: here one GPU at BATCH_SIZE=8 (same
# global batch, same run-dir name) and MAX_LR=7e-5 (A1's two-GPU rate), 50k steps.
# Knobs: DRIVE (MyDrive/mitosis_xattn), MIRROR_MIN (30), BATCH_SIZE, MAX_LR,
#   LR_TOTAL_STEPS, HF_REPO (c0smic1atte/duet-melchord-dense, the backbone).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"
# Without a Drive mount (it needs the owner's click), everything stays on the
# runtime under /content/xattn_nodrive; mount Drive later and run `mirror`
# with the default DRIVE to copy the checkpoints over.
if [[ -z "${DRIVE:-}" ]]; then
    if mountpoint -q /content/drive 2>/dev/null; then DRIVE=/content/drive/MyDrive/mitosis_xattn
    else DRIVE=/content/xattn_nodrive; echo "[colab_xattn] Drive not mounted: using $DRIVE"; fi
fi
export BATCH_SIZE="${BATCH_SIZE:-8}" MAX_LR="${MAX_LR:-7e-5}" LR_TOTAL_STEPS="${LR_TOTAL_STEPS:-50000}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BACKBONE_FILE=cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt
RUN="m2c_intra_cross_attn_v1.0_large_gnl12_melchord_xattn_only_batch_${BATCH_SIZE}_schedule"
LOG="$REL/logs/colab_xattn.log"
mkdir -p "$REL/logs" "$DRIVE/ckpt/$RUN" "$DRIVE/data" "$DRIVE/logs"

setup() {
    pip -q install lightning pytorch_lightning pretty_midi mido joblib huggingface_hub tensorboard "setuptools<81" 2>&1 | grep -v -i warning || true
    bash scripts/setup_transformers.sh
}

data() {
    mkdir -p "$D/data" "$D/ckpt"
    local f
    for f in "$DRIVE"/data/pop909_*_cp4_v2*; do
        [[ -f "$f" && ! -f "$D/data/${f##*/}" ]] && cp "$f" "$D/data/"
    done
    if [[ ! -f "$D/data/pop909_melody_cp4_v2.pt" || ! -f "$D/data/pop909_chord_cp4_v2.pt" ]]; then
        [[ -d /content/POP909-Dataset ]] || git clone -q --depth 1 https://github.com/music-x-lab/POP909-Dataset /content/POP909-Dataset
        POP909_RAW=/content/POP909-Dataset/POP909 bash scripts/prepare_data.sh train
        cp "$D"/data/pop909_melody_cp4_v2* "$D"/data/pop909_chord_cp4_v2* "$DRIVE/data/"
    fi
    if [[ ! -f "$D/ckpt/$BACKBONE_FILE" ]]; then
        if [[ -f "$DRIVE/$BACKBONE_FILE" ]]; then
            cp "$DRIVE/$BACKBONE_FILE" "$D/ckpt/$BACKBONE_FILE"
        else
            python - "${HF_REPO:-c0smic1atte/duet-melchord-dense}" "$BACKBONE_FILE" "$D/ckpt" <<'PY'
import os, shutil, sys
from huggingface_hub import hf_hub_download
repo, name, dst = sys.argv[1:]
p = hf_hub_download(repo, name, token=os.environ.get('HF_TOKEN') or None)
shutil.copy(p, os.path.join(dst, name))
PY
            cp "$D/ckpt/$BACKBONE_FILE" "$DRIVE/$BACKBONE_FILE"
        fi
    fi
    ls -la "$D/data" "$D/ckpt/$BACKBONE_FILE"
}

mirror() {   # top-k (metric-tagged) + last.ckpt of the local run dir -> Drive; drop stale top-k on Drive
    local src="$D/ckpt/$RUN" dst="$DRIVE/ckpt/$RUN" f n
    [[ -d "$src" ]] || return 0
    for f in "$src"/*.ckpt; do
        [[ -f "$f" ]] || continue
        n="${f##*/}"
        [[ "$n" == *.fin.ckpt ]] && continue        # weights-only final save; the top-k cover it
        # last.ckpt changes every save; a top-k file never changes once written
        [[ "$n" != last.ckpt && -f "$dst/$n" ]] && continue
        cp "$f" "$dst/$n.tmp" && mv -f "$dst/$n.tmp" "$dst/$n"
    done
    for f in "$dst"/*.ckpt; do
        [[ -f "$f" ]] || continue
        n="${f##*/}"
        [[ "$n" == last.ckpt || -f "$src/$n" ]] || rm -f "$f"
    done
    cp "$LOG" "$DRIVE/logs/" 2>/dev/null || true
    echo "[mirror] $(date -u +%H:%M) Drive: $(ls "$dst" | tr '\n' ' ')"
}

train() {
    if pgrep -f cp_transformer_m2c_intra_cross_attn.py >/dev/null; then echo "[train] already running"; return; fi
    mkdir -p "$D/ckpt/$RUN"
    if [[ ! -f "$D/ckpt/$RUN/last.ckpt" && -f "$DRIVE/ckpt/$RUN/last.ckpt" ]]; then
        echo "[train] restoring checkpoints from Drive"
        cp "$DRIVE/ckpt/$RUN/"*.ckpt "$D/ckpt/$RUN/"
    fi
    # own session: interrupting the notebook cell (to mount Drive, say) leaves training running
    setsid nohup bash scripts/train.sh xattn_only >> "$LOG" 2>&1 < /dev/null &
    echo "[train] started (pid $!), log $LOG"
}

status() {
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
    pgrep -f cp_transformer_m2c_intra_cross_attn.py >/dev/null && echo "[status] training is running" || echo "[status] training is NOT running"
    tail -c 3000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -n 6 || true
    ls -la "$D/ckpt/$RUN" 2>/dev/null | tail -n +2 || true
}

watch() {
    sleep 60
    local last=$(date +%s)
    while pgrep -f cp_transformer_m2c_intra_cross_attn.py >/dev/null; do
        sleep 300
        status | tail -n 4
        if (( $(date +%s) - last >= ${MIRROR_MIN:-30} * 60 )); then mirror || true; last=$(date +%s); fi
    done
    mirror || true
    echo "[watch] training stopped"; status
}

case "${1:?usage: colab_xattn.sh setup|data|train|watch|status|mirror|resume}" in
    setup) setup ;;
    data) data ;;
    train) train ;;
    watch) watch ;;
    status) status ;;
    mirror) mirror ;;
    resume) setup; data; train; watch ;;
    *) echo "unknown stage $1" >&2; exit 1 ;;
esac
