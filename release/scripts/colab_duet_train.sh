#!/usr/bin/env bash
# Train an expert-Duet system (default duet_experts_a3p, id A3exp24p) on one
# Colab GPU, as job 466232 does on ciai. Colab has no SLURM, so this stands in
# for slurm/run.sbatch there. Run from release/ (Drive mounted at /content/drive):
#
#   bash scripts/colab_duet_train.sh setup    # pip deps + the bundled transformers fork
#   bash scripts/colab_duet_train.sh data     # POP909 cp4 tensors + the expert init, from HF_REPO
#   bash scripts/colab_duet_train.sh train    # restore last.ckpt from Drive, start training in the background
#   bash scripts/colab_duet_train.sh watch    # block while training runs; status + Drive mirror every MIRROR_MIN (30) min
#   bash scripts/colab_duet_train.sh status   # GPU, speed, last log lines, checkpoints
#   bash scripts/colab_duet_train.sh resume   # setup + data + train + watch, for a fresh runtime
#
# The ciai A3exp24 run was 4 GPUs x batch 8 (global 32); here 16 x ACCUM_GRAD 2.

# The init ckpt/init/duet_experts_init.ckpt on HF was built with router prior 4
# and per-stream LNs (init script defaults), i.e. the same file a3p builds for
# ROUTER_PRIOR=4.0 STREAM_LN=1, so it is reused under a3p's name.
# Knobs: SYSTEM (duet_experts_a3p), DRIVE (MyDrive/duet_experts_a3p),
#   MIRROR_MIN, BATCH_SIZE (16), ACCUM_GRAD (2), MAX_LR (1.4e-4), LR_TOTAL_STEPS (12000),
#   SELF_COND_PROB (0.5), VAL_GEN_EVERY (1000), FREEZE_LOCAL (0),
#   FREEZE_LOCAL (2), STREAM_LN (1), ROUTER_PRIOR (4.0), RUN_TAG (colab),
#   HF_REPO (c0smic1atte/duet-experts-a3).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"
# Without a Drive mount (it needs the owner's click), everything stays on the
# runtime under /content/xattn_nodrive; mount Drive later and run `mirror`
# with the default DRIVE to copy the checkpoints over.
if [[ -z "${DRIVE:-}" ]]; then
    if mountpoint -q /content/drive 2>/dev/null; then DRIVE=/content/drive/MyDrive/duet_experts_a3p
    else DRIVE=/content/a3p_nodrive; echo "[colab_duet_train] Drive not mounted: using $DRIVE"; fi
fi
SYSTEM="${SYSTEM:-duet_experts_a3p}"
# defaults: the Dec 9 recipe (SELF_COND_PROB 0.5) at A3exp24's effective batch 32 on one
# A100 80GB: 16 x ACCUM_GRAD 2 (batch 32 in one step does not fit; a T4 fits 4)
export BATCH_SIZE="${BATCH_SIZE:-16}" ACCUM_GRAD="${ACCUM_GRAD:-2}" MAX_LR="${MAX_LR:-1.4e-4}" LR_TOTAL_STEPS="${LR_TOTAL_STEPS:-12000}"
export SELF_COND_PROB="${SELF_COND_PROB:-0.5}" VAL_GEN_EVERY="${VAL_GEN_EVERY:-1000}"
export FREEZE_LOCAL="${FREEZE_LOCAL:-0}" STREAM_LN="${STREAM_LN:-1}" ROUTER_PRIOR="${ROUTER_PRIOR:-4.0}"
export RUN_TAG="${RUN_TAG:-colab_sc5}" HF_REPO="${HF_REPO:-c0smic1atte/duet-experts-a3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
RUN="m2c_duet_block_diffusion_v1.2_large_gnl12_${SYSTEM}_melchord_${RUN_TAG}_batch_${BATCH_SIZE}_schedule"
PROC='cp_transformer_m2c_duet_block_diffusion\.py'   # not the _combined.py inference
LOG="$REL/logs/colab_${SYSTEM}.log"
mkdir -p "$REL/logs" "$DRIVE/ckpt/$RUN" "$DRIVE/logs"

setup() {
    pip -q install lightning pytorch_lightning pretty_midi mido joblib huggingface_hub tensorboard "setuptools<81" 2>&1 | grep -v -i warning || true
    bash scripts/setup_transformers.sh
}

data() {
    local need=0 f bb=ckpt/cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt
    [[ -f "$D/$bb" ]] || python -c "from huggingface_hub import hf_hub_download as h; h('c0smic1atte/duet-melchord-dense', '${bb#ckpt/}', local_dir='$D/ckpt')"
    for f in data/pop909_melody_cp4_v2.pt data/pop909_chord_cp4_v2.pt ckpt/init/duet_experts_init.ckpt; do
        [[ -f "$D/$f" ]] || need=1
    done
    (( need )) && bash scripts/download.sh 'data/*' 'ckpt/init/duet_experts_init.ckpt'
    local init="$D/ckpt/init/duet_experts_a3p_prior${ROUTER_PRIOR}_ln${STREAM_LN}_init.ckpt"
    if [[ "$SYSTEM" == duet_experts_a3p && ! -f "$init" ]]; then
        [[ "$ROUTER_PRIOR" == 4.0 && "$STREAM_LN" == 1 ]] || {
            echo "[data] only ROUTER_PRIOR=4.0 STREAM_LN=1 matches duet_experts_init.ckpt" >&2; exit 1; }
        cp "$D/ckpt/init/duet_experts_init.ckpt" "$init"
    fi
    ls -la "$D/data" "$D/ckpt/init"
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
    if pgrep -f "$PROC" >/dev/null; then echo "[train] already running"; return; fi
    mkdir -p "$D/ckpt/$RUN"
    if [[ ! -f "$D/ckpt/$RUN/last.ckpt" && -f "$DRIVE/ckpt/$RUN/last.ckpt" ]]; then
        echo "[train] restoring checkpoints from Drive"
        cp "$DRIVE/ckpt/$RUN/"*.ckpt "$D/ckpt/$RUN/"
    fi
    # own session: interrupting the notebook cell (to mount Drive, say) leaves training running
    setsid nohup bash scripts/train.sh "$SYSTEM" >> "$LOG" 2>&1 < /dev/null &
    echo "[train] started (pid $!), log $LOG"
}

status() {
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
    pgrep -f "$PROC" >/dev/null && echo "[status] training is running" || echo "[status] training is NOT running"
    tail -c 3000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -n 6 || true
    ls -la "$D/ckpt/$RUN" 2>/dev/null | tail -n +2 || true
}

watch() {
    sleep 60
    local last=$(date +%s)
    while pgrep -f "$PROC" >/dev/null; do
        sleep 300
        status | tail -n 4
        if (( $(date +%s) - last >= ${MIRROR_MIN:-30} * 60 )); then mirror || true; last=$(date +%s); fi
    done
    mirror || true
    echo "[watch] training stopped"; status
}

case "${1:?usage: colab_duet_train.sh setup|data|train|watch|status|mirror|resume}" in
    setup) setup ;;
    data) data ;;
    train) train ;;
    watch) watch ;;
    status) status ;;
    mirror) mirror ;;
    resume) setup; data; train; watch ;;
    *) echo "unknown stage $1" >&2; exit 1 ;;
esac
