#!/usr/bin/env bash
# Train the Dec 9 expert-Duet recipe on a rented multi-GPU box (vast.ai or
# similar; no SLURM there, so this stands in for slurm/run.sbatch).
#
# Recipe: duet_experts_a3p (router prior 4, per-stream LNs, per-stream local
# modules) from the melody/chord expert init, SELF_COND_PROB 0.5 (1.0 made
# the melody collapse under ctc_alt), all local modules trained, global
# batch 32 = 4 GPUs x 8, MAX_LR 1.4e-4, 12k steps (A3exp24 peaked at 11.5k),
# free-running ctc_alt health sample every 1000 steps.
#
# On the instance (PyTorch image, 4x A100 80GB, >= 150 GB disk):
#   git clone -b claude/duet-cogen https://github.com/xinyueli2896/Mitosis.git && cd Mitosis/release
#   bash scripts/vast_train.sh setup     # pip deps + the patched transformers
#   bash scripts/vast_train.sh data      # backbone, POP909 cp4 tensors, expert init (public HF repos)
#   bash scripts/vast_train.sh train     # background (survives ssh logout); log logs/vast_train.log
#   bash scripts/vast_train.sh status    # GPUs, last log lines, val_gen metrics, checkpoints
#   HF_TOKEN=hf_... bash scripts/vast_train.sh upload   # best + last ckpt (slim) -> HF_REPO
#   bash scripts/vast_train.sh all       # setup + data + train
# C1 cross-attention-only ablation: SYSTEM=xattn_only bash scripts/vast_train.sh all
#   (1 GPU, batch 8, lr 7e-5, 50k schedule stopped at STOP_STEP=4000; log logs/vast_xattn.log)
# Knobs: SYSTEM, STOP_STEP (xattn_only), NGPU (all visible), BATCH_SIZE (per GPU; default 32/NGPU), MAX_LR, LR_TOTAL_STEPS,
#   SELF_COND_PROB, RUN_TAG (vast_sc5), HF_REPO (c0smic1atte/duet-experts-a3).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"
SYSTEM="${SYSTEM:-duet_experts_a3p}"
if [[ "$SYSTEM" == xattn_only ]]; then
    # C1 (rebuttal: cross-attention only, no drafts, no MoE). No draft slots,
    # so SELF_COND_PROB does not apply. Same recipe as the cluster run
    # (global batch 8, MAX_LR 7e-5, 50k-step LR schedule), stopped at
    # STOP_STEP: val loss bottomed at step 1k and only rose after.
    # One GPU is enough (batch 8 used 15.6 GB on an A100).
    export NGPU="${NGPU:-1}"
    export MAX_LR="${MAX_LR:-7e-5}" LR_TOTAL_STEPS="${LR_TOTAL_STEPS:-50000}" STOP_STEP="${STOP_STEP:-4000}"
    export BATCH_SIZE="${BATCH_SIZE:-$((8 / NGPU))}"
    export RUN_TAG="${RUN_TAG:-xattn_only}" HF_REPO="${HF_REPO:-c0smic1atte/duet-experts-a3}"
    LOG="$REL/logs/vast_xattn.log"; PROC='cp_transformer_m2c_intra_cross_attn\.py'
else
export MAX_LR="${MAX_LR:-1.4e-4}" LR_TOTAL_STEPS="${LR_TOTAL_STEPS:-12000}"
export SELF_COND_PROB="${SELF_COND_PROB:-0.5}" VAL_GEN_EVERY="${VAL_GEN_EVERY:-1000}"
export FREEZE_LOCAL="${FREEZE_LOCAL:-0}" STREAM_LN=1 ROUTER_PRIOR=4.0
# SYSTEM=duet_experts_v2: the same recipe + cross-pair low-rank Q/K/V, 2 shared
# backbone experts and staged alignment (train.sh knobs CROSS_LORA_RANK,
# SHARED_EXPERTS, SHARED_PRIOR, BRIDGE_WARMUP, BACKBONE_LR_MULT); same data.
if [[ "$SYSTEM" == duet_experts_v2 ]]; then
    # val_gen every 500 steps on 16 windows (melody + coordination metrics)
    RUN_TAG="${RUN_TAG:-vast_v2}"; VAL_GEN_EVERY="${VAL_GEN_EVERY_V2:-500}"; export VAL_GEN_EVERY VAL_GEN_N="${VAL_GEN_N:-16}"
fi
export RUN_TAG="${RUN_TAG:-vast_sc5}" HF_REPO="${HF_REPO:-c0smic1atte/duet-experts-a3}"
LOG="$REL/logs/vast_train.log"; PROC='cp_transformer_m2c_duet_block_diffusion\.py'
fi
mkdir -p "$REL/logs"
ngpu() { python -c "import torch; print(torch.cuda.device_count())"; }
rundir() {
    if [[ "$SYSTEM" == xattn_only ]]; then ls -d "$D"/ckpt/m2c_intra_cross_attn_*_"${RUN_TAG}"_batch_*_schedule 2>/dev/null | head -1
    else ls -d "$D"/ckpt/*"${SYSTEM}"*"${RUN_TAG}"_batch_* 2>/dev/null | head -1; fi
}

setup() {
    # full requirements (wandb is imported unconditionally); pins keep the transformers 4.49 fork happy
    python -m pip -q install -r requirements.txt "huggingface_hub>=0.26,<1.0" "tokenizers>=0.21,<0.22" "setuptools<81"
    bash scripts/setup_transformers.sh
    # import every module the training run loads (incl. lazy ones) so a missing package fails here
    (cd duet && python -c "
import cp_transformer_m2c_duet_block_diffusion, val_generate, moe_routing_monitor, dump_train_samples
import pytorch_lightning.loggers, lightning.pytorch.loggers, tensorboard, wandb, scipy, matplotlib, pretty_midi, mido, joblib
from pytorch_lightning.loggers import TensorBoardLogger
import torch; print('[setup] imports OK; torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())")
}

data() {
    local bb=cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt
    [[ -f "$D/ckpt/$bb" ]] || python -c "from huggingface_hub import hf_hub_download as h; h('c0smic1atte/duet-melchord-dense', '$bb', local_dir='$D/ckpt')"
    if [[ "$SYSTEM" == xattn_only ]]; then
        [[ -f "$D/data/pop909_melody_cp4_v2.pt" && -f "$D/data/pop909_chord_cp4_v2.pt" ]] || \
            HF_REPO=c0smic1atte/duet-experts-a3 bash scripts/download.sh 'data/*'
        ls -la "$D/data"; return
    fi
    [[ -f "$D/data/pop909_melody_cp4_v2.pt" && -f "$D/ckpt/init/duet_experts_init.ckpt" ]] || \
        HF_REPO=c0smic1atte/duet-experts-a3 bash scripts/download.sh 'data/*' 'ckpt/init/duet_experts_init.ckpt'
    # the HF expert init was built with router prior 4 + per-stream LNs = a3p's file
    # (xattn_only builds its own init from the backbone in train.sh)
    local init="$D/ckpt/init/duet_experts_a3p_prior4.0_ln1_init.ckpt"
    [[ -f "$init" ]] || cp "$D/ckpt/init/duet_experts_init.ckpt" "$init"
    # previous expert Duet (vast_sc5) val_gen MIDIs: the baseline for `coord`
    [[ -d "$D/temp/val_gen/$V1" ]] || HF_REPO=c0smic1atte/duet-experts-a3 bash scripts/download.sh "temp/val_gen/$V1/*" || true
    ls -la "$D/data" "$D/ckpt/init"
}

train() {
    if pgrep -f "$PROC" >/dev/null; then echo "[train] already running"; return; fi
    local n="${NGPU:-$(ngpu)}"
    export BATCH_SIZE="${BATCH_SIZE:-$((32 / n))}"   # keep the global batch at 32 (8 GPUs -> 4 each)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((n - 1)))}"
    echo "[train] $(date -u) $SYSTEM on $n GPU(s) x batch $BATCH_SIZE, lr $MAX_LR, SELF_COND_PROB ${SELF_COND_PROB:-n/a}, $LR_TOTAL_STEPS-step schedule, stop ${STOP_STEP:-at end}" | tee -a "$LOG"
    setsid nohup bash scripts/train.sh "$SYSTEM" >> "$LOG" 2>&1 < /dev/null &
    echo "[train] started (pid $!); bash scripts/vast_train.sh status"
}

status() {
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
    pgrep -f "$PROC" >/dev/null && echo "[status] training is running" || echo "[status] training is NOT running"
    tail -c 4000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -n 4 || true
    grep -a 'val_gen. step' "$LOG" | cut -c1-500 || true
    local r; r="$(rundir)"; [[ -n "$r" ]] && ls -la "$r" | tail -n +2
}

upload() {
    : "${HF_TOKEN:?export HF_TOKEN=<your write token> first}"
    local r; r="$(rundir)"; [[ -n "$r" ]] || { echo "no run dir yet"; exit 1; }
    cd "$D"
    SLIM=1 bash "$REL/scripts/hf_upload.sh" "${r#$D/}/"            # best by val loss
    [[ -f "$r/last.ckpt" ]] && SLIM=1 bash "$REL/scripts/hf_upload.sh" "${r#$D/}/last.ckpt"
    [[ -d temp/val_gen ]] && bash "$REL/scripts/hf_upload.sh" "temp/val_gen/$(basename "$r")" || true
    # E1 samples (+ melody profile) and the run logs
    local o; for o in temp/E1/*/; do [[ "$o" == */prompts/ ]] || bash "$REL/scripts/hf_upload.sh" "${o%/}"; done
    mkdir -p temp/vast_logs && cp "$REL"/logs/vast_*.log "$REL"/logs/vast_profile*.txt temp/vast_logs/ 2>/dev/null || true
    bash "$REL/scripts/hf_upload.sh" temp/vast_logs
    echo "[upload] done -> https://huggingface.co/$HF_REPO"
}

V1=m2c_duet_block_diffusion_v1.2_large_gnl12_duet_experts_a3p_melchord_vast_sc5_batch_32_schedule
# melody-chord coordination per val_gen step: this run (all windows, then the
# first 4) next to the previous expert Duet (vast_sc5, 4 windows, same windows)
coord() {
    local r; r="$(rundir)"; [[ -n "$r" ]] || { echo "no run dir yet"; exit 1; }
    local v="$D/temp/val_gen/$(basename "$r")"
    echo "== this run ($(basename "$r")), all windows"; python scripts/val_gen_coord.py "$v"
    echo "== this run, first 4 windows"; python scripts/val_gen_coord.py "$v" --first 4
    [[ -d "$D/temp/val_gen/$V1" ]] && { echo "== previous expert Duet (vast_sc5), 4 windows"; python scripts/val_gen_coord.py "$D/temp/val_gen/$V1"; }
    grep -a 'val_loss' "$LOG" | grep -aoE 'val_loss[^ ,]*[ =:]+[0-9.]+' | tail -n 5 || true
}

# E1 decode of the finished run: held-out prompts from HF, one shard per GPU, the
# system's default schedule (ctc_alt); samples in duet/temp/E1/<id>, log logs/vast_infer_*.log.
infer() {
    local r; r="$(rundir)"; [[ -n "$r" ]] || { echo "no run dir yet"; exit 1; }
    pgrep -f "$PROC" >/dev/null && { echo "training still running; infer after it finishes"; exit 1; }
    [[ -d "$D/input/heldout_v5/melody" ]] || HF_REPO=c0smic1atte/duet-experts-a3 bash scripts/download.sh 'input/heldout_v5/*'
    bash scripts/stage_prompts.sh
    # INFER_CKPT=last (or a .ckpt file name in the run dir) decodes that checkpoint
    # into temp/E1/<id>_<INFER_CKPT stem> instead of the best-val one
    local n="${NGPU:-$(ngpu)}" i ck="$r/" sfx=""
    if [[ -n "${INFER_CKPT:-}" ]]; then
        ck="$r/${INFER_CKPT%.ckpt}.ckpt"; [[ -f "$ck" ]] || { echo "no $ck"; exit 1; }
        sfx="_$(basename "${INFER_CKPT%.ckpt}" | sed 's/.*\.\(step[0-9]*\).*/\1/')"
    fi
    for ((i = 0; i < n; i++)); do
        CUDA_VISIBLE_DEVICES=$i SHARD=$i/$n CKPT="$ck" ID_SUFFIX="$sfx" setsid nohup bash scripts/generate.sh "$SYSTEM" \
            > "$REL/logs/vast_infer${sfx}_$i.log" 2>&1 < /dev/null &
    done
    echo "[infer] $n shards started; bash scripts/vast_train.sh istatus"
}
istatus() {
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader || true
    pgrep -f "scripts/generate.sh" >/dev/null && echo "[istatus] generating" || echo "[istatus] NOT generating"
    local o; for o in "$D"/temp/E1/*/; do [[ "$o" == */prompts/ ]] && continue
        echo "[istatus] $(basename "$o"): $(find "$o" -name 'sample_*.mid' | wc -l) samples, $(ls "$o" | wc -l) songs"; done
    grep -a -h -E "Error|error:" "$REL"/logs/vast_infer_*.log 2>/dev/null | tail -n 3 || true
}
# melody dropout profile of the decoded samples, and a tarball to download from Jupyter
profile() {
    local o b; for o in $(ls -d "$D"/temp/E1/*/ | grep -v /prompts/); do b="$(basename "$o")"
        python scripts/melody_profile.py "$o" "$D/temp/E1/prompts" | tee "$REL/logs/vast_profile_$b.txt" | tail -n 25
        cp "$REL/logs/vast_profile_$b.txt" "$o/vast_profile.txt"
        tar czf "/workspace/E1_$b.tgz" -C "$D/temp/E1" "$b"
        echo "[profile] samples packed in /workspace/E1_$b.tgz"; done
}
case "${1:?usage: vast_train.sh setup|data|train|status|upload|infer|istatus|profile|coord|all}" in
    setup) setup ;; data) data ;; train) train ;; status) status ;; upload) upload ;;
    infer) infer ;; istatus) istatus ;; profile) profile ;; coord) coord ;;
    all) setup; data; train ;;
    *) echo "unknown stage $1"; exit 2 ;;
esac
