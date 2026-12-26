#!/usr/bin/env bash
# Local enc/dec variant grid for the expert Duet (melody dropout hunt), on one
# Colab GPU, one variant after another. Each variant is a short duet_experts_a3p
# run (router prior 4, stream LN) with free-running val generation every
# VAL_GEN_EVERY steps (duet/val_generate.py: melody density / silent bars /
# repetition vs ground truth, MIDIs under duet/temp/val_gen/<run>/).
#
#   bash scripts/colab_grid.sh run       # background: all variants in VARIANTS order
#   bash scripts/colab_grid.sh summary   # metrics table from every variant so far
#   bash scripts/colab_grid.sh mirror    # copy val_gen MIDIs + metrics + logs to Drive
#
# VARIANTS = FREEZE_LOCAL values: 2 = embedding+encoder frozen, decoder trained
# (A3exp24 setting), 0 = all local modules trained, 1 = all frozen;
# a system name (e.g. duet = Sep 24 paper Duet) runs that system as a control.
# Knobs: VARIANTS ("2 0 1"), STEPS (2000), VAL_GEN_EVERY (500), BATCH_SIZE (8),
#   MAX_LR (7e-5), PRECISION (16-mixed: T4 has no bf16; use bf16-mixed on A100/L4).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"
VARIANTS="${VARIANTS:-2 0 1}"
export BATCH_SIZE="${BATCH_SIZE:-8}" MAX_LR="${MAX_LR:-7e-5}" LR_TOTAL_STEPS="${STEPS:-2000}"
export VAL_GEN_EVERY="${VAL_GEN_EVERY:-500}" PRECISION="${PRECISION:-16-mixed}"
export STREAM_LN=1 ROUTER_PRIOR=4.0 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DRIVE="${DRIVE:-/content/drive/MyDrive/duet_experts_grid}"
mkdir -p "$REL/logs"

run_one() {
    local fl=$1 sys=duet_experts_a3p
    # a non-numeric variant is a system name run as the control, e.g.
    # "duet" = the Sep 24 paper Duet (both streams from the backbone copy,
    # SELF_COND_PROB=1.0 as in the submitted run)
    # "hyb_<parts>": duet_experts_a3p (all local trained) from the hybrid
    # init ckpt/init/hybrid_<parts>.ckpt (make_hybrid_init.py)
    local frz=$fl; unset INIT_CKPT
    unset SC_AR_FRAC DUAL_LOCAL
    export STREAM_LN=1 ROUTER_PRIOR=4.0
    local tag=$fl
    # <variant>_sc<d>: SELF_COND_PROB=0.<d> (_sc10 = 1.0), e.g. duet_sc10,
    # hyb_all_sc5. Without it every variant runs SELF_COND_PROB=1.0 (the
    # plain `duet` control also: train.sh honours SELF_COND_PROB since
    # Dec 9; before that its control ran 0.5).
    export SELF_COND_PROB=1.0
    if [[ "$fl" =~ ^(.+)_sc([0-9]+)$ ]]; then
        fl=${BASH_REMATCH[1]}
        export SELF_COND_PROB=$([[ ${BASH_REMATCH[2]} == 10 ]] && echo 1.0 || echo "0.${BASH_REMATCH[2]}")
    fi
    if [[ "$fl" == hyb_*_ar* ]]; then
        # hyb_<parts>_ar<f>: hybrid init + SC_AR_FRAC=0.<f> drafts from the AR head
        local base=${fl%_ar*}; export SC_AR_FRAC="0.${fl##*_ar}"
        export INIT_CKPT="ckpt/init/hybrid_${base#hyb_}.ckpt"; frz=0
    elif [[ "$fl" == a3init_* ]]; then
        # a3init_<name>: duet_experts_a3 (dual local, shared LNs, no router
        # prior), all local trained, from ckpt/init/<name>.ckpt
        sys=duet_experts_a3; export INIT_CKPT="ckpt/init/${fl#a3init_}.ckpt"; frz=0
    elif [[ "$fl" == bbx_* ]]; then
        # bbx_<d><l><p>: duet_experts_a3p from ckpt/init/bbx_<d><l><p>.ckpt
        # (backbone in both streams; DUAL_LOCAL=d, STREAM_LN=l, router
        # prior 4*p), all local trained -- one architecture factor at a time
        local c=${fl#bbx_}
        export INIT_CKPT="ckpt/init/$fl.ckpt" DUAL_LOCAL=${c:0:1} STREAM_LN=${c:1:1}
        export ROUTER_PRIOR=$([[ ${c:2:1} == 1 ]] && echo 4.0 || echo 0); frz=0
    elif [[ "$fl" == sl_* ]]; then
        # sl_<mode>: expert init with one shared local model
        # (make_shared_local_init.py), a3p with DUAL_LOCAL=0, stream LN,
        # router prior 4, all local trained
        export INIT_CKPT="ckpt/init/$fl.ckpt" DUAL_LOCAL=0; frz=0
        [[ "$fl" == *_np ]] && export ROUTER_PRIOR=0
    elif [[ "$fl" == hyb_* ]]; then
        export INIT_CKPT="ckpt/init/hybrid_${fl#hyb_}.ckpt"; frz=0
    elif [[ ! "$fl" =~ ^[0-9]+$ ]]; then
        sys=$fl
    fi
    export FREEZE_LOCAL=$frz RUN_TAG="grid_fl$tag"
    echo "[grid] $(date -u +%H:%M) FREEZE_LOCAL=$tag ($sys, SELF_COND_PROB=$SELF_COND_PROB) start"
    bash scripts/train.sh "$sys" > "$REL/logs/grid_fl$tag.log" 2>&1 \
        && echo "[grid] FREEZE_LOCAL=$tag done" || echo "[grid] FREEZE_LOCAL=$tag FAILED (see logs/grid_fl$tag.log)"
    rm -f "$D"/ckpt/*grid_fl${tag}_batch*/*.ckpt   # only the val_gen output is needed
    mirror || true
}

summary() {
    local m
    for m in "$D"/temp/val_gen/*grid_fl*/metrics.jsonl; do
        [[ -f "$m" ]] || continue
        echo "== $(basename "$(dirname "$m")" | grep -o 'grid_fl[0-9]')"
        python - "$m" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line); s = r.get('step')
    print(f"step {s:>5}  " + '  '.join(f"{k.split('/')[-1]} {v:.3f}" for k, v in r.items() if k != 'step'))
PY
    done
}

mirror() {
    mountpoint -q /content/drive 2>/dev/null || { echo "[mirror] Drive not mounted"; return 0; }
    mkdir -p "$DRIVE"
    cp -r "$D"/temp/val_gen/*grid_fl* "$DRIVE/" 2>/dev/null || true
    cp "$REL"/logs/grid_*.log "$DRIVE/" 2>/dev/null || true
    echo "[mirror] -> $DRIVE"
}

case "${1:?usage: colab_grid.sh run|summary|mirror}" in
    run)
        if [[ "${_GRID_FG:-}" != 1 ]]; then
            _GRID_FG=1 setsid nohup bash "$0" run >> "$REL/logs/grid.log" 2>&1 < /dev/null &
            echo "[grid] started (pid $!), log logs/grid.log"; exit 0
        fi
        for fl in $VARIANTS; do run_one "$fl"; done
        summary ;;
    summary) summary ;;
    mirror) mirror ;;
esac
