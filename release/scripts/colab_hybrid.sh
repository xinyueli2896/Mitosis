#!/usr/bin/env bash
# Hybrid-init ablation for the expert-Duet melody collapse, on one Colab GPU:
# start from the backbone-copy init (Sep 24 Duet start, a3p architecture) and
# take ONE part from the expert init, then train briefly and watch the
# ctc_alt val_gen melody metrics (duet/make_hybrid_init.py, colab_grid.sh).
#
#   bash scripts/colab_hybrid.sh build   # backbone + expert init from HF, build ckpt/init/hybrid_*.ckpt
#     HYB_PARTS= SOUPS= ... build        # only bb_a3 (no backbone2/hybrid/soup inits; less RAM)
#   bash scripts/colab_hybrid.sh run     # background: grid over VARIANTS, each stopped at STOP_AT
#
# VARIANTS ("hyb_none hyb_attn hyb_ffn hyb_local"), STOP_AT (500), and the
# colab_grid.sh knobs (BATCH_SIZE 4 / MAX_LR 5e-5 on a T4, PRECISION, DRIVE).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"
BB="ckpt/cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt"

build() {
    [[ -f "$D/$BB" ]] || python -c "from huggingface_hub import hf_hub_download as h; h('c0smic1atte/duet-melchord-dense', '$(basename $BB)', local_dir='$D/ckpt')"
    [[ -f "$D/ckpt/init/duet_experts_init.ckpt" ]] || HF_REPO=c0smic1atte/duet-experts-a3 bash "$REL/scripts/download.sh" 'ckpt/init/duet_experts_init.ckpt'
    [[ -f "$D/data/pop909_melody_cp4_v2.pt" ]] || HF_REPO=c0smic1atte/duet-experts-a3 bash "$REL/scripts/download.sh" 'data/*'
    cd "$D"
    [[ -z "${HYB_PARTS-x}" || -f ckpt/init/duet_backbone2_init.ckpt ]] || python init_pretrained_into_duet_experts.py \
        --melody_expert "$BB" --chord_expert "$BB" --output ckpt/init/duet_backbone2_init.ckpt \
        --model_size large --global_num_layers 12 --moe_num_experts 4 --moe_topk 2 \
        --gate_init_bias -10.0 --query_loss_weight 2.0 --diffusion_K 4 --router_prior 4.0 --stream_ln 1
    for p in ${HYB_PARTS-none attn ffn local}; do
        [[ -f ckpt/init/hybrid_$p.ckpt ]] || python make_hybrid_init.py --base ckpt/init/duet_backbone2_init.ckpt \
            --donor ckpt/init/duet_experts_init.ckpt --parts "$p" --output ckpt/init/hybrid_$p.ckpt
    done
    # bb_a3: the backbone in the duet_experts_a3 architecture (dual local
    # modules only: shared LNs, no router prior)
    [[ -f ckpt/init/bb_a3.ckpt ]] || python init_pretrained_into_duet_experts.py \
        --melody_expert "$BB" --chord_expert "$BB" --output ckpt/init/bb_a3.ckpt \
        --model_size large --global_num_layers 12 --moe_num_experts 4 --moe_topk 2 \
        --gate_init_bias -10.0 --query_loss_weight 2.0 --diffusion_K 4 --router_prior 0 --stream_ln 0
    # bbx_<d><l><p>: the backbone with DUAL_LOCAL=d, STREAM_LN=l, router
    # prior 4*p (BBX="001 010 100"), for colab_grid.sh variants bbx_*
    for c in ${BBX-}; do
        [[ -f ckpt/init/bbx_$c.ckpt ]] || python init_pretrained_into_duet_experts.py \
            --melody_expert "$BB" --chord_expert "$BB" --output ckpt/init/bbx_$c.ckpt \
            --model_size large --global_num_layers 12 --moe_num_experts 4 --moe_topk 2 \
            --gate_init_bias -10.0 --query_loss_weight 2.0 --diffusion_K 4 \
            --dual_local ${c:0:1} --stream_ln ${c:1:1} --router_prior $([[ ${c:2:1} == 1 ]] && echo 4.0 || echo 0)
    done
    # sl_<mode>: the expert init with ONE shared local model (mode backbone,
    # mean, melody or chord; SL="backbone mean"), grid variants sl_*
    for m in ${SL-}; do
        [[ -f ckpt/init/sl_$m.ckpt ]] || python make_shared_local_init.py --src ckpt/init/duet_experts_init.ckpt \
            --backbone "$BB" --local "$m" --output ckpt/init/sl_$m.ckpt
    done
    # sl_<mode>_np: the same without the router prior (SLNP="backbone")
    for m in ${SLNP-}; do
        [[ -f ckpt/init/sl_${m}_np.ckpt ]] || python make_shared_local_init.py --src ckpt/init/duet_experts_init.ckpt \
            --backbone "$BB" --local "$m" --no_prior --output ckpt/init/sl_${m}_np.ckpt
    done
    # hybrid_all = the expert init itself; hybrid_soup<a> = per-stream weight
    # soup backbone + 0.<a> * (expert - backbone) on every part
    [[ -f ckpt/init/hybrid_all.ckpt ]] || ln -s duet_experts_init.ckpt ckpt/init/hybrid_all.ckpt
    for a in ${SOUPS-5}; do
        [[ -f ckpt/init/hybrid_soup$a.ckpt ]] || python make_hybrid_init.py --base ckpt/init/duet_backbone2_init.ckpt \
            --donor ckpt/init/duet_experts_init.ckpt --parts attn,ffn,local --alpha "0.$a" \
            --output ckpt/init/hybrid_soup$a.ckpt
    done
    ls -la ckpt/init
}

run() {
    export VARIANTS="${VARIANTS:-hyb_none hyb_attn hyb_ffn hyb_local}"
    export BATCH_SIZE="${BATCH_SIZE:-4}" MAX_LR="${MAX_LR:-5e-5}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    bash scripts/colab_grid.sh run
    sleep 5
    STOP_AT="${STOP_AT:-500}" setsid nohup bash scripts/grid_stop_at.sh >> logs/stop_at.log 2>&1 < /dev/null &
    echo "[hybrid] grid + stop-at-${STOP_AT:-500} watcher started; logs/grid.log, logs/grid_flhyb_*.log"
}

case "${1:?usage: colab_hybrid.sh build|run}" in
    build) build ;;
    run) run ;;
esac
