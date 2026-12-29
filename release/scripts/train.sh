#!/usr/bin/env bash
# Train one of the five in-house systems of the paper.
#
#   bash scripts/train.sh duet            # Duet (the proposed model)
#   bash scripts/train.sh duet_stale      # Duet, drafts from a stale snapshot
#   bash scripts/train.sh duet_v2         # Duet trained for the leaderless joint decode (see README)
#   bash scripts/train.sh duet_v2c48      # duet_v2 with the chord stream on program 48
#   bash scripts/train.sh duet_prev       # Duet, query slots also read frame t-1
#   bash scripts/train.sh duet_v3         # Duet trained so the leaderless refine can beat its AR heads
#   bash scripts/train.sh duet_v3r        # duet_v3 with the residual refine (slot = AR head + correction)
#   bash scripts/train.sh duet_v3h        # duet_v3 with held-note tokens (every frame states what is sounding)
#   bash scripts/train.sh duet_v3o        # duet_v3 with query frames drawn mostly where a note starts
#   bash scripts/train.sh duet_jf         # duet_v3 with one local decoder pass per frame for both streams
#   bash scripts/train.sh duet_jfr        # duet_jf with a random note order inside each frame
#   bash scripts/train.sh duet_jfm        # duet_v3 with the masked joint frame (note slots unmasked in rounds)
#   bash scripts/train.sh duet_v3g        # duet_v3 trained with partner dropout, for partner guidance
#   bash scripts/train.sh duet_jfmg       # duet_jfm trained with partner dropout
#   bash scripts/train.sh duet_jfme       # duet_jfm trained to fix its own visible notes
#   bash scripts/train.sh duet_jfmeg      # duet_jfme trained with partner dropout
#   bash scripts/train.sh duet_jfms       # separable masked frame: each stream also trained alone
#   bash scripts/train.sh duet_diffusion             # masked frame as proper discrete diffusion (NELBO), AR across frames
#   bash scripts/train.sh duet_diffusion_joint       # duet_diffusion with one joint self-attention over both streams per global layer
#   bash scripts/train.sh duet_diffusion_gatedjoint  # duet_diffusion_joint with the gates inside the softmax (closed at init)
#   bash scripts/train.sh duet_diffusion_gatedjoint_noquery  # gatedjoint without draft / query slots: AR rows + in-frame diffusion only
#   bash scripts/train.sh expert_mel      # the backbone finetuned on melody only (melody expert)
#   bash scripts/train.sh expert_chord    # the backbone finetuned on chords only (chord expert)
#   bash scripts/train.sh duet_experts    # Duet with each stream started from its own expert
#   bash scripts/train.sh duet_experts_frozen  # duet_experts with both streams' local modules frozen
#   bash scripts/train.sh duet_experts_a3      # Sep 24 A3 architecture, per-stream local modules (encoder frozen, decoder trained)
#   bash scripts/train.sh duet_experts_a3p     # duet_experts_a3 + router prior (ROUTER_PRIOR=4), STREAM_LN=1 for per-stream LayerNorms
#   bash scripts/train.sh dense           # Duet w/o MoE: one dense FFN of width 6144
#   bash scripts/train.sh no_draft        # Duet w/o draft tokens
#   bash scripts/train.sh xattn_only      # no_draft w/o MoE: gated cross-attention only
#   bash scripts/train.sh ss_finetuned    # single-stream backbone, finetuned
#   bash scripts/train.sh ss_scratch      # single-stream backbone, random init
#
# DATASET=nottingham trains the same systems on the Nottingham tensors
# (prepare_data.sh with DATASET=nottingham); run directories carry the
# task name, so they never collide with the POP909 runs.
#
# Uses every GPU in CUDA_VISIBLE_DEVICES (torchrun when there are
# several). The learning rate scales with the GPU count as in the paper
# runs unless MAX_LR is set. Re-running resumes from the run's last.ckpt.
#
# Knobs (environment): MAX_LR, LR_TOTAL_STEPS, BATCH_SIZE (per GPU),
# RUN_TAG (run-name suffix), WANDB=1 (log to Weights & Biases),
# VAL_GEN_EVERY=N (duet systems: free-running generation + melody and melody-chord coordination metrics every N steps, val_generate.py; VAL_GEN_N windows, default 4).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SYSTEM="${1:?usage: train.sh duet|duet_stale|duet_v2|duet_v2c48|duet_prev|duet_v3|duet_v3r|duet_v3h|duet_v3o|duet_jf|duet_jfr|duet_jfm|duet_v3g|duet_jfmg|duet_jfme|duet_jfmeg|duet_jfms|duet_diffusion|duet_diffusion_joint|duet_diffusion_gatedjoint|duet_diffusion_gatedjoint_noquery|duet_jfmg_gatedjoint|duet_experts|duet_experts_frozen|duet_experts_a3|duet_experts_a3p|duet_experts_v2|expert_mel|expert_chord|dense|no_draft|xattn_only|ss_finetuned|ss_scratch}"
system_id "$SYSTEM" >/dev/null

NGPUS="$(n_gpus)"
if [[ -z "${MAX_LR:-}" ]]; then
    case "$NGPUS" in 1) MAX_LR=5e-5 ;; 2) MAX_LR=7e-5 ;; 4) MAX_LR=1e-4 ;; 8) MAX_LR=1.5e-4 ;; *) MAX_LR=1e-4 ;; esac
fi
export MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 10000))}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
launch() {   # launch <script.py> args...: python on one GPU, torchrun on several
    if [[ "$NGPUS" -le 1 ]]; then python "$@"
    else python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NGPUS" "$@"; fi
}
wandb_flag() { [[ "${WANDB:-0}" == "1" ]] && echo "$1" || echo "$2"; }

case "$SYSTEM" in
duet|duet_stale|duet_v2|duet_v2c48|duet_prev|duet_v3|duet_v3r|duet_v3h|duet_v3o|duet_jf|duet_jfr|duet_jfm|duet_v3g|duet_jfmg|duet_jfme|duet_jfmeg|duet_jfms|duet_diffusion|duet_diffusion_joint|duet_diffusion_gatedjoint|duet_diffusion_gatedjoint_noquery|duet_jfmg_gatedjoint|duet_experts|duet_experts_frozen|duet_experts_a3|duet_experts_a3p|duet_experts_v2|dense)
    # Both Duet streams read cp4 tensors: MAX_POLYPHONY is the tokenizer's
    # budget and MELCHORD_CP selects data/${DUET_DATA}_*_cp${MELCHORD_CP}_v2.pt.
    # The checkpoint does not record it, so keep the two in step.
    MAX_POLYPHONY=4
    export MELCHORD_CP="$MAX_POLYPHONY"
    need "data/${DUET_DATA}_melody_cp${MELCHORD_CP}_v2.pt" "Run 'prepare_data.sh train' or download the data."
    need "$BACKBONE" "Download the pretrained backbone (scripts/download.sh)."
    if [[ "$SYSTEM" == duet_v2c48 ]]; then
        # same recipe as duet_v2, chord stream on program 48; the task
        # name carries it into the run directory
        [[ "$DATASET" == nottingham ]] || { echo "ERROR: duet_v2c48 is built for DATASET=nottingham" >&2; exit 1; }
        need "data/nottingham_chord48_cp${MELCHORD_CP}_v2.pt" "Run 'DATASET=nottingham prepare_data.sh chord48'."
        TASK="${TASK}_c48"
    fi
    if [[ ( "$SYSTEM" == duet_jf* || "$SYSTEM" == duet_diffusion* ) && "$DATASET" == nottingham ]]; then
        # the joint frame tells the streams apart by program, and both
        # Nottingham tracks are on 0: train on the program-48 chord
        # tensor, as duet_v2c48 and the single-stream models do
        need "data/nottingham_chord48_cp${MELCHORD_CP}_v2.pt" "Run 'DATASET=nottingham prepare_data.sh chord48'."
        TASK="${TASK}_c48"
    fi
    # Draft slots: the paper Duet fills a slot with the live model's
    # query-head argmax for half the items. duet_stale fills BOTH slots of
    # every item with a draft sampled from the AR head the way the decode
    # does (local_sampling, temperature 1), drawn from a frozen copy of
    # the model refreshed every STALE_EVERY steps; no drafts before the
    # first refresh.
    # SELF_COND_PROB: share of unmasked slots holding a draft (default 0.5;
    # the duet_experts* systems default to 1.0)
    DRAFT=(--self_cond_prob "${SELF_COND_PROB:-0.5}")
    MRQL=0      # --mask_revealed_query_loss
    QP=1        # --query_pairs
    MB=0        # --moe_modality_bias
    TWO=()      # two-backbone flags (duet_experts)
    if [[ "$SYSTEM" != dense ]]; then
        EXPERTS=(--moe_num_experts 4 --moe_topk 2)
        ABBR=$SYSTEM; STEPS="${LR_TOTAL_STEPS:-50000}"; LIMIT_VAL=25
        case "$SYSTEM" in
        duet_experts|duet_experts_frozen|duet_experts_a3|duet_experts_a3p|duet_experts_v2)
            # The paper's Duet recipe, but each stream starts from its own
            # expert (expert_mel / expert_chord) instead of a copy of one
            # backbone: per-stream local modules and LayerNorms, half of
            # the expert pool from each expert, and a learnable router
            # bias towards a stream's own half (moe_modality_bias). Drafts
            # as the submitted Duet run: SELF_COND_PROB=1.0, i.e. every
            # unmasked slot holds the query-head argmax.
            DRAFT=(--self_cond_prob "${SELF_COND_PROB:-1.0}")
            # SC_AR_FRAC=f: that share of the drafts is sampled from the AR
            # head (what the ctc decode commits) instead of the query argmax
            [[ -n "${SC_AR_FRAC:-}" ]] && DRAFT+=(--sc_ar_frac "$SC_AR_FRAC")
            MB=1
            TWO=(--dual_local 1 --stream_ln 1)
            [[ "$SYSTEM" == duet_experts_frozen ]] && TWO+=(--freeze_local 1)
            if [[ "$SYSTEM" == duet_experts_a3 ]]; then
                # the Sep 24 A3 architecture exactly, plus only the
                # per-stream local encoder/decoder: shared LayerNorms
                # (init = mean of the two experts') and no router bias.
                # Local embedding + encoder frozen (they only read their
                # own stream's tokens, already trained by the expert);
                # local decoder + output layer trained, since they read
                # the global stack's shifting hidden states.
                # FREEZE_LOCAL=0 trains all, 1 freezes all.
                MB=0; TWO=(--dual_local 1 --freeze_local "${FREEZE_LOCAL:-2}")
            fi
            if [[ "$SYSTEM" == duet_experts_a3p || "$SYSTEM" == duet_experts_v2 ]]; then
                # duet_experts_a3 + a learnable router prior (+ROUTER_PRIOR,
                # default 4, on each stream's own half of the pool), so at
                # step 0 each stream computes exactly its own expert instead
                # of a random melody/chord FFN blend. STREAM_LN=1 also gives
                # per-stream LayerNorms (default 0: shared, mean of both).
                # DUAL_LOCAL=0 (architecture ablations from a backbone-copy
                # init only): one shared local model; ROUTER_PRIOR=0 drops
                # the router bias parameter (MB=0)
                MB=1; TWO=(--dual_local "${DUAL_LOCAL:-1}" --freeze_local "${FREEZE_LOCAL:-2}")
                [[ "${ROUTER_PRIOR:-4.0}" =~ ^0(\.0*)?$ ]] && MB=0
                [[ "${STREAM_LN:-0}" == 1 ]] && TWO+=(--stream_ln 1)
            fi
            if [[ "$SYSTEM" == duet_experts_v2 ]]; then
                # expert Duet v2 (Dec 9): a3p + bridges between the two
                # experts' hidden spaces -- cross-pair low-rank Q/K/V
                # (CROSS_LORA_RANK, B=0 init), SHARED_EXPERTS backbone-copy
                # experts both streams can route to (router prior
                # SHARED_PRIOR), and staged alignment: bridge-only updates
                # for BRIDGE_WARMUP steps, then the experts at
                # BACKBONE_LR_MULT x LR. SCP 0.5 (1.0 collapsed the melody).
                DRAFT=(--self_cond_prob "${SELF_COND_PROB:-0.5}")
                EXPERTS=(--moe_num_experts $((4 + ${SHARED_EXPERTS:-2})) --moe_topk 2)
                TWO+=(--cross_lora_rank "${CROSS_LORA_RANK:-16}" --shared_experts "${SHARED_EXPERTS:-2}"
                      --bridge_warmup_steps "${BRIDGE_WARMUP:-1500}" --backbone_lr_mult "${BACKBONE_LR_MULT:-0.3}")
            fi ;;
        duet_stale)
            DRAFT=(--self_cond_prob 1.0 --sc_ar_frac 1.0 --sc_ar_free_run
                   --sc_draft_temp 1.0 --stale_draft_every "${STALE_EVERY:-1000}") ;;
        duet_prev)
            # the paper recipe with one change: a query slot also reads
            # frame t-1 of both streams, which the AR head that drafts
            # into it always could (without it the slot sees up to t-2)
            DRAFT=(--self_cond_prob 0.5 --slot_sees_prev_frame) ;;
        duet_v2|duet_v2c48)
            # trained for the leaderless joint decode it is sampled with:
            # the slot reads frame t-1; every query pair is the decode's
            # state -- both draft tokens hold a draft sampled from the AR
            # heads the way the decode samples it (free-running,
            # temperature 1), both tagged k=0, both slots scored against
            # their true frames; validation in that same state (drafts
            # at argmax), so best-val selects on what the decode reads.
            DRAFT=(--slot_sees_prev_frame --self_cond_prob 1.0
                   --sc_ar_frac 1.0 --sc_ar_free_run --sc_draft_temp 1.0
                   --draft_k0 --sc_val) ;;
        duet_v3|duet_v3r|duet_v3h|duet_v3o|duet_jf|duet_jfr|duet_jfm|duet_v3g|duet_jfmg|duet_jfme|duet_jfmeg|duet_jfms|duet_diffusion|duet_diffusion_joint|duet_diffusion_gatedjoint|duet_diffusion_gatedjoint_noquery|duet_jfmg_gatedjoint)
            # duet_v2's fixes without its k=0-only states: the slot reads
            # t-1; a draft token never holds the true frame -- unmasked it
            # always carries an AR-sampled draft (decode's sampler, temp
            # 1), so the refine has nothing to copy and must correct; one
            # commitment level per pair for both slots (the joint decode
            # moves them together), masked only at k=K, a whole draft at
            # every k<K (--sc_k_consistent); 8 query pairs per sequence
            # instead of 1. Both losses are token means, so Q does not
            # shift the AR/query balance (query_loss_weight 2 either
            # way); it averages the query term over 8x the frames.
            DRAFT=(--slot_sees_prev_frame --self_cond_prob 1.0
                   --sc_ar_frac 1.0 --sc_ar_free_run --sc_draft_temp 1.0
                   --sym_k --sc_k_consistent --sc_val)
            QP=8
            # duet_v3r: each slot outputs its stream's AR row for the
            # same frame plus a zero-initialised correction, so the
            # refine starts exactly at AR-heads-only quality; the AR row
            # is detached there, so only the AR loss trains it
            if [[ "$SYSTEM" == duet_v3r ]]; then DRAFT+=(--residual_refine); fi
            # duet_v3h: up to 4 held notes in front of every frame of both
            # streams, built from the onsets on the fly (no new data)
            if [[ "$SYSTEM" == duet_v3h ]]; then DRAFT+=(--hold_tokens 4); fi
            # duet_v3o: query frames drawn with weight 1 + 4 x (share of
            # items with an onset there), not uniformly
            if [[ "$SYSTEM" == duet_v3o ]]; then DRAFT+=(--query_onset_weight 4); fi
            # duet_jf / duet_jfr: frame t of both streams comes out of
            # one local decoder pass, [melody row, chord row, merged
            # notes], as the pretrained local decoder saw music; the
            # notes in the corpus order (jf) or a fresh random one (jfr)
            if [[ "$SYSTEM" == duet_jf ]]; then DRAFT+=(--joint_frame s1); fi
            if [[ "$SYSTEM" == duet_jfr ]]; then DRAFT+=(--joint_frame random); fi
            # duet_jfm / duet_jfmg: the masked joint frame -- a fixed grid
            # of note slots per stream, filled by masked prediction over
            # A3_MASK_STEPS rounds at decode, most confident first
            if [[ "$SYSTEM" == duet_jfm* || "$SYSTEM" == duet_diffusion* ]]; then DRAFT+=(--joint_frame masked); fi
            # duet_jfme / duet_jfmeg: the masked joint frame trained to
            # correct itself -- half the masked slots take the model's own
            # sample, every slot is scored (fill the masked, keep or fix
            # the visible), so the decode can edit committed notes
            if [[ "$SYSTEM" == duet_jfme* ]]; then DRAFT+=(--jm_edit_prob "${JM_EDIT_PROB:-0.5}"); fi
            # duet_jfms: separable masked frame -- 25% of items train with
            # the partner cut off at BOTH levels (global gates 0 and a
            # block-diagonal local mask), so each stream also learns to
            # write its frames alone: A3_SOLO decodes, and the checkpoint
            # splits into two single-stream models (export_single_stream.py)
            if [[ "$SYSTEM" == duet_jfms ]]; then
                DRAFT+=(--partner_drop_prob "${PARTNER_DROP:-0.25}" --jm_separable 1)
            fi
            # duet_diffusion: the masked frame as proper absorbing-state
            # discrete diffusion, block = one frame, AR across frames
            # (BD3-LM): t ~ U[JM_T_MIN, JM_T_MAX] per frame, each slot
            # masked with prob t, masked CE weighted 1/t (the NELBO)
            # and, for the whole diffusion family, three robustness
            # tricks: an EMA of the weights for validation and decoding
            # (EMA_DECAY), the router z-loss (MOE_Z_LOSS), and experts
            # made different at the warm start by re-drawing a share of
            # each one's neurons (DROP_UPCYCLE, Drop-Upcycling)
            if [[ "$SYSTEM" == duet_diffusion* ]]; then
                DRAFT+=(--jm_diffusion 1 --jm_t_min "${JM_T_MIN:-0}" --jm_t_max "${JM_T_MAX:-1}")
            fi
            # duet_jfmg_gatedjoint: everything duet_diffusion_gatedjoint
            # has except the diffusion schedule -- the plain masked frame
            # (uniform 1..2P masked, unweighted CE), what the first POP909
            # duet_diffusion_gatedjoint run really trained (its warm start
            # reset jm_diffusion to 0; see the [init] flag note)
            if [[ "$SYSTEM" == duet_diffusion* || "$SYSTEM" == duet_jfmg_gatedjoint ]]; then
                DRAFT+=(--ema_decay "${EMA_DECAY:-0.9999}" --moe_z_loss_weight "${MOE_Z_LOSS:-0.001}"
                        --moe_drop_upcycle "${DROP_UPCYCLE:-0.1}")
            fi
            # duet_diffusion_joint: duet_diffusion whose global layers attend with ONE
            # softmax over both streams (per-stream Q/K/V/O, MM-DiT /
            # MoT style) instead of the gated intra + cross + frame
            # passes; partner dropout masks the partner's keys
            if [[ "$SYSTEM" == duet_diffusion_joint ]]; then DRAFT+=(--global_joint_attn 1); fi
            # duet_diffusion_gatedjoint: the same joint softmax, with the
            # cross and frame gates as log-biases on the partner's keys
            # (closed at init, so each stream starts as its pretrained self)
            if [[ "$SYSTEM" == duet_diffusion_gatedjoint* || "$SYSTEM" == duet_jfmg_gatedjoint ]]; then DRAFT+=(--global_joint_attn 2); fi
            # duet_diffusion_gatedjoint_noquery: no draft and no query
            # slots. The masked joint frame already fills melody and chord
            # of frame t together, so only the AR rows are trained (no
            # query loss, no self-conditioning draft) and the decode takes
            # the AR rows' joint draw as final (no slot refine)
            if [[ "$SYSTEM" == *_noquery ]]; then
                DRAFT+=(--no_query 1 --self_cond_prob 0); QP=1
            fi
            # duet_v3g / duet_jfmg / duet_jfmeg / duet_diffusion: 10% of items train with
            # the other stream cut off (every cross-stream gate 0), which
            # partner guidance (A3_PARTNER_CFG) contrasts at decode
            if [[ "$SYSTEM" == duet_v3g || "$SYSTEM" == duet_jfmg* || "$SYSTEM" == duet_jfmeg || "$SYSTEM" == duet_diffusion* ]]; then
                DRAFT+=(--partner_drop_prob 0.1)
            fi ;;
        esac
    else
        # compute-matched dense arm: one expert of width 6144 = two active 3072-wide experts
        EXPERTS=(--moe_num_experts 1 --moe_topk 1 --moe_intermediate_size 6144)
        ABBR=dense; STEPS="${LR_TOTAL_STEPS:-100000}"; LIMIT_VAL=100
    fi
    BATCH_SIZE="${BATCH_SIZE:-4}"
    [[ "$SYSTEM" == duet_v2c48 ]] && ABBR=duet_v2   # the task name tells the two apart
    INIT="ckpt/init/${ABBR%%_*}_init.ckpt"   # every duet_* variant starts from duet's init
    [[ "$SYSTEM" == duet_experts* ]] && INIT="ckpt/init/duet_experts${DS_SUFFIX}_init.ckpt"   # both arms share it
    [[ "$SYSTEM" == duet_experts_a3 ]] && INIT="ckpt/init/duet_experts_a3${DS_SUFFIX}_init.ckpt"
    A3ARCH=(); [[ "$SYSTEM" == duet_experts_a3 ]] && A3ARCH=(--stream_ln 0 --router_prior 0)
    if [[ "$SYSTEM" == duet_experts_a3p || "$SYSTEM" == duet_experts_v2 ]]; then
        INIT="ckpt/init/duet_experts_a3p_prior${ROUTER_PRIOR:-4.0}_ln${STREAM_LN:-0}${DS_SUFFIX}_init.ckpt"
        A3ARCH=(--stream_ln "${STREAM_LN:-0}")
    fi
    if [[ "$SYSTEM" == duet_experts_v2 && -z "${INIT_CKPT:-}" ]]; then
        # the a3p init (4 experts) + SHARED_EXPERTS backbone FFN copies
        V2SRC="$INIT"
        INIT="ckpt/init/duet_experts_v2_prior${ROUTER_PRIOR:-4.0}_ln${STREAM_LN:-0}_s${SHARED_EXPERTS:-2}_p${SHARED_PRIOR:-3.5}${DS_SUFFIX}_init.ckpt"
        need "$V2SRC" "build the a3p init first (train.sh duet_experts_a3p, or vast_train.sh data)"
        [[ -f "$INIT" ]] || python make_shared_expert_init.py --src "$V2SRC" --backbone "$BACKBONE" \
            --shared "${SHARED_EXPERTS:-2}" --shared_prior "${SHARED_PRIOR:-3.5}" --output "$INIT"
    fi
    # INIT_CKPT=<path>: start from this init instead (it must exist and
    # match the system's architecture, e.g. a make_hybrid_init.py output)
    if [[ -n "${INIT_CKPT:-}" ]]; then
        need "$INIT_CKPT" "INIT_CKPT does not exist"; INIT="$INIT_CKPT"
    fi
    RUN_DIR="ckpt/m2c_duet_block_diffusion_v1.2_large_gnl12_${ABBR}_${TASK}${RUN_TAG:+_$RUN_TAG}_batch_$((BATCH_SIZE * NGPUS))_schedule"
    if [[ -f "$RUN_DIR/last.ckpt" ]]; then
        START="$RUN_DIR/last.ckpt"; echo "[train] resuming $START"
    else
        # copy the backbone into both streams: per-stream attention, four
        # experts initialised from its feed-forward layer, cross-stream
        # gates closed (bias -10) so step 0 is the backbone on each stream
        # duet and duet_stale share this file, and train_all.sh may start
        # them together: build it under a lock
        mkdir -p "$(dirname "$INIT")"
        if [[ "$SYSTEM" == duet_experts* ]]; then
            # melody stream from the melody expert, chord stream from the
            # chord expert (train.sh expert_mel / expert_chord first);
            # EXPERT_MEL / EXPERT_CHORD = a run dir or .ckpt to use instead
            # (only looked up when the init still has to be built)
            if [[ ! -f "$INIT" ]]; then
                EM="${EXPERT_MEL:-$(expert_dir mel)}"; EC="${EXPERT_CHORD:-$(expert_dir chord)}"
            fi
            ( flock 9
              [[ -f "$INIT" ]] || python init_pretrained_into_duet_experts.py \
                  --melody_expert "$EM" --chord_expert "$EC" --output "$INIT" \
                  --model_size large --global_num_layers 12 "${EXPERTS[@]}" \
                  --gate_init_bias -10.0 --query_loss_weight 2.0 --diffusion_K 4 \
                  --router_prior "${ROUTER_PRIOR:-4.0}" ${A3ARCH[@]+"${A3ARCH[@]}"}
            ) 9>"$INIT.lock"
        fi
        ( flock 9
          [[ -f "$INIT" ]] || python init_pretrained_into_duet_block_diffusion.py \
              --pretrained "$BACKBONE" --output "$INIT" \
              --model_size large --global_num_layers 12 "${EXPERTS[@]}" \
              --gate_init_bias -10.0 --query_loss_weight 2.0 --diffusion_K 4
        ) 9>"$INIT.lock"
        START="$INIT"
    fi
    launch cp_transformer_m2c_duet_block_diffusion.py \
        --task "$TASK" --max_polyphony "$MAX_POLYPHONY" \
        --batch_size "$BATCH_SIZE" --model_size large "${EXPERTS[@]}" \
        --max_lr "$MAX_LR" --lr_total_steps "$STEPS" \
        --val_check_interval 500 --limit_val_batches "$LIMIT_VAL" \
        --gradient_clip_val 1.0 --aux_loss_weight 0.01 \
        --moe_monitor_every_n_steps 500 --dump_samples_dir "temp/train_samples_$ABBR$DS_SUFFIX" \
        --gate_init_bias -10.0 --query_loss_weight 2.0 "${DRAFT[@]}" \
        --time_rope_aligned 1 --moe_modality_bias "$MB" --moe_modality_gates 1 ${TWO[@]+"${TWO[@]}"} \
        --moe_modality_hard_route 0 --token_level_mask 0 --mask_revealed_query_loss "$MRQL" \
        --query_pairs "$QP" --query_block 1 --decoy_corruption 0 \
        --decoy_mask_residual 0.25 --decoy_lag_bins 1:2,3:11,12:19 \
        --model_abbr "$ABBR" --diffusion_K 4 --step_ckpt_every 5000 \
        ${VAL_GEN_EVERY:+--val_gen_every "$VAL_GEN_EVERY" --val_gen_dir "temp/val_gen/$(basename "$RUN_DIR")"} ${VAL_GEN_N:+--val_gen_n "$VAL_GEN_N"} \
        ${RUN_TAG:+--run_tag "$RUN_TAG"} $(wandb_flag --wandb "") \
        --checkpoint_path "$START"
    echo "[train] checkpoints under $DUET/$RUN_DIR"
    ;;
no_draft|xattn_only)
    # The same two-stream model without draft tokens: per-stream attention
    # with gated cross-stream reads and the shared experts, decoded
    # autoregressively.
    # xattn_only (rebuttal ablation): no_draft without the MoE. One dense
    # feed-forward per layer, copied from the backbone's own (its width,
    # not dense's 6144), so the only addition to the backbone is the
    # gated cross-stream attention. Own init file and run tag, and it
    # resumes from its last.ckpt, so it can run in requeued slices.
    MAX_POLYPHONY=4
    export MELCHORD_CP="$MAX_POLYPHONY"
    need "data/${DUET_DATA}_melody_cp${MELCHORD_CP}_v2.pt" "Run 'prepare_data.sh train' or download the data."
    need "$BACKBONE" "Download the pretrained backbone (scripts/download.sh)."
    if [[ "$SYSTEM" == xattn_only ]]; then
        EXPERTS=(--moe_num_experts 1 --moe_topk 1)
        RUN_TAG="${RUN_TAG:-xattn_only}"; MON=0
    else
        EXPERTS=(--moe_num_experts 4 --moe_topk 2); MON=500
    fi
    INIT="ckpt/init/${SYSTEM}_init.ckpt"
    mkdir -p "$(dirname "$INIT")"
    [[ -f "$INIT" ]] || python init_pretrained_into_intra_cross_attn.py \
        --pretrained "$BACKBONE" --output "$INIT" \
        --model_size large --global_num_layers 12 \
        "${EXPERTS[@]}" --gate_init_bias -10.0
    START=(--checkpoint_path "$INIT" --fresh_schedule)
    if [[ "$SYSTEM" == xattn_only ]]; then
        RUN_DIR="ckpt/m2c_intra_cross_attn_v1.0_large_gnl12_${TASK}_${RUN_TAG}_batch_$((${BATCH_SIZE:-4} * NGPUS))_schedule"
        if [[ -f "$RUN_DIR/last.ckpt" ]]; then
            START=(--checkpoint_path "$RUN_DIR/last.ckpt"); echo "[train] resuming $RUN_DIR/last.ckpt"
        fi
    fi
    launch cp_transformer_m2c_intra_cross_attn.py \
        --task "$TASK" --max_polyphony "$MAX_POLYPHONY" \
        --batch_size "${BATCH_SIZE:-4}" --model_size large \
        "${EXPERTS[@]}" \
        --max_lr "$MAX_LR" --lr_total_steps "${LR_TOTAL_STEPS:-50000}" \
        --val_check_interval 500 --ctx_corrupt_prob 0.0 --ctx_corrupt_len 8 \
        --time_rope_aligned 1 --gradient_clip_val 1.0 --aux_loss_weight 0.01 \
        --moe_monitor_every_n_steps "$MON" --dump_samples_dir "temp/train_samples_$SYSTEM$DS_SUFFIX" \
        --gate_init_bias -10.0 \
        ${STOP_STEP:+--stop_step "$STOP_STEP"} \
        ${RUN_TAG:+--run_tag "$RUN_TAG"} $(wandb_flag --wandb "") \
        "${START[@]}"
    ;;
expert_mel|expert_chord)
    # The stream experts for duet_experts: the backbone finetuned on ONE
    # stream of the duet's own training tensor (melody only, or chords
    # only), with ss_finetuned's recipe (lr 1e-5, 2000 steps, best of
    # validation every 25 steps). cp_transformer's split trains on songs
    # i % 10 > 1 and validates on i % 10 == 1, both inside the duet's
    # training split, so the held-out songs (i % 10 == 0) stay unseen.
    STREAM=melody; [[ "$SYSTEM" == expert_chord ]] && STREAM=chord
    DATA="data/${DUET_DATA}_${STREAM}_cp4_v2.pt"
    need "$DATA" "Run 'prepare_data.sh train' or download the data."
    need "$BACKBONE" "Download the pretrained backbone (scripts/download.sh)."
    EXTRA=(--run_tag "${RUN_TAG:-$SYSTEM$DS_SUFFIX}")
    [[ "${WANDB:-0}" == "1" ]] || EXTRA+=(--no_wandb)
    launch finetune_pop909.py --data "$DATA" --pretrained "$BACKBONE" \
        --batch_size "${BATCH_SIZE:-12}" --max_lr "${MAX_LR_SS:-1e-5}" \
        --lr_total_steps "${LR_TOTAL_STEPS:-2000}" --val_check_interval 25 \
        "${EXTRA[@]}"
    ;;
ss_finetuned|ss_scratch)
    # The backbone as a single stream over the merged, program-tagged
    # sequence: finetuned from the pretrained weights, or from random init.
    DATA="$SS_DATA"
    need "$DATA" "Run 'prepare_data.sh train' or download the data."
    EXTRA=()
    if [[ "$SYSTEM" == ss_scratch ]]; then
        EXTRA+=(--from_scratch --run_tag "${RUN_TAG:-$SS_RUN_TAG}")
    else
        need "$BACKBONE" "Download the pretrained backbone (scripts/download.sh)."
        EXTRA+=(--run_tag "${RUN_TAG:-$SS_RUN_TAG}")
    fi
    [[ "${WANDB:-0}" == "1" ]] || EXTRA+=(--no_wandb)
    launch finetune_pop909.py --data "$DATA" --pretrained "$BACKBONE" \
        --batch_size "${BATCH_SIZE:-12}" --max_lr "${MAX_LR_SS:-1e-5}" \
        --lr_total_steps "${LR_TOTAL_STEPS:-2000}" --val_check_interval 25 \
        "${EXTRA[@]}"
    ;;
esac
