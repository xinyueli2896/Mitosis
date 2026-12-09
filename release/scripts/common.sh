# Sourced by every stage script. Not meant to be run on its own.
#
# Every command in this repository runs from duet/ (the model code uses
# paths relative to it: data/, ckpt/, temp/, results/), with the patched
# transformers package first on PYTHONPATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DUET="$ROOT/duet"

if [[ ! -f "$DUET/transformers_roformer_moe/src/transformers/models/roformer/grouped_gemm_util.py" ]]; then
    bash "$ROOT/scripts/setup_transformers.sh"
fi
export PYTHONPATH="$DUET/transformers_roformer_moe/src:$DUET${PYTHONPATH:+:$PYTHONPATH}"

cd "$DUET"
mkdir -p data ckpt temp results figures

# ---- dataset ------------------------------------------------------------
# DATASET picks the corpus every stage reads and writes: pop909 (the
# paper) or nottingham (the same melody-chord task on the Nottingham folk
# tunes). Each gets its own training tensors, held-out prompts, run
# directories, samples and result files, so the two never mix.
DATASET="${DATASET:-pop909}"
case "$DATASET" in
pop909)
    TASK=melchord                                   # tasks.py entry for the duet models
    DUET_DATA=pop909                                # data/${DUET_DATA}_{melody,chord}_cp4_v2.pt
    SS_DATA=data/pop909_melchord_tagged_cp16_v2.pt  # single-stream corpus
    SS_RUN_TAG=tagged
    DS_SUFFIX=""                                    # appended to scratch folders
    _EVAL_SRC=input/heldout_v5; _OUT_ROOT=temp/E1; RESULTS_TAG=E1
    # Held-out songs dropped from generation and scoring. 506 and 786 have
    # no chord note inside the prompt window, so no system is given
    # anything to continue; 456 has no Whole-Song Gen output. Leaves 92.
    _EXCLUDE="456 506 786"
    ;;
nottingham)
    TASK=melchord_nottingham
    DUET_DATA=nottingham
    SS_DATA=data/nottingham_melchord_tagged_cp16_v2.pt
    SS_RUN_TAG=nottingham_tagged
    DS_SUFFIX=_nottingham
    _EVAL_SRC=input/nottingham_heldout; _OUT_ROOT=temp/E1_nottingham; RESULTS_TAG=E1_nottingham
    _EXCLUDE=""
    ;;
*) echo "unknown DATASET '$DATASET' (pop909 nottingham)" >&2; exit 1 ;;
esac
# RESULTS_TAG_OVERRIDE=E1_sc5: write results/figures under another name (keeps the paper's E1_* files)
RESULTS_TAG="${RESULTS_TAG_OVERRIDE:-$RESULTS_TAG}"

# ---- the paper's evaluation protocol -----------------------------------
# Every system continues the same prompts: the first PROMPT_LENGTH frames
# (sixteenth notes; 80 = five bars) of each held-out song, to GEN_LENGTH
# frames in total, N_SAMPLES times.
PROMPT_LENGTH="${PROMPT_LENGTH:-80}"
GEN_LENGTH="${GEN_LENGTH:-416}"
N_SAMPLES="${N_SAMPLES:-3}"
EXCLUDE_SONGS="${EXCLUDE_SONGS-$_EXCLUDE}"
EVAL_SRC="${EVAL_SRC:-$_EVAL_SRC}"         # built by prepare_data.sh eval
OUT_ROOT="${OUT_ROOT:-$_OUT_ROOT}"         # generated samples, one folder per system
PROMPTS="$OUT_ROOT/prompts"

# The pretrained single-stream backbone (Jiang et al., ISMIR 2025).
BACKBONE="${BACKBONE:-ckpt/cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt}"

# ---- system registry ----------------------------------------------------
# Friendly name -> the internal id every output folder, table and figure
# uses. Keep these ids: the scoring and plotting code keys on them.
system_id() {
    case "$1" in
        duet)          echo A3ctcaT ;;
        duet_stale)    echo A3stale ;;
        duet_v2)       echo A3v2 ;;
        duet_v2c48)    echo A3v2c48 ;;
        duet_prev)     echo A3f ;;
        duet_v3)       echo A3v3 ;;
        duet_v3r)      echo A3v3r ;;
        duet_v3h)      echo A3v3h ;;
        duet_v3o)      echo A3v3o ;;
        duet_jf)       echo A3jf ;;
        duet_jfr)      echo A3jfr ;;
        duet_jfm)      echo A3jfm ;;
        duet_v3g)      echo A3v3g ;;
        duet_jfmg)     echo A3jfmg ;;
        duet_v3g15)    echo A3v3g15 ;;
        duet_v3g2)     echo A3v3g2 ;;
        duet_jfmg15)   echo A3jfmg15 ;;
        duet_jfmg2)    echo A3jfmg2 ;;
        duet_jfmg15s8)      echo A3jfmg15s8 ;;
        duet_jfmg15rnd)     echo A3jfmg15rnd ;;
        duet_jfmg15s8rnd)   echo A3jfmg15s8rnd ;;
        duet_jfmg15R2)      echo A3jfmg15R2 ;;
        duet_jfmg15s8R2)    echo A3jfmg15s8R2 ;;
        duet_jfmg15rndR2)   echo A3jfmg15rndR2 ;;
        duet_jfmg15s8rndR2) echo A3jfmg15s8rndR2 ;;
        duet_jfme)     echo A3jfme ;;
        duet_jfmeg)    echo A3jfmeg ;;
        duet_jfmeg15)  echo A3jfmeg15 ;;
        duet_jfmeg15ne) echo A3jfmeg15ne ;;
        duet_jfms)     echo A3jfms ;;
        duet_jfms15)   echo A3jfms15 ;;
        duet_jfmssolo) echo A3jfmssolo ;;
        duet_diffusion)                  echo Diffusion ;;
        duet_diffusion_cfg15)            echo Diffusion_cfg15 ;;
        duet_diffusion_cfg15_confident)  echo Diffusion_cfg15_confident ;;
        duet_diffusion_joint)            echo DiffusionJoint ;;
        duet_diffusion_joint_cfg15)      echo DiffusionJoint_cfg15 ;;
        duet_diffusion_gatedjoint)       echo DiffusionGatedJoint ;;
        duet_diffusion_gatedjoint_cfg15) echo DiffusionGatedJoint_cfg15 ;;
        duet_diffusion_gatedjoint_noquery)       echo DiffusionGatedJointNoQuery ;;
        duet_diffusion_gatedjoint_noquery_cfg15) echo DiffusionGatedJointNoQuery_cfg15 ;;
        duet_jfmg_gatedjoint)       echo MaskFrameGatedJoint ;;
        duet_jfmg_gatedjoint_cfg15) echo MaskFrameGatedJoint_cfg15 ;;
        duet_v3rk0)    echo A3v3rK0 ;;
        duet_v3rr3)    echo A3v3rr3 ;;
        duet_joint)    echo A3jt ;;
        duet_jointmix) echo A3jm ;;
        duet_k0)       echo A3K0 ;;
        duet_bestar)   echo A3ar ;;
        duet_prevmix)  echo A3fm ;;
        duet_v2mix)    echo A3v2m ;;
        duet_prevk0)   echo A3fK0 ;;
        duet_prevr3)   echo A3fr3 ;;
        duet_experts)  echo A3exp ;;
        duet_experts_frozen) echo A3expfz ;;
        duet_experts_a3) echo A3exp24 ;;   # Sep 24 A3 architecture + per-stream local modules
        duet_experts_a3p) echo A3exp24p ;;   # A3exp24 + router prior
        duet_experts_v2_last) echo A3exp24v2_last ;;   # v2, last checkpoint (step 12000; vast INFER_CKPT=last)
        duet_experts_v2) echo A3exp24v2 ;;   # a3p + cross-pair low-rank Q/K/V, shared backbone experts, staged alignment
        expert_mel)    echo Xmel ;;      # training only: duet_experts' stream experts
        expert_chord)  echo Xchord ;;
        dense)         echo D1 ;;
        no_draft)      echo A1 ;;
        xattn_only)    echo C1 ;;      # rebuttal: no_draft w/o MoE (cross-attention only)
        ss_finetuned)  echo S1 ;;
        ss_scratch)    echo S-scratch ;;
        wholesong)     echo WSfv4 ;;
        amt)           echo AMT ;;
        *) echo "unknown system '$1' (duet duet_stale dense no_draft ss_finetuned ss_scratch wholesong amt; variants: $DUET_VARIANTS)" >&2; return 1 ;;
    esac
}
# decode-only sweep of duet_jfmg's checkpoint at guidance 1.5: steps 8
# (s8), random unmasking order (rnd), 2 stream-refine rounds (R2)
JFMG15_SWEEP="duet_jfmg15s8 duet_jfmg15rnd duet_jfmg15s8rnd duet_jfmg15R2 duet_jfmg15s8R2 duet_jfmg15rndR2 duet_jfmg15s8rndR2"
# Duet variants (README "Improving Duet's co-generation"), all decoded
# without a leader: three retrains (duet_v2, duet_v2c48, duet_prev) and
# four decodes of the paper's duet checkpoint, plus the AR-head mix on
# two of the retrains (duet_prevmix, duet_v2mix) and duet_prev's AR
# heads alone (duet_prevk0) and its refine run 3 rounds (duet_prevr3).
# Scored when complete, kept out of Table 1 and Figure 2.
DUET_VARIANTS="duet_experts duet_experts_frozen duet_experts_a3 duet_experts_a3p duet_experts_v2 duet_experts_v2_last duet_v2 duet_v2c48 duet_prev duet_v3 duet_joint duet_jointmix duet_k0 duet_bestar duet_prevmix duet_v2mix duet_prevk0 duet_prevr3 duet_v3r duet_v3rk0 duet_v3rr3 duet_v3h duet_v3o duet_jf duet_jfr duet_jfm duet_v3g duet_jfmg duet_v3g15 duet_v3g2 duet_jfmg15 duet_jfmg2 $JFMG15_SWEEP duet_jfme duet_jfmeg duet_jfmeg15 duet_jfmeg15ne duet_jfms duet_jfms15 duet_jfmssolo duet_diffusion duet_diffusion_cfg15 duet_diffusion_cfg15_confident duet_diffusion_joint duet_diffusion_joint_cfg15 duet_diffusion_gatedjoint duet_diffusion_gatedjoint_cfg15 duet_diffusion_gatedjoint_noquery duet_diffusion_gatedjoint_noquery_cfg15 duet_jfmg_gatedjoint duet_jfmg_gatedjoint_cfg15"
ALL_SYSTEMS="duet duet_stale dense no_draft xattn_only ss_finetuned ss_scratch wholesong amt $DUET_VARIANTS"

# expert_dir mel|chord: the run directory train.sh expert_mel / expert_chord
# wrote (its best checkpoint is picked by validation loss at load).
expert_dir() {
    local pat="ckpt/cp_transformer_v0.42_size1_pop909ft_expert_$1${DS_SUFFIX}_batch_*_schedule" runs
    mapfile -t runs < <(compgen -G "$pat" || true)
    [[ ${#runs[@]} -eq 1 ]] || {
        echo "ERROR: expected one run matching $pat, found ${#runs[@]}." \
             "Run 'train.sh expert_$1' or set EXPERT_$( [[ $1 == mel ]] && echo MEL || echo CHORD )=<run dir>." >&2; exit 1; }
    echo "${runs[0]}"
}

# Number of visible GPUs (CUDA_VISIBLE_DEVICES, else what torch sees).
n_gpus() {
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .
    else
        python -c "import torch; print(max(torch.cuda.device_count(), 1))"
    fi
}

# need <path> <hint>: stop with a hint when a required input is missing.
need() { [[ -e "$1" ]] || { echo "ERROR: $1 not found. $2" >&2; exit 1; }; }

# shard <words...>: with SHARD=K/N, keep every N-th word starting at the
# K-th (0-based), so N jobs on N GPUs split a song list between them;
# without SHARD, all of them.
shard() {
    if [[ -z "${SHARD:-}" ]]; then echo "$*"; return; fi
    local k="${SHARD%/*}" n="${SHARD#*/}" i=0 w out=()
    [[ "$k" =~ ^[0-9]+$ && "$n" =~ ^[0-9]+$ && "$k" -lt "$n" ]] || {
        echo "ERROR: SHARD=$SHARD, expected K/N with 0 <= K < N" >&2; exit 1; }
    for w in "$@"; do (( i++ % n == k )) && out+=("$w"); done
    echo "${out[@]}"
}
