#!/usr/bin/env bash
# Codec v2b on the cluster: the stride-4 MIDI codec with 16 codebooks,
# quantizer dropout and roll v2 (key releases, pedal row, soft onset/offset
# targets), the same recipe as scripts/colab.sh with
#   CORPUS_SUFFIX=_r ROLL_VERSION=2 N_Q=16 Q_DROPOUT=0.5
# Run every stage through slurm/run.sbatch (see the header there).
#
#   data    rebuild the three corpora with key-release + pedal sidecars
#           (CPU): aria_colab_r (first ARIA_FILES of Aria deduped),
#           pop909_midi_r (POP909's main files) and maestro_val_midi_r
#           (MAESTRO v3 validation, downloading the 57 MB MIDI zip if
#           needed). A corpus that is already built is skipped.
#   train   the codec on every visible GPU (BATCH_SIZE per GPU; 16 x 2
#           GPUs = Colab's 32), MAX_STEPS (120000); a resubmit resumes
#           from ckpt/$RUN_NAME/last.ckpt. LR (3e-4). PRIOR_WEIGHT (0): CRT-style
#           latent prior (its share of the objective, relative to the
#           reconstruction loss); INIT_CKPT: fine-tune from a codec checkpoint.
#   diag    threshold sweep on maestro_val_midi_r (midi_rvq.py eval), then
#           codec_diag.py on MAESTRO val + Aria held-out pieces at every
#           depth in DEPTHS (8 12 16), json in temp/codec_diag/$RUN_NAME, plus
#           per-codebook usage (step 4: SimVQ/FSQ if a level uses < 95%).
#   ar      AR v2 (midi_ar.py, cp layout) on the first CODEC_DEPTH (12) codebooks
#           of CODEC_RUN's best checkpoint, which is pinned in
#           ckpt/$AR_RUN/codec.txt on first start so a resume never swaps codecs.
#           AR_ARCH (cp; rq = pre-norm Llama time axis fed the sum of codebook
#           embeddings, the fix for cp's collapsed time axis, see train/global_std)
#           AR_SIZE (2) AR_LR (3e-4) AR_DROPOUT (0) AR_FRAMES (3000 = 60 s)
#           AR_BATCH (8) AR_ACCUM (1) AR_STEPS (120000). On a 40 GB A100 size 2
#           needs AR_BATCH=4 AR_ACCUM=2 (batch 8 OOMs). One GPU (as on Colab); resubmit or
#           REQUEUE=1 resumes from ckpt/$AR_RUN/last.ckpt.
#   ar_sample  MIDI samples of AR_RUN's lowest-val_loss checkpoint into
#           temp/ar_samples/$AR_RUN: continuations (AR_PROMPT s of prompt,
#           AR_SECONDS in all) of MAESTRO val, Aria val and POP909 val
#           pieces, plus unconditional ones; N_SAMPLES pieces each, PER_PIECE (1)
#           samples per piece. TEMP (1.0) TOP_K (250);
#           SAMPLE_TAG appends _<tag> to the folder.
#
# Train the codec on ONE GPU at BATCH_SIZE=32: the 2-GPU DDP run learned far
# slower (val_note_f1 0.48 vs 0.62 at 10k steps) for reasons not found yet.
#
# Knobs: ARIA_DIR (/nfs-stor/xinyue.li/data/aria-midi/deduped),
#   POP909_DIR (/nfs-stor/xinyue.li/data/POP909-Dataset/POP909),
#   MAESTRO_MIDI_ROOT (duet/data/maestro-v3.0.0-midi), ARIA_FILES (150000),
#   RUN_NAME (rvq_aria_pop909_r2q16d_s4), MIX_FRAC (0.2), DIAG_PIECES (30)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STAGE="${1:?usage: codec_v2.sh data|train|diag|code_stats|ar|ar_check|ar_sample}"

ARIA="aria_colab_r"; POP="pop909_midi_r"; MAE="maestro_val_midi_r"
RUN_NAME="${RUN_NAME:-rvq_aria_pop909_r2q16d_s4}"
CODEC_RUN="${CODEC_RUN:-rvq_r2q16d_1gpu_test}"   # the 1-GPU v2b codec (MAESTRO F1 .928 at 12 codebooks)
AR_RUN="${AR_RUN:-ar_v2b_q12_cp2}"

best_ckpt() {  # the highest val_note_f1 checkpoint of run $1 (default RUN_NAME)
    ls "ckpt/${1:-$RUN_NAME}"/*val_note_f1=*.ckpt 2>/dev/null \
        | sed 's/.*val_note_f1=\([0-9.]*\)\.ckpt$/\1 &/' | sort -g | tail -1 | cut -d' ' -f2-
}

case "$STAGE" in
data)
    JOBS="${SLURM_CPUS_PER_TASK:-8}"
    if [[ ! -f "data/$ARIA.keydur.bin" ]]; then
        ARIA_DIR="${ARIA_DIR:-/nfs-stor/xinyue.li/data/aria-midi/deduped}"
        need "$ARIA_DIR" "unpack Aria deduped there (scripts/aria.sh download) or set ARIA_DIR"
        python preprocess_time_grid.py prep --name "$ARIA" --midi_dir "$ARIA_DIR" \
            --max_files "${ARIA_FILES:-150000}" --jobs "$JOBS"
    fi
    if [[ ! -f "data/$POP.keydur.bin" ]]; then
        POP909_DIR="${POP909_DIR:-/nfs-stor/xinyue.li/data/POP909-Dataset/POP909}"
        need "$POP909_DIR" "clone https://github.com/music-x-lab/POP909-Dataset or set POP909_DIR"
        python preprocess_time_grid.py prep --name "$POP" --midi_dir "$POP909_DIR" --exclude_dir versions --jobs "$JOBS"
    fi
    if [[ ! -f "data/$MAE.keydur.bin" ]]; then
        M="${MAESTRO_MIDI_ROOT:-$DUET/data/maestro-v3.0.0-midi}"
        [[ -f "$M/maestro-v3.0.0.csv" ]] || MAESTRO_MIDI_ROOT="$M" bash "$ROOT/scripts/maestro.sh" download_midi
        python preprocess_time_grid.py prep --name "$MAE" --maestro_root "$M" --maestro_split validation --jobs "$JOBS"
    fi
    for c in $ARIA $POP $MAE; do
        python -c "import json;d=json.load(open('data/$c.json'));print('$c:',d['pieces'],'pieces',d['hours'],'h')"
    done
    ;;
train)
    for c in $ARIA $POP $MAE; do need "data/$c.keydur.bin" "run codec_v2.sh data first"; done
    nvidia-smi --query-gpu=index,name,memory.used --format=csv
    python midi_rvq.py train --data "data/$ARIA" --mix_data "data/$POP" --mix_frac "${MIX_FRAC:-0.2}" \
        --val_data "data/$MAE" --stride 4 --n_q 16 --q_dropout 0.5 --roll_version 2 \
        --max_steps "${MAX_STEPS:-120000}" --batch_size "${BATCH_SIZE:-16}" --workers "${WORKERS:-6}" \
        --run_name "$RUN_NAME" --wandb "${WANDB:-0}" --lr "${LR:-3e-4}" --prior_weight "${PRIOR_WEIGHT:-0}" \
        ${INIT_CKPT:+--init_ckpt "$INIT_CKPT"}
    ;;
diag)
    C=$(best_ckpt); [[ -n "$C" ]] || { echo "ERROR: no checkpoint in ckpt/$RUN_NAME" >&2; exit 1; }
    echo "codec $C"
    compgen -G "${C%.ckpt}.eval_$MAE.json" >/dev/null \
        || python midi_rvq.py eval --ckpt "$C" --data "data/$MAE" --max_pieces "${EVAL_PIECES:-30}" | grep -v '^piece'
    OUT="temp/codec_diag/$RUN_NAME"; mkdir -p "$OUT"
    for depth in ${DEPTHS:-8 12 16}; do
        for spec in $MAE:all $ARIA:val; do
            python codec_diag.py --ckpt "$C" --data "data/${spec%%:*}" --split "${spec##*:}" \
                --pieces "${DIAG_PIECES:-30}" --depth "$depth" --out "$OUT/diag_${spec%%:*}_${spec##*:}_q$depth.json"
        done
    done
    python - "$OUT" <<'PY'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + '/diag_*.json')):
    d = json.load(open(f))
    print(f"{f.rsplit('/', 1)[1][5:-5]:32s} P {d['precision']:.3f} R {d['recall']:.3f} F1 {d['f1']:.3f} "
          f"offset F1 {d['f1_offset']:.3f}")
u = json.load(open(sorted(glob.glob(sys.argv[1] + '/diag_maestro*_q*.json'))[0])).get('codebook_usage', {})
print('codebook usage (MAESTRO val, share of codes used / perplexity):')
print('  ' + '  '.join(f"{q} {v['used']:.2f}/{v['perplexity']:.0f}" for q, v in u.items()))
PY
    ;;
ar)
    for c in $ARIA $POP; do need "data/$c.keydur.bin" "run codec_v2.sh data first"; done
    mkdir -p "ckpt/$AR_RUN"; pin="ckpt/$AR_RUN/codec.txt"
    if [[ -f "$pin" ]]; then C=$(cat "$pin"); else C=${CODEC_CKPT:-$(best_ckpt "$CODEC_RUN")}; echo "$C" > "$pin"; fi
    [[ -f "$C" ]] || { echo "ERROR: codec '$C' (pinned in $pin) not found" >&2; exit 1; }
    echo "codec $C"
    nvidia-smi --query-gpu=index,name,memory.used --format=csv
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python midi_ar.py train --run_name "$AR_RUN" --codec "$C" --arch "${AR_ARCH:-cp}" --size "${AR_SIZE:-2}" \
        --lr "${AR_LR:-3e-4}" --dropout "${AR_DROPOUT:-0}" --codec_depth "${CODEC_DEPTH:-12}" --data "data/$ARIA" \
        --mix_data "data/$POP" --mix_frac "${MIX_FRAC:-0.2}" --frames "${AR_FRAMES:-3000}" \
        --batch_size "${AR_BATCH:-8}" --accumulate "${AR_ACCUM:-1}" --max_steps "${AR_STEPS:-120000}" --workers "${WORKERS:-6}" --wandb "${WANDB:-0}"
    ;;
anim)  # animation of one MAESTRO val window through the codec: CODEC_CKPT (default: best of RUN_NAME), PIECE, START
    C=${CODEC_CKPT:-$(best_ckpt)}; [[ -n "$C" && -f "$C" ]] || { echo "ERROR: no codec checkpoint '$C'" >&2; exit 1; }
    echo "codec $C"
    python codec_anim.py --ckpt "$C" --data "data/$MAE" --out "temp/codec_anim/$(basename "$(dirname "$C")")_${ANIM_TAG:-piece${PIECE:-r}}" \
        ${PIECE:+--piece "$PIECE"} ${START:+--start "$START"} --seconds "${ANIM_SECONDS:-8}"
    ;;
code_stats)  # codes' predictability without an AR: per-level unigram entropy, held-out bigram CE, repeat rate
    # CODECS: checkpoints to compare (default: the v2b codec and the latent-prior fine-tune)
    CODECS="${CODECS:-ckpt/rvq_r2q16d_1gpu_test/rvq_r2q16d_1gpu_test.step=118000.val_note_f1=0.9141.ckpt ckpt/rvq_v2b_crt05/last.ckpt}"
    for spec in $ARIA:val $MAE:all; do
        python code_stats.py --ckpts $CODECS --data "data/${spec%%:*}" --split "${spec##*:}" --pieces "${STAT_PIECES:-200}" --levels "${CODEC_DEPTH:-8}"
    done
    ;;
ar_check)  # one batch of Aria val windows through AR_RUN's last.ckpt: per-codebook CE, q0 entropy, gradients
    python ar_check.py --ckpt "ckpt/$AR_RUN/last.ckpt" --data "data/$ARIA" --split val
    ;;
ar_sample)
    C=$(cat "ckpt/$AR_RUN/codec.txt")
    A=$(ls "ckpt/$AR_RUN"/*val_loss=*.ckpt 2>/dev/null \
        | sed 's/.*val_loss=\([0-9.]*\)\.ckpt$/\1 &/' | sort -g | head -1 | cut -d' ' -f2-)
    [[ -n "$A" ]] || { echo "ERROR: no val_loss checkpoint in ckpt/$AR_RUN" >&2; exit 1; }
    echo "AR $A"; echo "codec $C"
    # no diag json for this codec (e.g. last.ckpt) -> defaults; `|| true` keeps pipefail from killing the job silently
    J=$(ls "${C%.ckpt}".eval_$MAE.json 2>/dev/null | head -1 || true)
    [[ -n "$J" ]] || echo "no ${C%.ckpt}.eval_$MAE.json, using default read-out"
    read TH GAP < <(python -c "import json,sys;d=json.load(open(sys.argv[1])) if sys.argv[1] else {};print(d.get('threshold',0.8),d.get('min_gap',2))" "$J")
    echo "read-out: threshold $TH, min_gap $GAP"
    OUT="temp/ar_samples/$AR_RUN${SAMPLE_TAG:+_$SAMPLE_TAG}"  # SAMPLE_TAG keeps sweeps apart
    common=(--ckpt "$A" --codec "$C" --n "${N_SAMPLES:-8}" --per_piece "${PER_PIECE:-1}" --seconds "${AR_SECONDS:-30}" --temperature "${TEMP:-1.0}"
            --top_k "${TOP_K:-250}" --threshold "$TH" --min_gap "$GAP")
    # $MAE is held out whole; $ARIA's val pieces were never trained on; $POP was mixed in whole
    for c in $MAE:all $ARIA:val $POP:val; do
        python midi_ar.py sample "${common[@]}" --data "data/${c%%:*}" --split "${c##*:}" \
            --out "$OUT/${c%%:*}" --prompt_seconds "${AR_PROMPT:-10}"
    done
    python midi_ar.py sample "${common[@]}" --out "$OUT/unconditional"
    echo "samples in $OUT:"; du -sh "$OUT"; ls "$OUT"/*/ | head -60
    ;;
*) echo "unknown stage '$STAGE' (data train diag anim code_stats ar ar_check ar_sample)" >&2; exit 1 ;;
esac
