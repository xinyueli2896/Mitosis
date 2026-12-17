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
#           from ckpt/$RUN_NAME/last.ckpt.
#   diag    threshold sweep on maestro_val_midi_r (midi_rvq.py eval), then
#           codec_diag.py on MAESTRO val + Aria held-out pieces at every
#           depth in DEPTHS (8 12 16), json in temp/codec_diag/$RUN_NAME, plus
#           per-codebook usage (step 4: SimVQ/FSQ if a level uses < 95%).
#
# Knobs: ARIA_DIR (/nfs-stor/xinyue.li/data/aria-midi/deduped),
#   POP909_DIR (/nfs-stor/xinyue.li/data/POP909-Dataset/POP909),
#   MAESTRO_MIDI_ROOT (duet/data/maestro-v3.0.0-midi), ARIA_FILES (150000),
#   RUN_NAME (rvq_aria_pop909_r2q16d_s4), MIX_FRAC (0.2), DIAG_PIECES (30)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STAGE="${1:?usage: codec_v2.sh data|train|diag}"

ARIA="aria_colab_r"; POP="pop909_midi_r"; MAE="maestro_val_midi_r"
RUN_NAME="${RUN_NAME:-rvq_aria_pop909_r2q16d_s4}"

best_ckpt() {  # the highest val_note_f1 checkpoint of the run
    ls "ckpt/$RUN_NAME"/*val_note_f1=*.ckpt 2>/dev/null \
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
        --run_name "$RUN_NAME" --wandb "${WANDB:-0}"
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
*) echo "unknown stage '$STAGE' (data train diag)" >&2; exit 1 ;;
esac
