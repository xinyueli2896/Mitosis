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
#   data_big  (CPU) the larger AR corpora: $ARIA_FULL (all of Aria deduped, so its
#           first pieces are exactly aria_colab_r and aria_colab_r's val pieces stay
#           held out), $POPX (POP909 + Pop1K7 at POP1K7_DIR; the annotated release's
#           src_00* folders, its test folder held out; the rendered chord track is
#           dropped, and the melody track too when it duplicates the piano track) and
#           $MAET (MAESTRO v3 train). Train the AR on them with
#           AR_DATA=$ARIA_FULL AR_MIX=$POPX+$MAET AR_MIX_FRAC=0.15+0.1.
#   ar_eval  CE of the best checkpoint of each run in EVAL_RUNS on the same fixed
#           windows (aria_colab_r val, MAESTRO val; held out from every run), json
#           in temp/ar_eval/. EVAL_BATCHES (100) x 4 windows of 60 s.
#   ar_sample  MIDI samples of AR_RUN's lowest-val_loss checkpoint into
#           temp/ar_samples/$AR_RUN: continuations (AR_PROMPT s of prompt,
#           AR_SECONDS in all) of MAESTRO val, Aria val and POP909 val
#           pieces, plus unconditional ones; N_SAMPLES pieces each, PER_PIECE (1)
#           samples per piece. TEMP (1.0) TOP_K (250);
#           SAMPLE_TAG appends _<tag> to the folder. DECODE_DEPTH=N also writes each sample
#           decoded from its first N codebooks (<stem>_qN.mid); FINE_TEMP samples codebooks
#           >= FINE_FROM (8) at their own temperature. Codes are kept as <stem>.codes.npy.
#   data_pruned  (CPU) $ARIA_PRUNED from Aria pruned (ARIA_PRUNED_DIR, ~821k files, about
#           the data Aria itself trained on), with every piece held out by $ARIA_FULL's val
#           split left out: same recording id, or same composition via the metadata json
#           (scripts/aria_holdout.py; list and counts in data/${ARIA_PRUNED}_exclude.{txt,json}).
#           The Aria-only baseline: ar with AR_DATA=$ARIA_PRUNED AR_MIX=none.
#   mt_data  (CPU) the multitrack pilot corpora from the GigaMIDI expressive subset
#           (scripts/gigamidi.sh filter): $MT_TRAIN from $GIGA_MT/train, $MT_VAL from
#           $GIGA_MT/validation (test stays held out). Every track is kept, drums too, with
#           a track id per note and each track's own pedal.
#   mt_train  the multitrack codec on ONE GPU, same recipe as v2b (16 codebooks, q_dropout 0.5,
#           stride 4). MT_MODE=track (default): the per-track codec, the v2 piano codec run on
#           one track at a time (any number of instruments; TuttiLM later lists the active
#           tracks per frame, cp-style), fine-tuned from INIT_CKPT (ckpt/rvq_v2b_crt05/last.ckpt;
#           INIT_CKPT=none trains from scratch); RUN_NAME rvq_mt_track_q16. MT_MODE=group: the
#           4-group roll v3 baseline (keys/guitar, bass, other, drums merged; [16, 89, T]), RUN_NAME
#           rvq_mt_v3q16. MT_MODE=track_prog: the per-track codec whose codes also carry the track's
#           program (read back by a program head; tutti_codec.py then stores no program), fine-tuned
#           from rvq_mt_track_q16, RUN_NAME rvq_mt_trackprog_q16, logs val_program{,_vote}_acc_q{1,4,8,16}.
#           MT_MODE=joint: the joint codec (all tracks of a window together; cross-track attention
#           before and after RVQ, CROSS_LAYERS 2, MAX_TRACKS 8, batches of BATCH_SIZE 6 piece windows),
#           fine-tuned from rvq_mt_trackprog_q16, RUN_NAME rvq_mt_joint_q16.
#           TensorBoard logs val_note_f1{,_q8,_q12}_<group>; the pilot passes at
#           about 0.85 per group at 8 and 12 codebooks.
#
# Train the codec on ONE GPU at BATCH_SIZE=32: the 2-GPU DDP run learned far
# slower (val_note_f1 0.48 vs 0.62 at 10k steps) for reasons not found yet.
#
# Knobs: ARIA_DIR (/nfs-stor/xinyue.li/data/aria-midi/deduped),
#   POP909_DIR (/nfs-stor/xinyue.li/data/POP909-Dataset/POP909),
#   MAESTRO_MIDI_ROOT (duet/data/maestro-v3.0.0-midi), ARIA_FILES (150000),
#   RUN_NAME (rvq_aria_pop909_r2q16d_s4), MIX_FRAC (0.2), DIAG_PIECES (30)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STAGE="${1:?usage: codec_v2.sh tb|tutti_rt|mt_listen|data|data_big|data_pruned|mt_data|mt_train|train|diag|code_stats|ar|ar_check|ar_eval|ar_sample}"

ARIA="aria_colab_r"; POP="pop909_midi_r"; MAE="maestro_val_midi_r"
ARIA_FULL="aria_full_r"; POPX="pop909_pop1k7_r"; MAET="maestro_train_r"   # data_big
ARIA_PRUNED="aria_pruned_r"                                                  # data_pruned
MT_TRAIN="gigamidi_mt_train_r"; MT_VAL="gigamidi_mt_val_r"                  # mt_data
GIGA_MT="${GIGA_MT:-/nfs-stor/xinyue.li/data/gigamidi/expressive_mt_v2}"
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
data_big)
    JOBS="${SLURM_CPUS_PER_TASK:-8}"
    if [[ ! -f "data/$ARIA_FULL.keydur.bin" ]]; then
        ARIA_DIR="${ARIA_DIR:-/nfs-stor/xinyue.li/data/aria-midi/deduped}"
        need "$ARIA_DIR" "unpack Aria deduped there (scripts/aria.sh download) or set ARIA_DIR"
        python preprocess_time_grid.py prep --name "$ARIA_FULL" --midi_dir "$ARIA_DIR" --jobs "$JOBS"
    fi
    if [[ ! -f "data/$POPX.keydur.bin" ]]; then
        POP909_DIR="${POP909_DIR:-/nfs-stor/xinyue.li/data/POP909-Dataset/POP909}"
        POP1K7_DIR="${POP1K7_DIR:-/home/xinyue.li/pop1k7}"
        need "$POP909_DIR" "clone https://github.com/music-x-lab/POP909-Dataset or set POP909_DIR"
        need "$POP1K7_DIR" "set POP1K7_DIR to the Pop1K7 folder"
        # the annotated release: src_001..src_004 (test/ stays held out); otherwise the whole folder
        P17=$(compgen -G "$POP1K7_DIR/src_*" | sort | tr '\n' ' ' || true); P17=${P17:-$POP1K7_DIR}
        echo "Pop1K7 folders: $P17"
        # track names, and whether a melody track repeats notes of another track (then it would count twice)
        DROP=$(python - $P17 <<'PY'
import glob, os, sys, collections
import numpy as np, pretty_midi
files = sorted(f for d in sys.argv[1:] for f in glob.glob(os.path.join(d, '**', '*.mid*'), recursive=True))
print(f'{len(files)} Pop1K7 files', file=sys.stderr)
names, dup = collections.Counter(), []
for f in files[:: max(1, len(files) // 40)][:40]:
    try:
        m = pretty_midi.PrettyMIDI(f)
    except Exception:
        continue
    tr = {i.name.strip().lower(): i for i in m.instruments}
    names.update(list(tr))
    if 'melody' in tr and len(tr['melody'].notes):
        other = {(n.pitch, round(n.start * 50)) for k, i in tr.items() if k != 'melody' for n in i.notes}
        dup.append(np.mean([(n.pitch, round(n.start * 50)) in other for n in tr['melody'].notes]))
print('track names (files with each):', dict(names), file=sys.stderr)
drop = ['chord'] if 'chord' in names else []
if dup:
    print(f'melody notes also in another track: {np.mean(dup):.0%} (mean over {len(dup)} files)', file=sys.stderr)
    if np.mean(dup) > 0.5:
        drop.append('melody')
print(' '.join(drop))
PY
)
        echo "dropping tracks: ${DROP:-none}"
        python preprocess_time_grid.py prep --name "$POPX" --midi_dir "$POP909_DIR" $P17 --exclude_dir versions test \
            ${DROP:+--drop_tracks $DROP} --jobs "$JOBS"
    fi
    if [[ ! -f "data/$MAET.keydur.bin" ]]; then
        M="${MAESTRO_MIDI_ROOT:-$DUET/data/maestro-v3.0.0-midi}"
        [[ -f "$M/maestro-v3.0.0.csv" ]] || MAESTRO_MIDI_ROOT="$M" bash "$ROOT/scripts/maestro.sh" download_midi
        python preprocess_time_grid.py prep --name "$MAET" --maestro_root "$M" --maestro_split train --jobs "$JOBS"
    fi
    for c in $ARIA_FULL $POPX $MAET; do
        python -c "import json;d=json.load(open('data/$c.json'));print('$c:',d['pieces'],'pieces',d['hours'],'h',d.get('files_per_source',''))"
    done
    # aria_colab_r must be the head of $ARIA_FULL, or its val pieces would leak into the new AR's training split
    python - "data/$ARIA" "data/$ARIA_FULL" <<'PY'
import sys, numpy as np
a, b = (np.load(p + '.pieces.npz') for p in sys.argv[1:])
n = len(a['count'])
ok = len(b['count']) >= n and all((a[k] == b[k][:n]).all() for k in ('count', 'length_ms'))
print(f'{sys.argv[1]} ({n} pieces) is the head of {sys.argv[2]} ({len(b["count"])}):', 'yes' if ok else 'NO')
sys.exit(0 if ok else 1)
PY
    ;;
data_pruned)
    D="${ARIA_PRUNED_DIR:-/nfs-stor/xinyue.li/data/aria-midi/pruned}"
    need "$D/.done" "scripts/aria.sh download with SUBSET=pruned first, or set ARIA_PRUNED_DIR"
    need "data/$ARIA_FULL.txt" "build $ARIA_FULL first (codec_v2.sh data_big): its val split defines the held-out pieces"
    [[ -f "data/$ARIA_PRUNED.keydur.bin" ]] && { echo "data/$ARIA_PRUNED exists"; exit 0; }
    META=$(find "$D" "${ARIA_DIR:-/nfs-stor/xinyue.li/data/aria-midi/deduped}" -maxdepth 3 -name metadata.json 2>/dev/null | tr '\n' ' ' || true)
    echo "metadata: ${META:-none}"
    python "$ROOT/scripts/aria_holdout.py" --subset_dir "$D" --heldout "data/$ARIA_FULL" --meta $META \
        --out "data/${ARIA_PRUNED}_exclude.txt"
    python preprocess_time_grid.py prep --name "$ARIA_PRUNED" --midi_dir "$D" \
        --exclude_list "data/${ARIA_PRUNED}_exclude.txt" --jobs "${SLURM_CPUS_PER_TASK:-8}"
    python -c "import json;d=json.load(open('data/$ARIA_PRUNED.json'));print('$ARIA_PRUNED:',d['pieces'],'pieces',d['hours'],'h, left out',d['excluded_by_list'],'skipped',d['skipped'])"
    ;;
mt_data)
    JOBS="${SLURM_CPUS_PER_TASK:-8}"
    for spec in "$MT_TRAIN:train" "$MT_VAL:validation"; do
        c=${spec%%:*}; d="$GIGA_MT/${spec##*:}"
        [[ -f "data/$c.track.bin" ]] && { echo "data/$c exists, skipped"; continue; }
        need "$d" "run scripts/gigamidi.sh filter first (GIGA_OUT=$GIGA_MT) or set GIGA_MT"
        python preprocess_time_grid.py prep --name "$c" --midi_dir "$d" --max_minutes 21 --jobs "$JOBS"
    done
    for c in $MT_TRAIN $MT_VAL; do
        python - "data/$c" <<'PY'
import json, sys, numpy as np
from midi_rvq import Corpus, program_group, GROUP_NAMES
d = json.load(open(sys.argv[1] + '.json')); c = Corpus(sys.argv[1])
g = np.bincount(np.concatenate([program_group(c.piece(i)['program']) for i in range(0, len(c), max(1, len(c) // 500))]), minlength=4)
print(f"{sys.argv[1]}: {d['pieces']} pieces, {d['hours']} h; notes per group (sampled):",
      dict(zip(GROUP_NAMES, (g / g.sum()).round(3).tolist())))
PY
    done
    ;;
tb)  # latest logged scalars of run TB_RUN (default RUN_NAME) matching TB_PAT (default 'val_'), via scripts/tb_last.py
    python "$ROOT/scripts/tb_last.py" "tb_logs/${TB_RUN:-$RUN_NAME}" "${TB_PAT:-val_}"
    ls "ckpt/${TB_RUN:-$RUN_NAME}" 2>/dev/null || true
    ;;
mt_listen)  # multitrack round trip of MT_N (8) GigaMIDI val pieces with >= 3 tracks, first MT_SECONDS (60) s,
            # at each depth in MT_DEPTHS (8 16): orig/recon MIDI + per-track F1 in temp/mt_listen/<run>_q<depth>
    R="${RUN_NAME/#rvq_aria_pop909_r2q16d_s4/rvq_mt_track_q16}"
    C=${CODEC_CKPT:-$(best_ckpt "$R")}; [[ -n "$C" && -f "$C" ]] || { echo "ERROR: no checkpoint for $R" >&2; exit 1; }
    echo "codec $C"
    for depth in ${MT_DEPTHS:-8 16}; do
        python midi_rvq.py mt_listen --ckpt "$C" --data "data/$MT_VAL" --out "temp/mt_listen/${R}_q$depth" \
            --n "${MT_N:-8}" --seconds "${MT_SECONDS:-60}" --depth "$depth"
    done
    ;;
tutti_rt)  # whole-piece round trip with tutti_codec.py: the first MT_N (8) GigaMIDI val files with >= 3 tracks
           # -> temp/tutti_rt/<run>_q<depth>/<file>{.tutti.npz,_recon.mid,.json} (MIDI back with every track and program)
    R="${RUN_NAME/#rvq_aria_pop909_r2q16d_s4/rvq_mt_track_q16}"
    C=${CODEC_CKPT:-$(best_ckpt "$R")}; [[ -n "$C" && -f "$C" ]] || { echo "ERROR: no checkpoint for $R" >&2; exit 1; }
    FILES=$(python - "data/$MT_VAL" "${MT_N:-8}" <<'PY'
import sys, numpy as np
from preprocess_time_grid import Corpus
c, n = Corpus(sys.argv[1]), int(sys.argv[2])
paths = [l.rstrip('\n').split('\t', 2)[2] for l in open(sys.argv[1] + '.txt')]
ids = [i for i in np.random.default_rng(0).permutation(len(c)) if len(np.unique(c.tracks(i))) >= 3][:n]
print(' '.join(paths[i] for i in ids))
PY
)
    for depth in ${MT_DEPTHS:-8 16}; do
        for f in $FILES; do
            python tutti_codec.py roundtrip "$f" "temp/tutti_rt/${R}_q$depth" --ckpt "$C" --depth "$depth" \
                | python -c "import json,sys;d=json.load(sys.stdin);print(d['src'].rsplit('/',1)[-1],'q%d'%d['depth'],'%.0f bit/s'%d['bitrate_bps'],' '.join('%d:%.3f'%(t['program'],t['f1']) for t in d['tracks']))"
        done
    done
    ;;
mt_train)
    for c in $MT_TRAIN $MT_VAL; do need "data/$c.track.bin" "run codec_v2.sh mt_data first"; done
    nvidia-smi --query-gpu=index,name,memory.used --format=csv
    case "${MT_MODE:-track}" in
    track)
        RUN_NAME="${RUN_NAME/#rvq_aria_pop909_r2q16d_s4/rvq_mt_track_q16}"
        INIT_CKPT="${INIT_CKPT:-ckpt/rvq_v2b_crt05/last.ckpt}"; [[ "$INIT_CKPT" == none ]] && INIT_CKPT=""
        [[ -z "$INIT_CKPT" ]] || need "$INIT_CKPT" "set INIT_CKPT to the CRT codec, or INIT_CKPT=none"
        MODE_ARGS=(--roll_version 2 --per_track 1 --prior_weight "${PRIOR_WEIGHT:-0.5}")
        LR="${LR:-1e-4}"; MAX_STEPS="${MAX_STEPS:-60000}" ;;
    track_prog)  # per-track codec whose codes also represent the instrument, fine-tuned from the per-track codec
        RUN_NAME="${RUN_NAME/#rvq_aria_pop909_r2q16d_s4/rvq_mt_trackprog_q16}"
        INIT_CKPT="${INIT_CKPT:-$(best_ckpt rvq_mt_track_q16)}"
        need "$INIT_CKPT" "train MT_MODE=track first, or set INIT_CKPT"
        MODE_ARGS=(--roll_version 2 --per_track 1 --program_codes 1 --program_weight "${PROGRAM_WEIGHT:-0.1}"
                   --prior_weight "${PRIOR_WEIGHT:-0.5}")
        LR="${LR:-1e-4}"; MAX_STEPS="${MAX_STEPS:-30000}" ;;
    joint)  # joint multitrack codec: cross-track attention before and after RVQ (gated, so it starts exactly as
            # the program-coding per-track codec), on windows of up to MAX_TRACKS (8) tracks of one piece
        RUN_NAME="${RUN_NAME/#rvq_aria_pop909_r2q16d_s4/rvq_mt_joint_q16}"
        INIT_CKPT="${INIT_CKPT:-$(best_ckpt rvq_mt_trackprog_q16)}"
        need "$INIT_CKPT" "train MT_MODE=track_prog first, or set INIT_CKPT"
        MODE_ARGS=(--roll_version 2 --per_track 1 --program_codes 1 --program_weight "${PROGRAM_WEIGHT:-0.1}"
                   --max_tracks "${MAX_TRACKS:-8}" --cross_layers "${CROSS_LAYERS:-2}" --prior_weight "${PRIOR_WEIGHT:-0.5}")
        BATCH_SIZE="${BATCH_SIZE:-6}"; LR="${LR:-1e-4}"; MAX_STEPS="${MAX_STEPS:-30000}" ;;
    group)
        RUN_NAME="${RUN_NAME/#rvq_aria_pop909_r2q16d_s4/rvq_mt_v3q16}"
        MODE_ARGS=(--roll_version 3) ;;
    *) echo "ERROR: MT_MODE is track, track_prog, joint or group" >&2; exit 1 ;;
    esac
    python midi_rvq.py train --data "data/$MT_TRAIN" --val_data "data/$MT_VAL" --stride 4 --n_q 16 --q_dropout 0.5 \
        "${MODE_ARGS[@]}" --max_steps "${MAX_STEPS:-120000}" --batch_size "${BATCH_SIZE:-32}" --workers "${WORKERS:-6}" \
        --run_name "$RUN_NAME" --wandb "${WANDB:-0}" --lr "${LR:-3e-4}" ${INIT_CKPT:+--init_ckpt "$INIT_CKPT"}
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
    C=${CODEC_CKPT:-$(best_ckpt)}; [[ -n "$C" ]] || { echo "ERROR: no checkpoint in ckpt/$RUN_NAME" >&2; exit 1; }
    echo "codec $C"   # CODEC_CKPT: any codec file (e.g. a last.ckpt); DEPTHS="$(seq 1 16)" for the per-depth sweep
    compgen -G "${C%.ckpt}.eval_$MAE.json" >/dev/null \
        || python midi_rvq.py eval --ckpt "$C" --data "data/$MAE" --max_pieces "${EVAL_PIECES:-30}" | grep -v '^piece'
    OUT="temp/codec_diag/$RUN_NAME"; mkdir -p "$OUT"
    for depth in ${DEPTHS:-8 12 16}; do
        for spec in ${DIAG_SETS:-$MAE:all $ARIA:val}; do
            python codec_diag.py --ckpt "$C" --data "data/${spec%%:*}" --split "${spec##*:}" \
                --pieces "${DIAG_PIECES:-30}" --depth "$depth" --out "$OUT/diag_${spec%%:*}_${spec##*:}_q$depth.json"
        done
    done
    python - "$OUT" <<'PY'
import glob, json, sys
import re
for f in sorted(glob.glob(sys.argv[1] + '/diag_*.json'), key=lambda f: (re.sub(r'_q\d+', '', f), int(re.search(r'_q(\d+)', f).group(1)))):
    d = json.load(open(f))
    kf, pf = d.get('key_frame', {}).get('f1', float('nan')), d.get('pedal_frame', {}).get('f1', float('nan'))
    print(f"{f.rsplit('/', 1)[1][5:-5]:32s} P {d['precision']:.3f} R {d['recall']:.3f} F1 {d['f1']:.3f} "
          f"offset F1 {d['f1_offset']:.3f} vel MAE {d.get('velocity_mae_midi') or float('nan'):5.2f} "
          f"key-down F1 {kf:.3f} pedal F1 {pf:.3f}")
u = json.load(open(sorted(glob.glob(sys.argv[1] + '/diag_maestro*_q*.json'))[0])).get('codebook_usage', {})
print('codebook usage (MAESTRO val, share of codes used / perplexity):')
print('  ' + '  '.join(f"{q} {v['used']:.2f}/{v['perplexity']:.0f}" for q, v in u.items()))
PY
    ;;
ar)
    AR_DATA="${AR_DATA:-$ARIA}"; AR_MIX="${AR_MIX:-$POP}"; AR_MIX_FRAC="${AR_MIX_FRAC:-${MIX_FRAC:-0.2}}"
    AR_MIX=${AR_MIX//+/ }; AR_MIX_FRAC=${AR_MIX_FRAC//+/ }   # '+' separates corpora (sbatch --export splits on commas)
    [[ $AR_MIX == none ]] && { AR_MIX=""; AR_MIX_FRAC=""; }   # AR_MIX=none: AR_DATA only (an empty export would fall back to $POP)
    for c in $AR_DATA $AR_MIX; do need "data/$c.keydur.bin" "run codec_v2.sh data (or data_big) first"; done
    mkdir -p "ckpt/$AR_RUN"; pin="ckpt/$AR_RUN/codec.txt"
    if [[ -f "$pin" ]]; then C=$(cat "$pin"); else C=${CODEC_CKPT:-$(best_ckpt "$CODEC_RUN")}; echo "$C" > "$pin"; fi
    [[ -f "$C" ]] || { echo "ERROR: codec '$C' (pinned in $pin) not found" >&2; exit 1; }
    echo "codec $C"
    nvidia-smi --query-gpu=index,name,memory.used --format=csv
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    mixd=(); for c in $AR_MIX; do mixd+=("data/$c"); done   # (printf with no args would still print one "data/")
    python midi_ar.py train --run_name "$AR_RUN" --codec "$C" --arch "${AR_ARCH:-cp}" --size "${AR_SIZE:-2}" \
        --lr "${AR_LR:-3e-4}" --dropout "${AR_DROPOUT:-0}" --codec_depth "${CODEC_DEPTH:-12}" --data "data/$AR_DATA" \
        --mix_data ${mixd[@]+"${mixd[@]}"} --mix_frac $AR_MIX_FRAC --frames "${AR_FRAMES:-3000}" \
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
ar_eval)  # every run in EVAL_RUNS scored on the same fixed windows, held out from all of them
    OUT="temp/ar_eval"; mkdir -p "$OUT"
    EVAL_SETS=${EVAL_SETS:-}; EVAL_SETS=${EVAL_SETS//+/ }; EVAL_RUNS=${EVAL_RUNS:-}; EVAL_RUNS=${EVAL_RUNS//+/ }
    for run in ${EVAL_RUNS:-ar_v2b_q8_rq2 ar_crt05_q8_rq2}; do
        A=$(ls "ckpt/$run"/*val_loss=*.ckpt 2>/dev/null \
            | sed 's/.*val_loss=\([0-9.]*\)\.ckpt$/\1 &/' | sort -g | head -1 | cut -d' ' -f2- || true)
        [[ -n "$A" ]] || { echo "skip $run: no val_loss checkpoint"; continue; }
        for spec in ${EVAL_SETS:-$ARIA:val $MAE:all}; do   # EVAL_SETS: corpus:split pairs, '+'-separated
            python midi_ar.py eval --ckpt "$A" --codec "$(cat "ckpt/$run/codec.txt")" --data "data/${spec%%:*}" \
                --split "${spec##*:}" --batches "${EVAL_BATCHES:-100}" --out "$OUT/${run}_${spec%%:*}${EVAL_SETS:+_${spec##*:}}.json"
        done
    done
    python - "$OUT" <<'PY'
import glob, json, os, sys
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    d = json.load(open(f))
    ce = d['ce_per_codebook']  # runs of different depth: compare 'q0-7', the levels they share
    print(f"{os.path.basename(f)[:-5]:48s} loss {d['loss']:.4f} ({len(ce)} cb)  q0-7 {sum(ce[:8]) / len(ce[:8]):.4f}  q0 {ce[0]:.3f}  "
          f"({d['windows']} windows, {os.path.basename(d['ckpt'])})")
PY
    ;;
ar_sample)
    for AR_RUN in ${AR_RUN//+/ }; do   # AR_RUN may list several runs, '+'-separated, sampled one after another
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
                --top_k "${TOP_K:-250}" --threshold "$TH" --min_gap "$GAP" --decode_depth "${DECODE_DEPTH:-0}"
                ${FINE_TEMP:+--fine_temperature "$FINE_TEMP" --fine_from "${FINE_FROM:-8}"})
        # $MAE is held out whole; $ARIA's val pieces were never trained on; $POP was mixed in whole
        for c in $MAE:all $ARIA:val $POP:val; do
            python midi_ar.py sample "${common[@]}" --data "data/${c%%:*}" --split "${c##*:}" \
                --out "$OUT/${c%%:*}" --prompt_seconds "${AR_PROMPT:-10}"
        done
        python midi_ar.py sample "${common[@]}" --out "$OUT/unconditional"
        echo "samples in $OUT:"; du -sh "$OUT"; { ls "$OUT"/*/ | head -60; } || true   # head closes the pipe early: SIGPIPE must not end the loop under pipefail
    done
    ;;
*) echo "unknown stage '$STAGE' (data data_big train diag anim code_stats ar ar_check ar_eval ar_sample)" >&2; exit 1 ;;
esac
