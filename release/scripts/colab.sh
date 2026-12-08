#!/usr/bin/env bash
# Train the MIDI codec and the AR on Google Colab when no cluster GPU is free.
# Colab has no SLURM, so this stands in for slurm/run.sbatch there. Run it from
# the repo's release/ folder after mounting Google Drive at /content/drive:
#
#   bash scripts/colab.sh data     # build or restore the corpora
#   bash scripts/colab.sh codec    # stride-4 codec, in the background
#   bash scripts/colab.sh ar       # cp-layout AR on the best codec, in the background
#   bash scripts/colab.sh status   # GPU, last log lines, checkpoints
#   bash scripts/colab.sh watch    # block while training runs, status every WATCH_MIN (10)
#                                  # minutes: Colab kills a runtime with no running cell
#                                  # as idle, so keep this cell running
#   bash scripts/colab.sh listen   # best codec ckpt: threshold sweep on MAESTRO val, then
#                                  # N_LISTEN (4) pieces x LISTEN_SECONDS (30) of each corpus,
#                                  # original and reconstruction as MIDI + mp3 in $DRIVE/listen
#   bash scripts/colab.sh codec_diag  # error breakdown of a codec (codec_diag.py); DIAG_DEPTHS="8 16" per depth
#   bash scripts/colab.sh resume codec|ar   # data + that stage + watch, for a fresh runtime
#
# Checkpoints, logs and built corpora live in $DRIVE (default
# MyDrive/sym2aud), so a new runtime picks up where the last one stopped:
# rerun `data` (copies the corpora back) and the training stage (resumes
# from last.ckpt).
#
# data:
#   Aria deduped (371k files) from Hugging Face (loubb/aria-midi), the first
#   ARIA_FILES (150000) of them as corpus aria_colab; POP909's 909 main files
#   (versions/ skipped) as pop909_midi; MAESTRO validation (maestro_val_midi)
#   from the public c0smic1atte/midi-codec-ar repo.
# Knobs: DRIVE, ARIA_FILES, MIX_FRAC (0.2), STRIDE (4), N_Q (8),
#   CORPUS_SUFFIX (''; _r = corpora rebuilt with key releases + pedal), ROLL_VERSION (1; 2 needs _r),
#   Q_DROPOUT (0), CODEC_DEPTH (AR on the first N codebooks), AR_SIZE (1), AR_LR (1e-4), AR_DROPOUT (0.1),
#   CODEC_STEPS (120000), CODEC_BATCH (32), AR_FRAMES (3000), AR_BATCH (8), AR_STEPS (60000; ~20 h on an L4),
#   WANDB (0), CODEC_RUN (rvq_aria_pop909_q8_s4), AR_RUN (ar_cp1_<CODEC_RUN minus rvq_>),
#   ar_listen: AR_PROMPT (10), AR_SECONDS (30), N_LISTEN (4), TEMP (1.0), TOP_K (250)
#   MIRROR (1: while watching, copy the training run's best checkpoint + last.ckpt to Drive every
#   MIRROR_MIN (60) minutes, so a new runtime resumes from last.ckpt; 0: local disk only)
#
# Codec and AR runs being trained write checkpoints to the runtime's local disk (the top-k
# rotation would otherwise fill Drive's Trash); finished codec runs are read from Drive via
# ckpt/<run> -> $DRIVE/ckpt/<run>. Run `watch` (or `mirror`) while training, or the best
# checkpoint never reaches Drive.
#
# 16-codebook codec with quantizer dropout (half the batches use only the first 8..16 codebooks,
# so every prefix decodes; pick the depth from codec_diag.py --depth), then the AR on it:
#   CODEC_RUN=rvq_aria_pop909_q16d_s4 N_Q=16 Q_DROPOUT=0.5 bash scripts/colab.sh resume codec
#   CODEC_RUN=rvq_aria_pop909_q16d_s4 bash scripts/colab.sh resume ar
set -euo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/colab.sh"
cd "$(dirname "${BASH_SOURCE[0]}")/../duet"
STAGE="${1:?usage: colab.sh data|codec|ar|status}"
DRIVE="${DRIVE:-/content/drive/MyDrive/sym2aud}"
[[ -d /content/drive/MyDrive ]] || { echo "mount Google Drive first (drive.mount('/content/drive'))" >&2; exit 1; }
mkdir -p "$DRIVE"/{ckpt,data,logs} data
# logs straight to Drive; ckpt/ is local: finished codec runs are linked to their Drive folder, the run
# being trained gets a real local dir (local_run_dir) that mirror_all copies to Drive
[[ -L ckpt ]] && rm ckpt
mkdir -p ckpt "$DRIVE/ckpt_ar"
for d in "$DRIVE"/ckpt/*/; do [[ -d "$d" && ! -e "ckpt/$(basename "$d")" ]] && ln -s "${d%/}" "ckpt/$(basename "$d")"; done
for d in tb_logs logs_csv; do [[ -e $d ]] || ln -s "$DRIVE/logs" $d; done
CODEC_RUN="${CODEC_RUN:-rvq_aria_pop909_q8_s4}"
AR_RUN="${AR_RUN:-ar_cp1_${CODEC_RUN#rvq_}}"
# CORPUS_SUFFIX=_r selects corpora rebuilt with key releases + pedal (needed by ROLL_VERSION=2 codecs)
CS="${CORPUS_SUFFIX:-}"; ARIA="aria_colab$CS"; POP="pop909_midi$CS"; MAE="maestro_val_midi$CS"
# Checkpoints are written to the runtime's local disk and only the best one + last.ckpt are copied to
# Drive: Lightning's top-k rotation deletes files, and a delete on Drive goes to Trash and keeps counting
# against the quota (rotating straight on Drive filled it). Each mirror pass sends at most the superseded
# best + the old last.ckpt to Trash, so MIRROR_MIN (60) bounds the churn.
mirror_run() {  # mirror_run <local ckpt dir> <Drive dir> <max|min>: best step= checkpoint + last.ckpt
    local src="$1" dst="$2" mode="$3" f best
    [[ "${MIRROR:-1}" == 1 && -d "$src" && ! -L "$src" ]] || return 0
    mkdir -p "$dst"
    best=$(python - "$src" "$mode" <<'PY'
import glob, re, sys
r = [(float(m.group(1)), f) for f in glob.glob(sys.argv[1] + '/*step=*.ckpt')
     if (m := re.search(r'=([0-9.]+)\.ckpt$', f))]
if r: print((max if sys.argv[2] == 'max' else min)(r)[1])
PY
)
    for f in $best "$src/last.ckpt"; do
        [[ -f "$f" ]] || continue
        [[ -f "$dst/${f##*/}" && ! "$f" -nt "$dst/${f##*/}" ]] && continue
        cp "$f" "$dst/${f##*/}.tmp" && mv "$dst/${f##*/}.tmp" "$dst/${f##*/}" && echo "mirrored $f to Drive"
    done
    # a step= checkpoint this runtime no longer holds as its best; only once it has a best of its own,
    # so a fresh runtime (which restored just last.ckpt) never wipes the Drive copy
    [[ -n "$best" ]] || return 0
    for f in "$dst"/*step=*.ckpt; do
        [[ -f "$f" && "${f##*/}" != "${best##*/}" ]] && rm -f "$f" && echo "dropped ${f##*/} from Drive"
    done
    return 0
}
mirror_all() {
    mirror_run "ckpt/$CODEC_RUN" "$DRIVE/ckpt/$CODEC_RUN" max
    mirror_run "ckpt/$AR_RUN" "$DRIVE/ckpt_ar/$AR_RUN" min
}
local_run_dir() {  # local_run_dir <run> <Drive dir>: a real local ckpt dir, seeded with Drive's last.ckpt
    [[ -L "ckpt/$1" ]] && rm "ckpt/$1"
    mkdir -p "ckpt/$1" "$2"
    if [[ ! -f "ckpt/$1/last.ckpt" && -f "$2/last.ckpt" ]]; then
        echo "restoring $1/last.ckpt from Drive"; cp "$2/last.ckpt" "ckpt/$1/"
    fi
}
export PYTHONPATH="$PWD/transformers_roformer_moe/src:$PWD"

best_codec() {  # the saved codec checkpoint with the lowest val_loss (read from the TensorBoard logs)
    python - "ckpt/$CODEC_RUN" "tb_logs/$CODEC_RUN" <<'PY'
import glob, re, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
vl = {}
for f in sorted(glob.glob(sys.argv[2] + '/version_*/events*')):
    e = EventAccumulator(f, size_guidance={'scalars': 0}); e.Reload()
    if 'val_loss' in e.Tags()['scalars']:
        vl.update({x.step + 1: x.value for x in e.Scalars('val_loss')})  # val at step N-1 belongs to ckpt step=N
rows = []
for c in glob.glob(sys.argv[1] + '/*.ckpt'):
    m = re.search(r'step=(\d+)', c)
    if not m: continue  # last.ckpt: its global_step can be stale (a lagging Drive copy), so it is never picked
    step = int(m.group(1))
    if step in vl: rows.append((vl[step], step, c))
for v, step, c in sorted(rows):
    print(f'  val_loss {v:.4f}  step {step}  {c}', file=sys.stderr)
print(min(rows)[2])
PY
}
restore() {  # restore <corpus>: Drive -> local; returns 1 if Drive has none
    [[ -f "$DRIVE/data/$1.notes.bin" ]] || return 1
    [[ -f "data/$1.notes.bin" ]] || cp "$DRIVE/data/$1".* data/
}
save() { cp "data/$1".* "$DRIVE/data/"; }

case "$STAGE" in
data)
    pip -q install pytorch_lightning pretty_midi joblib huggingface_hub
    if ! restore $ARIA; then
        A=/content/aria; mkdir -p $A
        [[ -f $A/deduped.tar.gz ]] || wget -q --show-progress -O $A/deduped.tar.gz \
            https://huggingface.co/datasets/loubb/aria-midi/resolve/main/aria-midi-v1-deduped-ext.tar.gz
        [[ -d $A/deduped ]] || { mkdir -p $A/deduped; tar -xzf $A/deduped.tar.gz -C $A/deduped; }
        python preprocess_time_grid.py prep --name $ARIA --midi_dir $A/deduped --max_files "${ARIA_FILES:-150000}"
        save $ARIA
    fi
    if ! restore $POP; then
        [[ -d /content/POP909-Dataset ]] || git clone -q --depth 1 https://github.com/music-x-lab/POP909-Dataset /content/POP909-Dataset
        python preprocess_time_grid.py prep --name $POP --midi_dir /content/POP909-Dataset/POP909 --exclude_dir versions
        save $POP
    fi
    if [[ ! -f data/$MAE.notes.bin ]] && ! restore $MAE; then
        if [[ -z "$CS" ]]; then
            python -c "from huggingface_hub import snapshot_download as s; s('c0smic1atte/midi-codec-ar', local_dir='.', allow_patterns=['data/$MAE*'])"
        else
            M=/content/maestro; mkdir -p $M
            [[ -f $M/maestro-v3.0.0/maestro-v3.0.0.csv ]] || { wget -q -O $M/midi.zip \
                https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip && unzip -q -o $M/midi.zip -d $M; }
            python preprocess_time_grid.py prep --name $MAE --maestro_root $M/maestro-v3.0.0 --maestro_split validation
            save $MAE
        fi
    fi
    for c in $ARIA $POP $MAE; do echo "$c: $(python -c "import json;d=json.load(open('data/$c.json'));print(d['pieces'],'pieces',d['hours'],'h')" 2>/dev/null || ls -la data/$c.notes.bin)"; done
    df -h "$DRIVE" | tail -1
    ;;
codec)
    local_run_dir "$CODEC_RUN" "$DRIVE/ckpt/$CODEC_RUN"
    nohup python midi_rvq.py train --data data/$ARIA --mix_data data/$POP --mix_frac "${MIX_FRAC:-0.2}" \
        --val_data data/$MAE --stride "${STRIDE:-4}" --n_q "${N_Q:-8}" --q_dropout "${Q_DROPOUT:-0}" --roll_version "${ROLL_VERSION:-1}" --max_steps "${CODEC_STEPS:-120000}" \
        --batch_size "${CODEC_BATCH:-32}" --workers 6 --wandb "${WANDB:-0}" --run_name "$CODEC_RUN" \
        >> "$DRIVE/logs/codec.log" 2>&1 &
    echo "codec training in the background (pid $!), log $DRIVE/logs/codec.log"
    ;;
ar)
    # the codec an AR run tokenizes with is fixed for the run's life: pinned in $DRIVE/ckpt_ar/<run>/codec.txt on
    # first start (CODEC_CKPT overrides the pick), so a resume on a new runtime can never swap codecs
    mkdir -p "$DRIVE/ckpt_ar/$AR_RUN"
    pin="$DRIVE/ckpt_ar/$AR_RUN/codec.txt"
    if [[ -f "$pin" ]]; then C=$(cat "$pin"); else C=${CODEC_CKPT:-$(best_codec)}; echo "$C" > "$pin"; fi
    [[ -f "$C" ]] || { echo "codec $C (pinned in $pin) not found" >&2; exit 1; }
    echo "codec $C"
    local_run_dir "$AR_RUN" "$DRIVE/ckpt_ar/$AR_RUN"
    nohup python midi_ar.py train --run_name "$AR_RUN" --codec "$C" --arch cp --size "${AR_SIZE:-1}" \
        --lr "${AR_LR:-1e-4}" --dropout "${AR_DROPOUT:-0.1}" ${CODEC_DEPTH:+--codec_depth "$CODEC_DEPTH"} --data data/$ARIA \
        --mix_data data/$POP --mix_frac "${MIX_FRAC:-0.2}" --frames "${AR_FRAMES:-3000}" \
        --batch_size "${AR_BATCH:-8}" --max_steps "${AR_STEPS:-60000}" --workers 6 --wandb "${WANDB:-0}" \
        >> "$DRIVE/logs/ar.log" 2>&1 &
    echo "AR training in the background (pid $!), log $DRIVE/logs/ar.log"
    ;;
status)
    echo "training processes: $(pgrep -fc 'midi_(rvq|ar).py train' || true)"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
    python - <<'PY'
import glob, os, time
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for f in sorted(glob.glob('tb_logs/*/version_*/events*') + glob.glob('logs_csv/*/version_*/metrics.csv')):
    if f.endswith('.csv'):
        print(f, open(f).read().strip().splitlines()[-1][:200]); continue
    e = EventAccumulator(f, size_guidance={'scalars': 0}); e.Reload()
    tags = e.Tags()['scalars']
    if 'train_loss' not in tags: continue
    s = e.Scalars('train_loss')
    rate = (s[-1].step - s[0].step) / max(1, s[-1].wall_time - s[0].wall_time) * 3600
    print(f'{f}: step {s[-1].step}, train_loss {s[-1].value:.3f}, {rate:.0f} steps/h, '
          f'last log {time.time() - s[-1].wall_time:.0f} s ago')
    for t in tags:
        if t.startswith('val'): v = e.Scalars(t)[-1]; print(f'  {t} {v.value:.4f} @ step {v.step}')
PY
    for l in codec ar; do [[ -f "$DRIVE/logs/$l.log" ]] && { echo "== $l.log"; tr '\r' '\n' < "$DRIVE/logs/$l.log" | grep -v '^\s*$' | tail -3 | cut -c1-200; }; done
    ls -la ckpt/*/ 2>/dev/null | tail -8
    ;;
listen)
    C=$(best_codec)
    echo "codec $C"
    python midi_rvq.py eval --ckpt "$C" --data data/$MAE --max_pieces "${EVAL_PIECES:-30}" \
        --thresholds 0.5 0.6 0.7 0.8 0.9 --min_gaps 0 2 | grep -v -E 'I0000|WARNING|TensorFlow|AVX'
    read TH GAP < <(python -c "import json,glob;d=json.load(open(sorted(glob.glob('${C%.ckpt}.eval_$MAE.json'))[-1]));print(d['threshold'],d['min_gap'])")
    echo "read-out: threshold $TH, min_gap $GAP"
    command -v fluidsynth >/dev/null || { apt-get -qq update && apt-get -qq install -y fluidsynth fluid-soundfont-gm >/dev/null; }
    OUT="$DRIVE/listen/$CODEC_RUN"
    for c in $MAE $POP $ARIA; do
        python midi_rvq.py listen --ckpt "$C" --data data/$c --out "$OUT/$c" --n "${N_LISTEN:-4}" \
            --seconds "${LISTEN_SECONDS:-30}" --threshold "$TH" --min_gap "$GAP" | grep -E 'note F1'
    done
    for m in "$OUT"/*/*.mid; do
        [[ -f "${m%.mid}.mp3" ]] && continue
        fluidsynth -ni -q -g 0.8 -r 44100 -F /tmp/x.wav /usr/share/sounds/sf2/FluidR3_GM.sf2 "$m" >/dev/null 2>&1 \
            && ffmpeg -loglevel error -y -i /tmp/x.wav -b:a 192k "${m%.mid}.mp3"
    done
    echo "samples in $OUT:"; du -sh "$OUT"; ls "$OUT"/*/ | head -40
    ;;
ar_listen)  # AR samples: continuations of held-out pieces (prompt AR_PROMPT s, AR_SECONDS s in all) + unconditional
    pin="$DRIVE/ckpt_ar/$AR_RUN/codec.txt"; C=$(cat "$pin")
    A=$(ls "ckpt/$AR_RUN"/*step=*.ckpt "$DRIVE/ckpt_ar/$AR_RUN"/*step=*.ckpt 2>/dev/null \
        | awk -F'val_loss=' '{print $2" "$0}' | sort -n | head -1 | cut -d' ' -f2-)
    echo "AR $A"; echo "codec $C"
    J="${C%.ckpt}.eval_$MAE.json"
    read TH GAP < <(python -c "import json,os;d=json.load(open('$J')) if os.path.exists('$J') else {};print(d.get('threshold',0.8),d.get('min_gap',2))")
    echo "read-out: threshold $TH, min_gap $GAP"
    command -v fluidsynth >/dev/null || { apt-get -qq update && apt-get -qq install -y fluidsynth fluid-soundfont-gm >/dev/null; }
    OUT="$DRIVE/listen/$AR_RUN"
    # $MAE is held out whole; $ARIA and $POP give their val pieces (i % 10 == 1). The AR
    # trained on $ARIA's train split only, but on ALL of $POP (it was the mixed-in corpus)
    for c in $MAE:all $ARIA:val $POP:val; do
        python midi_ar.py sample --ckpt "$A" --codec "$C" --data "data/${c%%:*}" --split "${c##*:}" \
            --out "$OUT/${c%%:*}" --n "${N_LISTEN:-4}" --seconds "${AR_SECONDS:-30}" \
            --prompt_seconds "${AR_PROMPT:-10}" --temperature "${TEMP:-1.0}" --top_k "${TOP_K:-250}" \
            --threshold "$TH" --min_gap "$GAP" 2>&1 | grep -E 'notes$|Error|error'
    done
    python midi_ar.py sample --ckpt "$A" --codec "$C" --out "$OUT/unconditional" --n "${N_LISTEN:-4}" \
        --seconds "${AR_SECONDS:-30}" --temperature "${TEMP:-1.0}" --top_k "${TOP_K:-250}" \
        --threshold "$TH" --min_gap "$GAP" 2>&1 | grep -E 'notes$|Error|error'
    for m in "$OUT"/*/*.mid; do
        [[ -f "${m%.mid}.mp3" ]] && continue
        fluidsynth -ni -q -g 0.8 -r 44100 -F /tmp/x.wav /usr/share/sounds/sf2/FluidR3_GM.sf2 "$m" >/dev/null 2>&1 \
            && ffmpeg -loglevel error -y -i /tmp/x.wav -b:a 192k "${m%.mid}.mp3"
    done
    echo "samples in $OUT:"; du -sh "$OUT"; ls "$OUT"/*/ | head -60
    ;;
codec_diag)  # where a codec loses notes: MAESTRO val + Aria val error breakdown, json in $DRIVE/listen/$CODEC_RUN
    # codec: the AR run's pinned one if it has one, else the best of CODEC_RUN (threshold-swept first);
    # DIAG_DEPTHS="8 12 16" decodes only that many leading codebooks (quantizer-dropout codecs)
    if [[ -f "$DRIVE/ckpt_ar/$AR_RUN/codec.txt" ]]; then C=$(cat "$DRIVE/ckpt_ar/$AR_RUN/codec.txt"); else C=$(best_codec); fi
    echo "codec $C"
    compgen -G "${C%.ckpt}.eval_$MAE.json" >/dev/null || python midi_rvq.py eval --ckpt "$C" --data data/$MAE \
        --max_pieces "${EVAL_PIECES:-30}" | grep -v -E 'I0000|WARNING|TensorFlow|AVX|^piece'
    mkdir -p "$DRIVE/listen/$CODEC_RUN"
    for depth in ${DIAG_DEPTHS:-0}; do
        for spec in $MAE:all $ARIA:val; do
            python codec_diag.py --ckpt "$C" --data "data/${spec%%:*}" --split "${spec##*:}" --pieces "${DIAG_PIECES:-30}" \
                --depth "$depth" --out "$DRIVE/listen/$CODEC_RUN/diag_${spec%%:*}_${spec##*:}_q${depth}.json" 2>&1 | grep -v Warning
        done
    done
    ;;
mirror)  # mirror loop on its own (e.g. from the Colab terminal, next to a watch cell already running)
    while pgrep -f 'midi_(rvq|ar).py train' >/dev/null; do mirror_all; sleep $(( ${MIRROR_MIN:-60} * 60 )); done
    mirror_all
    ;;
watch)
    sleep 60; last_mirror=$(date +%s)
    while pgrep -f 'midi_(rvq|ar).py train' >/dev/null; do
        if (( $(date +%s) - last_mirror >= ${MIRROR_MIN:-60} * 60 )); then mirror_all || true; last_mirror=$(date +%s); fi
        date -u +%H:%M; bash "$SELF" status 2>&1 | grep -E 'tb_logs|val_note_f1|val_loss|training processes' | cut -c1-160
        sleep $(( ${WATCH_MIN:-10} * 60 ))
    done
    mirror_all || true
    echo "no training process left"; bash "$SELF" status 2>&1 | tail -15
    ;;
resume)
    S="${2:?usage: colab.sh resume codec|ar}"
    bash "$SELF" data && bash "$SELF" "$S" && bash "$SELF" watch
    ;;
*) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
