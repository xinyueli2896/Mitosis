#!/usr/bin/env bash
# Train the MIDI codec and the AR on Google Colab when no cluster GPU is free.
# Colab has no SLURM, so this stands in for slurm/run.sbatch there. Run it from
# the repo's release/ folder after mounting Google Drive at /content/drive:
#
#   bash scripts/colab.sh data     # build or restore the corpora
#   bash scripts/colab.sh codec    # stride-4 codec, in the background
#   bash scripts/colab.sh ar       # cp-layout AR on the best codec, in the background
#   bash scripts/colab.sh status   # GPU, last log lines, checkpoints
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
#   CODEC_STEPS (120000), CODEC_BATCH (32), AR_FRAMES (3000), AR_BATCH (8),
#   WANDB (0), CODEC_RUN (rvq_aria_pop909_q8_s4)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../duet"
STAGE="${1:?usage: colab.sh data|codec|ar|status}"
DRIVE="${DRIVE:-/content/drive/MyDrive/sym2aud}"
[[ -d /content/drive/MyDrive ]] || { echo "mount Google Drive first (drive.mount('/content/drive'))" >&2; exit 1; }
mkdir -p "$DRIVE"/{ckpt,data,logs} data
# checkpoints and logs straight to Drive
[[ -e ckpt ]] || ln -s "$DRIVE/ckpt" ckpt
for d in tb_logs logs_csv; do [[ -e $d ]] || ln -s "$DRIVE/logs" $d; done
CODEC_RUN="${CODEC_RUN:-rvq_aria_pop909_q8_s4}"
export PYTHONPATH="$PWD/transformers_roformer_moe/src:$PWD"

restore() {  # restore <corpus>: Drive -> local; returns 1 if Drive has none
    [[ -f "$DRIVE/data/$1.notes.bin" ]] || return 1
    [[ -f "data/$1.notes.bin" ]] || cp "$DRIVE/data/$1".* data/
}
save() { cp "data/$1".* "$DRIVE/data/"; }

case "$STAGE" in
data)
    pip -q install pytorch_lightning pretty_midi joblib huggingface_hub
    if ! restore aria_colab; then
        A=/content/aria; mkdir -p $A
        [[ -f $A/deduped.tar.gz ]] || wget -q --show-progress -O $A/deduped.tar.gz \
            https://huggingface.co/datasets/loubb/aria-midi/resolve/main/aria-midi-v1-deduped-ext.tar.gz
        [[ -d $A/deduped ]] || { mkdir -p $A/deduped; tar -xzf $A/deduped.tar.gz -C $A/deduped; }
        python preprocess_time_grid.py prep --name aria_colab --midi_dir $A/deduped --max_files "${ARIA_FILES:-150000}"
        save aria_colab
    fi
    if ! restore pop909_midi; then
        [[ -d /content/POP909-Dataset ]] || git clone -q --depth 1 https://github.com/music-x-lab/POP909-Dataset /content/POP909-Dataset
        python preprocess_time_grid.py prep --name pop909_midi --midi_dir /content/POP909-Dataset/POP909 --exclude_dir versions
        save pop909_midi
    fi
    if [[ ! -f data/maestro_val_midi.notes.bin ]]; then
        python -c "from huggingface_hub import snapshot_download as s; s('c0smic1atte/midi-codec-ar', local_dir='.', allow_patterns=['data/maestro_val_midi*'])"
    fi
    for c in aria_colab pop909_midi maestro_val_midi; do echo "$c: $(python -c "import json;d=json.load(open('data/$c.json'));print(d['pieces'],'pieces',d['hours'],'h')" 2>/dev/null || ls -la data/$c.notes.bin)"; done
    df -h "$DRIVE" | tail -1
    ;;
codec)
    nohup python midi_rvq.py train --data data/aria_colab --mix_data data/pop909_midi --mix_frac "${MIX_FRAC:-0.2}" \
        --val_data data/maestro_val_midi --stride "${STRIDE:-4}" --n_q "${N_Q:-8}" --max_steps "${CODEC_STEPS:-120000}" \
        --batch_size "${CODEC_BATCH:-32}" --workers 6 --wandb "${WANDB:-0}" --run_name "$CODEC_RUN" \
        >> "$DRIVE/logs/codec.log" 2>&1 &
    echo "codec training in the background (pid $!), log $DRIVE/logs/codec.log"
    ;;
ar)
    C=$(ls ckpt/$CODEC_RUN/*val_note_f1=*.ckpt | sed 's/.*val_note_f1=\([0-9.]*\)\.ckpt$/\1 &/' | sort -g | tail -1 | cut -d' ' -f2-)
    echo "codec $C"
    nohup python midi_ar.py train --codec "$C" --arch cp --size 1 --lr 1e-4 --data data/aria_colab \
        --mix_data data/pop909_midi --mix_frac "${MIX_FRAC:-0.2}" --frames "${AR_FRAMES:-3000}" \
        --batch_size "${AR_BATCH:-8}" --workers 6 --wandb "${WANDB:-0}" \
        >> "$DRIVE/logs/ar.log" 2>&1 &
    echo "AR training in the background (pid $!), log $DRIVE/logs/ar.log"
    ;;
status)
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
    for l in codec ar; do [[ -f "$DRIVE/logs/$l.log" ]] && { echo "== $l"; tail -c 600 "$DRIVE/logs/$l.log" | tr '\r' '\n' | tail -4; }; done
    ls -la ckpt/*/ 2>/dev/null | tail -12
    ;;
*) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
