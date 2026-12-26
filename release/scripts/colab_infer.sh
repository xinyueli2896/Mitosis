#!/usr/bin/env bash
# Generate Duet samples on one Colab GPU (no SLURM there). Default system:
# duet_experts_a3 (id A3exp24). Run from the repo's release/ folder; mount
# Google Drive at /content/drive first, or the samples are lost with the runtime.
#
#   export HF_TOKEN=hf_xxx HF_REPO=<owner>/<repo>   # where hf_upload.sh put the ckpt + prompts
#   bash scripts/colab_infer.sh setup    # pip deps + the bundled transformers fork
#   bash scripts/colab_infer.sh fetch    # checkpoint + input/heldout_v5 from HF_REPO
#   SONG_LIMIT=10 bash scripts/colab_infer.sh gen   # restore finished samples from Drive, generate in the background
#   bash scripts/colab_infer.sh watch    # block while generating; copy samples to Drive every MIRROR_MIN (10) min
#   bash scripts/colab_infer.sh status   # GPU, songs done, last log lines
#   SONG_LIMIT=10 bash scripts/colab_infer.sh resume  # all of the above, for a fresh runtime
#
# Finished samples are skipped, so a later run (or a bigger SONG_LIMIT)
# continues where the last one stopped. Samples land in
# $DRIVE/E1/<id>/<song>/co/sample_<i>.mid, the same layout as the cluster.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
REL="$PWD"; D="$REL/duet"
SYSTEM="${SYSTEM:-duet_experts_a3}"
if [[ -z "${DRIVE:-}" ]]; then
    if mountpoint -q /content/drive 2>/dev/null; then DRIVE=/content/drive/MyDrive/mitosis_infer
    else echo "ERROR: mount Google Drive first (drive.mount('/content/drive')), or set DRIVE=<dir> to keep samples elsewhere" >&2; exit 1; fi
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
ID="$(grep -oP "^\s*$SYSTEM\)\s*echo \K[^ ;]+" scripts/common.sh | head -n 1)"
[[ -n "$ID" ]] || { echo "ERROR: no output id for $SYSTEM in scripts/common.sh" >&2; exit 1; }
OUT="$D/temp/E1/$ID"; LOG="$REL/logs/colab_infer_$ID.log"
mkdir -p "$REL/logs" "$DRIVE/E1/$ID" "$DRIVE/logs"

setup() {
    pip -q install lightning pytorch_lightning pretty_midi mido joblib huggingface_hub tensorboard "setuptools<81" 2>&1 | grep -v -i warning || true
    bash scripts/setup_transformers.sh
}
fetch() {
    : "${HF_REPO:?export HF_REPO=<owner>/<repo>}"
    bash scripts/download.sh 'ckpt/*' 'input/heldout_v5/*'
    ls "$D"/ckpt/*/ "$D/input/heldout_v5" | head -20
}
mirror() {
    [[ -d "$OUT" ]] && cp -ru "$OUT/." "$DRIVE/E1/$ID/"
    cp "$LOG" "$DRIVE/logs/" 2>/dev/null || true
    echo "[mirror] $(date -u +%H:%M) Drive: $(find "$DRIVE/E1/$ID" -name '*.mid' | wc -l) sample files"
}
gen() {
    if pgrep -f "scripts/generate.sh $SYSTEM" >/dev/null; then echo "[gen] already running"; return; fi
    mkdir -p "$OUT"; cp -ru "$DRIVE/E1/$ID/." "$OUT/" 2>/dev/null || true   # finished samples are skipped
    setsid nohup env SONG_LIMIT="${SONG_LIMIT:-}" bash scripts/generate.sh "$SYSTEM" >> "$LOG" 2>&1 < /dev/null &
    echo "[gen] started (pid $!), ${SONG_LIMIT:+first $SONG_LIMIT songs, }log $LOG"
}
status() {
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader || true
    pgrep -f "scripts/generate.sh $SYSTEM" >/dev/null && echo "[status] generating" || echo "[status] NOT generating"
    echo "[status] $(find "$OUT" -name '*.mid' 2>/dev/null | wc -l) sample files in $OUT"
    tail -c 3000 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -n 5 || true
}
watch() {
    sleep 30
    while pgrep -f "scripts/generate.sh $SYSTEM" >/dev/null; do
        sleep "$(( ${MIRROR_MIN:-10} * 60 ))"; status | tail -n 3; mirror || true
    done
    mirror || true; echo "[watch] generation stopped"; status
}
case "${1:?usage: colab_infer.sh setup|fetch|gen|watch|status|mirror|resume}" in
    setup) setup ;; fetch) fetch ;; gen) gen ;; watch) watch ;; status) status ;; mirror) mirror ;;
    resume) setup; fetch; gen; watch ;;
    *) echo "unknown stage $1" >&2; exit 1 ;;
esac
