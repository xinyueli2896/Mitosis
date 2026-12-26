#!/usr/bin/env bash
# GigaMIDI v2.0.0 (Lee et al., TISMIR 2025; Metacreation/GigaMIDI on HF):
# ~1.4M multitrack MIDI files with a per-track expressive-performance label
# (NOMML >= 12). The multitrack TuttiCodec pilot trains on the files whose
# pitched tracks are expressively performed.
#
#   download  the v2.0.0 parquet files into $GIGA_ROOT (resumable). The repo is
#             gated: accept its terms on the dataset page while signed in, then
#             pass a read token, --export=ALL,HF_TOKEN=hf_xxx
#   probe     schema, a few rows, and how NOMML lines up with the parsed tracks
#   filter    expressive multitrack files -> $GIGA_OUT/<split>/<md5>.mid and
#             $GIGA_OUT/summary.json (counts per stage of the filter, hours, tracks
#             per instrument group)
#
# Knobs: GIGA_ROOT (/nfs-stor/xinyue.li/data/gigamidi), GIGA_OUT ($GIGA_ROOT/expressive_mt),
#   GIGA_VERSION (v2.0.0), MIN_PITCHED (2), MIN_EXPRESSIVE (2), MAX_ROWS (0 = all)
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
STAGE="${1:?usage: gigamidi.sh download|probe|mismatch|filter}"

GIGA_ROOT="${GIGA_ROOT:-/nfs-stor/xinyue.li/data/gigamidi}"
GIGA_OUT="${GIGA_OUT:-$GIGA_ROOT/expressive_mt}"
GIGA_VERSION="${GIGA_VERSION:-v2.0.0}"

if [[ "$STAGE" != download ]]; then
    python -c 'import pyarrow' 2>/dev/null || { echo "ERROR: no pyarrow; run 'pip install pyarrow' in the mitosis env" >&2; exit 1; }
fi

case "$STAGE" in
download)
    : "${HF_TOKEN:?accept the terms on huggingface.co/datasets/Metacreation/GigaMIDI, then pass HF_TOKEN via --export}"
    mkdir -p "$GIGA_ROOT"
    GIGA_ROOT="$GIGA_ROOT" GIGA_VERSION="$GIGA_VERSION" python - <<'EOF'
import os
from huggingface_hub import HfApi, snapshot_download
repo, tok = 'Metacreation/GigaMIDI', os.environ['HF_TOKEN']
files = HfApi(token=tok).list_repo_files(repo, repo_type='dataset')
pq = [f for f in files if f.endswith('.parquet')]
ver = [f for f in pq if os.environ['GIGA_VERSION'] in f]
print(f'{len(files)} files in the repo, {len(pq)} parquet, {len(ver)} under {os.environ["GIGA_VERSION"]}')
print('non-parquet files:', *[f for f in files if not f.endswith('.parquet')], sep='\n  ')
pick = ver or pq
if not pick:
    raise SystemExit('no parquet files found; see the list above')
print('downloading', len(pick), 'files, e.g.', *pick[:6], sep='\n  ')
snapshot_download(repo, repo_type='dataset', allow_patterns=pick, local_dir=os.environ['GIGA_ROOT'],
                  token=tok, max_workers=8)
EOF
    du -sh "$GIGA_ROOT"
    ;;
probe)
    python gigamidi_filter.py probe --root "$GIGA_ROOT"
    ;;
mismatch)   # files whose per-track instrument labels disagree with the parsed drum flags
    python gigamidi_filter.py mismatch --root "$GIGA_ROOT"
    ;;
filter)
    python gigamidi_filter.py filter --root "$GIGA_ROOT" --out "$GIGA_OUT" \
        --min_pitched "${MIN_PITCHED:-2}" --min_expressive "${MIN_EXPRESSIVE:-2}" --max_rows "${MAX_ROWS:-0}"
    for s in train validation test; do
        [[ -d "$GIGA_OUT/$s" ]] && echo "$s: $(find "$GIGA_OUT/$s" -name '*.mid' | wc -l) files"
    done
    ;;
*) echo "unknown stage '$STAGE' (download probe mismatch filter)" >&2; exit 1 ;;
esac
