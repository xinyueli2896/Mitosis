#!/usr/bin/env bash
# Frechet Music Distance (Retkowski et al. 2025; CLaMP 2 embeddings) of TuttiLM sample
# folders (codec_v2.sh ar_sample output) against real pieces from the same corpora.
# Lower is better. Continuations are cropped to AR_PROMPT..AR_SECONDS (10-30 s) on both
# sides. The reference is REAL_N (100) real windows per set (scripts/real_crops.py), and a
# second disjoint real set of the same size gives the noise floor (row 'real_b').
# Unconditional samples are scored against the Aria val reference (Aria is every run's main
# training source; the runs' mixes differ), so their floor is the aria_colab_r row.
#
#   sbatch -J sym2aud_fmd -p cscc-gpu-p -q cscc-gpu-qos --nodes=1 --gres=gpu:1 --mem=32G --time=02:00:00 \
#     --export=ALL,RUNS=runA+runB slurm/run.sbatch fmd.sh
#
# The fmd package runs from its own env, FMD_ENV (/nfs-stor/xinyue.li/envs/fmd), so it
# cannot change the mitosis env's transformers/torch. Create it once on the login node:
#   conda create -y -p /nfs-stor/xinyue.li/envs/fmd python=3.10 && \
#   /nfs-stor/xinyue.li/envs/fmd/bin/pip install frechet-music-distance pretty_midi
# The package caches CLaMP 2 weights and features under $HOME/.cache, so HOME is pointed
# at duet/temp/fmd_home for its commands (nothing is written to the real home).
# FMD needs a few hundred files per side to be stable; with ~20 it only ranks large gaps.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${RUNS:?set RUNS=<sample folder>+<sample folder>...}"
FMD_ENV="${FMD_ENV:-/nfs-stor/xinyue.li/envs/fmd}"
need "$FMD_ENV/bin/fmd" "create the env first (see the header of scripts/fmd.sh)"
OUT=temp/fmd
FH="$PWD/temp/fmd_home"; mkdir -p "$FH"
run_fmd() { env -u PYTHONPATH HOME="$FH" HF_HOME="$FH/hf" "$FMD_ENV/bin/$1" "${@:2}"; }

run_fmd python "$ROOT/scripts/fmd_prep.py" --root temp/ar_samples --runs ${RUNS//+/ } --out "$OUT" \
    --prompt_seconds "${AR_PROMPT:-10}" --seconds "${AR_SECONDS:-30}"
# reference = real windows (half a); noise floor = FMD between the two real halves at the same size
rm -rf "$OUT/real"
python "$ROOT/scripts/real_crops.py" --n "${REAL_N:-100}" --out "$OUT/real" \
    --prompt_seconds "${AR_PROMPT:-10}" --seconds "${AR_SECONDS:-30}"
res="$OUT/fmd_$(date +%m%d_%H%M).tsv"
printf 'run\tset\tn_gen\tn_ref\tFMD\n' > "$res"
fmd1() {  # <run label> <set> <ref dir> <test dir>
    # --clear-cache: the package caches features by path, and these folders are rewritten on every run
    local score
    score=$(run_fmd fmd score --clear-cache --model clamp2 "$3" "$4" 2>&1 | tee -a "$OUT/fmd_raw.log" \
            | grep 'Frechet Music Distance' | grep -oE '[0-9]+(\.[0-9]+)?(e-?[0-9]+)?' | tail -1 || true)
    printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$(ls "$4" | wc -l)" "$(ls "$3" | wc -l)" "${score:-ERR}" >> "$res"
}
for d in "$OUT/real"/*/; do
    s=$(basename "$d"); [[ $s == all ]] && continue
    fmd1 "real_b (noise floor)" "$s" "$d/a" "$d/b"
done
for run in ${RUNS//+/ }; do
    for d in "$OUT/$run"/*/; do
        # unconditional vs Aria val: Aria is the main training source of every run, and the runs'
        # mixes differ, so a pooled reference would favour whichever mix it happens to match
        s=$(basename "$d"); ref="$OUT/real/$s/a"; [[ $s == unconditional ]] && ref="$OUT/real/aria_colab_r/a"
        [[ -d $ref ]] || { echo "no real reference for $s, skipped"; continue; }
        fmd1 "$run" "$s" "$ref" "$d"
    done
done
echo "FMD (CLaMP 2) ↓, raw output in $OUT/fmd_raw.log:"; column -t -s $'\t' "$res"
