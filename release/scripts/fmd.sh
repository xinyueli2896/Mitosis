#!/usr/bin/env bash
# Frechet Music Distance (Retkowski et al. 2025; CLaMP 2 embeddings) of TuttiLM sample
# folders (codec_v2.sh ar_sample output) against the real pieces they were prompted with.
# Lower is better. Continuations are cropped to AR_PROMPT..AR_SECONDS (10-30 s) on both
# sides; unconditional samples are scored against all real crops pooled.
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
res="$OUT/fmd_$(date +%m%d_%H%M).tsv"
printf 'run\tset\tn_gen\tn_ref\tFMD\n' > "$res"
for run in ${RUNS//+/ }; do
    for d in "$OUT/$run"/*/; do
        s=$(basename "$d"); ref="$OUT/ref/$s"; [[ $s == unconditional ]] && ref="$OUT/ref/all"
        [[ -d $ref ]] || continue
        # --clear-cache: the package caches features by path, and these folders are rewritten on every run
        score=$(run_fmd fmd score --clear-cache --model clamp2 "$ref" "$d" 2>&1 | tee -a "$OUT/fmd_raw.log" \
                | grep 'Frechet Music Distance' | grep -oE '[0-9]+(\.[0-9]+)?(e-?[0-9]+)?' | tail -1 || true)
        printf '%s\t%s\t%s\t%s\t%s\n' "$run" "$s" "$(ls "$d" | wc -l)" "$(ls "$ref" | wc -l)" "${score:-ERR}" >> "$res"
    done
done
echo "FMD (CLaMP 2) ↓, raw output in $OUT/fmd_raw.log:"; column -t "$res"
