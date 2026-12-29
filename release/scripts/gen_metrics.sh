#!/usr/bin/env bash
# Stage wrapper for gen_metrics.py: objective metrics of TuttiLM sample folders
# (codec_v2.sh ar_sample output) against the real continuations. CPU only:
#   sbatch -J sym2aud_gmet -p cscc-cpu-p -q cscc-cpu-qos --mem=16G --time=01:00:00 \
#     --export=ALL,RUNS=runA+runB slurm/run.sbatch gen_metrics.sh
# RUNS: folder names under temp/ar_samples, '+'-separated. AR_PROMPT (10) and
# AR_SECONDS (30) must match the ones the samples were made with.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${RUNS:?set RUNS=<sample folder>+<sample folder>...}"
python "$ROOT/scripts/gen_metrics.py" --root temp/ar_samples --runs ${RUNS//+/ } \
    --prompt_seconds "${AR_PROMPT:-10}" --seconds "${AR_SECONDS:-30}" --out temp/gen_metrics
