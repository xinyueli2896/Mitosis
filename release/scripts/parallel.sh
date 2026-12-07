#!/usr/bin/env bash
# Run several stage commands side by side inside ONE allocation, one GPU
# each (round-robin when there are more commands than GPUs):
#
#   sbatch --gres=gpu:2 --export=ALL,SONG_LIMIT=10 slurm/run.sbatch parallel.sh \
#       "generate.sh expert_mel" "generate.sh expert_chord"
#   sbatch --gres=gpu:2 slurm/run.sbatch parallel.sh \
#       "SHARD=1/2 generate.sh duet_experts" "SHARD=2/2 generate.sh duet_experts"
#
# Leading KEY=val words set env for that command only. Output lines are
# prefixed [g<i>]. Exits non-zero if any command fails, so afterok holds.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
(( $# )) || { echo "usage: parallel.sh \"<script> [args]\" ..."; exit 2; }
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
# stage prompts once up front; parallel generate.sh calls would race to stage
if grep -q "generate.sh" <<< "$*"; then bash "$ROOT/scripts/stage_prompts.sh" || exit 1; fi
PIDS=(); i=0
for spec in "$@"; do
    read -ra W <<< "$spec"; ENV=()
    while [[ ${#W[@]} -gt 0 && "${W[0]}" == *=* ]]; do ENV+=("${W[0]}"); W=("${W[@]:1}"); done
    g="${GPUS[$(( i % ${#GPUS[@]} ))]}"
    echo "[parallel] g$i (GPU $g): $spec"
    ( env CUDA_VISIBLE_DEVICES="$g" ${ENV[@]+"${ENV[@]}"} bash "$ROOT/scripts/${W[0]}" "${W[@]:1}" 2>&1 \
        | sed -u "s/^/[g$i] /" ) &
    PIDS+=($!); i=$((i+1))
done
RC=0; i=0
for p in "${PIDS[@]}"; do
    wait "$p" || { echo "[parallel] g$i failed"; RC=1; }; i=$((i+1))
done
exit $RC
