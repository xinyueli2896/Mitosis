#!/bin/bash
# Run any stage script under SLURM. Resources are set on the command line,
# so one template serves every stage:
#
#   sbatch --gres=gpu:2 --time=48:00:00 slurm/run.sbatch train.sh duet
#   sbatch --gres=gpu:1 --time=12:00:00 slurm/run.sbatch generate.sh duet
#   sbatch --cpus-per-task=4 --time=02:00:00 slurm/run.sbatch evaluate.sh
#
# Chain stages with sbatch's own dependencies, so each stays a plain job:
#   J1=$(sbatch --parsable --gres=gpu:1 slurm/run.sbatch generate.sh duet)
#   sbatch --dependency=afterok:$J1 slurm/run.sbatch evaluate.sh
#
# Long training in short slices: submit with
#   --requeue --signal=B:USR1@600 --export=ALL,REQUEUE=1
# Ten minutes before the time limit the job requeues ITSELF (same job id)
# and the next slice resumes from the run's last.ckpt (train.sh does that
# on its own). A job waiting with --dependency=afterok on it only starts
# once the final slice exits 0, so generate/evaluate can be chained to it
# up front. MAX_REQUEUES (default 20) caps the slices.
#
# The job activates conda env CONDA_ENV (default mitosis) itself.
#SBATCH --job-name=duet
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -eo pipefail
# activate the env here too, so a submit from a plain login shell works
source ~/.bashrc || true
command -v conda >/dev/null && eval "$(conda shell.bash hook)" && conda activate "${CONDA_ENV:-mitosis}"
set -u
mkdir -p logs
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
STAGE="${1:?usage: sbatch [resources] slurm/run.sbatch <script> [args]}"; shift
echo "[run] $(date) job ${SLURM_JOB_ID:-local} slice $(( ${SLURM_RESTART_COUNT:-0} + 1 )): $STAGE $*"
if [[ "${REQUEUE:-0}" != "1" ]]; then
    bash "$ROOT/scripts/$STAGE" "$@"
    exit $?
fi
# requeue mode: run the stage in the background so the trap can fire
requeue() {
    if (( ${SLURM_RESTART_COUNT:-0} >= ${MAX_REQUEUES:-20} )); then
        echo "[run] $(date) time limit near, MAX_REQUEUES reached: not requeuing"
        return
    fi
    echo "[run] $(date) time limit near: requeuing job $SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"
}
trap requeue USR1
bash "$ROOT/scripts/$STAGE" "$@" &
PID=$!
# wait returns early when the signal arrives; keep waiting for the stage
while true; do
    set +e; wait "$PID"; RC=$?; set -e
    kill -0 "$PID" 2>/dev/null || break
done
exit $RC
