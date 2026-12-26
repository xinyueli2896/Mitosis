#!/usr/bin/env bash
# Aria NLL of TuttiLM samples (see scripts/aria_nll.py). Reads the crops that fmd.sh makes
# in temp/fmd, so run fmd.sh first (or chain with --dependency=afterok). One GPU:
#   sbatch -J sym2aud_aria -p cscc-gpu-p -q cscc-gpu-qos --nodes=1 --gres=gpu:1 --mem=32G --time=02:00:00 \
#     --export=ALL,RUNS=runA+runB slurm/run.sbatch aria_nll.sh
#
# Aria needs Python >= 3.11, so it runs from its own env, ARIA_ENV
# (/nfs-stor/xinyue.li/envs/aria). Create it once on the login node:
#   conda create -y -p /nfs-stor/xinyue.li/envs/aria python=3.11 && \
#   git clone https://github.com/EleutherAI/aria /nfs-stor/xinyue.li/envs/aria-src && \
#   /nfs-stor/xinyue.li/envs/aria/bin/pip install torch==2.5.1 && \
#   /nfs-stor/xinyue.li/envs/aria/bin/pip install -e /nfs-stor/xinyue.li/envs/aria-src
# (torch pinned: aria/model.py uses torch.jit.script, which the newest torch removed)
# The aria-medium-base weights (public) are fetched once into ARIA_CKPT.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${RUNS:?set RUNS=<sample folder>+<sample folder>...}"
ARIA_ENV="${ARIA_ENV:-/nfs-stor/xinyue.li/envs/aria}"
ARIA_CKPT="${ARIA_CKPT:-/nfs-stor/xinyue.li/data/aria-ckpt/aria-medium-base.safetensors}"
need "$ARIA_ENV/bin/python" "create the env first (see the header of scripts/aria_nll.sh)"
need temp/fmd/ref "run scripts/fmd.sh first; it makes the crops"
if [[ ! -s "$ARIA_CKPT" ]]; then
    mkdir -p "$(dirname "$ARIA_CKPT")"
    wget -c --tries=5 -O "$ARIA_CKPT.part" "https://huggingface.co/loubb/aria-medium-base/resolve/main/model.safetensors"
    mv "$ARIA_CKPT.part" "$ARIA_CKPT"
fi
env -u PYTHONPATH "$ARIA_ENV/bin/python" "$ROOT/scripts/aria_nll.py" --crops temp/fmd --runs ${RUNS//+/ } \
    --ckpt "$ARIA_CKPT" --cont_seconds "$(python -c "print(${AR_SECONDS:-30}-${AR_PROMPT:-10})")" \
    --uncond_seconds "${AR_SECONDS:-30}"
