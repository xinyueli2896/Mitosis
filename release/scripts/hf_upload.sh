#!/usr/bin/env bash
# Upload files or folders (paths relative to duet/) to a Hugging Face
# model repo (private; PRIVATE=0 makes a new repo public), keeping their paths, so scripts/download.sh restores them in
# place on another machine (Colab). Run on the CPU partition:
#
#   sbatch -p cscc-cpu-p -q cscc-cpu-qos --mem=32G --time=01:00:00 \
#     --export=ALL,HF_TOKEN=hf_xxx,HF_REPO=<owner>/<repo>,SLIM=1 \
#     slurm/run.sbatch hf_upload.sh <path> [<path> ...]
#
# A directory argument that is a training run (several .ckpt) uploads only
# its best checkpoint by validation loss. SLIM=1 drops the optimizer and
# scheduler state from every .ckpt (weights + hyper-parameters only, about a
# third of the size); inference needs nothing else.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${HF_TOKEN:?pass HF_TOKEN via --export (a write token)}"; : "${HF_REPO:?set HF_REPO=<owner>/<repo>}"
(( $# )) || { echo "usage: hf_upload.sh <path under duet/> ..."; exit 2; }
python - "$HF_REPO" "${SLIM:-0}" "${PRIVATE:-1}" "$@" <<'PY'
import os, sys, tempfile, torch
from huggingface_hub import HfApi
from ckpt_utils import resolve_best_ckpt
repo, slim, private, *paths = sys.argv[1:]
api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo(repo, private=(private == '1'), exist_ok=True)
print(f'[repo] {repo} private={api.repo_info(repo).private}')
tmp = tempfile.mkdtemp()
def upload_file(local, remote):
    if slim == '1' and local.endswith('.ckpt'):
        ck = torch.load(local, map_location='cpu', weights_only=False)
        keep = {k: ck[k] for k in ('state_dict', 'hyper_parameters', 'epoch', 'global_step', 'pytorch-lightning_version') if k in ck}  # load_from_checkpoint needs the version
        local2 = os.path.join(tmp, os.path.basename(local)); torch.save(keep, local2)
        print(f'[slim] {remote}: {os.path.getsize(local)/1e9:.2f} GB -> {os.path.getsize(local2)/1e9:.2f} GB')
        local = local2
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo)
    print(f'[up] {remote}')
for p in paths:
    p = p.rstrip('/')
    if os.path.isdir(p) and any(f.endswith('.ckpt') for f in os.listdir(p)):
        best = resolve_best_ckpt(p + '/')
        upload_file(best, os.path.join(p, os.path.basename(best)))
    elif os.path.isdir(p):
        api.upload_folder(folder_path=p, path_in_repo=p, repo_id=repo); print(f'[up] {p}/')
    else:
        upload_file(p, p)
PY
