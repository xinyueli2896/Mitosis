"""Expert-Duet init with ONE shared local model (dual_local off).

The backbone-copy ablation (Dec 9) showed that per-stream local modules
(dual_local) alone make the Duet's melody collapse under ctc_alt within
500 alignment steps, even when both copies start as the same backbone.
This keeps every global-stack tensor of an expert init (per-stream
attention / LNs / MoE halves / router prior from the two experts) and
replaces the two local models with one shared local model:

  --local backbone  the pretrained backbone's local modules (--backbone)
  --local melody    the melody expert's (the src's un-suffixed copy)
  --local chord     the chord expert's (*_c copy)
  --local mean      the average of the two experts'

  python make_shared_local_init.py --src ckpt/init/duet_experts_init.ckpt \
      --backbone ckpt/<backbone>.ckpt --local backbone --output ckpt/init/sl_backbone.ckpt
"""
import argparse

import torch

NAMES = ('local_embedding', 'local_encoder', 'local_decoder', 'final_decoder')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--backbone')
    ap.add_argument('--local', choices=['backbone', 'melody', 'chord', 'mean'], required=True)
    ap.add_argument('--no_prior', action='store_true',
                    help='drop the learnable router prior (ffn.modality_bias); '
                         'train with ROUTER_PRIOR=0 (MB=0)')
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    src = torch.load(a.src, map_location='cpu', weights_only=False)
    sd = src['state_dict']
    if 'dual_local_flag' not in sd or int(sd['dual_local_flag']) != 1:
        raise SystemExit('--src must be a dual_local init')
    bb = None
    if a.local == 'backbone':
        if not a.backbone:
            raise SystemExit('--local backbone needs --backbone')
        bb = torch.load(a.backbone, map_location='cpu', weights_only=False)
        bb = bb.get('state_dict', bb)
    out = {}
    n = 0
    for k, v in sd.items():
        head = k.split('.', 1)[0]
        if head in tuple(x + '_c' for x in NAMES):
            continue                       # the chord copy goes
        if head in NAMES:
            kc = k.replace('.', '_c.', 1)
            if a.local == 'melody':
                nv = v
            elif a.local == 'chord':
                nv = sd[kc]
            elif a.local == 'mean':
                nv = (v + sd[kc]) / 2 if v.is_floating_point() else v
            else:
                if k not in bb:
                    raise SystemExit(f'backbone has no {k}')
                nv = bb[k]
                if nv.shape != v.shape:
                    raise SystemExit(f'shape mismatch {k}')
            out[k] = nv.clone().to(v.dtype)
            n += 1
            continue
        out[k] = v
    out['dual_local_flag'] = torch.tensor(0)
    if a.no_prior:
        drop = [k for k in out if k.endswith('ffn.modality_bias')]
        for k in drop:
            del out[k]
        print(f'[shared_local] dropped {len(drop)} router priors')
    print(f'[shared_local] {n} local tensors from {a.local}; '
          f'{sum(1 for k in sd if k.split(".", 1)[0].endswith("_c") and k.split(".", 1)[0][:-2] in NAMES)} chord copies dropped')
    torch.save({'state_dict': out, 'shared_local': {'src': a.src, 'local': a.local}}, a.output)
    print(f'[save] {a.output}')


if __name__ == '__main__':
    main()
