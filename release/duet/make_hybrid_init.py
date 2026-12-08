"""Hybrid expert-Duet inits: which part of the expert init breaks the
melody under ctc_alt decoding?

BASE  = init_pretrained_into_duet_experts.py with the pretrained backbone as
        BOTH experts (the Sep 24 Duet start, in the a3p architecture:
        dual local modules, per-stream LNs, router prior).
DONOR = the real expert init (melody / chord experts), same architecture.

The output is BASE with the chosen parts copied from DONOR:
  attn   per-stream q/k/v/o, ln_attn, ln_ffn, global_sos / sos_offset_c
  ffn    the MoE expert FFNs (fc1/fc2; routers and router prior untouched)
  local  local_embedding/encoder/decoder, final_decoder (both streams)
  none   BASE unchanged (control)

  python make_hybrid_init.py --base ckpt/init/duet_backbone2_init.ckpt \
      --donor ckpt/init/duet_experts_init.ckpt --parts attn --output ckpt/init/hybrid_attn.ckpt
"""
import argparse
import re

import torch

GROUPS = {
    'attn': re.compile(r'^(global_layers\.\d+\.([qkvo]_[mc]\.|ln_attn\.|ln_ffn\.)|global_sos$|sos_offset_c$)'),
    'ffn': re.compile(r'^global_layers\.\d+\.ffn\.fc[12]\.'),
    'local': re.compile(r'^(local_embedding|local_encoder|local_decoder|final_decoder)(_c)?\.'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--donor', required=True)
    ap.add_argument('--parts', required=True, help='comma list of attn,ffn,local or none')
    ap.add_argument('--output', required=True)
    ap.add_argument('--alpha', type=float, default=1.0,
                    help='take base + alpha * (donor - base) for the chosen parts '
                         '(1 = donor, 0.5 = per-stream weight soup)')
    a = ap.parse_args()
    base = torch.load(a.base, map_location='cpu', weights_only=False)
    donor = torch.load(a.donor, map_location='cpu', weights_only=False)
    sb, sd = base['state_dict'], donor['state_dict']
    assert sb.keys() == sd.keys(), 'base and donor architectures differ'
    parts = [] if a.parts == 'none' else a.parts.split(',')
    differ = [k for k in sb if not torch.equal(sb[k], sd[k])]
    covered = {g: [k for k in differ if GROUPS[g].search(k)] for g in GROUPS}
    other = [k for k in differ if not any(k in v for v in covered.values())]
    for g, ks in covered.items():
        print(f'[hybrid] {g:5s}: {len(ks)} tensors differ base vs donor'
              + ('  <- from donor' if g in parts else ''))
    if other:
        print(f'[hybrid] WARNING {len(other)} differing tensors outside the groups '
              f'(kept from base): {other[:6]}')
    out = dict(sb)
    for g in parts:
        for k in covered[g]:
            out[k] = (sb[k] + a.alpha * (sd[k] - sb[k])).to(sb[k].dtype) \
                if sb[k].is_floating_point() else sd[k].clone()
    torch.save({'state_dict': out, 'hybrid': {'base': a.base, 'donor': a.donor, 'parts': parts, 'alpha': a.alpha}},
               a.output)
    print(f'[save] {a.output}')


if __name__ == '__main__':
    main()
