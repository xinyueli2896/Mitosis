"""Add SHARED backbone experts to an expert-Duet init (expert Duet v2).

The duet_experts init holds E experts per MoE layer: [0, E/2) copies of the
melody expert's FFN, [E/2, E) copies of the chord expert's, with a router
prior pulling each stream to its own half. The two experts were finetuned
apart, so the streams share no feed-forward space to meet in. This script
appends S experts that are copies of the PRETRAINED BACKBONE's FFN (the
common ancestor of both experts) to every pool:

    experts [0, E/2)        melody expert      (unchanged)
    experts [E/2, E)        chord expert       (unchanged)
    experts [E, E+S)        backbone, shared   (new)

Router rows for the new experts get a fresh random start (the paper's
router init), mirrored into gate_m and gate_c so both streams score them
alike; the router prior (modality_bias, [2, E+S]) gets --shared_prior on the
shared columns for BOTH streams. With the default 4 on a stream's own half
and a smaller shared prior, step 0 stays close to each stream computing its
own expert. Everything else (attention, local modules, LayerNorms, gates)
is copied unchanged from the source init.

    python make_shared_expert_init.py \\
        --src ckpt/init/duet_experts_a3p_prior4.0_ln1_init.ckpt \\
        --backbone ckpt/cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt \\
        --shared 2 --shared_prior 3.5 --output ckpt/init/duet_experts_v2_s2_p3.5_init.ckpt
"""
import argparse
import os
import re

import torch

from cp_transformer_m2c_duet_block_diffusion import M2CDuetBlockDiffusion

FC = re.compile(r'^global_layers\.(\d+)\.ffn\.fc([12])\.(\d+)\.(weight|bias)$')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='duet_experts init (E experts)')
    ap.add_argument('--backbone', required=True, help='pretrained CP-transformer ckpt')
    ap.add_argument('--shared', type=int, default=2)
    ap.add_argument('--shared_prior', type=float, default=3.5)
    ap.add_argument('--output', required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    src = torch.load(a.src, map_location='cpu', weights_only=False)
    meta = src.get('experts', {}) if isinstance(src, dict) else {}
    sd = src['state_dict'] if 'state_dict' in src else src
    E = 1 + max(int(m.group(3)) for k in sd if (m := FC.match(k)))
    gnl = 1 + max(int(m.group(1)) for k in sd if (m := FC.match(k)))
    E2 = E + a.shared
    dual_local = any(k.startswith('local_encoder_c.') for k in sd)
    stream_ln = any('.ln_attn.ln_c.' in k for k in sd)
    has_prior = any(k.endswith('ffn.modality_bias') for k in sd)
    if not has_prior:
        raise SystemExit('source init has no router prior (modality_bias); use an a3p init')
    print(f'[src] {a.src}: {gnl} layers, E={E}, dual_local={dual_local}, '
          f'stream_ln={stream_ln} -> E={E2} (+{a.shared} shared)')

    bb = torch.load(a.backbone, map_location='cpu', weights_only=False)
    bb = bb['state_dict'] if 'state_dict' in bb else bb

    net = M2CDuetBlockDiffusion(
        large=True, with_velocity=False, moe_num_experts=E2, moe_topk=2,
        global_num_layers=gnl, gate_init_bias=-10.0, query_loss_weight=2.0,
        diffusion_K=4, moe_modality_gates=True, moe_modality_bias=True,
        dual_local=dual_local, stream_ln=stream_ln, shared_experts=a.shared)
    tgt = net.state_dict()
    out, n_copy = {}, 0
    for k, v in sd.items():
        if k not in tgt:
            raise SystemExit(f'no target key {k}')
        if k.endswith('ffn.gate_m.weight') or k.endswith('ffn.gate_c.weight'):
            w = tgt[k].clone()                         # fresh rows for the new experts
            w[:E] = v
            out[k] = w
        elif k.endswith('ffn.modality_bias'):
            b = torch.zeros(2, E2)
            b[:, :E] = v
            b[:, E:] = a.shared_prior
            out[k] = b
        else:
            if tgt[k].shape != v.shape:
                raise SystemExit(f'shape mismatch {k}: {tuple(tgt[k].shape)} vs {tuple(v.shape)}')
            out[k] = v.clone()
        n_copy += 1
    # mirror the new router rows so both streams start scoring them alike
    for i in range(gnl):
        gm, gc = f'global_layers.{i}.ffn.gate_m.weight', f'global_layers.{i}.ffn.gate_c.weight'
        out[gc][E:] = out[gm][E:]
    # shared experts = the backbone FFN
    n_sh = 0
    for i in range(gnl):
        w1 = bb[f'model.layer.{i}.intermediate.dense.weight']
        b1 = bb[f'model.layer.{i}.intermediate.dense.bias']
        w2 = bb[f'model.layer.{i}.output.dense.weight']
        b2 = bb[f'model.layer.{i}.output.dense.bias']
        for j in range(E, E2):
            for key, val in ((f'global_layers.{i}.ffn.fc1.{j}.weight', w1),
                             (f'global_layers.{i}.ffn.fc1.{j}.bias', b1),
                             (f'global_layers.{i}.ffn.fc2.{j}.weight', w2),
                             (f'global_layers.{i}.ffn.fc2.{j}.bias', b2)):
                if tgt[key].shape != val.shape:
                    raise SystemExit(f'shape mismatch {key}: {tuple(tgt[key].shape)} vs {tuple(val.shape)}')
                out[key] = val.clone()
                n_sh += 1
    out['shared_experts_flag'] = torch.tensor(a.shared)
    left = [k for k in tgt if k not in out]
    if left:
        raise SystemExit(f'{len(left)} target tensors not filled: {left[:6]}')
    net.load_state_dict(out, strict=True)
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    meta = dict(meta, shared_experts=a.shared, shared_prior=a.shared_prior,
                src_init=a.src, backbone=a.backbone)
    torch.save({'state_dict': net.state_dict(), 'experts': meta}, a.output)
    print(f'[ok] {n_copy} tensors from the source, {n_sh} shared-expert tensors '
          f'from the backbone -> {a.output}')


if __name__ == '__main__':
    main()
