"""Warm-start a two-backbone Duet (duet_experts) from TWO single-stream
CP-transformers: a melody expert and a chord expert.

The paper's Duet copies ONE pretrained backbone into both streams
(init_pretrained_into_duet_block_diffusion.py). Reviewers asked whether
the method still works when the two streams really are different models.
This init builds the same A3 model, but each stream starts from its own
expert -- the pretrained backbone finetuned on melody only, and on chords
only (train.sh expert_mel / expert_chord):

  melody stream (mod_a)            <- melody expert
    global_layers.N.{q,k,v,o}_m, ln_attn.ln_m, ln_ffn.ln_m
    MoE experts [0, E/2)
    local_embedding, local_encoder, local_decoder, final_decoder
    global_sos
  chord stream (mod_b)             <- chord expert
    global_layers.N.{q,k,v,o}_c, ln_attn.ln_c, ln_ffn.ln_c
    MoE experts [E/2, E)
    local_embedding_c, local_encoder_c, local_decoder_c, final_decoder_c
    sos_offset_c = chord global_sos - melody global_sos

The model is built with dual_local=True (per-stream local modules) and
stream_ln=True (per-stream LayerNorms); everything else is the paper's
A3 build. The expert pool stays ONE shared pool with per-stream routers
(gate_m / gate_c, random init as in the paper). Each router gets a
learnable per-stream bias (ffn.modality_bias, [2, E]) of +ROUTER_PRIOR on
its own expert's half of the pool, so at step 0 both of a token's top-2
experts are copies of its own stream's FFN and every stream computes
exactly its expert. The prior is a parameter, not a mask: a stream can
learn to route into the other expert's FFNs.

--stream_ln 0 --router_prior 0 (train.sh duet_experts_a3) keeps the Sep 24
A3 architecture exactly, apart from the per-stream local modules: shared
LayerNorms (mean of the two experts') and no router bias, so at step 0 a
token may route to the other stream's experts.

The A.3 extras start as in the paper: cross and frame gates closed
(bias -10), mask and k embeddings zero.

Run:
    python init_pretrained_into_duet_experts.py \\
        --melody_expert ckpt/<melody expert run dir or .ckpt> \\
        --chord_expert  ckpt/<chord expert run dir or .ckpt> \\
        --output ckpt/init/duet_experts_init.ckpt
"""

import argparse
import os

import torch

from ckpt_utils import resolve_best_ckpt
from cp_transformer_m2c_duet_block_diffusion import M2CDuetBlockDiffusion
from init_pretrained_into_jointattn import (
    _count_pretrained_layers, _map_global_key, assert_vocab_matches,
)

LOCAL = ('local_embedding.', 'local_encoder.', 'local_decoder.',
         'final_decoder.')


def load_sd(path):
    path = resolve_best_ckpt(path)
    print(f'[load] {path}')
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    return path, sd


def stream_targets(src_key, src_val, n_experts, stream, stream_ln=True):
    """The paper's per-layer remap, restricted to one stream: its own
    Q/K/V/O, its own LayerNorm of the pair, its own half of the pool."""
    sfx = '_m.' if stream == 0 else '_c.'
    half = n_experts // 2
    lo, hi = (0, half) if stream == 0 else (half, n_experts)
    out = []
    for tgt, v in _map_global_key(src_key, src_val, n_experts):
        if ('.ln_attn.' in tgt or '.ln_ffn.' in tgt) and not stream_ln:
            out.append(('avg:' + tgt, v))   # shared LN: caller averages the two experts
        elif '.ln_attn.' in tgt or '.ln_ffn.' in tgt:
            ln = '.ln_attn.' if '.ln_attn.' in tgt else '.ln_ffn.'
            out.append((tgt.replace(ln, ln + ('ln_m.' if stream == 0
                                              else 'ln_c.')), v))
        elif '.ffn.fc1.' in tgt or '.ffn.fc2.' in tgt:
            j = int(tgt.split('.ffn.fc')[1].split('.')[1])
            if lo <= j < hi:
                out.append((tgt, v))
        elif '.ffn.fc1_base.' in tgt or '.ffn.fc2_base.' in tgt:
            continue        # low-rank expert pools are not supported here
        elif tgt.startswith('global_layers.'):
            if sfx in tgt:
                out.append((tgt, v))
        else:
            out.append((tgt, v))        # global_sos: handled by the caller
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--melody_expert', required=True)
    ap.add_argument('--chord_expert', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model_size', choices=['small', 'large'], default='large')
    ap.add_argument('--global_num_layers', type=int, default=None)
    ap.add_argument('--moe_num_experts', type=int, default=4)
    ap.add_argument('--moe_topk', type=int, default=2)
    ap.add_argument('--gate_init_bias', type=float, default=-10.0)
    ap.add_argument('--query_loss_weight', type=float, default=2.0)
    ap.add_argument('--diffusion_K', type=int, default=4)
    ap.add_argument('--router_prior', type=float, default=4.0,
                    help='initial routing bias towards each stream\'s own '
                         'half of the expert pool (learnable); 0 = no router '
                         'bias at all, as the Sep 24 A3 model')
    ap.add_argument('--stream_ln', type=int, default=1,
                    help='1: per-stream LayerNorms; 0: the Sep 24 shared '
                         'LayerNorms, initialised to the mean of both experts\'')
    ap.add_argument('--dual_local', type=int, default=1,
                    help='1: per-stream local modules (each from its expert); '
                         '0: one shared local model, which needs the two '
                         'experts\' local modules to be identical (e.g. the '
                         'backbone in both streams, for architecture ablations)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    E = args.moe_num_experts
    if E < 2 or E % 2 or args.moe_topk > E // 2:
        raise SystemExit('need an even expert count with topk <= E/2, so '
                         'each stream\'s top-k fits in its own half')

    torch.manual_seed(args.seed)
    gnl = args.global_num_layers or (12 if args.model_size == 'large' else 6)
    mel_path, sd_m = load_sd(args.melody_expert)
    chord_path, sd_c = load_sd(args.chord_expert)
    for name, sd in (('melody', sd_m), ('chord', sd_c)):
        n = _count_pretrained_layers(sd)
        if n != gnl:
            raise SystemExit(f'{name} expert has {n} global layers, want {gnl}')

    def build():
        return M2CDuetBlockDiffusion(
            large=(args.model_size == 'large'), with_velocity=False,
            moe_num_experts=E, moe_topk=args.moe_topk,
            global_num_layers=gnl, gate_init_bias=args.gate_init_bias,
            query_loss_weight=args.query_loss_weight,
            diffusion_K=args.diffusion_K,
            moe_modality_gates=True,
            moe_modality_bias=bool(args.router_prior),
            dual_local=bool(args.dual_local), stream_ln=bool(args.stream_ln),
        )

    net = build()
    tgt = net.state_dict()
    assert_vocab_matches(sd_m, tgt)
    assert_vocab_matches(sd_c, tgt)
    filled = set()
    avg = {}

    def put(key, val, who):
        if key not in tgt:
            raise SystemExit(f'[{who}] no target key {key}')
        if tgt[key].shape != val.shape:
            raise SystemExit(f'[{who}] shape mismatch {key}: '
                             f'{tuple(tgt[key].shape)} vs {tuple(val.shape)}')
        if key in filled:
            raise SystemExit(f'[{who}] {key} written twice')
        tgt[key] = val.clone()
        filled.add(key)

    for stream, sd, who in ((0, sd_m, 'melody'), (1, sd_c, 'chord')):
        n_local = n_glob = 0
        for k, v in sd.items():
            if k.startswith(LOCAL):
                if not args.dual_local:
                    if stream == 1:
                        if not torch.equal(v, sd_m[k]):
                            raise SystemExit(f'--dual_local 0 needs identical '
                                             f'local modules, {k} differs')
                        continue
                    put(k, v, who)
                else:
                    put(k if stream == 0 else k.replace('.', '_c.', 1), v, who)
                n_local += 1
                continue
            for t, tv in stream_targets(k, v, E, stream, bool(args.stream_ln)):
                if t == 'global_sos':
                    continue
                if t.startswith('avg:'):
                    avg.setdefault(t[4:], []).append(v if tv is None else tv)
                    n_glob += 1
                    continue
                put(t, v if tv is None else tv, who)
                n_glob += 1
        print(f'[init] {who}: {n_local} local tensors, {n_glob} global tensors')

    for k, vs in avg.items():
        if len(vs) != 2:
            raise SystemExit(f'[init] shared LN {k}: {len(vs)} sources, want 2')
        put(k, (vs[0] + vs[1]) / 2, 'shared LN')
    put('global_sos', sd_m['global_sos'], 'melody')
    put('sos_offset_c', sd_c['global_sos'] - sd_m['global_sos'], 'chord')

    if args.router_prior:
        prior = torch.zeros(2, E)
        prior[0, :E // 2] = args.router_prior
        prior[1, E // 2:] = args.router_prior
        for i in range(gnl):
            put(f'global_layers.{i}.ffn.modality_bias', prior, 'router')

    # Everything from the backbones must be filled; what is left must be
    # the A.3 extras the paper also starts fresh.
    fresh_ok = ('gate_m.', 'gate_c.', 'gate_fm.', 'gate_fc.', 'k_emb_',
                'mask_m_emb', 'mask_c_emb', 'sos_offset_m',
                'token_type_embeddings', '_flag', 'jm_', 'jf_')
    left = [k for k in tgt if k not in filled
            and not any(s in k for s in fresh_ok)]
    if left:
        raise SystemExit(f'[init] {len(left)} tensors not filled from either '
                         f'expert: {left[:8]}')
    print('[ok] every backbone tensor filled from its stream\'s expert')

    net.load_state_dict(tgt, strict=True)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save({'state_dict': net.state_dict(),
                'experts': {'melody': mel_path, 'chord': chord_path,
                            'router_prior': args.router_prior,
                            'stream_ln': args.stream_ln,
                            'dual_local': args.dual_local}},
               args.output)
    print(f'[save] {args.output}')


if __name__ == '__main__':
    main()
