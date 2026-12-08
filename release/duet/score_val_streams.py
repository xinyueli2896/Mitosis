"""Per-stream validation diagnostics for Duet block-diffusion checkpoints.

For each checkpoint, runs the training loss on the same deterministic
validation batches (the val split's fixed crops) and reports, separately
for melody and chord:
  - AR content CE (teacher-forced next-frame prediction, notes only)
  - empty-frame rate of the data vs the model's mean predicted P(empty)
    (EOS as a frame's first sub-token) on the AR head and the query slots
The query slots are what the ctc_alt decode samples the follower from,
so a P(empty) well above the data rate there means the model itself
leans toward rests, not the sampler.

  python score_val_streams.py --ckpt <run dir or .ckpt> [--ckpt ...] [--n_batches 25]
"""
import argparse, os, random
import numpy as np
import torch
import torch.nn.functional as F

KEYS = ('ar_ce_m', 'ar_ce_c', 'q_ce_m', 'q_ce_c',
        'empty_m', 'empty_c', 'ar_pempty_m', 'ar_pempty_c',
        'q_empty_m', 'q_empty_c', 'q_pempty_m', 'q_pempty_c',
        'ar_poprog_m', 'ar_poprog_c', 'q_poprog_m', 'q_poprog_c')


def stats_init():
    return {k: [0.0, 0.0] for k in KEYS}


def add(s, k, total, n):
    s[k][0] += float(total); s[k][1] += float(n)


def accumulate(s, x, ar_logits, q_logits, tq, pad, eos, warn=False):
    """x: [B, L, S] interleaved targets (even frames melody); ar_logits:
    the model's AR logits, [B*L, S, V] (local_decode output) or
    [B, L, S, V]; q_logits: [B*2Q, S, V] or [B, 2Q, S, V]; tq: the query
    frame indices (pairs [mel t, chord t] in order)."""
    B, L, S = x.shape
    V = ar_logits.shape[-1]
    ar = ar_logits.float().reshape(B, L, S, V)
    ce = F.cross_entropy(ar.reshape(-1, V), x.reshape(-1), ignore_index=pad,
                         reduction='none').view(B, L, S)
    content = ((x != pad) & (x != eos)).float()
    pr = torch.softmax(ar[:, :, 0], -1)                             # [B, L, V]
    p0 = pr[..., eos]                                                # [B, L]
    real = (x[:, :, 0] != pad).float()
    empty = (x[:, :, 0] == eos).float() * real
    # notes frames: probability mass on a program token other than the
    # frame's true program (what A3_LOCK_PROGRAM removes at decode time)
    notes = real * (x[:, :, 0] < 128).float()
    tprog = x[:, :, 0].clamp(0, 127)
    poprog = pr[..., :128].sum(-1) - pr[..., :128].gather(-1, tprog.unsqueeze(-1)).squeeze(-1)
    for par, sx in ((0, 'm'), (1, 'c')):
        sl = slice(par, None, 2)
        add(s, 'ar_ce_' + sx, (ce[:, sl] * content[:, sl]).sum(), content[:, sl].sum())
        add(s, 'empty_' + sx, empty[:, sl].sum(), real[:, sl].sum())
        add(s, 'ar_pempty_' + sx, (p0[:, sl] * real[:, sl]).sum(), real[:, sl].sum())
        add(s, 'ar_poprog_' + sx, (poprog[:, sl] * notes[:, sl]).sum(), notes[:, sl].sum())
    if q_logits is None or tq is None:
        return
    tq = [int(t) for t in (tq if isinstance(tq, (list, tuple)) else [tq])]
    tgt = torch.cat([x[:, 2 * t:2 * t + 2] for t in tq], dim=1)          # [B, 2Q, S]
    if q_logits.numel() != tgt.numel() * V:
        if warn:
            print(f'[warn] query logits {tuple(q_logits.shape)} vs targets {tuple(tgt.shape)}: skipped')
        return
    q = q_logits.float().reshape(B, tgt.shape[1], S, V)
    qce = F.cross_entropy(q.reshape(-1, V), tgt.reshape(-1), ignore_index=pad,
                          reduction='none').view(tgt.shape)
    qcont = ((tgt != pad) & (tgt != eos)).float()
    qpr = torch.softmax(q[:, :, 0], -1)
    qp0 = qpr[..., eos]
    qreal = (tgt[:, :, 0] != pad).float()
    qempty = (tgt[:, :, 0] == eos).float() * qreal
    qnotes = qreal * (tgt[:, :, 0] < 128).float()
    qtp = tgt[:, :, 0].clamp(0, 127)
    qpo = qpr[..., :128].sum(-1) - qpr[..., :128].gather(-1, qtp.unsqueeze(-1)).squeeze(-1)
    for par, sx in ((0, 'm'), (1, 'c')):
        sl = slice(par, None, 2)
        add(s, 'q_ce_' + sx, (qce[:, sl] * qcont[:, sl]).sum(), qcont[:, sl].sum())
        add(s, 'q_empty_' + sx, qempty[:, sl].sum(), qreal[:, sl].sum())
        add(s, 'q_pempty_' + sx, (qp0[:, sl] * qreal[:, sl]).sum(), qreal[:, sl].sum())
        add(s, 'q_poprog_' + sx, (qpo[:, sl] * qnotes[:, sl]).sum(), qnotes[:, sl].sum())



def report(name, s, losses):
    r = {k: (v[0] / v[1] if v[1] else float('nan')) for k, v in s.items()}
    print(f'[score] {name}  val_loss {np.mean(losses):.5f} over {len(losses)} batches')
    for sx, lab in (('m', 'melody'), ('c', 'chord')):
        print(f'[score]   {lab:6s}  AR content CE {r["ar_ce_"+sx]:.4f}  query content CE {r["q_ce_"+sx]:.4f}  '
              f'| empty frames: data {r["empty_"+sx]:.3f}  AR P(empty) {r["ar_pempty_"+sx]:.3f}  '
              f'query: data {r["q_empty_"+sx]:.3f}  P(empty) {r["q_pempty_"+sx]:.3f}  '
              f'| P(other program) AR {r["ar_poprog_"+sx]:.3f} query {r["q_poprog_"+sx]:.3f}')


def attach_routing(net):
    """Per layer, the share of each stream's top-k expert slots that land
    in the OTHER stream's half of the pool (experts [0, E/2) come from
    the melody expert, [E/2, E) from the chord expert in duet_experts*;
    for the paper A3 all four are copies of one FFN, so the number only
    describes routing there)."""
    stats = []
    for li, layer in enumerate(getattr(net, 'global_layers', [])):
        ffn = getattr(layer, 'ffn', None)
        if ffn is None or not hasattr(ffn, 'num_experts') or ffn.num_experts < 2:
            continue
        st = {'layer': li, 'm': [0.0, 0.0], 'c': [0.0, 0.0]}
        orig = ffn.forward

        def wrapped(x, *a, _orig=orig, _ffn=ffn, _st=st, **kw):
            out = _orig(x, *a, **kw)
            ids = kw.get('modality_ids', a[0] if a else None)
            probs = getattr(_ffn, '_last_routing_probs', None)
            if ids is not None and probs is not None:
                E, k = _ffn.num_experts, _ffn.topk
                B, L, _ = probs.shape
                ids = ids.to(probs.device).long()
                if ids.dim() == 1:
                    ids = ids.unsqueeze(0).expand(B, L)
                top = probs.topk(k, dim=-1).indices                    # [B, L, k]
                in_c_half = (top >= E // 2).float().mean(-1)           # [B, L]
                for mod, key, other in ((0, 'm', in_c_half), (1, 'c', 1 - in_c_half)):
                    sel = ids == mod
                    _st[key][0] += float(other[sel].sum()); _st[key][1] += float(sel.sum())
            return out
        ffn.forward = wrapped
        stats.append(st)
    return stats


def report_routing(stats):
    if not stats:
        return
    f = lambda v: v[0] / v[1] if v[1] else float('nan')
    m = ' '.join(f'{f(st["m"]):.2f}' for st in stats)
    c = ' '.join(f'{f(st["c"]):.2f}' for st in stats)
    print(f'[score]   routing, share of top-k slots in the OTHER stream\'s expert half, per layer:')
    print(f'[score]     melody tokens -> chord-expert FFNs: {m}')
    print(f'[score]     chord tokens -> melody-expert FFNs: {c}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', action='append', required=True)
    p.add_argument('--task', default='melchord')
    p.add_argument('--n_batches', type=int, default=25)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    from cp_transformer_m2c_duet_block_diffusion_inference import load_model
    from cp_transformer_m2c_moe import FramedDataset, TRAIN_LENGTH
    from ckpt_utils import resolve_best_ckpt
    from tasks import get_task

    task = get_task(args.task)
    mod_a, mod_b = task.mod_a_path, task.mod_b_path
    db_map = os.path.splitext(mod_b)[0] + '.downbeats.pt'
    dev = args.device
    amp_dtype = (torch.bfloat16 if dev.startswith('cuda') and torch.cuda.is_bf16_supported()
                 else torch.float16)   # T4 has no bf16
    for ck in args.ckpt:
        path = resolve_best_ckpt(ck)
        print(f'\n=== {path}', flush=True)
        net = load_model(path, model_size='large', moe_num_experts=4, moe_topk=2)
        net = net.to(dev).eval()
        pad, eos = net.tokenizer.pad_token, net.tokenizer.eos_token
        cap = {}
        orig_forward = net.forward

        def fwd(x, *a, **kw):
            out = orig_forward(x, *a, **kw)
            cap['x'], cap['tq'], cap['out'] = x, kw.get('T_query'), out
            return out
        net.forward = fwd
        route = attach_routing(net)

        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        val = FramedDataset(mod_b, TRAIN_LENGTH, args.batch_size, split='val',
                            mel_path=mod_a, downbeat_path=db_map)
        s = stats_init(); losses = []
        with torch.no_grad(), torch.autocast('cuda', dtype=amp_dtype, enabled=dev.startswith('cuda')):
            for bi, batch in enumerate(val):
                if bi >= args.n_batches:
                    break
                batch = [b.to(dev) if torch.is_tensor(b) else b for b in batch]
                loss, _ = net.loss(*batch)
                losses.append(float(loss))
                if bi == 0:
                    print(f'[shapes] x {tuple(cap["x"].shape)} ar {tuple(cap["out"][0].shape)} '
                          f'query {tuple(cap["out"][1].shape) if cap["out"][1] is not None else None} '
                          f'tq {cap["tq"]}', flush=True)
                accumulate(s, cap['x'], cap['out'][0], cap['out'][1], cap['tq'],
                           pad, eos, warn=(bi == 0))
        report(os.path.basename(path), s, losses)
        report_routing(route)
        del net; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
