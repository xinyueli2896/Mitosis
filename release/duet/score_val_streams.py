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

from cp_transformer_m2c_duet_block_diffusion_inference import load_model
from cp_transformer_m2c_moe import FramedDataset, TRAIN_LENGTH
from ckpt_utils import resolve_best_ckpt
from tasks import get_task

p = argparse.ArgumentParser()
p.add_argument('--ckpt', action='append', required=True)
p.add_argument('--task', default='melchord')
p.add_argument('--n_batches', type=int, default=25)
p.add_argument('--batch_size', type=int, default=8)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

task = get_task(args.task)
mod_a, mod_b = task.mod_a_path, task.mod_b_path
db_map = os.path.splitext(mod_b)[0] + '.downbeats.pt'
dev = 'cuda'


def stats_init():
    return {k: [0.0, 0.0] for k in (
        'ar_ce_m', 'ar_ce_c', 'q_ce_m', 'q_ce_c',
        'empty_m', 'empty_c', 'ar_pempty_m', 'ar_pempty_c',
        'q_empty_m', 'q_empty_c', 'q_pempty_m', 'q_pempty_c')}


def add(s, k, total, n):
    s[k][0] += float(total); s[k][1] += float(n)


for ck in args.ckpt:
    path = resolve_best_ckpt(ck)
    print(f'\n=== {path}')
    net = load_model(path, model_size='large', moe_num_experts=4, moe_topk=2)
    net = net.to(dev).eval()
    tok = net.tokenizer
    pad, eos = tok.pad_token, tok.eos_token
    cap = {}
    orig_forward = net.forward

    def fwd(x, *a, **kw):
        out = orig_forward(x, *a, **kw)
        cap['x'], cap['tq'], cap['out'] = x, kw.get('T_query'), out
        return out
    net.forward = fwd

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    val = FramedDataset(mod_b, TRAIN_LENGTH, args.batch_size, split='val',
                        mel_path=mod_a, downbeat_path=db_map)
    s = stats_init(); losses = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for bi, batch in enumerate(val):
            if bi >= args.n_batches:
                break
            batch = [b.to(dev) if torch.is_tensor(b) else b for b in batch]
            loss, _ = net.loss(*batch)
            losses.append(float(loss))
            x = cap['x']; ar_logits, q_logits = cap['out'][0], cap['out'][1]
            B, L, S = x.shape
            # AR head: per stream (even frames melody, odd chord)
            ce = F.cross_entropy(ar_logits.float().reshape(-1, ar_logits.shape[-1]),
                                 x.reshape(-1), ignore_index=pad,
                                 reduction='none').view(B, L, S)
            content = ((x != pad) & (x != eos)).float()
            p0 = torch.softmax(ar_logits[:, :, 0].float(), -1)[..., eos]   # [B, L]
            real = (x[:, :, 0] != pad).float()
            empty = (x[:, :, 0] == eos).float() * real
            for par, sx in ((0, 'm'), (1, 'c')):
                sl = slice(par, None, 2)
                add(s, 'ar_ce_' + sx, (ce[:, sl] * content[:, sl]).sum(), content[:, sl].sum())
                add(s, 'empty_' + sx, empty[:, sl].sum(), real[:, sl].sum())
                add(s, 'ar_pempty_' + sx, (p0[:, sl] * real[:, sl]).sum(), real[:, sl].sum())
            # query slots: [mel t, chord t] for t in tq
            tq = cap['tq']
            if q_logits is not None and tq is not None:
                tq = [int(t) for t in (tq if isinstance(tq, (list, tuple)) else [tq])]
                tgt = torch.cat([x[:, 2 * t:2 * t + 2] for t in tq], dim=1)   # [B, 2Q, S]
                if q_logits.shape[1] == tgt.shape[1]:
                    qce = F.cross_entropy(q_logits.float().reshape(-1, q_logits.shape[-1]),
                                          tgt.reshape(-1), ignore_index=pad,
                                          reduction='none').view(tgt.shape)
                    qcont = ((tgt != pad) & (tgt != eos)).float()
                    qp0 = torch.softmax(q_logits[:, :, 0].float(), -1)[..., eos]
                    qreal = (tgt[:, :, 0] != pad).float()
                    qempty = (tgt[:, :, 0] == eos).float() * qreal
                    for par, sx in ((0, 'm'), (1, 'c')):
                        sl = slice(par, None, 2)
                        add(s, 'q_ce_' + sx, (qce[:, sl] * qcont[:, sl]).sum(), qcont[:, sl].sum())
                        add(s, 'q_empty_' + sx, qempty[:, sl].sum(), qreal[:, sl].sum())
                        add(s, 'q_pempty_' + sx, (qp0[:, sl] * qreal[:, sl]).sum(), qreal[:, sl].sum())
                elif bi == 0:
                    print(f'[warn] query logits {tuple(q_logits.shape)} vs targets {tuple(tgt.shape)}: skipped')
    r = {k: (v[0] / v[1] if v[1] else float('nan')) for k, v in s.items()}
    print(f'[score] {os.path.basename(path)}  val_loss {np.mean(losses):.5f} over {len(losses)} batches')
    for sx, name in (('m', 'melody'), ('c', 'chord')):
        print(f'[score]   {name:6s}  AR content CE {r["ar_ce_"+sx]:.4f}  query content CE {r["q_ce_"+sx]:.4f}  '
              f'| empty frames: data {r["empty_"+sx]:.3f}  AR P(empty) {r["ar_pempty_"+sx]:.3f}  '
              f'query: data {r["q_empty_"+sx]:.3f}  P(empty) {r["q_pempty_"+sx]:.3f}')
    del net; torch.cuda.empty_cache()
