"""How predictable are a codec's codes, without training an AR? For each codec, encode the same held-out pieces and,
per codebook level, report (nats): the unigram entropy H(q_t), the held-out cross-entropy of a smoothed bigram model
p(q_t | q_{t-1}) fit on half the pieces and scored on the other half, and the share of frames that repeat the last
code. The bigram CE is a cheap stand-in for what an AR has to learn: lower = the next code follows more from the last.

  python code_stats.py --ckpts A.ckpt B.ckpt --data data/aria_colab_r --split val --pieces 200 --levels 8
"""
import argparse
import numpy as np, torch
from midi_rvq import encode_piece, load, piece_roller
from preprocess_time_grid import CODEC_MS, Corpus


def bigram_ce(fit, test, V, beta=10.0):
    uni = np.bincount(np.concatenate([s for s in fit]), minlength=V) + 0.5
    uni = uni / uni.sum()
    pair = np.zeros((V, V), np.float64)
    for s in fit:
        np.add.at(pair, (s[:-1], s[1:]), 1)
    row = pair.sum(1)
    ce, n = 0.0, 0
    for s in test:
        a, b = s[:-1], s[1:]
        p = (pair[a, b] + beta * uni[b]) / (row[a] + beta)
        ce -= np.log(p).sum(); n += len(b)
    h_uni = -np.sum(uni * np.log(uni))
    return ce / max(n, 1), h_uni


ap = argparse.ArgumentParser()
ap.add_argument('--ckpts', nargs='+', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--split', default='val', choices=['all', 'train', 'val', 'test'])
ap.add_argument('--pieces', type=int, default=200)
ap.add_argument('--levels', type=int, default=8)
a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
c = Corpus(a.data)
ids = np.arange(len(c))
if a.split != 'all':
    ids = ids[np.isin(ids % 10, {'test': (0,), 'val': (1,), 'train': tuple(range(2, 10))}[a.split])]
ids = np.random.default_rng(0).permutation(ids)[:a.pieces]
print(f'{a.data} [{a.split}]: {len(ids)} pieces; per level: unigram H / bigram CE (held-out) / repeat rate, nats')
for ck in a.ckpts:
    m = load(ck, dev)
    seqs = []
    for i in ids:
        n_frames = int(c.length_ms[i] // CODEC_MS) + 1
        seqs.append(np.asarray(encode_piece(m, piece_roller(m, c, i), n_frames, dev)).astype(np.int64)[:, :a.levels])
    V = m.hparams.n_codes
    half = len(seqs) // 2
    rows = []
    for k in range(min(a.levels, seqs[0].shape[1])):
        ce, h = bigram_ce([s[:, k] for s in seqs[:half]], [s[:, k] for s in seqs[half:]], V)
        rep = np.mean(np.concatenate([s[1:, k] == s[:-1, k] for s in seqs]))
        rows.append((h, ce, rep))
    print(ck)
    print('  ' + '  '.join(f'q{k} {h:.2f}/{ce:.2f}/{r:.2f}' for k, (h, ce, r) in enumerate(rows)))
    print(f'  mean bigram CE {np.mean([r[1] for r in rows]):.3f}, frames {sum(len(s) for s in seqs)}')
