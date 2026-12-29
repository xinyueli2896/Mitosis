"""Objective metrics for TuttiLM samples (ar_sample output), against the ground truth.

ar_sample writes, per prompt set (maestro_val_midi_r, aria_colab_r, pop909_midi_r):
    NN_pieceI_orig.mid           the real piece, first AR_SECONDS (30 s)
    NN_pieceI_cont10s_vK.mid     prompt (decoded from codes) + generated continuation
and unconditional/NN_uncond*.mid. Everything is scored on the CONTINUATION only
(t >= prompt seconds), against the real continuation of the same piece.

Per set and model it prints (arrows: which direction is better):
  notes/s, dur, IOI, polyphony, pitch mean/range, velocity mean/std
        raw means; the GT row is the target, so read them as |gen - GT| ↓
  OA_*  ↑   overlapping area of the gen vs GT distributions of pitch, velocity,
            duration, IOI and per-second note count (Yang & Lerch 2020 style), pooled
            over the set's samples; 1 = same distribution
  pch_gt ↓  pitch-class histogram distance (L1/2, 0..1) of each continuation to the
            same piece's real continuation
  pch_pr ↓  the same, continuation vs its own prompt; compare with the GT row
            (how much a real piece moves away from its first 10 s)
  key ↑     share of continuations whose Krumhansl key equals the prompt's key; GT row
            for reference
  drift ↓   |log(notes/s in the last third / notes/s in the first third)| of the continuation
  div       pitch-class distance between the samples of one prompt (v0 vs v1); higher
            = more varied, 0 = copies; no single right value
Unconditional samples get the distribution metrics against all GT continuations pooled.

Usage (via scripts/gen_metrics.sh): gen_metrics.py --root temp/ar_samples --runs A B C
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np
import pretty_midi

KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def notes(path, t0=0.0, t1=1e9):
    try:
        pm = pretty_midi.PrettyMIDI(path)
    except Exception:
        return np.zeros((0, 4))
    a = [(n.start, n.end, n.pitch, n.velocity) for i in pm.instruments if not i.is_drum for n in i.notes
         if t0 <= n.start < t1]
    return np.array(sorted(a), float).reshape(-1, 4)


def pch(n):
    h = np.bincount(n[:, 2].astype(int) % 12, weights=np.minimum(n[:, 1] - n[:, 0], 2.0), minlength=12) if len(n) else np.zeros(12)
    return h / h.sum() if h.sum() else h


def l1(a, b):
    return 0.5 * np.abs(a - b).sum() if a.sum() and b.sum() else np.nan


def key(n):
    h = pch(n)
    if not h.sum():
        return None
    best = max(((np.corrcoef(np.roll(prof, k), h)[0, 1], k, m) for m, prof in ((0, KS_MAJ), (1, KS_MIN))
                for k in range(12)), key=lambda x: x[0])
    return best[1], best[2]


def feats(n, t0, t1):
    if not len(n):
        return dict(nps=0.0)
    on = n[:, 0]
    ioi = np.diff(np.unique(np.round(on, 2)))
    grid = np.arange(t0, t1, 0.05)
    poly = ((n[:, 0][None] <= grid[:, None]) & (n[:, 1][None] > grid[:, None])).sum(1)
    third = (t1 - t0) / 3
    a, b = (on < t0 + third).sum(), (on >= t1 - third).sum()
    return dict(nps=len(n) / (t1 - t0), dur=float(np.mean(n[:, 1] - n[:, 0])),
                ioi=float(np.median(ioi)) if len(ioi) else np.nan,
                poly=float(poly[poly > 0].mean()) if (poly > 0).any() else 0.0,
                pitch=float(n[:, 2].mean()), prange=float(np.percentile(n[:, 2], 95) - np.percentile(n[:, 2], 5)),
                vel=float(n[:, 3].mean()), vel_sd=float(n[:, 3].std()),
                drift=float(abs(np.log((b + 1) / (a + 1)))))


def oa(x, y, lo, hi, bins=50):
    # velocity uses 16 bins of 8 (BINS): the codec reads velocity out as 16 bin centres, so finer bins
    # would score the quantisation, not the distribution
    """Overlapping area of two histograms on a shared range (1 = identical)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if not len(x) or not len(y):
        return np.nan
    e = np.linspace(lo, hi, bins + 1)
    hx = np.histogram(np.clip(x, lo, hi), e)[0] / len(x)
    hy = np.histogram(np.clip(y, lo, hi), e)[0] / len(y)
    return float(np.minimum(hx, hy).sum())


RANGES = dict(pitch=(21, 109), vel=(0, 128), dur=(0, 3), ioi=(0, 1), cnt=(0, 40))
BINS = dict(pitch=88, vel=16, dur=50, ioi=50, cnt=40)


def pooled(ns, t0, t1):
    if not ns:
        return {k: np.zeros(0) for k in RANGES}
    out = collections.defaultdict(list)
    for n in ns:
        if not len(n):
            continue
        out['pitch'] += list(n[:, 2]); out['vel'] += list(n[:, 3]); out['dur'] += list(n[:, 1] - n[:, 0])
        out['ioi'] += list(np.diff(np.unique(np.round(n[:, 0], 2))))
        out['cnt'] += list(np.histogram(n[:, 0], np.arange(t0, t1 + 1e-6, 1.0))[0])
    return {k: np.array(out[k]) for k in RANGES}


def score_set(d, prompt_s, total_s):
    pieces = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, '*_cont*s*.mid')):
        if re.search(r'_q\d+\.mid$', f) or f.endswith('.tmp.mid'):
            continue
        m = re.match(r'(\d+_piece\d+)_cont', os.path.basename(f))
        pieces[m.group(1)].append(f)
    gt_rows, gen_rows, gt_cont, gen_cont = [], [], [], []
    for stem, fs in sorted(pieces.items()):
        o = os.path.join(d, stem + '_orig.mid')
        if not os.path.isfile(o):
            continue
        g_pr, g_ct = notes(o, 0, prompt_s), notes(o, prompt_s, total_s)
        gt_cont.append(g_ct)
        kp = key(g_pr)
        r = feats(g_ct, prompt_s, total_s)
        r.update(pch_pr=l1(pch(g_ct), pch(g_pr)), key=float(kp is not None and key(g_ct) == kp), pch_gt=0.0)
        gt_rows.append(r)
        hs = []
        for f in sorted(fs):
            pr, ct = notes(f, 0, prompt_s), notes(f, prompt_s, total_s)
            gen_cont.append(ct)
            kq = key(pr)
            r = feats(ct, prompt_s, total_s)
            r.update(pch_gt=l1(pch(ct), pch(g_ct)), pch_pr=l1(pch(ct), pch(pr)),
                     key=float(kq is not None and key(ct) == kq))
            gen_rows.append(r)
            hs.append(pch(ct))
        if len(hs) > 1:
            gen_rows[-1]['div'] = float(np.nanmean([l1(hs[i], hs[j]) for i in range(len(hs)) for j in range(i + 1, len(hs))]))
    return gt_rows, gen_rows, gt_cont, gen_cont


COLS = [('nps', 'notes/s', '='), ('dur', 'dur s', '='), ('ioi', 'IOI s', '='), ('poly', 'poly', '='),
        ('pitch', 'pitch', '='), ('prange', 'p-range', '='), ('vel', 'vel', '='), ('vel_sd', 'vel sd', '='),
        ('pch_gt', 'pch_gt ↓', ''), ('pch_pr', 'pch_pr', '='), ('key', 'key ↑', ''), ('drift', 'drift ↓', ''),
        ('div', 'div', '')]
OAS = ['pitch', 'vel', 'dur', 'ioi', 'cnt']


def mean(rows, k):
    v = [r[k] for r in rows if k in r and r[k] is not None and np.isfinite(r[k])]
    return float(np.mean(v)) if v else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='temp/ar_samples')
    ap.add_argument('--runs', nargs='+', required=True, help='sample folder names under --root')
    ap.add_argument('--prompt_seconds', type=float, default=10.0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default='temp/gen_metrics')
    args = ap.parse_args()
    P, T = args.prompt_seconds, args.seconds
    sets = sorted({os.path.basename(s) for r in args.runs for s in glob.glob(os.path.join(args.root, r, '*'))
                   if os.path.isdir(s) and os.path.basename(s) != 'unconditional'})
    result = {}
    all_gt = []
    os.makedirs(args.out, exist_ok=True)
    for s in sets:
        print(f'\n=== {s}: continuation {P:g}-{T:g} s vs the real continuation ===')
        hdr = f'{"model":44}' + ''.join(f'{lab:>10}' for _, lab, _ in COLS) + ''.join(f'{"OA_" + k + " ↑":>11}' for k in OAS)
        print(hdr)
        gt_done = False
        for run in args.runs:
            d = os.path.join(args.root, run, s)
            if not os.path.isdir(d):
                continue
            gt_rows, gen_rows, gt_cont, gen_cont = score_set(d, P, T)
            if not gen_rows:
                continue
            pg, pn = pooled(gt_cont, P, T), pooled(gen_cont, P, T)
            if not gt_done:   # every run prompts from the same pieces (same seed), so one GT row per set
                all_gt += gt_cont
                row = {k: mean(gt_rows, k) for k, _, _ in COLS}
                print(f'{"ground truth (" + str(len(gt_rows)) + " pieces)":44}' +
                      ''.join(f'{row[k]:10.3f}' for k, _, _ in COLS) + ''.join(f'{1.0:11.3f}' for _ in OAS))
                result.setdefault(s, {})['ground_truth'] = row
                gt_done = True
            row = {k: mean(gen_rows, k) for k, _, _ in COLS}
            row.update({f'OA_{k}': oa(pn[k], pg[k], *RANGES[k], bins=BINS[k]) for k in OAS})
            row['n'] = len(gen_rows)
            print(f'{run[:44]:44}' + ''.join(f'{row[k]:10.3f}' for k, _, _ in COLS) +
                  ''.join(f'{row["OA_" + k]:11.3f}' for k in OAS))
            result.setdefault(s, {})[run] = row
    print(f'\n=== unconditional: 0-{T:g} s vs all real continuations pooled ===')
    print(f'{"model":44}' + ''.join(f'{lab:>10}' for k, lab, _ in COLS[:8]) + ''.join(f'{"OA_" + k + " ↑":>11}' for k in OAS))
    pg = pooled(all_gt, P, T)
    for run in args.runs:
        fs = [f for f in glob.glob(os.path.join(args.root, run, 'unconditional', '*.mid'))
              if not re.search(r'_q\d+\.mid$', f) and not f.endswith('.tmp.mid')]
        if not fs:
            continue
        ns = [notes(f, 0, T) for f in fs]
        rows = [feats(n, 0, T) for n in ns]
        pn = pooled(ns, 0, T)
        row = {k: mean(rows, k) for k, _, _ in COLS[:8]}
        row.update({f'OA_{k}': oa(pn[k], pg[k], *RANGES[k], bins=BINS[k]) for k in OAS})
        print(f'{run[:44]:44}' + ''.join(f'{row[k]:10.3f}' for k, _, _ in COLS[:8]) +
              ''.join(f'{row["OA_" + k]:11.3f}' for k in OAS))
        result.setdefault('unconditional', {})[run] = row
    with open(os.path.join(args.out, 'gen_metrics.json'), 'w') as fh:
        json.dump(result, fh, indent=1, default=float)
    print('\nnotes/s ... vel sd and pch_pr: closer to the ground-truth row is better.',
          f'json: {args.out}/gen_metrics.json')


if __name__ == '__main__':
    main()
