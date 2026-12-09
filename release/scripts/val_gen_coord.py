"""Melody-chord coordination per step from a val_gen folder's saved MIDIs.

    python scripts/val_gen_coord.py <val_gen run dir> [--first N] [--prompt 80] [--total 208]

Reads <dir>/step*/<i>.mid against <dir>/gt_<i>.mid (the ValGenerate layout)
and prints pcs / chord_tone_cov / ctnctr / mctd / coupling (eval_metrics H2)
per step, generated and ground truth. --first N scores only windows
0..N-1, so a run with more val_gen windows can be compared with an older
4-window run on the same windows (the windows are the first N of the
validation set either way).
"""
import argparse, glob, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'duet'))
from val_generate import _coordination, _COORD

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('--first', type=int, default=0)
ap.add_argument('--prompt', type=int, default=80)
ap.add_argument('--total', type=int, default=208)
a = ap.parse_args()
print('step  ' + '  '.join(f'{k:>14s}' for k in _COORD) + '   (gen / gt)')
for sd in sorted(glob.glob(os.path.join(a.dir, 'step*'))):
    step = int(re.findall(r'\d+', os.path.basename(sd))[0])
    rows = []
    for f in sorted(glob.glob(os.path.join(sd, '*.mid')), key=lambda p: int(os.path.basename(p)[:-4])):
        i = int(os.path.basename(f)[:-4])
        if a.first and i >= a.first:
            continue
        gt = os.path.join(a.dir, f'gt_{i}.mid')
        if os.path.exists(gt):
            r = _coordination(f, gt, a.prompt, a.total)
            if r:
                rows.append(r)
    if not rows:
        continue
    m = lambda k: sum(r[k] for r in rows) / len(rows)
    print(f'{step:5d} ' + '  '.join(f'{m(k):6.3f}/{m(k + "_ref"):6.3f}' for k in _COORD) + f'   n={len(rows)}')
