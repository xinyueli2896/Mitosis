"""Two disjoint sets of real continuation windows per prompt set, for FMD.

For each corpus:split, pieces long enough for a sample (the rule ar_sample uses) are shuffled
with a fixed seed and the first 2N split into halves a and b. Each piece gives the window
prompt_seconds..seconds from its start (the window that generated continuations cover),
written with times shifted to 0, the same note fields ar_sample's *_orig.mid uses.

    <out>/<corpus>/a/   reference set the models are scored against
    <out>/<corpus>/b/   second real set: FMD(a, b) is the noise floor at this size
    <out>/all/{a,b}/    the sets pooled, for unconditional samples

N is capped at half the eligible pieces (MAESTRO val has 137), and the actual sizes are printed.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'duet'))
from preprocess_time_grid import Corpus, write_midi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sets', nargs='+', default=['maestro_val_midi_r:all', 'aria_colab_r:val', 'pop909_midi_r:val'])
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--prompt_seconds', type=float, default=10.0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default='temp/fmd/real')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    t0, t1 = a.prompt_seconds * 1000, a.seconds * 1000
    for spec in a.sets:
        name, split = spec.split(':')
        c = Corpus(os.path.join('data', name))
        i_all = np.arange(len(c))
        sel = {'all': np.ones(len(c), bool), 'train': i_all % 10 > 1, 'val': i_all % 10 == 1,
               'test': i_all % 10 == 0}[split]
        ok = np.flatnonzero((c.length_ms >= t1 + 2000) & sel)
        ids = np.random.default_rng(a.seed).permutation(ok)
        n = min(a.n, len(ids) // 2)
        for half, chosen in (('a', ids[:n]), ('b', ids[n:2 * n])):
            for d in (os.path.join(a.out, name, half), os.path.join(a.out, 'all', half)):
                os.makedirs(d, exist_ok=True)
            k = 0
            for i in chosen:
                notes = [((int(x['onset_ms']) - t0) / 1000, (min(int(x['onset_ms']) + int(x['dur_ms']), t1) - t0) / 1000,
                          int(x['pitch']), int(x['velocity']), 0) for x in c.piece(i)
                         if x['program'] != 127 and t0 <= x['onset_ms'] < t1]
                if not notes:
                    continue
                write_midi(notes, os.path.join(a.out, name, half, f'piece{i}.mid'))
                write_midi(notes, os.path.join(a.out, 'all', half, f'{name}_piece{i}.mid'))
                k += 1
            print(f'{name}:{split} {half}: {k} real windows ({len(ok)} eligible pieces)', flush=True)


if __name__ == '__main__':
    main()
