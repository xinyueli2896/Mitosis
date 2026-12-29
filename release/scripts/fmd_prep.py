"""Crop TuttiLM sample folders into the flat MIDI folders that Frechet Music Distance reads.

For each run and prompt set: the generated continuation (prompt_seconds..seconds) of every
*_cont*.mid goes to <out>/<run>/<set>/, and the same window of every *_orig.mid goes to
<out>/ref/<set>/ (shared by all runs; the runs prompt from the same pieces). Unconditional
samples (0..seconds) go to <out>/<run>/unconditional/, scored against all ref sets pooled
(<out>/ref/all/). Times are shifted to start at 0. Files with no notes are skipped.
"""
import argparse
import glob
import os
import re

import pretty_midi


def crop(src, dst, t0, t1):
    try:
        pm = pretty_midi.PrettyMIDI(src)
    except Exception:
        return False
    out = pretty_midi.PrettyMIDI(initial_tempo=120)
    n = 0
    for inst in pm.instruments:
        new = pretty_midi.Instrument(inst.program, is_drum=inst.is_drum, name=inst.name)
        for x in inst.notes:
            if t0 <= x.start < t1:
                new.notes.append(pretty_midi.Note(x.velocity, x.pitch, x.start - t0, min(x.end, t1) - t0))
        n += len(new.notes)
        out.instruments.append(new)
    if not n:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out.write(dst)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='temp/ar_samples')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', default='temp/fmd')
    ap.add_argument('--prompt_seconds', type=float, default=10.0)
    ap.add_argument('--seconds', type=float, default=30.0)
    a = ap.parse_args()
    skip = re.compile(r'(_q\d+|\.tmp)\.mid$')
    for run in a.runs:
        for d in sorted(glob.glob(os.path.join(a.root, run, '*'))):
            s = os.path.basename(d)
            if not os.path.isdir(d):
                continue
            if s == 'unconditional':
                k = sum(crop(f, os.path.join(a.out, run, s, os.path.basename(f)), 0, a.seconds)
                        for f in sorted(glob.glob(os.path.join(d, '*.mid'))) if not skip.search(f))
                print(f'{run}/{s}: {k} files')
                continue
            k = sum(crop(f, os.path.join(a.out, run, s, os.path.basename(f)), a.prompt_seconds, a.seconds)
                    for f in sorted(glob.glob(os.path.join(d, '*_cont*.mid'))) if not skip.search(f))
            r = 0
            for f in sorted(glob.glob(os.path.join(d, '*_orig.mid'))):
                for dst in (os.path.join(a.out, 'ref', s, os.path.basename(f)),
                            os.path.join(a.out, 'ref', 'all', f'{s}_{os.path.basename(f)}')):
                    if not os.path.isfile(dst):
                        r += crop(f, dst, a.prompt_seconds, a.seconds)
            print(f'{run}/{s}: {k} continuations, {r} new reference files')


if __name__ == '__main__':
    main()
