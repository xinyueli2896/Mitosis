"""How repetitive is the generated melody's pitch? Compared with ground truth.

  python scripts/melody_pitch.py <samples root> [<root> ...] <prompts dir>

A root holds <song>/**/*.mid (a generated sample per file); prompts holds
mel*/<song>.mid ground truth. A root may also be a flat folder of
<song>.mid_*.mid files (e.g. single-stream expert samples). Only melody
notes after the PROMPT_BARS prompt count. Per sample:
  rep     share of consecutive melody notes with the same pitch
  step    mean |interval| in semitones between consecutive notes
  uniq    distinct pitches per 4 bars (mean over 4-bar chunks with notes)
  ent     pitch-class entropy in bits (max 3.58)
  ngram   share of 4-note interval patterns that already occurred earlier
"""
import glob, math, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from note_density import melody, PROMPT_BARS

def stats(path):
    ns = sorted((b, p) for b, p in melody(path) if b >= PROMPT_BARS * 4)
    if len(ns) < 8:
        return None
    ps = [p for _, p in ns]
    iv = [b - a for a, b in zip(ps, ps[1:])]
    rep = sum(i == 0 for i in iv) / len(iv)
    step = sum(abs(i) for i in iv) / len(iv)
    chunks = {}
    for b, p in ns:
        chunks.setdefault(int(b // 16), set()).add(p)
    uniq = sum(len(s) for s in chunks.values()) / len(chunks)
    pc = Counter(p % 12 for p in ps)
    ent = -sum(c / len(ps) * math.log2(c / len(ps)) for c in pc.values())
    seen, hit, grams = set(), 0, 0
    for k in range(len(iv) - 2):
        g = tuple(iv[k:k + 3])
        grams += 1
        hit += g in seen
        seen.add(g)
    return dict(n=len(ps), rep=rep, step=step, uniq=uniq, ent=ent,
                ngram=hit / grams if grams else 0.0)

KEYS = ('rep', 'step', 'uniq', 'ent', 'ngram')

def mean(rows):
    return {k: sum(r[k] for r in rows) / len(rows) for k in KEYS}

def fmt(m):
    return '  '.join(f'{k} {m[k]:5.2f}' for k in KEYS)

def files_for(root, song):
    fs = glob.glob(os.path.join(root, song, '**', '*.mid'), recursive=True)
    return fs or glob.glob(os.path.join(root, song + '.mid_*.mid'))

def songs_of(root):
    ds = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and d != 'prompts']
    if ds:
        return sorted(ds)
    return sorted({f.split('.mid')[0] for f in os.listdir(root) if f.endswith('.mid')})

*roots, prompts = sys.argv[1:]
for root in roots:
    songs = songs_of(root)
    if os.environ.get('SONGS'):
        keep = set(os.environ['SONGS'].split())
        songs = [s for s in songs if s in keep]
    gen, gt = [], []
    for song in songs:
        g = [stats(f) for f in glob.glob(os.path.join(prompts, 'mel*', song + '.mid'))[:1]]
        g = [x for x in g if x]
        s = [x for x in (stats(f) for f in files_for(root, song)) if x]
        if not s:
            continue
        gen += s
        gt += g
        if os.environ.get('QUIET') != '1':
            print(f'{song} gen {fmt(mean(s))}' + (f' | GT {fmt(mean(g))}' if g else ''))
    if gen:
        print(f'[pitch] {root}: {len(gen)} samples')
        print(f'[pitch]   gen {fmt(mean(gen))}')
        if gt:
            print(f'[pitch]   GT  {fmt(mean(gt))}')
