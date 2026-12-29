"""How does generated melody get sparse: drift over time, or uniformly thin?

  python scripts/melody_profile.py <samples root> [<root> ...] <prompts dir>

Per sample, after the PROMPT_BARS prompt: melody notes per bar in CHUNK-bar
chunks (divided by the ground truth's continuation density), the share of
bars with no melody note while the song is still going (any track sounding
later), and the longest silent-melody run. Ground truth gets the same stats.
Drift shows as a falling chunk curve and long silent runs; a uniform bias
shows as a flat curve below 1 with few silent bars.
"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from note_density import tracks, melody, PROMPT_BARS

CHUNK = int(os.environ.get('CHUNK', 4))

def bar_counts(notes, end_bar):
    c = [0] * end_bar
    for b, _ in notes:
        i = int(b // 4)
        if i < end_bar:
            c[i] += 1
    return c

def stats(path):
    tr = tracks(path)
    mel = melody(path)
    last = max((n[0] for _, ns in tr for n in ns), default=0)
    end_bar = int(last // 4) + 1
    c = bar_counts(mel, end_bar)[int(PROMPT_BARS):]
    if not c:
        return None
    silent = [x == 0 for x in c]
    run = best = 0
    for s in silent:
        run = run + 1 if s else 0
        best = max(best, run)
    chunks = [sum(c[i:i + CHUNK]) / len(c[i:i + CHUNK]) for i in range(0, len(c), CHUNK)]
    return dict(dens=sum(c) / len(c), silent=sum(silent) / len(c), run=best, chunks=chunks, bars=len(c))

def fmt(xs):
    return ' '.join(f'{x:4.2f}' for x in xs)

*roots, prompts = sys.argv[1:]
for root in roots:
    print(f'== {root}')
    songs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and d != 'prompts')
    if os.environ.get('SONGS'):
        songs = songs[:int(os.environ['SONGS'])]
    agg, gagg, sil, gsil, runs, gruns = [], [], [], [], [], []
    for song in songs:
        g = None
        for f in glob.glob(os.path.join(prompts, 'mel*', song + '.mid'))[:1]:
            g = stats(f)
        if not g or g['dens'] == 0:
            continue
        gsil.append(g['silent']); gruns.append(g['run'])
        gagg.append([x / g['dens'] for x in g['chunks']])
        print(f'{song} GT      dens {g["dens"]:4.1f}/bar silent {g["silent"]:.2f} longest {g["run"]:2d} bars')
        for f in sorted(glob.glob(os.path.join(root, song, '**', '*.mid'), recursive=True)):
            s = stats(f)
            if not s:
                continue
            r = [x / g['dens'] for x in s['chunks']]
            agg.append(r); sil.append(s['silent']); runs.append(s['run'])
            print(f'  {os.path.relpath(f, os.path.join(root, song))[-24:]:24s} ratio {s["dens"]/g["dens"]:.2f} '
                  f'silent {s["silent"]:.2f} longest {s["run"]:2d} | per {CHUNK}-bar chunk: {fmt(r)}')

    def curve(rows):
        n = max((len(r) for r in rows), default=0)
        out = []
        for i in range(n):
            col = [r[i] for r in rows if len(r) > i]
            if len(col) >= max(3, len(rows) // 3):
                out.append(sum(col) / len(col))
        return out
    if agg:
        m = lambda v: sum(v) / len(v)
        print(f'[summary] {root}: {len(agg)} samples / {len(gagg)} songs')
        print(f'[summary]   silent-melody bar share: gen {m(sil):.2f}  GT {m(gsil):.2f}   '
              f'longest silent run (bars): gen {m(runs):.1f}  GT {m(gruns):.1f}')
        print(f'[summary]   density / GT per {CHUNK}-bar chunk, gen: {fmt(curve(agg))}')
        print(f'[summary]   same for GT itself (1.0 = flat):     {fmt(curve(gagg))}')
