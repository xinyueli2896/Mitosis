"""Melody/chord note density of generated samples vs their prompts' ground truth.

  python scripts/note_density.py <samples root, e.g. duet/temp/E1/A3exp24> <prompts dir, e.g. duet/temp/E1/prompts>

Per song: notes per bar of every track, split into the prompt part (first
PROMPT_BARS bars) and the continuation, for each sample and for the
ground-truth melody/chord files. Assumes 4/4 at the MIDI's own tempo.
"""
import glob, os, sys
try:
    import pretty_midi as pm
except ImportError:
    pm = None
    import miditoolkit

PROMPT_BARS = float(os.environ.get('PROMPT_BARS', 5))

def tracks(path):
    """[(name, [(start_beats, pitch)])]"""
    out = []
    if pm is not None:
        m = pm.PrettyMIDI(path)
        for i, ins in enumerate(m.instruments):
            notes = [(m.time_to_tick(n.start) / m.resolution, n.pitch) for n in ins.notes]
            out.append((ins.name or f'track{i}', notes))
    else:
        m = miditoolkit.MidiFile(path)
        for i, ins in enumerate(m.instruments):
            notes = [(n.start / m.ticks_per_beat, n.pitch) for n in ins.notes]
            out.append((ins.name or f'track{i}', notes))
    return out

def dens(notes):
    pb = PROMPT_BARS * 4
    a = [n for n in notes if n[0] < pb]
    b = [n for n in notes if n[0] >= pb]
    span = (max(n[0] for n in b) - pb) / 4 if b else 0
    return len(a) / PROMPT_BARS, (len(b) / span if span > 0 else 0.0), span

def show(tag, path):
    for name, notes in tracks(path):
        if not notes:
            print(f'  {tag:28s} {name:12s} 0 notes'); continue
        p, c, span = dens(notes)
        print(f'  {tag:28s} {name:12s} prompt {p:5.1f}/bar  cont {c:5.1f}/bar over {span:5.1f} bars  ({len(notes)} notes)')

root, prompts = sys.argv[1], sys.argv[2]
for song in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
    print(song)
    for sub in ('mel', 'chord'):
        for f in glob.glob(os.path.join(prompts, sub + '*', song + '.mid'))[:1]:
            show('GT ' + sub, f)
    for f in sorted(glob.glob(os.path.join(root, song, '**', '*.mid'), recursive=True)):
        show(os.path.relpath(f, os.path.join(root, song)), f)
