"""Files of an Aria-MIDI subset to leave out of training, so held-out pieces stay held out.

A piece is held out if it is in the val split (index % 10 == 1) of any corpus in --heldout
(data/<name>.txt: index, source, path). A file of the subset is excluded when it shares the
held-out piece's recording id (the part of the file name before '_'), or, through the metadata
json files, the same composition: (composer, opus, piece number) or (composer, title), compared
case- and punctuation-insensitively. Writes one excluded file name per line to --out and a
summary json next to it.

  python scripts/aria_holdout.py --subset_dir <pruned dir> --heldout duet/data/aria_full_r \
      --meta <deduped metadata.json> <pruned metadata.json> --out duet/data/aria_pruned_exclude.txt
"""
import argparse, collections, json, os, re

WORK_KEYS = (('composer', 'opus', 'piece_number'), ('composer', 'title'))


def rec_id(path):
    return os.path.basename(path).split('_')[0].split('.')[0]


def norm(x):
    return re.sub(r'[^a-z0-9]+', ' ', str(x).lower()).strip() if x not in (None, '', 'null') else ''


def work_keys(entry):
    """Composition keys of one metadata entry (nested 'metadata' dict or flat)."""
    m = entry.get('metadata', entry) if isinstance(entry, dict) else {}
    if not isinstance(m, dict):
        return []
    m = {k.lower(): v for k, v in m.items()}
    out = []
    for ks in WORK_KEYS:
        vals = [norm(m.get(k)) for k in ks]
        if all(vals):
            out.append((ks, tuple(vals)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset_dir', required=True)
    ap.add_argument('--heldout', nargs='+', required=True, help='corpus prefixes whose val split stays out')
    ap.add_argument('--meta', nargs='*', default=[], help='Aria metadata.json files (id -> entry)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    held = set()
    for prefix in a.heldout:
        with open(prefix + '.txt') as f:
            for line in f:
                i, _, path = line.rstrip('\n').split('\t', 2)
                if int(i) % 10 == 1:
                    held.add(rec_id(path))
    print(f'{len(held)} held-out recording ids from {a.heldout}', flush=True)

    meta = {}
    for m in a.meta:
        d = json.load(open(m))
        items = d.items() if isinstance(d, dict) else ((str(e.get('id', i)), e) for i, e in enumerate(d))
        n0 = len(meta)
        for k, v in items:
            meta.setdefault(str(k), v)
        k0 = next(iter(d)) if isinstance(d, dict) else 0
        print(f'{m}: {len(d)} entries (+{len(meta) - n0} new); example {k0!r}:',
              json.dumps(d[k0], default=str)[:400], flush=True)
    held_works = {k for r in held if r in meta for k in work_keys(meta[r])}
    print(f'{sum(r in meta for r in held)} held-out ids have metadata; {len(held_works)} composition keys', flush=True)

    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.subset_dir) for f in fs
                   if f.lower().endswith(('.mid', '.midi')))
    why = collections.Counter()
    excl = []
    for p in files:
        r = rec_id(p)
        if r in held:
            why['same recording'] += 1
        elif r in meta and any(k in held_works for k in work_keys(meta[r])):
            why['same composition'] += 1
        else:
            continue
        excl.append(os.path.basename(p))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        f.write('\n'.join(excl) + ('\n' if excl else ''))
    summ = dict(files=len(files), excluded=len(excl), kept=len(files) - len(excl), reasons=dict(why),
                heldout_ids=len(held), composition_keys=len(held_works),
                files_with_metadata=sum(rec_id(p) in meta for p in files))
    json.dump(summ, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
