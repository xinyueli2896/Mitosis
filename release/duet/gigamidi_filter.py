"""Pick the expressively performed multitrack pieces out of GigaMIDI.

GigaMIDI (Lee et al., TISMIR 2025) ships one parquet row per MIDI file,
with the raw MIDI bytes in `music` and a per-track list `NOMML` (median
metric level of the note onsets). The paper's expressive threshold is
NOMML >= 12: onsets that sit on no duple or triplet grid down to depth 6
(Table 3, P4 = 0.995). Labels are per track, so a file can mix an
expressive piano with quantized drums and bass.

    probe   print the parquet schema and a few rows without `music`, so
            the column layout (and how NOMML lines up with the tracks)
            can be checked before filtering
    filter  write every file with >= --min_expressive expressive pitched
            tracks and >= --min_pitched pitched instruments to
            <out>/<split>/<md5>.mid, plus <out>/summary.json with counts

NOMML is matched to tracks by position among the file's non-empty
instruments as pretty_midi parses them. Files where the two counts differ
are counted (`nomml_len_mismatch`) and skipped rather than guessed.
"""
import argparse
import collections
import glob
import io
import json
import os
import sys

EXPRESSIVE_NOMML = 12


def _parquets(root):
    files = sorted(glob.glob(os.path.join(root, '**', '*.parquet'), recursive=True))
    if not files:
        sys.exit(f'no .parquet files under {root}')
    return files


def _col(names, want):
    """The column whose name matches `want` case-insensitively, else None."""
    low = {n.lower(): n for n in names}
    return low.get(want.lower())


GM_FAMILIES = ['Piano', 'Chromatic Percussion', 'Organ', 'Guitar', 'Bass', 'Strings', 'Ensemble', 'Brass',
               'Reed', 'Pipe', 'Synth Lead', 'Synth Pad', 'Synth Effects', 'Ethnic', 'Percussive', 'Sound Effects']


def _family(inst):
    """GigaMIDI's NOMML_Instrument label for a parsed track: 'Drums' or the GM program family."""
    return 'Drums' if inst.is_drum else GM_FAMILIES[inst.program // 8]


def _group(inst):
    """4 instrument groups for the multitrack codec: 0 keys+guitar, 1 bass, 2 other pitched, 3 drums."""
    if inst.is_drum:
        return 3
    p = inst.program
    if p < 8 or 16 <= p < 32:     # pianos, organs, guitars
        return 0
    if 32 <= p < 40:              # basses
        return 1
    return 2


def probe(args):
    import pyarrow.parquet as pq
    files = _parquets(args.root)
    print(f'{len(files)} parquet files, e.g.', *files[:5], sep='\n  ')
    pf = pq.ParquetFile(files[0])
    print('\nschema:\n', pf.schema_arrow)
    print('rows in first file:', pf.metadata.num_rows)
    cols = [n for n in pf.schema_arrow.names if n != 'music']
    tab = pf.read_row_group(0, columns=cols).slice(0, args.rows).to_pylist()
    for r in tab:
        print(json.dumps({k: (v if not isinstance(v, (bytes, bytearray)) else f'<{len(v)} bytes>')
                          for k, v in r.items()}, default=str)[:1500])
    # how NOMML lines up with the parsed instruments, on a few multitrack rows
    import pretty_midi
    names = pf.schema_arrow.names
    nom = _col(names, 'NOMML')
    if nom is None:
        print('\nno NOMML column; filter cannot run as written'); return
    shown = 0
    for b in range(pf.num_row_groups):
        for r in pf.read_row_group(b, columns=['music', nom]).to_pylist():
            try:
                pm = pretty_midi.PrettyMIDI(io.BytesIO(r['music']))
            except Exception:
                continue
            ins = [i for i in pm.instruments if i.notes]
            if len(ins) < 3:
                continue
            print(f'\nNOMML {r[nom]}  ({len(r[nom] or [])} values)')
            for i in ins:
                print(f'   prog {i.program:3d} drum {int(i.is_drum)} notes {len(i.notes):5d} name {i.name!r}')
            shown += 1
            if shown >= 4:
                return


def mismatch(args):
    """Kept files whose NOMML_Instrument drum labels disagree with the parsed tracks."""
    import pyarrow.parquet as pq
    import pretty_midi
    labels = collections.Counter()
    shown = 0
    for f in _parquets(args.root):
        pf = pq.ParquetFile(f)
        for b in range(pf.num_row_groups):
            for r in pf.read_row_group(b, columns=['music', 'md5', 'NOMML', 'NOMML_Instrument']).to_pylist():
                vals, lab = list(r['NOMML'] or []), list(r['NOMML_Instrument'] or [])
                if sum(v is not None and v >= EXPRESSIVE_NOMML for v in vals) < 2 or len(lab) != len(vals):
                    continue
                try:
                    pm = pretty_midi.PrettyMIDI(io.BytesIO(r['music']))
                except Exception:
                    continue
                ins = [i for i in pm.instruments if i.notes]
                if len(ins) != len(vals):
                    continue
                for i, g in zip(ins, lab):
                    labels[(g, 'match' if _family(i) == g else _family(i))] += 1
                labels[('FILE', 'all match' if all(_family(i) == g for i, g in zip(ins, lab)) else 'some differ')] += 1
                bad = [k for k, (i, g) in enumerate(zip(ins, lab)) if _family(i) != g]
                if bad and shown < args.rows:
                    shown += 1
                    print(f'\n{r["md5"]}  NOMML {vals}')
                    for k, (i, g) in enumerate(zip(ins, lab)):
                        print(f'  {"!" if k in bad else " "} label {g!r:28} prog {i.program:3d} drum {int(i.is_drum)} '
                              f'notes {len(i.notes):5d} name {i.name!r}')
            if sum(labels.values()) > 200000:
                break
        if sum(labels.values()) > 200000:
            break
    print('\nlabel x parsed type, over', sum(labels.values()), 'tracks:')
    for (g, t), n in labels.most_common(40):
        print(f'  {n:7d}  {g!r:30} {t}')


def filt(args):
    import pyarrow.parquet as pq
    import pretty_midi
    files = _parquets(args.root)
    names = pq.ParquetFile(files[0]).schema_arrow.names
    nom, spl, md5 = _col(names, 'NOMML'), _col(names, 'split'), _col(names, 'md5')
    ninst = _col(names, 'NOMML_Instrument')
    if nom is None or _col(names, 'music') is None:
        sys.exit(f'need columns music and NOMML; have {names}')
    cols = [c for c in ('music', nom, spl, md5, ninst) if c]
    c = collections.Counter()
    kept_groups = collections.Counter()
    hours = collections.Counter()
    seen = set()
    for f in files:
        pf = pq.ParquetFile(f)
        parts = os.path.relpath(f, args.root).replace(os.sep, '/').split('/')
        split_hint = next((s for s in ('train', 'validation', 'test') if any(s in q for q in parts)), 'train')
        for b in range(pf.num_row_groups):
            for r in pf.read_row_group(b, columns=cols).to_pylist():
                c['rows'] += 1
                key = r.get(md5) if md5 else None
                if key and key in seen:
                    c['dup_md5'] += 1; continue
                if key:
                    seen.add(key)
                vals = list(r.get(nom) or [])
                c['tracks'] += len(vals)
                n_any = sum(v is not None and v >= EXPRESSIVE_NOMML for v in vals)
                c['tracks_expressive'] += n_any
                if len(vals) > 1:
                    c['multitrack'] += 1
                if len(vals) < args.min_pitched or n_any < args.min_expressive:
                    continue          # cannot pass; skip the MIDI parse (most rows)
                c['parsed'] += 1
                try:
                    pm = pretty_midi.PrettyMIDI(io.BytesIO(r['music']))
                except Exception:
                    c['parse_error'] += 1; continue
                ins = [i for i in pm.instruments if i.notes]
                if len(ins) != len(vals):
                    c['nomml_len_mismatch'] += 1; continue
                pitched = [(i, v) for i, v in zip(ins, vals) if not i.is_drum]
                n_expr = sum(v is not None and v >= EXPRESSIVE_NOMML for _, v in pitched)
                if len(pitched) < args.min_pitched or n_expr < args.min_expressive:
                    continue
                if pm.get_end_time() > args.max_seconds:
                    c['too_long'] += 1; continue
                if pm.get_end_time() < args.min_seconds:
                    c['too_short'] += 1; continue
                if ninst:
                    # NOMML is matched to tracks by position; the per-track labels must agree with the
                    # parsed programs, or the order differs from GigaMIDI's and the labels are unusable
                    lab = list(r.get(ninst) or [])
                    if len(lab) != len(ins) or any(_family(i) != g for i, g in zip(ins, lab)):
                        c['label_order_mismatch'] += 1
                        if args.require_label_match:
                            continue
                    else:
                        c['label_match'] += 1
                # DNVR (paper: unique velocities / 127 >= 40.965%) on the expressive pitched tracks
                dnvr = [len({n.velocity for n in i.notes}) / 127 for i, v in pitched
                        if v is not None and v >= EXPRESSIVE_NOMML]
                if sum(d >= 0.40965 for d in dnvr) < args.min_dnvr_tracks:
                    c['low_velocity_variety'] += 1; continue
                split = (r.get(spl) if spl else None) or split_hint
                split = {'valid': 'validation', 'val': 'validation'}.get(split, split)
                out = os.path.join(args.out, split)
                os.makedirs(out, exist_ok=True)
                stem = key or f'row{c["rows"]:08d}'
                with open(os.path.join(out, f'{stem}.mid'), 'wb') as fh:
                    fh.write(r['music'])
                c[f'kept_{split}'] += 1
                hours[split] += pm.get_end_time() / 3600
                for i in ins:
                    kept_groups[('keys_guitar', 'bass', 'other', 'drums')[_group(i)]] += 1
            if b % 20 == 0:
                print(f'[{f.split("/")[-1]} rg {b}] {dict(c)}', flush=True)
            if args.max_rows and c['rows'] >= args.max_rows:
                break
        if args.max_rows and c['rows'] >= args.max_rows:
            break
    summary = {'counts': dict(c), 'hours': {k: round(v, 1) for k, v in hours.items()},
               'kept_tracks_per_group': dict(kept_groups),
               'rule': f'>= {args.min_pitched} pitched instruments, >= {args.min_expressive} '
                       f'with NOMML >= {EXPRESSIVE_NOMML}, >= {args.min_dnvr_tracks} of those with DNVR >= 40.965%, '
                       f'{args.min_seconds}-{args.max_seconds} s'}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('probe'); p.add_argument('--root', required=True); p.add_argument('--rows', type=int, default=3)
    m = sub.add_parser('mismatch'); m.add_argument('--root', required=True); m.add_argument('--rows', type=int, default=8)
    f = sub.add_parser('filter')
    f.add_argument('--root', required=True); f.add_argument('--out', required=True)
    f.add_argument('--min_pitched', type=int, default=2)
    f.add_argument('--min_expressive', type=int, default=2)
    f.add_argument('--max_seconds', type=float, default=1200)
    f.add_argument('--require_label_match', type=int, default=1,
                   help='drop files whose NOMML_Instrument labels disagree with the parsed tracks (1) or keep them (0)')
    f.add_argument('--min_seconds', type=float, default=30, help='drops the short loops GigaMIDI is full of')
    f.add_argument('--min_dnvr_tracks', type=int, default=1,
                   help='expressive pitched tracks that must also pass the DNVR velocity check (0 = off)')
    f.add_argument('--max_rows', type=int, default=0, help='stop after this many rows (0 = all); for a quick count')
    args = ap.parse_args()
    {'probe': probe, 'mismatch': mismatch, 'filter': filt}[args.cmd](args)


if __name__ == '__main__':
    main()
