"""Where does a MIDI codec lose notes? Error breakdown of whole-piece reconstruction.

Encodes and decodes pieces exactly as `midi_rvq.py eval` does, reads notes out
at one (threshold, min_gap), matches them to the reference read from the input
roll (onset within ONSET_TOL frames, same key), then breaks the errors down:

  missed reference notes, by
    restrike   the key was still sounding (held / pedal) when it was struck again
    near       an estimated onset on the same key lies 3..5 frames away (timing, not loss)
    weak       the decoder's peak onset prob within +-2 frames was 0.2..threshold (readout)
    absent     peak onset prob < 0.2 (the codes did not carry it)
  and by local density (onsets/s in +-0.5 s), chord size, register, velocity, duration;
  spurious estimated notes (double reads, wrong key a semitone/octave off, other);
  offset error of matched notes (frames, and whether the ref note is pedal-length);
  velocity-bin error of matched notes.

  python codec_diag.py --ckpt <codec.ckpt> --data data/maestro_val_midi --pieces 30
  python codec_diag.py --ckpt <codec.ckpt> --data data/aria_colab --split val --pieces 30
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch

from midi_rvq import N_KEYS, decode_probs, encode_piece, load, notes_to_roll, piece_roll, piece_roller, roll_to_note_list
from preprocess_time_grid import CODEC_MS, Corpus

ONSET_TOL = 2  # frames (40 ms), as note_f1


def match(ref, est, tol=ONSET_TOL):
    """Greedy one-to-one per key (closest onset first). Returns ref->est index map."""
    by_key = defaultdict(list)
    for j, n in enumerate(est):
        by_key[n[2]].append(j)
    pairs = sorted(((abs(est[j][0] - r[0]), i, j) for i, r in enumerate(ref) for j in by_key.get(r[2], ())
                    if abs(est[j][0] - r[0]) <= tol))
    m, used = {}, set()
    for _, i, j in pairs:
        if i not in m and j not in used:
            m[i] = j
            used.add(j)
    return m


def peak_notes(onset_p, frame_p, vel_bin, threshold, win=2, frame_threshold=0.5):
    """Like outputs_to_notes, but an onset is a local maximum of onset_p over +-win frames on its key
    (one onset per peak, however wide), so a lower threshold does not read a smeared onset twice."""
    from midi_rvq import max_filter_rows
    peak = (onset_p >= threshold) & (onset_p >= max_filter_rows(onset_p, win))
    peak[:, 1:] &= ~peak[:, :-1]  # a flat-topped peak is one onset
    act = frame_p > frame_threshold
    T = onset_p.shape[1]
    notes = []
    for k, t in zip(*np.nonzero(peak)):
        nxt = np.flatnonzero(peak[k, t + 1:])
        stop = t + 1 + (nxt[0] if len(nxt) else T - t - 1)
        off = np.flatnonzero(~act[k, t + 1:stop])
        e = t + 1 + (off[0] if len(off) else stop - t - 1)
        notes.append((int(t), int(max(e, t + 1)), int(k), int(vel_bin[k, t]) * 8 + 4))
    return notes


def readout_sweep(cache, ths=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8), fths=(0.3, 0.5)):
    """Pooled P/R/F1 of peak-picking readout over (onset threshold, frame threshold), plus onset+offset F1."""
    rows = []
    for th in ths:
        for fth in fths:
            tp = ne = nr = tpo = 0
            for ref, (on_p, fr_p, vel) in cache:
                est = peak_notes(on_p, fr_p, vel, th, frame_threshold=fth)
                m = match(ref, est)
                tp += len(m); ne += len(est); nr += len(ref)
                tpo += sum(abs(est[j][1] - ref[i][1]) <= max(ONSET_TOL, 0.2 * (ref[i][1] - ref[i][0])) for i, j in m.items())
            P, R = tp / max(1, ne), tp / max(1, nr)
            Po, Ro = tpo / max(1, ne), tpo / max(1, nr)
            rows.append({'threshold': th, 'frame_threshold': fth, 'precision': round(P, 4), 'recall': round(R, 4),
                         'f1': round(2 * P * R / max(1e-9, P + R), 4), 'f1_offset': round(2 * Po * Ro / max(1e-9, Po + Ro), 4)})
            print('peak readout', rows[-1], flush=True)
    return rows


def bin_of(x, edges):
    for k, e in enumerate(edges):
        if x < e:
            return k
    return len(edges)


def label(edges, unit=''):
    out = [f'<{edges[0]}{unit}']
    out += [f'{a}-{b}{unit}' for a, b in zip(edges[:-1], edges[1:])]
    return out + [f'>={edges[-1]}{unit}']


DENS = [4, 8, 12, 16, 24]          # onsets per second in +-0.5 s
CHORD = [2, 3, 5, 8]               # simultaneous onsets (same frame +-1)
REG = [36, 48, 60, 72, 84]         # MIDI pitch
VEL = [40, 60, 80, 100]
DUR = [3, 6, 15, 50, 150]          # frames (60 ms, 120 ms, 300 ms, 1 s, 3 s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default='all', choices=['all', 'train', 'val', 'test'])
    ap.add_argument('--pieces', type=int, default=30)
    ap.add_argument('--threshold', type=float, default=None, help='default: from the eval json, else 0.5')
    ap.add_argument('--min_gap', type=int, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--depth', type=int, default=0, help='decode only the first N codebooks (0: all)')
    ap.add_argument('--sweep', type=int, default=1, help='also sweep a peak-picking readout (keeps probs in RAM)')
    a = ap.parse_args()
    import glob
    ev = sorted(glob.glob(a.ckpt.rsplit('.', 1)[0] + '.eval_maestro_val_midi*.json'))
    cfg = json.load(open(ev[0])) if ev else {}
    th = a.threshold if a.threshold is not None else cfg.get('threshold', 0.5)
    gap = a.min_gap if a.min_gap is not None else cfg.get('min_gap', 0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(a.ckpt, device)
    c = Corpus(a.data)
    ids = np.arange(len(c))
    if a.split != 'all':
        r = {'test': (0,), 'val': (1,), 'train': tuple(range(2, 10))}[a.split]
        ids = ids[np.isin(ids % 10, r)]
    ids = np.random.default_rng(0).permutation(ids)[:a.pieces]

    tot = Counter()
    miss_cause = Counter()
    by = {k: [Counter(), Counter()] for k in ('density', 'chord', 'register', 'velocity', 'duration')}  # [ref, miss]
    spur = Counter()
    off_err, off_err_long, vel_err, vel_abs = [], [], [], []
    fr = Counter()  # frame-level key-down and pedal confusion (roll v2 only): tp, fp, fn, tn per kind
    piece_rows = []
    cache = []
    tpo = 0
    code_hist = None  # [levels, n_codes] counts over every frame, at full depth (step-4 gate: SimVQ/FSQ if usage < 95%)
    for i in ids:
        n_frames = int(c.length_ms[i] // CODEC_MS) + 1
        roll = notes_to_roll(c.piece(i), 0, n_frames)
        ref = roll_to_note_list(roll)
        codes = encode_piece(model, piece_roller(model, c, i), n_frames, device)
        cn = np.asarray(codes).reshape(-1, np.asarray(codes).shape[-1]).astype(np.int64)
        if code_hist is None:
            code_hist = np.zeros((cn.shape[1], model.hparams.n_codes), np.int64)
        for q in range(cn.shape[1]):
            code_hist[q] += np.bincount(cn[:, q], minlength=code_hist.shape[1])
        if a.depth:
            codes = codes[:, :a.depth]
        probs = decode_probs(model, codes, device)
        on_p, fr_p, vel = probs[0], probs[-2], probs[-1]  # onset, (pedal-free in v2) frame, velocity
        est = model.readout(probs, th, gap)
        if model.v == 2:  # key-down (pedal-free) and sustain-pedal frames, vs the v2 input roll
            r2 = piece_roll(c, i, 0, n_frames, 2)
            T_ = min(r2.shape[-1], probs[2].shape[-1])
            for kind, rr, pp in (('key', r2[2, :N_KEYS, :T_] > 0.5, probs[2][:N_KEYS, :T_] >= 0.5),
                                 ('pedal', r2[2, N_KEYS, :T_] > 0.5, probs[2][N_KEYS, :T_] >= 0.5)):
                fr[kind + '_tp'] += int((rr & pp).sum()); fr[kind + '_fp'] += int((~rr & pp).sum())
                fr[kind + '_fn'] += int((rr & ~pp).sum()); fr[kind + '_tn'] += int((~rr & ~pp).sum())
        m = match(ref, est)
        tpo += sum(abs(est[j][1] - ref[i_][1]) <= max(ONSET_TOL, 0.2 * (ref[i_][1] - ref[i_][0])) for i_, j in m.items())
        if a.sweep and model.v == 1:
            cache.append((ref, (on_p.astype(np.float16), fr_p.astype(np.float16), vel.astype(np.int8))))
        on_t = np.array([r[0] for r in ref])
        on_sorted = np.sort(on_t)
        frame_on = roll[1] > 0
        hit = set(m.values())
        for idx, r in enumerate(ref):
            t, e, k, v = r
            dens = (np.searchsorted(on_sorted, t + 25) - np.searchsorted(on_sorted, t - 25)) / 1.0
            chord = int(((on_t >= t - 1) & (on_t <= t + 1)).sum())
            feats = {'density': bin_of(dens, DENS), 'chord': bin_of(chord, CHORD), 'register': bin_of(k + 21, REG),
                     'velocity': bin_of(v, VEL), 'duration': bin_of(e - t, DUR)}
            missed = idx not in m
            for f, b in feats.items():
                by[f][0][b] += 1
                by[f][1][b] += missed
            if not missed:
                n = est[m[idx]]
                d = n[1] - e
                (off_err_long if e - t >= 50 else off_err).append(d)
                vel_err.append(abs(n[3] // 8 - v // 8))
                vel_abs.append(abs(n[3] - round(float(roll[2][k, t]) * 127)))  # est (bin centre) vs true MIDI velocity
                continue
            restrike = t > 0 and frame_on[k, t - 1]
            near = any(n[2] == k and ONSET_TOL < abs(n[0] - t) <= 5 for n in est)
            peak = float(on_p[k, max(0, t - 2):t + 3].max())
            cause = 'near' if near else ('weak' if peak >= 0.2 else 'absent')
            miss_cause[cause] += 1
            miss_cause['restrike' if restrike else 'fresh'] += 1
        ref_on = defaultdict(list)
        for r in ref:
            ref_on[r[2]].append(r[0])
        for j, n in enumerate(est):
            if j in hit:
                continue
            t, k = n[0], n[2]
            if any(abs(t - u) <= 6 for u in ref_on.get(k, ())):
                spur['double/late read, same key'] += 1
            elif any(abs(t - u) <= ONSET_TOL for kk in (k - 1, k + 1) for u in ref_on.get(kk, ())):
                spur['semitone off'] += 1
            elif any(abs(t - u) <= ONSET_TOL for kk in (k - 12, k + 12) for u in ref_on.get(kk, ())):
                spur['octave off'] += 1
            else:
                spur['other'] += 1
        tp = len(m)
        tot.update(ref=len(ref), est=len(est), tp=tp)
        p, rc = tp / max(1, len(est)), tp / max(1, len(ref))
        f1 = 2 * p * rc / max(1e-9, p + rc)
        secs = n_frames * CODEC_MS / 1000
        piece_rows.append((int(i), len(ref), round(len(ref) / secs, 1), round(p, 3), round(rc, 3), round(f1, 3)))
        print(f'piece {i}: {len(ref)} notes, {len(ref) / secs:.1f}/s, P {p:.3f} R {rc:.3f} F1 {f1:.3f}', flush=True)

    P, R = tot['tp'] / tot['est'], tot['tp'] / tot['ref']
    nm = tot['ref'] - tot['tp']
    res = {'ckpt': a.ckpt, 'data': a.data, 'split': a.split, 'depth': a.depth or model.hparams.n_q, 'pieces': len(ids), 'threshold': th, 'min_gap': gap,
           'precision': round(P, 4), 'recall': round(R, 4), 'f1': round(2 * P * R / (P + R), 4),
           'f1_offset': round(2 * (tpo / tot['est']) * (tpo / tot['ref']) / max(1e-9, tpo / tot['est'] + tpo / tot['ref']), 4),
           'ref_notes': tot['ref'], 'missed': nm, 'spurious': tot['est'] - tot['tp'],
           'missed_by_cause': {k: [v, round(v / max(1, nm), 3)] for k, v in miss_cause.items()},
           'spurious_by_kind': {k: [v, round(v / max(1, tot['est'] - tot['tp']), 3)] for k, v in spur.items()},
           'recall_by': {}, 'offset_err_frames': {}, 'velocity_bin_err': {}}
    pr = code_hist / np.maximum(1, code_hist.sum(1, keepdims=True))
    ent = -(pr * np.log2(np.where(pr > 0, pr, 1))).sum(1)
    res['codebook_usage'] = {f'q{q}': {'used': round(float((code_hist[q] > 0).mean()), 4),
                                       'perplexity': round(float(2 ** ent[q]), 1), 'bits': round(float(ent[q]), 3)}
                             for q in range(len(code_hist))}
    edges = {'density': (DENS, '/s'), 'chord': (CHORD, ''), 'register': (REG, ''), 'velocity': (VEL, ''),
             'duration': (DUR, 'fr')}
    for f, (rc_, ms) in by.items():
        labs = label(*edges[f])
        res['recall_by'][f] = {labs[b]: [rc_[b], round(1 - ms[b] / rc_[b], 3)] for b in sorted(rc_)}
    for name, x in (('short_lt_1s', off_err), ('long_ge_1s', off_err_long)):
        x = np.array(x)
        if len(x):
            res['offset_err_frames'][name] = {'n': len(x), 'median_abs': float(np.median(np.abs(x))),
                                              'within_tol': round(float(np.mean(np.abs(x) <= 2)), 3),
                                              'too_early': round(float(np.mean(x < -2)), 3),
                                              'too_late': round(float(np.mean(x > 2)), 3)}
    ve = np.array(vel_err)
    res['velocity_bin_err'] = {'exact': round(float(np.mean(ve == 0)), 3), 'within_1': round(float(np.mean(ve <= 1)), 3)}
    res['velocity_mae_midi'] = round(float(np.mean(vel_abs)), 2) if vel_abs else None
    for kind in ('key', 'pedal'):
        tp, fp, fn, tn = (fr[f'{kind}_{x}'] for x in ('tp', 'fp', 'fn', 'tn'))
        if tp + fp + fn + tn:
            res[f'{kind}_frame'] = {'f1': round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                                    'accuracy': round((tp + tn) / (tp + fp + fn + tn), 4),
                                    'ref_share_on': round((tp + fn) / (tp + fp + fn + tn), 4)}
    pr = np.array([r[2] for r in piece_rows]), np.array([r[5] for r in piece_rows])
    res['corr_density_f1'] = round(float(np.corrcoef(*pr)[0, 1]), 3) if len(piece_rows) > 2 else None
    if a.sweep and model.v == 1:
        res['peak_readout_sweep'] = readout_sweep([(r, tuple(x.astype(np.float32) for x in p)) for r, p in cache])
        b = max(res['peak_readout_sweep'], key=lambda x: x['f1'])
        res['peak_readout_best'] = b
    res['pieces_detail'] = piece_rows
    print(json.dumps({k: v for k, v in res.items() if k not in ('pieces_detail', 'peak_readout_sweep')}, indent=1))
    out = a.out or a.ckpt.rsplit('.', 1)[0] + f'.diag_{os.path.basename(a.data)}_{a.split}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
