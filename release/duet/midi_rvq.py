"""A residual-VQ autoencoder for piano MIDI at EnCodec's frame rate.

MusicGen's codec, EnCodec 32 kHz, turns audio into 4 codes per 20 ms
frame (residual vector quantization, 4 codebooks of 2048). This model
does the same for MIDI: a piano roll at 50 Hz goes in, N_Q codes per
frame come out, and the decoder turns codes back into notes. MIDI frame
f and codec frame f then cover the same 20 ms, with the same shape, so
a transformer can model both streams side by side, e.g. as extra
codebooks next to MusicGen's.

Input per frame and per piano key (88 keys, A0..C8; drums and other
programs are folded onto the keys or dropped, see --keep_drums):
  onset     1 where a note starts
  frame     1 while a note sounds (pedal already folded into durations)
  velocity  the onset's velocity / 127, 0 elsewhere
Output per frame and key: onset and frame logits, and 16 velocity bins
(velocity // 8, as the cp tokenizer bins it). Notes are read back from
the output: an onset starts a note, which lasts while the frame output
stays on, until the next onset of that key.

Encoder and decoder are 1-D over time with the 88x3 key features as
channels: a dilated residual conv stack then a small bidirectional
transformer, no downsampling (one code vector per 20 ms frame, like
EnCodec). The quantizer is EMA residual VQ with k-means init and dead
code restarts, synchronized across DDP ranks.

What decides whether the codes are usable is reconstruction, so
validation decodes notes and reports note F1 (onset within 2 frames =
40 ms, near mir_eval's 50 ms), onset+offset F1, onset+velocity F1, and
codebook usage. The target is note F1 well above 0.99: a wrong code in
audio is a little noise, in MIDI it is a wrong note.

Data is a note corpus from preprocess_time_grid.py (milliseconds,
memory-mapped); MAESTRO's packed splits work the same way.

  python midi_rvq.py train  --data data/<corpus> [--val_data data/maestro_validation]
  python midi_rvq.py eval   --ckpt <ckpt> --data data/maestro_test
  python midi_rvq.py export --ckpt <ckpt> --data data/maestro_train   # -> <data>.midi_codes.npy
"""
import argparse
import datetime
import json
import math
import os

import numpy as np
import pytorch_lightning as L
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from preprocess_time_grid import CODEC_MS, Corpus

LOW, N_KEYS = 21, 88  # A0 .. C8
N_VEL = 16


# ---------------------------------------------------------------- rolls

def notes_to_roll(notes, start_ms, n_frames, stretch=1.0, shift=0, keep_drums=False):
    """onset, frame, velocity rolls [3, 88, n_frames] float32 for a window.

    Notes that started before the window but still sound in it are on in
    the frame roll (no onset). Times are multiplied by stretch first
    (start_ms is in stretched time); pitches are moved by shift and notes
    pushed off the keyboard are dropped.
    """
    roll = np.zeros((3, N_KEYS, n_frames), np.float32)
    if len(notes) == 0:
        return roll
    if not keep_drums:
        notes = notes[notes['program'] != 127]
    on = notes['onset_ms'].astype(np.float64) * stretch - start_ms
    end = on + notes['dur_ms'] * stretch
    c = np.rint(on / CODEC_MS).astype(np.int64)
    e = np.maximum(np.rint(end / CODEC_MS).astype(np.int64), c + 1)
    k = notes['pitch'].astype(np.int64) + shift - LOW
    sel = (e > 0) & (c < n_frames) & (k >= 0) & (k < N_KEYS)
    c, e, k, vel = c[sel], e[sel], k[sel], notes['velocity'][sel]
    diff = np.zeros((N_KEYS, n_frames + 1), np.int32)
    np.add.at(diff, (k, np.clip(c, 0, n_frames)), 1)
    np.add.at(diff, (k, np.clip(e, 0, n_frames)), -1)
    roll[1] = np.cumsum(diff, axis=1)[:, :n_frames] > 0
    o = c >= 0
    roll[0, k[o], c[o]] = 1
    roll[2, k[o], c[o]] = vel[o] / 127.0
    return roll


def outputs_to_notes(onset_p, frame_p, vel_bin, threshold=0.5, min_gap=0, frame_threshold=None):
    """Notes [(onset frame, end frame, key, velocity)] from per-key outputs [88, T].

    An onset is a run of frames above threshold; with min_gap > 0, an onset
    within min_gap frames after the previous one on the same key is
    dropped (a smeared onset read twice, not a repeated note). Notes last
    while frame_p stays above frame_threshold (default: threshold).
    """
    on = onset_p > threshold
    on[:, 1:] &= ~on[:, :-1]  # a run of onset frames is one onset
    if min_gap > 0:
        for k in np.flatnonzero(on.any(1)):
            last = -10 ** 9
            for t in np.flatnonzero(on[k]):
                if t - last <= min_gap:
                    on[k, t] = False
                else:
                    last = t
    act = frame_p > (threshold if frame_threshold is None else frame_threshold)
    T = on.shape[1]
    notes = []
    for k, t in zip(*np.nonzero(on)):
        nxt = np.flatnonzero(on[k, t + 1:])
        stop = t + 1 + (nxt[0] if len(nxt) else T - t - 1)
        off = np.flatnonzero(~act[k, t + 1:stop])
        e = t + 1 + (off[0] if len(off) else stop - t - 1)
        notes.append((int(t), int(max(e, t + 1)), int(k), int(vel_bin[k, t]) * 8 + 4))
    return notes


def roll_to_note_list(roll):
    """Reference notes from an input roll, read exactly as outputs_to_notes reads outputs."""
    return outputs_to_notes(roll[0], roll[1], np.floor(roll[2] * 127 / 8).astype(np.int64))


def note_f1(ref, est, onset_tol=2, with_offset=False, with_velocity=False):
    """Greedy one-to-one matching per key; returns precision, recall, F1."""
    if not ref and not est:
        return 1.0, 1.0, 1.0
    by_key = {}
    for n in est:
        by_key.setdefault(n[2], []).append(n)
    used = set()
    tp = 0
    for r in ref:
        best = None
        for j, n in enumerate(by_key.get(r[2], [])):
            if (r[2], j) in used or abs(n[0] - r[0]) > onset_tol:
                continue
            if with_offset and abs(n[1] - r[1]) > max(onset_tol, 0.2 * (r[1] - r[0])):
                continue
            if with_velocity and abs(n[3] // 8 - r[3] // 8) > 1:
                continue
            if best is None or abs(n[0] - r[0]) < abs(by_key[r[2]][best][0] - r[0]):
                best = j
        if best is not None:
            used.add((r[2], best))
            tp += 1
    p = tp / max(1, len(est))
    r_ = tp / max(1, len(ref))
    return p, r_, 2 * p * r_ / max(1e-9, p + r_)


# ---------------------------------------------------------------- roll v2: key releases + pedal
#
# v1 (above) marks a key as sounding for its pedal-extended duration. v2 keeps what the player did:
# per key row (88 keys + one pedal row) an onset and an offset channel as soft targets (a triangle
# of half-width ONSET_J frames around the exact time, Kong et al. 2021, so sub-frame timing survives
# and a near miss is not a full miss), a key-down frame channel ending at the key's own release, and
# the onset velocity. Pedal-extended durations are rebuilt at read-out (fold_pedal), as a piano does.

ROWS_V2, CH_V2, ONSET_J = N_KEYS + 1, 4, 2  # 88 keys + pedal; onset, offset, frame, velocity


def _tri(roll_ch, k, t_frames, n_frames, J=ONSET_J):
    """Max-accumulate a triangle 1 - |f - t| / J (frames) around each fractional time t on row k."""
    if len(t_frames) == 0:
        return
    for d in range(-J, J + 1):
        f = np.rint(t_frames).astype(np.int64) + d
        v = 1.0 - np.abs(f - t_frames) / J
        ok = (f >= 0) & (f < n_frames) & (v > 0)
        np.maximum.at(roll_ch, (k[ok], f[ok]), v[ok].astype(np.float32))


def notes_to_roll_v2(notes, key_dur, pedal_ms, start_ms, n_frames, stretch=1.0, shift=0, keep_drums=False):
    """[4, 89, n_frames] float32: onset, offset (soft), key-down frame, velocity; row 88 is the sustain pedal."""
    roll = np.zeros((CH_V2, ROWS_V2, n_frames), np.float32)
    if len(notes):
        keep = np.ones(len(notes), bool) if keep_drums else notes['program'] != 127
        notes, key_dur = notes[keep], np.asarray(key_dur)[keep]
        on = (notes['onset_ms'].astype(np.float64) * stretch - start_ms) / CODEC_MS  # fractional frames
        off = on + key_dur.astype(np.float64) * stretch / CODEC_MS
        c = np.rint(on).astype(np.int64)
        e = np.maximum(np.rint(off).astype(np.int64), c + 1)
        k = notes['pitch'].astype(np.int64) + shift - LOW
        sel = (e > 0) & (c < n_frames) & (k >= 0) & (k < N_KEYS)
        on, off, c, e, k, vel = on[sel], off[sel], c[sel], e[sel], k[sel], notes['velocity'][sel]
        diff = np.zeros((ROWS_V2, n_frames + 1), np.int32)
        np.add.at(diff, (k, np.clip(c, 0, n_frames)), 1)
        np.add.at(diff, (k, np.clip(e, 0, n_frames)), -1)
        roll[2] = np.cumsum(diff, axis=1)[:, :n_frames] > 0
        _tri(roll[0], k, on, n_frames)
        _tri(roll[1], k, off, n_frames)
        o = (c >= 0) & (c < n_frames)
        roll[3, k[o], c[o]] = vel[o] / 127.0
    if len(pedal_ms):
        pd = (np.asarray(pedal_ms, np.float64) * stretch - start_ms) / CODEC_MS  # [n, 2] fractional frames
        pd = pd[(pd[:, 1] > 0) & (pd[:, 0] < n_frames)]
        row = np.full(len(pd), N_KEYS)
        for a, b in np.clip(np.rint(pd), 0, n_frames).astype(np.int64):
            roll[2, N_KEYS, a:max(b, a + 1)] = 1
        _tri(roll[0], row, pd[:, 0], n_frames)
        _tri(roll[1], row, pd[:, 1], n_frames)
    return roll


# ---------------------------------------------------------------- roll v3: multitrack (instrument groups)
# One v2 roll per instrument group, stacked on the channel axis: [N_GROUPS * 4, 89, T]. Group 0 (keys and
# guitar) carries the sustain pedal row; drums keep their GM drum-map pitches and are never transposed.
N_GROUPS = 4
GROUP_NAMES = ('keys_guitar', 'bass', 'other', 'drums')
GROUP_PROGRAM = (0, 33, 48, 127)  # program written back for each group's notes


def program_group(program):
    """Instrument group of GM programs (array): 0 pianos/organs/guitars, 1 basses, 2 other pitched, 3 drums (127)."""
    p = np.asarray(program, np.int64)
    g = np.full(p.shape, 2, np.int64)
    g[(p < 8) | ((p >= 16) & (p < 32))] = 0
    g[(p >= 32) & (p < 40)] = 1
    g[p == 127] = 3
    return g


def notes_to_roll_v3(notes, key_dur, pedal_ms, start_ms, n_frames, stretch=1.0, shift=0):
    """[N_GROUPS * 4, 89, n_frames] float32: a v2 roll (onset, offset, key-down, velocity) per instrument group."""
    g = program_group(notes['program']) if len(notes) else np.zeros(0, np.int64)
    key_dur = np.asarray(key_dur)
    out = []
    for j in range(N_GROUPS):
        m = g == j
        out.append(notes_to_roll_v2(notes[m], key_dur[m], pedal_ms if j == 0 else (), start_ms, n_frames,
                                    stretch, 0 if j == 3 else shift, keep_drums=j == 3))
    return np.concatenate(out, 0)


def max_filter_rows(p, win):
    """Running max over +-win frames along the last axis, edges clamped (scipy's maximum_filter1d, mode
    'nearest', without needing scipy)."""
    q = np.pad(p, [(0, 0)] * (p.ndim - 1) + [(win, win)], mode='edge')
    return np.lib.stride_tricks.sliding_window_view(q, 2 * win + 1, axis=-1).max(-1)


def _peaks(p, threshold, win=ONSET_J):
    """Local maxima over +-win frames per row, at or above threshold; a flat top counts once."""
    pk = (p >= threshold) & (p >= max_filter_rows(p, win))
    pk[:, 1:] &= ~pk[:, :-1]
    return pk


def outputs_to_notes_v2(onset_p, offset_p, frame_p, vel_bin, threshold=0.5, offset_threshold=0.5,
                        frame_threshold=0.5, fold=True):
    """Notes [(onset frame, end frame, key, velocity)] from v2 outputs [89, T] (row 88: pedal).

    A note starts at an onset peak and ends at the first of: its key's next onset, an offset peak,
    the frame output dropping below frame_threshold. With fold, a key released while the pedal is
    down then sounds until the pedal lifts or the key is struck again (as notes_from_midi folds),
    so the notes compare with v1 read-outs and pedal-folded references.
    """
    on, offp = _peaks(onset_p[:N_KEYS], threshold), _peaks(offset_p[:N_KEYS], offset_threshold)
    act = frame_p[:N_KEYS] >= frame_threshold
    T = on.shape[1]
    notes = []
    for k in np.flatnonzero(on.any(1)):
        ts = np.flatnonzero(on[k])
        for i, t in enumerate(ts):
            stop = ts[i + 1] if i + 1 < len(ts) else T
            o = np.flatnonzero(offp[k, t + 1:stop])
            a = np.flatnonzero(~act[k, t + 1:stop])
            e = min(t + 1 + (o[0] if len(o) else stop - t - 1), t + 1 + (a[0] if len(a) else stop - t - 1), stop)
            notes.append([int(t), int(max(e, t + 1)), int(k), int(vel_bin[k, t]) * 8 + 4, int(stop)])
    if fold and notes:
        down = np.r_[False, frame_p[N_KEYS] >= frame_threshold, False]
        edges = np.flatnonzero(np.diff(down.astype(np.int8)))
        ivs = edges.reshape(-1, 2)  # [down frame, up frame)
        starts = ivs[:, 0]
        for n in notes:
            j = np.searchsorted(starts, n[1], side='right') - 1
            if j >= 0 and n[1] < ivs[j, 1]:
                n[1] = int(min(ivs[j, 1], n[4]))
    notes.sort(key=lambda n: (n[0], n[2]))
    return [tuple(n[:4]) for n in notes]


def roll_v2_to_note_list(roll):
    """Reference notes from a v2 target roll, read as outputs_to_notes_v2 reads outputs (pedal-folded)."""
    return outputs_to_notes_v2(roll[0], roll[1], roll[2], np.floor(roll[3] * 127 / 8).astype(np.int64))


class RollDataset(IterableDataset):
    """Random windows of a note corpus as [B, 3, 88, T] rolls (train: stretch and pitch shift)."""

    def __init__(self, prefix, n_frames, batch_size, split='train', stretch=0.1, max_shift=5, keep_drums=False,
                 split_ratio=10, seed=None, version=1, per_track=False, max_tracks=0):
        self.prefix, self.T, self.B, self.split, self.version = prefix, n_frames, batch_size, split, version
        # per_track: each window is ONE track of a piece (its notes and its own pedal), a v2 roll, and
        # batches are (rolls, instrument group of each window) for per-group validation
        self.per_track = per_track
        # max_tracks > 0 (with per_track): joint windows, every track of a piece window (up to max_tracks, the
        # busiest first), batches (rolls [B, K, 4, 89, T], groups [B, K], programs [B, K], mask [B, K])
        self.K = max_tracks
        if per_track and (version != 2 or not os.path.isfile(prefix + '.track.bin')):
            raise SystemExit(f'{prefix}: --per_track needs roll v2 and a corpus built with tracks (prep again)')
        if version >= 2 and not os.path.isfile(prefix + '.keydur.bin'):
            raise SystemExit(f'{prefix}: roll v2 needs key releases; rebuild it with preprocess_time_grid.py prep')
        self.stretch = stretch if split == 'train' else 0.0
        self.max_shift = max_shift if split == 'train' else 0
        self.keep_drums, self.seed = keep_drums, seed
        z = np.load(prefix + '.pieces.npz')
        idx = np.arange(len(z['count']))
        ok = z['length_ms'] * (1 - self.stretch) >= n_frames * CODEC_MS
        sel = {'all': np.ones_like(ok), 'train': idx % split_ratio > 1,
               'val': idx % split_ratio == 1, 'test': idx % split_ratio == 0}[split]
        self.valid = idx[ok & sel]
        if len(self.valid) == 0:
            raise ValueError(f'{prefix} [{split}]: no piece is {n_frames * CODEC_MS / 1000:.1f} s long; lower --frames')
        self.corpus = None
        print(f'{prefix} [{split}]: {len(self.valid)} pieces of >= {n_frames * CODEC_MS / 1000:.1f} s')

    def window(self, sid, rng):
        """One random (stretched, shifted) window of piece sid as a [3, 88, T] roll."""
        if self.corpus is None:
            self.corpus = Corpus(self.prefix)
        a = rng.uniform(1 - self.stretch, 1 + self.stretch) if self.stretch else 1.0
        span = max(0.0, self.corpus.length_ms[sid] * a - self.T * CODEC_MS)
        s0 = round(rng.uniform(0, span) / CODEC_MS) * CODEC_MS
        sh = int(rng.integers(-self.max_shift, self.max_shift + 1)) if self.max_shift else 0
        return piece_roll(self.corpus, sid, s0, self.T, self.version, a, sh, self.keep_drums)

    def track_window(self, sid, rng):
        """(v2 roll of one random track of piece sid, its instrument group). The track is drawn uniformly
        among the piece's tracks and the window is placed around one of its notes, so it is never empty."""
        if self.corpus is None:
            self.corpus = Corpus(self.prefix)
        c = self.corpus
        notes, tr = c.piece(sid), np.asarray(c.tracks(sid))
        k = rng.choice(np.unique(tr))
        m = tr == k
        notes, kd = notes[m], np.asarray(c.key_release(sid))[m]
        pt = np.asarray(c.pedal_tracks(sid))
        ped = pt[pt[:, 2] == k, :2] if len(pt) else np.zeros((0, 2), np.uint32)
        drums = int(notes['program'][0]) == 127
        a = rng.uniform(1 - self.stretch, 1 + self.stretch) if self.stretch else 1.0
        t = float(notes['onset_ms'][rng.integers(len(notes))]) * a
        s0 = round(max(0.0, t - rng.uniform(0, self.T * CODEC_MS)) / CODEC_MS) * CODEC_MS
        sh = 0 if drums else (int(rng.integers(-self.max_shift, self.max_shift + 1)) if self.max_shift else 0)
        roll = notes_to_roll_v2(notes, kd, ped, s0, self.T, a, sh, keep_drums=drums)
        return roll, int(program_group(notes['program'][:1])[0]), int(notes['program'][0])

    def set_window(self, sid, rng):
        """(rolls [K, 4, 89, T], groups [K], programs [K], mask [K]) of one window of piece sid: each track
        that sounds in it, alone with its own pedal, all transposed by the same shift (drums never)."""
        if self.corpus is None:
            self.corpus = Corpus(self.prefix)
        c, K = self.corpus, self.K
        notes, tr = c.piece(sid), np.asarray(c.tracks(sid))
        kd_all, pt = np.asarray(c.key_release(sid)), np.asarray(c.pedal_tracks(sid))
        a = rng.uniform(1 - self.stretch, 1 + self.stretch) if self.stretch else 1.0
        on = notes['onset_ms'].astype(np.float64) * a
        end = on + notes['dur_ms'].astype(np.float64) * a
        span = self.T * CODEC_MS
        for _ in range(8):  # a window with at least one sounding track
            s0 = round(rng.uniform(0, max(0.0, c.length_ms[sid] * a - span)) / CODEC_MS) * CODEC_MS
            inwin = (end > s0) & (on < s0 + span)
            if inwin.any():
                break
        ks, cnt = np.unique(tr[inwin], return_counts=True)
        ks = ks[np.argsort(-cnt, kind='stable')][:K]
        sh = int(rng.integers(-self.max_shift, self.max_shift + 1)) if self.max_shift else 0
        rolls = np.zeros((K, CH_V2, ROWS_V2, self.T), np.float32)
        groups, progs, mask = np.full(K, -1), np.zeros(K, np.int64), np.zeros(K, bool)
        for j, k in enumerate(sorted(ks)):
            m = tr == k
            prog = int(notes['program'][m][0])
            drums = prog == 127
            ped = pt[pt[:, 2] == k, :2] if len(pt) else np.zeros((0, 2), np.uint32)
            rolls[j] = notes_to_roll_v2(notes[m], kd_all[m], ped, s0, self.T, a, 0 if drums else sh, keep_drums=drums)
            groups[j], progs[j], mask[j] = int(program_group([prog])[0]), prog, True
        return rolls, groups, progs, mask

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            order = rng.permutation(self.valid)
            order = np.resize(order, -(-len(order) // self.B) * self.B)  # a short split still fills batches
            for i in range(0, len(order), self.B):
                if self.per_track and self.K:
                    w = [self.set_window(sid, rng) for sid in order[i:i + self.B]]
                    yield tuple(torch.from_numpy(np.stack([x[j] for x in w])) for j in range(4))
                elif self.per_track:
                    w = [self.track_window(sid, rng) for sid in order[i:i + self.B]]
                    yield (torch.from_numpy(np.stack([r for r, _, _ in w])), torch.tensor([g for _, g, _ in w]),
                           torch.tensor([p for _, _, p in w]))
                else:
                    yield torch.from_numpy(np.stack([self.window(sid, rng) for sid in order[i:i + self.B]]))


def piece_roll(corpus, i, start_ms, n_frames, version=1, stretch=1.0, shift=0, keep_drums=False):
    """Roll of piece i of a Corpus in the codec's input format (v1 [3, 88, T], v2 [4, 89, T], v3 [16, 89, T])."""
    if version == 3:
        return notes_to_roll_v3(corpus.piece(i), corpus.key_release(i), corpus.pedal(i), start_ms, n_frames,
                                stretch, shift)
    if version == 2:
        return notes_to_roll_v2(corpus.piece(i), corpus.key_release(i), corpus.pedal(i), start_ms, n_frames,
                                stretch, shift, keep_drums)
    return notes_to_roll(corpus.piece(i), start_ms, n_frames, stretch, shift, keep_drums)


class MixedRollDataset(IterableDataset):
    """Batches from a main corpus with a fixed share of windows from one or more others.

    Pieces are drawn uniformly within each corpus, so a small corpus mixed
    in by concatenation would almost never be seen (MAESTRO train is ~960
    of ~372k pieces next to Aria). Here each window comes from mixed corpus
    j with probability frac[j], whatever the corpus sizes; the rest from main.
    `mix` and `frac` are one corpus and one share, or equal-length lists.
    """

    def __init__(self, main, mix, frac, seed=None):
        self.mix = list(mix) if isinstance(mix, (list, tuple)) else [mix]
        self.frac = np.asarray(frac if isinstance(frac, (list, tuple)) else [frac], dtype=np.float64)
        if len(self.mix) != len(self.frac) or self.frac.min() < 0 or self.frac.sum() >= 1:
            raise ValueError(f'{len(self.mix)} mixed corpora need as many shares, each >= 0 and summing below 1')
        self.main, self.seed, self.B = main, seed, main.B
        self.edges = np.cumsum(self.frac)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            rolls = []
            for _ in range(self.B):
                j = int(np.searchsorted(self.edges, rng.random(), side='right'))
                ds = self.mix[j] if j < len(self.mix) else self.main
                rolls.append(ds.window(rng.choice(ds.valid), rng))
            yield torch.from_numpy(np.stack(rolls))


# ---------------------------------------------------------------- model

class ResBlock(nn.Module):
    def __init__(self, d, dilation):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(1, d), nn.GELU(), nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation),
                                 nn.GroupNorm(1, d), nn.GELU(), nn.Conv1d(d, d, 1))

    def forward(self, x):
        return x + self.net(x)


class Stack(nn.Module):
    """[B, C_in, T] -> [B, C_out, T * up / down]: conv in, dilated residual blocks, bidirectional transformer, conv out.

    down > 1 (encoder): residual blocks at the input rate, then a strided conv
    to T / down before the transformer. up > 1 (decoder): transformer at the
    input rate, then a transposed conv to T * up and the residual blocks there.
    """

    def __init__(self, c_in, c_out, d, n_res, n_attn, heads=8, down=1, up=1):
        super().__init__()
        self.inp = nn.Conv1d(c_in, d, 3, padding=1)
        self.res = nn.Sequential(*[ResBlock(d, 2 ** (i % 4)) for i in range(n_res)])
        self.down = nn.Conv1d(d, d, 2 * down, stride=down, padding=down // 2) if down > 1 else None
        self.up = nn.ConvTranspose1d(d, d, 2 * up, stride=up, padding=up // 2) if up > 1 else None
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(layer, n_attn) if n_attn else None
        self.out = nn.Sequential(nn.GroupNorm(1, d), nn.GELU(), nn.Conv1d(d, c_out, 1))

    def _attn(self, h):
        if self.attn is None:
            return h
        T = h.shape[-1]
        pos = torch.arange(T, device=h.device)[:, None] / 10000 ** (torch.arange(0, h.shape[1], 2, device=h.device) / h.shape[1])
        pe = torch.zeros(T, h.shape[1], device=h.device, dtype=h.dtype)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos), torch.cos(pos)
        return self.attn(h.transpose(1, 2) + pe).transpose(1, 2)

    def forward(self, x):
        h = self.inp(x)
        if self.up is None:
            h = self.res(h)
        if self.down is not None:
            h = self.down(h)
        h = self._attn(h)
        if self.up is not None:
            h = self.res(self.up(h))
        return self.out(h)


class EMACodebook(nn.Module):
    def __init__(self, n_codes, dim, decay=0.99, eps=1e-5, dead_threshold=1.0):
        super().__init__()
        self.decay, self.eps, self.dead = decay, eps, dead_threshold
        self.register_buffer('embed', torch.randn(n_codes, dim) * 0.01)
        self.register_buffer('cluster_size', torch.zeros(n_codes))
        self.register_buffer('embed_sum', torch.zeros(n_codes, dim))
        self.register_buffer('inited', torch.tensor(False))

    @staticmethod
    def _all_reduce(t):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t)
        return t

    def _kmeans_init(self, x, iters=10):
        n = self.embed.shape[0]
        idx = torch.randint(0, len(x), (n,), device=x.device)
        c = x[idx].clone()
        for _ in range(iters):
            a = torch.cdist(x, c).argmin(1)
            s = torch.zeros_like(c).index_add_(0, a, x)
            cnt = torch.bincount(a, minlength=n).float()
            c = torch.where(cnt[:, None] > 0, s / cnt.clamp(min=1)[:, None], c)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(c, 0)
        self.embed.copy_(c)
        self.embed_sum.copy_(c)
        self.cluster_size.fill_(1.0)
        self.inited.fill_(True)

    def codes(self, x):
        return torch.cdist(x, self.embed).argmin(-1)

    def forward(self, x):
        """x [N, D] -> quantized [N, D] (straight-through), codes [N]."""
        x = x.float()
        if self.training and not bool(self.inited):
            self._kmeans_init(x.detach())
        idx = self.codes(x)
        q = self.embed[idx]
        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.embed.shape[0]).float()
                size = self._all_reduce(onehot.sum(0))
                total = self._all_reduce(onehot.t() @ x)
                self.cluster_size.mul_(self.decay).add_(size, alpha=1 - self.decay)
                self.embed_sum.mul_(self.decay).add_(total, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                size = (self.cluster_size + self.eps) / (n + self.embed.shape[0] * self.eps) * n
                self.embed.copy_(self.embed_sum / size[:, None])
                dead = self.cluster_size < self.dead
                if dead.any():  # restart unused codes on random current inputs
                    r = x[torch.randint(0, len(x), (int(dead.sum()),), device=x.device)]
                    if dist.is_available() and dist.is_initialized():
                        dist.broadcast(r, 0)
                    self.embed[dead] = r
                    self.embed_sum[dead] = r
                    self.cluster_size[dead] = 1.0
        return x + (q - x).detach(), idx


class ResidualVQ(nn.Module):
    """Residual VQ. With q_dropout > 0, that share of training batches quantizes with only the first
    n ~ U[min_q, n_q] codebooks (EnCodec's quantizer dropout), so any prefix of the codes decodes."""

    def __init__(self, n_q, n_codes, dim, q_dropout=0.0, min_q=None):
        super().__init__()
        self.layers = nn.ModuleList([EMACodebook(n_codes, dim) for _ in range(n_q)])
        self.q_dropout, self.min_q = q_dropout, min_q or n_q

    def forward(self, z):
        """z [B, D, T] -> quantized [B, D, T], codes [B, T, n used], commitment loss."""
        x = z.transpose(1, 2).reshape(-1, z.shape[1]).float()
        res, out, codes = x, torch.zeros_like(x), []
        layers = self.layers
        if self.training and self.q_dropout > 0:
            # every DDP rank must run the same layers (each all-reduces its EMA stats), so the draw is
            # seeded by a call counter that advances identically on all ranks
            g = self._gen()
            if torch.rand(1, generator=g).item() < self.q_dropout:
                layers = self.layers[:int(torch.randint(self.min_q, len(self.layers) + 1, (1,), generator=g).item())]
        for layer in layers:
            q, idx = layer(res)
            out = out + q
            res = res - q.detach()
            codes.append(idx)
        commit = F.mse_loss(x, out.detach())
        B, D, T = z.shape
        return out.view(B, T, D).transpose(1, 2).to(z.dtype), torch.stack(codes, -1).view(B, T, -1), commit

    def _gen(self):
        self._step = getattr(self, '_step', 0) + 1
        return torch.Generator().manual_seed(self._step)

    def decode_codes(self, codes):
        """codes [B, T, n] -> [B, D, T]; n <= n_q (a prefix of the codebooks, e.g. after quantizer dropout)."""
        q = sum(self.layers[i].embed[codes[..., i]] for i in range(codes.shape[-1]))
        return q.transpose(1, 2)


class LatentPrior(nn.Module):
    """Small causal transformer that predicts the encoder latent of the next code frame from the earlier ones
    (CRT, Ramanujan et al.: "When Worse is Better"). Trained jointly with the codec and thrown away after: its loss
    pushes the encoder toward latents, and so codes, that an AR model finds easier to predict."""

    def __init__(self, dim, width=256, layers=2, heads=4, max_len=4096):
        super().__init__()
        self.inp, self.out = nn.Linear(dim, width), nn.Linear(width, dim)
        self.pos = nn.Embedding(max_len, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, layers)

    def forward(self, z):
        """z [B, D, T] -> prediction of z[..., t + 1] from z[..., :t + 1], [B, D, T - 1]."""
        x = z.transpose(1, 2)[:, :-1]
        T = x.shape[1]
        h = self.inp(x) + self.pos(torch.arange(T, device=x.device))
        mask = torch.triu(torch.full((T, T), float('-inf'), device=x.device), 1)
        return self.out(self.net(h, mask=mask, is_causal=True)).transpose(1, 2)

    @staticmethod
    def loss(pred, z):
        """Next-latent MSE divided by the latents' own variance, so shrinking z cannot lower it (our EMA codebooks
        would follow a shrinking z). 1.0 = no better than predicting the mean."""
        tgt = z[..., 1:].float()
        return F.mse_loss(pred.float(), tgt) / tgt.var(dim=(0, 2)).mean().clamp(min=1e-6)


class CrossTrack(nn.Module):
    """Attention across the tracks of a piece at every code frame (a set: any number of tracks, any order),
    as a gated residual: tanh(gate) starts at 0, so a codec fine-tuned with it starts as the per-track codec."""

    def __init__(self, dim, n_layers, heads=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, z, mask):
        """z [B * K, D, T] (K track slots per piece), mask [B, K] True for real tracks -> z, same shape."""
        B, K = mask.shape
        _, D, T = z.shape
        h = z.reshape(B, K, D, T).permute(0, 3, 1, 2).reshape(B * T, K, D)
        pad = (~mask).repeat_interleave(T, dim=0)
        h = self.net(h, src_key_padding_mask=pad)
        h = h.reshape(B, T, K, D).permute(0, 2, 3, 1).reshape(B * K, D, T)
        return z + torch.tanh(self.gate) * h


class MidiRVQ(L.LightningModule):
    """roll_version 1: [3, 88, T] rolls (onset, pedal-extended frame, velocity).
    roll_version 2: [4, 89, T] rolls (soft onset, soft offset, key-down frame, velocity; row 88 the pedal).
    roll_version 3: multitrack, one v2 roll per instrument group stacked on channels [N_GROUPS * 4, 89, T]. Heads
    and losses run per group as v2 does, on a [B * N_GROUPS, ...] view; decode returns [B, N_GROUPS * 89, T]."""

    def __init__(self, n_q=4, n_codes=1024, dim=128, d=512, n_res=8, n_attn=4, lr=3e-4, total_steps=200000,
                 onset_pos_weight=10.0, commit_weight=0.25, stride=1, q_dropout=0.0, min_q=None, roll_version=1,
                 prior_weight=0.0, prior_warmup=1000, n_programs=0, program_weight=0.1, cross_layers=0):
        super().__init__()
        self.save_hyperparameters()
        self.stride = stride  # roll frames per code frame (1: a code frame every 20 ms)
        self.v = roll_version
        self.rows, ch, self.n_bin = (N_KEYS, 3, 2) if roll_version == 1 else (ROWS_V2, CH_V2, 3)
        self.G = N_GROUPS if roll_version == 3 else 1   # instrument groups (v3); the decoder emits G v2 rolls
        self.enc = Stack(ch * self.G * self.rows, dim, d, n_res, n_attn, down=stride)
        self.rvq = ResidualVQ(n_q, n_codes, dim, q_dropout, min_q)
        self.dec = Stack(dim, self.G * self.rows * (self.n_bin + N_VEL), d, n_res, n_attn, up=stride)
        # prior_weight > 0: CRT-style latent prior, weighted relative to the reconstruction loss (see losses)
        self.prior = LatentPrior(dim) if prior_weight > 0 else None
        # n_programs > 0 (per-track codec): the track's program (127 = drums) is part of what the codes represent.
        # The encoder adds a program embedding (zero at init, so a fine-tune starts from the old codec) to the
        # latent before quantization, and a head reads the program back from the quantized latent alone.
        if n_programs:
            self.prog_emb = nn.Embedding(n_programs, dim)
            nn.init.zeros_(self.prog_emb.weight)
            self.prog_head = nn.Linear(dim, n_programs)
        else:
            self.prog_emb = self.prog_head = None
        # cross_layers > 0: joint multitrack codec. Batches are whole-piece windows of K track slots; the
        # encoder's latents (before RVQ) and the decoder's input (after) attend across the piece's tracks.
        self.enc_cross = CrossTrack(dim, cross_layers) if cross_layers else None
        self.dec_cross = CrossTrack(dim, cross_layers) if cross_layers else None

    def _latent(self, roll, program=None):
        z = self.enc(roll.flatten(1, 2))
        if self.prog_emb is not None:
            if program is None:
                raise ValueError('this codec represents the instrument: pass each track\'s program')
            z = z + self.prog_emb(torch.as_tensor(program, device=z.device).long().reshape(-1))[:, :, None]
        return z

    def program_logits(self, codes):
        """codes [B, T, n] -> program logits [B, T, n_programs] at every code frame, from the codes alone."""
        return self.prog_head(self.rvq.decode_codes(codes).transpose(1, 2))

    def encode(self, roll, program=None):
        """roll [B, C, rows, T] -> codes [B, T / stride, n_q] (T a multiple of stride). program [B]: the track's
        program, needed by a codec with n_programs."""
        return self.rvq(self._latent(roll, program))[1]

    def _heads(self, h):
        """Logits: v1 onset, frame [B, 88, T]; v2 onset, offset, frame [B, 89, T]; then velocity [B, rows, 16, T]."""
        B, _, T = h.shape
        h = h.reshape(B * self.G, self.rows, self.n_bin + N_VEL, T)  # v3: groups folded into the batch
        return tuple(h[:, :, j] for j in range(self.n_bin)) + (h[:, :, self.n_bin:],)

    def _probs(self, heads):
        return tuple(torch.sigmoid(x) for x in heads[:-1]) + (heads[-1].argmax(2),)

    def decode(self, codes):
        """codes [B, T, n <= n_q] -> per-row probabilities [B, rows, T * stride] (v1: onset, frame; v2: onset,
        offset, frame) and the velocity bin [B, rows, T * stride]."""
        p = self._probs(self._heads(self.dec(self.rvq.decode_codes(codes))))
        if self.G > 1:  # [B * G, rows, T] -> [B, G * rows, T]
            p = tuple(x.reshape(-1, self.G * self.rows, x.shape[-1]) for x in p)
        return p

    def readout(self, probs, threshold=0.5, min_gap=0, frame_threshold=None):
        """Notes from one item's decoded numpy outputs (as decode returns them, batch index taken)."""
        if self.v == 1:
            return outputs_to_notes(*probs, threshold, min_gap, frame_threshold)
        ft = 0.5 if frame_threshold is None else frame_threshold
        if self.v == 3:  # (onset, end, key, velocity, program) per group, rows of group j at j*89 ...
            R = self.rows
            return sorted(n + (GROUP_PROGRAM[j],) for j in range(self.G) for n in outputs_to_notes_v2(
                *(x[j * R:(j + 1) * R] for x in probs), threshold=threshold, offset_threshold=0.5,
                frame_threshold=ft, fold=j == 0))
        return outputs_to_notes_v2(*probs, threshold=threshold, offset_threshold=0.5, frame_threshold=ft)

    def reference(self, roll):
        """Reference notes of one numpy input roll, read the way readout reads outputs."""
        if self.v == 3:
            return sorted(n + (GROUP_PROGRAM[j],) for j in range(self.G)
                          for n in roll_v2_to_note_list(roll[j * CH_V2:(j + 1) * CH_V2]))
        return roll_to_note_list(roll) if self.v == 1 else roll_v2_to_note_list(roll)

    def forward(self, roll, program=None):
        q, codes, commit = self.rvq(self._latent(roll, program))
        return self._heads(self.dec(q)), codes, commit

    def joint(self, roll, program, mask):
        """Set-mode forward. roll [B, K, C, rows, T], program [B, K], mask [B, K] -> (z, q, codes, commit, heads)
        on the real tracks only, [N, ...] with N = mask.sum() (rows in mask order)."""
        B, K = mask.shape
        flat = mask.reshape(-1)
        z = self._latent(roll.flatten(0, 1), program.reshape(-1))
        if self.enc_cross is not None:
            z = self.enc_cross(z, mask)
        zv = z[flat]
        qv, codes, commit = self.rvq(zv)
        q = zv.new_zeros(z.shape)
        q[flat] = qv
        if self.dec_cross is not None:
            q = self.dec_cross(q, mask)
        return zv, qv, codes, commit, self._heads(self.dec(q[flat]))

    def decode_joint(self, codes, mask):
        """codes [N, T, n] of a piece's N = mask.sum() real tracks (mask [1, K]) -> decode outputs per track."""
        qv = self.rvq.decode_codes(codes)
        q = qv.new_zeros((mask.numel(),) + qv.shape[1:])
        q[mask.reshape(-1)] = qv
        if self.dec_cross is not None:
            q = self.dec_cross(q, mask)
        return self._probs(self._heads(self.dec(q[mask.reshape(-1)])))

    def losses(self, roll, program=None, mask=None):
        if mask is not None:  # joint multitrack windows
            z, q, codes, commit, heads = self.joint(roll, program, mask)
            roll, program = roll.flatten(0, 1)[mask.reshape(-1)], program.reshape(-1)[mask.reshape(-1)]
        else:
            z = self._latent(roll, program)
            q, codes, commit = self.rvq(z)
            heads = self._heads(self.dec(q))
        l_prog = None
        if self.prog_head is not None:
            logits = self.prog_head(q.transpose(1, 2))  # [B, T', n_programs]
            tgt = torch.as_tensor(program, device=q.device).long().reshape(-1, 1).expand(-1, logits.shape[1])
            l_prog = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        if self.G > 1:  # targets as G v2 rolls per item, matching the heads' [B * G, ...] layout
            roll = roll.reshape(roll.shape[0] * self.G, CH_V2, self.rows, roll.shape[-1])
        pw = torch.tensor(self.hparams.onset_pos_weight, device=roll.device)
        bce = F.binary_cross_entropy_with_logits
        vel = heads[-1]
        if self.v == 1:
            on, fr = heads[0], heads[1]
            l_on = bce(on.float(), roll[:, 0], pos_weight=pw)
            l_fr = bce(fr.float(), roll[:, 1])
            m, vel_in = roll[:, 0] > 0, roll[:, 2]
            parts = dict(onset=l_on, frame=l_fr)
        else:
            on, off, fr = heads[0], heads[1], heads[2]
            l_on = bce(on.float(), roll[:, 0], pos_weight=pw)
            l_off = bce(off.float(), roll[:, 1], pos_weight=pw)
            l_fr = bce(fr.float(), roll[:, 2])
            m, vel_in = roll[:, 3] > 0, roll[:, 3]
            parts = dict(onset=l_on, offset=l_off, frame=l_fr)
        vel_t = (vel_in * 127 / 8).floor().long().clamp(0, N_VEL - 1)
        l_vel = F.cross_entropy(vel.float().permute(0, 1, 3, 2)[m], vel_t[m]) if m.any() else roll.new_zeros(())
        parts.update(velocity=l_vel, commit=commit)
        loss = sum(v for k, v in parts.items() if k not in ('velocity', 'commit')) + 0.5 * l_vel \
            + self.hparams.commit_weight * commit
        if l_prog is not None:
            parts['program'] = l_prog
            loss = loss + self.hparams.get('program_weight', 0.1) * l_prog
        if self.prior is not None:
            nmse = LatentPrior.loss(self.prior(z), z)
            # weight = prior_weight x the reconstruction loss's current size (no gradient through it), ramped in
            # over prior_warmup steps: the prior's share of the objective stays fixed whatever the loss scales are
            ramp = min(1.0, (self.global_step + 1) / max(1, self.hparams.prior_warmup)) if self.training else 1.0
            loss = loss + self.hparams.prior_weight * ramp * loss.detach() * nmse
            parts.update(prior_nmse=nmse)
        return loss, parts, heads, codes

    def training_step(self, roll, i):
        program = mask = None
        if isinstance(roll, (tuple, list)):  # per-track windows: (rolls, groups, programs[, mask])
            roll, program, mask = roll[0], roll[2], (roll[3] if len(roll) > 3 else None)
        loss, parts, _, _ = self.losses(roll, program, mask)
        self.log('train_loss', loss, prog_bar=True)
        for k, v in parts.items():
            self.log(f'train/{k}', v)
        return loss

    def _f1s(self, roll, probs):
        probs = [x.float().cpu().numpy() if x.is_floating_point() else x.cpu().numpy() for x in probs]
        rolls = roll.float().cpu().numpy()
        return np.array([[note_f1(self.reference(rolls[b]), est, **kw)[2]
                          for kw in ({}, {'with_offset': True}, {'with_velocity': True})]
                         for b, est in ((b, self.readout([x[b] for x in probs])) for b in range(len(roll)))])

    def _f1s_groups(self, roll, probs):
        """v3: [B * G, 3] F1 of each (item, group) as v2 reads one roll, and a mask of the pairs with any notes."""
        probs = [x.float().cpu().numpy() if x.is_floating_point() else x.cpu().numpy() for x in probs]
        rolls = roll.reshape(-1, CH_V2, self.rows, roll.shape[-1]).float().cpu().numpy()
        f, keep = [], []
        for b in range(len(rolls)):
            fold = b % self.G == 0
            ref = outputs_to_notes_v2(rolls[b][0], rolls[b][1], rolls[b][2],
                                      np.floor(rolls[b][3] * 127 / 8).astype(np.int64), fold=fold)
            est = outputs_to_notes_v2(*[x[b] for x in probs], threshold=0.5, offset_threshold=0.5, frame_threshold=0.5,
                                      fold=fold)
            f.append([note_f1(ref, est, **kw)[2] for kw in ({}, {'with_offset': True}, {'with_velocity': True})])
            keep.append(bool(ref) or bool(est))
        return np.array(f), np.array(keep)

    def _val_v3(self, roll, heads, codes):
        """Note F1 over (item, group) pairs that hold notes, overall and per group, at full depth and at 8/12."""
        def log(f, keep, tag):
            g = np.arange(len(f)) % self.G
            self.log(f'val_note_f1{tag}', float(f[keep, 0].mean()) if keep.any() else 0.0, sync_dist=True)
            for j in range(self.G):
                if (keep & (g == j)).any():
                    self.log(f'val_note_f1{tag}_{GROUP_NAMES[j]}', float(f[keep & (g == j), 0].mean()), sync_dist=True)
            return f[keep].mean(0) if keep.any() else np.zeros(3)

        _, off, vel = log(*self._f1s_groups(roll, self._probs(heads)), '')
        self.log('val_note_offset_f1', float(off), sync_dist=True)
        self.log('val_note_velocity_f1', float(vel), sync_dist=True)
        if self.hparams.get('q_dropout', 0) > 0:
            for n in sorted({self.rvq.min_q, 8, 12}):
                if n < codes.shape[-1]:
                    heads_n = self._heads(self.dec(self.rvq.decode_codes(codes[..., :n])))
                    log(*self._f1s_groups(roll, self._probs(heads_n)), f'_q{n}')

    def validation_step(self, roll, i):
        groups = program = mask = None
        if isinstance(roll, (tuple, list)):  # per-track windows: (rolls, groups, programs[, mask])
            mask = roll[3] if len(roll) > 3 else None
            roll, groups, program = roll[:3]
        loss, parts, heads, codes = self.losses(roll, program, mask)
        if mask is not None:  # joint windows: score the real tracks, as flat [N, ...] like losses does
            flat = mask.reshape(-1)
            roll, groups, program = roll.flatten(0, 1)[flat], groups.reshape(-1)[flat], program.reshape(-1)[flat]
            self._val_mask = mask
        else:
            self._val_mask = None
        if groups is not None:
            groups = groups.cpu().numpy()
        if self.prog_head is not None:  # program read back from the codes: frame accuracy and piece vote, by depth
            for n in sorted({1, 4, 8, codes.shape[-1]}):
                if n <= codes.shape[-1]:
                    pr = self.program_logits(codes[..., :n]).argmax(-1)  # [B, T']
                    self.log(f'val_program_acc_q{n}', (pr == program[:, None]).float().mean(), sync_dist=True)
                    vote = torch.mode(pr, dim=1).values
                    self.log(f'val_program_vote_acc_q{n}', (vote == program).float().mean(), sync_dist=True)
        if self.G > 1:
            self.log('val_loss', loss, sync_dist=True)
            self._val_v3(roll, heads, codes)
            for q in range(codes.shape[-1]):
                self.log(f'val_codes_used_q{q}', float(codes[..., q].unique().numel()), sync_dist=True)
            return loss
        self.log('val_loss', loss, sync_dist=True)
        if 'prior_nmse' in parts:
            self.log('val_prior_nmse', parts['prior_nmse'], sync_dist=True)
        f = self._f1s(roll, self._probs(heads))
        if groups is not None:  # per instrument group, at full depth and at 8 / 12 codebooks
            def per_group(f, tag):
                for j in range(N_GROUPS):
                    if (groups == j).any():
                        self.log(f'val_note_f1{tag}_{GROUP_NAMES[j]}', float(f[groups == j, 0].mean()), sync_dist=True)
            per_group(f, '')
            for n in (8, 12):
                if n < codes.shape[-1] and self.hparams.get('q_dropout', 0) > 0:
                    fn = self._f1s(roll, self._decode_val(codes[..., :n]))
                    self.log(f'val_note_f1_q{n}', float(fn[:, 0].mean()), sync_dist=True)
                    per_group(fn, f'_q{n}')
        self.log('val_note_f1', float(f[:, 0].mean()), sync_dist=True)
        self.log('val_note_offset_f1', float(f[:, 1].mean()), sync_dist=True)
        self.log('val_note_velocity_f1', float(f[:, 2].mean()), sync_dist=True)
        for q in range(codes.shape[-1]):
            self.log(f'val_codes_used_q{q}', float(codes[..., q].unique().numel()), sync_dist=True)
        if self.hparams.get('q_dropout', 0) > 0 and not (groups is not None and self.rvq.min_q in (8, 12)):
            n = self.rvq.min_q  # the shallowest prefix the codec was trained to decode
            self.log(f'val_note_f1_q{n}', float(self._f1s(roll, self._decode_val(codes[..., :n]))[:, 0].mean()),
                     sync_dist=True)
        return loss

    def _decode_val(self, codes):
        """decode for validation: joint windows decode all of a batch's tracks together (cross-track decoder)."""
        m = getattr(self, '_val_mask', None)
        return self.decode(codes) if m is None else self.decode_joint(codes, m)

    def configure_optimizers(self):
        opt = torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr=self.hparams.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.hparams.lr, total_steps=self.hparams.total_steps,
                                                    pct_start=0.02)
        return [opt], [{'scheduler': sched, 'interval': 'step'}]


# ---------------------------------------------------------------- whole pieces

@torch.no_grad()
def encode_piece(model, notes, n_frames, device, window=1000, context=100, program=None):
    """Codes [ceil(n_frames / stride), n_q] for a whole piece (n_frames roll frames of 20 ms), in windows
    with `context` roll frames of real input on each side. `notes` is a piece's note records (v1 codecs)
    or a function (start_ms, n_frames) -> roll, e.g. piece_roller(model, corpus, i) (any codec)."""
    if not callable(notes):
        if getattr(model, 'v', 1) != 1:
            raise ValueError('a roll v2 codec needs key releases and pedal: pass piece_roller(model, corpus, i)')
        notes = (lambda n: lambda a, t: notes_to_roll(n, a, t))(notes)
    st = model.stride
    window, context = -(-window // st) * st, -(-context // st) * st  # whole code frames
    n_pad = -(-n_frames // st) * st
    out = np.zeros((n_pad // st, model.hparams.n_q), np.int16)
    for s in range(0, n_pad, window):
        a, b = max(0, s - context), min(n_pad, s + window + context)
        roll = torch.from_numpy(notes(a * CODEC_MS, b - a))[None].to(device)
        codes = (model.encode(roll) if program is None else model.encode(roll, [program]))[0].cpu().numpy()
        e = min(s + window, n_pad)
        out[s // st:e // st] = codes[(s - a) // st:(e - a) // st]
    return out


@torch.no_grad()
def encode_piece_joint(model, rollers, programs, n_frames, device, window=1000, context=100):
    """Joint codec: codes [N, ceil(n_frames / stride), n_q] of a piece's N tracks, encoded together in windows
    (rollers: one (start_ms, n_frames) -> roll function per track; programs: their programs)."""
    st, N = model.stride, len(rollers)
    window, context = -(-window // st) * st, -(-context // st) * st
    n_pad = -(-n_frames // st) * st
    out = np.zeros((N, n_pad // st, model.hparams.n_q), np.int16)
    mask = torch.ones(1, N, dtype=torch.bool, device=device)
    prog = torch.as_tensor(programs, device=device).reshape(1, N)
    for s in range(0, n_pad, window):
        a, b = max(0, s - context), min(n_pad, s + window + context)
        roll = torch.from_numpy(np.stack([r(a * CODEC_MS, b - a) for r in rollers]))[None].to(device)
        z = model._latent(roll.flatten(0, 1), prog.reshape(-1))
        if model.enc_cross is not None:
            z = model.enc_cross(z, mask)
        codes = model.rvq(z)[1].cpu().numpy()
        e = min(s + window, n_pad)
        out[:, s // st:e // st] = codes[:, (s - a) // st:(e - a) // st]
    return out


@torch.no_grad()
def decode_probs_joint(model, codes, device, window=1000, context=100):
    """Joint codec: decode outputs per track, a list of N tuples [rows, T * stride], from codes [N, T, n]."""
    st = model.stride
    window, context = max(1, window // st), -(-context // st)
    N, T = codes.shape[:2]
    mask = torch.ones(1, N, dtype=torch.bool, device=device)
    out = None
    for s in range(0, T, window):
        a, b = max(0, s - context), min(T, s + window + context)
        res = model.decode_joint(torch.from_numpy(np.asarray(codes[:, a:b], np.int64)).to(device), mask)
        if out is None:
            out = [[np.zeros((x.shape[1], T * st), np.float32 if x.is_floating_point() else np.int64) for x in res]
                   for _ in range(N)]
        e = min(s + window, T)
        for k in range(N):
            for o, t in zip(out[k], res):
                o[:, s * st:e * st] = t[k, :, (s - a) * st:(e - a) * st].float().cpu().numpy()
    return [tuple(o) for o in out]


@torch.no_grad()
def decode_piece(model, codes, device, window=1000, context=100, threshold=0.5, min_gap=0, frame_threshold=None):
    """Notes [(onset s, end s, pitch, velocity)] from codes [T, n_q], decoded in overlapping windows."""
    probs = decode_probs(model, codes, device, window, context)
    return [(t0 * CODEC_MS / 1000, t1 * CODEC_MS / 1000, k + LOW, v)
            for t0, t1, k, v in model.readout(probs, threshold, min_gap, frame_threshold)]


@torch.no_grad()
def decode_probs(model, codes, device, window=1000, context=100):
    """model.decode's outputs for a whole piece, [rows, T * stride] each (v1: onset, frame probabilities and
    velocity bins over 88 keys; v2: onset, offset, frame, velocity over 89 rows), from codes [T, n]
    (n <= n_q), decoded in overlapping windows (window, context in roll frames)."""
    st = model.stride
    window, context = max(1, window // st), -(-context // st)  # in code frames
    T = len(codes)
    out = None
    for s in range(0, T, window):
        a, b = max(0, s - context), min(T, s + window + context)
        res = model.decode(torch.from_numpy(np.asarray(codes[a:b], np.int64))[None].to(device))
        if out is None:
            out = [np.zeros((x.shape[1], T * st), np.float32 if x.is_floating_point() else np.int64) for x in res]
        e = min(s + window, T)
        for o, t in zip(out, res):
            o[:, s * st:e * st] = t[0, :, (s - a) * st:(e - a) * st].float().cpu().numpy()
    return tuple(out)


def piece_roller(model, corpus, i):
    """(start_ms, n_frames) -> roll of corpus piece i in model's input format, for encode_piece."""
    v = getattr(model, 'v', 1)
    return lambda a, t: piece_roll(corpus, i, a, t, v)


def load(ckpt, device):
    model = MidiRVQ.load_from_checkpoint(ckpt, map_location='cpu', weights_only=False)
    return model.to(device).eval()


# ---------------------------------------------------------------- stages

def train(args):
    n_gpus = max(torch.cuda.device_count(), 1)
    mix = (f'+{os.path.basename(args.mix_data)}{args.mix_frac:g}' if args.mix_data and args.mix_frac > 0 else '')
    if args.stride not in (1, 2, 4, 8, 16) or args.frames % args.stride:
        raise SystemExit(f'--stride must be 1, 2, 4, 8 or 16 and divide --frames ({args.frames})')
    st = f'_s{args.stride}' if args.stride > 1 else ''
    name = args.run_name or (f'midi_rvq_{os.path.basename(args.data)}{mix}_q{args.n_q}x{args.n_codes}_d{args.d}{st}'
                             f'_batch{args.batch_size * n_gpus}')
    args.min_q = args.min_q or max(1, args.n_q // 2)
    v = args.roll_version
    model = MidiRVQ(n_q=args.n_q, n_codes=args.n_codes, dim=args.dim, d=args.d, n_res=args.n_res, n_attn=args.n_attn,
                    lr=args.lr, total_steps=args.max_steps, stride=args.stride, q_dropout=args.q_dropout,
                    min_q=args.min_q, roll_version=v, prior_weight=args.prior_weight,
                    n_programs=128 if getattr(args, 'program_codes', 0) else 0,
                    program_weight=getattr(args, 'program_weight', 0.1),
                    cross_layers=getattr(args, 'cross_layers', 0))
    if model.enc_cross is not None and not (getattr(args, 'max_tracks', 0) and model.prog_emb is not None):
        raise SystemExit('--cross_layers needs --max_tracks K and --program_codes 1 (with --per_track 1)')
    if model.prog_emb is not None and not getattr(args, 'per_track', 0):
        raise SystemExit('--program_codes needs --per_track 1')
    if args.init_ckpt:  # fine-tune: weights (codebooks included) from another run, fresh optimizer and schedule
        sd = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)['state_dict']
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or any(not k.startswith(('prior.', 'prog_', 'enc_cross.', 'dec_cross.')) for k in missing):
            raise SystemExit(f'--init_ckpt does not match this model: missing {missing}, unexpected {unexpected}')
        print(f'initialized from {args.init_ckpt}' + (f' (new: {len(missing)} tensors: prior or program)' if missing else ''))
    # with a separate validation corpus the main corpus needs no held-out pieces
    pt = bool(getattr(args, 'per_track', 0))
    if pt and args.mix_data and args.mix_frac > 0:
        raise SystemExit('--per_track does not mix corpora yet')
    tr = RollDataset(args.data, args.frames, args.batch_size, split='all' if args.val_data else 'train',
                     stretch=args.stretch, version=v, per_track=pt, max_tracks=getattr(args, 'max_tracks', 0))
    if args.mix_data and args.mix_frac > 0:
        # the mixed corpus is training data in full (split 'all'); validate on a separate corpus
        tr = MixedRollDataset(tr, RollDataset(args.mix_data, args.frames, args.batch_size, split='all',
                                              stretch=args.stretch, version=v), args.mix_frac)
        print(f'training windows: {1 - args.mix_frac:.0%} {args.data}, {args.mix_frac:.0%} {args.mix_data}')
    K = getattr(args, 'max_tracks', 0)
    va = (RollDataset(args.val_data, args.frames, args.batch_size, split='all', seed=0, version=v, per_track=pt,
                      max_tracks=K)
          if args.val_data else RollDataset(args.data, args.frames, args.batch_size, split='val', seed=0, version=v,
                                            per_track=pt, max_tracks=K))
    ckpt = L.callbacks.ModelCheckpoint(monitor='val_note_f1', mode='max', save_top_k=3, save_last=True,
                                       enable_version_counter=False, dirpath=f'ckpt/{name}',
                                       filename=name + '.{step}.{val_note_f1:.4f}')
    resume = f'ckpt/{name}/last.ckpt'
    resume = resume if os.path.isfile(resume) else None
    if args.wandb:
        from pytorch_lightning.loggers import WandbLogger
        logger = WandbLogger(project='mitosis-midi-rvq', name=name)
    else:
        from pytorch_lightning.loggers.tensorboard import TensorBoardLogger
        logger = TensorBoardLogger('tb_logs', name=name)
    strategy = 'auto'
    if n_gpus > 1:
        from pytorch_lightning.strategies import DDPStrategy
        strategy = DDPStrategy(timeout=datetime.timedelta(hours=2))
    gpu = torch.cuda.is_available()
    trainer = L.Trainer(devices=-1 if gpu else 1, accelerator='gpu' if gpu else 'cpu',
                        precision=('bf16-mixed' if torch.cuda.get_device_capability()[0] >= 8 else '16-mixed') if gpu else 32, max_steps=args.max_steps, callbacks=[ckpt],
                        val_check_interval=args.val_every, limit_val_batches=args.val_batches,
                        check_val_every_n_epoch=None, gradient_clip_val=1.0, logger=logger,
                        num_sanity_val_steps=0 if resume else 1, strategy=strategy)
    print(f'run {name}: {args.data}, {args.frames} frames ({args.frames * CODEC_MS / 1000:.0f} s) per window, '
          f'{args.n_q} x {args.n_codes} codes per {CODEC_MS * args.stride} ms', flush=True)
    dl = lambda ds: DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
    trainer.fit(model, dl(tr), dl(va), ckpt_path=resume)


def listen(args):
    """Original and reconstructed MIDI side by side for a few pieces: <out>/<n>_<piece>_{orig,recon}.mid."""
    from preprocess_time_grid import write_midi
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(args.ckpt, device)
    c = Corpus(args.data)
    os.makedirs(args.out, exist_ok=True)
    ids = np.random.default_rng(args.seed).permutation(len(c))[:args.n]
    for n, i in enumerate(ids):
        notes = c.piece(i)
        n_frames = int(min(c.length_ms[i], args.seconds * 1000) // CODEC_MS) + 1
        notes = notes[notes['onset_ms'] < n_frames * CODEC_MS]
        codes = encode_piece(model, piece_roller(model, c, i), n_frames, device)
        est = decode_piece(model, codes, device, threshold=args.threshold, min_gap=args.min_gap,
                           frame_threshold=args.frame_threshold)
        ref = roll_to_note_list(notes_to_roll(notes, 0, n_frames))
        f1 = note_f1(ref, [(round(t0 * 50), round(t1 * 50), p - LOW, v) for t0, t1, p, v in est])[2]
        orig = [(int(a['onset_ms']) / 1000, (int(a['onset_ms']) + int(a['dur_ms'])) / 1000, int(a['pitch']),
                 int(a['velocity']), 0) for a in notes if a['program'] != 127]
        stem = os.path.join(args.out, f'{n:02d}_piece{i}')
        write_midi(orig, stem + '_orig.mid')
        write_midi([(t0, t1, p, v, 0) for t0, t1, p, v in est], stem + '_recon.mid')
        print(f'{stem}_{{orig,recon}}.mid: {len(ref)} notes, note F1 {f1:.4f}', flush=True)


def track_roller(corpus, i, k):
    """(start_ms, n_frames) -> v2 roll of track k of corpus piece i alone (its notes, its own pedal), for
    encode_piece with a per-track codec; drums keep their pitches."""
    m = np.asarray(corpus.tracks(i)) == k
    notes, kd = corpus.piece(i)[m], np.asarray(corpus.key_release(i))[m]
    pt = np.asarray(corpus.pedal_tracks(i))
    ped = pt[pt[:, 2] == k, :2] if len(pt) else np.zeros((0, 2), np.uint32)
    drums = bool(len(notes)) and int(notes['program'][0]) == 127
    return lambda a, t: notes_to_roll_v2(notes, kd, ped, a, t, keep_drums=drums)


def _write_tracks(tracks, path):
    """tracks: [(program, [(onset s, end s, pitch, velocity)])], one MIDI instrument per entry (two tracks with
    one program stay two instruments)."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    for prog, notes in tracks:
        ins = pretty_midi.Instrument(program=0 if prog == 127 else int(prog), is_drum=prog == 127)
        ins.notes = [pretty_midi.Note(velocity=int(max(1, min(127, v))), pitch=int(p), start=t0, end=max(t1, t0 + 0.01))
                     for t0, t1, p, v in notes]
        pm.instruments.append(ins)
    pm.write(path)


def mt_listen(args):
    """Multitrack round trip with a per-track codec: every track of a piece encoded alone, decoded, and written
    back as its own instrument: <out>/<n>_piece<i>_{orig,recon}.mid, plus note F1 per track and per group in
    <out>/summary.json. --depth decodes from the first N codebooks only."""
    import json
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(args.ckpt, device)
    c = Corpus(args.data)
    if not c.has_tracks:
        raise SystemExit(f'{args.data} has no track ids; rebuild it with preprocess_time_grid.py prep')
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    ids = [i for i in rng.permutation(len(c)) if len(np.unique(c.tracks(i))) >= args.min_tracks][:args.n]
    per_group, rows = {g: [] for g in GROUP_NAMES}, []
    for n, i in enumerate(ids):
        n_frames = int(min(c.length_ms[i], args.seconds * 1000) // CODEC_MS) + 1
        orig, recon, f1s = [], [], []
        for k in np.unique(c.tracks(i)):
            roller = track_roller(c, i, k)
            notes = c.piece(i)[np.asarray(c.tracks(i)) == k]
            prog = int(notes['program'][0])
            ref = model.reference(roller(0, n_frames))
            if not ref:
                continue
            codes = encode_piece(model, roller, n_frames, device,
                                 program=prog if model.prog_emb is not None else None)[:, :args.depth or None]
            probs = decode_probs(model, codes, device)
            est = model.readout(probs)
            f1 = note_f1(ref, est)[2]
            g = GROUP_NAMES[int(program_group([prog])[0])]
            per_group[g].append(f1)
            f1s.append((int(k), prog, g, len(ref), round(f1, 4)))
            sec = CODEC_MS / 1000
            orig.append((prog, [(t0 * sec, t1 * sec, kk + LOW, v) for t0, t1, kk, v in ref]))
            recon.append((prog, [(t0 * sec, t1 * sec, kk + LOW, v) for t0, t1, kk, v in est]))
        stem = os.path.join(args.out, f'{n:02d}_piece{i}')
        _write_tracks(orig, stem + '_orig.mid')
        _write_tracks(recon, stem + '_recon.mid')
        rows.append(dict(piece=int(i), tracks=[dict(track=a, program=b, group=g, notes=m, f1=f) for a, b, g, m, f in f1s]))
        print(f'{stem}: {len(f1s)} tracks, note F1 ' + ' '.join(f'{g}:{f:.3f}' for _, _, g, _, f in f1s), flush=True)
    summ = {g: dict(tracks=len(v), mean_f1=round(float(np.mean(v)), 4)) for g, v in per_group.items() if v}
    print('per group:', json.dumps(summ))
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(dict(ckpt=args.ckpt, depth=args.depth, seconds=args.seconds, groups=summ, pieces=rows), f, indent=1)


def evaluate(args):
    """Whole-piece reconstruction: encode, decode, note F1 against the input (read at 20 ms).

    Each piece is decoded once and read out at every (threshold, min_gap)
    pair; the JSON reports the pair with the best note F1 at top level and
    every pair under "sweep".
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(args.ckpt, device)
    c = Corpus(args.data)
    ids = np.random.default_rng(0).permutation(len(c))[:args.max_pieces]
    combos = [(th, g) for th in args.thresholds for g in args.min_gaps]
    rows = []  # [pieces, combos, 3 metrics, P/R/F]
    for i in ids:
        n_frames = int(c.length_ms[i] // CODEC_MS) + 1
        codes = encode_piece(model, piece_roller(model, c, i), n_frames, device)
        probs = decode_probs(model, codes, device)
        ref = roll_to_note_list(notes_to_roll(c.piece(i), 0, n_frames))  # pedal-folded, for every codec version
        row = []
        for th, g in combos:
            est = model.readout(probs, th, g, args.frame_threshold)
            row.append([note_f1(ref, est, **kw) for kw in ({}, {'with_offset': True}, {'with_velocity': True})])
        rows.append(row)
        print(f'piece {i}: {len(ref)} notes, note F1 ' + ' '.join(f'{x[0][2]:.4f}' for x in row), flush=True)
    r = np.array(rows).mean(0)  # [combos, 3, 3]
    names = ('note', 'note_offset', 'note_velocity')
    sweep = [{'threshold': th, 'min_gap': g, **{m: dict(zip(('precision', 'recall', 'f1'), np.round(r[k, j], 4).tolist()))
                                                for j, m in enumerate(names)}} for k, (th, g) in enumerate(combos)]
    best = max(range(len(combos)), key=lambda k: r[k, 0, 2])
    res = {'pieces': len(ids), 'ckpt': args.ckpt, 'data': args.data, **sweep[best], 'sweep': sweep}
    print(json.dumps({k: v for k, v in res.items() if k != 'sweep'}, indent=1))
    for x in sweep:
        print(f"threshold {x['threshold']:.2f} min_gap {x['min_gap']}: note P/R/F1 {x['note']['precision']:.4f} "
              f"{x['note']['recall']:.4f} {x['note']['f1']:.4f}, +offset F1 {x['note_offset']['f1']:.4f}")
    out = args.ckpt.rsplit('.', 1)[0] + f'.eval_{os.path.basename(args.data)}.json'
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print('wrote', out)


def export(args):
    """Codes for every piece of a corpus: <data>.midi_codes.npy [sum F, n_q] int16 and <data>.midi_code_start.npy.

    For a MAESTRO split packed by maestro_paired.py the rows follow its
    .codes.npy exactly (same start and length per piece), so row i of the
    MIDI codes and row i of the EnCodec codes are the same 20 ms.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(args.ckpt, device)
    c = Corpus(args.data)
    paired = os.path.isfile(args.data + '.code_start.npy')
    if paired and model.stride != 1:
        raise SystemExit(f'codec stride {model.stride}: its codes cannot be row-aligned with 50 Hz EnCodec codes')
    if paired:
        start = np.load(args.data + '.code_start.npy')
        total = len(np.load(args.data + '.codes.npy', mmap_mode='r'))
        length = np.diff(np.r_[start, total])
    else:
        length = c.length_ms // CODEC_MS + 1
        start = np.cumsum(np.r_[0, length[:-1]])
    length = -(-length // model.stride)  # code frames
    start = np.cumsum(np.r_[0, length[:-1]]) if not paired else start
    out = np.lib.format.open_memmap(args.data + '.midi_codes.npy', mode='w+', dtype=np.int16,
                                    shape=(int(length.sum()), model.hparams.n_q))
    for i in range(len(c)):
        out[start[i]:start[i] + length[i]] = encode_piece(model, piece_roller(model, c, i), int(length[i]) * model.stride,
                                                          device)
        if i % 50 == 0:
            print(f'{i}/{len(c)}', flush=True)
    out.flush()
    np.save(args.data + '.midi_code_start.npy', start.astype(np.int64))
    print(f'wrote {args.data}.midi_codes.npy {out.shape}' + (' (rows aligned with .codes.npy)' if paired else ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True, help='note corpus prefix (preprocess_time_grid.py), e.g. data/time_piano')
    t.add_argument('--mix_data', default=None, help='a second training corpus mixed in at --mix_frac, e.g. data/maestro_train_midi')
    t.add_argument('--mix_frac', type=float, default=0.15, help='share of training windows drawn from --mix_data')
    t.add_argument('--val_data', default=None, help='a separate corpus to validate on, e.g. data/maestro_validation')
    t.add_argument('--n_q', type=int, default=4, help='codebooks (EnCodec 32 kHz has 4)')
    t.add_argument('--n_codes', type=int, default=1024)
    t.add_argument('--stride', type=int, default=1,
                   help='20 ms roll frames per code frame (1, 2, 4, 8, 16); 4 = a code frame every 80 ms')
    t.add_argument('--program_codes', type=int, default=0,
                   help='1 (with --per_track): the codes also represent the track\'s program (embedding into the '
                        'latent, program head on the quantized latent)')
    t.add_argument('--program_weight', type=float, default=0.1)
    t.add_argument('--max_tracks', type=int, default=0,
                   help='K > 0 (with --per_track 1): joint windows of up to K tracks of one piece window')
    t.add_argument('--cross_layers', type=int, default=0,
                   help='attention layers across tracks before and after RVQ (joint codec; needs --max_tracks)')
    t.add_argument('--per_track', type=int, default=0,
                   help='1: train on single-track windows (roll v2, one track and its own pedal per window), '
                        'logging val note F1 per instrument group; needs a corpus built with tracks')
    t.add_argument('--roll_version', type=int, default=1, choices=[1, 2, 3],
                   help='1: onset/pedal-extended frame/velocity over 88 keys; 2: soft onset/offset, key-down frame, '
                        'velocity over 88 keys + a pedal row (needs a corpus built with key releases)')
    t.add_argument('--q_dropout', type=float, default=0.0,
                   help="share of training batches that use only the first U[min_q, n_q] codebooks (EnCodec's quantizer dropout)")
    t.add_argument('--min_q', type=int, default=None, help='fewest codebooks under --q_dropout (default n_q / 2)')
    t.add_argument('--dim', type=int, default=128, help='code vector size')
    t.add_argument('--prior_weight', type=float, default=0.0,
                   help='CRT-style latent prior: its normalized next-latent MSE times this times the reconstruction loss')
    t.add_argument('--init_ckpt', default=None, help='start from this codec checkpoint (fine-tune; fresh optimizer)')
    t.add_argument('--d', type=int, default=512, help='encoder/decoder width')
    t.add_argument('--n_res', type=int, default=8)
    t.add_argument('--n_attn', type=int, default=4)
    t.add_argument('--frames', type=int, default=500, help='frames per window (500 = 10 s)')
    t.add_argument('--batch_size', type=int, default=16, help='per GPU')
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--max_steps', type=int, default=200000)
    t.add_argument('--stretch', type=float, default=0.1)
    t.add_argument('--val_every', type=int, default=2000)
    t.add_argument('--val_batches', type=int, default=20)
    t.add_argument('--workers', type=int, default=4)
    t.add_argument('--run_name', default=None)
    t.add_argument('--wandb', type=int, default=0)
    e = sub.add_parser('eval')
    e.add_argument('--ckpt', required=True)
    e.add_argument('--data', required=True)
    e.add_argument('--max_pieces', type=int, default=50)
    e.add_argument('--thresholds', type=float, nargs='+', default=[0.5, 0.6, 0.7, 0.8, 0.9])
    e.add_argument('--min_gaps', type=int, nargs='+', default=[0, 2], help='frames; see outputs_to_notes')
    e.add_argument('--frame_threshold', type=float, default=0.5, help='note length read-out, kept apart from the onset sweep')
    li = sub.add_parser('listen')
    li.add_argument('--ckpt', required=True)
    li.add_argument('--data', required=True)
    li.add_argument('--out', required=True)
    li.add_argument('--n', type=int, default=8)
    li.add_argument('--seconds', type=float, default=60.0, help='first N seconds of each piece')
    li.add_argument('--seed', type=int, default=0)
    li.add_argument('--threshold', type=float, default=0.5)
    li.add_argument('--min_gap', type=int, default=0)
    li.add_argument('--frame_threshold', type=float, default=0.5)
    ml = sub.add_parser('mt_listen', help='multitrack round trip with a per-track codec')
    ml.add_argument('--ckpt', required=True)
    ml.add_argument('--data', required=True, help='a corpus built with track ids')
    ml.add_argument('--out', required=True)
    ml.add_argument('--n', type=int, default=8)
    ml.add_argument('--min_tracks', type=int, default=3)
    ml.add_argument('--seconds', type=float, default=60.0)
    ml.add_argument('--depth', type=int, default=0, help='decode from the first N codebooks (0: all)')
    ml.add_argument('--seed', type=int, default=0)
    x = sub.add_parser('export')
    x.add_argument('--ckpt', required=True)
    x.add_argument('--data', required=True)
    args = ap.parse_args()
    {'train': train, 'eval': evaluate, 'listen': listen, 'export': export, 'mt_listen': mt_listen}[args.stage](args)


if __name__ == '__main__':
    main()
