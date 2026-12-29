"""TuttiCodec as a standalone codec: multitrack MIDI <-> a .tutti.npz code file, no language model involved.

Every track is encoded alone by the per-track codec (a roll v2 MidiRVQ checkpoint, e.g.
ckpt/rvq_mt_track_q16), so a piece with any number of instruments becomes one code stream per
track. With a program-coding checkpoint (trained with --program_codes 1, file format tutti-v2)
the codes also represent each track's instrument: decode reads the program back from the codes
(majority vote of the program head over the track's active frames) and the file stores no program.
An older instrument-agnostic codec (format tutti-v1) keeps the programs in the file header.

  python tutti_codec.py encode in.mid out.tutti.npz --ckpt <codec.ckpt> [--depth 8]
  python tutti_codec.py decode in.tutti.npz out.mid [--ckpt <codec.ckpt>]
  python tutti_codec.py roundtrip in.mid out_dir --ckpt <codec.ckpt> [--depth 8]   # both, plus F1 and bitrate

File layout (numpy .npz): codes_<k> int16 [T, depth] and active_<k> bool [T] per track k (a frame is
active when the track sounds or its pedal moves in it; inactive frames decode to silence and are not
counted in the bitrate), n_tracks, n_frames (20 ms roll frames), depth, n_codes, stride, codec
(checkpoint path), format; tutti-v1 files also hold programs and is_drum.
"""
import argparse, json, math, os

import numpy as np
import torch

from midi_rvq import (CODEC_MS, LOW, N_KEYS, decode_probs, decode_probs_joint, encode_piece, encode_piece_joint, load,
                      note_f1, notes_to_roll_v2)



def read_tracks(path):
    """[(program, is_drum, name, notes, key_dur, pedal_ms)] of a MIDI file's non-empty tracks, plus its
    length in ms. Notes, key releases and pedal come from notes_from_midi, so they match training."""
    import pretty_midi
    from preprocess_time_grid import notes_from_midi
    midi = pretty_midi.PrettyMIDI(path)
    notes, _, key_dur, _, track, pedal_tr = notes_from_midi(midi, pedal=True, extras=True)
    names = [(i.name or '').strip() for i in midi.instruments if i.notes]
    out = []
    for k in np.unique(track):
        m = track == k
        n = notes[m]
        prog = int(n['program'][0])
        ped = pedal_tr[pedal_tr[:, 2] == k, :2] if len(pedal_tr) else np.zeros((0, 2), np.uint32)
        out.append((prog, prog == 127, names[k] if k < len(names) else '', n, key_dur[m], ped))
    length = int((notes['onset_ms'].astype(np.int64) + notes['dur_ms']).max()) if len(notes) else 0
    return out, length


def _roller(tr):
    _, drums, _, notes, kd, ped = tr
    return lambda a, t: notes_to_roll_v2(notes, kd, ped, a, t, keep_drums=drums)


def encode(model, path, device, depth=0):
    """dict of arrays (the .npz contents) for MIDI file `path`."""
    if getattr(model, 'v', 1) != 2:
        raise SystemExit('tutti_codec needs a per-track roll v2 codec (e.g. ckpt/rvq_mt_track_q16)')
    tracks, length = read_tracks(path)
    n_frames = length // CODEC_MS + 1
    st, depth = model.stride, depth or model.hparams.n_q
    coded = model.prog_emb is not None
    out = dict(n_tracks=np.int64(len(tracks)), n_frames=np.int64(n_frames), depth=np.int64(depth),
               n_codes=np.int64(model.hparams.n_codes), stride=np.int64(st),
               format=np.array('tutti-v2' if coded else 'tutti-v1'))
    if not coded:  # instrument-agnostic codec: the programs travel as side information
        out.update(programs=np.array([t[0] for t in tracks], np.int16), is_drum=np.array([t[1] for t in tracks]))
    joint = getattr(model, 'enc_cross', None) is not None  # joint codec: all tracks encoded together
    if joint and tracks:
        all_codes = encode_piece_joint(model, [_roller(t) for t in tracks], [t[0] for t in tracks], n_frames, device)
    for k, tr in enumerate(tracks):
        roll = _roller(tr)(0, -(-n_frames // st) * st)
        out[f'codes_{k}'] = (all_codes[k] if joint else
                             encode_piece(model, _roller(tr), n_frames, device, program=tr[0] if coded else None))[:, :depth]
        # active code frames: any key or pedal row is down, or an onset/offset peak lies in the frame
        busy = (roll[2] > 0).any(0) | (roll[0] > 0).any(0) | (roll[1] > 0).any(0)
        out[f'active_{k}'] = busy.reshape(-1, st).any(1)
    return out


def decode(model, z, device):
    """[(program, is_drum, name, [(onset s, end s, pitch, velocity)])] from .npz contents z. A tutti-v2 file's
    programs are read from the codes."""
    st, sec, res = int(z['stride']), CODEC_MS / 1000, []
    joint = getattr(model, 'dec_cross', None) is not None and int(z['n_tracks']) > 0
    if joint:  # all tracks decoded together, through the cross-track decoder
        joint_probs = decode_probs_joint(model, np.stack([z[f'codes_{k}'] for k in range(int(z['n_tracks']))]), device)
    for k in range(int(z['n_tracks'])):
        codes = z[f'codes_{k}']
        if 'programs' in z:
            prog = int(z['programs'][k])
        else:
            with torch.no_grad():
                pr = model.program_logits(torch.from_numpy(codes.astype(np.int64))[None].to(device))[0].argmax(-1)
            act = torch.from_numpy(z[f'active_{k}']).to(device)
            prog = int(torch.mode(pr[act] if act.any() else pr).values)
        probs = joint_probs[k] if joint else decode_probs(model, codes, device)
        mask = np.repeat(z[f'active_{k}'], st)[:probs[0].shape[1]]
        probs = tuple(np.where(mask, p, 0) for p in probs)
        notes = [(t0 * sec, t1 * sec, kk + LOW, v) for t0, t1, kk, v in model.readout(probs) if kk < N_KEYS]
        res.append((prog, prog == 127, '', notes))
    return res


def write_midi(tracks, path):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    for prog, drum, name, notes in tracks:
        ins = pretty_midi.Instrument(program=0 if drum else prog, is_drum=drum, name=name)
        ins.notes = [pretty_midi.Note(velocity=int(max(1, min(127, v))), pitch=int(p), start=float(t0),
                                      end=float(max(t1, t0 + 0.01))) for t0, t1, p, v in notes]
        pm.instruments.append(ins)
    pm.write(path)


def bitrate(z):
    """Bits per second over the whole piece: active code frames x depth x log2(codebook size), plus the header."""
    seconds = int(z['n_frames']) * CODEC_MS / 1000
    active = sum(int(z[f'active_{k}'].sum()) for k in range(int(z['n_tracks'])))
    header = 8 * int(z['n_tracks']) if 'programs' in z else 0
    return (active * int(z['depth']) * math.log2(int(z['n_codes'])) + header) / max(seconds, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['encode', 'decode', 'roundtrip'])
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--ckpt', default=None, help='codec checkpoint (decode: defaults to the one named in the file)')
    ap.add_argument('--depth', type=int, default=0, help='codebooks kept (0: all)')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.stage == 'decode':
        z = dict(np.load(a.src))
        model = load(a.ckpt or str(z['codec']), device)
        write_midi(decode(model, z, device), a.dst)
        print(f'{a.dst}: {int(z["n_tracks"])} tracks')
        return
    model = load(a.ckpt, device)
    z = encode(model, a.src, device, a.depth)
    z['codec'] = np.array(a.ckpt)
    if a.stage == 'encode':
        np.savez(a.dst, **z)
        print(f'{a.dst}: {int(z["n_tracks"])} tracks, {bitrate(z):.0f} bit/s at {int(z["depth"])} codebooks')
        return
    os.makedirs(a.dst, exist_ok=True)
    stem = os.path.join(a.dst, os.path.splitext(os.path.basename(a.src))[0])
    np.savez(stem + '.tutti.npz', **z)
    est = decode(model, z, device)
    write_midi(est, stem + '_recon.mid')
    tracks, _ = read_tracks(a.src)
    rows = []
    for k, (tr, (prog_est, _, _, notes)) in enumerate(zip(tracks, est)):
        n_frames = int(z['n_frames'])
        ref = model.reference(_roller(tr)(0, n_frames))
        e = [(round(t0 * 1000 / CODEC_MS), round(t1 * 1000 / CODEC_MS), p - LOW, v) for t0, t1, p, v in notes]
        rows.append(dict(track=k, program=tr[0], program_decoded=prog_est, drums=tr[1], name=tr[2], notes=len(ref),
                         f1=round(note_f1(ref, e)[2], 4)))
    summ = dict(src=a.src, format=str(z['format']), depth=int(z['depth']), bitrate_bps=round(bitrate(z), 1),
                program_acc=round(float(np.mean([r['program'] == r['program_decoded'] for r in rows])), 3) if rows else None,
                tracks=rows)
    json.dump(summ, open(stem + '.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
