"""Animate one real MIDI window passing through the RVQ codec (midi_rvq.py, roll v2).

Phases: the input roll; the encoder's latent z appearing (one 128-d vector per code frame); the residual
quantizer adding codebooks one at a time, with the notes decoded from the first n codebooks against the input
and the note F1 / relative residual |z - z_hat_n| / |z| per depth; then a hold on the AR's 8 codebooks.

  python codec_anim.py --ckpt <codec.ckpt> --data data/maestro_val_midi_r --out temp/codec_anim/piece
  -> <out>.mp4 (1920x1080), <out>.gif (960x540), <out>_final.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

import midi_rvq as mr
from preprocess_time_grid import CODEC_MS, Corpus

INK, MUTED, RED, BLUE = '#1d2731', '#5d6b78', '#b8432f', '#2d5f8a'


def note_mask(notes, n_keys, T):
    m = np.zeros((n_keys, T), bool)
    for t0, t1, k, _ in notes:
        if 0 <= k < n_keys:
            m[k, max(0, t0):min(T, t1)] = True
    return m


def overlay(ref, est, lo, hi):
    """RGB [keys, T, 3]: both = ink, input only (missed) = light red, decoded only (extra) = blue."""
    r, e = ref[lo:hi][::-1], est[lo:hi][::-1]
    img = np.ones(r.shape + (3,))
    img[r & e] = matplotlib.colors.to_rgb(INK)
    img[r & ~e] = matplotlib.colors.to_rgb('#efb3a8')
    img[~r & e] = matplotlib.colors.to_rgb(BLUE)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data', required=True, help='note corpus prefix, e.g. data/maestro_val_midi_r')
    p.add_argument('--out', required=True, help='output path without extension')
    p.add_argument('--piece', type=int, default=None, help='corpus index (default: random piece of 30 s or more)')
    p.add_argument('--start', type=float, default=None, help='window start, seconds (default: 25%% into the piece)')
    p.add_argument('--seconds', type=float, default=8.0)
    p.add_argument('--threshold', type=float, default=0.8)
    p.add_argument('--fps', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--ar_depth', type=int, default=8, help='codebooks the AR model uses (highlighted)')
    a = p.parse_args()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif'})

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = mr.load(a.ckpt, dev)
    if getattr(m, 'v', 1) != 2:
        raise SystemExit('codec_anim.py draws roll v2 codecs')
    st, K = m.stride, m.hparams.n_q
    c = Corpus(a.data)
    lens = np.asarray(c.length_ms, np.float64)
    rng = np.random.default_rng(a.seed)
    i = a.piece if a.piece is not None else int(rng.choice(np.flatnonzero(lens >= max(30e3, (a.seconds + 6) * 1e3))))
    T = int(round(a.seconds * 1000 / CODEC_MS / st)) * st
    ctx = 25 * st  # real input on each side, as encode_piece gives the codec
    start = a.start * 1000 if a.start is not None else 0.25 * lens[i]
    start = float(np.clip(start, ctx * CODEC_MS, max(ctx * CODEC_MS, lens[i] - a.seconds * 1000)))
    full = mr.piece_roll(c, i, start - ctx * CODEC_MS, T + 2 * ctx, version=2)
    roll = full[..., ctx:ctx + T]
    cc, N = ctx // st, T // st

    with torch.no_grad():
        x = torch.from_numpy(full)[None].float().to(dev)
        zf = m.enc(x.flatten(1, 2)).float()
        codes_full = m.rvq(zf)[1][0]  # [frames, K]
        z = zf[0, :, cc:cc + N].T  # [N, 128]
        zh, rel = torch.zeros_like(z), []
        for k, layer in enumerate(m.rvq.layers):
            zh = zh + layer.embed[codes_full[cc:cc + N, k]]
            rel.append(float((z - zh).norm() / z.norm()))
        ref = m.reference(roll)
        recon, f1 = [], []
        for n in range(1, K + 1):
            probs = m.decode(codes_full[None, :, :n])
            probs = [t[0, :, ctx:ctx + T].float().cpu().numpy() if t.is_floating_point() else
                     t[0, :, ctx:ctx + T].cpu().numpy() for t in probs]
            est = m.readout(probs, threshold=a.threshold)
            recon.append(note_mask(est, mr.N_KEYS, T))
            f1.append(mr.note_f1(ref, est)[2])
    codes = codes_full[cc:cc + N].cpu().numpy()
    zn = z.cpu().numpy().T
    ref_m = note_mask(ref, mr.N_KEYS, T)
    used = np.flatnonzero(ref_m.any(1))
    lo, hi = (max(0, used.min() - 3), min(mr.N_KEYS, used.max() + 4)) if len(used) else (20, 70)
    print(f'piece {i} ({c.length_ms[i] / 1000:.0f} s), window {start / 1000:.1f}-{start / 1000 + T * CODEC_MS / 1000:.1f} s, '
          f'{len(ref)} notes; note F1 by depth: ' + ' '.join(f'{v:.3f}' for v in f1), flush=True)

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(12.8, 7.2), facecolor='white')
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.15], width_ratios=[1.0, 1.0], hspace=0.55, wspace=0.12,
                          left=0.05, right=0.965, top=0.845, bottom=0.07)
    ax_in = fig.add_subplot(gs[0, :])
    ax_z, ax_c = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ax_r, ax_m = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    title = fig.text(0.05, 0.955, '', fontsize=15, weight='bold', color=INK, va='center')
    sub = fig.text(0.05, 0.918, '', fontsize=10.5, color=MUTED, va='center')
    sec = T * CODEC_MS / 1000

    # input roll: key-down (grey), onsets (red), pedal strip below
    kd = roll[2, lo:hi][::-1]
    ped = np.repeat(roll[2, 88][None], 3, 0)
    img = np.vstack([kd, np.zeros((2, T)), ped * 0.55])
    ax_in.imshow(img, aspect='auto', cmap='Greys', vmin=0, vmax=1.4, extent=(0, sec, 0, img.shape[0]),
                 interpolation='nearest')
    on = np.argwhere(mr._peaks(roll[0, lo:hi], 0.5)[::-1])
    ax_in.scatter(on[:, 1] * CODEC_MS / 1000 + 0.01, img.shape[0] - on[:, 0] - 0.5, s=9, c=RED, lw=0, zorder=3)
    ax_in.set_yticks([img.shape[0] - (hi - lo) / 2, 1.5]); ax_in.set_yticklabels(['keys', 'pedal'], fontsize=9)
    ax_in.set_xlabel('time (s)', fontsize=9); ax_in.tick_params(labelsize=8)
    ax_in.set_title('Input: piano roll v2, 4 channels x 89 rows at 50 Hz  (key-down shown; red = onsets)',
                    fontsize=10, loc='left', color=INK)
    head = ax_in.axvline(0, color=BLUE, lw=1.5, zorder=4)

    zmax = np.percentile(np.abs(zn), 98)
    z_img = ax_z.imshow(np.full_like(zn, np.nan), aspect='auto', cmap='RdBu_r', vmin=-zmax, vmax=zmax,
                        extent=(0, sec, 128, 0), interpolation='nearest')
    ax_z.set_title(f'Encoder latent z: 128 dims x {N} frames (80 ms each)', fontsize=10, loc='left', color=INK)
    ax_z.set_ylabel('dim', fontsize=9); ax_z.tick_params(labelsize=8)

    lut = ListedColormap(plt.cm.turbo(np.random.default_rng(1).permutation(m.hparams.n_codes) /
                                      (m.hparams.n_codes - 1) * 0.9 + 0.05))
    lut.set_bad('white')
    c_img = ax_c.imshow(np.full((K, N), np.nan), aspect='auto', cmap=lut, vmin=0, vmax=m.hparams.n_codes - 1,
                        extent=(0, sec, K, 0), interpolation='nearest')
    ax_c.set_title(f'Residual VQ codes: {K} codebooks x 1024 (colour = code index)', fontsize=10, loc='left', color=INK)
    ax_c.set_yticks(np.arange(K) + 0.5); ax_c.set_yticklabels([f'q{k}' for k in range(K)], fontsize=6.5)
    ax_c.tick_params(axis='x', labelsize=8)
    ax_c.axhline(a.ar_depth, color=BLUE, lw=1.6)
    ax_c.text(sec * 1.005, a.ar_depth / 2, 'AR', color=BLUE, fontsize=9, va='center', ha='left', weight='bold')
    lvl = ax_c.add_patch(Rectangle((0, 0), sec, 1, fill=False, ec=RED, lw=1.8, zorder=4))

    r_img = ax_r.imshow(overlay(ref_m, np.zeros_like(ref_m), lo, hi), aspect='auto', extent=(0, sec, 0, hi - lo),
                        interpolation='nearest')
    r_title = ax_r.set_title('', fontsize=10, loc='left', color=INK)
    ax_r.set_yticks([]); ax_r.set_xlabel('time (s)', fontsize=9); ax_r.tick_params(labelsize=8)
    ax_r.text(0.0, -0.33, 'ink: decoded and in input    blue: decoded only (extra)    red: in input only (missed)',
              transform=ax_r.transAxes, fontsize=8, color=MUTED)

    depths = np.arange(1, K + 1)
    ax_m.set_xlim(0.5, K + 0.5); ax_m.set_ylim(0, 1.02); ax_m.set_xticks(depths); ax_m.tick_params(labelsize=8)
    ax_m.set_xlabel('codebooks used (n)', fontsize=9)
    ax_m.axvline(a.ar_depth, color=BLUE, lw=1, ls=(0, (3, 2)))
    ax_m.grid(alpha=0.25, lw=0.5)
    for s in ('top', 'right'):
        ax_m.spines[s].set_visible(False)
    (l_f1,) = ax_m.plot([], [], 'o-', color=INK, ms=4, lw=1.4, label='note F1 (higher is better)')
    (l_rel,) = ax_m.plot([], [], 's-', color=RED, ms=3.5, lw=1.2, label='|z - z_hat| / |z| (lower is better)')
    ax_m.legend(fontsize=8, loc='center right', frameon=False)
    ax_m.set_title('Coarse to fine: quality vs. number of codebooks', fontsize=10, loc='left', color=INK)

    # ---------------------------------------------------------------- timeline
    f = a.fps
    plan = [('in', t) for t in range(3 * f)] + [('enc', t) for t in range(3 * f)]
    hold = max(1, int(0.8 * f))
    for n in range(1, K + 1):
        plan += [('vq', n)] * (hold if n > 1 else 2 * hold)
    plan += [('vq', K)] * (2 * f) + [('ar', a.ar_depth)] * (3 * f)

    def show_depth(n, final):
        grid = np.full((K, N), np.nan)
        grid[:n] = codes[:, :n].T
        c_img.set_data(grid)
        lvl.set_y(0 if final else n - 1); lvl.set_height(n if final else 1)
        lvl.set_edgecolor(BLUE if final else RED)
        r_img.set_data(overlay(ref_m, recon[n - 1], lo, hi))
        r_title.set_text(f'Decoded from the first {n} codebook{"s" if n > 1 else ""}:  note F1 {f1[n - 1]:.3f}')
        l_f1.set_data(depths[:n], f1[:n]); l_rel.set_data(depths[:n], rel[:n])

    def frame(j):
        kind, v = plan[j]
        if kind == 'in':
            title.set_text('1. Input'); sub.set_text(f'{sec:.0f} s of a MAESTRO piece, as the codec sees it')
            head.set_xdata([sec * v / (3 * f - 1)] * 2)
        elif kind == 'enc':
            title.set_text('2. Encoder')
            sub.set_text('dilated convolutions at 50 Hz, stride-4 downsampling, bidirectional transformer at 12.5 Hz')
            k = int(round(N * (v + 1) / (3 * f)))
            zz = np.full_like(zn, np.nan); zz[:, :k] = zn[:, :k]; z_img.set_data(zz)
            head.set_xdata([k * st * CODEC_MS / 1000] * 2)
        elif kind == 'vq':
            title.set_text('3. Residual quantization and decoding')
            sub.set_text(f'codebook q{v - 1} quantizes what q0..q{v - 2} left; the decoder reads the sum of the first {v}'
                         if v > 1 else 'codebook q0 quantizes z itself; the decoder reads its code vectors')
            z_img.set_data(zn); head.set_xdata([sec] * 2)
            show_depth(v, False)
        else:
            title.set_text(f'4. What the AR model sees: codebooks q0..q{v - 1}')
            sub.set_text(f'quantizer dropout trained the decoder to work from any prefix of 8 or more codebooks')
            show_depth(v, True)
        return []

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    anim = animation.FuncAnimation(fig, frame, frames=len(plan), interval=1000 / f, blit=False)
    if animation.writers.is_available('ffmpeg'):
        anim.save(a.out + '.mp4', writer=animation.FFMpegWriter(fps=f, bitrate=6000), dpi=150)
        print(f'wrote {a.out}.mp4', flush=True)
    anim.save(a.out + '.gif', writer=animation.PillowWriter(fps=f), dpi=75)
    print(f'wrote {a.out}.gif', flush=True)
    frame(len(plan) - 1)
    fig.savefig(a.out + '_final.png', dpi=150)
    print(f'wrote {a.out}_final.png', flush=True)


if __name__ == '__main__':
    main()
