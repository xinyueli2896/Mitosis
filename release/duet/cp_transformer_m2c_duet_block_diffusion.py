"""M2CDuetBlockDiffusion (variant A.3): DuetBlock with discrete-diffusion-style
training at the query slots.

Motivation
----------
Plain DuetBlock (A.2) trains the two query slots only in the "both fully
masked" regime: their inputs are always mask_m_emb / mask_c_emb. At
inference, each query slot predicts its target frame conditionally
independently of the other slot, given the past. This is "equalize by
removing" -- both slots have the same conditioning surface (past only),
neither sees the other's current-frame value. To get mutual conditioning
within a frame you need either:

(a) iterative refinement (block diffusion): K passes per frame, with
    progressively-committed slot inputs, so round k+1 sees round k's
    estimates. The model needs to handle intermediate noise levels at
    the query slots, not just the fully-masked regime.

(b) MaskGIT-style commit-then-condition: round 1 commits one slot's
    prediction, round 2 predicts the other conditioned on the committed
    one. The model needs to handle "one slot committed, one slot masked"
    inputs -- never seen in A.2 training.

This variant trains the model to handle ANY noise combination at the two
query slots. At training, per item, per slot, we sample a noise level
k in {0, 1, ..., K} independently. With prob k/K the slot is fed
mask_*_emb (parent's behaviour); with prob (K-k)/K it is fed the actual
ground-truth frame embedding _encode_frame(target, mod). A learned
k-embedding is added to each slot so the model knows the noise level
(analogous to the timestep embedding in diffusion models).

TERMINOLOGY -- k is a COMMITMENT level, not a noise level. The name
"noise level" is inherited from the diffusion analogy, but because a
slot is a single frame VECTOR (the local-encoder bottleneck), the
corruption here is all-or-nothing masking per slot: no intermediate
corruption state exists, and for a masked slot the target is
statistically independent of k. What k actually carries is
COORDINATION metadata: (a) each slot reads the partner's k through the
frame pass, so k is the signal distinguishing "the partner is
committed -- harmonize with it" (k=0) from "the partner is guessing --
negotiate" (k=K); (b) at inference k indexes the refinement round, the
hook for round-aware behaviour (drafts improve as k falls); (c) the
(k_m, k_c) configuration is how a decode schedule -- parallel
diffusion, MaskGIT commit-then-condition -- is communicated to one
checkpoint. Prose and figures should say "commitment level"; the
k_emb_* parameter names stay (renaming them would orphan every
existing checkpoint). The opt-in --token_level_mask variant (codename
A.4, run-dir tag 'tk') restores genuinely graded corruption -- per-token
masking inside the frame -- and makes the diffusion reading literal;
see the A.4 note in __init__.

A.4 FAILURE ANALYSIS (first run, tag 'mgtk')
--------------------------------------------
The first A.4 run decoded to dense, messy music -- worse than A.2, and
worse in a specific way (note density inflated, phrase boundaries gone).
Per-token absorbing corruption is the standard recipe (D3PM, MaskGIT,
MDLM), so the variant did not fail because the idea is wrong; it failed
because that recipe has two prerequisites this implementation violated.

  FIX 1 -- the [MASK] embedding must be trained, not borrowed. In the
  literature [MASK] is a first-class vocabulary entry whose row is
  learned from initialisation. A.4 instead reused a dead id in the
  instrument-padding range (3327), so its embedding row arrived from the
  pretrained checkpoint untouched by any gradient -- an arbitrary vector
  pushed through a local encoder that had never seen it. Every corrupted
  frame was therefore encoded through an out-of-distribution input.
  Fixed by _init_frame_mask_row(): set the row to the mean of the real
  token embeddings once, on_train_start, after the warm-start load.

  FIX 2 -- structural tokens must be exempt from corruption. A cp frame
  is (program, pitch-dur) pairs terminated by EOS: even positions are
  programs and the EOS, odd positions are pitch-durs. The first run
  masked all of them, so EOS itself could be masked -- and a frame whose
  terminator is unknown reads as unfinished, which biases the next
  refinement round toward more notes and compounds over rounds. That is
  the density inflation that was actually heard. Fixed in
  _token_level_slot(): only odd (pitch-dur) positions are maskable, so
  corruption destroys WHICH notes while preserving HOW MANY and on which
  instrument -- also the musically meaningful partial state.

Both endpoints remain exact under the fixes (k=0 clean, k=K the learned
whole-frame mask embedding, silent frames included), so a warm start
from an A.2 checkpoint still reproduces A.2 at k=K.

QUERY-PAIR COUNT (Q, --query_pairs)
-----------------------------------
Training supervises the query slots on ONE frame per forward: T_query is
a single index, shared by the whole batch because it defines the [L, L]
attention mask. The AR loss meanwhile scores all 2*T_full positions. So
the frame pass -- the same-instant symmetric conditioning that is the
only mechanism the decode loop actually uses -- receives roughly 1/T of
the gradient, while the inherited AR pathway receives all of it.

That is not how the literature does it. D3PM, MDLM and MaskGIT draw one
noise level per sample but reconstruct EVERY corrupted position; BERT
masks 15% of positions rather than one, for exactly this reason.

--query_pairs Q appends Q query PAIRS instead of one, for Q distinct
frames, each with its own visibility window (frames < T_j), its own
(k_m, k_c) draw, and its own loss. Pairs are blind to each other -- a
slot may read its own partner's draft, never another pair's, which
inference could not supply. The clean stream is untouched and still
blind to every slot.

Cost: L goes from 2*T_full + 2 to 2*T_full + 2Q. At TRAIN_LENGTH=384
that is 770 -> 784 for Q=8, i.e. +2% sequence and +3.7% attention for
8x the query gradient and 8x the coverage of the (k_m, k_c) grid. No
rotary extrapolation: each pair takes the rotary phase of its OWN
frame, so no position is visited that Q=1 did not already visit.

Q is training-only. Inference decodes one frame at a time regardless,
so the parameters, the checkpoint and the decode path are unchanged,
and validation keeps Q=1 so val_loss stays comparable across settings.

Both schedules (parallel diffusion, MaskGIT) become valid inference
strategies on the same trained checkpoint -- the user can experiment
with either without retraining.

Architecture
------------
Identical to M2CDuetBlockAttn. The mask_frame attention pass already
lets the two query slots see each other, which is the channel through
which mutual conditioning happens at inference. The new k_emb_* tables
are the only extra parameters; they are zero-initialised so a warm-start
from an A.2 ckpt behaves identically at k_m = k_c = K (fully masked).
"""

from __future__ import annotations

import argparse
import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from cp_transformer_m2c_moe import (
    RoFormerSymbolicTransformer, FramedDataset, TRAIN_LENGTH, MAX_STEPS,
)
from cp_transformer_m2c_duet_block import M2CDuetBlockAttn, normalize_T_query
from cp_transformer_m2c_jointattn import _rope_freqs
from tasks import get_task, TASKS, MELCHORD_TAG
from preprocess_large_midi_dataset import DURATION_TEMPLATES


# --- held-note tokens (hold_tokens, 2026-10-21) -------------------------
# A frame lists only note ONSETS, so a chord held for a bar shows up in
# one frame and the following frames are empty: the partner's draft
# token says "nothing new" on most frames of a leaderless decode. With
# hold_tokens=H each frame of each stream is prefixed with up to H
# "held" notes -- the pitches still sounding from an earlier onset, the
# lowest first -- so every frame states what is sounding. A held note
# is (stream program, HOLD_BASE + pitch): the pitch-duration slot at the
# duration index one past the last template (24), ids 3200..3327, which
# the vocabulary already reserves (n_normal_tokens = 24*128 + 256) and
# no data uses. Held notes are a deterministic function of the earlier
# frames, so they are never scored and never sampled: training adds them
# on the fly from the .pt onsets (no new dataset), the decode forces
# them as each frame's prefix, and the midi writer skips them (duration
# index 24 is past DURATION_TEMPLATES).
HOLD_DUR_IDX = len(DURATION_TEMPLATES)                    # 24
HOLD_BASE = (HOLD_DUR_IDX + 1) * 128                      # 3200
_DUR_FRAMES = torch.as_tensor(DURATION_TEMPLATES, dtype=torch.long)


def is_held_token(tok):
    return (tok >= HOLD_BASE) & (tok < HOLD_BASE + 128)


def held_pair_mask(frames):
    """[..., S] tokens -> bool mask of the held pairs (program + pitch)."""
    m = torch.zeros_like(frames, dtype=torch.bool)
    hp = is_held_token(frames[..., 1::2])
    m[..., 1::2] = hp
    m[..., 0::2] = hp
    return m


def onset_notes(frames, pad_token):
    """[..., S] tokens -> (is_note, program, pitch, duration in frames),
    each [..., S/2], for the onset notes (held notes excluded)."""
    prog, pd = frames[..., 0::2], frames[..., 1::2]
    is_note = (prog < 128) & (pd >= 128) & (pd < HOLD_BASE) & (pd != pad_token)
    pitch = pd % 128
    dur_idx = (pd // 128 - 1).clamp(0, HOLD_DUR_IDX - 1)
    dfr = _DUR_FRAMES.to(frames.device)[dur_idx]
    return is_note, prog, pitch, dfr


def pack_held_frames(held, prog, onset, max_held, tokenizer):
    """Build frames with their held notes in front.

    held   [N, 128] bool  pitches sounding from an earlier onset
    prog   [N] long       the stream's program for the held pairs
    onset  [N, S] tokens  the onset frame (notes, then EOS / pad)
    -> [N, 2*max_held + S]: held pairs (lowest pitches, at most
    max_held), the onset notes, an EOS pair if there is room, pad.
    """
    N, S = onset.shape
    pad, eos = tokenizer.pad_token, tokenizer.eos_token
    dev = onset.device
    pitch_idx = torch.arange(128, device=dev).expand(N, 128)
    key = torch.where(held, pitch_idx, torch.full_like(pitch_idx, 1000))
    low = key.sort(dim=-1).values[:, :max_held]            # [N, Hm]
    h_ok = low < 128
    h_pairs = torch.stack([
        torch.where(h_ok, prog.view(N, 1).expand(N, max_held), torch.full_like(low, pad)),
        torch.where(h_ok, HOLD_BASE + low.clamp(max=127), torch.full_like(low, pad)),
    ], dim=-1)                                             # [N, Hm, 2]
    o_pairs = onset.view(N, S // 2, 2)
    o_ok = (o_pairs[..., 0] < 128) & (o_pairs[..., 1] != pad)
    o_pairs = torch.where(o_ok.unsqueeze(-1), o_pairs, torch.full_like(o_pairs, pad))
    eos_pair = torch.tensor([eos, pad], device=dev).view(1, 1, 2).expand(N, 1, 2)
    pairs = torch.cat([h_pairs, o_pairs, eos_pair], dim=1)  # [N, Hm+S/2+1, 2]
    ok = torch.cat([h_ok, o_ok, torch.ones(N, 1, dtype=torch.bool, device=dev)], dim=1)
    n = pairs.shape[1]
    order = (~ok).long() * n + torch.arange(n, device=dev)  # valid first, stable
    idx = order.argsort(dim=1)[:, :max_held + S // 2]
    out = pairs.gather(1, idx.unsqueeze(-1).expand(-1, -1, 2))
    out_ok = ok.gather(1, idx)
    out = torch.where(out_ok.unsqueeze(-1), out, torch.full_like(out, pad))
    return out.reshape(N, 2 * max_held + S)


def stream_program(frames, pad_token):
    """[B, T, S] -> [B] the most common onset program per item (0 if none)."""
    is_note, prog, _, _ = onset_notes(frames, pad_token)
    B = frames.shape[0]
    counts = torch.zeros(B, 128, device=frames.device)
    p = torch.where(is_note, prog, torch.zeros_like(prog)).reshape(B, -1)
    counts.scatter_add_(1, p, is_note.reshape(B, -1).float())
    return counts.argmax(-1)


def add_held_tokens(x, max_held, tokenizer):
    """[B, T, S] onset frames -> [B, T, 2*max_held + S] with held notes.

    A note is held at frame u when it started at s < u < s + duration.
    """
    B, T, S = x.shape
    pad = tokenizer.pad_token
    is_note, _, pitch, dfr = onset_notes(x, pad)            # [B, T, P]
    P = is_note.shape[-1]
    t = torch.arange(T, device=x.device).view(1, T, 1).expand(B, T, P)
    start = (t + 1).clamp(max=T)
    end = (t + dfr).clamp(max=T)
    live = is_note & (end > start)
    b = torch.arange(B, device=x.device).view(B, 1, 1).expand(B, T, P)
    diff = torch.zeros(B * (T + 1) * 128, device=x.device)
    w = live.float().reshape(-1)
    base = (b * (T + 1)).reshape(-1)
    pt = pitch.reshape(-1)
    diff.scatter_add_(0, (base + start.reshape(-1)) * 128 + pt, w)
    diff.scatter_add_(0, (base + end.reshape(-1)) * 128 + pt, -w)
    held = diff.view(B, T + 1, 128)[:, :T].cumsum(dim=1) > 0.5   # [B, T, 128]
    prog = stream_program(x, pad).view(B, 1).expand(B, T)
    out = pack_held_frames(held.reshape(B * T, 128), prog.reshape(B * T),
                           x.reshape(B * T, S), max_held, tokenizer)
    return out.view(B, T, -1)



# --- joint frame (joint_frame, 2026-10-21) ------------------------------
# The two streams keep their own global rows, but frame t of BOTH is
# produced by one local decoder pass: the input is [h_m, h_c, notes...]
# where h_m / h_c are the two streams' rows for frame t (each sees both
# streams through t-1, so neither stream leads), and the notes are the
# union of the two frames, each pair carrying its stream's program and
# token type. That is how the pretrained local decoder saw music -- one
# merged frame -- so the within-frame harmony it learned is reused
# instead of relearned through the cross-stream gates. Orders:
#   's1'     the corpus sort (velocity, program, pitch, duration), the
#            exact order the backbone and S1 trained on
#   'random' a fresh permutation per frame (any-order)
#   'masked' (2026-10-21) no order at all: see MASKED JOINT FRAME below
JF_ORDERS = {'s1': 1, 'random': 2, 'masked': 3}


# --- masked joint frame (joint_frame='masked', 2026-10-21) -------------
# The same [h_m, h_c, frame] head, but the frame is a FIXED grid of 2P
# note slots -- P per stream, the stream's notes lowest pitch first (the
# corpus order within one program), then EOS slots meaning "no note" --
# and it is decoded by masked prediction, not left to right: the local
# decoder attends both ways, a [MASK] embedding stands in for the
# unknown slots, and every masked slot is predicted at once. Slot i is
# two tokens, (stream program, pitch-duration or EOS); only the second
# is ever masked or scored. Training masks a uniform 1..2P of the slots
# per frame. The decode starts all masked and unmasks over
# A3_MASK_STEPS rounds, most confident first (MaskGIT), so the order is
# chosen per frame by the model across both streams: no stream is ever
# sampled first by construction, and several notes land per round.


def merge_masked_frames(tok_m, tok_c, progs, tokenizer):
    """[B, T, S] x2 (program, pitch-dur pairs) -> the masked joint
    grid (joint [B, T, 2S], types [B, T, 2S]): P slots per stream, each
    (program, pitch-dur), notes lowest first, EOS for an empty slot."""
    B, T, S = tok_m.shape
    P = S // 2
    pad, eos = tokenizer.pad_token, tokenizer.eos_token
    dev = tok_m.device
    grids, types = [], []
    for st, tok in enumerate((tok_m, tok_c)):
        pr, pd = tok[..., 0::2], tok[..., 1::2]
        is_note = (pr != pad) & (pr != eos) & (pd != pad) & (pd >= 128)
        key = torch.where(is_note, (pd % 128) * 64 + pd // 128,
                          torch.full_like(pd, 1 << 30))
        idx = key.argsort(dim=-1, stable=True)
        pd = pd.gather(-1, idx)
        ok = is_note.gather(-1, idx)
        pd = torch.where(ok, pd, torch.full_like(pd, eos))
        prog = torch.full_like(pd, int(progs[st]))
        grids.append(torch.stack([prog, pd], dim=-1).view(B, T, S))
        types.append(torch.full((B, T, S), st, dtype=torch.long, device=dev))
    return torch.cat(grids, dim=-1), torch.cat(types, dim=-1)


def split_masked_frame(joint, S, tokenizer):
    """[N, 2S] masked grid -> (mel [N, S], chord [N, S]) in the frame
    format: the stream's notes in slot order, EOS pair, pad."""
    N = joint.shape[0]
    P = S // 2
    pad, eos = tokenizer.pad_token, tokenizer.eos_token
    out = []
    for st in (0, 1):
        g = joint[:, st * S:(st + 1) * S].view(N, P, 2)
        note = g[..., 1] != eos
        idx = (~note).long().argsort(dim=-1, stable=True)   # notes first
        g = g.gather(1, idx.unsqueeze(-1).expand(-1, -1, 2))
        n = note.sum(-1)
        frame = torch.full((N, P, 2), pad, dtype=joint.dtype, device=joint.device)
        pos = torch.arange(P, device=joint.device).view(1, P)
        keep = pos < n.view(N, 1)
        frame = torch.where(keep.unsqueeze(-1), g, frame)
        rows = torch.nonzero(n < P).squeeze(-1)
        frame[rows, n[rows], 0] = eos
        out.append(frame.reshape(N, S))
    return out[0], out[1]


def merge_joint_frames(raw_m, raw_c, tok_m, tok_c, order, tokenizer):
    """Merge two streams' frames into one joint frame.

    raw_*  [B, T, 4P] the .pt tuples (program, pitch, duration, velocity)
    tok_*  [B, T, 2P] the same frames after preprocess (program, pitch-dur)
    -> (joint [B, T, 4P] tokens, types [B, T, 4P] 0 = melody, 1 = chord;
       the EOS pair and padding are type 0). Notes first in `order`, then
       an EOS pair if fewer than 2P notes, then pad.
    """
    B, T, S = tok_m.shape
    P = S // 2
    pad, eos = tokenizer.pad_token, tokenizer.eos_token
    dev = tok_m.device
    pairs = torch.cat([tok_m.view(B, T, P, 2), tok_c.view(B, T, P, 2)], dim=2)
    stream = torch.cat([torch.zeros(P, dtype=torch.long, device=dev),
                        torch.ones(P, dtype=torch.long, device=dev)])
    stream = stream.view(1, 1, 2 * P).expand(B, T, 2 * P)
    prog = pairs[..., 0]
    is_note = (prog != pad) & (prog != eos) & (pairs[..., 1] != pad)
    if order == 'random':
        key = torch.rand(B, T, 2 * P, device=dev)
    elif order == 's1':
        raw = torch.cat([raw_m.long().view(B, T, P, 4),
                         raw_c.long().view(B, T, P, 4)], dim=2)
        # lexsort((dur, pitch, prog, vel)) in preprocess_large_midi_dataset
        key = (((raw[..., 3] * 256 + raw[..., 0]) * 256 + raw[..., 1]) * 256
               + raw[..., 2]).double()
    else:
        raise ValueError(f'joint_frame order {order!r}')
    key = torch.where(is_note, key, torch.full_like(key, float('inf')))
    idx = key.argsort(dim=-1, stable=True)
    pairs = pairs.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, 2))
    stream = stream.gather(2, idx)
    n = is_note.sum(-1, keepdim=True)                       # [B, T, 1]
    pos = torch.arange(2 * P, device=dev).view(1, 1, -1)
    note_here = pos < n
    eos_here = pos == n
    filler = torch.full_like(pairs[..., 0], pad)
    tok0 = torch.where(note_here, pairs[..., 0],
                       torch.where(eos_here, torch.full_like(filler, eos), filler))
    tok1 = torch.where(note_here, pairs[..., 1], filler)
    joint = torch.stack([tok0, tok1], dim=-1).view(B, T, 4 * P)
    typ = torch.where(note_here, stream, torch.zeros_like(stream))
    types = typ.unsqueeze(-1).expand(-1, -1, -1, 2).reshape(B, T, 4 * P)
    return joint, types


def split_joint_frame(joint, types, S, tokenizer):
    """Inverse of merge_joint_frames for one batch of frames.

    joint, types [N, L] -> (mel [N, S], chord [N, S]): each stream's notes
    in their joint order, at most S/2 (extra notes are dropped), then an
    EOS pair if there is room, then pad.
    """
    N, L = joint.shape
    P = S // 2
    pad, eos = tokenizer.pad_token, tokenizer.eos_token
    pairs = joint.view(N, L // 2, 2)
    ptype = types.view(N, L // 2, 2)[..., 0]
    prog = pairs[..., 0]
    # notes before the frame's EOS only
    after = (prog == eos).long().cumsum(-1) > 0
    is_note = (prog != pad) & (prog != eos) & (pairs[..., 1] != pad) & ~after
    out = []
    for s in (0, 1):
        sel = is_note & (ptype == s)
        rank = sel.long().cumsum(-1) - 1                    # slot in the stream
        keep = sel & (rank < P)
        frame = torch.full((N, P + 1, 2), pad, dtype=joint.dtype, device=joint.device)
        slot = torch.where(keep, rank, torch.full_like(rank, P))   # P = dump
        frame.scatter_(1, slot.unsqueeze(-1).expand(-1, -1, 2),
                       torch.where(keep.unsqueeze(-1), pairs, torch.full_like(pairs, pad)))
        frame = frame[:, :P]
        cnt = keep.sum(-1)                                  # [N]
        has_room = cnt < P
        rows = torch.nonzero(has_room).squeeze(-1)
        frame[rows, cnt[rows], 0] = eos
        frame[rows, cnt[rows], 1] = pad
        out.append(frame.reshape(N, S))
    return out[0], out[1]



def drop_upcycle_experts(net, ratio, seed=0):
    """Drop-Upcycling (2026-11-25): the experts are copies of one
    pretrained FFN, so they start identical and only routing noise can
    make them differ. In every expert of every global layer, re-draw a
    random `ratio` of the d_ff neurons -- fc1 rows (+ bias) and fc2
    columns, a different subset per expert -- from a normal with the
    pretrained matrix's mean and std. Warm start only."""
    if not 0.0 < ratio < 1.0:
        raise ValueError('moe_drop_upcycle must be in (0, 1)')
    g = torch.Generator().manual_seed(int(seed) + 7919)
    n_done = 0
    with torch.no_grad():
        for li, layer in enumerate(getattr(net, 'global_layers', [])):
            ffn = getattr(layer, 'ffn', None)
            if ffn is None or not hasattr(ffn, 'fc1'):
                if getattr(ffn, 'expert_lora_rank', 0):
                    raise ValueError('moe_drop_upcycle needs full-copy experts')
                continue
            for e in range(len(ffn.fc1)):
                w1, b1, w2 = ffn.fc1[e].weight, ffn.fc1[e].bias, ffn.fc2[e].weight
                d_ff = w1.shape[0]
                k = max(1, int(round(ratio * d_ff)))
                idx = torch.randperm(d_ff, generator=g)[:k].to(w1.device)

                def _draw(ref, shape):
                    r = ref.float()
                    return (torch.randn(shape, generator=g) * r.std() + r.mean()).to(ref)

                w1[idx] = _draw(w1, (k, w1.shape[1]))
                if b1 is not None:
                    b1[idx] = _draw(b1, (k,))
                w2[:, idx] = _draw(w2, (w2.shape[0], k))
                n_done += 1
    print(f'[init] drop-upcycling: re-drew {ratio:.0%} of the neurons in '
          f'{n_done} experts')


class StreamLayerNorm(nn.Module):
    """One LayerNorm per stream over the interleaved global sequence.

    The duet's global layers run on [m_0, c_0, m_1, c_1, ..., slot_m,
    slot_c, ...]: every even position is the melody stream and every odd
    one the chord stream (the clean length is even, so the query slots
    keep the parity). ln_m normalises the even positions, ln_c the odd
    ones. Built from the layer's original LayerNorm, so both start equal
    to it; the two-backbone init then overwrites each with its expert's.
    """

    def __init__(self, ln):
        super().__init__()
        self.ln_m = copy.deepcopy(ln)
        self.ln_c = copy.deepcopy(ln)

    def forward(self, h):
        out = torch.empty_like(h)
        out[:, 0::2] = self.ln_m(h[:, 0::2])
        out[:, 1::2] = self.ln_c(h[:, 1::2])
        return out


class M2CDuetBlockDiffusion(M2CDuetBlockAttn):
    """DuetBlock with discrete-diffusion training at the query slots.

    See module docstring. Only forward() and loss() are overridden; the
    layer stack, gates, mask construction, AR loss, and inference-time
    shape are inherited unchanged.
    """

    def __init__(self, *args, diffusion_K=4, slot_rope_aligned=True,
                 time_rope_aligned=False, self_cond_prob=0.5,
                 token_level_mask=False, mask_revealed_query_loss=False,
                 query_pairs=1, decoy_corruption=False,
                 decoy_mask_residual=0.25, decoy_lag_bins=None,
                 query_block=1, slot_sees_prev_frame=False,
                 moe_aux_clean_only=False, cond_slot_prob=0.0,
                 agree_head=False, agree_decoy_prob=0.5,
                 agree_loss_weight=0.3, sc_ar_frac=0.0,
                 sc_draft_temp=0.0, sc_k_consistent=False,
                 sym_k=False, mask_k_prob=None, sc_val=False,
                 sc_ar_free_run=False, stale_draft_every=0,
                 draft_k0=False, residual_refine=False, hold_tokens=0,
                 query_onset_weight=0.0, joint_frame='',
                 partner_drop_prob=0.0, jm_edit_prob=0.0,
                 jm_edit_weight=1.0, jm_separable=False, jm_diffusion=False,
                 jm_t_min=0.0, jm_t_max=1.0, global_joint_attn=False,
                 ema_decay=0.0, moe_z_loss_weight=0.0, no_query=False,
                 dual_local=False, stream_ln=False, freeze_local=False,
                 bridge_warmup_steps=0, backbone_lr_mult=1.0,
                 shared_experts=0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.diffusion_K = int(diffusion_K)
        # --- stale-snapshot drafts ---------------------------------------
        # stale_draft_every=N > 0 draws the self-conditioning drafts from
        # a FROZEN copy of this model, refreshed from the live weights
        # every N optimizer steps, instead of from the live weights. The
        # slots then learn to revise what an older version of the model
        # would have written, so they never co-adapt to drafts that move
        # with every update. No drafting happens before the first
        # refresh (step N): until then the slots follow the ordinary
        # k schedule. The copy is kept out of the module tree (not in
        # state_dict, the optimizer or DDP); a resumed run takes a fresh
        # snapshot at its first step, so for up to N steps after a resume
        # the drafts come from the resumed weights rather than the copy
        # the interrupted run held.
        self.stale_draft_every = int(stale_draft_every)
        self.register_buffer('stale_draft_every_flag',
                             torch.tensor(self.stale_draft_every,
                                          dtype=torch.long))
        # --- conditional slots (A.3c) ------------------------------------
        # With probability cond_slot_prob per (item, pair) the two slots
        # are drawn in the commit-then-condition regime: one slot (leader,
        # uniform) COMMITTED at k=0 with its ground-truth frame, the other
        # fully MASKED at k=K. Otherwise the historical independent
        # uniform draw over {0..K}^2. Motivation (E1 merged table, job
        # 217818; probe 206671): under the uniform draw a slot predicts
        # frame t with its partner masked half the time and learns the
        # MARGINAL of its stream; refinement then commits generic drafts
        # and the two streams end up less coupled than any baseline
        # (coupling 0.053 vs reference 0.088). The ctc regime trains
        # the CONDITIONAL p(follower_t | history, leader_t) directly and
        # never asks for a both-masked prediction; decode with
        # A3_SCHEDULE=ctc_* to use it. 0 = off (A.3 unchanged).
        self.cond_slot_prob = float(cond_slot_prob)
        # --- A.11: partner-agreement discrimination head ------------------
        # ELECTRA's finding is that a plausible-but-wrong replacement pays
        # off as a DETECTION target, not as a reconstruction target (D3PM
        # ran the reconstruction comparison and the absorbing mask won;
        # A.7 repeated it here and lost). The audio-visual
        # synchronisation literature builds exactly A.7's negatives, the
        # same signal offset in time, and uses them for detection too.
        # So: inside the conditional-slot regime, where a leader is
        # committed and a follower is masked, replace the LEADER's frame
        # by the same stream's frame at a calibrated lag for a share of
        # the pairs, and ask a linear head on the FOLLOWER's slot row
        # whether the partner it just read was genuine. The follower's
        # reconstruction loss is dropped on those items, so the model is
        # never taught to ignore a clashing partner -- ELECTRA's split of
        # corrupted input into detection only.
        #
        # Nothing else moves: the corruption schedule is untouched (A.7's
        # failure was starving the mask), the sequence length is
        # untouched (A.9's failure was swamping the balance statistics),
        # and the decode path is unchanged -- the head is a training-time
        # objective that shapes the representation and is never called at
        # inference. The quantity it trains is the one `harmonic_coupling`
        # scores: can this stream tell its true partner from the same
        # partner a couple of bars away.
        self.register_buffer(
            'agree_head_flag',
            torch.tensor(1 if agree_head else 0, dtype=torch.long))
        self.agree_decoy_prob = float(agree_decoy_prob)
        self.agree_loss_weight = float(agree_loss_weight)
        self.agree_proj = (nn.Linear(self.hidden_size, 2)
                           if agree_head else None)
        self._agree_lag_m = self._agree_lag_c = None
        self._last_slot_h = None
        # --- A.12: self-conditioning drafts from the AR CONTENT HEAD ------
        # Exposure gap found 2026-09-11. Self-conditioning already trains
        # the slots on the model's own drafts rather than ground truth,
        # but it draws those drafts from the QUERY logits of a
        # fully-masked probe forward. Both decodes seed from the other
        # head: the refinement loop's round-K seed and the commit
        # decode's committed leader are both `local_sampling` on the
        # CLEAN AR rows. So the first draft a slot ever sees at inference
        # comes from a head whose output the slots were never trained on.
        # sc_ar_frac is the share of self-conditioned items whose draft
        # is taken from the AR rows instead, closing that gap.
        #
        self.register_buffer(
            'sc_ar_frac_flag',
            torch.tensor(float(sc_ar_frac), dtype=torch.float32))
        self.sc_ar_frac = float(sc_ar_frac)
        # --- sc_ar_free_run (2026-09-19): the AR-head draft is produced
        # the way the DECODE produces it. Without it the draft is a
        # per-position sample from the TEACHER-FORCED AR logits: each
        # sub-token is drawn given the ground-truth prefix of its frame,
        # so the draft keeps the true frame's note count, EOS position
        # and program tokens and its errors never compound, and no
        # validity mask is applied. The decode instead runs
        # local_sampling free-running from the content hidden state, so
        # the harmonizers meet drafts with their own structure. With the
        # flag the probe calls local_sampling itself. Travels in the
        # ckpt as a buffer (informational).
        self.sc_ar_free_run = bool(sc_ar_free_run)
        self.register_buffer('sc_ar_free_run_flag',
                             torch.tensor(int(self.sc_ar_free_run),
                                          dtype=torch.long))
        # --- what the k tag means (A.12) ---------------------------------
        # The decode's slot is one of exactly three things (_build_slot in
        # the inference module): the mask embedding tagged k=K (round K,
        # no estimate yet), a COMPLETE previous-round frame tagged k=r for
        # every r<K, or a complete committed frame tagged k=0. An
        # intermediate k at inference therefore always means "a whole
        # draft from one round ago" -- never a partially corrupted frame.
        #
        # Training's frame-level slot means something else: the k tag
        # rides a Bernoulli coin at rate k/K over {all-mask, all-truth}.
        # The self-conditioning override writes into the truth branch and
        # the coin then runs ON TOP of it, so with k drawn uniformly half
        # of all self-conditioned slots discard their draft and show the
        # mask embedding instead (and at k=K, all of them do). The
        # intermediate k tags are thus trained on a slot distribution the
        # decode never produces, and the draft budget is halved.
        #
        # sc_k_consistent makes the training slot mean what the decode
        # means: for a self-conditioned item the coin is replaced by
        # is_masked = (k == K), so k=K is the mask endpoint and every
        # k<K carries the whole draft, tagged with its round. Positions
        # are still scored -- a drafted slot is never `revealed` (see
        # _query_loss_keep_mask) -- so the task stays revision, not copy.
        self.register_buffer(
            'sc_k_consistent_flag',
            torch.tensor(1 if sc_k_consistent else 0, dtype=torch.long))
        self.sc_k_consistent = bool(sc_k_consistent)
        # Draft SHARPNESS. The probe's argmax is a lower-entropy frame
        # than anything the decode commits (the paper decode samples at
        # temperature 1.0, top-p 1.0), so argmax drafts train the slots on
        # cleaner input than they will ever see. sc_draft_temp > 0 samples
        # the draft at that temperature instead; 0.0 keeps the argmax, so
        # every pre-A.12 run reproduces exactly.
        self.register_buffer(
            'sc_draft_temp_flag',
            torch.tensor(float(sc_draft_temp), dtype=torch.float32))
        self.sc_draft_temp = float(sc_draft_temp)
        # Tie k_c to k_m so both slots always sit at the SAME level --
        # the states the symmetric parallel decode visits. Mutually
        # exclusive with cond_slot_prob, which exists to manufacture the
        # opposite (one committed, one masked).
        if sym_k and cond_slot_prob > 0:
            raise ValueError(
                'sym_k and cond_slot_prob are mutually exclusive: sym_k '
                'puts both slots at one level (the parallel decode), '
                'cond_slot_prob splits them into leader/follower (the '
                'commit-then-condition decode).')
        self.register_buffer(
            'sym_k_flag', torch.tensor(1 if sym_k else 0, dtype=torch.long))
        self.sym_k = bool(sym_k)
        # --- dropping the mask state (A.12) ------------------------------
        # Once every slot carries a model draft, k is not a corruption
        # level: the draft is not a corruption of the target, it is a
        # different object. All k still picks is mask-vs-draft, and the
        # mask embedding is a distinct learned vector, so the tag is
        # redundant with the content it labels.
        #
        # The masked half is also DEAD at decode. The seed round reads
        # its prediction off the clean AR rows, and clean rows never
        # attend the slots (audited), so whatever sits in a slot during
        # that forward cannot reach the output. The only slot state the
        # decode's output depends on is "both slots hold drafts".
        #
        # mask_k_prob=0 removes the mask draw from training entirely.
        # diffusion_K must still be >= 1: the decode indexes k_emb by
        # the round number, so a one-round parallel decode needs
        # k_emb(1) to EXIST for the (inert) seed round even though
        # nothing trains it. K=0 would size k_emb to one entry and the
        # decode would index out of range.
        if mask_k_prob is not None and not 0.0 <= float(mask_k_prob) <= 1.0:
            raise ValueError(f'mask_k_prob must be in [0, 1], '
                             f'got {mask_k_prob}')
        if mask_k_prob is not None and sc_k_consistent:
            raise ValueError(
                'mask_k_prob and sc_k_consistent both decide when a slot '
                'is masked; set one. (At K=1 sc_k_consistent is a no-op '
                'anyway -- k=0 never masks, k=K always does.)')
        self.mask_k_prob = (None if mask_k_prob is None
                            else float(mask_k_prob))
        self.register_buffer(
            'mask_k_prob_flag',
            torch.tensor(-1.0 if mask_k_prob is None else float(mask_k_prob),
                         dtype=torch.float32))
        # Validation normally pins k=K, i.e. the masked state. With the
        # mask state untrained that measures the model on a task it
        # never learned, so val_loss stops being a selection signal.
        # sc_val instead presents validation the DRAFT state -- the
        # probe runs in eval too, every slot is drafted, k is pinned to
        # 0 -- so val_loss measures the revision task the decode runs.
        # Drafts are taken at argmax regardless of sc_draft_temp, so the
        # number stays deterministic across epochs.
        self.register_buffer(
            'sc_val_flag', torch.tensor(1 if sc_val else 0, dtype=torch.long))
        self.sc_val = bool(sc_val)
        # draft_k0 (2026-10-20): train every query pair in the state the
        # leaderless joint decode (A3_SCHEDULE=joint) reads its output
        # from -- both slots hold a draft, both tagged k=0, each slot
        # predicts its own stream's true frame. The k draw is pinned to
        # 0 for both slots, so the Bernoulli coin never masks; with
        # self_cond_prob 1 every slot then carries the probe's draft
        # (sc_ar_frac / sc_ar_free_run / sc_draft_temp choose how it is
        # drawn), and a drafted slot is never `revealed`, so both slots
        # are scored. Pair with sc_val so validation measures the same
        # state.
        if draft_k0 and cond_slot_prob > 0:
            raise ValueError('draft_k0 pins both slots at k=0; '
                             'cond_slot_prob would override it.')
        self.draft_k0 = bool(draft_k0)
        self.register_buffer(
            'draft_k0_flag', torch.tensor(int(self.draft_k0), dtype=torch.long))
        if agree_head and cond_slot_prob <= 0:
            raise ValueError(
                'agree_head needs cond_slot_prob > 0: the head is defined '
                'on the committed-leader / masked-follower pairs only.')
        self.register_buffer(
            'cond_slot_prob_flag',
            torch.tensor(self.cond_slot_prob, dtype=torch.float32),
        )
        # --- A.7: lag-graded DECOY corruption -------------------------
        # The corruption states the refinement loop actually visits are
        # COMPLETE frames that fail to match their partner (every draft
        # comes out of the AR chain fluent and self-contained; what is
        # missing is coordination) -- not frames with notes missing.
        # A.7 therefore corrupts a slot by replacing its frame with the
        # SAME stream's frame from t +- lag(k) in the training window:
        # k=0 is the true frame; k=1..K-1 draw the lag from bins of
        # rising width (calibrated so k is equally spaced in MEASURED
        # harmonic decoherence -- see calibrate_decoy_lag.py); k=K
        # draws a uniform lag over the window, plus a residual
        # probability of the plain mask embedding so the no-information
        # endpoint stays trained (seedless decode; A.2 warm-start
        # compat). Every corrupted state is a real, musically
        # self-contained frame; what k grades is how UNRECONCILED it is
        # with the partner at this instant. The query target stays the
        # true frame, so the trained operation at every k is revision
        # toward coordination -- exactly the decode loop's job.
        # TRAINING-ONLY branch: validation (and any eval-mode forward)
        # falls through to the frame-level mask path, whose k=K
        # fully-masked pin keeps val_loss computed identically across
        # A.3/A.4/A.5/A.6/A.7.
        self.register_buffer(
            'decoy_corruption_flag',
            torch.tensor(1 if decoy_corruption else 0, dtype=torch.long),
        )
        self.decoy_mask_residual = float(decoy_mask_residual)
        if decoy_lag_bins is None:
            # CALIBRATED defaults for K=4 (calibrate_decoy_lag on the
            # 876 usable POP909 train songs, job 202343, curve in
            # results/decoy_lag_curve.csv): lags where measured
            # decoherence crosses 0.25 / 0.50 / 0.75 of the span
            # cov(0)=0.654 -> floor 0.467. Agreement decays FAST --
            # half the span is gone within one bar.
            decoy_lag_bins = [(1, 2), (3, 11), (12, 19)]
        self.decoy_lag_bins = [tuple(int(v) for v in b)
                               for b in decoy_lag_bins]
        if decoy_corruption:
            if len(self.decoy_lag_bins) != self.diffusion_K - 1:
                raise ValueError(
                    f'decoy_lag_bins needs exactly K-1='
                    f'{self.diffusion_K - 1} (lo, hi) pairs for '
                    f'k=1..K-1 (k=0 is the true frame, k=K is a '
                    f'uniform lag), got {self.decoy_lag_bins}')
            if token_level_mask:
                raise ValueError('decoy_corruption and token_level_mask '
                                 'are mutually exclusive corruption '
                                 'kernels')
            if mask_revealed_query_loss:
                raise ValueError(
                    'decoy_corruption requires the full-frame query '
                    'loss: corrupted content is a WRONG frame, so '
                    'scoring every position is where the revision '
                    'signal lives (the keep-mask rationale does not '
                    'apply)')
        # --- A.4: token-level masking inside the frame ----------------
        # Restores genuinely graded corruption: at commitment level k,
        # each TOKEN of the target frame is masked independently with
        # prob k/K and the local encoder embeds the partially-masked
        # frame -- intermediate k become real intermediate states
        # ("chord root known, upper voices open") instead of a biased
        # coin between fully-masked and fully-clean. Endpoints preserved
        # exactly: an all-masked draw falls back to mask_*_emb and k=0
        # is the clean frame, so a warm start from an A.2/A.3 ckpt keeps
        # its trained behaviour at both ends of the trajectory.
        # The MASK id needs NO vocab change: with_velocity=False pads
        # the program range to 256 with only 128 real programs and caps
        # pitch-dur ids at 128*25-1 = 3199, so ids 3200..3327 are
        # unreachable in real data AND excluded by local_sampling's
        # valid-token masks. We take the last one.
        self.register_buffer(
            'token_level_mask_flag',
            torch.tensor(1 if token_level_mask else 0, dtype=torch.long),
        )
        if token_level_mask:
            if self.tokenizer.with_velocity:
                raise ValueError(
                    'token_level_mask needs a free token id, and the '
                    'with_velocity vocabulary has none (128 instruments '
                    'x 16 velocities fills the padded range).'
                )
            self.frame_mask_token = self.tokenizer.n_normal_tokens - 1
        # A.4 FIX 1 (see the FAILURE ANALYSIS note below): the MASK id's
        # embedding row must not start as an untrained random vector.
        # Set once, AFTER weights load (on_train_start) -- doing it here
        # would be overwritten by the warm-start state_dict, which
        # carries the whole local_embedding table.
        self.register_buffer(
            'frame_mask_row_init_flag',
            torch.tensor(0, dtype=torch.long),
        )
        # Score the query loss only where the slot did NOT hand the
        # model its own target -- see _query_loss_keep_mask. Stored as a
        # buffer so the objective a checkpoint was trained under travels
        # inside it. NOTE: validation pins k=K, where nothing is
        # revealed and the keep mask degenerates to the non-pad mask,
        # so val_loss stays computed identically across the flag --
        # only the TRAINING objective differs.
        self.register_buffer(
            'mask_revealed_query_loss_flag',
            torch.tensor(1 if mask_revealed_query_loss else 0,
                         dtype=torch.long),
        )
        # Per-modality commitment-level embeddings (the diffusion
        # "timestep" analogue -- see the TERMINOLOGY note in the module
        # docstring), indexed by k in {0, ..., K}. Zero-init: a
        # warmstart from an A.2 ckpt then reproduces parent behaviour
        # at k = K (fully masked) on step 0.
        self.k_emb_m = nn.Embedding(self.diffusion_K + 1, self.hidden_size)
        self.k_emb_c = nn.Embedding(self.diffusion_K + 1, self.hidden_size)
        with torch.no_grad():
            self.k_emb_m.weight.zero_()
            self.k_emb_c.weight.zero_()

        # residual_refine (2026-10-21): a query slot's output is its
        # stream's AR context for the same frame (clean row 2t / 2t+1,
        # which sees both streams through t-1) plus a correction read
        # off the slot, h = h_ar + res_proj(h_slot). res_proj is zero-
        # initialised, so at step 0 every slot predicts exactly what its
        # AR head does and the leaderless refine starts at AR-heads-only
        # quality; it moves away only where the slot's view of the
        # partner's draft lowers the loss. The projections are the flag
        # (load_model detects them); the buffer records it for the logs.
        self.residual_refine = bool(residual_refine)
        if self.residual_refine:
            self.res_proj_m = nn.Linear(self.hidden_size, self.hidden_size)
            self.res_proj_c = nn.Linear(self.hidden_size, self.hidden_size)
            with torch.no_grad():
                for lin in (self.res_proj_m, self.res_proj_c):
                    lin.weight.zero_()
                    lin.bias.zero_()
        self.register_buffer(
            'residual_refine_flag',
            torch.tensor(int(self.residual_refine), dtype=torch.long))

        # hold_tokens=H (see HOLD_BASE above): up to H held notes in
        # front of every frame of both streams. The buffer carries H into
        # the checkpoint (the decode must build frames the same way);
        # hold_rows_init_flag records the one-time embedding init.
        self.hold_tokens = int(hold_tokens)
        # query_onset_weight=w (2026-10-21): draw the training query
        # frames with weight 1 + w * (share of batch items with an onset
        # in either stream at that frame) instead of uniformly. Most
        # frames are EOS in both streams -- a trivial query target -- so
        # a uniform draw spends most of the refine's gradient there. The
        # frames stay distinct and shared across the batch (T_query
        # defines the attention mask); validation keeps its fixed frame.
        self.query_onset_weight = float(query_onset_weight)
        self.register_buffer(
            'query_onset_weight_flag',
            torch.tensor(self.query_onset_weight, dtype=torch.float32))
        # partner_drop_prob=p (2026-10-21): in training, each batch item
        # loses the other stream with prob p -- every cross-stream gate
        # scaled to 0 in every layer, in all of the step's forwards --
        # so the same weights also learn each stream on its own. The
        # decode contrasts the two (A3_PARTNER_CFG, partner guidance).
        self.partner_drop_prob = float(partner_drop_prob)
        self.register_buffer(
            'partner_drop_prob_flag',
            torch.tensor(self.partner_drop_prob, dtype=torch.float32))
        self._partner_keep = None
        # joint_frame (see JF_ORDERS above): frame t of both streams from
        # one local decoder pass over the merged frame. The flag carries
        # the order into the checkpoint; jf_prog holds the two streams'
        # programs (set from the first training batch), which is how a
        # sampled note is told apart at decode -- they must differ.
        self.joint_frame = joint_frame or ''
        if self.joint_frame and self.joint_frame not in JF_ORDERS:
            raise ValueError(f'joint_frame must be one of {sorted(JF_ORDERS)}')
        self.register_buffer(
            'joint_frame_flag',
            torch.tensor(JF_ORDERS.get(self.joint_frame, 0), dtype=torch.long))
        self.register_buffer(
            'jf_prog', torch.full((2,), -1, dtype=torch.long))
        if self.joint_frame == 'masked':
            # [MASK] for a slot's pitch-duration token; set to the mean
            # real pitch-duration embedding once the warm start has
            # loaded (_init_jm_mask), recorded in jm_mask_init_flag
            self.jm_mask_emb = nn.Parameter(torch.zeros(self.hidden_size))
            self.register_buffer('jm_mask_init_flag', torch.tensor(0, dtype=torch.long))
        self.jm_steps = 4          # decode rounds (A3_MASK_STEPS)
        # jm_edit_prob=p (2026-10-28, self-correcting masked frame): in
        # training, a first no-grad pass fills the masked slots from the
        # model itself, and each masked slot takes that sample with prob
        # p (else stays masked); the second pass is scored on EVERY
        # slot -- fill the masked ones, keep or fix the visible ones --
        # so the visible notes are a mix of real notes and the model's
        # own plausible mistakes it cannot tell apart, and it learns to
        # judge each in context (SUNDAE-style unrolled denoising, inside
        # the frame). jm_edit_weight scales the visible-slot term.
        self.jm_edit_prob = float(jm_edit_prob)
        self.jm_edit_weight = float(jm_edit_weight)
        if self.jm_edit_prob > 0 and self.joint_frame != 'masked':
            raise ValueError('jm_edit_prob needs joint_frame=masked')
        self.register_buffer(
            'jm_edit_prob_flag',
            torch.tensor(self.jm_edit_prob, dtype=torch.float32))
        # jm_separable (2026-10-29, separable masked frame): on the items
        # partner dropout cuts off, the local decoder's attention is also
        # block-diagonal -- melody slots read only [h_m, melody slots],
        # chord slots only [h_c, chord slots] -- so with the global gates
        # at 0 too, each stream writes its frame with no partner at
        # either level. Such a checkpoint runs one stream alone
        # (A3_SOLO=1), its partner guidance contrasts against a pass with
        # no partner anywhere, and it splits into two single-stream
        # models (export_single_stream.py).
        if jm_separable and (self.joint_frame != 'masked' or self.partner_drop_prob <= 0):
            raise ValueError('jm_separable needs joint_frame=masked and partner_drop_prob > 0')
        self.register_buffer(
            'jm_separable_flag', torch.tensor(int(bool(jm_separable)), dtype=torch.long))
        # jm_diffusion (2026-11-25, masked diffusion frame): the masked
        # frame trained as proper absorbing-state discrete diffusion
        # (MDLM / BD3-LM, block = one frame, AR across frames): per frame
        # t ~ U[jm_t_min, jm_t_max] (stratified over the batch), each
        # pitch-duration slot masked with prob t, and the masked slots'
        # CE weighted 1/t over every slot, the NELBO of the linear
        # schedule. Decode: A3_MASK_ORDER=ancestral.
        self.jm_t_min, self.jm_t_max = float(jm_t_min), float(jm_t_max)
        if jm_diffusion and self.joint_frame != 'masked':
            raise ValueError('jm_diffusion needs joint_frame=masked')
        if jm_diffusion and self.jm_edit_prob > 0:
            raise ValueError('jm_diffusion and jm_edit_prob do not combine')
        if not 0.0 <= self.jm_t_min < self.jm_t_max <= 1.0:
            raise ValueError('need 0 <= jm_t_min < jm_t_max <= 1')
        self.register_buffer(
            'jm_diffusion_flag', torch.tensor(int(bool(jm_diffusion)), dtype=torch.long))
        self._jm_t = None          # [B, T] noise level of the last train mask
        # ema_decay (2026-11-25): an exponential moving average of the
        # trainable weights, updated after every optimizer step (warmup
        # min(d, (1+n)/(10+n)) as is standard), used for validation (so
        # best-val selects on the EMA) and saved in the checkpoint as
        # 'ema_state_dict', which the decode loads by default (A3_EMA).
        # Kept outside the module tree: not in state_dict, not in DDP.
        self.ema_decay = float(ema_decay)
        self.__dict__['_ema'] = None
        self.__dict__['_ema_backup'] = None
        # moe_z_loss_weight: router z-loss weight (see SimpleMoEFFN);
        # rides on the aux term, so it needs aux_loss_weight > 0.
        self.moe_z_loss_weight = float(moe_z_loss_weight)
        if self.moe_z_loss_weight > 0:
            if self.aux_loss_weight <= 0:
                raise ValueError('moe_z_loss_weight needs aux_loss_weight > 0')
            for layer in self.global_layers:
                if hasattr(layer.ffn, 'z_coef'):
                    layer.ffn.z_coef = self.moe_z_loss_weight / self.aux_loss_weight
        self.jm_solo = False       # decode each stream alone (A3_SOLO)
        # masked-frame decode knobs, set by the inference script
        # (A3_MASK_ORDER / _REFINE / _REFINE_MODE / _EDIT / _EDIT_MARGIN);
        # these defaults are the plain decode the training drafts use
        self.jm_order = 'conf'     # 'conf' most confident first, 'random'
        self.jm_refine = 0         # extra rounds after the frame is full
        self.jm_refine_mode = 'stream'   # 'stream' | 'conf' | 'edit'
        self.jm_edit = False       # edit visible notes (jm_edit_prob ckpts)
        self.jm_edit_margin = 1.0  # nats the new note must win by
        self.jm_edit_cap = 0       # edits per frame and round, 0 = 2P/4
        self.jm_stats = {'frames': 0, 'edits': 0, 'refined': 0}
        self.register_buffer(
            'hold_tokens_flag', torch.tensor(self.hold_tokens, dtype=torch.long))
        self.register_buffer(
            'hold_rows_init_flag', torch.tensor(0, dtype=torch.long))
        if self.hold_tokens:
            if self.tokenizer.with_velocity:
                raise ValueError('hold_tokens uses the free pitch-duration '
                                 'ids 3200..3327, which with_velocity fills.')

        # --- v1.1 training-scheme flags -------------------------------
        # slot_rope_aligned: apply RoPE to the two query slots at rotary
        # index 2*T_query+2 / 2*T_query+3 -- the phase they naturally
        # occupy at inference (right after the committed pairs of frame
        # T_query) -- instead of their physical end-of-sequence position
        # 2*T_full{, +1}. v1.0 ckpts trained the slots at a CONSTANT
        # phase ~2*T_full, which mismatches inference for every t <
        # T_full and required a zero-padding workaround at decode time.
        # Stored as a buffer so the scheme travels inside the ckpt and
        # inference can auto-detect it (legacy ckpts lack the key).
        self.register_buffer(
            'slot_rope_aligned_flag',
            torch.tensor(1 if slot_rope_aligned else 0, dtype=torch.long),
        )
        # --- v1.2 training-scheme flag --------------------------------
        # time_rope_aligned: rotary index = physical index // 2 for the
        # whole sequence, so m_t and c_t share rotary position t and the
        # SOS pair sits at 0. Musical distance == rotary distance again
        # (the legacy parity scheme DOUBLES every musical distance
        # relative to the single-stream pretrain and pushes a 384-frame
        # sample to rotary 0..767, half of it untrained in the warm
        # start) -- the candidate fix for the duet family's long-term-
        # structure deficit, which A.2 exhibits despite 43k steps and
        # full stream survival. Subsumes v1.1: the slot remap to
        # 2*T_query+2/+3 then halves to T_query+1 for BOTH slots --
        # exactly the rotary phase frame T_query's content occupies in
        # the SOS-shifted clean stream, at any t, so decode needs no
        # padding. Stream identity is carried by content (mask_*_emb,
        # k_emb_*, token types), not position parity. Stored as a buffer
        # so the scheme travels inside the ckpt and inference auto-
        # detects it (legacy ckpts lack the key). Same D.1 scheme as
        # M2CIntraCrossAttn's time_rope_aligned_flag.
        self.register_buffer(
            'time_rope_aligned_flag',
            torch.tensor(1 if time_rope_aligned else 0, dtype=torch.long),
        )
        # self_cond_prob: per-item probability that an UNMASKED slot is
        # fed the model's own (no-grad) prediction of the target frame
        # instead of the ground-truth embedding. Closes the exposure gap
        # between training (gt-or-mask) and inference (self-samples fed
        # back across refinement rounds).
        self.self_cond_prob = float(self_cond_prob)
        # QUERY-PAIR COUNT (Q). How many DISTINCT frames each training
        # forward supervises -- see the note in the module docstring.
        # Training-only: inference always decodes one frame at a time,
        # so Q leaves the parameters, the checkpoint and the decode path
        # untouched, and Q=1 is bit-for-bit the historical behaviour.
        # -1 = EVERY frame 1..T-1 carries a query pair (A.9). Any
        # other value keeps the historical meaning.
        self.query_pairs = -1 if int(query_pairs) < 0 else max(int(query_pairs), 1)
        # --- A.9 / A.3f: the slot sees frame t-1 ----------------------
        # See _build_masks in cp_transformer_m2c_duet_block.py. Travels
        # in the ckpt as a buffer VALUE so load_model restores it;
        # decoding with the other mask is a silent train/decode
        # mismatch (the slot would see one frame more or less context
        # than it was trained with).
        self.slot_sees_prev_frame = bool(slot_sees_prev_frame)
        self.register_buffer(
            'slot_sees_prev_frame_flag',
            torch.tensor(int(self.slot_sees_prev_frame), dtype=torch.long),
        )
        if self.slot_sees_prev_frame:
            for layer in self.global_layers:
                layer.slot_sees_prev_frame = True
        # global_joint_attn (2026-11-25): every global layer attends with
        # ONE softmax over its own stream and the partner (per-stream
        # Q/K/V/O kept, gates unused; see M2CDuetBlockLayer). A buffer
        # VALUE that load_model restores: the gated three-pass layer and
        # the joint one read the same weights in different ways.
        # 1 = joint, 2 = gated joint (the gates bias the partner's keys
        # inside the softmax).
        global_joint_attn = int(global_joint_attn)
        if global_joint_attn not in (0, 1, 2):
            raise ValueError('global_joint_attn must be 0, 1 or 2')
        self.register_buffer('global_joint_attn_flag',
                             torch.tensor(global_joint_attn, dtype=torch.long))
        if global_joint_attn:
            if getattr(self.global_layers[0], 'cross_lora_rank', 0):
                raise ValueError('global_joint_attn does not combine with cross_lora_rank')
            for layer in self.global_layers:
                layer.joint_attn = 'gated' if global_joint_attn == 2 else True
        # --- MoE balance loss over clean tokens only -------------------
        # Training-time only (the aux term is not part of decoding), so
        # it needs no ckpt flag; kept as an attribute for the log line.
        self.moe_aux_clean_only = bool(moe_aux_clean_only)
        if self.moe_aux_clean_only:
            for layer in self.global_layers:
                layer.moe_aux_clean_only = True
        # --- A.8: CONTIGUOUS BLOCK of query pairs --------------------
        # B = query_block frames t0..t0+B-1 carry slots in one forward.
        # Unlike A.6's scattered Q (independent frames, each seeing its
        # own past and only its partner), a block is what the DECODE
        # can actually reproduce: at generation the B frames are all
        # un-committed at once, so every slot conditions on the prefix
        # before t0 and reads every other slot in the block. Training
        # and decode therefore share one structure -- the property A.4
        # lacked. B=1 is exactly A.3.
        self.query_block = max(int(query_block), 1)
        self.register_buffer(
            'query_block_flag',
            torch.tensor(self.query_block, dtype=torch.long),
        )
        # no_query (2026-11-25): no draft and no query slots. With the
        # masked joint frame, melody and chord of frame t are filled
        # together by the local diffusion, so the global draft-and-refine
        # route is redundant: train the AR rows only (no query loss, no
        # self-conditioning probe, a single dummy slot pair that no clean
        # row attends), and decode with the AR rows only (no refine).
        self.no_query = bool(no_query)
        self.register_buffer('no_query_flag',
                             torch.tensor(int(self.no_query), dtype=torch.long))
        if self.no_query:
            if self.joint_frame != 'masked':
                raise ValueError('no_query needs joint_frame masked')
            if self.jm_edit_prob > 0:
                raise ValueError('no_query and jm_edit_prob do not combine')
            self.self_cond_prob = 0.0
            self.query_pairs, self.query_block = 1, 1
            self.query_onset_weight = 0.0
        if self.joint_frame:
            bad = [n for n, on in (
                ('hold_tokens', self.hold_tokens),
                ('token_level_mask', self.token_level_mask),
                ('decoy_corruption', self.decoy_corruption),
                ('mask_revealed_query_loss', self.mask_revealed_query_loss),
                ('agree_head', self.agree_head),
                ('cond_slot_prob', self.cond_slot_prob > 0),
                ('query_block', self.query_block > 1),
                ('with_velocity', self.with_velocity)) if on]
            if bad:
                raise ValueError(f'joint_frame is not wired for {bad}')
        if self.hold_tokens and (self.token_level_mask or self.decoy_corruption):
            raise ValueError('hold_tokens is wired for the frame-level slot '
                             'only (no token_level_mask / decoy_corruption).')
        if self.query_block > 1:
            if self.hold_tokens:
                raise ValueError('hold_tokens is not wired for block mode (A.8).')
            if self.residual_refine:
                raise ValueError(
                    'residual_refine reads the AR row of the slot\'s own '
                    'frame; block mode (A.8) is not wired for it.')
            if self.slot_sees_prev_frame:
                raise ValueError(
                    'slot_sees_prev_frame is defined for the per-frame '
                    'mask only; block mode (A.8) cuts history at the '
                    'block start and is closed.')
            if self.query_pairs > 1 or self.query_pairs < 0:
                raise ValueError(
                    'query_block (A.8, contiguous) and query_pairs '
                    '(A.6, scattered) are different uses of the same '
                    'slot machinery; enable only one.')
            for layer in self.global_layers:
                layer.query_block_mode = True
        self._setup_two_backbones(dual_local, stream_ln, freeze_local)
        self._setup_staged_alignment(bridge_warmup_steps, backbone_lr_mult,
                                     shared_experts)

    # ------------------------------------------------------------------
    # Staged alignment (expert Duet v2, 2026-12-09).
    #
    # Two independently finetuned experts start in hidden spaces that have
    # drifted apart, so the parts that join them have to learn to translate
    # before the experts themselves move. BRIDGE parameters are everything
    # that connects or routes between the streams:
    #   cross/frame gates (gate_m/gate_c/gate_fm/gate_fc, attention and
    #   router alike), cross-pair low-rank Q/K/V corrections (lq_/lk_/lv_),
    #   the router prior (modality_bias), draft-slot embeddings (k_emb_*,
    #   mask_*_emb), sos_offset_*, and the SHARED experts (the last
    #   shared_experts FFNs of every MoE pool, backbone copies both streams
    #   can route to).
    # Stage A (global_step < bridge_warmup_steps): only bridge parameters
    # are updated -- the other gradients are dropped after backward, so
    # AdamW skips those parameters entirely (no moment, no decay).
    # Stage B: everything trains; the non-bridge (expert) parameters run
    # at backbone_lr_mult x the LR of the bridge group (one OneCycle
    # schedule, two max_lr values).
    # bridge_warmup_steps=0 and backbone_lr_mult=1 is the old behaviour.
    # ------------------------------------------------------------------
    _BRIDGE_KEYS = ('.gate_m.', '.gate_c.', '.gate_fm.', '.gate_fc.',
                    '.lq_', '.lk_', '.lv_', 'modality_bias', 'k_emb_',
                    'mask_m_emb', 'mask_c_emb', 'sos_offset_')

    def _setup_staged_alignment(self, bridge_warmup_steps, backbone_lr_mult,
                                shared_experts):
        self.bridge_warmup_steps = int(bridge_warmup_steps)
        self.backbone_lr_mult = float(backbone_lr_mult)
        self.shared_experts = int(shared_experts)
        self.register_buffer('shared_experts_flag',
                             torch.tensor(self.shared_experts))
        E = int(getattr(self.global_layers[0].ffn, 'num_experts', 1) or 1)
        if self.shared_experts and self.shared_experts >= E:
            raise ValueError(f'shared_experts={self.shared_experts} needs '
                             f'more than that many experts (pool has {E})')
        self._shared_lo = E - self.shared_experts

    def _is_bridge_param(self, name):
        if any(k in name for k in self._BRIDGE_KEYS):
            return True
        if self.shared_experts and ('.ffn.fc1.' in name or '.ffn.fc2.' in name):
            j = int(name.split('.ffn.fc')[1].split('.')[1])
            return j >= self._shared_lo
        return False

    def configure_optimizers(self):
        if self.bridge_warmup_steps <= 0 and self.backbone_lr_mult == 1.0:
            return super().configure_optimizers()
        bridge, rest = [], []
        for n, p in self.named_parameters():
            if p.requires_grad:
                (bridge if self._is_bridge_param(n) else rest).append(p)
        self._stage_a_params = rest
        print(f'[staged] bridge params {sum(p.numel() for p in bridge)/1e6:.1f}M, '
              f'expert params {sum(p.numel() for p in rest)/1e6:.1f}M; '
              f'bridge-only for {self.bridge_warmup_steps} steps, then experts '
              f'at {self.backbone_lr_mult} x LR')
        total = self.lr_total_steps if self.lr_total_steps is not None else MAX_STEPS
        lrs = [self.max_lr, self.max_lr * self.backbone_lr_mult]
        opt = torch.optim.AdamW([{'params': bridge, 'lr': lrs[0]},
                                 {'params': rest, 'lr': lrs[1]}], lr=self.max_lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lrs, total_steps=total, pct_start=self.lr_pct_start)
        return {'optimizer': opt,
                'lr_scheduler': {'scheduler': sched, 'interval': 'step'}}

    def on_after_backward(self):
        hook = getattr(super(), 'on_after_backward', None)
        if callable(hook):
            hook()
        if (self.bridge_warmup_steps > 0
                and int(self.global_step) < self.bridge_warmup_steps):
            for p in getattr(self, '_stage_a_params', ()):
                p.grad = None
            if int(self.global_step) == 0 and not getattr(self, '_stage_a_said', False):
                self._stage_a_said = True
                print(f'[staged] stage A: bridge-only updates until step '
                      f'{self.bridge_warmup_steps}')

    # ------------------------------------------------------------------
    # Two-backbone Duet (duet_experts, 2026-12-05). See the class
    # docstring of StreamLayerNorm and init_pretrained_into_duet_experts.py.
    # ------------------------------------------------------------------
    _LOCAL_NAMES = ('local_embedding', 'local_encoder', 'local_decoder',
                    'final_decoder')

    def _setup_two_backbones(self, dual_local, stream_ln, freeze_local):
        """Per-stream copies of everything the paper's Duet shares between
        its two streams, so each stream can start from a DIFFERENT
        pretrained model (the melody expert and the chord expert).

        The paper's Duet already keeps per-stream Q/K/V/O, cross and frame
        gates, SOS offsets and MoE routers. What it shares are the
        per-token modules outside the attention:

          dual_local  the local (within-frame) model: token embedding,
                      local encoder, local decoder and output layer. The
                      melody stream keeps the original names; the chord
                      stream gets *_c copies. Every frame is encoded and
                      decoded by its own stream's copy.
          stream_ln   the two LayerNorms of every global layer, split into
                      ln_m / ln_c (StreamLayerNorm). In the interleaved
                      layout every even position is melody and every odd
                      one chord (clean rows and query slots alike, since
                      the clean length is even), so the split is by parity.

        The expert pool stays one shared pool with per-stream routers; the
        init script fills half of it from each expert and gives each
        router a learnable prior towards its own half.

        freeze_local: 1 = freeze both streams' local modules (requires_grad
        False), for the frozen-vs-trainable ablation; 2 = freeze only the
        input side (local_embedding + local_encoder, both streams) and
        train the local decoder and output layer, which read the global
        stack's changing hidden states.
        """
        self.dual_local = bool(dual_local)
        self.stream_ln = bool(stream_ln)
        self.register_buffer('dual_local_flag',
                             torch.tensor(int(self.dual_local)))
        self.register_buffer('stream_ln_flag',
                             torch.tensor(int(self.stream_ln)))
        if self.dual_local:
            bad = [n for n, on in (
                ('joint_frame', bool(self.joint_frame)),
                ('hold_tokens', bool(self.hold_tokens)),
                ('token_level_mask', bool(self.token_level_mask)),
                ('with_velocity', bool(self.with_velocity))) if on]
            if bad:
                raise ValueError(f'dual_local is not wired for {bad}')
            for name in self._LOCAL_NAMES:
                setattr(self, name + '_c', copy.deepcopy(getattr(self, name)))
        if self.stream_ln:
            for layer in self.global_layers:
                layer.ln_attn = StreamLayerNorm(layer.ln_attn)
                layer.ln_ffn = StreamLayerNorm(layer.ln_ffn)
        self.freeze_local = int(freeze_local)
        if self.freeze_local not in (0, 1, 2):
            raise ValueError(f'freeze_local must be 0, 1 or 2, got {freeze_local}')
        if self.freeze_local:
            names = (list(self._LOCAL_NAMES) if self.freeze_local == 1
                     else ['local_embedding', 'local_encoder'])
            if self.dual_local:
                names += [n + '_c' for n in self._LOCAL_NAMES]
            for name in names:
                for p in getattr(self, name).parameters():
                    p.requires_grad = False

    def _swap_local(self):
        """Exchange the melody and chord local modules in place (twice =
        identity). Swapping both dict entries keeps every parameter
        registered under one name at all times."""
        m = self._modules
        for name in self._LOCAL_NAMES:
            m[name], m[name + '_c'] = m[name + '_c'], m[name]

    def _with_stream(self, stream, fn, *args, **kwargs):
        if not getattr(self, 'dual_local', False) or int(stream) == 0:
            return fn(*args, **kwargs)
        self._swap_local()
        try:
            return fn(*args, **kwargs)
        finally:
            self._swap_local()

    def local_encode(self, x, token_type_ids):
        if not getattr(self, 'dual_local', False):
            return super().local_encode(x, token_type_ids)
        B, S, sub = x.shape
        tti = token_type_ids.reshape(B * S, -1)
        mod = tti[:, 0]
        xf = x.reshape(B * S, 1, sub)
        h_out = emb_out = None
        for stream in (0, 1):
            idx = (mod == stream).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            h_s, emb_s = self._with_stream(
                stream, super().local_encode, xf[idx],
                tti[idx].unsqueeze(1))
            if h_out is None:
                h_out = h_s.new_zeros((B * S,) + tuple(h_s.shape[1:]))
                emb_out = emb_s.new_zeros((B * S,) + tuple(emb_s.shape[1:]))
            h_out[idx] = h_s
            emb_out[idx] = emb_s
        return h_out, emb_out

    def local_decode(self, h, emb, modality=None):
        """modality: None = rows alternate melody/chord (r % 2), the
        layout of every call in forward (B x 2T clean rows, B x 2Q slot
        rows); an int = all rows one stream; or a LongTensor per row."""
        if not getattr(self, 'dual_local', False):
            return super().local_decode(h, emb)
        n = emb.shape[0]
        h = h.reshape(n, -1)
        if modality is None:
            mod = torch.arange(n, device=emb.device) % 2
        elif isinstance(modality, int):
            return self._with_stream(modality, super().local_decode, h, emb)
        else:
            mod = modality.to(emb.device).reshape(n)
        out = None
        for stream in (0, 1):
            idx = (mod == stream).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            o = self._with_stream(stream, super().local_decode,
                                  h[idx], emb[idx])
            if out is None:
                out = o.new_zeros((n,) + tuple(o.shape[1:]))
            out[idx] = o
        return out

    def local_sampling(self, h, *args, token_type_id=1, **kwargs):
        return self._with_stream(token_type_id, super().local_sampling, h,
                                 *args, token_type_id=token_type_id, **kwargs)

    @property
    def slot_rope_aligned(self):
        return bool(self.slot_rope_aligned_flag.item())

    @property
    def time_rope_aligned(self):
        return bool(self.time_rope_aligned_flag.item())

    @property
    def token_level_mask(self):
        return bool(self.token_level_mask_flag.item())

    @property
    def mask_revealed_query_loss(self):
        return bool(self.mask_revealed_query_loss_flag.item())

    @property
    def decoy_corruption(self):
        return bool(self.decoy_corruption_flag.item())

    @property
    def agree_head(self):
        return bool(self.agree_head_flag.item())

    def _draw_agree_lags(self, shape, device, T_full):
        """A.11 negatives: a signed offset drawn uniformly over the
        calibrated decoy bins, then uniformly inside the chosen bin.
        Bins come from calibrate_decoy_lag (harmonic agreement vs lag on
        the POP909 train split), so the negatives span easy to hard
        rather than all being trivially far."""
        bins = self.decoy_lag_bins
        which = torch.randint(0, len(bins), shape, device=device)
        lo = torch.tensor([b[0] for b in bins], device=device)[which]
        hi = torch.tensor([b[1] for b in bins], device=device)[which]
        span = (hi - lo + 1).clamp_min(1)
        mag = lo + (torch.rand(shape, device=device) * span).long().clamp_max(
            span - 1)
        mag = mag.clamp(1, max(T_full - 1, 1))
        sign = torch.where(torch.rand(shape, device=device) < 0.5, -1, 1)
        return mag * sign

    def _draw_decoy_lags(self, k_t, T_full):
        """A.7: per-item signed lag for one slot. Split out so the audit
        can exercise the real draw.

        k=0 -> 0 (the true frame). k in 1..K-1 -> magnitude uniform in
        decoy_lag_bins[k-1] (inclusive), random sign. k=K -> magnitude
        uniform in [1, T_full-1] (any other frame of the window).
        Returns LongTensor[B]; the caller wraps t+lag modulo T_full.
        """
        B = k_t.shape[0]
        device = k_t.device
        lags = torch.zeros(B, dtype=torch.long, device=device)
        K = self.diffusion_K
        for level in range(1, K + 1):
            sel = k_t == level
            n = int(sel.sum())
            if n == 0:
                continue
            if level == K:
                hi = max(T_full - 1, 1)
                mag = torch.randint(1, hi + 1, (n,), device=device)
            else:
                lo, hi = self.decoy_lag_bins[level - 1]
                mag = torch.randint(lo, hi + 1, (n,), device=device)
            sign = torch.where(
                torch.rand(n, device=device) < 0.5,
                torch.full((n,), -1, dtype=torch.long, device=device),
                torch.full((n,), 1, dtype=torch.long, device=device))
            lags[sel] = mag * sign
        return lags

    def _decoy_frame_slot(self, h, t_j, k_t, sc_mask, sc_emb, mod,
                          T_full, mask_emb):
        """A.7 slot construction (frame-level decoy; k-embedding is
        added by the caller, mirroring _token_level_slot's contract).

        content = the SAME stream's frame at (t_j + lag(k)) mod T_full;
        the self-conditioning override then replaces content where its
        mask is set (the model's own draft is a decoy of the model's
        own error distribution); finally, at k=K a residual coin sends
        decoy_mask_residual of the items to the plain mask embedding so
        the no-information endpoint stays trained.

        Returns (slot [B, 1, H], revealed [B] bool). revealed is True
        only where the slot verbatim carries its ground-truth target
        (k=0 and no self-conditioning override).
        """
        B, _, H = h.shape
        lags = self._draw_decoy_lags(k_t, T_full)
        idx = (lags + int(t_j)) % T_full
        pos = 2 * idx + mod                              # stream parity
        content = torch.gather(
            h, 1, pos.view(B, 1, 1).expand(-1, 1, H))    # [B, 1, H]
        is_sc = torch.zeros(B, dtype=torch.bool, device=h.device) \
            if sc_mask is None else sc_mask
        if sc_mask is not None and sc_emb is not None:
            content = torch.where(
                sc_mask.view(B, 1, 1), sc_emb.to(dtype=content.dtype),
                content)
        resid = (k_t == self.diffusion_K) & (
            torch.rand(B, device=h.device) < self.decoy_mask_residual)
        slot = torch.where(
            resid.view(B, 1, 1), mask_emb.to(dtype=content.dtype),
            content)
        revealed = (k_t == 0) & (~is_sc)
        return slot, revealed

    def on_load_checkpoint(self, checkpoint):
        """Let a checkpoint that predates a scheme buffer still resume.

        Every training-scheme flag here is a registered buffer, so it
        travels inside the ckpt -- but that also means a ckpt written
        before a flag existed is MISSING that key, and Lightning's
        resume path loads the state_dict strictly. Fill any absent
        buffer with this run's own value, which is the right default:
        the flag then comes from the CLI, exactly as it would on a cold
        start. (frame_mask_row_init_flag=0 in particular means a legacy
        A.4 ckpt gets its never-initialised mask row fixed on resume.)
        """
        sd = checkpoint.get('state_dict')
        if isinstance(sd, dict):
            for name, buf in self.named_buffers():
                if name not in sd:
                    sd[name] = buf.detach().clone()
                    print(f'[compat] checkpoint predates buffer {name!r}; '
                          f'filling in with this run\'s value '
                          f'{buf.tolist()}')
        super().on_load_checkpoint(checkpoint)
        ema = checkpoint.get('ema_state_dict')
        if self.ema_decay > 0 and isinstance(ema, dict):
            self.__dict__['_ema'] = {k: v.clone() for k, v in ema.items()}
            print(f'[ema] restored {len(ema)} EMA tensors from the checkpoint')

    def on_save_checkpoint(self, checkpoint):
        hook = getattr(super(), 'on_save_checkpoint', None)
        if callable(hook):
            hook(checkpoint)
        if self._ema is not None:
            checkpoint['ema_state_dict'] = {k: v.detach().cpu().clone()
                                            for k, v in self._ema.items()}
            checkpoint['ema_decay'] = self.ema_decay

    def _ema_params(self):
        return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        hook = getattr(super(), 'on_train_batch_end', None)
        if callable(hook):
            hook(outputs, batch, batch_idx)
        if self.ema_decay <= 0:
            return
        step = int(self.global_step)
        if self.__dict__.get('_ema_step') == step:
            return                    # accumulated micro-batch, no update yet
        self.__dict__['_ema_step'] = step
        with torch.no_grad():
            if self._ema is None:
                self.__dict__['_ema'] = {n: p.detach().clone() for n, p in self._ema_params()}
                return
            d = min(self.ema_decay, (1.0 + step) / (10.0 + step))
            for n, p in self._ema_params():
                e = self._ema.get(n)
                if e is None:
                    self._ema[n] = p.detach().clone()
                else:
                    if e.device != p.device:
                        e = self._ema[n] = e.to(p.device)
                    e.mul_(d).add_(p.detach().to(e.dtype), alpha=1.0 - d)

    def _ema_swap(self, to_ema):
        """Validation runs on the EMA weights; the live ones come back
        after it, before any checkpoint is written."""
        if self._ema is None:
            return
        with torch.no_grad():
            if to_ema:
                self.__dict__['_ema_backup'] = {}
                for n, p in self._ema_params():
                    if n in self._ema:
                        self._ema_backup[n] = p.detach().clone()
                        p.copy_(self._ema[n].to(p.device, p.dtype))
            elif self._ema_backup is not None:
                for n, p in self._ema_params():
                    if n in self._ema_backup:
                        p.copy_(self._ema_backup[n])
                self.__dict__['_ema_backup'] = None

    def on_validation_epoch_start(self):
        hook = getattr(super(), 'on_validation_epoch_start', None)
        if callable(hook):
            hook()
        if self.ema_decay > 0:
            self._ema_swap(True)

    def on_validation_epoch_end(self):
        hook = getattr(super(), 'on_validation_epoch_end', None)
        if callable(hook):
            hook()
        if self.ema_decay > 0:
            self._ema_swap(False)

    def _init_frame_mask_row(self):
        """A.4 FIX 1: give the MASK id a trained-model-like embedding.

        Standard absorbing-state discrete diffusion (D3PM, MaskGIT,
        MDLM) carries [MASK] as a first-class vocabulary entry whose
        embedding is learned from the start. A.4 instead repurposed a
        dead id in the instrument-padding range, so its row arrived at
        training as the pretrained checkpoint left it: never updated by
        any real data, i.e. effectively random -- a stray vector shoved
        into a PRETRAINED local encoder that had never seen it. That is
        the leading explanation for the first A.4 run's collapse.

        Fix: initialise the row to the MEAN of the real token
        embeddings (programs 0..127 and pitch-durs 128..3199), so the
        mask starts as a neutral, in-distribution "average token"
        rather than noise, and learns away from there. Runs once, from
        on_train_start (after the warm-start state_dict has loaded --
        doing it in __init__ would be overwritten), and records itself
        in a buffer so a resumed run does not re-initialise a row that
        has since trained.
        """
        if not self.token_level_mask:
            return
        if bool(self.frame_mask_row_init_flag.item()):
            return
        with torch.no_grad():
            emb = self.local_embedding.weight
            real = emb[:128 * 25]        # programs + pitch-durs, no padding
            emb[self.frame_mask_token] = real.mean(dim=0)
            self.frame_mask_row_init_flag.fill_(1)
        print(f'[A.4] frame mask row {self.frame_mask_token} initialised to '
              f'the mean of {real.shape[0]} real token embeddings')

    def _init_hold_rows(self):
        """hold_tokens: the held ids 3200+p arrive untrained (no data used
        them). Start each at the mean of its pitch's onset embeddings over
        the 24 durations, so a held C4 begins as "a C4"; once, after the
        warm start, recorded in hold_rows_init_flag so a resume keeps the
        trained rows."""
        if not self.hold_tokens or bool(self.hold_rows_init_flag.item()):
            return
        with torch.no_grad():
            emb = self.local_embedding.weight
            onset = emb[128:HOLD_BASE].view(HOLD_DUR_IDX, 128, -1)
            emb[HOLD_BASE:HOLD_BASE + 128] = onset.mean(dim=0)
            self.hold_rows_init_flag.fill_(1)
        print(f'[hold] held-note rows {HOLD_BASE}..{HOLD_BASE + 127} '
              f'initialised from the onset rows')

    def _init_jm_mask(self):
        if self.joint_frame != 'masked' or bool(self.jm_mask_init_flag.item()):
            return
        with torch.no_grad():
            self.jm_mask_emb.copy_(
                self.local_embedding.weight[128:HOLD_BASE].mean(dim=0))
            self.jm_mask_init_flag.fill_(1)
        print('[joint_frame masked] mask embedding initialised to the mean '
              'pitch-duration embedding')

    def on_train_start(self):
        hook = getattr(super(), 'on_train_start', None)
        if callable(hook):
            hook()
        self._init_frame_mask_row()
        self._init_hold_rows()
        self._init_jm_mask()

    def on_train_batch_start(self, batch, batch_idx):
        hook = getattr(super(), 'on_train_batch_start', None)
        if callable(hook):
            hook(batch, batch_idx)
        N = self.stale_draft_every
        step = int(self.global_step)
        if N <= 0 or step < N:
            return
        # global_step repeats across accumulated micro-batches; refresh
        # once per boundary, and at once when a resumed run has no copy
        if self.__dict__.get('_stale_net') is None or (
                step % N == 0 and self.__dict__.get('_stale_step') != step):
            self._refresh_stale(step)

    def _refresh_stale(self, step):
        """Copy the live weights into the frozen draft model."""
        stale = self.__dict__.get('_stale_net')
        if stale is None:
            # deepcopy without the trainer. Tensors the modules stash as
            # plain attributes from the last step can be non-leaf, which
            # deepcopy refuses: the memo hands the copy a detached clone
            # of each instead. Assigned through __dict__ so nn.Module
            # does not register the copy.
            memo = {id(v): v.detach().clone() for mod in self.modules()
                    for v in vars(mod).values()
                    if isinstance(v, torch.Tensor)
                    and not isinstance(v, nn.Parameter)
                    and v.grad_fn is not None}
            trainer = self.__dict__.get('_trainer')
            self.__dict__['_trainer'] = None
            try:
                stale = copy.deepcopy(self, memo)
            finally:
                self.__dict__['_trainer'] = trainer
            stale.stale_draft_every = 0
            stale.requires_grad_(False)
            stale.eval()
            self.__dict__['_stale_net'] = stale
        else:
            stale.load_state_dict(self.state_dict())
        self.__dict__['_stale_step'] = step
        print(f'[stale] draft model refreshed at step {step}')

    def _token_level_slot(self, content_tokens, sc_mask, sc_toks, k_t, mod):
        """A.4 slot construction: per-token absorbing corruption.

        content_tokens: [B, S] the target frame's tokens (or, where
            sc_mask is set, the self-conditioning draft's tokens).
        k_t: LongTensor[B] commitment levels.

        A.4 FIX 2: only PITCH-DURATION tokens are maskable. A cp frame
        is (program, pitch-dur) pairs terminated by EOS, so programs sit
        at even positions and EOS at the even position after the last
        pair. The first A.4 run masked those too, and a frame whose EOS
        is masked reads as "not finished" -- which biases the next
        refinement round toward more notes and compounds across rounds.
        That is the density inflation heard on that run. Masking only
        the odd (pitch-dur) positions preserves each frame's INSTRUMENT
        and LENGTH while corrupting its CONTENT, which is both the
        musically meaningful partial state ("how many notes is settled,
        which notes is not") and the standard practice of leaving
        structural tokens out of the corruption process.

        Endpoints stay exact: k=K masks every pitch-dur token and falls
        back to the learned whole-frame mask_*_emb (silent frames
        included, so a silent frame cannot leak its silence at k=K);
        k=0 masks nothing and encodes the clean frame.

        Returns (slot [B, 1, H] WITHOUT the k-embedding -- the caller
        adds it -- and revealed [B, S] bool, the positions whose GROUND
        TRUTH was handed to the model inside the slot; see
        _query_loss_keep_mask for why the loss must drop those).
        """
        B, S = content_tokens.shape
        is_sc = (torch.zeros(B, dtype=torch.bool, device=content_tokens.device)
                 if sc_mask is None else sc_mask)
        if sc_mask is not None and sc_toks is not None:
            content_tokens = torch.where(
                sc_mask.view(B, 1), sc_toks, content_tokens)
        corrupted, fully, drawn = self._corrupt_frame_tokens(
            content_tokens, k_t)
        enc = self._encode_frame(corrupted, mod)               # [B, 1, H]
        mask_emb = (self.mask_m_emb if mod == 0 else self.mask_c_emb)
        mask_emb = mask_emb.view(1, 1, -1).expand(B, 1, -1).to(enc.dtype)
        slot = torch.where(fully.view(B, 1, 1), mask_emb, enc)
        # A token is REVEALED when it survived the draw, the slot was
        # not replaced wholesale by the mask embedding, and the content
        # is ground truth rather than a self-conditioning draft (a draft
        # token may be wrong, so predicting it is not free).
        revealed = (~drawn) & (~fully).view(B, 1) & (~is_sc).view(B, 1)
        return slot, revealed.expand(B, S)

    def _corrupt_frame_tokens(self, content_tokens, k_t):
        """Draw the per-token absorbing corruption for one slot.

        Split out of _token_level_slot so the audit can exercise the
        real draw instead of a copy of it.

        Returns (corrupted [B, S], fully [B] bool, drawn [B, S] bool)
        where `fully` marks the items whose slot must fall back to the
        whole-frame mask embedding rather than the encoding of
        `corrupted`, and `drawn` marks the individual tokens that were
        replaced by the mask id.
        """
        B, S = content_tokens.shape
        device = content_tokens.device
        denom = max(self.diffusion_K, 1)
        p = (k_t.float() / denom).view(B, 1)
        # Odd positions are pitch-dur; even positions carry programs and
        # the terminating EOS and are never corrupted (FIX 2).
        is_pd = (torch.arange(S, device=device) % 2 == 1).view(1, S)
        maskable = is_pd & (content_tokens != self.tokenizer.pad_token)
        drawn = (torch.rand(B, S, device=device) < p) & maskable
        corrupted = torch.where(
            drawn,
            torch.full_like(content_tokens, self.frame_mask_token),
            content_tokens,
        )
        # Fully-unknown fallback -> the learned whole-frame mask
        # embedding, in three cases:
        #   k = K            endpoint, forced, so it is exact for EVERY
        #                    frame including silent ones;
        #   every pd drawn   the frame carries no content any more;
        #   silent frame     a frame with no pitch-dur token at all has
        #                    nothing to corrupt, so encoding it cleanly
        #                    would reveal its silence for free at every
        #                    k < K. Corrupt it all-or-nothing with the
        #                    same probability p instead, which keeps the
        #                    reveal rate monotone in k and both
        #                    endpoints exact (p=0 at k=0, p=1 at k=K).
        n_maskable = maskable.sum(dim=1)
        all_drawn = (n_maskable > 0) & (drawn.sum(dim=1) == n_maskable)
        silent_drawn = (n_maskable == 0) & (
            torch.rand(B, device=device) < p.view(B))
        fully = (k_t == self.diffusion_K) | all_drawn | silent_drawn
        return corrupted, fully, drawn

    def _draft_from_logits(self, logits, temp=None):
        """Turn probe logits [..., V] into draft tokens [...].

        sc_draft_temp == 0 -> argmax (the historical behaviour, so every
        pre-A.12 run reproduces bit-for-bit). Otherwise a categorical
        sample at that temperature, which is what the decode actually
        commits; see the sc_draft_temp note in __init__.
        """
        t = self.sc_draft_temp if temp is None else float(temp)
        if t <= 0:
            return logits.argmax(dim=-1)
        shape = logits.shape[:-1]
        flat = logits.reshape(-1, logits.shape[-1]).float() / t
        return torch.multinomial(
            F.softmax(flat, dim=-1), 1).view(shape)

    def _query_loss_keep_mask(self, non_pad_q):
        """Which query-slot positions the query loss may score.

        The query slot is BOTH the model's conditioning input for the
        target frame AND the thing whose target it predicts. Wherever
        the slot carries un-corrupted ground truth, predicting that
        target is a free copy: at k=0 the whole frame is handed over,
        and under A.4 every token that survived the draw is handed over
        individually.

        Scoring those positions is not just a diluted average. The copy
        path and the "infer it from the partner's draft" path compete
        for the same gradient, and only the second one exists at
        inference -- where the slot holds the model's own draft, never
        the answer. D3PM, MDLM and MaskGIT all score the denoising loss
        on corrupted positions only, for exactly this reason.

        So: drop the revealed positions. Self-conditioned items are
        NOT dropped -- their slot holds a model draft that may be wrong,
        so correcting it is real signal, and arguably the most valuable
        signal in the objective.

        We take the plain mean over the kept positions (MaskGIT) rather
        than the 1/p importance weighting of the MDLM/D3PM ELBO: we want
        a training signal, not a likelihood bound, and the reweighting
        adds variance at small k for no benefit here.

        Off by default. Validation is unaffected either way -- eval
        pins k=K, nothing is revealed there, and the keep mask
        degenerates to the non-pad mask, so val_loss stays directly
        comparable across the flag. What the flag changes is the
        TRAINING objective, so for the E6 arm comparison turn it on for
        a WHOLE arm-set (e.g. all four arms) or none -- otherwise arms
        differ by more than their router.
        """
        if not self.mask_revealed_query_loss:
            return non_pad_q
        revealed = getattr(self, '_last_query_revealed', None)
        if revealed is None:
            return non_pad_q
        return non_pad_q * (~revealed).to(non_pad_q.dtype)

    def _run_global_stack(self, h, T_query, partner_keep=None):
        """Override: slot-aligned (v1.1) / time-aligned (v1.2) RoPE.

        partner_keep: see M2CDuetBlockLayer.forward (None reads the
        model's _partner_keep, which the training loss sets).

        v1.1 (slot_rope_aligned): clean positions keep rotary index ==
        physical index (0..L-3); the two slots get index 2*T_query+2 and
        2*T_query+3, matching where inference naturally places them
        after the committed pairs of frame T_query.

        v1.2 (time_rope_aligned): the same position vector is then
        HALVED (// 2), so m_t and c_t share rotary position t and both
        slots land on T_query+1 -- the rotary phase frame T_query's
        content occupies in the SOS-shifted clean stream. Musical
        distance == rotary distance; within-stream geometry matches the
        single-stream pretrain exactly.

        Legacy scheme (v1.0 ckpts) falls through to the parent
        implementation (contiguous 0..L-1).

        Note the slots' rotary index may coincide with clean positions
        holding frame T_query{+1}'s content at training time. Duplicate
        rotary phases are benign: attention stays well-defined, the
        slots never attend those rows (frame >= T_query is masked for
        slot queries), and clean rows never attend the slots.
        """
        if partner_keep is None:
            partner_keep = getattr(self, '_partner_keep', None)
        if not (self.slot_rope_aligned or self.time_rope_aligned):
            return super()._run_global_stack(h, T_query, partner_keep=partner_keep)
        B, L, H = h.shape
        tq = normalize_T_query(T_query)
        clean_len = L - 2 * len(tq)
        head_dim = H // self.num_attention_heads
        positions = torch.arange(L, device=h.device)
        tq_t = torch.as_tensor(tq, device=h.device, dtype=positions.dtype)
        positions[clean_len::2] = 2 * tq_t + 2
        positions[clean_len + 1::2] = 2 * tq_t + 3
        if self.time_rope_aligned:
            positions = torch.div(positions, 2, rounding_mode='floor')
        max_pos = int(positions.max().item()) + 1
        cos_b, sin_b = _rope_freqs(max_pos, head_dim,
                                    device=h.device, dtype=h.dtype)
        cos = cos_b[:, :, positions]
        sin = sin_b[:, :, positions]
        total_aux = torch.zeros((), device=h.device, dtype=h.dtype)
        for layer in self.global_layers:
            h, aux = layer(h, T_query, cos, sin, clean_len,
                           partner_keep=partner_keep)
            total_aux = total_aux + aux
        return h, total_aux / max(len(self.global_layers), 1)

    # ------------------------------------------------------------------
    # forward: same as parent except the query-slot inputs.
    # ------------------------------------------------------------------
    def forward(self, x, T_query=None, k_m=None, k_c=None,
                sc_mask_m=None, sc_emb_m=None,
                sc_mask_c=None, sc_emb_c=None,
                sc_toks_m=None, sc_toks_c=None, jf=None):
        """x: [B, 2*T_full, subseq_len] interleaved ground-truth sequence.

        T_query (int, optional): frame the query slots predict.
        k_m, k_c (int OR LongTensor[B], optional): noise level per slot.
            k = K (default): the slot is masked (parent behaviour).
            k = 0: the slot is the ground-truth frame embedding.
            0 < k < K: per-item Bernoulli mask with prob k/K.
        sc_mask_m / sc_emb_m (optional): self-conditioning override for
            the m slot. sc_mask_m: BoolTensor[B]; sc_emb_m: [B, 1, H].
            Items where the mask is True use sc_emb (a model-generated
            frame embedding) instead of the ground-truth embedding as
            the slot's unmasked content. Only affects the Bernoulli
            "content" branch; masked items still get mask_*_emb.
            Same for the c slot.

        Returns the same triple as parent: (ar_logits, query_logits, aux_loss).
        """
        batch_size, seq_len, subseq_len = x.shape
        assert seq_len % 2 == 0
        T_full = seq_len // 2

        if T_query is None:
            T_query = T_full - 1
        tq = normalize_T_query(T_query)
        n_pairs = len(tq)
        for t_j in tq:
            assert 1 <= t_j < T_full, (
                f'T_query entry {t_j} out of valid range [1, {T_full})'
            )
        assert len(set(tq)) == n_pairs, (
            f'T_query must list DISTINCT frames, got {tq}'
        )

        K = self.diffusion_K
        k_m_t = self._coerce_k_pairs(k_m, batch_size, n_pairs, x.device)
        k_c_t = self._coerce_k_pairs(k_c, batch_size, n_pairs, x.device)
        sc_mask_m = self._coerce_sc_mask(sc_mask_m, batch_size, n_pairs)
        sc_mask_c = self._coerce_sc_mask(sc_mask_c, batch_size, n_pairs)

        # Local encode + token type ids (identical to parent).
        idx = torch.arange(seq_len, device=x.device)
        frame_type = (idx % 2).long()
        token_type_ids = frame_type.unsqueeze(0).unsqueeze(-1).expand(
            batch_size, seq_len, subseq_len
        )
        sos_type = frame_type.unsqueeze(0).unsqueeze(-1).expand(
            batch_size, seq_len, 1
        )
        token_type_ids = torch.cat([sos_type, token_type_ids], dim=-1)

        h, emb = self.local_encode(x, token_type_ids)
        h = h.view(batch_size, seq_len, -1)
        H = h.shape[-1]

        # Standard shift for clean stream (identical to parent).
        sos = self._assemble_sos(batch_size, h.device, h.dtype)
        h_clean = torch.cat([sos, h[:, :-2]], dim=1)   # [B, 2T_full, H]

        # --- query-slot construction (the new part) ---
        # One (m, c) pair per entry of tq, built in pair order so that
        # Q=1 consumes the RNG in exactly the historical order and
        # reproduces the old behaviour bit-for-bit.
        slots, revealed = [], []
        mask_m_expand = self.mask_m_emb.view(1, 1, -1).expand(batch_size, 1, -1)
        mask_c_expand = self.mask_c_emb.view(1, 1, -1).expand(batch_size, 1, -1)
        denom = max(K, 1)
        for j, t_j in enumerate(tq):
            sc_m_j = None if sc_mask_m is None else sc_mask_m[:, j]
            sc_c_j = None if sc_mask_c is None else sc_mask_c[:, j]
            if self.decoy_corruption and self.training:
                # A.7: lag-graded decoy corruption (see __init__ note).
                # Training-only: eval falls through to the mask path
                # below, whose k=K pin keeps val_loss comparable across
                # the whole A-family.
                slot_m, rev1_m = self._decoy_frame_slot(
                    h, t_j, k_m_t[:, j], sc_m_j,
                    self._sc_emb_slice(sc_emb_m, j), 0, T_full,
                    mask_m_expand)
                slot_c, rev1_c = self._decoy_frame_slot(
                    h, t_j, k_c_t[:, j], sc_c_j,
                    self._sc_emb_slice(sc_emb_c, j), 1, T_full,
                    mask_c_expand)
                slot_m = slot_m.to(h.dtype)
                slot_c = slot_c.to(h.dtype)
                rev_m = rev1_m.view(batch_size, 1).expand(-1, subseq_len)
                rev_c = rev1_c.view(batch_size, 1).expand(-1, subseq_len)
            elif self.token_level_mask:
                # A.4: per-token absorbing corruption of the target
                # frame, locally encoded -- intermediate k are genuinely
                # partial frames. Self-conditioning at the TOKEN level.
                slot_m, rev_m = self._token_level_slot(
                    x[:, 2 * t_j], sc_m_j,
                    self._sc_tok_slice(sc_toks_m, j), k_m_t[:, j], 0,
                )
                slot_c, rev_c = self._token_level_slot(
                    x[:, 2 * t_j + 1], sc_c_j,
                    self._sc_tok_slice(sc_toks_c, j), k_c_t[:, j], 1,
                )
                slot_m = slot_m.to(h.dtype)
                slot_c = slot_c.to(h.dtype)
            else:
                # Ground-truth frame embeddings at t_j, with optional
                # self-conditioning override (model-generated frame
                # embeddings replacing gt for the flagged items).
                gt_m = h[:, 2 * t_j:2 * t_j + 1]           # [B, 1, H]
                gt_c = h[:, 2 * t_j + 1:2 * t_j + 2]       # [B, 1, H]
                # A.11: the committed leader is replaced by the same
                # stream's frame at lag != 0 for the flagged items. Only
                # the leader is touched; the follower stays masked.
                for lag_all, mod, ref in ((self._agree_lag_m, 0, 'm'),
                                          (self._agree_lag_c, 1, 'c')):
                    if lag_all is None:
                        continue
                    lag = lag_all[:, j]                    # [B], 0 = genuine
                    if not bool((lag != 0).any()):
                        continue
                    pos = 2 * ((int(t_j) + lag) % T_full) + mod
                    dec = torch.gather(
                        h, 1, pos.view(batch_size, 1, 1).expand(-1, 1, H))
                    sel = (lag != 0).view(batch_size, 1, 1)
                    if ref == 'm':
                        gt_m = torch.where(sel, dec.to(gt_m.dtype), gt_m)
                    else:
                        gt_c = torch.where(sel, dec.to(gt_c.dtype), gt_c)
                if sc_m_j is not None:
                    gt_m = torch.where(
                        sc_m_j.view(batch_size, 1, 1),
                        self._sc_emb_slice(sc_emb_m, j).to(dtype=gt_m.dtype),
                        gt_m)
                if sc_c_j is not None:
                    gt_c = torch.where(
                        sc_c_j.view(batch_size, 1, 1),
                        self._sc_emb_slice(sc_emb_c, j).to(dtype=gt_c.dtype),
                        gt_c)

                # Per-item Bernoulli mask draws with prob k[i] / K (=0
                # if K==0). Using max(K, 1) is purely a divide-by-zero
                # guard; K==0 would mean "never mask," degenerate but
                # well-defined.
                u_m = torch.rand(batch_size, device=h.device)
                u_c = torch.rand(batch_size, device=h.device)
                b_masked_m = u_m < (k_m_t[:, j].float() / denom)
                b_masked_c = u_c < (k_c_t[:, j].float() / denom)
                if self.sc_k_consistent:
                    # A.12: where a draft was written into gt above, the
                    # coin would throw it away with prob k/K. Use the
                    # decode's rule instead -- mask ONLY at k=K, so every
                    # k<K presents the whole draft tagged with its round.
                    # Items without a draft keep the Bernoulli coin, so
                    # the two regimes stay separable in the logs.
                    endpoint_m = k_m_t[:, j] == K
                    endpoint_c = k_c_t[:, j] == K
                    if sc_m_j is not None:
                        b_masked_m = torch.where(
                            sc_m_j, endpoint_m, b_masked_m)
                    if sc_c_j is not None:
                        b_masked_c = torch.where(
                            sc_c_j, endpoint_c, b_masked_c)
                is_masked_m = b_masked_m.to(h.dtype)
                is_masked_c = b_masked_c.to(h.dtype)
                # [B] -> [B, 1, 1] for broadcasting.
                is_masked_m = is_masked_m.view(batch_size, 1, 1)
                is_masked_c = is_masked_c.view(batch_size, 1, 1)

                slot_m = is_masked_m * mask_m_expand \
                    + (1.0 - is_masked_m) * gt_m
                slot_c = is_masked_c * mask_c_expand \
                    + (1.0 - is_masked_c) * gt_c

                # Frame-level corruption is all-or-nothing, so an
                # unmasked slot reveals the WHOLE target frame -- unless
                # it was overridden by a self-conditioning draft, which
                # may be wrong. [B] -> [B, S].
                unmasked_m = is_masked_m.view(batch_size) == 0
                unmasked_c = is_masked_c.view(batch_size) == 0
                if sc_m_j is not None:
                    unmasked_m = unmasked_m & ~sc_m_j
                if sc_c_j is not None:
                    unmasked_c = unmasked_c & ~sc_c_j
                rev_m = unmasked_m.view(batch_size, 1).expand(-1, subseq_len)
                rev_c = unmasked_c.view(batch_size, 1).expand(-1, subseq_len)

            # Add per-item k-embeddings -- the commitment tag. Crucial
            # for iterative refinement at inference, where the same slot
            # input can mean very different things depending on where in
            # the K-step trajectory we are, and it is what the partner
            # slot reads (via the frame pass) to tell a committed frame
            # from a tentative draft.
            slot_m = slot_m + self.k_emb_m(
                k_m_t[:, j]).view(batch_size, 1, -1).to(h.dtype)
            slot_c = slot_c + self.k_emb_c(
                k_c_t[:, j]).view(batch_size, 1, -1).to(h.dtype)
            slots.extend([slot_m, slot_c])
            revealed.extend([rev_m, rev_c])

        # Stash for the loss. Set on EVERY forward, so the no-grad
        # self-conditioning forward's value is overwritten by the real
        # one that follows it -- loss() reads it after that second call.
        self._last_query_revealed = torch.stack(
            revealed, dim=1)                              # [B, 2Q, S]

        if getattr(self, '_stash_slots', False):
            # audit hook (off by default, zero cost): the slot INPUTS, so
            # audit_agree_head can check the A.11 leader swap directly.
            self._last_slots_in = torch.cat(slots, dim=1).detach()
        h_full = torch.cat([h_clean] + slots, dim=1)
        # h_full: [B, 2*T_full + 2*Q, H]

        h_global, aux_loss = self._run_global_stack(h_full, T_query=tq)

        # Split outputs (identical to parent at Q=1).
        h_clean_global = h_global[:, :seq_len]
        h_query_global = h_global[:, seq_len:]             # [B, 2Q, H]
        self._last_slot_h = h_query_global                 # A.11 head input
        if self.residual_refine:
            # pair j's AR rows: 2*t_j predicts melody t_j, 2*t_j+1 chord.
            # Detached: the AR rows are trained by the AR loss alone.
            # Both losses are token means, so without the stop-gradient
            # each query frame's AR row would also take the query loss
            # (weight query_loss_weight over 2Q frames vs 1 over 2T) --
            # ~100x the per-frame AR weight on the 8 sampled frames.
            rows = torch.tensor([2 * t_j + mod for t_j in tq for mod in (0, 1)],
                                device=h_global.device)
            h_query_global = self.residual_slot_out(
                h_query_global, h_global[:, rows].detach())
        if getattr(self, '_stash_h', False):
            # for the free-running draft (sc_ar_free_run) and for
            # diag_a12_draft: the content hidden states the decode's
            # local_sampling reads
            self._last_h_clean_global = h_clean_global.detach()

        if self.joint_frame:
            # jf = (joint [B, T, L], types [B, T, L]) from
            # merge_joint_frames; without it (the draft probe) no logits.
            if jf is None:
                return None, None, aux_loss
            joint, jtypes = jf[:2]
            jmask = jf[2] if len(jf) > 2 else None    # masked frame only
            L = joint.shape[-1]
            tq_idx = torch.tensor(tq, device=x.device)
            rows = (
                (h_clean_global, joint, jtypes, jmask, T_full),
                (h_query_global, joint[:, tq_idx], jtypes[:, tq_idx],
                 None if jmask is None else jmask[:, tq_idx], n_pairs))
            if self.no_query:
                rows = rows[:1]
            out, self._jm_edit_state = [], []
            # jm_separable: the partner-dropped items get the block mask
            alone = None
            if self.jm_separable_flag.item() and self._partner_keep is not None:
                alone = self._partner_keep.to(x.device) == 0          # [B]
            for hg, jt, ty, jm, n in rows:
                h_m_, h_c_ = hg[:, 0::2].reshape(-1, H), hg[:, 1::2].reshape(-1, H)
                jt, ty = jt.reshape(-1, L), ty.reshape(-1, L)
                jm = None if jm is None else jm.reshape(-1, L)
                blk = None if alone is None else alone.repeat_interleave(n)
                if jm is not None and self.jm_edit_prob > 0:
                    # self-correction: some masked slots now hold the
                    # model's own sample; _jf_loss scores every slot
                    jt_in, jm = self._jm_corrupt(h_m_, h_c_, jt, ty, jm, blk)
                    self._jm_edit_state.append(
                        (jm.view(batch_size, n, L),
                         (jt_in != jt).view(batch_size, n, L)))
                    jt = jt_in
                out.append(self.joint_local_decode(
                    h_m_, h_c_, jt, ty, jm, blk).view(batch_size, n, L, -1))
            ar_logits, query_logits = out if len(out) == 2 else (out[0], None)
            return ar_logits, query_logits, aux_loss

        ar_logits = self.local_decode(h_clean_global, emb)

        emb_reshape = emb.view(batch_size, seq_len, subseq_len, -1)
        emb_query = torch.cat(
            [emb_reshape[:, 2 * t_j:2 * t_j + 2] for t_j in tq], dim=1,
        )                                                  # [B, 2Q, S, D]
        emb_query_flat = emb_query.reshape(
            batch_size * 2 * n_pairs, subseq_len, -1)
        query_logits = self.local_decode(h_query_global, emb_query_flat)

        return ar_logits, query_logits, aux_loss

    def residual_slot_out(self, h_slot, h_ar, mod=None):
        """residual_refine: the slot hidden the local decoder reads.

        h_slot, h_ar: [B, H] for one stream (mod 0 melody, 1 chord), or
        [B, 2Q, H] with mod=None, pairs in (melody, chord) order. A no-op
        without residual_refine.
        """
        if not self.residual_refine:
            return h_slot
        if mod is not None:
            proj = self.res_proj_m if mod == 0 else self.res_proj_c
            return h_ar + proj(h_slot)
        out = torch.empty_like(h_slot)
        out[:, 0::2] = h_ar[:, 0::2] + self.res_proj_m(h_slot[:, 0::2])
        out[:, 1::2] = h_ar[:, 1::2] + self.res_proj_c(h_slot[:, 1::2])
        return out

    def _jf_set_programs(self, tok_m, tok_c):
        """joint_frame: record each stream's program from the first
        batch that has notes in both. The decode tells a sampled note's
        stream by its program, so the two must differ (Nottingham: train
        on the program-48 chord tensor)."""
        if int(self.jf_prog.min()) >= 0:
            return
        pad, eos = self.tokenizer.pad_token, self.tokenizer.eos_token
        progs = []
        for tok in (tok_m, tok_c):
            pr = tok[..., 0::2]
            ok = (pr != pad) & (pr != eos)
            if not bool(ok.any()):
                progs.append(-1)
                continue
            progs.append(int(pr[ok].mode().values.item()))
        if progs[0] < 0 or progs[1] < 0:
            return
        if progs[0] == progs[1] and self.joint_frame != 'masked':
            raise ValueError(
                f'joint_frame needs the two streams on different '
                f'programs, both are on {progs[0]} (Nottingham: use the '
                f'program-48 chord tensor)')
        self.jf_prog.copy_(torch.tensor(progs, device=self.jf_prog.device))
        print(f'[joint_frame] stream programs: melody {progs[0]}, chord {progs[1]}')

    def joint_local_decode(self, h_m, h_c, joint, types, mask=None, block=None):
        """Teacher-forced joint frame: [N, H] x2, [N, L] x2 -> [N, L, V].
        joint_frame='masked': mask [N, L] marks the [MASK]ed tokens and
        the pass attends both ways; block [N] bool (jm_separable) makes
        those rows' attention block-diagonal by stream."""
        if self.joint_frame == 'masked':
            return self._jm_logits(h_m, h_c, joint, types, mask, block)
        emb = self.local_embedding(joint) + self.token_type_embeddings(types)
        seq = torch.cat([h_m.unsqueeze(1), h_c.unsqueeze(1), emb[:, :-1]], dim=1)
        out = self.local_decoder(seq, attention_mask=self.buffered_future_mask(seq))[0]
        return self.final_decoder(out[:, 1:])

    def _jm_logits(self, h_m, h_c, joint, types, mask, block=None):
        """Masked joint frame, both-way attention: -> [N, 2S, V].
        block [N] bool: those rows attend within their own stream only
        (h_m + melody slots, h_c + chord slots), the layout and positions
        unchanged, so a blocked row's melody outputs do not depend on
        anything of the chord's."""
        typ = self.token_type_embeddings(types)
        emb = self.local_embedding(joint) + typ
        emb = torch.where(mask.unsqueeze(-1),
                          self.jm_mask_emb.to(emb.dtype) + typ, emb)
        seq = torch.cat([h_m.unsqueeze(1), h_c.unsqueeze(1), emb], dim=1)
        N, n = seq.shape[0], seq.shape[1]
        if block is not None and bool(block.any()):
            sid = torch.cat([torch.tensor([0, 1], device=seq.device).view(1, 2).expand(N, 2),
                             types.to(seq.device)], dim=1)               # [N, n]
            other = sid.unsqueeze(2) != sid.unsqueeze(1)                 # [N, n, n]
            am = torch.zeros(N, 1, n, n, device=seq.device, dtype=seq.dtype)
            am = am.masked_fill((other & block.view(N, 1, 1)).unsqueeze(1), float('-inf'))
        else:
            am = torch.zeros(n, n, device=seq.device, dtype=seq.dtype)
        out = self.local_decoder(seq, attention_mask=am)[0]
        return self.final_decoder(out[:, 2:])

    def _jm_valid(self, dev):
        """[V] bool: what a pitch-duration slot may hold (a pitch-duration
        token or EOS)."""
        valid = torch.zeros(self.tokenizer.n_tokens, dtype=torch.bool, device=dev)
        valid[128:HOLD_BASE] = True
        valid[self.tokenizer.eos_token] = True
        return valid

    def _jm_corrupt(self, h_m, h_c, joint, types, mask, block=None):
        """jm_edit_prob training corruption, [N, L] -> (joint_in, mask_in):
        a no-grad pass samples every masked slot (temperature 1, the
        decode's sampler), and each masked slot takes its sample with prob
        jm_edit_prob, the rest staying masked. Validation draws are seeded
        so val_loss stays comparable across checks."""
        gen = None
        if not self.training:
            gen = torch.Generator(device=joint.device).manual_seed(1)
        with torch.no_grad():
            lg = self._jm_logits(h_m.detach(), h_c.detach(), joint, types, mask, block).float()
            lg = lg.masked_fill(~self._jm_valid(lg.device).view(1, 1, -1), float('-inf'))
            V = lg.shape[-1]
            tok = torch.multinomial(F.softmax(lg, dim=-1).view(-1, V), 1,
                                    generator=gen).view(joint.shape)
        u = torch.rand(joint.shape, device=joint.device, generator=gen)
        swap = mask & (u < self.jm_edit_prob)
        return torch.where(swap, tok, joint), mask & ~swap

    def jm_train_mask(self, joint, generator=None):
        """[B, T, 2S] -> bool mask: per frame a uniform 1..2P of the
        2P pitch-duration tokens (odd positions), at random. jm_diffusion:
        each slot masked with prob t, t per frame (kept in self._jm_t)."""
        B, T, L = joint.shape
        P2 = L // 2
        dev = joint.device
        if self.jm_diffusion_flag.item():
            # stratified t over the B*T frames (MDLM's low-discrepancy draw)
            n = B * T
            u0 = torch.rand(1, device=dev, generator=generator)
            u = (u0 + torch.arange(n, device=dev) / n) % 1.0
            u = u[torch.randperm(n, device=dev, generator=generator)].view(B, T)
            t = (self.jm_t_min + (self.jm_t_max - self.jm_t_min) * u).clamp_min(1e-3)
            self._jm_t = t
            m = torch.zeros(B, T, L, dtype=torch.bool, device=dev)
            m[..., 1::2] = torch.rand(B, T, P2, device=dev, generator=generator) < t.unsqueeze(-1)
            return m
        u = torch.rand(B, T, P2, device=dev, generator=generator)
        rank = u.argsort(dim=-1).argsort(dim=-1)
        n = torch.randint(1, P2 + 1, (B, T, 1), device=dev, generator=generator)
        m = torch.zeros(B, T, L, dtype=torch.bool, device=dev)
        m[..., 1::2] = rank < n
        return m

    def _jm_guided(self, h_m, h_c, joint, types, mask, h_m_u, h_c_u, cfg_w):
        """[N, P2, V] float logits at the pitch-duration slots, partner-
        guided when h_m_u / h_c_u are given, invalid tokens at -inf. A
        jm_separable checkpoint's unconditional pass is block-masked too
        (no partner at either level), and A3_SOLO block-masks every pass."""
        N = joint.shape[0]
        sep = bool(self.jm_separable_flag.item())
        all_blk = torch.ones(N, dtype=torch.bool, device=joint.device)
        lg = self._jm_logits(h_m, h_c, joint, types, mask,
                             all_blk if self.jm_solo else None)[:, 1::2].float()
        if h_m_u is not None and h_c_u is not None:
            lu = self._jm_logits(h_m_u, h_c_u, joint, types, mask,
                                 all_blk if sep else None)[:, 1::2].float()
            lg = lu + float(cfg_w) * (lg - lu)
        return lg.masked_fill(~self._jm_valid(lg.device).view(1, 1, -1), float('-inf'))

    def _jm_edit_slots(self, lg, pd, visible):
        """Edit visible notes (jm_edit_prob checkpoints): a visible slot
        takes the model's argmax where it beats the current note by more
        than jm_edit_margin nats, at most jm_edit_cap per frame (default
        a quarter of the slots, largest gains first). [N, P2] -> [N, P2]."""
        logp = F.log_softmax(lg, dim=-1)
        best, cand = logp.max(dim=-1)
        gain = best - logp.gather(-1, pd.unsqueeze(-1)).squeeze(-1)
        ok = visible & (cand != pd) & (gain > self.jm_edit_margin)
        P2 = pd.shape[-1]
        cap = min(int(self.jm_edit_cap) or max(1, P2 // 4), P2)
        top = torch.where(ok, gain, torch.full_like(gain, float('-inf'))).topk(cap, dim=-1).indices
        sel = torch.zeros_like(ok).scatter(-1, top, True) & ok
        self.jm_stats['edits'] += int(sel.sum())
        return torch.where(sel, cand, pd)

    def _jm_fill(self, joint, mask, types, steps, temperature, guide, edit):
        """Unmask whatever pitch-duration slots `mask` holds over `steps`
        rounds: each round predicts every masked slot, samples it, and
        reveals all but a cosine-scheduled share of them, most confident
        first (jm_order='conf', a Gumbel draw on the confidences that
        fades over the rounds) or in a random order (jm_order='random',
        MDLM-style ancestral order); the last round fills the rest. With
        edit, the middle rounds may also change visible notes."""
        import math
        still = mask[:, 1::2].clone()
        n0 = still.sum(-1, keepdim=True).double()
        for r in range(steps):
            if not bool(still.any()):
                break
            if self.jm_order == 'ancestral':
                # the reverse process of jm_diffusion's linear schedule,
                # t = 1 - r/steps -> 1 - (r+1)/steps: each masked slot is
                # revealed with prob 1/(steps - r), the last round all; a
                # round that reveals nothing skips the pass
                reveal = still & (torch.rand(still.shape, device=still.device)
                                  < 1.0 / (steps - r))
                if not bool(reveal.any()):
                    continue
                lg = self._jm_guided(guide[0], guide[1], joint, types, mask, *guide[2:])
                if temperature == 0:
                    tok = lg.argmax(-1)
                else:
                    tok = torch.multinomial(F.softmax(lg / temperature, dim=-1)
                                            .view(-1, lg.shape[-1]), 1).view(still.shape)
                joint[:, 1::2] = torch.where(reveal, tok, joint[:, 1::2])
                still = still & ~reveal
                mask[:, 1::2] = still
                continue
            lg = self._jm_guided(guide[0], guide[1], joint, types, mask, *guide[2:])
            V = lg.shape[-1]
            if temperature == 0:
                tok = lg.argmax(-1)
            else:
                probs = F.softmax(lg / temperature, dim=-1)
                tok = torch.multinomial(probs.view(-1, V), 1).view(still.shape)
            if self.jm_order == 'random':
                score = torch.rand(still.shape, device=lg.device)
            else:
                score = F.log_softmax(lg, dim=-1).gather(-1, tok.unsqueeze(-1)).squeeze(-1)
                fade = 1.0 - (r + 1) / steps
                if fade > 0 and temperature > 0:
                    g = -torch.log(-torch.log(torch.rand_like(score).clamp(1e-9, 1 - 1e-9)))
                    score = score + fade * g
            conf = torch.where(still, score, torch.full_like(score, float('inf')))
            n_left = torch.floor(n0 * math.cos(math.pi / 2 * (r + 1) / steps)).long()
            n_masked = still.sum(-1, keepdim=True)
            keep_masked = torch.minimum(n_left, (n_masked - 1).clamp_min(0))
            rank = conf.argsort(dim=-1).argsort(dim=-1)
            new_still = still & (rank < keep_masked)
            reveal = still & ~new_still
            pd = joint[:, 1::2]
            if edit and 0 < r < steps - 1:
                pd = self._jm_edit_slots(lg, pd, ~still)
            joint[:, 1::2] = torch.where(reveal, tok, pd)
            mask[:, 1::2] = new_still
            still = new_still
        return joint, mask

    def _jm_low_conf(self, joint, types, guide, k):
        """[N, P2] bool: per frame the k slots whose current note the model
        likes least, each scored with only itself masked (all 2P scored in
        one batched pass)."""
        N, L = joint.shape
        P2 = L // 2
        dev = joint.device
        jj = joint.repeat_interleave(P2, dim=0)
        tt = types.repeat_interleave(P2, dim=0)
        slot = torch.arange(N * P2, device=dev) % P2
        mm = torch.zeros_like(jj, dtype=torch.bool)
        mm[torch.arange(N * P2, device=dev), 2 * slot + 1] = True
        rep = [None if g is None else g.repeat_interleave(P2, dim=0) for g in guide[:4]]
        lg = self._jm_guided(rep[0], rep[1], jj, tt, mm, rep[2], rep[3], guide[4])
        logp = F.log_softmax(lg, dim=-1)
        rows = torch.arange(N * P2, device=dev)
        cur = jj[:, 1::2][rows, slot]
        s = logp[rows, slot, cur].view(N, P2)
        low = s.argsort(dim=-1)[:, :k]
        return torch.zeros(N, P2, dtype=torch.bool, device=dev).scatter(-1, low, True)

    def masked_sampling(self, h_m, h_c, subseq_len, temperature=1.0,
                        h_m_u=None, h_c_u=None, cfg_w=1.0):
        """joint_frame='masked' decode of one frame: all 2P slots start
        masked and are filled over jm_steps rounds (_jm_fill). Then
        jm_refine more rounds revise the full frame, by jm_refine_mode:
          'stream' re-mask one whole stream and fill it again given the
                   other (alternating, a random stream first per frame:
                   block Gibbs, no leader)
          'conf'   re-mask the quarter of slots the model likes least,
                   each scored with only itself masked, and fill them
          'edit'   one pass with nothing masked, visible notes changed
                   where the model prefers another (jm_edit_prob ckpts)
        Same return as joint_sampling."""
        N, dev = h_m.shape[0], h_m.device
        S = subseq_len
        L = 2 * S
        eos = self.tokenizer.eos_token
        progs = [max(int(p), 0) for p in self.jf_prog.tolist()]
        types = torch.arange(L, device=dev).div(S, rounding_mode='floor').view(1, L).expand(N, L)
        joint = torch.full((N, L), eos, dtype=torch.long, device=dev)
        joint[:, 0:S:2] = progs[0]
        joint[:, S::2] = progs[1]
        mask = torch.zeros(N, L, dtype=torch.bool, device=dev)
        mask[:, 1::2] = True
        guided = h_m_u is not None and h_c_u is not None
        guide = (h_m, h_c, h_m_u if guided else None, h_c_u if guided else None, cfg_w)
        steps = max(int(self.jm_steps), 1)
        edit = bool(self.jm_edit)
        if self.jm_solo:
            # each stream alone: block-masked passes, and each stream's
            # slots unmasked on a schedule of their own, so neither
            # stream's confidences decide when the other's notes land
            for st in (0, 1):
                mask[:, 1::2] = types[:, 1::2] == st
                joint, mask = self._jm_fill(joint, mask, types, steps, temperature,
                                            guide, False)
        else:
            joint, mask = self._jm_fill(joint, mask, types, steps, temperature, guide, edit)
        self.jm_stats['frames'] += N
        P2 = S
        if self.jm_refine > 0:
            first = torch.randint(0, 2, (N, 1), device=dev)
            slot_stream = types[:, 1::2]
            for r in range(int(self.jm_refine)):
                if self.jm_refine_mode == 'edit':
                    lg = self._jm_guided(h_m, h_c, joint, types, mask, *guide[2:])
                    joint[:, 1::2] = self._jm_edit_slots(
                        lg, joint[:, 1::2], torch.ones_like(mask[:, 1::2]))
                    continue
                if self.jm_refine_mode == 'stream':
                    sel = slot_stream == (first + r) % 2
                elif self.jm_refine_mode == 'conf':
                    sel = self._jm_low_conf(joint, types, guide, max(1, P2 // 4))
                else:
                    raise ValueError(f'jm_refine_mode {self.jm_refine_mode!r}')
                before = joint[:, 1::2].clone()
                mask[:, 1::2] = sel
                joint, mask = self._jm_fill(joint, mask, types, steps, temperature,
                                            guide, edit)
                self.jm_stats['refined'] += int((joint[:, 1::2] != before).sum())
        mel, chord = split_masked_frame(joint, S, self.tokenizer)
        return mel, chord, joint, types

    def joint_sampling(self, h_m, h_c, subseq_len, temperature=1.0,
                       h_m_u=None, h_c_u=None, cfg_w=1.0):
        """Sample one joint frame from the two streams' rows.

        -> (melody [N, S], chord [N, S], joint [N, 2S], types [N, 2S]).
        A program step may pick either stream's program (while that
        stream has room) or EOS; the program fixes the pair's stream.
        h_m_u / h_c_u (partner guidance): the same rows computed with the
        streams cut off from each other; each step then samples from
        uncond + cfg_w * (cond - uncond), both decoded on the same prefix.
        """
        if self.joint_frame == 'masked':
            return self.masked_sampling(h_m, h_c, subseq_len, temperature,
                                        h_m_u=h_m_u, h_c_u=h_c_u, cfg_w=cfg_w)
        N = h_m.shape[0]
        dev = h_m.device
        S = subseq_len
        P, L = S // 2, 2 * S
        pad, eos = self.tokenizer.pad_token, self.tokenizer.eos_token
        progs = [int(p) for p in self.jf_prog.tolist()]
        assert min(progs) >= 0 and progs[0] != progs[1], (
            f'joint_frame programs not set: {progs}')
        V = self.tokenizer.n_tokens
        guide = h_m_u is not None and h_c_u is not None
        seq = torch.cat([h_m.unsqueeze(1), h_c.unsqueeze(1)], dim=1)
        if guide:
            # cond rows 0..N-1, uncond rows N..2N-1, one decoder call
            seq = torch.cat([seq, torch.cat([h_m_u.unsqueeze(1),
                                             h_c_u.unsqueeze(1)], dim=1)], dim=0)
        ys, ts = [], []
        count = torch.zeros(N, 2, dtype=torch.long, device=dev)
        done = torch.zeros(N, dtype=torch.bool, device=dev)
        cur_t = torch.zeros(N, dtype=torch.long, device=dev)
        pitch_ok = torch.zeros(V, dtype=torch.bool, device=dev)
        pitch_ok[128:128 * 25] = True
        for step in range(L):
            h = self.local_decoder(seq, attention_mask=self.buffered_future_mask(seq))[0]
            logits = self.final_decoder(h[:, -1]).float()
            if guide:
                logits_c, logits_u = logits[:N], logits[N:]
                logits = logits_u + float(cfg_w) * (logits_c - logits_u)
            if step % 2 == 0:
                valid = torch.zeros(N, V, dtype=torch.bool, device=dev)
                valid[:, progs[0]] = count[:, 0] < P
                valid[:, progs[1]] = count[:, 1] < P
                valid[:, eos] = True
            else:
                valid = pitch_ok.view(1, V).expand(N, V)
            logits = logits.masked_fill(~valid, float('-inf'))
            if temperature == 0:
                nxt = logits.argmax(-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                top_p = getattr(self, 'sampling_top_p', None)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sp, si = probs.sort(dim=-1, descending=True)
                    sp = sp.masked_fill((sp.cumsum(-1) - sp) > top_p, 0.0)
                    probs = torch.zeros_like(probs).scatter(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1).squeeze(-1)
            if step % 2 == 0:
                cur_t = (nxt == progs[1]).long()
                is_n = (nxt != eos) & ~done
                count.scatter_add_(1, cur_t.unsqueeze(-1), is_n.long().unsqueeze(-1))
                typ = torch.where(nxt == eos, torch.zeros_like(cur_t), cur_t)
            else:
                typ = cur_t
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            typ = torch.where(done, torch.zeros_like(typ), typ)
            if step % 2 == 0:
                done = done | (nxt == eos)
            ys.append(nxt)
            ts.append(typ)
            if bool(done.all()):
                break
            step_emb = (self.local_embedding(nxt)
                        + self.token_type_embeddings(typ)).unsqueeze(1)
            if guide:
                step_emb = torch.cat([step_emb, step_emb], dim=0)
            seq = torch.cat([seq, step_emb], dim=1)
        joint = torch.stack(ys, dim=1)
        types = torch.stack(ts, dim=1)
        if joint.shape[1] < L:
            joint = F.pad(joint, (0, L - joint.shape[1]), value=pad)
            types = F.pad(types, (0, L - types.shape[1]), value=0)
        mel, chord = split_joint_frame(joint, types, S, self.tokenizer)
        return mel, chord, joint, types

    def _coerce_k(self, k, batch_size, device):
        """Accept int / None / LongTensor[B] and return LongTensor[B]."""
        K = self.diffusion_K
        if k is None:
            # Default: fully masked (parent behaviour). Useful for
            # warmstart sanity and for inference at the first round.
            return torch.full((batch_size,), K, device=device, dtype=torch.long)
        if isinstance(k, int):
            return torch.full((batch_size,), int(k), device=device,
                              dtype=torch.long)
        k = k.to(device=device, dtype=torch.long)
        if k.dim() == 0:
            return k.view(1).expand(batch_size).clone()
        assert k.shape == (batch_size,), (
            f'k shape {tuple(k.shape)} != ({batch_size},)'
        )
        return k

    def _coerce_k_pairs(self, k, batch_size, n_pairs, device):
        """Accept int / None / LongTensor[B] / LongTensor[B, Q].

        Returns LongTensor[B, Q]. A [B] tensor (the historical shape,
        and what inference passes) is broadcast to every query pair.
        """
        if k is not None and torch.is_tensor(k) and k.dim() == 2:
            k = k.to(device=device, dtype=torch.long)
            assert k.shape == (batch_size, n_pairs), (
                f'k shape {tuple(k.shape)} != ({batch_size}, {n_pairs})'
            )
            return k
        return self._coerce_k(k, batch_size, device).view(
            batch_size, 1).expand(batch_size, n_pairs)

    @staticmethod
    def _coerce_sc_mask(sc_mask, batch_size, n_pairs):
        """None / BoolTensor[B] / BoolTensor[B, Q] -> None or [B, Q]."""
        if sc_mask is None:
            return None
        if sc_mask.dim() == 1:
            return sc_mask.view(batch_size, 1).expand(batch_size, n_pairs)
        assert sc_mask.shape == (batch_size, n_pairs), (
            f'sc_mask shape {tuple(sc_mask.shape)} != '
            f'({batch_size}, {n_pairs})'
        )
        return sc_mask

    @staticmethod
    def _sc_tok_slice(t, j):
        """Query pair j's draft TOKENS -> [B, S].

        Accepts the historical un-paired [B, S] and the paired
        [B, Q, S]. Kept separate from the embedding slicer because
        [B, 1, S] and [B, 1, H] are indistinguishable by shape alone.
        """
        return t if (t is None or t.dim() == 2) else t[:, j]

    @staticmethod
    def _sc_emb_slice(t, j):
        """Query pair j's draft EMBEDDING -> [B, 1, H].

        Accepts the historical un-paired [B, 1, H] and the paired
        [B, Q, 1, H].
        """
        return t if (t is None or t.dim() == 3) else t[:, j]

    # ------------------------------------------------------------------
    # loss: sample k_m, k_c per item per batch and call forward.
    # ------------------------------------------------------------------
    def loss(self, x_mel, x_acc, batch_pitch_shift):
        """partner_drop_prob wrapper: draw which items lose the other
        stream for the whole step (AR rows, draft probe and slots
        alike), then the loss proper."""
        if not (self.training and self.partner_drop_prob > 0):
            return self._loss(x_mel, x_acc, batch_pitch_shift)
        u = torch.rand(x_mel.shape[0], device=x_mel.device)
        self._partner_keep = (u >= self.partner_drop_prob).float()
        try:
            return self._loss(x_mel, x_acc, batch_pitch_shift)
        finally:
            self._partner_keep = None

    def _loss(self, x_mel, x_acc, batch_pitch_shift):
        # Preprocess + interleave (identical to parent).
        raw_mel, raw_acc = x_mel, x_acc
        x_mel, x_acc = self.preprocess(x_mel, batch_pitch_shift, y=x_acc)
        jf = None
        if self.joint_frame:
            if self.self_cond_prob > 0 and not (
                    self.sc_ar_free_run and self.sc_ar_frac >= 1.0):
                raise ValueError('joint_frame drafts come from the joint AR '
                                 'sampler only: use --sc_ar_free_run '
                                 '--sc_ar_frac 1 with self-conditioning.')
            self._jf_set_programs(x_mel, x_acc)
            if self.joint_frame == 'masked':
                joint_, jtypes_ = merge_masked_frames(
                    x_mel, x_acc, self.jf_prog.tolist(), self.tokenizer)
                # validation masks the same slots every time
                gen = None
                if not self.training:
                    gen = torch.Generator(device=joint_.device).manual_seed(0)
                jf = (joint_, jtypes_, self.jm_train_mask(joint_, gen))
            else:
                jf = merge_joint_frames(raw_mel, raw_acc, x_mel, x_acc,
                                        self.joint_frame, self.tokenizer)
        if self.hold_tokens:
            x_mel = add_held_tokens(x_mel, self.hold_tokens, self.tokenizer)
            x_acc = add_held_tokens(x_acc, self.hold_tokens, self.tokenizer)
        batch_size, seq_len, subseq_len = x_mel.shape

        stacked = torch.stack([x_mel, x_acc], dim=2)
        x = stacked.view(batch_size, seq_len * 2, subseq_len)
        T_full = seq_len
        full_seq_len = seq_len * 2

        # Sample the query frames. Q = query_pairs distinct frames per
        # forward (see the QUERY-PAIR COUNT note in the module
        # docstring); Q=1 reproduces the historical single-frame draw.
        B_blk = min(max(int(self.query_block), 1), max(T_full - 1, 1))
        if self.training and B_blk > 1:
            # A.8: one contiguous block t0 .. t0+B-1, start uniform over
            # the legal range so every block offset is trained.
            hi = T_full - B_blk
            t0 = int(torch.randint(low=1, high=max(hi + 1, 2), size=(1,),
                                   device=x.device).item())
            t0 = min(t0, max(T_full - B_blk, 1))
            tq = tuple(range(t0, t0 + B_blk))
        else:
            tq = None
        Q = (T_full - 1 if self.query_pairs < 0
             else min(max(int(self.query_pairs), 1), T_full - 1))
        if tq is not None:
            pass
        elif self.training and self.query_onset_weight > 0 and Q < T_full - 1:
            # onset-weighted draw (see query_onset_weight in __init__)
            has_on = torch.zeros(batch_size, T_full, dtype=torch.bool,
                                 device=x.device)
            for xs in (x_mel, x_acc):
                on, _, _, _ = onset_notes(xs, self.tokenizer.pad_token)
                has_on |= on.any(dim=-1)
            w = 1.0 + self.query_onset_weight * has_on.float().mean(dim=0)
            pick = torch.multinomial(w[1:], Q, replacement=False) + 1
            tq = tuple(sorted(int(t) for t in pick.tolist()))
            self._last_query_onset_frac = has_on[:, list(tq)].float().mean().detach()
        elif self.training:
            if Q >= T_full - 1:
                # A.9: every frame, no sampling -- the query objective
                # becomes a full-sequence objective like the AR loss.
                tq = tuple(range(1, T_full))
            elif Q == 1:
                tq = (int(torch.randint(
                    low=1, high=T_full, size=(1,), device=x.device,
                ).item()),)
            else:
                # Distinct frames, sorted so the run-to-run layout is
                # deterministic given the draw.
                perm = torch.randperm(T_full - 1, device=x.device)[:Q] + 1
                tq = tuple(sorted(int(t) for t in perm.tolist()))
        else:
            # Eval keeps the historical single frame, so val_loss stays
            # comparable across Q and B.
            tq = (T_full - 1,)
        n_pairs = len(tq)
        T_query = tq[0] if n_pairs == 1 else tq

        # A.11 state for this call, set inside the conditional-slot draw.
        agree_lag_m = agree_lag_c = agree_valid = agree_label = None
        agree_lead_is_m = None

        K = self.diffusion_K
        if self.training:
            # Per-item, per-slot noise levels in {0, ..., K}. Sampling
            # independently across slots covers BOTH inference schedules:
            #   parallel diffusion (k_m == k_c per round) AND MaskGIT
            #   (one slot at k=0, the other at k=K). The model has to
            #   handle every (k_m, k_c) combination at train time.
            # Per pair as well as per item: one forward then covers
            # n_pairs points of the (k_m, k_c) grid instead of one.
            if self.mask_k_prob is None:
                k_m = torch.randint(0, K + 1, (batch_size, n_pairs),
                                    device=x.device)
                k_c = torch.randint(0, K + 1, (batch_size, n_pairs),
                                    device=x.device)
            else:
                # Split the draw: the mask endpoint at an explicit rate,
                # everything else uniform over the non-endpoint levels.
                # At K=1 that is exactly "mask with prob p, draft
                # otherwise", and p=0 drops the mask state entirely.
                def _draw():
                    lo = torch.randint(0, max(K, 1), (batch_size, n_pairs),
                                       device=x.device)
                    hit = (torch.rand(batch_size, n_pairs, device=x.device)
                           < self.mask_k_prob)
                    return torch.where(hit, torch.full_like(lo, K), lo)
                k_m, k_c = _draw(), _draw()
            if self.draft_k0:
                # both slots drafted at k=0: the joint decode's state
                k_m = torch.zeros_like(k_m)
                k_c = torch.zeros_like(k_c)
            if self.sym_k:
                # A.12 symmetric update: ONE level per pair, both slots.
                # The parallel refine decode moves both slots together --
                # round r=K reads both drafts off the clean AR rows,
                # round r<K puts both drafts in the slots and resamples
                # both -- so the only (k_m, k_c) states it ever visits
                # are the DIAGONAL ones. An independent draw spends half
                # its pairs on the off-diagonal (one committed, one
                # masked), which is the commit-then-condition shape this
                # model is deliberately not using. Tying the draw puts
                # every pair on a state the decode actually reaches.
                k_c = k_m
            if self.cond_slot_prob > 0:
                # A.3c: commit-then-condition regime for a share of the
                # pairs -- leader committed (k=0), follower masked (k=K).
                use_ctc = torch.rand(batch_size, n_pairs,
                                     device=x.device) < self.cond_slot_prob
                lead_is_m = torch.rand(batch_size, n_pairs,
                                       device=x.device) < 0.5
                k_m = torch.where(use_ctc, torch.where(lead_is_m, 0, K), k_m)
                k_c = torch.where(use_ctc, torch.where(lead_is_m, K, 0), k_c)
                self._last_ctc_frac = use_ctc.float().mean().detach()
                if self.agree_head:
                    # A.11: on a share of the ctc pairs the committed
                    # leader is swapped for a lagged frame of its own
                    # stream; the head must notice. Label 1 = decoy.
                    is_dec = (torch.rand(batch_size, n_pairs,
                                         device=x.device)
                              < self.agree_decoy_prob) & use_ctc
                    lags = self._draw_agree_lags(
                        (batch_size, n_pairs), x.device, T_full)
                    lags = torch.where(is_dec, lags,
                                       torch.zeros_like(lags))
                    agree_lag_m = torch.where(lead_is_m, lags,
                                              torch.zeros_like(lags))
                    agree_lag_c = torch.where(lead_is_m,
                                              torch.zeros_like(lags), lags)
                    agree_valid, agree_label = use_ctc, is_dec.long()
                    agree_lead_is_m = lead_is_m
        else:
            # Eval: fully-masked (most informative single-pass setting)
            # -- unless sc_val, where validation measures the DRAFT
            # state instead and k is pinned to 0 so the draft survives.
            k_eval = 0 if self.sc_val else K
            k_m = torch.full((batch_size, n_pairs), k_eval, device=x.device,
                             dtype=torch.long)
            k_c = torch.full((batch_size, n_pairs), k_eval, device=x.device,
                             dtype=torch.long)
        # Stash the FINAL levels (after every override) for the audits.
        self._last_k_m, self._last_k_c = k_m, k_c

        # --- self-conditioning (exposure-gap closing) -----------------
        # At inference the slots carry the model's own previous-round
        # samples, never ground truth. Train for that regime: with prob
        # self_cond_prob per item per slot, replace the slot's unmasked
        # content with the model's OWN prediction of the target frame,
        # produced by a no-grad forward at fully-masked slots (round-one
        # conditions). Token choice is the teacher-forced argmax of the
        # query logits -- a cheap approximation of true AR sampling that
        # still yields a realistic "plausible but imperfect" frame
        # embedding. No gradient flows through the override content.
        sc_mask_m = sc_emb_m = sc_mask_c = sc_emb_c = None
        sc_toks_m = sc_toks_c = None
        self._last_selfcond_frac = torch.zeros((), device=x.device)
        self._last_sc_ar_frac = torch.zeros((), device=x.device)
        # Stale-snapshot drafts (stale_draft_every > 0): in training the
        # probe below runs on the frozen copy, and is skipped altogether
        # until the copy exists. Validation (sc_val) keeps the live model.
        stale = (self.__dict__.get('_stale_net')
                 if self.stale_draft_every > 0 and self.training else None)
        probe = stale if stale is not None else self
        stale_wait = (self.stale_draft_every > 0 and self.training
                      and stale is None)
        if ((self.training or self.sc_val) and self.self_cond_prob > 0
                and not stale_wait):
            if self.training:
                sc_mask_m = torch.rand(batch_size, n_pairs,
                                       device=x.device) < self.self_cond_prob
                sc_mask_c = torch.rand(batch_size, n_pairs,
                                       device=x.device) < self.self_cond_prob
            else:
                # sc_val: every slot drafted, no coin -- validation is a
                # fixed measurement, not a sample of the training mix.
                sc_mask_m = torch.ones(batch_size, n_pairs,
                                       dtype=torch.bool, device=x.device)
                sc_mask_c = sc_mask_m.clone()
            if bool(sc_mask_m.any()) or bool(sc_mask_c.any()):
                with torch.no_grad():
                    k_full = torch.full((batch_size, n_pairs), K,
                                        device=x.device, dtype=torch.long)
                    self._agree_lag_m = self._agree_lag_c = None
                    probe._agree_lag_m = probe._agree_lag_c = None
                    if self.sc_ar_free_run:
                        probe._stash_h = True
                    ar_logits_sc, q_logits_sc, _ = probe.forward(
                        x, T_query=T_query, k_m=k_full, k_c=k_full,
                    )
                    probe._stash_h = False
                    if self.joint_frame:
                        # one joint sample per query frame, read off the
                        # two AR rows exactly as the decode seeds a frame
                        hg = probe._last_h_clean_global
                        t_draft = self.sc_draft_temp if self.training else 0.0
                        rows_m = torch.tensor([2 * t for t in tq], device=x.device)
                        H_ = hg.shape[-1]
                        d_m, d_c, _, _ = probe.joint_sampling(
                            hg[:, rows_m].reshape(-1, H_),
                            hg[:, rows_m + 1].reshape(-1, H_),
                            subseq_len, temperature=t_draft)
                        sc_toks_m = d_m.view(batch_size, n_pairs, subseq_len)
                        sc_toks_c = d_c.view(batch_size, n_pairs, subseq_len)
                        self._last_sc_ar_frac = torch.ones((), device=x.device)
                    else:
                        V = self.tokenizer.n_tokens
                        # Validation takes argmax regardless of
                        # sc_draft_temp, so val_loss is deterministic.
                        dtemp = None if self.training else 0.0
                        toks = self._draft_from_logits(q_logits_sc.view(
                            batch_size, n_pairs, 2, subseq_len, V,
                        ), temp=dtemp)                      # [B, Q, 2, S]
                        sc_toks_m = toks[:, :, 0]           # [B, Q, S]
                        sc_toks_c = toks[:, :, 1]
                        if getattr(self, '_stash_slots', False):
                            # audit hook: the QUERY-head draft, before any
                            # AR-head substitution, so audit_sc_ar_draft can
                            # show the two sources actually differ.
                            self._last_q_draft_m = sc_toks_m.clone()
                            self._last_q_draft_c = sc_toks_c.clone()
                        if self.sc_ar_frac > 0:
                            # A.12: the AR clean rows' own draft of frame
                            # t_j -- row 2*t_j predicts melody t_j, row
                            # 2*t_j+1 predicts chord t_j (the clean stream
                            # is shifted one frame right). This is exactly
                            # what general_inference reads to seed a round
                            # and to commit a leader.
                            ar4 = ar_logits_sc.view(
                                batch_size, full_seq_len, subseq_len, V)
                            rows_m = torch.tensor(
                                [2 * t for t in tq], device=x.device)
                            if self.sc_ar_free_run:
                                # the decode's own sampler, free-running
                                # from the content rows, one call per pair
                                hg = probe._last_h_clean_global
                                t_draft = (self.sc_draft_temp if dtemp is None
                                           else float(dtemp))
                                # hold_tokens: the frame's held notes are
                                # known, so they are forced as the prefix
                                # exactly as the decode forces them
                                def _pref(row):
                                    if not self.hold_tokens:
                                        return None
                                    return torch.where(held_pair_mask(row), row,
                                                       torch.full_like(row, self.tokenizer.pad_token))
                                ar_toks_m = torch.stack([
                                    probe.local_sampling(
                                        hg[:, 2 * t], max_subseq_len=subseq_len,
                                        temperature=t_draft, token_type_id=0,
                                        prefix=_pref(x[:, 2 * t]))
                                    for t in tq], dim=1)          # [B, Q, S]
                                ar_toks_c = torch.stack([
                                    probe.local_sampling(
                                        hg[:, 2 * t + 1], max_subseq_len=subseq_len,
                                        temperature=t_draft, token_type_id=1,
                                        prefix=_pref(x[:, 2 * t + 1]))
                                    for t in tq], dim=1)
                            else:
                                ar_toks_m = self._draft_from_logits(
                                    ar4[:, rows_m], temp=dtemp)
                                ar_toks_c = self._draft_from_logits(
                                    ar4[:, rows_m + 1], temp=dtemp)
                            use_ar_m = (torch.rand(batch_size, n_pairs,
                                                   device=x.device)
                                        < self.sc_ar_frac)
                            use_ar_c = (torch.rand(batch_size, n_pairs,
                                                   device=x.device)
                                        < self.sc_ar_frac)
                            sc_toks_m = torch.where(
                                use_ar_m.unsqueeze(-1), ar_toks_m, sc_toks_m)
                            sc_toks_c = torch.where(
                                use_ar_c.unsqueeze(-1), ar_toks_c, sc_toks_c)
                            self._last_sc_ar_frac = (
                                0.5 * (use_ar_m.float().mean()
                                       + use_ar_c.float().mean()).detach())
                            if getattr(self, '_stash_slots', False):
                                self._last_ar_draft_m = ar_toks_m.clone()
                                self._last_ar_draft_c = ar_toks_c.clone()
                                self._last_use_ar_m = use_ar_m.clone()
                        if self.hold_tokens:
                            # a teacher-forced draft's held positions are
                            # unscored guesses: put the true held notes back
                            for nm, mod in (('m', 0), ('c', 1)):
                                tgt = torch.stack([x[:, 2 * t + mod] for t in tq], dim=1)
                                cur = sc_toks_m if mod == 0 else sc_toks_c
                                cur = torch.where(held_pair_mask(tgt), tgt, torch.where(
                                    is_held_token(cur), torch.full_like(cur, self.tokenizer.pad_token), cur))
                                if mod == 0:
                                    sc_toks_m = cur
                                else:
                                    sc_toks_c = cur
                    # A.4 corrupts at the TOKEN level, so it needs the
                    # draft tokens themselves, not their encoding; the
                    # frame-level branch needs the encoding.
                    # One local-encoder call per stream over all Q
                    # pairs: the encoder is per-frame, so folding Q
                    # into the batch axis is exact. The per-pair loop
                    # this replaces made 2Q encoder calls per step --
                    # 766 at Q=all (A.9), which is what made that run
                    # ~8x slower per step than A.3f, not the longer
                    # sequence.
                    sc_emb_m = self._encode_frame(
                        sc_toks_m.reshape(batch_size * n_pairs, subseq_len), 0,
                    ).view(batch_size, n_pairs, 1, -1)   # [B, Q, 1, H]
                    sc_emb_c = self._encode_frame(
                        sc_toks_c.reshape(batch_size * n_pairs, subseq_len), 1,
                    ).view(batch_size, n_pairs, 1, -1)
                    if n_pairs == 1:
                        # Historical shapes, so a Q=1 run is unchanged.
                        sc_toks_m, sc_toks_c = sc_toks_m[:, 0], sc_toks_c[:, 0]
                        sc_emb_m, sc_emb_c = sc_emb_m[:, 0], sc_emb_c[:, 0]
                self._last_selfcond_frac = (
                    (sc_mask_m.float().sum() + sc_mask_c.float().sum())
                    / (2 * batch_size * n_pairs)
                ).detach()
            else:
                sc_mask_m = sc_mask_c = None

        self._agree_lag_m, self._agree_lag_c = agree_lag_m, agree_lag_c
        ar_logits, query_logits, aux_loss = self.forward(
            x, T_query=T_query, k_m=k_m, k_c=k_c,
            sc_mask_m=sc_mask_m, sc_emb_m=sc_emb_m,
            sc_mask_c=sc_mask_c, sc_emb_c=sc_emb_c,
            sc_toks_m=sc_toks_m, sc_toks_c=sc_toks_c, jf=jf,
        )
        if self.joint_frame:
            return self._jf_loss(ar_logits, query_logits, aux_loss, jf, tq,
                                 k_m, k_c)
        targets_ar = x
        targets_query = torch.cat(
            [x[:, 2 * t_j:2 * t_j + 2] for t_j in tq], dim=1,
        )                                                  # [B, 2Q, S]

        # --- AR loss (unchanged from parent) ---
        per_token_ar = F.cross_entropy(
            ar_logits.reshape(-1, self.tokenizer.n_tokens),
            targets_ar.reshape(-1),
            ignore_index=self.tokenizer.pad_token,
            reduction='none',
        ).view(batch_size, full_seq_len, subseq_len)

        non_pad_ar = (targets_ar != self.tokenizer.pad_token).float()
        if self.hold_tokens:
            # held notes follow from the history: never scored
            non_pad_ar = non_pad_ar * (~held_pair_mask(targets_ar)).float()
        is_eos_ar = (targets_ar == self.tokenizer.eos_token).float() * non_pad_ar
        is_content_ar = non_pad_ar * (1.0 - is_eos_ar)

        frame_idx = torch.arange(full_seq_len, device=x.device)
        frame_w = torch.where(
            frame_idx % 2 == 0,
            torch.as_tensor(self.mel_loss_weight, device=x.device),
            torch.as_tensor(self.acc_loss_weight, device=x.device),
        )
        w_ar = frame_w.view(1, full_seq_len, 1).expand(batch_size, -1, subseq_len)
        ttw_ar = 1.0 + (self.eos_loss_weight - 1.0) * is_eos_ar
        weighted_ar = per_token_ar * w_ar * ttw_ar * non_pad_ar
        norm_ar = (w_ar * ttw_ar * non_pad_ar).sum().clamp_min(1.0)
        ar_loss = weighted_ar.sum() / norm_ar

        content_n_ar = is_content_ar.sum().clamp_min(1.0)
        eos_n_ar = is_eos_ar.sum().clamp_min(1.0)
        ar_loss_content = (per_token_ar * is_content_ar).sum() / content_n_ar
        ar_loss_eos = (per_token_ar * is_eos_ar).sum() / eos_n_ar

        # --- Query loss (CE on the 2 appended slots, parent's shape) ---
        per_token_q = F.cross_entropy(
            query_logits.reshape(-1, self.tokenizer.n_tokens),
            targets_query.reshape(-1),
            ignore_index=self.tokenizer.pad_token,
            reduction='none',
        ).view(batch_size, 2 * n_pairs, subseq_len)
        non_pad_q = (targets_query != self.tokenizer.pad_token).float()
        if self.hold_tokens:
            non_pad_q = non_pad_q * (~held_pair_mask(targets_query)).float()
        keep_q = self._query_loss_keep_mask(non_pad_q)
        # A.11: no reconstruction on a corrupted partner (ELECTRA's split).
        agree_loss = torch.zeros((), device=x.device)
        self._last_agree_acc = torch.zeros((), device=x.device)
        self._last_agree_frac = torch.zeros((), device=x.device)
        if (self.agree_head and agree_valid is not None
                and bool(agree_valid.any())):
            idx = torch.arange(n_pairs, device=x.device)
            fol_row = 2 * idx.view(1, -1) + torch.where(
                agree_lead_is_m, 1, 0)                      # [B, P]
            drop = torch.zeros(batch_size, 2 * n_pairs,
                               dtype=torch.bool, device=x.device)
            drop.scatter_(1, fol_row, (agree_label > 0) & agree_valid)
            keep_q = keep_q * (~drop).unsqueeze(-1).to(keep_q.dtype)
            slot_h = self._last_slot_h                      # [B, 2P, H]
            fol_h = torch.gather(
                slot_h, 1, fol_row.unsqueeze(-1).expand(-1, -1, slot_h.size(-1)))
            logits_ag = self.agree_proj(fol_h)              # [B, P, 2]
            v = agree_valid.reshape(-1)
            la = logits_ag.reshape(-1, 2)[v]
            lb = agree_label.reshape(-1)[v]
            agree_loss = F.cross_entropy(la, lb)
            self._last_agree_acc = (la.argmax(-1) == lb).float().mean().detach()
            self._last_agree_frac = v.float().mean().detach()
        self._last_agree_loss = agree_loss.detach()
        norm_q = keep_q.sum().clamp_min(1.0)
        query_loss = (per_token_q * keep_q).sum() / norm_q
        self._last_query_kept_frac = (
            keep_q.sum() / non_pad_q.sum().clamp_min(1.0)).detach()

        # Diagnostic split: average query CE by noise-level bin per slot.
        # Useful for spotting "model only learns at k=0 / k=K" failure modes.
        with torch.no_grad():
            q_loss_per_item = (per_token_q * non_pad_q).sum(dim=(1, 2)) / \
                non_pad_q.sum(dim=(1, 2)).clamp_min(1.0)   # [B]
            # Mean k across the batch (cheap proxy for the distribution).
            mean_k_m = k_m.float().mean()
            mean_k_c = k_c.float().mean()

        self._last_ar_loss = ar_loss.detach()
        self._last_ar_loss_content = ar_loss_content.detach()
        self._last_ar_loss_eos = ar_loss_eos.detach()
        self._last_query_loss = query_loss.detach()
        self._last_T_query = tq[0]
        self._last_n_pairs = n_pairs
        self._last_mean_k_m = mean_k_m.detach()
        self._last_mean_k_c = mean_k_c.detach()

        if isinstance(aux_loss, torch.Tensor):
            aux_loss = aux_loss.mean()
        else:
            aux_loss = ar_loss.new_zeros(())

        total_loss = (
            ar_loss
            + self.query_loss_weight * query_loss
            + self.aux_loss_weight * aux_loss
            + self.agree_loss_weight * agree_loss
        )
        return total_loss, aux_loss

    def _jf_loss(self, ar_logits, query_logits, aux_loss, jf, tq, k_m, k_c):
        """joint_frame losses: the same AR / query split, scored on the
        merged frames. Per-token weights follow the pair's stream
        (mel_loss_weight / acc_loss_weight; EOS counts as melody), so
        both losses stay token means and their balance is unchanged."""
        joint, jtypes = jf[:2]
        B, T, L = joint.shape
        V = self.tokenizer.n_tokens
        pad, eos = self.tokenizer.pad_token, self.tokenizer.eos_token
        edit = len(jf) > 2 and self.jm_edit_prob > 0
        if edit:
            # self-correction: score the still-masked slots (fill) and,
            # weighted jm_edit_weight, every visible pitch-duration slot
            # (keep the real notes, fix the model's own samples)
            joint_full = joint
            odd = (torch.arange(L, device=joint.device) % 2 == 1).view(1, 1, L)
            tq_idx_ = torch.tensor(tq, device=joint.device)
            (fill_ar, wrong_ar), (fill_q, _) = self._jm_edit_state
            judge_ar, judge_q = odd & ~fill_ar, odd & ~fill_q
            joint = torch.where(fill_ar, joint_full, torch.full_like(joint_full, pad))
        elif len(jf) > 2:
            # masked frame: score the [MASK]ed slots only
            joint_full = joint
            joint = torch.where(jf[2], joint, torch.full_like(joint, pad))
        dev = joint.device
        diff = len(jf) > 2 and bool(self.jm_diffusion_flag.item())
        if diff:
            # NELBO weights: 1/t on the masked slots, normalised by every
            # pitch-duration slot of the frame, so E[loss] is a per-slot CE
            odd_ = (torch.arange(L, device=dev) % 2 == 1).view(1, 1, L)
            inv_t = (1.0 / self._jm_t).unsqueeze(-1).expand(B, T, L)
        w_type = torch.tensor([self.mel_loss_weight, self.acc_loss_weight],
                              device=dev)

        def _ce(logits, tgt, typ, tw=None, full=None):
            per = F.cross_entropy(logits.reshape(-1, V).float(), tgt.reshape(-1),
                                  ignore_index=pad, reduction='none').view(tgt.shape)
            non_pad = (tgt != pad).float()
            is_eos = (tgt == eos).float() * non_pad
            w = w_type[typ] * (1.0 + (self.eos_loss_weight - 1.0) * is_eos) * non_pad
            if tw is None:
                loss = (per * w).sum() / w.sum().clamp_min(1.0)
            else:
                # jm_diffusion: masked slots weighted 1/t, over all slots
                f_np = ((full != pad) & odd_).float()
                f_w = w_type[typ] * (1.0 + (self.eos_loss_weight - 1.0)
                                     * (full == eos).float()) * f_np
                loss = (per * w * tw).sum() / f_w.sum().clamp_min(1.0)
            content = non_pad * (1.0 - is_eos)
            return (loss,
                    (per * content).sum() / content.sum().clamp_min(1.0),
                    (per * is_eos).sum() / is_eos.sum().clamp_min(1.0))

        tq_idx = torch.tensor(tq, device=dev)
        if diff:
            ar_loss, ar_loss_content, ar_loss_eos = _ce(
                ar_logits, joint, jtypes, inv_t, joint_full)
        else:
            ar_loss, ar_loss_content, ar_loss_eos = _ce(ar_logits, joint, jtypes)
        if edit:
            joint_q = torch.where(fill_q, joint_full[:, tq_idx],
                                  torch.full_like(fill_q, pad, dtype=joint.dtype))
            query_loss, _, _ = _ce(query_logits, joint_q, jtypes[:, tq_idx])
            tgt_j_ar = torch.where(judge_ar, joint_full, torch.full_like(joint_full, pad))
            tgt_j_q = torch.where(judge_q, joint_full[:, tq_idx],
                                  torch.full_like(judge_q, pad, dtype=joint.dtype))
            judge_ar_loss, _, _ = _ce(ar_logits, tgt_j_ar, jtypes)
            judge_q_loss, _, _ = _ce(query_logits, tgt_j_q, jtypes[:, tq_idx])
            ar_loss = ar_loss + self.jm_edit_weight * judge_ar_loss
            query_loss = query_loss + self.jm_edit_weight * judge_q_loss
            with torch.no_grad():
                # on the AR rows: how often a wrong visible note is fixed,
                # a right one kept, and how many visible notes were wrong
                pred = ar_logits.argmax(-1)
                ok = pred == joint_full
                right = judge_ar & ~wrong_ar
                self._last_jm_judge_loss = judge_ar_loss.detach()
                self._last_jm_fix_acc = (ok & wrong_ar).sum() / wrong_ar.sum().clamp_min(1)
                self._last_jm_keep_acc = (ok & right).sum() / right.sum().clamp_min(1)
                self._last_jm_wrong_frac = wrong_ar.sum() / judge_ar.sum().clamp_min(1)
        elif query_logits is None:
            query_loss = ar_loss.new_zeros(())     # no_query
        elif diff:
            query_loss, _, _ = _ce(query_logits, joint[:, tq_idx], jtypes[:, tq_idx],
                                   inv_t[:, tq_idx], joint_full[:, tq_idx])
        else:
            query_loss, _, _ = _ce(query_logits, joint[:, tq_idx], jtypes[:, tq_idx])

        self._last_agree_loss = torch.zeros((), device=dev)
        self._last_agree_acc = torch.zeros((), device=dev)
        self._last_agree_frac = torch.zeros((), device=dev)
        self._last_query_kept_frac = torch.ones((), device=dev)
        self._last_ar_loss = ar_loss.detach()
        self._last_ar_loss_content = ar_loss_content.detach()
        self._last_ar_loss_eos = ar_loss_eos.detach()
        self._last_query_loss = query_loss.detach()
        self._last_T_query = tq[0]
        self._last_n_pairs = len(tq)
        self._last_mean_k_m = k_m.float().mean().detach()
        self._last_mean_k_c = k_c.float().mean().detach()
        if isinstance(aux_loss, torch.Tensor):
            aux_loss = aux_loss.mean()
        else:
            aux_loss = ar_loss.new_zeros(())
        total = (ar_loss + self.query_loss_weight * query_loss
                 + self.aux_loss_weight * aux_loss)
        return total, aux_loss

    def training_step(self, batch, batch_idx):
        loss, aux_loss = self.loss(*batch)
        self.log('train_loss', loss)
        self.log('train_ar_loss', self._last_ar_loss)
        self.log('train_ar_loss_content', self._last_ar_loss_content)
        self.log('train_ar_loss_eos', self._last_ar_loss_eos)
        self.log('train_query_loss', self._last_query_loss)
        self.log('train_moe_aux_loss', aux_loss.detach())
        if self.moe_z_loss_weight > 0:
            zs = [l.ffn._last_z_loss for l in self.global_layers
                  if getattr(l.ffn, '_last_z_loss', None) is not None]
            if zs:
                self.log('train_moe_z_loss', torch.stack(zs).mean())
        self.log('train_T_query', float(self._last_T_query))
        self.log('train_mean_k_m', self._last_mean_k_m)
        self.log('train_mean_k_c', self._last_mean_k_c)
        self.log('train_selfcond_frac', self._last_selfcond_frac)
        if self.sc_ar_frac > 0:
            self.log('train_sc_ar_frac', self._last_sc_ar_frac)
        self.log('train_query_kept_frac', self._last_query_kept_frac)
        self.log('train_query_pairs', float(self._last_n_pairs))
        self.log('train_ctc_frac', getattr(self, '_last_ctc_frac', torch.zeros(())))
        if self.query_onset_weight > 0:
            self.log('train_query_onset_frac', getattr(self, '_last_query_onset_frac', torch.zeros(())))
        if self.agree_head:
            self.log('train_agree_loss', self._last_agree_loss)
            self.log('train_agree_acc', self._last_agree_acc)
            self.log('train_agree_frac', self._last_agree_frac)
        if self.jm_edit_prob > 0:
            self.log('train_jm_judge_loss', self._last_jm_judge_loss)
            self.log('train_jm_fix_acc', self._last_jm_fix_acc)
            self.log('train_jm_keep_acc', self._last_jm_keep_acc)
            self.log('train_jm_wrong_frac', self._last_jm_wrong_frac)
        return loss

    def on_before_optimizer_step(self, optimizer):
        # Total gradient norm BEFORE clipping. With gradient_clip_val=1.0
        # a norm that sits far above 1 means the update direction is
        # whichever loss term has the larger gradient, regardless of the
        # weights on the terms -- the weight-insensitivity A.9 shows.
        try:
            from pytorch_lightning.utilities import grad_norm
            n = grad_norm(self, norm_type=2).get('grad_2.0_norm_total')
            if n is not None:
                self.log('train_grad_norm_preclip', n, prog_bar=False)
        except Exception:
            pass

    def validation_step(self, batch, batch_idx):
        loss, aux_loss = self.loss(*batch)
        self.log('val_loss', loss)
        self.log('val_ar_loss', self._last_ar_loss)
        self.log('val_ar_loss_content', self._last_ar_loss_content)
        self.log('val_ar_loss_eos', self._last_ar_loss_eos)
        self.log('val_query_loss', self._last_query_loss)
        self.log('val_query_kept_frac', self._last_query_kept_frac)
        self.log('val_moe_aux_loss', aux_loss.detach())
        if self.jm_edit_prob > 0:
            self.log('val_jm_fix_acc', self._last_jm_fix_acc)
            self.log('val_jm_keep_acc', self._last_jm_keep_acc)
        return loss


# ---------------------------------------------------------------------------
# Training entry point. Mirrors duet_block but adds --diffusion_K.
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    from torch.utils.data import DataLoader
    # The Trainer must come from the SAME package as the model's base
    # class: RoFormerSymbolicTransformer subclasses
    # pytorch_lightning.LightningModule (cp_transformer_m2c_moe), and a
    # lightning.pytorch Trainer refuses it ("must be a LightningModule").
    # The bare `lightning` top-level module also lacks `callbacks` in
    # 2.x. So pytorch_lightning first; lightning.pytorch only as a
    # fallback for an env that ships the model's base from there.
    try:
        import pytorch_lightning as L
        from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
    except ImportError:
        import lightning.pytorch as L
        from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger

    parser = argparse.ArgumentParser(
        description='Train M2CDuetBlockDiffusion (DuetBlock + discrete-diffusion '
                    'training at the query slots; supports both parallel and '
                    'MaskGIT-style refinement at inference).',
    )
    parser.add_argument('--task', type=str, required=True,
                        choices=sorted(TASKS))
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--model_size', type=str, default='large',
                        choices=['small', 'large'])
    parser.add_argument('--path_to_dataset', type=str, default=None)
    parser.add_argument('--mod_a_path', type=str, default=None)
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--model_abbr', type=str, default=None,
                        help='Model abbreviation used in the run-dir name '
                             '(A3/A4/A5/A6, arm-prefixed for '
                             'departures from the per-part-gate default: '
                             'A2=shared router, D1=dense, D2=hard route). '
                             'Default: derived from the flags, so '
                             'mismatched configs never share a dir. '
                             'Override only to pin a legacy name.')
    parser.add_argument('--checkpoint_path', type=str, default=None)
    parser.add_argument('--wandb', action='store_true', default=False)
    parser.add_argument('--moe_num_experts', type=int, default=4)
    parser.add_argument('--moe_topk', type=int, default=2)
    parser.add_argument('--moe_intermediate_size', type=int, default=None)
    parser.add_argument('--global_num_layers', type=int, default=None)
    parser.add_argument('--mel_loss_weight', type=float, default=1.0)
    parser.add_argument('--acc_loss_weight', type=float, default=1.0)
    parser.add_argument('--run_tag', type=str, default=None)
    parser.add_argument('--preserve_program', action='store_true', default=True)
    parser.add_argument('--hardcode_program', dest='preserve_program',
                        action='store_false')
    parser.add_argument('--wandb_dir', type=str, default='/tmp/wandb')
    parser.add_argument('--save_top_k', type=int, default=2)
    parser.add_argument('--step_ckpt_every', type=int, default=0,
                        help='Also write a rolling checkpoint every N '
                             'training steps, independent of val_loss '
                             '(0 = off). Keeps exactly one, the newest. '
                             'The best-val callback cannot keep late '
                             'weights once val_loss has stopped '
                             'improving, and save_last has not proven '
                             'a reliable substitute (A.8: last.ckpt '
                             'frozen at step 9500 of 75000).')
    parser.add_argument('--limit_val_batches', type=int, default=25,
                        help='validation batches per check. Validation is '
                             'now DETERMINISTIC (fixed sample order and '
                             'crop offsets -- see FramedDataset.__iter__), '
                             'so this sets how much of the val split the '
                             'metric covers rather than how noisy it is. '
                             'Raise it (100+) for a metric stable enough to '
                             'compare ACROSS runs; the cost is per check, '
                             'so pair a raise with a larger '
                             '--val_check_interval.')
    parser.add_argument('--val_check_interval', type=int, default=500,
                        help='steps between val evaluations. On the small '
                             'melchord corpora the val minimum can arrive '
                             'within the first ~1k steps, which 500 '
                             'resolves with only one or two points -- too '
                             'coarse to tell a real minimum from a '
                             'monotonic rise.')
    parser.add_argument('--ckpt_dir', type=str, default=None)
    parser.add_argument('--max_lr', type=float, default=1e-4)
    parser.add_argument('--lr_total_steps', type=int, default=None)
    parser.add_argument('--gradient_clip_val', type=float, default=1.0)
    parser.add_argument('--aux_loss_weight', type=float, default=0.01)
    parser.add_argument('--eos_loss_weight', type=float, default=1.0)
    parser.add_argument('--silence_augment_prob', type=float, default=0.0)
    parser.add_argument('--moe_monitor_every_n_steps', type=int, default=0)
    parser.add_argument('--moe_monitor_n_samples', type=int, default=4)
    parser.add_argument('--dump_samples_dir', type=str, default=None)
    parser.add_argument('--val_gen_every', type=int, default=0,
                        help='free-running generation on fixed val windows every N steps '
                             '(val_generate.py; melody density/silence/pitch metrics + MIDIs); 0 = off')
    parser.add_argument('--val_gen_dir', type=str, default=None)
    parser.add_argument('--val_gen_n', type=int, default=4)
    parser.add_argument('--dump_samples_n', type=int, default=4)
    parser.add_argument('--dump_samples_every_n_epochs', type=int, default=None)
    parser.add_argument('--max_polyphony', type=int, default=16)
    parser.add_argument('--gate_init_bias', type=float, default=-10.0)
    parser.add_argument('--query_block', type=int, default=1,
                        help='A.8: B contiguous frames carry query '
                             'pairs in one forward, all conditioning on '
                             'the prefix before the block and reading '
                             'each other -- the structure the BLOCK '
                             'decode reproduces (it commits B frames '
                             'per refinement cycle). 1 = A.3. Mutually '
                             'exclusive with --query_pairs.')
    parser.add_argument('--decoy_corruption', type=int, default=0,
                        help='A.7: corrupt query slots with the same '
                             'stream\'s frame from t +- lag(k) instead '
                             'of the mask embedding -- complete, '
                             'self-contained frames whose harmonic '
                             'agreement with the partner decays with k.')
    parser.add_argument('--decoy_mask_residual', type=float, default=0.25,
                        help='A.7: probability that a k=K slot draws the '
                             'plain mask embedding instead of a random-'
                             'lag decoy, keeping the no-information '
                             'endpoint trained.')
    parser.add_argument('--decoy_lag_bins', type=str,
                        default='1:2,3:11,12:19',
                        help='A.7: K-1 lo:hi lag bins (frames, '
                             'inclusive) for k=1..K-1, separated by '
                             '"," or "/" (use "/" inside sbatch '
                             '--export, which splits on commas); k=K '
                             'is always a uniform lag. Default = '
                             'calibrate_decoy_lag job 202343.')
    parser.add_argument('--query_loss_weight', type=float, default=1.0,
                        help='Weight on the query-slot CE term. Lower it '
                             'if the AR stream regresses while the model is '
                             'learning the diffusion task; 1.0 is fine for '
                             'warmstart-from-A.2.')
    parser.add_argument('--diffusion_K', type=int, default=4,
                        help='Number of noise-level bins. K=4 means each '
                             'slot is sampled in {0,1,2,3,4}: 0=fully '
                             'committed (sees ground truth), K=fully masked '
                             '(parent behaviour). At inference, K is also '
                             'the number of refinement steps you can run. '
                             'Larger K = finer schedule, larger embedding '
                             'table, more train-time noise diversity.')
    parser.add_argument('--self_cond_prob', type=float, default=0.5,
                        help='Per-item, per-slot probability that an '
                             'unmasked query slot is fed the model\'s own '
                             '(no-grad, teacher-forced-argmax) prediction '
                             'instead of the ground-truth embedding. '
                             'Closes the train/inference exposure gap. '
                             '0 disables (v1.0 behaviour). Costs one extra '
                             'no-grad forward per step when active.')
    parser.add_argument('--legacy_slot_rope', action='store_true', default=False,
                        help='Train with the v1.0 slot RoPE scheme (slots '
                             'at constant end-of-sequence phase) instead '
                             'of the v1.1 aligned scheme. Ablation only.')
    parser.add_argument('--time_rope_aligned', type=int, default=0,
                        help='1 = v1.2 scheme: rotary index = physical '
                             'index // 2, so m_t and c_t share rotary '
                             'position t and musical distance == rotary '
                             'distance (restores the pretrain positional '
                             'geometry; candidate fix for the long-term-'
                             'structure deficit). Subsumes v1.1 slot '
                             'alignment. Baked into the ckpt as a buffer; '
                             'inference auto-detects. Incompatible with '
                             '--legacy_slot_rope.')
    parser.add_argument('--moe_modality_bias', type=int, default=0,
                        help='1 = A.2.moe_improved: learned per-modality '
                             'additive bias [2, E] on the router logits, '
                             'zero-init. Hands the router the slot-parity '
                             'bit the per-modality attention projections '
                             'already imprint on the hidden state (probes '
                             'measured ~69%% of routing separation as that '
                             'stamp), freeing the input-driven pathway for '
                             'within-modality structure. Baked into the '
                             'ckpt as the ffn.modality_bias parameter; '
                             'inference auto-detects. Success metric: the '
                             'identical-content probe\'s stamp share on '
                             'the CONTENT pathway falls toward zero '
                             '(analyze_moe_routing.sbatch PROBE=identical).')
    parser.add_argument('--moe_modality_gates', type=int, default=0,
                        help='1 = A.2.moe_permod: per-modality router '
                             'matrices gate_m/gate_c replacing the single '
                             'shared gate -- the q_m/q_c move applied to '
                             'the router. Each gate only scores its own '
                             'stream, so the parity stamp becomes a '
                             'constant offset it cannot route on, and '
                             'within-stream routing is content-driven by '
                             'construction. The expert pool stays fully '
                             'shared and unassigned: which experts each '
                             'stream uses, and whether any serves both '
                             '(an integrator), is learned -- read it off '
                             'analyze_moe_routing\'s purity tables. '
                             'Presence of gate_m/gate_c in the ckpt is '
                             'the flag; inference auto-detects. A '
                             'warm-start ckpt with only the shared '
                             'gate.weight seeds BOTH gates with it.')
    parser.add_argument('--moe_modality_hard_route', type=int, default=0,
                        help='1 = A.2.moe_hardroute: DISJOINT expert '
                             'pools. mod_a may only reach experts '
                             '[0, E/2), mod_b only [E/2, E), enforced by '
                             'masking the other pool out of the softmax. '
                             'This is the imposed-separation control '
                             '(MoMa / VL-MoE / Uni-MoE style) that the '
                             'learned per-modality gates are argued '
                             'against: same parameters, same activated '
                             'compute, but an integrator expert serving '
                             'both streams is no longer representable. '
                             'The load-balancing aux loss is computed '
                             'WITHIN each pool so the arm is not '
                             'penalised for its own architecture. Expert '
                             'purity is 0/100 BY CONSTRUCTION -- read '
                             'within-pool content-responsiveness and '
                             'downstream quality instead. Requires an '
                             'even --moe_num_experts and topk <= E/2; '
                             'carried in the ckpt as the '
                             'ffn.hard_route_flag buffer, which '
                             'inference auto-detects.')
    parser.add_argument('--token_level_mask', type=int, default=0,
                        help='1 = A.4: per-token absorbing corruption of '
                             'the query-slot frame. At commitment level '
                             'k each non-pad token of the target frame '
                             'is masked independently with prob k/K and '
                             'the local encoder embeds the partial '
                             'frame, so intermediate k are genuinely '
                             'intermediate states (the plain variant '
                             'is all-or-nothing per slot). Endpoints '
                             'match the plain variant exactly '
                             '(all-masked -> mask_*_emb; k=0 -> clean), '
                             'so shared/mg ckpts warm-start cleanly. '
                             'Uses free token id n_normal_tokens-1 '
                             '(instrument-padding range; unreachable in '
                             'data and excluded from sampling) -- no '
                             'vocab change. Carried in the ckpt as the '
                             'token_level_mask_flag buffer; inference '
                             'auto-detects and enables confidence-based '
                             'per-token re-masking across rounds. '
                             'melchord (with_velocity=False) only.')
    parser.add_argument('--mask_revealed_query_loss', type=int, default=0,
                        help='1 = score the query loss ONLY where the '
                             'query slot did not already hand the model '
                             'its own target. The slot is both the '
                             'conditioning input and the thing being '
                             'predicted, so at k=0 (and, under A.4, at '
                             'every token that survived the draw) the '
                             'target is a free copy. D3PM / MDLM / '
                             'MaskGIT all score corrupted positions '
                             'only; we did not, which lets the copy '
                             'path compete for gradient with the '
                             '"infer it from the partner draft" path -- '
                             'the only one that exists at inference. '
                             'Self-conditioned items are kept (their '
                             'slot holds a draft that may be wrong). '
                             'OFF by default. val_loss stays '
                             'comparable across the flag (eval pins '
                             'k=K, where nothing is revealed), but the '
                             'TRAINING objective differs -- so enable '
                             'it for a WHOLE arm-set or none. Run dirs '
                             'get a "qm" marker; carried in the ckpt '
                             'as the mask_revealed_query_loss_flag '
                             'buffer.')
    parser.add_argument('--moe_aux_clean_only', action='store_true',
                        help='Compute the Switch load-balancing loss over '
                             'the CLEAN tokens only, leaving query slots '
                             'out of the balance statistics. Matters at '
                             'query_pairs=-1 (A.9), where ~half the '
                             'tokens are slots and most of those are the '
                             'identical mask vector.')
    parser.add_argument('--slot_sees_prev_frame', action='store_true',
                        help='Let each query slot read the clean rows '
                             'that PREDICT its frame (content up to t-1, '
                             'both streams). The historical mask stops '
                             'at content t-2, one frame short of what '
                             'the AR head at the same phase sees. A.3f '
                             'alone; A.9 with --query_pairs -1.')
    parser.add_argument('--stale_draft_every', type=int, default=0,
                        help='draw the self-conditioning drafts from a frozen '
                             'copy of the model refreshed every N steps '
                             'instead of the live weights; no drafts before '
                             'step N. 0 = live weights (the paper Duet).')
    parser.add_argument('--sc_ar_free_run', action='store_true', default=False,
                        help='A.12: build the AR-head draft with local_sampling '
                             '(free-running, validity-masked, as the decode '
                             'does) instead of per-position samples from the '
                             'teacher-forced AR logits. See __init__.')
    parser.add_argument('--sc_ar_frac', type=float, default=0.0,
                        help='A.12: share of self-conditioned slots whose '
                             'draft comes from the AR CONTENT HEAD rather '
                             'than the query logits. The decode seeds every '
                             'round from the AR head, so at 0 the slots are '
                             'never trained on the draft distribution they '
                             'actually meet.')
    parser.add_argument('--sc_draft_temp', type=float, default=0.0,
                        help='A.12: sample the self-conditioning draft at '
                             'this temperature instead of taking the argmax '
                             '(0 = argmax, the pre-A.12 behaviour). The '
                             'paper decode commits at temperature 1.0, so an '
                             'argmax draft is sharper than anything the '
                             'slots meet at inference.')
    parser.add_argument('--mask_k_prob', type=float, default=None,
                        help='A.12: rate at which a query pair is drawn at '
                             'the MASK endpoint k=K; the rest are uniform '
                             'over {0..K-1}. Default (unset) is the plain '
                             'uniform draw over {0..K}. At K=1 this reads '
                             '"mask with probability p, draft otherwise", '
                             'and p=0 drops the mask state from training '
                             'entirely -- which is what the symmetric '
                             'one-round decode wants, since its seed round '
                             'reads the clean AR rows and cannot see the '
                             'slots at all. Needs --sc_val, or validation '
                             'measures a state nothing trained.')
    parser.add_argument('--draft_k0', action='store_true', default=False,
                        help='Train every query pair in the leaderless '
                             'joint decode state: both slots drafted, both '
                             'tagged k=0, both scored. Use with '
                             '--self_cond_prob 1 and --sc_val.')
    parser.add_argument('--residual_refine', action='store_true',
                        default=False,
                        help='A query slot outputs its stream\'s AR context '
                             'for the same frame plus a zero-initialised '
                             'correction read off the slot, so the refine '
                             'starts exactly at AR-heads-only and moves '
                             'away only where reading the partner helps.')
    parser.add_argument('--query_onset_weight', type=float, default=0.0,
                        help='Draw training query frames with weight 1 + w * '
                             '(share of items with an onset in either stream '
                             'at the frame) instead of uniformly. 0 = uniform.')
    parser.add_argument('--joint_frame', type=str, default='',
                        choices=['', 's1', 'random', 'masked'],
                        help='Produce frame t of BOTH streams in one local '
                             'decoder pass over the merged frame, read off '
                             'the two streams\' rows (no leader). s1 = the '
                             'corpus note order the backbone trained on, '
                             'random = a fresh order per frame (both: the '
                             'streams must be on different programs). '
                             'masked = no order: a fixed grid of note slots '
                             'filled by masked prediction over A3_MASK_STEPS '
                             'rounds, most confident first.')
    parser.add_argument('--jm_edit_prob', type=float, default=0.0,
                        help='joint_frame=masked only: self-correction '
                             'training. Each masked slot takes the model\'s '
                             'own (no-grad) sample with this prob, and every '
                             'slot is scored, so visible notes may be wrong '
                             'and the model learns to fix them (decode: '
                             'A3_MASK_EDIT, A3_MASK_REFINE_MODE=edit).')
    parser.add_argument('--jm_separable', type=int, default=0,
                        help='joint_frame=masked + partner_drop_prob only: the '
                             'partner-dropped items also get a block-diagonal '
                             'local attention mask, so each stream learns its '
                             'frame with no partner at either level (solo '
                             'decode A3_SOLO=1, export_single_stream.py)')
    parser.add_argument('--jm_diffusion', type=int, default=0,
                        help='joint_frame=masked only: train the masked frame '
                             'as proper discrete (absorbing) diffusion, '
                             'block = frame, AR across frames: t ~ U[jm_t_min, '
                             'jm_t_max] per frame, each slot masked with prob '
                             't, masked CE weighted 1/t (NELBO). Decode with '
                             'A3_MASK_ORDER=ancestral.')
    parser.add_argument('--global_joint_attn', type=int, default=0,
                        help='1: every global layer attends with one softmax '
                             'over both streams (per-stream Q/K/V/O, MM-DiT / '
                             'MoT style) instead of the gated intra + cross + '
                             'frame passes; partner dropout masks the '
                             'partner\'s keys. 2: the same, with the cross '
                             'and frame gates as log-biases on the partner\'s '
                             'keys inside the softmax (closed at init)')
    parser.add_argument('--ema_decay', type=float, default=0.0,
                        help='EMA of the weights (e.g. 0.9999), used for '
                             'validation and saved as ema_state_dict, which '
                             'the decode loads (A3_EMA=0 to decode the live '
                             'weights); 0 = off')
    parser.add_argument('--dual_local', type=int, default=0,
                        help='1 = per-stream local embedding / encoder / '
                             'decoder / output layer (the two-backbone '
                             'Duet, duet_experts); 0 = shared, as the paper')
    parser.add_argument('--stream_ln', type=int, default=0,
                        help='1 = per-stream LayerNorms in every global '
                             'layer (two-backbone Duet)')
    parser.add_argument('--freeze_local', type=int, default=0,
                        help='1 = freeze the local modules of both streams '
                             '(frozen-vs-trainable ablation); 2 = freeze only '
                             'the local embedding + encoder, train the decoder')
    parser.add_argument('--no_query', type=int, default=0,
                        help='1 = no draft / query slots: train and decode '
                             'the AR rows only (needs --joint_frame masked)')
    parser.add_argument('--moe_z_loss_weight', type=float, default=0.0,
                        help='router z-loss weight (ST-MoE, e.g. 1e-3); 0 = off')
    parser.add_argument('--moe_drop_upcycle', type=float, default=0.0,
                        help='warm start only: in every expert re-initialise '
                             'this share of the FFN neurons (a different '
                             'random subset per expert, drawn from the '
                             'pretrained matrix statistics), so the copied '
                             'experts start different (Drop-Upcycling); 0 = off')
    parser.add_argument('--jm_t_min', type=float, default=0.0,
                        help='--jm_diffusion noise range (BD3-LM clipping; '
                             '0..1 is the plain NELBO)')
    parser.add_argument('--jm_t_max', type=float, default=1.0)
    parser.add_argument('--jm_edit_weight', type=float, default=1.0,
                        help='weight of the visible-slot (keep/fix) term '
                             'under --jm_edit_prob')
    parser.add_argument('--partner_drop_prob', type=float, default=0.0,
                        help='per item, drop the other stream (all '
                             'cross-stream gates 0) with this prob in '
                             'training, for partner guidance at decode '
                             '(A3_PARTNER_CFG)')
    parser.add_argument('--hold_tokens', type=int, default=0,
                        help='Prefix every frame of both streams with up to '
                             'N held notes (pitches still sounding from an '
                             'earlier onset), so each frame states what is '
                             'sounding; derived on the fly, never scored, '
                             'forced at decode. 0 = off.')
    parser.add_argument('--sc_val', action='store_true', default=False,
                        help='A.12: present VALIDATION the draft state '
                             'instead of the masked one -- run the probe '
                             'in eval, draft every slot, pin k=0. Drafts '
                             'are argmax regardless of --sc_draft_temp so '
                             'val_loss stays deterministic. Use whenever '
                             'the mask state is untrained; note val_loss '
                             'is then on its own scale and NOT comparable '
                             'with the rest of the A family (val_ar_loss_'
                             'content still is).')
    parser.add_argument('--downbeat_map', default=None,
                        help='path to a .downbeats.pt from '
                             'build_downbeat_map.py, so training windows '
                             'start on REAL bar lines. Default: the file '
                             'beside the mod_b dataset. Absent, the loader '
                             'keeps offset %% 16, which is not a bar line '
                             'after an irregular bar -- 46.5%% of POP909 '
                             'beats are in that region.')
    parser.add_argument('--sym_k', action='store_true', default=False,
                        help='A.12 symmetric update: draw ONE level per '
                             'query pair and give it to BOTH slots, so '
                             'every pair sits on a diagonal (k, k) state. '
                             'Those are the only states the parallel '
                             'refine decode visits; an independent draw '
                             'spends half its pairs on the leader/follower '
                             'shape that belongs to the ctc decode. '
                             'Mutually exclusive with --cond_slot_prob.')
    parser.add_argument('--sc_k_consistent', action='store_true',
                        default=False,
                        help='A.12: for self-conditioned slots, mask at k=K '
                             'only instead of drawing a Bernoulli coin at '
                             'rate k/K, so every k<K carries the WHOLE draft '
                             'tagged with its round -- which is the only '
                             'thing the decode ever puts in a slot. Without '
                             'it half the drafts are discarded before the '
                             'model sees them.')
    parser.add_argument('--agree_head', action='store_true', default=False,
                        help='A.11: partner-agreement discrimination head on '
                             'the conditional-slot pairs. Needs '
                             '--cond_slot_prob > 0.')
    parser.add_argument('--bridge_warmup_steps', type=int, default=0,
                        help='Staged alignment: for this many steps update '
                             'only the bridge parameters (gates, cross-pair '
                             'low-rank Q/K/V, router prior, draft embeddings, '
                             'shared experts); the experts start after. 0 = off.')
    parser.add_argument('--backbone_lr_mult', type=float, default=1.0,
                        help='Staged alignment: LR multiplier of the non-bridge '
                             '(expert) parameters relative to --max_lr.')
    parser.add_argument('--shared_experts', type=int, default=0,
                        help='The last N experts of each MoE pool are shared '
                             'backbone copies (make_shared_expert_init.py); '
                             'they count as bridge parameters.')
    parser.add_argument('--cross_lora_rank', type=int, default=0,
                        help='Give the two cross-stream pathways their own '
                             'Q/K/V projections as rank-r corrections of '
                             'the per-stream ones (W^{ab} = W^b + B A; see '
                             'M2CDuetBlockLayer). 0 = shared projections, '
                             'the default block. Orthogonal to the family: '
                             'the run name gets an L<r> suffix.')
    parser.add_argument('--moe_expert_lora_rank', type=int, default=0,
                        help='Experts as rank-r low-rank adaptations of ONE '
                             'shared feed-forward network (fc1_base/fc2_base '
                             '+ per-expert B A on each map; see '
                             'SimpleMoEFFN) instead of E full copies. 0 = '
                             'full copies, the default. Orthogonal to the '
                             'family: the run name gets an E<r> suffix.')
    parser.add_argument('--moe_freeze_base_ffn', type=int, default=1,
                        help='With --moe_expert_lora_rank: keep the shared '
                             'base FFN at its pretrained weights and train '
                             'only the per-expert deltas (1, default: the '
                             'LoRA convention) or fine-tune the base too (0).')
    parser.add_argument('--agree_decoy_prob', type=float, default=0.5,
                        help='A.11: share of conditional-slot pairs whose '
                             'committed leader is swapped for a lagged frame.')
    parser.add_argument('--agree_loss_weight', type=float, default=0.3,
                        help='A.11: weight on the detection cross-entropy. '
                             'Keep it small -- the audio-visual literature '
                             'reports hard temporal negatives degrading '
                             'downstream features when over-weighted.')
    parser.add_argument('--cond_slot_prob', type=float, default=0.0,
                        help='A.3c: probability per (item, pair) that the '
                             'two slots are drawn in the commit-then-'
                             'condition regime (one committed at k=0, the '
                             'other masked at k=K, leader uniform) instead '
                             'of the independent uniform draw. Trains the '
                             'conditional p(follower | history, leader) '
                             'directly; decode with A3_SCHEDULE=ctc_*.')
    parser.add_argument('--query_pairs', type=int, default=1,
                        help='Q: how many DISTINCT frames each training '
                             'forward supervises at the query slots. '
                             'Q=1 (default) is the historical behaviour '
                             'and is reproduced bit-for-bit. Q>1 '
                             'appends Q query pairs, each with its own '
                             'visibility window, its own (k_m, k_c) '
                             'draw and its own loss, so the frame pass '
                             'gets Qx the gradient for a few percent '
                             'more attention (L: 2T+2 -> 2T+2Q; at '
                             'TRAIN_LENGTH=384, Q=8 is +2%% sequence, '
                             '+3.7%% attention). Pairs are blind to each '
                             'other. Training-only: inference decodes '
                             'one frame at a time, so parameters, the '
                             'ckpt and the decode path are unchanged, '
                             'and validation stays at Q=1 so val_loss '
                             'remains comparable. Run dirs get a "qN" '
                             'marker for Q>1.')
    parser.add_argument('--fresh_schedule', action='store_true', default=False)
    args = parser.parse_args()

    n_gpus = max(torch.cuda.device_count(), 1)
    gnl = args.global_num_layers
    if gnl is None:
        gnl = 12 if args.model_size == 'large' else 6

    task = get_task(args.task)
    mod_a_path = args.mod_a_path if args.mod_a_path is not None else task.mod_a_path
    mod_b_path = args.path_to_dataset if args.path_to_dataset is not None else task.mod_b_path

    def derive_model_abbr(a):
        """ONE abbreviation per model configuration -- the run-dir name.

        Names come from the codename ledger in VARIANTS.md. The old
        concatenated flag markers (mg/tk/qm/qN) are ABOLISHED
        (2026-08-31): a run dir carries its model's name, and the name
        is DERIVED from the flags so mismatched configs still can never
        auto-resume into each other. Suffixes appear only for
        non-default settings (K != 4; A.6 at Q != 8).
        """
        if getattr(a, 'query_block', 1) > 1:
            # A.8 = A.3 scaffold + block. The block is ORTHOGONAL to the
            # corruption kernel, so a block run on A.7's decoy kernel is
            # a DIFFERENT model and must not share A.8's run dir.
            fam = 'A8d' if a.decoy_corruption else 'A8'
        elif a.decoy_corruption:
            fam = 'A7'                         # A.7 = A.3 scaffold +
                                               # lag-graded decoy corruption
                                               # (init rejects combining it
                                               # with tk/qm flags)
        elif a.token_level_mask and a.mask_revealed_query_loss:
            fam = 'A4'                         # A.4 = A.5 + token corruption
        elif a.token_level_mask:
            fam = 'A4legacy'                   # deprecated: token corruption
                                               # without A.5's loss -- the
                                               # bugged first run's config
        elif a.mask_revealed_query_loss and a.query_pairs > 1:
            fam = 'A6'
        elif a.mask_revealed_query_loss:
            fam = 'A5'
        elif a.slot_sees_prev_frame and a.query_pairs < 0:
            fam = 'A9'                         # A.9 = A.3 kernel, slot sees
                                               # t-1, a query pair at EVERY
                                               # frame, A.3 decode
        elif (getattr(a, 'sc_ar_frac', 0.0) > 0
              or getattr(a, 'sc_k_consistent', False)):
            fam = 'A12fr' if getattr(a, 'sc_ar_free_run', False) else 'A12'
                                               # AR-head self-conditioning
                                               # drafts (the decode's own
                                               # seed distribution)
        elif getattr(a, 'agree_head', False):
            fam = 'A11'                        # conditional slots + the
                                               # partner-agreement head
        elif a.slot_sees_prev_frame and a.cond_slot_prob > 0:
            fam = 'A3fc'                       # A.3f + conditional slots
        elif a.slot_sees_prev_frame:
            fam = 'A3f'                        # A.3 + the t-1 mask fix only
        elif a.cond_slot_prob > 0:
            fam = 'A3c'                        # A.3 + conditional slots
        elif a.query_pairs < 0:
            fam = 'A3qall'                     # every frame, old mask
        elif a.query_pairs > 1:
            fam = f'A3q{a.query_pairs}'        # unnamed combo, kept unique
        else:
            fam = 'A3'
        # E6 ablation arms = departures from the per-part-gate default.
        if a.moe_num_experts == 1:
            arm = 'D1'                         # dense / no MoE
        elif a.moe_modality_hard_route:
            arm = 'D2'                         # imposed split
        elif not a.moe_modality_gates:
            arm = 'D3'                         # shared gate ('A2' pre
                                               # 2026-09-03 renaming)
        else:
            arm = ''                           # the default model (arm
                                               # code D0 in E6 tables)
        if a.moe_modality_bias:
            arm += 'mb'
        abbr = arm + fam
        if a.diffusion_K != 4:
            abbr += f'K{a.diffusion_K}'
        if fam == 'A6' and a.query_pairs != 8:
            abbr += f'q{a.query_pairs}'
        if fam.startswith('A8') and a.query_block != 4:
            abbr += f'b{a.query_block}'
        if getattr(a, 'cross_lora_rank', 0) > 0:
            abbr += f'L{a.cross_lora_rank}'      # cross-pair low-rank
                                               # projections (any family)
        if getattr(a, 'moe_expert_lora_rank', 0) > 0:
            abbr += f'E{a.moe_expert_lora_rank}'  # low-rank experts over
                                               # one shared FFN
        if getattr(a, 'residual_refine', False):
            abbr += 'R'                        # slot = AR row + correction
        if getattr(a, 'hold_tokens', 0):
            abbr += f'H{a.hold_tokens}'        # held-note prefix per frame
        if getattr(a, 'query_onset_weight', 0) > 0:
            abbr += f'O{a.query_onset_weight:g}'  # onset-weighted query frames
        if getattr(a, 'joint_frame', ''):
            abbr += 'J' if a.joint_frame == 's1' else 'Jr'   # joint frame head
        return abbr

    tag = f'_{args.run_tag}' if args.run_tag else ''
    if args.time_rope_aligned and args.legacy_slot_rope:
        raise SystemExit('--time_rope_aligned and --legacy_slot_rope are '
                         'mutually exclusive (v1.2 vs v1.0).')
    scheme_version = ('v1.2' if args.time_rope_aligned
                      else 'v1.0' if args.legacy_slot_rope else 'v1.1')
    model_abbr = args.model_abbr or derive_model_abbr(args)
    # MELCHORD_TAG must be in the name: it selects a DIFFERENT corpus
    # (data/pop909_*_v2<tag>.pt) under the same task, and the sbatch
    # wrapper's RUN_DIR carries it. Without it here, ckpt_dir =
    # ckpt/<model_name> is not the directory the wrapper checks for
    # last.ckpt, so a requeue after the time cap restarts at step 0
    # instead of resuming -- and two corpora share one run directory.
    # Appended unconditionally, exactly as the wrapper does -- the two
    # spellings must not diverge on any path.
    default_name = (f"m2c_duet_block_diffusion_{scheme_version}_{args.model_size}_"
                    f"gnl{gnl}_{model_abbr}_{task.name}{MELCHORD_TAG}{tag}_"
                    f"batch_{args.batch_size * n_gpus}_schedule")
    model_name = args.model_name if args.model_name is not None else default_name

    print(f'[task] {task.name}  mod_a={task.mod_a_label}  mod_b={task.mod_b_label}')

    net = M2CDuetBlockDiffusion(
        large=(args.model_size == 'large'),
        with_velocity=False,
        moe_num_experts=args.moe_num_experts,
        moe_topk=args.moe_topk,
        moe_intermediate_size=args.moe_intermediate_size,
        global_num_layers=gnl,
        mel_loss_weight=args.mel_loss_weight,
        acc_loss_weight=args.acc_loss_weight,
        preserve_program=args.preserve_program,
        max_lr=args.max_lr,
        lr_total_steps=args.lr_total_steps,
        aux_loss_weight=args.aux_loss_weight,
        silence_augment_prob=args.silence_augment_prob,
        eos_loss_weight=args.eos_loss_weight,
        gate_init_bias=args.gate_init_bias,
        query_loss_weight=args.query_loss_weight,
        diffusion_K=args.diffusion_K,
        slot_rope_aligned=(not args.legacy_slot_rope),
        time_rope_aligned=bool(args.time_rope_aligned),
        self_cond_prob=args.self_cond_prob,
        moe_modality_bias=bool(args.moe_modality_bias),
        moe_modality_gates=bool(args.moe_modality_gates),
        moe_modality_hard_route=bool(args.moe_modality_hard_route),
        token_level_mask=bool(args.token_level_mask),
        mask_revealed_query_loss=bool(args.mask_revealed_query_loss),
        query_pairs=args.query_pairs,
        decoy_corruption=bool(args.decoy_corruption),
        decoy_mask_residual=args.decoy_mask_residual,
        decoy_lag_bins=[tuple(int(v) for v in b.split(':'))
                        for b in args.decoy_lag_bins.replace('/', ',')
                        .split(',')],
        query_block=args.query_block,
        cond_slot_prob=args.cond_slot_prob,
        sc_ar_frac=args.sc_ar_frac,
        sc_ar_free_run=bool(args.sc_ar_free_run),
        sc_draft_temp=args.sc_draft_temp,
        stale_draft_every=args.stale_draft_every,
        sc_k_consistent=bool(args.sc_k_consistent),
        sym_k=bool(args.sym_k),
        mask_k_prob=args.mask_k_prob,
        sc_val=bool(args.sc_val),
        draft_k0=bool(args.draft_k0),
        residual_refine=bool(args.residual_refine),
        hold_tokens=args.hold_tokens,
        query_onset_weight=args.query_onset_weight,
        joint_frame=args.joint_frame,
        partner_drop_prob=args.partner_drop_prob,
        jm_edit_prob=args.jm_edit_prob,
        jm_edit_weight=args.jm_edit_weight,
        jm_separable=bool(args.jm_separable),
        jm_diffusion=bool(args.jm_diffusion),
        jm_t_min=args.jm_t_min,
        jm_t_max=args.jm_t_max,
        global_joint_attn=args.global_joint_attn,
        ema_decay=args.ema_decay,
        moe_z_loss_weight=args.moe_z_loss_weight,
        no_query=bool(args.no_query),
        dual_local=bool(args.dual_local),
        stream_ln=bool(args.stream_ln),
        freeze_local=int(args.freeze_local),
        bridge_warmup_steps=args.bridge_warmup_steps,
        backbone_lr_mult=args.backbone_lr_mult,
        shared_experts=args.shared_experts,
        agree_head=bool(args.agree_head),
        cross_lora_rank=args.cross_lora_rank,
        moe_expert_lora_rank=args.moe_expert_lora_rank,
        moe_freeze_base_ffn=bool(args.moe_freeze_base_ffn),
        agree_decoy_prob=args.agree_decoy_prob,
        agree_loss_weight=args.agree_loss_weight,
    )
    print(f'[scheme] {scheme_version}: slot_rope_aligned={not args.legacy_slot_rope}  '
          f'time_rope_aligned={bool(args.time_rope_aligned)}  '
          f'self_cond_prob={args.self_cond_prob}  '
          f'moe_modality_bias={bool(args.moe_modality_bias)}'
          f'{" (A.2.moe_improved)" if args.moe_modality_bias else ""}  '
          f'moe_modality_gates={bool(args.moe_modality_gates)}'
          f'{" (A.2.moe_permod)" if args.moe_modality_gates else ""}  '
          f'moe_modality_hard_route={bool(args.moe_modality_hard_route)}'
          f'{" (A.2.moe_hardroute)" if args.moe_modality_hard_route else ""}  '
          f'token_level_mask={bool(args.token_level_mask)}'
          f'{" (A.4)" if args.token_level_mask else ""}\n'
          f'mask_revealed_query_loss='
          f'{bool(args.mask_revealed_query_loss)}  '
          f'query_pairs={args.query_pairs}  '
          f'slot_sees_prev_frame={args.slot_sees_prev_frame}  '
          f'moe_aux_clean_only={args.moe_aux_clean_only}  '
          f'cond_slot_prob={args.cond_slot_prob}  '
          f'agree_head={args.agree_head}  sc_ar_frac={args.sc_ar_frac}  '
          f'cross_lora_rank={args.cross_lora_rank}  '
          f'moe_expert_lora_rank={args.moe_expert_lora_rank}'
          f'{" (freeze base)" if args.moe_freeze_base_ffn else ""}  '
          f'sc_draft_temp={args.sc_draft_temp}  '
          f'sc_k_consistent={bool(args.sc_k_consistent)}  '
          f'sym_k={bool(args.sym_k)}  '
          f'mask_k_prob={args.mask_k_prob}  sc_val={bool(args.sc_val)}  '
          f'draft_k0={bool(args.draft_k0)}  '
          f'residual_refine={bool(args.residual_refine)}  '
          f'hold_tokens={args.hold_tokens}  '
          f'query_onset_weight={args.query_onset_weight}  '
          f'joint_frame={args.joint_frame or "off"}  '
          f'partner_drop_prob={args.partner_drop_prob}  '
          f'jm_edit_prob={args.jm_edit_prob}  jm_separable={bool(args.jm_separable)}  '
          f'jm_diffusion={bool(args.jm_diffusion)}'
          f'{f" (t in [{args.jm_t_min}, {args.jm_t_max}])" if args.jm_diffusion else ""}  '
          f'global_joint_attn={args.global_joint_attn}  ema_decay={args.ema_decay}  '
          f'moe_z_loss_weight={args.moe_z_loss_weight}  no_query={bool(args.no_query)}  '
          f'moe_drop_upcycle={args.moe_drop_upcycle}'
          f'{f" (weight {args.jm_edit_weight})" if args.jm_edit_prob > 0 else ""}'
          f'{" (A.12)" if args.sc_ar_frac > 0 or args.sc_k_consistent else ""}  '
          f'aux_loss_weight={args.aux_loss_weight}  '
          f'query_loss_weight={args.query_loss_weight}  '
          f'query_block={args.query_block}'
          f'{" (A.8)" if args.query_block > 1 else ""}  '
          f'decoy_corruption={bool(args.decoy_corruption)}'
          f'{" (A.7)" if args.decoy_corruption else ""}'
          f'{f"  decoy_lag_bins={args.decoy_lag_bins}  decoy_mask_residual={args.decoy_mask_residual}" if args.decoy_corruption else ""}')
    print(f'Architecture: M2CDuetBlockDiffusion (A.3)  K={args.diffusion_K}  '
          f'3-pass (intra/cross/frame) + 2 gates + query slots with per-item '
          f'noise levels + k-embedding')
    print(f'Global depth: {gnl}   gate_init_bias: {args.gate_init_bias}   '
          f'query_loss_weight: {args.query_loss_weight}')

    # Windows snap to REAL bar lines when a downbeat map exists beside
    # the dataset. Without it the loader falls back to offset %% 16,
    # which stops being a bar line after an irregular bar -- 46.5% of
    # POP909's beats sit in that region. Built by build_downbeat_map.py;
    # --downbeat_map overrides the default location.
    db_map = args.downbeat_map or (
        os.path.splitext(mod_b_path)[0] + '.downbeats.pt')
    train_set = FramedDataset(mod_b_path, TRAIN_LENGTH,
                              args.batch_size, split='train',
                              mel_path=mod_a_path, downbeat_path=db_map)
    val_set = FramedDataset(mod_b_path, TRAIN_LENGTH,
                            args.batch_size, split='val',
                            mel_path=mod_a_path, downbeat_path=db_map)
    train_set_loader = DataLoader(train_set, batch_size=None, num_workers=0)
    val_set_loader = DataLoader(val_set, batch_size=None, num_workers=0)

    global_batch = args.batch_size * n_gpus
    steps_per_epoch = max(1, train_set.valid_song_count // global_batch)
    if args.lr_total_steps is not None:
        implied_epochs = args.lr_total_steps / max(1, steps_per_epoch)
        print(f'[lr] valid_train_songs={train_set.valid_song_count}  '
              f'global_batch={global_batch}  steps_per_epoch={steps_per_epoch}  '
              f'lr_total_steps={args.lr_total_steps}  '
              f'implied_epochs={implied_epochs:.2f}')

    ckpt_dir = args.ckpt_dir or f'ckpt/{model_name}'
    # {step} in the filename is NOT cosmetic. With an iterable dataset
    # the epoch counter can sit at 00 for the whole run, so filenames
    # built from (epoch, rounded val_loss) alone COLLIDE whenever two
    # checkpoints round to the same 5-decimal val_loss -- and with
    # enable_version_counter=False Lightning then OVERWRITES the file:
    # best_k_models ends up holding two entries that point at one file
    # on disk (observed on the first A.5 run: save_top_k=2, one
    # val-tagged file). The strictly increasing step makes every save
    # path unique. Keep {step} BEFORE {val_loss}: resolve_best_ckpt
    # parses the metric tag at the END of the filename.
    checkpoint_callback = L.callbacks.ModelCheckpoint(
        monitor='val_loss', save_top_k=args.save_top_k, save_last=True,
        enable_version_counter=False,
        dirpath=ckpt_dir,
        filename=model_name + '.{epoch:02d}.{step}.{val_loss:.5f}',
    )

    if n_gpus > 1:
        import importlib
        strategies = importlib.import_module(L.__name__ + '.strategies')
        import datetime
        # 20 minutes, not 2 hours. This timeout is how long a rank
        # waits for its partners on a collective, so it is also how long
        # the job burns when one rank DIES rather than lags: job 238154
        # lost five hours with rank 0 already dead of a CUDA error while
        # rank 1 sat in a BROADCAST. Nothing here legitimately blocks
        # for twenty minutes -- the longest real wait is the first
        # validation -- so a shorter value costs nothing and turns a
        # wasted allocation into a fast failure.
        strategy = strategies.DDPStrategy(
            timeout=datetime.timedelta(minutes=20),
            find_unused_parameters=True,
        )
    else:
        strategy = 'auto'

    extra_callbacks = []
    # Second best-1 on the CLEAN-ROW loss alone (2026-09-10). val_loss
    # sums AR + query_loss_weight * query + aux; the query term can keep
    # improving for hundreds of epochs while the clean-row AR loss
    # overfits POP909 (811 songs, 101 steps/epoch: the slot-free A.1
    # melchord run bottoms at ~10 epochs and then doubles). A
    # val_loss-selected file may therefore carry an overfit AR head.
    # Written into <run>/best_ar/ so resolve_best_ckpt never finds two
    # monitored metrics in one directory; point CKPT_* at that subdir
    # to evaluate the AR-selected weights instead.
    extra_callbacks.append(L.callbacks.ModelCheckpoint(
        monitor='val_ar_loss_content', save_top_k=1, save_last=False,
        enable_version_counter=False,
        dirpath=os.path.join(ckpt_dir, 'best_ar'),
        filename=model_name + '.{epoch:02d}.{step}.{val_ar_loss_content:.5f}',
    ))
    if args.step_ckpt_every > 0:
        # Insurance against a monotonically worsening val_loss. With
        # save_top_k on val_loss, a run whose val_loss bottoms early
        # (A.6, A.8: from ~10k of 75k steps) never writes another
        # best-k file, and last.ckpt was observed frozen at the last
        # best-k save -- so the converged weights simply did not exist
        # on disk. This callback has no monitor: it writes the newest
        # weights every N steps and keeps only that one. The filename
        # carries no val_ tag, so resolve_best_ckpt never auto-selects
        # it; pass the file explicitly to use it.
        extra_callbacks.append(L.callbacks.ModelCheckpoint(
            dirpath=ckpt_dir,
            filename=model_name + '.rolling.{step}',
            every_n_train_steps=args.step_ckpt_every,
            save_top_k=1, monitor=None, save_last=False,
            enable_version_counter=False,
        ))
    if args.moe_monitor_every_n_steps > 0:
        from moe_routing_monitor import MoERoutingMonitor
        extra_callbacks.append(
            MoERoutingMonitor(
                every_n_steps=args.moe_monitor_every_n_steps,
                n_samples=args.moe_monitor_n_samples,
            ).as_callback()
        )
    if args.val_gen_every > 0:
        from val_generate import ValGenerate
        extra_callbacks.append(ValGenerate(
            val_set, args.val_gen_dir or os.path.join('temp', 'val_gen', model_name),
            every=args.val_gen_every, n=args.val_gen_n).as_callback())
    if args.dump_samples_dir is not None:
        from dump_train_samples import DumpInputSamplesCallback
        extra_callbacks.append(
            DumpInputSamplesCallback(
                out_dir=args.dump_samples_dir,
                n_samples=args.dump_samples_n,
                max_polyphony=args.max_polyphony,
                every_n_epochs=args.dump_samples_every_n_epochs,
            ).as_callback()
        )

    trainer = L.Trainer(
        devices=n_gpus,
        precision=(os.environ.get('PRECISION') or ('bf16-mixed' if torch.cuda.is_available() else 32)),
        max_steps=(args.lr_total_steps if args.lr_total_steps is not None else MAX_STEPS),
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        callbacks=[checkpoint_callback] + extra_callbacks,
        val_check_interval=args.val_check_interval,
        limit_val_batches=args.limit_val_batches,
        check_val_every_n_epoch=None,
        gradient_clip_val=(args.gradient_clip_val if args.gradient_clip_val > 0 else None),
        # ACCUM_GRAD=n: n micro-batches per optimizer step (one Colab GPU
        # standing in for several cluster GPUs; max_steps counts updates)
        accumulate_grad_batches=int(os.environ.get('ACCUM_GRAD') or 1),
        logger=(
            WandbLogger(
                name=model_name, project='MusicMOE',
                save_dir=args.wandb_dir,
                config={
                    'batch_size': args.batch_size,
                    'model_size': args.model_size,
                    'train_length': TRAIN_LENGTH,
                    'variant': 'm2c_duet_block_diffusion',
                    'task': task.name,
                    'mod_a_label': task.mod_a_label,
                    'mod_b_label': task.mod_b_label,
                    'global_num_layers': gnl,
                    'moe_num_experts': args.moe_num_experts,
                    'moe_topk': args.moe_topk,
                    'gate_init_bias': args.gate_init_bias,
                    'query_loss_weight': args.query_loss_weight,
                    'diffusion_K': args.diffusion_K,
                    'slot_rope_aligned': not args.legacy_slot_rope,
                    'self_cond_prob': args.self_cond_prob,
                    'moe_modality_bias': bool(args.moe_modality_bias),
                    'moe_modality_gates': bool(args.moe_modality_gates),
                    'moe_modality_hard_route': bool(
                        args.moe_modality_hard_route),
                    'token_level_mask': bool(args.token_level_mask),
                    'mask_revealed_query_loss':
                        bool(args.mask_revealed_query_loss),
                    'query_pairs': args.query_pairs,
                    'slot_sees_prev_frame': bool(args.slot_sees_prev_frame),
                    'cond_slot_prob': args.cond_slot_prob,
                    'sc_ar_frac': args.sc_ar_frac,
                    'sc_ar_free_run': bool(args.sc_ar_free_run),
                    'sc_draft_temp': args.sc_draft_temp,
                    'stale_draft_every': args.stale_draft_every,
                    'sc_k_consistent': bool(args.sc_k_consistent),
                    'sym_k': bool(args.sym_k),
                    'mask_k_prob': args.mask_k_prob,
                    'sc_val': bool(args.sc_val),
                    'draft_k0': bool(args.draft_k0),
                    'residual_refine': bool(args.residual_refine),
                    'hold_tokens': args.hold_tokens,
                    'query_onset_weight': args.query_onset_weight,
                    'joint_frame': args.joint_frame,
                    'jm_edit_prob': args.jm_edit_prob,
                    'jm_edit_weight': args.jm_edit_weight,
                    'jm_separable': bool(args.jm_separable),
                    'jm_diffusion': bool(args.jm_diffusion),
                    'jm_t_min': args.jm_t_min,
                    'jm_t_max': args.jm_t_max,
                    'global_joint_attn': args.global_joint_attn,
                    'ema_decay': args.ema_decay,
                    'moe_z_loss_weight': args.moe_z_loss_weight,
                    'no_query': bool(args.no_query),
                    'moe_drop_upcycle': args.moe_drop_upcycle,
                    'agree_head': bool(args.agree_head),
                    'cross_lora_rank': args.cross_lora_rank,
                    'moe_expert_lora_rank': args.moe_expert_lora_rank,
                    'moe_freeze_base_ffn': bool(args.moe_freeze_base_ffn),
                    'agree_decoy_prob': args.agree_decoy_prob,
                    'agree_loss_weight': args.agree_loss_weight,
                    'moe_aux_clean_only': bool(args.moe_aux_clean_only),
                    'aux_loss_weight': args.aux_loss_weight,
                    'query_block': args.query_block,
                    'decoy_corruption': bool(args.decoy_corruption),
                    'decoy_mask_residual': args.decoy_mask_residual,
                    'decoy_lag_bins': args.decoy_lag_bins,
                    'run_tag': args.run_tag,
                    'model_abbr': model_abbr,
                },
            ) if args.wandb else TensorBoardLogger('tb_logs', name=model_name)
        ),
        num_sanity_val_steps=0 if args.checkpoint_path is not None else 2,
        strategy=strategy,
    )
    ckpt_path_for_resume = None
    if args.checkpoint_path is not None:
        loaded = torch.load(args.checkpoint_path, map_location='cpu',
                             weights_only=False)
        has_lightning_meta = (
            isinstance(loaded, dict)
            and 'pytorch-lightning_version' in loaded
        )
        if has_lightning_meta and not args.fresh_schedule:
            print(f'[resume] full Lightning ckpt at {args.checkpoint_path}')
            ckpt_path_for_resume = args.checkpoint_path
        else:
            if has_lightning_meta and args.fresh_schedule:
                print(f'[fresh-schedule] loading model weights only from '
                       f'{args.checkpoint_path}')
            else:
                print(f'[init] bare warm-start ckpt at {args.checkpoint_path}')
            sd = loaded['state_dict'] if isinstance(loaded, dict) and 'state_dict' in loaded else loaded
            # Drop incoming scheme-flag buffers: warm-starting from a
            # ckpt trained under another rope scheme (e.g. an A.1 ckpt,
            # or a v1.1 A.2 run via --fresh_schedule) must not silently
            # override the scheme this run's CLI declared -- the
            # [scheme] line above prints BEFORE this load and would lie.
            sd = dict(sd)
            # ...and the same for EVERY config buffer (*_flag, jf_prog):
            # an init ckpt written by this class carries all of them at
            # their defaults, and loading those silently turned off
            # e.g. jm_diffusion and joint_frame for the 2026-11-25 POP909
            # gatedjoint run (training read the 0 flag; the decode
            # rebuilt the model without the masked frame). The run's
            # own CLI values stay; the *_init_flag ones restart at 0,
            # so their one-time inits run on the warm-started weights.
            dropped = [k for k in sd if k.endswith('_flag') or k == 'jf_prog']
            for k in dropped:
                sd.pop(k)
            if dropped:
                print(f'[init] kept this run\'s config: ignored {len(dropped)} '
                      f'flag buffers of the warm-start ckpt')
            # A.2.moe_permod warm start: a ckpt carrying only the shared
            # gate.weight (the init ckpt, or a trained shared-gate run)
            # seeds BOTH per-modality gates with it, so the gates start
            # identical and diverge only from their streams' gradients
            # (the q_m/q_c warm-start convention).
            if args.moe_modality_gates:
                n_remap = 0
                for k in [k for k in sd if k.endswith('ffn.gate.weight')]:
                    base = k[: -len('gate.weight')]
                    for tgt in ('gate_m.weight', 'gate_c.weight'):
                        if base + tgt not in sd:
                            sd[base + tgt] = sd[k].clone()
                            n_remap += 1
                    del sd[k]
                if n_remap:
                    print(f'[init] moe_modality_gates: seeded {n_remap} '
                          f'gate_m/gate_c weights from shared gate.weight')
            # Two-backbone Duet: the warm start must match the CLI's
            # layout exactly, since strict=False would otherwise drop the
            # chord stream's local modules or LayerNorms without a word.
            has_dual = any(k.startswith('local_encoder_c.') for k in sd)
            has_sln = any('.ln_attn.ln_c.' in k for k in sd)
            if has_dual != net.dual_local or has_sln != net.stream_ln:
                raise SystemExit(
                    f'[init] {args.checkpoint_path} has dual_local={has_dual} '
                    f'stream_ln={has_sln}, but this run was built with '
                    f'--dual_local {int(net.dual_local)} --stream_ln '
                    f'{int(net.stream_ln)}. Use the matching init.')
            missing, unexpected = net.load_state_dict(sd, strict=False)
            if missing:
                # Expected: k_emb_m.weight, k_emb_c.weight (zero-init).
                print(f'[init] {len(missing)} missing keys (first few: {missing[:3]})')
            if unexpected:
                print(f'[init] {len(unexpected)} unexpected keys (first few: {unexpected[:3]})')
            if args.moe_drop_upcycle > 0:
                drop_upcycle_experts(net, args.moe_drop_upcycle)
    print(f'[scheme] effective: slot_rope_aligned={net.slot_rope_aligned} '
          f'time_rope_aligned={net.time_rope_aligned} '
          '(after any warm-start load)')

    trainer.fit(net, train_set_loader, val_set_loader,
                ckpt_path=ckpt_path_for_resume)
