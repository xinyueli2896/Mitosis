"""An autoregressive transformer over MIDI RVQ codes, MusicGen-style.

The MIDI codec (midi_rvq.py) turns piano MIDI into K codes per 20 ms
frame, the frame rate and shape of MusicGen's EnCodec 32 kHz codes. This
model is MusicGen's language model on top of it: a decoder-only
transformer that predicts the K codebooks of each frame with the delay
pattern (codebook k is shifted right by k steps, so codebook k of frame f
is predicted after codebooks 0..k-1 of that frame are known), summed
codebook embeddings at the input, and one output head per codebook. A
frame here is the same 20 ms as a MusicGen frame, so a step of this model
lines up with a step of MusicGen.

Training codes are made on the fly by the frozen codec: each window is
encoded with CONTEXT extra frames of real input on each side (the codec
is bidirectional) and the middle FRAMES are kept, so no corpus-wide code
export is needed and stretch / pitch shift augmentation still applies.

  python midi_ar.py train  --codec <codec.ckpt> --data data/<corpus> [--mix_data ...] [--val_data ...]
  python midi_ar.py sample --ckpt <ar.ckpt> --data data/maestro_val_midi --out temp/ar_samples
  python midi_ar.py eval   --ckpt <ar.ckpt> --data data/aria_colab_r --split val --out <json>
"""
import argparse
import datetime
import math
import os

import numpy as np
import pytorch_lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import midi_rvq
from midi_rvq import MixedRollDataset, RollDataset, piece_roll
from preprocess_time_grid import CODEC_MS, Corpus


# ---------------------------------------------------------------- delay pattern

def delay(codes, special):
    """codes [B, T, K] -> [B, T + K - 1, K]; codebook k shifted right by k, the rest `special`."""
    B, T, K = codes.shape
    out = codes.new_full((B, T + K - 1, K), special)
    for k in range(K):
        out[:, k:k + T, k] = codes[..., k]
    return out


def undelay(seq, K):
    """[B, S, K] -> [B, S - K + 1, K], the inverse of delay()."""
    T = seq.shape[1] - K + 1
    return torch.stack([seq[:, k:k + T, k] for k in range(K)], -1)


# ---------------------------------------------------------------- transformer

def rope(x, pos):
    """Rotary position embedding on x [B, H, S, Dh] at positions pos [S]."""
    d = x.shape[-1] // 2
    freq = 1.0 / (10000 ** (torch.arange(d, device=x.device, dtype=torch.float32) / d))
    ang = pos.float()[:, None] * freq[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pos, cache=None):
        """x [B, S, d]; cache: None (training, causal) or a dict holding past k/v (one new step at a time)."""
        B, S, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, S, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        if cache is not None:
            if 'k' in cache:
                k, v = torch.cat([cache['k'], k], 2), torch.cat([cache['v'], v], 2)
            cache['k'], cache['v'] = k, v
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None,
                                           dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, S, D)))
        return x + self.drop(self.ff(self.n2(x)))


class MidiAR(L.LightningModule):
    def __init__(self, codec_ckpt, d=1024, layers=24, heads=16, dropout=0.1, lr=3e-4, total_steps=500000,
                 warmup=4000, context=50, codec_depth=None):
        super().__init__()
        self.save_hyperparameters()
        self.codec = midi_rvq.MidiRVQ.load_from_checkpoint(codec_ckpt, map_location='cpu', weights_only=False)
        self.codec.requires_grad_(False)
        # codec_depth: model only the first N codebooks (a codec trained with quantizer dropout decodes any prefix)
        self.K, self.V = codec_depth or self.codec.hparams.n_q, self.codec.hparams.n_codes
        self.special = self.V  # pad / start token of every codebook
        self.emb = nn.ModuleList([nn.Embedding(self.V + 1, d) for _ in range(self.K)])
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, self.V, bias=False) for _ in range(self.K)])
        for m in (self.emb, self.blocks, self.heads):  # not the codec
            m.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)

    @torch.no_grad()
    def codes(self, roll):
        """Roll windows [B, 3, 88, T + 2C] -> codes of the middle T roll frames [B, T / stride, K]."""
        c = self.hparams.context // self.codec.stride  # context is a whole number of code frames
        self.codec.eval()  # frozen: in train mode its EMA codebooks would update (Lightning re-enters train mode)
        return self.codec.encode(roll)[:, c:roll.shape[-1] - c, :self.K]

    def forward(self, inp, pos=None, caches=None):
        """inp [B, S, K] token ids (delayed) -> logits [B, S, K, V]."""
        if pos is None:
            pos = torch.arange(inp.shape[1], device=inp.device)
        x = sum(e(inp[..., k]) for k, e in enumerate(self.emb))
        for i, b in enumerate(self.blocks):
            x = b(x, pos, None if caches is None else caches[i])
        x = self.norm(x)
        return torch.stack([h(x) for h in self.heads], 2)

    def losses(self, roll):
        tgt = delay(self.codes(roll).long(), self.special)  # [B, S, K]
        inp = torch.cat([torch.full_like(tgt[:, :1], self.special), tgt[:, :-1]], 1)
        logits = self(inp).float()
        mask = tgt != self.special
        ce = F.cross_entropy(logits.permute(0, 3, 1, 2), tgt.masked_fill(~mask, -100), reduction='none')  # [B, S, K]
        per_k = (ce * mask).sum((0, 1)) / mask.sum((0, 1))
        return per_k.mean(), per_k

    def training_step(self, roll, i):
        loss, per_k = self.losses(roll)
        self.log('train_loss', loss, prog_bar=True)
        for k, v in enumerate(per_k):
            self.log(f'train/ce_q{k}', v)
        if getattr(self, '_g_std', None) is not None:  # cp layouts: ~0 means the time axis collapsed
            self.log('train/global_std', self._g_std)
        return loss

    def validation_step(self, roll, i):
        loss, per_k = self.losses(roll)
        self.log('val_loss', loss, sync_dist=True)
        for k, v in enumerate(per_k):
            self.log(f'val/ce_q{k}', v, sync_dist=True)
        return loss

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': no_decay, 'weight_decay': 0.0}],
                                lr=self.hparams.lr, betas=(0.9, 0.95))
        w, n = self.hparams.warmup, self.hparams.total_steps
        f = lambda s: min(1.0, (s + 1) / w) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / n))))
        return [opt], [{'scheduler': torch.optim.lr_scheduler.LambdaLR(opt, f), 'interval': 'step'}]

    # ------------------------------------------------------------ sampling
    @torch.no_grad()
    def generate(self, n_frames, prompt=None, batch=1, temperature=1.0, top_k=250):
        """Codes [B, n_frames, K]: continue `prompt` codes [B, P, K] (or start from nothing) with the delay pattern."""
        K, dev = self.K, self.device
        S = n_frames + K - 1
        seq = torch.full((batch if prompt is None else len(prompt), S, K), self.special, dtype=torch.long, device=dev)
        known = torch.zeros_like(seq, dtype=torch.bool)
        if prompt is not None:
            P = prompt.shape[1]
            d = delay(prompt.to(dev).long(), self.special)
            for k in range(K):
                seq[:, k:k + P, k] = d[:, k:k + P, k]
                known[:, k:k + P, k] = True
        caches = [dict() for _ in self.blocks]
        tok = torch.full_like(seq[:, :1], self.special)  # start token
        for s in range(S):
            logits = self(tok, torch.tensor([s], device=dev), caches)[:, 0].float() / max(temperature, 1e-5)  # [B, K, V]
            if top_k:
                kth = logits.topk(min(top_k, self.V), -1).values[..., -1:]
                logits = logits.masked_fill(logits < kth, -float('inf'))
            nxt = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1).view(-1, K)
            for k in range(K):  # outside codebook k's frames the delay pattern holds the special token
                if not 0 <= s - k < n_frames:
                    nxt[:, k] = self.special
            nxt = torch.where(known[:, s], seq[:, s], nxt)
            seq[:, s] = nxt
            tok = nxt[:, None]
        return undelay(seq, K)


# ---------------------------------------------------------------- cp layout

def _future_mask(n, device, dtype):
    return torch.triu(torch.full((n, n), float('-inf'), device=device), 1).to(dtype)



class PreNormGlobal(nn.Module):
    """Causal pre-norm (Llama-style: RMSNorm, RoPE, SwiGLU) transformer over frame vectors. Deep post-norm RoFormer
    stacks collapsed here (every position the same output); pre-norm is what GPT/Llama, MusicGen and Moshi train."""

    def __init__(self, hidden, layers, heads, inter, max_frames, dropout):
        super().__init__()
        from transformers import LlamaConfig, LlamaModel
        cfg = LlamaConfig(vocab_size=1, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                          num_key_value_heads=heads, intermediate_size=inter, max_position_embeddings=max_frames,
                          attention_dropout=dropout, rms_norm_eps=1e-6, rope_theta=10000.0)
        self.net = LlamaModel(cfg)
        self.net.embed_tokens = None  # inputs are frame vectors

    def forward(self, x, past=None, use_cache=False):
        """x [B, T, h] -> (outputs [B, T, h], cache); causal over T, continuing `past` when given."""
        import transformers
        kw = {'cache' if int(transformers.__version__.split('.')[0]) >= 5 else 'past_key_values': past}
        o = self.net(inputs_embeds=x, use_cache=use_cache, **kw)
        return o.last_hidden_state, past  # a DynamicCache is updated in place


def _kv_cache():
    """A fresh KV cache for incremental decoding. transformers >= 5: the encoder takes a Cache that the caller owns
    (updated in place, returned only when passed in); 4.x: None, and each call returns the new tuple cache."""
    import transformers
    if int(transformers.__version__.split('.')[0]) >= 5:
        from transformers import DynamicCache
        return DynamicCache()
    return None


def _kv_cache_any():
    from transformers import DynamicCache
    return DynamicCache()


def _cached(module, x, mask, past):
    """One incremental step of a RoFormerEncoder: (hidden states, cache to pass next time), on 4.x and 5.x."""
    import transformers
    kw = {'cache' if int(transformers.__version__.split('.')[0]) >= 5 else 'past_key_values': past}
    out = module(x, attention_mask=mask, use_cache=True, return_dict=False, **kw)
    return out[0], (out[1] if len(out) > 1 else past)

class MidiCP(L.LightningModule):
    """The cp transformer's layout (cp_transformer.py) over codec frames.

    A global RoFormer runs causally over 20 ms frames. Each frame's K codes
    are one compound token: a local encoder (bidirectional, over <sos> q0..qK-1)
    turns them into the global input vector, and a local decoder predicts
    q0..qK-1 one after another from the global output, so codebook k is
    predicted knowing codebooks 0..k-1 of the same frame (no delay pattern).
    Local tokens are codebook-specific: token = k * n_codes + code.
    Sizes follow cp_transformer.py (size 1: 768 wide, 12 layers, 12 heads;
    local encoder and decoder 3 layers, 8 heads, 768 feed-forward).
    """

    SIZES = dict(hidden=[512, 768, 1024, 1280], layers=[6, 12, 24, 32], heads=[8, 12, 16, 16],
                 inter=[1024, 3072, 4096, 5120])

    def __init__(self, codec_ckpt, size=1, dropout=0.1, lr=1e-4, total_steps=500000, warmup=4000, context=50,
                 max_frames=2048, local_layers=3, local_heads=8, local_inter=768, codec_depth=None,
                 global_arch='roformer', frame_input='encoder'):
        super().__init__()
        self.save_hyperparameters()
        from transformers.models.roformer.modeling_roformer import RoFormerConfig, RoFormerEncoder
        self.codec = midi_rvq.MidiRVQ.load_from_checkpoint(codec_ckpt, map_location='cpu', weights_only=False)
        self.codec.requires_grad_(False)
        # codec_depth: model only the first N codebooks (a codec trained with quantizer dropout decodes any prefix)
        self.K, self.V = codec_depth or self.codec.hparams.n_q, self.codec.hparams.n_codes
        self.sos = self.K * self.V  # local <sos>
        h = self.SIZES['hidden'][size]
        cfg = lambda **kw: RoFormerConfig(hidden_size=h, hidden_act='gelu', hidden_dropout_prob=dropout,
                                          attention_probs_dropout_prob=dropout, **kw)
        # global_arch 'llama' + frame_input 'sum' is the rq layout (RQ-Transformer / Moshi): a pre-norm time axis fed
        # the sum of the frame's codebook embeddings; 'roformer' + 'encoder' is cp_transformer.py's original
        if global_arch == 'llama':
            self.model = PreNormGlobal(h, self.SIZES['layers'][size], self.SIZES['heads'][size],
                                       self.SIZES['inter'][size], max_frames, dropout)
        else:
            self.model = RoFormerEncoder(cfg(num_hidden_layers=self.SIZES['layers'][size],
                                             num_attention_heads=self.SIZES['heads'][size],
                                             intermediate_size=self.SIZES['inter'][size],
                                             max_position_embeddings=max_frames, is_decoder=True))
        local = dict(num_hidden_layers=local_layers, num_attention_heads=local_heads, intermediate_size=local_inter,
                     max_position_embeddings=self.K + 2)
        # the sum frame input needs no local encoder (an unused module would also stop DDP)
        self.local_encoder = RoFormerEncoder(cfg(**local)) if frame_input != 'sum' else None
        self.local_decoder = RoFormerEncoder(cfg(is_decoder=True, **local))
        self.local_embedding = nn.Embedding(self.K * self.V + 1, h)
        self.final_decoder = nn.Linear(h, self.K * self.V)
        self.global_sos = nn.Parameter(torch.randn(h))
        for m in (self.model, self.local_encoder, self.local_decoder, self.local_embedding, self.final_decoder):
            if m is not None:
                m.apply(self._init)

    # shared with the MusicGen layout: frozen-codec codes, logging, optimizer and schedule
    _init = staticmethod(MidiAR._init)
    codes = MidiAR.codes
    training_step = MidiAR.training_step
    validation_step = MidiAR.validation_step
    configure_optimizers = MidiAR.configure_optimizers

    def tokens(self, codes):
        """codes [..., K] -> codebook-specific local tokens [..., K]."""
        return codes.long() + self.V * torch.arange(self.K, device=codes.device)

    def local_encode(self, tok):
        """tok [N, K] -> frame vectors [N, h] and the decoder's teacher-forced inputs [N, K, h]."""
        x = torch.cat([torch.full_like(tok[:, :1], self.sos), tok], 1)
        emb = self.local_embedding(x)
        return self.local_encoder(emb)[0][:, 0], emb[:, :-1]

    def local_logits(self, h, emb):
        """Global outputs h [N, h] + inputs [<sos>, q0..qK-2] [N, K, h] -> logits [N, K, K*V]."""
        x = torch.cat([h[:, None], emb[:, 1:]], 1)
        out = self.local_decoder(x, attention_mask=_future_mask(x.shape[1], x.device, x.dtype))[0]
        return self.final_decoder(out)

    def local_logits_own(self, h, emb):
        """As local_logits, but only each position's own codebook: [N, K, V]. The same numbers as taking the
        diagonal of local_logits, without materializing K x K x V logits (1.7 GB at K=12, batch 4)."""
        x = torch.cat([h[:, None], emb[:, 1:]], 1)
        out = self.local_decoder(x, attention_mask=_future_mask(x.shape[1], x.device, x.dtype))[0]
        w = self.final_decoder.weight.view(self.K, self.V, -1).to(out.dtype)
        return torch.einsum('nkh,kvh->nkv', out, w) + self.final_decoder.bias.view(self.K, self.V).to(out.dtype)

    def global_inputs(self, tok):
        B, T, K = tok.shape
        if self.hparams.get('frame_input', 'encoder') == 'sum':
            x = torch.cat([torch.full_like(tok.reshape(B * T, K)[:, :1], self.sos), tok.reshape(B * T, K)], 1)
            emb = self.local_embedding(x)
            return emb[:, 1:].sum(1).view(B, T, -1), emb[:, :-1]
        h, emb = self.local_encode(tok.reshape(B * T, K))
        return h.view(B, T, -1), emb

    def run_global(self, h):
        """Causal time axis over frame vectors h [B, T, h]."""
        if isinstance(self.model, PreNormGlobal):
            return self.model(h)[0]
        return self.model(h, attention_mask=_future_mask(h.shape[1], h.device, h.dtype))[0]

    def step_global(self, x, past, first):
        """Incremental time axis: new frame vectors x [B, n, h] after `past` -> (outputs, cache)."""
        if isinstance(self.model, PreNormGlobal):
            return self.model(x, past=past if past is not None else _kv_cache_any(), use_cache=True)
        mask = _future_mask(x.shape[1], x.device, x.dtype) if first and x.shape[1] > 1 else None
        return _cached(self.model, x, mask, past)

    def losses(self, roll):
        tok = self.tokens(self.codes(roll))  # [B, T, K]
        B, T, K = tok.shape
        h, emb = self.global_inputs(tok)
        h = torch.cat([self.global_sos.to(h.dtype).expand(B, 1, -1), h[:, :-1]], 1)
        h = self.run_global(h)
        self._g_std = h.detach().float().std(1).mean()
        # each position only competes within its own codebook
        logits = self.local_logits_own(h.reshape(B * T, -1), emb).float().view(B, T, K, self.V)
        ce = F.cross_entropy(logits.permute(0, 3, 1, 2), tok - self.V * torch.arange(K, device=tok.device),
                             reduction='none')  # [B, T, K]
        per_k = ce.mean((0, 1))
        return per_k.mean(), per_k

    @torch.no_grad()
    def generate(self, n_frames, prompt=None, batch=1, temperature=1.0, top_k=250):
        """Codes [B, n_frames, K], continuing `prompt` codes [B, P, K] if given."""
        dev = self.device
        B = batch if prompt is None else len(prompt)
        out = [] if prompt is None else list(prompt.to(dev).long().unbind(1))
        h = self.global_sos.view(1, 1, -1).expand(B, 1, -1)
        if out:
            h = torch.cat([h, self.global_inputs(self.tokens(torch.stack(out, 1)))[0].to(h.dtype)], 1)
        past, nxt = _kv_cache(), h
        if isinstance(self.model, PreNormGlobal):
            past = None
        for t in range(len(out), n_frames):
            g, past = self.step_global(nxt, past, t == len(out))
            codes = self.sample_frame(g[:, -1], temperature, top_k)  # [B, K]
            out.append(codes)
            nxt = self.global_inputs(self.tokens(codes[:, None]))[0].to(g.dtype)
        return torch.stack(out, 1)

    def sample_frame(self, g, temperature, top_k):
        B, codes, past, x = g.shape[0], [], _kv_cache(), g[:, None]
        for k in range(self.K):
            o, past = _cached(self.local_decoder, x, None, past)
            tk = temperature[k] if isinstance(temperature, (list, tuple)) else temperature  # per-codebook allowed
            logits = self.final_decoder(o[:, -1])[:, k * self.V:(k + 1) * self.V].float() / max(tk, 1e-5)
            if top_k:
                kth = logits.topk(min(top_k, self.V), -1).values[..., -1:]
                logits = logits.masked_fill(logits < kth, -float('inf'))
            c = torch.multinomial(logits.softmax(-1), 1)[:, 0]
            codes.append(c)
            x = self.local_embedding(c + k * self.V)[:, None]
        return torch.stack(codes, -1)


# ---------------------------------------------------------------- stages

def train(args):
    n_gpus = max(torch.cuda.device_count(), 1)
    if len(args.mix_data) != len(args.mix_frac):
        raise SystemExit(f'--mix_data has {len(args.mix_data)} corpora but --mix_frac {len(args.mix_frac)} shares')
    mixes = [(d, f) for d, f in zip(args.mix_data, args.mix_frac) if f > 0]
    mix = ''.join(f'+{os.path.basename(d)}{f:g}' for d, f in mixes)
    hp = torch.load(args.codec, map_location='cpu', weights_only=False)['hyper_parameters']
    st, cv = hp.get('stride', 1), hp.get('roll_version', 1)
    if args.codec_depth and (args.codec_depth > hp['n_q'] or (args.codec_depth < hp['n_q'] and not hp.get('q_dropout'))):
        raise SystemExit(f"--codec_depth {args.codec_depth}: the codec has {hp['n_q']} codebooks"
                         + ('' if args.codec_depth > hp['n_q'] else ' and was not trained with quantizer dropout'))
    if args.frames % st:
        raise SystemExit(f'--frames {args.frames} must be a multiple of the codec stride {st}')
    args.context = -(-args.context // st) * st  # whole code frames on each side
    if args.arch in ('cp', 'rq'):
        rq = dict(global_arch='llama', frame_input='sum') if args.arch == 'rq' else {}
        model = MidiCP(args.codec, size=args.size, dropout=args.dropout, lr=args.lr, total_steps=args.max_steps,
                       warmup=args.warmup, context=args.context, max_frames=max(2048, args.frames // st + 1),
                       codec_depth=args.codec_depth, **rq)
        arch = f'{args.arch}{args.size}'
    else:
        model = MidiAR(args.codec, d=args.d, layers=args.layers, heads=args.heads, dropout=args.dropout, lr=args.lr,
                       total_steps=args.max_steps, warmup=args.warmup, context=args.context,
                       codec_depth=args.codec_depth)
        arch = f'd{args.d}x{args.layers}'
    # the name holds no GPU count, so a resubmit on another number of GPUs still resumes
    name = args.run_name or (f'midi_ar_{os.path.basename(args.data)}{mix}_q{model.K}' + (f'_s{st}' if st > 1 else '')
                             + f'_{arch}')
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    win = args.frames + 2 * args.context
    tr = RollDataset(args.data, win, args.batch_size, split='all' if args.val_data else 'train', stretch=args.stretch,
                     version=cv)
    if mixes:
        tr = MixedRollDataset(tr, [RollDataset(d, win, args.batch_size, split='all', stretch=args.stretch, version=cv)
                                   for d, _ in mixes], [f for _, f in mixes])
        print(f'training windows: {1 - sum(f for _, f in mixes):.0%} {args.data}, '
              + ', '.join(f'{f:.0%} {d}' for d, f in mixes))
    va = (RollDataset(args.val_data, win, args.batch_size, split='all', seed=0, version=cv) if args.val_data
          else RollDataset(args.data, win, args.batch_size, split='val', seed=0, version=cv))
    ckpt = L.callbacks.ModelCheckpoint(monitor='val_loss', mode='min', save_top_k=3, save_last=True,
                                       enable_version_counter=False, dirpath=f'ckpt/{name}',
                                       filename=name + '.{step}.{val_loss:.4f}')
    # last.ckpt every save_every steps too, so a preempted/requeued slice loses minutes, not a validation interval
    keep = L.callbacks.ModelCheckpoint(dirpath=f'ckpt/{name}', save_top_k=0, save_last=True,
                                       every_n_train_steps=args.save_every, enable_version_counter=False)
    resume = f'ckpt/{name}/last.ckpt'
    resume = resume if os.path.isfile(resume) else None
    if args.wandb:
        from pytorch_lightning.loggers import WandbLogger
        logger = WandbLogger(project='mitosis-midi-ar', name=name)
    else:
        from pytorch_lightning.loggers import CSVLogger
        logger = CSVLogger('logs_csv', name=name)
    strategy = 'auto'
    if n_gpus > 1:
        from pytorch_lightning.strategies import DDPStrategy
        strategy = DDPStrategy(timeout=datetime.timedelta(hours=2))
    gpu = torch.cuda.is_available()
    trainer = L.Trainer(devices=-1 if gpu else 1, accelerator='gpu' if gpu else 'cpu',
                        precision=('bf16-mixed' if torch.cuda.get_device_capability()[0] >= 8 else '16-mixed') if gpu else 32, max_steps=args.max_steps, callbacks=[ckpt, keep],
                        val_check_interval=args.val_every, limit_val_batches=args.val_batches,
                        check_val_every_n_epoch=None, gradient_clip_val=1.0, logger=logger,
                        accumulate_grad_batches=args.accumulate,
                        num_sanity_val_steps=0 if resume else 1, strategy=strategy)
    print(f'run {name}: {n_params / 1e6:.0f}M parameters, codec {args.codec} ({model.K} x {model.V} codes '
          f'per {CODEC_MS * st} ms), '
          f'{args.frames} frames ({args.frames * CODEC_MS / 1000:.0f} s) per window, '
          f'batch {args.batch_size} x {n_gpus} GPU x {args.accumulate}' + (f', resuming {resume}' if resume else ''),
          flush=True)
    dl = lambda ds: DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
    trainer.fit(model, dl(tr), dl(va), ckpt_path=resume)


def sample(args):
    """N pieces as MIDI: <out>/<n>_{gen,prompt_orig}.mid; with --prompt_seconds, continuations of EVAL pieces."""
    from preprocess_time_grid import write_midi
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # the codec's weights travel in the AR checkpoint; --codec only names a file to build it from when the
    # path recorded at training time does not exist here (e.g. on another machine)
    over = {'codec_ckpt': args.codec} if args.codec else {}
    hp = torch.load(args.ckpt, map_location='cpu', weights_only=False)['hyper_parameters']
    cls = MidiCP if 'size' in hp else MidiAR
    model = cls.load_from_checkpoint(args.ckpt, map_location='cpu', weights_only=False, **over).to(device).eval()
    os.makedirs(args.out, exist_ok=True)
    st = model.codec.stride  # roll frames (20 ms) per code frame
    n_roll = int(args.seconds * 1000 / CODEC_MS) // st * st
    P = int(args.prompt_seconds * 1000 / CODEC_MS) // st * st  # prompt, roll frames
    c = Corpus(args.data) if P else None
    rng = np.random.default_rng(args.seed)
    if P:  # prompts from the pieces of --split (the same index rule as RollDataset: val = i % 10 == 1)
        i_all = np.arange(len(c))
        sel = {'all': np.ones(len(c), bool), 'train': i_all % 10 > 1, 'val': i_all % 10 == 1,
               'test': i_all % 10 == 0}[args.split]
        ids = rng.permutation(np.flatnonzero((c.length_ms >= (P + 100) * CODEC_MS) & sel))[:args.n]
    else:
        ids = range(args.n)
    ctx = model.hparams.context
    temps = args.temperature
    if args.fine_temperature is not None:  # codebooks >= fine_from sampled at their own temperature
        if not isinstance(model, MidiCP):
            raise SystemExit('--fine_temperature needs a cp/rq checkpoint')
        temps = [args.temperature if k < args.fine_from else args.fine_temperature for k in range(model.K)]
        print('per-codebook temperature', temps, flush=True)
    for n, i in enumerate(ids):
        stems = [os.path.join(args.out, f'{n:02d}' + (f'_piece{i}_cont{args.prompt_seconds:g}s' if P else '_uncond')
                              + (f'_v{j}' if args.per_piece > 1 else '')) for j in range(args.per_piece)]
        if all(os.path.isfile(s + '.mid') for s in stems):  # done in an earlier (preempted) slice
            print(f'{stems[0]}.mid: exists, skipped', flush=True)
            continue
        prompt = None
        if P:
            notes = c.piece(i)
            roll = torch.from_numpy(piece_roll(c, i, 0, P + ctx, getattr(model.codec, 'v', 1)))[None].to(device)
            prompt = model.codec.encode(roll)[:, :P // st, :model.K]
            prompt = prompt.repeat(args.per_piece, 1, 1)  # per_piece continuations of the same prompt, one batch
            orig = [(int(a['onset_ms']) / 1000, (int(a['onset_ms']) + int(a['dur_ms'])) / 1000, int(a['pitch']),
                     int(a['velocity']), 0) for a in notes
                    if a['program'] != 127 and a['onset_ms'] < n_roll * CODEC_MS]
            write_midi(orig, os.path.join(args.out, f'{n:02d}_piece{i}_orig.mid'))
        half = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device, dtype=half, enabled=device == 'cuda'):
            codes = model.generate(n_roll // st, prompt, batch=args.per_piece, temperature=temps,
                                   top_k=args.top_k)
        for j in range(len(codes)):
            est = midi_rvq.decode_piece(model.codec, codes[j].cpu().numpy(), device, threshold=args.threshold,
                                        min_gap=args.min_gap, frame_threshold=args.frame_threshold)
            stem = stems[j]
            np.save(stem + '.codes.npy', codes[j].cpu().numpy().astype(np.int16))
            if args.decode_depth and args.decode_depth < codes.shape[-1]:  # the same sample from its coarse levels only
                est_d = midi_rvq.decode_piece(model.codec, codes[j, :, :args.decode_depth].cpu().numpy(), device,
                                              threshold=args.threshold, min_gap=args.min_gap,
                                              frame_threshold=args.frame_threshold)
                write_midi([(t0, t1, p, v, 0) for t0, t1, p, v in est_d], stem + f'_q{args.decode_depth}.mid')
                print(f'{stem}_q{args.decode_depth}.mid: {len(est_d)} notes', flush=True)
            write_midi([(t0, t1, p, v, 0) for t0, t1, p, v in est], stem + '.tmp.mid')
            os.replace(stem + '.tmp.mid', stem + '.mid')  # a slice killed mid-write leaves no half file
            print(f'{stem}.mid: {len(est)} notes', flush=True)


@torch.no_grad()
def evaluate(args):
    """Mean CE (and per codebook) of a checkpoint on fixed windows of one corpus split.

    The windows depend only on the corpus, split, --frames, --batches and --seed, not on the model, so two
    checkpoints (e.g. trained on different corpora) are scored on the very same windows. No augmentation.
    """
    import json
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    over = {'codec_ckpt': args.codec} if args.codec else {}
    hp = torch.load(args.ckpt, map_location='cpu', weights_only=False)['hyper_parameters']
    cls = MidiCP if 'size' in hp else MidiAR
    model = cls.load_from_checkpoint(args.ckpt, map_location='cpu', weights_only=False, **over).to(device).eval()
    win = args.frames + 2 * model.hparams.context
    ds = RollDataset(args.data, win, args.batch_size, split=args.split, seed=args.seed, stretch=0.0, max_shift=0,
                     version=getattr(model.codec, 'v', 1))  # no augmentation, also on the train split
    half = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    tot, per, n = 0.0, 0.0, 0
    for b, roll in zip(range(args.batches), ds):
        with torch.autocast(device, dtype=half, enabled=device == 'cuda'):
            loss, per_k = model.losses(roll.to(device))
        tot, per, n = tot + loss.item(), per + per_k.float().cpu().numpy(), n + 1
    res = dict(ckpt=args.ckpt, data=args.data, split=args.split, frames=args.frames, windows=n * args.batch_size,
               loss=tot / n, ce_per_codebook=[round(float(v), 4) for v in per / n])
    print(json.dumps(res), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    t = sub.add_parser('train')
    t.add_argument('--codec', required=True, help='MIDI RVQ checkpoint (midi_rvq.py), kept frozen')
    t.add_argument('--codec_depth', type=int, default=None,
                   help='model only the first N codebooks (needs a codec trained with --q_dropout)')
    t.add_argument('--data', required=True, help='note corpus prefix, e.g. data/aria_dedup')
    t.add_argument('--mix_data', nargs='*', default=[], help='corpora mixed in at --mix_frac each, e.g. data/pop_r data/maestro_train_r')
    t.add_argument('--mix_frac', type=float, nargs='*', default=[], help='share of training windows per --mix_data corpus')
    t.add_argument('--val_data', default=None, help='e.g. data/maestro_val_midi')
    t.add_argument('--arch', choices=['musicgen', 'cp', 'rq'], default='musicgen',
                   help='musicgen: delay pattern, one transformer; cp: cp_transformer.py layout (global + local); '
                        'rq: cp with a pre-norm Llama time axis fed the sum of codebook embeddings (RQ-Transformer)')
    t.add_argument('--size', type=int, default=1, help='cp: cp_transformer.py size (0..3; 1 = 768 x 12)')
    t.add_argument('--d', type=int, default=1024)
    t.add_argument('--layers', type=int, default=24)
    t.add_argument('--heads', type=int, default=16)
    t.add_argument('--dropout', type=float, default=0.1)
    t.add_argument('--frames', type=int, default=1500, help='frames per window (1500 = 30 s, as MusicGen)')
    t.add_argument('--context', type=int, default=50, help='extra codec input frames on each side, dropped after encoding')
    t.add_argument('--batch_size', type=int, default=8, help='per GPU')
    t.add_argument('--accumulate', type=int, default=1)
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--warmup', type=int, default=4000)
    t.add_argument('--max_steps', type=int, default=500000)
    t.add_argument('--stretch', type=float, default=0.1)
    t.add_argument('--val_every', type=int, default=2000)
    t.add_argument('--val_batches', type=int, default=20)
    t.add_argument('--save_every', type=int, default=400, help='optimizer steps between last.ckpt saves (about 5 min for the size-2 rq run)')
    t.add_argument('--workers', type=int, default=6)
    t.add_argument('--run_name', default=None)
    t.add_argument('--wandb', type=int, default=0)
    s = sub.add_parser('sample')
    s.add_argument('--ckpt', required=True)
    s.add_argument('--codec', default=None, help='codec checkpoint to build the model from when the training-time path is missing (weights still come from --ckpt)')
    s.add_argument('--data', default=None, help='corpus for prompts (with --prompt_seconds)')
    s.add_argument('--out', required=True)
    s.add_argument('--n', type=int, default=8)
    s.add_argument('--per_piece', type=int, default=1, help='samples per prompt piece (unconditional: per index)')
    s.add_argument('--seconds', type=float, default=30.0, help='length of each sample, prompt included')
    s.add_argument('--prompt_seconds', type=float, default=0.0, help='0: unconditional')
    s.add_argument('--split', choices=['all', 'train', 'val', 'test'], default='all',
                   help='which pieces of --data give prompts (val: the pieces training held out, i %% 10 == 1)')
    s.add_argument('--temperature', type=float, default=1.0)
    s.add_argument('--fine_temperature', type=float, default=None, help='temperature of codebooks >= --fine_from (cp/rq)')
    s.add_argument('--fine_from', type=int, default=8)
    s.add_argument('--decode_depth', type=int, default=0, help='also write <stem>_q<N>.mid decoded from the first N codebooks')
    s.add_argument('--top_k', type=int, default=250)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--threshold', type=float, default=0.8)
    s.add_argument('--min_gap', type=int, default=2)
    s.add_argument('--frame_threshold', type=float, default=0.5)
    e = sub.add_parser('eval', help='CE of a checkpoint on fixed windows of a corpus split (same windows for every model)')
    e.add_argument('--ckpt', required=True)
    e.add_argument('--codec', default=None, help='as for sample')
    e.add_argument('--data', required=True)
    e.add_argument('--split', choices=['all', 'train', 'val', 'test'], default='val')
    e.add_argument('--frames', type=int, default=3000, help='roll frames per window (3000 = 60 s, as in training)')
    e.add_argument('--batch_size', type=int, default=4)
    e.add_argument('--batches', type=int, default=100)
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--out', default=None, help='json path')
    args = ap.parse_args()
    if args.stage == 'sample' and args.prompt_seconds and not args.data:
        ap.error('--prompt_seconds needs --data')
    torch.manual_seed(getattr(args, 'seed', 0))
    {'train': train, 'sample': sample, 'eval': evaluate}[args.stage](args)


if __name__ == '__main__':
    main()
