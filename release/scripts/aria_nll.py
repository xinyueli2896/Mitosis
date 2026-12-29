"""Likelihood of TuttiLM samples under Aria (Bradshaw et al., ISMIR 2025; aria-medium-base).

An independent judge of general plausibility: Aria is a 1B-class piano LM trained on ~60k h,
not part of TuttiLM. Reads the cropped folders made by fmd_prep.py (<crops>/<run>/<set>/ and
<crops>/ref/<set>/), so every file is the 20 s continuation window (or a 30 s unconditional
sample). For each file, the music tokens after Aria's <S> token are scored with teacher forcing.

Reported per run and set (the ref row is real music, the target):
  nll/tok   mean NLL per token. Not comparable across very different densities, because a
            denser piece has more, individually easier, tokens; read it with nll/s
  nll/s     summed NLL per second of music: the information Aria needs per second
  gap/tok   nll/tok minus the ref row's, ↓ (0 = as plausible as the real pieces)
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


def load(ckpt, device):
    from safetensors.torch import load_file
    from ariautils.tokenizer import AbsTokenizer
    from aria.config import load_model_config
    from aria.model import ModelConfig, TransformerLM
    tok = AbsTokenizer()
    cfg = ModelConfig(**load_model_config(name='medium'))
    cfg.set_vocab_size(tok.vocab_size)
    cfg.grad_checkpoint = False
    model = TransformerLM(cfg)
    missing, unexpected = model.load_state_dict(load_file(ckpt), strict=False)
    if missing or unexpected:
        print('missing', missing[:8], 'unexpected', unexpected[:8], flush=True)
        if len(missing) > 2:
            raise SystemExit('checkpoint does not match aria.model.TransformerLM')
    return tok, model.to(device).eval()


@torch.no_grad()
def score(path, tok, model, device, max_len):
    from ariautils.midi import MidiDict
    try:
        seq = tok.tokenize(MidiDict.from_midi(path), add_dim_tok=False)
    except Exception as e:
        print(f'{path}: {e}', flush=True)
        return None
    seq = seq[:max_len]
    ids = torch.tensor(tok.encode(seq), device=device)[None]
    start = seq.index(tok.bos_tok) if tok.bos_tok in seq else 0
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        logits = model(ids[:, :-1]).float()
    nll = F.cross_entropy(logits[0], ids[0, 1:], reduction='none')[start:]  # predictions of tokens after <S>
    return float(nll.sum()), int(nll.numel())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--crops', default='temp/fmd')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--cont_seconds', type=float, default=20.0, help='length of the continuation crops')
    ap.add_argument('--uncond_seconds', type=float, default=30.0)
    ap.add_argument('--max_len', type=int, default=8192)
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok, model = load(a.ckpt, device)
    res = {}

    def folder(d, secs):
        s = [score(f, tok, model, device, a.max_len) for f in sorted(glob.glob(os.path.join(d, '*.mid')))]
        s = [x for x in s if x and x[1]]
        if not s:
            return None
        return dict(n=len(s), nll_tok=float(np.mean([x[0] / x[1] for x in s])),
                    nll_s=float(np.mean([x[0] / secs for x in s])), tok_s=float(np.mean([x[1] / secs for x in s])))

    sets = sorted({os.path.basename(p.rstrip('/')) for r in a.runs for p in glob.glob(os.path.join(a.crops, r, '*/'))})
    for s in sets:
        ref_dir = os.path.join(a.crops, 'ref', 'aria_colab_r' if s == 'unconditional' else s)  # see fmd.sh
        secs = a.uncond_seconds if s == 'unconditional' else a.cont_seconds
        # the pooled ref crops are 20 s continuation windows, so per-second numbers use 20 s for ref
        ref = folder(ref_dir, a.cont_seconds)
        print(f'\n=== {s} (Aria NLL; ref = real {"Aria val continuations" if s == "unconditional" else "continuations"}) ===')
        print(f'{"model":44}{"n":>5}{"nll/tok":>10}{"gap/tok ↓":>11}{"nll/s":>10}{"tok/s":>9}')
        if ref:
            print(f'{"ground truth":44}{ref["n"]:5d}{ref["nll_tok"]:10.3f}{0.0:11.3f}{ref["nll_s"]:10.2f}{ref["tok_s"]:9.1f}')
            res.setdefault(s, {})['ground_truth'] = ref
        for r in a.runs:
            d = os.path.join(a.crops, r, s)
            if not os.path.isdir(d):
                continue
            g = folder(d, secs)
            if not g:
                continue
            g['gap_tok'] = g['nll_tok'] - ref['nll_tok'] if ref else float('nan')
            res.setdefault(s, {})[r] = g
            print(f'{r[:44]:44}{g["n"]:5d}{g["nll_tok"]:10.3f}{g["gap_tok"]:11.3f}{g["nll_s"]:10.2f}{g["tok_s"]:9.1f}',
                  flush=True)
    with open(os.path.join(a.crops, 'aria_nll.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(f'\njson: {a.crops}/aria_nll.json')


if __name__ == '__main__':
    main()
