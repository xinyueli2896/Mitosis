"""Does the generation path see what forward() sees? (dual_local wiring check)

On real validation windows, scores the TRUE next frame of each stream two ways:
  forward : the training forward's AR logits (teacher-forced, the path the
            validation loss and score_val_streams.py use)
  decode  : the inference path -- frames encoded one by one with
            _encode_frame, the clean prefix + two masked query slots run
            through _run_global_stack exactly as the ctc_alt decode does,
            then the AR head read out with the decode's local_sampling ops
            (local_decoder/final_decoder of that stream, embeddings of the
            stream's own local_embedding + token type), teacher-forced on
            the true sub-tokens.
For a correctly wired model both give the same per-token log-probs up to
mixed-precision noise (|diff| ~1e-2). A large gap on one stream means the
decode uses the wrong local module / embedding / position for it.

  python check_decode_consistency.py --ckpt <run dir or .ckpt> [--ckpt ...]
"""
import argparse, os, random
import numpy as np
import torch
import torch.nn.functional as F


def decode_logits(net, h, tokens, stream):
    """Teacher-forced local-decoder logits the way local_sampling builds
    them: start from h, append embedding(token) + type embedding per step.
    Runs under the stream's own local modules (dual_local swap)."""
    def run():
        B, S = tokens.shape
        types = torch.full_like(tokens, stream)
        step = net.local_embedding(tokens) + net.token_type_embeddings(types)
        emb = torch.cat([h[:, None, :].to(step.dtype), step[:, :-1]], dim=1)   # [B, S, H]
        out = net.local_decoder(emb, attention_mask=net.buffered_future_mask(emb))[0]
        return net.final_decoder(out)                                         # [B, S, V]
    if hasattr(net, '_with_stream'):
        return net._with_stream(stream, run)
    return run()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', action='append', required=True)
    p.add_argument('--task', default='melchord')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--frames', default='8,40,120,250', help='frame indices t to check')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    from cp_transformer_m2c_duet_block_diffusion_inference import load_model, _build_slot
    from cp_transformer_m2c_moe import FramedDataset, TRAIN_LENGTH
    from ckpt_utils import resolve_best_ckpt
    from tasks import get_task

    task = get_task(args.task)
    mod_a, mod_b = task.mod_a_path, task.mod_b_path
    db_map = os.path.splitext(mod_b)[0] + '.downbeats.pt'
    dev = args.device
    use_amp = dev.startswith('cuda')
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16)
    for ck in args.ckpt:
        path = resolve_best_ckpt(ck)
        print(f'\n=== {path}', flush=True)
        net = load_model(path, model_size='large', moe_num_experts=4, moe_topk=2).to(dev).eval()
        pad, eos = net.tokenizer.pad_token, net.tokenizer.eos_token
        cap = {}
        orig_forward = net.forward

        def fwd(x, *a, **kw):
            out = orig_forward(x, *a, **kw)
            cap['x'], cap['out'] = x, out
            return out
        net.forward = fwd
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        val = FramedDataset(mod_b, TRAIN_LENGTH, args.batch_size, split='val',
                            mel_path=mod_a, downbeat_path=db_map)
        batch = next(iter(val))
        batch = [b.to(dev) if torch.is_tensor(b) else b for b in batch]
        K = int(getattr(net, 'diffusion_K', 4))
        res = {0: [], 1: []}
        with torch.no_grad(), torch.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            net.loss(*batch)
            x = cap['x']                                   # [B, L, S] interleaved
            B, L, S = x.shape
            V = cap['out'][0].shape[-1]
            ar = cap['out'][0].float().reshape(B, L, S, V)
            dtype = next(net.parameters()).dtype
            for t in [int(v) for v in args.frames.split(',')]:
                if 2 * t + 1 >= L:
                    continue
                hs = [net._encode_frame(x[:, k], k % 2).to(dtype) for k in range(2 * t)]
                sos = net._assemble_sos(B, dev, dtype)
                h_clean = torch.cat([sos] + hs, dim=1) if hs else sos
                slot_m = _build_slot(net, 'sample', None, None, K, K, 0, B)
                slot_c = _build_slot(net, 'sample', None, None, K, K, 1, B)
                h_in = torch.cat([h_clean, slot_m, slot_c], dim=1)
                h_glob, _ = net._run_global_stack(h_in, T_query=max(t, 1))
                cl = h_clean.shape[1]
                for stream in (0, 1):
                    tgt = x[:, 2 * t + stream]                                  # [B, S]
                    h = h_glob[:, cl - 2 + stream]
                    dl = decode_logits(net, h, tgt.clamp(max=V - 1), stream).float()
                    fl = ar[:, 2 * t + stream]
                    valid = tgt != pad
                    lp_d = F.log_softmax(dl, -1).gather(-1, tgt.clamp(max=V - 1)[..., None])[..., 0]
                    lp_f = F.log_softmax(fl, -1).gather(-1, tgt.clamp(max=V - 1)[..., None])[..., 0]
                    pe_d = F.softmax(dl[:, 0], -1)[:, eos]
                    pe_f = F.softmax(fl[:, 0], -1)[:, eos]
                    res[stream].append(dict(
                        t=t, diff=float(((lp_d - lp_f).abs() * valid).sum() / valid.sum()),
                        lp_d=float((lp_d * valid).sum() / valid.sum()),
                        lp_f=float((lp_f * valid).sum() / valid.sum()),
                        pe_d=float(pe_d.mean()), pe_f=float(pe_f.mean()),
                        empty=float((tgt[:, 0] == eos).float().mean())))
        for stream, name in ((0, 'melody'), (1, 'chord')):
            for r in res[stream]:
                print(f'[check] {name:6s} t={r["t"]:3d}  mean|dlogp| {r["diff"]:.3f}  '
                      f'logp decode {r["lp_d"]:7.3f} forward {r["lp_f"]:7.3f}  '
                      f'P(empty) decode {r["pe_d"]:.3f} forward {r["pe_f"]:.3f} (true empty {r["empty"]:.2f})',
                      flush=True)
            d = [r['diff'] for r in res[stream]]
            if d:
                print(f'[check] {name}: mean|dlogp| over frames {sum(d)/len(d):.3f} '
                      f'-> {"OK (paths agree)" if max(d) < 0.1 else "MISMATCH: decode path differs from forward"}')
        del net; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
