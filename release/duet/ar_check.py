"""Why does an AR run's codebook-0 loss sit at ln(V)? One batch of held-out windows through a MidiCP checkpoint:
the q0 target entropy (what a unigram predictor would score), the model's per-codebook CE, how much the q0
logits and the global outputs vary across positions, and the gradient that reaches the q0 output slice."""
import argparse, math
import numpy as np, torch, torch.nn.functional as F
import midi_ar
from midi_rvq import RollDataset

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True); p.add_argument('--data', required=True)
p.add_argument('--split', default='val'); p.add_argument('--batches', type=int, default=4)
p.add_argument('--frames', type=int, default=3000)
a = p.parse_args()
import transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m = midi_ar.MidiCP.load_from_checkpoint(a.ckpt, map_location='cpu', weights_only=False).to(dev)
hp = m.hparams; K, V = m.K, m.V
print('K', K, 'V', V, 'global', hp.get('global_arch', 'roformer'), 'frame input', hp.get('frame_input', 'encoder'), 'size', hp.size, 'lr', hp.lr, 'dropout', hp.dropout)
st = m.codec.stride
win = a.frames + 2 * hp.context
ds = iter(RollDataset(a.data, win, 4, split=a.split, seed=0, version=m.codec.hparams.get('roll_version', 1)))
for b in range(a.batches):
    roll = next(ds).to(dev)
    m.eval()
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
        codes = m.codes(roll)
        tok = m.tokens(codes); B, T, _ = tok.shape
        h, emb = m.global_inputs(tok)
        h = torch.cat([m.global_sos.to(h.dtype).expand(B, 1, -1), h[:, :-1]], 1)
        g = m.run_global(h)
        logits = m.local_logits(g.reshape(B * T, -1), emb).float().view(B, T, K, K, V).diagonal(dim1=2, dim2=3).permute(0, 1, 3, 2)
    q0 = codes[..., 0].reshape(-1).long()
    cnt = torch.bincount(q0, minlength=V).float(); pr = cnt / cnt.sum()
    ent = -(pr[pr > 0] * pr[pr > 0].log()).sum().item()
    ce = [F.cross_entropy(logits[:, :, k].reshape(-1, V), codes[..., k].reshape(-1).long()).item() for k in range(K)]
    l0 = logits[:, :, 0]
    print(f'batch {b}: q0 distinct {int((cnt > 0).sum())}/{V}, q0 batch entropy {ent:.2f} (ln V {math.log(V):.2f}); '
          f'repeat rate q0[t]==q0[t-1] {(codes[:, 1:, 0] == codes[:, :-1, 0]).float().mean():.2f}')
    print('  CE per codebook', ' '.join(f'{x:.2f}' for x in ce))
    print(f'  q0 logits: std over vocab {l0.std(-1).mean():.3f}, std over positions {l0.std((0, 1)).mean():.3f}; '
          f'global input std over positions {h.float().std(1).mean():.3f}, output {g.float().std(1).mean():.3f}')
# gradient that reaches the q0 slice of the output layer vs the others
m.train(); m.zero_grad()
loss, per_k = m.losses(roll)
per_k[0].backward(retain_graph=True)
gw = m.final_decoder.weight.grad.view(K, V, -1).norm(dim=(1, 2)); gb = m.final_decoder.bias.grad.view(K, V).norm(dim=1)
gm = sum(p.grad.norm() ** 2 for p in m.model.parameters() if p.grad is not None) ** 0.5
print(f'd ce_q0: output weight slice norms {gw[:3].tolist()}, bias {gb[:3].tolist()}, global model {float(gm):.3e}')
print('weights: final_decoder q0 bias std', float(m.final_decoder.bias.view(K, V)[0].std()),
      'q1', float(m.final_decoder.bias.view(K, V)[1].std()))
