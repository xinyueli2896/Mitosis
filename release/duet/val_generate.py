"""Free-running generation during validation (Duet block diffusion).

Teacher-forced validation loss cannot see decode-time failures (melody
dropping out, repeating pitches): those only show when the model generates
from its own output. Every `every` steps this callback continues N fixed
validation windows with the real decode (general_inference_diffusion, the
schedule given by `schedule`, ctc_alt by default as in generate.sh), writes
the MIDIs and logs melody metrics against the same windows' ground truth:

  val_gen/mel_density   generated melody onsets / ground-truth onsets
  val_gen/mel_silent    share of generated bars without a melody onset
                        (val_gen/mel_silent_gt: the same for ground truth)
  val_gen/mel_rep       share of consecutive melody onsets on the same pitch
                        (val_gen/mel_rep_gt)
  val_gen/mel_uniq      distinct melody pitches per bar with notes
                        (val_gen/mel_uniq_gt)
  val_gen/chord_density chord onsets / ground truth
  val_gen/{pcs,chord_tone_cov,ctnctr,mctd,coupling}
                        melody-chord coordination of the continuation
                        (eval_metrics H2, as E1 Fig. 2 e-h), with *_gt

Rank 0 only; the model is put back in train mode afterwards. Metrics go to
the trainer's logger and to <out_dir>/metrics.jsonl; MIDIs to
<out_dir>/step<N>/<i>.mid (gen) and gt_<i>.mid (ground truth, written once).
"""
import json, os
import torch

FRAMES_PER_BAR = 16


def _frame_notes(frame, tok):
    """frame: [S] tokens -> list of pitches with an onset in this frame."""
    out = []
    c = frame.tolist()
    for i in range(0, len(c) - 1, 2):
        a, b = c[i], c[i + 1]
        if a == tok.eos_token:
            break
        if a == tok.pad_token or b == tok.pad_token:
            continue
        if 128 <= b < 128 * 25:
            out.append(b % 128)
    return out


def melody_stats(frames, tok):
    """frames: [T, S] of one stream -> dict of onset/pitch stats."""
    notes = [_frame_notes(f, tok) for f in frames]
    n = sum(len(x) for x in notes)
    bars = [sum(len(x) for x in notes[b:b + FRAMES_PER_BAR])
            for b in range(0, len(notes), FRAMES_PER_BAR)]
    seq = [p for x in notes for p in sorted(x, reverse=True)[:1]]   # top voice per frame
    rep = (sum(a == b for a, b in zip(seq, seq[1:])) / (len(seq) - 1)) if len(seq) > 1 else 0.0
    uniq = []
    for b in range(0, len(notes), FRAMES_PER_BAR):
        ps = {p for x in notes[b:b + FRAMES_PER_BAR] for p in x}
        if ps:
            uniq.append(len(ps))
    return dict(n=n, silent=(sum(c == 0 for c in bars) / len(bars)) if bars else 0.0,
                rep=rep, uniq=(sum(uniq) / len(uniq)) if uniq else 0.0)


_COORD = ('pcs', 'chord_tone_cov', 'ctnctr', 'mctd', 'coupling')


def _coordination(gen_path, gt_path, lo, hi):
    """eval_metrics.h2_metrics on frames [lo, hi) of one generated window
    against its ground truth; {} if scoring fails (never breaks training)."""
    try:
        from eval_metrics import load_streams, h2_metrics
        ga, gb = load_streams([gen_path], 'melchord', {0}, {0, 48}, hi)
        ra, rb = load_streams([gt_path], 'melchord', {0}, {0, 48}, hi)
        return h2_metrics(ga.slice(lo, hi), gb.slice(lo, hi),
                          ra.slice(lo, hi), rb.slice(lo, hi), 'melchord')
    except Exception as e:
        print(f'[val_gen] coordination metrics failed: {e!r}', flush=True)
        return {}


class ValGenerate:
    def __init__(self, val_set, out_dir, every=500, n=4, prompt=80, gen=128,
                 schedule='ctc_alt', seed=0):
        self.val_set, self.out_dir = val_set, out_dir
        self.every, self.n, self.prompt, self.gen = every, n, prompt, gen
        self.schedule, self.seed = schedule, seed
        self._windows = None
        self._last = -1

    def _get_windows(self, net):
        if self._windows is None:
            g = torch.random.get_rng_state()
            torch.manual_seed(self.seed)
            xm, xc, ps = [], [], []
            for batch in self.val_set:
                xm.append(batch[0]); xc.append(batch[1]); ps.append(batch[2])
                if sum(b.shape[0] for b in xm) >= self.n:
                    break
            torch.random.set_rng_state(g)
            xm = torch.cat(xm)[:self.n]; xc = torch.cat(xc)[:self.n]
            ps = torch.zeros_like(torch.cat(ps)[:self.n])     # no pitch shift
            dev = next(net.parameters()).device
            m, c = net.preprocess(xm.to(dev), ps.to(dev), y=xc.to(dev))
            self._windows = (m, c)
        return self._windows

    def run(self, net, step, logger=None):
        from cp_transformer_m2c_duet_block_diffusion_inference import general_inference_diffusion
        from cp_transformer_m2c_moe_inference import make_actions_co
        from cp_transformer_m2c_jointattn_inference import decode_m2c_frames
        tok = net.tokenizer
        m, c = self._get_windows(net)
        T = min(self.prompt + self.gen, m.shape[1])
        env = dict(A3_SCHEDULE=self.schedule, A3_FINAL_TEMP='1.0', A3_TOP_P='1.0',
                   A3_CTC_MIX_MODE='geo', A3_LOCK_PROGRAM='1')
        saved_env = {k: os.environ.get(k) for k in env}
        saved_min = getattr(net, 'min_acc_tokens_before_eos', None)
        was_training = net.training
        os.environ.update(env)
        net.eval()
        try:
            if saved_min is not None:
                net.min_acc_tokens_before_eos = 0
            mel_a, chord_a = make_actions_co(m[:, :self.prompt], c[:, :self.prompt], self.prompt)
            g = torch.random.get_rng_state()
            gc = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.manual_seed(self.seed + step)
            with torch.no_grad():
                mel_f, chord_f = general_inference_diffusion(
                    net, T, B=m.shape[0], subseq_len=m.shape[2], temperature=1.0,
                    mel_action_fn=mel_a, chord_action_fn=chord_a)
            torch.random.set_rng_state(g)
            if gc is not None:
                torch.cuda.set_rng_state_all(gc)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            if saved_min is not None:
                net.min_acc_tokens_before_eos = saved_min
            for a in ('_program_lock', '_hold_prefix'):
                if hasattr(net, a):
                    setattr(net, a, None)
            net.train(was_training)
        gm = torch.stack([f.to('cpu') for f in mel_f], 1)      # [B, T, S]
        gch = torch.stack([f.to('cpu') for f in chord_f], 1)
        d = os.path.join(self.out_dir, f'step{step:06d}')
        os.makedirs(d, exist_ok=True)
        rows, coord = [], []
        P = self.prompt
        for i in range(gm.shape[0]):
            decode_m2c_frames([f[None] for f in gm[i]], [f[None] for f in gch[i]],
                              save_path=os.path.join(d, f'{i}.mid'), tokenizer=tok,
                              with_velocity=net.with_velocity)
            gt_path = os.path.join(self.out_dir, f'gt_{i}.mid')
            if not os.path.exists(gt_path):
                decode_m2c_frames([f[None] for f in m[i, :T].cpu()], [f[None] for f in c[i, :T].cpu()],
                                  save_path=gt_path, tokenizer=tok, with_velocity=net.with_velocity)
            coord.append(_coordination(os.path.join(d, f'{i}.mid'), gt_path, P, T))
            sg = melody_stats(gm[i, P:T], tok); st = melody_stats(m[i, P:T].cpu(), tok)
            cg = melody_stats(gch[i, P:T], tok); ct = melody_stats(c[i, P:T].cpu(), tok)
            rows.append((sg, st, cg, ct))
        mean = lambda xs: sum(xs) / max(len(xs), 1)
        met = {
            'val_gen/mel_density': mean([sg['n'] / max(st['n'], 1) for sg, st, _, _ in rows]),
            'val_gen/mel_silent': mean([sg['silent'] for sg, _, _, _ in rows]),
            'val_gen/mel_silent_gt': mean([st['silent'] for _, st, _, _ in rows]),
            'val_gen/mel_rep': mean([sg['rep'] for sg, _, _, _ in rows]),
            'val_gen/mel_rep_gt': mean([st['rep'] for _, st, _, _ in rows]),
            'val_gen/mel_uniq': mean([sg['uniq'] for sg, _, _, _ in rows]),
            'val_gen/mel_uniq_gt': mean([st['uniq'] for _, st, _, _ in rows]),
            'val_gen/chord_density': mean([cg['n'] / max(ct['n'], 1) for _, _, cg, ct in rows]),
        }
        # melody-chord coordination of the continuation (eval_metrics H2, the
        # E1 Fig. 2 e-h metrics): generated value, and *_gt for ground truth
        for k in _COORD:
            g = [c[k] for c in coord if c and c.get(k) == c.get(k)]
            r = [c[k + '_ref'] for c in coord if c and c.get(k + '_ref') == c.get(k + '_ref')]
            if g:
                met[f'val_gen/{k}'] = mean(g)
                met[f'val_gen/{k}_gt'] = mean(r)
        with open(os.path.join(self.out_dir, 'metrics.jsonl'), 'a') as f:
            f.write(json.dumps({'step': step, **met}) + '\n')
        print('[val_gen] step %d ' % step + ' '.join(f'{k[8:]} {v:.3f}' for k, v in met.items()),
              flush=True)
        if logger is not None:
            try:
                logger.log_metrics(met, step=step)
            except Exception as e:      # logging must never break training
                print(f'[val_gen] logger: {e!r}')
        return met

    def as_callback(self):
        import lightning as L
        outer = self

        class _CB(L.Callback):
            def on_train_start(self, trainer, pl_module):
                # step-0 baseline (the init), only on a fresh start
                if outer.every > 0 and trainer.is_global_zero and int(trainer.global_step) == 0:
                    outer._last = 0
                    try:
                        outer.run(pl_module, 0, trainer.logger)
                    except Exception as e:
                        print(f'[val_gen] failed at step 0: {e!r}', flush=True)

            def on_validation_epoch_end(self, trainer, pl_module):
                step = int(trainer.global_step)
                if trainer.sanity_checking or not trainer.is_global_zero:
                    return
                if outer.every <= 0 or step % outer.every or step == outer._last:
                    return
                outer._last = step
                try:
                    outer.run(pl_module, step, trainer.logger)
                except Exception as e:
                    print(f'[val_gen] failed at step {step}: {e!r}', flush=True)
        return _CB()
