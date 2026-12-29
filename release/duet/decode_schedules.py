"""Free-running decode of a trained Duet checkpoint on fixed val windows under
several decode schedules, with the val_generate.py melody metrics. Asks
whether the melody dropout depends on the draft/query path of the decode
(ctc_alt drafts the leader, then denoises with the draft in the query slot).

  python decode_schedules.py --ckpt <run dir or .ckpt> \
      --schedules ctc_alt,ctc_m,ctc_c,refine,ctc_alt:A3_CTC_DENOISE_LEADER=0

A schedule entry is A3_SCHEDULE[:KEY=val[:KEY=val]] (extra env for that run).
MIDIs + metrics.jsonl under temp/decode_sched/<run>/<entry>/.
"""
import argparse, os, random
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', action='append', required=True)
    p.add_argument('--schedules', default='ctc_alt,ctc_m,ctc_c,refine')
    p.add_argument('--task', default='melchord')
    p.add_argument('--n', type=int, default=8, help='val windows')
    p.add_argument('--seeds', default='0', help='comma list; one decode per seed')
    p.add_argument('--out', default='temp/decode_sched')
    args = p.parse_args()

    from cp_transformer_m2c_duet_block_diffusion_inference import load_model
    from cp_transformer_m2c_moe import FramedDataset, TRAIN_LENGTH
    from ckpt_utils import resolve_best_ckpt
    from tasks import get_task
    from val_generate import ValGenerate

    task = get_task(args.task)
    mod_a, mod_b = task.mod_a_path, task.mod_b_path
    db_map = os.path.splitext(mod_b)[0] + '.downbeats.pt'
    for ck in args.ckpt:
        path = resolve_best_ckpt(ck)
        run = os.path.basename(os.path.dirname(path)) if os.path.isfile(path) else os.path.basename(path)
        print(f'\n=== {path}', flush=True)
        net = load_model(path, model_size='large', moe_num_experts=4, moe_topk=2).cuda().eval()
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        val = FramedDataset(mod_b, TRAIN_LENGTH, args.n, split='val',
                            mel_path=mod_a, downbeat_path=db_map)
        windows = None
        for entry in args.schedules.split(','):
            sched, *extra = entry.split(':')
            kv = dict(e.split('=', 1) for e in extra)
            saved = {k: os.environ.get(k) for k in kv}
            os.environ.update(kv)
            try:
                for seed in [int(s) for s in args.seeds.split(',')]:
                    vg = ValGenerate(val, os.path.join(args.out, run, entry.replace(':', '_')),
                                     n=args.n, schedule=sched, seed=seed)
                    if windows is not None:
                        vg._windows = windows
                    print(f'--- {entry} seed {seed}', flush=True)
                    vg.run(net, seed)
                    windows = vg._windows
            finally:
                for k, v in saved.items():
                    if v is None: os.environ.pop(k, None)
                    else: os.environ[k] = v
        del net; torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
