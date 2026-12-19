"""Did the stream experts (train.sh expert_mel / expert_chord) finish
learning? Prints the global step of every saved checkpoint and, when
TensorBoard logs exist, the first / lowest / last validation loss."""
import glob
import os

import torch

os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')

for s in ('mel', 'chord'):
    print('==', s)
    run = f'cp_transformer_v0.42_size1_pop909ft_expert_{s}_batch_*_schedule'
    for f in sorted(glob.glob(f'ckpt/{run}/*.ckpt')):
        step = torch.load(f, map_location='cpu', weights_only=False).get('global_step')
        print(f'  step {step:>5}  {os.path.basename(f)}')
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as e:          # tensorboard missing or broken: steps suffice
        print(f'  (no tensorboard: {e.__class__.__name__})')
        continue
    for d in sorted(glob.glob(f'tb_logs/{run}/version_*')):
        ea = EventAccumulator(d)
        ea.Reload()
        if 'val_loss' not in ea.Tags()['scalars']:
            continue
        v = ea.Scalars('val_loss')
        lo = min(v, key=lambda x: x.value)
        print(f'  {os.path.basename(d)}: val_loss first {v[0].value:.4f} (step {v[0].step})'
              f' | min {lo.value:.4f} (step {lo.step}) | last {v[-1].value:.4f} (step {v[-1].step})')
