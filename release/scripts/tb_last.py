"""Latest value (and step) of each TensorBoard scalar matching a pattern, from a run's event files.

  python scripts/tb_last.py duet/tb_logs/<run> [regex, default val_]
Needs only tensorboard or tensorboardX (whichever the training logger used).
"""
import glob, os, re, struct, sys

try:
    from tensorboard.compat.proto import event_pb2
except ImportError:
    from tensorboardX.proto import event_pb2


def scalars(path):
    with open(path, 'rb') as f:
        b = f.read()
    i = 0
    while i + 12 <= len(b):
        n = struct.unpack('Q', b[i:i + 8])[0]
        e = event_pb2.Event()
        e.ParseFromString(b[i + 12:i + 12 + n])
        i += 12 + n + 4
        for v in e.summary.value:
            val = v.simple_value if v.HasField('simple_value') else (v.tensor.float_val[0] if v.tensor.float_val else None)
            if val is not None:
                yield e.step, v.tag, val


run, pat = sys.argv[1], re.compile(sys.argv[2] if len(sys.argv) > 2 else 'val_')
last = {}
for f in sorted(glob.glob(os.path.join(run, '**', 'events.out.tfevents.*'), recursive=True), key=os.path.getmtime):
    for step, tag, val in scalars(f):
        if pat.search(tag) and (tag not in last or step >= last[tag][0]):
            last[tag] = (step, val)
for tag in sorted(last):
    print(f'{tag:40s} {last[tag][1]:.4f}  (step {last[tag][0]})')
