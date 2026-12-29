"""Colab monitor + keepalive cell: %run /content/Mitosis/release/scripts/colab_mon.py
Every 60 s: time, RAM, grid.log and the val_gen metric lines of every grid run."""
import subprocess, time
from IPython.display import clear_output
CMD = ("cd /content/Mitosis/release; date -u; free -g | sed -n 2p; "
       "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; "
       "cat logs/grid.log logs/chain*.log 2>/dev/null | grep -v '^$' | tail -20; "
       "grep -aH 'val_gen. step' logs/grid_fl*.log 2>/dev/null | sed 's/logs.grid_fl//; s/.log:.val_gen.//' | cut -c1-230")
while True:
    out = subprocess.run(CMD, shell=True, capture_output=True, text=True).stdout
    clear_output(wait=True)
    print(out, flush=True)
    time.sleep(60)
