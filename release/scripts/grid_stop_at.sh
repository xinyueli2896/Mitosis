#!/usr/bin/env bash
# Companion to colab_grid.sh: end each grid variant once its val_gen has
# logged step STOP_AT (default 1000), so the grid moves on to the next
# variant early (that variant is then reported FAILED in logs/grid.log, which
# is expected). Run in the background from release/:
#   setsid nohup bash scripts/grid_stop_at.sh > logs/stop_at.log 2>&1 < /dev/null &
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STOP_AT="${STOP_AT:-1000}"; seen=""
# variants that already passed STOP_AT before this watcher started are done
for m in duet/temp/val_gen/*grid_fl*/metrics.jsonl; do
    [[ -f "$m" ]] && grep -q "\"step\": $STOP_AT," "$m" && seen="$seen $m"
done
while pgrep -f colab_grid.sh >/dev/null; do
    for m in duet/temp/val_gen/*grid_fl*/metrics.jsonl; do
        [[ -f "$m" && "$seen" != *"$m"* ]] || continue
        if grep -q "\"step\": $STOP_AT," "$m"; then
            echo "$(date -u +%H:%M) stop $m"
            pkill -f 'cp_transformer_m2c_duet_block_diffusion\.py'
            seen="$seen $m"
        fi
    done
    sleep 30
done
echo "$(date -u +%H:%M) grid finished"
