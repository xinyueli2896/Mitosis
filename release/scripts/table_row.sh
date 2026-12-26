#!/usr/bin/env bash
# Re-render Table 1 from an existing evaluate.sh run, and cut one system's
# per-sample metrics out of its CSV (for rebuilding Figure 2 elsewhere).
# CPU only, seconds. Nothing is rescored.
#
#   sbatch -p cscc-cpu-p -q cscc-cpu-qos slurm/run.sbatch table_row.sh E1_sc5 A3exp24p
#
# Writes duet/figures/<tag>_quality_all.tex (every scored system, variants
# included) and duet/temp/<system>_metrics.csv. Prints the Ours block.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
TAG="${1:?results tag, e.g. E1_sc5}"; SYS="${2:?system id, e.g. A3exp24p}"
need "results/${TAG}_pooled.csv" "Run evaluate.sh with RESULTS_TAG_OVERRIDE=$TAG first."
python e1_quality_table.py --pooled results/${TAG}_pooled.csv --out figures/${TAG}_quality_all.tex \
    --metrics h3 --per-sample --bold-exclude S1 --group-column --digits 4
awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="system") c=i; print; next} $c==S' S="$SYS" \
    results/${TAG}_metrics.csv > temp/${SYS}_metrics.csv
echo "[table_row] $(($(wc -l < temp/${SYS}_metrics.csv) - 1)) rows -> $DUET/temp/${SYS}_metrics.csv"
sed -n '/Ours/,/hline/p' figures/${TAG}_quality_all.tex
echo "[table_row] table: $DUET/figures/${TAG}_quality_all.tex"
