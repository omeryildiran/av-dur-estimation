#!/bin/bash
# Runs the literature fits one dataset after another, one numpy thread per worker, NWORK workers.
# Usage (from literature_reanalysis/): nohup bash scripts/run_queue.sh > results/queue_log.txt 2>&1 &
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NWORK=${NWORK:-6}
PY=~/anaconda3/envs/mathmod/bin/python
while pgrep -f "litfit.acerbi2018" >/dev/null; do sleep 30; done
$PY -m litfit.locke2017 fusion switching causal > results/locke2017/fit_log.txt 2>&1
$PY -m litfit.liu2026 fusion switching switching_task causal > results/liu2026/fit_log.txt 2>&1
