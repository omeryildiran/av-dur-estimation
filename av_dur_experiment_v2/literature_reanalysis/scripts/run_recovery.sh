#!/bin/bash
# Model recovery on the two binary datasets, after the main fits. Rate data use 2 workers (alongside the
# localization fits); heading data wait for those and use 6.
# Usage (from literature_reanalysis/): nohup bash scripts/run_recovery.sh > results/recovery_queue_log.txt 2>&1 &
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=~/anaconda3/envs/mathmod/bin/python
while pgrep -f "litfit.locke2017" >/dev/null; do sleep 30; done
NWORK=2 $PY -m litfit.recovery locke2017 switching causal > results/locke2017/recovery_log.txt 2>&1
while pgrep -f "litfit.liu2026" >/dev/null || pgrep -f "run_queue.sh" >/dev/null; do sleep 60; done
NWORK=6 $PY -m litfit.recovery acerbi2018 switching causal > results/acerbi2018/recovery_log.txt 2>&1
