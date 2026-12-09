#!/bin/bash
# Per-patient analyses added in revision, four datasets, 3 processes in parallel (single-threaded BLAS). Needs the datasets under data/.
# Usage: bash code/run_r1_queue.sh        (about 50 min on 8 cores; writes results/paper2_r1/<dataset>/sub-*.json and .npz)
cd "$(dirname "$0")/.."
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
for ds in acute chronic sf ll; do
  for s in $($PY code/r1_analyses.py list $ds); do echo "$ds $s"; done
done > logs/r1_queue.txt
PY=$PY xargs -P 3 -L 1 sh -c '$PY code/r1_analyses.py unit $0 $1 > logs/r1_$0_$1.log 2>&1 || echo "FAIL $0 $1" >> logs/r1_fail.txt' < logs/r1_queue.txt
