#!/bin/bash
# Runs QMIX and QMIX (CIA) on the Turn game for seeds 1-3 in parallel (CPU, 1 thread each).
# Usage: bash run_all.sh [T_MAX]   (default 500000; the paper uses 2050000)
T_MAX=${1:-500000}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
for SEED in 1 2 3; do
  for CFG in qmix_turn cia_grad_qmix_turn; do
    nohup python src/main.py --config=$CFG --env-config=turn with env_args.map_name=turn seed=$SEED t_max=$T_MAX use_cuda=False > logs/${CFG}_seed${SEED}.log 2>&1 &
  done
done
wait
