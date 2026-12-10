#!/usr/bin/env bash
cd /root/miniple-track-f
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
P=miniple-challenge_original/.venv/bin/python
for spec in "1x 6e-4 8e-4" "0p3x 1.8e-4 2.4e-4" "0p1x 6e-5 8e-5"; do
  set -- $spec
  echo "=== pilot $1 start $(date -u +%H:%M:%S)"
  $P VariABleS_TrackF/src/continue_pretraining.py \
    --init-checkpoint miniple-challenge_original/baselines/50b/final_l3_mix.pt \
    --italian-dir VariABleS_TrackF/data/italian_v1 --out-dir VariABleS_TrackF/runs/pilot_lr$1_40m \
    --total-tokens 40000000 --warmup-tokens 2000000 --decay-tokens 10000000 \
    --lr $2 --muon-lr $3 --compile --price-per-hour 0.323 2>&1 | grep -v "triton_mm\|AUTOTUNE\|select_algorithm"
  echo "=== pilot $1 exit ${PIPESTATUS[0]} $(date -u +%H:%M:%S)"
done
echo ALLDONE
