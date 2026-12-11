#!/bin/bash
# Task 68: English and Italian benchmarks on the snapshots of M1 and M2 seed 1337 (final.pt and M0 are already done).
set -uo pipefail
cd /root/miniple-track-f
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
C=$PWD/miniple-challenge_original; PY=$C/.venv/bin/python; RUNS=$PWD/VariABleS_TrackF/runs
OUT=VariABleS_TrackF/results/snapshot_benchmarks; mkdir -p $OUT/english $OUT/italian
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
stage "12 snapshot benchmarks (task 68)"
for t in 00025067520 00099942400 00199884800 00299827200 00375029760 00399769600; do
  for r in m1_s1337 m2_s1337; do
    K=$RUNS/$r/snapshots/tokens_$t.pt; n=${r}_tokens_$t
    [ -f $OUT/italian/$n.json ] && continue
    $PY VariABleS_TrackF/src/eval_english_benchmarks.py --checkpoint $K --data-dir $C/baselines/validation --out $OUT/english/$n.json > /root/logs/snap_en_$n.log 2>&1 || stage "snapshot English $n failed"
    $PY VariABleS_TrackF/src/eval_italian_benchmarks.py --checkpoint $K --data-dir $C/baselines/validation --out $OUT/italian/$n.json > /root/logs/snap_it_$n.log 2>&1 || stage "snapshot Italian $n failed"
    stage "snapshot $n done"
  done
done
stage "SNAPSHOTS DONE"
