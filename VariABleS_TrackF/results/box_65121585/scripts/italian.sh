#!/bin/bash
# Italian benchmarks for all 7 models, after the FAQ dataset pin fix (11 Dec).
set -uo pipefail
cd /root/miniple-track-f
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
C=$PWD/miniple-challenge_original; PY=$C/.venv/bin/python; RES=VariABleS_TrackF/results; RUNS=$PWD/VariABleS_TrackF/runs
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
stage "10 Italian benchmarks, all models (FAQ pin fixed)"
for m in m0 m1_s1337 m1_s1338 m1_s1339 m2_s1337 m2_s1338 m2_s1339; do
  K=$RUNS/$m/final.pt; [ $m = m0 ] && K=$C/baselines/50b/final_l3_mix.pt
  [ -f $RES/italian_benchmarks/$m.json ] && continue
  $PY VariABleS_TrackF/src/eval_italian_benchmarks.py --checkpoint $K --data-dir $C/baselines/validation \
    --out $RES/italian_benchmarks/$m.json > /root/logs/eval_it_$m.log 2>&1 && stage "Italian benchmarks $m OK" || stage "Italian benchmarks $m failed"
done
stage "ITALIAN DONE"
