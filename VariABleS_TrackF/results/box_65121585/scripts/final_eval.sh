#!/bin/bash
# Final evaluation, once (tasks 45, 46): M0 first as a gate, then the six trained models.
set -uo pipefail
cd /root/miniple-track-f
export OMP_NUM_THREADS=4
R=$PWD; C=$R/miniple-challenge_original; PY=$C/.venv/bin/python; S=$R/VariABleS_TrackF/src
OUT=$R/VariABleS_TrackF/results/ce; RUNS=$R/VariABleS_TrackF/runs; VAL=$C/baselines/validation
TEST=$R/VariABleS_TrackF/data/italian_v1/test.bin
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
die() { stage "FINAL EVAL STOPPED: $*"; exit 1; }
mkdir -p $OUT
stage "11 final evaluation (tasks 45, 46)"
# test.bin must be the file the proposal names (hash in results/italian_v1/metadata.json).
$PY - <<PYEOF || die "test.bin hash does not match metadata"
import json, hashlib
h = hashlib.sha256(open("$TEST", "rb").read()).hexdigest()
assert h in open("$R/VariABleS_TrackF/results/italian_v1/metadata.json").read(), h
print("test.bin sha256 OK", h[:12])
PYEOF
ev() { # $1 name, $2 checkpoint
  $PY $S/eval_ce.py --checkpoint $2 --data $TEST --out $OUT/$1_italian_test.json > /root/logs/ce_$1_it.log 2>&1 || return 1
  $PY $S/eval_ce.py --checkpoint $2 --data $VAL/val_l2.bin --out $OUT/$1_english_all.json > /root/logs/ce_$1_en.log 2>&1 || return 1
  (cd $C && $PY scripts/evaluate_loss.py --checkpoint $2 --batch-size 20 --out $OUT/$1_english_128_course.json) > /root/logs/ce_$1_course.log 2>&1 || return 1
  stage "final eval $1 done: $($PY -c "import json; f=lambda p: json.load(open(p)); print('Italian test', round(f('$OUT/$1_italian_test.json')['ce'],4), '| English all', round(f('$OUT/$1_english_all.json')['ce'],4), '| English 128 course', round(f('$OUT/$1_english_128_course.json')['loss'],4))" | head -c 400)"
}
ev m0 $C/baselines/50b/final_l3_mix.pt || die "M0 failed (see /root/logs/ce_m0_*.log)"
# Gate: course protocol on M0 must reproduce L7 (2.799646) within 0.001 before any trained model is scored.
$PY - <<PYEOF || die "M0 gate failed"
import json
ce = json.load(open("$OUT/m0_english_128_course.json"))["loss"]
print("M0 course CE", ce); assert ce is not None and abs(ce - 2.799646) < 0.001
PYEOF
stage "M0 gate OK"
for m in m1_s1337 m1_s1338 m1_s1339 m2_s1337 m2_s1338 m2_s1339; do
  ev $m $RUNS/$m/final.pt || die "$m failed (see /root/logs/ce_${m}_*.log)"
done
stage "FINAL EVAL DONE"
