#!/bin/bash
# Evaluation of the two 1B branch runs (28 Dec), once each, same protocol as 11 Dec (final_eval.sh, pipeline.sh):
# CE on Italian test / all English val / course 128, then English and Italian benchmarks, then generations.
# Waits for run_1b.sh. If M2 failed, M1 is still evaluated (M1 is the priority). Run in tmux:
#   bash VariABleS_TrackF/results/box_1b/scripts/eval_1b.sh 2>&1 | tee /root/logs/eval_1b.log
set -uo pipefail
cd /root/miniple-track-f
export OMP_NUM_THREADS=4
R=$PWD; C=$R/miniple-challenge_original; PY=$C/.venv/bin/python; S=$R/VariABleS_TrackF/src
RES=$R/VariABleS_TrackF/results; OUT=$RES/ce; RUNS=$R/VariABleS_TrackF/runs; VAL=$C/baselines/validation
TEST=$R/VariABleS_TrackF/data/italian_v1x/test.bin
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
mkdir -p $OUT $RES/english_benchmarks $RES/italian_benchmarks $RES/generations

# run.log holds only the current run_1b.sh; stages.log still has the 14:13 STOPPED line from the first Italian build.
until grep -q "RUNS DONE\|STOPPED" /root/logs/run.log; do sleep 60; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done  # GPU must be free
MODELS=""; for m in m1_1b_s1337 m2_1b_s1337; do [ -f $RUNS/$m/final.pt ] && MODELS="$MODELS $m"; done
stage "4 evaluation of the 1B models:$MODELS"
[ -n "$MODELS" ] || { stage "EVAL 1B STOPPED: no final.pt"; exit 1; }

# The Italian test set must be the one used on 11 Dec (italian_v1x copies it unchanged).
$PY - <<PYEOF || { stage "EVAL 1B STOPPED: test.bin hash differs from results/italian_v1/metadata.json"; exit 1; }
import json, hashlib
h = hashlib.sha256(open("$TEST", "rb").read()).hexdigest()
assert h == json.load(open("$RES/italian_v1/metadata.json"))["sha256"]["test.bin"], h
print("test.bin sha256 OK", h[:12])
PYEOF

# 1. CE, the main result: once per model on the test set.
for m in $MODELS; do
  K=$RUNS/$m/final.pt
  $PY $S/eval_ce.py --checkpoint $K --data $TEST --out $OUT/${m}_italian_test.json > /root/logs/ce_${m}_it.log 2>&1 \
  && $PY $S/eval_ce.py --checkpoint $K --data $VAL/val_l2.bin --out $OUT/${m}_english_all.json > /root/logs/ce_${m}_en.log 2>&1 \
  && (cd $C && $PY scripts/evaluate_loss.py --checkpoint $K --batch-size 20 --out $OUT/${m}_english_128_course.json) > /root/logs/ce_${m}_course.log 2>&1 \
  && stage "CE $m: $($PY -c "import json; f=lambda p: json.load(open(p)); print('Italian test', round(f('$OUT/${m}_italian_test.json')['ce'],4), '| English all', round(f('$OUT/${m}_english_all.json')['ce'],4), '| English 128 course', round(f('$OUT/${m}_english_128_course.json')['loss'],4))")" \
  || stage "CE $m FAILED (see /root/logs/ce_${m}_*.log)"
done
mkdir -p $RES/runs; for m in $MODELS; do mkdir -p $RES/runs/$m && cp $RUNS/$m/metrics.jsonl $RES/runs/$m/; done
(cd $RUNS && sha256sum $(for m in $MODELS; do echo $m/final.pt; done) > $RES/box_1b/final_sha256.txt)
stage "CE DONE (results/ce, results/runs, results/box_1b/final_sha256.txt)"

# 2. Benchmarks (non-blocking), with a smoke test first as on 10 Dec.
K0=$RUNS/$(echo $MODELS | cut -d' ' -f1)/final.pt
$PY $S/eval_english_benchmarks.py --checkpoint $K0 --data-dir $VAL --limit 5 --out /root/logs/smoke_en_1b.json > /root/logs/smoke_en_1b.log 2>&1 && stage "English evaluator smoke test OK" || stage "English evaluator smoke test FAILED"
$PY $S/eval_italian_benchmarks.py --checkpoint $K0 --data-dir $VAL --limit 5 --out /root/logs/smoke_it_1b.json > /root/logs/smoke_it_1b.log 2>&1 && stage "Italian evaluator smoke test OK" || stage "Italian evaluator smoke test FAILED"
gen() { $PY - <<PYEOF
import json, subprocess
p=json.load(open("$S/prompts.json")); st=p["settings"]; out=[]
for q in p["prompts"]:
    r=subprocess.run(["$PY","scripts/generate.py","--checkpoint","$1","--data-dir","$VAL","--prompt",q["text"],
      "--max-new-tokens",str(st["max-new-tokens"]),"--temperature",str(st["temperature"]),"--top-p",str(st["top-p"]),
      "--top-k",str(st["top-k"]),"--seed",str(st["seed"]),"--batch-size",str(st["batch-size"])],cwd="$C",capture_output=True,text=True)
    out.append({"id":q["id"],"returncode":r.returncode,"stdout":r.stdout[-4000:],"stderr":r.stderr[-1500:]})
json.dump(out,open("$2","w"),indent=1,ensure_ascii=False)
PYEOF
}
for m in $MODELS; do
  K=$RUNS/$m/final.pt
  $PY $S/eval_english_benchmarks.py --checkpoint $K --data-dir $VAL --out $RES/english_benchmarks/$m.json > /root/logs/eval_en_$m.log 2>&1 || stage "English benchmarks $m failed"
  $PY $S/eval_italian_benchmarks.py --checkpoint $K --data-dir $VAL --out $RES/italian_benchmarks/$m.json > /root/logs/eval_it_$m.log 2>&1 || stage "Italian benchmarks $m failed"
  gen $K $RES/generations/$m.json > /root/logs/gen_$m.log 2>&1 || stage "generations $m failed"
  stage "evaluations $m finished"
done
cp /root/logs/stages.log $RES/box_1b/stages.log
stage "EVAL 1B DONE"
