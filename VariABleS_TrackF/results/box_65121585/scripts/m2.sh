#!/bin/bash
# M2 seeds overnight (task 43): starts after the pipeline ends and the cleaned replay files are verified.
set -uo pipefail
cd /root/miniple-track-f
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4  # same as the M1 pipeline
PY=/root/miniple-track-f/miniple-challenge_original/.venv/bin/python
S=VariABleS_TrackF/src; D=VariABleS_TrackF/data; RUNS=VariABleS_TrackF/runs; R=$D/english_replay_noval
CK=miniple-challenge_original/baselines/50b/final_l3_mix.pt
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
# Wait for the pipeline (ALL DONE, or its tmux session gone) and for the replay build.
until grep -q "ALL DONE" /root/logs/stages.log || ! tmux has-session -t pipeline 2>/dev/null; do sleep 60; done
until grep -q "^replay exit" /root/logs/replay.log 2>/dev/null; do sleep 60; done
grep -q "^replay ready" /root/logs/replay.log || { stage "M2 NOT started: replay build failed (see /root/logs/replay.log)"; exit 1; }
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done  # GPU must be free
stage "8 M2 seeds (task 43)"
for s in 1337 1338 1339; do
  IT=$D/italian_v1; [ $s != 1337 ] && IT=$D/italian_v1_s$s
  [ -f $RUNS/m2_s$s/final.pt ] && continue
  stage "M2 seed $s start"
  $PY $S/continue_pretraining.py --init-checkpoint $CK --italian-dir $IT --out-dir $RUNS/m2_s$s --seed $s \
    --total-tokens 500000000 --warmup-tokens 25000000 --decay-tokens 125000000 --lr 1.8e-4 --muon-lr 2.4e-4 \
    --eval-every-tokens 8192000 --compile --price-per-hour 0.282 \
    --english-share 0.2 --english-replay $R/decay_l2_noval.bin --english-replay $R/decay_l3_qa_noval.bin \
    --english-replay $R/decay_l2_noval.bin --english-replay $R/decay_l3_style_noval.bin \
    > /root/logs/m2_s$s.log 2>&1 || { stage "M2 seed $s FAILED (see /root/logs/m2_s$s.log)"; exit 1; }
  stage "M2 seed $s done: $(tail -1 $RUNS/m2_s$s/metrics.jsonl | head -c 300)"
done
stage "M2 ALL DONE"

# 9: Italian benchmarks that failed in the pipeline (old ../utils task paths, fixed 10 Dec), then all M2 evaluations.
C=/root/miniple-track-f/miniple-challenge_original; VAL=$C/baselines/validation; RES=VariABleS_TrackF/results; SA=$PWD/$S
stage "9 evaluations: Italian reruns, then M2"
it() { $PY $S/eval_italian_benchmarks.py --checkpoint $2 --data-dir $VAL --out $RES/italian_benchmarks/$1.json > /root/logs/eval_it_$1.log 2>&1 && stage "Italian benchmarks $1 OK" || stage "Italian benchmarks $1 failed"; }
$PY $S/eval_italian_benchmarks.py --checkpoint $PWD/$CK --data-dir $VAL --limit 5 --out /root/logs/smoke_it.json > /root/logs/smoke_it.log 2>&1 && stage "Italian evaluator smoke test OK" || { stage "Italian evaluator smoke test FAILED again: skipping Italian benchmarks"; NOIT=1; }
gen() { $PY - <<PYEOF
import json, subprocess
p=json.load(open("$SA/prompts.json")); st=p["settings"]; out=[]
for q in p["prompts"]:
    r=subprocess.run(["$PY","scripts/generate.py","--checkpoint","$1","--data-dir","$VAL","--prompt",q["text"],
      "--max-new-tokens",str(st["max-new-tokens"]),"--temperature",str(st["temperature"]),"--top-p",str(st["top-p"]),
      "--top-k",str(st["top-k"]),"--seed",str(st["seed"]),"--batch-size",str(st["batch-size"])],cwd="$C",capture_output=True,text=True)
    out.append({"id":q["id"],"returncode":r.returncode,"stdout":r.stdout[-4000:],"stderr":r.stderr[-1500:]})
json.dump(out,open("$2","w"),indent=1,ensure_ascii=False)
PYEOF
}
if [ -z "${NOIT:-}" ]; then
  [ -f $RES/italian_benchmarks/m0.json ] || it m0 $PWD/$CK
  for s in 1337 1338 1339; do [ -f $RES/italian_benchmarks/m1_s$s.json ] || it m1_s$s $PWD/$RUNS/m1_s$s/final.pt; done
fi
for s in 1337 1338 1339; do
  K=$PWD/$RUNS/m2_s$s/final.pt
  $PY $S/eval_english_benchmarks.py --checkpoint $K --data-dir $VAL --out $RES/english_benchmarks/m2_s$s.json > /root/logs/eval_en_m2_s$s.log 2>&1 || stage "English benchmarks m2_s$s failed"
  [ -z "${NOIT:-}" ] && it m2_s$s $K
  gen $K $PWD/$RES/generations/m2_s$s.json > /root/logs/gen_m2_s$s.log 2>&1 || stage "generations m2_s$s failed"
  stage "evaluations m2_s$s finished"
done
stage "EVERYTHING DONE"
