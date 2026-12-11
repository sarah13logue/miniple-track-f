#!/bin/bash
# Runs everything after setup without supervision. Blocking checks stop the pipeline; evaluations do not.
set -uo pipefail
R=/root/miniple-track-f; C=$R/miniple-challenge_original; PY=$C/.venv/bin/python
CK=$C/baselines/50b/final_l3_mix.pt; VAL=$C/baselines/validation
D=$R/VariABleS_TrackF/data; RUNS=$R/VariABleS_TrackF/runs; RES=$R/VariABleS_TrackF/results; S=$R/VariABleS_TrackF/src
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
PRICE=0.282
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
die() { stage "STOPPED: $*"; exit 1; }
cd $R

stage "0 waiting for setup"
until grep -q "^all done" /root/logs/setup.log; do sleep 30; done
grep -q "ckpt exit 0" /root/logs/ckpt.log || die "checkpoint download/verify failed"
grep -q "italian exit 0" /root/logs/italian.log || die "Italian build failed"
$PY - <<PYEOF || die "Italian data hashes differ from the Mac build"
import json
a=json.load(open("$D/italian_v1/metadata.json"))["sha256"]; b=json.load(open("$RES/italian_v1/metadata.json"))["sha256"]
assert a==b,(a,b); print("italian_v1 hashes identical to the Mac build")
PYEOF

stage "1 environment record (task 69)"
E=$RES/env_65121585; mkdir -p $E
nvidia-smi -q > $E/nvidia_smi_q.txt; nvidia-smi > $E/nvidia_smi.txt; lscpu > $E/lscpu.txt; free -g > $E/free.txt; df -h / > $E/df.txt
$PY -m pip freeze > $E/pip_freeze.txt; env | grep -E "OMP|TORCHINDUCTOR|CUDA" > $E/thread_env.txt
echo "compile cache: default TorchInductor cache in /tmp, warm across runs on this box" > $E/compile_cache.txt

stage "2 eval_ce check on M0 (task 64)"
$PY $S/eval_ce.py --checkpoint $CK --data $VAL/val_l2.bin --sequences 128 --out $RES/m0/eval_ce_english_128_check.json > /root/logs/eval_ce_check.log 2>&1 || die "eval_ce failed"
$PY -c "import json;d=json.load(open(\"$RES/m0/eval_ce_english_128_check.json\"));print(\"eval_ce M0 English 128:\",d[\"ce\"]);assert abs(d[\"ce\"]-2.799646)<0.001" | tee -a /root/logs/stages.log || die "eval_ce does not reproduce 2.799646 within 0.001"

stage "3 seed copies (task 66)"
for s in 1338 1339; do [ -f $D/italian_v1_s$s/metadata.json ] || $PY $S/shuffle_italian_train.py --italian-dir $D/italian_v1 --seed $s > /root/logs/shuffle_$s.log 2>&1 || die "shuffle $s failed"; done

stage "4 data-order evidence (task 70)"
$PY - > /root/logs/data_order.log 2>&1 <<PYEOF
import json, hashlib, numpy as np, pyarrow.parquet as pq
d=pq.read_table("$D/italian_v1/documents.parquet",columns=["id","split","position"]).to_pandas()
tr=d[d.split=="train"].sort_values("position").id.tolist()
out={}
for s in (1337,1338,1339):
    path="$D/italian_v1" if s==1337 else f"$D/italian_v1_s{s}"
    order=list(range(len(tr))) if s==1337 else np.random.default_rng(s).permutation(len(tr))
    x=np.memmap(f"{path}/train.bin",dtype=np.uint16,mode="r")[:399_933_440]
    out[s]={"first_5_document_ids":[tr[i] for i in order[:5]],"sha256_first_399933440_tokens":hashlib.sha256(x.tobytes()).hexdigest()}
json.dump(out,open("$RES/data_order_evidence.json","w"),indent=1); print(json.dumps(out,indent=1))
PYEOF
[ $? -eq 0 ] || stage "data-order evidence failed (non-blocking)"

stage "5 seed check (task 65)"
sc() { $PY $S/continue_pretraining.py --init-checkpoint $CK --italian-dir $1 --out-dir $RUNS/$2 --seed $3 \
  --total-tokens 8192000 --warmup-tokens 1638400 --decay-tokens 1638400 --lr 1.8e-4 --muon-lr 2.4e-4 \
  --eval-every-tokens 8192000 --snapshot-every-tokens 0 --compile --price-per-hour $PRICE > /root/logs/$2.log 2>&1; }
[ -f $RUNS/seedcheck_1337/final.pt ] || sc $D/italian_v1 seedcheck_1337 1337 || stage "seed check 1337 failed (non-blocking)"
[ -f $RUNS/seedcheck_1338_same/final.pt ] || sc $D/italian_v1 seedcheck_1338_same 1338 || stage "seed check 1338 same failed (non-blocking)"
[ -f $RUNS/seedcheck_1338_shuffled/final.pt ] || sc $D/italian_v1_s1338 seedcheck_1338_shuffled 1338 || stage "seed check 1338 shuffled failed (non-blocking)"
$PY - <<PYEOF | tee -a /root/logs/stages.log
import json
def tr(n): return {e["step"]:e["loss"] for e in map(json.loads,open(f"$RUNS/{n}/metrics.jsonl")) if e["event"]=="train"}
a,b,c=tr("seedcheck_1337"),tr("seedcheck_1338_same"),tr("seedcheck_1338_shuffled")
res={"same_data_max_abs_diff":max(abs(a[k]-b[k]) for k in a),"shuffled_max_abs_diff":max(abs(a[k]-c[k]) for k in a),"steps":sorted(a)}
json.dump(res,open("$RES/seed_check.json","w"),indent=1); print("seed check:",res)
PYEOF

stage "6 M1 seeds (task 42)"
for s in 1337 1338 1339; do
  IT=$D/italian_v1; [ $s != 1337 ] && IT=$D/italian_v1_s$s
  [ -f $RUNS/m1_s$s/final.pt ] && continue
  stage "M1 seed $s start"
  $PY $S/continue_pretraining.py --init-checkpoint $CK --italian-dir $IT --out-dir $RUNS/m1_s$s --seed $s \
    --total-tokens 500000000 --warmup-tokens 25000000 --decay-tokens 125000000 --lr 1.8e-4 --muon-lr 2.4e-4 \
    --eval-every-tokens 8192000 --compile --price-per-hour $PRICE > /root/logs/m1_s$s.log 2>&1 || die "M1 seed $s failed (see /root/logs/m1_s$s.log)"
  stage "M1 seed $s done: $(tail -1 $RUNS/m1_s$s/metrics.jsonl | head -c 300)"
done

stage "7 overnight evaluations (non-blocking): M0 then M1 benchmarks and generations"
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
ev() { # $1 name, $2 checkpoint
  mkdir -p $RES/generations $RES/italian_benchmarks $RES/english_benchmarks
  $PY $S/eval_english_benchmarks.py --checkpoint $2 --data-dir $VAL --out $RES/english_benchmarks/$1.json > /root/logs/eval_en_$1.log 2>&1 || stage "English benchmarks $1 failed"
  $PY $S/eval_italian_benchmarks.py --checkpoint $2 --data-dir $VAL --out $RES/italian_benchmarks/$1.json > /root/logs/eval_it_$1.log 2>&1 || stage "Italian benchmarks $1 failed"
  gen $2 $RES/generations/$1.json > /root/logs/gen_$1.log 2>&1 || stage "generations $1 failed"
  stage "evaluations $1 finished"
}
$PY $S/eval_italian_benchmarks.py --checkpoint $CK --data-dir $VAL --limit 5 --out /root/logs/smoke_it.json > /root/logs/smoke_it.log 2>&1 && stage "Italian evaluator smoke test OK" || stage "Italian evaluator smoke test FAILED"
$PY $S/eval_english_benchmarks.py --checkpoint $CK --data-dir $VAL --limit 5 --out /root/logs/smoke_en.json > /root/logs/smoke_en.log 2>&1 && stage "English evaluator smoke test OK" || stage "English evaluator smoke test FAILED"
ev m0 $CK
for s in 1337 1338 1339; do ev m1_s$s $RUNS/m1_s$s/final.pt; done
stage "ALL DONE"
