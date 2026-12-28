#!/bin/bash
# 28 Dec: HellaSwag-it pin 3677daa (README-only commit) no longer yields data. Rerun with the current commit 10038db
# (data unchanged since 2024-11-02) on the 375M M1 snapshot; only if it reproduces the 11 Dec score exactly, score the 1B models.
cd /root/miniple-track-f; C=miniple-challenge_original; PY=$C/.venv/bin/python; RES=VariABleS_TrackF/results
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
hs() { $PY - "$@" <<'PY'
import sys; sys.path.insert(0, "VariABleS_TrackF/src")
import eval_italian_benchmarks as e
e.DATASET_PINS["hellaswag"]["revision_prefix"] = "10038db5c00a2d40acdba29a2d9e0813f1a6869d"
sys.argv = ["eval_italian_benchmarks.py"] + sys.argv[1:]
e.main()
PY
}
hs --checkpoint /root/snapshots/m1_s1337.pt --data-dir $C/baselines/validation --tasks itabench_hellaswag_it-it \
  --out $RES/box_1b/hellaswag_10038db_check_m1_s1337_375M.json > /root/logs/hs_check.log 2>&1 || { stage "HellaSwag 10038db check failed to run"; exit 1; }
$PY - <<'PY' | tee -a /root/logs/stages.log || { stage "HellaSwag 10038db does NOT reproduce 11 Dec: 1B HellaSwag not run"; exit 1; }
import json
old = json.load(open("VariABleS_TrackF/results/snapshot_benchmarks/italian/m1_s1337_tokens_00375029760.json"))["tasks"]["itabench_hellaswag_it-it"]
new = json.load(open("VariABleS_TrackF/results/box_1b/hellaswag_10038db_check_m1_s1337_375M.json"))["tasks"]["itabench_hellaswag_it-it"]
a = {k: old["metrics"][k] for k in ("acc,none", "acc_norm,none")}; b = {k: new["metrics"][k] for k in a}
print("HellaSwag 10038db check:", old["sample_len"], new["sample_len"], a, b)
assert old["sample_len"] == new["sample_len"] and all(abs(a[k] - b[k]) < 1e-9 for k in a)
PY
stage "HellaSwag 10038db reproduces 11 Dec exactly"
for m in m1_1b_s1337 m2_1b_s1337; do
  hs --checkpoint VariABleS_TrackF/runs/$m/final.pt --data-dir $C/baselines/validation --tasks itabench_hellaswag_it-it \
    --out $RES/italian_benchmarks/${m}_hellaswag_10038db.json > /root/logs/hs_$m.log 2>&1 && stage "HellaSwag $m OK" || stage "HellaSwag $m failed"
done
stage "HELLASWAG DONE"
