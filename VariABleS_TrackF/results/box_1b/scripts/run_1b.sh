#!/bin/bash
# 1B branch runs (28 Dec): M1 then M2, seed 1337, each loaded from its own 500M run's snapshot after update 2289
# (375,029,760 tokens, the last update before the cooldown) and continued to 1B tokens (6,103 updates).
# The snapshots hold weights only, so the optimizer starts fresh with a 25M-token re-warm (disclosed in the report).
# Needs: setup_1b.sh finished, and the two snapshots copied from Drive (MiniPLE_TrackF) to /root/snapshots/{m1,m2}_s1337.pt.
# Run in tmux:  PRICE=<$/h of this box> bash VariABleS_TrackF/results/box_1b/scripts/run_1b.sh
set -uo pipefail
R=/root/miniple-track-f; C=$R/miniple-challenge_original; PY=$C/.venv/bin/python
CK=$C/baselines/50b/final_l3_mix.pt; VAL=$C/baselines/validation
D=$R/VariABleS_TrackF/data; RUNS=$R/VariABleS_TrackF/runs; RES=$R/VariABleS_TrackF/results; S=$R/VariABleS_TrackF/src
RP=$D/english_replay_noval_1b; SNAP=/root/snapshots
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
: "${PRICE:?set PRICE to the box price per hour}"
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
die() { stage "STOPPED: $*"; exit 1; }
cd $R

stage "0 waiting for setup and snapshots"
until grep -q "^all done" /root/logs/setup.log 2>/dev/null; do sleep 30; done
grep -q "ckpt exit 0" /root/logs/ckpt.log || die "checkpoint download/verify failed"
grep -q "replay exit 0" /root/logs/replay.log || die "replay build or prefix check failed (see /root/logs/replay.log)"
tail -n 1 /root/logs/italian.log | grep -q "italian exit 0" || die "Italian build failed or hashes differ (see /root/logs/italian.log)"
until [ -f $SNAP/m1_s1337.pt ] && [ -f $SNAP/m2_s1337.pt ]; do sleep 60; done
sleep 120  # let a Cloud Copy still writing the file finish; the SHA check below catches a partial file anyway
( cd $SNAP && sha256sum -c - ) <<'SUMS' | tee -a /root/logs/stages.log || die "snapshot SHA256 differs from results/checkpoints_sha256.txt"
6d6d1af3df8bb334d0486200be4c319abb54ab3b6263af3d8c18fa7d13965e03  m1_s1337.pt
9bcd5ff1ab5cd40cca9f6526dc7275dc0aaecfa711d05b501e3a995ec45e2d69  m2_s1337.pt
SUMS

stage "1 environment record and eval_ce check on M0"
E=$RES/env_1b; mkdir -p $E
nvidia-smi -q > $E/nvidia_smi_q.txt; nvidia-smi > $E/nvidia_smi.txt; lscpu > $E/lscpu.txt; free -g > $E/free.txt; df -h / > $E/df.txt
$PY -m pip freeze > $E/pip_freeze.txt; env | grep -E "OMP|TORCHINDUCTOR|CUDA" > $E/thread_env.txt
$PY $S/eval_ce.py --checkpoint $CK --data $VAL/val_l2.bin --sequences 128 --out $E/m0_eval_ce_english_128_check.json > /root/logs/eval_ce_check.log 2>&1 || die "eval_ce failed"
$PY -c "import json;d=json.load(open(\"$E/m0_eval_ce_english_128_check.json\"));print(\"eval_ce M0 English 128:\",d[\"ce\"]);assert abs(d[\"ce\"]-2.799646)<0.001" | tee -a /root/logs/stages.log || die "eval_ce does not reproduce 2.799646 within 0.001"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done  # GPU must be free

COMMON="--seed 1337 --total-tokens 1000000000 --warmup-tokens 25000000 --decay-tokens 125000000 --lr 1.8e-4 --muon-lr 2.4e-4
  --eval-every-tokens 8192000 --compile --price-per-hour $PRICE --start-step 2289 --rewarm-tokens 25000000"
stage "2 M1 1B (branch at update 2289)"
if [ ! -f $RUNS/m1_1b_s1337/final.pt ]; then
  $PY $S/continue_pretraining.py --init-checkpoint $SNAP/m1_s1337.pt --italian-dir $D/italian_v1x --out-dir $RUNS/m1_1b_s1337 $COMMON \
    > /root/logs/m1_1b_s1337.log 2>&1 || die "M1 1B failed (see /root/logs/m1_1b_s1337.log)"
fi
stage "M1 1B done: $(tail -1 $RUNS/m1_1b_s1337/metrics.jsonl | head -c 300)"

stage "3 M2 1B (branch at update 2289)"
if [ ! -f $RUNS/m2_1b_s1337/final.pt ]; then
  $PY $S/continue_pretraining.py --init-checkpoint $SNAP/m2_s1337.pt --italian-dir $D/italian_v1x --out-dir $RUNS/m2_1b_s1337 $COMMON \
    --english-share 0.2 --english-replay $RP/decay_l2_noval.bin --english-replay $RP/decay_l3_qa_noval.bin \
    --english-replay $RP/decay_l2_noval.bin --english-replay $RP/decay_l3_style_noval.bin \
    > /root/logs/m2_1b_s1337.log 2>&1 || die "M2 1B failed (see /root/logs/m2_1b_s1337.log)"
fi
stage "M2 1B done: $(tail -1 $RUNS/m2_1b_s1337/metrics.jsonl | head -c 300)"
stage "RUNS DONE"
