#!/bin/bash
# 1B branch runs (28 Dec), setup: environment, 50B checkpoint (for the eval_ce check), cleaned English replay
# large enough for 1B tokens of M2, and italian_v1x (v1 + 175 more row groups). Prints "all done" at the end.
# Run in tmux from /root/miniple-track-f:  bash VariABleS_TrackF/results/box_1b/scripts/setup_1b.sh 2>&1 | tee /root/logs/setup.log
set -euo pipefail
cd /root/miniple-track-f/miniple-challenge_original
mkdir -p /root/logs
date; t0=$(date +%s)
bash scripts/install.sh > /root/logs/install.log 2>&1
echo "install done $(( $(date +%s)-t0 ))s"
PY=/root/miniple-track-f/miniple-challenge_original/.venv/bin/python
# 28 Dec: install.sh now pulls tokenizers 1.0.1 (no token_to_id); pin the 10 Dec versions so the data hashes match.
$PY -m pip install -q tokenizers==0.23.3 pyarrow==26.0.1 >> /root/logs/install.log 2>&1
S=VariABleS_TrackF/src; D=VariABleS_TrackF/data
$PY -m pip install -r requirements-eval.txt > /root/logs/install_eval.log 2>&1 &
( $PY scripts/download_checkpoints.py --checkpoint 50b > /root/logs/ckpt.log 2>&1 && $PY scripts/verify_artifacts.py --checkpoints 50b >> /root/logs/ckpt.log 2>&1; echo "ckpt exit $?" >> /root/logs/ckpt.log ) &

# English replay: M2 at 1B reads 100.0M / 50.0M / 50.0M tokens of L2 / QA / Style. The 10 Dec files (60M/30M/30M)
# must be an exact prefix of the new ones, so the first 2289 updates match the 500M M2 run we branch from.
( cd /root/miniple-track-f && R3=miniple-challenge_original/data/ultrafineweb_3b
  (cd miniple-challenge_original && nice $PY scripts/download_data.py) > /root/logs/replay.log 2>&1 \
  && nice $PY $S/build_clean_replay.py --val miniple-challenge_original/baselines/validation/val_l2.bin \
    --replay $R3/decay_l2.bin:100100000 --replay $R3/decay_l3_qa.bin:50100000 --replay $R3/decay_l3_style.bin:50100000 \
    --manifest miniple-challenge_original/baselines/3b/data_manifest.json --out-dir $D/english_replay_noval_1b >> /root/logs/replay.log 2>&1 \
  && $PY - >> /root/logs/replay.log 2>&1 <<'PY'
import hashlib, json, pathlib
for f in json.load(open("VariABleS_TrackF/results/english_replay_noval_metadata.json"))["files"]:
    o = f["output"]; p = pathlib.Path("VariABleS_TrackF/data/english_replay_noval_1b") / pathlib.Path(o["file"]).name
    with open(p, "rb") as fh: prefix = fh.read(o["bytes"])
    ok = len(prefix) == o["bytes"] and hashlib.sha256(prefix).hexdigest() == o["sha256"]
    print(p.name, p.stat().st_size, "bytes, 10 Dec file is its prefix" if ok else "PREFIX MISMATCH"); assert ok
PY
  echo "replay exit $?" >> /root/logs/replay.log ) &

# Italian: v1 exactly as on 10 Dec, then picks 700-874 of the same permutation, then v1x; hashes must equal the Mac build.
( cd /root/miniple-track-f \
  && $PY $S/download_italian.py --out-dir $D/fineweb2_ita_slice_v1 > /root/logs/italian.log 2>&1 \
  && $PY $S/build_italian.py --slice-dir $D/fineweb2_ita_slice_v1 --out-dir $D/italian_v1 >> /root/logs/italian.log 2>&1 \
  && $PY $S/download_italian.py --row-groups 875 --first-rank 700 --out-dir $D/fineweb2_ita_slice_ext1 >> /root/logs/italian.log 2>&1 \
  && $PY $S/build_italian_extension.py --base-dir $D/italian_v1 --base-slice-dir $D/fineweb2_ita_slice_v1 \
    --ext-slice-dir $D/fineweb2_ita_slice_ext1 --out-dir $D/italian_v1x --min-ext-tokens 168528553 >> /root/logs/italian.log 2>&1 \
  && $PY - >> /root/logs/italian.log 2>&1 <<'PY'
import json
for v in ("italian_v1", "italian_v1x"):
    got = json.load(open(f"VariABleS_TrackF/data/{v}/metadata.json"))["sha256"]
    ref = json.load(open(f"VariABleS_TrackF/results/{v}/metadata.json"))["sha256"]
    print(v, "hashes identical to the Mac build" if got == ref else f"HASH MISMATCH {got} vs {ref}"); assert got == ref
PY
  echo "italian exit $?" >> /root/logs/italian.log ) &
wait
echo "all done $(( $(date +%s)-t0 ))s"; date
