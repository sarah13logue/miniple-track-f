#!/bin/bash
# Task 28 on the box: 3B corpus, cleaned replay files, SHA check against Vittorio's metadata.
set -euo pipefail
cd /root/miniple-track-f
PY=/root/miniple-track-f/miniple-challenge_original/.venv/bin/python
D=miniple-challenge_original/data/ultrafineweb_3b
date
(cd miniple-challenge_original && nice $PY scripts/download_data.py)
nice $PY VariABleS_TrackF/src/build_clean_replay.py \
  --val miniple-challenge_original/baselines/validation/val_l2.bin \
  --replay $D/decay_l2.bin:60000000 --replay $D/decay_l3_qa.bin:30000000 --replay $D/decay_l3_style.bin:30000000 \
  --manifest miniple-challenge_original/baselines/3b/data_manifest.json \
  --out-dir VariABleS_TrackF/data/english_replay_noval
$PY - <<'PY'
import json, hashlib, pathlib
m = json.load(open("VariABleS_TrackF/results/english_replay_noval_metadata.json"))
for f in m["files"]:
    p = pathlib.Path("VariABleS_TrackF/data/english_replay_noval") / pathlib.Path(f["output"]["file"]).name
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print(p.name, "OK" if h == f["output"]["sha256"] else f"MISMATCH {h}")
    assert h == f["output"]["sha256"]
PY
echo "replay ready"; date
