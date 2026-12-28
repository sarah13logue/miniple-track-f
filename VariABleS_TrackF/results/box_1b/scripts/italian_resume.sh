#!/bin/bash
# 28 Dec: rerun the Italian part of setup_1b.sh after pinning tokenizers 0.23.3 (slice v1 already downloaded), then run_1b.sh.
cd /root/miniple-track-f
PY=/root/miniple-track-f/miniple-challenge_original/.venv/bin/python; S=VariABleS_TrackF/src; D=VariABleS_TrackF/data
echo "=== resume $(date -u +%FT%TZ) after pinning tokenizers==0.23.3 pyarrow==26.0.1" >> /root/logs/italian.log
( $PY $S/build_italian.py --slice-dir $D/fineweb2_ita_slice_v1 --out-dir $D/italian_v1 >> /root/logs/italian.log 2>&1 \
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
  echo "italian exit $?" >> /root/logs/italian.log ) || echo "italian exit 1 (resume)" >> /root/logs/italian.log
PRICE=0.289 bash VariABleS_TrackF/results/box_1b/scripts/run_1b.sh 2>&1 | tee /root/logs/run.log
