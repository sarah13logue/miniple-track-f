set -euo pipefail
cd /root/miniple-track-f/miniple-challenge_original
date; t0=$(date +%s)
bash scripts/install.sh > /root/logs/install.log 2>&1
echo "install done $(( $(date +%s)-t0 ))s"
PY=/root/miniple-track-f/miniple-challenge_original/.venv/bin/python
$PY -m pip install -r requirements-eval.txt > /root/logs/install_eval.log 2>&1 &
( $PY scripts/download_checkpoints.py --checkpoint 50b > /root/logs/ckpt.log 2>&1 && $PY scripts/verify_artifacts.py --checkpoints 50b >> /root/logs/ckpt.log 2>&1; echo "ckpt exit $?" >> /root/logs/ckpt.log ) &
( cd /root/miniple-track-f && $PY VariABleS_TrackF/src/download_italian.py --out-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 > /root/logs/italian.log 2>&1 && $PY VariABleS_TrackF/src/build_italian.py --slice-dir VariABleS_TrackF/data/fineweb2_ita_slice_v1 --out-dir VariABleS_TrackF/data/italian_v1 >> /root/logs/italian.log 2>&1; echo "italian exit $?" >> /root/logs/italian.log ) &
wait
echo "all done $(( $(date +%s)-t0 ))s"; date
