#!/bin/bash
# 28 Dec: Italian benchmarks without HellaSwag (its pinned dataset commit 3677daa holds no data files now); same pins as 11 Dec.
cd /root/miniple-track-f; C=miniple-challenge_original; PY=$C/.venv/bin/python; RES=VariABleS_TrackF/results
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a /root/logs/stages.log; }
for m in m1_1b_s1337 m2_1b_s1337; do
  $PY VariABleS_TrackF/src/eval_italian_benchmarks.py --checkpoint VariABleS_TrackF/runs/$m/final.pt --data-dir $C/baselines/validation \
    --tasks multiblimp_ita itabench_piqa_it-it evalita-mp_faq_prompt-1 evalita-mp_faq_prompt-2 evalita-mp_faq_prompt-5 evalita-mp_faq_prompt-6 \
    --out $RES/italian_benchmarks/${m}_no_hellaswag.json > /root/logs/eval_it_nohs_$m.log 2>&1 && stage "Italian benchmarks (no HellaSwag) $m OK" || stage "Italian benchmarks (no HellaSwag) $m failed"
done
stage "ITALIAN NO-HELLASWAG DONE"
