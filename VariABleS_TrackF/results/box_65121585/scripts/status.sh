#!/bin/bash
# Usage: bash /root/status.sh   (shows pipeline stage and a progress bar for the current run)
R=/root/miniple-track-f/VariABleS_TrackF/runs
echo "== stages =="; tail -n 6 /root/logs/stages.log 2>/dev/null || echo "(pipeline not started)"
echo "== setup =="; tail -c 120 /root/logs/ckpt.log | tr "\r" "\n" | tail -1; tail -1 /root/logs/italian.log
run=$(ls -td $R/*/ 2>/dev/null | head -1)
[ -n "$run" ] && /root/miniple-track-f/miniple-challenge_original/.venv/bin/python - "$run" <<"PY"
import json, sys, os
run = sys.argv[1]; ev = [json.loads(l) for l in open(run + "metrics.jsonl")]
total = next((e.get("schedule", {}).get("total_steps") or e.get("total_steps") for e in ev if "schedule" in e or "total_steps" in e), None)
tr = [e for e in ev if e["event"] == "train"]; step = tr[-1]["step"] if tr else 0
evs = [e for e in ev if e["event"] == "eval"]
done = any(e["event"] == "complete" for e in ev)
if total:
    f = step / total; bar = "#" * int(40 * f) + "-" * (40 - int(40 * f))
    print(f"== {os.path.basename(run.rstrip('/'))} =="); print(f"[{bar}] {100*f:5.1f}%  update {step}/{total}" + ("  COMPLETE" if done else ""))
    tps = tr[-1].get("tokens_per_second") if tr else None
    if tr: print(f"tokens/s {tps or 0:,.0f}   train loss {tr[-1]['loss']:.3f}")
    if evs: e = evs[-1]; print(f"last eval @ update {e['step']}: Italian dev {e['italian_dev']['ce']:.3f}, English {e['english_val']['ce']:.3f}")
    if tps and not done: print(f"about {(total - step) * 163840 / tps / 60:.0f} min left in this run")
PY
# Overall M2: updates done across the three seeds, then evaluations finished.
/root/miniple-track-f/miniple-challenge_original/.venv/bin/python - <<"PY"
import json, os
R = "/root/miniple-track-f/VariABleS_TrackF/runs"; total = 3 * 3051; done = 0
for s in (1337, 1338, 1339):
    p = f"{R}/m2_s{s}/metrics.jsonl"
    if os.path.exists(p):
        tr = [json.loads(l) for l in open(p) if '"event": "train"' in l or '"event": "complete"' in l]
        done += tr[-1]["step"] if tr else 0
f = done / total; bar = "#" * int(40 * f) + "-" * (40 - int(40 * f))
log = open("/root/logs/stages.log").read()
ev = sum(f"evaluations m2_s{s} finished" in log for s in (1337, 1338, 1339))
print(f"== M2 overall ==\n[{bar}] {100*f:5.1f}%  training {done}/{total} updates (3 seeds), evaluations {ev}/3"
      + ("  EVERYTHING DONE" if "EVERYTHING DONE" in log else ""))
PY
