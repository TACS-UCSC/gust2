"""Print val CE per epoch and mean train loss per epoch for AR runs.  python scripts/ar_ce_history.py s31 s48 ..."""
import json
import sys

G = "/opt/dlami/nvme/gust3/ar"
for r in sys.argv[1:]:
    V = [json.loads(l) for l in open(f"{G}/v9nsp_{r}/val_ce.jsonl")]
    T = [json.loads(l) for l in open(f"{G}/v9nsp_{r}/log_main.jsonl")]
    tr = {}
    for t in T:
        tr.setdefault(t["step"] // 1324, []).append(t["loss"])
    print(f"{r}: epoch  val_ce  train_loss(substitution noise on)  phase")
    for v in V:
        e = v["epoch"] - 1
        tl = sum(tr.get(e, [float('nan')])) / max(len(tr.get(e, [])), 1)
        print(f"   {v['epoch']:3d}  {v['ce']:.3f}  {tl:.3f}  {v.get('phase', '')}  "
              + " ".join(f"{x:.2f}" for x in v["ce_scale"]))
