"""Compare v7 Phaedra and FSQ at their pass-5 checkpoints (mean training reconstruction
over the 1,000 steps before the checkpoint; latest quick validation for the record)."""
import json

D = "/opt/dlami/nvme/gust3/runs"


def stats(run):
    recs = [json.loads(l) for l in open(f"{D}/{run}/log_main.jsonl")]
    st = json.load(open(f"{D}/{run}/pass_005/training_state.json"))["step"]
    tr = [r["train/recon"] for r in recs if "train/recon" in r and st - 1000 < r["step"] <= st]
    val = [(r["step"], round(r["val/recon"], 5)) for r in recs if "val/recon" in r]
    return st, sum(tr) / len(tr), val[-1] if val else None


p, f = stats("v7_B_phaedra"), stats("v7_B_fsq")
print("phaedra pass5 step %d  mean train recon (last 1000 steps) %.5f  latest val %s" % p)
print("fsq     pass5 step %d  mean train recon (last 1000 steps) %.5f  latest val %s" % f)
print("FSQ_BEHIND" if f[1] > p[1] else "FSQ_NOT_BEHIND")
