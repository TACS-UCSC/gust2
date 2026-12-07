"""Teacher-forced CE per token of the LUCIE NSP checkpoints on the train and val splits.

Same pairs, forward pass and token-weighted average as lucie_figs/supp/eval_token_ce.py (which
gives token_ce.json, train split only). The val split is the held-out year (1459 pairs).

    python val_ce.py <scratch dir> <out.json> <ckpt.pt> ...
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

S, OUT, CKPTS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
I = S / "tacs/lucie_share/lucie_figs/inputs"
from lucie_tokens.dynamics import dynamics_loss  # noqa: E402
from lucie_tokens.runtime import autocast_context, resolve_device, resolve_precision  # noqa: E402
from lucie_tokens.tokens import TokenPairDataset, collate_token_pairs  # noqa: E402
from lucie_tokens.training import _unpack_dynamics_batch  # noqa: E402
from lucie_tokens.workflows import load_dynamics_checkpoint  # noqa: E402

root = S / "lucie_tokroot"
for split in ("train", "val"):
    (root / split).mkdir(parents=True, exist_ok=True)
    link = root / split / f"{split}_source.h5"
    if not link.exists():
        link.symlink_to(I / f"{split}_source.h5")
(root / "manifest.json").write_text(json.dumps({"scales": [[1, 2], [2, 4], [3, 6], [6, 12], [12, 24]]}))

device = resolve_device("auto"); precision = resolve_precision("auto", device)
res = json.loads(OUT.read_text()) if OUT.exists() else {}
for ck in CKPTS:
    run = Path(ck).name.removesuffix("_epoch50_model.pt")
    model, _ = load_dynamics_checkpoint(ck, device); model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    res[run] = {"n_params": n_params}
    for split in ("train", "val"):
        loader = DataLoader(TokenPairDataset(root, split), batch_size=64, shuffle=False,
                            collate_fn=collate_token_pairs, num_workers=2)
        sums = None; pairs = 0
        with torch.inference_mode():
            for batch in loader:
                current, target, cond = _unpack_dynamics_batch(batch, device)
                with autocast_context(device, precision):
                    _, m = dynamics_loss(model(current, target, cond), target)
                per = torch.stack([m[f"scale_{h}x{w}"] for h, w in model.scales]).double() * len(target[0])
                sums = per if sums is None else sums + per
                pairs += len(target[0])
        per_scale = (sums / pairs).tolist()
        tokens = [h * w for h, w in model.scales]
        res[run][split] = {"ce_per_token": sum(c * n for c, n in zip(per_scale, tokens)) / sum(tokens),
                           "ce_per_scale": per_scale, "pairs": pairs}
        print(run, split, round(res[run][split]["ce_per_token"], 4), f"{n_params / 1e6:.1f}M", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    del model; torch.cuda.empty_cache()
