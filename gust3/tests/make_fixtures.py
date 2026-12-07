"""Run the PyTorch reference quantizers once and save inputs, weights and outputs.

    .venv/bin/python tests/make_fixtures.py

Needs PyTorch (CPU) and einops. The JAX tests load the .npz files and do not need PyTorch.
Each fixture records which reference function and code path produced it (key "source").
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "reference"))
OUT = os.path.join(HERE, "fixtures")

from phaedra.fsq_quant import FSQ as PhaedraFSQ           # noqa: E402
from phaedra.phaedra_layer import ContinuousTokenizerLayer  # noqa: E402
from infinity.multiscale_bsq import BSQ as InfBSQ          # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)


def latents(n_ch, shape, seed, spread=2.0):
    """Random latents plus values at and beyond the bounds plus exact zeros.

    Returns (B, n_ch, H, W) float32."""
    g = np.random.default_rng(seed)
    B, H, W = shape
    x = g.normal(0, spread, (B, n_ch, H, W)).astype(np.float32)
    x[0, :, 0, :] = 0.0                                          # exact zeros
    x[0, :, 1, : W // 2] = 50.0                                  # far beyond the bound
    x[0, :, 1, W // 2:] = -50.0
    if H > 2:
        x[0, :, 2, :] = np.linspace(-6, 6, W, dtype=np.float32)[None]  # sweep through bounds
    return x


def save(name, **arrays):
    path = os.path.join(OUT, name + ".npz")
    np.savez(path, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v))
                      for k, v in arrays.items()})
    print("wrote", path, sorted(arrays))


def t2n(t):
    return t.detach().cpu().numpy()


# ------------------------------------------------------------------ FSQ core


def fsq_core():
    for levels, tag in [((8, 8, 8, 5, 5, 5), "plain"), ((5, 4, 4, 3, 3, 3, 2, 2), "shape"),
                        ((1024,), "amp")]:
        d = len(levels)
        x = latents(d, (3, 6, 10), seed=len(levels) * 7 + levels[0])
        xl = torch.tensor(x).permute(0, 2, 3, 1).reshape(-1, 1, d)   # (N, 1, d) 3-D path
        fsq = PhaedraFSQ(levels=list(levels), scale=1.0)
        w = torch.tensor(np.random.default_rng(1).normal(size=(xl.shape[0], 1, d)).astype(np.float32))
        x0 = xl.clone().requires_grad_(True)
        out, ids = fsq(x0.clone())                 # clone: FSQ scales its input in place
        (out * w).sum().backward()
        dec = fsq.indices_to_codes(ids.clone(), project_out=False)
        bounded = fsq.bound(xl.clone())
        save(f"fsq_core_{tag}", source="phaedra/fsq_quant.py FSQ(levels, scale=1.0).__call__ "
             "on (N,1,d) input; indices_to_codes(project_out=False)",
             levels=np.array(levels), x=t2n(xl[:, 0]), out=t2n(out[:, 0]), ids=t2n(ids[:, 0]),
             w=t2n(w[:, 0]), grad=t2n(x0.grad[:, 0]), dec=t2n(dec[:, 0]),
             bounded=t2n(bounded[:, 0]))


# ------------------------------------------------------------------ Phaedra split


class _Cfg:
    quantizer = "FSQ"
    continuous_L = 1024
    continuous_scale = 0.1


def phaedra_split():
    """PhaedraModel.encode from quant_conv's output onward, then post_quant_conv:

        morphology, amplitude = enc[:, :-1], enc[:, -1:]
        low_quant, tokens = FSQ(levels, dim=8, scale=10)(morphology)
        low_emb_loss = 0.25 * mse(morphology, low_quant.detach())
        high_quant, high_emb_loss, high_tokens = ContinuousTokenizerLayer(amplitude)
        quant = cat(low_quant, high_quant); out = post_quant_conv(quant)
    """
    torch.manual_seed(3)
    fsq = PhaedraFSQ(levels=[5, 4, 4, 3, 3, 3, 2, 2], dim=8, scale=10.0)
    ct = ContinuousTokenizerLayer(_Cfg())
    post = torch.nn.Conv2d(9, 9, 3, stride=1, padding=1)
    for case, (shape, spread_s, spread_a) in enumerate([((2, 6, 10), 0.15, 8.0),
                                                       ((1, 4, 8), 0.4, 20.0)]):
        x = latents(9, shape, seed=11 + case)
        x[:, :8] *= spread_s / 2.0
        x[:, 8:] *= spread_a / 2.0
        x0 = torch.tensor(x).requires_grad_(True)
        enc = x0.clone()
        morph, amp = enc[:, :-1].clone(), enc[:, -1:].clone()
        low_quant, tok_s = fsq(morph.clone())
        low_loss_raw = torch.nn.functional.mse_loss(morph, low_quant.detach())
        high_quant, high_loss, tok_a = ct(amp)
        quant = torch.cat((low_quant, high_quant), 1)
        out = post(quant)
        g = torch.tensor(np.random.default_rng(5 + case).normal(size=out.shape).astype(np.float32))
        total = (out * g).sum() + 0.25 * low_loss_raw + high_loss
        total.backward()
        dec_s = fsq.get_codebook_entry(tok_s.clone())          # (B, 8, H, W)
        dec_a = ct.get_codebook_entry(tok_a.clone())           # (B, 1, H, W)
        dec_out = post(torch.cat((dec_s, dec_a), 1))
        save(f"phaedra_split_{case}",
             source="phaedra_model.PhaedraModel.encode (quantizer part) + post_quant_conv; "
                    "decode via FSQ.get_codebook_entry and ContinuousTokenizerLayer.get_codebook_entry",
             x=x, quant=t2n(quant), out=t2n(out), ids_shape=t2n(tok_s), ids_amp=t2n(tok_a),
             shape_commit=t2n(low_loss_raw), amp_commit=t2n(high_loss), g=t2n(g),
             grad=t2n(x0.grad), dec_out=t2n(dec_out), dec_quant=t2n(torch.cat((dec_s, dec_a), 1)),
             conv_w=t2n(post.weight), conv_b=t2n(post.bias))


# ------------------------------------------------------------------ BSQ, component by component


def bsq():
    d = 16
    torch.manual_seed(7)
    m = InfBSQ(dim=d, codebook_size=2 ** d, new_quant=True, inv_temperature=100.0)
    x = latents(d, (2, 5, 8), seed=21)
    xt = torch.tensor(x)                                      # (B, d, H, W)
    xl = xt.permute(0, 2, 3, 1).reshape(-1, 1, d)             # (N, 1, d), num_codebooks=1

    # 1. normalization (BSQ.forward: l2norm = F.normalize(dim=-1))
    from infinity.multiscale_bsq import l2norm
    xn = l2norm(xl)
    # 2-3. sign, 1/sqrt(d) scaling and straight-through gradient (quantize_new)
    x0 = xn.clone().requires_grad_(True)
    q = m.quantize_new(x0)
    w = torch.tensor(np.random.default_rng(2).normal(size=q.shape).astype(np.float32))
    (q * w).sum().backward()
    # whole forward on a 4-D map (runs: new_quant=True path)
    xf = xt.clone().requires_grad_(True)
    ret = m(xf)
    wf = torch.tensor(np.random.default_rng(4).normal(size=ret.quantized.shape).astype(np.float32))
    (ret.quantized * wf).sum().backward()
    bits = ret.bit_indices                                    # (B, H, W, d)
    # 4. packing bits into an id (Infinity's self.mask, MSB first) and unpacking
    ids = (bits.long() * m.mask.long()).sum(-1)
    ids_pos = ids.clone()
    ids_pos[ids_pos == 0] = 1   # Infinity's indices_to_codes asserts ids > 0
    codes_int = m.indices_to_codes(ids_pos, label_type="int_label", project_out=False)
    codes_bit = m.indices_to_codes(bits.float(), label_type="bit_label", project_out=False)
    # 5. entropy term as a function (not used by the reference forward)
    pse, cbe, avg_prob = m.soft_entropy_loss(xn.detach())
    # 6. random flips: rate only
    # flip_quant lives on MultiScaleBSQ; call it unbound with the two attributes it reads
    from types import SimpleNamespace
    from infinity.multiscale_bsq import MultiScaleBSQ
    holder = SimpleNamespace(flip_mode="stochastic", flip_prob=0.3)
    qq = m.quantize_new(xn.detach()).repeat(64, 1, 1)
    flipped = MultiScaleBSQ.flip_quant(holder, qq.clone())
    flip_rate = (flipped != qq).float().mean()
    save("bsq", source="infinity/models/bsq_vae/multiscale_bsq.py BSQ(dim=16, new_quant=True): "
         "l2norm; quantize_new; forward (4-D); mask packing; indices_to_codes int_label and "
         "bit_label (project_out=False); soft_entropy_loss; MultiScaleBSQ.flip_quant(p=0.3)",
         x=x, xl=t2n(xl[:, 0]), xn=t2n(xn[:, 0]), q=t2n(q[:, 0]), w=t2n(w[:, 0]),
         grad_q=t2n(x0.grad[:, 0]), fwd_out=t2n(ret.quantized), wf=t2n(wf), grad_fwd=t2n(xf.grad),
         bits=t2n(bits), ids=t2n(ids), ids_pos=t2n(ids_pos), codes_int=t2n(codes_int),
         codes_bit=t2n(codes_bit), per_sample_entropy=t2n(pse), codebook_entropy=t2n(cbe),
         avg_prob=t2n(avg_prob), flip_rate=t2n(flip_rate), fwd_aux_loss=t2n(ret.entropy_aux_loss))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fsq_core()
    phaedra_split()
    bsq()
