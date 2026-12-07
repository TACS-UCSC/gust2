"""Quantizers against the reference implementations (fixtures from make_fixtures.py).

Tolerance (TOKENIZER_SPEC.md section 12): token ids and bits identical, except inputs within
a small window of a rounding or sign boundary, which are counted and reported, not failed.
Values, losses and gradients within 1e-5 relative.

Boundary window: the spec's 1e-6 is narrower than float32 spacing near the large bounded
values of the 1024-level code (about 6e-5 near 511), where torch's and XLA's tanh can differ
by an ulp or two. The window is therefore 16 ulps of the bounded value for FSQ, and 1e-6 for
the sign step of BSQ (inputs there are of order 1/sqrt(16)).
"""
import os
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_default_matmul_precision", "highest")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "reference"))

from gust3tok.quantizers import BSQ, FSQCore, PhaedraSplit, PlainFSQ  # noqa: E402
import fsq_paper  # noqa: E402

FIX = os.path.join(HERE, "fixtures")
REPORT = []


def load(name):
    return dict(np.load(os.path.join(FIX, name + ".npz")))


def near_boundary_fsq(bounded):
    """Positions (rows) where any channel's bounded value is within 16 ulps of k + 0.5."""
    frac = np.abs(bounded - np.floor(bounded) - 0.5)
    win = 16 * np.spacing(np.abs(bounded).astype(np.float32) + 1.0)
    return np.any(frac < win, axis=-1)


def close(a, b, rtol=1e-5, what=""):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    atol = 1e-6 * max(np.abs(b).max(), 1e-30)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=what)


# ------------------------------------------------------------------ FSQ core


@pytest.mark.parametrize("tag", ["plain", "shape", "amp"])
def test_fsq_core_against_phaedra_torch(tag):
    f = load(f"fsq_core_{tag}")
    core = FSQCore(tuple(f["levels"]), 1.0)
    x = jnp.asarray(f["x"])
    bounded = np.asarray(core.bound(x))
    skip = near_boundary_fsq(bounded) | near_boundary_fsq(f["bounded"])
    REPORT.append(f"fsq_core_{tag}: {skip.sum()} of {len(skip)} positions near a boundary")
    ok = ~skip

    # training pass
    out, ids = core(x)
    grad = jax.grad(lambda z: jnp.sum(core(z)[0] * f["w"]))(x)
    close(bounded, f["bounded"], what="bound")
    np.testing.assert_array_equal(np.asarray(ids)[ok], f["ids"][ok])
    close(np.asarray(out)[ok], f["out"][ok], what="quantized")
    close(grad, f["grad"], what="straight-through gradient")
    # inference pass
    dec = core.decode(jnp.asarray(f["ids"]))
    close(dec, f["dec"], what="decode")
    np.testing.assert_array_equal(np.asarray(core.decode(ids)), np.asarray(out))


@pytest.mark.parametrize("levels", [(8, 8, 8, 5, 5, 5), (5, 4, 4, 3, 3, 3, 2, 2), (1024,)])
def test_fsq_core_against_paper(levels):
    ref = fsq_paper.FSQ(list(levels))
    core = FSQCore(levels, 1.0)
    g = np.random.default_rng(0)
    x = jnp.asarray(np.concatenate([g.normal(0, 2, (4000, len(levels))),
                                    np.zeros((1, len(levels))),
                                    np.full((1, len(levels)), 40.0),
                                    np.full((1, len(levels)), -40.0)]).astype(np.float32))
    bounded = np.asarray(core.bound(x))
    ok = ~near_boundary_fsq(bounded)
    q_ref = np.asarray(ref.quantize(x))
    q, ids = core(x)
    np.testing.assert_array_equal(np.asarray(q)[ok], q_ref[ok])
    np.testing.assert_array_equal(np.asarray(ids)[ok],
                                  np.asarray(ref.codes_to_indexes(q_ref)).astype(np.int64)[ok])
    all_ids = np.arange(min(core.size, 70000))
    close(np.asarray(core.indices_to_codes(jnp.asarray(all_ids))), ref.indexes_to_codes(all_ids))
    g_ref = jax.grad(lambda z: jnp.sum(ref.quantize(z) * 1.7))(x)
    g_our = jax.grad(lambda z: jnp.sum(core.quantize(z) * 1.7))(x)
    close(g_our, g_ref)


def test_reachable_levels():
    assert list(FSQCore((1024,)).reachable()) == [1022]
    assert list(FSQCore((5, 4, 4, 3, 3, 3, 2, 2)).reachable()) == [5, 4, 4, 3, 3, 3, 2, 2]
    assert list(FSQCore((8, 8, 8, 5, 5, 5)).reachable()) == [8, 8, 8, 5, 5, 5]


def test_plain_fsq_module_roundtrip():
    q = PlainFSQ()
    z = jax.random.normal(jax.random.PRNGKey(0), (6, 4, 8))
    o = q(z)
    np.testing.assert_array_equal(np.asarray(q.decode(o.ids)), np.asarray(o.zq))
    assert o.losses == {}


# ------------------------------------------------------------------ Phaedra split


def _phaedra_with_weights(f):
    m = PhaedraSplit(mix_padding="zero", key=jax.random.PRNGKey(0))
    m = eqx.tree_at(lambda m: (m.mix.conv.weight, m.mix.conv.bias), m,
                    (jnp.asarray(f["conv_w"]), jnp.asarray(f["conv_b"])[:, None, None]))
    return m


@pytest.mark.parametrize("case", [0, 1])
def test_phaedra_split_against_reference(case):
    f = load(f"phaedra_split_{case}")
    m = _phaedra_with_weights(f)
    x = jnp.asarray(f["x"])                                     # (B, 9, H, W)

    # positions near a boundary in either code
    zs = np.moveaxis(f["x"][:, :8], 1, -1) * 10.0
    za = np.moveaxis(f["x"][:, 8:], 1, -1) * 0.1
    skip = (near_boundary_fsq(np.asarray(m.shape_core.bound(jnp.asarray(zs))))
            | near_boundary_fsq(np.asarray(m.amp_core.bound(jnp.asarray(za)))))
    REPORT.append(f"phaedra_split_{case}: {skip.sum()} of {skip.size} positions near a boundary")
    ok = ~skip                                                  # (B, H, W)

    def fwd(x):
        o = jax.vmap(lambda z: m(z))(x)
        return o

    o = fwd(x)
    ids_s, ids_a = o.ids
    np.testing.assert_array_equal(np.asarray(ids_s)[ok], f["ids_shape"][ok])
    np.testing.assert_array_equal(np.asarray(ids_a)[ok], f["ids_amp"][ok])
    quant = jax.vmap(lambda z: m.quantize_codes(z)[0])(x)
    okc = np.broadcast_to(ok[:, None], quant.shape)
    close(np.asarray(quant)[okc], f["quant"][okc], what="quantized (before mixing)")
    if ok.all():
        close(o.zq, f["out"], what="mixed output")
        close(jnp.mean(o.losses["shape_commit"]), f["shape_commit"], what="shape commitment")
        close(jnp.mean(o.losses["amp_commit"]), f["amp_commit"], what="amplitude commitment")

        def total(x):
            o = fwd(x)
            return (jnp.sum(o.zq * f["g"]) + 0.25 * jnp.mean(o.losses["shape_commit"])
                    + jnp.mean(o.losses["amp_commit"]))
        close(jax.grad(total)(x), f["grad"], what="gradient of output + losses")

    # inference pass: decode the reference ids
    ids_ref = (jnp.asarray(f["ids_shape"]), jnp.asarray(f["ids_amp"]))
    dec = jax.vmap(lambda a, b: m.decode((a, b)))(*ids_ref)
    close(dec, f["dec_out"], what="decoded and mixed")
    close(jax.vmap(lambda a, b: m.decode_codes((a, b)))(*ids_ref), f["dec_quant"])
    # decoding our own ids reproduces our training-pass output exactly
    dec_own = jax.vmap(lambda a, b: m.decode((a, b)))(ids_s, ids_a)
    np.testing.assert_array_equal(np.asarray(dec_own), np.asarray(o.zq))


# ------------------------------------------------------------------ BSQ, component by component


@pytest.fixture(scope="module")
def bsqf():
    return load("bsq")


def test_bsq_1_normalize(bsqf):
    close(BSQ.l2norm(jnp.asarray(bsqf["xl"])), bsqf["xn"], what="l2norm")


def test_bsq_2_3_sign_scale_and_ste(bsqf):
    m = BSQ(16)
    xn = jnp.asarray(bsqf["xn"])
    near = np.abs(bsqf["xn"]) < 1e-6
    REPORT.append(f"bsq: {near.any(-1).sum()} of {near.shape[0]} positions within 1e-6 of a sign "
                  f"boundary (exact zeros: {np.all(bsqf['xn'] == 0, -1).sum()})")
    q = m.quantize_ste(xn)
    np.testing.assert_array_equal(np.asarray(q)[~near], bsqf["q"][~near])
    g = jax.grad(lambda z: jnp.sum(m.quantize_ste(z) * bsqf["w"]))(xn)
    close(g, bsqf["grad_q"], what="straight-through gradient")


def test_bsq_forward_4d(bsqf):
    m = BSQ(16)
    x = jnp.asarray(bsqf["x"])
    o = jax.vmap(lambda z: m(z))(x)
    close(o.zq, bsqf["fwd_out"], what="forward output")
    bits = np.moveaxis(np.asarray(m.ids_to_bits(o.ids[0])), -1, -1)
    np.testing.assert_array_equal(bits, bsqf["bits"])
    g = jax.grad(lambda z: jnp.sum(jax.vmap(lambda zz: m(zz).zq)(z) * bsqf["wf"]))(x)
    close(g, bsqf["grad_fwd"], what="forward gradient")
    assert float(bsqf["fwd_aux_loss"]) == 0.0      # reference forward: no aux loss
    assert o.losses == {}


def test_bsq_4_packing(bsqf):
    m = BSQ(16)
    ids = m.bits_to_ids(jnp.asarray(bsqf["bits"]))
    np.testing.assert_array_equal(np.asarray(ids), bsqf["ids"])
    np.testing.assert_array_equal(np.asarray(m.ids_to_bits(ids)), bsqf["bits"])
    # Infinity returns 4-D codes channel first (b, d, h, w)
    chf = lambda a: np.moveaxis(np.asarray(a), -1, 1)
    close(chf(m.bits_to_codes(m.ids_to_bits(jnp.asarray(bsqf["ids_pos"])))), bsqf["codes_int"])
    close(chf(m.bits_to_codes(jnp.asarray(bsqf["bits"]))), bsqf["codes_bit"])
    # decode reproduces the training-pass output
    o = jax.vmap(lambda z: m(z))(jnp.asarray(bsqf["x"]))
    np.testing.assert_array_equal(np.asarray(jax.vmap(m.decode)(o.ids)), np.asarray(o.zq))


def test_bsq_5_entropy_function(bsqf):
    m = BSQ(16, inv_temperature=100.0)
    ps, cb, avg = m.soft_entropy(jnp.asarray(bsqf["xn"]))
    close(ps, bsqf["per_sample_entropy"], what="per-sample entropy")
    close(cb, bsqf["codebook_entropy"], what="codebook entropy")
    close(avg, bsqf["avg_prob"][0] if bsqf["avg_prob"].ndim == 3 else bsqf["avg_prob"])


def test_bsq_6_flip_rate(bsqf):
    m = BSQ(16, flip_prob=0.3)
    q = m.sign_scale(jnp.asarray(bsqf["xn"]))
    q = jnp.tile(q, (64, 1))
    f = m.flip(q, jax.random.PRNGKey(0))
    changed = np.asarray(f != q)
    rate = changed.mean()
    assert abs(rate - 0.3) < 0.01 and abs(float(bsqf["flip_rate"]) - 0.3) < 0.01
    # flipped entries are exact negatives, the rest unchanged
    np.testing.assert_array_equal(np.asarray(f)[changed], -np.asarray(q)[changed])
    np.testing.assert_array_equal(np.asarray(f)[~changed], np.asarray(q)[~changed])


def test_zz_report():
    print("\n" + "\n".join(REPORT))
