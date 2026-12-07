"""Model checks that need no data: parameter counts (check 1), longitude wrap (check 5),
decode-from-ids equals the training pass.

Check 5 as written in the spec rolls by 16 grid columns (one latent cell). That roll cannot
commute exactly with this architecture: it is 4 columns at the 64x128 windowed stage, half
of an 8-wide window, so the window partition changes; and half a cell on the 16-wide scale
of the ladder. The exact tests are therefore:
  * encoder alone, roll 32 grid columns (2 latent cells, one window at 64x128);
  * decoder alone, latent roll 2 cells;
  * full tokenizer (encoder, quantizer ladder, decoder), roll 256 columns (180 degrees),
    which is a whole number of cells on every ladder scale of arms A, B and C.
A 16-column roll is reported for information.
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_default_matmul_precision", "highest")

from gust3tok.model import ModelConfig, Tokenizer, count_params
from gust3tok.msrq import init_scales
from gust3tok import data as D

SMALL = dict(enc_stem=(32, 64), enc_w1=64, enc_heads1=2, enc_depth1=2, enc_w2=128,
             enc_heads2=4, enc_depth2=2, dec_w1=128, dec_heads1=4, dec_depth1=2, dec_w2=64,
             dec_heads2=2, dec_depth2=2, dec_head=(32, 16))


def zero_pos(m):
    stages = [m.encoder.stage1, m.encoder.stage2, m.decoder.stage1, m.decoder.stage2]
    return eqx.tree_at(lambda m: [s.pos for s in [m.encoder.stage1, m.encoder.stage2,
                                                  m.decoder.stage1, m.decoder.stage2]],
                       m, [jnp.zeros_like(s.pos) for s in stages])


@pytest.fixture(scope="module")
def setup():
    m = Tokenizer(ModelConfig(ladder="A", **SMALL), key=jax.random.PRNGKey(0))
    m = zero_pos(m)
    st = jnp.asarray(D.load_static())
    x = jax.random.normal(jax.random.PRNGKey(1), (36, 256, 512))
    ze = jax.vmap(lambda xx: m.encoder(xx, st))(x[None])
    m = eqx.tree_at(lambda t: t.rq, m, init_scales(m.rq, ze))
    return m, st, x


def rel(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def test_param_counts():
    m = Tokenizer(ModelConfig(), key=jax.random.PRNGKey(0))
    ne, nd = count_params(m.encoder), count_params(m.decoder)
    print(f"\nencoder {ne / 1e6:.1f}M, decoder {nd / 1e6:.1f}M")
    assert 27e6 < ne < 33e6 and 112e6 < nd < 128e6


def test_encoder_roll(setup):
    m, st, x = setup
    enc = eqx.filter_jit(lambda m, x, s: m.encoder(x, s))
    z = enc(m, x, st)
    z32 = enc(m, jnp.roll(x, 32, -1), jnp.roll(st, 32, -1))
    assert rel(z32, jnp.roll(z, 2, -1)) < 1e-4
    z16 = enc(m, jnp.roll(x, 16, -1), jnp.roll(st, 16, -1))
    print(f"\nencoder: roll 32 rel err {rel(z32, jnp.roll(z, 2, -1)):.1e}; "
          f"roll 16 rel err {rel(z16, jnp.roll(z, 1, -1)):.1e} (not expected to be exact)")


def test_decoder_roll(setup):
    m, st, _ = setup
    dec = eqx.filter_jit(lambda m, z, s: m.decoder(z, s))
    z = jax.random.normal(jax.random.PRNGKey(2), (m.rq.dim, 32, 32))
    y = dec(m, z, st)
    y2 = dec(m, jnp.roll(z, 2, -1), jnp.roll(st, 32, -1))
    assert rel(y2, jnp.roll(y, 32, -1)) < 1e-4


def test_tokenizer_roll_180(setup):
    m, st, x = setup
    f = eqx.filter_jit(lambda m, x, s: m(x, s))
    y, out = f(m, x, st)
    y2, out2 = f(m, jnp.roll(x, 256, -1), jnp.roll(st, 256, -1))
    # ids: each scale's map rolls by half its width; allow a few boundary flips
    n_diff, n_all = {}, {}
    for (h, w), a, b in zip(m.rq.ladder, out.ids, out2.ids):
        for name, ca, cb in zip(m.rq.quantizer.code_names, a, b):
            d = np.asarray(jnp.roll(ca, w // 2, -1) != cb)
            n_diff[name] = n_diff.get(name, 0) + int(d.sum())
            n_all[name] = n_all.get(name, 0) + d.size
    print(f"\ntokenizer roll 180: ids differing per code {n_diff} of {n_all}; "
          f"output rel err {rel(y2, jnp.roll(y, 256, -1)):.1e}")
    assert n_diff["shape"] <= 0.002 * n_all["shape"]
    assert n_diff["amp"] <= 0.01 * n_all["amp"]
    if sum(n_diff.values()) == 0:
        assert rel(y2, jnp.roll(y, 256, -1)) < 1e-4


def test_ladder_roll_180_bypass(setup):
    """The ladder alone, quantizer bypassed (no rounding): exact up to float error."""
    m, st, x = setup
    z = jax.random.normal(jax.random.PRNGKey(3), (m.rq.dim, 32, 32))
    f = eqx.filter_jit(lambda r, z: r(z, bypass=True).zq)
    a = f(m.rq, z)
    b = f(m.rq, jnp.roll(z, 16, -1))
    print(f"\nladder (bypass) roll 180 rel err {rel(b, jnp.roll(a, 16, -1)):.1e}")
    assert rel(b, jnp.roll(a, 16, -1)) < 1e-5


def test_decode_ids_matches_training_pass(setup):
    m, st, x = setup
    out = eqx.filter_jit(lambda m, z: m.rq(z))(m, m.encoder(x, st))
    zq = eqx.filter_jit(lambda m, i: m.rq.decode_ids(i))(m, out.ids)
    # Same operations on the same code values; separately compiled programs may still fuse
    # differently (seen: 1 float32 ulp). Spec tolerance: 1e-5 relative.
    assert rel(zq, out.zq) < 1e-5


def test_single_id_fsq_decode_exact():
    """GUST-style tokenizer: one plain-FSQ id per position, (7,5,5,5,5) = 4,375 codes."""
    cfg = ModelConfig(ladder="B", quantizer="fsq", fsq_levels=[7, 5, 5, 5, 5],
                      ladder_blend=0.5, **SMALL)
    m = zero_pos(Tokenizer(cfg, key=jax.random.PRNGKey(0)))
    st = jnp.asarray(D.load_static())
    x = jax.random.normal(jax.random.PRNGKey(1), (36, 256, 512))
    ze = jax.vmap(lambda xx: m.encoder(xx, st))(x[None])
    assert ze.shape[1] == 5
    m = eqx.tree_at(lambda t: t.rq, m, init_scales(m.rq, ze))
    out = eqx.filter_jit(lambda m, z: m.rq(z))(m, m.encoder(x, st))
    assert len(out.ids) == 6 and all(len(i) == 1 for i in out.ids)   # one id per position
    assert all(int(i[0].max()) < 4375 and int(i[0].min()) >= 0 for i in out.ids)
    zq = eqx.filter_jit(lambda m, i: m.rq.decode_ids(i))(m, out.ids)
    assert rel(zq, out.zq) < 1e-5
