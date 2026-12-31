"""Independent verification tests for float transformer and online Softmax."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import DEFAULT_CONFIG, EdgeDecodeConfig
from model.tiny_transformer import (
    TinyTransformer,
    attention_float,
    online_softmax_float,
)


def _independent_float64_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = True,
    q_offset: int | None = None,
) -> np.ndarray:
    """Independent float64 reference implementation of scaled dot-product attention."""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    t_q, d_k = q64.shape[-2], q64.shape[-1]
    t_k = k64.shape[-2]
    d_v = v64.shape[-1]
    if t_q == 0 or t_k == 0 or d_k == 0:
        return np.zeros((*q64.shape[:-2], t_q, d_v), dtype=np.float64)

    scores = np.einsum("...id,...jd->...ij", q64, k64) / np.sqrt(float(d_k))
    if causal:
        offset = (t_k - t_q) if q_offset is None else int(q_offset)
        i_idx = (offset + np.arange(t_q))[:, None]
        j_idx = np.arange(t_k)[None, :]
        mask = j_idx <= i_idx
        scores = np.where(mask, scores, -np.inf)

    row_max = np.max(scores, axis=-1, keepdims=True)
    finite_max = np.where(np.isfinite(row_max), row_max, 0.0)
    unnorm = np.where(np.isfinite(scores), np.exp(scores - finite_max), 0.0)
    denom = np.sum(unnorm, axis=-1, keepdims=True)
    probs = np.divide(unnorm, denom, out=np.zeros_like(unnorm), where=denom > 0.0)
    return np.einsum("...ij,...jd->...id", probs, v64)


def test_config_defaults_and_validation() -> None:
    cfg = DEFAULT_CONFIG
    assert cfg.vocab_size == 256
    assert cfg.d_model == 64
    assert cfg.n_heads == 2
    assert cfg.head_dim == 32
    assert cfg.n_layers == 2
    assert cfg.d_ff == 128
    assert cfg.max_seq_len == 128
    assert cfg.tile_bc == 8
    assert cfg.tile_br == 64
    assert cfg.array_size == 8
    assert cfg.d_model == cfg.n_heads * cfg.head_dim

    with pytest.raises(ValueError):
        EdgeDecodeConfig(d_model=64, n_heads=3, head_dim=32)
    with pytest.raises(ValueError):
        EdgeDecodeConfig(tile_bc=0)
    with pytest.raises(ValueError):
        EdgeDecodeConfig(norm_eps=-1e-5)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    "prefix,t_q,t_k,d_k,tile_bc",
    [
        ((), 17, 17, 32, 8),
        ((2,), 19, 19, 32, 5),
        ((2, 3), 25, 25, 16, 7),
        ((2,), 1, 29, 32, 8),
        ((2,), 5, 23, 32, 6),
        ((2,), 8, 8, 32, 1),
        ((2,), 9, 9, 32, 64),
    ],
)
def test_online_softmax_vs_independent_float64_batch(
    dtype: type[np.floating],
    causal: bool,
    prefix: tuple[int, ...],
    t_q: int,
    t_k: int,
    d_k: int,
    tile_bc: int,
) -> None:
    rng = np.random.default_rng(1234 + t_q + t_k + tile_bc)
    q = rng.normal(0.0, 2.0, size=(*prefix, t_q, d_k)).astype(dtype)
    k = rng.normal(0.0, 2.0, size=(*prefix, t_k, d_k)).astype(dtype)
    v = rng.normal(0.0, 2.0, size=(*prefix, t_k, d_k)).astype(dtype)

    ref64 = _independent_float64_attention(q, k, v, causal=causal)
    batch_fn = attention_float(q, k, v, causal=causal)
    online_fn = online_softmax_float(q, k, v, tile_bc=tile_bc, causal=causal)

    assert batch_fn.dtype == np.dtype(dtype)
    assert online_fn.dtype == np.dtype(dtype)

    err_online_vs_ref = float(np.max(np.abs(online_fn.astype(np.float64) - ref64)))
    err_batch_vs_ref = float(np.max(np.abs(batch_fn.astype(np.float64) - ref64)))
    err_online_vs_batch = float(
        np.max(np.abs(online_fn.astype(np.float64) - batch_fn.astype(np.float64)))
    )

    assert err_online_vs_ref < 1e-6
    assert err_batch_vs_ref < 1e-6
    assert err_online_vs_batch < 1e-6


def test_online_softmax_extreme_scores_and_q_offset_and_empty() -> None:
    rng = np.random.default_rng(99)
    # Large magnitude Q/K to stress max-subtraction stability
    q = rng.normal(0.0, 25.0, size=(2, 13, 32)).astype(np.float64)
    k = rng.normal(0.0, 25.0, size=(2, 13, 32)).astype(np.float64)
    v = rng.normal(0.0, 1.0, size=(2, 13, 32)).astype(np.float64)
    ref = _independent_float64_attention(q, k, v, causal=True)
    online = online_softmax_float(q, k, v, tile_bc=4, causal=True)
    assert np.all(np.isfinite(online))
    assert float(np.max(np.abs(online - ref))) < 1e-12

    # Explicit q_offset < T_k - T_q (e.g., all keys masked for early query row)
    q_sub = q[:, :3, :]
    ref_off = _independent_float64_attention(q_sub, k, v, causal=True, q_offset=1)
    online_off = online_softmax_float(q_sub, k, v, tile_bc=4, causal=True, q_offset=1)
    assert float(np.max(np.abs(online_off - ref_off))) < 1e-12

    # Empty sequence
    q_empty = np.zeros((2, 0, 32), dtype=np.float32)
    k_empty = np.zeros((2, 0, 32), dtype=np.float32)
    v_empty = np.zeros((2, 0, 32), dtype=np.float32)
    out_empty = online_softmax_float(q_empty, k_empty, v_empty, tile_bc=8, causal=True)
    assert out_empty.shape == (2, 0, 32)
    assert out_empty.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("use_online_softmax", [False, True])
def test_kv_cache_decode_matches_prefill_unbatched(
    dtype: type[np.floating],
    use_online_softmax: bool,
) -> None:
    cfg = EdgeDecodeConfig()
    model = TinyTransformer(config=cfg, dtype=dtype, seed=42)
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, cfg.vocab_size, size=(23,), dtype=np.int64)

    prefill_logits, prefill_cache = model.forward_prefill(
        tokens, use_online_softmax=use_online_softmax
    )
    assert prefill_logits.shape == (23, cfg.vocab_size)
    assert prefill_cache.seq_len == 23

    # Full step-by-step decode from empty cache, verifying EVERY token step t
    cache = model.init_kv_cache()
    for t in range(len(tokens)):
        step_logits, cache = model.forward_decode_step(
            int(tokens[t]), cache, use_online_softmax=use_online_softmax
        )
        assert step_logits.shape == (cfg.vocab_size,)
        assert cache.seq_len == t + 1
        err = float(
            np.max(
                np.abs(
                    prefill_logits[t].astype(np.float64)
                    - step_logits.astype(np.float64)
                )
            )
        )
        assert err < 1e-5, f"Step {t} decode vs prefill mismatch: {err}"

    # Verify final KV cache matches prefill KV cache
    for layer_idx in range(cfg.n_layers):
        pk, pv = prefill_cache.layer(layer_idx)
        dk, dv = cache.layer(layer_idx)
        assert float(np.max(np.abs(pk.astype(np.float64) - dk.astype(np.float64)))) < 1e-5
        assert float(np.max(np.abs(pv.astype(np.float64) - dv.astype(np.float64)))) < 1e-5

    # Prefill prefix (0..14) + multi-step decode (15..22)
    _, prefix_cache = model.forward_prefill(
        tokens[:15], use_online_softmax=use_online_softmax
    )
    cur_cache = prefix_cache
    for t in range(15, len(tokens)):
        step_logits, cur_cache = model.forward_decode_step(
            int(tokens[t]), cur_cache, use_online_softmax=use_online_softmax
        )
        err = float(
            np.max(
                np.abs(
                    prefill_logits[t].astype(np.float64)
                    - step_logits.astype(np.float64)
                )
            )
        )
        assert err < 1e-5


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_kv_cache_decode_matches_prefill_batched(dtype: type[np.floating]) -> None:
    cfg = EdgeDecodeConfig()
    model = TinyTransformer(config=cfg, dtype=dtype, seed=11)
    rng = np.random.default_rng(19)
    tokens = rng.integers(0, cfg.vocab_size, size=(3, 17), dtype=np.int64)

    prefill_logits, _ = model.forward_prefill(tokens, use_online_softmax=True)
    assert prefill_logits.shape == (3, 17, cfg.vocab_size)

    cache = model.init_kv_cache(batch_size=3)
    for t in range(tokens.shape[1]):
        step_logits, cache = model.forward_decode_step(
            tokens[:, t], cache, use_online_softmax=True
        )
        assert step_logits.shape == (3, cfg.vocab_size)
        err = float(
            np.max(
                np.abs(
                    prefill_logits[:, t, :].astype(np.float64)
                    - step_logits.astype(np.float64)
                )
            )
        )
        assert err < 1e-5


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_causal_invariance_and_determinism(dtype: type[np.floating]) -> None:
    cfg = EdgeDecodeConfig(tie_weights=True)
    m1 = TinyTransformer(config=cfg, dtype=dtype, seed=77)
    m2 = TinyTransformer(config=cfg, dtype=dtype, seed=77)

    rng = np.random.default_rng(55)
    tokens = rng.integers(0, cfg.vocab_size, size=(20,), dtype=np.int64)
    logits1, cache1 = m1.forward_prefill(tokens)
    logits2, _ = m2.forward_prefill(tokens)
    assert np.array_equal(logits1, logits2)

    cutoff = 11
    tokens_perturbed = tokens.copy()
    tokens_perturbed[cutoff:] = (tokens_perturbed[cutoff:] + 37) % cfg.vocab_size
    logits_pert, cache_pert = m1.forward_prefill(tokens_perturbed)

    assert float(np.max(np.abs(logits1[:cutoff] - logits_pert[:cutoff]))) == 0.0
    for layer_idx in range(cfg.n_layers):
        k1, v1 = cache1.layer(layer_idx)
        k2, v2 = cache_pert.layer(layer_idx)
        assert float(np.max(np.abs(k1[..., :cutoff, :] - k2[..., :cutoff, :]))) == 0.0
        assert float(np.max(np.abs(v1[..., :cutoff, :] - v2[..., :cutoff, :]))) == 0.0


def test_transformer_validation_errors() -> None:
    cfg = EdgeDecodeConfig(max_seq_len=16)
    model = TinyTransformer(config=cfg, dtype=np.float32)

    with pytest.raises(ValueError):
        model.forward_prefill([0, cfg.vocab_size])
    with pytest.raises(ValueError):
        model.forward_prefill(list(range(17)))
    _, cache = model.forward_prefill([1, 2, 3])
    with pytest.raises(ValueError):
        model.forward_decode_step(4, kv_cache=cache, pos=2)
