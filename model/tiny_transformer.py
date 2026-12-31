"""Deterministic float32/float64 causal multi-head TinyTransformer and attention primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from model.config import EdgeDecodeConfig


def _validate_qkv_shapes(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]:
    """Validate Q, K, V shapes and return arrays plus target floating dtype."""
    q_arr = np.asarray(Q)
    k_arr = np.asarray(K)
    v_arr = np.asarray(V)

    if q_arr.ndim not in (2, 3, 4):
        raise ValueError(f"Q must be 2D, 3D, or 4D, got shape {q_arr.shape}")
    if k_arr.ndim != q_arr.ndim or v_arr.ndim != q_arr.ndim:
        raise ValueError(
            f"Q, K, V must have identical ndim, got {q_arr.ndim}, {k_arr.ndim}, {v_arr.ndim}"
        )
    if q_arr.shape[:-2] != k_arr.shape[:-2] or q_arr.shape[:-2] != v_arr.shape[:-2]:
        raise ValueError(
            f"Leading dimensions of Q, K, V must match, got {q_arr.shape[:-2]}, "
            f"{k_arr.shape[:-2]}, {v_arr.shape[:-2]}"
        )
    if q_arr.shape[-1] != k_arr.shape[-1]:
        raise ValueError(
            f"Q and K head_dim must match, got {q_arr.shape[-1]} and {k_arr.shape[-1]}"
        )
    if k_arr.shape[-2] != v_arr.shape[-2]:
        raise ValueError(
            f"K and V sequence lengths must match, got {k_arr.shape[-2]} and {v_arr.shape[-2]}"
        )

    out_dtype = np.result_type(q_arr.dtype, k_arr.dtype, v_arr.dtype, np.float32)
    if out_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        out_dtype = np.dtype(np.float64)
    return q_arr, k_arr, v_arr, out_dtype


def attention_float(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = True,
    q_offset: int | None = None,
) -> np.ndarray:
    """Compute exact scaled dot-product attention in float64 accumulation.

    Supports 2D (T, d), 3D (H, T, d), and 4D (B, H, T, d) inputs.
    When causal=True and T_q != T_k, query index i is placed at absolute position
    `offset + i` where `offset = T_k - T_q` unless `q_offset` is explicitly given.
    """
    q_arr, k_arr, v_arr, out_dtype = _validate_qkv_shapes(Q, K, V)
    t_q = q_arr.shape[-2]
    t_k = k_arr.shape[-2]
    d_k = q_arr.shape[-1]
    d_v = v_arr.shape[-1]
    prefix = q_arr.shape[:-2]

    if t_q == 0 or t_k == 0 or d_k == 0:
        return np.zeros((*prefix, t_q, d_v), dtype=out_dtype)

    q64 = q_arr.astype(np.float64, copy=False)
    k64 = k_arr.astype(np.float64, copy=False)
    v64 = v_arr.astype(np.float64, copy=False)

    scale = 1.0 / np.sqrt(float(d_k))
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale

    if causal:
        offset = (t_k - t_q) if q_offset is None else int(q_offset)
        q_pos = (offset + np.arange(t_q, dtype=np.int64))[:, None]
        k_pos = np.arange(t_k, dtype=np.int64)[None, :]
        scores = np.where(k_pos > q_pos, -np.inf, scores)

    m = np.max(scores, axis=-1, keepdims=True)
    valid_s = np.isfinite(scores) & np.isfinite(m)
    safe_s = np.where(valid_s, scores, 0.0)
    safe_m = np.where(valid_s, m, 0.0)
    exp_scores = np.where(valid_s, np.exp(np.where(valid_s, safe_s - safe_m, -1000.0)), 0.0)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    probs = np.where(denom > 0.0, exp_scores / safe_denom, 0.0)

    out = np.matmul(probs, v64)
    return out.astype(out_dtype, copy=False)


def online_softmax_float(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    tile_bc: int = 8,
    causal: bool = True,
    q_offset: int | None = None,
) -> np.ndarray:
    """Compute tiled FlashAttention-style online Softmax attention in float64 accumulation.

    Iterates over K/V tiles of size `tile_bc`, maintaining running max `m`,
    running normalizer `l`, and unnormalized output accumulator `O_acc` with a
    single final division. Supports 2D (T, d), 3D (H, T, d), and 4D (B, H, T, d).
    """
    if tile_bc <= 0:
        raise ValueError(f"tile_bc must be positive, got {tile_bc}")

    q_arr, k_arr, v_arr, out_dtype = _validate_qkv_shapes(Q, K, V)
    t_q = q_arr.shape[-2]
    t_k = k_arr.shape[-2]
    d_k = q_arr.shape[-1]
    d_v = v_arr.shape[-1]
    prefix = q_arr.shape[:-2]

    if t_q == 0 or t_k == 0 or d_k == 0:
        return np.zeros((*prefix, t_q, d_v), dtype=out_dtype)

    q64 = q_arr.astype(np.float64, copy=False)
    k64 = k_arr.astype(np.float64, copy=False)
    v64 = v_arr.astype(np.float64, copy=False)

    scale = 1.0 / np.sqrt(float(d_k))
    offset = (t_k - t_q) if q_offset is None else int(q_offset)
    q_pos = (offset + np.arange(t_q, dtype=np.int64))[:, None]

    m = np.full((*prefix, t_q, 1), -np.inf, dtype=np.float64)
    l = np.zeros((*prefix, t_q, 1), dtype=np.float64)
    o_acc = np.zeros((*prefix, t_q, d_v), dtype=np.float64)

    for start in range(0, t_k, tile_bc):
        end = min(start + tile_bc, t_k)
        k_tile = k64[..., start:end, :]
        v_tile = v64[..., start:end, :]

        s_tile = np.matmul(q64, np.swapaxes(k_tile, -1, -2)) * scale
        if causal:
            k_pos = np.arange(start, end, dtype=np.int64)[None, :]
            s_tile = np.where(k_pos > q_pos, -np.inf, s_tile)

        m_tile = np.max(s_tile, axis=-1, keepdims=True)
        m_new = np.maximum(m, m_tile)

        valid_alpha = np.isfinite(m) & np.isfinite(m_new)
        safe_m = np.where(valid_alpha, m, 0.0)
        safe_m_new_a = np.where(valid_alpha, m_new, 0.0)
        alpha_arg = np.where(valid_alpha, safe_m - safe_m_new_a, -1000.0)
        alpha = np.where(valid_alpha, np.exp(alpha_arg), 0.0)

        valid_s = np.isfinite(s_tile) & np.isfinite(m_new)
        safe_s = np.where(valid_s, s_tile, 0.0)
        safe_m_new_s = np.where(valid_s, m_new, 0.0)
        p_arg = np.where(valid_s, safe_s - safe_m_new_s, -1000.0)
        p_tile = np.where(valid_s, np.exp(p_arg), 0.0)

        l = alpha * l + np.sum(p_tile, axis=-1, keepdims=True)
        o_acc = alpha * o_acc + np.matmul(p_tile, v_tile)
        m = m_new

    safe_l = np.where(l > 0.0, l, 1.0)
    out = np.where(l > 0.0, o_acc / safe_l, 0.0)
    return out.astype(out_dtype, copy=False)


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Apply LayerNorm over the last axis with float64 statistics."""
    x64 = x.astype(np.float64, copy=False)
    mean = np.mean(x64, axis=-1, keepdims=True)
    var = np.mean((x64 - mean) ** 2, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + float(eps))
    normed = (x64 - mean) * inv_std
    out = normed * weight.astype(np.float64, copy=False) + bias.astype(np.float64, copy=False)
    return out.astype(x.dtype, copy=False)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Tanh-approximated GELU activation in pure NumPy."""
    x64 = x.astype(np.float64, copy=False)
    c = np.sqrt(2.0 / np.pi)
    out = 0.5 * x64 * (1.0 + np.tanh(c * (x64 + 0.044715 * (x64 ** 3))))
    return out.astype(x.dtype, copy=False)


@dataclass
class KVCache:
    """Per-layer KV cache storing K and V tensors of shape (..., n_heads, seq_len, head_dim)."""

    k: list[np.ndarray]
    v: list[np.ndarray]

    @property
    def n_layers(self) -> int:
        return len(self.k)

    @property
    def seq_len(self) -> int:
        if not self.k:
            return 0
        return int(self.k[0].shape[-2])

    def layer(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self.k[layer_idx], self.v[layer_idx]


class TransformerBlock:
    """Pre-norm causal multi-head attention + GELU MLP block."""

    def __init__(
        self,
        config: EdgeDecodeConfig,
        rng: np.random.Generator,
        dtype: np.dtype,
    ) -> None:
        self.config = config
        self.dtype = np.dtype(dtype)
        d_model = config.d_model
        d_ff = config.d_ff

        proj_std = 0.02
        resid_std = 0.02 / np.sqrt(2.0 * config.n_layers)

        self.ln1_w = np.ones(d_model, dtype=self.dtype)
        self.ln1_b = np.zeros(d_model, dtype=self.dtype)

        self.wq = rng.normal(0.0, proj_std, size=(d_model, d_model)).astype(self.dtype)
        self.wk = rng.normal(0.0, proj_std, size=(d_model, d_model)).astype(self.dtype)
        self.wv = rng.normal(0.0, proj_std, size=(d_model, d_model)).astype(self.dtype)
        self.wo = rng.normal(0.0, resid_std, size=(d_model, d_model)).astype(self.dtype)

        self.bq = np.zeros(d_model, dtype=self.dtype)
        self.bk = np.zeros(d_model, dtype=self.dtype)
        self.bv = np.zeros(d_model, dtype=self.dtype)
        self.bo = np.zeros(d_model, dtype=self.dtype)

        self.ln2_w = np.ones(d_model, dtype=self.dtype)
        self.ln2_b = np.zeros(d_model, dtype=self.dtype)

        self.w1 = rng.normal(0.0, proj_std, size=(d_model, d_ff)).astype(self.dtype)
        self.b1 = np.zeros(d_ff, dtype=self.dtype)
        self.w2 = rng.normal(0.0, resid_std, size=(d_ff, d_model)).astype(self.dtype)
        self.b2 = np.zeros(d_model, dtype=self.dtype)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        """Reshape (..., T, d_model) -> (..., n_heads, T, head_dim)."""
        prefix = x.shape[:-2]
        t_len = x.shape[-2]
        reshaped = x.reshape(*prefix, t_len, self.config.n_heads, self.config.head_dim)
        return np.swapaxes(reshaped, -3, -2)

    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        """Reshape (..., n_heads, T, head_dim) -> (..., T, d_model)."""
        swapped = np.swapaxes(x, -3, -2)
        prefix = swapped.shape[:-3]
        t_len = swapped.shape[-3]
        return swapped.reshape(*prefix, t_len, self.config.d_model)

    def project_qkv(self, x_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project normalized hidden states (..., T, d_model) to (Q, K, V) per head."""
        q = np.matmul(x_norm, self.wq) + self.bq
        k = np.matmul(x_norm, self.wk) + self.bk
        v = np.matmul(x_norm, self.wv) + self.bv
        return self._split_heads(q), self._split_heads(k), self._split_heads(v)

    def _mlp(self, x_norm: np.ndarray) -> np.ndarray:
        h = _gelu(np.matmul(x_norm, self.w1) + self.b1)
        return np.matmul(h, self.w2) + self.b2

    def _attend(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        use_online_softmax: bool,
    ) -> np.ndarray:
        if use_online_softmax:
            return online_softmax_float(
                q, k, v, tile_bc=self.config.tile_bc, causal=True
            )
        return attention_float(q, k, v, causal=True)

    def forward_prefill(
        self,
        x: np.ndarray,
        use_online_softmax: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run full-sequence causal block on shape (..., T, d_model)."""
        x_norm1 = _layer_norm(x, self.ln1_w, self.ln1_b, self.config.norm_eps)
        q, k, v = self.project_qkv(x_norm1)
        attn_heads = self._attend(q, k, v, use_online_softmax=use_online_softmax)
        attn_out = np.matmul(self._merge_heads(attn_heads), self.wo) + self.bo
        h = x + attn_out
        x_norm2 = _layer_norm(h, self.ln2_w, self.ln2_b, self.config.norm_eps)
        out = h + self._mlp(x_norm2)
        return out, k, v

    def forward_decode_step(
        self,
        x_step: np.ndarray,
        k_past: np.ndarray | None,
        v_past: np.ndarray | None,
        use_online_softmax: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run single-token decode block on shape (..., 1, d_model)."""
        x_norm1 = _layer_norm(x_step, self.ln1_w, self.ln1_b, self.config.norm_eps)
        q, k_new, v_new = self.project_qkv(x_norm1)

        if k_past is not None and k_past.shape[-2] > 0:
            k_all = np.concatenate([k_past, k_new], axis=-2)
            v_all = np.concatenate([v_past, v_new], axis=-2)
        else:
            k_all = k_new
            v_all = v_new

        attn_heads = self._attend(q, k_all, v_all, use_online_softmax=use_online_softmax)
        attn_out = np.matmul(self._merge_heads(attn_heads), self.wo) + self.bo
        h = x_step + attn_out
        x_norm2 = _layer_norm(h, self.ln2_w, self.ln2_b, self.config.norm_eps)
        out = h + self._mlp(x_norm2)
        return out, k_all, v_all


class TinyTransformer:
    """Deterministic pure-NumPy causal multi-head Transformer with prefill and KV-cached decode."""

    def __init__(
        self,
        config: EdgeDecodeConfig | None = None,
        dtype: np.dtype | str = np.float64,
        seed: int | None = None,
    ) -> None:
        self.config = config if config is not None else EdgeDecodeConfig()
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {self.dtype}")

        init_seed = self.config.seed if seed is None else int(seed)
        rng = np.random.default_rng(init_seed)

        self.wte = rng.normal(
            0.0, 0.02, size=(self.config.vocab_size, self.config.d_model)
        ).astype(self.dtype)
        self.wpe = rng.normal(
            0.0, 0.02, size=(self.config.max_seq_len, self.config.d_model)
        ).astype(self.dtype)

        self.blocks = [
            TransformerBlock(self.config, rng=rng, dtype=self.dtype)
            for _ in range(self.config.n_layers)
        ]

        self.ln_f_w = np.ones(self.config.d_model, dtype=self.dtype)
        self.ln_f_b = np.zeros(self.config.d_model, dtype=self.dtype)

        if self.config.tie_weights:
            self.lm_head = self.wte.T
        else:
            self.lm_head = rng.normal(
                0.0, 0.02, size=(self.config.d_model, self.config.vocab_size)
            ).astype(self.dtype)

    def init_kv_cache(self, batch_size: int | None = None) -> KVCache:
        """Create an empty KVCache matching the model's layers, heads, and dtype."""
        if batch_size is None:
            shape = (self.config.n_heads, 0, self.config.head_dim)
        else:
            if batch_size <= 0:
                raise ValueError(f"batch_size must be positive, got {batch_size}")
            shape = (batch_size, self.config.n_heads, 0, self.config.head_dim)
        k_list = [np.zeros(shape, dtype=self.dtype) for _ in range(self.config.n_layers)]
        v_list = [np.zeros(shape, dtype=self.dtype) for _ in range(self.config.n_layers)]
        return KVCache(k=k_list, v=v_list)

    def _validate_tokens(self, tokens: np.ndarray) -> None:
        if np.any(tokens < 0) or np.any(tokens >= self.config.vocab_size):
            raise ValueError(
                f"Token IDs must be in [0, {self.config.vocab_size - 1}], "
                f"got min={int(np.min(tokens))}, max={int(np.max(tokens))}"
            )

    def forward_prefill(
        self,
        token_ids: np.ndarray | Sequence[int],
        use_online_softmax: bool = False,
    ) -> tuple[np.ndarray, KVCache]:
        """Run full-sequence causal prefill.

        Args:
            token_ids: Integer token IDs of shape (T,) or (B, T).
            use_online_softmax: Whether to compute attention via tiled online_softmax_float.

        Returns:
            logits: Float array of shape (T, vocab_size) or (B, T, vocab_size).
            kv_cache: Populated KVCache for subsequent decode steps.
        """
        tokens = np.asarray(token_ids, dtype=np.int64)
        if tokens.ndim not in (1, 2):
            raise ValueError(f"token_ids must be 1D (T,) or 2D (B, T), got shape {tokens.shape}")
        t_len = tokens.shape[-1]
        if t_len < 1 or t_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length T must be in [1, {self.config.max_seq_len}], got {t_len}"
            )
        self._validate_tokens(tokens)

        pos_ids = np.arange(t_len, dtype=np.int64)
        x = self.wte[tokens] + self.wpe[pos_ids]

        k_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        for block in self.blocks:
            x, k_layer, v_layer = block.forward_prefill(
                x, use_online_softmax=use_online_softmax
            )
            k_list.append(k_layer)
            v_list.append(v_layer)

        x = _layer_norm(x, self.ln_f_w, self.ln_f_b, self.config.norm_eps)
        logits = np.matmul(x, self.lm_head)
        return logits, KVCache(k=k_list, v=v_list)

    def forward_decode_step(
        self,
        token_id: int | np.ndarray | Sequence[int],
        kv_cache: KVCache | None = None,
        pos: int | None = None,
        use_online_softmax: bool = False,
    ) -> tuple[np.ndarray, KVCache]:
        """Run single-token autoregressive decode using the KV cache.

        Args:
            token_id: Scalar int for unbatched decode (returns (vocab_size,)) or
                1D array/sequence of shape (B,) for batched decode (returns (B, vocab_size)).
            kv_cache: Existing KVCache from prefill or prior decode step; if None,
                initializes an empty cache.
            pos: Position index for the token; defaults to `kv_cache.seq_len`.
            use_online_softmax: Whether to compute attention via tiled online_softmax_float.

        Returns:
            logits: Float array of shape (vocab_size,) or (B, vocab_size).
            new_kv_cache: Updated KVCache containing the new token's K/V states.
        """
        tok_arr = np.asarray(token_id, dtype=np.int64)
        if tok_arr.ndim == 0:
            unbatched = True
            batch_size = None
            tok_step = tok_arr.reshape(1)
        elif tok_arr.ndim == 1:
            unbatched = False
            batch_size = int(tok_arr.shape[0])
            tok_step = tok_arr[:, None]
        else:
            raise ValueError(
                f"token_id must be a scalar or 1D (B,) array, got shape {tok_arr.shape}"
            )

        self._validate_tokens(tok_arr)

        if kv_cache is None:
            kv_cache = self.init_kv_cache(batch_size=batch_size)
        elif kv_cache.n_layers != self.config.n_layers:
            raise ValueError(
                f"kv_cache has {kv_cache.n_layers} layers, expected {self.config.n_layers}"
            )

        cur_pos = kv_cache.seq_len if pos is None else int(pos)
        if cur_pos < 0 or cur_pos >= self.config.max_seq_len:
            raise ValueError(
                f"pos must be in [0, {self.config.max_seq_len - 1}], got {cur_pos}"
            )
        if cur_pos != kv_cache.seq_len:
            raise ValueError(
                f"pos ({cur_pos}) must match kv_cache.seq_len ({kv_cache.seq_len})"
            )

        x = self.wte[tok_step] + self.wpe[cur_pos]

        new_k: list[np.ndarray] = []
        new_v: list[np.ndarray] = []
        for idx, block in enumerate(self.blocks):
            k_past, v_past = kv_cache.layer(idx)
            x, k_all, v_all = block.forward_decode_step(
                x, k_past, v_past, use_online_softmax=use_online_softmax
            )
            new_k.append(k_all)
            new_v.append(v_all)

        x = _layer_norm(x, self.ln_f_w, self.ln_f_b, self.config.norm_eps)
        logits = np.matmul(x, self.lm_head)
        if unbatched:
            logits = logits[0]
        else:
            logits = logits[:, 0, :]
        return logits, KVCache(k=new_k, v=new_v)


def _run_self_test() -> None:
    """Verify numerical accuracy of online_softmax_float and KV-cached decode."""
    rng = np.random.default_rng(0)

    # 1. online_softmax_float vs attention_float across float64 & float32, causal & non-causal
    for dtype in (np.float64, np.float32):
        for causal in (True, False):
            for t_q, t_k, tile_bc in ((17, 17, 8), (1, 25, 8), (13, 13, 5)):
                q = rng.normal(size=(2, t_q, 32)).astype(dtype)
                k = rng.normal(size=(2, t_k, 32)).astype(dtype)
                v = rng.normal(size=(2, t_k, 32)).astype(dtype)
                ref = attention_float(q, k, v, causal=causal)
                online = online_softmax_float(q, k, v, tile_bc=tile_bc, causal=causal)
                err = float(np.max(np.abs(ref.astype(np.float64) - online.astype(np.float64))))
                assert err < 1e-6, f"online_softmax mismatch ({dtype}, causal={causal}): {err}"

    # 2. TinyTransformer KV-cache decode vs full prefill last-token output
    cfg = EdgeDecodeConfig()
    tokens = rng.integers(0, cfg.vocab_size, size=(21,), dtype=np.int64)
    for dtype in (np.float64, np.float32):
        model = TinyTransformer(config=cfg, dtype=dtype, seed=42)
        prefill_logits, _ = model.forward_prefill(tokens)

        # Prefill T-1 + 1 decode step
        _, cache = model.forward_prefill(tokens[:-1])
        decode_last, _ = model.forward_decode_step(int(tokens[-1]), cache)
        err_step = float(
            np.max(np.abs(prefill_logits[-1].astype(np.float64) - decode_last.astype(np.float64)))
        )
        assert err_step < 1e-5, f"KV decode step mismatch ({dtype}): {err_step}"

        # Step-by-step decode from empty cache
        step_cache = model.init_kv_cache()
        step_logits = None
        for t in tokens:
            step_logits, step_cache = model.forward_decode_step(int(t), step_cache)
        assert step_logits is not None
        err_full = float(
            np.max(np.abs(prefill_logits[-1].astype(np.float64) - step_logits.astype(np.float64)))
        )
        assert err_full < 1e-5, f"Full step-by-step decode mismatch ({dtype}): {err_full}"

        # Causal invariance check
        tokens_perturbed = tokens.copy()
        tokens_perturbed[12:] = (tokens_perturbed[12:] + 1) % cfg.vocab_size
        perturbed_logits, _ = model.forward_prefill(tokens_perturbed)
        causal_diff = float(np.max(np.abs(prefill_logits[:12] - perturbed_logits[:12])))
        assert causal_diff == 0.0, f"Causal invariance violated ({dtype}): {causal_diff}"

    print("tiny_transformer.py self-test PASSED")


if __name__ == "__main__":
    _run_self_test()
