"""Phase 2 core EchoDiT model (MLX inference path).

This module intentionally supports only converted Phase 1 checkpoints from
`weights/converted/` and does not include upstream/HF loading fallback.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from .config import ModelConfig, load_model_config, resolve_converted_paths


NEG_INF = -1e4


def _require_mlx():
    """Lazily import MLX to keep this module import-safe on non-MLX hosts."""
    try:
        return importlib.import_module("mlx.core")
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("MLX is required for EchoDiT inference.") from exc


def _is_mlx_array(x: Any) -> bool:
    return x.__class__.__module__.startswith("mlx")


def _to_mx_array(x: Any, mx: Any) -> Any:
    return x if _is_mlx_array(x) else mx.array(x)


def _load_dit_state(weights_path: Path, dtype_name: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    float_dtype = np.dtype(dtype_name)
    with safe_open(str(weights_path), framework="np") as f:
        for key in f.keys():
            arr = np.asarray(f.get_tensor(key))
            if np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(float_dtype)
            out[key] = arr
    return out


def _silu(x: Any, mx: Any) -> Any:
    return x * (1.0 / (1.0 + mx.exp(-x)))


def _sigmoid(x: Any, mx: Any) -> Any:
    return 1.0 / (1.0 + mx.exp(-x))


def _linear(x: Any, weight: Any, mx: Any, bias: Any | None = None) -> Any:
    # Ensure weight matches x dtype to avoid mixed-precision matmul surprises
    if weight.dtype != x.dtype:
        weight = weight.astype(x.dtype)
    y = x @ mx.transpose(weight)
    if bias is not None:
        if bias.dtype != y.dtype:
            bias = bias.astype(y.dtype)
        y = y + bias
    return y


def _rms_norm(x: Any, weight: Any, mx: Any, eps: float) -> Any:
    orig_dtype = x.dtype
    x = x.astype(mx.float32)
    norm = 1.0 / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * norm).astype(orig_dtype) * weight


def _rms_norm_head(x: Any, weight: Any, mx: Any, eps: float) -> Any:
    # x: (B, H, T, D), weight: (H, D)
    orig_dtype = x.dtype
    x = x.astype(mx.float32)
    norm = 1.0 / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * norm).astype(orig_dtype) * mx.reshape(weight, (1, weight.shape[0], 1, weight.shape[1]))


def _swiglu(x: Any, w1: Any, w2: Any, w3: Any, mx: Any) -> Any:
    # Compute in float32 to avoid fp16 overflow in the intermediate 5888-dim space
    orig_dtype = x.dtype
    x = x.astype(mx.float32)
    w1 = w1.astype(mx.float32)
    w2 = w2.astype(mx.float32)
    w3 = w3.astype(mx.float32)
    out = _linear(_silu(_linear(x, w1, mx), mx) * _linear(x, w3, mx), w2, mx)
    return out.astype(orig_dtype)


def _timestep_embedding(t: Any, dim: int, mx: Any, dtype: Any, theta: float = 10000.0) -> Any:
    # t: (B,)
    half = dim // 2
    freqs = 1000.0 * np.exp(-math.log(theta) * np.arange(half, dtype=np.float32) / half)
    freqs = mx.array(freqs, dtype=dtype)
    args = mx.reshape(t.astype(dtype), (-1, 1)) * mx.reshape(freqs, (1, -1))
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2 == 1:
        emb = mx.concatenate([emb, mx.zeros((emb.shape[0], 1), dtype=dtype)], axis=-1)
    return emb


def _build_rope(head_dim: int, length: int, dtype: Any, mx: Any, theta: float = 10000.0) -> tuple[Any, Any]:
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    t = np.arange(length, dtype=np.float32)
    angles = np.outer(t, freqs)
    cos = mx.array(np.cos(angles), dtype=dtype)
    sin = mx.array(np.sin(angles), dtype=dtype)
    return cos, sin


def _apply_rotary(x: Any, cos: Any, sin: Any, mx: Any) -> Any:
    # x: (B, H, T, D)
    t = int(x.shape[2])
    d = int(x.shape[3])
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos = mx.reshape(cos[:t], (1, 1, t, d // 2))
    sin = mx.reshape(sin[:t], (1, 1, t, d // 2))
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return mx.reshape(mx.stack([y1, y2], axis=-1), x.shape)


def _apply_half_rotary(x: Any, cos: Any, sin: Any, mx: Any) -> Any:
    # x: (B, H, T, D), rotate only first half of heads.
    h = int(x.shape[1])
    h_half = h // 2
    x_rot = _apply_rotary(x[:, :h_half, :, :], cos, sin, mx)
    return mx.concatenate([x_rot, x[:, h_half:, :, :]], axis=1)


def _ensure_mask(mask: Any | None, *, batch: int, length: int, mx: Any) -> Any:
    if mask is None:
        return mx.ones((batch, length), dtype=mx.bool_)
    m = _to_mx_array(mask, mx)
    if m.ndim != 2:
        raise ValueError(f"Mask must be rank-2 (B, T), got shape {tuple(m.shape)}")
    if int(m.shape[0]) != batch or int(m.shape[1]) != length:
        raise ValueError(f"Mask shape mismatch: expected {(batch, length)}, got {tuple(m.shape)}")
    return m.astype(mx.bool_)


def _make_causal_mask(length: int, dtype: Any, mx: Any) -> Any:
    mask = np.triu(np.ones((length, length), dtype=np.float32), k=1)
    return mx.array(mask, dtype=dtype)


def _reshape_heads(x: Any, num_heads: int, mx: Any) -> Any:
    # (B, T, C) -> (B, H, T, D)
    b, t, c = x.shape
    d = c // num_heads
    x = mx.reshape(x, (b, t, num_heads, d))
    return mx.transpose(x, (0, 2, 1, 3))


def _merge_heads(x: Any, mx: Any) -> Any:
    # (B, H, T, D) -> (B, T, C)
    b, h, t, d = x.shape
    x = mx.transpose(x, (0, 2, 1, 3))
    return mx.reshape(x, (b, t, h * d))


class MlxEchoDiT:
    """Inference-only EchoDiT core for Phase 2."""

    def __init__(self, config: ModelConfig, state: dict[str, np.ndarray], *, dtype: str = "float16") -> None:
        mx = _require_mlx()
        self.mx = mx
        self.config = config
        self.dtype = getattr(mx, dtype)

        self.state: dict[str, Any] = {}
        for key, value in state.items():
            arr = value
            if np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float16 if dtype == "float16" else np.float32)
            self.state[key] = mx.array(arr)

        self.head_dim = self.config.model_size // self.config.num_heads
        self.text_head_dim = self.config.text_model_size // self.config.text_num_heads
        self.speaker_head_dim = self.config.speaker_model_size // self.config.speaker_num_heads

    @classmethod
    def from_pretrained(cls, weights_dir: str | Path = "weights/converted", *, dtype: str = "float16") -> "MlxEchoDiT":
        config_path, dit_path = resolve_converted_paths(weights_dir)
        config = load_model_config(config_path)
        if config.model_type != "echo-dit":
            raise ValueError(f"Unsupported model_type in config: {config.model_type}")
        state = _load_dit_state(dit_path, dtype_name=dtype)
        return cls(config=config, state=state, dtype=dtype)

    def t(self, key: str) -> Any:
        if key not in self.state:
            raise KeyError(f"Missing checkpoint key: {key}")
        return self.state[key]

    def _self_attention(
        self,
        x: Any,
        *,
        prefix: str,
        num_heads: int,
        causal: bool,
        key_mask: Any | None,
        query_mask: Any | None,
        half_rotary: bool,
    ) -> Any:
        mx = self.mx
        b, t, _ = x.shape

        q = _linear(x, self.t(f"{prefix}.wq.weight"), mx)
        k = _linear(x, self.t(f"{prefix}.wk.weight"), mx)
        v = _linear(x, self.t(f"{prefix}.wv.weight"), mx)

        q = _reshape_heads(q, num_heads, mx)
        k = _reshape_heads(k, num_heads, mx)
        v = _reshape_heads(v, num_heads, mx)

        q = _rms_norm_head(q, self.t(f"{prefix}.q_norm.weight"), mx, self.config.norm_eps)
        k = _rms_norm_head(k, self.t(f"{prefix}.k_norm.weight"), mx, self.config.norm_eps)

        cos, sin = _build_rope(int(q.shape[-1]), int(t), x.dtype, mx)
        if half_rotary:
            q = _apply_half_rotary(q, cos, sin, mx)
            k = _apply_half_rotary(k, cos, sin, mx)
        else:
            q = _apply_rotary(q, cos, sin, mx)
            k = _apply_rotary(k, cos, sin, mx)

        scores = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2))) / math.sqrt(int(q.shape[-1]))

        if causal:
            causal_mask = _make_causal_mask(int(t), scores.dtype, mx)
            scores = scores + mx.reshape(causal_mask * NEG_INF, (1, 1, t, t))

        if key_mask is not None:
            inv = 1.0 - key_mask.astype(scores.dtype)
            scores = scores + mx.reshape(inv * NEG_INF, (b, 1, 1, t))

        attn = mx.softmax(scores, axis=-1)
        y = mx.matmul(attn, v)
        y = _merge_heads(y, mx)

        y = y * _sigmoid(_linear(x, self.t(f"{prefix}.gate.weight"), mx), mx)
        y = _linear(y, self.t(f"{prefix}.wo.weight"), mx)

        if query_mask is not None:
            y = y * mx.reshape(query_mask.astype(y.dtype), (b, t, 1))

        return y

    def _joint_attention(
        self,
        x: Any,
        *,
        layer_idx: int,
        kv_text: list[tuple[Any, Any]] | None,
        kv_speaker: list[tuple[Any, Any]] | None,
        text_mask: Any | None,
        speaker_mask: Any | None,
    ) -> Any:
        mx = self.mx
        b, t, _ = x.shape

        prefix = f"blocks.{layer_idx}.attention"
        q = _linear(x, self.t(f"{prefix}.wq.weight"), mx)
        k = _linear(x, self.t(f"{prefix}.wk.weight"), mx)
        v = _linear(x, self.t(f"{prefix}.wv.weight"), mx)

        q = _reshape_heads(q, self.config.num_heads, mx)
        k = _reshape_heads(k, self.config.num_heads, mx)
        v = _reshape_heads(v, self.config.num_heads, mx)

        q = _rms_norm_head(q, self.t(f"{prefix}.q_norm.weight"), mx, self.config.norm_eps)
        k = _rms_norm_head(k, self.t(f"{prefix}.k_norm.weight"), mx, self.config.norm_eps)

        cos, sin = _build_rope(self.head_dim, int(t), x.dtype, mx)
        q = _apply_half_rotary(q, cos, sin, mx)
        k = _apply_half_rotary(k, cos, sin, mx)

        keys = [k]
        values = [v]
        spans: list[tuple[str, int]] = [("self", int(t))]

        if kv_text is not None:
            k_text, v_text = kv_text[layer_idx]
            keys.append(k_text)
            values.append(v_text)
            spans.append(("text", int(k_text.shape[2])))

        if kv_speaker is not None:
            k_speaker, v_speaker = kv_speaker[layer_idx]
            keys.append(k_speaker)
            values.append(v_speaker)
            spans.append(("speaker", int(k_speaker.shape[2])))

        k_full = mx.concatenate(keys, axis=2)
        v_full = mx.concatenate(values, axis=2)

        scores = mx.matmul(q, mx.transpose(k_full, (0, 1, 3, 2))) / math.sqrt(self.head_dim)

        parts: list[Any] = []
        offset = 0

        self_len = spans[0][1]
        self_scores = scores[:, :, :, :self_len]
        parts.append(self_scores)
        offset += self_len

        for name, length in spans[1:]:
            part = scores[:, :, :, offset : offset + length]
            if name == "text" and text_mask is not None:
                inv = 1.0 - text_mask.astype(scores.dtype)
                part = part + mx.reshape(inv * NEG_INF, (b, 1, 1, length))
            if name == "speaker" and speaker_mask is not None:
                inv = 1.0 - speaker_mask.astype(scores.dtype)
                part = part + mx.reshape(inv * NEG_INF, (b, 1, 1, length))
            parts.append(part)
            offset += length

        scores = mx.concatenate(parts, axis=-1)
        attn = mx.softmax(scores, axis=-1)

        y = mx.matmul(attn, v_full)
        y = _merge_heads(y, mx)
        y = y * _sigmoid(_linear(x, self.t(f"{prefix}.gate.weight"), mx), mx)
        y = _linear(y, self.t(f"{prefix}.wo.weight"), mx)
        return y

    def _lowrank_adaln(self, x: Any, *, prefix: str, shift: Any, scale: Any, gate: Any) -> tuple[Any, Any]:
        mx = self.mx

        def _lr(vec: Any, down_key: str, up_w_key: str, up_b_key: str) -> Any:
            h = _silu(vec, mx)
            h = _linear(h, self.t(down_key), mx)
            h = _linear(h, self.t(up_w_key), mx, self.t(up_b_key))
            return vec + h

        shift = _lr(
            shift,
            f"{prefix}.shift_down.weight",
            f"{prefix}.shift_up.weight",
            f"{prefix}.shift_up.bias",
        )
        scale = _lr(
            scale,
            f"{prefix}.scale_down.weight",
            f"{prefix}.scale_up.weight",
            f"{prefix}.scale_up.bias",
        )
        gate = _lr(
            gate,
            f"{prefix}.gate_down.weight",
            f"{prefix}.gate_up.weight",
            f"{prefix}.gate_up.bias",
        )

        x_f32 = x.astype(mx.float32)
        norm = 1.0 / mx.sqrt(mx.mean(x_f32 * x_f32, axis=-1, keepdims=True) + self.config.norm_eps)
        h = (x_f32 * norm).astype(x.dtype)
        h = h * (1.0 + mx.reshape(scale, (scale.shape[0], 1, scale.shape[1])))
        h = h + mx.reshape(shift, (shift.shape[0], 1, shift.shape[1]))
        g = mx.tanh(mx.reshape(gate, (gate.shape[0], 1, gate.shape[1])))
        return h, g

    def _encoder_block(
        self,
        x: Any,
        *,
        prefix: str,
        num_heads: int,
        causal: bool,
        mask: Any,
        mlp_w1_key: str,
        mlp_w2_key: str,
        mlp_w3_key: str,
    ) -> Any:
        mx = self.mx

        h = _rms_norm(x, self.t(f"{prefix}.attention_norm.weight"), mx, self.config.norm_eps)
        h = self._self_attention(
            h,
            prefix=f"{prefix}.attention",
            num_heads=num_heads,
            causal=causal,
            key_mask=mask,
            query_mask=mask,
            half_rotary=False,
        )
        x = x + h

        h = _rms_norm(x, self.t(f"{prefix}.mlp_norm.weight"), mx, self.config.norm_eps)
        h = _swiglu(h, self.t(mlp_w1_key), self.t(mlp_w2_key), self.t(mlp_w3_key), mx)
        h = h * mx.reshape(mask.astype(h.dtype), (mask.shape[0], mask.shape[1], 1))
        x = x + h
        return x

    def _encode_text(self, text_ids: Any, text_mask: Any | None) -> tuple[Any, Any]:
        mx = self.mx
        text_ids = _to_mx_array(text_ids, mx)
        tokens = text_ids.astype(mx.int32)
        b, t = int(tokens.shape[0]), int(tokens.shape[1])
        mask = _ensure_mask(text_mask, batch=b, length=t, mx=mx)

        emb = self.t("text_encoder.text_embedding.weight")
        x = mx.take(emb, tokens, axis=0)
        # Run encoder in float32 to avoid precision drift in KV caches
        x = x.astype(mx.float32)
        x = x * mx.reshape(mask.astype(x.dtype), (b, t, 1))

        for i in range(self.config.text_num_layers):
            p = f"text_encoder.blocks.{i}"
            x = self._encoder_block(
                x,
                prefix=p,
                num_heads=self.config.text_num_heads,
                causal=False,
                mask=mask,
                mlp_w1_key=f"{p}.mlp.w1.weight",
                mlp_w2_key=f"{p}.mlp.w2.weight",
                mlp_w3_key=f"{p}.mlp.w3.weight",
            )

        x = _rms_norm(x, self.t("text_norm.weight"), mx, self.config.norm_eps)
        x = x * mx.reshape(mask.astype(x.dtype), (b, t, 1))
        return x, mask

    def _patch_speaker_latents(self, latents: Any, mask: Any | None) -> tuple[Any, Any]:
        mx = self.mx
        latents = _to_mx_array(latents, mx)

        b, t, d = int(latents.shape[0]), int(latents.shape[1]), int(latents.shape[2])

        if d == self.config.speaker_patch_size * self.config.latent_size:
            patched = latents
            patched_t = int(patched.shape[1])
            patched_mask = _ensure_mask(mask, batch=b, length=patched_t, mx=mx) if mask is not None else mx.ones((b, patched_t), dtype=mx.bool_)
            return patched, patched_mask

        if d != self.config.latent_size:
            raise ValueError(
                "speaker_latents last dim must be latent_size (80) or patched dim (320); "
                f"got {d}"
            )

        patch = self.config.speaker_patch_size
        pad = (-t) % patch

        if pad > 0:
            latents = mx.pad(latents, ((0, 0), (0, pad), (0, 0)))

        patched_t = (t + pad) // patch
        patched = mx.reshape(latents, (b, patched_t, patch * d))

        if mask is None:
            raw_mask = mx.ones((b, t), dtype=mx.bool_)
        else:
            raw_mask = _ensure_mask(mask, batch=b, length=t, mx=mx)

        if pad > 0:
            raw_mask = mx.pad(raw_mask.astype(mx.int32), ((0, 0), (0, pad))) > 0

        m = mx.reshape(raw_mask.astype(mx.int32), (b, patched_t, patch))
        patched_mask = mx.max(m, axis=-1) > 0
        return patched, patched_mask

    def _encode_speaker(self, speaker_latents: Any, speaker_mask: Any | None) -> tuple[Any, Any]:
        mx = self.mx
        x, mask = self._patch_speaker_latents(speaker_latents, speaker_mask)

        # Run speaker encoder in float32 to avoid precision drift in KV caches
        x = _linear(x.astype(mx.float32), self.t("speaker_encoder.in_proj.weight"), mx, self.t("speaker_encoder.in_proj.bias"))
        x = x / 6.0
        x = x * mx.reshape(mask.astype(x.dtype), (mask.shape[0], mask.shape[1], 1))

        for i in range(self.config.speaker_num_layers):
            p = f"speaker_encoder.blocks.{i}"
            x = self._encoder_block(
                x,
                prefix=p,
                num_heads=self.config.speaker_num_heads,
                causal=True,
                mask=mask,
                mlp_w1_key=f"{p}.mlp.w1.weight",
                mlp_w2_key=f"{p}.mlp.w2.weight",
                mlp_w3_key=f"{p}.mlp.w3.weight",
            )

        x = _rms_norm(x, self.t("speaker_norm.weight"), mx, self.config.norm_eps)
        x = x * mx.reshape(mask.astype(x.dtype), (mask.shape[0], mask.shape[1], 1))
        return x, mask

    def _project_kv(self, hidden: Any, *, k_weight: Any, v_weight: Any, k_norm_weight: Any) -> tuple[Any, Any]:
        mx = self.mx
        k = _linear(hidden, k_weight, mx)
        v = _linear(hidden, v_weight, mx)
        k = _rms_norm_head(_reshape_heads(k, self.config.num_heads, mx), k_norm_weight, mx, self.config.norm_eps)
        v = _reshape_heads(v, self.config.num_heads, mx)
        # Upcast KV caches to float32 so they match the DiT residual stream precision.
        # Without this, fp16 KV values cause precision drift that compounds across
        # 32 Euler diffusion steps (butterfly effect in the sampler).
        k = k.astype(mx.float32)
        v = v.astype(mx.float32)
        return k, v

    def get_kv_cache_text(self, text_ids: Any, text_mask: Any | None = None) -> tuple[list[tuple[Any, Any]], Any]:
        hidden, mask = self._encode_text(text_ids, text_mask)
        kv: list[tuple[Any, Any]] = []
        for i in range(self.config.num_layers):
            k, v = self._project_kv(
                hidden,
                k_weight=self.t(f"blocks.{i}.attention.wk_text.weight"),
                v_weight=self.t(f"blocks.{i}.attention.wv_text.weight"),
                k_norm_weight=self.t(f"blocks.{i}.attention.k_norm.weight"),
            )
            kv.append((k, v))
        return kv, mask

    def get_kv_cache_speaker(self, speaker_latents: Any, speaker_mask: Any | None = None) -> tuple[list[tuple[Any, Any]], Any]:
        hidden, mask = self._encode_speaker(speaker_latents, speaker_mask)
        kv: list[tuple[Any, Any]] = []
        for i in range(self.config.num_layers):
            k, v = self._project_kv(
                hidden,
                k_weight=self.t(f"blocks.{i}.attention.wk_speaker.weight"),
                v_weight=self.t(f"blocks.{i}.attention.wv_speaker.weight"),
                k_norm_weight=self.t(f"blocks.{i}.attention.k_norm.weight"),
            )
            kv.append((k, v))
        return kv, mask

    def _cond_vectors(self, timesteps: Any, batch: int) -> tuple[Any, Any, Any]:
        mx = self.mx
        timesteps = _to_mx_array(timesteps, mx)
        t = mx.reshape(timesteps.astype(self.dtype), (batch,))

        h = _timestep_embedding(t, self.config.timestep_embed_size, mx, self.dtype)
        h = _linear(h, self.t("cond_module.0.weight"), mx)
        h = _silu(h, mx)
        h = _linear(h, self.t("cond_module.2.weight"), mx)
        h = _silu(h, mx)
        h = _linear(h, self.t("cond_module.4.weight"), mx)

        shift, scale, gate = mx.split(h, 3, axis=-1)
        return shift, scale, gate

    def forward(
        self,
        latents: Any,
        timesteps: Any,
        *,
        kv_text: list[tuple[Any, Any]] | None,
        kv_speaker: list[tuple[Any, Any]] | None,
        text_mask: Any | None,
        speaker_mask: Any | None,
    ) -> Any:
        mx = self.mx
        latents = _to_mx_array(latents, mx)

        # Residual stream in float32 to avoid fp16 overflow across 24 blocks.
        # Weights stay in fp16; matmuls upcast automatically.
        x = latents.astype(mx.float32)
        b, t, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if d != self.config.latent_size:
            raise ValueError(f"Latent dim mismatch: expected {self.config.latent_size}, got {d}")

        x = _linear(x, self.t("in_proj.weight"), mx, self.t("in_proj.bias"))
        shift, scale, gate = self._cond_vectors(timesteps, b)
        # Keep conditioning in float32 too
        shift, scale, gate = shift.astype(mx.float32), scale.astype(mx.float32), gate.astype(mx.float32)

        for i in range(self.config.num_layers):
            h, g = self._lowrank_adaln(
                x,
                prefix=f"blocks.{i}.attention_adaln",
                shift=shift,
                scale=scale,
                gate=gate,
            )
            h = self._joint_attention(
                h,
                layer_idx=i,
                kv_text=kv_text,
                kv_speaker=kv_speaker,
                text_mask=text_mask,
                speaker_mask=speaker_mask,
            )
            x = x + g * h

            h, g = self._lowrank_adaln(
                x,
                prefix=f"blocks.{i}.mlp_adaln",
                shift=shift,
                scale=scale,
                gate=gate,
            )
            h = _swiglu(
                h,
                self.t(f"blocks.{i}.mlp.w1.weight"),
                self.t(f"blocks.{i}.mlp.w2.weight"),
                self.t(f"blocks.{i}.mlp.w3.weight"),
                mx,
            )
            x = x + g * h

        x = _rms_norm(x, self.t("out_norm.weight"), mx, self.config.norm_eps)
        x = _linear(x, self.t("out_proj.weight"), mx, self.t("out_proj.bias"))
        return x

    def forward_step(
        self,
        latents: Any,
        timesteps: Any,
        *,
        text_ids: Any,
        speaker_latents: Any,
        text_mask: Any | None = None,
        speaker_mask: Any | None = None,
    ) -> Any:
        kv_text, text_k_mask = self.get_kv_cache_text(text_ids, text_mask)
        kv_speaker, speaker_k_mask = self.get_kv_cache_speaker(speaker_latents, speaker_mask)
        return self.forward(
            latents,
            timesteps,
            kv_text=kv_text,
            kv_speaker=kv_speaker,
            text_mask=text_k_mask,
            speaker_mask=speaker_k_mask,
        )
