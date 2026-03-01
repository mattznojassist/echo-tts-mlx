"""Phase 2 PyTorch reference for EchoDiT parity checks.

This is an inference-only implementation keyed directly by converted weight names.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from ..config import ModelConfig, load_model_config, resolve_converted_paths

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None


NEG_INF = -1e4


def _require_torch() -> None:
    if torch is None or F is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for TorchEchoDiT.")


def _torch_dtype(name: str):
    _require_torch()
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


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


def _cast_like(t: "torch.Tensor", x: "torch.Tensor") -> "torch.Tensor":
    return t.to(dtype=x.dtype, device=x.device) if (t.dtype != x.dtype or t.device != x.device) else t


def _silu(x: "torch.Tensor") -> "torch.Tensor":
    return x * torch.sigmoid(x)


def _linear(x: "torch.Tensor", weight: "torch.Tensor", bias: "torch.Tensor" | None = None) -> "torch.Tensor":
    return F.linear(x, _cast_like(weight, x), _cast_like(bias, x) if bias is not None else None)


def _rms_norm(x: "torch.Tensor", weight: "torch.Tensor", eps: float) -> "torch.Tensor":
    norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x * norm * _cast_like(weight, x)


def _rms_norm_head(x: "torch.Tensor", weight: "torch.Tensor", eps: float) -> "torch.Tensor":
    # x: (B, H, T, D), weight: (H, D)
    norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    w = _cast_like(weight, x).view(1, weight.shape[0], 1, weight.shape[1])
    return x * norm * w


def _swiglu(x: "torch.Tensor", w1: "torch.Tensor", w2: "torch.Tensor", w3: "torch.Tensor") -> "torch.Tensor":
    return _linear(_silu(_linear(x, w1)) * _linear(x, w3), w2)


def _timestep_embedding(t: "torch.Tensor", dim: int, theta: float = 10000.0) -> "torch.Tensor":
    half = dim // 2
    freqs = 1000.0 * torch.exp(-math.log(theta) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((emb.shape[0], 1), device=t.device, dtype=emb.dtype)], dim=-1)
    return emb


def _build_rope(head_dim: int, length: int, *, device: "torch.device", dtype: "torch.dtype", theta: float = 10000.0) -> tuple["torch.Tensor", "torch.Tensor"]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(length, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)


def _apply_rotary(x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor") -> "torch.Tensor":
    # x: (B, H, T, D)
    t = x.shape[2]
    d = x.shape[3]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos = cos[:t].view(1, 1, t, d // 2)
    sin = sin[:t].view(1, 1, t, d // 2)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack([y1, y2], dim=-1).reshape_as(x)


def _apply_half_rotary(x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor") -> "torch.Tensor":
    h_half = x.shape[1] // 2
    x_rot = _apply_rotary(x[:, :h_half], cos, sin)
    return torch.cat([x_rot, x[:, h_half:]], dim=1)


def _reshape_heads(x: "torch.Tensor", num_heads: int) -> "torch.Tensor":
    b, t, c = x.shape
    d = c // num_heads
    return x.view(b, t, num_heads, d).transpose(1, 2)


def _merge_heads(x: "torch.Tensor") -> "torch.Tensor":
    b, h, t, d = x.shape
    return x.transpose(1, 2).reshape(b, t, h * d)


def _ensure_mask(mask: "torch.Tensor" | None, *, batch: int, length: int, device: "torch.device") -> "torch.Tensor":
    if mask is None:
        return torch.ones((batch, length), dtype=torch.bool, device=device)
    m = mask.to(device=device)
    if m.ndim != 2:
        raise ValueError(f"Mask must be rank-2 (B, T), got {tuple(m.shape)}")
    if int(m.shape[0]) != batch or int(m.shape[1]) != length:
        raise ValueError(f"Mask shape mismatch: expected {(batch, length)}, got {tuple(m.shape)}")
    return m.bool()


class TorchEchoDiT:
    """Inference-only Torch reference with Phase 2 functionality."""

    def __init__(
        self,
        config: ModelConfig,
        state: dict[str, np.ndarray],
        *,
        param_dtype: str = "float16",
        compute_dtype: str = "float32",
        device: str = "cpu",
    ) -> None:
        _require_torch()
        self.config = config
        self.device = torch.device(device)
        self.param_dtype = _torch_dtype(param_dtype)
        self.compute_dtype = _torch_dtype(compute_dtype)

        self.state: dict[str, torch.Tensor] = {}
        for key, arr in state.items():
            t = torch.from_numpy(arr.copy()).to(self.device)
            if t.dtype.is_floating_point:
                t = t.to(self.param_dtype)
            self.state[key] = t

        self.head_dim = self.config.model_size // self.config.num_heads

    @classmethod
    def from_pretrained(
        cls,
        weights_dir: str | Path = "weights/converted",
        *,
        param_dtype: str = "float16",
        compute_dtype: str = "float32",
        device: str = "cpu",
    ) -> "TorchEchoDiT":
        config_path, dit_path = resolve_converted_paths(weights_dir)
        config = load_model_config(config_path)
        if config.model_type != "echo-dit":
            raise ValueError(f"Unsupported model_type in config: {config.model_type}")
        state = _load_dit_state(dit_path, dtype_name=param_dtype)
        return cls(
            config=config,
            state=state,
            param_dtype=param_dtype,
            compute_dtype=compute_dtype,
            device=device,
        )

    def t(self, key: str) -> "torch.Tensor":
        if key not in self.state:
            raise KeyError(f"Missing checkpoint key: {key}")
        return self.state[key]

    def _self_attention(
        self,
        x: "torch.Tensor",
        *,
        prefix: str,
        num_heads: int,
        causal: bool,
        key_mask: "torch.Tensor" | None,
        query_mask: "torch.Tensor" | None,
        half_rotary: bool,
    ) -> "torch.Tensor":
        b, t, _ = x.shape

        q = _reshape_heads(_linear(x, self.t(f"{prefix}.wq.weight")), num_heads)
        k = _reshape_heads(_linear(x, self.t(f"{prefix}.wk.weight")), num_heads)
        v = _reshape_heads(_linear(x, self.t(f"{prefix}.wv.weight")), num_heads)

        q = _rms_norm_head(q, self.t(f"{prefix}.q_norm.weight"), self.config.norm_eps)
        k = _rms_norm_head(k, self.t(f"{prefix}.k_norm.weight"), self.config.norm_eps)

        cos, sin = _build_rope(
            q.shape[-1],
            t,
            device=x.device,
            dtype=x.dtype,
        )
        if half_rotary:
            q = _apply_half_rotary(q, cos, sin)
            k = _apply_half_rotary(k, cos, sin)
        else:
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])

        if causal:
            causal_mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(causal_mask.view(1, 1, t, t), NEG_INF)

        if key_mask is not None:
            scores = scores.masked_fill((~key_mask).view(b, 1, 1, t), NEG_INF)

        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v)
        y = _merge_heads(y)
        y = y * torch.sigmoid(_linear(x, self.t(f"{prefix}.gate.weight")))
        y = _linear(y, self.t(f"{prefix}.wo.weight"))

        if query_mask is not None:
            y = y * query_mask.view(b, t, 1).to(dtype=y.dtype)

        return y

    def _joint_attention(
        self,
        x: "torch.Tensor",
        *,
        layer_idx: int,
        kv_text: list[tuple["torch.Tensor", "torch.Tensor"]] | None,
        kv_speaker: list[tuple["torch.Tensor", "torch.Tensor"]] | None,
        text_mask: "torch.Tensor" | None,
        speaker_mask: "torch.Tensor" | None,
    ) -> "torch.Tensor":
        b, t, _ = x.shape
        prefix = f"blocks.{layer_idx}.attention"

        q = _reshape_heads(_linear(x, self.t(f"{prefix}.wq.weight")), self.config.num_heads)
        k = _reshape_heads(_linear(x, self.t(f"{prefix}.wk.weight")), self.config.num_heads)
        v = _reshape_heads(_linear(x, self.t(f"{prefix}.wv.weight")), self.config.num_heads)

        q = _rms_norm_head(q, self.t(f"{prefix}.q_norm.weight"), self.config.norm_eps)
        k = _rms_norm_head(k, self.t(f"{prefix}.k_norm.weight"), self.config.norm_eps)

        cos, sin = _build_rope(self.head_dim, t, device=x.device, dtype=x.dtype)
        q = _apply_half_rotary(q, cos, sin)
        k = _apply_half_rotary(k, cos, sin)

        keys = [k]
        values = [v]
        spans: list[tuple[str, int]] = [("self", t)]

        if kv_text is not None:
            k_text, v_text = kv_text[layer_idx]
            keys.append(k_text)
            values.append(v_text)
            spans.append(("text", int(k_text.shape[2])))

        if kv_speaker is not None:
            k_s, v_s = kv_speaker[layer_idx]
            keys.append(k_s)
            values.append(v_s)
            spans.append(("speaker", int(k_s.shape[2])))

        k_full = torch.cat(keys, dim=2)
        v_full = torch.cat(values, dim=2)

        scores = torch.matmul(q, k_full.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Self section is non-causal in upstream joint attention.
        self_len = spans[0][1]

        offset = self_len
        for name, length in spans[1:]:
            if name == "text" and text_mask is not None:
                scores[:, :, :, offset : offset + length] = scores[:, :, :, offset : offset + length].masked_fill(
                    (~text_mask).view(b, 1, 1, length),
                    NEG_INF,
                )
            if name == "speaker" and speaker_mask is not None:
                scores[:, :, :, offset : offset + length] = scores[:, :, :, offset : offset + length].masked_fill(
                    (~speaker_mask).view(b, 1, 1, length),
                    NEG_INF,
                )
            offset += length

        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v_full)
        y = _merge_heads(y)
        y = y * torch.sigmoid(_linear(x, self.t(f"{prefix}.gate.weight")))
        y = _linear(y, self.t(f"{prefix}.wo.weight"))
        return y

    def _lowrank_adaln(
        self,
        x: "torch.Tensor",
        *,
        prefix: str,
        shift: "torch.Tensor",
        scale: "torch.Tensor",
        gate: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        def _lr(vec: "torch.Tensor", down: str, up_w: str, up_b: str) -> "torch.Tensor":
            h = _silu(vec)
            h = _linear(h, self.t(down))
            h = _linear(h, self.t(up_w), self.t(up_b))
            return vec + h

        shift = _lr(shift, f"{prefix}.shift_down.weight", f"{prefix}.shift_up.weight", f"{prefix}.shift_up.bias")
        scale = _lr(scale, f"{prefix}.scale_down.weight", f"{prefix}.scale_up.weight", f"{prefix}.scale_up.bias")
        gate = _lr(gate, f"{prefix}.gate_down.weight", f"{prefix}.gate_up.weight", f"{prefix}.gate_up.bias")

        norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.config.norm_eps)
        h = x * norm
        h = h * (1.0 + scale.unsqueeze(1))
        h = h + shift.unsqueeze(1)
        g = torch.tanh(gate).unsqueeze(1)
        return h, g

    def _encoder_block(
        self,
        x: "torch.Tensor",
        *,
        prefix: str,
        num_heads: int,
        causal: bool,
        mask: "torch.Tensor",
    ) -> "torch.Tensor":
        h = _rms_norm(x, self.t(f"{prefix}.attention_norm.weight"), self.config.norm_eps)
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

        h = _rms_norm(x, self.t(f"{prefix}.mlp_norm.weight"), self.config.norm_eps)
        h = _swiglu(
            h,
            self.t(f"{prefix}.mlp.w1.weight"),
            self.t(f"{prefix}.mlp.w2.weight"),
            self.t(f"{prefix}.mlp.w3.weight"),
        )
        h = h * mask.unsqueeze(-1).to(dtype=h.dtype)
        x = x + h
        return x

    def _encode_text(self, text_ids: "torch.Tensor", text_mask: "torch.Tensor" | None) -> tuple["torch.Tensor", "torch.Tensor"]:
        tokens = text_ids.to(device=self.device, dtype=torch.long)
        b, t = int(tokens.shape[0]), int(tokens.shape[1])
        mask = _ensure_mask(text_mask, batch=b, length=t, device=self.device)

        emb = self.t("text_encoder.text_embedding.weight")
        x = F.embedding(tokens, emb)
        x = x.to(dtype=self.compute_dtype)
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)

        for i in range(self.config.text_num_layers):
            x = self._encoder_block(
                x,
                prefix=f"text_encoder.blocks.{i}",
                num_heads=self.config.text_num_heads,
                causal=False,
                mask=mask,
            )

        x = _rms_norm(x, self.t("text_norm.weight"), self.config.norm_eps)
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        return x, mask

    def _patch_speaker_latents(
        self,
        speaker_latents: "torch.Tensor",
        speaker_mask: "torch.Tensor" | None,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        x = speaker_latents.to(device=self.device, dtype=self.compute_dtype)
        b, t, d = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])

        if d == self.config.speaker_patch_size * self.config.latent_size:
            patched_t = int(x.shape[1])
            mask = _ensure_mask(speaker_mask, batch=b, length=patched_t, device=self.device) if speaker_mask is not None else torch.ones((b, patched_t), dtype=torch.bool, device=self.device)
            return x, mask

        if d != self.config.latent_size:
            raise ValueError(
                "speaker_latents last dim must be latent_size (80) or patched dim (320); "
                f"got {d}"
            )

        patch = self.config.speaker_patch_size
        pad = (-t) % patch

        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad, 0, 0))

        patched_t = (t + pad) // patch
        x = x.view(b, patched_t, patch * d)

        if speaker_mask is None:
            mask = torch.ones((b, t), dtype=torch.bool, device=self.device)
        else:
            mask = _ensure_mask(speaker_mask, batch=b, length=t, device=self.device)

        if pad > 0:
            mask = F.pad(mask.to(dtype=torch.int32), (0, pad), value=0).bool()

        mask = mask.view(b, patched_t, patch).any(dim=-1)
        return x, mask

    def _encode_speaker(
        self,
        speaker_latents: "torch.Tensor",
        speaker_mask: "torch.Tensor" | None,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        x, mask = self._patch_speaker_latents(speaker_latents, speaker_mask)

        x = _linear(
            x,
            self.t("speaker_encoder.in_proj.weight"),
            self.t("speaker_encoder.in_proj.bias"),
        )
        x = x / 6.0
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)

        for i in range(self.config.speaker_num_layers):
            x = self._encoder_block(
                x,
                prefix=f"speaker_encoder.blocks.{i}",
                num_heads=self.config.speaker_num_heads,
                causal=True,
                mask=mask,
            )

        x = _rms_norm(x, self.t("speaker_norm.weight"), self.config.norm_eps)
        x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        return x, mask

    def _project_kv(
        self,
        hidden: "torch.Tensor",
        *,
        k_weight: "torch.Tensor",
        v_weight: "torch.Tensor",
        k_norm_weight: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        k = _reshape_heads(_linear(hidden, k_weight), self.config.num_heads)
        k = _rms_norm_head(k, k_norm_weight, self.config.norm_eps)
        v = _reshape_heads(_linear(hidden, v_weight), self.config.num_heads)
        return k, v

    def get_kv_cache_text(
        self,
        text_ids: "torch.Tensor",
        text_mask: "torch.Tensor" | None = None,
    ) -> tuple[list[tuple["torch.Tensor", "torch.Tensor"]], "torch.Tensor"]:
        hidden, mask = self._encode_text(text_ids, text_mask)
        kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(self.config.num_layers):
            kv.append(
                self._project_kv(
                    hidden,
                    k_weight=self.t(f"blocks.{i}.attention.wk_text.weight"),
                    v_weight=self.t(f"blocks.{i}.attention.wv_text.weight"),
                    k_norm_weight=self.t(f"blocks.{i}.attention.k_norm.weight"),
                )
            )
        return kv, mask

    def get_kv_cache_speaker(
        self,
        speaker_latents: "torch.Tensor",
        speaker_mask: "torch.Tensor" | None = None,
    ) -> tuple[list[tuple["torch.Tensor", "torch.Tensor"]], "torch.Tensor"]:
        hidden, mask = self._encode_speaker(speaker_latents, speaker_mask)
        kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i in range(self.config.num_layers):
            kv.append(
                self._project_kv(
                    hidden,
                    k_weight=self.t(f"blocks.{i}.attention.wk_speaker.weight"),
                    v_weight=self.t(f"blocks.{i}.attention.wv_speaker.weight"),
                    k_norm_weight=self.t(f"blocks.{i}.attention.k_norm.weight"),
                )
            )
        return kv, mask

    def _cond_vectors(self, timesteps: "torch.Tensor", batch: int) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        t = timesteps.to(device=self.device, dtype=self.compute_dtype).view(batch)
        h = _timestep_embedding(t, self.config.timestep_embed_size)
        h = h.to(dtype=self.compute_dtype)
        h = _linear(h, self.t("cond_module.0.weight"))
        h = _silu(h)
        h = _linear(h, self.t("cond_module.2.weight"))
        h = _silu(h)
        h = _linear(h, self.t("cond_module.4.weight"))
        return torch.chunk(h, 3, dim=-1)

    def forward(
        self,
        latents: "torch.Tensor",
        timesteps: "torch.Tensor",
        *,
        kv_text: list[tuple["torch.Tensor", "torch.Tensor"]] | None,
        kv_speaker: list[tuple["torch.Tensor", "torch.Tensor"]] | None,
        text_mask: "torch.Tensor" | None,
        speaker_mask: "torch.Tensor" | None,
    ) -> "torch.Tensor":
        x = latents.to(device=self.device, dtype=self.compute_dtype)
        b, _, d = x.shape
        if d != self.config.latent_size:
            raise ValueError(f"Latent dim mismatch: expected {self.config.latent_size}, got {d}")

        x = _linear(x, self.t("in_proj.weight"), self.t("in_proj.bias"))
        shift, scale, gate = self._cond_vectors(timesteps, b)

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
            )
            x = x + g * h

        x = _rms_norm(x, self.t("out_norm.weight"), self.config.norm_eps)
        x = _linear(x, self.t("out_proj.weight"), self.t("out_proj.bias"))
        return x

    def forward_step(
        self,
        latents: "torch.Tensor",
        timesteps: "torch.Tensor",
        *,
        text_ids: "torch.Tensor",
        speaker_latents: "torch.Tensor",
        text_mask: "torch.Tensor" | None = None,
        speaker_mask: "torch.Tensor" | None = None,
    ) -> "torch.Tensor":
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
