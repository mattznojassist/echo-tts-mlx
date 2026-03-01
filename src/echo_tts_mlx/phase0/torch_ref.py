"""PyTorch reference implementation for the Fish S1-DAC Phase 0 spike.

This is intentionally inference-only and keyed directly from the folded
checkpoint state dict to keep Phase 0 experimentation explicit.
"""

from __future__ import annotations

import math
from typing import Optional

from .common import to_torch_state

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - handled at runtime in CLI
    torch = None
    F = None


def _require_torch() -> None:
    if torch is None or F is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for the Phase 0 torch reference path.")


def _snake(x: "torch.Tensor", alpha: "torch.Tensor") -> "torch.Tensor":
    return x + (1.0 / (alpha + 1e-9)) * torch.sin(alpha * x).pow(2)


def _rms_norm(x: "torch.Tensor", weight: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return x * norm * weight


def _swiglu(x: "torch.Tensor", w1: "torch.Tensor", w2: "torch.Tensor", w3: "torch.Tensor") -> "torch.Tensor":
    return F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)


def _precompute_freqs(head_dim: int, length: int, theta: float, device: "torch.device", dtype: "torch.dtype") -> tuple["torch.Tensor", "torch.Tensor"]:
    # Mirrors fish-speech `precompute_freqs_cis` but returns real-valued cos/sin tables.
    freqs = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)[: head_dim // 2]
            / head_dim
        )
    )
    t = torch.arange(length, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)


def _apply_rotary(x: "torch.Tensor", cos: "torch.Tensor", sin: "torch.Tensor") -> "torch.Tensor":
    # x: (B, T, H, D)
    b, t, h, d = x.shape
    x_ = x.reshape(b, t, h, d // 2, 2)
    x_r = x_[..., 0]
    x_i = x_[..., 1]
    cos = cos[:t].view(1, t, 1, d // 2)
    sin = sin[:t].view(1, t, 1, d // 2)
    y_r = x_r * cos - x_i * sin
    y_i = x_r * sin + x_i * cos
    return torch.stack((y_r, y_i), dim=-1).reshape_as(x)


def _causal_mask(length: int, window_size: Optional[int], device: "torch.device") -> "torch.Tensor":
    mask = torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1)
    if window_size is not None:
        window = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=device),
            diagonal=-window_size,
        )
        mask = mask | (~window)
    return mask


class TorchFishS1DAC:
    """Inference-only Fish S1-DAC model backed by folded checkpoint tensors."""

    def __init__(self, np_state: dict[str, object], device: str = "cpu") -> None:
        _require_torch()
        self.device = torch.device(device)
        state = to_torch_state(np_state)
        self.state: dict[str, torch.Tensor] = {}
        for key, tensor in state.items():
            if tensor.dtype == torch.bool:
                self.state[key] = tensor.to(self.device)
            else:
                self.state[key] = tensor.to(self.device, dtype=torch.float32)

        self.n_head = 16
        self.window_size = 128

    def t(self, key: str) -> "torch.Tensor":
        if key not in self.state:
            raise KeyError(f"Missing checkpoint key: {key}")
        return self.state[key]

    def _causal_conv1d(
        self,
        x: "torch.Tensor",
        weight: "torch.Tensor",
        bias: Optional["torch.Tensor"] = None,
        *,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
    ) -> "torch.Tensor":
        kernel_size = weight.shape[-1]
        effective_kernel = (kernel_size - 1) * dilation + 1
        # Upstream CausalConvNet: pad = effective_kernel - stride (left causal pad)
        # plus extra right-padding so striding evenly covers the input length.
        pad_left = effective_kernel - stride
        length = x.shape[-1]
        n_frames = (length - effective_kernel + pad_left) / stride + 1
        ideal_length = (math.ceil(n_frames) - 1) * stride + (effective_kernel - pad_left)
        extra_right = int(ideal_length - length)
        x = F.pad(x, (pad_left, max(extra_right, 0)))
        return F.conv1d(x, weight, bias=bias, stride=stride, padding=0, dilation=dilation, groups=groups)

    def _causal_conv_transpose1d(
        self,
        x: "torch.Tensor",
        weight: "torch.Tensor",
        bias: Optional["torch.Tensor"] = None,
        *,
        stride: int,
        dilation: int = 1,
    ) -> "torch.Tensor":
        # Match upstream CausalTransConvNet: plain conv_transpose then trim
        kernel_size = weight.shape[-1]
        y = F.conv_transpose1d(x, weight, bias=bias, stride=stride, dilation=dilation)
        # Trim for causality: remove (kernel_size - stride) samples
        pad = kernel_size - stride
        padding_right = math.ceil(pad)
        padding_left = pad - padding_right
        if padding_left > 0 or padding_right > 0:
            end = y.shape[-1] - padding_right if padding_right > 0 else y.shape[-1]
            y = y[..., padding_left:end]
        return y

    def _transformer_attention(
        self,
        x: "torch.Tensor",
        prefix: str,
        *,
        window_size: Optional[int],
    ) -> "torch.Tensor":
        # x: (B, T, C)
        b, t, c = x.shape
        h = self.n_head
        d = c // h

        qkv = F.linear(x, self.t(f"{prefix}.wqkv.weight"))
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.view(b, t, h, d)
        k = k.view(b, t, h, d)
        v = v.view(b, t, h, d)

        cos, sin = _precompute_freqs(d, t, theta=10000.0, device=x.device, dtype=x.dtype)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)

        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
        mask = _causal_mask(t, window_size=window_size, device=x.device)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        return F.linear(y, self.t(f"{prefix}.wo.weight"))

    def _transformer_core(
        self,
        x: "torch.Tensor",
        prefix: str,
        *,
        n_layers: int,
        window_size: Optional[int],
    ) -> "torch.Tensor":
        # x: (B, T, C)
        for i in range(n_layers):
            lprefix = f"{prefix}.layers.{i}"

            h = _rms_norm(x, self.t(f"{lprefix}.attention_norm.weight"))
            h = self._transformer_attention(h, f"{lprefix}.attention", window_size=window_size)
            h = h * self.t(f"{lprefix}.attention_layer_scale.gamma")
            x = x + h

            h = _rms_norm(x, self.t(f"{lprefix}.ffn_norm.weight"))
            h = _swiglu(
                h,
                self.t(f"{lprefix}.feed_forward.w1.weight"),
                self.t(f"{lprefix}.feed_forward.w2.weight"),
                self.t(f"{lprefix}.feed_forward.w3.weight"),
            )
            h = h * self.t(f"{lprefix}.ffn_layer_scale.gamma")
            x = x + h

        return _rms_norm(x, self.t(f"{prefix}.norm.weight"))

    def _window_transformer(
        self,
        x: "torch.Tensor",
        prefix: str,
        *,
        n_layers: int,
        window_size: int,
    ) -> "torch.Tensor":
        # x: (B, C, T)
        x = x.transpose(1, 2)
        t = x.shape[1]
        chunks: list[torch.Tensor] = []
        for start in range(0, t, window_size):
            seg = x[:, start : start + window_size, :]
            chunks.append(self._transformer_core(seg, prefix, n_layers=n_layers, window_size=window_size))
        x = torch.cat(chunks, dim=1)
        return x.transpose(1, 2)

    def _residual_unit(self, x: "torch.Tensor", prefix: str, *, dilation: int) -> "torch.Tensor":
        y = _snake(x, self.t(f"{prefix}.block.0.alpha"))
        y = self._causal_conv1d(
            y,
            self.t(f"{prefix}.block.1.conv.weight"),
            self.t(f"{prefix}.block.1.conv.bias"),
            dilation=dilation,
        )
        y = _snake(y, self.t(f"{prefix}.block.2.alpha"))
        y = self._causal_conv1d(
            y,
            self.t(f"{prefix}.block.3.conv.weight"),
            self.t(f"{prefix}.block.3.conv.bias"),
            dilation=1,
        )
        return x + y

    def _encoder_block(self, x: "torch.Tensor", prefix: str, *, stride: int, n_t_layers: int) -> "torch.Tensor":
        x = self._residual_unit(x, f"{prefix}.block.0", dilation=1)
        x = self._residual_unit(x, f"{prefix}.block.1", dilation=3)
        x = self._residual_unit(x, f"{prefix}.block.2", dilation=9)
        x = _snake(x, self.t(f"{prefix}.block.3.alpha"))
        x = self._causal_conv1d(
            x,
            self.t(f"{prefix}.block.4.conv.weight"),
            self.t(f"{prefix}.block.4.conv.bias"),
            stride=stride,
        )
        if n_t_layers > 0:
            x = self._transformer_core(
                x.transpose(1, 2),
                f"{prefix}.block.5",
                n_layers=n_t_layers,
                window_size=None,
            ).transpose(1, 2)
        return x

    def _decoder_block(self, x: "torch.Tensor", prefix: str, *, stride: int, n_t_layers: int) -> "torch.Tensor":
        x = _snake(x, self.t(f"{prefix}.block.0.alpha"))
        x = self._causal_conv_transpose1d(
            x,
            self.t(f"{prefix}.block.1.conv.weight"),
            self.t(f"{prefix}.block.1.conv.bias"),
            stride=stride,
        )
        x = self._residual_unit(x, f"{prefix}.block.2", dilation=1)
        x = self._residual_unit(x, f"{prefix}.block.3", dilation=3)
        x = self._residual_unit(x, f"{prefix}.block.4", dilation=9)
        if n_t_layers > 0:
            x = self._transformer_core(
                x.transpose(1, 2),
                f"{prefix}.block.5",
                n_layers=n_t_layers,
                window_size=None,
            ).transpose(1, 2)
        return x

    def _convnext_block(self, x: "torch.Tensor", prefix: str) -> "torch.Tensor":
        residual = x
        dw_w = self.t(f"{prefix}.dwconv.conv.weight")
        dw_b = self.t(f"{prefix}.dwconv.conv.bias")
        x = self._causal_conv1d(x, dw_w, dw_b, groups=dw_w.shape[0])

        x = x.transpose(1, 2)
        x = F.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=self.t(f"{prefix}.norm.weight"),
            bias=self.t(f"{prefix}.norm.bias"),
            eps=1e-6,
        )
        x = F.linear(x, self.t(f"{prefix}.pwconv1.weight"), self.t(f"{prefix}.pwconv1.bias"))
        x = F.gelu(x, approximate="tanh")
        x = F.linear(x, self.t(f"{prefix}.pwconv2.weight"), self.t(f"{prefix}.pwconv2.bias"))
        x = x.transpose(1, 2)

        gamma = self.t(f"{prefix}.gamma").view(1, -1, 1)
        return residual + gamma * x

    def _vector_quantize(self, z: "torch.Tensor", prefix: str) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        in_w = self.t(f"{prefix}.in_proj.weight")
        in_b = self.t(f"{prefix}.in_proj.bias")
        out_w = self.t(f"{prefix}.out_proj.weight")
        out_b = self.t(f"{prefix}.out_proj.bias")
        codebook = self.t(f"{prefix}.codebook.weight")

        z_e = F.conv1d(z, in_w, in_b)

        b, d, t = z_e.shape
        flat = z_e.transpose(1, 2).reshape(-1, d)

        distances = (
            (flat * flat).sum(dim=1, keepdim=True)
            - 2.0 * flat @ codebook.t()
            + (codebook * codebook).sum(dim=1)
        )
        indices = torch.argmin(distances, dim=1).view(b, t)

        z_q = F.embedding(indices, codebook).transpose(1, 2)
        z_q = F.conv1d(z_q, out_w, out_b)
        return z_q, indices, z_e

    def _residual_vq(
        self,
        z: "torch.Tensor",
        n_quantizers: Optional[int],
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        total_q = 10
        if n_quantizers is None:
            n_quantizers = total_q
        if n_quantizers < 1 or n_quantizers > total_q:
            raise ValueError(f"n_quantizers must be in [1, {total_q}], got {n_quantizers}")

        z_q_sem, idx_sem, lat_sem = self._vector_quantize(
            z,
            "quantizer.semantic_quantizer.quantizers.0",
        )

        codes = [idx_sem.unsqueeze(0)]
        latents = [lat_sem]

        residual = z - z_q_sem
        z_q = z_q_sem

        for i in range(n_quantizers - 1):
            z_q_i, idx_i, lat_i = self._vector_quantize(residual, f"quantizer.quantizer.quantizers.{i}")
            residual = residual - z_q_i
            z_q = z_q + z_q_i
            codes.append(idx_i.unsqueeze(0))
            latents.append(lat_i)

        codes_stacked = torch.cat(codes, dim=0)
        latents_stacked = torch.cat(latents, dim=1)
        return z_q, codes_stacked, latents_stacked

    def encode_zq(
        self,
        audio: "torch.Tensor",
        n_quantizers: Optional[int] = None,
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Encode waveform into quantized downsampled latent frames.

        Args:
            audio: shape (B, 1, samples)
            n_quantizers: optional number of active codebooks (1..10)

        Returns:
            z_q: quantized latents (B, 1024, T)
            codes: code indices (n_quantizers, B, T)
            latents: projected latents concatenated across codebooks (B, 8*n_quantizers, T)
        """
        if audio.ndim != 3 or audio.shape[1] != 1:
            raise ValueError(f"audio must have shape (B, 1, samples), got {tuple(audio.shape)}")

        x = audio.to(self.device, dtype=torch.float32)

        # Encoder
        x = self._causal_conv1d(x, self.t("encoder.block.0.conv.weight"), self.t("encoder.block.0.conv.bias"))
        x = self._encoder_block(x, "encoder.block.1", stride=2, n_t_layers=0)
        x = self._encoder_block(x, "encoder.block.2", stride=4, n_t_layers=0)
        x = self._encoder_block(x, "encoder.block.3", stride=8, n_t_layers=0)
        x = self._encoder_block(x, "encoder.block.4", stride=8, n_t_layers=4)
        x = _snake(x, self.t("encoder.block.5.alpha"))
        x = self._causal_conv1d(x, self.t("encoder.block.6.conv.weight"), self.t("encoder.block.6.conv.bias"))

        # Quantizer pre path (downsample factor 4, then windowed transformer)
        x = self._causal_conv1d(
            x,
            self.t("quantizer.downsample.0.0.conv.weight"),
            self.t("quantizer.downsample.0.0.conv.bias"),
            stride=2,
        )
        x = self._convnext_block(x, "quantizer.downsample.0.1")
        x = self._causal_conv1d(
            x,
            self.t("quantizer.downsample.1.0.conv.weight"),
            self.t("quantizer.downsample.1.0.conv.bias"),
            stride=2,
        )
        x = self._convnext_block(x, "quantizer.downsample.1.1")
        x = self._window_transformer(x, "quantizer.pre_module", n_layers=8, window_size=self.window_size)

        z_q, codes, latents = self._residual_vq(x, n_quantizers=n_quantizers)
        return z_q, codes, latents

    def decode_zq(self, z_q: "torch.Tensor") -> "torch.Tensor":
        """Decode quantized latent frames back to waveform.

        Args:
            z_q: shape (B, 1024, T)

        Returns:
            waveform: shape (B, 1, samples)
        """
        if z_q.ndim != 3 or z_q.shape[1] != 1024:
            raise ValueError(f"z_q must have shape (B, 1024, T), got {tuple(z_q.shape)}")

        x = z_q.to(self.device, dtype=torch.float32)

        # Quantizer post path
        x = self._window_transformer(x, "quantizer.post_module", n_layers=8, window_size=self.window_size)

        x = self._causal_conv_transpose1d(
            x,
            self.t("quantizer.upsample.0.0.conv.weight"),
            self.t("quantizer.upsample.0.0.conv.bias"),
            stride=2,
        )
        x = self._convnext_block(x, "quantizer.upsample.0.1")
        x = self._causal_conv_transpose1d(
            x,
            self.t("quantizer.upsample.1.0.conv.weight"),
            self.t("quantizer.upsample.1.0.conv.bias"),
            stride=2,
        )
        x = self._convnext_block(x, "quantizer.upsample.1.1")

        # Decoder
        x = self._causal_conv1d(x, self.t("decoder.model.0.conv.weight"), self.t("decoder.model.0.conv.bias"))
        x = self._decoder_block(x, "decoder.model.1", stride=8, n_t_layers=0)
        x = self._decoder_block(x, "decoder.model.2", stride=8, n_t_layers=0)
        x = self._decoder_block(x, "decoder.model.3", stride=4, n_t_layers=0)
        x = self._decoder_block(x, "decoder.model.4", stride=2, n_t_layers=0)
        x = _snake(x, self.t("decoder.model.5.alpha"))
        x = self._causal_conv1d(x, self.t("decoder.model.6.conv.weight"), self.t("decoder.model.6.conv.bias"))
        return torch.tanh(x)
