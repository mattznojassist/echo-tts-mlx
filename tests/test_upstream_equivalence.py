from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from echo_tts_mlx.config import ModelConfig


HAS_TORCH = importlib.util.find_spec("torch") is not None


if HAS_TORCH:
    import torch
    import torch.nn.functional as F
    from echo_tts_mlx.phase2.torch_ref import TorchEchoDiT, _timestep_embedding


def _build_config(
    *,
    model_size: int = 4,
    num_heads: int = 2,
    num_layers: int = 1,
    text_model_size: int | None = None,
    speaker_model_size: int | None = None,
    adaln_rank: int = 2,
) -> ModelConfig:
    text_model_size = model_size if text_model_size is None else text_model_size
    speaker_model_size = model_size if speaker_model_size is None else speaker_model_size
    return ModelConfig(
        model_type="echo-dit",
        latent_size=model_size,
        model_size=model_size,
        num_layers=num_layers,
        num_heads=num_heads,
        intermediate_size=model_size * 2,
        norm_eps=1e-5,
        text_vocab_size=256,
        text_model_size=text_model_size,
        text_num_layers=1,
        text_num_heads=num_heads,
        text_intermediate_size=text_model_size * 2,
        speaker_patch_size=4,
        speaker_model_size=speaker_model_size,
        speaker_num_layers=1,
        speaker_num_heads=num_heads,
        speaker_intermediate_size=speaker_model_size * 2,
        timestep_embed_size=8,
        adaln_rank=adaln_rank,
        sample_rate=44100,
        ae_downsample_factor=2048,
        max_latent_length=640,
        max_text_length=768,
        max_speaker_latent_length=6400,
        pca_latent_dim=1024,
    )


def _build_model(
    state: dict[str, np.ndarray],
    *,
    model_size: int = 4,
    num_heads: int = 2,
    num_layers: int = 1,
    text_model_size: int | None = None,
    speaker_model_size: int | None = None,
    adaln_rank: int = 2,
) -> "TorchEchoDiT":
    cfg = _build_config(
        model_size=model_size,
        num_heads=num_heads,
        num_layers=num_layers,
        text_model_size=text_model_size,
        speaker_model_size=speaker_model_size,
        adaln_rank=adaln_rank,
    )
    return TorchEchoDiT(
        cfg,
        state,
        param_dtype="float32",
        compute_dtype="float32",
        device="cpu",
    )


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_upstream_timestep_embedding_uses_1000_frequency_scale() -> None:
    t = torch.tensor([0.37], dtype=torch.float32)
    dim = 8

    got = _timestep_embedding(t, dim)

    half = dim // 2
    freqs = 1000.0 * torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    expected = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    assert torch.allclose(got, expected, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_upstream_lowrank_adaln_silu_precedes_down_projection() -> None:
    prefix = "tmp.adaln"
    state = {
        f"{prefix}.shift_down.weight": np.array([[0.2, -0.3, 0.1, 0.4], [0.5, 0.1, -0.2, 0.3]], dtype=np.float32),
        f"{prefix}.shift_up.weight": np.array([[0.4, -0.1], [0.2, 0.3], [-0.5, 0.7], [0.6, -0.2]], dtype=np.float32),
        f"{prefix}.shift_up.bias": np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32),
        f"{prefix}.scale_down.weight": np.array([[0.1, -0.4, 0.2, 0.3], [0.6, 0.2, -0.1, 0.5]], dtype=np.float32),
        f"{prefix}.scale_up.weight": np.array([[-0.2, 0.4], [0.7, -0.3], [0.1, 0.2], [-0.6, 0.5]], dtype=np.float32),
        f"{prefix}.scale_up.bias": np.array([-0.1, 0.2, -0.3, 0.4], dtype=np.float32),
        f"{prefix}.gate_down.weight": np.array([[0.3, 0.2, -0.4, 0.1], [-0.5, 0.6, 0.2, -0.3]], dtype=np.float32),
        f"{prefix}.gate_up.weight": np.array([[0.2, -0.6], [0.5, 0.1], [-0.4, 0.3], [0.7, -0.2]], dtype=np.float32),
        f"{prefix}.gate_up.bias": np.array([0.05, -0.15, 0.25, -0.35], dtype=np.float32),
    }
    model = _build_model(state, model_size=4, num_heads=2, adaln_rank=2)

    x = torch.tensor(
        [[[0.5, -0.25, 0.75, -1.0], [1.25, -0.5, 0.125, 0.875]]],
        dtype=torch.float32,
    )
    shift = torch.tensor([[0.1, 0.2, -0.3, 0.4]], dtype=torch.float32)
    scale = torch.tensor([[-0.4, 0.3, 0.2, -0.1]], dtype=torch.float32)
    gate = torch.tensor([[0.25, -0.5, 0.75, -1.0]], dtype=torch.float32)

    got_h, got_g = model._lowrank_adaln(x, prefix=prefix, shift=shift, scale=scale, gate=gate)

    def _upstream_lr(vec: "torch.Tensor", down_key: str, up_w_key: str, up_b_key: str) -> "torch.Tensor":
        h = F.silu(vec)
        h = F.linear(h, model.t(down_key))
        h = F.linear(h, model.t(up_w_key), model.t(up_b_key))
        return vec + h

    shift_u = _upstream_lr(
        shift,
        f"{prefix}.shift_down.weight",
        f"{prefix}.shift_up.weight",
        f"{prefix}.shift_up.bias",
    )
    scale_u = _upstream_lr(
        scale,
        f"{prefix}.scale_down.weight",
        f"{prefix}.scale_up.weight",
        f"{prefix}.scale_up.bias",
    )
    gate_u = _upstream_lr(
        gate,
        f"{prefix}.gate_down.weight",
        f"{prefix}.gate_up.weight",
        f"{prefix}.gate_up.bias",
    )

    norm = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + model.config.norm_eps)
    expected_h = x * norm
    expected_h = expected_h * (1.0 + scale_u.unsqueeze(1))
    expected_h = expected_h + shift_u.unsqueeze(1)
    expected_g = torch.tanh(gate_u).unsqueeze(1)

    assert torch.allclose(got_h, expected_h, atol=1e-6)
    assert torch.allclose(got_g, expected_g, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_upstream_self_attention_gates_before_output_projection() -> None:
    state = {
        "attn.wq.weight": np.zeros((2, 2), dtype=np.float32),
        "attn.wk.weight": np.zeros((2, 2), dtype=np.float32),
        "attn.wv.weight": np.eye(2, dtype=np.float32),
        "attn.wo.weight": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "attn.gate.weight": np.eye(2, dtype=np.float32),
        "attn.q_norm.weight": np.ones((1, 2), dtype=np.float32),
        "attn.k_norm.weight": np.ones((1, 2), dtype=np.float32),
    }
    model = _build_model(state, model_size=2, num_heads=1, num_layers=1, adaln_rank=1)

    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32)
    got = model._self_attention(
        x,
        prefix="attn",
        num_heads=1,
        causal=False,
        key_mask=None,
        query_mask=None,
        half_rotary=False,
    )

    y_pre = x.mean(dim=1, keepdim=True).repeat(1, x.shape[1], 1)
    gate = torch.sigmoid(F.linear(x, model.t("attn.gate.weight")))
    expected = F.linear(y_pre * gate, model.t("attn.wo.weight"))

    assert torch.allclose(got, expected, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_upstream_kv_cache_text_keys_apply_k_norm() -> None:
    state = {
        "blocks.0.attention.wk_text.weight": np.array(
            [[1.0, 0.2, 0.0, -0.1], [0.3, 2.0, 0.1, 0.0], [0.0, -0.4, 1.5, 0.2], [0.1, 0.0, 0.3, 1.2]],
            dtype=np.float32,
        ),
        "blocks.0.attention.wv_text.weight": np.eye(4, dtype=np.float32),
        "blocks.0.attention.k_norm.weight": np.array([[1.0, 1.5], [0.5, 2.0]], dtype=np.float32),
    }
    model = _build_model(state, model_size=4, num_heads=2, num_layers=1, text_model_size=4, speaker_model_size=4, adaln_rank=2)

    hidden = torch.tensor(
        [[[1.0, -1.0, 0.5, 0.25], [0.2, 0.3, -0.4, 0.9], [1.5, -0.2, 0.1, -0.7]]],
        dtype=torch.float32,
    )
    mask = torch.ones((1, hidden.shape[1]), dtype=torch.bool)
    model._encode_text = lambda _text_ids, _text_mask: (hidden, mask)

    kv, _ = model.get_kv_cache_text(torch.zeros((1, 1), dtype=torch.long), None)
    k, _ = kv[0]

    projected = F.linear(hidden, model.t("blocks.0.attention.wk_text.weight"))
    reshaped = projected.view(1, hidden.shape[1], 2, 2).transpose(1, 2)
    norm = torch.rsqrt(torch.mean(reshaped * reshaped, dim=-1, keepdim=True) + model.config.norm_eps)
    expected = reshaped * norm * model.t("blocks.0.attention.k_norm.weight").view(1, 2, 1, 2)

    assert torch.allclose(k, expected, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_upstream_joint_attention_self_segment_is_non_causal() -> None:
    state = {
        "blocks.0.attention.wq.weight": np.zeros((4, 4), dtype=np.float32),
        "blocks.0.attention.wk.weight": np.zeros((4, 4), dtype=np.float32),
        "blocks.0.attention.wv.weight": np.eye(4, dtype=np.float32),
        "blocks.0.attention.wo.weight": np.eye(4, dtype=np.float32),
        "blocks.0.attention.gate.weight": np.zeros((4, 4), dtype=np.float32),
        "blocks.0.attention.q_norm.weight": np.ones((2, 2), dtype=np.float32),
        "blocks.0.attention.k_norm.weight": np.ones((2, 2), dtype=np.float32),
    }
    model = _build_model(state, model_size=4, num_heads=2, num_layers=1, adaln_rank=2)

    x = torch.tensor(
        [[[1.0, 10.0, -2.0, 5.0], [3.0, 30.0, 4.0, -7.0]]],
        dtype=torch.float32,
    )
    got = model._joint_attention(
        x,
        layer_idx=0,
        kv_text=None,
        kv_speaker=None,
        text_mask=None,
        speaker_mask=None,
    )

    y_pre = x.mean(dim=1, keepdim=True).repeat(1, x.shape[1], 1)
    expected = y_pre * 0.5  # sigmoid(0) gate with identity wo

    assert torch.allclose(got, expected, atol=1e-6)
