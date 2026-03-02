from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


WEIGHTS_DIR = Path("weights/converted")
DIT_PATH = WEIGHTS_DIR / "dit_weights.safetensors"
CONFIG_PATH = WEIGHTS_DIR / "config.json"

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _mlx_runtime_available() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    proc = subprocess.run(
        [sys.executable, "-c", "import mlx.core as mx; _ = mx.array([0], dtype=mx.float16)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


HAS_MLX = _mlx_runtime_available()


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DIT_PATH.exists(), reason="converted DiT weights not present")
def test_phase2_config_loads_from_converted_weights() -> None:
    from echo_tts_mlx.config import load_model_config

    cfg = load_model_config(WEIGHTS_DIR)
    assert cfg.model_type == "echo-dit"
    assert cfg.num_layers == 24
    assert cfg.num_heads == 16
    assert cfg.latent_size == 80


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DIT_PATH.exists(), reason="converted DiT weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_phase2_torch_forward_step_smoke() -> None:
    import torch

    from echo_tts_mlx.phase2.torch_ref import TorchEchoDiT

    model = TorchEchoDiT.from_pretrained(
        WEIGHTS_DIR,
        param_dtype="float16",
        compute_dtype="float32",
        device="cpu",
    )

    text_ids = torch.tensor([[0, 91, 83, 49, 93, 32, 72, 105]], dtype=torch.long)
    text_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)

    # 8 latent frames -> patch size 4 -> 2 speaker tokens.
    speaker_latents = torch.linspace(-0.75, 0.75, steps=1 * 8 * 80, dtype=torch.float32).view(1, 8, 80)
    speaker_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)

    latents = torch.linspace(-1.0, 1.0, steps=1 * 3 * 80, dtype=torch.float32).view(1, 3, 80)
    timesteps = torch.tensor([0.37], dtype=torch.float32)

    kv_text, text_k_mask = model.get_kv_cache_text(text_ids, text_mask)
    kv_speaker, speaker_k_mask = model.get_kv_cache_speaker(speaker_latents, speaker_mask)

    assert len(kv_text) == model.config.num_layers
    assert len(kv_speaker) == model.config.num_layers

    k_text_0, v_text_0 = kv_text[0]
    assert tuple(k_text_0.shape) == (1, model.config.num_heads, text_ids.shape[1], model.head_dim)
    assert tuple(v_text_0.shape) == (1, model.config.num_heads, text_ids.shape[1], model.head_dim)

    assert tuple(speaker_k_mask.shape) == (1, 2)

    out = model.forward(
        latents,
        timesteps,
        kv_text=kv_text,
        kv_speaker=kv_speaker,
        text_mask=text_k_mask,
        speaker_mask=speaker_k_mask,
    )

    assert tuple(out.shape) == tuple(latents.shape)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DIT_PATH.exists(), reason="converted DiT weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.skipif(not HAS_MLX, reason="mlx not installed or runtime unavailable")
def test_phase2_torch_vs_mlx_single_step_parity() -> None:
    import torch
    import mlx.core as mx

    from echo_tts_mlx.model import MlxEchoDiT
    from echo_tts_mlx.phase2.torch_ref import TorchEchoDiT

    text_ids_np = np.array([[0, 91, 83, 49, 93, 32, 72, 105]], dtype=np.int32)
    text_mask_np = np.array([[1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.bool_)

    speaker_latents_np = np.linspace(-0.75, 0.75, num=1 * 8 * 80, dtype=np.float32).reshape(1, 8, 80)
    speaker_mask_np = np.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=np.bool_)

    latents_np = np.linspace(-1.0, 1.0, num=1 * 3 * 80, dtype=np.float32).reshape(1, 3, 80)
    timesteps_np = np.array([0.37], dtype=np.float32)

    torch_model = TorchEchoDiT.from_pretrained(
        WEIGHTS_DIR,
        param_dtype="float16",
        compute_dtype="float32",
        device="cpu",
    )
    mlx_model = MlxEchoDiT.from_pretrained(WEIGHTS_DIR, dtype="float16")

    with torch.no_grad():
        torch_out = torch_model.forward_step(
            latents=torch.from_numpy(latents_np),
            timesteps=torch.from_numpy(timesteps_np),
            text_ids=torch.from_numpy(text_ids_np).long(),
            speaker_latents=torch.from_numpy(speaker_latents_np),
            text_mask=torch.from_numpy(text_mask_np),
            speaker_mask=torch.from_numpy(speaker_mask_np),
        ).cpu().numpy()

    mlx_out = mlx_model.forward_step(
        latents=latents_np,
        timesteps=timesteps_np,
        text_ids=text_ids_np,
        speaker_latents=speaker_latents_np,
        text_mask=text_mask_np,
        speaker_mask=speaker_mask_np,
    )
    mx.eval(mlx_out)
    mlx_out_np = np.asarray(mlx_out).astype(np.float32)

    max_abs = float(np.max(np.abs(torch_out - mlx_out_np)))
    rmse = float(np.sqrt(np.mean((torch_out - mlx_out_np) ** 2)))

    # fp16 weights × 24 transformer layers accumulate small diffs; 0.02 is acceptable
    assert max_abs <= 2e-2, f"max_abs={max_abs:.6f}, rmse={rmse:.6f}"
    assert rmse <= 5e-3, f"rmse={rmse:.6f} exceeds threshold"
