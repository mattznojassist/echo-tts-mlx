from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


WEIGHTS_DIR = Path("weights/converted")
CONFIG_PATH = WEIGHTS_DIR / "config.json"
DAC_PATH = WEIGHTS_DIR / "dac_weights.safetensors"

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _mlx_runtime_available() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    proc = subprocess.run(
        [sys.executable, "-c", "import mlx.core as mx; _ = mx.array([0], dtype=mx.float32)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


HAS_MLX = _mlx_runtime_available()


def _known_waveform(samples: int = 16_384, sample_rate: int = 44_100) -> np.ndarray:
    """Deterministic harmonic fixture used for round-trip quality testing."""
    t = np.arange(samples, dtype=np.float32) / np.float32(sample_rate)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t))
    x = env * (
        0.6 * np.sin(2.0 * np.pi * 130.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 260.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 390.0 * t)
    )
    x = np.tanh(x).astype(np.float32)
    return x.reshape(1, 1, samples)


def _best_aligned_metrics(reference: np.ndarray, candidate: np.ndarray, max_lag: int = 64) -> tuple[float, float, int]:
    ref = np.asarray(reference, dtype=np.float32).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float32).reshape(-1)
    best_snr = float("-inf")
    best_corr = float("-inf")
    best_lag = 0

    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            ref_seg = ref[lag:]
            cand_seg = cand[: len(ref_seg)]
        else:
            cand_seg = cand[-lag:]
            ref_seg = ref[: len(cand_seg)]

        n = min(len(ref_seg), len(cand_seg))
        if n < 32:
            continue

        ref_seg = ref_seg[:n]
        cand_seg = cand_seg[:n]

        err = ref_seg - cand_seg
        num = float(np.sum(ref_seg * ref_seg) + 1e-12)
        den = float(np.sum(err * err) + 1e-12)
        snr = 10.0 * np.log10(num / den)
        corr = float(np.corrcoef(ref_seg, cand_seg)[0, 1])

        if snr > best_snr:
            best_snr = float(snr)
            best_corr = corr
            best_lag = lag

    return best_snr, best_corr, best_lag


def test_phase3_dac_float32_only_policy() -> None:
    from echo_tts_mlx.autoencoder import MlxFishS1DAC

    with pytest.raises(ValueError):
        MlxFishS1DAC.from_pretrained(WEIGHTS_DIR, dtype="float16")


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DAC_PATH.exists(), reason="converted DAC weights not present")
def test_phase3_resolve_converted_dac_paths() -> None:
    from echo_tts_mlx.autoencoder import resolve_converted_dac_paths

    config_path, dac_path = resolve_converted_dac_paths(WEIGHTS_DIR)
    assert config_path == CONFIG_PATH
    assert dac_path == DAC_PATH


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DAC_PATH.exists(), reason="converted DAC weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_phase3_torch_encode_decode_smoke() -> None:
    import torch

    from echo_tts_mlx.phase3.torch_ref import TorchFishS1DAC

    model = TorchFishS1DAC.from_pretrained(WEIGHTS_DIR, device="cpu")
    audio_np = _known_waveform(samples=4096)
    audio = torch.from_numpy(audio_np)

    with torch.no_grad():
        z_q, codes, latents = model.encode_zq(audio)
        recon = model.decode_zq(z_q)

    assert tuple(z_q.shape) == (1, 1024, 2)
    assert tuple(codes.shape) == (10, 1, 2)
    assert tuple(latents.shape) == (1, 80, 2)
    assert tuple(recon.shape) == tuple(audio.shape)
    assert torch.isfinite(recon).all()


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DAC_PATH.exists(), reason="converted DAC weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.skipif(not HAS_MLX, reason="mlx not installed or runtime unavailable")
def test_phase3_torch_vs_mlx_encode_decode_parity() -> None:
    import torch
    import mlx.core as mx

    from echo_tts_mlx.autoencoder import MlxFishS1DAC
    from echo_tts_mlx.phase3.torch_ref import TorchFishS1DAC

    audio_np = _known_waveform(samples=4096)

    torch_model = TorchFishS1DAC.from_pretrained(WEIGHTS_DIR, device="cpu")
    mlx_model = MlxFishS1DAC.from_pretrained(WEIGHTS_DIR, dtype="float32")

    with torch.no_grad():
        torch_zq, torch_codes, torch_latents = torch_model.encode_zq(torch.from_numpy(audio_np))
        torch_decoded = torch_model.decode_zq(torch_zq).cpu().numpy()

    mlx_zq, mlx_codes, mlx_latents = mlx_model.encode_zq(audio_np)
    # Decode parity path: feed identical z_q into both implementations.
    mlx_decoded = mlx_model.decode_zq(torch_zq.cpu().numpy())
    mx.eval(mlx_zq, mlx_codes, mlx_latents, mlx_decoded)

    torch_zq_np = torch_zq.cpu().numpy()
    torch_codes_np = torch_codes.cpu().numpy()
    torch_latents_np = torch_latents.cpu().numpy()

    mlx_zq_np = np.asarray(mlx_zq).astype(np.float32)
    mlx_codes_np = np.asarray(mlx_codes)
    mlx_latents_np = np.asarray(mlx_latents).astype(np.float32)
    mlx_decoded_np = np.asarray(mlx_decoded).astype(np.float32)

    zq_max_abs = float(np.max(np.abs(torch_zq_np - mlx_zq_np)))
    latents_max_abs = float(np.max(np.abs(torch_latents_np - mlx_latents_np)))
    decode_max_abs = float(np.max(np.abs(torch_decoded - mlx_decoded_np)))

    assert zq_max_abs <= 1e-3
    assert np.array_equal(torch_codes_np, mlx_codes_np)
    assert latents_max_abs <= 1e-3
    assert decode_max_abs <= 1e-3


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DAC_PATH.exists(), reason="converted DAC weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_phase3_torch_roundtrip_quality_gate() -> None:
    import torch

    from echo_tts_mlx.phase3.torch_ref import TorchFishS1DAC

    model = TorchFishS1DAC.from_pretrained(WEIGHTS_DIR, device="cpu")
    audio_np = _known_waveform(samples=16_384)

    with torch.no_grad():
        z_q, _, _ = model.encode_zq(torch.from_numpy(audio_np))
        recon = model.decode_zq(z_q).cpu().numpy()

    snr_db, corr, lag = _best_aligned_metrics(audio_np, recon, max_lag=64)

    assert snr_db >= 5.0, f"torch round-trip SNR too low: {snr_db:.3f} dB (lag={lag})"
    assert corr >= 0.85, f"torch round-trip correlation too low: {corr:.4f} (lag={lag})"


@pytest.mark.skipif(not CONFIG_PATH.exists() or not DAC_PATH.exists(), reason="converted DAC weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.skipif(not HAS_MLX, reason="mlx not installed or runtime unavailable")
def test_phase3_torch_vs_mlx_roundtrip_quality_parity() -> None:
    import torch
    import mlx.core as mx

    from echo_tts_mlx.autoencoder import MlxFishS1DAC
    from echo_tts_mlx.phase3.torch_ref import TorchFishS1DAC

    torch_model = TorchFishS1DAC.from_pretrained(WEIGHTS_DIR, device="cpu")
    mlx_model = MlxFishS1DAC.from_pretrained(WEIGHTS_DIR, dtype="float32")
    audio_np = _known_waveform(samples=16_384)

    with torch.no_grad():
        torch_zq, _, _ = torch_model.encode_zq(torch.from_numpy(audio_np))
        torch_recon = torch_model.decode_zq(torch_zq).cpu().numpy()

    mlx_zq, _, _ = mlx_model.encode_zq(audio_np)
    mlx_recon = mlx_model.decode_zq(mlx_zq)
    mx.eval(mlx_zq, mlx_recon)
    mlx_recon_np = np.asarray(mlx_recon).astype(np.float32)

    torch_snr_db, torch_corr, _ = _best_aligned_metrics(audio_np, torch_recon, max_lag=64)
    mlx_snr_db, mlx_corr, _ = _best_aligned_metrics(audio_np, mlx_recon_np, max_lag=64)

    assert mlx_snr_db >= 5.0, f"mlx round-trip SNR too low: {mlx_snr_db:.3f} dB"
    assert mlx_corr >= 0.85, f"mlx round-trip correlation too low: {mlx_corr:.4f}"
    assert abs(mlx_snr_db - torch_snr_db) <= 0.25
    assert abs(mlx_corr - torch_corr) <= 0.02
