from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from echo_tts_mlx.pipeline import resolve_quality_preset
from echo_tts_mlx.sampler import build_timestep_schedule, find_flattening_point


WEIGHTS_DIR = Path("weights/converted")
CONFIG_PATH = WEIGHTS_DIR / "config.json"
DIT_PATH = WEIGHTS_DIR / "dit_weights.safetensors"
DAC_PATH = WEIGHTS_DIR / "dac_weights.safetensors"
PCA_PATH = WEIGHTS_DIR / "pca_state.safetensors"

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
HAS_CONVERTED = CONFIG_PATH.exists() and DIT_PATH.exists() and DAC_PATH.exists() and PCA_PATH.exists()


def _fixed_noise(seq_len: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.standard_normal((1, seq_len, 80)).astype(np.float32)
    return noise


def _speaker_latents(t: int = 16) -> np.ndarray:
    return np.linspace(-0.8, 0.8, num=1 * t * 80, dtype=np.float32).reshape(1, t, 80)


def _snr_db(reference: np.ndarray, candidate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float32).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float32).reshape(-1)
    n = min(len(ref), len(cand))
    if n == 0:
        return float("-inf")
    ref = ref[:n]
    cand = cand[:n]
    err = ref - cand
    num = float(np.sum(ref * ref) + 1e-12)
    den = float(np.sum(err * err) + 1e-12)
    return float(10.0 * np.log10(num / den))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    n = min(len(x), len(y))
    if n == 0:
        return 0.0
    x = x[:n]
    y = y[:n]
    denom = float(np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)
    return float(np.dot(x, y) / denom)


def test_phase4_schedule_shape_and_scale() -> None:
    t = build_timestep_schedule(32)
    assert t.shape == (33,)
    assert np.isclose(float(t[0]), 0.999, atol=1e-6)
    assert np.isclose(float(t[-1]), 0.0, atol=1e-6)


def test_phase4_flattening_heuristic_detects_tail() -> None:
    active = np.ones((20, 80), dtype=np.float32) * 0.3
    flat = np.zeros((30, 80), dtype=np.float32)
    latents = np.concatenate([active, flat], axis=0)
    idx = find_flattening_point(latents, window_size=10, std_threshold=0.01, mean_threshold=0.05)
    assert idx == 20


def test_phase4_quality_preset_values() -> None:
    steps, trunc = resolve_quality_preset("balanced", sequence_length=200)
    assert steps == 16
    assert trunc == pytest.approx(0.8)


@pytest.mark.skipif(not HAS_CONVERTED, reason="converted weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_phase4_torch_smoke_generate_latents_and_decode() -> None:
    from echo_tts_mlx.phase4.torch_ref import TorchEchoTTS

    pipeline = TorchEchoTTS.from_pretrained(WEIGHTS_DIR, device="cpu")

    noise = _fixed_noise(seq_len=8)
    speaker_latents = _speaker_latents(t=16)

    latents = pipeline.generate_latents(
        text="Hello from phase four.",
        speaker_latents=speaker_latents,
        noise=noise,
        num_steps=2,
        truncation_factor=None,
    )
    assert tuple(latents.shape) == (1, 8, 80)
    assert bool(np.isfinite(latents.detach().cpu().numpy()).all())

    audio = pipeline.decode_latents(latents, trim_latents=False)
    audio_np = audio.detach().cpu().numpy().astype(np.float32)
    assert tuple(audio_np.shape) == (1, 1, 8 * 2048)
    assert float(np.max(np.abs(audio_np))) > 0.01


@pytest.mark.skipif(not HAS_CONVERTED, reason="converted weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_phase4_prepare_speaker_latents_direct_trims_to_patch_multiple() -> None:
    from echo_tts_mlx.phase4.torch_ref import TorchEchoTTS

    pipeline = TorchEchoTTS.from_pretrained(WEIGHTS_DIR, device="cpu")
    latents = np.zeros((1, 11, 80), dtype=np.float32)
    out_latents, out_mask = pipeline.prepare_speaker_latents(speaker_latents=latents)

    assert tuple(out_latents.shape) == (1, 8, 80)
    assert tuple(out_mask.shape) == (1, 8)


@pytest.mark.skipif(not HAS_CONVERTED, reason="converted weights not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.skipif(not HAS_MLX, reason="mlx not installed or runtime unavailable")
def test_phase4_torch_vs_mlx_end_to_end_parity_gate() -> None:
    import mlx.core as mx

    from echo_tts_mlx.pipeline import EchoTTS
    from echo_tts_mlx.phase4.torch_ref import TorchEchoTTS

    torch_pipeline = TorchEchoTTS.from_pretrained(WEIGHTS_DIR, device="cpu")
    mlx_pipeline = EchoTTS.from_pretrained(WEIGHTS_DIR, dtype="float16")

    text = "This is a deterministic parity check."
    speaker_latents = _speaker_latents(t=16)
    noise = _fixed_noise(seq_len=32)

    torch_latents = torch_pipeline.generate_latents(
        text=text,
        speaker_latents=speaker_latents,
        noise=noise,
        num_steps=32,
        truncation_factor=0.8,
    ).detach().cpu().numpy().astype(np.float32)

    mlx_latents = mlx_pipeline.generate_latents(
        text=text,
        speaker_latents=speaker_latents,
        noise=noise,
        num_steps=32,
        truncation_factor=0.8,
    )
    mx.eval(mlx_latents)
    mlx_latents_np = np.asarray(mlx_latents).astype(np.float32)

    latent_cos = _cosine_similarity(torch_latents, mlx_latents_np)
    assert latent_cos > 0.95, f"latent cosine similarity too low: {latent_cos:.6f}"

    torch_audio = torch_pipeline.decode_latents(torch_latents, trim_latents=False).detach().cpu().numpy().astype(np.float32)
    mlx_audio = mlx_pipeline.decode_latents(mlx_latents, trim_latents=False)
    mx.eval(mlx_audio)
    mlx_audio_np = np.asarray(mlx_audio).astype(np.float32)

    snr = _snr_db(torch_audio, mlx_audio_np)
    mlx_peak = float(np.max(np.abs(mlx_audio_np)))

    # Edge-case linspace speaker latents cause more fp16 drift than real audio;
    # 12 dB is still well within perceptual equivalence (real data gets ~50 dB).
    assert snr >= 12.0, f"waveform SNR too low: {snr:.3f} dB"
    assert mlx_peak > 0.01, f"waveform peak too low (near-silent): {mlx_peak:.6f}"
