"""Diffusion sampling utilities for Echo-TTS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SamplerConfig:
    """Configuration for Euler sampling with independent dual CFG."""

    num_steps: int = 32
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 8.0
    cfg_min_t: float = 0.5
    cfg_max_t: float = 1.0
    truncation_factor: float | None = 0.8
    init_scale: float = 0.999
    speaker_kv_scale: float | None = None
    speaker_kv_max_layers: int | None = None
    speaker_kv_min_t: float | None = None


def build_timestep_schedule(num_steps: int, *, init_scale: float = 0.999) -> np.ndarray:
    """Return sampling schedule `(num_steps + 1,)` from 1.0 to 0.0, scaled by `init_scale`."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    t = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float32)
    return t * np.float32(init_scale)


def sample_euler_cfg_independent_guidances(
    *,
    x_t,
    config: SamplerConfig,
    predict_velocity: Callable[[object, float, bool], object],
    eval_step: Callable[[object], None] | None = None,
    on_speaker_kv_scale_reversal: Callable[[], None] | None = None,
    on_step: Callable[[int, int, float, bool], None] | None = None,
):
    """Run Euler integration over a diffusion trajectory.

    `predict_velocity(x_t, t, cfg_active)` must return velocity tensor `v_pred`
    with the same shape/dtype semantics as `x_t`.
    """
    if config.truncation_factor is not None:
        x_t = x_t * float(config.truncation_factor)

    t_schedule = build_timestep_schedule(config.num_steps, init_scale=config.init_scale)
    scale_reversed = False

    for i in range(config.num_steps):
        t = float(t_schedule[i])
        t_next = float(t_schedule[i + 1])

        cfg_active = config.cfg_min_t <= t <= config.cfg_max_t

        if (
            not scale_reversed
            and config.speaker_kv_scale is not None
            and config.speaker_kv_min_t is not None
            and t_next < config.speaker_kv_min_t <= t
        ):
            if on_speaker_kv_scale_reversal is not None:
                on_speaker_kv_scale_reversal()
            scale_reversed = True

        v_pred = predict_velocity(x_t, t, cfg_active)
        x_t = x_t + v_pred * (t_next - t)

        if eval_step is not None:
            eval_step(x_t)
        if on_step is not None:
            on_step(i + 1, config.num_steps, t, cfg_active)

    return x_t


def find_flattening_point(
    latents: np.ndarray,
    *,
    window_size: int = 20,
    std_threshold: float = 0.05,
    mean_threshold: float = 0.1,
) -> int:
    """Find the first frame where latents flatten to near-zero statistics."""
    latents = np.asarray(latents, dtype=np.float32)
    if latents.ndim != 2:
        raise ValueError(f"Expected latents shape (T, 80), got {tuple(latents.shape)}")
    if latents.shape[0] == 0:
        return 0

    padded = np.concatenate(
        [latents, np.zeros((window_size, latents.shape[1]), dtype=np.float32)],
        axis=0,
    )
    for i in range(0, padded.shape[0] - window_size + 1):
        window = padded[i : i + window_size]
        if float(window.std()) < std_threshold and abs(float(window.mean())) < mean_threshold:
            return i
    return int(latents.shape[0])
