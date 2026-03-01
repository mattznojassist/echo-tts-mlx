"""Phase 4 PyTorch CPU reference pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import ModelConfig, load_model_config
from ..pca import PCAState, load_pca_state
from ..phase2.torch_ref import TorchEchoDiT
from ..phase3.torch_ref import TorchFishS1DAC
from ..sampler import SamplerConfig, find_flattening_point, sample_euler_cfg_independent_guidances
from ..tokenizer import tokenize

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


DEFAULT_CONVERTED_WEIGHTS_DIR = Path("weights/converted")


def _require_torch():
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for TorchEchoTTS.")


class TorchEchoTTS:
    """Torch reference pipeline matching Phase 4 tensor-first behavior."""

    def __init__(
        self,
        *,
        model: TorchEchoDiT,
        autoencoder: TorchFishS1DAC,
        config: ModelConfig,
        pca_state: PCAState,
        device: str = "cpu",
    ) -> None:
        _require_torch()
        self.device = torch.device(device)
        self.model = model
        self.autoencoder = autoencoder
        self.config = config
        self.pca_state = pca_state

        self._pca_components = torch.from_numpy(pca_state.pca_components).to(self.device, dtype=torch.float32)
        self._pca_mean = torch.from_numpy(pca_state.pca_mean).to(self.device, dtype=torch.float32)
        self._latent_scale = float(pca_state.latent_scale)

    @classmethod
    def from_pretrained(
        cls,
        weights_dir: str | Path = DEFAULT_CONVERTED_WEIGHTS_DIR,
        *,
        device: str = "cpu",
        param_dtype: str = "float16",
        compute_dtype: str = "float32",
    ) -> "TorchEchoTTS":
        model = TorchEchoDiT.from_pretrained(
            weights_dir,
            param_dtype=param_dtype,
            compute_dtype=compute_dtype,
            device=device,
        )
        autoencoder = TorchFishS1DAC.from_pretrained(weights_dir, device=device)
        config = load_model_config(weights_dir)
        pca_state = load_pca_state(weights_dir)
        return cls(
            model=model,
            autoencoder=autoencoder,
            config=config,
            pca_state=pca_state,
            device=device,
        )

    def _to_torch(self, x: Any, *, dtype: "torch.dtype" | None = None) -> "torch.Tensor":
        _require_torch()
        if isinstance(x, torch.Tensor):
            out = x.to(self.device)
            return out.to(dtype=dtype) if dtype is not None else out
        if x.__class__.__module__.startswith("mlx"):
            x = np.asarray(x)
        out = torch.from_numpy(np.asarray(x)).to(self.device)
        return out.to(dtype=dtype) if dtype is not None else out

    def pca_encode(self, z_q: Any) -> "torch.Tensor":
        z_q = self._to_torch(z_q, dtype=torch.float32)
        if z_q.ndim != 3 or int(z_q.shape[1]) != self.config.pca_latent_dim:
            raise ValueError(
                f"z_q must have shape (B, {self.config.pca_latent_dim}, T), got {tuple(z_q.shape)}"
            )
        z = z_q.transpose(1, 2)
        z = (z - self._pca_mean.view(1, 1, self.config.pca_latent_dim)) @ self._pca_components.t()
        return z * self._latent_scale

    def pca_decode(self, z: Any) -> "torch.Tensor":
        z = self._to_torch(z, dtype=torch.float32)
        if z.ndim != 3 or int(z.shape[2]) != self.config.latent_size:
            raise ValueError(f"z must have shape (B, T, {self.config.latent_size}), got {tuple(z.shape)}")
        z_q = (z / self._latent_scale) @ self._pca_components
        z_q = z_q + self._pca_mean.view(1, 1, self.config.pca_latent_dim)
        return z_q.transpose(1, 2)

    def tokenize_text(self, text: str) -> list[int]:
        return tokenize(text, max_length=self.config.max_text_length)

    def prepare_text(self, text: str) -> tuple["torch.Tensor", "torch.Tensor"]:
        token_ids = self.tokenize_text(text)
        text_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        text_mask = torch.ones((1, len(token_ids)), dtype=torch.bool, device=self.device)
        return text_ids, text_mask

    def _normalize_audio(self, audio: Any) -> np.ndarray:
        x = audio
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        x = np.asarray(x, dtype=np.float32)

        if x.ndim == 1:
            mono = x
        elif x.ndim == 2:
            if x.shape[0] == 1:
                mono = x[0]
            elif x.shape[1] == 1:
                mono = x[:, 0]
            elif x.shape[0] <= x.shape[1]:
                mono = x.mean(axis=0)
            else:
                mono = x.mean(axis=1)
        elif x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError(f"Phase 4 supports a single reference clip (batch=1), got shape {tuple(x.shape)}")
            if x.shape[1] == 1:
                mono = x[0, 0]
            else:
                mono = x[0].mean(axis=0)
        else:
            raise ValueError(f"Unsupported speaker_audio shape: {tuple(x.shape)}")

        mono = mono.astype(np.float32, copy=False)
        peak = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
        mono = mono / max(peak, 1.0)
        return mono.reshape(1, 1, -1)

    def prepare_speaker_latents(
        self,
        *,
        speaker_latents: Any | None = None,
        speaker_audio: Any | None = None,
        speaker_mask: Any | None = None,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        if speaker_latents is not None and speaker_audio is not None:
            raise ValueError("Pass either speaker_latents or speaker_audio, not both.")
        if speaker_latents is None and speaker_audio is None:
            raise ValueError("One of speaker_latents or speaker_audio must be provided.")

        if speaker_latents is not None:
            return self._prepare_speaker_latents_direct(speaker_latents, speaker_mask=speaker_mask)
        return self._prepare_speaker_latents_from_audio(speaker_audio)

    def _prepare_speaker_latents_direct(
        self,
        speaker_latents: Any,
        *,
        speaker_mask: Any | None,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        latents = self._to_torch(speaker_latents, dtype=torch.float32)
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
        if latents.ndim != 3 or int(latents.shape[0]) != 1 or int(latents.shape[2]) != self.config.latent_size:
            raise ValueError(
                f"speaker_latents must have shape (1, T, {self.config.latent_size}) or (T, {self.config.latent_size}), "
                f"got {tuple(latents.shape)}"
            )

        t = min(int(latents.shape[1]), self.config.max_speaker_latent_length)
        latents = latents[:, :t, :]

        if speaker_mask is None:
            mask = torch.ones((1, t), dtype=torch.bool, device=self.device)
            actual_length = t
        else:
            mask = self._to_torch(speaker_mask, dtype=torch.bool)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            if mask.ndim != 2 or int(mask.shape[0]) != 1:
                raise ValueError(f"speaker_mask must have shape (1, T) or (T,), got {tuple(mask.shape)}")
            mask = mask[:, :t].bool()
            actual_length = int(mask.sum().item())

        trim_to = actual_length - (actual_length % self.config.speaker_patch_size)
        if trim_to <= 0:
            raise ValueError("Speaker latents are too short after patch-size trimming.")

        latents = latents[:, :trim_to, :]
        mask = torch.ones((1, trim_to), dtype=torch.bool, device=self.device)
        return latents, mask

    def _prepare_speaker_latents_from_audio(self, speaker_audio: Any) -> tuple["torch.Tensor", "torch.Tensor"]:
        audio = self._normalize_audio(speaker_audio)
        max_samples = self.config.max_speaker_latent_length * self.config.ae_downsample_factor
        audio = audio[..., :max_samples]

        total_samples = int(audio.shape[-1])
        if total_samples < self.config.ae_downsample_factor:
            raise ValueError(
                f"speaker_audio too short: need at least {self.config.ae_downsample_factor} samples, got {total_samples}"
            )

        chunk_samples = self.config.max_latent_length * self.config.ae_downsample_factor
        actual_length = total_samples // self.config.ae_downsample_factor
        actual_length = min(actual_length, self.config.max_speaker_latent_length)

        z_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, total_samples, chunk_samples):
                chunk = audio[..., start : start + chunk_samples]
                if chunk.shape[-1] < chunk_samples:
                    pad = chunk_samples - int(chunk.shape[-1])
                    chunk = np.pad(chunk, ((0, 0), (0, 0), (0, pad)))
                chunk_t = torch.from_numpy(chunk).to(self.device, dtype=torch.float32)
                z_q, _, _ = self.autoencoder.encode_zq(chunk_t)
                z_chunks.append(z_q)

        if not z_chunks:
            raise ValueError("Failed to produce speaker latents from empty audio input.")

        z_q = z_chunks[0] if len(z_chunks) == 1 else torch.cat(z_chunks, dim=-1)
        z_q = z_q[:, :, :actual_length]

        latents = self.pca_encode(z_q)

        trim_to = actual_length - (actual_length % self.config.speaker_patch_size)
        if trim_to <= 0:
            raise ValueError("Speaker reference produced fewer than one patch after trimming.")

        latents = latents[:, :trim_to, :]
        mask = torch.ones((1, trim_to), dtype=torch.bool, device=self.device)
        return latents, mask

    def _repeat_kv_cache(
        self,
        kv: list[tuple["torch.Tensor", "torch.Tensor"]],
        repeats: int,
    ) -> list[tuple["torch.Tensor", "torch.Tensor"]]:
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in kv:
            out.append((torch.cat([k] * repeats, dim=0), torch.cat([v] * repeats, dim=0)))
        return out

    def _scale_kv_cache(
        self,
        kv: list[tuple["torch.Tensor", "torch.Tensor"]],
        scale: float,
        max_layers: int | None = None,
    ) -> None:
        limit = len(kv) if max_layers is None else min(max_layers, len(kv))
        for i in range(limit):
            k, v = kv[i]
            kv[i] = (k * scale, v * scale)

    def generate_latents(
        self,
        *,
        text: str,
        speaker_latents: Any | None = None,
        speaker_audio: Any | None = None,
        speaker_mask: Any | None = None,
        noise: Any | None = None,
        sequence_length: int | None = None,
        seed: int | None = 0,
        num_steps: int = 32,
        cfg_scale_text: float = 3.0,
        cfg_scale_speaker: float = 8.0,
        cfg_min_t: float = 0.5,
        cfg_max_t: float = 1.0,
        truncation_factor: float | None = 0.8,
        speaker_kv_scale: float | None = None,
        speaker_kv_max_layers: int | None = None,
        speaker_kv_min_t: float | None = None,
    ) -> "torch.Tensor":
        text_ids, text_mask = self.prepare_text(text)
        speaker_latents, speaker_mask = self.prepare_speaker_latents(
            speaker_latents=speaker_latents,
            speaker_audio=speaker_audio,
            speaker_mask=speaker_mask,
        )

        with torch.no_grad():
            kv_text_cond, text_k_mask = self.model.get_kv_cache_text(text_ids, text_mask)
            kv_speaker_cond, speaker_k_mask = self.model.get_kv_cache_speaker(speaker_latents, speaker_mask)

            if speaker_kv_scale is not None:
                self._scale_kv_cache(kv_speaker_cond, float(speaker_kv_scale), max_layers=speaker_kv_max_layers)

            kv_text_full = self._repeat_kv_cache(kv_text_cond, repeats=3)
            kv_speaker_full = self._repeat_kv_cache(kv_speaker_cond, repeats=3)

            text_mask_batch = torch.cat(
                [text_k_mask, torch.zeros_like(text_k_mask), text_k_mask],
                dim=0,
            )
            speaker_mask_batch = torch.cat(
                [speaker_k_mask, speaker_k_mask, torch.zeros_like(speaker_k_mask)],
                dim=0,
            )

            if noise is None:
                seq_len = sequence_length if sequence_length is not None else self.config.max_latent_length
                generator = torch.Generator(device=self.device)
                if seed is not None:
                    generator.manual_seed(int(seed))
                x_t = torch.randn(
                    (1, seq_len, self.config.latent_size),
                    dtype=torch.float32,
                    device=self.device,
                    generator=generator,
                )
            else:
                x_t = self._to_torch(noise, dtype=torch.float32)

            if x_t.ndim != 3 or int(x_t.shape[0]) != 1 or int(x_t.shape[2]) != self.config.latent_size:
                raise ValueError(
                    f"noise must have shape (1, T, {self.config.latent_size}), got {tuple(x_t.shape)}"
                )

            sampler_cfg = SamplerConfig(
                num_steps=num_steps,
                cfg_scale_text=cfg_scale_text,
                cfg_scale_speaker=cfg_scale_speaker,
                cfg_min_t=cfg_min_t,
                cfg_max_t=cfg_max_t,
                truncation_factor=truncation_factor,
                speaker_kv_scale=speaker_kv_scale,
                speaker_kv_max_layers=speaker_kv_max_layers,
                speaker_kv_min_t=speaker_kv_min_t,
            )

            def _predict_velocity(x_cur, t: float, cfg_active: bool):
                if cfg_active:
                    x_batch = torch.cat([x_cur, x_cur, x_cur], dim=0)
                    t_batch = torch.tensor([t, t, t], dtype=x_cur.dtype, device=self.device)
                    out = self.model.forward(
                        x_batch,
                        t_batch,
                        kv_text=kv_text_full,
                        kv_speaker=kv_speaker_full,
                        text_mask=text_mask_batch,
                        speaker_mask=speaker_mask_batch,
                    )
                    v_cond, v_uncond_text, v_uncond_speaker = out.chunk(3, dim=0)
                    return (
                        v_cond
                        + sampler_cfg.cfg_scale_text * (v_cond - v_uncond_text)
                        + sampler_cfg.cfg_scale_speaker * (v_cond - v_uncond_speaker)
                    )

                t_single = torch.tensor([t], dtype=x_cur.dtype, device=self.device)
                return self.model.forward(
                    x_cur,
                    t_single,
                    kv_text=kv_text_cond,
                    kv_speaker=kv_speaker_cond,
                    text_mask=text_k_mask,
                    speaker_mask=speaker_k_mask,
                )

            def _reverse_speaker_scale() -> None:
                nonlocal kv_speaker_full
                if speaker_kv_scale is None:
                    return
                self._scale_kv_cache(
                    kv_speaker_cond,
                    1.0 / float(speaker_kv_scale),
                    max_layers=speaker_kv_max_layers,
                )
                kv_speaker_full = self._repeat_kv_cache(kv_speaker_cond, repeats=3)

            latents = sample_euler_cfg_independent_guidances(
                x_t=x_t,
                config=sampler_cfg,
                predict_velocity=_predict_velocity,
                on_speaker_kv_scale_reversal=_reverse_speaker_scale,
            )
            return latents

    def decode_latents(
        self,
        latents: Any,
        *,
        trim_latents: bool = True,
        trim_window_size: int = 20,
        trim_std_threshold: float = 0.05,
        trim_mean_threshold: float = 0.1,
    ) -> "torch.Tensor":
        with torch.no_grad():
            latents = self._to_torch(latents, dtype=torch.float32)
            z_q = self.pca_decode(latents)
            audio = self.autoencoder.decode_zq(z_q)

            if trim_latents:
                lat_np = latents.detach().cpu().numpy().astype(np.float32)
                trim_idx = find_flattening_point(
                    lat_np[0],
                    window_size=trim_window_size,
                    std_threshold=trim_std_threshold,
                    mean_threshold=trim_mean_threshold,
                )
                audio = audio[..., : trim_idx * self.config.ae_downsample_factor]
            return audio

    def generate(
        self,
        *,
        text: str,
        speaker_latents: Any | None = None,
        speaker_audio: Any | None = None,
        speaker_mask: Any | None = None,
        noise: Any | None = None,
        sequence_length: int | None = None,
        seed: int | None = 0,
        num_steps: int = 32,
        cfg_scale_text: float = 3.0,
        cfg_scale_speaker: float = 8.0,
        cfg_min_t: float = 0.5,
        cfg_max_t: float = 1.0,
        truncation_factor: float | None = 0.8,
        speaker_kv_scale: float | None = None,
        speaker_kv_max_layers: int | None = None,
        speaker_kv_min_t: float | None = None,
        trim_latents: bool = True,
        return_latents: bool = False,
    ):
        latents = self.generate_latents(
            text=text,
            speaker_latents=speaker_latents,
            speaker_audio=speaker_audio,
            speaker_mask=speaker_mask,
            noise=noise,
            sequence_length=sequence_length,
            seed=seed,
            num_steps=num_steps,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_min_t=cfg_min_t,
            cfg_max_t=cfg_max_t,
            truncation_factor=truncation_factor,
            speaker_kv_scale=speaker_kv_scale,
            speaker_kv_max_layers=speaker_kv_max_layers,
            speaker_kv_min_t=speaker_kv_min_t,
        )
        audio = self.decode_latents(latents, trim_latents=trim_latents)
        if return_latents:
            return audio, latents
        return audio
