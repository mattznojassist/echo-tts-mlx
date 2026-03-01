# Echo-TTS MLX vs Official CUDA Audit (Reconciled)

Date: 2026-03-01

## Scope
This reconciled audit treats the official upstream repo as source of truth:
- `model.py`: https://github.com/jordandare/echo-tts/blob/main/model.py
- `inference.py`: https://github.com/jordandare/echo-tts/blob/main/inference.py
- `autoencoder.py`: https://github.com/jordandare/echo-tts/blob/main/autoencoder.py

This supersedes earlier conclusions that were based on a HuggingFace Spaces preview mirror with divergent sampler code.

## Verdict
The MLX implementation is **not yet equivalent** to official upstream CUDA behavior.

There are **5 confirmed equivalence-breaking discrepancies**:
1. Missing `* 1000` timestep embedding scale.
2. LowRankAdaLN SiLU activation order mismatch.
3. Attention gate/projection order reversed.
4. Missing `k_norm` on text/speaker KV cache keys.
5. Joint attention applies causal self mask while upstream is non-causal.

## Confirmed Discrepancies

### 1. Timestep embedding frequency scale missing `* 1000` (**Critical**)
- Local: `src/echo_tts_mlx/model.py:97-106`
- Upstream: `get_timestep_embedding` in `model.py` multiplies frequency base by `1000`.
- Impact: incorrect diffusion-time conditioning at every step.

### 2. LowRankAdaLN activation placement differs (**Critical**)
- Local `_lowrank_adaln` applies `down -> SiLU -> up`:
  - `src/echo_tts_mlx/model.py:342-346`
- Upstream `LowRankAdaLN.forward` applies `SiLU -> down -> up`.
- Impact: non-equivalent low-rank modulation in both attention and MLP AdaLN branches across all blocks.

### 3. Attention gate/projection order is reversed (**High**)
- Local uses `wo(...)` then multiplies by `sigmoid(gate(...))`:
  - `src/echo_tts_mlx/model.py:251-252`
  - `src/echo_tts_mlx/model.py:335-336`
- Upstream applies gate first, then output projection.
- Impact: non-equivalent attention output transform in self-attention and joint attention.

### 4. Missing `k_norm` on text/speaker KV cache keys (**High**)
- Local KV projection path:
  - `src/echo_tts_mlx/model.py:502-535`
  - no per-head key norm is applied to `wk_text`/`wk_speaker` outputs.
- Upstream applies shared `k_norm` to projected cross-attention keys.
- Impact: altered key scale distribution and cross-attention weighting.

### 5. Joint attention self-segment is causal locally, non-causal upstream (**High**)
- Local adds causal mask over self segment:
  - `src/echo_tts_mlx/model.py:312-316`
- Upstream joint attention uses key masking with `is_causal=False`.
- Impact: fundamentally different latent-latent attention pattern in every DiT block.

## Downgraded / Corrected Findings

### A. CFG unconditional text mask semantics
No discrepancy against official upstream.
- Local uses all-zero uncond text mask in batched CFG:
  - `src/echo_tts_mlx/pipeline.py:324-327`
- Official upstream also uses all-zero `text_mask_uncond` in inference path.

### B. Default pipeline limits/conditioning
No discrepancy against official upstream defaults.
- Local converted config defaults:
  - `max_latent_length=640`, `max_speaker_latent_length=6400`, `max_text_length=768`
  - `src/echo_tts_mlx/conversion.py:53-56`
- Official upstream defaults are aligned for these parameters.

### C. Speaker tail handling
Equivalent in the normal contiguous-mask pipeline path, but with a caveat.
- Local trims to patch multiple and rebuilds a dense mask:
  - `src/echo_tts_mlx/pipeline.py:208-214`, `251-256`
- Upstream achieves equivalent behavior for standard contiguous-valid masks.
- Caveat: custom non-contiguous user-provided `speaker_mask` patterns can still diverge.

## Process Risk (Still Valid)
Parity tests are anchored to local Torch reference implementations that mirror local MLX logic:
- `src/echo_tts_mlx/phase2/torch_ref.py`
- `src/echo_tts_mlx/phase4/torch_ref.py`

So green local parity tests do not guarantee parity with official upstream CUDA.

## Recommended Fix Order
1. Fix timestep embedding scale.
2. Fix AdaLN SiLU placement.
3. Fix gate/projection order in self-attention and joint attention.
4. Add `k_norm` to text/speaker KV cache keys.
5. Remove causal masking from joint-attention self segment.
6. Add upstream-anchored regression tests using official reference tensors.
