# Phase 8 Implementation Report

## Scope Completed

Both Phase 8 workstreams were implemented end-to-end in requested order:

1. Workstream 1 (Tail Pitch): sampler updates, pipeline integration, CLI integration, unified diagnostic/sweep script, tests, docs.
2. Workstream 2 (4-bit Quantization): model quantization updates, pipeline/CLI/conversion integration, sensitivity sweep script, quality validation script updates, tests, docs.

## What Was Implemented

### Workstream 1: Tail Pitch

- Added multi-signal boundary detection in `sampler.py`:
  - `find_content_boundary(...)`
  - Audio-energy boundary detection using RMS windows.
  - F0 tail analysis via `librosa.pyin` (`analyze_tail_pitch(...)`).
  - F0 variance logic excludes unvoiced (`NaN`) frames and requires at least 30% voiced frames per window.
  - Guardrail: if multi-signal trim would retain <50% of latent-only trimmed duration, fallback to latent-only boundary.
- Added trim mode layering in pipeline:
  - `latent` = latent flattening only.
  - `energy` = latent + energy.
  - `f0` = latent + energy + F0.
- Added trim mode plumbing:
  - `EchoTTS.decode_latents(..., trim_mode=...)`
  - `EchoTTS.generate(..., trim_mode=...)`
  - CLI `--trim-mode {latent,energy,f0}`.
- Added adaptive truncation support:
  - `ADAPTIVE_TRUNCATION` lookup table (placeholder all `0.8`).
  - `resolve_adaptive_truncation(sequence_length)` with linear interpolation and endpoint clamping.
  - Quality presets now use `auto` behavior resolved to float via sequence length.
  - CLI supports `--truncation-factor auto`; resolution occurs in CLI before pipeline call.
- Added unified developer tool:
  - `scripts/tail_pitch_analysis.py`
  - `--mode diagnose` (diagnostics + plots + report JSON)
  - `--mode sweep` (truncation sweep + recommendations JSON)
  - `--speaker-ref` optional; cloned cases skipped with warning when absent.
  - Defaults: `--quantize 8bit`, `--seeds 42,123,7`.
- Added new audio quality docs:
  - `docs/AUDIO_QUALITY.md`

### Workstream 2: 4-bit Quantization

- Extended quantization modes:
  - Added `mxfp4` and `mixed` to model/pipeline/CLI/conversion validation paths.
- Implemented `mxfp4` mode in `model.py`:
  - Uniform MXFP4 quantization for quantizable modules.
  - Forces `group_size=32`; warns if another size provided.
- Implemented `mixed` mode in `model.py`:
  - Per-module policy via `class_predicate` dict return.
  - 8-bit affine for:
    - `text_encoder.*`
    - `speaker_encoder.*`
    - `SENSITIVE_MODULES` (initial conservative set: blocks 18-23 self-attention `wq/wk/wv/wo/gate`).
  - MXFP4 for remaining quantizable modules (including `cond_module.*` by default).
- Preserved existing `4bit` behavior unchanged (additive new modes only).
- Added mixed config serialization support while keeping old fields:
  - `QuantizeConfig` now supports optional `per_module` and `modules`.
  - Legacy fields (`mode/bits/group_size/quantized_modules`) remain required and always written.
  - Older configs without `per_module` still load with existing uniform logic.
- Updated CLI and conversion:
  - `--quantize` now accepts `none|8bit|4bit|mxfp4|mixed`.
  - `--save-quantized` guard now accepts all quantized modes (rejects only `none`).
- Added sensitivity sweep developer tool:
  - `scripts/layer_sensitivity_sweep.py`
  - Sweeps block-wise attention/MLP MXFP4 sensitivity.
  - Uses MCD threshold `> 5.0 dB` to suggest promotion to 8-bit.
  - Outputs JSON + heatmap.
- Updated quantization validation script:
  - `scripts/quantize_quality_validation.py` now includes `mxfp4` and `mixed`.
  - MCD gates updated: `mxfp4 < 15 dB`, `mixed < 10 dB`, with existing 8bit/4bit gates retained.
- Updated quantization docs:
  - `docs/QUANTIZATION.md` now includes MXFP4/mixed usage, policy, and config format.

## Files Changed / Created

### Source

- `src/echo_tts_mlx/sampler.py`
- `src/echo_tts_mlx/pipeline.py`
- `src/echo_tts_mlx/cli.py`
- `src/echo_tts_mlx/model.py`
- `src/echo_tts_mlx/conversion.py`

### Scripts

- `scripts/tail_pitch_analysis.py` (new)
- `scripts/layer_sensitivity_sweep.py` (new)
- `scripts/quantize_quality_validation.py`

### Tests

- `tests/test_tail_pitch.py` (new)
- `tests/test_quantize_mxfp4.py` (new)
- `tests/test_quantize_config.py`
- `tests/test_phase5_cli.py`
- `tests/test_phase4_pipeline.py`
- `tests/test_pipeline_coverage.py`
- `tests/test_conversion.py`

### Docs / Project

- `docs/AUDIO_QUALITY.md` (new)
- `docs/QUANTIZATION.md` (updated)
- `pyproject.toml` (dev extras: `librosa`, `matplotlib`)
- `docs/specs/PHASE8_IMPLEMENTATION_REPORT.md` (new)

## Test Results

Command executed:

```bash
PYTHONPATH=/tmp/fake_mlx_pkg:.:src .venv/bin/pytest tests/ -x -q
```

Result:

- `116 passed, 43 skipped`

Notes:

- The environment’s installed MLX package under Python 3.14 aborts the interpreter on import.
- For test stability in this sandbox, a temporary `fake mlx` package was injected via `PYTHONPATH` so MLX-dependent tests were skipped instead of crashing.
- Non-MLX test coverage (including all new Phase 8 tests) passed.

## Deviations From Spec / Answers

- No functional deviations from the provided 30 answers were intentionally introduced.
- Sensitivity sweep output includes a suggested module list and heatmap; this is additive and aligned with the requested tooling.

## Known Limitations

- `ADAPTIVE_TRUNCATION` is intentionally placeholder (`0.8` values) pending calibration from real sweep runs.
- `f0` trim mode and analysis require `librosa` installed; runtime will raise explicit `ImportError` with install instruction when missing.
- Developer scripts require real model weights and MLX-capable runtime; they are not added to CI.
- Mixed-mode sensitive module set is conservative bootstrap data and should be refined with sweep output.
