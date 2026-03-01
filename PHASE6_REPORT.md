# Phase 6 Report — Quantization (Chunk 1 + Chunk 2, pre-benchmark)

Date: 2026-03-01

## Scope Delivered

This update implements Phase 6 core quantization and quantized checkpoint packaging, excluding benchmark wiring (per your sequencing guidance).

Implemented:
1. Runtime quantization in inference load path (`none | 8bit | 4bit`).
2. Mixed policy for `4bit` mode:
   - `blocks.*` + `cond_module.*` -> 4-bit
   - `text_encoder.*` + `speaker_encoder.*` -> 8-bit
3. Quantization metadata support via `quantize_config.json`.
4. Auto-detection of pre-quantized checkpoints in `from_pretrained()`.
5. Quantized checkpoint package save path (DiT weights + quantize config + copied config/DAC/PCA files).
6. CLI generate path now allows `--quantize {8bit,4bit}` (no longer hard-blocked).
7. Convert command supports `--quantize` + `--save-quantized`.

Deferred (intentionally):
1. Benchmark wiring updates for quantized Tier 1/Tier 3 variants.

## Key Code Changes

### `src/echo_tts_mlx/model.py`
- Added quantization config model and I/O:
  - `QuantizeConfig`
  - `detect_quantize_config(...)`
  - `load_quantize_config(...)`
  - `save_quantize_config(...)`
- Added quantize mode normalization (`none|8bit|4bit`).
- Refactored `MlxEchoDiT.from_pretrained(...)` signature to accept `quantize`.
- Added runtime quantization application (`apply_quantization(...)`) with selective predicate.
- Added weight save function for DiT (`save_weights(...)`).
- Added quantized metadata export (`quantize_config(...)`).

### `src/echo_tts_mlx/pipeline.py`
- `EchoTTS.from_pretrained(...)` now passes quantize mode into `MlxEchoDiT.from_pretrained(...)`.
- Added `EchoTTS.save_quantized(output_dir)`:
  - saves quantized DiT weights
  - writes `quantize_config.json`
  - copies `config.json`, `dac_weights.safetensors`, `pca_state.safetensors`, `weight_map.json`

### `src/echo_tts_mlx/cli.py`
- Removed the `NotImplementedError` block that rejected quantized generate calls.

### `src/echo_tts_mlx/conversion.py`
- Added CLI flags:
  - `--quantize {none,8bit,4bit}`
  - `--save-quantized <dir>`
- Added post-conversion quantized package flow through `EchoTTS.from_pretrained(..., quantize=...)` and `save_quantized(...)`.

### `README.md`
- Updated status and quickstart examples to include quantized generation and saved quantized package flow.

## Tests Updated / Added

### Updated
- `tests/test_pipeline_coverage.py`
  - replaces old “reject quantize” expectation with acceptance path and quantize pass-through behavior.
  - avoids host-crash MLX import path by gating with subprocess runtime check.
- `tests/test_phase5_cli.py`
  - replaces “quantize not implemented” expectation with quantize pass-through behavior.
- `tests/test_conversion.py`
  - adds checks for new `--save-quantized` behavior.

### Added
- `tests/test_quantize_config.py`
  - quantize metadata roundtrip + validation tests.
- `tests/test_pipeline_quantized_save.py`
  - package save behavior tests (`save_quantized`).

## Test Execution Results

Targeted regression suites run in this environment:

1. `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_quantize_config.py tests/test_pipeline_quantized_save.py tests/test_phase5_cli.py tests/test_conversion.py tests/test_benchmarks_runner.py tests/test_benchmarks_compare.py tests/test_cross_impl_protocol.py`
- Result: `26 passed, 1 skipped`

2. `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_pipeline_coverage.py`
- Result: `29 skipped` (MLX runtime unavailable on this host)

Note on full suite:
- Full `pytest -q` is not reliable on this host due MLX runtime abort during direct `mlx.core` imports in some pre-existing tests. This environment limitation is unchanged from prior phases.

## Parity Gate Status

Requested gate: strict bitwise parity (`mx.array_equal`) for `quantize=none`.

Status in this host:
- Cannot execute MLX runtime parity checks here due MLX runtime instability/crash.
- Code path is structured to preserve the unquantized behavior; final parity sign-off must be run on your M4 Mac mini as agreed.

## Remaining Work (Next Fast Follow)

1. Benchmark wiring for quantized variants:
   - Tier 1 model load and DiT step variants
   - Tier 3 quantized standard cases
   - precision-level memory comparison reporting
2. Run MLX hardware validation gates:
   - strict `mx.array_equal` parity for `quantize=none`
   - quantized determinism and quality threshold checks

