# Benchmark Implementation Report

## Scope Completed

This implementation now covers all benchmark deliverables described in `BENCHMARK_SPEC.md`:

1. `benchmarks/run_benchmarks.py`
2. `benchmarks/compare.py`
3. `benchmarks/cross_impl_protocol.py`

## What Was Implemented

### Tier 1 + Tier 2 Runner (`benchmarks/run_benchmarks.py`)

Implemented:

1. Tier selection: `--tier all|1|2|3`
2. Name filtering: `--filter`
3. Output JSON writing: `--output`
4. Warmup/run controls: `--warmup`, `--runs`
5. Deterministic fixture generation from fixed seeds (no binary assets)
6. MLX synchronization barriers (`mx.eval(...)`) in timed sections
7. Tier 1 microbenchmarks:
   - `bench_model_load` (cold-start, no warmup)
   - `bench_text_encode`
   - `bench_speaker_encode`
   - `bench_kv_cache_text`
   - `bench_kv_cache_speaker`
   - `bench_dit_forward_single`
   - `bench_dit_forward_cfg`
   - `bench_pca_encode`
   - `bench_pca_decode`
   - `bench_dac_encode`
   - `bench_dac_decode`
8. Tier 2 benchmarks:
   - `bench_breakdown_unconditional`
   - `bench_breakdown_cloned`
   - `bench_ttfb`
   - `bench_scale_steps`
   - `bench_scale_seq_length`
   - `bench_scale_speaker_length`
   - `bench_scale_text_length`
9. Quality gates with tolerance-based determinism:
   - `determinism_ok` via `np.allclose(..., atol, rtol)`
   - `non_silence_ok` (`peak > 0.01`)
   - `duration_ok` (`> 0.5s`)
10. Tier 2 cooldown support (`--cooldown`)
11. Model load behavior aligned with agreed policy:
   - Tier 2 uses preloaded model (`model_load_s = 0.0`)
   - Tier 1 `bench_model_load` captures cold-start load cost
12. MLX runtime preflight guard to fail cleanly if Metal runtime is unavailable

### Comparison Utility (`benchmarks/compare.py`)

Implemented JSON-to-JSON comparison table with threshold markers:

1. Tier 1 median ms comparisons
2. Tier 2 wall-time/TTFB comparisons
3. Threshold status markers:
   - ✅ improvement >2%
   - ⚠️ regression >5%
   - ❌ regression >10%

### Tier 3 Cross-Implementation Protocol (`benchmarks/cross_impl_protocol.py`)

Implemented as a standalone protocol module (no `echo_tts_mlx` imports):

1. Standard fixed test cases A/B/C/D
2. Standard prompts and parameters (seed/cfg/truncation driven by runner defaults)
3. `AbstractBenchmarkRunner` for backend-specific implementations
4. LJ Speech reference acquisition + cache
5. Deterministic synthetic fallback
6. Explicit metadata flagging for fallback reference:
   - `"reference": "synthetic"` when fallback is used
7. Tier 3 report builder (`run_cross_impl_suite(...)`)
8. Report validator (`validate_cross_impl_report(...)`)

### Tier 3 Integration in Main Runner

`benchmarks/run_benchmarks.py` now executes Tier 3 via an MLX-backed protocol runner.

Added CLI options:

1. `--reference-cache`
2. `--reference-timeout`
3. `--force-synthetic-reference`

## Key Behavioral Decisions Applied

Per your directives:

1. **Phased delivery**: Tier 1/2 first, Tier 3 second (now completed)
2. **Tier 2 model load**: load once, report `model_load_s = 0.0`
3. **Determinism gate**: tolerance-based (not byte-identical)
4. **Fixtures**: deterministic generation in code
5. **Synthetic fallback**: valid but clearly flagged in metadata

## Tests Added and Results

### Added Tests

1. `tests/test_benchmarks_runner.py`
   - summary stats
   - quality gate tolerance behavior
   - power-law scaling exponent fit
   - benchmark name filtering
   - synthetic fixture determinism

2. `tests/test_cross_impl_protocol.py`
   - standard case definitions
   - synthetic reference determinism
   - download-failure synthetic fallback metadata
   - end-to-end suite generation using a dummy runner
   - schema validation

### Validation Runs

1. Benchmark-specific tests:
   - `tests/test_benchmarks_runner.py`
   - `tests/test_cross_impl_protocol.py`
   - Result: passing

2. Full repository test suite:
   - Result: `41 passed, 6 skipped`

## Notes

1. In this execution environment, MLX runtime is unavailable, so benchmark execution itself cannot be run end-to-end here.
2. The runner now exits cleanly in that scenario with an explicit error instead of crashing.

