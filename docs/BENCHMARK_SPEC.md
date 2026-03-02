# Echo-TTS Benchmark Specification

## Goals

1. **Track MLX performance** across code changes, optimizations, and hardware
2. **Enable cross-implementation comparison** (MLX vs PyTorch CUDA vs PyTorch MPS)
3. **Identify bottlenecks** by profiling individual pipeline stages
4. **Regression detection** — catch performance regressions on commit

---

## Critical Implementation Rules

### MLX Lazy Evaluation Sync

MLX uses lazy evaluation — tensor operations build a computation graph but
don't execute until `mx.eval()` is called. **Every timing measurement must
include an `mx.eval()` barrier** at the end to ensure GPU execution completes
before the timer stops.

```python
# WRONG — measures graph construction, not execution
t0 = time.time()
result = model.forward(x, t, ...)
elapsed = time.time() - t0

# CORRECT — includes GPU execution
t0 = time.time()
result = model.forward(x, t, ...)
mx.eval(result)
elapsed = time.time() - t0
```

For PyTorch CUDA, use `torch.cuda.synchronize()` at the same points.
For PyTorch MPS, use `torch.mps.synchronize()`.

### Warmup Policy

MLX compiles Metal shaders on first execution. The first 1–2 runs of any
benchmark will be significantly slower due to shader compilation.

- **Default:** 2 warmup runs, excluded from reported metrics
- **Minimum:** 1 warmup run (for long-running benchmarks)
- **Warmup runs must use identical inputs** to the measured runs

### Quality Gate

Every benchmark that produces audio output must verify:

1. **Determinism:** Same seed + inputs = byte-identical output across runs
2. **Non-silence:** Peak amplitude > 0.01
3. **Duration:** Output audio duration > 0.5s

If any quality gate fails, the benchmark result is marked `"status": "FAIL"`
in the report and excluded from comparison metrics.

### Thermal Throttling

Sustained workloads on Apple Silicon cause thermal throttling. To mitigate:

- **3-second cooldown** between Tier 2/3 benchmarks
- **No cooldown needed** between Tier 1 microbenchmarks (too short to cause throttling)
- Report `cpu_freq_mhz` and `gpu_temp_c` in metadata if available
- Note: sequential full-suite runs may show 5–10% degradation in later benchmarks

---

## Benchmark Tiers

### Tier 1: Component Microbenchmarks

Isolate individual pipeline stages. Run each N times (default 5), report
median ± std. All use fixed inputs (deterministic, no randomness).

| Benchmark | What it measures | Fixed inputs |
|---|---|---|
| `bench_model_load` | Weight loading + array construction | Cold load from `weights/converted/` |
| `bench_text_encode` | Text encoder throughput | 50-token text input |
| `bench_speaker_encode` | Speaker encoder + patching | 10s reference (pre-loaded as latents) |
| `bench_kv_cache_text` | Text KV projection across 24 layers | Pre-encoded text hidden states |
| `bench_kv_cache_speaker` | Speaker KV projection across 24 layers | Pre-encoded speaker hidden states |
| `bench_dit_forward_single` | Single DiT forward pass (no CFG) | Fixed latents (1, 200, 80) + pre-computed KV |
| `bench_dit_forward_cfg` | Batched 3-way CFG forward pass | Fixed latents (3, 200, 80) + pre-computed KV |
| `bench_pca_encode` | PCA encode (1024→80) | Fixed DAC latents (1, 1024, 200) |
| `bench_pca_decode` | PCA decode (80→1024) | Fixed diffusion latents (1, 200, 80) |
| `bench_dac_encode` | DAC autoencoder encode | 10s audio waveform |
| `bench_dac_decode` | DAC autoencoder decode | Fixed quantized latents (1, 1024, 200) |

Notes:
- `bench_model_load` is a cold-start benchmark — no warmup. Measures disk I/O + array conversion.
- All other Tier 1 benchmarks use 2 warmup runs + 5 measured runs.

### Tier 2: Pipeline Benchmarks (Breakdown + Scaling)

End-to-end generation with timing breakdown and scaling analysis.
Run 3 times, report median. 3-second cooldown between benchmarks.

**Timing breakdown benchmarks:**

| Benchmark | Configuration | Reports |
|---|---|---|
| `bench_breakdown_unconditional` | No speaker, seq=200, 32 steps | model_load / text_encode / diffusion / decode split |
| `bench_breakdown_cloned` | 10s speaker ref, seq=200, 32 steps | model_load / text_encode / speaker_encode / diffusion / decode split |
| `bench_ttfb` | 10s speaker ref, seq=200, 32 steps | Time from call to first diffusion step completion |

**Scaling benchmarks:**

| Benchmark | Sweep | Reports |
|---|---|---|
| `bench_scale_steps` | 10s ref, seq=200, steps=[8, 16, 32, 64] | `diffusion_s` per step count (expect linear) |
| `bench_scale_seq_length` | 10s ref, steps=32, seq=[100, 200, 400, 640] | `diffusion_s` per seq length (expect ~quadratic) |
| `bench_scale_speaker_length` | steps=32, seq=200, speaker=[2s, 5s, 10s, 30s] | `speaker_encode_s` + `diffusion_s` per ref length |
| `bench_scale_text_length` | 10s ref, steps=32, seq=200, text=[10, 50, 200, 500 tokens] | `text_encode_s` + `diffusion_s` per text length |

### Tier 3: Cross-Implementation Standard

Standardized protocol for comparing any Echo-TTS implementation. Outputs a
JSON report with a fixed schema. Wall-clock time only — no internal timing
breakdown (implementations may not expose the same internals).

**Standard test cases:**

| Case | Speaker | Text | seq_length | Steps | Purpose |
|---|---|---|---|---|---|
| A | None | 3 words | 100 | 32 | Minimal / cold-start |
| B | 5s ref | 20 words | 150 | 32 | Short clone |
| C | 10s ref | 40 words | 300 | 32 | Medium clone |
| D | 10s ref | 40 words | 640 | 32 | Max length |

**Standard text prompts (fixed across all implementations):**

```
Case A: "[S1] Hello world."
Case B: "[S1] The quick brown fox jumps over the lazy dog near the riverbank on a warm summer afternoon."
Case C: "[S1] In the beginning, there was nothing but silence. Then came the sound, a low hum that grew louder and louder until it filled every corner of the room. Nobody could explain where it came from, but everyone agreed it was beautiful."
Case D: Same as Case C
```

**Standard speaker reference:**

Use the first 5s/10s of LJ Speech sample `LJ001-0001.wav` (public domain,
deterministic, widely available). Download URL:

```
https://keithito.com/LJ-Speech-Dataset/LJ001-0001.wav
```

The benchmark runner downloads and caches this file automatically. If
unavailable, generate a deterministic synthetic reference:
`0.5 * sin(2π × 220t) + 0.3 * sin(2π × 440t)` at 44100Hz for 10s.

**All Tier 3 cases use:** seed=0, cfg_scale_text=3.0, cfg_scale_speaker=8.0,
truncation_factor=0.8, num_steps=32.

---

## Metrics

### Per-run metrics

| Metric | Unit | Description |
|---|---|---|
| `wall_time_s` | seconds | Total wall-clock time (including all stages) |
| `model_load_s` | seconds | Weight loading time (Tier 2 only) |
| `speaker_encode_s` | seconds | Speaker audio → KV cache (Tier 2 only) |
| `text_encode_s` | seconds | Text → KV cache (Tier 2 only) |
| `ttfb_s` | seconds | Time to first diffusion step complete (Tier 2 only) |
| `diffusion_s` | seconds | Time for all Euler sampling steps |
| `decode_s` | seconds | PCA decode + DAC decode (Tier 2 only) |
| `latent_steps_per_sec` | steps/s | `num_steps / diffusion_s` |
| `realtime_factor` | ratio | `audio_duration_s / wall_time_s` (>1 = faster than realtime) |
| `audio_duration_s` | seconds | Duration of output audio |
| `quality_ok` | bool | All quality gates passed |

### Memory metrics (optional, backend-specific)

| Metric | MLX | CUDA | MPS |
|---|---|---|---|
| `peak_memory_mb` | `mx.metal.get_peak_memory() / 1e6` | `torch.cuda.max_memory_allocated() / 1e6` | Not reliably available |
| `active_memory_mb` | `mx.metal.get_active_memory() / 1e6` | `torch.cuda.memory_allocated() / 1e6` | — |

If memory APIs are unavailable for a backend, omit the field (don't report 0).

### Derived comparison metrics

| Metric | Description |
|---|---|
| `speedup_vs_baseline` | Ratio of baseline wall_time / current wall_time |
| `step_scaling_exponent` | Power-law fit of `diffusion_s ~ steps^n` (expect n≈1.0) |
| `seq_scaling_exponent` | Power-law fit of `diffusion_s ~ seq^n` (expect n≈2.0 for attention) |

---

## Output Format

JSON report file: `benchmark_results.json`

```json
{
  "schema_version": 1,
  "metadata": {
    "implementation": "echo-tts-mlx",
    "version": "0.1.0",
    "backend": "mlx",
    "device": "Apple M1 Pro",
    "device_memory_gb": 16,
    "os": "macOS 15.x",
    "dtype": "float16",
    "timestamp": "2026-03-01T12:00:00Z",
    "git_sha": "abc123",
    "python_version": "3.12.0",
    "mlx_version": "0.22.0",
    "warmup_runs": 2,
    "cooldown_s": 3
  },
  "tier1": {
    "bench_model_load": {
      "median_ms": 20400,
      "std_ms": 312,
      "runs": 3,
      "warmup": 0
    },
    "bench_dit_forward_single": {
      "median_ms": 45.2,
      "std_ms": 1.3,
      "runs": 5,
      "warmup": 2
    }
  },
  "tier2": {
    "bench_breakdown_cloned": {
      "wall_time_s": 30.1,
      "model_load_s": 0.0,
      "speaker_encode_s": 5.2,
      "text_encode_s": 1.1,
      "ttfb_s": 6.8,
      "diffusion_s": 21.5,
      "decode_s": 2.3,
      "latent_steps_per_sec": 1.49,
      "realtime_factor": 0.23,
      "audio_duration_s": 7.0,
      "quality_ok": true,
      "peak_memory_mb": 3200
    },
    "bench_scale_steps": {
      "points": [
        { "steps": 8, "diffusion_s": 5.4 },
        { "steps": 16, "diffusion_s": 10.7 },
        { "steps": 32, "diffusion_s": 21.5 },
        { "steps": 64, "diffusion_s": 43.1 }
      ],
      "scaling_exponent": 1.01
    },
    "bench_scale_seq_length": {
      "points": [
        { "seq_length": 100, "diffusion_s": 6.2 },
        { "seq_length": 200, "diffusion_s": 21.5 },
        { "seq_length": 400, "diffusion_s": 72.1 },
        { "seq_length": 640, "diffusion_s": 178.3 }
      ],
      "scaling_exponent": 1.82
    }
  },
  "tier3": {
    "case_a": {
      "wall_time_s": 12.5,
      "realtime_factor": 0.18,
      "audio_duration_s": 2.3,
      "quality_ok": true
    },
    "case_b": {
      "wall_time_s": 22.1,
      "realtime_factor": 0.24,
      "audio_duration_s": 5.3,
      "quality_ok": true
    },
    "case_c": {
      "wall_time_s": 35.8,
      "realtime_factor": 0.22,
      "audio_duration_s": 7.9,
      "quality_ok": true
    },
    "case_d": {
      "wall_time_s": 85.2,
      "realtime_factor": 0.19,
      "audio_duration_s": 16.2,
      "quality_ok": true
    }
  }
}
```

---

## Implementation Plan

### File: `benchmarks/run_benchmarks.py`

```
Usage:
  python benchmarks/run_benchmarks.py                    # Run all tiers
  python benchmarks/run_benchmarks.py --tier 1           # Microbenchmarks only
  python benchmarks/run_benchmarks.py --tier 2           # Pipeline benchmarks
  python benchmarks/run_benchmarks.py --tier 3           # Cross-impl standard
  python benchmarks/run_benchmarks.py --tier 1 --filter dit  # Filter by name
  python benchmarks/run_benchmarks.py --output results.json  # Save report
  python benchmarks/run_benchmarks.py --warmup 2 --runs 5    # Control iterations
  python benchmarks/run_benchmarks.py --no-quality-check     # Skip quality gates
```

### File: `benchmarks/compare.py`

Takes two JSON reports and prints a comparison table:

```
$ python benchmarks/compare.py baseline.json current.json

Component Microbenchmarks (Tier 1):
                          baseline    current    change
model_load               20400ms     20100ms     -1.5%
dit_forward_single        45.2ms      42.1ms     -6.9% ✅
dit_forward_cfg          132.4ms     128.7ms     -2.8% ✅
dac_decode               112.3ms     108.9ms     -3.0% ✅

Pipeline Benchmarks (Tier 2):
                          baseline    current    change
breakdown_cloned           30.1s       28.4s     -5.6% ✅
  speaker_encode            5.2s        4.9s     -5.8%
  text_encode               1.1s        1.0s     -9.1%
  diffusion                21.5s       20.3s     -5.6%
  decode                    2.3s        2.2s     -4.3%

Scaling:
  step_exponent             1.01        1.00      ✅ (linear)
  seq_exponent              1.82        1.85      ✅ (<2.0)

Cross-Implementation (Tier 3):
                          baseline    current    change
case_a                     12.5s       11.8s     -5.6% ✅
case_b                     22.1s       20.9s     -5.4% ✅
case_c                     35.8s       33.7s     -5.9% ✅
case_d                     85.2s       84.1s     -1.3%
```

Thresholds: ✅ >2% improvement, ⚠️ >5% regression, ❌ >10% regression

### File: `benchmarks/cross_impl_protocol.py`

Standalone script with no echo-tts-mlx imports. Defines:

- Standard test case specifications (text, speaker ref, parameters)
- JSON output schema and validation
- Reference audio download + caching
- `AbstractBenchmarkRunner` base class that implementations subclass

Other implementations (PyTorch CUDA, MPS, etc.) import this module and
implement `run_case()` for their backend.

---

## Profiling Hooks

For deeper analysis, the benchmark suite supports optional profiling:

- `--profile metal` — MLX Metal GPU trace (via `mx.metal.start_capture()`)
- `--profile py` — Python cProfile for CPU-side overhead
- `--profile memory` — Track memory at each diffusion step (per-step `peak_memory_mb`)

---

## CI Integration (future)

- Run Tier 1 + Tier 2 on every PR (< 5 min on M1)
- Store results as PR comment or artifact
- Alert on >10% regression in any Tier 2 benchmark
- Weekly full Tier 3 run with historical tracking
- Archive all `benchmark_results.json` files in `benchmarks/history/`
