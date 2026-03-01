# Echo-TTS Benchmark Specification

## Goals

1. **Track MLX performance** across code changes, optimizations, and hardware
2. **Enable cross-implementation comparison** (MLX vs PyTorch CUDA vs PyTorch MPS)
3. **Identify bottlenecks** by profiling individual pipeline stages
4. **Regression detection** — catch performance regressions on commit

---

## Benchmark Tiers

### Tier 1: Component Microbenchmarks

Isolate individual pipeline stages. Run each N times (default 5), report
median ± std. All use fixed inputs (deterministic, no randomness).

| Benchmark | What it measures | Fixed inputs |
|---|---|---|
| `bench_text_encode` | Text encoder throughput | 50-token text input |
| `bench_speaker_encode` | Speaker encoder + patching | 10s reference audio (pre-loaded as latents) |
| `bench_kv_cache_text` | Text KV projection across 24 layers | Pre-encoded text hidden states |
| `bench_kv_cache_speaker` | Speaker KV projection across 24 layers | Pre-encoded speaker hidden states |
| `bench_dit_forward_single` | Single DiT forward pass (no CFG) | Fixed latents (1, 200, 80) + pre-computed KV |
| `bench_dit_forward_cfg` | Batched 3-way CFG forward pass | Fixed latents (3, 200, 80) + pre-computed KV |
| `bench_pca_encode` | PCA encode (1024→80) | Fixed DAC latents (1, 1024, 200) |
| `bench_pca_decode` | PCA decode (80→1024) | Fixed diffusion latents (1, 200, 80) |
| `bench_dac_encode` | DAC autoencoder encode | 10s audio waveform |
| `bench_dac_decode` | DAC autoencoder decode | Fixed quantized latents (1, 1024, 200) |
| `bench_timestep_embedding` | Timestep embedding computation | Batch of 3 timestep values |
| `bench_adaln` | Single AdaLN modulation | Fixed hidden states + conditioning |

### Tier 2: Pipeline Benchmarks

End-to-end generation with realistic inputs. Report wall-clock time and
derived metrics. Run 3 times, report median.

| Benchmark | Configuration | Key metric |
|---|---|---|
| `bench_e2e_unconditional_short` | No speaker, seq=100, 32 steps | Total seconds, latent-steps/sec |
| `bench_e2e_unconditional_long` | No speaker, seq=640, 32 steps | Total seconds, latent-steps/sec |
| `bench_e2e_cloned_short` | 5s speaker ref, seq=100, 32 steps | Total seconds, encode/generate/decode split |
| `bench_e2e_cloned_medium` | 10s speaker ref, seq=200, 32 steps | Total seconds, encode/generate/decode split |
| `bench_e2e_cloned_long` | 10s speaker ref, seq=640, 32 steps | Total seconds, encode/generate/decode split |
| `bench_e2e_steps_sweep` | 10s ref, seq=200, steps=[8,16,32,64] | Seconds per step count |

### Tier 3: Cross-Implementation Comparison

Standardized protocol that any Echo-TTS implementation can run. Outputs a
JSON report with a fixed schema so results can be compared across backends.

**Standard test cases:**

```
Case A: "Hello world" — minimal text, no speaker, seq=100, 32 steps
Case B: Short clone — 5s speaker ref, 20-word text, seq=150, 32 steps
Case C: Long clone — 10s speaker ref, 40-word text, seq=300, 32 steps
Case D: Max length — 10s speaker ref, 40-word text, seq=640, 32 steps
```

**Standard text prompts (fixed across all implementations):**

```
Case A: "[S1] Hello world."
Case B: "[S1] The quick brown fox jumps over the lazy dog near the riverbank on a warm summer afternoon."
Case C: "[S1] In the beginning, there was nothing but silence. Then came the sound, a low hum that grew louder and louder until it filled every corner of the room. Nobody could explain where it came from, but everyone agreed it was beautiful."
Case D: Same as Case C
```

**Standard speaker reference:** A canonical 10s WAV file shipped with the
benchmark suite (or downloaded from a fixed URL). All implementations must
use the same reference audio.

---

## Metrics

### Per-run metrics

| Metric | Unit | Description |
|---|---|---|
| `wall_time_s` | seconds | Total wall-clock time |
| `speaker_encode_s` | seconds | Time to encode speaker reference |
| `text_encode_s` | seconds | Time to encode text + build KV caches |
| `diffusion_s` | seconds | Time for all Euler sampling steps |
| `decode_s` | seconds | Time for PCA decode + DAC decode |
| `latent_steps_per_sec` | steps/s | `num_steps / diffusion_s` |
| `realtime_factor` | ratio | `audio_duration_s / wall_time_s` (>1 = faster than realtime) |
| `peak_memory_mb` | MB | Peak memory usage during generation |
| `audio_duration_s` | seconds | Duration of output audio |

### Derived comparison metrics

| Metric | Description |
|---|---|
| `speedup_vs_baseline` | Ratio vs a reference implementation/run |
| `memory_efficiency` | `audio_duration_s / peak_memory_mb` |
| `step_scaling` | How `diffusion_s` scales with `num_steps` (should be linear) |
| `seq_scaling` | How `diffusion_s` scales with `sequence_length` (expect ~quadratic from attention) |

---

## Output Format

JSON report file: `benchmark_results.json`

```json
{
  "metadata": {
    "implementation": "echo-tts-mlx",
    "version": "0.1.0",
    "backend": "mlx",
    "device": "Apple M1 Pro",
    "os": "macOS 15.x",
    "dtype": "float16",
    "timestamp": "2026-03-01T12:00:00Z",
    "git_sha": "abc123"
  },
  "tier1": {
    "bench_dit_forward_single": {
      "median_ms": 45.2,
      "std_ms": 1.3,
      "runs": 5
    }
  },
  "tier2": {
    "bench_e2e_cloned_medium": {
      "wall_time_s": 30.1,
      "speaker_encode_s": 5.2,
      "text_encode_s": 1.1,
      "diffusion_s": 21.5,
      "decode_s": 2.3,
      "latent_steps_per_sec": 1.49,
      "realtime_factor": 0.23,
      "audio_duration_s": 7.0,
      "peak_memory_mb": 3200
    }
  },
  "tier3": {
    "case_a": { "wall_time_s": 12.5, "realtime_factor": 0.18 },
    "case_b": { "wall_time_s": 22.1, "realtime_factor": 0.24 },
    "case_c": { "wall_time_s": 35.8, "realtime_factor": 0.22 },
    "case_d": { "wall_time_s": 85.2, "realtime_factor": 0.19 }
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
  python benchmarks/run_benchmarks.py --tier 2           # Pipeline only
  python benchmarks/run_benchmarks.py --tier 3           # Cross-impl standard
  python benchmarks/run_benchmarks.py --tier 1 --filter dit  # Filter by name
  python benchmarks/run_benchmarks.py --output results.json  # Save report
  python benchmarks/run_benchmarks.py --compare old.json     # Compare to baseline
  python benchmarks/run_benchmarks.py --warmup 2 --runs 5    # Control iterations
```

### File: `benchmarks/compare.py`

Takes two JSON reports and prints a comparison table:

```
$ python benchmarks/compare.py baseline.json current.json

                          baseline    current    change
dit_forward_single        45.2ms      42.1ms     -6.9% ✅
dit_forward_cfg          132.4ms     128.7ms     -2.8% ✅
e2e_cloned_medium         30.1s       28.4s      -5.6% ✅
e2e_cloned_long           82.3s       84.1s      +2.2% ⚠️
```

### File: `benchmarks/cross_impl_protocol.py`

Standalone script with no echo-tts-mlx imports. Defines the standard test
cases and expected output schema. Other implementations (PyTorch CUDA, MPS,
etc.) can copy this file and implement the `run_case()` function for their
backend.

---

## Profiling Hooks

For deeper analysis, the benchmark suite should support optional profiling:

- `--profile metal` — MLX Metal GPU trace (via `mx.metal.start_capture()`)
- `--profile py` — Python cProfile for CPU-side overhead
- `--profile memory` — Track memory at each diffusion step

---

## CI Integration (future)

- Run Tier 1 + Tier 2 on every PR (< 5 min on M1)
- Store results as PR comment or artifact
- Alert on >10% regression in any Tier 2 benchmark
- Weekly full Tier 3 run with historical tracking
