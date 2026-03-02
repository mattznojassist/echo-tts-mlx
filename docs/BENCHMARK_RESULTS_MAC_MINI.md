# Echo-TTS MLX Benchmark Results — Mac mini (M4)

**Date:** 2026-03-01  
**Git SHA:** `b873b0a`  
**Implementation:** echo-tts-mlx v0.1.0  

## Machine

| Spec | Value |
|---|---|
| **Model** | Mac mini (2024) |
| **Chip** | Apple M4 |
| **CPU Cores** | 10 (4 performance + 6 efficiency) |
| **GPU Cores** | 10 |
| **Unified Memory** | 16 GB |
| **OS** | macOS 15.7.3 (Sequoia) |

## Software

| Component | Version |
|---|---|
| Python | 3.14.2 |
| MLX | 0.31.0 |
| dtype | float16 |

---

## Tier 1: Component Microbenchmarks

Median latency per component (warmup=2, runs=5 unless noted).

| Component | Median | Std Dev | Notes |
|---|---|---|---|
| **Model Load** | 48,552 ms (~48.5s) | ±22,923 ms | Cold-start, 3 runs, no warmup |
| **Text Encode** | 45.7 ms | ±2.9 ms | |
| **Speaker Encode** | 48.8 ms | ±1.5 ms | |
| **KV Cache Text** | 14.7 ms | ±0.1 ms | |
| **KV Cache Speaker** | 18.1 ms | ±0.5 ms | |
| **DiT Forward (single)** | 399 ms | ±1.0 ms | One denoising step, no CFG |
| **DiT Forward (3× CFG)** | 854 ms | ±2.7 ms | One step with text+speaker CFG batching |
| **PCA Encode** | 0.31 ms | ±0.08 ms | Negligible |
| **PCA Decode** | 0.23 ms | ±0.006 ms | Negligible |
| **DAC Encode** | 762 ms | ±6.2 ms | Autoencoder encode |
| **DAC Decode** | 1,679 ms | ±21.2 ms | Autoencoder decode (waveform synthesis) |

### Where Time Goes (32-step generation)

The diffusion loop dominates. For a 32-step generation at seq=200:
- **CFG phase** (first ~80% of steps): ~854ms/step × ~26 steps ≈ **22.2s**
- **Single phase** (last ~20%): ~399ms/step × ~6 steps ≈ **2.4s**
- **DAC decode:** ~1.7s
- **Encoding (text + speaker + KV):** ~0.13s
- **Total:** ~26–28s

PCA transforms are sub-millisecond and irrelevant to performance.

---

## Tier 2: Pipeline Benchmarks

### End-to-End Breakdown (seq=200, 32 steps)

| Metric | Unconditional | Voice-Cloned |
|---|---|---|
| **Wall Time** | 21.8s | 24.6s |
| **Speaker Encode** | — | 2.6s |
| **Text Encode** | 0.14s | 0.14s |
| **Diffusion** | 19.9s | 20.0s |
| **DAC Decode** | 1.8s | 1.8s |
| **TTFB** | 0.99s | 4.1s |
| **Audio Generated** | 1.6s | 1.6s |
| **Real-time Factor** | 0.072× | 0.064× |
| **Peak Memory** | 11,061 MB | 11,082 MB |
| **Active Memory** | 6,333 MB | 6,333 MB |

**TTFB (Time to First Byte):** 4.0s (cloned, median across dedicated TTFB benchmark)

### Scaling: Diffusion Steps

Steps scale linearly (exponent: **1.006**, nearly perfect linear).

| Steps | Diffusion Time | Per-Step |
|---|---|---|
| 8 | 4.9s | 614ms |
| 16 | 9.8s | 614ms |
| 32 | 19.7s | 617ms |
| 64 | 39.8s | 622ms |

### Scaling: Sequence Length

Sequence length scales sub-quadratically (exponent: **0.866**).

| Seq Length | Diffusion Time | Approx Audio Duration |
|---|---|---|
| 100 | 11.5s | ~0.9s |
| 200 | 19.9s | ~1.6s |
| 400 | 36.8s | ~7.5s |
| 640 | 57.1s | ~18s |

### Scaling: Speaker Reference Length

Speaker reference length has **minimal impact** on diffusion time. Longer references only increase the speaker encoding phase.

| Speaker Ref | Speaker Encode | Diffusion Time |
|---|---|---|
| 2s | 2.8s | 19.7s |
| 5s | 2.5s | 19.9s |
| 10s | 2.6s | 20.0s |
| 30s | 5.2s | 20.6s |

### Scaling: Text Length

Text length has **minimal impact** on diffusion time.

| Text Tokens | Text Encode | Diffusion Time |
|---|---|---|
| 10 | 0.05s | 19.9s |
| 50 | 0.06s | 20.1s |
| 200 | 0.24s | 20.9s |
| 500 | 0.23s | 21.5s |

---

## Tier 3: Cross-Implementation Standard Cases

All 32 steps, seed=0, cfg_text=3.0, cfg_speaker=8.0.  
Reference: synthetic fallback (LJ Speech URL returned 404).

| Case | Profile | Wall Time | Audio | RT Factor | Quality |
|---|---|---|---|---|---|
| **A** | Short unconditional (seq=100) | 55.2s | 0.9s | 0.017× | ✅ PASS |
| **B** | Short clone, 5s ref (seq=150) | 90.3s | 5.5s | 0.061× | ✅ PASS |
| **C** | Medium clone, 10s ref (seq=300) | 114.4s | 13.7s | 0.119× | ✅ PASS |
| **D** | Max length, 10s ref (seq=640) | 169.1s | 18.2s | 0.107× | ✅ PASS |

All quality gates passed (determinism, non-silence, duration).

---

## Key Takeaways

1. **Real-time factor: 0.06–0.12×** — generation is 8–16× slower than real-time on M4
2. **Bottleneck is DiT diffusion** — accounts for 80–90% of wall time
3. **Steps scale perfectly linearly** (exponent 1.006) — halving steps halves time
4. **Sequence length scales sub-quadratically** (exponent 0.87) — longer outputs are more efficient per second of audio
5. **Speaker/text conditioning are cheap** — reference length barely affects diffusion cost
6. **DAC decode is the second bottleneck** at ~1.7s (8% of a typical generation)
7. **Memory footprint: ~6.3 GB active, ~11 GB peak** — fits comfortably in 16 GB unified memory
8. **Model cold-start: ~48s** — one-time cost, amortized over multiple generations

### Performance Optimization Targets (for future work)

| Target | Potential Impact | Approach |
|---|---|---|
| DiT forward pass | High (80-90% of time) | Fused attention kernels, quantization, step distillation |
| Step count reduction | High (linear savings) | Fewer steps with better sampler (DPM++, consistency distillation) |
| DAC decode | Medium (8%) | Streaming decode, quantized DAC |
| Model load | Low (one-time) | Lazy loading, quantized weights |

---

*Raw JSON results: `benchmark_tier1.json`, `benchmark_tier2.json`, `benchmark_tier3.json`*
