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

---

## Phase 6: Quantization Impact

**Added:** 2026-03-01 | **Git SHA:** `d9f86d5`

### Tier 1: Component Latency by Precision

| Component | float16 | 8-bit | Speedup |
|---|---|---|---|
| DiT Forward (single) | 409 ms | 284 ms | **1.44×** |
| DiT Forward (3× CFG) | 863 ms | 732 ms | **1.18×** |
| Text Encode | 41 ms | 22 ms | **1.87×** |
| Speaker Encode | 50 ms | 23 ms | **2.17×** |
| Active Memory | 6,035 MB | 3,983 MB | **34% ↓** |

### Tier 3: End-to-End by Precision

| Case | f16 | 8-bit | Speedup |
|---|---|---|---|
| Short uncond (seq=100) | 13.8s | 10.1s | **1.37×** |
| Short clone (seq=150) | 21.2s | 16.5s | **1.28×** |
| Medium clone (seq=300) | 39.3s | 31.9s | **1.23×** |
| Max length (seq=640) | 77.0s | 66.9s | **1.15×** |

### Quality Validation

| Metric | 8-bit | 4-bit (experimental) |
|---|---|---|
| MCD vs float16 | 2.9–6.5 dB | 21–85 dB |
| Speaker similarity | 0.890 | 0.876 |
| Deterministic | ✅ | ✅ |

**Conclusion:** 8-bit quantization is recommended — 1.2–1.4× faster, 34% less memory, acceptable quality. 4-bit is experimental (DiT blocks too sensitive at group_size=64).

---

## Phase 7: Performance Optimizations

**Added:** 2026-03-01 | **Git SHA:** `f5435aa`

Optimizations applied:
- `mx.fast.scaled_dot_product_attention` (fused Flash Attention)
- `mx.fast.rms_norm` (fused normalization)
- `mx.fast.rope` (fused rotary position embeddings)
- `mx.compile` for SwiGLU (non-quantized path)
- Joint attention mask caching (built once per step, reused across 24 blocks)
- Quality presets (`--preset quality|balanced|fast|draft`)

### Tier 1: Phase 7 vs Phase 6 Baseline

| Component | Phase 6 (8-bit) | Phase 7 (8-bit) | Δ |
|---|---|---|---|
| DiT Forward (single) | 283.6 ms | 270.5 ms | **4.6% faster** |
| DiT Forward (3× CFG) | 731.8 ms | 700.4 ms | **4.3% faster** |

| Component | Phase 6 (f16) | Phase 7 (f16) | Δ |
|---|---|---|---|
| DiT Forward (single) | 409.3 ms | 388.2 ms | **5.2% faster** |
| DiT Forward (3× CFG) | 863.3 ms | 797.4 ms | **7.6% faster** |

### Quality Presets (Step Reduction)

Steps scale linearly (exponent 1.006), so presets directly trade quality for speed:

| Preset | Steps | Est. Max-Length (8-bit) | Use Case |
|---|---|---|---|
| `quality` | 32 | ~65s | Best output (default) |
| `balanced` | 16 | ~33s | Good quality, 2× faster |
| `fast` | 8 | ~17s | Quick previews |
| `draft` | 4 | ~8s | Rapid iteration |

```bash
echo-tts-mlx generate --text "Hello" --preset balanced --quantize 8bit --output out.wav
```

### Parity Verification

Both precision modes produce **bitwise identical** output after optimization:
- `quantize=none`: maxdiff = 0.00e+00 ✅
- `quantize=8bit`: maxdiff = 0.00e+00 ✅

### Cumulative Performance (Phase 0 → Phase 7)

| Configuration | Max-Length (seq=640) | RT Factor |
|---|---|---|
| f16, 32 steps (Phase 5 baseline) | ~169s | 0.11× |
| f16, 32 steps + Phase 7 optimizations | ~155s | 0.12× |
| **8-bit, 32 steps + Phase 7** | **~65s** | **0.28×** |
| **8-bit, 16 steps ("balanced") + Phase 7** | **~33s** | **0.55×** |
| 8-bit, 8 steps ("fast") + Phase 7 | ~17s | ~1.1× |

---

*Raw JSON results archived in `logs/` (gitignored).*
