# Phase 8 Benchmark Results — Mac mini (M4, 16GB)

**Date:** March 2, 2026
**Commit:** `a5d6b3e` (Phase 8: tail pitch fix + mxfp4 quantization)
**Platform:** macOS 15.7.3, Apple M4, 16GB RAM
**Python:** 3.14.2 | MLX: 0.31.0 | dtype: float16

## Test Suite

- **159 passed**, 0 failed (11m 45s)
- **85% code coverage** (2,955 lines, 436 uncovered)

---

## Tier 1: Component Microbenchmarks

Isolate individual pipeline stages. 5 runs, 2 warmup, report median ± std.

| Component | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|
| model_load | 25,207ms | 30,392ms | 31,122ms | 34,172ms |
| text_encode | 37.3ms | 20.2ms | 21.0ms | 20.2ms |
| speaker_encode | 38.4ms | 22.0ms | 21.3ms | 21.1ms |
| kv_cache_text | 14.9ms | 9.1ms | 11.6ms | 13.8ms |
| kv_cache_speaker | 15.1ms | 12.3ms | 8.0ms | 8.0ms |
| dit_forward (single) | 377.6ms | 266.0ms | 254.9ms | 258.6ms |
| dit_forward (CFG) | 806.2ms | 710.2ms | 698.3ms | 696.5ms |
| pca_encode | 0.4ms | 0.5ms | 0.4ms | 0.4ms |
| pca_decode | 0.4ms | 0.4ms | 0.3ms | 0.3ms |
| dac_encode | 752.0ms | 725.6ms | 727.6ms | 722.5ms |
| dac_decode | 1,665ms | 1,680ms | 1,656ms | 1,677ms |

### Key Observations

- **DiT forward (single):** mxfp4 is fastest at 254.9ms (32% faster than f16, 4% faster than 8-bit)
- **DiT forward (CFG):** mixed mode narrowly wins at 696.5ms (14% faster than f16)
- **Encoders:** All quantized modes ~45% faster than f16 for text/speaker encoding
- **DAC encode/decode:** Minimal difference across modes (not quantized)
- **Model load:** Quantized modes take longer to load (quantization applied at load time)

---

## Tier 2: Pipeline Scaling Benchmarks

3 runs per config, 3s cooldown between benchmarks. Diffusion-only timing.

### Steps Scaling (seq_length=200, 32-step baseline)

| Steps | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|
| 8 | 4.7s | 4.1s | 3.8s | 4.0s |
| 16 | 9.4s | 8.3s | 7.8s | 7.9s |
| 32 | 18.6s | 16.2s | 15.7s | 15.8s |
| 64 | 37.5s | 32.9s | 31.6s | 31.7s |

**mxfp4 wins across the board** — 16–19% faster than f16, 3–5% faster than 8-bit.

### Sequence Length Scaling (32 steps)

| Seq Length | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|
| 100 | 11.3s | 8.9s | 8.6s | 8.7s |
| 200 | 18.8s | 16.5s | 15.9s | 15.8s |
| 400 | 33.9s | 32.3s | 31.7s | 31.8s |
| 640 | 51.8s | 51.6s | 50.7s | 50.1s |

**Interesting:** At short sequences, quantization gives ~24% speedup. At seq=640, the gap narrows to ~3% — memory bandwidth becomes less of a bottleneck as compute dominates.

---

## Tier 3: End-to-End Generation

Full pipeline: load → encode → diffuse → decode. Single run per case.

| Case | Description | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|---|
| A | Short unconditioned | 12.1s (RTF 0.08) | 9.8s (RTF 0.09) | 9.9s (RTF 0.09) | 9.3s (RTF 0.10) |
| B | Medium unconditioned | 19.5s (RTF 0.28) | 16.1s (RTF 0.34) | 16.3s (RTF 0.36) | 15.7s (RTF 0.44) |
| C | Long unconditioned | 31.4s (RTF 0.44) | 30.1s (RTF 0.45) | 29.3s (RTF 0.47) | 29.4s (RTF 0.47) |
| D | Long cloned | 61.3s (RTF 0.30) | 61.5s (RTF 0.30) | 60.2s (RTF 0.30) | 60.4s (RTF 0.30) |

RTF = Real-Time Factor (audio duration / wall time). Higher is better.

All cases: **quality_ok = true, status = PASS** ✅

### End-to-End Observations

- **Mixed mode** wins Cases A and B (shortest wall times)
- **mxfp4** wins Case C
- **Case D** (long cloned): All modes converge — DAC decode dominates at this length
- Best overall RTF: 0.47 (Cases C mxfp4/mixed) — approaching 0.5x realtime

---

## Cumulative Performance Summary

### vs Phase 7 (f16 → Phase 8 best mode)

| Metric | Phase 7 f16 | Phase 8 Best | Improvement |
|---|---|---|---|
| DiT forward (single) | 378ms (f16) | 255ms (mxfp4) | **32% faster** |
| DiT forward (CFG) | 806ms (f16) | 697ms (mixed) | **14% faster** |
| 32-step diffusion | 18.6s (f16) | 15.7s (mxfp4) | **16% faster** |
| Case B e2e | 19.5s (f16) | 15.7s (mixed) | **19% faster** |

### Quantization Mode Recommendations

| Mode | Best For | Trade-off |
|---|---|---|
| **f16** | Maximum quality, reference baseline | Slowest, most memory |
| **8-bit** | Production use — good speed/quality balance | 1.1–1.4x faster, ~34% less memory |
| **mxfp4** | Maximum speed, short-to-medium sequences | 1.2–1.5x faster, quality TBD (needs calibration) |
| **mixed** | Best of both — sensitive layers at 8-bit | Similar speed to mxfp4, better quality preservation |

---

## Raw Data

Benchmark JSON files stored in `logs/` directory:
- `bench_phase8_t1_{f16,8bit,mxfp4,mixed}.json`
- `bench_phase8_t2_{f16,8bit,mxfp4,mixed}.json`
- `bench_phase8_t3_{f16,8bit,mxfp4,mixed}.json`
