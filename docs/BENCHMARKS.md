# Benchmark Results

Current benchmark summary for Echo-TTS MLX on Mac mini (M4, 16GB).

## Environment

- Date: March 2, 2026
- Platform: macOS 15.7.3, Apple M4, 16GB unified memory
- Python: 3.14.2
- MLX: 0.31.0
- dtype: float16

## Validation Snapshot

- Test suite: 159 passed, 0 failed
- Coverage: 85% (2,955 lines, 436 uncovered)

## Tier 1: Component Microbenchmarks

Median latencies.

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

## Tier 2: Diffusion Scaling

### Steps scaling (seq_length=200)

| Steps | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|
| 8 | 4.7s | 4.1s | 3.8s | 4.0s |
| 16 | 9.4s | 8.3s | 7.8s | 7.9s |
| 32 | 18.6s | 16.2s | 15.7s | 15.8s |
| 64 | 37.5s | 32.9s | 31.6s | 31.7s |

### Sequence-length scaling (32 steps)

| Seq Length | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|
| 100 | 11.3s | 8.9s | 8.6s | 8.7s |
| 200 | 18.8s | 16.5s | 15.9s | 15.8s |
| 400 | 33.9s | 32.3s | 31.7s | 31.8s |
| 640 | 51.8s | 51.6s | 50.7s | 50.1s |

## Tier 3: End-to-End Generation

| Case | Description | f16 | 8-bit | mxfp4 | mixed |
|---|---|---|---|---|---|
| A | Short unconditioned | 12.1s (RTF 0.08) | 9.8s (RTF 0.09) | 9.9s (RTF 0.09) | 9.3s (RTF 0.10) |
| B | Medium unconditioned | 19.5s (RTF 0.28) | 16.1s (RTF 0.34) | 16.3s (RTF 0.36) | 15.7s (RTF 0.44) |
| C | Long unconditioned | 31.4s (RTF 0.44) | 30.1s (RTF 0.45) | 29.3s (RTF 0.47) | 29.4s (RTF 0.47) |
| D | Long cloned | 61.3s (RTF 0.30) | 61.5s (RTF 0.30) | 60.2s (RTF 0.30) | 60.4s (RTF 0.30) |

All Tier 3 quality gates passed.

## Blockwise Generation

> Benchmarks pending refresh after post-review blockwise fixes.

| Config | Wall Time (s) | TTFB Diffusion (s) | TTFB Audio (s) | Overhead vs Standard |
|---|---|---|---|---|
| Standard 640 frames | - | - | - | 1.0x |
| Blockwise [128, 512] | - | - | - | - |
| Blockwise [64, 256, 320] | - | - | - | - |
| Blockwise [64, 128, 128, 320] | - | - | - | - |

## Mode Guidance

| Mode | Recommended Use |
|---|---|
| f16 | Quality baseline |
| 8-bit | Stable production default |
| mxfp4 | Fastest for short/medium diffusion |
| mixed | Best blend of speed and quality retention |

---

## Methodology

### Tiers

- **Tier 1 — Component microbenchmarks:** Isolate individual pipeline stages (text encode, DiT forward, DAC decode, etc). 2 warmup runs + 5 measured runs, median reported.
- **Tier 2 — Pipeline scaling:** End-to-end generation with step and sequence-length sweeps. 3 measured runs, 3s cooldown between benchmarks to avoid thermal throttling.
- **Tier 3 — Cross-implementation standard:** Fixed test cases (A–D) with standardized text, speaker refs, and parameters for comparing across backends (MLX, CUDA, MPS).

### MLX Timing

MLX uses lazy evaluation — operations build a computation graph but don't execute until `mx.eval()`. All timing measurements include an `mx.eval()` barrier to capture actual GPU execution time.

### Quality Gates

Every benchmark producing audio verifies: deterministic output (same seed = identical bytes), non-silence (peak > 0.01), and minimum duration (> 0.5s).

### Running Benchmarks

```bash
python benchmarks/run_benchmarks.py                    # All tiers
python benchmarks/run_benchmarks.py --tier 1           # Microbenchmarks only
python benchmarks/run_benchmarks.py --tier 3           # Cross-impl standard
python benchmarks/run_benchmarks.py --output results.json
python benchmarks/compare.py baseline.json current.json  # Compare two runs
```

## Raw Data

- Raw benchmark JSON files are in `logs/` (gitignored)
- Historical snapshots and reports are archived in `logs/`
