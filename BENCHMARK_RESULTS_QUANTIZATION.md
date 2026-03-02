# Phase 6: Quantization Benchmarks & Quality Validation

## Executive Summary

We implemented and validated 8-bit and 4-bit quantization for `echo-tts-mlx`.

**Conclusion:** We are shipping **8-bit** as the supported quantization mode. It reduces active memory by 34% (saving ~2GB) while preserving speaker identity and intelligibility, and provides a ~15-30% speedup in DiT forward passes. **4-bit** is being marked as experimental/unsupported; while it saves 48% memory, the diffusion trajectory diverges catastrophically causing severe audio degradation.

---

## 1. Memory Reduction

Active memory required for generation (measured at runtime):
- **f16 (baseline):** 6,035 MB
- **8-bit:** 3,983 MB (**-34%**, saves ~2.05 GB)
- **4-bit:** 3,165 MB (**-48%**, saves ~2.87 GB)

---

## 2. Quality Validation

We measured audio degradation against the f16 baseline using Mel Cepstral Distortion (MCD) and Speaker Similarity (Resemblyzer cosine similarity against the original voice reference).

| Mode | Short Uncond (MCD) | Medium Uncond (MCD) | Cloned (MCD) | Speaker Sim (vs Ref) |
|------|--------------------|---------------------|--------------|----------------------|
| f16  | baseline           | baseline            | baseline     | 0.864                |
| 8bit | 6.49 dB            | 3.86 dB             | 2.91 dB      | **0.890**            |
| 4bit | 48.19 dB (FAIL)    | 85.42 dB (FAIL)     | 21.28 dB (FAIL)| 0.876                |

**Notes on Quality:**
- **8-bit:** Output remains highly intelligible. Interestingly, Resemblyzer scored the 8-bit cloned output as *more* similar to the original reference than the f16 baseline. The MCD scores (2.9-6.5 dB) indicate some spectral shift, but it is acceptable for the memory savings.
- **4-bit:** Catastrophic failure. MCD scores of 20-85 dB indicate the diffusion process produces entirely different (and degraded) audio structures. The DiT blocks in this architecture are too sensitive to 4-bit precision at `group_size=64`.

---

## 3. Performance (Tier 1)

Micro-benchmarks showing the speedup of quantized DiT forward passes (sequence length 200).

| Operation | f16 Median (ms) | 8-bit Median (ms) | Speedup |
|-----------|-----------------|-------------------|---------|
| `bench_dit_forward_single` | 409.3 ms | 283.6 ms | **1.44x** faster |
| `bench_dit_forward_cfg` | 863.3 ms | 731.8 ms | **1.18x** faster |

---

## 4. Test Suite

- **144 / 144 tests passed** (including the new quantization and parity tests).
- Mathematical parity is preserved (`mx.array_equal` is exactly True when comparing the refactored unquantized path to the old architecture).

## Next Steps
- Update README to document `--quantize 8bit` usage.
- 4-bit remains in the codebase as an experimental flag for future research (e.g., trying larger group sizes or mixed-layer policies).