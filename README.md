# Echo-TTS MLX

> Echo-TTS inference on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

An MLX port of [Echo-TTS](https://github.com/jordandare/echo-tts) — a diffusion-based multi-speaker text-to-speech model. Generates high-quality 44.1 kHz speech from text, optionally cloning a speaker from a reference audio clip.

**Status:** ✅ Complete (v1.0.0) — full-featured MLX inference with 8-bit quantization

## Features

- Native Apple Silicon inference (M1/M2/M3/M4)
- No PyTorch dependency at runtime
- Speaker cloning from reference audio (optional)
- Dual classifier-free guidance (text + speaker)
- Comprehensive benchmark suite (3 tiers)
- 92%+ test coverage on all core components (137 tests)
- CLI and Python API

## Requirements

- macOS with Apple Silicon (M1+)
- Python >= 3.10
- MLX >= 0.31.0

## Installation

```bash
# From source
pip install .

# With conversion tools (requires PyTorch)
pip install ".[convert]"

# Development
pip install ".[dev]"
```

## Quick Start

```bash
# 1. Convert local upstream checkpoints
echo-tts-mlx convert \
  --dit weights/upstream/dit_model.safetensors \
  --dac weights/upstream/dac_model.safetensors \
  --pca weights/upstream/pca_state.safetensors \
  --output ./weights/converted/

# 2. Generate speech
echo-tts-mlx generate \
  --text "Hello, this is Echo TTS running on Apple Silicon." \
  --output out.wav \
  --weights ./weights/converted \
  --seed 42

# 3. Optional speaker-conditioned generation
echo-tts-mlx generate \
  --text "Hello, this is Echo TTS running on Apple Silicon." \
  --speaker ref_audio.wav \
  --output out_speaker.wav \
  --weights ./weights/converted \
  --seed 42

# 4. Quantized generation (runtime quantization)
echo-tts-mlx generate \
  --text "Quantized inference test." \
  --output out_q8.wav \
  --weights ./weights/converted \
  --quantize 8bit

# 5. Save quantized checkpoint package for faster future loads
echo-tts-mlx convert \
  --output ./weights/converted \
  --quantize 8bit \
  --save-quantized ./weights/quantized-8bit
```

## Python API

```python
from echo_tts_mlx import EchoTTS

model = EchoTTS.from_pretrained("./weights/converted", dtype="float16")

audio = model.generate(
    text="Hello, this is a test.",
    speaker_audio=None,  # or np.ndarray loaded from a reference clip
    num_steps=32,
    cfg_scale_text=3.0,
    cfg_scale_speaker=8.0,
    seed=42,
)

model.save_audio(audio, "out.wav")
```

## Benchmarks

Baseline results on Mac mini (M4, 16GB, MLX 0.31.0, float16). Full results in [`docs/BENCHMARK_RESULTS_MAC_MINI.md`](docs/BENCHMARK_RESULTS_MAC_MINI.md).

### Component Latency (Tier 1)

| Component | Median |
|---|---|
| DiT Forward (3× CFG) | 854 ms/step |
| DiT Forward (single) | 399 ms/step |
| DAC Decode | 1,679 ms |
| DAC Encode | 762 ms |
| Model Cold Load | 48.5 s |

### End-to-End Generation (Tier 3)

| Case | Profile | Wall Time | Audio | RT Factor |
|---|---|---|---|---|
| Short unconditional | seq=100, 32 steps | 55s | 0.9s | 0.017× |
| Short clone (5s ref) | seq=150, 32 steps | 90s | 5.5s | 0.061× |
| Medium clone (10s ref) | seq=300, 32 steps | 114s | 13.7s | 0.119× |
| Max length (10s ref) | seq=640, 32 steps | 169s | 18.2s | 0.107× |

### Scaling Characteristics (Tier 2)

- **Diffusion steps:** Scale linearly (exponent 1.006) — halving steps halves time
- **Sequence length:** Sub-quadratic scaling (exponent 0.87)
- **Speaker/text length:** Minimal impact on diffusion time
- **Memory:** ~6.3 GB active, ~11 GB peak

### Quantization Impact (8-bit vs float16)

| Component | float16 | 8-bit | Speedup |
|---|---|---|---|
| DiT Forward (single) | 409 ms | 284 ms | **1.44×** |
| DiT Forward (3× CFG) | 863 ms | 732 ms | **1.18×** |
| Text Encode | 41 ms | 22 ms | **1.87×** |
| Speaker Encode | 50 ms | 23 ms | **2.17×** |
| Active Memory | 6,035 MB | 3,983 MB | **34% ↓** |

> **4-bit (experimental):** Similar speed gains to 8-bit but with significant quality degradation (MCD 21–85 dB vs baseline). Not recommended for production use.

### Running Benchmarks

```bash
# Component microbenchmarks
python -m benchmarks.run_benchmarks --tier 1 --output tier1.json

# Quantized benchmarks
python -m benchmarks.run_benchmarks --tier 1 --quantize 8bit --output tier1_8bit.json

# Pipeline + scaling sweeps (~40 min)
python -m benchmarks.run_benchmarks --tier 2 --output tier2.json

# Cross-implementation standard cases
python -m benchmarks.run_benchmarks --tier 3 --output tier3.json

# Compare two runs
python -m benchmarks.compare baseline.json current.json
```

## Test Coverage

137 tests, all core components at 92%+ coverage:

| Module | Coverage |
|---|---|
| `tokenizer.py` | 100% |
| `sampler.py` | 98% |
| `utils.py` | 98% |
| `config.py` | 96% |
| `model.py` | 95% |
| `autoencoder.py` | 94% |
| `pipeline.py` | 92% |
| `pca.py` | 92% |

```bash
# Run tests
pip install ".[dev]"
pytest

# Run with coverage
pytest --cov=src/echo_tts_mlx --cov-report=term-missing
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — pipeline overview, model structure, weight format
- [Quantization Guide](docs/QUANTIZATION.md) — usage, quality measurements, what gets quantized
- [Benchmark Spec](docs/BENCHMARK_SPEC.md) — benchmark methodology and tier definitions
- [Benchmark Results](docs/BENCHMARK_RESULTS_MAC_MINI.md) — baseline Mac mini M4 results
- [Full Spec](docs/SPEC.md) — complete implementation specification

## Future Work (Experimental)

These are research directions, not blocking issues:

- **Performance optimization** — Fused attention kernels, step distillation, streaming DAC decode
- **Tail pitch investigation** — F0 instability in final ~2s of generated audio (also present in upstream PyTorch)
- **4-bit quantization** — Currently experimental; DiT blocks are too sensitive at group_size=64. Possible approaches: larger group sizes, MLP-only quantization, or mixed 4/8-bit per-layer policies

## License

Code: MIT

Model weights and generated audio: [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (inherited from upstream Echo-TTS and Fish Speech S1-DAC).

## Credits

- [Echo-TTS](https://github.com/jordandare/echo-tts) by Jordan Darefsky
- [Fish Speech S1-DAC](https://github.com/fishaudio/fish-speech) by Fish Audio
- [MLX](https://github.com/ml-explore/mlx) by Apple

### Built With AI

This project was developed using an AI-assisted workflow:

- **Spec & Validation:** Claude Opus 4.6 (high reasoning)
- **Implementation:** GPT-5.3-Codex (high reasoning)
- **Orchestration:** [@mznoj](https://github.com/mznoj) & [@mattznojassist](https://github.com/mattznojassist) ([OpenClaw](https://openclaw.ai))
