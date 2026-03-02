# Echo-TTS MLX

> Echo-TTS inference on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

An MLX port of [Echo-TTS](https://github.com/jordandare/echo-tts), a diffusion-based multi-speaker text-to-speech model. It generates 44.1 kHz speech from text with optional speaker cloning from a reference clip.

**Status:** `v1.0.0` (production/stable)

## Features

- Native Apple Silicon inference (M1/M2/M3/M4)
- No PyTorch runtime dependency
- Optional speaker cloning from reference audio
- Dual classifier-free guidance (text + speaker)
- Quantization modes: `none`, `8bit`, `4bit` (experimental), `mxfp4`, `mixed`
- Quality presets: `quality`, `balanced`, `fast`, `draft`
- Tail trimming modes: `latent`, `energy`, `f0`
- Benchmark suite (3 tiers)
- `python -m echo_tts_mlx` CLI entrypoint
- 159 tests and 85% code coverage

## Requirements

- macOS with Apple Silicon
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
# 1) Convert upstream checkpoints
# (defaults are weights/upstream/*.safetensors -> weights/converted)
echo-tts-mlx convert \
  --dit weights/upstream/dit_model.safetensors \
  --dac weights/upstream/dac_model.safetensors \
  --pca weights/upstream/pca_state.safetensors \
  --output weights/converted

# 2) Generate speech
echo-tts-mlx generate \
  --text "Hello, this is Echo-TTS on Apple Silicon." \
  --output out.wav \
  --weights weights/converted \
  --preset balanced \
  --trim-mode f0 \
  --seed 42

# 3) Speaker-conditioned generation
echo-tts-mlx generate \
  --text "This sample uses reference voice conditioning." \
  --speaker ref.wav \
  --output out_clone.wav \
  --weights weights/converted \
  --quantize mixed \
  --preset quality

# 4) Save a quantized checkpoint package
echo-tts-mlx convert \
  --output weights/converted \
  --quantize 8bit \
  --save-quantized weights/quantized-8bit

# 5) Module entrypoint (equivalent CLI)
python -m echo_tts_mlx info --weights weights/converted
```

## Python API

```python
from echo_tts_mlx import EchoTTS

pipe = EchoTTS.from_pretrained(
    "weights/converted",
    dtype="float16",
    quantize="mixed",  # none | 8bit | 4bit | mxfp4 | mixed
)

audio = pipe.generate(
    text="Hello from Echo-TTS MLX.",
    speaker_audio=None,
    sequence_length=200,
    num_steps=16,
    cfg_scale_text=3.0,
    cfg_scale_speaker=8.0,
    truncation_factor=0.8,
    trim_latents=True,
    trim_mode="f0",  # latent | energy | f0
    seed=42,
)

pipe.save_audio(audio, "out.wav")
```

## Quantization Guidance

| Mode | When To Use |
|---|---|
| `none` | Baseline float16 quality |
| `8bit` | Stable production default |
| `4bit` | Experimental only |
| `mxfp4` | Fastest short/medium diffusion workloads |
| `mixed` | Speed/quality tradeoff with sensitive layers at 8-bit |

## Benchmarks (Mac mini M4, 16GB)

Source: Phase 8 benchmark run (March 2, 2026).

### Validation

- 159 tests passed
- 85% code coverage

### Tier 1 Highlights

| Metric | f16 | Best Quantized |
|---|---|---|
| DiT forward (single) | 377.6ms | 254.9ms (`mxfp4`) |
| DiT forward (CFG) | 806.2ms | 696.5ms (`mixed`) |
| Text encode | 37.3ms | 20.2ms (`8bit`/`mixed`) |
| Speaker encode | 38.4ms | 21.1ms (`mixed`) |

### Tier 3 Highlights (End-to-End)

| Case | f16 | Best Quantized |
|---|---|---|
| Short unconditioned | 12.1s | 9.3s (`mixed`) |
| Medium unconditioned | 19.5s | 15.7s (`mixed`) |
| Long unconditioned | 31.4s | 29.3s (`mxfp4`) |
| Long cloned | 61.3s | 60.2s (`mxfp4`) |

Full tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Testing

```bash
pytest
pytest --cov=src/echo_tts_mlx --cov-report=term-missing
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Audio Quality](docs/AUDIO_QUALITY.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Benchmark Specification](docs/BENCHMARK_SPEC.md)
- [Quantization Guide](docs/QUANTIZATION.md)
- [Archived Specs and Reports](docs/specs/)

## Roadmap

- Further diffusion and decode performance optimization
- Optional streaming decode path
- Extended quantization calibration for `mxfp4`/`mixed`

## License

Code: MIT

Model weights and generated audio: [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (inherited from upstream Echo-TTS and Fish Speech S1-DAC).

## Credits

- [Echo-TTS](https://github.com/jordandare/echo-tts) by Jordan Darefsky
- [Fish Speech S1-DAC](https://github.com/fishaudio/fish-speech) by Fish Audio
- [MLX](https://github.com/ml-explore/mlx) by Apple

### Built With AI

This project was developed using an AI-assisted workflow:

- Spec and validation: Claude Opus 4.6
- Implementation: GPT-5.3-Codex
- Orchestration: [@mznoj](https://github.com/mznoj) and [@mattznojassist](https://github.com/mattznojassist) via [OpenClaw](https://openclaw.ai)
