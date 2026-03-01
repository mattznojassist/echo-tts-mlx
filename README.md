# Echo-TTS MLX

> Echo-TTS inference on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).

An MLX port of [Echo-TTS](https://github.com/jordandare/echo-tts) — a diffusion-based multi-speaker text-to-speech model. Generates high-quality 44.1 kHz speech from text, optionally cloning a speaker from a reference audio clip.

**Status:** 🚧 In development (Phase 5 — CLI, packaging, polish)

## Features

- Native Apple Silicon inference (M1/M2/M3/M4)
- No PyTorch dependency at runtime
- Speaker cloning from reference audio (optional)
- Dual classifier-free guidance (text + speaker)
- Quantization CLI/API plumbing (`8bit`/`4bit` reserved; not implemented yet)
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
```

## Python API

```python
from echo_tts_mlx import EchoTTS
import mlx.core as mx

model = EchoTTS.from_pretrained("./weights/converted", dtype=mx.float16, quantize="none")

audio = model.generate(
    text="Hello, this is a test.",
    speaker_audio=None,  # or np.ndarray loaded from a reference clip
    num_steps=40,
    cfg_scale_text=3.0,
    cfg_scale_speaker=8.0,
    seed=42,
)

model.save_audio(audio, "out.wav")
```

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
