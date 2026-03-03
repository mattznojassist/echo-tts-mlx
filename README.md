# Echo-TTS MLX

> Multi-speaker text-to-speech with **voice cloning** from reference audio.

An MLX port of [Echo-TTS](https://github.com/jordandare/echo-tts) by [Jordan Darefsky](https://jordandarefsky.com) — a diffusion-based TTS model that generates high-quality 44.1 kHz speech conditioned on text and optional speaker reference clips.

**Model:** [jordand/echo-tts-base](https://huggingface.co/jordand/echo-tts-base) | **Demo:** [echo-tts-preview](https://huggingface.co/spaces/jordand/echo-tts-preview) | **Blog:** [Technical Details](https://jordandarefsky.com/blog/2025/echo/)

This MLX port enables native Apple Silicon inference without PyTorch/CUDA dependencies.

This work was made possible by the TPU Research Cloud (TRC).

---

## Responsible Use

Don't use this model to:
- Impersonate real people without their consent
- Generate deceptive audio (fraud, misinformation, deepfakes)

You are responsible for complying with local laws regarding biometric data and voice cloning.

---

## Installation

**Requirements:** macOS with Apple Silicon (M1+), Python >= 3.10

```bash
# From PyPI (once published)
pip install echo-tts-mlx

# From source
pip install .

# With conversion tools (requires PyTorch)
pip install ".[convert]"

# Development
pip install ".[dev]"

# Or via requirements.txt
pip install -r requirements.txt
```

## Quick Start

### 1. Convert upstream weights

```bash
# Download from HuggingFace
huggingface-cli download jordand/echo-tts-base --local-dir weights/upstream
huggingface-cli download jordand/fish-s1-dac-min --local-dir weights/upstream

# Convert to MLX format
echo-tts-mlx convert \
  --dit weights/upstream/dit_model.safetensors \
  --dac weights/upstream/dac_model.safetensors \
  --pca weights/upstream/pca_state.safetensors \
  --output weights/converted/
```

### 2. Generate speech (unconditioned)

```bash
echo-tts-mlx generate \
  --text "Hello, this is Echo TTS running on Apple Silicon." \
  --preset quality \
  --output out.wav
```

### 3. Voice cloning (speaker-conditioned)

```bash
echo-tts-mlx generate \
  --text "Hello, this is a cloned voice." \
  --speaker reference.wav \
  --preset balanced \
  --output cloned.wav
```

### 4. Quantized inference (faster, less memory)

```bash
echo-tts-mlx generate \
  --text "Quantized inference test." \
  --quantize 8bit \
  --preset fast \
  --output fast.wav
```

## Python API

```python
from echo_tts_mlx import EchoTTS
import numpy as np

# Load model
model = EchoTTS.from_pretrained("weights/converted", dtype="float16")

# Optional: load speaker reference
speaker_audio, sr = model.load_audio("reference.wav")

# Generate
audio = model.generate(
    text="Hello, this is a test.",
    speaker_audio=speaker_audio,  # or None for unconditioned
    num_steps=32,
    cfg_scale_text=3.0,
    cfg_scale_speaker=8.0,
    trim_mode="energy",  # latent|energy|f0
    seed=42,
)

# Save
model.save_audio(audio, "output.wav")
```

## Tips

### Text Length and Speaking Rate

Echo is trained to generate up to **30 seconds** of audio (640 latents) from any text prompt. The model will attempt to fit the text into the generated duration:

- **Long prompts** → faster speaking rate
- **Short prompts** → shorter output (model adds latent padding)

If you set `sequence_length` < 640, the model generates a prefix. For example, setting `sequence_length=320` with 30s of text will generate the first half of the text (not compress 30s into 15s).

### Reference Audio Length

You can condition on up to **5 minutes** of reference audio, but **10 seconds or shorter** works well. The model uses patches, so longer clips don't necessarily improve quality.

### Force Speaker (Out-of-Distribution Text)

Sometimes out-of-distribution text for a given reference speaker causes the model to generate a different speaker. Enable **speaker KV scaling** to force the correct speaker:

```bash
echo-tts-mlx generate \
  --text "Unusual text here" \
  --speaker ref.wav \
  --force-speaker \
  --speaker-scale 1.5  # default when enabled
```

Or via API:
```python
audio = model.generate(
    text="...",
    speaker_audio=speaker_audio,
    speaker_kv_scale=1.5,  # baseline=1.0, higher=more forced
)
```

**Warning:** High values (>2.0) may introduce artifacts. Start with 1.5 and lower if needed (1.3, 1.1).

### Text Format

Text uses [WhisperD](https://huggingface.co/jordand/whisper-d-v1a) formatting:
- `[S1]` prefix added automatically if missing
- Commas → pauses
- Exclamation points → expressiveness (but may reduce quality)
- Colons, semicolons, emdashes → normalized to commas

Example: `"[S1] Hello, world! This is exciting."`

### Blockwise Generation

Blockwise/streaming generation (from upstream `inference_blockwise.py`) is **not implemented** in this MLX port. The model generates the full sequence in one pass.

### Quantization (MLX Specific)

Unlike the upstream PyTorch implementation which uses bfloat16 for low VRAM, this MLX port uses **quantization** to reduce memory:

- **8-bit** (~4 GB, 1.2-1.4× faster, minimal quality loss) — **recommended**
- **mxfp4** / **mixed** (experimental) — further memory reduction

See the Quantization section below for details.

---

## Advanced Usage

### Quality Presets

| Preset | Steps | Speed | Use Case |
|---|---|---|---|
| **fast** | 8 | Fastest | Quick previews, iteration |
| **balanced** | 16 | Recommended | Good quality/speed balance |
| **quality** | 32 | Slower | Production use |
| **ultra** | 40 | Slowest | Maximum quality |

Override steps manually with `--steps N`.

### Quantization Modes

Reduce memory usage and increase speed:

| Mode | Memory | Speed | Quality | Recommendation |
|---|---|---|---|---|
| **f16** | ~6.0 GB | 1.0× (baseline) | Reference | Maximum quality |
| **8-bit** | ~4.0 GB | 1.2-1.4× faster | MCD 2.9-6.5 dB | **Recommended for production** |
| **mxfp4** | ~3.5 GB | 1.4-1.5× faster | Experimental | Research only |
| **mixed** | ~3.8 GB | 1.3-1.4× faster | Experimental | Research only |

Use `--quantize 8bit` for the best quality/speed/memory balance.

See [docs/QUANTIZATION.md](docs/QUANTIZATION.md) for detailed benchmarks.

---

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — pipeline overview, model structure
- [Audio Quality Controls](docs/AUDIO_QUALITY.md) — trim modes, truncation
- [Quantization Guide](docs/QUANTIZATION.md) — usage, benchmarks, quality
- [Benchmark Spec](docs/BENCHMARK_SPEC.md) — methodology
- [Benchmark Results](docs/BENCHMARKS.md) — detailed numbers
- [Full Project Spec](docs/specs/SPEC.md) — implementation details

## License

**Code:** MIT (except where noted)

**`autoencoder.py`:** Apache 2.0 (derived from upstream Echo-TTS)

**Model weights and generated audio:** CC-BY-NC-SA-4.0 (inherited from [Echo-TTS](https://huggingface.co/jordand/echo-tts-base) and [Fish Speech S1-DAC](https://github.com/fishaudio/fish-speech))

See [LICENSE](LICENSE), [LICENSE-APACHE](LICENSE-APACHE), and upstream repos for details.

## Credits

- [Echo-TTS](https://github.com/jordandare/echo-tts) by [Jordan Darefsky](https://jordandarefsky.com)
  - Original work made possible by the TPU Research Cloud (TRC)
- [Fish Speech S1-DAC](https://github.com/fishaudio/fish-speech) by Fish Audio
- [MLX](https://github.com/ml-explore/mlx) by Apple

### Built With AI

This MLX port was developed using an AI-assisted workflow:

- **Spec & Validation:** Claude Opus 4.6
- **Implementation:** GPT-5.3-Codex
- **Orchestration:** [@mznoj](https://github.com/mznoj) & [@mattznojassist](https://github.com/mattznojassist) ([OpenClaw](https://openclaw.ai))

## Citation

```bibtex
@misc{darefsky2025echo,
  author = {Darefsky, Jordan},
  title = {Echo-TTS},
  year = {2025},
  url = {https://jordandarefsky.com/blog/2025/echo/}
}
```
