# Quantization Guide

Echo-TTS MLX supports runtime and saved-checkpoint quantization via `mlx.nn.quantize()`.

## Modes

| Mode | Memory | Speed | Quality | Status |
|---|---|---|---|---|
| `none` (float16) | 6,035 MB | Baseline | Best | Default |
| `8bit` | 3,983 MB (34% ↓) | 1.2–1.4× faster | Minor loss | **Supported** |
| `4bit` | 3,165 MB (48% ↓) | ~Same as 8-bit | Significant loss | **Experimental** |

## Usage

### Runtime Quantization

Quantize on-the-fly at load time:

```bash
# 8-bit (recommended)
echo-tts-mlx generate \
  --text "Hello world." \
  --quantize 8bit \
  --output out_8bit.wav

# 4-bit (experimental)
echo-tts-mlx generate \
  --text "Hello world." \
  --quantize 4bit \
  --output out_4bit.wav
```

### Saving a Quantized Checkpoint

Save a pre-quantized checkpoint to skip runtime quantization on future loads:

```bash
echo-tts-mlx convert \
  --output ./weights/converted \
  --quantize 8bit \
  --save-quantized ./weights/quantized-8bit
```

Then generate directly from the quantized checkpoint:

```bash
echo-tts-mlx generate \
  --text "Hello world." \
  --weights ./weights/quantized-8bit \
  --output out.wav
```

The pipeline auto-detects `quantize_config.json` in the weights directory and skips runtime quantization.

### Python API

```python
from echo_tts_mlx import EchoTTS

# Runtime quantization
model = EchoTTS.from_pretrained("./weights/converted", quantize="8bit")
audio = model.generate(text="Hello world.", seed=42)
model.save_audio(audio, "out.wav")

# Save quantized checkpoint
model.save_quantized("./weights/quantized-8bit")
```

## What Gets Quantized

**Quantized (nn.Linear layers):**
- DiT attention: `wq`, `wk`, `wv`, `wo`, `wk_text`, `wv_text`, `wk_speaker`, `wv_speaker`
- DiT MLP: `w1`, `w2`, `w3`
- AdaLN up-projections: `*_up`
- Conditioning module linear layers
- Text/speaker encoder attention and MLP layers

**Never quantized (precision-sensitive):**
- DAC autoencoder (always float32)
- PCA state (always float32)
- Embeddings and norms (`text_embedding`, `*_norm`)
- Input/output projections (`in_proj`, `out_proj`)
- AdaLN down-projections (`*_down`) — low-rank bottlenecks

## 4-bit Mixed Policy

In `4bit` mode, a mixed-precision strategy is used:
- **DiT blocks + conditioning module** → 4-bit
- **Text encoder + speaker encoder** → 8-bit (encoders are more sensitive to quantization)

## Quality Measurements (Mac mini M4)

| Metric | 8-bit | 4-bit |
|---|---|---|
| MCD vs float16 | 2.9–6.5 dB | 21–85 dB |
| Speaker similarity | 0.890 | 0.876 |
| Deterministic | ✅ | ✅ |

8-bit produces intelligible speech with preserved speaker identity. 4-bit output quality degrades significantly — the DiT diffusion blocks are too sensitive to aggressive quantization at group_size=64.

## Benchmarks

Run quantized benchmarks:

```bash
python -m benchmarks.run_benchmarks --tier 1 --quantize 8bit --output tier1_8bit.json
python -m benchmarks.run_benchmarks --tier 3 --quantize 8bit --output tier3_8bit.json
python -m benchmarks.compare tier1_f16.json tier1_8bit.json
```
