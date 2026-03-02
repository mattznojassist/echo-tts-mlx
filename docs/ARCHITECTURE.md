# Architecture

Echo-TTS MLX is a diffusion-based text-to-speech system running natively on Apple Silicon.

## Pipeline Overview

```
Text → Tokenizer → Text Encoder → KV Cache ─┐
                                              ├→ DiT Diffusion (N steps) → PCA Decode → DAC Decode → Audio
Speaker Audio → DAC Encode → Speaker Encoder → KV Cache ─┘
```

### Components

| Component | Description | Module |
|---|---|---|
| **Tokenizer** | Byte-pair encoding for text input | `tokenizer.py` |
| **Text Encoder** | 14-block transformer, produces KV cache | Part of `model.py` |
| **Speaker Encoder** | 14-block transformer, encodes speaker latents | Part of `model.py` |
| **DiT (Diffusion Transformer)** | 24-block transformer, core generation model | `model.py` |
| **Sampler** | Euler flow-matching with dual CFG | `sampler.py` |
| **PCA** | Dimensionality reduction (latent ↔ codec space) | `pca.py` |
| **DAC (Autoencoder)** | Fish Speech S1-DAC, encode/decode 44.1kHz audio | `autoencoder.py` |
| **Pipeline** | Orchestrates all components end-to-end | `pipeline.py` |

### Model Architecture

- **2.38B parameters** / 4.54 GB at float16
- **24 DiT blocks** (141 MB each, 3,384 MB total)
- **14 text encoder blocks** (560 MB total)
- **14 speaker encoder blocks** (560 MB total)
- **Conditioning module**: 34 MB
- **Sample rate**: 44,100 Hz

### Dual Classifier-Free Guidance

Each diffusion step runs 3 forward passes:
1. **Conditioned** (text + speaker)
2. **Unconditioned on text** (speaker only)
3. **Unconditioned on speaker** (text only)

Final velocity: `v = v_cond + scale_text × (v_cond - v_uncond_text) + scale_speaker × (v_cond - v_uncond_speaker)`

### Weight Format

Weights are converted from upstream PyTorch checkpoints to MLX-compatible safetensors:

```
weights/converted/
├── config.json              # Model configuration
├── dit_weights.safetensors  # DiT + encoders + conditioning
├── dac_weights.safetensors  # Fish Speech S1-DAC autoencoder
├── pca_state.safetensors    # PCA components and mean
└── weight_map.json          # Key mapping reference
```

### Quantized Weight Format

Quantized checkpoints add a config file:

```
weights/quantized-8bit/
├── config.json
├── dit_weights.safetensors  # Quantized DiT weights
├── dac_weights.safetensors  # Unchanged (always float32)
├── pca_state.safetensors    # Unchanged (always float32)
├── weight_map.json
└── quantize_config.json     # Quantization metadata
```

## Performance Profile

On Mac mini M4 (16GB), typical generation at 32 steps:

| Phase | % of Wall Time |
|---|---|
| DiT Diffusion | 80–90% |
| DAC Decode | 8–15% |
| Encoding (text + speaker) | 2–5% |
| PCA | < 1% |

Diffusion dominates — optimization efforts should focus there.
