# Checkpoint Inspection Report

**Date:** 2026-02-28

## Files Downloaded

| File | Repo | Size | Keys | Dtype |
|------|------|------|------|-------|
| `pytorch_model.safetensors` | `jordand/echo-tts-base` | 5.60 GB | 1336 | **BF16** |
| `pca_state.safetensors` | `jordand/echo-tts-base` | 0.3 MB | 3 | F32 |
| `pytorch_model.safetensors` | `jordand/fish-s1-dac-min` | 1.87 GB | 541 | F32 |

---

## DiT Model (1336 keys, BF16)

### Key Prefix Breakdown

| Prefix | Keys | Notes |
|--------|------|-------|
| `blocks` | 816 | 24 DiT layers × 34 keys/layer |
| `text_encoder` | 169 | 14 layers + embedding |
| `speaker_encoder` | 170 | 14 layers + in_proj |
| `latent_encoder` | 170 | **PRUNE** (blockwise only) |
| `cond_module` | 3 | Timestep MLP (3 layers) |
| `in_proj` | 2 | Latent input projection |
| `out_proj` | 2 | Output projection |
| `out_norm` | 1 | Final RMSNorm |
| `text_norm` | 1 | Text encoder output norm |
| `speaker_norm` | 1 | Speaker encoder output norm |
| `latent_norm` | 1 | **PRUNE** |

### Per-DiT-Block Keys (34 per block)

```
blocks.{i}.attention.gate.weight         [2048, 2048]
blocks.{i}.attention.q_norm.weight       [16, 128]      # 2D per-head!
blocks.{i}.attention.k_norm.weight       [16, 128]      # 2D per-head!
blocks.{i}.attention.wq.weight           [2048, 2048]
blocks.{i}.attention.wk.weight           [2048, 2048]
blocks.{i}.attention.wv.weight           [2048, 2048]
blocks.{i}.attention.wo.weight           [2048, 2048]
blocks.{i}.attention.wk_text.weight      [2048, 1280]
blocks.{i}.attention.wv_text.weight      [2048, 1280]
blocks.{i}.attention.wk_speaker.weight   [2048, 1280]
blocks.{i}.attention.wv_speaker.weight   [2048, 1280]
blocks.{i}.attention.wk_latent.weight    [2048, 1280]   # PRUNE
blocks.{i}.attention.wv_latent.weight    [2048, 1280]   # PRUNE
blocks.{i}.attention_adaln.shift_down.weight  [256, 2048]
blocks.{i}.attention_adaln.shift_up.weight    [2048, 256]
blocks.{i}.attention_adaln.shift_up.bias      [2048]
blocks.{i}.attention_adaln.scale_down.weight  [256, 2048]
blocks.{i}.attention_adaln.scale_up.weight    [2048, 256]
blocks.{i}.attention_adaln.scale_up.bias      [2048]
blocks.{i}.attention_adaln.gate_down.weight   [256, 2048]
blocks.{i}.attention_adaln.gate_up.weight     [2048, 256]
blocks.{i}.attention_adaln.gate_up.bias       [2048]
blocks.{i}.mlp.w1.weight                [5888, 2048]
blocks.{i}.mlp.w2.weight                [2048, 5888]
blocks.{i}.mlp.w3.weight                [5888, 2048]
blocks.{i}.mlp_adaln.{shift,scale,gate}_{down,up}.{weight,bias}  # same pattern
```

### No Weight Normalization in DiT

DiT weights use standard `nn.Linear` — no `parametrizations` keys. Clean conversion.

### Dtype: BF16 (NOT float16!)

All weights stored as bfloat16. MLX on older Apple Silicon (M1) may not support bf16 natively in Metal. Conversion should cast to float16 by default.

---

## PCA State (3 keys, F32)

```
pca_components: [80, 1024]  (F32)  — projection matrix
pca_mean:       [1024]      (F32)  — mean vector (1D, not [1, 1024]!)
latent_scale:   [1]         (F32)  — scalar
```

**Note:** `pca_mean` is 1D `(1024,)` — code must broadcast correctly when subtracting from `(B, T, 1024)`.

---

## DAC Autoencoder (541 keys, F32)

### Weight Normalization Pattern (160 keys)

Keys follow the **new PyTorch parametrization API**:

```
{prefix}.conv.parametrizations.weight.original0   — gain (g), shape: (out_ch, 1, 1)
{prefix}.conv.parametrizations.weight.original1   — unnormalized weight (v), shape: (out_ch, in_ch, kernel)
{prefix}.conv.bias                                — bias (no parametrization)
```

**Folding formula:**
```python
g = state[f"{prefix}.conv.parametrizations.weight.original0"]  # (out_ch, 1, 1)
v = state[f"{prefix}.conv.parametrizations.weight.original1"]  # (out_ch, in_ch, kernel)
# Norm over dims (1, 2) for each output channel
v_norm = sqrt(sum(v^2, dim=(1,2), keepdim=True) + eps)
weight = g * (v / v_norm)
```

**Example:**
```
original0: [1536, 1, 1]
original1: [1536, 1024, 7]
→ folded weight: [1536, 1024, 7]
```

### Non-Weight-Normed Layers

Some layers use regular weights (no `parametrizations`):
- Quantizer upsample/downsample convs: `quantizer.upsample.0.0.conv.weight`
- ConvNeXt depthwise convs: `quantizer.upsample.0.1.dwconv.conv.weight`
- ConvNeXt pointwise convs: `quantizer.upsample.0.1.pwconv1.weight`

The conversion script must handle **both** patterns.

### Snake Alpha Parameters

```
decoder.model.1.block.0.alpha: [1, 1536, 1]  — per-channel, broadcast over (B, C, T)
```

### Registered Buffers (skip during conversion)

```
quantizer.pre_module.causal_mask   — recompute at init
quantizer.pre_module.freqs_cis     — recompute at init
quantizer.post_module.causal_mask  — recompute at init
quantizer.post_module.freqs_cis    — recompute at init
```

### Key Structure

| Prefix | Keys | Description |
|--------|------|-------------|
| `encoder.block.{0-6}` | ~158 | Encoder conv chain + transformer |
| `decoder.model.{0-6}` | ~119 | Decoder conv chain + transformer |
| `quantizer.pre_module.layers.{0-7}` | 72 | Pre-VQ transformer (8 layers) |
| `quantizer.post_module.layers.{0-7}` | 72 | Post-VQ transformer (8 layers) |
| `quantizer.downsample.{0,1}` | 22 | Downsample convs + ConvNeXt |
| `quantizer.upsample.{0,1}` | 22 | Upsample convs + ConvNeXt |
| `quantizer.quantizer.quantizers.{0-8}` | 63 | 9 residual codebooks |
| `quantizer.semantic_quantizer.quantizers.0` | 7 | 1 semantic codebook |
| Buffers (causal_mask, freqs_cis) | 4 | Skip |

### Quantizer VQ Layers

```
quantizer.semantic_quantizer.quantizers.0.codebook.weight: [4096, 8]
quantizer.semantic_quantizer.quantizers.0.in_proj.conv.parametrizations.weight.original{0,1}
quantizer.semantic_quantizer.quantizers.0.out_proj.conv.parametrizations.weight.original{0,1}
quantizer.quantizer.quantizers.{0-8}.codebook.weight: [1024, 8]
quantizer.quantizer.quantizers.{0-8}.in_proj.conv.parametrizations.weight.original{0,1}
quantizer.quantizer.quantizers.{0-8}.out_proj.conv.parametrizations.weight.original{0,1}
```

VQ in_proj/out_proj also use weight normalization.
