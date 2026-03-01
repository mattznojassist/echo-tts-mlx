# Echo-TTS MLX ↔ CUDA Opus Audit

Date: 2026-03-01
Auditor: Opus 4.6
Re-anchored to canonical upstream: https://github.com/jordandare/echo-tts (main branch)

Previous audit (AUDIT.md) compared against the HuggingFace Spaces preview mirror
(`rahul7star/echo-tts-preview`), which has divergent sampler code. This audit
uses the official repo as the single source of truth.

---

## Upstream reference files

| File | Upstream location |
|---|---|
| `model.py` | `https://github.com/jordandare/echo-tts/blob/main/model.py` |
| `inference.py` | `https://github.com/jordandare/echo-tts/blob/main/inference.py` |
| `autoencoder.py` | `https://github.com/jordandare/echo-tts/blob/main/autoencoder.py` |

## MLX files reviewed

| File | Purpose |
|---|---|
| `src/echo_tts_mlx/model.py` | DiT model (self-attention, joint attention, encoders, AdaLN) |
| `src/echo_tts_mlx/sampler.py` | Euler CFG sampler |
| `src/echo_tts_mlx/pipeline.py` | End-to-end pipeline (text/speaker prep, generation, decoding) |
| `src/echo_tts_mlx/tokenizer.py` | UTF-8 byte tokenizer |
| `src/echo_tts_mlx/pca.py` | PCA encode/decode |
| `src/echo_tts_mlx/autoencoder.py` | Fish S1-DAC wrapper |
| `src/echo_tts_mlx/config.py` | Model config |
| `src/echo_tts_mlx/conversion.py` | Weight conversion |
| `src/echo_tts_mlx/utils.py` | Audio I/O |

---

## Verdict

**5 confirmed equivalence-breaking discrepancies** (4 from AUDIT.md + 1 new).
3 findings from the previous audit are downgraded or invalidated when compared to the
official upstream instead of the HF Spaces preview.

---

## Confirmed Discrepancies

### 1. ✅ Timestep embedding frequency scale missing `× 1000` — **Critical**

**Upstream** (`model.py`, `get_timestep_embedding`):
```python
freqs = 1000 * torch.exp(
    -torch.log(torch.tensor(10000.0)) *
    torch.arange(start=0, end=half, dtype=torch.float32) / half
)
```
Computes: `1000 / (10000 ^ (i / half))`

**MLX** (`model.py`, `_timestep_embedding`, L97–106):
```python
freqs = np.exp(-math.log(theta) * np.arange(half, dtype=np.float32) / half)
```
Computes: `1 / (10000 ^ (i / half))`

The upstream multiplies all frequency bases by 1000. The MLX version omits this
factor. Every timestep conditioning vector is numerically different, which means
the entire diffusion trajectory operates under incorrect time conditioning.

**Impact:** Fundamental. Diffusion step conditioning is wrong at every step.

**Fix:** Multiply `freqs` by 1000 (one-line change).

---

### 2. ✅ LowRankAdaLN SiLU activation placement differs — **Critical** *(NEW)*

**Upstream** (`model.py`, `LowRankAdaLN.forward`):
```python
shift = self.shift_up(self.shift_down(F.silu(shift))) + shift
scale = self.scale_up(self.scale_down(F.silu(scale))) + scale
gate  = self.gate_up(self.gate_down(F.silu(gate)))  + gate
```
Order: **SiLU → down-projection → up-projection → residual**

SiLU is applied in the full model-size space (2048-dim) *before* the rank
bottleneck (256-dim).

**MLX** (`model.py`, `_lowrank_adaln._lr`, L359–363):
```python
h = _linear(vec, self.t(down_key), mx)       # down-projection
h = _silu(h, mx)                              # SiLU
h = _linear(h, self.t(up_w_key), mx, ...)    # up-projection
return vec + h                                # residual
```
Order: **down-projection → SiLU → up-projection → residual**

SiLU is applied in the reduced rank space (256-dim) *between* the two
projections.

**Impact:** The nonlinearity operates on a different representation at a
different dimensionality. Since `silu(Wx) ≠ W·silu(x)` (SiLU is not a linear
function), the learned low-rank correction produces different outputs. This
affects all 24 DiT blocks × 2 AdaLN applications (attention + MLP) per block
= 48 AdaLN computations per diffusion step × 32 steps = 1536 wrong modulations
per generation.

**Fix:** Move `_silu` before the down-projection:
```python
def _lr(vec, down_key, up_w_key, up_b_key):
    h = _silu(vec, mx)
    h = _linear(h, self.t(down_key), mx)
    h = _linear(h, self.t(up_w_key), mx, self.t(up_b_key))
    return vec + h
```

---

### 3. ✅ Attention gate/projection order is reversed — **High**

**Upstream** (`model.py`, `SelfAttention.forward` & `JointAttention.forward`):
```python
output = output * torch.sigmoid(gate)   # gate FIRST
output = self.wo(output)                # wo SECOND
```

**MLX** (`model.py`, `_self_attention` L251–252, `_joint_attention` L335–336):
```python
y = _linear(y, self.t(f"{prefix}.wo.weight"), mx)                           # wo FIRST
y = y * _sigmoid(_linear(x, self.t(f"{prefix}.gate.weight"), mx), mx)       # gate SECOND
```

Upstream computes `wo(attn_out · σ(gate(x)))`.
MLX computes `wo(attn_out) · σ(gate(x))`.

Since `wo` is a linear transform, `wo(a · b) ≠ wo(a) · b` in general (the
element-wise product doesn't distribute through a linear map unless the map is
diagonal). These are not algebraically equivalent.

**Impact:** Changes attention outputs in all 24 DiT joint-attention layers and
all 28 encoder self-attention layers (14 text + 14 speaker).

**Fix:** Move `_linear(y, wo_weight)` after the gate multiplication.

---

### 4. ✅ Missing `k_norm` on text/speaker KV cache keys — **High**

**Upstream** (`model.py`, `JointAttention.get_kv_cache_text` & `get_kv_cache_speaker`):
```python
xk = self.wk_text(text_state).reshape(batch_size, ...)
xk = self.k_norm(xk)      # ← RMSNorm applied to projected keys
return xk, xv
```
Same for speaker:
```python
xk = self.wk_speaker(speaker_state).reshape(batch_size, ...)
xk = self.k_norm(xk)      # ← RMSNorm applied to projected keys
return xk, xv
```

**MLX** (`model.py`, `_project_kv` L502–535):
```python
k = _linear(hidden, k_weight, mx)
v = _linear(hidden, v_weight, mx)
# No k_norm applied
return _reshape_heads(k, ...), _reshape_heads(v, ...)
```

The self-attention path correctly applies `q_norm` and `k_norm` to latent
queries and keys (in `_self_attention` and `_joint_attention`), but the
cross-attention KV projection path skips `k_norm` for text and speaker keys.

**Impact:** Un-normalized cross-attention keys have different magnitude
distributions than the upstream, changing text and speaker attention weighting
in all 24 DiT layers.

**Fix:** Apply `k_norm` (per-head RMSNorm) to projected keys in `_project_kv`
or in `get_kv_cache_text`/`get_kv_cache_speaker`, matching the upstream's
shared `self.k_norm(xk)` pattern.

---

### 5. ✅ Joint attention applies causal mask to latent self-segment; upstream does not — **High**

**Upstream** (`model.py`, `JointAttention.forward`):
```python
output = F.scaled_dot_product_attention(
    query=xq.transpose(1, 2),
    key=xk.transpose(1, 2),
    value=xv.transpose(1, 2),
    attn_mask=mask,         # boolean key mask only
    is_causal=False          # ← NOT causal
)
```
The `mask` is a simple `(B, 1, 1, K)` boolean mask that controls which KV
positions are attended. There is no causal restriction on latent self-attention
— every latent query can attend to every latent key.

**MLX** (`model.py`, `_joint_attention` L311–316):
```python
self_scores = scores[:, :, :, :self_len]
causal_mask = _make_causal_mask(self_len, scores.dtype, mx)
self_scores = self_scores + mx.reshape(causal_mask * NEG_INF, (1, 1, t, self_len))
```
A causal (lower-triangular) mask is applied to the latent self-attention
segment, preventing later latent positions from attending to earlier ones.

**Impact:** Fundamentally different attention pattern in every DiT block.
Upstream latent tokens can freely cross-attend to each other; MLX restricts
this to causal order. Changes the information flow in every diffusion step.

**Fix:** Remove the causal mask from the self-attention segment in
`_joint_attention`. Use the same boolean key-mask approach as the upstream
(all-ones for latent self-tokens).

---

## Downgraded / Invalidated Findings (vs. AUDIT.md)

The previous audit compared against the HuggingFace Spaces preview
(`rahul7star/echo-tts-preview`), which includes a separate `samplers.py` with
additional features and different defaults. The official upstream
(`jordandare/echo-tts`) is simpler and matches the MLX implementation more
closely in several areas.

### 6. ⚠️ CFG unconditional text mask semantics — **Matches upstream** *(was High)*

**AUDIT.md claimed:** "Upstream unconditional text branch keeps BOS only"
(referencing `samplers.py` from the HF Spaces preview).

**Official upstream** (`inference.py`, L392):
```python
text_mask_uncond = torch.zeros_like(text_mask)
```

**MLX** (`pipeline.py`, L324–327):
```python
text_mask_batch = mx.concatenate(
    [text_k_mask, mx.zeros_like(text_k_mask), text_k_mask], axis=0,
)
```

Both use all-zero masks for the unconditional text branch. The speaker mask
batching is also identical:
- Upstream: `[speaker_mask, speaker_mask, zeros_like]`
- MLX: `[speaker_k_mask, speaker_k_mask, zeros_like]`

**Verdict:** No discrepancy against the official upstream.

---

### 7. ⚠️ Default pipeline parameters — **Match or closely match upstream** *(was Medium)*

**AUDIT.md claimed:** `max_seq_len=200`, `speaker_audio required`, `max_speaker_latent_len=2560`

**Official upstream** (`inference.py`):
- `sequence_length = 640` (default in `sample_euler_cfg_independent_guidances` and `__main__`)
- `MAX_SPEAKER_LATENT_LENGTH = 6400`
- `MAX_TEXT_LENGTH = 768`
- `speaker_audio = None` is handled (produces zero latent + zero mask)

**MLX config** (`conversion.py`, `DEFAULT_MODEL_CONFIG`):
- `max_latent_length = 640`
- `max_speaker_latent_length = 6400`
- `max_text_length = 768`
- Unconditional generation is supported

**Verdict:** Defaults match the official upstream. The previous discrepancy
was against the HF Spaces preview which has different defaults.

---

### 8. ⚠️ Speaker tail handling — **Equivalent in practice** *(was Medium)*

Both implementations:
1. Encode audio in chunks (both use `640 × 2048` chunk size)
2. Concatenate chunks, trim to `actual_latent_length`
3. Trim to patch-aligned length (`length // 4 * 4`)
4. Produce an effectively all-True mask for the remaining entries

The upstream's stride-4 mask downsampling (`speaker_mask[..., ::patch_size]`)
and the MLX's group-max downsampling produce identical results when the mask is
a contiguous prefix of True values followed by trimming to patch alignment —
which is always the case in the supported pipeline path.

**Verdict:** No practical discrepancy.

---

## Feature Gaps (not equivalence bugs)

### 9. Temporal score rescaling not implemented — **Low**

**Upstream** (`inference.py`, `_temporal_score_rescale`):
```python
if rescale_k is not None and rescale_sigma is not None:
    v_pred = _temporal_score_rescale(v_pred, x_t, t, rescale_k, rescale_sigma)
```

**MLX:** Not implemented in `sampler.py`.

Both default to disabled (`rescale_k=None, rescale_sigma=None`). This is an
optional quality knob from [arXiv:2510.01184] and does not affect default
generation behavior.

---

### 10. Blockwise / streaming generation not implemented — **Low** *(intentional)*

The upstream has `latent_encoder`, `latent_norm`, `wk_latent`, `wv_latent` for
blockwise generation where previously generated latent blocks serve as KV
context. The MLX conversion explicitly prunes these modules
(`PRUNE_PREFIXES` and `PRUNE_CONTAINS` in `conversion.py`). This is a
deliberate feature scope decision, not an accidental omission.

---

## Precision Choices (intentional divergences)

### 11. Default dtype: float16 (MLX) vs bfloat16 (upstream)

Upstream defaults to `torch.bfloat16`. MLX defaults to `float16`.
MLX compensates with float32 for:
- Residual stream in `forward()` (explicit upcast)
- Text and speaker encoder hidden states
- KV caches (upcast in `_project_kv`)
- SwiGLU intermediate computation

These compensations are appropriate for float16's narrower dynamic range.

### 12. Defensive masking in encoders

MLX applies extra zero-masking at several points in text/speaker encoding
(embedding layer, post-MLP, post-norm) that the upstream does not. These are
defensive measures for padded positions whose values are masked out downstream
by the text/speaker attention masks. Functionally equivalent for supported
pipeline paths.

---

## Parity Test Anchoring — **Process Risk** (unchanged)

Tests in `phase2/torch_ref.py` and `phase4/torch_ref.py` mirror the same
divergent logic as the MLX implementation. Passing parity tests against these
references does not validate equivalence with the upstream CUDA implementation.

**Recommendation:** Add regression tests that compare MLX output against
reference tensors generated by the official upstream PyTorch code on CUDA,
at least for:
- `get_timestep_embedding` / `_timestep_embedding`
- `LowRankAdaLN.forward` / `_lowrank_adaln`
- `SelfAttention.forward` / `_self_attention`
- `JointAttention.forward` / `_joint_attention`
- `get_kv_cache_text` / `get_kv_cache_speaker`
- Full `EchoDiT.forward` with fixed inputs

---

## Recommended Fix Order

| Priority | Discrepancy | Effort | Impact |
|---|---|---|---|
| 1 | **Timestep `× 1000`** (#1) | One line | Every diffusion step conditioned wrong |
| 2 | **AdaLN SiLU placement** (#2) | One line | Every AdaLN modulation wrong |
| 3 | **Gate/wo order** (#3) | ~5 lines each × 2 functions | All attention outputs wrong |
| 4 | **Missing k_norm** (#4) | ~10 lines | All cross-attention key magnitudes wrong |
| 5 | **Causal self-mask in joint attn** (#5) | Remove 3 lines | All latent self-attention patterns wrong |

All five fixes are independent and can be applied in any order. Combined, they
should bring the MLX implementation to numerical equivalence with the upstream
(modulo float16 vs bfloat16 precision differences).

---

## Equivalence-Neutral Observations

- **RoPE implementation:** MLX uses real-valued cos/sin decomposition; upstream
  uses complex multiplication. Algebraically identical. ✅
- **Half-rotary in joint attention:** Both split along heads dim, apply RoPE to
  first half only. ✅
- **SwiGLU MLP:** Identical `w2(silu(w1(x)) * w3(x))` pattern. ✅
- **PCA encode/decode:** Identical math and shapes. ✅
- **Tokenizer:** Identical normalization rules and BOS handling. ✅
- **Euler sampler core loop:** Identical schedule, truncation, and CFG
  combination logic (for the default path). ✅
- **`find_flattening_point`:** Functionally identical (MLX checks one extra
  all-zeros window at the tail, which returns the same index as the fallback). ✅
- **Speaker encoder:** Upstream is causal with no mask; MLX is causal with
  all-ones mask. Equivalent when input is pre-trimmed to valid lengths. ✅

---

_Audit complete. 5 equivalence-breaking issues identified (1 new vs AUDIT.md)._
