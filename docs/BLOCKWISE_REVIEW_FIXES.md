# Blockwise Implementation — Review Fix Spec v1.2

> **Source review:** `logs/BLOCKWISE_BENCHMARKS_REVIEW.md`  
> **Commit under review:** `b579e6a` (feat: implement blockwise generation benchmarks)  
> **Author:** Larry 🦞  
> **Date:** 2026-03-04 (v1.0), 2026-03-04 (v1.1 — post-code-review revision), 2026-03-05 (v1.2 — Batch 3 applied)

---

## Changelog (v1.0 → v1.1)

- **Fix 1 (C1):** Corrected the `_on_progress` analysis. The benchmark code already handles multi-block detection via `step % num_steps == 0` for per-block diffusion timing. The TTFB capture (`step == cfg.num_steps` with `isnan` guard) works correctly for block 0. Downgraded from "wrong" to "fragile" — still worth fixing, but the current output is not incorrect. Added `on_block_start` callback as a cleaner alternative to API signature change. Noted that the standard sampler's `on_step` signature is `(step, num_steps, t, cfg_active)` — any blockwise signature change must maintain backward compatibility with code that passes the same callback to both paths.
- **Fix 2 (C2):** Investigated `mx.fast.rope` — it takes a scalar `offset` parameter, not a position tensor. Non-contiguous positions (e.g., `[0, 4, 8, 12]`) are required for blockwise latent KV RoPE, which `mx.fast.rope` cannot express. The custom implementation is **necessary**. Downgraded from "must replace" to "document + parity test." Also clarified: the custom RoPE is only used in `get_kv_cache_latent` for the latent KV keys, NOT in the main `_joint_attention` forward path (which still uses `mx.fast.rope` via `_apply_half_rotary`). Performance impact is minimal — latent KV computation runs once per block, not per diffusion step.
- **Fix 3 (C3):** Downgraded from Critical to Significant after code inspection. `_encode_latent` follows the same pattern as `_encode_speaker` (which is well-tested). The `/6.0` scaling is applied correctly. The real risk is upstream behavioral mismatch, which requires upstream code comparison — marked as investigation-dependent.
- **Fix 4 (C4):** Confirmed via code that `start_pos` is `continuation_length` (set in sampler, passed through `predict_velocity` → `model.forward`). The visibility logic is straightforward: `latent_positions < start_pos`. Block 0 without continuation correctly sees nothing. Downgraded from Critical to Significant — the logic is sound, but tests should verify edge cases.
- **Fix 5 (S2):** Confirmed the in-place toggle pattern in code. `_apply_speaker_scale_for_block` calls `_scale_kv_cache(kv_speaker_cond, scale)`, then `_reverse_speaker_scale` calls `_scale_kv_cache(kv_speaker_cond, 1/scale)`. The `kv_speaker_full` is rebuilt from `kv_speaker_cond` each time. Drift accumulates on `kv_speaker_cond` tensors directly.
- **Fix 6 (S1):** Added note that `_on_block_complete` also monkey-patches `encode_continuation` — the `decode_intermediate_blocks` flag should not affect continuation encoding timing.
- **Fix 7 (S6):** Noted that Tier 2 blockwise path already has `eval_step` in the sampler loop, so eval barriers are specifically a Tier 3 gap. Added guidance on WHAT to eval in each callback.
- **Fix 8 (S5):** Added detail on existing compare structure to guide implementation.
- **Fix 14 (M6):** Verified `--filter` already exists as an argument in CLI — the fix is just adding a help string, not adding the argument.
- **General:** Reordered batches to reflect actual priority. Added dependency graph between fixes.

## Changelog (v1.1 → v1.2)

- **Batch 3 status:** Fixes 10-15 implemented.
- **Fix 10 (M1):** `docs/BLOCKWISE_SPEC.md` reviewed and corrected for current implementation details (constraints, callback contract, sampler semantics).
- **Fix 11 (M3):** `docs/ARCHITECTURE.md` and `docs/GUIDE.md` reviewed; blockwise limit wording aligned with `max_latent_length` (640 default).
- **Fix 12 (M4):** `README.md` blockwise line verified against current CLI/API behavior (no content correction required).
- **Fix 13 (M6):** Added explicit `--filter` help text in `benchmarks/run_benchmarks.py` parser.
- **Fix 14 (M5):** Added synthetic continuation-audio benchmark docstring in `benchmarks/run_benchmarks.py`.
- **Fix 15 (M2):** Added `## Blockwise Generation` placeholder section to `docs/BENCHMARKS.md`.

---

## Overview

The blockwise benchmark implementation (`b579e6a`) delivered more than scoped — it shipped the full blockwise generation runtime alongside the benchmarks. Code review identified 16 issues across correctness, robustness, and documentation.

This spec defines the exact changes required. Items are grouped into three batches. All changes must pass the existing 172-test suite plus new tests added here.

**Key architectural context for the implementer (current):**
- Standard sampler `on_step` signature: `(step: int, num_steps: int, t: float, cfg_active: bool)`
- Blockwise sampler `on_step` uses the SAME signature and emits per-block steps (`1..num_steps`, resets each block)
- Standard `on_step` emits `step` from 1 to `num_steps` (per-run, not global)
- `pipeline.py` passes `progress_callback` directly as `on_step` to both samplers
- `cli.py` creates a single `_on_step` callback used for both standard and blockwise
- RoPE: standard path uses `mx.fast.rope` (via `_apply_half_rotary`); blockwise latent KV uses custom `_apply_half_rotary_at_positions`; main DiT forward path always uses `mx.fast.rope` even in blockwise mode
- Speaker KV: scaled per block from an unscaled snapshot and restored from snapshot (no cumulative scale drift)

---

## Batch 1 — Correctness & Robustness

### Fix 1: Per-Block Step Counter in Sampler Callback (C1)

**Priority:** High — current behavior is fragile (correct by coincidence, not by design).

**Problem:** `sample_blockwise_euler_cfg` emits `on_step(global_step, total_steps, t, cfg_active)` where `global_step` increments across all blocks (1 → `num_steps * num_blocks`). The benchmark captures TTFB when `step == cfg.num_steps` — this works for block 0 only because global step `num_steps` == block 0's final step. The `math.isnan` guard prevents re-triggering.

The benchmark also computes per-block diffusion time via `step % cfg.num_steps == 0`, which works correctly with global steps. So the existing code produces correct results, but the step semantics are confusing and will break if:
- Step indexing becomes 0-based
- `num_steps` varies per block (future feature)
- Someone writes a new callback assuming `step` is per-block (matching standard sampler behavior)

**Files:**
- `src/echo_tts_mlx/sampler.py` — `sample_blockwise_euler_cfg`
- `src/echo_tts_mlx/pipeline.py` — `generate_blockwise` (progress_callback passthrough)
- `src/echo_tts_mlx/cli.py` — `_on_step` callback
- `benchmarks/run_benchmarks.py` — `_on_progress`
- `tests/test_sampler.py` — new test
- `tests/test_benchmarks_runner.py` — update if needed

**Changes:**

1. In `sampler.py`, `sample_blockwise_euler_cfg`:
   - Reset a `block_step` counter at each block start
   - Emit `on_step(block_step, num_steps, t, cfg_active)` — matching the standard sampler's semantics where `step` goes from 1 to `num_steps`
   - Add a NEW optional callback: `on_block_start: Callable[[int, int, int], None]` already exists and fires `(block_idx, total_blocks, start_pos)`. No change needed here.
   - For callers that need global progress tracking, the caller can compute it: `global_step = block_idx * num_steps + block_step`

   ```python
   # Current (fragile):
   global_step += 1
   if on_step is not None:
       on_step(global_step, total_steps, t, cfg_active)
   
   # Fixed (matches standard sampler semantics):
   block_step = i + 1  # 1-based, same as standard sampler
   if on_step is not None:
       on_step(block_step, config.num_steps, t, cfg_active)
   ```

   - Remove `total_steps = int(config.num_steps) * total_blocks` (no longer needed for on_step)
   - Keep `global_step` only if used elsewhere (check — it's not used outside `on_step`, so remove it entirely)

2. In `benchmarks/run_benchmarks.py`, `_on_progress`:
   - Update TTFB capture: `if step == cfg.num_steps and math.isnan(ttfb_diffusion_s):`  
     This now fires at the end of EVERY block (since `step` resets). The `isnan` guard ensures only block 0 is captured. **No change needed** — the existing guard works correctly with the new semantics.
   - Update per-block diffusion timing: currently uses `step % cfg.num_steps == 0`. With per-block steps, this becomes `step == cfg.num_steps` (same as TTFB check). Simplify:
   ```python
   def _on_progress(step: int, num_steps: int, _t: float, _cfg_active: bool) -> None:
       nonlocal ttfb_diffusion_s, current_block_idx
       now = time.perf_counter()
       if step == num_steps:
           # End of a block's diffusion
           if math.isnan(ttfb_diffusion_s):
               ttfb_diffusion_s = now - t_origin
           if current_block_idx < len(block_diffusion_starts):
               block_diffusion_s.append(max(0.0, now - block_diffusion_starts[current_block_idx]))
           current_block_idx += 1
   ```
   - Add `current_block_idx = 0` to the closure variables.

3. In `pipeline.py`: No changes needed — `progress_callback` is passed through directly.

4. In `cli.py`: The existing `_on_step(done, total, ...)` uses `done` and `total` for progress bar updates. With per-block steps, `total` becomes `num_steps` (not total across all blocks). The progress bar will reset per block. Either:
   - (a) Accept per-block progress display (simpler, matches standard behavior)
   - (b) Track block count in the closure and compute global progress: `global_done = block_idx * num_steps + done`, `global_total = num_blocks * num_steps`
   - **Choose (a)** for simplicity. Add a block header if `--verbose`:
   ```python
   def _on_step(done: int, total: int, _t: float, _cfg_active: bool) -> None:
       # In blockwise mode, done/total are per-block (1..num_steps)
       pbar.total = total
       pbar.n = done
       pbar.refresh()
   ```

**Tests:**
- `test_blockwise_on_step_emits_per_block_steps` in `test_sampler.py`:
  - Mock `on_step`, run a 2-block config with `num_steps=4`
  - Verify `on_step` receives: `(1,4,...), (2,4,...), (3,4,...), (4,4,...), (1,4,...), (2,4,...), (3,4,...), (4,4,...)`
  - NOT: `(1,8,...), (2,8,...), ..., (8,8,...)`

**Acceptance:**
- `on_step` in blockwise sampler matches standard sampler semantics (1 to num_steps per block)
- `global_step` variable removed from sampler
- All existing tests pass
- Benchmark TTFB and per-block timing still correct

---

### Fix 2: Custom RoPE — Document and Add Parity Test (C2)

**Priority:** Medium — custom implementation is **necessary** but needs documentation and validation.

**Problem:** `_apply_rotary_at_positions` in `model.py` implements RoPE manually. The original review flagged this as a performance regression, but after investigation:

- `mx.fast.rope` accepts only a scalar `offset` parameter — it computes positions as `[offset, offset+1, offset+2, ...]`
- Blockwise latent KV needs non-contiguous positions like `[0, 4, 8, 12, ...]` (multiples of `speaker_patch_size`)
- Therefore `mx.fast.rope` **cannot** be used for this case
- The custom RoPE is only used in `get_kv_cache_latent` (runs once per block), NOT in the per-step DiT forward pass
- Performance impact is negligible — latent KV computation is a tiny fraction of total block time

**Files:**
- `src/echo_tts_mlx/model.py` — `_apply_rotary_at_positions`, `_apply_half_rotary_at_positions`
- `tests/test_blockwise.py` — new parity test

**Changes:**

1. Add docstring to `_apply_rotary_at_positions`:
   ```python
   def _apply_rotary_at_positions(x: Any, positions: Any, mx: Any, theta: float = 10000.0) -> Any:
       """Apply rotary position embeddings at arbitrary (non-contiguous) positions.
   
       Used by blockwise generation for latent KV cache computation, where
       position indices follow patch boundaries (e.g., [0, 4, 8, 12] for
       speaker_patch_size=4).
   
       mx.fast.rope only supports contiguous positions via a scalar offset
       parameter, so we compute rotation matrices manually here. This runs
       once per block (in get_kv_cache_latent), not per diffusion step, so
       the performance cost vs mx.fast.rope is negligible.
   
       Numerical equivalence with mx.fast.rope for contiguous positions is
       verified in tests/test_blockwise.py::test_custom_rope_matches_fast_rope.
       """
   ```

2. Add docstring to `_apply_half_rotary_at_positions`:
   ```python
   def _apply_half_rotary_at_positions(x: Any, positions: Any, mx: Any) -> Any:
       """Half-rotary variant of _apply_rotary_at_positions (first half of heads only).
       See _apply_rotary_at_positions for rationale on custom implementation."""
   ```

**Tests:**
- `test_custom_rope_matches_fast_rope` in `test_blockwise.py`:
  ```python
  def test_custom_rope_matches_fast_rope():
      """Verify custom position-based RoPE matches mx.fast.rope for contiguous positions."""
      import mlx.core as mx
      B, H, T, D = 1, 8, 16, 64
      x = mx.random.normal((B, H, T, D))
      
      # Contiguous positions [0, 1, 2, ..., T-1] — both methods can handle this
      positions = mx.arange(T, dtype=mx.int32)
      
      custom_out = _apply_rotary_at_positions(x, positions, mx, theta=10000.0)
      fast_out = mx.fast.rope(x, dims=D, traditional=True, base=10000.0, scale=1.0, offset=0)
      
      assert mx.allclose(custom_out, fast_out, atol=1e-5), \
          f"Max diff: {mx.max(mx.abs(custom_out - fast_out)).item()}"
  ```
  
- `test_custom_rope_with_offset_matches_fast_rope` in `test_blockwise.py`:
  ```python
  def test_custom_rope_with_offset_matches_fast_rope():
      """Verify custom RoPE with offset matches mx.fast.rope with same offset."""
      import mlx.core as mx
      B, H, T, D = 1, 8, 16, 64
      x = mx.random.normal((B, H, T, D))
      offset = 32
      
      positions = mx.arange(T, dtype=mx.int32) + offset
      custom_out = _apply_rotary_at_positions(x, positions, mx, theta=10000.0)
      fast_out = mx.fast.rope(x, dims=D, traditional=True, base=10000.0, scale=1.0, offset=offset)
      
      assert mx.allclose(custom_out, fast_out, atol=1e-5)
  ```

- `test_custom_rope_non_contiguous_positions` in `test_blockwise.py`:
  ```python
  def test_custom_rope_non_contiguous_positions():
      """Verify custom RoPE runs without error on non-contiguous positions (the actual use case)."""
      import mlx.core as mx
      B, H, T, D = 1, 8, 8, 64
      x = mx.random.normal((B, H, T, D))
      
      # Non-contiguous: patch boundaries with patch_size=4
      positions = mx.arange(T, dtype=mx.int32) * 4  # [0, 4, 8, 12, 16, 20, 24, 28]
      out = _apply_rotary_at_positions(x, positions, mx, theta=10000.0)
      
      assert out.shape == x.shape
      # Different positions should produce different outputs
      assert not mx.allclose(out, x, atol=1e-3)
  ```

**Acceptance:**
- Docstrings explain why custom implementation is necessary
- Parity test proves numerical equivalence with `mx.fast.rope` for contiguous cases
- Non-contiguous test verifies the actual use case works

---

### Fix 3: Speaker KV Scale Numerical Drift (S2)

**Priority:** High — numerical correctness degrades with more blocks.

**Problem:** `_apply_speaker_scale_for_block` in `pipeline.py` calls `_scale_kv_cache(kv_speaker_cond, scale)`, then `_reverse_speaker_scale` calls `_scale_kv_cache(kv_speaker_cond, 1.0/scale)`. Both operate in-place on `kv_speaker_cond`. After K blocks of scale→reverse cycles, floating-point error accumulates.

Concrete path through the code:
1. `on_block_start` → `_apply_speaker_scale_for_block()` → `_scale_kv_cache(kv_speaker_cond, speaker_kv_scale)` → rebuilds `kv_speaker_full`
2. Mid-block (when `t < speaker_kv_min_t`) → `on_speaker_kv_scale_reversal` → `_reverse_speaker_scale()` → `_scale_kv_cache(kv_speaker_cond, 1.0/speaker_kv_scale)` → rebuilds `kv_speaker_full`
3. Next block: repeat from step 1

After 5 blocks: `kv *= s * (1/s) * s * (1/s) * s * (1/s) * s * (1/s) * s * (1/s)` accumulates ~1e-7 error per cycle in float32, compounding to ~1e-6 after 5 blocks. For longer generations (10+ blocks), this becomes noticeable.

**Files:**
- `src/echo_tts_mlx/pipeline.py` — `generate_blockwise`
- `tests/test_blockwise.py` — new test

**Changes:**

1. In `generate_blockwise`, after building `kv_speaker_cond`, stash an unscaled snapshot:
   ```python
   # Snapshot unscaled speaker KV to avoid drift from repeated scale/unscale cycles
   kv_speaker_cond_unscaled = [(k.copy(), v.copy()) for k, v in kv_speaker_cond]
   ```

2. Rewrite `_apply_speaker_scale_for_block`:
   ```python
   def _apply_speaker_scale_for_block() -> None:
       nonlocal kv_speaker_full
       if speaker_kv_scale is None:
           return
       # Derive scaled version from unscaled snapshot (no drift)
       for i, (k_orig, v_orig) in enumerate(kv_speaker_cond_unscaled):
           max_l = speaker_kv_max_layers
           if max_l is not None and i >= max_l:
               kv_speaker_cond[i] = (k_orig.copy(), v_orig.copy())
           else:
               kv_speaker_cond[i] = (k_orig * float(speaker_kv_scale), v_orig * float(speaker_kv_scale))
       kv_speaker_full = self._repeat_kv_cache(kv_speaker_cond, repeats=3)
   ```

3. Rewrite `_reverse_speaker_scale`:
   ```python
   def _reverse_speaker_scale() -> None:
       nonlocal kv_speaker_full
       if speaker_kv_scale is None:
           return
       # Restore from unscaled snapshot (no drift)
       for i, (k_orig, v_orig) in enumerate(kv_speaker_cond_unscaled):
           kv_speaker_cond[i] = (k_orig.copy(), v_orig.copy())
       kv_speaker_full = self._repeat_kv_cache(kv_speaker_cond, repeats=3)
   ```

   Note: Keep `_reverse_speaker_scale` (don't remove it) — the sampler still calls `on_speaker_kv_scale_reversal` mid-block. But now it restores from the clean snapshot instead of dividing by the scale.

4. Check if `_scale_kv_cache` is still used elsewhere. If only used by these two functions, consider inlining or keeping for standard (non-blockwise) path.

**Tests:**
- `test_speaker_kv_no_drift_after_many_blocks` in `test_blockwise.py`:
  - Create mock KV tensors, apply scale→reverse 20 times using the old approach (multiply then divide)
  - Apply scale once from snapshot using the new approach  
  - Verify old approach has measurable drift (>1e-6) while new approach has zero drift
  - This is a unit test on the math, doesn't need a full pipeline

**Acceptance:**
- Speaker KV values derived from clean snapshot every block
- No accumulated floating-point drift regardless of block count
- All existing tests pass

---

### Fix 4: Latent Encoder Verification Tests (C3 + C4 combined)

**Priority:** Medium — code follows established patterns but lacks test coverage for blockwise-specific edge cases.

**Problem:** `_encode_latent` reuses `_patch_speaker_latents` (well-tested for speaker path) but the blockwise-specific behavior hasn't been tested:
- Zero-padded future regions in prefix buffer
- Latent visibility masking for different `start_pos` values
- Block 0 with and without continuation

**Files:**
- `src/echo_tts_mlx/model.py` — `_encode_latent`, `forward` (latent visibility section)
- `tests/test_blockwise.py` — new tests

**Changes:**

1. Add upstream reference comment in `_encode_latent`:
   ```python
   def _encode_latent(self, prefix_latents: Any) -> tuple[Any, Any]:
       """Encode latent prefix frames for blockwise generation.
       
       Architecture mirrors speaker encoder (14 blocks, causal attention, ÷6.0 scaling).
       See upstream: https://github.com/jordandare/echo-tts/blob/main/inference_blockwise.py
       """
   ```

2. Add comment in `forward` explaining latent visibility:
   ```python
   if t_latent > 0:
       # Latent visibility: patches whose position < start_pos are "visible"
       # (i.e., they represent previously generated or continuation frames).
       # Block 0 without continuation (start_pos=0): nothing visible.
       # Block 0 with continuation (start_pos=continuation_length): continuation visible.
       # Block N (start_pos=sum of prior blocks + continuation): all prior blocks visible.
       latent_positions = mx.arange(t_latent, dtype=mx.int32) * int(self.config.speaker_patch_size)
       latent_visible = latent_positions < int(start_pos)
   ```

**Tests:**

All tests below should use a minimal model fixture (small dims, few layers) to keep tests fast:

- `test_encode_latent_output_shape` in `test_blockwise.py`:
  - Input: `prefix_latents` of shape `(1, 256, latent_size)`
  - Verify output shape: `(1, 256 // speaker_patch_size, encoder_hidden_dim)`
  - Verify mask shape: `(1, 256 // speaker_patch_size)`

- `test_encode_latent_zero_padded_region` in `test_blockwise.py`:
  - Input: 256 frames, first 128 with random data, last 128 all zeros
  - Run `_encode_latent`
  - Verify output is not all-zeros in the zero-padded region (causal attention propagates info forward)
  - Verify output differs between real and zero-padded regions

- `test_latent_visibility_block0_no_continuation` in `test_blockwise.py`:
  - `start_pos=0`, `t_latent=64` (64 patches)
  - Verify `latent_visible` is all False
  - Verify `latent_mask` is all False

- `test_latent_visibility_block0_with_continuation` in `test_blockwise.py`:
  - `start_pos=128`, `t_latent=64`, `speaker_patch_size=4`
  - `latent_positions = [0, 4, 8, ..., 252]`
  - Positions `< 128` should be True (32 patches visible)
  - Positions `>= 128` should be False (32 patches masked)

- `test_latent_visibility_block1` in `test_blockwise.py`:
  - `start_pos=256`, `t_latent=64`, `speaker_patch_size=4`
  - All 64 positions `[0, 4, ..., 252]` are `< 256` → all True

**Acceptance:**
- All shape and visibility assertions pass
- Upstream reference comment present
- Zero-padded behavior verified

---

## Batch 2 — Benchmark Accuracy

### Fix 5: Block Decode Overhead Flag (S1)

**Priority:** Medium — benchmark wall times include unnecessary per-block DAC decode.

**Problem:** `_on_block_done` in `pipeline.py` decodes every block's latents through DAC. The benchmark passes `on_block_complete` for timing purposes, but the decode inflates `wall_time_s` and `per_block_s` measurements. The benchmark already has separate `decode_s` tracking for the final decode.

**Files:**
- `src/echo_tts_mlx/pipeline.py` — `generate_blockwise`
- `benchmarks/run_benchmarks.py` — `_measure_blockwise_once`
- `tests/test_blockwise.py` — new test

**Changes:**

1. Add `decode_intermediate_blocks: bool = True` to `generate_blockwise` signature:
   ```python
   def generate_blockwise(
       self, ...,
       on_block_complete: Callable[[int, int, Any], None] | None = None,
       decode_intermediate_blocks: bool = True,
       progress_callback: Callable[[int, int, float, bool], None] | None = None,
   ):
   ```

2. Update `_on_block_done`:
   ```python
   def _on_block_done(block_idx: int, total_blocks: int, block_latents: Any) -> None:
       if on_block_complete is None:
           return
       if decode_intermediate_blocks:
           block_audio = self.decode_latents(block_latents, trim_latents=False)
           on_block_complete(block_idx, total_blocks, block_audio)
       else:
           on_block_complete(block_idx, total_blocks, block_latents)
   ```

3. In `_measure_blockwise_once`, add to kwargs:
   ```python
   kwargs["decode_intermediate_blocks"] = False
   ```

4. Update `_on_block_complete` in benchmark to handle raw latents:
   ```python
   def _on_block_complete(block_idx: int, _total_blocks: int, _data: Any) -> None:
       # _data is raw latents when decode_intermediate_blocks=False
       ...
   ```

5. In `cli.py`, the `_on_block_complete` callback (used with `--verbose`) should keep `decode_intermediate_blocks=True` (default) since it prints decoded audio duration.

**Tests:**
- `test_generate_blockwise_no_decode_passes_latents` in `test_blockwise.py`:
  - Mock pipeline with `decode_intermediate_blocks=False`
  - Verify `on_block_complete` receives tensors with latent shape `(1, block_size, latent_size)` not decoded audio shape

**Acceptance:**
- Benchmark `wall_time_s` no longer includes per-block decode
- CLI `--verbose` still shows decoded block audio info
- Streaming callers default to decoded audio (backward compatible)

---

### Fix 6: Tier 3 mx.eval Barriers (S6)

**Priority:** Medium — Tier 3 blockwise timing may be inaccurate.

**Problem:** Tier 3 blockwise uses `progress_callback` and `on_block_complete` for TTFB, but doesn't call `mx.eval()` before `time.perf_counter()`. MLX lazy evaluation means timestamps may capture graph construction time, not actual GPU compute.

Note: Tier 2 blockwise is fine — `eval_step` in the sampler loop synchronizes after each diffusion step.

**Files:**
- `benchmarks/run_benchmarks.py` — `_MlxTier3Runner.run_case_blockwise` (or equivalent Tier 3 blockwise path)

**Changes:**

1. Locate the Tier 3 blockwise callbacks. Add `mx.eval()` barriers:

   In progress callback:
   ```python
   def _on_progress(step, num_steps, t, cfg_active):
       mx.eval(pipeline.model._last_output)  # or the appropriate tensor
       now = time.perf_counter()
       ...
   ```
   
   **Important:** The eval target must be a tensor that represents the actual work. Since Tier 3 runs through the full pipeline, the most reliable approach is to eval inside `on_block_complete` (which receives block latents/audio):
   
   ```python
   def _on_block(block_idx, total_blocks, data):
       if isinstance(data, mx.array):
           mx.eval(data)
       now = time.perf_counter()
       ...
   ```

2. Add comment explaining the barrier:
   ```python
   # mx.eval() barrier: ensures GPU work is complete before reading the clock.
   # Without this, MLX lazy evaluation reports graph-construction time as TTFB,
   # which is orders of magnitude faster than actual compute.
   # Tier 2 avoids this via eval_step in the sampler loop.
   ```

3. If there is no clear tensor to eval in the progress callback, document it as approximate:
   ```python
   # NOTE: progress_callback TTFB in Tier 3 is approximate because we can't
   # reliably eval the diffusion output mid-step from outside the sampler.
   # Use Tier 2 ttfb_diffusion_s for accurate TTFB measurements.
   ```

**Tests:** No new tests — timing accuracy improvement only.

**Acceptance:**
- Tier 3 `on_block_complete` includes `mx.eval()` barrier
- Progress callback either has eval barrier or is documented as approximate

---

### Fix 7: Compare Script Blockwise Coverage (S5)

**Priority:** Low — regression detection completeness.

**Files:**
- `benchmarks/compare.py`
- `tests/test_benchmarks_compare.py` — new tests

**Changes:**

1. Check existing compare structure:
   ```python
   # Current: _print_blockwise_vs_standard handles one specific key
   # Need: generic iteration over all bench_blockwise_* keys
   ```

2. Add `_print_blockwise_all`:
   ```python
   def _print_blockwise_all(old: dict, new: dict) -> None:
       """Compare all blockwise Tier 2 benchmarks between runs."""
       blockwise_keys = sorted(set(
           k for d in (old, new)
           for k in d
           if k.startswith("bench_blockwise_")
       ))
       if not blockwise_keys:
           return
       print("\n=== Blockwise Benchmarks ===")
       for key in blockwise_keys:
           if key in old and key in new:
               _print_comparison(key, old[key], new[key])
           elif key in new:
               print(f"  {key}: NEW (no baseline)")
   ```

3. Add `tier3_blockwise` comparison following the pattern of `_print_tier3`:
   ```python
   def _print_tier3_blockwise(old: dict, new: dict) -> None:
       old_t3 = old.get("tier3_blockwise", {})
       new_t3 = new.get("tier3_blockwise", {})
       # Compare wall_time_s, ttfb_audio_s, rtf for each case
       ...
   ```

4. Wire both into the main compare flow.

**Tests:**
- `test_compare_finds_all_blockwise_keys` in `test_benchmarks_compare.py`:
  - Two dicts with `bench_blockwise_breakdown`, `bench_blockwise_scale_blocks`, `bench_blockwise_vs_standard`
  - Verify all three are compared (not just `vs_standard`)

- `test_compare_tier3_blockwise` in `test_benchmarks_compare.py`:
  - Two dicts with `tier3_blockwise` containing case results
  - Verify comparison output

**Acceptance:**
- All `bench_blockwise_*` keys compared
- `tier3_blockwise` compared
- Existing comparisons unchanged

---

## Batch 3 — Documentation & Polish

### Fix 8: Monkey-Patching Documentation (S3)

**Files:** `benchmarks/run_benchmarks.py` — `_measure_blockwise_once`

**Changes:** Add block comment above `model.get_kv_cache_latent = _timed_get_kv`:
```python
# IMPLEMENTATION NOTE: Monkey-patching model.get_kv_cache_latent and
# pipeline.encode_continuation to measure sub-operation timing.
#
# This works because pipeline.generate_blockwise calls these as
# self.model.get_kv_cache_latent() and self.encode_continuation()
# at runtime — Python resolves the attribute each call, so our
# replacement is always picked up.
#
# Limitations:
# - Not thread-safe (shared model instance)
# - If pipeline caches method references at init time, bypassed
# - A cleaner design would accept a timing_hooks dict in the pipeline
#
# try/finally ensures originals are always restored.
```

**Acceptance:** Comment present and accurate.

---

### Fix 9: StandardCase Docstring (S4)

**Files:** `benchmarks/cross_impl_protocol.py` — `StandardCase`

**Changes:** Add field docstring:
```python
block_sizes: list[int] | None = None
"""Blockwise frame counts per block. Only set for cases from build_blockwise_cases();
always None for standard benchmark cases."""
```

**Acceptance:** Docstring present.

---

### Fix 10: Review BLOCKWISE_SPEC.md for Accuracy (M1)

**Files:** `docs/BLOCKWISE_SPEC.md`

**Changes:**
- Verify all parameter names, default values, and constraints match `model.py`, `pipeline.py`, `sampler.py`
- Check that the architecture description matches `_encode_latent`, `get_kv_cache_latent`, `forward`
- Fix inaccuracies
- Add header note: `> Reviewed for accuracy against implementation on 2026-03-XX.`

**Acceptance:** No factual errors between spec and code.

---

### Fix 11: ARCHITECTURE.md and GUIDE.md Review (M3)

**Files:**
- `docs/ARCHITECTURE.md` (27 new lines)
- `docs/GUIDE.md` (68 new lines)

**Changes:**
- Verify class/function names match code
- Verify CLI examples work
- Fix any stale references

**Acceptance:** Docs match code.

---

### Fix 12: README.md Verification (M4)

**Files:** `README.md`

**Changes:** Verify single new line is accurate and fits structure.

**Acceptance:** README correct.

---

### Fix 13: CLI --filter Help Text (M6)

**Files:** `src/echo_tts_mlx/cli.py`

**Changes:** The `--filter` argument exists but may lack a help string. Add:
```python
parser.add_argument(
    "--filter",
    help="Run only benchmarks whose name contains this substring (e.g., 'blockwise', 'tier1', 'continuation')",
)
```

**Acceptance:** `echo-tts-mlx benchmark --help` shows `--filter` description.

---

### Fix 14: Synthetic Audio Docstring (M5)

**Files:** `benchmarks/run_benchmarks.py` — `_make_continuation_audio_for_frames`

**Changes:**
```python
"""Generate synthetic audio (440Hz sine wave) for continuation benchmarks.

Real speech triggers different DAC encode patterns (multi-codebook activation,
variable energy). Continuation benchmark timings use synthetic input;
real-world performance may vary slightly with natural speech.
"""
```

**Acceptance:** Docstring present.

---

### Fix 15: BENCHMARKS.md Blockwise Section (M2)

**Files:** `docs/BENCHMARKS.md` (create or update)

**Changes:** Add placeholder section:
```markdown
## Blockwise Generation

> Benchmarks pending — run after correctness fixes in BLOCKWISE_REVIEW_FIXES.md are applied.

| Config | Wall Time (s) | TTFB Diffusion (s) | TTFB Audio (s) | Overhead vs Standard |
|--------|--------------|--------------------|-----------------|--------------------|
| Standard 640 frames | — | — | — | 1.0× |
| Blockwise [128, 512] | — | — | — | — |
| Blockwise [64, 256, 320] | — | — | — | — |
| Blockwise [64, 128, 128, 320] | — | — | — | — |
```

**Acceptance:** Section exists, ready for results after fixes.

---

## Implementation Order & Dependencies

```
Batch 1 (Correctness & Robustness):
  Fix 1 (C1) — sampler step counter
    ↓ (benchmark code depends on step semantics)
  Fix 3 (S2) — speaker KV drift [independent of Fix 1]
  Fix 2 (C2) — RoPE docs + parity test [independent]
  Fix 4 (C3+C4) — latent encoder + visibility tests [independent]

Batch 2 (Benchmark Accuracy):
  Fix 5 (S1) — decode overhead flag
    ↓ (affects wall_time interpretation)
  Fix 6 (S6) — Tier 3 eval barriers [independent of Fix 5]
  Fix 7 (S5) — compare script [independent]

Batch 3 (Documentation):
  Fix 8-15 — all independent, any order

Post-fix:
  Run full benchmark suite: echo-tts-mlx benchmark --filter blockwise
  Fill in BENCHMARKS.md with real numbers
  Final commit: "docs: add blockwise benchmark results"
```

**Commit plan:**
```
Batch 1 → "fix: blockwise correctness — per-block steps, RoPE docs, KV drift, visibility tests"
Batch 2 → "fix: blockwise benchmarks — decode flag, eval barriers, compare coverage"
Batch 3 → "docs: blockwise review — spec accuracy, docstrings, BENCHMARKS.md placeholder"
```

---

## Test Summary

| # | Test Name | File | Fix |
|---|---|---|---|
| 1 | `test_blockwise_on_step_emits_per_block_steps` | `test_sampler.py` | 1 |
| 2 | `test_custom_rope_matches_fast_rope` | `test_blockwise.py` | 2 |
| 3 | `test_custom_rope_with_offset_matches_fast_rope` | `test_blockwise.py` | 2 |
| 4 | `test_custom_rope_non_contiguous_positions` | `test_blockwise.py` | 2 |
| 5 | `test_speaker_kv_no_drift_after_many_blocks` | `test_blockwise.py` | 3 |
| 6 | `test_encode_latent_output_shape` | `test_blockwise.py` | 4 |
| 7 | `test_encode_latent_zero_padded_region` | `test_blockwise.py` | 4 |
| 8 | `test_latent_visibility_block0_no_continuation` | `test_blockwise.py` | 4 |
| 9 | `test_latent_visibility_block0_with_continuation` | `test_blockwise.py` | 4 |
| 10 | `test_latent_visibility_block1` | `test_blockwise.py` | 4 |
| 11 | `test_generate_blockwise_no_decode_passes_latents` | `test_blockwise.py` | 5 |
| 12 | `test_compare_finds_all_blockwise_keys` | `test_benchmarks_compare.py` | 7 |
| 13 | `test_compare_tier3_blockwise` | `test_benchmarks_compare.py` | 7 |

Total: 13 new tests across 3 files.

---

_Spec version: 1.2_  
_Derived from: logs/BLOCKWISE_BENCHMARKS_REVIEW.md (review v1.0)_  
_Updated after cross-referencing actual implementation in model.py, pipeline.py, sampler.py, run_benchmarks.py, and Batch 3 docs/polish updates_
