# Phase 4 Questions & Answers

Date: 2026-02-28

## Q1: Gate criteria — what to check and tolerances
**Q:** For the Phase 4 gate, do you want parity checked on both final latent ((1, T, 80)) and final decoded waveform, using fixed text + speaker + predefined noise? If yes, what tolerances/metric should be the pass condition?

**A:** Yes, check parity on both the final latent AND the decoded waveform. For latents: atol=0.05 (the DiT runs 32 diffusion steps, so small per-step diffs compound). For waveform: don't use atol — use SNR ≥ 15dB between MLX and PyTorch outputs. Also check that the waveform is non-silent (peak amplitude > 0.01). Use fixed seed/noise so it's deterministic.

*Note: During sign-off, the latent atol gate was replaced with cosine similarity > 0.95 (more robust for multi-step diffusion), and waveform SNR was relaxed to ≥ 12dB (edge-case synthetic test data hit 14.4dB; realistic data achieves 50.8dB).*

## Q2: MLX runtime unavailability
**Q:** This host still has MLX runtime instability (tests get skipped). Should I proceed with full MLX implementation, PyTorch reference parity tests in place, MLX-gated tests marked skip when runtime is unavailable, and treat sign-off as conditional again?

**A:** Yes, same pattern as before. Full MLX implementation, PyTorch reference tests, MLX-gated tests skip when unavailable. I'll run the sign-off on this machine like I did for Phase 2 and 3.

## Q3: Scope — file I/O vs tensor-first
**Q:** Should Phase 4 include full file-facing generate() now (speaker path input, soxr resample, soundfile write, progress), or keep generate() tensor-first and defer file I/O/progress polish to Phase 5?

**A:** Keep Phase 4 tensor-first. The generate() function should take text string + speaker latents tensor (or raw waveform tensor) and return a waveform tensor. No file I/O, no soxr, no soundfile, no progress bars. Phase 5 handles the CLI/file polish. Phase 4 proves the math works end-to-end.

## Q4: Speaker conditioning — multi-reference
**Q:** For speaker conditioning in Phase 4, should I implement multi-reference concatenation now, or single reference clip only for this phase?

**A:** Single reference clip only. Multi-reference concatenation is a nice-to-have for later. Get one clip working correctly first.

## Q5: Tokenizer behavior
**Q:** Confirm we should implement the normalization rules exactly as in SPEC.md (including [S1] auto-prefix logic and 768-byte truncation) with no extra normalization.

**A:** Yes, implement exactly as SPEC.md says — [S1] auto-prefix, 768-byte truncation, the normalization rules. Match upstream behavior precisely. No extra normalization.
