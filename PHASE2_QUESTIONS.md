# Phase 2 Questions & Answers

Date: 2026-02-28

## Q1: Gate criterion
**Q:** Should Phase 3 pass criterion be encode_zq + decode_zq parity vs PyTorch CPU using converted DAC weights only (weights/converted/dac_weights.safetensors) at atol=1e-3?

**A:** Yes — encode_zq + decode_zq parity vs PyTorch CPU with converted DAC weights at atol=1e-3. But also want a round-trip test: encode_zq → decode_zq on a known waveform, check the reconstructed audio is close to original (SNR > 20dB or similar). That proves the codec actually works end-to-end, not just that individual ops match.

## Q2: Scope
**Q:** Should I keep Phase 3 to core autoencoder tensor APIs (encode_zq, decode_zq, quantizer path) and leave audio file I/O, chunked speaker pipeline, and PCA wiring to Phase 4?

**A:** Yes, keep Phase 3 to core tensor APIs only. encode_zq, decode_zq, and the quantizer path. Audio file I/O, chunked speaker pipeline, and PCA wiring all belong in Phase 4 when we wire the full pipeline. Phase 3 should be a clean, testable codec module.

## Q3: Dtype policy
**Q:** Default DAC compute in float32 only, or float32 default with optional float16 mode for experiments?

**A:** Float32 only for DAC. No float16 mode. DAC is a codec — numerical precision matters more than speed here, and it only runs once per utterance (not iteratively like the DiT). The memory savings from float16 DAC would be negligible compared to the debugging headache if it introduces artifacts. Keep it simple.
