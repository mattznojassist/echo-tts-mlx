# Phase 5 Questions & Answers

Date: 2026-02-28

## Q1: Phase 5 gate
**Q:** What is the exact Phase 5 gate? I propose: CLI generate succeeds end-to-end with converted weights, writes a valid 44.1kHz WAV, output is non-silent, and seeded runs are deterministic.

**A:** Your proposal is good. Add one thing: the WAV must be at least 0.5 seconds long (not just non-silent). So: CLI generate end-to-end with converted weights → valid 44.1kHz WAV → non-silent → ≥0.5s duration → seeded determinism (same seed = bitwise identical output).

## Q2: PyPI publishing
**Q:** Should "Publish to PyPI" be implemented as release-ready packaging only, or do you want actual twine upload in this phase?

**A:** Release-ready packaging only. No actual upload. I want to review the package before it goes live. Make sure pyproject.toml is correct, python -m build works, and the package installs cleanly from the built wheel. No twine upload.

## Q3: Quantization scope
**Q:** Do you want full --quantize {none,8bit,4bit} runtime support now, or just CLI/API plumbing with none as the only working mode?

**A:** Just plumbing. --quantize none as the only working mode. The CLI flag and API parameter should exist and validate input, but 8bit/4bit can raise "not yet implemented." We'll add real quantization later.

## Q4: Convert — HuggingFace download
**Q:** Should Phase 5 keep the current local-checkpoint flow only, or add Hugging Face download mode now?

**A:** Local checkpoint flow only. No HuggingFace download. We don't have a HF repo for this model yet anyway. Keep it simple.

## Q5: Speaker flag optionality
**Q:** Should --speaker be optional in generate (unconditional voice when omitted), matching spec Section 8 behavior?

**A:** Yes, --speaker should be optional. When omitted, run unconditional generation (no speaker conditioning). Match the spec.
