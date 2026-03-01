# Phase 5 Report — CLI, Packaging, and Polish

Date: 2026-03-01

## Gate Definition
Per Phase 5 clarifications:
1. `echo-tts-mlx generate` runs end-to-end with converted weights.
2. Output is a valid 44.1kHz WAV.
3. Output is non-silent (`peak > 0.01`).
4. Output duration is at least 0.5 seconds.
5. Seeded determinism: same seed produces bitwise-identical output.

Additional Phase 5 constraints:
- Packaging only (no PyPI upload).
- `python -m build` must work.
- Wheel install from built artifact must work.
- Quantization plumbing only: `--quantize none` works, `8bit/4bit` raise not implemented.
- Convert path remains local checkpoints only.
- `--speaker` optional (unconditional generation when omitted).

## Scope Implemented
- CLI expanded from scaffold to full Phase 5 surface:
  - `generate`, `info`, `convert`, `phase0` in `src/echo_tts_mlx/cli.py`.
- Runtime utilities added:
  - `src/echo_tts_mlx/utils.py` for audio load/resample/write, duration, peak metrics.
- Pipeline extended for Phase 5 behavior:
  - Unconditional generation path (no speaker required).
  - Quantization API plumbing (`quantize` parameter, validates `none|8bit|4bit`).
  - `8bit`/`4bit` explicitly raise `NotImplementedError`.
  - Sampling progress callback plumbing to support CLI progress bars.
  - `EchoTTS.save_audio()` helper.
- Sampler hook added:
  - `on_step` callback in `src/echo_tts_mlx/sampler.py`.
- Packaging polish:
  - `pyproject.toml` license updated to SPDX string (`MIT`) and deprecated license classifier removed.
  - Added `build` to dev extras.
- Documentation updates:
  - `README.md` status updated to Phase 5 and CLI/API usage refreshed.
- Tests added:
  - `tests/test_phase5_cli.py`.

## What Worked
1. CLI now supports end-user generation flow and local model inspection (`info`).
2. Unconditional generation is now first-class: `--speaker` is optional.
3. Quantization contract is explicit and safe:
   - `none` works.
   - `8bit/4bit` fail fast with clear message.
4. Packaging artifacts build correctly (`sdist` + wheel), and wheel installs cleanly.
5. Existing test suite remained green after Phase 5 changes.

## Hard Parts / Surprises
1. This host's MLX runtime is unstable/unavailable for actual generation (native Metal init crash), so runtime-gated MLX E2E tests are skipped in CI-like runs.
2. `python -m build` in isolated mode requires network access for build env dependency bootstrap; command succeeds when network access is available.

## Timing Evidence
### Phase 5 CLI tests
Command:
```bash
source .venv/bin/activate
PYTHONPATH=src pytest -q tests/test_phase5_cli.py
```
Result:
- `2 passed, 1 skipped in 0.11s`

### Full test suite
Command:
```bash
source .venv/bin/activate
PYTHONPATH=src pytest -q
```
Result:
- `26 passed, 6 skipped in 44.56s`

### Packaging
Build command:
```bash
source .venv/bin/activate
python -m build
```
Result:
- Succeeded (built `dist/echo_tts_mlx-0.1.0.tar.gz` and `dist/echo_tts_mlx-0.1.0-py3-none-any.whl`).

Wheel install check:
```bash
source .venv/bin/activate
pip install --no-deps --force-reinstall dist/echo_tts_mlx-0.1.0-py3-none-any.whl
```
Result:
- Succeeded.

CLI from installed wheel:
```bash
source .venv/bin/activate
echo-tts-mlx info --weights weights/converted
```
Result:
- Succeeded.

## Gate Status
- CLI gate logic implemented and validated in test (`tests/test_phase5_cli.py`):
  - valid WAV, 44.1kHz, non-silent, >=0.5s, deterministic bitwise equality.
- On this host, MLX runtime is unavailable for direct generation execution, so the MLX-dependent gate test is skipped.

## MLX Sign-Off (executed on M4 Mac mini, Feb 28 2026)

### Bugs Found
None. All 3 Phase 5 tests passed on first run, including the critical gate test. No code changes required.

### Gate Test Results
```
test_generate_rejects_unimplemented_quantize                PASSED
test_generate_requires_speaker_with_force_flag              PASSED
test_phase5_cli_generate_gate_deterministic_and_valid       PASSED
```

Gate test confirmed:
- ✅ CLI generate runs end-to-end with converted weights
- ✅ Output is valid 44.1kHz WAV
- ✅ Output is non-silent (peak > 0.01)
- ✅ Output duration ≥ 0.5 seconds
- ✅ Seeded determinism: same seed produces bitwise-identical output

### Full Suite
```
======================== 32 passed in 393.47s (0:06:33) ========================
```
All 32 tests pass, 0 skipped, 0 failures across all phases (0–5).

## Recommendation
- **FULL GO** — Phase 5 is complete. All gates verified on MLX hardware (M4 Mac mini, 16 GB).
- Package builds correctly, wheel installs cleanly, CLI works end-to-end.
- Ready for release-candidate review and hardening.
