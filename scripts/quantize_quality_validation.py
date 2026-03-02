#!/usr/bin/env python3
"""Phase 6 Quality Validation: Compare f16 vs 8-bit vs 4-bit quantized outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import librosa
import numpy as np

# Defer MLX import to runtime
def _run():
    import mlx.core as mx
    from echo_tts_mlx.pipeline import EchoTTS
    from echo_tts_mlx.utils import flatten_audio_for_write

    WEIGHTS = "weights/converted"
    SEED = 42
    SR = 44100
    RESULTS_DIR = Path("quantize_validation_results")
    RESULTS_DIR.mkdir(exist_ok=True)

    # Standard test cases (subset of Tier 3)
    CASES = [
        {"name": "short_uncond", "text": "[S1] Hello, this is a test of Echo TTS.", "seq": 100, "speaker": None},
        {"name": "medium_uncond", "text": "[S1] The quick brown fox jumps over the lazy dog near the riverbank.", "seq": 200, "speaker": None},
    ]

    # Check for real speaker reference (convert m4a to wav if needed)
    SPEAKER_REF_M4A = Path("/Users/mattznojassist/.openclaw/media/inbound/9ebae861-a620-4e68-8dd0-bb6502aab4f9.m4a")
    SPEAKER_REF_WAV = Path("/tmp/matt-ref-quality-validation.wav")
    if SPEAKER_REF_M4A.exists() and not SPEAKER_REF_WAV.exists():
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-i", str(SPEAKER_REF_M4A), "-ar", "44100", "-ac", "1", str(SPEAKER_REF_WAV)],
                       capture_output=True)
    if SPEAKER_REF_WAV.exists():
        CASES.append({
            "name": "cloned_short",
            "text": "[S1] Hello, this is a cloned voice test.",
            "seq": 150,
            "speaker": str(SPEAKER_REF_WAV),
        })

    MODES = ["none", "8bit", "4bit", "mxfp4", "mixed"]

    def compute_mcd(ref_audio: np.ndarray, test_audio: np.ndarray, sr: int = SR, n_mfcc: int = 13) -> float:
        ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=sr, n_mfcc=n_mfcc)
        test_mfcc = librosa.feature.mfcc(y=test_audio, sr=sr, n_mfcc=n_mfcc)
        min_len = min(ref_mfcc.shape[1], test_mfcc.shape[1])
        diff = ref_mfcc[:, :min_len] - test_mfcc[:, :min_len]
        return float(np.mean(np.sqrt(np.sum(diff**2, axis=0))))

    def generate_audio(model, case: dict) -> np.ndarray:
        kwargs = dict(
            text=case["text"],
            num_steps=32,
            seed=SEED,
            sequence_length=case["seq"],
            cfg_scale_text=3.0,
            cfg_scale_speaker=8.0,
        )
        if case["speaker"]:
            from echo_tts_mlx.utils import load_audio
            audio_np, _ = load_audio(case["speaker"], target_sample_rate=SR)
            kwargs["speaker_audio"] = audio_np

        audio = model.generate(**kwargs)
        mx.eval(audio)
        return flatten_audio_for_write(audio)

    # Generate baseline (f16) first
    print("=" * 70)
    print("PHASE 6 QUALITY VALIDATION")
    print("=" * 70)

    results = {}
    baseline_audio = {}

    for mode in MODES:
        print(f"\n{'─' * 50}")
        print(f"Loading model: quantize={mode}")
        t0 = time.time()
        model = EchoTTS.from_pretrained(WEIGHTS, dtype="float16", quantize=mode)
        load_time = time.time() - t0
        active_mem = mx.get_active_memory() / 1024 / 1024
        peak_mem = mx.get_peak_memory() / 1024 / 1024
        print(f"  Load: {load_time:.1f}s | Active: {active_mem:.0f} MB | Peak: {peak_mem:.0f} MB")

        mode_results = {
            "load_time_s": round(load_time, 1),
            "active_memory_mb": round(active_mem),
            "peak_memory_mb": round(peak_mem),
            "cases": {},
        }

        for case in CASES:
            name = case["name"]
            print(f"\n  Case: {name} (seq={case['seq']})")

            # Generate twice for determinism check
            t0 = time.time()
            audio1 = generate_audio(model, case)
            gen_time = time.time() - t0

            audio2 = generate_audio(model, case)

            # Determinism gate
            if mode == "none":
                det_atol, det_rtol = 1e-5, 1e-4
            else:
                det_atol, det_rtol = 1e-4, 1e-3

            deterministic = bool(np.allclose(audio1, audio2, atol=det_atol, rtol=det_rtol))
            max_det_diff = float(np.max(np.abs(audio1 - audio2)))

            # Audio stats
            peak = float(np.max(np.abs(audio1)))
            duration = len(audio1) / SR

            case_result = {
                "gen_time_s": round(gen_time, 1),
                "duration_s": round(duration, 2),
                "peak_amplitude": round(peak, 4),
                "deterministic": deterministic,
                "det_max_diff": f"{max_det_diff:.2e}",
            }

            if mode == "none":
                baseline_audio[name] = audio1
                print(f"    Baseline: {duration:.2f}s, peak={peak:.4f}, det={deterministic}")
            else:
                ref = baseline_audio[name]
                mcd = compute_mcd(ref, audio1)
                peak_ratio = peak / max(float(np.max(np.abs(ref))), 1e-10)
                dur_ratio = duration / max(len(ref) / SR, 1e-10)

                case_result["mcd_db"] = round(mcd, 2)
                case_result["peak_ratio"] = round(peak_ratio, 3)
                case_result["duration_ratio"] = round(dur_ratio, 3)

                # Quality gates
                mcd_threshold = {
                    "8bit": 2.0,
                    "4bit": 4.0,
                    "mxfp4": 15.0,
                    "mixed": 10.0,
                }[mode]
                case_result["mcd_pass"] = mcd < mcd_threshold
                case_result["peak_ratio_pass"] = 0.8 <= peak_ratio <= 1.2
                case_result["duration_ratio_pass"] = 0.9 <= dur_ratio <= 1.1

                status = "✅" if all([case_result["mcd_pass"], case_result["peak_ratio_pass"],
                                      case_result["duration_ratio_pass"], deterministic]) else "❌"
                print(f"    {status} MCD={mcd:.2f} dB (thresh={mcd_threshold}), peak_ratio={peak_ratio:.3f}, "
                      f"dur_ratio={dur_ratio:.3f}, det={deterministic}")

            # Save audio
            from echo_tts_mlx.utils import save_audio
            save_audio(RESULTS_DIR / f"{name}_{mode}.wav", audio1, sample_rate=SR)
            case_result["audio_file"] = f"{name}_{mode}.wav"

            mode_results["cases"][name] = case_result

        # Reset memory tracking
        if hasattr(mx, 'clear_memory_cache'):
            mx.clear_memory_cache()
        results[mode] = mode_results
        del model

    # Speaker similarity (if resemblyzer available and cloned case exists)
    if "cloned_short" in baseline_audio:
        try:
            from resemblyzer import VoiceEncoder, preprocess_wav
            print(f"\n{'─' * 50}")
            print("Speaker Similarity (Resemblyzer)")
            encoder = VoiceEncoder()

            ref_wav = preprocess_wav(baseline_audio["cloned_short"], source_sr=SR)
            embed_ref = encoder.embed_utterance(ref_wav)

            for mode in [m for m in MODES if m != "none"]:
                quant_audio = np.array(librosa.load(str(RESULTS_DIR / f"cloned_short_{mode}.wav"), sr=SR)[0])
                quant_wav = preprocess_wav(quant_audio, source_sr=SR)
                embed_quant = encoder.embed_utterance(quant_wav)
                similarity = float(np.dot(embed_ref, embed_quant))

                threshold = 0.85 if mode == "8bit" else 0.75
                passed = similarity > threshold
                status = "✅" if passed else "❌"
                print(f"  {mode}: similarity={similarity:.3f} (threshold={threshold}) {status}")

                results[mode]["cases"]["cloned_short"]["speaker_similarity"] = round(similarity, 3)
                results[mode]["cases"]["cloned_short"]["speaker_sim_pass"] = passed
        except Exception as e:
            print(f"  Resemblyzer failed: {e}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Mode':>8} | {'Active MB':>10} | {'Load (s)':>8} |", end="")
    for case in CASES:
        print(f" {case['name'][:12]:>12}", end="")
    print()
    print("-" * 70)

    for mode in MODES:
        r = results[mode]
        print(f"{mode:>8} | {r['active_memory_mb']:>10} | {r['load_time_s']:>8.1f} |", end="")
        for case in CASES:
            name = case["name"]
            cr = r["cases"][name]
            if mode == "none":
                print(f" {'baseline':>12}", end="")
            else:
                mcd = cr.get("mcd_db", "?")
                print(f" {mcd:>8.2f} dB  " if isinstance(mcd, float) else f" {mcd:>12}", end="")
        print()

    # Save results JSON
    with open(RESULTS_DIR / "quality_validation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/quality_validation.json")


if __name__ == "__main__":
    _run()
