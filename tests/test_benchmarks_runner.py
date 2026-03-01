from __future__ import annotations

import numpy as np
import pytest

from benchmarks.run_benchmarks import (
    effective_tier1_runs,
    evaluate_quality_gates,
    filter_benchmark_names,
    fit_power_law_exponent,
    make_synthetic_reference_audio,
    summarize_seconds,
)


def test_summarize_seconds_reports_median_and_std_ms() -> None:
    out = summarize_seconds([1.0, 2.0, 3.0])
    assert out["median_ms"] == pytest.approx(2000.0, abs=1e-9)
    assert out["std_ms"] == pytest.approx(816.49658, rel=1e-6)


def test_quality_gate_allows_small_numerical_jitter() -> None:
    sample_rate = 44_100
    t = np.arange(0, sample_rate, dtype=np.float32) / sample_rate
    reference = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    candidate = reference + np.float32(1e-6)

    gates = evaluate_quality_gates(
        reference_audio=reference,
        candidate_audio=candidate,
        sample_rate=sample_rate,
        det_atol=1e-5,
        det_rtol=1e-4,
    )
    assert gates["determinism_ok"] is True
    assert gates["non_silence_ok"] is True
    assert gates["duration_ok"] is True
    assert gates["quality_ok"] is True


def test_quality_gate_rejects_short_or_silent_audio() -> None:
    sample_rate = 44_100
    short_silent = np.zeros(sample_rate // 4, dtype=np.float32)
    gates = evaluate_quality_gates(
        reference_audio=short_silent,
        candidate_audio=short_silent,
        sample_rate=sample_rate,
        det_atol=1e-5,
        det_rtol=1e-4,
    )
    assert gates["non_silence_ok"] is False
    assert gates["duration_ok"] is False
    assert gates["quality_ok"] is False


def test_fit_power_law_exponent_recovers_linear_and_quadratic() -> None:
    linear_n = fit_power_law_exponent(x=[8, 16, 32, 64], y=[1.0, 2.0, 4.0, 8.0])
    quad_n = fit_power_law_exponent(x=[8, 16, 32, 64], y=[1.0, 4.0, 16.0, 64.0])
    assert linear_n == pytest.approx(1.0, abs=1e-6)
    assert quad_n == pytest.approx(2.0, abs=1e-6)


def test_filter_benchmark_names_is_case_insensitive() -> None:
    names = ["bench_model_load", "bench_dit_forward_single", "bench_dac_decode"]
    assert filter_benchmark_names(names, "DIT") == ["bench_dit_forward_single"]
    assert filter_benchmark_names(names, "") == names


def test_effective_tier1_runs_caps_model_load_to_three() -> None:
    assert effective_tier1_runs("bench_model_load", 1) == 1
    assert effective_tier1_runs("bench_model_load", 3) == 3
    assert effective_tier1_runs("bench_model_load", 5) == 3
    assert effective_tier1_runs("bench_text_encode", 5) == 5


def test_synthetic_reference_audio_is_deterministic() -> None:
    a = make_synthetic_reference_audio(sample_rate=44_100, duration_s=10.0)
    b = make_synthetic_reference_audio(sample_rate=44_100, duration_s=10.0)
    assert a.dtype == np.float32
    assert np.array_equal(a, b)
