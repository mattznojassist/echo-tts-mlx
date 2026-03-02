from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

from echo_tts_mlx.phase0.common import DEFAULT_DAC_CHECKPOINT


HAS_TORCH = importlib.util.find_spec("torch") is not None


def _mlx_runtime_available() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    # Probe MLX import in a subprocess so a native crash does not abort pytest.
    proc = subprocess.run(
        [sys.executable, "-c", "import mlx.core as mx; _ = mx.array([0], dtype=mx.float32)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


HAS_MLX = _mlx_runtime_available()


@pytest.mark.skipif(not DEFAULT_DAC_CHECKPOINT.exists(), reason="upstream DAC checkpoint not present")
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
@pytest.mark.skipif(not HAS_MLX, reason="mlx not installed")
def test_phase0_parity_runner_smoke(tmp_path) -> None:
    from echo_tts_mlx.phase0.run import main

    out_json = tmp_path / "phase0_report.json"
    rc = main(
        [
            "--dac",
            str(DEFAULT_DAC_CHECKPOINT),
            "--samples",
            "2048",
            "--seed",
            "0",
            "--json",
            str(out_json),
        ]
    )

    # Accept 0 (full parity pass) or 1 (ran but parity threshold failed);
    # 2 means dependency/runtime setup failure.
    assert rc in (0, 1)
    assert out_json.exists()
