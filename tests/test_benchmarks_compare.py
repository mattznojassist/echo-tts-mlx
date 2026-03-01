from __future__ import annotations

import json
from pathlib import Path

from benchmarks.compare import main


def test_compare_prints_tier3_table(tmp_path: Path, capsys) -> None:
    baseline = {
        "tier3": {
            "case_a": {"wall_time_s": 10.0},
            "case_b": {"wall_time_s": 20.0},
        }
    }
    current = {
        "tier3": {
            "case_a": {"wall_time_s": 9.5},
            "case_b": {"wall_time_s": 21.0},
        }
    }

    baseline_path = tmp_path / "baseline.json"
    current_path = tmp_path / "current.json"
    baseline_path.write_text(json.dumps(baseline))
    current_path.write_text(json.dumps(current))

    rc = main([str(baseline_path), str(current_path)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Cross-Implementation (Tier 3):" in captured.out
    assert "case_a" in captured.out
    assert "case_b" in captured.out
