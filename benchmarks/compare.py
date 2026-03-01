from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _pct_change(*, baseline: float, current: float) -> float:
    if baseline == 0.0:
        return 0.0
    return (current - baseline) / baseline * 100.0


def _status_icon(change_pct: float) -> str:
    # Lower wall time is better, so negative change is an improvement.
    if change_pct <= -2.0:
        return "✅"
    if change_pct >= 10.0:
        return "❌"
    if change_pct >= 5.0:
        return "⚠️"
    return ""


def _fmt_ms(value_ms: float | None) -> str:
    if value_ms is None:
        return "-"
    return f"{value_ms:.1f}ms"


def _fmt_s(value_s: float | None) -> str:
    if value_s is None:
        return "-"
    return f"{value_s:.2f}s"


def _print_tier1(baseline: dict[str, Any], current: dict[str, Any]) -> None:
    keys = sorted(set(baseline.keys()) | set(current.keys()))
    if not keys:
        return

    print("Component Microbenchmarks (Tier 1):")
    print(f"{'benchmark':30} {'baseline':>12} {'current':>12} {'change':>10}")
    for key in keys:
        b = baseline.get(key, {})
        c = current.get(key, {})
        b_ms = b.get("median_ms")
        c_ms = c.get("median_ms")
        change = _pct_change(baseline=float(b_ms), current=float(c_ms)) if b_ms is not None and c_ms is not None else 0.0
        icon = _status_icon(change)
        change_str = f"{change:+.1f}% {icon}".rstrip()
        print(f"{key:30} {_fmt_ms(b_ms):>12} {_fmt_ms(c_ms):>12} {change_str:>10}")
    print()


def _print_tier2(baseline: dict[str, Any], current: dict[str, Any]) -> None:
    keys = sorted(set(baseline.keys()) | set(current.keys()))
    if not keys:
        return

    print("Pipeline Benchmarks (Tier 2):")
    print(f"{'benchmark':30} {'baseline':>12} {'current':>12} {'change':>10}")
    for key in keys:
        b = baseline.get(key, {})
        c = current.get(key, {})
        b_s = b.get("wall_time_s")
        c_s = c.get("wall_time_s")
        if b_s is None or c_s is None:
            # Scaling/ttfb entries do not always include wall_time_s.
            b_s = b.get("ttfb_s")
            c_s = c.get("ttfb_s")
        change = _pct_change(baseline=float(b_s), current=float(c_s)) if b_s is not None and c_s is not None else 0.0
        icon = _status_icon(change)
        change_str = f"{change:+.1f}% {icon}".rstrip()
        print(f"{key:30} {_fmt_s(b_s):>12} {_fmt_s(c_s):>12} {change_str:>10}")
    print()


def _print_tier3(baseline: dict[str, Any], current: dict[str, Any]) -> None:
    keys = sorted(set(baseline.keys()) | set(current.keys()))
    if not keys:
        return

    print("Cross-Implementation (Tier 3):")
    print(f"{'case':30} {'baseline':>12} {'current':>12} {'change':>10}")
    for key in keys:
        b = baseline.get(key, {})
        c = current.get(key, {})
        b_s = b.get("wall_time_s")
        c_s = c.get("wall_time_s")
        change = _pct_change(baseline=float(b_s), current=float(c_s)) if b_s is not None and c_s is not None else 0.0
        icon = _status_icon(change)
        change_str = f"{change:+.1f}% {icon}".rstrip()
        print(f"{key:30} {_fmt_s(b_s):>12} {_fmt_s(c_s):>12} {change_str:>10}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two benchmark_results.json files")
    parser.add_argument("baseline", type=Path, help="Baseline JSON report")
    parser.add_argument("current", type=Path, help="Current JSON report")
    args = parser.parse_args(argv)

    base = _load(args.baseline)
    cur = _load(args.current)

    _print_tier1(base.get("tier1", {}), cur.get("tier1", {}))
    _print_tier2(base.get("tier2", {}), cur.get("tier2", {}))
    _print_tier3(base.get("tier3", {}), cur.get("tier3", {}))

    print("Thresholds: ✅ >2% improvement, ⚠️ >5% regression, ❌ >10% regression")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
