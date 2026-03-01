"""Phase 0 parity/timing harness for single-frame DAC encode+decode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .common import DEFAULT_DAC_CHECKPOINT, WNFoldStats, load_and_fold_dac_state
from .mlx_impl import MlxFishS1DAC
from .torch_ref import TorchFishS1DAC


def _array_stats(name: str, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = np.abs(a - b)
    return {
        "name": name,
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
    }


def _as_numpy(x: Any) -> np.ndarray:
    # torch.Tensor path
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    # mlx.array path
    try:
        return np.array(x)
    except Exception as exc:
        raise TypeError(f"Unable to convert type to numpy: {type(x)!r}") from exc


def _print_fold_stats(stats: WNFoldStats) -> None:
    print("Fold stats:")
    print(f"  total keys loaded:      {stats.total_keys}")
    print(f"  skipped buffers:        {stats.skipped_buffers}")
    print(f"  folded new-style WN:    {stats.folded_new_style}")
    print(f"  folded old-style WN:    {stats.folded_old_style}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dac", type=Path, default=DEFAULT_DAC_CHECKPOINT)
    p.add_argument("--samples", type=int, default=2048, help="Audio samples for single-frame encode probe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--atol", type=float, default=1e-3)
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if not args.dac.exists():
        raise FileNotFoundError(f"DAC checkpoint not found: {args.dac}")

    print(f"Loading DAC checkpoint: {args.dac}")
    np_state, fold_stats = load_and_fold_dac_state(args.dac)
    _print_fold_stats(fold_stats)

    np.random.seed(args.seed)
    audio_np = np.random.randn(1, 1, args.samples).astype(np.float32)

    report: dict[str, Any] = {
        "checkpoint": str(args.dac),
        "seed": args.seed,
        "samples": args.samples,
        "atol": args.atol,
        "rtol": args.rtol,
        "fold_stats": fold_stats.__dict__,
    }

    # Torch run
    try:
        import torch
    except Exception as exc:
        print(f"Torch unavailable: {exc}")
        report["torch_available"] = False
        torch_model = None
    else:
        report["torch_available"] = True
        torch_model = TorchFishS1DAC(np_state, device="cpu")

    # MLX run
    try:
        import mlx.core as mx
    except Exception as exc:
        print(f"MLX unavailable: {exc}")
        report["mlx_available"] = False
        mlx_model = None
    else:
        report["mlx_available"] = True
        mlx_model = MlxFishS1DAC(np_state)

    if torch_model is None or mlx_model is None:
        print("Cannot run parity: both torch and mlx must be available.")
        if args.json is not None:
            args.json.write_text(json.dumps(report, indent=2))
        return 2

    # Encode parity
    torch_audio = torch.from_numpy(audio_np)
    start = time.perf_counter()
    with torch.inference_mode():
        torch_zq, torch_codes, torch_latents = torch_model.encode_zq(torch_audio)
    torch_encode_s = time.perf_counter() - start

    mx_audio = mx.array(audio_np)
    start = time.perf_counter()
    mlx_zq, mlx_codes, mlx_latents = mlx_model.encode_zq(mx_audio)
    mx.eval(mlx_zq, mlx_codes, mlx_latents)
    mlx_encode_s = time.perf_counter() - start

    zq_stats = _array_stats("encode_zq", _as_numpy(torch_zq), _as_numpy(mlx_zq))
    codes_stats = _array_stats("encode_codes", _as_numpy(torch_codes).astype(np.float32), _as_numpy(mlx_codes).astype(np.float32))
    lat_stats = _array_stats("encode_latents", _as_numpy(torch_latents), _as_numpy(mlx_latents))

    encode_ok = (
        np.allclose(_as_numpy(torch_zq), _as_numpy(mlx_zq), atol=args.atol, rtol=args.rtol)
        and np.allclose(_as_numpy(torch_codes), _as_numpy(mlx_codes), atol=0, rtol=0)
        and np.allclose(_as_numpy(torch_latents), _as_numpy(mlx_latents), atol=args.atol, rtol=args.rtol)
    )

    # Decode parity (decode the encoded z_q)
    start = time.perf_counter()
    with torch.inference_mode():
        torch_audio_out = torch_model.decode_zq(torch_zq)
    torch_decode_s = time.perf_counter() - start

    start = time.perf_counter()
    mlx_audio_out = mlx_model.decode_zq(mlx_zq)
    mx.eval(mlx_audio_out)
    mlx_decode_s = time.perf_counter() - start

    decode_stats = _array_stats("decode_audio", _as_numpy(torch_audio_out), _as_numpy(mlx_audio_out))
    decode_ok = np.allclose(_as_numpy(torch_audio_out), _as_numpy(mlx_audio_out), atol=args.atol, rtol=args.rtol)

    report["encode"] = {
        "ok": bool(encode_ok),
        "torch_seconds": float(torch_encode_s),
        "mlx_seconds": float(mlx_encode_s),
        "z_q": zq_stats,
        "codes": codes_stats,
        "latents": lat_stats,
    }
    report["decode"] = {
        "ok": bool(decode_ok),
        "torch_seconds": float(torch_decode_s),
        "mlx_seconds": float(mlx_decode_s),
        "audio": decode_stats,
    }

    print("Encode parity:", "PASS" if encode_ok else "FAIL")
    print("Decode parity:", "PASS" if decode_ok else "FAIL")
    print(f"Encode time  (torch/mlx): {torch_encode_s:.4f}s / {mlx_encode_s:.4f}s")
    print(f"Decode time  (torch/mlx): {torch_decode_s:.4f}s / {mlx_decode_s:.4f}s")
    print(f"Encode z_q max abs diff:  {zq_stats['max_abs']:.6f}")
    print(f"Decode max abs diff:      {decode_stats['max_abs']:.6f}")

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2))
        print(f"Wrote report JSON: {args.json}")

    return 0 if (encode_ok and decode_ok) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
