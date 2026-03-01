"""Phase 3 PyTorch reference wrapper for converted Fish S1-DAC weights."""

from __future__ import annotations

from pathlib import Path

from ..autoencoder import DEFAULT_CONVERTED_WEIGHTS_DIR, load_converted_dac_state
from ..phase0.torch_ref import TorchFishS1DAC as _Phase0TorchFishS1DAC


class TorchFishS1DAC(_Phase0TorchFishS1DAC):
    """PyTorch CPU reference model loaded from converted checkpoints."""

    @classmethod
    def from_pretrained(
        cls,
        weights_dir: str | Path = DEFAULT_CONVERTED_WEIGHTS_DIR,
        *,
        device: str = "cpu",
    ) -> "TorchFishS1DAC":
        state = load_converted_dac_state(weights_dir)
        return cls(state, device=device)
