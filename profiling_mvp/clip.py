from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class Clip:
    """In-memory clip representation used by stress tests and detectors."""

    clip_id: str
    frames: Optional[np.ndarray] = None  # uint8, [T, H, W, C]
    audio: Optional[np.ndarray] = None  # float32, mono or [N, C]
    sample_rate: Optional[int] = None
    label: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def copy(self, suffix: str = "") -> "Clip":
        return Clip(
            clip_id=f"{self.clip_id}{suffix}",
            frames=None if self.frames is None else self.frames.copy(),
            audio=None if self.audio is None else self.audio.copy(),
            sample_rate=self.sample_rate,
            label=self.label,
            meta=dict(self.meta),
        )
