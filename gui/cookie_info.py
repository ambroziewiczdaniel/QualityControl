from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class CookieInfo:
    """Dane o ciasteczku."""
    track_id: int
    w_mm: float
    h_mm: float
    roundness: float
    size_ok: bool
    round_ok: bool
    pass_ok: bool
    decided: bool
    quality_score: float = 0.0
    is_anomalous: bool = False
    yolo_score: float = 0.0
    surface_score: float = 0.0
    bbox: Optional[Tuple[int, int, int, int]] = None
