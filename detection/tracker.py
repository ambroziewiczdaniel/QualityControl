from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

@dataclass
class TrackState:
    track_id: int
    bbox: Tuple[int,int,int,int]
    cx: float
    cy: float
    decided: bool  # czy już przeszło przez środek
    pass_ok: bool
    color: Tuple[int,int,int]  # BGR
    missed: int = 0

class TrackManager:
    """Prosty tracker po centroidach."""
    
    def __init__(self, max_missed: int = 15, match_thresh: float = 60.0):
        self.max_missed = max_missed
        self.match_thresh = match_thresh
        self._next_id = 1
        self.tracks: Dict[int, TrackState] = {}

    @staticmethod
    def _centroid(bbox: Tuple[int,int,int,int]) -> Tuple[float,float]:
        x1,y1,x2,y2 = bbox
        return (0.5*(x1+x2), 0.5*(y1+y2))

    @staticmethod
    def _dist(a: Tuple[float,float], b: Tuple[float,float]) -> float:
        dx = a[0]-b[0]; dy = a[1]-b[1]
        return (dx*dx+dy*dy)**0.5

    def update(self, detections: List[dict]) -> Dict[int, TrackState]:
        """Dopasowuje detekcje do tracków."""
        for t in self.tracks.values():
            t.missed += 1

        # greedy matching
        for det in detections:
            bbox = det['bbox']
            cx, cy = self._centroid(bbox)

            best_id: Optional[int] = None
            best_d = 1e9
            for tid, t in self.tracks.items():
                d = self._dist((cx, cy), (t.cx, t.cy))
                if d < best_d and d <= self.match_thresh:
                    best_d = d
                    best_id = tid

            if best_id is None:
                # nowy track
                tid = self._next_id; self._next_id += 1
                self.tracks[tid] = TrackState(
                    track_id=tid, bbox=bbox, cx=cx, cy=cy,
                    decided=False, pass_ok=False, color=(0,255,255),
                    missed=0
                )
            else:
                t = self.tracks[best_id]
                t.bbox = bbox; t.cx = cx; t.cy = cy; t.missed = 0

        # usuń stare
        drop_ids = [tid for tid, t in self.tracks.items() if t.missed > self.max_missed]
        for tid in drop_ids:
            del self.tracks[tid]

        return self.tracks

    def decide_if_center(self, frame_w: int, frame_h: int, size_ok: bool, round_ok: bool, bbox: Tuple[int,int,int,int]) -> Tuple[bool, bool]:
        """Sprawdza czy bbox zawiera środek kadru."""
        x1,y1,x2,y2 = bbox
        cx = frame_w // 2
        cy = frame_h // 2
        inside = (x1 <= cx <= x2) and (y1 <= cy <= y2)
        if not inside:
            return (False, False)
        pass_ok = bool(size_ok and round_ok)
        return (True, pass_ok)

    def lock_color(self, tid: int, pass_ok: bool):
        """Blokuje kolor dla tracka (zielony/czerwony)."""
        if tid not in self.tracks:
            return
        t = self.tracks[tid]
        if t.decided:
            return
        t.decided = True
        t.pass_ok = pass_ok
        t.color = (0, 200, 0) if pass_ok else (0, 0, 255)

    def reset(self):
        self.tracks.clear()
        self._next_id = 1

    def update_color_for_anomaly(self, tid: int, is_anomalous: bool):
        """Zmienia kolor na czerwony jeśli wykryto anomalię."""
        if tid not in self.tracks:
            return
        t = self.tracks[tid]
        if is_anomalous:
            t.pass_ok = False
            t.color = (0, 0, 255)

