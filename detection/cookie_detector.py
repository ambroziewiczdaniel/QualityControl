from typing import List, Tuple, Dict
import numpy as np
import cv2
import math
from .config import DetectorConfig
import os
import json


class CookieDetector:
    """Wykrywa jasne obiekty na ciemnym tle, liczy roundness."""

    def __init__(self, config: DetectorConfig | None = None, homography_path: str | None = None):
        self.config = config or DetectorConfig()
        self.H = None

        if homography_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            homography_path = os.path.join(os.path.dirname(base_dir), "config", "homography.json")

        # wczytanie homografii jeśli jest
        try:
            if os.path.isfile(homography_path):
                with open(homography_path, "r", encoding="utf-8") as f:
                    arr = np.array(json.load(f), dtype=np.float64)
                if arr.shape == (3, 3):
                    self.H = arr
                else:
                    print(f"[WARN] Homography in {homography_path} has shape {arr.shape}, expected (3,3). Ignoring.")
            else:
                print(f"[INFO] No homography file at {homography_path} – continuing without rectification.")
        except Exception as e:
            print(f"[WARN] Could not load homography ({homography_path}): {e}")
            self.H = None

    def update_config(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.config.blur and self.config.blur > 0:
            k = int(self.config.blur)
            if k % 2 == 0:
                k += 1
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        thresh_type = cv2.THRESH_BINARY_INV if self.config.invert_threshold else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, int(self.config.threshold), 255, thresh_type)

        if self.config.open_k and self.config.open_k > 0:
            k = int(self.config.open_k)
            kernel = np.ones((k, k), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def _compute_roundness(self, roi_mask: np.ndarray) -> float:
        """R = 4*pi*A / P^2"""
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return 0.0
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area <= 0:
            return 0.0
        perim = cv2.arcLength(c, True)
        if perim <= 1e-6:
            return 0.0
        return float((4.0 * math.pi * area) / (perim * perim))

    def process(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """Przetwarza klatkę, zwraca overlay i listę detekcji."""
        frame_for_proc = frame_bgr

        if self.H is not None:
            h, w = frame_bgr.shape[:2]
            frame_for_proc = cv2.warpPerspective(frame_bgr, self.H, (w, h), flags=cv2.INTER_LINEAR)

        mask = self._preprocess(frame_for_proc)
        overlay = frame_for_proc.copy()

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        comps: List[Tuple[int,int,int,int,int,int]] = []
        for lab in range(1, num_labels):
            x, y, w, h, area = stats[lab]
            if area < self.config.min_area:
                continue
            if w < self.config.min_run or h < self.config.min_run:
                continue
            comps.append((lab, int(x), int(y), int(w), int(h), int(area)))

        comps = sorted(comps, key=lambda c: c[5], reverse=True)[: self.config.max_components]

        detections: List[Dict] = []

        for i, (lab, x, y, w, h, area) in enumerate(comps, start=1):
            roi_lab = labels[y:y+h, x:x+w]
            roi_mask = (roi_lab == lab).astype(np.uint8) * 255

            R = self._compute_roundness(roi_mask)
            round_ok = R >= float(self.config.min_roundness)

            if self.config.filter_by_roundness and not round_ok:
                continue

            x1, y1, x2, y2 = x, y, x + w - 1, y + h - 1

            color = (0, 255, 0) if round_ok else (0, 0, 255)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

            if self.config.draw_labels:
                label = f"#{i} {w}x{h} A:{area}"
                cv2.putText(overlay, label, (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

            if self.config.draw_roundness:
                cv2.putText(overlay, f"R={R:.2f}", (x1, min(y2 + 16, overlay.shape[0] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            detections.append({
                'bbox': (x1, y1, x2, y2),
                'w': int(w),
                'h': int(h),
                'area': int(area),
                'roundness': float(R),
                'roundness_ok': bool(round_ok)
            })

        return overlay, detections