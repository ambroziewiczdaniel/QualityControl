import cv2
from typing import Tuple
import numpy as np

class OverlayRenderer:
    """Rysuje overlay na klatkach."""
    
    def __init__(self, px_per_mm: float):
        self.px_per_mm = float(px_per_mm)

    def px_to_mm(self, px: int | float) -> float:
        return float(px) / self.px_per_mm if self.px_per_mm > 0 else 0.0

    def size_check(self, w_mm: float, h_mm: float, target_w: float, target_h: float, tol_w: float, tol_h: float) -> Tuple[bool, bool]:
        ok_w = (target_w - tol_w) <= w_mm <= (target_w + tol_w)
        ok_h = (target_h - tol_h) <= h_mm <= (target_h + tol_h)
        return ok_w, ok_h

    def draw_detection(self, frame_bgr, det: dict, color: Tuple[int,int,int], target_w_mm: float, target_h_mm: float, tol_w_mm: float, tol_h_mm: float, track_id: int = None, locked_size: Tuple[float, float] = None, is_decided: bool = False, quality_score: float = 0.0, is_anomalous: bool = False, heatmap: np.ndarray = None):
        (x1,y1,x2,y2) = det['bbox']
        w_px = x2 - x1 + 1
        h_px = y2 - y1 + 1
        
        # heatmap overlay
        if heatmap is not None:
            try:
                if hasattr(heatmap, 'cpu'):
                    heatmap = heatmap.cpu().numpy()
                
                if heatmap.dtype != np.uint8:
                    heatmap_norm = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255).astype(np.uint8)
                else:
                    heatmap_norm = heatmap
                
                # fix dimensions
                if len(heatmap_norm.shape) == 3:
                    if heatmap_norm.shape[0] == 1:
                        heatmap_norm = heatmap_norm[0, :, :]
                    elif heatmap_norm.shape[2] == 1:
                        heatmap_norm = heatmap_norm[:, :, 0]
                    else:
                        heatmap_norm = np.max(heatmap_norm, axis=0)
                
                heatmap_resized = cv2.resize(heatmap_norm, (w_px, h_px))
                heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
                
                roi = frame_bgr[y1:y2+1, x1:x2+1]
                h_roi, w_roi = roi.shape[:2]
                heatmap_colored = cv2.resize(heatmap_colored, (w_roi, h_roi))
                
                blended = cv2.addWeighted(roi, 0.6, heatmap_colored, 0.4, 0)
                frame_bgr[y1:y2+1, x1:x2+1] = blended
                
            except Exception as e:
                print(f"Error drawing heatmap: {e}")

        # rozmiar z locka albo aktualny
        if locked_size is not None and is_decided:
            w_mm, h_mm = locked_size
        else:
            w_mm = self.px_to_mm(w_px)
            h_mm = self.px_to_mm(h_px)

        # ramka
        final_color = color
        if is_anomalous:
            final_color = (0, 0, 255)
            
        cv2.rectangle(frame_bgr, (x1,y1), (x2,y2), final_color, 2)

        # numer tracka
        if track_id is not None:
            id_text = f"#{track_id}"
            (text_width, text_height), baseline = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame_bgr, (x2 - text_width - 4, y1 - text_height - 4), (x2, y1 + baseline), final_color, -1)
            cv2.putText(frame_bgr, id_text, (x2 - text_width - 2, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # wymiary
        right_text = f"{w_mm:.1f} mm"
        cv2.putText(frame_bgr, right_text, (min(frame_bgr.shape[1]-150, x2+6), max(0, y1+15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, final_color, 1, cv2.LINE_AA)

        bottom_text = f"{h_mm:.1f} mm"
        cv2.putText(frame_bgr, bottom_text, (max(0, x1), min(frame_bgr.shape[0]-5, y2+18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, final_color, 1, cv2.LINE_AA)

        # roundness + wymiary + QC
        R = det.get('roundness', 0.0)
        current_w_mm = self.px_to_mm(w_px)
        current_h_mm = self.px_to_mm(h_px)
        size_ok_w, size_ok_h = self.size_check(current_w_mm, current_h_mm, target_w_mm, target_h_mm, tol_w_mm, tol_h_mm)
        size_ok = size_ok_w and size_ok_h

        base_color = (0, 255, 0) if size_ok else (0, 0, 255)
        text = f"R={R:.2f}   X:{current_w_mm:.1f} mm   Y:{current_h_mm:.1f} mm"
        
        if quality_score > 0 or is_anomalous:
            qc_text = "ANOMALY" if is_anomalous else "OK"
            text += f" | QC:{qc_text} ({quality_score:.2f})"
            
        cv2.putText(frame_bgr, text, (x1, min(frame_bgr.shape[0]-5, y2+36)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, base_color, 1, cv2.LINE_AA)

        return size_ok, (w_mm, h_mm)
