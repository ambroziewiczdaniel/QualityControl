"""
FrameProcessor - przetwarza klatki video z detekcją i śledzeniem
"""
import cv2
import time
import numpy as np
from typing import Dict, Tuple, Optional, List
from detection import CookieDetector, DetectorConfig
from detection.tracker import TrackManager
from detection.renderer import OverlayRenderer
from detection.data_collector import DataCollector
from detection.quality_control import QualityController
from gui.cookie_info import CookieInfo


class FrameProcessor:
    """Główna klasa do przetwarzania klatek - detekcja, tracking, overlay."""
    
    def __init__(self, detector: CookieDetector, tracker: TrackManager, renderer: OverlayRenderer, config: DetectorConfig):
        self.detector = detector
        self.tracker = tracker
        self.renderer = renderer
        self.config = config
        self.data_collector = DataCollector()
        self.quality_controller = QualityController(
            config.anomalib_model_path,
            config.anomaly_threshold,
            surface_threshold=getattr(config, 'surface_threshold', None),
            yolo_threshold=getattr(config, 'yolo_threshold', None)
        )
        # debug info
        print(f"[FrameProcessor] QC Status: {self.quality_controller.get_status()}")
        print(f"[FrameProcessor] QC Inferencer loaded: {self.quality_controller.inferencer is not None}")
        print(f"[FrameProcessor] QC Surface model loaded: {self.quality_controller.surface_model is not None}")
        print(f"[FrameProcessor] QC Shape model loaded: {self.quality_controller.shape_model is not None}")

        self.locked_sizes: Dict[int, Tuple[float, float]] = {}  # track_id -> (w_mm, h_mm)
        self.quality_results: Dict[int, Tuple[float, bool]] = {}
        self.quality_heatmaps: Dict[int, np.ndarray] = {}
        self.saved_cookie_ids = set()
        self.analyzed_track_ids: set = set()  # cache na przeanalizowane
        self.nok_counter: Dict[int, int] = {}  # licznik consecutive NOK
        self.last_save_time = 0.0
        self.debug_start_time: float = 0.0
        self.last_analysis_latency_ms: float = 0.0
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Przetwarza klatkę i zwraca overlay + wyniki."""
        
        # update config dla QC jesli trzeba
        if not self.config.data_collection_mode:
            self.quality_controller.update_config(
                self.config.anomalib_model_path,
                self.config.anomaly_threshold,
                surface_threshold=getattr(self.config, 'surface_threshold', None),
                yolo_threshold=getattr(self.config, 'yolo_threshold', None)
            )

        # detekcja
        _, detections = self.detector.process(frame)
        
        # tracking
        tracks = self.tracker.update(detections)
        
        overlay_bgr = self._prepare_base_image(frame)
        
        fh, fw = overlay_bgr.shape[:2]
        self._draw_center_lines(overlay_bgr, fw, fh)
        
        ok_count = 0
        current_cookie_info = None
        all_cookies: List[CookieInfo] = []
        matched_track_ids = set()
        
        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            best_tid, color = self._find_track(cx, cy, tracks)

            locked_size = None
            is_decided = False
            q_score, q_is_anom = 0.0, False
            heatmap = None

            w_px = x2 - x1 + 1
            h_px = y2 - y1 + 1
            w_mm = w_px / max(1e-9, self.config.px_per_mm)
            h_mm = h_px / max(1e-9, self.config.px_per_mm)
            size_ok = self._check_size(w_mm, h_mm)
            round_ok = det.get('roundness_ok', True)
            roundness = det.get('roundness', 0.0)

            pass_ok_value = False
            should_extract_roi = False
            roi = None

            if best_tid is not None:
                if self.config.debug_mode:
                    print(f"DEBUG: Debug mode active for track {best_tid}")
                    decide = True
                    pass_ok = size_ok and round_ok
                elif self.config.lock_on_center:
                    decide, pass_ok = self.tracker.decide_if_center(
                        fw, fh, size_ok=size_ok, round_ok=round_ok, bbox=bbox
                    )
                else:
                    decide = False
                    pass_ok = False

                if decide:
                    self.tracker.lock_color(best_tid, pass_ok)
                    self.locked_sizes[best_tid] = (w_mm, h_mm)
                    current_cookie_info = (best_tid, w_mm, h_mm, roundness, size_ok, round_ok, pass_ok)
                    pass_ok_value = pass_ok

                    # zbieranie danych tylko przy przekroczeniu środka
                    if self.config.data_collection_mode:
                        has_any_model = (
                            self.quality_controller.inferencer is not None or
                            self.quality_controller.surface_model is not None or
                            self.quality_controller.shape_model is not None
                        )
                        should_extract_roi = self.config.debug_mode or self.config.data_collection_mode or has_any_model

                    if should_extract_roi:
                        rx1, ry1, rx2, ry2 = bbox
                        h, w = frame.shape[:2]
                        pad = 10
                        rx1 = max(0, rx1 - pad)
                        ry1 = max(0, ry1 - pad)
                        rx2 = min(w, rx2 + pad)
                        ry2 = min(h, ry2 + pad)
                        roi = frame[ry1:ry2, rx1:rx2]

                    if self.config.data_collection_mode and roi is not None and roi.size > 0:
                        # rate limit 1fps
                        current_time = time.time()
                        if current_time - self.last_save_time >= 1.0:
                            center_x = fw / 2
                            tolerance = fw * 0.10
                            if (center_x - tolerance) <= cx <= (center_x + tolerance):
                                bbox_area = (x2 - x1) * (y2 - y1)
                                frame_area = fw * fh
                                if (bbox_area / frame_area) < 0.5:
                                    self.data_collector.base_path = self.config.collection_path
                                    label = "good" if pass_ok else "bad"
                                    self.data_collector.save_sample(roi, label=label, prefix=f"cookie_{best_tid}")
                                    self.last_save_time = current_time

            # analiza jakości - tylko przy center crossing albo z cache
            if not self.config.data_collection_mode or self.config.debug_mode:
                has_any_model = (
                    self.quality_controller.inferencer is not None or
                    self.quality_controller.surface_model is not None or
                    self.quality_controller.shape_model is not None
                )

                if has_any_model and best_tid is not None:
                    if best_tid in self.analyzed_track_ids:
                        # z cache
                        cached = self.quality_results.get(best_tid)
                        if cached:
                            q_score, q_is_anom = cached
                        heatmap = self.quality_heatmaps.get(best_tid)
                    elif decide:
                        # analiza tylko przy decide=True (crossing center)
                        if roi is None:
                            rx1, ry1, rx2, ry2 = bbox
                            h, w = frame.shape[:2]
                            pad = 10
                            rx1 = max(0, rx1 - pad)
                            ry1 = max(0, ry1 - pad)
                            rx2 = min(w, rx2 + pad)
                            ry2 = min(h, ry2 + pad)
                            roi = frame[ry1:ry2, rx1:rx2]

                        if roi is not None and roi.size > 0:
                            try:
                                res = None
                                if hasattr(self.quality_controller, 'predict'):
                                    res = self.quality_controller.predict(roi)
                                elif hasattr(self.quality_controller, 'analyze'):
                                    res = self.quality_controller.analyze(roi)
                                elif hasattr(self.quality_controller, 'infer'):
                                    res = self.quality_controller.infer(roi)

                                if isinstance(res, tuple) and res:
                                    if len(res) >= 2:
                                        q_score = float(res[0])
                                        q_is_anom = bool(res[1])
                                    if len(res) >= 3:
                                        heatmap = res[2]
                            except Exception:
                                q_score, q_is_anom, heatmap = 0.0, False, None

                            # cache results
                            self.quality_results[best_tid] = (q_score, q_is_anom)
                            self.analyzed_track_ids.add(best_tid)
                            if heatmap is not None:
                                self.quality_heatmaps[best_tid] = heatmap

                            # update kolor na czerwony jeśli anomalia
                            if q_is_anom:
                                self.tracker.update_color_for_anomaly(best_tid, q_is_anom)

                            # NOK counter dla 3-consecutive logic
                            if q_is_anom:
                                self.nok_counter[best_tid] = self.nok_counter.get(best_tid, 0) + 1
                            else:
                                self.nok_counter[best_tid] = 0

                    # build cookie info
                    t = tracks.get(best_tid)
                    if t is not None:
                        color = t.color
                        locked_size = self.locked_sizes.get(best_tid)
                        is_decided = t.decided
                        matched_track_ids.add(best_tid)

                        if is_decided:
                            final_pass_ok = t.pass_ok
                        else:
                            final_pass_ok = False

                        # 3 consecutive NOK = fail
                        nok_count = self.nok_counter.get(best_tid, 0)
                        if nok_count >= 3:
                            final_pass_ok = False
                            q_is_anom = True

                        cookie_info = CookieInfo(
                            track_id=best_tid,
                            w_mm=w_mm,
                            h_mm=h_mm,
                            roundness=roundness,
                            size_ok=size_ok,
                            round_ok=round_ok,
                            pass_ok=final_pass_ok,
                            decided=is_decided,
                            quality_score=q_score,
                            is_anomalous=q_is_anom,
                            yolo_score=getattr(self.quality_controller, 'last_shape_score', 0.0),
                            surface_score=getattr(self.quality_controller, 'last_surface_score', 0.0),
                            bbox=bbox
                        )
                        all_cookies.append(cookie_info)
                    else:
                        # no matching track - fallback
                        color = (0, 255, 255)
                        cookie_info = CookieInfo(
                            track_id=best_tid,
                            w_mm=w_mm,
                            h_mm=h_mm,
                            roundness=roundness,
                            size_ok=size_ok,
                            round_ok=round_ok,
                            pass_ok=not q_is_anom,
                            decided=False,
                            quality_score=q_score,
                            is_anomalous=q_is_anom,
                            yolo_score=getattr(self.quality_controller, 'last_shape_score', 0.0),
                            surface_score=getattr(self.quality_controller, 'last_surface_score', 0.0),
                            bbox=bbox
                        )
                        all_cookies.append(cookie_info)

            # heatmap z cache
            if best_tid is not None and best_tid in self.quality_heatmaps:
                heatmap = self.quality_heatmaps[best_tid]

            # rysowanie
            sz_ok, _ = self.renderer.draw_detection(
                overlay_bgr, det, color,
                target_w_mm=self.config.target_w_mm,
                target_h_mm=self.config.target_h_mm,
                tol_w_mm=self.config.tol_w_mm,
                tol_h_mm=self.config.tol_h_mm,
                track_id=best_tid,
                locked_size=locked_size,
                is_decided=is_decided,
                quality_score=q_score,
                is_anomalous=q_is_anom,
                heatmap=heatmap
            )

            if sz_ok and round_ok:
                ok_count += 1

        # statsy
        stats = {'good': 0, 'bad': 0}
        for cookie in all_cookies:
            if cookie.decided:
                if cookie.pass_ok:
                    stats['good'] += 1
                else:
                    stats['bad'] += 1
        
        return overlay_bgr, {
            'detections': detections,
            'tracks': tracks,
            'ok_count': ok_count,
            'current_cookie_info': current_cookie_info,
            'all_cookies': all_cookies,
            'stats': stats,
            'quality_heatmaps': self.quality_heatmaps
        }
    
    def _prepare_base_image(self, frame: np.ndarray) -> np.ndarray:
        """Przygotowuje obraz bazowy."""
        if self.config.show_mask_only:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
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
            return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        return frame.copy()
    
    def _draw_center_lines(self, overlay: np.ndarray, fw: int, fh: int):
        """Rysuje linie środkowe."""
        cv2.line(overlay, (fw // 2, 0), (fw // 2, fh), (80, 80, 80), 1)
        cv2.line(overlay, (0, fh // 2), (fw, fh // 2), (80, 80, 80), 1)
    
    def _find_track(self, cx: float, cy: float, tracks: Dict) -> Tuple[Optional[int], Tuple[int, int, int]]:
        """Szuka najlepszego tracka dla detekcji."""
        best_tid = None
        best_d = 1e9
        for tid, t in tracks.items():
            d = ((cx - t.cx) ** 2 + (cy - t.cy) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_tid = tid
        
        if best_tid is None:
            return None, (0, 255, 255)
        return best_tid, tracks[best_tid].color
    
    def _check_size(self, w_mm: float, h_mm: float) -> bool:
        """Sprawdza czy rozmiar mieści się w tolerancji."""
        return ((self.config.target_w_mm - self.config.tol_w_mm) <= w_mm <= (self.config.target_w_mm + self.config.tol_w_mm) and
                (self.config.target_h_mm - self.config.tol_h_mm) <= h_mm <= (self.config.target_h_mm + self.config.tol_h_mm))

    def reset(self):
        """Reset stanu."""
        self.tracker.reset()
        self.locked_sizes.clear()
        self.quality_results.clear()
        self.quality_heatmaps.clear()
        self.saved_cookie_ids.clear()
        self.analyzed_track_ids.clear()
        self.nok_counter.clear()

