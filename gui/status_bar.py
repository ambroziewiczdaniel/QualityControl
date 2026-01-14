"""
Pasek statusu
"""
import tkinter as tk
from typing import Optional
import cv2
import numpy as np
from detection.config import DetectorConfig


class StatusBar:
    """Wyświetla status na dole okna."""
    
    def __init__(self, parent: tk.Tk):
        self.status = tk.Label(parent, text="Ready", bg="#212121", fg="#BDBDBD", anchor="w")
        self.status.pack(fill=tk.X, padx=20, pady=(0, 12))
        self.config: Optional[DetectorConfig] = None
    
    def set_config(self, config: DetectorConfig):
        self.config = config
    
    def update(self, det_count: int, ok_count: int, fps: float, frame: np.ndarray = None):
        if det_count == 0 and frame is not None and self.config is not None:
            # debug info
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_val = int(gray.mean())
            max_val = int(gray.max())
            min_val = int(gray.min())
            threshold_val = int(self.config.threshold)
            debug_info = f" | Threshold: {threshold_val} | Gray: {min_val}-{max_val} (śr: {mean_val})"
            status_text = f"Detekcje: {det_count} (OK: {ok_count}/{det_count})    FPS: {fps:.1f}{debug_info}"
        else:
            status_text = f"Detekcje: {det_count} (OK: {ok_count}/{det_count})    FPS: {fps:.1f}"
        
        self.status.config(text=status_text)
    
    def set_text(self, text: str, color: str = "#BDBDBD"):
        self.status.config(text=text, fg=color)

