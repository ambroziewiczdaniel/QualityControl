"""
Wyświetla klatki video w GUI
"""
import tkinter as tk
from PIL import Image, ImageTk
import cv2
import numpy as np


class VideoDisplay:
    """Wyświetla klatki video, skaluje FullHD do okna."""

    MAX_WIDTH = 920
    MAX_HEIGHT = 680

    def __init__(self, parent_frame: tk.Frame):
        self.parent_frame = parent_frame
        self.video_label = tk.Label(parent_frame, bg="#212121")
        self.video_label.pack(fill=tk.BOTH, expand=True)
    
    def update_frame(self, frame_bgr: np.ndarray):
        overlay_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(overlay_rgb)

        img_w, img_h = img.size

        scale_w = self.MAX_WIDTH / img_w
        scale_h = self.MAX_HEIGHT / img_h
        scale = min(scale_w, scale_h, 1.0)

        if scale < 1.0:
            new_w = int(img_w * scale)
            new_h = int(img_h * scale)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk)

