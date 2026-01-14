"""
Dialog z heatmapą anomalii
"""
import tkinter as tk
import cv2
import numpy as np
from PIL import Image, ImageTk


class AnomalyHeatmapDialog:
    """Pokazuje heatmapę wykrytego defektu."""
    
    def __init__(self, parent: tk.Tk, track_id: int, heatmap: np.ndarray, score: float):
        self.parent = parent
        self.track_id = track_id
        self.heatmap = heatmap
        self.score = score
        
    def show(self):
        dialog = tk.Toplevel(self.parent)
        dialog.title(f"Defekt wykryty - Ciastko ID {self.track_id}")
        dialog.configure(bg="#1E1E1E")
        dialog.resizable(False, False)
        
        title_label = tk.Label(
            dialog,
            text=f"⚠️ Wykryto defekt (Wynik: {self.score:.2f})",
            bg="#1E1E1E",
            fg="#FF6E6E",
            font=("Arial", 14, "bold")
        )
        title_label.pack(pady=(20, 10))
        
        heatmap_img = self._prepare_heatmap_visualization()
        
        heatmap_label = tk.Label(dialog, bg="#1E1E1E")
        heatmap_label.pack(padx=20, pady=10)
        
        heatmap_pil = Image.fromarray(heatmap_img)
        heatmap_tk = ImageTk.PhotoImage(heatmap_pil)
        heatmap_label.config(image=heatmap_tk)
        heatmap_label.image = heatmap_tk
        
        close_btn = tk.Button(
            dialog,
            text="Zamknij",
            command=dialog.destroy,
            bg="#3A3A3A",
            fg="#FFFFFF",
            font=("Arial", 10),
            padx=20,
            pady=5
        )
        close_btn.pack(pady=(10, 20))
        
        dialog.update_idletasks()
        x = self.parent.winfo_x() + (self.parent.winfo_width() // 2) - (dialog.winfo_width() // 2)
        y = self.parent.winfo_y() + (self.parent.winfo_height() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f"+{x}+{y}")
        
        dialog.grab_set()
        
    def _prepare_heatmap_visualization(self) -> np.ndarray:
        if self.heatmap.dtype != np.uint8:
            heatmap_normalized = ((self.heatmap - self.heatmap.min()) / 
                                 (self.heatmap.max() - self.heatmap.min() + 1e-8) * 255).astype(np.uint8)
        else:
            heatmap_normalized = self.heatmap
            
        if len(heatmap_normalized.shape) == 3:
            heatmap_normalized = heatmap_normalized[:, :, 0]
        
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        h, w = heatmap_rgb.shape[:2]
        if w < 400 or h < 400:
            scale = max(400 / w, 400 / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            heatmap_rgb = cv2.resize(heatmap_rgb, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        return heatmap_rgb
