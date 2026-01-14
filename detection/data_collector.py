import os
import cv2
import numpy as np
import uuid
from datetime import datetime
from typing import Optional

class DataCollector:
    """Zbiera i zapisuje próbki do datasetu."""
    
    def __init__(self, base_path: str = "training/dataset"):
        self.base_path = base_path
        self._ensure_dirs()
        
    def _ensure_dirs(self):
        for label in ["good", "anomaly"]:
            path = os.path.join(self.base_path, label)
            os.makedirs(path, exist_ok=True)
            
    def save_sample(self, image: np.ndarray, label: str = "good", prefix: str = "") -> Optional[str]:
        """Zapisuje próbkę do datasetu."""
        if image is None or image.size == 0:
            return None
            
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = str(uuid.uuid4())[:8]
            filename = f"{prefix}_{timestamp}_{unique_id}.png"
            
            save_dir = os.path.join(self.base_path, label)
            os.makedirs(save_dir, exist_ok=True)
            filepath = os.path.join(save_dir, filename)
            
            cv2.imwrite(filepath, image)
            return filepath
            
        except Exception as e:
            print(f"Error saving sample: {e}")
            return None
