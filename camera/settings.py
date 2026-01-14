from dataclasses import dataclass
from typing import Dict, Any
import sys
import cv2

@dataclass
class CameraSettings:
    auto_exposure: bool = False
    exposure: float = -6.0
    auto_focus: bool = False
    focus: float = 0.0

class CameraSettingsManager:
    """Aplikuje ustawienia kamery na cv2.VideoCapture."""
    
    def apply(self, cap: cv2.VideoCapture, settings: CameraSettings) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        if cap is None or not cap.isOpened():
            return {"error": "Camera handle is None or not opened."}

        # auto exposure
        try:
            if sys.platform.startswith("win"):
                ae_val = 0.75 if settings.auto_exposure else 0.25
                result["auto_exposure_set"] = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, ae_val)
            else:
                ae_val = 3 if settings.auto_exposure else 1
                result["auto_exposure_set"] = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, ae_val)
        except Exception as e:
            result["auto_exposure_err"] = str(e)

        try:
            if not settings.auto_exposure:
                result["exposure_set"] = cap.set(cv2.CAP_PROP_EXPOSURE, float(settings.exposure))
        except Exception as e:
            result["exposure_err"] = str(e)

        # auto focus
        try:
            result["autofocus_set"] = cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if settings.auto_focus else 0)
        except Exception as e:
            result["autofocus_err"] = str(e)

        try:
            if not settings.auto_focus:
                result["focus_set"] = cap.set(cv2.CAP_PROP_FOCUS, float(settings.focus))
        except Exception as e:
            result["focus_err"] = str(e)

        return result
