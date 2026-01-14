import os
import json
from dataclasses import asdict, is_dataclass

DEFAULT_DIRNAME = "config"
DETECTOR_FILE = "detector_settings.json"
CAMERA_FILE = "camera_settings.json"

class AppConfigStore:
    """Trwały zapis i odczyt ustawień."""
    
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.cfg_dir = os.path.join(base_dir, DEFAULT_DIRNAME)
        os.makedirs(self.cfg_dir, exist_ok=True)
        self.detector_path = os.path.join(self.cfg_dir, DETECTOR_FILE)
        self.camera_path   = os.path.join(self.cfg_dir, CAMERA_FILE)

    def _load_json(self, path: str) -> dict | None:
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _save_json(self, path: str, data: dict) -> bool:
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            return True
        except Exception:
            return False

    def load_dataclass(self, cls, path: str):
        raw = self._load_json(path)
        if raw is None:
            return cls()
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in fields}
        return cls(**filtered)

    def save_dataclass(self, obj, path: str) -> bool:
        if not is_dataclass(obj):
            raise TypeError("save_dataclass: obj must be a dataclass instance")
        return self._save_json(path, asdict(obj))

    def load_detector(self, cls):
        return self.load_dataclass(cls, self.detector_path)

    def save_detector(self, obj) -> bool:
        return self.save_dataclass(obj, self.detector_path)

    def load_camera(self, cls):
        return self.load_dataclass(cls, self.camera_path)

    def save_camera(self, obj) -> bool:
        return self.save_dataclass(obj, self.camera_path)