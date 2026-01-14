import cv2
import numpy as np
import os
import torch
from typing import Tuple, Optional
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.cnn_model import SimpleCNN
from ultralytics import YOLO

os.environ['TRUST_REMOTE_CODE'] = '1'

class QualityController:
    """
    Kontrola jakości - używa:
    - Anomalib do feature extraction
    - CNN do powierzchni (mapka anomalii -> score)  
    - YOLO do kształtu (maska binarna -> score)
    """
    
    def __init__(self, model_path: str, threshold: float = 0.5, surface_threshold: float = None, yolo_threshold: float = None):
        self.model_path = model_path
        self.threshold = threshold
        self.surface_threshold = surface_threshold if surface_threshold is not None else threshold
        self.yolo_threshold = yolo_threshold if yolo_threshold is not None else threshold
        self.inferencer = None
        self.last_status = "QC: not initialized"
        self.last_error = None
        self.last_surface_score = 0.0
        self.last_shape_score = 0.0
        
        self.surface_model = None
        self.shape_model = None
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[QualityController] device={self.device}")

        base_dir = os.path.dirname(os.path.dirname(__file__))
        new_weights_dir = os.path.join(base_dir, "models", "weights", "torch")
        
        # szukamy wag, najpierw nowa lokalizacja, potem stara
        self.surface_path = os.path.join(new_weights_dir, "cnn_classifier.pth")
        if not os.path.exists(self.surface_path):
            self.surface_path = os.path.join(base_dir, "training", "cnn_classifier.pth")
        self.shape_path = os.path.join(new_weights_dir, "shape_yolo.pt")
        if not os.path.exists(self.shape_path):
            self.shape_path = os.path.join(base_dir, "training", "shape_yolo.pt")
        
        self._load_model()
        self._load_classifiers()
        
    def _load_model(self):
        """Ładuje model Anomalib."""
        if not self.model_path:
            self.last_status = "QC: brak ścieżki modelu"
            return
        if not os.path.exists(self.model_path):
            self.last_status = f"QC: plik modelu nie istnieje ({self.model_path})"
            print(self.last_status)
            return

        try:
            from anomalib.deploy import TorchInferencer

            # numpy 2.0 fix
            if not hasattr(np, 'sctypes'):
                np.sctypes = {
                    'int': [np.int8, np.int16, np.int32, np.int64],
                    'uint': [np.uint8, np.uint16, np.uint32, np.uint64],
                    'float': [np.float16, np.float32, np.float64],
                    'complex': [np.complex64, np.complex128],
                    'others': [bool, object, bytes, str, np.void],
                }

            try:
                self.inferencer = TorchInferencer(path=self.model_path, device=str(self.device))
            except TypeError:
                self.inferencer = TorchInferencer(path=self.model_path)

            self.last_status = "QC: model Anomalib załadowany" if self.inferencer is not None else "QC: model niezaładowany"
            print(self.last_status)

        except ImportError as e:
            self.inferencer = None
            self.last_error = str(e)
            self.last_status = "QC: anomalib nie zainstalowany"
            print(f"Warning: Anomalib import failed: {e}")
            print("Try: pip install anomalib")
        except Exception as e:
            self.inferencer = None
            self.last_error = str(e)
            self.last_status = f"QC: błąd ładowania ({e})"
            print(f"Error loading quality model: {e}")

    def _load_classifiers(self):
        """Ładuje klasyfikatory CNN i YOLO."""
        # surface CNN
        if os.path.exists(self.surface_path):
            try:
                self.surface_model = SimpleCNN()
                state = torch.load(self.surface_path, map_location=self.device)
                if isinstance(state, dict) and 'state_dict' in state:
                    state = state['state_dict']
                if isinstance(state, dict):
                    self.surface_model.load_state_dict(state, strict=False)
                self.surface_model.eval()
                try:
                    self.surface_model.to(self.device)
                    if self.device.type == 'cuda':
                        try:
                            self.surface_model.half()
                        except Exception:
                            pass
                except Exception:
                    pass
                print(f"Loaded Surface CNN from {self.surface_path} (device={self.device})")
            except Exception as e:
                print(f"Error loading Surface CNN: {e}")
                self.surface_model = None
        else:
            print(f"Warning: Surface CNN not found at {self.surface_path}")

        # shape YOLO
        if os.path.exists(self.shape_path):
            try:
                self.shape_model = YOLO(self.shape_path)
                try:
                    if hasattr(self.shape_model, 'to'):
                        self.shape_model.to(self.device)
                    elif hasattr(self.shape_model, 'model'):
                        try:
                            self.shape_model.model.to(self.device)
                        except Exception:
                            pass
                except Exception:
                    pass
                print(f"Loaded Shape YOLO from {self.shape_path} (device={self.device})")
            except Exception as e:
                print(f"Error loading Shape YOLO: {e}")
                self.shape_model = None
        else:
            print(f"Warning: Shape YOLO not found at {self.shape_path}")

    def update_config(self, model_path: str, threshold: float, surface_threshold: float = None, yolo_threshold: float = None):
        """Aktualizuje config i przeładowuje model jeśli ścieżka się zmieniła."""
        self.threshold = threshold
        if surface_threshold is not None:
            self.surface_threshold = surface_threshold
        if yolo_threshold is not None:
            self.yolo_threshold = yolo_threshold
        if model_path != self.model_path:
            self.model_path = model_path
            self.inferencer = None
            self._load_model()
        else:
            self.last_status = self.last_status or "QC: zaktualizowano próg"

    def get_status(self) -> str:
        return self.last_status

    def _create_mask(self, image: np.ndarray) -> np.ndarray:
        """Tworzy binarna maskę - Otsu z blurrem."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh_val, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask

    def predict(self, image: np.ndarray) -> Tuple[float, bool, Optional[np.ndarray]]:
        """
        Predykcja na ROI.
        Shape YOLO działa nawet bez Anomalib.
        """
        surface_score = 0.0
        shape_score = 0.0
        heatmap = None

        # anomalib inference
        if self.inferencer is not None:
            try:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                predictions = self.inferencer.predict(image=image_rgb)

                if hasattr(predictions, 'anomaly_map') and predictions.anomaly_map is not None:
                    heatmap = predictions.anomaly_map
                elif hasattr(predictions, 'heat_map') and predictions.heat_map is not None:
                    heatmap = predictions.heat_map

                # surface CNN  
                if self.surface_model is not None and heatmap is not None:
                    try:
                        if hasattr(heatmap, 'cpu'):
                            heatmap_np = heatmap.cpu().numpy()
                        else:
                            heatmap_np = heatmap

                        if heatmap_np.ndim > 2:
                            heatmap_np = heatmap_np.squeeze()
                        if heatmap_np.ndim > 2:
                            heatmap_np = heatmap_np[0]

                        resized_map = cv2.resize(heatmap_np, (64, 64), interpolation=cv2.INTER_AREA)
                        if resized_map.ndim > 2:
                            resized_map = resized_map.mean(axis=-1)

                        input_tensor = torch.FloatTensor(resized_map).unsqueeze(0).unsqueeze(0).to(self.device)
                        if self.device.type == 'cuda':
                            try:
                                input_tensor = input_tensor.half()
                            except Exception:
                                pass
                        with torch.no_grad():
                            output = self.surface_model(input_tensor)
                            surface_score = torch.sigmoid(output).item()
                    except Exception as e:
                        print(f"Surface CNN error: {e}")
                        if heatmap is not None:
                            heatmap_np = heatmap.cpu().numpy() if hasattr(heatmap, 'cpu') else heatmap
                            surface_score = float(heatmap_np.mean())
            except Exception as e:
                print(f"Anomalib inference error: {e}")

        # shape YOLO - dziala standalone
        if self.shape_model is not None:
            try:
                mask = self._create_mask(image)
                resized_mask = cv2.resize(mask, (640, 640), interpolation=cv2.INTER_NEAREST)
                mask_rgb = cv2.cvtColor(resized_mask, cv2.COLOR_GRAY2RGB)

                try:
                    if self.device.type == 'cuda':
                        results = self.shape_model(mask_rgb, device='cuda', verbose=False)
                    else:
                        results = self.shape_model(mask_rgb, verbose=False)
                except TypeError:
                    results = self.shape_model(mask_rgb, verbose=False)

                names = results[0].names
                probs = results[0].probs

                anomaly_idx = None
                for k, v in names.items():
                    if v == 'anomaly':
                        anomaly_idx = k
                        break

                if anomaly_idx is not None:
                    shape_score = float(probs.data[anomaly_idx])
                else:
                    print("Warning: 'anomaly' class not found in YOLO model.")
                    shape_score = 0.0

            except Exception as e:
                print(f"Shape YOLO error: {e}")

        # łączymy wyniki
        self.last_surface_score = float(surface_score)
        self.last_shape_score = float(shape_score)
        final_score = max(surface_score, shape_score)

        surface_flag = (surface_score >= self.surface_threshold)
        yolo_flag = (shape_score >= self.yolo_threshold)
        is_anomalous = surface_flag or yolo_flag

        self.last_status = f"QC: surface={surface_score:.2f}, shape={shape_score:.2f}, anom={is_anomalous}"
        print(f"[QC] {self.last_status}")

        return final_score, is_anomalous, heatmap
