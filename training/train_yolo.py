"""
Trenuje YOLO na maskach do klasyfikacji ksztaltu
"""
from ultralytics import YOLO
import os

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset_yolo")
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "shape_yolo.pt")

def train():
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory {DATASET_DIR} not found. Run generate_yolo_data.py first.")
        return

    model = YOLO("yolov8n-cls.pt")

    print("Starting YOLO training...")
    results = model.train(
        data=DATASET_DIR, 
        epochs=20, 
        imgsz=640,
        project=os.path.dirname(__file__),
        name="yolo_training_run",
        exist_ok=True
    )
    
    metrics = model.val()
    print(f"Validation Accuracy (top1): {metrics.top1:.4f}")
    
    best_model_path = os.path.join(os.path.dirname(__file__), "yolo_training_run", "weights", "best.pt")
    
    if os.path.exists(best_model_path):
        import shutil
        shutil.copy(best_model_path, MODEL_SAVE_PATH)
        print(f"Best model saved to {MODEL_SAVE_PATH}")
    else:
        print(f"Warning: Could not find best model at {best_model_path}")

if __name__ == "__main__":
    train()
