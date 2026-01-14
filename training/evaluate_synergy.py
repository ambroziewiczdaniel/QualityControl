"""
Ewaluacja polaczonego modelu QC (synergy)
"""
import os
import cv2
import numpy as np
import sys
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.quality_control import QualityController

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "synergy_evaluation_results.txt")
ANOMALY_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "weights", "torch", "model.pt")

def main():
    print("Initializing QualityController (Synergy Mode)...")
    qc = QualityController(model_path=ANOMALY_MODEL_PATH)
    
    if qc.surface_model is None:
        print("WARNING: Surface CNN model not found! Results will be incomplete.")
    else:
        print("Surface CNN: Loaded")
        
    if qc.shape_model is None:
        print("WARNING: Shape CNN model not found! Results will be incomplete.")
    else:
        print("Shape CNN: Loaded")
        
    categories = {'good': 0, 'anomaly': 1}
    y_true = []
    y_pred = []
    misclassified = []
    
    print("\nStarting Evaluation on Original Dataset...")
    
    for category, label in categories.items():
        cat_dir = os.path.join(DATASET_DIR, category)
        if not os.path.exists(cat_dir):
            print(f"Warning: {cat_dir} not found.")
            continue
            
        images = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for img_name in tqdm(images, desc=f"Testing {category}"):
            img_path = os.path.join(cat_dir, img_name)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
            
            score, is_anomalous, _ = qc.predict(image)
            pred_label = 1 if is_anomalous else 0
            
            y_true.append(label)
            y_pred.append(pred_label)
            
            if pred_label != label:
                misclassified.append({
                    'file': img_name,
                    'true': category,
                    'pred': 'anomaly' if pred_label == 1 else 'good',
                    'score': score
                })

    if not y_true:
        print("No images found to evaluate.")
        return

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    output = []
    output.append("=== SYNERGY EVALUATION RESULTS ===")
    output.append(f"Surface Model: {'Loaded' if qc.surface_model else 'MISSING'}")
    output.append(f"Shape Model:   {'Loaded' if qc.shape_model else 'MISSING'}")
    output.append("-" * 30)
    output.append(f"Total Images: {len(y_true)}")
    output.append(f"Accuracy:     {acc:.4f}")
    output.append(f"Precision:    {prec:.4f}")
    output.append(f"Recall:       {rec:.4f}")
    output.append(f"F1 Score:     {f1:.4f}")
    output.append("-" * 30)
    output.append("Confusion Matrix:")
    output.append(str(cm))
    output.append("-" * 30)
    
    if misclassified:
        output.append(f"Misclassified Images ({len(misclassified)}):")
        for m in misclassified:
            output.append(f"- {m['file']}: True={m['true']}, Pred={m['pred']}, Score={m['score']:.4f}")
    else:
        output.append("PERFECT SCORE! No misclassified images.")
        
    result_text = "\n".join(output)
    print("\n" + result_text)
    
    with open(RESULTS_FILE, "w") as f:
        f.write(result_text)
    print(f"\nResults saved to {RESULTS_FILE}")

if __name__ == "__main__":
    main()
