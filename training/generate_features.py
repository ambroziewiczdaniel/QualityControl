"""
Generuje cechy statystyczne z heatmap anomalib
"""
import os
import cv2
import numpy as np
import pandas as pd
import sys
from scipy.stats import kurtosis, skew
from tqdm import tqdm
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.quality_control import QualityController

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "weights", "torch", "model.pt")
DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "dataset_features.csv")
AUGMENTATIONS_PER_IMAGE = 5

def augment_image(image):
    h, w = image.shape[:2]
    
    angle = random.uniform(0, 360)
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    
    hsv = cv2.cvtColor(rotated, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    brightness_factor = random.uniform(0.8, 1.2)
    v = np.clip(v.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)
    
    final_hsv = cv2.merge([h, s, v])
    augmented = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
    
    return augmented

def extract_features(anomaly_map):
    if anomaly_map is None:
        return None
        
    flat = anomaly_map.flatten()
    
    features = {
        'mean': np.mean(flat),
        'std': np.std(flat),
        'max': np.max(flat),
        'min': np.min(flat),
        'median': np.median(flat),
        'q95': np.percentile(flat, 95),
        'q99': np.percentile(flat, 99),
        'kurtosis': kurtosis(flat),
        'skewness': skew(flat)
    }
    return features

def main():
    print(f"Loading model from {MODEL_PATH}...")
    qc = QualityController(model_path=MODEL_PATH)
    
    data = []
    
    categories = {'good': 0, 'anomaly': 1}
    
    for category, label in categories.items():
        cat_dir = os.path.join(DATASET_DIR, category)
        if not os.path.exists(cat_dir):
            print(f"Warning: Directory {cat_dir} does not exist. Skipping.")
            continue
            
        print(f"Processing {category} images...")
        images = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for img_name in tqdm(images):
            img_path = os.path.join(cat_dir, img_name)
            original_image = cv2.imread(img_path)
            
            if original_image is None:
                print(f"Error reading {img_path}")
                continue
                
            for i in range(AUGMENTATIONS_PER_IMAGE):
                processed_img = augment_image(original_image)
                
                _, _, anomaly_map = qc.predict(processed_img)
                
                if anomaly_map is not None:
                    if hasattr(anomaly_map, 'cpu'):
                        anomaly_map = anomaly_map.cpu().numpy()
                    
                    feats = extract_features(anomaly_map)
                    if feats:
                        feats['label'] = label
                        feats['source_image'] = img_name
                        feats['aug_idx'] = i
                        data.append(feats)
                else:
                    print(f"Warning: No anomaly map generated for {img_name} (aug {i})")

    if not data:
        print("No data generated!")
        return

    df = pd.DataFrame(data)
    print(f"Generated {len(df)} samples.")
    print(df.head())
    
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved features to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
