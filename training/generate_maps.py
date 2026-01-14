"""
Generuje heatmapy anomalib do treningu CNN
"""
import os
import cv2
import numpy as np
import sys
from tqdm import tqdm
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.quality_control import QualityController

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "weights", "torch", "model.pt")
DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "dataset_maps.npz")
AUGMENTATIONS_PER_IMAGE = 5
MAP_SIZE = (64, 64)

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

def create_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    return mask

def main():
    print(f"Loading model from {MODEL_PATH}...")
    qc = QualityController(model_path=MODEL_PATH)
    
    all_maps = []
    all_labels = []
    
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
                continue
                
            for i in range(AUGMENTATIONS_PER_IMAGE):
                processed_img = augment_image(original_image)
                
                _, _, anomaly_map = qc.predict(processed_img)
                
                if anomaly_map is not None:
                    if hasattr(anomaly_map, 'cpu'):
                        anomaly_map = anomaly_map.cpu().numpy()
                    
                    if anomaly_map.ndim > 2:
                        anomaly_map = anomaly_map.squeeze()
                    
                    if anomaly_map.ndim > 2:
                        if anomaly_map.shape[0] < anomaly_map.shape[1] and anomaly_map.shape[0] < anomaly_map.shape[2]:
                             anomaly_map = anomaly_map.mean(axis=0)
                        elif anomaly_map.shape[-1] < anomaly_map.shape[0] and anomaly_map.shape[-1] < anomaly_map.shape[1]:
                             anomaly_map = anomaly_map.mean(axis=-1)
                        else:
                             anomaly_map = anomaly_map[0]
                             
                    resized_map = cv2.resize(anomaly_map, MAP_SIZE, interpolation=cv2.INTER_AREA)

                    if resized_map.ndim > 2:
                         resized_map = resized_map.mean(axis=-1)
                    
                    all_maps.append(resized_map)
                    all_labels.append(label)

    if not all_maps:
        print("No data generated!")
        return

    X = np.array(all_maps, dtype=np.float32)
    X = np.expand_dims(X, axis=1)
    y = np.array(all_labels, dtype=np.int64)
    
    print(f"Generated {len(X)} samples.")
    print(f"Data shape: {X.shape}")
    
    np.savez_compressed(OUTPUT_FILE, maps=X, labels=y)
    print(f"Saved maps to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
