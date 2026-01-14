"""
Generuje dataset do treningu YOLO (maski binarne)
"""
import os
import cv2
import numpy as np
import sys
from tqdm import tqdm
import random
import shutil
from sklearn.model_selection import train_test_split

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
YOLO_DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset_yolo")
AUGMENTATIONS_PER_IMAGE = 5
IMAGE_SIZE = (640, 640)

def augment_image(image):
    h, w = image.shape[:2]
    
    angle = random.uniform(0, 360)
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    
    hsv = cv2.cvtColor(rotated, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    brightness_factor = random.uniform(0.8, 1.2)
    v = np.clip(v.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)
    final_hsv = cv2.merge([h, s, v])
    augmented = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
    
    return augmented

def create_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh_val, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask

def main():
    if os.path.exists(YOLO_DATASET_DIR):
        shutil.rmtree(YOLO_DATASET_DIR)
    
    for split in ['train', 'val']:
        for cls in ['good', 'anomaly']:
            os.makedirs(os.path.join(YOLO_DATASET_DIR, split, cls), exist_ok=True)
            
    print(f"Created directory structure in {YOLO_DATASET_DIR}")
    
    categories = ['good', 'anomaly']
    
    counts = {}
    image_paths = {}
    
    for category in categories:
        cat_dir = os.path.join(DATASET_DIR, category)
        if not os.path.exists(cat_dir):
            print(f"Warning: {cat_dir} not found.")
            counts[category] = 0
            image_paths[category] = []
            continue
            
        imgs = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        counts[category] = len(imgs)
        image_paths[category] = [os.path.join(cat_dir, f) for f in imgs]
        
    print(f"Found images: {counts}")
    
    if sum(counts.values()) == 0:
        print("No images found!")
        return
        
    max_count = max(counts.values())
    target_per_class = max_count * 5
    
    all_samples = []
    
    for category in categories:
        imgs = image_paths[category]
        count = len(imgs)
        
        if count == 0:
            continue
            
        aug_per_image = int(np.ceil(target_per_class / count))
        
        print(f"Processing {category}: {count} images -> Augmenting x{aug_per_image} -> Target ~{target_per_class}")
        
        for img_path in tqdm(imgs, desc=f"Processing {category}"):
            original_image = cv2.imread(img_path)
            
            if original_image is None:
                continue
                
            for i in range(aug_per_image):
                processed_img = augment_image(original_image)
                mask = create_mask(processed_img)
                resized_mask = cv2.resize(mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
                mask_rgb = cv2.cvtColor(resized_mask, cv2.COLOR_GRAY2BGR)
                
                all_samples.append((mask_rgb, category))
                
    random.shuffle(all_samples)

    if not all_samples:
        print("No data generated!")
        return

    X = [s[0] for s in all_samples]
    y = [s[1] for s in all_samples]
    
    unique, counts_res = np.unique(y, return_counts=True)
    print(f"Generated dataset balance: {dict(zip(unique, counts_res))}")
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Saving {len(X_train)} training samples and {len(X_val)} validation samples...")
    
    for i, (img, label) in enumerate(zip(X_train, y_train)):
        filename = f"{label}_{i}.png"
        path = os.path.join(YOLO_DATASET_DIR, 'train', label, filename)
        cv2.imwrite(path, img)
        
    for i, (img, label) in enumerate(zip(X_val, y_val)):
        filename = f"{label}_{i}.png"
        path = os.path.join(YOLO_DATASET_DIR, 'val', label, filename)
        cv2.imwrite(path, img)
        
    print("Done! Dataset ready for YOLO.")

if __name__ == "__main__":
    main()
