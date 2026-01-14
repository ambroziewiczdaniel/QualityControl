"""
Testuje rozne metody thresholdingu i zapisuje wyniki
"""
import cv2
import numpy as np
import os
import random
import shutil

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "threshold_test")
NUM_IMAGES = 5

def get_random_images():
    all_images = []
    for cat in ['good', 'anomaly']:
        cat_dir = os.path.join(DATASET_DIR, cat)
        if os.path.exists(cat_dir):
            imgs = [os.path.join(cat_dir, f) for f in os.listdir(cat_dir) if f.lower().endswith(('.png', '.jpg'))]
            all_images.extend(imgs)
    
    if len(all_images) < NUM_IMAGES:
        return all_images
    return random.sample(all_images, NUM_IMAGES)

def method_1_binary_100(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    return mask

def method_2_binary_150(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return mask

def method_3_binary_200(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    return mask

def method_4_otsu(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask

def method_5_otsu_blur(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask

def method_6_adaptive_mean(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    return mask

def method_7_adaptive_gaussian(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return mask

def method_8_hsv_current(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 20, 20])
    upper = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def method_9_hsv_strict(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 50, 50])
    upper = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def method_10_canny_fill(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    kernel = np.ones((5,5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, contours, -1, (255), thickness=cv2.FILLED)
    return mask

METHODS = [
    ("1_Binary_100", method_1_binary_100),
    ("2_Binary_150", method_2_binary_150),
    ("3_Binary_200", method_3_binary_200),
    ("4_Otsu", method_4_otsu),
    ("5_Otsu_Blur", method_5_otsu_blur),
    ("6_Adaptive_Mean", method_6_adaptive_mean),
    ("7_Adaptive_Gaussian", method_7_adaptive_gaussian),
    ("8_HSV_Current", method_8_hsv_current),
    ("9_HSV_Strict", method_9_hsv_strict),
    ("10_Canny_Fill", method_10_canny_fill),
]

def main():
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)
    
    images = get_random_images()
    print(f"Selected {len(images)} images for testing.")
    
    for i, img_path in enumerate(images):
        img_name = os.path.basename(img_path)
        print(f"Processing {img_name}...")
        
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"img{i}_0_Original.png"), img)
        
        for method_name, method_func in METHODS:
            try:
                mask = method_func(img)
                filename = f"img{i}_{method_name}.png"
                cv2.imwrite(os.path.join(OUTPUT_DIR, filename), mask)
            except Exception as e:
                print(f"Error with {method_name}: {e}")
                
    print(f"\nDone! Check the folder: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
