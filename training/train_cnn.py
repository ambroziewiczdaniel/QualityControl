"""
Trenuje CNN na heatmapach anomalii
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.cnn_model import SimpleCNN
from detection.quality_control import QualityController

DATA_FILE = os.path.join(os.path.dirname(__file__), "dataset_maps.npz")
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "cnn_classifier.pth")
PLOTS_PATH = os.path.join(os.path.dirname(__file__), "training_plots.png")
CM_PATH = os.path.join(os.path.dirname(__file__), "confusion_matrix.png")
DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
ANOMALY_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "weights", "torch", "model.pt")

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
MAP_SIZE = (64, 64)

class AnomalyMapDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def plot_metrics(history):
    epochs = range(1, len(history['loss']) + 1)
    
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.plot(epochs, history['loss'], 'b-', label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(2, 3, 2)
    plt.plot(epochs, history['acc'], 'g-', label='Validation Accuracy')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True)
    
    plt.subplot(2, 3, 3)
    plt.plot(epochs, history['precision'], 'r-', label='Precision')
    plt.title('Validation Precision')
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.grid(True)
    
    plt.subplot(2, 3, 4)
    plt.plot(epochs, history['recall'], 'm-', label='Recall')
    plt.title('Validation Recall')
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.grid(True)
    
    plt.subplot(2, 3, 5)
    plt.plot(epochs, history['f1'], 'c-', label='F1 Score')
    plt.title('Validation F1 Score')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(PLOTS_PATH)
    print(f"Plots saved to {PLOTS_PATH}")
    plt.close()

def plot_confusion_matrix(cm):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Good', 'Anomaly'], yticklabels=['Good', 'Anomaly'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(CM_PATH)
    print(f"Confusion Matrix saved to {CM_PATH}")
    plt.close()

def evaluate_on_original_images(model_path):
    print("\n--- Evaluating on Original Images (No Augmentation) ---")
    
    model = SimpleCNN()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    qc = QualityController(model_path=ANOMALY_MODEL_PATH)
    
    categories = {'good': 0, 'anomaly': 1}
    misclassified = []
    total = 0
    correct = 0
    
    for category, label in categories.items():
        cat_dir = os.path.join(DATASET_DIR, category)
        if not os.path.exists(cat_dir):
            continue
            
        images = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        for img_name in tqdm(images, desc=f"Testing {category}"):
            img_path = os.path.join(cat_dir, img_name)
            image = cv2.imread(img_path)
            
            if image is None:
                continue
                
            _, _, anomaly_map = qc.predict(image)
            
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
                
                input_tensor = torch.FloatTensor(resized_map).unsqueeze(0).unsqueeze(0)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    prob = torch.sigmoid(output).item()
                    prediction = 1 if prob > 0.5 else 0
                    
                if prediction == label:
                    correct += 1
                else:
                    misclassified.append({
                        'file': img_name,
                        'true': category,
                        'pred': 'anomaly' if prediction == 1 else 'good',
                        'prob': prob
                    })
                total += 1

    acc = correct / total if total > 0 else 0
    print(f"\nOriginal Set Accuracy: {acc:.4f} ({correct}/{total})")
    
    if misclassified:
        print("\nMisclassified Images:")
        for m in misclassified:
            print(f"- {m['file']}: True={m['true']}, Pred={m['pred']} (Prob: {m['prob']:.4f})")
    else:
        print("\nNo misclassified images!")

def train():
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file {DATA_FILE} not found. Run generate_maps.py first.")
        return

    print("Loading data...")
    data = np.load(DATA_FILE)
    X = data['maps']
    y = data['labels']
    
    if X.ndim == 5:
        raise ValueError("Data is corrupted (5D shape detected). Please run 'python training/generate_maps.py' again to regenerate the dataset correctly.")
    
    num_neg = np.sum(y == 0)
    num_pos = np.sum(y == 1)
    pos_weight = num_neg / num_pos
    print(f"Class distribution: Good={num_neg}, Anomaly={num_pos}")
    print(f"Using pos_weight: {pos_weight:.4f}")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    train_dataset = AnomalyMapDataset(X_train, y_train)
    test_dataset = AnomalyMapDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = SimpleCNN()
    
    pos_weight_tensor = torch.tensor([pos_weight])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    print("Starting training...")
    best_acc = 0.0
    
    history = {'loss': [], 'acc': [], 'precision': [], 'recall': [], 'f1': []}
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                outputs = model(inputs)
                probs = torch.sigmoid(outputs.squeeze())
                predicted = (probs > 0.5).float()
                all_preds.extend(predicted.numpy())
                all_labels.extend(labels.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        acc = np.mean(all_preds == all_labels)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        history['loss'].append(train_loss/len(train_loader))
        history['acc'].append(acc)
        history['precision'].append(prec)
        history['recall'].append(rec)
        history['f1'].append(f1)
        
        scheduler.step(acc)
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {train_loss/len(train_loader):.4f}, Val Acc: {acc:.4f}, F1: {f1:.4f}")

    print("\nLoading best model for evaluation...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    model.eval()
    
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            probs = torch.sigmoid(outputs.squeeze())
            predicted = (probs > 0.5).float()
            all_preds.extend(predicted.numpy())
            all_labels.extend(labels.numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    acc = np.mean(all_preds == all_labels)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    
    print(f"\nFinal Results (CNN):")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(f"Model saved to {MODEL_SAVE_PATH}")
    
    plot_metrics(history)
    plot_confusion_matrix(cm)
    
    evaluate_on_original_images(MODEL_SAVE_PATH)

if __name__ == "__main__":
    train()
