"""
Porownuje rozne metryki anomalii na zbiorze walidacyjnym
"""

import os
import cv2
import numpy as np
from pathlib import Path
import json

os.environ['TRUST_REMOTE_CODE'] = '1'

from anomalib.deploy import TorchInferencer


def load_images_from_folder(folder_path):
    images = []
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
    
    for file in Path(folder_path).glob('*'):
        if file.suffix.lower() in valid_extensions:
            img = cv2.imread(str(file))
            if img is not None:
                images.append((str(file), img))
    
    return images


def extract_metrics(predictions):
    metrics = {}
    
    if hasattr(predictions, 'pred_score'):
        metrics['pred_score'] = float(predictions.pred_score)
    
    heatmap = None
    if hasattr(predictions, 'anomaly_map') and predictions.anomaly_map is not None:
        heatmap = predictions.anomaly_map
    elif hasattr(predictions, 'heat_map') and predictions.heat_map is not None:
        heatmap = predictions.heat_map
    
    if heatmap is not None:
        if hasattr(heatmap, 'cpu'):
            heatmap = heatmap.cpu().numpy()
        
        if len(heatmap.shape) == 3:
            if heatmap.shape[0] == 1:
                heatmap = heatmap[0, :, :]
            elif heatmap.shape[2] == 1:
                heatmap = heatmap[:, :, 0]
        
        metrics['heatmap_max'] = float(heatmap.max())
        metrics['heatmap_mean'] = float(heatmap.mean())
        metrics['heatmap_median'] = float(np.median(heatmap))
        metrics['heatmap_p95'] = float(np.percentile(heatmap, 95))
        metrics['heatmap_p99'] = float(np.percentile(heatmap, 99))
        
        flat = heatmap.flatten()
        top_10_percent = int(len(flat) * 0.1)
        if top_10_percent > 0:
            metrics['heatmap_top10_mean'] = float(np.mean(np.sort(flat)[-top_10_percent:]))
        
        top_5_percent = int(len(flat) * 0.05)
        if top_5_percent > 0:
            metrics['heatmap_top5_mean'] = float(np.mean(np.sort(flat)[-top_5_percent:]))
    
    return metrics


def evaluate_separation(good_scores, bad_scores):
    if not good_scores or not bad_scores:
        return None
    
    max_good = max(good_scores)
    min_bad = min(bad_scores)
    min_good = min(good_scores)
    max_bad = max(bad_scores)
    
    separation = min_bad - max_good
    optimal_threshold = (max_good + min_bad) / 2.0
    overlap = max_good > min_bad
    
    good_correct = sum(1 for s in good_scores if s < optimal_threshold)
    bad_correct = sum(1 for s in bad_scores if s >= optimal_threshold)
    accuracy = (good_correct + bad_correct) / (len(good_scores) + len(bad_scores))
    
    return {
        'separation': separation,
        'optimal_threshold': optimal_threshold,
        'overlap': overlap,
        'max_good': max_good,
        'min_bad': min_bad,
        'min_good': min_good,
        'max_bad': max_bad,
        'accuracy': accuracy,
        'good_range': (min_good, max_good),
        'bad_range': (min_bad, max_bad)
    }


def main():
    MODEL_PATH = "training/models/weights/torch/model.pt"
    GOOD_FOLDER = "training/dataset/good"
    BAD_FOLDER = "training/dataset/anomaly"
    
    print("="*80)
    print("PORÓWNANIE METRYK ANOMALII")
    print("="*80)
    
    print(f"\n[1/4] Wczytywanie modelu: {MODEL_PATH}")
    try:
        inferencer = TorchInferencer(path=MODEL_PATH)
        print("✓ Model wczytany")
    except Exception as e:
        print(f"✗ Błąd wczytywania modelu: {e}")
        return
    
    print(f"\n[2/4] Wczytywanie obrazów...")
    good_images = load_images_from_folder(GOOD_FOLDER)
    bad_images = load_images_from_folder(BAD_FOLDER)
    print(f"✓ Znaleziono {len(good_images)} dobrych ciastek")
    print(f"✓ Znaleziono {len(bad_images)} złych ciastek")
    
    if not good_images or not bad_images:
        print("✗ Brak obrazów w jednym z folderów!")
        return
    
    print(f"\n[3/4] Przetwarzanie obrazów...")
    
    all_good_metrics = []
    all_bad_metrics = []
    
    print("  Przetwarzanie dobrych ciastek...")
    for i, (path, img) in enumerate(good_images, 1):
        print(f"    {i}/{len(good_images)}: {Path(path).name}", end='\r')
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        predictions = inferencer.predict(image=img_rgb)
        metrics = extract_metrics(predictions)
        all_good_metrics.append(metrics)
    print()
    
    print("  Przetwarzanie złych ciastek...")
    for i, (path, img) in enumerate(bad_images, 1):
        print(f"    {i}/{len(bad_images)}: {Path(path).name}", end='\r')
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        predictions = inferencer.predict(image=img_rgb)
        metrics = extract_metrics(predictions)
        all_bad_metrics.append(metrics)
    print()
    
    print(f"\n[4/4] Analiza separacji...")
    print()
    
    metric_names = set()
    for m in all_good_metrics + all_bad_metrics:
        metric_names.update(m.keys())
    
    results = {}
    for metric_name in sorted(metric_names):
        good_scores = [m[metric_name] for m in all_good_metrics if metric_name in m]
        bad_scores = [m[metric_name] for m in all_bad_metrics if metric_name in m]
        
        if good_scores and bad_scores:
            results[metric_name] = evaluate_separation(good_scores, bad_scores)
    
    print("="*80)
    print("WYNIKI - posortowane według separacji (im większa, tym lepiej)")
    print("="*80)
    print()
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['separation'], reverse=True)
    
    for i, (metric_name, stats) in enumerate(sorted_results, 1):
        print(f"{i}. {metric_name.upper()}")
        print(f"   {'─'*76}")
        print(f"   Separacja:          {stats['separation']:>8.4f}  {'✓ BRAK NAKŁADANIA' if not stats['overlap'] else '✗ NAKŁADANIE'}")
        print(f"   Optymalny próg:     {stats['optimal_threshold']:>8.4f}")
        print(f"   Dokładność:         {stats['accuracy']*100:>7.1f}%")
        print(f"   Zakres GOOD:        [{stats['min_good']:.4f}, {stats['max_good']:.4f}]")
        print(f"   Zakres BAD:         [{stats['min_bad']:.4f}, {stats['max_bad']:.4f}]")
        print()
    
    output_file = "metric_evaluation_results.json"
    detailed_results = {
        'summary': {
            metric: {
                'separation': stats['separation'],
                'optimal_threshold': stats['optimal_threshold'],
                'accuracy': stats['accuracy'],
                'overlap': stats['overlap']
            }
            for metric, stats in results.items()
        },
        'detailed': {
            'good_metrics': all_good_metrics,
            'bad_metrics': all_bad_metrics
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    print(f"✓ Szczegółowe wyniki zapisane do: {output_file}")
    print()
    
    best_metric, best_stats = sorted_results[0]
    print("="*80)
    print("REKOMENDACJA")
    print("="*80)
    print(f"Najlepsza metryka: {best_metric.upper()}")
    print(f"Sugerowany próg:   {best_stats['optimal_threshold']:.4f}")
    print(f"Oczekiwana dokładność: {best_stats['accuracy']*100:.1f}%")
    print("="*80)


if __name__ == "__main__":
    main()
