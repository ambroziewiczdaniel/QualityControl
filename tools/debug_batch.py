"""
Batch debug: przetwarza obrazy z folderu i zapisuje wyniki do CSV
"""
import os
import sys
import time
import csv
from pathlib import Path
import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config_manager import AppConfigStore
from detection import CookieDetector, DetectorConfig
from detection.tracker import TrackManager
from detection.renderer import OverlayRenderer
from core.processor import FrameProcessor

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def process_image(processor: FrameProcessor, config: DetectorConfig, image_path: Path):
    processor.reset()
    try:
        processor.quality_controller.last_surface_score = 0.0
        processor.quality_controller.last_shape_score = 0.0
    except Exception:
        pass
    img = cv2.imread(str(image_path))
    if img is None:
        return {
            "file": image_path.name,
            "status": "read_error",
            "latency_ms": None,
            "detections": 0,
            "good": 0,
            "bad": 0,
            "quality_score": 0.0,
            "is_anomalous": False,
            "yolo_score": 0.0,
            "surface_score": 0.0,
        }

    config.debug_mode = True

    t0 = time.time()
    overlay_bgr, results = processor.process_frame(img)
    latency_ms = (time.time() - t0) * 1000.0

    detections = len(results.get("detections", []))
    stats = results.get("stats", {"good": 0, "bad": 0})
    cookies = results.get("all_cookies", [])

    if cookies:
        c = cookies[-1]
        quality_score = float(getattr(c, "quality_score", 0.0))
        is_anomalous = bool(getattr(c, "is_anomalous", False))
        yolo_score = float(getattr(c, "yolo_score", 0.0))
        surface_score = float(getattr(c, "surface_score", 0.0))
    else:
        quality_score = 0.0
        is_anomalous = False
        yolo_score = 0.0
        surface_score = 0.0

    return {
        "file": image_path.name,
        "status": "ok",
        "latency_ms": latency_ms,
        "detections": detections,
        "good": int(stats.get("good", 0)),
        "bad": int(stats.get("bad", 0)),
        "quality_score": quality_score,
        "is_anomalous": is_anomalous,
        "yolo_score": yolo_score,
        "surface_score": surface_score,
    }


def main(folder: str, save_overlays: bool = False, output_csv: str = "batch_results.csv"):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    store = AppConfigStore(base_dir)
    config = store.load_detector(DetectorConfig)

    detector = CookieDetector(config)
    tracker = TrackManager(max_missed=15, match_thresh=60.0)
    renderer = OverlayRenderer(px_per_mm=config.px_per_mm)
    processor = FrameProcessor(detector, tracker, renderer, config)

    folder_path = Path(folder)
    if not folder_path.exists() or not folder_path.is_dir():
        print(f"[ERROR] Folder nie istnieje: {folder}")
        return 1

    images = [p for p in folder_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]
    if not images:
        print(f"[WARN] Brak obrazów w folderze: {folder}")
        return 0

    print(f"[INFO] Przetwarzanie {len(images)} obrazów z: {folder}")

    rows = []
    total_good = 0
    total_bad = 0
    latencies = []

    out_dir = folder_path / "annotated"
    if save_overlays:
        out_dir.mkdir(parents=True, exist_ok=True)

    for i, img_path in enumerate(sorted(images), 1):
        print(f"  [{i}/{len(images)}] {img_path.name}")
        res = process_image(processor, config, img_path)
        rows.append(res)
        if res["latency_ms"] is not None:
            latencies.append(res["latency_ms"])
        total_good += res.get("good", 0)
        total_bad += res.get("bad", 0)

        if save_overlays:
            frame = cv2.imread(str(img_path))
            if frame is not None:
                overlay_bgr, _ = processor.process_frame(frame)
                out_path = out_dir / f"annotated_{img_path.stem}.png"
                cv2.imwrite(str(out_path), overlay_bgr)

    fieldnames = [
        "file", "status", "latency_ms", "detections", "good", "bad",
        "quality_score", "is_anomalous", "yolo_score", "surface_score"
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print("\n===== PODSUMOWANIE =====")
    print(f"Dobre: {total_good} | Złe: {total_bad}")
    print(f"Średnia latencja: {avg_latency:.1f} ms")
    print(f"CSV: {output_csv}")

    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Batch debug: process all images in a folder")
    parser.add_argument("folder", help="Ścieżka folderu z obrazami")
    parser.add_argument("--save-overlays", action="store_true", help="Zapisywać obrazy z overlay'em do folderu annotated/")
    parser.add_argument("--output", "-o", default="batch_results.csv", help="Ścieżka wyjściowego pliku CSV")
    args = parser.parse_args()
    sys.exit(main(args.folder, save_overlays=args.save_overlays, output_csv=args.output))
