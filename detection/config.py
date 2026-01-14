from dataclasses import dataclass

@dataclass
class DetectorConfig:
    # segmentacja
    threshold: int = 180
    invert_threshold: bool = False
    blur: int = 0
    open_k: int = 0

    # filtry geometryczne
    min_run: int = 5
    min_area: int = 80
    max_components: int = 100

    # roundness
    min_roundness: float = 0.60
    filter_by_roundness: bool = False
    draw_roundness: bool = True
    draw_labels: bool = False

    # przelicznik i wymiary
    px_per_mm: float = 6.362829239
    target_w_mm: float = 60.0
    target_h_mm: float = 60.0
    tol_w_mm: float = 5.0
    tol_h_mm: float = 5.0

    lock_on_center: bool = True
    show_mask_only: bool = False

    # QC
    anomalib_model_path: str = ""
    anomaly_threshold: float = 0.5
    surface_threshold: float = 0.5
    yolo_threshold: float = 0.5
    data_collection_mode: bool = False
    collection_path: str = "training/dataset"

    # debug
    debug_mode: bool = False
    debug_image_path: str = ""

    # perf logging
    performance_logging_mode: bool = False
    performance_log_path: str = "logs/performance.csv"
