"""
Logger wydajności - zapisuje FPS, CPU, RAM, GPU do CSV
"""
import os
import csv
import time
import threading
from datetime import datetime
from typing import Optional

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import pynvml
    pynvml.nvmlInit()
    PYNVML_AVAILABLE = True
except (ImportError, Exception):
    PYNVML_AVAILABLE = False

try:
    import GPUtil
    GPUTIL_AVAILABLE = True
except ImportError:
    GPUTIL_AVAILABLE = False


class PerformanceLogger:
    """Loguje metryki co sekundę do CSV."""

    def __init__(self):
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._fps = 0.0
        self._csv_path: Optional[str] = None
        self._csv_file = None
        self._csv_writer = None

    def start(self, path: str):
        if self._running:
            return

        dir_path = os.path.dirname(path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

        self._csv_path = path
        self._running = True

        self._csv_file = open(path, 'w', newline='', encoding='utf-8')
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            'timestamp', 'fps', 'cpu_percent', 'ram_percent', 'ram_mb',
            'gpu_percent', 'gpu_memory_mb', 'gpu_memory_percent'
        ])
        self._csv_file.flush()

        self._thread = threading.Thread(target=self._logging_loop, daemon=True)
        self._thread.start()
        print(f"[PerformanceLogger] Started logging to {path}")

    def stop(self):
        if not self._running:
            return

        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

        print(f"[PerformanceLogger] Stopped logging")

    def update_fps(self, fps: float):
        with self._lock:
            self._fps = fps

    def _logging_loop(self):
        while self._running:
            try:
                self._collect_and_write()
            except Exception as e:
                print(f"[PerformanceLogger] Error collecting metrics: {e}")
            time.sleep(1.0)

    def _collect_and_write(self):
        timestamp = datetime.now().isoformat()

        with self._lock:
            fps = self._fps

        cpu_percent = 0.0
        ram_percent = 0.0
        ram_mb = 0.0

        if PSUTIL_AVAILABLE:
            cpu_percent = psutil.cpu_percent()
            mem = psutil.virtual_memory()
            ram_percent = mem.percent
            ram_mb = mem.used / (1024 * 1024)

        gpu_percent = 0.0
        gpu_memory_mb = 0.0
        gpu_memory_percent = 0.0

        if PYNVML_AVAILABLE:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_percent = util.gpu
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpu_memory_mb = mem_info.used / (1024 * 1024)
                gpu_memory_percent = (mem_info.used / mem_info.total) * 100 if mem_info.total > 0 else 0
            except Exception:
                pass
        elif GPUTIL_AVAILABLE:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    gpu_percent = gpu.load * 100
                    gpu_memory_mb = gpu.memoryUsed
                    gpu_memory_percent = gpu.memoryUtil * 100
            except Exception:
                pass

        if self._csv_writer:
            self._csv_writer.writerow([
                timestamp,
                f"{fps:.2f}",
                f"{cpu_percent:.1f}",
                f"{ram_percent:.1f}",
                f"{ram_mb:.1f}",
                f"{gpu_percent:.1f}",
                f"{gpu_memory_mb:.1f}",
                f"{gpu_memory_percent:.1f}"
            ])
            if self._csv_file:
                self._csv_file.flush()

    @property
    def is_running(self) -> bool:
        return self._running

    @staticmethod
    def get_available_metrics() -> dict:
        return {
            'psutil': PSUTIL_AVAILABLE,
            'pynvml': PYNVML_AVAILABLE,
            'gputil': GPUTIL_AVAILABLE
        }
