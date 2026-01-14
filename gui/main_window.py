"""
Main window - główne okno aplikacji
"""
import os
import time
import cv2
import numpy as np
from typing import TYPE_CHECKING, Optional
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

from core.config_manager import AppConfigStore
from detection.tracker import TrackManager
from detection.renderer import OverlayRenderer
from camera.camera import Camera
from detection import CookieDetector, DetectorConfig
from camera.settings import CameraSettings, CameraSettingsManager
from gui.cookie_info_display import CookieInfoDisplay
from gui.video_display import VideoDisplay
from gui.status_bar import StatusBar
from gui.settings_dialog import DetectorSettingsDialog, CameraSettingsDialog
from gui.anomaly_heatmap_dialog import AnomalyHeatmapDialog
from arduino import ArduinoController, ConveyorState
from utils.performance_logger import PerformanceLogger

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if TYPE_CHECKING:
    from core.processor import FrameProcessor

class MainWindow:
    """Główne okno GUI."""
    
    def __init__(self, root: tk.Tk, 
                 store: AppConfigStore,
                 camera: Camera,
                 cam_settings: CameraSettings,
                 cam_settings_mgr: CameraSettingsManager,
                 config: DetectorConfig,
                 detector: CookieDetector,
                 tracker: TrackManager,
                 renderer: OverlayRenderer,
                 processor,
                 arduino: Optional[ArduinoController] = None):

        self.main = root
        self.store = store
        self.camera = camera
        self.cam_settings = cam_settings
        self.cam_settings_mgr = cam_settings_mgr
        self.config = config
        self.detector = detector
        self.tracker = tracker
        self.renderer = renderer
        self.frame_processor = processor
        self.arduino = arduino

        self._admin_pin = os.environ.get("COOKIE_SORTER_PIN", "1234")
        self._signaled_rejections = set()
        self._cookie_qc_state = {}
        self.ignore_rejections = False
        self._ignore_rejections_var = tk.BooleanVar(value=False)

        self._configure_window()
        self._build_menubar()
        self._setup_ui_components()
        self._setup_bindings()

        if self.arduino and self.arduino.is_connected():
            self.arduino.on_state_change = self._on_conveyor_state_change
            self.arduino.on_error = self._on_arduino_error
            self.arduino.run()

        self.main.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self.last_time = time.time()
        self.fps = 0.0
        self.shown_anomalies = set()
        self.last_debug_image_path = None
        self.performance_logger = PerformanceLogger()
        
        self.update_frame()
    
    def _configure_window(self):
        self.main.title("Cookie Sorter")
        self.main.config(bg="#212121")
        self.main.geometry("1280x720")
        
        try:
            icon_path = os.path.join(BASE_DIR, "assets", "logo.png")
            if os.path.isfile(icon_path):
                main_img = Image.open(icon_path)
                main_img = ImageTk.PhotoImage(main_img)
                self.main.iconphoto(False, main_img)
        except Exception:
            pass
    
    def _setup_ui_components(self):
        main_container = tk.Frame(self.main, bg="#212121")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=(20, 0))
        
        video_frame = tk.Frame(main_container, bg="#212121")
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.video_display = VideoDisplay(video_frame)
        
        right_panel = tk.Frame(main_container, bg="#1E1E1E", width=300)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))
        right_panel.pack_propagate(False)

        self._setup_conveyor_panel(right_panel)

        info_frame = tk.Frame(right_panel, bg="#1E1E1E")
        info_frame.pack(fill=tk.BOTH, expand=True)
        self.cookie_info_display = CookieInfoDisplay(info_frame)

        self.status_bar = StatusBar(self.main)
        self.status_bar.set_config(self.config)
    
    def _setup_conveyor_panel(self, parent: tk.Frame):
        conveyor_frame = tk.Frame(parent, bg="#2D2D2D", relief=tk.RAISED, bd=1)
        conveyor_frame.pack(fill=tk.X, padx=10, pady=10)

        title_label = tk.Label(
            conveyor_frame,
            text="🏭 Sterowanie Taśmą",
            bg="#2D2D2D",
            fg="#FFFFFF",
            font=("Arial", 11, "bold")
        )
        title_label.pack(pady=(10, 5))

        self.conveyor_status_label = tk.Label(
            conveyor_frame,
            text="⚫ Rozłączone",
            bg="#2D2D2D",
            fg="#888888",
            font=("Arial", 10)
        )
        self.conveyor_status_label.pack(pady=5)

        btn_frame = tk.Frame(conveyor_frame, bg="#2D2D2D")
        btn_frame.pack(pady=10)

        self.btn_conveyor_toggle = tk.Button(
            btn_frame,
            text="▶ Start",
            command=self._toggle_conveyor,
            bg="#4CAF50",
            fg="#FFFFFF",
            font=("Arial", 10, "bold"),
            width=8,
            relief=tk.FLAT
        )
        self.btn_conveyor_toggle.pack(side=tk.LEFT, padx=5)

        self.btn_confirm_removal = tk.Button(
            btn_frame,
            text="✓ Usuń ciastko",
            command=self._confirm_cookie_removal,
            bg="#FF9800",
            fg="#FFFFFF",
            font=("Arial", 10, "bold"),
            width=12,
            relief=tk.FLAT
        )

        self.chk_ignore_rejections = tk.Checkbutton(
            btn_frame,
            text="Ignoruj odrzucenia",
            variable=self._ignore_rejections_var,
            command=self._toggle_ignore_rejections,
            bg="#2D2D2D",
            fg="#FFFFFF",
            selectcolor="#2D2D2D",
            activebackground="#2D2D2D",
            activeforeground="#FFFFFF",
            font=("Arial", 9)
        )
        self.chk_ignore_rejections.pack(side=tk.LEFT, padx=5)

        self.rejection_alert_frame = tk.Frame(conveyor_frame, bg="#C62828")

        self.rejection_alert_label = tk.Label(
            self.rejection_alert_frame,
            text="⚠️ WYKRYTO WADLIWE CIASTKO!\nUsuń ciastko i naciśnij przycisk.",
            bg="#C62828",
            fg="#FFFFFF",
            font=("Arial", 10, "bold"),
            justify=tk.CENTER
        )
        self.rejection_alert_label.pack(pady=10, padx=10)

        self._update_conveyor_ui()

    def _build_menubar(self):
        menubar = tk.Menu(self.main)
        
        menu_settings = tk.Menu(menubar, tearoff=0)
        menu_settings.add_command(label="Konfiguracja detektora…", command=self._open_detector_settings)
        menu_settings.add_command(label="Parametry kamery…", command=self._open_camera_settings)
        menubar.add_cascade(label="Ustawienia", menu=menu_settings)
        
        menu_help = tk.Menu(menubar, tearoff=0)
        menu_help.add_command(label="O programie", command=self._about)
        menubar.add_cascade(label="Pomoc", menu=menu_help)
        
        self.main.config(menu=menubar)
    
    def _about(self):
        messagebox.showinfo("O programie", "Cookie Sorter – detekcja i analiza ciastek\nAutor: Daniel Ambroziewicz :)")
    
    def _open_detector_settings(self):
        dialog = DetectorSettingsDialog(
            self.main, self.config, self.detector, self.store,
            self._on_status_update
        )
        dialog.show()
    
    def _open_camera_settings(self):
        dialog = CameraSettingsDialog(
            self.main, self.camera, self.cam_settings, self.cam_settings_mgr,
            self.store, self._on_status_update
        )
        dialog.show()
    
    def _on_status_update(self, text: str, color: str):
        self.status_bar.set_text(text, color)

    def _toggle_conveyor(self):
        if not self.arduino or not self.arduino.is_connected():
            messagebox.showwarning("Arduino", "Arduino nie jest podłączone!")
            return

        if self.arduino.state == ConveyorState.RUNNING:
            self.arduino.stop()
        else:
            self.arduino.run()

    def _confirm_cookie_removal(self):
        if not self.arduino:
            return

        self.arduino.confirm_removal()
        self._signaled_rejections.clear()
        self._cookie_qc_state.clear()

    def _on_conveyor_state_change(self, new_state: ConveyorState):
        try:
            self.main.after(0, self._update_conveyor_ui)
        except RuntimeError:
            pass

    def _on_arduino_error(self, error_msg: str):
        try:
            self.main.after(0, lambda: self.status_bar.set_text(f"Arduino: {error_msg}", "#FF6E6E"))
        except RuntimeError:
            pass

    def _update_conveyor_ui(self):
        if not self.arduino:
            self.conveyor_status_label.config(text="⚫ Brak Arduino", fg="#888888")
            self.btn_conveyor_toggle.config(state=tk.DISABLED)
            return

        state = self.arduino.state

        if state == ConveyorState.DISCONNECTED:
            self.conveyor_status_label.config(text="⚫ Rozłączone", fg="#888888")
            self.btn_conveyor_toggle.config(text="▶ Start", bg="#4CAF50", state=tk.DISABLED)
            self.btn_confirm_removal.pack_forget()
            self.rejection_alert_frame.pack_forget()

        elif state == ConveyorState.STOPPED:
            self.conveyor_status_label.config(text="⏹ Zatrzymane", fg="#FFC107")
            self.btn_conveyor_toggle.config(text="▶ Start", bg="#4CAF50", state=tk.NORMAL)
            self.btn_confirm_removal.pack_forget()
            self.rejection_alert_frame.pack_forget()

        elif state == ConveyorState.RUNNING:
            self.conveyor_status_label.config(text="▶ Działa", fg="#4CAF50")
            self.btn_conveyor_toggle.config(text="⏹ Stop", bg="#F44336", state=tk.NORMAL)
            self.btn_confirm_removal.pack_forget()
            self.rejection_alert_frame.pack_forget()

        elif state == ConveyorState.WAITING_FOR_OPERATOR:
            self.conveyor_status_label.config(text="⚠️ Oczekiwanie", fg="#FF9800")
            self.btn_conveyor_toggle.config(state=tk.DISABLED)
            self.btn_confirm_removal.pack(side=tk.LEFT, padx=5)
            self.rejection_alert_frame.pack(fill=tk.X, pady=(0, 10))

    def _toggle_ignore_rejections(self, event=None):
        try:
            val = bool(self._ignore_rejections_var.get())
        except Exception:
            val = not getattr(self, 'ignore_rejections', False)
            self._ignore_rejections_var.set(val)
        self.ignore_rejections = val
        state_text = "ON" if val else "OFF"
        print(f"[Main] ignore_rejections set to {val}")
        color = "#FFA000" if val else "#8BC34A"
        self.status_bar.set_text(f"Ignorowanie odrzuceń: {state_text}", color)

    def _setup_bindings(self):
        try:
            self.main.bind_all('<Control-r>', lambda e: self._toggle_ignore_rejections())
        except Exception:
            pass

    def _check_for_rejections(self, all_cookies):
        """Sprawdza czy trzeba zatrzymać taśmę - wymaga NOK na frame 1 i 3."""
        if not self.arduino or self.arduino.state != ConveyorState.RUNNING:
            return

        for cookie in all_cookies:
            if not cookie.decided:
                continue

            tid = cookie.track_id

            if tid not in self._cookie_qc_state:
                self._cookie_qc_state[tid] = {'frames_since_decided': 0, 'nok_count': 0}

            state = self._cookie_qc_state[tid]
            state['frames_since_decided'] += 1
            frame_num = state['frames_since_decided']

            if frame_num > 3:
                continue

            if frame_num == 2:
                continue  # skip

            if cookie.is_anomalous:
                state['nok_count'] += 1

                if frame_num == 3 and state['nok_count'] >= 2:
                    if tid not in self._signaled_rejections:
                        if getattr(self, 'ignore_rejections', False):
                            print(f"[Main] Ignored rejection for cookie #{tid} (ignore_rejections=True)")
                            self.status_bar.set_text("Ignorowanie odrzuceń (włączone)", "#FFA000")
                        else:
                            self._signaled_rejections.add(tid)
                            self.arduino.stop_for_rejection()
                            print(f"REJECTION: Cookie #{tid} failed on frames 1 and 3 - stopping conveyor.")
                            break

    def update_frame(self):
        frame = None
        
        if self.config.debug_mode:
            path = str(self.config.debug_image_path)
            
            if path != self.last_debug_image_path:
                self.frame_processor.reset()
                self.last_debug_image_path = path
            self.frame_processor.debug_start_time = time.time()
            print(f"DEBUG: Debug image changed to {path}. Processor reset.")
            
            if path and os.path.isfile(path):
                try:
                    debug_img = cv2.imread(path)
                    if debug_img is not None:
                        frame = debug_img
                    else:
                        # fallback dla polskich znaków
                        stream = open(path, "rb")
                        bytes = bytearray(stream.read())
                        numpyarray = np.asarray(bytes, dtype=np.uint8)
                        debug_img = cv2.imdecode(numpyarray, cv2.IMREAD_UNCHANGED)
                        if debug_img is not None:
                             frame = debug_img
                        else:
                             self.status_bar.set_text(f"Błąd wczytywania obrazu debug: {path}", "#FF6E6E")
                except Exception as e:
                    self.status_bar.set_text(f"Wyjątek przy wczytywaniu obrazu: {e}", "#FF6E6E")
            else:
                self.status_bar.set_text("Tryb debug: brak ścieżki do pliku lub plik nie istnieje.", "#FFAA00")
        
        if frame is None:
            if not self.config.debug_mode:
                frame = self.camera.get_frame() if self.camera is not None else None
        
        if frame is None:
            msg = "Brak klatki z kamery (zamknij OBS/Teams/Zoom i sprawdź uprawnienia kamery)."
            if self.config.debug_mode:
                msg = "Tryb debug: nie udało się wczytać obrazu."
            
            self.status_bar.set_text(msg, "#FF6E6E")
            self.main.after(100, self.update_frame)
            return
        
        try:
            overlay_bgr, results = self.frame_processor.process_frame(frame)
            
            if self.renderer.px_per_mm != self.config.px_per_mm:
                self.renderer = OverlayRenderer(px_per_mm=self.config.px_per_mm)
                self.frame_processor.renderer = self.renderer
            
            self.video_display.update_frame(overlay_bgr)
            self.cookie_info_display.update(
                results.get('all_cookies', []),
                results.get('stats', {'good': 0, 'bad': 0})
            )
            
            self._check_for_rejections(results.get('all_cookies', []))

            now = time.time()
            dt = now - self.last_time
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps > 0 else (1.0 / dt)
            self.last_time = now

            if self.config.performance_logging_mode:
                if not self.performance_logger.is_running:
                    log_path = self.config.performance_log_path
                    self.performance_logger.start(log_path)
                self.performance_logger.update_fps(self.fps)
            else:
                if self.performance_logger.is_running:
                    self.performance_logger.stop()
            
            self.status_bar.update(
                len(results['detections']),
                results['ok_count'],
                self.fps,
                frame
            )
            
            if self.config.debug_mode and getattr(self.frame_processor, 'last_analysis_latency_ms', 0.0) > 0:
                lat = self.frame_processor.last_analysis_latency_ms
                self.status_bar.set_text(f"Analiza (od wyboru pliku): {lat:.1f} ms", "#8BC34A")
            
        except Exception as e:
            self.status_bar.set_text(f"Błąd przetwarzania: {e}", "#FF6E6E")
            self.main.after(100, self.update_frame)
            return
        
        self.main.after(20, self.update_frame)
    
    def on_close(self):
        if hasattr(self, "performance_logger") and self.performance_logger.is_running:
            self.performance_logger.stop()

        if hasattr(self, "arduino") and self.arduino is not None:
            self.arduino.stop()
            self.arduino.disconnect()

        if hasattr(self, "camera") and self.camera is not None:
            self.camera.release()

        self.main.destroy()
