"""
Dialogi ustawień detektora i kamery
"""
import tkinter as tk
from tkinter import simpledialog, messagebox, filedialog
from core.config_manager import AppConfigStore
from detection import CookieDetector, DetectorConfig
from camera.settings import CameraSettings, CameraSettingsManager
from camera.camera import Camera


class DetectorSettingsDialog:
    """Dialog ustawień detektora."""
    
    def __init__(self, parent: tk.Tk, config: DetectorConfig, detector: CookieDetector, 
                 store: AppConfigStore, status_callback):
        self.parent = parent
        self.config = config
        self.detector = detector
        self.store = store
        self.status_callback = status_callback
        self.admin_pin = "1234"
    
    def show(self):
        # sprawdzenie PIN
        pin = simpledialog.askstring("PIN wymagany", "Podaj PIN administratora:", show="*")
        if pin is None:
            return
        if pin != self.admin_pin:
            messagebox.showerror("Błędny PIN", "Niepoprawny PIN.")
            return
        
        dlg = tk.Toplevel(self.parent)
        dlg.title("Konfiguracja detektora")
        dlg.configure(bg="#1E1E1E")
        dlg.resizable(False, False)
        dlg.grab_set()
        
        for i in range(0, 26):
            dlg.grid_rowconfigure(i, pad=6)
        dlg.grid_columnconfigure(0, weight=1, minsize=220)
        dlg.grid_columnconfigure(1, weight=0, minsize=140)
        
        v_threshold = tk.IntVar(value=self.config.threshold)
        v_invert_threshold = tk.BooleanVar(value=self.config.invert_threshold)
        v_show_mask = tk.BooleanVar(value=self.config.show_mask_only)
        v_minrun = tk.IntVar(value=self.config.min_run)
        v_minarea = tk.IntVar(value=self.config.min_area)
        v_blur = tk.IntVar(value=self.config.blur)
        v_openk = tk.IntVar(value=self.config.open_k)
        v_minround = tk.DoubleVar(value=self.config.min_roundness)
        v_filterround = tk.BooleanVar(value=self.config.filter_by_roundness)
        v_px_per_mm = tk.DoubleVar(value=self.config.px_per_mm)
        v_t_w = tk.DoubleVar(value=self.config.target_w_mm)
        v_t_h = tk.DoubleVar(value=self.config.target_h_mm)
        v_tol_w = tk.DoubleVar(value=self.config.tol_w_mm)
        v_tol_h = tk.DoubleVar(value=self.config.tol_h_mm)
        
        v_model_path = tk.StringVar(value=self.config.anomalib_model_path)
        v_anomaly_thresh = tk.DoubleVar(value=self.config.anomaly_threshold)
        v_data_collection = tk.BooleanVar(value=self.config.data_collection_mode)
        v_collection_path = tk.StringVar(value=self.config.collection_path)

        v_debug_mode = tk.BooleanVar(value=self.config.debug_mode)
        v_debug_image_path = tk.StringVar(value=self.config.debug_image_path)

        v_perf_logging = tk.BooleanVar(value=self.config.performance_logging_mode)
        v_perf_log_path = tk.StringVar(value=self.config.performance_log_path)
        
        def add_row(r, text, widget):
            lbl = tk.Label(dlg, text=text, bg="#1E1E1E", fg="#EEEEEE", anchor="w")
            lbl.grid(row=r, column=0, sticky="w", padx=12)
            widget.grid(row=r, column=1, sticky="e", padx=12)
        
        add_row(0, "Threshold (0-255):", tk.Spinbox(dlg, from_=0, to=255, textvariable=v_threshold, width=8))
        chk_invert = tk.Checkbutton(dlg, text="Invert threshold (ciemne obiekty na jasnym tle)", 
                                    variable=v_invert_threshold,
                                    bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                    selectcolor="#2E2E2E", anchor="w")
        chk_invert.grid(row=1, column=0, columnspan=2, sticky="w", padx=12)
        add_row(2, "MinRun (px):", tk.Spinbox(dlg, from_=1, to=200, textvariable=v_minrun, width=8))
        add_row(3, "MinArea (px²):", tk.Spinbox(dlg, from_=0, to=100000, increment=10, textvariable=v_minarea, width=8))
        add_row(4, "Blur kernel:", tk.Spinbox(dlg, from_=0, to=31, textvariable=v_blur, width=8))
        add_row(5, "OpenK:", tk.Spinbox(dlg, from_=0, to=31, textvariable=v_openk, width=8))
        add_row(6, "Min roundness:", tk.Spinbox(dlg, from_=0.0, to=2.0, increment=0.01, textvariable=v_minround, width=8))
        
        chk = tk.Checkbutton(dlg, text="Filtruj po roundness", variable=v_filterround,
                             bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                             selectcolor="#2E2E2E", anchor="w")
        chk.grid(row=7, column=0, columnspan=2, sticky="w", padx=12)
        
        chk_mask = tk.Checkbutton(dlg, text="Pokaż tylko maskę", variable=v_show_mask,
                                 bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                 selectcolor="#2E2E2E", anchor="w")
        chk_mask.grid(row=8, column=0, columnspan=2, sticky="w", padx=12)
        
        add_row(9, "px/mm:", tk.Spinbox(dlg, from_=0.001, to=100.0, increment=0.001, textvariable=v_px_per_mm, width=10))
        add_row(10, "Target width (mm):", tk.Spinbox(dlg, from_=0.0, to=1000.0, increment=0.1, textvariable=v_t_w, width=10))
        add_row(11, "Target height (mm):", tk.Spinbox(dlg, from_=0.0, to=1000.0, increment=0.1, textvariable=v_t_h, width=10))
        add_row(12, "Tol width ± (mm):", tk.Spinbox(dlg, from_=0.0, to=100.0, increment=0.1, textvariable=v_tol_w, width=10))
        add_row(13, "Tol height ± (mm):", tk.Spinbox(dlg, from_=0.0, to=100.0, increment=0.1, textvariable=v_tol_h, width=10))
        
        qc_lbl = tk.Label(dlg, text="--- Quality Control & Data ---", bg="#1E1E1E", fg="#BBBBBB")
        qc_lbl.grid(row=15, column=0, columnspan=2, pady=(10, 5))
        
        add_row(16, "Anomaly Threshold:", tk.Spinbox(dlg, from_=0.0, to=1.0, increment=0.05, textvariable=v_anomaly_thresh, width=10))
        
        chk_coll = tk.Checkbutton(dlg, text="Tryb zbierania danych", variable=v_data_collection,
                                  bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                  selectcolor="#2E2E2E", anchor="w")
        chk_coll.grid(row=17, column=0, columnspan=2, sticky="w", padx=12)
        
        add_row(18, "Ścieżka danych:", tk.Entry(dlg, textvariable=v_collection_path, width=15))
        
        def pick_model():
            path = filedialog.askopenfilename(filetypes=[("Model files", "*.pt *.xml *.onnx"), ("All files", "*.*")])
            if path:
                v_model_path.set(path)
                
        btn_model = tk.Button(dlg, text="Wybierz model...", command=pick_model, bg="#3A3A3A", fg="#FFFFFF", font=("Arial", 8))
        btn_model.grid(row=19, column=0, sticky="w", padx=12)
        lbl_model = tk.Label(dlg, textvariable=v_model_path, bg="#1E1E1E", fg="#888888", width=15, anchor="e")
        lbl_model.grid(row=19, column=1, sticky="e", padx=12)

        debug_lbl = tk.Label(dlg, text="--- Debug / Test ---", bg="#1E1E1E", fg="#BBBBBB")
        debug_lbl.grid(row=20, column=0, columnspan=2, pady=(10, 5))

        chk_debug = tk.Checkbutton(dlg, text="Tryb debugowania (obraz z pliku)", variable=v_debug_mode,
                                   bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                   selectcolor="#2E2E2E", anchor="w")
        chk_debug.grid(row=21, column=0, columnspan=2, sticky="w", padx=12)

        def pick_debug_image():
            path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
            if path:
                v_debug_image_path.set(path)

        btn_debug_img = tk.Button(dlg, text="Wybierz plik...", command=pick_debug_image, bg="#3A3A3A", fg="#FFFFFF", font=("Arial", 8))
        btn_debug_img.grid(row=22, column=0, sticky="w", padx=12)
        lbl_debug_img = tk.Label(dlg, textvariable=v_debug_image_path, bg="#1E1E1E", fg="#888888", width=15, anchor="e")
        lbl_debug_img.grid(row=22, column=1, sticky="e", padx=12)

        chk_perf = tk.Checkbutton(dlg, text="Loguj wydajność do CSV (FPS, CPU, RAM, GPU)", variable=v_perf_logging,
                                  bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                  selectcolor="#2E2E2E", anchor="w")
        chk_perf.grid(row=23, column=0, columnspan=2, sticky="w", padx=12)

        add_row(24, "Ścieżka logu:", tk.Entry(dlg, textvariable=v_perf_log_path, width=15))
        
        def on_apply():
            self.detector.update_config(
                threshold=int(v_threshold.get()),
                invert_threshold=bool(v_invert_threshold.get()),
                show_mask_only=bool(v_show_mask.get()),
                min_run=max(1, int(v_minrun.get())),
                min_area=max(0, int(v_minarea.get())),
                blur=max(0, int(v_blur.get())),
                open_k=max(0, int(v_openk.get())),
                min_roundness=float(v_minround.get()),
                filter_by_roundness=bool(v_filterround.get()),
                px_per_mm=float(v_px_per_mm.get()),
                target_w_mm=float(v_t_w.get()),
                target_h_mm=float(v_t_h.get()),
                tol_w_mm=float(v_tol_w.get()),
                tol_h_mm=float(v_tol_h.get()),
                anomalib_model_path=v_model_path.get(),
                anomaly_threshold=float(v_anomaly_thresh.get()),
                data_collection_mode=bool(v_data_collection.get()),
                collection_path=v_collection_path.get(),
                debug_mode=bool(v_debug_mode.get()),
                debug_image_path=v_debug_image_path.get(),
                performance_logging_mode=bool(v_perf_logging.get()),
                performance_log_path=v_perf_log_path.get()
            )
            self.store.save_detector(self.config)
            self.status_callback("Ustawienia zastosowane", "#4CAF50")
        
        btn_cancel = tk.Button(dlg, text="Zamknij", command=dlg.destroy, bg="#3A3A3A", fg="#FFFFFF")
        btn_apply = tk.Button(dlg, text="Zastosuj", command=on_apply, bg="#3A3A3A", fg="#FFFFFF")
        btn_cancel.grid(row=27, column=0, sticky="w", padx=12, pady=(8, 12))
        btn_apply.grid(row=27, column=1, sticky="e", padx=12, pady=(8, 12))


class CameraSettingsDialog:
    """Dialog ustawień kamery."""
    
    def __init__(self, parent: tk.Tk, camera: Camera, cam_settings: CameraSettings,
                 cam_settings_mgr: CameraSettingsManager, store: AppConfigStore, status_callback):
        self.parent = parent
        self.camera = camera
        self.cam_settings = cam_settings
        self.cam_settings_mgr = cam_settings_mgr
        self.store = store
        self.status_callback = status_callback
    
    def show(self):
        if self.camera is None or self.camera.cap is None:
            messagebox.showerror("Kamera", "Kamera nie jest zainicjalizowana.")
            return
        
        dlg = tk.Toplevel(self.parent)
        dlg.title("Parametry kamery")
        dlg.configure(bg="#1E1E1E")
        dlg.resizable(False, False)
        dlg.grab_set()
        
        for i in range(0, 10):
            dlg.grid_rowconfigure(i, pad=6)
        dlg.grid_columnconfigure(0, weight=1, minsize=220)
        dlg.grid_columnconfigure(1, weight=0, minsize=160)
        
        v_auto_exp = tk.BooleanVar(value=self.cam_settings.auto_exposure)
        v_exposure = tk.DoubleVar(value=self.cam_settings.exposure)
        v_auto_focus = tk.BooleanVar(value=self.cam_settings.auto_focus)
        v_focus = tk.DoubleVar(value=self.cam_settings.focus)
        
        def add_row(r, text, widget):
            lbl = tk.Label(dlg, text=text, bg="#1E1E1E", fg="#EEEEEE", anchor="w")
            lbl.grid(row=r, column=0, sticky="w", padx=12)
            widget.grid(row=r, column=1, sticky="e", padx=12)
        
        chk_ae = tk.Checkbutton(dlg, text="Auto Exposure", variable=v_auto_exp,
                                bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                selectcolor="#2E2E2E", anchor="w")
        chk_ae.grid(row=0, column=0, columnspan=2, sticky="w", padx=12)
        
        exp_spin = tk.Spinbox(dlg, from_=-13.0, to=-1.0, increment=0.1, width=8, textvariable=v_exposure)
        add_row(1, "Exposure (manual, DSHOW typ. -13..-1):", exp_spin)
        
        chk_af = tk.Checkbutton(dlg, text="Auto Focus", variable=v_auto_focus,
                                bg="#1E1E1E", fg="#EEEEEE", activebackground="#1E1E1E",
                                selectcolor="#2E2E2E", anchor="w")
        chk_af.grid(row=2, column=0, columnspan=2, sticky="w", padx=12)
        
        foc_spin = tk.Spinbox(dlg, from_=0.0, to=255.0, increment=1.0, width=8, textvariable=v_focus)
        add_row(3, "Focus (manual, np. 0..255):", foc_spin)
        
        hint = tk.Label(dlg, text="Uwaga: zakresy zależą od modelu i sterownika kamery.\n"
                                  "Na Windows/DirectShow: AUTO_EXPOSURE 0.75=auto, 0.25=manual.",
                        bg="#1E1E1E", fg="#9E9E9E", anchor="w", justify="left")
        hint.grid(row=5, column=0, columnspan=2, sticky="w", padx=12, pady=(6, 0))
        
        def on_apply():
            self.cam_settings.auto_exposure = bool(v_auto_exp.get())
            self.cam_settings.exposure = float(v_exposure.get())
            self.cam_settings.auto_focus = bool(v_auto_focus.get())
            self.cam_settings.focus = float(v_focus.get())
            
            info = self.cam_settings_mgr.apply(self.camera.cap, self.cam_settings)
            self.store.save_camera(self.cam_settings)
            self.status_callback(f"Parametry kamery zastosowane: {info}", "#BDBDBD")
            dlg.destroy()
        
        btn_cancel = tk.Button(dlg, text="Anuluj", command=dlg.destroy, bg="#3A3A3A", fg="#FFFFFF")
        btn_apply = tk.Button(dlg, text="Zastosuj", command=on_apply, bg="#3A3A3A", fg="#FFFFFF")
        btn_cancel.grid(row=8, column=0, sticky="w", padx=12, pady=(8, 12))
        btn_apply.grid(row=8, column=1, sticky="e", padx=12, pady=(8, 12))


