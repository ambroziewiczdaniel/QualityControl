import os
import time
import tkinter as tk
from gui import MainWindow, LoadingScreen
from core.config_manager import AppConfigStore
from core.processor import FrameProcessor
from camera.camera import Camera
from camera.settings import CameraSettings, CameraSettingsManager
from detection import CookieDetector, DetectorConfig
from detection.tracker import TrackManager
from detection.renderer import OverlayRenderer
from arduino import ArduinoController

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    root = tk.Tk()
    root.withdraw()
    
    loading = LoadingScreen(root)
    loading.show()
    root.update()
    
    try:
        # config
        loading.add_step("Inicjalizacja konfiguracji")
        loading.update_step("Inicjalizacja konfiguracji", "Wczytywanie ustawień...")
        store = AppConfigStore(BASE_DIR)
        
        # kamera
        loading.add_step("Inicjalizacja kamery")
        loading.update_step("Inicjalizacja kamery", "Łączenie z kamerą...")
        try:
            camera = Camera(index=0, width=1920, height=1080, fps=30)
            loading.update_step("Kamera połączona")
        except Exception as e:
            camera = None
            loading.update_step("Błąd kamery", str(e))
            
        # camera settings
        loading.add_step("Ustawienia kamery")
        loading.update_step("Ustawienia kamery", "Konfiguracja parametrów...")
        cam_settings_mgr = CameraSettingsManager()
        cam_settings = store.load_camera(CameraSettings)
        if camera:
            try:
                cam_settings_mgr.apply(camera.cap, cam_settings)
            except Exception:
                pass
        
        # detekcja
        loading.add_step("Inicjalizacja detekcji")
        loading.update_step("Inicjalizacja detekcji", "Ładowanie modeli i konfiguracji...")
        config = store.load_detector(DetectorConfig)
        detector = CookieDetector(config)
        tracker = TrackManager(max_missed=15, match_thresh=300.0)
        renderer = OverlayRenderer(px_per_mm=config.px_per_mm)
        processor = FrameProcessor(detector, tracker, renderer, config)
        
        # arduino
        loading.add_step("Inicjalizacja Arduino")
        loading.update_step("Inicjalizacja Arduino", "Łączenie z kontrolerem taśmy...")
        arduino = ArduinoController()
        available_ports = arduino.list_ports()
        print(f"[Main] Dostępne porty: {available_ports}")
        if available_ports:
            selected_port = available_ports[0]
            print(f"[Main] Wybrany port: {selected_port}")
            if arduino.connect(selected_port):
                print(f"[Main] Arduino połączone na {selected_port}")
                loading.update_step("Arduino połączone", f"Port: {selected_port}")
            else:
                print(f"[Main] Błąd połączenia z Arduino")
                loading.update_step("Błąd Arduino", "Nie udało się połączyć")
        else:
            print("[Main] Brak portów COM")
            loading.update_step("Arduino", "Brak dostępnych portów COM")

        # GUI
        loading.add_step("Tworzenie interfejsu")
        loading.update_step("Tworzenie interfejsu", "Przygotowanie okna głównego...")
        
        app = MainWindow(
            root=root,
            store=store,
            camera=camera,
            cam_settings=cam_settings,
            cam_settings_mgr=cam_settings_mgr,
            config=config,
            detector=detector,
            tracker=tracker,
            renderer=renderer,
            processor=processor,
            arduino=arduino
        )
        
        loading.update_step("Gotowe!", "Uruchamianie aplikacji...")
        time.sleep(0.5)
        loading.hide()
        
        root.deiconify()
        root.mainloop()
        
    except Exception as e:
        print(f"Critical error during startup: {e}")
        try:
            loading.hide()
        except:
            pass
        tk.messagebox.showerror("Błąd krytyczny", f"Nie udało się uruchomić aplikacji:\n{e}")
        root.destroy()

if __name__ == "__main__":
    main()
