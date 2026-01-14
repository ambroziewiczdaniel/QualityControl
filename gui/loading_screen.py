"""
Ekran ładowania
"""
import tkinter as tk
from typing import Callable, Optional


class LoadingScreen:
    """Pokazuje postęp ładowania aplikacji."""
    
    def __init__(self, parent: tk.Tk):
        self.parent = parent
        self.window: Optional[tk.Toplevel] = None
        self.status_label: Optional[tk.Label] = None
        self.progress_label: Optional[tk.Label] = None
        self.steps = []
        self.current_step = 0
    
    def show(self, title: str = "Cookie Sorter", app_name: str = "Cookie Sorter"):
        self.window = tk.Toplevel(self.parent)
        self.window.title(title)
        self.window.configure(bg="#212121")
        self.window.geometry("500x300")
        self.window.resizable(False, False)
        
        self.window.update_idletasks()
        width = 1080
        height = 1920
        x = (self.window.winfo_screenwidth() // 2) - (width // 2)
        y = (self.window.winfo_screenheight() // 2) - (height // 2)
        self.window.geometry(f"{width}x{height}+{x}+{y}")
        
        if self.parent.winfo_viewable():
            self.window.transient(self.parent)
        self.window.grab_set()
        
        self.window.lift()
        self.window.attributes('-topmost', True)
        
        container = tk.Frame(self.window, bg="#212121")
        container.pack(fill=tk.BOTH, expand=True, padx=40, pady=40)
        
        title_label = tk.Label(
            container, 
            text=app_name,
            bg="#212121",
            fg="#FFFFFF",
            font=("Arial", 20, "bold")
        )
        title_label.pack(pady=(0, 30))
        
        self.status_label = tk.Label(
            container,
            text="Inicjalizacja...",
            bg="#212121",
            fg="#BDBDBD",
            font=("Arial", 12),
            wraplength=400,
            justify=tk.LEFT
        )
        self.status_label.pack(pady=(0, 20), anchor="w")
        
        self.progress_label = tk.Label(
            container,
            text="",
            bg="#212121",
            fg="#9E9E9E",
            font=("Arial", 10),
            justify=tk.LEFT
        )
        self.progress_label.pack(anchor="w")
        
        progress_frame = tk.Frame(container, bg="#212121")
        progress_frame.pack(fill=tk.X, pady=(20, 0))
        
        self.progress_bar_bg = tk.Frame(
            progress_frame,
            bg="#3A3A3A",
            height=8,
            relief=tk.FLAT
        )
        self.progress_bar_bg.pack(fill=tk.X)
        
        self.progress_bar = tk.Frame(
            self.progress_bar_bg,
            bg="#4CAF50",
            height=8
        )
        self.progress_bar.pack(side=tk.LEFT, fill=tk.Y)
        self.progress_bar.config(width=0)
        
        self.window.update()
    
    def add_step(self, step_name: str):
        self.steps.append(step_name)
    
    def update_step(self, step_name: str, detail: str = ""):
        if not self.window:
            return
            
        if self.status_label:
            text = step_name
            if detail:
                text += f"\n{detail}"
            self.status_label.config(text=text)
        
        if self.steps:
            try:
                step_index = self.steps.index(step_name)
                progress = int((step_index + 1) / len(self.steps) * 100)
            except ValueError:
                self.current_step += 1
                progress = min(100, int((self.current_step / max(1, len(self.steps))) * 100))
        else:
            self.current_step += 1
            progress = min(100, self.current_step * 10)
        
        if self.progress_bar and self.progress_bar_bg:
            try:
                self.progress_bar_bg.update_idletasks()
                bg_width = self.progress_bar_bg.winfo_width()
                if bg_width > 1:
                    bar_width = int(bg_width * progress / 100)
                    self.progress_bar.config(width=max(0, bar_width))
            except:
                pass
        
        if self.progress_label:
            if self.steps:
                try:
                    step_index = self.steps.index(step_name)
                    current = step_index + 1
                except ValueError:
                    current = self.current_step + 1
                self.progress_label.config(text=f"Krok {current}/{len(self.steps)}")
            else:
                self.progress_label.config(text=f"Postęp: {progress}%")
        
        self.window.update_idletasks()
        self.window.update()
        
        if "Gotowe" not in step_name and "Finalizacja" not in step_name:
            import time
            time.sleep(0.05)
    
    def hide(self):
        if self.window:
            self.window.grab_release()
            self.window.destroy()
            self.window = None

