"""
Panel info z listą ciasteczek
"""
import tkinter as tk
from tkinter import ttk
from typing import Optional, Tuple, List, Dict
from gui.cookie_info import CookieInfo


class CookieInfoDisplay:
    """Wyświetla listę widocznych ciasteczek ze statusami."""
    
    def __init__(self, parent_frame: tk.Frame):
        self.parent_frame = parent_frame
        self.cookies: Dict[int, CookieInfo] = {}
        self.cookie_widgets: Dict[int, Dict] = {}
        self.stats = {'good': 0, 'bad': 0}
        self._build_panel()

    def _build_panel(self):
        info_header = tk.Label(self.parent_frame, text="Ciasteczka", 
                               bg="#1E1E1E", fg="#EEEEEE", font=("Arial", 12, "bold"))
        info_header.pack(pady=(15, 10))
        
        stats_frame = tk.Frame(self.parent_frame, bg="#1E1E1E")
        stats_frame.pack(fill=tk.X, padx=15, pady=(0, 10))
        
        self.stats_label = tk.Label(
            stats_frame,
            text="Dobre: 0  |  Złe: 0",
            bg="#1E1E1E",
            fg="#BDBDBD",
            font=("Arial", 10, "bold")
        )
        self.stats_label.pack()
        
        canvas_frame = tk.Frame(self.parent_frame, bg="#1E1E1E")
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))
        
        self.canvas = tk.Canvas(canvas_frame, bg="#1E1E1E", highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg="#1E1E1E")
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        def _on_mousewheel(event):
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self.canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def update(self, all_cookies: List[CookieInfo], stats: Dict[str, int]):
        if self.stats != stats:
            self.stats = stats
            self.stats_label.config(text=f"✓ Dobre: {stats['good']}  |  ✗ Złe: {stats['bad']}")
        
        current_ids = {cookie.track_id for cookie in all_cookies}
        existing_ids = set(self.cookie_widgets.keys())
        
        # usun niewidoczne
        for track_id in existing_ids - current_ids:
            if track_id in self.cookie_widgets:
                widgets = self.cookie_widgets[track_id]
                if 'cookie_frame' in widgets:
                    widgets['cookie_frame'].destroy()
                del self.cookie_widgets[track_id]
        
        if not all_cookies:
            if not hasattr(self, '_no_data_label') or not self._no_data_label.winfo_exists():
                for widget in self.scrollable_frame.winfo_children():
                    if isinstance(widget, tk.Label) and widget.cget('text') == "Brak widocznych ciasteczek":
                        widget.destroy()
                        break
                self._no_data_label = tk.Label(
                    self.scrollable_frame,
                    text="Brak widocznych ciasteczek",
                    bg="#1E1E1E",
                    fg="#9E9E9E",
                    font=("Arial", 10)
                )
                self._no_data_label.pack(pady=20)
        else:
            if hasattr(self, '_no_data_label') and self._no_data_label.winfo_exists():
                self._no_data_label.destroy()
                delattr(self, '_no_data_label')
            
            sorted_cookies = sorted(all_cookies, key=lambda c: c.track_id)
            
            for cookie in sorted_cookies:
                if cookie.track_id in self.cookie_widgets:
                    self._update_cookie_widget(cookie)
                else:
                    self._create_cookie_widget(cookie)
        
        self.scrollable_frame.update_idletasks()
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
    
    def _get_colors(self, cookie: CookieInfo):
        if cookie.decided:
            if cookie.pass_ok:
                return "#2E7D32", "#FFFFFF", "#4CAF50"
            else:
                return "#C62828", "#FFFFFF", "#F44336"
        else:
            return "#424242", "#BDBDBD", "#616161"
    
    def _create_cookie_widget(self, cookie: CookieInfo):
        bg_color, fg_color, border_color = self._get_colors(cookie)
        
        cookie_frame = tk.Frame(
            self.scrollable_frame,
            bg=border_color,
            relief=tk.FLAT,
            bd=2
        )
        cookie_frame.pack(fill=tk.X, padx=5, pady=3)
        
        inner_frame = tk.Frame(cookie_frame, bg=bg_color)
        inner_frame.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        header_frame = tk.Frame(inner_frame, bg=bg_color)
        header_frame.pack(fill=tk.X, padx=8, pady=(8, 4))
        
        id_label = tk.Label(
            header_frame,
            text=f"#{cookie.track_id}",
            bg=bg_color,
            fg=fg_color,
            font=("Arial", 11, "bold"),
            anchor="w"
        )
        id_label.pack(side=tk.LEFT)
        
        if cookie.decided:
            status_text = "✓ PASS" if cookie.pass_ok else "✗ FAIL"
        else:
            status_text = "Oczekiwanie..."
        
        status_label = tk.Label(
            header_frame,
            text=status_text,
            bg=bg_color,
            fg=fg_color,
            font=("Arial", 10, "bold") if cookie.decided else ("Arial", 9),
            anchor="e"
        )
        status_label.pack(side=tk.RIGHT)
        
        details_frame = tk.Frame(inner_frame, bg=bg_color)
        details_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        
        dims_text = f"W: {cookie.w_mm:.1f} mm  |  H: {cookie.h_mm:.1f} mm  |  R: {cookie.roundness:.2f}"
        dims_label = tk.Label(
            details_frame,
            text=dims_text,
            bg=bg_color,
            fg=fg_color,
            font=("Arial", 9),
            anchor="w"
        )
        dims_label.pack(fill=tk.X, pady=(0, 4))
        
        info_label = None
        if cookie.decided and not cookie.pass_ok:
            reasons = []
            if not cookie.size_ok:
                reasons.append("Rozmiar poza tolerancją")
            if not cookie.round_ok:
                reasons.append("Roundness za niskie")
            if cookie.is_anomalous:
                reasons.append(f"Anomalia ({cookie.quality_score:.2f})")
            
            if reasons:
                reasons_text = "Powody: " + ", ".join(reasons)
                info_label = tk.Label(
                    details_frame,
                    text=reasons_text,
                    bg=bg_color,
                    fg="#FFCDD2",
                    font=("Arial", 8),
                    anchor="w",
                    wraplength=250
                )
                info_label.pack(fill=tk.X)
        elif cookie.decided and cookie.pass_ok:
            checks_text = "✓ Rozmiar OK  |  ✓ Roundness OK"
            info_label = tk.Label(
                details_frame,
                text=checks_text,
                bg=bg_color,
                fg="#C8E6C9",
                font=("Arial", 8),
                anchor="w"
            )
            info_label.pack(fill=tk.X)
        
        quality_label = None
        if cookie.decided:
            lines = []
            status = "✗ DEFEKT" if cookie.is_anomalous else "✓ Sieć OK"
            color = "#FFCDD2" if cookie.is_anomalous else "#C8E6C9"
            lines.append(f"{status} | Anomalia: {cookie.quality_score:.3f}")
            lines.append(f"YOLO: {cookie.yolo_score:.3f}  |  Surface: {cookie.surface_score:.3f}")
            quality_text = "\n".join(lines)
            quality_label = tk.Label(
                details_frame,
                text=quality_text,
                bg=bg_color,
                fg=color,
                font=("Arial", 8, "bold"),
                anchor="w",
                justify="left"
            )
            quality_label.pack(fill=tk.X, pady=(2, 0))
        
        self.cookie_widgets[cookie.track_id] = {
            'cookie_frame': cookie_frame,
            'inner_frame': inner_frame,
            'header_frame': header_frame,
            'id_label': id_label,
            'status_label': status_label,
            'details_frame': details_frame,
            'dims_label': dims_label,
            'info_label': info_label,
            'quality_label': quality_label,
            'bg_color': bg_color,
            'fg_color': fg_color,
            'border_color': border_color
        }
    
    def _update_cookie_widget(self, cookie: CookieInfo):
        if cookie.track_id not in self.cookie_widgets:
            self._create_cookie_widget(cookie)
            return
        
        widgets = self.cookie_widgets[cookie.track_id]
        bg_color, fg_color, border_color = self._get_colors(cookie)
        
        if (widgets['bg_color'] != bg_color or 
            widgets['fg_color'] != fg_color or 
            widgets['border_color'] != border_color):
            widgets['cookie_frame'].destroy()
            del self.cookie_widgets[cookie.track_id]
            self._create_cookie_widget(cookie)
            return
        
        widgets['status_label'].config(
            text="✓ PASS" if (cookie.decided and cookie.pass_ok) else 
                 "✗ FAIL" if (cookie.decided and not cookie.pass_ok) else 
                 "Oczekiwanie...",
            font=("Arial", 10, "bold") if cookie.decided else ("Arial", 9)
        )
        
        dims_text = f"W: {cookie.w_mm:.1f} mm  |  H: {cookie.h_mm:.1f} mm  |  R: {cookie.roundness:.2f}"
        widgets['dims_label'].config(text=dims_text)
        
        if widgets['info_label']:
            widgets['info_label'].destroy()
            widgets['info_label'] = None
        
        if cookie.decided and not cookie.pass_ok:
            reasons = []
            if not cookie.size_ok:
                reasons.append("Rozmiar poza tolerancją")
            if not cookie.round_ok:
                reasons.append("Roundness za niskie")
            if cookie.is_anomalous:
                reasons.append(f"Anomalia ({cookie.quality_score:.2f})")
            if reasons:
                reasons_text = "Powody: " + ", ".join(reasons)
                widgets['info_label'] = tk.Label(
                    widgets['details_frame'],
                    text=reasons_text,
                    bg=bg_color,
                    fg="#FFCDD2",
                    font=("Arial", 8),
                    anchor="w",
                    wraplength=250
                )
                widgets['info_label'].pack(fill=tk.X)
        elif cookie.decided and cookie.pass_ok:
            checks_text = "✓ Rozmiar OK  |  ✓ Roundness OK"
            widgets['info_label'] = tk.Label(
                widgets['details_frame'],
                text=checks_text,
                bg=bg_color,
                fg="#C8E6C9",
                font=("Arial", 8),
                anchor="w"
            )
            widgets['info_label'].pack(fill=tk.X)
        
        if widgets.get('quality_label'):
            widgets['quality_label'].destroy()
            widgets['quality_label'] = None

        if cookie.decided:
            network_status = "✗ DEFEKT" if cookie.is_anomalous else "✓ Sieć OK"
            network_color = "#FFCDD2" if cookie.is_anomalous else "#C8E6C9"
            quality_text = f"{network_status} | Anomalia: {cookie.quality_score:.3f}\nYOLO: {cookie.yolo_score:.3f}  |  Surface: {cookie.surface_score:.3f}"
            widgets['quality_label'] = tk.Label(
                widgets['details_frame'],
                text=quality_text,
                bg=bg_color,
                fg=network_color,
                font=("Arial", 8, "bold"),
                anchor="w",
                justify="left"
            )
            widgets['quality_label'].pack(fill=tk.X, pady=(2, 0))
