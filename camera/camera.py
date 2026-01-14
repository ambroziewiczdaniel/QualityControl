import sys
import time
import cv2

class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.cap = None
        self._index = index
        self._requested = (width, height, fps)
        self._last_frame = None
        self._consec_fail = 0

        self.cap = self._open_any()
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"Nie można otworzyć kamery o indeksie {self._index}")

        w, h, f = self._requested
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS,          f)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        print(f"[Camera] Requested: {w}x{h}@{f}fps")
        print(f"[Camera] Actual: {actual_w}x{actual_h}@{actual_fps}fps")

        # retry jeśli nie działa
        if actual_w != w or actual_h != h:
            print(f"[Camera] Retrying resolution setup...")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[Camera] After retry: {actual_w}x{actual_h}")

        # warm-up
        for _ in range(8):
            ok, _ = self.cap.read()
            if not ok:
                time.sleep(0.02)

    def _open_with_backend(self, backend_flag):
        cap = cv2.VideoCapture(self._index, backend_flag)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
                cap.release()
        return None

    def _open_any(self):
        # na windowsie preferujemy DSHOW
        if sys.platform.startswith("win"):
            cap = self._open_with_backend(cv2.CAP_DSHOW)
            if cap: return cap
            cap = cv2.VideoCapture(self._index, cv2.CAP_ANY)
            if cap is not None and cap.isOpened():
                return cap
            return None
        else:
            cap = self._open_with_backend(getattr(cv2, "CAP_V4L2", cv2.CAP_ANY))
            if cap: return cap
            cap = cv2.VideoCapture(self._index, cv2.CAP_ANY)
            if cap is not None and cap.isOpened():
                return cap
            return None

    def get_frame(self):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self._last_frame = frame
            self._consec_fail = 0
            return frame

        self._consec_fail += 1
        if self._consec_fail >= 10:
            # próba reaktywacji
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
            time.sleep(0.05)
            self.cap = self._open_any()
            if self.cap is not None and self.cap.isOpened():
                w, h, f = self._requested
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                self.cap.set(cv2.CAP_PROP_FPS,          f)
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self._consec_fail = 0

        return self._last_frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None