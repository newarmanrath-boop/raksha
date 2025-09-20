"""
Camera module with live coordinate tracking and overlay preview.

CameraTracker:
 - start() begins background capture
 - stop() stops it
 - get_latest() -> (x,y) in 0..100 coordinate frame or None
 - get_frame() -> JPEG bytes for streaming (flask)
"""
import threading
import time
from typing import Optional, Tuple
import numpy as np
import cv2
import logging

logging.getLogger(__name__).setLevel(logging.INFO)


class CameraTracker:
    def __init__(self, src=0, dst_size=(100, 100), debug=False):
        self.src = src
        self.dst_size = dst_size
        self.debug = debug

        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._lock = threading.Lock()
        self._last_coords: Optional[Tuple[float, float]] = None
        self._last_frame = None
        self.cap = None
        # perspective transform matrix (if a board is detected)
        self._M = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        logging.info("CameraTracker started")

    def stop(self):
        self._running.clear()
        try:
            if self._thread:
                self._thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        logging.info("CameraTracker stopped")

    def get_latest(self) -> Optional[Tuple[float, float]]:
        with self._lock:
            return None if self._last_coords is None else (float(self._last_coords[0]), float(self._last_coords[1]))

    def get_frame(self) -> Optional[bytes]:
        """
        Return JPEG bytes of last annotated frame for streaming.
        """
        with self._lock:
            if self._last_frame is None:
                return None
            _, jpg = cv2.imencode(".jpg", self._last_frame)
            return jpg.tobytes()

    def _run(self):
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap or not self.cap.isOpened():
            logging.error("Unable to open camera %s", self.src)
            return

        # small smoothing for coordinates
        alpha = 0.4
        last_smoothed = None

        while self._running.is_set():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            display = frame.copy()

            # Try to detect a large quadrilateral board (black border) to compute perspective transform
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 50, 150)
            cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            square = None
            for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                if len(approx) == 4 and cv2.contourArea(approx) > 1000:
                    square = approx.reshape(4, 2)
                    break
            if square is not None:
                # order points (tl, tr, br, bl) roughly
                s = square[np.argsort(square[:,1])]
                top = sorted(s[:2].tolist(), key=lambda x: x[0])
                bot = sorted(s[2:].tolist(), key=lambda x: x[0])
                ordered = np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)
                dst = np.array([[0,0],[self.dst_size[0],0],[self.dst_size[0],self.dst_size[1]],[0,self.dst_size[1]]], dtype=np.float32)
                try:
                    M = cv2.getPerspectiveTransform(ordered, dst)
                    self._M = M
                    cv2.polylines(display, [ordered.astype(int)], True, (0,255,0), 2)
                except Exception:
                    self._M = None

            # Detect red marker (or bright colored marker). Adjust HSV if you use different color.
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower1 = np.array([0, 120, 70])
            upper1 = np.array([10, 255, 255])
            lower2 = np.array([170, 120, 70])
            upper2 = np.array([180, 255, 255])
            m1 = cv2.inRange(hsv, lower1, upper1)
            m2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(m1, m2)
            # clean
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

            cnts2, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detected_coord = None
            if cnts2:
                c = max(cnts2, key=cv2.contourArea)
                if cv2.contourArea(c) > 50:
                    ((cx, cy), radius) = cv2.minEnclosingCircle(c)
                    cx, cy, radius = int(cx), int(cy), int(radius)
                    # map to dst if perspective known else map to image coordinates
                    if self._M is not None:
                        pts = np.array([[[cx, cy]]], dtype=np.float32)
                        mapped = cv2.perspectiveTransform(pts, self._M)[0][0]
                        # mapped is in dst_size coords; we map to 0..100
                        mapped_x = (mapped[0] / max(1, self.dst_size[0])) * 100.0
                        mapped_y = (mapped[1] / max(1, self.dst_size[1])) * 100.0
                        detected_coord = (mapped_x, mapped_y)
                    else:
                        # fallback: map using frame coordinates relative to whole frame
                        mapped_x = (cx / max(1, w)) * 100.0
                        mapped_y = (cy / max(1, h)) * 100.0
                        detected_coord = (mapped_x, mapped_y)

                    # annotate
                    cv2.circle(display, (cx, cy), radius, (0,0,255), 2)
                    coord_text = f"Coords: ({detected_coord[0]:.2f}, {detected_coord[1]:.2f})"
                    cv2.putText(display, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

            # smooth coords
            if detected_coord:
                if last_smoothed is None:
                    last_smoothed = detected_coord
                else:
                    last_smoothed = (alpha * detected_coord[0] + (1-alpha) * last_smoothed[0],
                                     alpha * detected_coord[1] + (1-alpha) * last_smoothed[1])
                with self._lock:
                    self._last_coords = last_smoothed

            # save annotated frame
            with self._lock:
                self._last_frame = display

            time.sleep(0.01)