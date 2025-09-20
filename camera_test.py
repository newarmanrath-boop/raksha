"""
Simple camera test to print coordinates
"""
import time
from cam_coordinates import CameraTracker

if __name__ == "__main__":
    cam = CameraTracker(src=0)
    cam.start()
    try:
        for _ in range(60):
            coords = cam.get_latest()
            print("Coords:", coords)
            time.sleep(0.5)
    finally:
        cam.stop()