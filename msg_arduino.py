
"""
Arduino serial communication helper.
Provides:
 - init_serial(port, baud, simulate=True)
 - msg_to_arduino(message)
 - close_serial()
 - register_tap_callback(fn)
 - simulate_tap()  # for dev/test
"""
import threading
import time
import sys
try:
    import serial
except Exception:
    serial = None
import logging
from typing import Callable, Optional

logging.getLogger(__name__).setLevel(logging.INFO)

_ser = None
_ser_lock = threading.Lock()
_reader_thread = None
_reader_stop = threading.Event()
_tap_callback = None
_simulate = True


def init_serial(port: str = "COM14", baudrate: int = 9600, simulate: bool = True, timeout: float = 0.1):
    """
    Initialize serial connection. If simulate=True or pyserial missing, runs in simulated mode.
    """
    global _ser, _reader_thread, _reader_stop, _simulate
    _simulate = simulate or (serial is None)
    if not _simulate:
        _ser = serial.Serial(port, baudrate, timeout=timeout)
        logging.info("Serial opened on %s@%d", port, baudrate)
    else:
        logging.info("Serial running in SIMULATION mode")
    _reader_stop.clear()
    _reader_thread = threading.Thread(target=_reader_loop, daemon=True)
    _reader_thread.start()


def _reader_loop():
    """
    Continuously read lines from serial (or simulate idle) and dispatch 'TAP' events if seen.
    """
    global _ser, _reader_stop, _tap_callback, _simulate
    while not _reader_stop.is_set():
        try:
            if _simulate:
                time.sleep(0.1)
                continue
            if _ser and _ser.in_waiting:
                line = _ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                logging.info("Serial RX: %s", line)
                # expected: TAP or TAP <info>
                if line.upper().startswith("TAP"):
                    if _tap_callback:
                        try:
                            _tap_callback(line)
                        except Exception as e:
                            logging.exception("tap callback failed: %s", e)
        except Exception as e:
            logging.exception("Serial read error: %s", e)
            time.sleep(0.2)


def register_tap_callback(fn: Callable[[str], None]):
    global _tap_callback
    _tap_callback = fn


def msg_to_arduino(message: str):
    """
    Send text message (adds newline). In simulation mode logs to stdout.
    """
    global _ser, _ser_lock, _simulate
    if message is None:
        return
    s = str(message).strip()
    with _ser_lock:
        if _simulate:
            logging.info("[SIM-ARDUINO] TX: %s", s)
        else:
            try:
                _ser.write((s + "\\n").encode())
            except Exception:
                logging.exception("Failed to write to serial")


def simulate_tap():
    """
    Developer helper to simulate an incoming TAP event (calls registered callback).
    """
    if _tap_callback:
        try:
            _tap_callback("TAP")
        except Exception:
            logging.exception("simulate_tap callback failed")


def close_serial():
    global _reader_stop, _reader_thread, _ser
    try:
        _reader_stop.set()
        if _reader_thread:
            _reader_thread.join(timeout=1.0)
    except Exception:
        pass
    try:
        if _ser:
            _ser.close()
    except Exception:
        pass
