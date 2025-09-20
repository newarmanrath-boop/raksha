"""
Flask app that exposes:
 - /          -> UI
 - /video_feed -> MJPEG stream
 - /set_destination (POST) -> set target node name
 - /simulate_tap (POST) -> developer: simulate tap
 - /start_nav (POST) -> start navigation to target (or triggered by tap)
 - /stop_nav (POST) -> stop navigation
 - /nav_status -> get status
"""
from flask import Flask, render_template, request, jsonify, Response
import threading
import logging
import time

from cam_coordinates import CameraTracker
from djikstra import load_graph_from_excel, find_shortest_path
from navigation import navigate_full_path
from msg_arduino import init_serial, msg_to_arduino, close_serial, register_tap_callback, simulate_tap

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

DB_FILE = "database.xlsx"
SERIAL_SIMULATE_BY_DEFAULT = True
START_CAMERA = True

_graph = None
_camera: CameraTracker = None
_nav_thread: threading.Thread = None
_nav_stop_event: threading.Event = None
_nav_status = {"running": False, "last_result": None}
_target_node = None


def _tap_received(line: str):
    """
    Called when Arduino sends 'TAP' or 'TAP <info>'.
    We will read current coords, find nearest node, and if a node exists trigger navigation to last requested _target_node.
    If _target_node is None, we interpret tap as 'request navigation to a nearest special node' (not used by default).
    """
    global _camera, _graph, _target_node
    logging.info("Tap event from Arduino: %s", line)
    coords = _camera.get_latest() if _camera else None
    if coords is None:
        logging.info("Tap received but no camera coords")
        return
    # determine nearest defined node to current coords
    cx, cy = coords
    nearest = None
    best = float("inf")
    for name, info in _graph.items():
        nx, ny = info["coord"]
        d = ((nx - cx) ** 2 + (ny - cy) ** 2) ** 0.5
        if d < best:
            best = d
            nearest = name
    logging.info("Nearest node to current pos is %s (dist %.2f)", nearest, best)
    # If a destination is already requested (_target_node), start nav from nearest->target
    if _target_node:
        logging.info("Starting navigation from %s -> %s", nearest, _target_node)
        _start_navigation_thread(nearest, _target_node)
    else:
        logging.info("No target set; tap ignored")


def _start_navigation_thread(start_node: str, end_node: str):
    global _nav_thread, _nav_stop_event, _nav_status, _graph
    if _nav_thread and _nav_thread.is_alive():
        logging.info("Navigation already running")
        return False
    _nav_stop_event = threading.Event()
    def runner():
        global _nav_status
        _nav_status = {"running": True, "last_result": None}
        try:
            res = navigate_full_path(_graph, start_node, end_node, _camera.get_latest, msg_to_arduino,
                                     tolerance=3.0, polling_interval=0.5, stop_event=_nav_stop_event)
            _nav_status["last_result"] = res
            _nav_status["running"] = False
        except Exception as e:
            logging.exception("Navigation failed: %s", e)
            _nav_status["running"] = False
            _nav_status["last_result"] = {"status": "error", "error": str(e)}
    _nav_thread = threading.Thread(target=runner, daemon=True)
    _nav_thread.start()
    return True


@app.route("/")
def index():
    return render_template("index.html")


def gen_mjpeg():
    while True:
        frame = _camera.get_frame()
        if frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            # blank frame
            time.sleep(0.05)
            continue


@app.route("/video_feed")
def video_feed():
    return Response(gen_mjpeg(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/set_destination", methods=["POST"])
def set_destination():
    global _target_node
    data = request.get_json() or {}
    node = data.get("node")
    if not node or node not in _graph:
        return jsonify({"error": "invalid node"}), 400
    _target_node = node
    return jsonify({"status": "ok", "target": node})


@app.route("/start_nav", methods=["POST"])
def start_nav():
    """
    Starts navigation using current camera location as start -> _target_node.
    """
    global _camera, _graph, _target_node
    if not _target_node:
        return jsonify({"error": "no target set"}), 400
    coords = _camera.get_latest()
    if coords is None:
        return jsonify({"error": "no camera coords"}), 400
    # find nearest defined node to current coords
    cx, cy = coords
    nearest = None
    best = float("inf")
    for name, info in _graph.items():
        nx, ny = info["coord"]
        d = ((nx - cx) ** 2 + (ny - cy) ** 2) ** 0.5
        if d < best:
            best = d
            nearest = name
    started = _start_navigation_thread(nearest, _target_node)
    return jsonify({"started": bool(started), "start_node": nearest, "target": _target_node})


@app.route("/stop_nav", methods=["POST"])
def stop_nav():
    global _nav_stop_event
    if _nav_stop_event:
        _nav_stop_event.set()
    return jsonify({"stopping": True})


@app.route("/nav_status")
def nav_status():
    return jsonify(_nav_status)


@app.route("/simulate_tap", methods=["POST"])
def route_simulate_tap():
    simulate_tap()
    return jsonify({"simulated": True})


if __name__ == "__main__":
    # initialize components
    _graph = load_graph_from_excel(DB_FILE)
    init_serial(simulate=SERIAL_SIMULATE_BY_DEFAULT)
    register_tap_callback(_tap_received)
    if START_CAMERA:
        _camera = CameraTracker(src=0, dst_size=(100,100))
        _camera.start()
    try:
        app.run(host="0.0.0.0", debug=True)
    finally:
        if _camera:
            _camera.stop()
        close_serial()
