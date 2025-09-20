"""
Navigation helpers.
Provides:
 - navigate_full_path(graph, start_node, end_node, get_coordinates, msg_func, tolerance=3.0, polling_interval=0.5, stop_event=None)
 - walking_correction(...) : a helper that computes turn or forward instruction based on motion
"""
import math
import time
from typing import Callable, Dict, List, Optional
import logging

logging.getLogger(__name__).setLevel(logging.INFO)


def _angle_of_vector(dx: float, dy: float) -> float:
    """Return angle in degrees for vector (dx,dy), 0 deg = +x axis, range -180..180"""
    return math.degrees(math.atan2(dy, dx))


def _angle_diff(a: float, b: float) -> float:
    """Smallest difference from angle a to b (degrees)"""
    d = (b - a + 180) % 360 - 180
    return d


def navigate_full_path(graph: Dict[str, dict], start_node: str, end_node: str,
                       get_coordinates: Callable[[], Optional[tuple]],
                       msg_func: Callable[[str], None],
                       tolerance: float = 3.0,
                       polling_interval: float = 0.5,
                       stop_event: Optional[object] = None) -> dict:
    """
    Follow path from start_node to end_node.
    get_coordinates() -> (x,y) in same scale (0..100) or None.
    msg_func(msg) -> sends instruction to Arduino.

    Returns a dict with status and log.
    """
    if start_node not in graph or end_node not in graph:
        raise ValueError("start or end missing in graph")

    # compute path using provided graph (we assume caller used find_shortest_path)
    # To avoid circular imports, expect caller already computed path or we'll compute naive path via neighbors
    try:
        # Attempt to import local find_shortest_path if needed
        from djikstra import find_shortest_path
        path = find_shortest_path(graph, start_node, end_node)
    except Exception as e:
        raise

    log = []
    result = {"status": "running", "path": path, "reached_nodes": []}

    # current_index points to node in path we are at (we consider starting node reached)
    current_index = 0
    prev_pos = None
    current_pos = None

    # destination for segment = next node coord
    def node_coord(i):
        return tuple(graph[path[i]]["coord"])

    # if path has only one node
    if len(path) <= 1:
        msg_func("DESTINATION_REACHED")
        result["status"] = "done"
        return result

    destination = node_coord(1)

    while current_index + 1 < len(path):
        if stop_event is not None and getattr(stop_event, "is_set", lambda: False)():
            msg_func("NAV_STOP")
            result["status"] = "stopped"
            return result

        coords = get_coordinates()
        if coords is None:
            # can't see user: notify and continue polling
            msg_func("WAIT")
            time.sleep(polling_interval)
            continue

        prev_pos = current_pos
        current_pos = coords  # (x,y)

        # distance to current segment destination
        dist = math.hypot(destination[0] - current_pos[0], destination[1] - current_pos[1])

        # estimate heading: if prev_pos exists compute heading vector as movement direction
        heading = None
        if prev_pos is not None:
            dx = current_pos[0] - prev_pos[0]
            dy = current_pos[1] - prev_pos[1]
            if math.hypot(dx, dy) > 0.5:
                heading = _angle_of_vector(dx, dy)

        # compute angle to destination from current position
        dxg = destination[0] - current_pos[0]
        dyg = destination[1] - current_pos[1]
        angle_to_goal = _angle_of_vector(dxg, dyg)

        # If we have a heading, compute required turn
        if heading is not None:
            delta = _angle_diff(heading, angle_to_goal)
            # If large turn required -> instruct to TURN
            if abs(delta) > 25:
                direction = "LEFT" if delta < 0 else "RIGHT"
                ang = int(abs(delta))
                msg_func(f"TURN {ang} {direction}")
                log.append(f"TURN {ang} {direction}")
                # wait a short time for user to turn
                time.sleep(0.4)
                continue

        # If heading is unknown or small angle, instruct forward movement
        if dist > tolerance:
            # Ask to move forward: send FORWARD <int(distance)>
            steps = int(max(1, min(100, dist)))  # clamp
            msg_func(f"FORWARD {steps}")
            log.append(f"FORWARD {steps}")
            # wait a bit to allow movement / reduce command spam
            time.sleep(0.6)
            continue
        else:
            # reached the next node
            reached = path[current_index + 1]
            msg_func(f"REACHED {reached}")
            log.append(f"REACHED {reached}")
            result["reached_nodes"].append(reached)
            current_index += 1
            if current_index + 1 >= len(path):
                msg_func("DESTINATION_REACHED")
                result["status"] = "done"
                return result
            destination = node_coord(current_index + 1)
            time.sleep(0.3)

    result["status"] = "done"
    return result