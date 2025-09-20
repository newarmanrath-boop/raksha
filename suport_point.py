
"""
Support utilities to find nearest node of a particular Spec (e.g. 'med', 'ammo').
"""
from typing import Dict, Tuple, Callable, List
import math


def nearest_specified_point(x: float, y: float, spec: str, graph: Dict[str, dict],
                            find_shortest_path: Callable[[Dict[str, dict], str, str], List[str]]):
    """
    Returns tuple (nearest_node_name, path_list_from_nearest_to_target)
    If none found, returns (None, None)
    """
    candidates = []
    for name, info in graph.items():
        if info.get("Spec", "").lower() == spec.lower():
            coord = info["coord"]
            d = math.hypot(coord[0] - x, coord[1] - y)
            candidates.append((d, name))
    if not candidates:
        return None, None
    candidates.sort()
    nearest = candidates[0][1]
    # path computation is deferred to caller; here we just return nearest and None for path
    return nearest, None
