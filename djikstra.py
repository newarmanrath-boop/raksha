
"""
Graph loading + Dijkstra shortest path utilities.

Expected Excel columns (case-insensitive):
 - Name (node name)
 - Spec (optional, e.g. 'normal', 'med', 'ammo')
 - X, Y (coordinates)
 - Neighbors (comma-separated neighbor names)
"""
from typing import Dict, List, Tuple
import math
import heapq
import pandas as pd
import logging

logging.getLogger(__name__).setLevel(logging.INFO)


def load_graph_from_excel(file_name: str = "database.xlsx", sheet_name=0) -> Dict[str, dict]:
    """
    Load graph from Excel. Returns dictionary:
      { name: {"coord": (x,y), "Spec": spec, "neighbors": [names]} }
    """
    df = pd.read_excel(file_name, sheet_name=sheet_name)
    # normalize columns
    cols = {c.lower(): c for c in df.columns}
    name_col = cols.get("name")
    x_col = cols.get("x")
    y_col = cols.get("y")
    spec_col = cols.get("spec")
    neigh_col = cols.get("neighbors") or cols.get("neighbour") or cols.get("neighbor")

    if not name_col or x_col is None or y_col is None:
        raise ValueError("database.xlsx must contain Name, X, Y columns")

    graph = {}
    for _, row in df.iterrows():
        name = str(row[name_col]).strip()
        try:
            x = float(row[x_col])
            y = float(row[y_col])
        except Exception:
            raise ValueError(f"Invalid coordinates for node '{name}'")
        spec = str(row[spec_col]).strip() if spec_col and not pd.isna(row[spec_col]) else ""
        raw_nb = str(row[neigh_col]).strip() if neigh_col and not pd.isna(row[neigh_col]) else ""
        neighbors = [n.strip() for n in raw_nb.split(",") if n.strip()]
        graph[name] = {"coord": (x, y), "Spec": spec, "neighbors": neighbors}

    # Ensure symmetry (if A lists B, but B doesn't list A, we still add edge in search)
    for node, info in graph.items():
        for nb in info["neighbors"]:
            if nb in graph:
                if node not in graph[nb]["neighbors"]:
                    graph[nb]["neighbors"].append(node)
    logging.info("Loaded graph with %d nodes", len(graph))
    return graph


def euclidean_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def find_shortest_path(graph: Dict[str, dict], start: str, end: str) -> List[str]:
    """
    Dijkstra over graph where weight = euclidean distance between node coords.
    Returns list of node names from start -> end. Raises ValueError if no path.
    """
    if start not in graph or end not in graph:
        raise ValueError("start or end node not found in graph")

    pq = [(0.0, start, [start])]
    seen = {}
    while pq:
        dist, node, path = heapq.heappop(pq)
        if node == end:
            return path
        if node in seen and seen[node] <= dist:
            continue
        seen[node] = dist
        for nb in graph[node]["neighbors"]:
            if nb not in graph:
                continue
            nd = dist + euclidean_distance(graph[node]["coord"], graph[nb]["coord"])
            heapq.heappush(pq, (nd, nb, path + [nb]))

    raise ValueError(f"No path found from '{start}' to '{end}'.")


if __name__ == "__main__":
    try:
        g = load_graph_from_excel("database.xlsx")
        print("Loaded graph nodes:", list(g.keys()))
        if len(g) >= 2:
            path = find_shortest_path(g, list(g.keys())[0], list(g.keys())[-1])
            print("Example shortest path:", path)
    except Exception as e:
        print("Demo failed:", e)
