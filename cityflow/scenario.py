"""Scenario files and the graph representation shared by the native programs."""

import json
from pathlib import Path
from random import Random

CYCLE = 24
MIN_GREEN = 6
STEP_SECONDS = 2


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def graph_file(network, path):
    edges = network["edges"]
    rows = [f'{len(network["nodes"])} {len(edges)}']
    for edge in edges:
        fields = [edge[key] for key in ("from", "to", "slots", "cost", "phase")]
        fields += [len(edge["next"]), *edge["next"]]
        rows.append(" ".join(map(str, fields)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def road_grid(size=5):
    """A bidirectional grid with deterministic variation in road lengths."""
    nodes = [
        {"id": f"{y}-{x}", "x": x * 100, "y": y * 100, "signal": 0 < x < size-1 and 0 < y < size-1}
        for y in range(size) for x in range(size)
    ]
    edges = []
    lookup = {}
    for origin, node in enumerate(nodes):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x = int(node["x"] / 100) + dx
            y = int(node["y"] / 100) + dy
            if 0 <= x < size and 0 <= y < size:
                target = y * size + x
                slots = 3 + (origin + target) % 3
                lookup[origin, target] = len(edges)
                edges.append({
                    "id": f"{origin}>{target}", "from": origin, "to": target,
                    "slots": slots, "cost": slots * 100, "phase": int(dx == 0),
                    "shape": [[node["x"], node["y"]], [nodes[target]["x"], nodes[target]["y"]]],
                })
    outgoing = [[] for _ in nodes]
    for index, edge in enumerate(edges):
        outgoing[edge["from"]].append(index)
    for edge in edges:
        edge["next"] = [i for i in outgoing[edge["to"]] if edges[i]["to"] != edge["from"]]
    return {"name": f"Synthetic {size}×{size} grid", "nodes": nodes, "edges": edges}, lookup


def grid_demand(size, lookup, count, release_until, seed=17):
    random = Random(seed)
    trips = []
    for index in range(count):
        coord = random.randrange(size)
        along = range(size) if random.random() < 0.5 else range(size - 1, -1, -1)
        if index % 2:
            nodes = [coord * size + x for x in along]
        else:
            nodes = [y * size + coord for y in along]
        route = [lookup[a, b] for a, b in zip(nodes, nodes[1:])]
        trips.append([random.randrange(release_until), route])
    return sorted(trips, key=lambda trip: trip[0])


def grid_fixture(directory):
    directory = Path(directory)
    network, lookup = road_grid(5)
    write_json(directory / "network.json", network)
    closure = lookup[12, 13]
    for name, count in (("normal", 65), ("peak", 140), ("closure", 140)):
        write_json(directory / f"{name}.json", {
            "name": name, "ticks": 144, "demand": grid_demand(5, lookup, count, 88),
            "closures": [[48, closure, 1], [96, closure, 0]] if name == "closure" else [],
        })
