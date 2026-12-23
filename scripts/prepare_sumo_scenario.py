"""Prepare a passenger-car SUMO scenario from the bundled OSM extract."""

import argparse
import gzip
import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import sumolib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cityflow.native import run_command
from cityflow.scenario import STEP_SECONDS, write_json

NETWORK_TICKS = 330
RELEASE_SECONDS = 450
SEED = 17
BOUNDS = "73.055,33.713,73.088,33.736"


def tool(name):
    located = shutil.which(name)
    if located:
        return located
    return sumolib.checkBinary(name)


def sumo_tools():
    if "SUMO_HOME" not in os.environ:
        package = importlib.util.find_spec("sumo")
        if package and package.origin:
            os.environ["SUMO_HOME"] = str(Path(package.origin).parent)
    if "SUMO_HOME" not in os.environ:
        raise RuntimeError("Set SUMO_HOME or install the eclipse-sumo Python distribution")
    home = Path(os.environ["SUMO_HOME"])
    proj = home / "data/proj"
    if proj.is_dir():
        os.environ.setdefault("PROJ_DATA", str(proj))
    random_trips = home / "tools/randomTrips.py"
    if not random_trips.is_file():
        raise RuntimeError(f"randomTrips.py is unavailable at {random_trips}")
    return random_trips


def sumo_graph(path):
    sumo = sumolib.net.readNet(str(path))
    roads = sorted((edge for edge in sumo.getEdges() if edge.allows("passenger")),
                   key=lambda edge: edge.getID())
    edge_ids = {edge.getID(): i for i, edge in enumerate(roads)}
    junctions = {node.getID(): node for edge in roads for node in (edge.getFromNode(), edge.getToNode())}
    node_ids = {name: i for i, name in enumerate(sorted(junctions))}
    nodes = []
    for name in node_ids:
        node = junctions[name]
        x, y = node.getCoord()
        nodes.append({"id": name, "x": round(x, 2), "y": round(y, 2),
                      "signal": node.getType() in ("traffic_light", "traffic_light_unregulated")})
    edges = []
    groups = [set() for _ in nodes]
    for road in roads:
        source = node_ids[road.getFromNode().getID()]
        target = node_ids[road.getToNode().getID()]
        shape = road.getShape(includeJunctions=True)
        (x0, y0), (x1, y1) = shape[-2:]
        phase = int(abs(y1-y0) > abs(x1-x0))
        groups[target].add(phase)
        ticks = road.getLength() / max(1, road.getSpeed()) / STEP_SECONDS
        turns = []
        for target_road, connections in road.getOutgoing().items():
            if target_road.getID() not in edge_ids:
                continue
            if any(connection.getFromLane().allows("passenger") and connection.getToLane().allows("passenger")
                   for connection in connections):
                turns.append(edge_ids[target_road.getID()])
        edges.append({
            "id": road.getID(), "from": source, "to": target, "phase": phase,
            "slots": max(1, round(ticks)), "cost": max(100, round(ticks * 100)),
            "shape": [[round(x, 2), round(y, 2)] for x, y in shape],
            "next": sorted(set(turns)),
        })
    for node, approaches in zip(nodes, groups):
        node["signal"] = node["signal"] and len(approaches) == 2
    if not any(node["signal"] for node in nodes):
        raise ValueError("This extract has no usable two-group traffic signals")
    return {"name": "Islamabad, OpenStreetMap and Eclipse SUMO",
            "attribution": "© OpenStreetMap contributors · ODbL",
            "nodes": nodes, "edges": edges}, edge_ids


def read_demand(routes, network, edge_ids):
    graph = network["edges"]
    demand = []
    for vehicle in ET.parse(routes).getroot().iter("vehicle"):
        route = vehicle.find("route")
        if route is None:
            continue
        ids = route.get("edges", "").split()
        if len(ids) < 3 or any(edge not in edge_ids for edge in ids):
            continue
        path = [edge_ids[edge] for edge in ids]
        if any(b not in graph[a]["next"] for a, b in zip(path, path[1:])):
            continue
        demand.append([int(float(vehicle.get("depart")) / STEP_SECONDS), path])
    if not demand:
        raise ValueError("SUMO generated no usable demand")
    return sorted(demand, key=lambda trip: trip[0])


def choose_closure(network, demand):
    graph = network["edges"]
    anchors = {path[0] for _, path in demand} | {path[-1] for _, path in demand}
    counts = Counter(edge for depart, path in demand if 66 <= depart < 165
                     for edge in path[1:-1] if edge not in anchors)
    for closed, _ in counts.most_common():
        # Select a repeatedly used interior road with an alternate legal route.
        sample_paths = [path for depart, path in demand if 66 <= depart < 165 and closed in path]
        start, goal = sample_paths[0][0], sample_paths[0][-1]
        visited = {start, closed}
        stack = [start]
        while stack:
            edge = stack.pop()
            if edge == goal:
                return closed
            for successor in graph[edge]["next"]:
                if successor not in visited:
                    visited.add(successor)
                    stack.append(successor)
    raise ValueError("Could not find a used non-anchor road with an alternate route")


def compress(source, destination):
    with source.open("rb") as original, destination.open("wb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
            shutil.copyfileobj(original, compressed)


def prepare(osm, output):
    prepare_demand = sumo_tools()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cityflow-sumo-") as scratch:
        scratch = Path(scratch)
        if osm.suffix == ".gz":
            original = scratch / "islamabad.osm.xml"
            with gzip.open(osm, "rb") as compressed, original.open("wb") as unpacked:
                shutil.copyfileobj(compressed, unpacked)
            osm = original
        net = scratch / "islamabad.net.xml"
        run_command([tool("netconvert"), "--osm-files", osm, "--output-file", net,
                     "--keep-edges.by-vclass", "passenger", "--remove-edges.isolated",
                     "--junctions.join", "--tls.guess", "--no-warnings"])
        network, edge_ids = sumo_graph(net)
        write_json(output / "network.json", network)
        demand_by_name = {}
        for name, period in (("normal", 2.2), ("peak", 0.65)):
            trips = scratch / f"{name}.trips.xml"
            routes = scratch / f"{name}.rou.xml"
            run_command([sys.executable, prepare_demand, "-n", net, "-r", routes, "-o", trips,
                         "-b", 0, "-e", RELEASE_SECONDS, "-p", period, "--seed", SEED,
                         "--vclass", "passenger", "--min-distance", 400,
                         "--fringe-factor", 2, "--validate"], timeout=180)
            demand = read_demand(routes, network, edge_ids)
            demand_by_name[name] = demand
            write_json(output / f"{name}.json", {
                "name": name, "ticks": NETWORK_TICKS, "demand": demand, "closures": [],
            })
            compress(routes, output / f"{name}.rou.xml.gz")
        peak = demand_by_name["peak"]
        closure = choose_closure(network, peak)
        write_json(output / "closure.json", {
            "name": "closure", "ticks": NETWORK_TICKS, "demand": peak,
            "closures": [[80, closure, 1], [220, closure, 0]],
        })
        compress(net, output / "islamabad.net.xml.gz")
        compress(osm, output / "islamabad.osm.xml.gz")
        write_json(output / "provenance.json", {
            "osm_api_bbox": BOUNDS, "osm_sha256": hashlib.sha256(osm.read_bytes()).hexdigest(),
            "seed": SEED, "synthetic_demand": True, "step_seconds": STEP_SECONDS,
            "sumo_version": run_command([tool("netconvert"), "--version"]).splitlines()[0],
            "nodes": len(network["nodes"]), "roads": len(network["edges"]),
            "two_group_signals": sum(node["signal"] for node in network["nodes"]),
            "trip_counts": {name: len(demand) for name, demand in demand_by_name.items()},
            "closed_edge_id": network["edges"][closure]["id"],
            "license": "ODbL 1.0", "attribution_url": "https://www.openstreetmap.org/copyright",
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/islamabad")
    arguments = parser.parse_args()
    prepare(arguments.osm.resolve(), arguments.output.resolve())
