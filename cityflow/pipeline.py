"""Run paired traffic experiments on the same demand and road network."""

import csv
from pathlib import Path

from .native import Simulation, route_batch, signal_batch
from .scenario import CYCLE, MIN_GREEN, STEP_SECONDS, graph_file, read_json, write_json

STRATEGIES = {
    "fixed_original": (False, False),
    "fixed_reroute": (False, True),
    "adaptive_reroute": (True, True),
}
CONTROL_INTERVAL = 28


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixed_plans(network):
    return {i: (CYCLE // 2, 0) for i, node in enumerate(network["nodes"]) if node["signal"]}


def route_costs(network, state, closed):
    return [
        -1 if i in closed else edge["cost"] + 110 * state["queues"][i]
        + round(100 * state["load"][i] / edge["slots"])
        for i, edge in enumerate(network["edges"])
    ]


def adapt_signals(simulator, network, plans, state, prior_entries, elapsed_ticks, binaries, scratch, gpu):
    nodes = list(plans)
    if not nodes:
        return []
    group = {node: [[0, 0], [0, 0]] for node in nodes}
    for i, edge in enumerate(network["edges"]):
        if edge["to"] not in group:
            continue
        phase = edge["phase"]
        phase_stats = group[edge["to"]][phase]
        phase_stats[0] += state["queues"][i] * 100
        phase_stats[1] += state["entries"][i] - prior_entries[i]
    cases = [
        (min(100000, q0), min(100000, q1),
         min(1000, round(100 * a0 / elapsed_ticks)), min(1000, round(100 * a1 / elapsed_ticks)))
        for (q0, a0), (q1, a1) in group.values()
    ]
    tick = state["tick"]
    candidates = []
    for i, node in enumerate(nodes):
        for green in range(MIN_GREEN, CYCLE - MIN_GREEN + 1, 2):
            absolute_offset = plans[node][1]
            candidates.append((i, green, (absolute_offset + tick) % CYCLE))
    scores, timing = signal_batch(binaries, cases, candidates, CYCLE, 2 * CYCLE,
                                  scratch / "signal.in", gpu=gpu)
    best = {}
    for (i, green, relative_offset), (_, waiting, served) in zip(candidates, scores):
        node = nodes[i]
        key = (waiting, -served, abs(green - plans[node][0]), green)
        if i not in best or key < best[i][0]:
            best[i] = (key, green, relative_offset)
    events = []
    for i, (key, green, relative_offset) in best.items():
        node = nodes[i]
        offset = (relative_offset - tick) % CYCLE
        simulator.send("plan", node, CYCLE, green, offset)
        plans[node] = (green, offset)
        events.append({"tick": tick, "node": node, "green_phase_0": green,
                       "green_phase_1": CYCLE-green, "offset": offset,
                       "modeled_wait": key[0] / 100, "modeled_served": -key[1] / 100,
                       "engine": "cuda" if gpu else "sequential", "batch_ms": timing["total_ms"][0]})
    return events


def revise_routes(simulator, network, state, original_paths, closed, binaries, graph, scratch, ranks):
    if not state["vehicles"]:
        return []
    costs = route_costs(network, state, closed)
    requests = [(road, goal, 1) for _, road, _, goal, _ in state["vehicles"]]
    # Avoid duplicate searches while preserving every vehicle-level decision.
    unique = list(dict.fromkeys(requests))
    results, _ = route_batch(binaries, graph, costs, unique, scratch / "routing.in", ranks=ranks)
    by_request = dict(zip(unique, results))
    events = []
    for (vehicle, _, _, _, leg), request in zip(state["vehicles"], requests):
        current_path = original_paths[vehicle]
        remaining = current_path[leg:]
        previous_cost = sum(costs[edge] for edge in remaining[1:])
        blocked = any(edge in closed for edge in remaining[1:])
        cost, path = by_request[request]
        if not path and blocked:
            events.append({"tick": state["tick"], "vehicle": vehicle, "status": "no_path",
                           "old_path": remaining, "new_path": [], "cost": -1})
        elif path and path != remaining and (blocked or cost * 100 < previous_cost * 85):
            simulator.send("route", vehicle, len(path), *path)
            original_paths[vehicle] = path
            events.append({"tick": state["tick"], "vehicle": vehicle, "status": "rerouted",
                           "old_path": remaining, "new_path": path, "cost": cost})
    return events


def run_traffic(network, scenario, strategy, binaries, graph, scratch, threads, ranks, gpu):
    adaptive, dynamic = STRATEGIES[strategy]
    plans = fixed_plans(network)
    controls = {0, scenario["ticks"], *range(CONTROL_INTERVAL, scenario["ticks"], CONTROL_INTERVAL)}
    changes = {}
    for tick, road, value in scenario["closures"]:
        controls.add(tick)
        changes.setdefault(tick, []).append((road, value))
    paths = [path for _, path in scenario["demand"]]
    frames, signal_events, route_events = [], [], []
    closed = set()
    prev_entries = [0] * len(network["edges"])
    with Simulation(binaries["sim_omp"], graph, threads) as sim:
        sim.add_demand(scenario["demand"])
        for node, (green, offset) in plans.items():
            sim.send("plan", node, CYCLE, green, offset)
        schedule = sorted(controls)
        last_signal = 0
        for tick, stop in zip(schedule, schedule[1:]):
            for edge, value in changes.get(tick, []):
                sim.send("close", edge, value)
                if value:
                    closed.add(edge)
                else:
                    closed.discard(edge)
            state = sim.snapshot(trace=True)
            if tick and adaptive and tick % CONTROL_INTERVAL == 0:
                signal_events.extend(adapt_signals(
                    sim, network, plans, state, prev_entries, tick - last_signal, binaries, scratch, gpu))
                prev_entries = state["entries"]
                last_signal = tick
            if tick and dynamic:
                route_events.extend(revise_routes(sim, network, state, paths, closed, binaries,
                                                  graph, scratch, ranks))
            captured, _ = sim.run(stop - tick, stride=6)
            if frames and frames[-1]["tick"] == tick:
                frames.pop()
            frames.append({**state, "closed": sorted(closed)})
            frames.extend({**frame, "closed": sorted(closed)} for frame in captured)
        end = sim.snapshot(trace=True)
    if frames[-1]["tick"] != end["tick"]:
        frames.append({**end, "closed": sorted(closed)})
    summary = {
        "scenario": scenario["name"], "strategy": strategy, "simulated_seconds": end["tick"] * STEP_SECONDS,
        "released": end["released"], "admitted": end["admitted"], "completed": end["completed"],
        "active": end["active"], "pending": end["pending"],
        "mean_wait_s_per_released": round(STEP_SECONDS * end["stopped_ticks"] / max(1, end["released"]), 3),
        "mean_completed_travel_s": (round(STEP_SECONDS * end["travel_ticks"] / end["completed"], 3)
                                    if end["completed"] else None),
        "mean_stopped_on_roads": round(end["queue_ticks"] / end["tick"], 3),
        "reroutes": sum(event["status"] == "rerouted" for event in route_events),
        "no_path_decisions": sum(event["status"] == "no_path" for event in route_events),
    }
    if end["active"] + end["completed"] != end["admitted"] or end["admitted"] + end["pending"] != end["released"]:
        raise RuntimeError("Traffic counts are inconsistent")
    return {"summary": summary, "trace": frames, "signals": signal_events, "routes": route_events}


def run_demo(dataset, binaries, scratch, output, *, threads=2, ranks=None, gpu=None):
    dataset, scratch, output = Path(dataset), Path(scratch), Path(output)
    scratch.mkdir(parents=True, exist_ok=True)
    traffic = output / "traffic"
    traffic.mkdir(parents=True, exist_ok=True)
    network = read_json(dataset / "network.json")
    write_json(traffic / "network.json", network)
    if (dataset / "provenance.json").is_file():
        write_json(traffic / "provenance.json", read_json(dataset / "provenance.json"))
    graph = graph_file(network, scratch / "traffic.graph")
    summaries = []
    for name in ("normal", "peak", "closure"):
        scenario = read_json(dataset / f"{name}.json")
        for strategy in STRATEGIES:
            print(f"Traffic demo: {name} / {strategy}", flush=True)
            result = run_traffic(network, scenario, strategy, binaries, graph, scratch, threads, ranks, gpu)
            write_json(traffic / f"{name}__{strategy}.json", result)
            summaries.append(result["summary"])
    write_csv(traffic / "summary.csv", summaries, list(summaries[0]))
    return summaries
