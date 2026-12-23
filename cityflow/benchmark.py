"""Reproducible native benchmarks, correctness checks and timing exports."""

from pathlib import Path
from random import Random
from statistics import median

from .native import Simulation, cpu_count, route_batch, signal_batch
from .pipeline import fixed_plans, write_csv
from .scenario import CYCLE, graph_file, grid_demand, road_grid, write_json

REPEATS = 5


def worker_counts():
    usable = cpu_count()
    return sorted({1, min(2, usable), min(4, usable), min(8, usable)})


def configure_simulation(sim, network, demand, closure=None):
    sim.add_demand(demand)
    for node, (green, offset) in fixed_plans(network).items():
        sim.send("plan", node, CYCLE, green, offset)
    if closure is not None:
        sim.send("close", closure, 1)


def simulation_run(binary, graph, network, demand, ticks, threads=1, schedule="static",
                   closure=None, trace=False):
    with Simulation(binary, graph, threads, schedule) as sim:
        configure_simulation(sim, network, demand, closure)
        frames, timing = sim.run(ticks, stride=1 if trace else 0)
        return sim.snapshot(trace=True), timing, frames


def oracle_cost(network, costs, request):
    """Independent Bellman–Ford oracle for small routing fixtures."""
    start, goal, on_road = request
    if costs[start] < 0 and not on_road:
        return -1
    distance = [float("inf")] * len(costs)
    distance[start] = 0 if on_road else costs[start]
    for _ in range(len(costs) - 1):
        changed = False
        for i, edge in enumerate(network["edges"]):
            if distance[i] == float("inf"):
                continue
            for following in edge["next"]:
                if costs[following] < 0:
                    continue
                score = distance[i] + costs[following]
                if score < distance[following]:
                    distance[following] = score
                    changed = True
        if not changed:
            break
    return int(distance[goal]) if distance[goal] < float("inf") else -1


def check_routes(network, costs, queries, routes, expected_costs):
    if len(queries) != len(routes) or len(queries) != len(expected_costs):
        raise RuntimeError("Incorrect number of routing answers")
    for query, (cost, path), expected in zip(queries, routes, expected_costs):
        start, goal, on_road = query
        if cost != expected:
            raise RuntimeError(f"Incorrect minimum routing cost for {query}: {cost} vs {expected}")
        if cost < 0:
            if path:
                raise RuntimeError("Unreachable request returned a path")
            continue
        if not path or path[0] != start or path[-1] != goal:
            raise RuntimeError(f"Routing anchors changed: {query}, {path}")
        charged = path[1:] if on_road else path
        if any(costs[edge] < 0 for edge in charged) or cost != sum(costs[edge] for edge in charged):
            raise RuntimeError(f"Path cost or closure violation: {query}, {path}")
        if any(b not in network["edges"][a]["next"] for a, b in zip(path, path[1:])):
            raise RuntimeError(f"Illegal turn in path: {path}")


def verify(binaries, scratch, output):
    scratch, output = Path(scratch), Path(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    network, lookup = road_grid(5)
    graph = graph_file(network, scratch / "verify.graph")
    demand = grid_demand(5, lookup, 128, 36)
    closed = lookup[12, 13]
    reference, _, frames = simulation_run(binaries["sim_seq"], graph, network, demand, 70,
                                          closure=closed, trace=True)
    checks = []
    for frame in frames:
        cells = {(edge, cell) for _, edge, cell, _, _ in frame["vehicles"]}
        if (len(cells) != frame["active"] or frame["load"][closed] != 0
                or sum(frame["load"]) != frame["active"]
                or frame["released"] != frame["pending"] + frame["active"] + frame["completed"]):
            raise RuntimeError(f"Simulation invariant failed at tick {frame['tick']}")
    if not reference["completed"] or not reference["pending"] and not reference["active"]:
        raise RuntimeError("The simulation fixture must exercise both completed and delayed vehicles")
    for schedule in ("static", "dynamic"):
        workers = worker_counts()[-1]
        parallel, _, trace = simulation_run(binaries["sim_omp"], graph, network, demand, 70,
                                            workers, schedule, closure=closed, trace=True)
        if reference != parallel or frames != trace:
            raise RuntimeError(f"Simulation parity failure with {schedule} OpenMP scheduling")
        checks.append({"check": f"sequential vs OpenMP {schedule} ({workers} threads)",
                       "status": "passed", "detail": "70 identical states, closure invariant and no collision"})
    costs = [edge["cost"] for edge in network["edges"]]
    costs[closed] = -1
    queries = [
        (lookup[10, 11], lookup[13, 14], 0),
        (closed, lookup[13, 14], 0),
        (closed, lookup[13, 14], 1),
        (lookup[10, 11], closed, 1),
        (lookup[0, 1], lookup[0, 1], 1),
    ]
    expected = [oracle_cost(network, costs, query) for query in queries]
    if expected[0] <= 0 or expected[1] != -1 or expected[2] <= 0 or expected[3:] != [-1, 0]:
        raise RuntimeError("Routing verification fixture does not exercise the intended edge cases")
    for label, ranks in (("sequential", None), ("MPI", worker_counts()[-1])):
        if ranks and "route_mpi" not in binaries:
            checks.append({"check": "MPI vs route oracle", "status": "skipped", "detail": "MPI disabled"})
            continue
        routes, _ = route_batch(binaries, graph, costs, queries, scratch / "verify_route.in", ranks=ranks)
        check_routes(network, costs, queries, routes, expected)
        checks.append({"check": f"{label} vs route oracle", "status": "passed",
                       "detail": "valid turns, minimum costs, closure, unreachable and same-edge requests"})
    cases = [(0, 0, 0, 0), (200, 0, 0, 0), (500, 1700, 20, 44), (1300, 50, 44, 20)]
    candidates = [(0, 2, 0), (1, 2, 0), (2, 1, 0), (3, 3, 1), (1, 1, 3)]
    scores, _ = signal_batch(binaries, cases, candidates, 4, 2, scratch / "verify_signal.in")
    if scores[:2] != [[0, 0, 0], [1, 100, 200]] or scores[-1] != [1, 300, 100]:
        raise RuntimeError(f"Sequential signal scorer failed hand-calculated cases: {scores}")
    checks.append({"check": "sequential signal scoring", "status": "passed",
                   "detail": "hand-calculated empty and queued cases"})
    if "signal_cuda" in binaries:
        for layout in ("contiguous", "strided"):
            cuda_scores, _ = signal_batch(binaries, cases, candidates, 4, 2, scratch / "verify_signal.in",
                                          gpu=(64, layout))
            if cuda_scores != scores:
                raise RuntimeError(f"CUDA signal parity failure for {layout}")
            checks.append({"check": f"CUDA {layout} vs sequential", "status": "passed",
                           "detail": "bit-exact scores, including partial blocks"})
    else:
        checks.append({"check": "CUDA vs sequential", "status": "skipped", "detail": "CUDA disabled"})
    write_json(output / "correctness.json", checks)
    return checks


def benchmark(binaries, scratch, output, *, quick=False):
    scratch, output = Path(scratch), Path(output)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    network, lookup = road_grid(14 if quick else 20)
    grid = 14 if quick else 20
    graph = graph_file(network, scratch / "bench.graph")
    raw, summaries, ranks_detail = [], [], []
    workers = worker_counts()

    def measure_simulation(binary, demand, threads=1, schedule="static"):
        with Simulation(binary, graph, threads, schedule) as sim:
            configure_simulation(sim, network, demand)
            return sim.benchmark(240, REPEATS)

    def record(module, implementation, load, units, timings, baseline, *, workers=1, tuning=""):
        totals = timings["total_ms"]
        if len(totals) != REPEATS or any(value <= 0 for value in totals):
            raise RuntimeError(f"Invalid timing data for {module} {implementation}: {totals}")
        typical = median(totals)
        row = {"module": module, "implementation": implementation, "workload": load,
               "workers": workers, "tuning": tuning, "operations": units}
        extras = [("kernel_ms", "kernel_ms"), ("transfer_ms", "transfer_ms"),
                  ("communication_ms", "communication_ms")]
        for i, ms in enumerate(totals):
            raw.append({**row, "trial": i+1, "total_ms": ms,
                        **{key: timings[key][i] if timings.get(key) else None for key, _ in extras}})
        speedup = baseline / typical if baseline else 1.0
        summaries.append({
            **row, "median_ms": typical, "speedup": speedup, "throughput_per_s": units * 1000 / typical,
            "efficiency": speedup / workers if implementation in ("OpenMP", "MPI") else None,
            **{f"median_{label}": median(timings[key]) if timings.get(key) else None for key, label in extras},
            "snapshot_broadcast_ms": next(iter(timings.get("snapshot_broadcast_ms", [])), None),
        })

    for count in ([160, 640] if quick else [300, 1200, 4800]):
        print(f"Benchmark: {count} simulation vehicles", flush=True)
        demand = grid_demand(grid, lookup, count, 125)
        reference, sequential = measure_simulation(binaries["sim_seq"], demand)
        record("simulation", "sequential", count, reference["updates"], {"total_ms": sequential}, None)
        for threads in workers:
            for schedule in ("static", "dynamic"):
                state, timings = measure_simulation(binaries["sim_omp"], demand, threads, schedule)
                if state != reference:
                    raise RuntimeError("Benchmark simulation state differs across versions")
                record("simulation", "OpenMP", count, reference["updates"], {"total_ms": timings},
                       median(sequential), workers=threads, tuning=schedule)

    rng = Random(23)
    for count in ([2048, 16384] if quick else [1024, 16384, 65536]):
        print(f"Benchmark: {count} signal candidates", flush=True)
        cases = [(rng.randrange(2000), rng.randrange(2000), rng.randrange(80), rng.randrange(80))
                 for _ in range((count + 127) // 128)]
        candidates = [(i // 128, 6 + i % 13, (i // 13) % CYCLE) for i in range(count)]
        reference, times = signal_batch(binaries, cases, candidates, CYCLE, 80, scratch / "bench_signal.in",
                                        repeats=REPEATS)
        record("signals", "sequential", count, count, times, None)
        baseline = median(times["total_ms"])
        if "signal_cuda" in binaries:
            for block, layout in ((64, "contiguous"), (128, "contiguous"), (256, "contiguous"),
                                  (128, "strided")):
                scores, times = signal_batch(binaries, cases, candidates, CYCLE, 80, scratch / "bench_signal.in",
                                             repeats=REPEATS, gpu=(block, layout))
                if scores != reference:
                    raise RuntimeError("Benchmark signal scores differ across versions")
                record("signals", "CUDA", count, count, times, baseline, tuning=f"{block}/{layout}")

    edges = len(network["edges"])
    costs = [edge["cost"] + rng.randrange(100, 600) if i % 29 else -1
             for i, edge in enumerate(network["edges"])]
    for count in ([100, 500] if quick else [100, 600, 2500]):
        print(f"Benchmark: {count} routing requests", flush=True)
        queries = [(rng.randrange(edges), rng.randrange(edges), 0) for _ in range(count)]
        routes, times = route_batch(binaries, graph, costs, queries, scratch / "bench_route.in", repeats=REPEATS)
        baseline = median(times["total_ms"])
        expected = [cost for cost, _ in routes]
        for query, cost in zip(queries[:8], expected[:8]):
            if oracle_cost(network, costs, query) != cost:
                raise RuntimeError("Sequential routing benchmark disagrees with oracle")
        check_routes(network, costs, queries, routes, expected)
        record("routing", "sequential", count, count, times, None)
        if "route_mpi" in binaries:
            for ranks in workers:
                routes, times = route_batch(binaries, graph, costs, queries, scratch / "bench_route.in",
                                            repeats=REPEATS, ranks=ranks)
                check_routes(network, costs, queries, routes, expected)
                record("routing", "MPI", count, count, times, baseline, workers=ranks)
                for rank, (queries_done, compute_ms) in enumerate(zip(times["rank_requests"], times["rank_compute_ms"])):
                    ranks_detail.append({"workload": count, "ranks": ranks, "rank": rank,
                                         "requests": queries_done, "last_trial_compute_ms": compute_ms})

    write_csv(output / "timing_trials.csv", raw, list(raw[0]))
    write_csv(output / "benchmark_summary.csv", summaries, list(summaries[0]))
    write_csv(output / "mpi_rank_load.csv", ranks_detail,
              ["workload", "ranks", "rank", "requests", "last_trial_compute_ms"])
    return summaries
