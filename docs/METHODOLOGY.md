# Experiment methodology

## Graph and control

Each graph edge is a directed road with a record of the legal turns that follow it. The simulator uses fixed two-second steps. The number of occupancy cells on a road approximates its free-flow travel time in steps. At each step, a vehicle can advance by one cell. OpenMP proposes updates for each road in parallel. A deterministic serial pass resolves intersections and admissions, then a reduction counts stopped vehicles. The serial build uses the same functions and compiles without OpenMP.

Signalized junctions use two groups based on the approach direction, a 24-step cycle, and legal green durations of 6 to 18 steps per group. The computed plan forecast uses the most recent entry rate and current stalled vehicles for each group. One CUDA thread handles one candidate and its forecast. The selection minimizes waiting, then favors higher throughput and a smaller change from the current split. The active plan retains its cycle offset. Signal experiments compare multiple CUDA block sizes and contiguous versus strided indexing.

Routing uses Dijkstra over the road-to-road graph. Weights combine free-flow travel time, stopped vehicles and occupancy. MPI shares a graph and cost snapshot, scatters requests and gathers variable-length paths. The integrated demo reevaluates active vehicle paths at control boundaries and when closure status changes. It changes a blocked path when an alternative exists, or changes an open path when its estimated remaining cost falls by more than 15%. A vehicle already on a closing road may clear it. Newly entering the closed road is blocked.

## Evaluation

- The live demo runs the same demand for all strategies within each scenario. It uses a two-second time quantum, a 56-second regular control interval, and a 12-second periodic capture interval. It also captures control and closure boundaries.
- Simulation verification compares 70 full-state frames across the serial executable and both OpenMP schedules, checks that vehicle counts balance, and checks for cell collisions and entry onto a closed road.
- Routing verification independently computes minimum costs on a small fixture using a Bellman–Ford oracle. It checks legal turns, closed roads, unreachable destinations and a request whose destination is the current road.
- Signal verification checks hand-calculated cases and bit-exact CUDA parity. Queue arithmetic uses integers in hundredths of a vehicle.
- Every benchmark configuration has one warm-up run and five measured runs. The same workload, seed and output rules apply to the corresponding sequential and parallel engines. The workload columns represent vehicles, signal candidates, or route requests. The throughput denominator uses active vehicle updates, candidates evaluated, or completed routing requests.
- Speedup is sequential median milliseconds divided by parallel median milliseconds. OpenMP or MPI efficiency divides speedup by the worker count. Runtime excludes file parsing, visualization, and process startup. CUDA total includes transfers and host synchronization. MPI batch time includes scatter, computation, synchronization and gather. Graph and cost broadcast time is separate.
- Mean wait divides road-stopped and pre-admission waiting time by released vehicles. Mean completed travel time includes time from each completed trip's scheduled departure to its completion. Mean stopped vehicles counts those unable to advance on any road, averaged over steps. Report travel times alongside completed trip counts.

The network contains actual road geometry and generated trips. The simulation approximates road capacity with a single occupancy stream and represents signal control with two phases. It supports comparative experiments under those assumptions. MPI measurements describe local process scaling on the recorded host. The notebook exports numeric results from the active run.
