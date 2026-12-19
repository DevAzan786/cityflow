#include "../common/common.hpp"
#include <deque>
#include <numeric>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

struct Vehicle {
    int depart = 0;
    std::vector<int> route;
    size_t leg = 0;
    int cell = -1;
    bool finished = false;
};

struct Plan {
    int cycle = 0, green = 0, offset = 0;
    bool allows(int tick, int phase) const {
        return cycle == 0 || (((tick + offset) % cycle < green) == (phase == 0));
    }
};

class Simulation {
    Graph graph;
    std::vector<std::vector<int>> occupied;
    std::vector<std::vector<int>> next_occupied;
    std::vector<int> exits, queued, closed, departure_order, entries;
    std::vector<Plan> plans;
    std::vector<Vehicle> vehicles;
    std::vector<std::deque<int>> pending;
    size_t release_cursor = 0;
    int tick = 0, admitted = 0, completed = 0, released = 0, pending_count = 0;
    long long travel_ticks = 0, stopped_ticks = 0, queue_ticks = 0, updates = 0;
    double elapsed = 0;
    int active = 0;

    void propose(int e) {
        auto& next = next_occupied[e];
        const auto& previous = occupied[e];
        std::fill(next.begin(), next.end(), -1);
        exits[e] = previous.back();
        queued[e] = 0;
        for (int cell = 0; cell + 1 < int(previous.size()); ++cell) {
            const int id = previous[cell];
            if (id < 0) continue;
            const bool can_advance = previous[cell + 1] < 0;
            next[cell + int(can_advance)] = id;
            vehicles[id].cell = cell + int(can_advance);
            queued[e] += !can_advance;
        }
        next.back() = exits[e] >= 0 ? exits[e] : next.back();
    }

    void commit_exits() {
        const int edge_count = int(graph.edges.size());
        for (int i = 0; i < edge_count; ++i) {
            const int e = (tick + i) % edge_count;
            const int id = exits[e];
            if (id < 0) continue;
            auto& vehicle = vehicles[id];
            auto& source = next_occupied[e];
            const auto& edge = graph.edges[e];
            if (vehicle.leg + 1 == vehicle.route.size()) {
                source.back() = -1;
                vehicle.finished = true;
                vehicle.cell = -1;
                ++completed;
                --active;
                travel_ticks += tick + 1 - vehicle.depart;
                continue;
            }
            const int target = vehicle.route[vehicle.leg + 1];
            auto& target_cells = next_occupied[target];
            if (!plans[edge.to].allows(tick, edge.phase) || closed[target] ||
                occupied[target][0] >= 0 || target_cells[0] >= 0) {
                ++queued[e];
                continue;
            }
            source.back() = -1;
            target_cells[0] = id;
            ++entries[target];
            ++vehicle.leg;
            vehicle.cell = 0;
        }
    }

    void release() {
        while (release_cursor < departure_order.size()) {
            const int id = departure_order[release_cursor];
            if (vehicles[id].depart > tick) break;
            pending[vehicles[id].route.front()].push_back(id);
            ++pending_count;
            ++released;
            ++release_cursor;
        }
        for (int e = 0; e < int(pending.size()); ++e) {
            auto& waiting = pending[e];
            if (waiting.empty() || closed[e] || next_occupied[e][0] >= 0) continue;
            const int id = waiting.front();
            waiting.pop_front();
            --pending_count;
            vehicles[id].cell = 0;
            next_occupied[e][0] = id;
            ++entries[e];
            ++admitted;
            ++active;
        }
    }

    void step() {
        const int edge_count = int(graph.edges.size());
        updates += active;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(runtime)
        #endif
        for (int edge = 0; edge < edge_count; ++edge) propose(edge);
        commit_exits();
        release();
        int waiting = 0;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:waiting)
        #endif
        for (int edge = 0; edge < edge_count; ++edge) waiting += queued[edge];
        queue_ticks += waiting;
        stopped_ticks += waiting + pending_count;
        occupied.swap(next_occupied);
        ++tick;
    }

public:
    explicit Simulation(Graph input) : graph(std::move(input)) {
        for (const Edge& edge : graph.edges) occupied.emplace_back(edge.slots, -1);
        next_occupied = occupied;
        exits.resize(occupied.size());
        queued.resize(occupied.size());
        closed.resize(occupied.size());
        entries.resize(occupied.size());
        pending.resize(occupied.size());
        plans.resize(graph.nodes);
    }

    void add(int depart, std::vector<int> path) {
        require(tick == 0 && depart >= 0 && valid_route(graph, path), "Invalid vehicle");
        Vehicle vehicle;
        vehicle.depart = depart;
        vehicle.route = std::move(path);
        vehicles.push_back(std::move(vehicle));
    }

    void set_plan(int node, int cycle, int green, int offset) {
        require(node >= 0 && node < graph.nodes && cycle >= 2 && green > 0 && green < cycle &&
                offset >= 0 && offset < cycle, "Invalid signal plan");
        plans[node] = {cycle, green, offset};
    }

    void set_closed(int edge, int state) {
        require(edge >= 0 && edge < int(closed.size()) && (state == 0 || state == 1),
                "Invalid closure");
        closed[edge] = state;
    }

    void reroute(int id, std::vector<int> path) {
        require(id >= 0 && id < int(vehicles.size()) && valid_route(graph, path), "Invalid reroute");
        auto& vehicle = vehicles[id];
        require(!vehicle.finished && path.front() == vehicle.route[vehicle.leg] &&
                path.back() == vehicle.route.back(), "Reroute changed its anchors");
        vehicle.route = std::move(path);
        vehicle.leg = 0;
    }

    void snapshot(bool trace) const {
        std::cout << "{\"tick\":" << tick << ",\"admitted\":" << admitted
                  << ",\"active\":" << active << ",\"released\":" << released
                  << ",\"pending\":" << pending_count << ",\"completed\":" << completed
                  << ",\"updates\":" << updates << ",\"stopped_ticks\":" << stopped_ticks
                  << ",\"queue_ticks\":" << queue_ticks << ",\"travel_ticks\":" << travel_ticks
                  << ",\"queues\":";
        write_array(std::cout, queued);
        std::vector<int> load;
        for (const auto& road : occupied) {
            load.push_back(int(road.size()) - int(std::count(road.begin(), road.end(), -1)));
        }
        std::cout << ",\"load\":";
        write_array(std::cout, load);
        std::cout << ",\"entries\":";
        write_array(std::cout, entries);
        if (trace) {
            std::cout << ",\"vehicles\":[";
            bool first = true;
            for (size_t id = 0; id < vehicles.size(); ++id) {
                const auto& v = vehicles[id];
                if (v.cell < 0) continue;
                if (!first) std::cout << ',';
                first = false;
                std::cout << '[' << id << ',' << v.route[v.leg] << ',' << v.cell << ','
                          << v.route.back() << ',' << v.leg << ']';
            }
            std::cout << ']';
        }
        std::cout << "}\n";
    }

    void run(int steps, int stride) {
        require(steps > 0 && stride >= 0, "Invalid run duration");
        if (tick == 0) {
            departure_order.resize(vehicles.size());
            std::iota(departure_order.begin(), departure_order.end(), 0);
            std::stable_sort(departure_order.begin(), departure_order.end(), [this](int a, int b) {
                return vehicles[a].depart < vehicles[b].depart;
            });
        }
        auto start = Clock::now();
        for (int i = 0; i < steps; ++i) {
            step();
            if (stride && tick % stride == 0) {
                elapsed += milliseconds(start);
                snapshot(true);
                start = Clock::now();
            }
        }
        elapsed += milliseconds(start);
        std::cout << "{\"run_ms\":" << std::setprecision(12) << elapsed << "}\n";
    }
};

std::vector<int> read_path() {
    int length = 0;
    require(bool(std::cin >> length) && length > 0, "Invalid path length");
    std::vector<int> path(length);
    for (int& edge : path) require(bool(std::cin >> edge), "Incomplete path");
    return path;
}

int main(int argc, char** argv) {
    try {
        require(argc == 4, "Usage: sim graph threads static|dynamic");
        std::ios::sync_with_stdio(false);
        const int threads = std::stoi(argv[2]);
        const std::string schedule = argv[3];
        require(threads > 0 && (schedule == "static" || schedule == "dynamic"), "Invalid worker settings");
        #ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        if (schedule == "static") omp_set_schedule(omp_sched_static, 0);
        else omp_set_schedule(omp_sched_dynamic, 4);
        #endif
        std::ifstream graph(argv[1]);
        Simulation simulation(read_graph(graph));
        std::string command;
        while (std::cin >> command) {
            int a = 0, b = 0, c = 0, d = 0;
            if (command == "add") {
                require(bool(std::cin >> a), "Invalid departure");
                simulation.add(a, read_path());
            } else if (command == "plan") {
                require(bool(std::cin >> a >> b >> c >> d), "Invalid plan command");
                simulation.set_plan(a, b, c, d);
            } else if (command == "close") {
                require(bool(std::cin >> a >> b), "Invalid close command");
                simulation.set_closed(a, b);
            } else if (command == "route") {
                require(bool(std::cin >> a), "Invalid route command");
                simulation.reroute(a, read_path());
            } else if (command == "run") {
                require(bool(std::cin >> a >> b), "Invalid run command");
                simulation.run(a, b);
            } else if (command == "bench") {
                require(bool(std::cin >> a >> b) && b > 0, "Invalid benchmark command");
                for (int trial = 0; trial <= b; ++trial) {
                    auto fresh = simulation;
                    fresh.run(a, 0);
                    if (trial == b) fresh.snapshot(true);
                }
            } else if (command == "snapshot") {
                require(bool(std::cin >> a), "Invalid snapshot command");
                simulation.snapshot(a != 0);
            } else if (command == "end") {
                break;
            } else {
                throw std::runtime_error("Unknown simulation command");
            }
            std::cout.flush();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
