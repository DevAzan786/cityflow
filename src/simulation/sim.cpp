// Common project header containing shared graph structures, utilities and functions.
#include "../common/common.hpp"
#include <deque>
#include <numeric>
#include <utility>

// OpenMP header is included only when OpenMP is enabled during compilation.
#ifdef _OPENMP
#include <omp.h>
#endif

// Represents a vehicle travelling through the road network.
struct Vehicle {
    int depart = 0;                 // Simulation tick at which the vehicle should depart.
    std::vector<int> route;         // Sequence of road edges forming the vehicle's route.
    size_t leg = 0;                 // Current position in the route (current route edge index).
    int cell = -1;                  // Current position inside the road. -1 means not currently on a road.
    bool finished = false;          // Indicates whether the vehicle has completed its journey.
};

// Represents a traffic signal plan at an intersection.
struct Plan {
    int cycle = 0, green = 0, offset = 0;
    // cycle: total duration of one traffic signal cycle.
    // green: duration of the green phase.
    // offset: shifts the starting position of the signal cycle.

    // Checks whether a particular traffic signal phase is allowed at a given tick.
    bool allows(int tick, int phase) const {
        // cycle == 0 means no signal restriction.
        // (tick + offset) % cycle calculates the current position in the signal cycle.
        // The comparison checks whether the current position is inside the green duration.
        // phase == 0 represents the green phase.
        return cycle == 0 || (((tick + offset) % cycle < green) == (phase == 0));
    }
};

// Main class responsible for simulating vehicle movement and traffic conditions.
class Simulation {

    // Road network graph containing nodes and edges.
    Graph graph;

    // Current vehicle positions on every road.
    // Each inner vector represents the cells of one road.
    // -1 indicates an empty cell.
    std::vector<std::vector<int>> occupied;

    // Temporary road occupancy for the next simulation tick.
    std::vector<std::vector<int>> next_occupied;

    // exits: vehicles currently at the end of each road.
    // queued: number of vehicles waiting on each road.
    // closed: indicates whether a road is closed.
    // departure_order: vehicle IDs sorted by departure time.
    // entries: number of vehicles entering each road.
    std::vector<int> exits, queued, closed, departure_order, entries;

    // Traffic signal plans for graph nodes/intersections.
    std::vector<Plan> plans;

    // Stores all vehicles participating in the simulation.
    std::vector<Vehicle> vehicles;

    // Stores vehicles waiting to enter each road.
    // deque allows efficient insertion at the back and removal from the front.
    std::vector<std::deque<int>> pending;

    // Points to the next vehicle in departure_order that has not yet been released.
    size_t release_cursor = 0;

    // Simulation counters:
    // tick: current simulation time step.
    // admitted: vehicles that have entered the road network.
    // completed: vehicles that have completed their routes.
    // released: vehicles whose departure time has arrived.
    // pending_count: vehicles waiting to enter the road network.
    int tick = 0, admitted = 0, completed = 0, released = 0, pending_count = 0;

    // Performance and traffic statistics:
    // travel_ticks: total time spent travelling by completed vehicles.
    // stopped_ticks: total time vehicles spend stopped or waiting.
    // queue_ticks: total queued vehicle count accumulated over ticks.
    // updates: accumulated active vehicle updates.
    long long travel_ticks = 0, stopped_ticks = 0, queue_ticks = 0, updates = 0;

    // Total elapsed simulation execution time in milliseconds.
    double elapsed = 0;

    // Number of vehicles currently active inside the road network.
    int active = 0;

    // Calculates the proposed movement of vehicles on one road.
    // e is the index of the road edge being processed.
    void propose(int e) {

        // Reference to the next-tick occupancy of the current road.
        auto& next = next_occupied[e];

        // Reference to the current-tick occupancy of the current road.
        const auto& previous = occupied[e];

        // Initially mark every cell in the next state as empty (-1).
        std::fill(next.begin(), next.end(), -1);

        // Store the vehicle currently occupying the last cell of the road.
        // This vehicle may attempt to move to the next road.
        exits[e] = previous.back();

        // Reset the queue count for this road.
        queued[e] = 0;

        // Examine all cells except the last cell.
        // The last cell is handled separately as a possible exit.
        for (int cell = 0; cell + 1 < int(previous.size()); ++cell) {

            // Get the vehicle ID in the current cell.
            const int id = previous[cell];

            // Skip the cell if it is empty.
            if (id < 0) continue;

            // Check whether the next cell is empty.
            // If empty, the vehicle can advance one cell.
            const bool can_advance = previous[cell + 1] < 0;

            // Move the vehicle forward by one cell if possible.
            // Otherwise, keep it in its current cell.
            next[cell + int(can_advance)] = id;

            // Update the vehicle's current cell position.
            vehicles[id].cell = cell + int(can_advance);

            // Increase the queue count if the vehicle cannot advance.
            // A boolean value is converted to 0 or 1 when added.
            queued[e] += !can_advance;
        }

        // Preserve the vehicle at the last cell for exit processing.
        // If no vehicle is exiting, retain whatever is already in the last cell.
        next.back() = exits[e] >= 0 ? exits[e] : next.back();
    }

    // Processes vehicles attempting to leave their current roads.
    // It checks route completion, traffic signals, road closures and available space.
    void commit_exits() {

        // Get the total number of road edges.
        const int edge_count = int(graph.edges.size());

        // Visit every road edge.
        // (tick + i) % edge_count changes the starting position each tick,
        // helping distribute the order in which roads are processed.
        for (int i = 0; i < edge_count; ++i) {
            const int e = (tick + i) % edge_count;

            // Get the vehicle ID at the exit of this road.
            const int id = exits[e];

            // Skip the road if no vehicle is waiting at its exit.
            if (id < 0) continue;

            // Get a reference to the vehicle.
            auto& vehicle = vehicles[id];

            // Reference to the temporary occupancy of the current road.
            auto& source = next_occupied[e];

            // Get information about the current road edge.
            const auto& edge = graph.edges[e];

            // Check whether the vehicle is on the final edge of its route.
            if (vehicle.leg + 1 == vehicle.route.size()) {

                // Remove the vehicle from the last cell of its current road.
                source.back() = -1;

                // Mark the vehicle as finished.
                vehicle.finished = true;

                // -1 indicates that the vehicle is no longer occupying a road cell.
                vehicle.cell = -1;

                // Increase the completed vehicle counter.
                ++completed;

                // Decrease the number of active vehicles.
                --active;

                // Calculate and accumulate the vehicle's total travel time.
                // tick + 1 represents the completion time.
                travel_ticks += tick + 1 - vehicle.depart;

                // No further processing is required for this vehicle.
                continue;
            }

            // Get the next road edge in the vehicle's route.
            const int target = vehicle.route[vehicle.leg + 1];

            // Reference to the next-tick occupancy of the target road.
            auto& target_cells = next_occupied[target];

            // Check whether the vehicle is allowed to enter the next road.
            // 1. Traffic signal must allow the movement.
            // 2. Target road must not be closed.
            // 3. First cell in the current target occupancy must be empty.
            // 4. First cell in the next target occupancy must also be empty.
            if (!plans[edge.to].allows(tick, edge.phase) || closed[target] ||
                occupied[target][0] >= 0 || target_cells[0] >= 0) {

                // If movement is blocked, increase the queue count.
                ++queued[e];

                // Keep the vehicle on its current road.
                continue;
            }

            // Remove the vehicle from the last cell of its current road.
            source.back() = -1;

            // Place the vehicle in the first cell of the target road.
            target_cells[0] = id;

            // Record an entry into the target road.
            ++entries[target];

            // Move the vehicle to the next edge in its route.
            ++vehicle.leg;

            // Update its position to the first cell of the new road.
            vehicle.cell = 0;
        }
    }

    // Releases vehicles whose scheduled departure time has arrived.
    // It also admits waiting vehicles into the road network when space is available.
    void release() {

        // Process vehicles in their sorted departure order.
        while (release_cursor < departure_order.size()) {

            // Get the ID of the next vehicle.
            const int id = departure_order[release_cursor];

            // Stop if this vehicle's departure time is still in the future.
            if (vehicles[id].depart > tick) break;

            // Add the vehicle to the waiting queue of its first road.
            pending[vehicles[id].route.front()].push_back(id);

            // Increase the number of vehicles waiting to enter the network.
            ++pending_count;

            // Increase the number of released vehicles.
            ++released;

            // Move to the next vehicle in departure_order.
            ++release_cursor;
        }

        // Check the waiting queue of every road.
        for (int e = 0; e < int(pending.size()); ++e) {

            // Reference to the waiting queue for the current road.
            auto& waiting = pending[e];

            // Skip if:
            // The queue is empty.
            // The road is closed.
            // The first cell of the next road state is already occupied.
            if (waiting.empty() || closed[e] || next_occupied[e][0] >= 0) continue;

            // Get the first waiting vehicle.
            // This follows FIFO (First In, First Out) queue order.
            const int id = waiting.front();

            // Remove the vehicle from the waiting queue.
            waiting.pop_front();

            // Decrease the total pending vehicle count.
            --pending_count;

            // Set the vehicle's position to the first cell of the road.
            vehicles[id].cell = 0;

            // Place the vehicle in the first cell of the road.
            next_occupied[e][0] = id;

            // Record a new road entry.
            ++entries[e];

            // Increase the admitted vehicle count.
            ++admitted;

            // Increase the active vehicle count.
            ++active;
        }
    }

    // Performs one complete simulation time step.
    void step() {

        // Get the total number of road edges.
        const int edge_count = int(graph.edges.size());

        // Add the current number of active vehicles to the update counter.
        updates += active;

        // Enable OpenMP parallel execution when compiled with OpenMP.
        #ifdef _OPENMP

        // Parallelize the loop over road edges.
        // schedule(runtime) means the scheduling policy is selected at runtime.
        #pragma omp parallel for schedule(runtime)

        #endif

        // Each iteration proposes movement for one road edge.
        // Different edges can be processed by different OpenMP threads.
        for (int edge = 0; edge < edge_count; ++edge) propose(edge);

        // Process vehicles attempting to leave their current roads.
        // This is performed after the parallel proposal stage.
        commit_exits();

        // Release scheduled vehicles and admit waiting vehicles.
        release();

        // Variable for storing the total number of queued vehicles across roads.
        int waiting = 0;

        // Enable OpenMP parallel execution when available.
        #ifdef _OPENMP

        // Parallelize the queue-counting loop.
        // schedule(static) assigns iterations to threads in fixed chunks.
        // reduction(+:waiting) safely combines each thread's waiting value
        // into the final waiting total using addition.
        #pragma omp parallel for schedule(static) reduction(+:waiting)

        #endif

        // Add the queue count of every road.
        for (int edge = 0; edge < edge_count; ++edge) waiting += queued[edge];

        // Accumulate the total queue count for this tick.
        queue_ticks += waiting;

        // Accumulate stopped time from road queues and vehicles waiting for admission.
        stopped_ticks += waiting + pending_count;

        // Swap current and next occupancy states.
        // The newly calculated state becomes the current state for the next tick.
        occupied.swap(next_occupied);

        // Advance the simulation clock by one tick.
        ++tick;
    }

public:

    // Constructor: initializes the simulation using the supplied road network.
    explicit Simulation(Graph input) : graph(std::move(input)) {

        // Create the occupancy array for every road.
        // edge.slots determines the number of cells available on that road.
        // Every cell initially contains -1, meaning empty.
        for (const Edge& edge : graph.edges) occupied.emplace_back(edge.slots, -1);

        // Initialize next-tick occupancy using the current empty occupancy.
        next_occupied = occupied;

        // Allocate one entry for each road in the following arrays.
        exits.resize(occupied.size());
        queued.resize(occupied.size());
        closed.resize(occupied.size());
        entries.resize(occupied.size());

        // Create one waiting queue for every road.
        pending.resize(occupied.size());

        // Create one traffic signal plan for every graph node.
        plans.resize(graph.nodes);
    }

    // Adds a vehicle to the simulation.
    // depart is its departure tick, and path contains its route.
    void add(int depart, std::vector<int> path) {

        // Vehicles can only be added before the simulation starts.
        // Departure time must be non-negative.
        // The route must be valid according to the graph.
        require(tick == 0 && depart >= 0 && valid_route(graph, path), "Invalid vehicle");

        // Create a new vehicle object.
        Vehicle vehicle;

        // Set its scheduled departure time.
        vehicle.depart = depart;

        // Assign its route.
        // std::move transfers the path instead of copying its contents.
        vehicle.route = std::move(path);

        // Add the vehicle to the vehicle collection.
        vehicles.push_back(std::move(vehicle));
    }

    // Sets the traffic signal plan for a particular intersection/node.
    void set_plan(int node, int cycle, int green, int offset) {

        // Validate the signal settings:
        // Node must be within the graph.
        // Cycle must be at least 2.
        // Green duration must be greater than 0 and smaller than the cycle.
        // Offset must be between 0 and cycle - 1.
        require(node >= 0 && node < graph.nodes && cycle >= 2 && green > 0 && green < cycle &&
                offset >= 0 && offset < cycle, "Invalid signal plan");

        // Assign the new signal plan to the selected node.
        plans[node] = {cycle, green, offset};
    }

    // Changes the closure status of a particular road.
    void set_closed(int edge, int state) {

        // Validate the road index and closure state.
        // state = 0 means open.
        // state = 1 means closed.
        require(edge >= 0 && edge < int(closed.size()) && (state == 0 || state == 1),
                "Invalid closure");

        // Update the closure status of the selected road.
        closed[edge] = state;
    }

    // Changes the route of an existing vehicle.
    void reroute(int id, std::vector<int> path) {

        // Validate the vehicle ID and the new route.
        require(id >= 0 && id < int(vehicles.size()) && valid_route(graph, path), "Invalid reroute");

        // Get a reference to the selected vehicle.
        auto& vehicle = vehicles[id];

        // A reroute is not allowed for a finished vehicle.
        // The new route must start at the vehicle's current route edge.
        // The final destination must remain unchanged.
        require(!vehicle.finished && path.front() == vehicle.route[vehicle.leg] &&
                path.back() == vehicle.route.back(), "Reroute changed its anchors");

        // Replace the vehicle's route with the new route.
        vehicle.route = std::move(path);

        // The new route starts from the vehicle's current position,
        // so its route index is reset to 0.
        vehicle.leg = 0;
    }

    // Prints the current simulation statistics in JSON format.
    // trace controls whether individual vehicle information is included.
    void snapshot(bool trace) const {

        // Print the main simulation statistics.
        std::cout << "{\"tick\":" << tick << ",\"admitted\":" << admitted
                  << ",\"active\":" << active << ",\"released\":" << released
                  << ",\"pending\":" << pending_count << ",\"completed\":" << completed
                  << ",\"updates\":" << updates << ",\"stopped_ticks\":" << stopped_ticks
                  << ",\"queue_ticks\":" << queue_ticks << ",\"travel_ticks\":" << travel_ticks
                  << ",\"queues\":";

        // Print the queue count for each road.
        write_array(std::cout, queued);

        // Stores the number of occupied cells on each road.
        std::vector<int> load;

        // Calculate the load of every road.
        for (const auto& road : occupied) {

            // road.size() gives the total cells.
            // std::count counts the empty cells (-1).
            // Subtracting empty cells gives the number of occupied cells.
            load.push_back(int(road.size()) - int(std::count(road.begin(), road.end(), -1)));
        }

        // Print road occupancy/load information.
        std::cout << ",\"load\":";
        write_array(std::cout, load);

        // Print the number of entries into each road.
        std::cout << ",\"entries\":";
        write_array(std::cout, entries);

        // Include individual vehicle details only when trace is true.
        if (trace) {

            // Start the vehicles JSON array.
            std::cout << ",\"vehicles\":[";

            // Used to control commas between vehicle entries.
            bool first = true;

            // Visit every vehicle.
            for (size_t id = 0; id < vehicles.size(); ++id) {

                // Get the current vehicle.
                const auto& v = vehicles[id];

                // Skip vehicles that are not currently occupying a road.
                if (v.cell < 0) continue;

                // Print a comma before every vehicle except the first one.
                if (!first) std::cout << ',';

                // Mark that at least one vehicle has been printed.
                first = false;

                // Print vehicle information:
                // id, current road edge, cell position, final destination, route index.
                std::cout << '[' << id << ',' << v.route[v.leg] << ',' << v.cell << ','
                          << v.route.back() << ',' << v.leg << ']';
            }

            // Close the vehicles array.
            std::cout << ']';
        }

        // Close the JSON object and print a newline.
        std::cout << "}\n";
    }

    // Runs the simulation for a specified number of steps.
    // stride controls how frequently intermediate snapshots are printed.
    void run(int steps, int stride) {

        // Number of steps must be positive.
        // Stride cannot be negative.
        require(steps > 0 && stride >= 0, "Invalid run duration");

        // Perform departure-order initialization only when the simulation starts.
        if (tick == 0) {

            // Allocate one ID entry for every vehicle.
            departure_order.resize(vehicles.size());

            // Fill the vector with sequential vehicle IDs: 0, 1, 2, ...
            std::iota(departure_order.begin(), departure_order.end(), 0);

            // Sort vehicle IDs according to their departure times.
            // stable_sort preserves the original order when departure times are equal.
            std::stable_sort(departure_order.begin(), departure_order.end(), [this](int a, int b) {

                // Compare the departure times of two vehicles.
                return vehicles[a].depart < vehicles[b].depart;
            });
        }

        // Start measuring simulation execution time.
        auto start = Clock::now();

        // Execute the requested number of simulation steps.
        for (int i = 0; i < steps; ++i) {

            // Perform one simulation tick.
            step();

            // If stride is non-zero and the current tick is divisible by stride,
            // print an intermediate snapshot.
            if (stride && tick % stride == 0) {

                // Add the elapsed time since the previous timing start.
                elapsed += milliseconds(start);

                // Print a snapshot with individual vehicle information.
                snapshot(true);

                // Reset the timer for the next measurement interval.
                start = Clock::now();
            }
        }

        // Add the remaining execution time.
        elapsed += milliseconds(start);

        // Print the total simulation execution time in milliseconds.
        // setprecision(12) prints floating-point values with 12 digits of precision.
        std::cout << "{\"run_ms\":" << std::setprecision(12) << elapsed << "}\n";
    }
};

// Reads a vehicle route from standard input.
std::vector<int> read_path() {

    // Stores the number of edges in the route.
    int length = 0;

    // Read and validate the route length.
    // It must be greater than zero.
    require(bool(std::cin >> length) && length > 0, "Invalid path length");

    // Create a vector containing the specified number of road edges.
    std::vector<int> path(length);

    // Read every edge index in the route.
    for (int& edge : path) require(bool(std::cin >> edge), "Incomplete path");

    // Return the completed route.
    return path;
}

// Main function: configures OpenMP, initializes the simulation,
// reads commands and executes the requested operations.
int main(int argc, char** argv) {
    try {

        // Expected arguments:
        // 1. Executable name.
        // 2. Graph file.
        // 3. Number of OpenMP threads.
        // 4. Scheduling method: static or dynamic.
        require(argc == 4, "Usage: sim graph threads static|dynamic");

        // Disable synchronization between C++ streams and C standard I/O.
        // This can improve input/output performance.
        std::ios::sync_with_stdio(false);

        // Read the requested number of OpenMP threads.
        const int threads = std::stoi(argv[2]);

        // Read the selected scheduling method.
        const std::string schedule = argv[3];

        // Validate the thread count and scheduling method.
        require(threads > 0 && (schedule == "static" || schedule == "dynamic"), "Invalid worker settings");

        // Configure OpenMP only when it is enabled during compilation.
        #ifdef _OPENMP

        // Disable OpenMP's automatic adjustment of the number of threads.
        // The program will use the explicitly requested thread count.
        omp_set_dynamic(0);

        // Set the number of OpenMP threads.
        omp_set_num_threads(threads);

        // Select static scheduling with chunk size 0.
        // The iterations are divided into approximately equal fixed portions.
        if (schedule == "static") omp_set_schedule(omp_sched_static, 0);

        // Otherwise select dynamic scheduling with a chunk size of 4.
        // Threads request another group of 4 iterations when they finish their current work.
        else omp_set_schedule(omp_sched_dynamic, 4);

        #endif

        // Open the road network graph file.
        std::ifstream graph(argv[1]);

        // Read the graph and initialize the simulation object.
        Simulation simulation(read_graph(graph));

        // Stores the next command read from standard input.
        std::string command;

        // Continue reading and processing commands until input ends or "end" is received.
        while (std::cin >> command) {

            // Temporary integer variables used to read command arguments.
            int a = 0, b = 0, c = 0, d = 0;

            // Add a vehicle to the simulation.
            if (command == "add") {

                // Read the vehicle's departure time.
                require(bool(std::cin >> a), "Invalid departure");

                // Read its route and add the vehicle.
                simulation.add(a, read_path());

            // Configure a traffic signal plan.
            } else if (command == "plan") {

                // Read node, cycle, green duration and offset.
                require(bool(std::cin >> a >> b >> c >> d), "Invalid plan command");

                // Apply the signal plan.
                simulation.set_plan(a, b, c, d);

            // Change the closure status of a road.
            } else if (command == "close") {

                // Read the road edge index and closure state.
                require(bool(std::cin >> a >> b), "Invalid close command");

                // Apply the road closure setting.
                simulation.set_closed(a, b);

            // Change a vehicle's route.
            } else if (command == "route") {

                // Read the vehicle ID.
                require(bool(std::cin >> a), "Invalid route command");

                // Read the new route and reroute the vehicle.
                simulation.reroute(a, read_path());

            // Run the simulation.
            } else if (command == "run") {

                // Read the number of simulation steps and snapshot stride.
                require(bool(std::cin >> a >> b), "Invalid run command");

                // Execute the simulation.
                simulation.run(a, b);

            // Run a performance benchmark.
            } else if (command == "bench") {

                // Read the number of simulation steps and benchmark repetitions.
                // The number of repetitions must be greater than zero.
                require(bool(std::cin >> a >> b) && b > 0, "Invalid benchmark command");

                // Execute b + 1 trials.
                // The first trial is used as a warm-up.
                for (int trial = 0; trial <= b; ++trial) {

                    // Create a fresh copy of the simulation for an independent trial.
                    auto fresh = simulation;

                    // Run the copied simulation for a steps.
                    // Stride 0 disables intermediate snapshots.
                    fresh.run(a, 0);

                    // On the final trial, print the final simulation snapshot.
                    if (trial == b) fresh.snapshot(true);
                }

            // Print the current simulation state.
            } else if (command == "snapshot") {

                // Read the trace setting.
                require(bool(std::cin >> a), "Invalid snapshot command");

                // Non-zero enables individual vehicle details.
                // Zero prints only the general simulation statistics.
                simulation.snapshot(a != 0);

            // Stop processing commands.
            } else if (command == "end") {

                break;

            // Handle an unrecognized command.
            } else {

                throw std::runtime_error("Unknown simulation command");
            }

            // Flush standard output after processing each command.
            std::cout.flush();
        }

    } catch (const std::exception& error) {

        // Display the error message if an exception occurs.
        std::cerr << error.what() << '\n';

        return 1;
    }
}