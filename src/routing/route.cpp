#include "../common/common.hpp"
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <utility>

// MPI library is included only when the CITYFLOW_MPI macro is defined.
// This allows the same source file to compile as both sequential and MPI versions.
#ifdef CITYFLOW_MPI
#include <mpi.h>
#endif

using Integer = long long;

// Stores one routing request.
// start: starting road/edge.
// goal: destination road/edge.
// already_on_start: 1 if the vehicle is already on the starting road, otherwise 0.
struct Request {
    int start, goal, already_on_start;
};

// Dijkstra's shortest path algorithm.
// It finds the minimum-cost route from the starting edge to the goal edge.
std::vector<Integer> shortest_path(const Graph& graph, const std::vector<int>& costs, Request query) {

    // A negative cost (-1) means the starting road is closed.
    // A vehicle already on that road is allowed to continue.
    if (costs[query.start] < 0 && !query.already_on_start) return {-1, 0};

    // Represents infinity, used as the initial distance to every edge.
    const auto infinity = std::numeric_limits<Integer>::max();

    // Stores the minimum known distance from the starting edge to each edge.
    std::vector<Integer> distance(graph.edges.size(), infinity);

    // Stores the previous edge in the shortest path.
    // -1 means no previous edge has been assigned.
    std::vector<int> previous(graph.edges.size(), -1);

    // Each priority queue entry contains:
    // first = current distance, second = edge index.
    using Entry = std::pair<Integer, int>;

    // Min-priority queue: the edge with the smallest distance is processed first.
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;

    // Initial distance is zero if the vehicle is already on the starting road.
    // Otherwise, the starting road's cost is included.
    distance[query.start] = query.already_on_start ? 0 : costs[query.start];

    // Insert the starting edge into the priority queue.
    open.emplace(distance[query.start], query.start);

    // Continue until there are no more edges to process.
    while (!open.empty()) {

        // Get the edge with the smallest currently stored distance.
        const auto item = open.top();
        open.pop();

        // Extract the current edge index.
        const int from = item.second;

        // Ignore outdated queue entries.
        // A shorter distance may have been found after this entry was inserted.
        if (item.first != distance[from]) continue;

        // If the destination is reached, reconstruct the shortest path.
        if (from == query.goal) {
            std::vector<int> path;

            // Follow previous edges backwards until the starting edge is reached.
            for (int e = from; e >= 0; e = previous[e]) path.push_back(e);

            // Store the total route cost and the number of edges in the route.
            std::vector<Integer> result{item.first, Integer(path.size())};

            // Add the route in forward order, from start to destination.
            result.insert(result.end(), path.rbegin(), path.rend());

            // Return the completed shortest route.
            return result;
        }

        // Explore all edges that can legally follow the current edge.
        for (int next : graph.edges[from].next) {

            // Skip closed roads. A negative cost represents a closed road.
            if (costs[next] < 0) continue;

            // Calculate the cost of reaching the next edge through the current edge.
            const Integer candidate = item.first + costs[next];

            // If the existing route is already cheaper or equal, skip this route.
            if (candidate >= distance[next]) continue;

            // Update the shortest known distance to the next edge.
            distance[next] = candidate;

            // Remember the current edge as the predecessor of the next edge.
            previous[next] = from;

            // Insert the updated distance into the priority queue.
            open.emplace(candidate, next);
        }
    }

    // Return -1 if no valid route to the destination exists.
    return {-1, 0};
}

// Stores all information required to process a batch of routing requests.
struct Batch {
    Graph graph;                     // Road network graph.
    std::vector<int> costs, requests; // Road costs and routing request data.
};

// Reads the road network and routing requests from input files.
Batch read_batch(const std::string& network, const std::string& input_path) {

    // Create a string stream from the network data.
    std::istringstream graph_stream(network);

    Batch batch;

    // Build the graph from the network data.
    batch.graph = read_graph(graph_stream);

    // Open the file containing road costs and routing requests.
    std::ifstream input(input_path);

    // Get the total number of edges in the graph.
    const int edges = int(batch.graph.edges.size());

    // Allocate space for the cost of every edge.
    batch.costs.resize(edges);

    // Read and validate the cost of each edge.
    // A cost must be -1 (closed road) or greater than zero.
    for (int& cost : batch.costs) {
        require(bool(input >> cost) && (cost == -1 || cost > 0), "Invalid route cost");
    }

    // Read the total number of routing requests.
    int count = 0;

    // Validate that the request count is between 0 and 1,000,000.
    require(bool(input >> count) && count >= 0 && count <= 1000000, "Invalid query count");

    // Read every routing request.
    for (int i = 0; i < count; ++i) {

        // Create an empty request.
        Request query{};

        // Read and validate the starting edge, destination edge and vehicle status.
        require(bool(input >> query.start >> query.goal >> query.already_on_start) &&
                query.start >= 0 && query.start < edges && query.goal >= 0 && query.goal < edges &&
                (query.already_on_start == 0 || query.already_on_start == 1), "Invalid route query");

        // Store each request as three consecutive integers.
        batch.requests.insert(batch.requests.end(), {query.start, query.goal, query.already_on_start});
    }

    // Return the completed batch.
    return batch;
}

// Processes multiple routing requests and combines their results.
std::vector<Integer> solve(const Graph& graph, const std::vector<int>& costs,
                           const std::vector<int>& requests) {

    // Stores the results of all routing requests.
    std::vector<Integer> results;

    // Each request contains exactly 3 integers:
    // start edge, goal edge and already_on_start status.
    // Therefore, the loop increases by 3.
    for (size_t i = 0; i < requests.size(); i += 3) {

        // Calculate the shortest path for the current request.
        const auto route = shortest_path(graph, costs, {requests[i], requests[i + 1], requests[i + 2]});

        // Append the current route result to the combined results.
        results.insert(results.end(), route.begin(), route.end());
    }

    // Return the results for all requests.
    return results;
}

// Prints routing benchmark results in JSON format.
void print_results(const std::vector<double>& totals, const std::vector<double>& communication,
                   const std::vector<double>& setup, const std::vector<double>& compute,
                   const std::vector<int>& counts, const std::vector<Integer>& result) {

    // Set floating-point output precision to 12 digits.
    std::cout << std::setprecision(12) << "{\"total_ms\":";

    // Total execution time in milliseconds.
    write_array(std::cout, totals);

    // Time spent on communication in milliseconds.
    std::cout << ",\"communication_ms\":";
    write_array(std::cout, communication);

    // Time spent broadcasting the initial graph and road costs.
    std::cout << ",\"snapshot_broadcast_ms\":";
    write_array(std::cout, setup);

    // Computation time recorded for each MPI rank.
    std::cout << ",\"rank_compute_ms\":";
    write_array(std::cout, compute);

    // Number of routing requests assigned to each MPI rank.
    std::cout << ",\"rank_requests\":";
    write_array(std::cout, counts);

    // Combined route results.
    std::cout << ",\"packed_routes\":";
    write_array(std::cout, result);

    // Finish the JSON output with a newline.
    std::cout << "}\n";
}

// Loads the complete road network file into a string.
std::string load_network(const char* path) {

    // Open the network file in binary mode.
    std::ifstream input(path, std::ios::binary);

    // Stop execution if the graph file cannot be opened.
    require(bool(input), "Unable to open graph");

    // Create a string stream to store the file contents.
    std::ostringstream contents;

    // Copy the complete file contents into the string stream.
    contents << input.rdbuf();

    // Return the network data as a string.
    return contents.str();
}

// The following functions are compiled only for the MPI version.
#ifdef CITYFLOW_MPI

// Calculates displacement/starting offsets for variable-sized MPI data.
// Each offset tells MPI where the data for a particular rank begins.
std::vector<int> displacements(const std::vector<int>& sizes) {

    // Create an offsets array initialized with zeros.
    std::vector<int> offsets(sizes.size(), 0);

    // Calculate each offset by adding the previous rank's data size.
    for (size_t i = 1; i < sizes.size(); ++i) offsets[i] = offsets[i - 1] + sizes[i - 1];

    return offsets;
}

// Main MPI routing function.
// rank identifies the current process, and ranks is the total number of processes.
void mpi_run(int argc, char** argv, int rank, int ranks) {

    // The program expects 4 command-line arguments:
    // executable name, graph file, batch file and repetition count.
    require(argc == 4, "Usage: route_mpi graph batch repetitions");

    // Convert the repetition argument from a string to an integer.
    const int repeats = std::stoi(argv[3]);

    // Repetition count must be greater than zero.
    require(repeats > 0, "Invalid repetition count");

    Batch batch;
    std::string network;

    // Rank 0 is the root process.
    // Only rank 0 initially loads the graph and routing requests.
    if (rank == 0) {
        network = load_network(argv[1]);
        batch = read_batch(network, argv[2]);
    }

    // Metadata contains three values:
    // 1. Network string size.
    // 2. Number of road costs.
    // 3. Number of routing requests.
    int metadata[3] = {int(network.size()), int(batch.costs.size()), int(batch.requests.size() / 3)};

    // Record the start time of the initial data broadcast.
    const auto setup_start = Clock::now();

    // Broadcast the 3 metadata values from root rank 0 to all MPI processes.
    MPI_Bcast(metadata, 3, MPI_INT, 0, MPI_COMM_WORLD);

    // Allocate the required network and road-cost storage on every process.
    network.resize(metadata[0]);
    batch.costs.resize(metadata[1]);

    // Broadcast the complete road network as characters.
    MPI_Bcast(&network[0], metadata[0], MPI_CHAR, 0, MPI_COMM_WORLD);

    // Broadcast the road costs as integers.
    MPI_Bcast(batch.costs.data(), metadata[1], MPI_INT, 0, MPI_COMM_WORLD);

    // Calculate the time taken for the initial broadcast.
    const double broadcast_ms = milliseconds(setup_start);

    // Variable to store the maximum broadcast time across all processes.
    double max_broadcast_ms = 0;

    // MPI_Reduce with MPI_MAX finds the largest broadcast time.
    // Only root rank 0 receives the final maximum value.
    MPI_Reduce(&broadcast_ms, &max_broadcast_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Non-root ranks reconstruct their graph using the received network data.
    if (rank != 0) {
        std::istringstream graph_stream(network);
        batch.graph = read_graph(graph_stream);
    }

    // counts stores the number of requests assigned to each rank.
    // triplets stores the number of integers assigned to each rank.
    std::vector<int> counts(ranks), triplets(ranks);

    // Divide requests among all MPI ranks.
    for (int i = 0; i < ranks; ++i) {

        // Integer division distributes requests as evenly as possible.
        // The remainder is distributed one extra request at a time to early ranks.
        counts[i] = metadata[2] / ranks + int(i < metadata[2] % ranks);

        // Each request contains 3 integers, so multiply request count by 3.
        triplets[i] = 3 * counts[i];
    }

    // Calculate the starting offset for each rank's request data.
    const auto offsets = displacements(triplets);

    // Allocate local request storage for the current rank.
    // result_lengths will store the size of each rank's calculated results.
    std::vector<int> local(triplets[rank]), result_lengths(ranks);

    // Stores the combined route results on the root process.
    std::vector<Integer> results;

    // Stores timing information for the benchmark.
    std::vector<double> totals, communication, rank_compute(ranks);

    // Run the benchmark repeats plus one initial warm-up iteration.
    // i = 0 is the warm-up; measured results are saved when i > 0.
    for (int i = 0; i <= repeats; ++i) {

        // Synchronize all ranks before starting the current iteration.
        MPI_Barrier(MPI_COMM_WORLD);

        // Start measuring the iteration.
        const auto start = Clock::now();

        // Scatterv distributes different numbers of integers to different ranks.
        // Rank 0 sends the request data using triplets and offsets.
        // Each rank receives its assigned data into local.
        MPI_Scatterv(batch.requests.data(), triplets.data(), offsets.data(), MPI_INT,
                     local.data(), triplets[rank], MPI_INT, 0, MPI_COMM_WORLD);

        // Measure the time spent scattering the requests.
        const double scatter_ms = milliseconds(start);

        // Start measuring the local computation time.
        const auto compute_start = Clock::now();

        // Each rank independently calculates shortest paths for its assigned requests.
        const auto local_results = solve(batch.graph, batch.costs, local);

        // Record the local computation time.
        const double compute_ms = milliseconds(compute_start);

        // Isolate gather work from waiting for a slower rank to finish Dijkstra.
        MPI_Barrier(MPI_COMM_WORLD);

        // Start measuring the gathering operation.
        const auto gather_start = Clock::now();

        // Calculate the number of result integers produced by this rank.
        int result_length = int(local_results.size());

        // Gather the result lengths from all ranks at root rank 0.
        MPI_Gather(&result_length, 1, MPI_INT, result_lengths.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

        // Calculate the starting offset for each rank's result data.
        const auto result_offsets = displacements(result_lengths);

        // Root allocates enough space to store all gathered route results.
        if (rank == 0) results.resize(result_offsets.back() + result_lengths.back());

        // Gatherv collects variable-sized route results from all ranks.
        // MPI_LONG_LONG_INT specifies the data type of the route result integers.
        MPI_Gatherv(local_results.data(), result_length, MPI_LONG_LONG_INT, results.data(),
                    result_lengths.data(), result_offsets.data(), MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD);

        // Communication time includes scattering and gathering operations.
        const double comm_ms = scatter_ms + milliseconds(gather_start);

        // Calculate the total time for the iteration.
        const double total_ms = milliseconds(start);

        // Store total and communication times in a two-element array.
        double metrics[2] = {total_ms, comm_ms}, maximum[2] = {0, 0};

        // Find the maximum total and communication times across all ranks.
        // The maximum is received by root rank 0.
        MPI_Reduce(metrics, maximum, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        // Gather the individual computation times from all ranks at root rank 0.
        MPI_Gather(&compute_ms, 1, MPI_DOUBLE, rank_compute.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Store benchmark measurements only on root rank.
        // The first iteration is skipped because it is the warm-up.
        if (rank == 0 && i > 0) {
            totals.push_back(maximum[0]);
            communication.push_back(maximum[1]);
        }
    }

    // Only root rank prints the final benchmark results.
    if (rank == 0) print_results(totals, communication, {max_broadcast_ms}, rank_compute, counts, results);
}
#endif

// Program entry point.
int main(int argc, char** argv) {

    // MPI version of the program.
    #ifdef CITYFLOW_MPI

    // Initialize the MPI environment.
    MPI_Init(&argc, &argv);

    // rank = ID of the current process.
    // ranks = total number of MPI processes.
    int rank = 0, ranks = 1;

    // Get the current process's rank.
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Get the total number of processes in the communicator.
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    try {

        // Execute the distributed MPI routing implementation.
        mpi_run(argc, argv, rank, ranks);

    } catch (const std::exception& error) {

        // Display the error along with the rank where it occurred.
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';

        // Abort all MPI processes if an exception occurs.
        MPI_Abort(MPI_COMM_WORLD, 1);

        return 1;
    }

    // Cleanly shut down the MPI environment.
    MPI_Finalize();

    // Sequential version of the program.
    #else

    try {

        // Validate the expected command-line arguments.
        require(argc == 4, "Usage: route_seq graph batch repetitions");

        // Convert the repetition argument into an integer.
        const int repeats = std::stoi(argv[3]);

        // Ensure the repetition count is greater than zero.
        require(repeats > 0, "Invalid repetition count");

        // Load the graph and routing requests into a batch.
        const Batch batch = read_batch(load_network(argv[1]), argv[2]);

        // Store the execution time for each measured iteration.
        std::vector<double> totals;

        // Store the route results.
        std::vector<Integer> results;

        // Run once for warm-up and then perform the requested repetitions.
        for (int i = 0; i <= repeats; ++i) {

            // Start measuring execution time.
            const auto start = Clock::now();

            // Process all routing requests sequentially.
            results = solve(batch.graph, batch.costs, batch.requests);

            // Skip the first warm-up iteration and save subsequent timings.
            if (i > 0) totals.push_back(milliseconds(start));
        }

        // Print sequential benchmark results.
        print_results(totals, {}, {}, {}, {int(batch.requests.size() / 3)}, results);

    } catch (const std::exception& error) {

        // Display the error message if an exception occurs.
        std::cerr << error.what() << '\n';

        return 1;
    }

    #endif
}