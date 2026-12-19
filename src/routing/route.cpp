#include "../common/common.hpp"
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <utility>
#ifdef CITYFLOW_MPI
#include <mpi.h>
#endif

using Integer = long long;

struct Request {
    int start, goal, already_on_start;
};

std::vector<Integer> shortest_path(const Graph& graph, const std::vector<int>& costs, Request query) {
    if (costs[query.start] < 0 && !query.already_on_start) return {-1, 0};
    const auto infinity = std::numeric_limits<Integer>::max();
    std::vector<Integer> distance(graph.edges.size(), infinity);
    std::vector<int> previous(graph.edges.size(), -1);
    using Entry = std::pair<Integer, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    distance[query.start] = query.already_on_start ? 0 : costs[query.start];
    open.emplace(distance[query.start], query.start);
    while (!open.empty()) {
        const auto item = open.top();
        open.pop();
        const int from = item.second;
        if (item.first != distance[from]) continue;
        if (from == query.goal) {
            std::vector<int> path;
            for (int e = from; e >= 0; e = previous[e]) path.push_back(e);
            std::vector<Integer> result{item.first, Integer(path.size())};
            result.insert(result.end(), path.rbegin(), path.rend());
            return result;
        }
        for (int next : graph.edges[from].next) {
            if (costs[next] < 0) continue;
            const Integer candidate = item.first + costs[next];
            if (candidate >= distance[next]) continue;
            distance[next] = candidate;
            previous[next] = from;
            open.emplace(candidate, next);
        }
    }
    return {-1, 0};
}

struct Batch {
    Graph graph;
    std::vector<int> costs, requests;
};

Batch read_batch(const std::string& network, const std::string& input_path) {
    std::istringstream graph_stream(network);
    Batch batch;
    batch.graph = read_graph(graph_stream);
    std::ifstream input(input_path);
    const int edges = int(batch.graph.edges.size());
    batch.costs.resize(edges);
    for (int& cost : batch.costs) {
        require(bool(input >> cost) && (cost == -1 || cost > 0), "Invalid route cost");
    }
    int count = 0;
    require(bool(input >> count) && count >= 0 && count <= 1000000, "Invalid query count");
    for (int i = 0; i < count; ++i) {
        Request query{};
        require(bool(input >> query.start >> query.goal >> query.already_on_start) &&
                query.start >= 0 && query.start < edges && query.goal >= 0 && query.goal < edges &&
                (query.already_on_start == 0 || query.already_on_start == 1), "Invalid route query");
        batch.requests.insert(batch.requests.end(), {query.start, query.goal, query.already_on_start});
    }
    return batch;
}

std::vector<Integer> solve(const Graph& graph, const std::vector<int>& costs,
                           const std::vector<int>& requests) {
    std::vector<Integer> results;
    for (size_t i = 0; i < requests.size(); i += 3) {
        const auto route = shortest_path(graph, costs, {requests[i], requests[i + 1], requests[i + 2]});
        results.insert(results.end(), route.begin(), route.end());
    }
    return results;
}

void print_results(const std::vector<double>& totals, const std::vector<double>& communication,
                   const std::vector<double>& setup, const std::vector<double>& compute,
                   const std::vector<int>& counts, const std::vector<Integer>& result) {
    std::cout << std::setprecision(12) << "{\"total_ms\":";
    write_array(std::cout, totals);
    std::cout << ",\"communication_ms\":";
    write_array(std::cout, communication);
    std::cout << ",\"snapshot_broadcast_ms\":";
    write_array(std::cout, setup);
    std::cout << ",\"rank_compute_ms\":";
    write_array(std::cout, compute);
    std::cout << ",\"rank_requests\":";
    write_array(std::cout, counts);
    std::cout << ",\"packed_routes\":";
    write_array(std::cout, result);
    std::cout << "}\n";
}

std::string load_network(const char* path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Unable to open graph");
    std::ostringstream contents;
    contents << input.rdbuf();
    return contents.str();
}

#ifdef CITYFLOW_MPI
std::vector<int> displacements(const std::vector<int>& sizes) {
    std::vector<int> offsets(sizes.size(), 0);
    for (size_t i = 1; i < sizes.size(); ++i) offsets[i] = offsets[i - 1] + sizes[i - 1];
    return offsets;
}

void mpi_run(int argc, char** argv, int rank, int ranks) {
    require(argc == 4, "Usage: route_mpi graph batch repetitions");
    const int repeats = std::stoi(argv[3]);
    require(repeats > 0, "Invalid repetition count");
    Batch batch;
    std::string network;
    if (rank == 0) {
        network = load_network(argv[1]);
        batch = read_batch(network, argv[2]);
    }
    int metadata[3] = {int(network.size()), int(batch.costs.size()), int(batch.requests.size() / 3)};
    const auto setup_start = Clock::now();
    MPI_Bcast(metadata, 3, MPI_INT, 0, MPI_COMM_WORLD);
    network.resize(metadata[0]);
    batch.costs.resize(metadata[1]);
    MPI_Bcast(&network[0], metadata[0], MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(batch.costs.data(), metadata[1], MPI_INT, 0, MPI_COMM_WORLD);
    const double broadcast_ms = milliseconds(setup_start);
    double max_broadcast_ms = 0;
    MPI_Reduce(&broadcast_ms, &max_broadcast_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        std::istringstream graph_stream(network);
        batch.graph = read_graph(graph_stream);
    }
    std::vector<int> counts(ranks), triplets(ranks);
    for (int i = 0; i < ranks; ++i) {
        counts[i] = metadata[2] / ranks + int(i < metadata[2] % ranks);
        triplets[i] = 3 * counts[i];
    }
    const auto offsets = displacements(triplets);
    std::vector<int> local(triplets[rank]), result_lengths(ranks);
    std::vector<Integer> results;
    std::vector<double> totals, communication, rank_compute(ranks);
    for (int i = 0; i <= repeats; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        const auto start = Clock::now();
        MPI_Scatterv(batch.requests.data(), triplets.data(), offsets.data(), MPI_INT,
                     local.data(), triplets[rank], MPI_INT, 0, MPI_COMM_WORLD);
        const double scatter_ms = milliseconds(start);
        const auto compute_start = Clock::now();
        const auto local_results = solve(batch.graph, batch.costs, local);
        const double compute_ms = milliseconds(compute_start);
        // Isolate gather work from waiting for a slower rank to finish Dijkstra.
        MPI_Barrier(MPI_COMM_WORLD);
        const auto gather_start = Clock::now();
        int result_length = int(local_results.size());
        MPI_Gather(&result_length, 1, MPI_INT, result_lengths.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        const auto result_offsets = displacements(result_lengths);
        if (rank == 0) results.resize(result_offsets.back() + result_lengths.back());
        MPI_Gatherv(local_results.data(), result_length, MPI_LONG_LONG_INT, results.data(),
                    result_lengths.data(), result_offsets.data(), MPI_LONG_LONG_INT, 0, MPI_COMM_WORLD);
        const double comm_ms = scatter_ms + milliseconds(gather_start);
        const double total_ms = milliseconds(start);
        double metrics[2] = {total_ms, comm_ms}, maximum[2] = {0, 0};
        MPI_Reduce(metrics, maximum, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Gather(&compute_ms, 1, MPI_DOUBLE, rank_compute.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0 && i > 0) {
            totals.push_back(maximum[0]);
            communication.push_back(maximum[1]);
        }
    }
    if (rank == 0) print_results(totals, communication, {max_broadcast_ms}, rank_compute, counts, results);
}
#endif

int main(int argc, char** argv) {
    #ifdef CITYFLOW_MPI
    MPI_Init(&argc, &argv);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        mpi_run(argc, argv, rank, ranks);
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    #else
    try {
        require(argc == 4, "Usage: route_seq graph batch repetitions");
        const int repeats = std::stoi(argv[3]);
        require(repeats > 0, "Invalid repetition count");
        const Batch batch = read_batch(load_network(argv[1]), argv[2]);
        std::vector<double> totals;
        std::vector<Integer> results;
        for (int i = 0; i <= repeats; ++i) {
            const auto start = Clock::now();
            results = solve(batch.graph, batch.costs, batch.requests);
            if (i > 0) totals.push_back(milliseconds(start));
        }
        print_results(totals, {}, {}, {}, {int(batch.requests.size() / 3)}, results);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    #endif
}
