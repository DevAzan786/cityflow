#pragma once
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

struct Clock {
    using time_point = LONGLONG;
    static time_point now() {
        LARGE_INTEGER value{};
        QueryPerformanceCounter(&value);
        return value.QuadPart;
    }
};

inline double milliseconds(Clock::time_point start) {
    static const double ticks_per_ms = []() {
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        return double(frequency.QuadPart) / 1000.0;
    }();
    return (Clock::now() - start) / ticks_per_ms;
}
#else
using Clock = std::chrono::steady_clock;

inline double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
#endif

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Edge {
    int from, to, slots, cost, phase;
    std::vector<int> next;
};

struct Graph {
    int nodes = 0;
    std::vector<Edge> edges;
};

inline Graph read_graph(std::istream& input) {
    Graph graph;
    int count = 0;
    require(bool(input >> graph.nodes >> count) && graph.nodes > 0 && count > 0,
            "Invalid graph header");
    graph.edges.resize(count);
    for (auto& edge : graph.edges) {
        int degree = 0;
        require(bool(input >> edge.from >> edge.to >> edge.slots >> edge.cost >> edge.phase >> degree)
                && edge.from >= 0 && edge.from < graph.nodes && edge.to >= 0 && edge.to < graph.nodes
                && edge.slots > 0 && edge.cost > 0 && (edge.phase == 0 || edge.phase == 1)
                && degree >= 0 && degree <= count, "Invalid edge");
        edge.next.resize(degree);
        for (int& next : edge.next) {
            require(bool(input >> next) && next >= 0 && next < count, "Invalid turn");
        }
    }
    for (const auto& edge : graph.edges) {
        for (int next : edge.next) {
            require(graph.edges[next].from == edge.to, "Disconnected turn");
        }
    }
    return graph;
}

inline bool valid_route(const Graph& graph, const std::vector<int>& path) {
    if (path.empty()) return false;
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] < 0 || path[i] >= int(graph.edges.size())) return false;
        if (i == 0) continue;
        const auto& next = graph.edges[path[i - 1]].next;
        if (std::find(next.begin(), next.end(), path[i]) == next.end()) return false;
    }
    return true;
}

template <class T>
void write_array(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) out << ',';
        out << values[i];
    }
    out << ']';
}
