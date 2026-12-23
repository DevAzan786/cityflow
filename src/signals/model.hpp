#pragma once
#include "../common/common.hpp"

#ifdef __CUDACC__
#define CITYFLOW_HD __host__ __device__
#else
#define CITYFLOW_HD
#endif

struct Case {
    int queue0, queue1, arrival0, arrival1;  // Queues and arrivals in hundredths of a vehicle.
};

struct Candidate {
    int case_id, green, offset;
};

struct Score {
    int case_id, waiting, served;
};

CITYFLOW_HD inline Score evaluate(const Case& state, const Candidate& plan, int cycle, int horizon) {
    int queue0 = state.queue0, queue1 = state.queue1;
    int served = 0, waiting = 0;
    for (int tick = 0; tick < horizon; ++tick) {
        queue0 += state.arrival0;
        queue1 += state.arrival1;
        int& green_queue = ((tick + plan.offset) % cycle < plan.green) ? queue0 : queue1;
        const int discharge = green_queue < 100 ? green_queue : 100;
        green_queue -= discharge;
        served += discharge;
        waiting += queue0 + queue1;
    }
    return {plan.case_id, waiting, served};
}

struct Problem {
    int cycle = 0, horizon = 0;
    std::vector<Case> cases;
    std::vector<Candidate> plans;
};

inline Problem load_problem(const char* path) {
    std::ifstream input(path);
    Problem problem;
    int cases = 0, plans = 0;
    require(bool(input >> problem.cycle >> problem.horizon >> cases >> plans) &&
            problem.cycle >= 2 && problem.horizon > 0 && problem.horizon <= 600 &&
            cases > 0 && plans > 0, "Invalid signal problem header");
    problem.cases.resize(cases);
    problem.plans.resize(plans);
    for (auto& state : problem.cases) {
        require(bool(input >> state.queue0 >> state.queue1 >> state.arrival0 >> state.arrival1) &&
                state.queue0 >= 0 && state.queue0 <= 100000 && state.queue1 >= 0 &&
                state.queue1 <= 100000 && state.arrival0 >= 0 && state.arrival0 <= 1000 &&
                state.arrival1 >= 0 && state.arrival1 <= 1000, "Invalid queue demand");
    }
    for (auto& plan : problem.plans) {
        require(bool(input >> plan.case_id >> plan.green >> plan.offset) &&
                plan.case_id >= 0 && plan.case_id < cases && plan.green > 0 &&
                plan.green < problem.cycle && plan.offset >= 0 && plan.offset < problem.cycle,
                "Invalid signal candidate");
    }
    return problem;
}

inline void print_scores(const std::vector<Score>& scores, const std::vector<double>& total,
                         const std::vector<double>& kernel, const std::vector<double>& transfer) {
    std::cout << std::setprecision(12) << "{\"total_ms\":";
    write_array(std::cout, total);
    std::cout << ",\"kernel_ms\":";
    write_array(std::cout, kernel);
    std::cout << ",\"transfer_ms\":";
    write_array(std::cout, transfer);
    std::cout << ",\"scores\":[";
    for (size_t i = 0; i < scores.size(); ++i) {
        if (i) std::cout << ',';
        const auto& score = scores[i];
        std::cout << '[' << score.case_id << ',' << score.waiting << ',' << score.served << ']';
    }
    std::cout << "]}\n";
}
