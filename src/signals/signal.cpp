#include "model.hpp"

int main(int argc, char** argv) {
    try {
        require(argc == 3, "Usage: signal_seq input repetitions");
        const auto problem = load_problem(argv[1]);
        const int repeats = std::stoi(argv[2]);
        require(repeats > 0, "Invalid repetitions");
        std::vector<Score> scores(problem.plans.size());
        std::vector<double> totals;
        for (int i = 0; i <= repeats; ++i) {
            const auto start = Clock::now();
            for (size_t j = 0; j < scores.size(); ++j) {
                const auto plan = problem.plans[j];
                scores[j] = evaluate(problem.cases[plan.case_id], plan, problem.cycle, problem.horizon);
            }
            if (i > 0) totals.push_back(milliseconds(start));
        }
        print_scores(scores, totals, {}, {});
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
