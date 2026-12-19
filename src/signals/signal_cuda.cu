#include <cuda_runtime.h>
#include "model.hpp"

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <class T>
class DeviceArray {
public:
    T* data = nullptr;
    size_t bytes;
    explicit DeviceArray(size_t count) : bytes(count * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), bytes));
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

class Event {
public:
    cudaEvent_t value;
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

template <bool Strided>
__global__ void evaluate_kernel(const Case* cases, const Candidate* plans, Score* scores,
                                int cycle, int horizon, size_t count) {
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (Strided) i = threadIdx.x * size_t(gridDim.x) + blockIdx.x;
    if (i >= count) return;
    const auto plan = plans[i];
    scores[i] = evaluate(cases[plan.case_id], plan, cycle, horizon);
}

int main(int argc, char** argv) {
    try {
        require(argc == 5, "Usage: signal_cuda input repetitions block_size contiguous|strided");
        const auto problem = load_problem(argv[1]);
        const int repeats = std::stoi(argv[2]), block_size = std::stoi(argv[3]);
        const std::string layout = argv[4];
        require(repeats > 0 && block_size > 0 && (layout == "contiguous" || layout == "strided"),
                "Invalid CUDA settings");
        cudaDeviceProp device{};
        check(cudaGetDeviceProperties(&device, 0));
        require(block_size <= device.maxThreadsPerBlock, "Block size exceeds device limit");
        const size_t count = problem.plans.size();
        const size_t grid = (count + block_size - 1) / block_size;
        require(grid <= size_t(device.maxGridSize[0]), "Grid exceeds device limit");
        DeviceArray<Case> cases(problem.cases.size());
        DeviceArray<Candidate> plans(count);
        DeviceArray<Score> output(count);
        std::vector<Score> scores(count);
        std::vector<double> totals, kernels, transfers;
        Event before, after;
        for (int i = 0; i <= repeats; ++i) {
            const auto start = Clock::now();
            check(cudaMemcpy(cases.data, problem.cases.data(), cases.bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(plans.data, problem.plans.data(), plans.bytes, cudaMemcpyHostToDevice));
            const double upload = milliseconds(start);
            check(cudaEventRecord(before.value));
            if (layout == "contiguous") {
                evaluate_kernel<false><<<grid, block_size>>>(cases.data, plans.data, output.data,
                                                            problem.cycle, problem.horizon, count);
            } else {
                evaluate_kernel<true><<<grid, block_size>>>(cases.data, plans.data, output.data,
                                                           problem.cycle, problem.horizon, count);
            }
            check(cudaGetLastError());
            check(cudaEventRecord(after.value));
            check(cudaEventSynchronize(after.value));
            const auto readback = Clock::now();
            check(cudaMemcpy(scores.data(), output.data, output.bytes, cudaMemcpyDeviceToHost));
            const double download = milliseconds(readback);
            const double total = milliseconds(start);
            float kernel = 0;
            check(cudaEventElapsedTime(&kernel, before.value, after.value));
            if (i > 0) {
                totals.push_back(total);
                kernels.push_back(kernel);
                transfers.push_back(upload + download);
            }
        }
        print_scores(scores, totals, kernels, transfers);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
