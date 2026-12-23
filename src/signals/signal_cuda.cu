// CUDA runtime library provides CUDA functions for GPU memory management,
// kernel execution, device information and synchronization.
#include <cuda_runtime.h>

// Contains the definitions of Case, Candidate, Score and evaluate().
#include "model.hpp"

// Checks whether a CUDA operation completed successfully.
void check(cudaError_t result) {

    // cudaSuccess means the CUDA operation was successful.
    // Otherwise, throw an exception containing the CUDA error message.
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Template class for managing GPU memory.
// T represents the data type stored in GPU memory.
template <class T>
class DeviceArray {
public:

    // Pointer to the allocated GPU memory.
    T* data = nullptr;

    // Total allocated memory in bytes.
    size_t bytes;

    // Constructor: allocates GPU memory for the given number of elements.
    explicit DeviceArray(size_t count) : bytes(count * sizeof(T)) {

        // cudaMalloc allocates memory on the GPU.
        // reinterpret_cast converts the pointer to the required void** type.
        check(cudaMalloc(reinterpret_cast<void**>(&data), bytes));
    }

    // Destructor: releases the allocated GPU memory when the object is destroyed.
    ~DeviceArray() { cudaFree(data); }

    // Disable copy constructor to prevent accidental copying of GPU memory ownership.
    DeviceArray(const DeviceArray&) = delete;

    // Disable copy assignment for the same reason.
    DeviceArray& operator=(const DeviceArray&) = delete;
};

// Class for managing CUDA events.
// CUDA events are used to measure GPU execution time.
class Event {
public:

    // CUDA event handle.
    cudaEvent_t value;

    // Constructor: creates a CUDA event.
    Event() { check(cudaEventCreate(&value)); }

    // Destructor: releases the CUDA event.
    ~Event() { cudaEventDestroy(value); }

    // Disable copying of CUDA event objects.
    Event(const Event&) = delete;

    // Disable copy assignment of CUDA event objects.
    Event& operator=(const Event&) = delete;
};

// CUDA kernel that evaluates traffic signal candidates in parallel.
// Strided determines which indexing method is used.
template <bool Strided>
__global__ void evaluate_kernel(const Case* cases, const Candidate* plans, Score* scores,
                                int cycle, int horizon, size_t count) {

    // Calculate the global thread index using:
    // blockIdx.x = current block index.
    // blockDim.x = number of threads in each block.
    // threadIdx.x = current thread index inside the block.
    //
    // This is the contiguous indexing method.
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;

    // If Strided is true, use strided indexing instead.
    // Each thread accesses indexes separated by the total number of blocks.
    if (Strided) i = threadIdx.x * size_t(gridDim.x) + blockIdx.x;

    // Prevent threads from accessing elements outside the valid array range.
    if (i >= count) return;

    // Get the candidate plan assigned to this thread.
    const auto plan = plans[i];

    // Evaluate the selected traffic signal plan and store its score.
    // Each thread writes its result to its own position in the scores array.
    scores[i] = evaluate(cases[plan.case_id], plan, cycle, horizon);
}

// Main function: controls GPU setup, memory transfers, kernel execution
// and benchmark measurements.
int main(int argc, char** argv) {
    try {

        // The program expects 5 command-line arguments:
        // 1. Executable name.
        // 2. Input file.
        // 3. Number of repetitions.
        // 4. CUDA block size.
        // 5. Memory access layout: contiguous or strided.
        require(argc == 5, "Usage: signal_cuda input repetitions block_size contiguous|strided");

        // Load traffic signal evaluation data from the input file.
        const auto problem = load_problem(argv[1]);

        // Read the number of repetitions and threads per CUDA block.
        const int repeats = std::stoi(argv[2]), block_size = std::stoi(argv[3]);

        // Read the selected memory access layout.
        const std::string layout = argv[4];

        // Validate the CUDA settings:
        // repetitions must be greater than 0.
        // block size must be greater than 0.
        // layout must be either contiguous or strided.
        require(repeats > 0 && block_size > 0 && (layout == "contiguous" || layout == "strided"),
                "Invalid CUDA settings");

        // Structure containing information about the GPU.
        cudaDeviceProp device{};

        // Get the properties of GPU device 0.
        check(cudaGetDeviceProperties(&device, 0));

        // Ensure the selected block size does not exceed the GPU's maximum
        // supported number of threads per block.
        require(block_size <= device.maxThreadsPerBlock, "Block size exceeds device limit");

        // Total number of traffic signal candidate plans to evaluate.
        const size_t count = problem.plans.size();

        // Calculate the number of CUDA blocks required.
        // Formula: ceil(count / block_size).
        // Adding block_size - 1 ensures that a partially filled final block is included.
        const size_t grid = (count + block_size - 1) / block_size;

        // Ensure the number of blocks does not exceed the GPU's grid size limit.
        require(grid <= size_t(device.maxGridSize[0]), "Grid exceeds device limit");

        // Allocate GPU memory for traffic cases.
        DeviceArray<Case> cases(problem.cases.size());

        // Allocate GPU memory for candidate signal plans.
        DeviceArray<Candidate> plans(count);

        // Allocate GPU memory for calculated output scores.
        DeviceArray<Score> output(count);

        // Create a CPU-side vector to receive the final GPU scores.
        std::vector<Score> scores(count);

        // Store benchmark measurements:
        // totals = complete execution time.
        // kernels = GPU kernel execution time.
        // transfers = host-to-device and device-to-host transfer time.
        std::vector<double> totals, kernels, transfers;

        // Create two CUDA events to measure kernel execution time.
        Event before, after;

        // Execute one warm-up iteration plus the requested repetitions.
        // i = 0 is the warm-up iteration.
        for (int i = 0; i <= repeats; ++i) {

            // Record the start time of the complete iteration.
            const auto start = Clock::now();

            // Copy traffic cases from CPU memory (host) to GPU memory (device).
            check(cudaMemcpy(cases.data, problem.cases.data(), cases.bytes, cudaMemcpyHostToDevice));

            // Copy candidate signal plans from CPU memory to GPU memory.
            check(cudaMemcpy(plans.data, problem.plans.data(), plans.bytes, cudaMemcpyHostToDevice));

            // Measure the time taken for both host-to-device transfers.
            const double upload = milliseconds(start);

            // Record the starting CUDA event before kernel execution.
            check(cudaEventRecord(before.value));

            // Execute the kernel using contiguous indexing.
            if (layout == "contiguous") {

                // Kernel launch configuration:
                // grid = number of CUDA blocks.
                // block_size = threads per block.
                // false selects contiguous indexing.
                evaluate_kernel<false><<<grid, block_size>>>(cases.data, plans.data, output.data,
                                                            problem.cycle, problem.horizon, count);

            } else {

                // Execute the same kernel using strided indexing.
                // true selects the strided indexing method.
                evaluate_kernel<true><<<grid, block_size>>>(cases.data, plans.data, output.data,
                                                           problem.cycle, problem.horizon, count);
            }

            // Check whether the kernel launch generated a CUDA error.
            check(cudaGetLastError());

            // Record the ending CUDA event after the kernel launch.
            check(cudaEventRecord(after.value));

            // Wait until the GPU finishes the recorded event.
            // This ensures kernel execution is complete before reading results.
            check(cudaEventSynchronize(after.value));

            // Record the time before copying results back to CPU memory.
            const auto readback = Clock::now();

            // Copy calculated scores from GPU memory back to CPU memory.
            check(cudaMemcpy(scores.data(), output.data, output.bytes, cudaMemcpyDeviceToHost));

            // Measure the device-to-host transfer time.
            const double download = milliseconds(readback);

            // Calculate total iteration time, including transfers and computation.
            const double total = milliseconds(start);

            // Variable for storing GPU kernel execution time in milliseconds.
            float kernel = 0;

            // Calculate the time between the two CUDA events.
            check(cudaEventElapsedTime(&kernel, before.value, after.value));

            // Skip the first warm-up iteration.
            // Store measurements only for actual benchmark repetitions.
            if (i > 0) {

                // Save complete execution time.
                totals.push_back(total);

                // Save GPU kernel execution time.
                kernels.push_back(kernel);

                // Save combined upload and download time.
                transfers.push_back(upload + download);
            }
        }

        // Print the final scores and benchmark timing information.
        print_scores(scores, totals, kernels, transfers);

    } catch (const std::exception& error) {

        // Display the error message if an exception occurs.
        std::cerr << error.what() << '\n';

        return 1;
    }
}