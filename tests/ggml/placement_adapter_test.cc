// SPDX-License-Identifier: MIT
#include "ggml/ggml_coral.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
namespace adapter = coral::ggml_backend;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Scheduler = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;
void Require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
struct Fixture {
    Context weights{ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    Context context{ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    Buffer weight_storage{nullptr, ggml_backend_buffer_free};
    ggml_tensor *w1, *w2, *x, *small, *large;
    ggml_cgraph *graph;
    Fixture(ggml_backend_t cpu, int rows) {
        w1 = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 64, 64);
        w2 = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, 64, 172);
        x = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 64, rows);
        ggml_set_input(x);
        small = ggml_mul_mat(context.get(), w1, x);
        large = ggml_mul_mat(context.get(), w2, x);
        ggml_set_output(small);
        ggml_set_output(large);
        graph = ggml_new_graph_custom(context.get(), 128, false);
        ggml_build_forward_expand(graph, small);
        ggml_build_forward_expand(graph, large);
        weight_storage.reset(ggml_backend_alloc_ctx_tensors(weights.get(), cpu));
        Require(weight_storage != nullptr, "weight storage");
        ggml_backend_buffer_set_usage(weight_storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    void Fill(int step) {
        for (auto *tensor : {w1, w2, x}) {
            std::vector<float> values(ggml_nelements(tensor));
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = (static_cast<int>(i % 17) - 8) * 0.01f +
                            (tensor == x ? step * 0.03f : 0.0f);
            ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
        }
    }
};
void Compare(ggml_tensor *a, ggml_tensor *b) {
    std::vector<float> x(ggml_nelements(a)), y(ggml_nelements(b));
    ggml_backend_tensor_get(a, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_get(b, y.data(), 0, y.size() * sizeof(float));
    for (std::size_t i = 0; i < x.size(); ++i)
        Require(std::isfinite(x[i]) && std::abs(x[i] - y[i]) <= 1e-4f + 1e-4f * std::abs(y[i]),
                "mixed placement numerical mismatch");
}
}
int main(int argc, char **argv) {
    try {
        Require(argc == 3, "usage: coral-placement-adapter-test CATALOG SELECTIVE_POLICY");
        adapter::Options options;
        options.artifact_directory = argv[1];
        options.placement_policy = argv[2];
        options.immutable_model_weights = true;
        options.evaluation_callbacks = false;
        adapter::Register(options);
        // The harness provides a unique policy file. Keep it as evidence while
        // proving future queries never re-open it.
        std::filesystem::rename(argv[2], std::string(argv[2]) + ".retained");
        Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
        ggml_backend_cpu_set_n_threads(cpu.get(), 1);
        const auto device = ggml_backend_dev_by_name("CORAL");
        for (int rows : {1, 5, 1}) {
            Fixture f(cpu.get(), rows), oracle(cpu.get(), rows);
            Buffer reference(ggml_backend_alloc_ctx_tensors(oracle.context.get(), cpu.get()),
                             ggml_backend_buffer_free);
            const auto before_queries = adapter::GetStats();
            Require(ggml_backend_dev_supports_op(device, f.small) == (rows == 5), "small query");
            Require(ggml_backend_dev_supports_op(device, f.large), "large query");
            const auto saved_type = f.large->type;
            f.large->type = GGML_TYPE_F16;
            Require(!ggml_backend_dev_supports_op(device, f.large), "policy overrode dtype legality");
            f.large->type = saved_type;
            Require(adapter::GetStats().runtime.module_loads == before_queries.runtime.module_loads,
                    "capability query loaded a module");
            Backend coral(ggml_backend_dev_init(device, nullptr), ggml_backend_free);
            ggml_backend_t backends[] = {coral.get(), cpu.get()};
            Scheduler scheduler(ggml_backend_sched_new(backends, nullptr, 2, 128, false, true),
                                ggml_backend_sched_free);
            Require(ggml_backend_sched_alloc_graph(scheduler.get(), f.graph), "schedule allocation");
            Require(ggml_backend_sched_get_tensor_backend(scheduler.get(), f.small) ==
                        (rows == 5 ? coral.get() : cpu.get()), "actual small placement");
            Require(ggml_backend_sched_get_tensor_backend(scheduler.get(), f.large) == coral.get(),
                    "actual large placement");
            const auto before = adapter::GetStats();
            for (int step = 0; step < 3; ++step) {
                f.Fill(step);
                oracle.Fill(step);
                Require(ggml_backend_graph_compute(cpu.get(), oracle.graph) == GGML_STATUS_SUCCESS,
                        "CPU reference");
                Require(ggml_backend_sched_graph_compute(scheduler.get(), f.graph) == GGML_STATUS_SUCCESS,
                        "mixed scheduler execution");
                Compare(f.small, oracle.small);
                Compare(f.large, oracle.large);
            }
            const auto after = adapter::GetStats();
            Require(after.matmuls - before.matmuls == (rows == 5 ? 6u : 3u), "actual Coral calls");
            Require(after.graph_optimizations == before.graph_optimizations, "reuse re-planned graph");
            Require(after.placement_profiles == before.placement_profiles, "reuse grew policy cache");
            Require(after.jit.worker_launches == 0, "capability/reservation compiled");
            if (rows == 1) {
                const auto calls = after.runtime.calls_attempted;
                // Direct callers cannot bypass a policy rejection by assigning
                // the rejected node to Coral after scheduling.
                Require(ggml_backend_graph_compute(coral.get(), f.graph) == GGML_STATUS_FAILED,
                        "forced placement bypassed admission");
                Require(adapter::GetStats().runtime.calls_attempted == calls,
                        "rejected direct graph executed partial work");
            }
        }
        std::cout << adapter::PlacementReportJSON() << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
