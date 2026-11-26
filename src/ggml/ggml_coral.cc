// SPDX-License-Identifier: MIT
#include "runtime/memory_trace.h"
#include "ggml_coral.h"
#include "planner/ggml_fusion.h"
#include "planner/static_placement.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "runtime/ffn_runtime.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace coral::ggml_backend {
namespace {
using runtime::DeviceContext;
using runtime::LoadedModule;
using runtime::MatmulShape;
using runtime::PreparedWeight;
using runtime::RuntimeStats;
using runtime::TensorBinding;
using ShapeKey = std::tuple<std::size_t, std::size_t, std::size_t>;
using PointwiseKey = std::tuple<contracts::PointwiseKind, std::size_t, std::size_t>;
using FFNKey = std::tuple<std::int64_t, std::int64_t, std::int64_t>;
using WeightKey = std::tuple<std::uintptr_t, std::uintptr_t, std::size_t, std::size_t>;

struct FFNCatalogEntry {
    std::string directory;
    contracts::FFNWeightLayout layout = contracts::FFNWeightLayout::Native;
    std::int64_t capacity_m = 0;
};
using FFNModuleKey = std::tuple<std::int64_t, std::int64_t, std::int64_t, contracts::FFNWeightLayout, std::string>;
struct Registration {
    Options options;
    std::unique_ptr<placement::Policy> placement;
    jit::Optimization placement_jit;
    std::unique_ptr<jit::FFNJitClient> jit_client;
    std::map<ShapeKey, std::string> artifacts;
    std::map<PointwiseKey, std::string> pointwise_artifacts;
    std::map<FFNKey, FFNCatalogEntry> ffn_artifacts;
    std::uint64_t weight_generation = 0;
    Stats stats;
    std::string error;
    bool registered = false;
    ggml_backend_reg reg{};
    ggml_backend_device device{};
};
Registration registration;

PointwiseKey Key(contracts::PointwiseSpec spec) { return {spec.kind, spec.rows, spec.cols}; }

FFNKey Key(contracts::FFNShape shape) { return {shape.m, shape.d, shape.f}; }

ShapeKey Key(MatmulShape shape) { return {shape.m, shape.k, shape.n}; }

bool DenseMatrix(const ggml_tensor *tensor) noexcept {
    if (!tensor || tensor->type != GGML_TYPE_F32 || tensor->ne[0] <= 0 ||
        tensor->ne[1] <= 0 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        tensor->extra != nullptr) {
        return false;
    }
    constexpr std::uint64_t max_elements = 2147483647 / sizeof(float);
    const auto cols = static_cast<std::uint64_t>(tensor->ne[0]);
    const auto rows = static_cast<std::uint64_t>(tensor->ne[1]);
    return cols <= max_elements && rows <= max_elements / cols &&
           ggml_is_contiguous(tensor);
}

bool NoCompute(ggml_op op) noexcept {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_TRANSPOSE || op == GGML_OP_PERMUTE;
}

ggml_backend_buffer_t Buffer(const ggml_tensor *tensor) {
    return tensor->buffer ? tensor->buffer
                          : (tensor->view_src ? tensor->view_src->buffer : nullptr);
}

bool HostStorage(const ggml_tensor *tensor) {
    auto *buffer = Buffer(tensor);
    return tensor->data && buffer && ggml_backend_buffer_is_host(buffer) &&
           reinterpret_cast<std::uintptr_t>(tensor->data) % alignof(float) == 0;
}

bool CacheableWeight(const ggml_tensor *weight) {
    auto *buffer = Buffer(weight);
    return registration.options.immutable_model_weights && weight->op == GGML_OP_NONE &&
           !weight->view_src && buffer &&
           ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

placement::Profile PlacementProfile(MatmulShape s, bool reusable = false) {
    return {placement::Kind::Matmul, s.m, s.k, s.n, s.m, false, reusable};
}
placement::Profile PlacementProfile(contracts::PointwiseSpec s) {
    placement::Kind kind = placement::Kind::Silu;
    if (s.kind == contracts::PointwiseKind::Multiply) kind = placement::Kind::Multiply;
    if (s.kind == contracts::PointwiseKind::SwiGLU) kind = placement::Kind::SwiGLU;
    return {kind, s.rows, s.cols, 0, s.rows, false};
}
placement::Profile PlacementProfile(contracts::FFNShape logical, std::int64_t capacity,
                                    contracts::FFNWeightLayout layout, bool reusable = false) {
    return {placement::Kind::FFN, static_cast<std::uint64_t>(logical.m),
        static_cast<std::uint64_t>(logical.d), static_cast<std::uint64_t>(logical.f),
        static_cast<std::uint64_t>(capacity), layout == contracts::FFNWeightLayout::Transposed, reusable};
}
placement::Profile FFNPlacementProfile(const planner::GGMLFFNPlan &plan) {
    const auto shape = plan.shape;
    bool reusable = true;
    for (std::size_t i = 1; i < plan.inputs.size(); ++i)
        reusable = reusable && CacheableWeight(plan.inputs[i]);
    const auto entry = registration.ffn_artifacts.find(Key(shape));
    if (entry != registration.ffn_artifacts.end())
        return PlacementProfile(shape, entry->second.capacity_m, entry->second.layout, reusable);
    const auto spec = registration.placement_jit.Specification(shape);
    return PlacementProfile(shape, spec.shape.m, spec.weight_layout, reusable);
}

void Accumulate(const RuntimeStats &before, const RuntimeStats &after) {
    auto &sum = registration.stats.runtime;
    sum.module_loads += after.module_loads - before.module_loads;
    sum.calls_attempted += after.calls_attempted - before.calls_attempted;
    sum.calls_completed += after.calls_completed - before.calls_completed;
    sum.coral_dispatches += after.coral_dispatches - before.coral_dispatches;
    sum.failed_dispatches += after.failed_dispatches - before.failed_dispatches;
    sum.dispatches_with_instruction_count +=
        after.dispatches_with_instruction_count - before.dispatches_with_instruction_count;
    sum.kernel_instructions += after.kernel_instructions - before.kernel_instructions;
    sum.observer_errors += after.observer_errors - before.observer_errors;
    sum.host_executable_load_attempts +=
        after.host_executable_load_attempts - before.host_executable_load_attempts;
    sum.binding_allocations += after.binding_allocations - before.binding_allocations;
    sum.upload_bytes += after.upload_bytes - before.upload_bytes;
    sum.download_bytes += after.download_bytes - before.download_bytes;
    sum.ffn_weight_readbacks_skipped +=
        after.ffn_weight_readbacks_skipped - before.ffn_weight_readbacks_skipped;
    sum.ffn_weight_readback_bytes_saved +=
        after.ffn_weight_readback_bytes_saved - before.ffn_weight_readback_bytes_saved;
    sum.ffn_weight_uploads_avoided += after.ffn_weight_uploads_avoided - before.ffn_weight_uploads_avoided;
    sum.ffn_weight_upload_bytes_saved += after.ffn_weight_upload_bytes_saved - before.ffn_weight_upload_bytes_saved;
    sum.weight_residency_evictions += after.weight_residency_evictions - before.weight_residency_evictions;
    sum.weight_residency_invalidations += after.weight_residency_invalidations - before.weight_residency_invalidations;
    sum.intermediate_scopes += after.intermediate_scopes - before.intermediate_scopes;
    sum.intermediate_allocations_admitted += after.intermediate_allocations_admitted - before.intermediate_allocations_admitted;
    sum.intermediate_budget_misses += after.intermediate_budget_misses - before.intermediate_budget_misses;
    sum.intermediate_upload_bytes += after.intermediate_upload_bytes - before.intermediate_upload_bytes;
    sum.intermediate_upload_bytes_saved += after.intermediate_upload_bytes_saved - before.intermediate_upload_bytes_saved;
    sum.intermediate_readback_bytes_deferred += after.intermediate_readback_bytes_deferred - before.intermediate_readback_bytes_deferred;
    sum.intermediate_output_sync_bytes += after.intermediate_output_sync_bytes - before.intermediate_output_sync_bytes;
    sum.intermediate_resident_bytes = after.intermediate_resident_bytes;
    sum.intermediate_resident_peak_bytes = std::max(sum.intermediate_resident_peak_bytes,
                                                   after.intermediate_resident_peak_bytes);
    sum.weight_resident_bytes = after.weight_resident_bytes;
    sum.weight_resident_peak_bytes = std::max(sum.weight_resident_peak_bytes,
                                             after.weight_resident_peak_bytes);
    sum.ffn_padded_rows += after.ffn_padded_rows - before.ffn_padded_rows;
    sum.ffn_cropped_rows += after.ffn_cropped_rows - before.ffn_cropped_rows;
    sum.ffn_boundary_ms += after.ffn_boundary_ms - before.ffn_boundary_ms;
    sum.host_pool.requests += after.host_pool.requests - before.host_pool.requests;
    sum.host_pool.allocations += after.host_pool.allocations - before.host_pool.allocations;
    sum.host_pool.reuses += after.host_pool.reuses - before.host_pool.reuses;
    sum.host_pool.detached += after.host_pool.detached - before.host_pool.detached;
    sum.host_pool.idle_bytes = after.host_pool.idle_bytes;
    sum.host_pool.leased_bytes = after.host_pool.leased_bytes;
    sum.host_pool.idle_peak_bytes = std::max(sum.host_pool.idle_peak_bytes, after.host_pool.idle_peak_bytes);
    sum.host_pool.leased_peak_bytes = std::max(sum.host_pool.leased_peak_bytes, after.host_pool.leased_peak_bytes);
    sum.module_load_ms += after.module_load_ms - before.module_load_ms;
    sum.invoke_ms += after.invoke_ms - before.invoke_ms;
}

void RecordError(const char *message) noexcept {
    ++registration.stats.failures;
    // Even error reporting must not throw through a GGML C callback.
    try {
        registration.error = message;
    } catch (...) {
    }
}

// The pinned scheduler optimizes all split objects before allocation, then
// assigns each a fresh nonzero UID. Evaluation callback views have UID zero.
// Store opaque identities, never a reference to the split or its node array.
struct PlannedSplit {
    std::vector<const ggml_tensor *> nodes;
    const void *use_counts = nullptr;
    std::uint64_t uid = 0;
    std::vector<planner::GGMLFFNPlan> regions;

    bool Matches(const ggml_cgraph &graph) {
        if (!graph.uid || (uid && uid != graph.uid) || use_counts != graph.use_counts ||
            nodes.size() != static_cast<std::size_t>(graph.n_nodes)) {
            return false;
        }
        for (int i = 0; i < graph.n_nodes; ++i) {
            if (nodes[i] != graph.nodes[i]) {
                return false;
            }
        }
        uid = graph.uid;
        return true;
    }
};

struct BackendContext {
    DeviceContext device{registration.options.device_options};
    std::map<ShapeKey, std::unique_ptr<LoadedModule>> modules;
    std::map<WeightKey, std::unique_ptr<PreparedWeight>> weights;
    std::map<PointwiseKey, std::unique_ptr<runtime::PointwiseModule>> pointwise_modules;
    std::map<FFNModuleKey, std::unique_ptr<runtime::FFNModule>> ffn_modules;
    // Include ordered roles, tensor identity, buffer and data identity and shape.
    // Same-shaped layers must not share snapshots accidentally.
    using FFNWeightKey = std::array<std::uintptr_t, 12>;
    std::map<FFNWeightKey, std::unique_ptr<runtime::PreparedFFNWeights>> ffn_weights;
    std::map<const ggml_cgraph *, PlannedSplit> planned_splits;
    const void *planning_parent = nullptr;
    bool executed_since_optimization = false;
    bool failed = false;
    std::uint64_t optimization_generation = 0;

    std::uint64_t weight_generation = registration.weight_generation;

    void RefreshWeightGeneration() {
        if (weight_generation == registration.weight_generation) return;
        // Rebuild our HAL objects and prepared snapshots. The pinned simulator
        // is process-global: this does NOT explicitly invalidate its sampled
        // read-only cache. The opt-in FFN readback backend instead owns its
        // simulator and forgets read-only state at every dispatch boundary.
        // Build the replacement before discarding healthy caches.
        device.Reset();
        ffn_modules.clear();
        pointwise_modules.clear();
        modules.clear();
        ffn_weights.clear();
        weights.clear();
        weight_generation = registration.weight_generation;
        ++registration.stats.weight_cache_resets;
    }

    void ComputeFFN(const planner::GGMLFFNPlan &plan) {
        contracts::FFNCompileSpec spec;
        spec.shape = plan.shape;
        contracts::ValidateFFNSpec(spec);
        for (auto *input : plan.inputs) {
            if (!HostStorage(input)) {
                throw std::runtime_error("FFN input must have host-visible storage");
            }
        }
        auto *destination = plan.members.back();
        if (!HostStorage(destination)) {
            throw std::runtime_error("FFN output must have host-visible storage");
        }
        const auto aot = registration.ffn_artifacts.find(Key(plan.shape));
        if (aot != registration.ffn_artifacts.end()) {
            spec.weight_layout = aot->second.layout;
            spec.shape.m = aot->second.capacity_m;
        } else {
            if (!registration.jit_client) {
                const auto start = std::chrono::steady_clock::now();
                registration.jit_client = std::make_unique<jit::FFNJitClient>(
                    registration.options.jit_configuration);
                registration.stats.jit_initialization_ms +=
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count();
            }
            spec = registration.jit_client->Specification(plan.shape);
        }
        if (registration.placement) {
            const auto planned = FFNPlacementProfile(plan);
            const auto actual = PlacementProfile(plan.shape, spec.shape.m, spec.weight_layout, planned.reusable_weights);
            if (planned < actual || actual < planned)
                throw std::runtime_error("JIT profile changed after placement planning");
        }
        const FFNModuleKey key{spec.shape.m, spec.shape.d, spec.shape.f, spec.weight_layout,
            aot == registration.ffn_artifacts.end() ? "jit" : aot->second.directory};
        auto module = ffn_modules.find(key);
        if (module == ffn_modules.end()) {
            // A listed but corrupt package remains a deployment error.
            std::string directory, expected_program;
            if (aot != registration.ffn_artifacts.end()) {
                directory = aot->second.directory;
            } else {
                // Only execution reaches this call; reservation never compiles.
                const auto artifact = registration.jit_client->Resolve(plan, registration.stats.jit);
                directory = artifact.directory;
                expected_program = artifact.program_sha256;
            }
            auto loaded = std::make_unique<runtime::FFNModule>(device, directory, spec);
            if (!expected_program.empty() && loaded->program_sha256() != expected_program) {
                throw std::runtime_error("JIT artifact changed before module load");
            }
            module = ffn_modules.emplace(key, std::move(loaded)).first;
        } else {
            ++registration.stats.ffn_module_cache_hits;
        }
        std::array<TensorBinding, 4> bindings;
        FFNWeightKey weight_key{};
        weight_key[9] = plan.shape.d;
        weight_key[10] = plan.shape.f;
        weight_key[11] = static_cast<std::uintptr_t>(spec.weight_layout);
        bool cacheable = registration.options.immutable_model_weights;
        for (std::size_t i = 0; i < plan.inputs.size(); ++i) {
            auto *tensor = plan.inputs[i];
            bindings[i] = {static_cast<const float *>(tensor->data),
                           static_cast<std::size_t>(ggml_nelements(tensor)),
                           static_cast<std::size_t>(tensor->ne[1]),
                           static_cast<std::size_t>(tensor->ne[0]), tensor->nb[1]};
            if (i) {
                const auto base = (i - 1) * 3;
                weight_key[base] = reinterpret_cast<std::uintptr_t>(tensor);
                weight_key[base + 1] = reinterpret_cast<std::uintptr_t>(Buffer(tensor));
                weight_key[base + 2] = reinterpret_cast<std::uintptr_t>(tensor->data);
                cacheable = cacheable && tensor->op == GGML_OP_NONE && !tensor->view_src &&
                    ggml_backend_buffer_get_usage(Buffer(tensor)) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
            }
        }
        std::unique_ptr<runtime::PreparedFFNWeights> temporary;
        runtime::PreparedFFNWeights *prepared = nullptr;
        bool cache_hit = false;
        if (cacheable) {
            auto entry = ffn_weights.find(weight_key);
            cache_hit = entry != ffn_weights.end();
            if (!cache_hit) {
                auto value = std::make_unique<runtime::PreparedFFNWeights>(
                    device, spec, bindings[1], bindings[2], bindings[3]);
                entry = ffn_weights.emplace(weight_key, std::move(value)).first;
                ++registration.stats.ffn_weight_preparations;
            } else {
                ++registration.stats.ffn_weight_cache_hits;
            }
            prepared = entry->second.get();
        } else {
            temporary = std::make_unique<runtime::PreparedFFNWeights>(
                device, spec, bindings[1], bindings[2], bindings[3]);
            prepared = temporary.get();
            ++registration.stats.ffn_weight_preparations;
        }
        const auto before = device.stats();
        const auto output = module->second->RunRowsLeased(bindings[0], *prepared);
        // Execution occurs at the first member; the contiguous region has no
        // observable intermediates. Publish Y only after the whole call passes.
        std::memcpy(destination->data, output.data(), output.size() * sizeof(float));
        runtime::memory::Event("ggml_publish_copy", output.size() * sizeof(float));
        ++registration.stats.ffn_calls;
        registration.stats.ffn_members_skipped += plan.members.size();
        if (registration.options.ffn_trace) {
            const auto after = device.stats();
            const FFNEvent event{plan, module->second->program_sha256(),
                after.coral_dispatches - before.coral_dispatches,
                after.kernel_instructions - before.kernel_instructions, cache_hit,
                registration.stats.graph_calls, after.invoke_ms - before.invoke_ms};
            registration.options.ffn_trace(event, registration.options.trace_user_data);
        }
    }

    void ComputePointwise(ggml_tensor *node, contracts::PointwiseSpec spec) {
        if (!HostStorage(node)) {
            throw std::runtime_error("pointwise output must have host-visible storage");
        }
        std::vector<TensorBinding> bindings;
        for (std::size_t i = 0; i < spec.Arity(); ++i) {
            const auto *source = node->src[i];
            if (!HostStorage(source)) {
                throw std::runtime_error("pointwise input must have host-visible storage");
            }
            bindings.push_back({static_cast<const float *>(source->data), spec.Elements(),
                                spec.rows, spec.cols, source->nb[1]});
        }
        const auto key = Key(spec);
        const auto artifact = registration.pointwise_artifacts.find(key);
        if (artifact == registration.pointwise_artifacts.end()) {
            throw std::runtime_error("missing pointwise artifact");
        }
        auto module = pointwise_modules.find(key);
        if (module == pointwise_modules.end()) {
            auto loaded = std::make_unique<runtime::PointwiseModule>(device, artifact->second, spec);
            module = pointwise_modules.emplace(key, std::move(loaded)).first;
        }
        const auto before = device.stats();
        const auto output = module->second->RunLeased(bindings);
        std::memcpy(node->data, output.data(), output.size() * sizeof(float));
        runtime::memory::Event("ggml_publish_copy", output.size() * sizeof(float));
        ++registration.stats.pointwise_calls;
        if (registration.options.trace) {
            const auto after = device.stats();
            const NodeEvent event{node, {0, 0, 0},
                after.coral_dispatches - before.coral_dispatches,
                after.kernel_instructions - before.kernel_instructions, false,
                registration.stats.graph_calls};
            registration.options.trace(event, registration.options.trace_user_data);
        }
    }

    void Compute(ggml_tensor *node) {
        contracts::PointwiseSpec pointwise;
        if (CompatiblePointwise(node, &pointwise)) {
            ComputePointwise(node, pointwise);
            return;
        }
        MatmulShape shape;
        if (!Compatible(node, &shape) || !HostStorage(node) ||
            !HostStorage(node->src[0]) || !HostStorage(node->src[1])) {
            throw std::runtime_error("Coral graph contains an unsupported tensor binding");
        }
        const auto key = Key(shape);
        const auto artifact = registration.artifacts.find(key);
        if (artifact == registration.artifacts.end()) {
            throw std::runtime_error("Coral graph has no matching AOT artifact");
        }
        auto module = modules.find(key);
        if (module == modules.end()) {
            auto loaded = std::make_unique<LoadedModule>(device, artifact->second, shape);
            module = modules.emplace(key, std::move(loaded)).first;
        }
        const auto *w = node->src[0];
        const auto *x = node->src[1];
        TensorBinding weight_binding{static_cast<const float *>(w->data),
                                     shape.WeightElements(), shape.n, shape.k, w->nb[1]};
        TensorBinding input_binding{static_cast<const float *>(x->data),
                                    shape.InputElements(), shape.m, shape.k, x->nb[1]};

        // A WEIGHTS usage tag alone is not an immutability guarantee. The
        // application must opt in; ordinary graph inputs always get a new copy.
        const bool cacheable = registration.options.immutable_model_weights &&
                               w->op == GGML_OP_NONE && !w->view_src &&
                               ggml_backend_buffer_get_usage(Buffer(w)) ==
                                   GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        const WeightKey weight_key{reinterpret_cast<std::uintptr_t>(Buffer(w)),
                                   reinterpret_cast<std::uintptr_t>(w->data), shape.n, shape.k};
        std::unique_ptr<PreparedWeight> temporary;
        PreparedWeight *prepared = nullptr;
        bool cache_hit = false;
        if (cacheable) {
            auto entry = weights.find(weight_key);
            cache_hit = entry != weights.end();
            if (!cache_hit) {
                auto value = std::make_unique<PreparedWeight>(device, weight_binding);
                entry = weights.emplace(weight_key, std::move(value)).first;
                ++registration.stats.weight_preparations;
            } else {
                ++registration.stats.weight_cache_hits;
            }
            prepared = entry->second.get();
        } else {
            temporary = std::make_unique<PreparedWeight>(device, weight_binding);
            prepared = temporary.get();
            ++registration.stats.weight_preparations;
        }

        const auto before = device.stats();
        auto output = module->second->RunLeased(input_binding, *prepared);
        // Publish only this node's fully validated result. A later graph error
        // fails the whole graph; no CPU replay or success status is fabricated.
        std::memcpy(node->data, output.data(), output.size() * sizeof(float));
        runtime::memory::Event("ggml_publish_copy", output.size() * sizeof(float));
        ++registration.stats.matmuls;
        if (registration.options.trace) {
            const auto after = device.stats();
            const NodeEvent event{node, shape,
                                  after.coral_dispatches - before.coral_dispatches,
                                  after.kernel_instructions - before.kernel_instructions,
                                  cache_hit, registration.stats.graph_calls};
            registration.options.trace(event, registration.options.trace_user_data);
        }
    }
};

const char *BackendName(ggml_backend_t) { return "CORAL"; }

void FreeBackend(ggml_backend_t backend) {
    delete static_cast<BackendContext *>(backend->context);
    delete backend;
}

planner::MemberSupport QueryFFNMember(const ggml_tensor *node, void *);
bool SupportsOp(ggml_backend_dev_t, const ggml_tensor *node);

ggml_status GraphCompute(ggml_backend_t backend, ggml_cgraph *graph) {
    auto &context = *static_cast<BackendContext *>(backend->context);
    try {
        context.RefreshWeightGeneration();
    } catch (const std::exception &error) {
        context.failed = true;
        RecordError(error.what());
        return GGML_STATUS_FAILED;
    } catch (...) {
        context.failed = true;
        RecordError("cannot reset prepared weights");
        return GGML_STATUS_FAILED;
    }
    const auto before = context.device.stats();
    ++registration.stats.graph_calls;
    context.executed_since_optimization = true;
    try {
        if (context.failed) {
            throw std::runtime_error("Coral backend is unusable after a graph failure");
        }
        // Check the full split before starting numerical work.
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || NoCompute(node->op)) {
                continue;
            }
            if (!SupportsOp(nullptr, node)) {
                throw std::runtime_error("Coral graph contains an unsupported operation");
            }
        }
        std::map<const ggml_tensor *, const planner::GGMLFFNPlan *> regions;
        const auto split = context.planned_splits.find(graph);
        if (split != context.planned_splits.end() && split->second.Matches(*graph)) {
            for (const auto &plan : split->second.regions) {
                regions.emplace(plan.members.front(), &plan);
            }
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            const auto region = regions.find(node);
            if (region != regions.end()) {
                const auto &plan = *region->second;
                const planner::FFNPolicy policy{context.optimization_generation,
                    registration.options.evaluation_callbacks, QueryFFNMember, nullptr};
                // Recheck immediately before EVERY call, including graph reuse.
                // A failed live guard retains the original member path.
                if (!planner::CheckFFNExecution(plan, *graph, policy)) {
                    context.ComputeFFN(plan);
                    i += static_cast<int>(plan.members.size()) - 1;
                    continue;
                }
                ++registration.stats.ffn_guard_rejections;
            }
            if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) && !NoCompute(node->op)) {
                context.Compute(node);
            }
        }
        Accumulate(before, context.device.stats());
        return GGML_STATUS_SUCCESS;
    } catch (const std::exception &error) {
        RecordError(error.what());
    } catch (...) {
        RecordError("unknown Coral backend exception");
    }
    context.failed = true;
    Accumulate(before, context.device.stats());
    return GGML_STATUS_FAILED;
}

planner::MemberSupport QueryFFNMember(const ggml_tensor *node, void *) {
    MatmulShape shape;
    if (Compatible(node, &shape)) {
        return registration.artifacts.count(Key(shape))
            ? planner::MemberSupport::Supported : planner::MemberSupport::MissingArtifact;
    }
    contracts::PointwiseSpec pointwise;
    if (CompatiblePointwise(node, &pointwise)) {
        return registration.pointwise_artifacts.count(Key(pointwise))
            ? planner::MemberSupport::Supported : planner::MemberSupport::MissingArtifact;
    }
    return planner::MemberSupport::Unsupported;
}

void GraphOptimize(ggml_backend_t backend, ggml_cgraph *graph,
                   ggml_backend_graph_optimize_params *allocation) noexcept {
    auto &context = *static_cast<BackendContext *>(backend->context);
    ++registration.stats.graph_optimizations;
    try {
        if (context.failed) {
            return;
        }
        // A backend serves one scheduler at a time. A new optimization batch
        // replaces all prior borrowed identities; multiple splits of the same
        // parent graph share one generation. Reservation never loads a module.
        const void *parent = graph->visited_hash_set.keys;
        if (context.executed_since_optimization || context.planning_parent != parent) {
            context.planned_splits.clear();
            ++context.optimization_generation;
            context.planning_parent = parent;
        }
        context.executed_since_optimization = false;
        if (!context.optimization_generation) {
            ++context.optimization_generation;
        }
        auto &split = context.planned_splits[graph];
        split = {};
        split.use_counts = graph->use_counts;
        split.nodes.assign(graph->nodes, graph->nodes + graph->n_nodes);
        const planner::FFNPolicy policy{
            context.optimization_generation, registration.options.evaluation_callbacks,
            QueryFFNMember, nullptr};
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto result = planner::PlanFFN(*graph, i, policy, allocation);
            if (std::holds_alternative<std::monostate>(result)) {
                continue;
            }
            ++registration.stats.ffn_candidates;
            if (std::holds_alternative<planner::RegionRejection>(result)) {
                ++registration.stats.ffn_rejections;
            } else {
                ++registration.stats.ffn_preparation_plans;
                const auto &plan = std::get<planner::GGMLFFNPlan>(result);
                if (registration.options.enable_ffn) {
                    if (registration.ffn_artifacts.count(Key(plan.shape)) ||
                        !registration.options.jit_configuration.empty()) {
                        if (!registration.placement ||
                            registration.placement->Lookup(FFNPlacementProfile(plan)).action ==
                                placement::Action::Coral) {
                            split.regions.push_back(plan);
                        } else {
                            ++registration.stats.placement_region_rejections;
                        }
                    } else {
                        ++registration.stats.ffn_missing_artifacts;
                    }
                }
                if (registration.options.plan_trace) {
                    registration.options.plan_trace(std::get<planner::GGMLFFNPlan>(result),
                                                    registration.options.trace_user_data);
                }
            }
        }
        // Leave the graph unchanged. Actual execution binds the split UID and
        // validates live metadata/ranges before bypassing any member kernel.
    } catch (const std::exception &error) {
        context.failed = true;
        RecordError(error.what());
    } catch (...) {
        context.failed = true;
        RecordError("unknown FFN planning exception");
    }
}

ggml_backend_t InitBackend(ggml_backend_dev_t device, const char *params) {
    try {
        if (params && *params) {
            throw std::invalid_argument("Coral does not accept backend parameter strings");
        }
        auto context = std::make_unique<BackendContext>();
        auto backend = std::make_unique<::ggml_backend>();
        static ggml_guid guid = {0x47,0x63,0xa8,0x51,0x6e,0x29,0x43,0x31,
                                 0xb5,0x82,0x81,0x37,0x65,0xf0,0x21,0x3c};
        backend->guid = &guid;
        backend->iface.get_name = BackendName;
        backend->iface.free = FreeBackend;
        backend->iface.graph_compute = GraphCompute;
        backend->iface.graph_optimize = GraphOptimize;
        backend->device = device;
        backend->context = context.release();
        return backend.release();
    } catch (const std::exception &error) {
        RecordError(error.what());
    } catch (...) {
        RecordError("unknown Coral initialization exception");
    }
    return nullptr;
}

const char *DeviceName(ggml_backend_dev_t) { return "CORAL"; }
const char *Description(ggml_backend_dev_t) { return "Coral MPACT strict F32 AOT"; }
enum ggml_backend_dev_type DeviceType(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }

void Memory(ggml_backend_dev_t, std::size_t *free, std::size_t *total) {
    *free = 0;
    *total = 0;
}

void Properties(ggml_backend_dev_t device, ggml_backend_dev_props *props) {
    *props = {};
    props->name = DeviceName(device);
    props->description = Description(device);
    props->type = DeviceType(device);
    props->caps.buffer_from_host_ptr = true;
    props->caps.mmap_support = true;
}

ggml_backend_buffer_type_t BufferType(ggml_backend_dev_t) {
    return ggml_backend_cpu_buffer_type();
}

ggml_backend_buffer_t FromHost(ggml_backend_dev_t, void *ptr, std::size_t size, std::size_t) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

bool SupportsBuffer(ggml_backend_dev_t, ggml_backend_buffer_type_t type) {
    return type && ggml_backend_buft_is_host(type);
}

bool SupportsOp(ggml_backend_dev_t, const ggml_tensor *node) {
    try {
        const auto support = QueryFFNMember(node, nullptr);
        if (support != planner::MemberSupport::Supported) {
            if (registration.placement) {
                if (support == planner::MemberSupport::MissingArtifact)
                    registration.placement->MissingArtifact();
                else
                    registration.placement->Unsupported();
            }
            return false;
        }
        if (!registration.placement) return true;
        // Registration prepared every member profile. These lookups inspect
        // metadata only, before GGML chooses backends and allocates the graph.
        MatmulShape shape;
        if (Compatible(node, &shape))
            return registration.placement->Lookup(PlacementProfile(shape, CacheableWeight(node->src[0]))).action ==
                   placement::Action::Coral;
        contracts::PointwiseSpec spec;
        if (!CompatiblePointwise(node, &spec)) return false;
        return registration.placement->Lookup(PlacementProfile(spec)).action ==
               placement::Action::Coral;
    } catch (const std::exception &error) {
        RecordError(error.what());
    } catch (...) {
        RecordError("unknown placement query failure");
    }
    return false;
}

const char *RegName(ggml_backend_reg_t) { return "CORAL"; }
std::size_t DeviceCount(ggml_backend_reg_t) { return 1; }
ggml_backend_dev_t GetDevice(ggml_backend_reg_t, std::size_t index) {
    return index == 0 ? &registration.device : nullptr;
}

std::map<ShapeKey, std::string> ReadArtifacts(const std::string &directory) {
    const std::filesystem::path root = std::filesystem::canonical(directory);
    std::ifstream input(root / "profiles.tsv");
    std::string line;
    if (!std::getline(input, line) || line != "coral-m2-v1") {
        throw std::runtime_error("missing or invalid M2 profiles.tsv header");
    }
    std::map<ShapeKey, std::string> result;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream fields(line);
        MatmulShape shape;
        std::string filename, extra;
        if (!(fields >> shape.m >> shape.k >> shape.n >> filename) || fields >> extra) {
            throw std::runtime_error("invalid M2 profile row");
        }
        shape.Validate();
        const std::filesystem::path path(filename);
        if (path.filename() != path || path.extension() != ".vmfb") {
            throw std::runtime_error("M2 profile must name a VMFB in its artifact directory");
        }
        const auto resolved = std::filesystem::canonical(root / path);
        if (resolved.parent_path() != root || !std::filesystem::is_regular_file(resolved)) {
            throw std::runtime_error("M2 artifact must be a regular file in its directory");
        }
        if (!result.emplace(Key(shape), resolved.string()).second) {
            throw std::runtime_error("duplicate M2 profile");
        }
    }
    if (result.empty() || !input.eof()) {
        throw std::runtime_error("empty or unreadable M2 profile index");
    }
    return result;
}

std::map<PointwiseKey, std::string> ReadPointwiseArtifacts(const std::string &directory) {
    const auto root = std::filesystem::canonical(directory);
    std::map<PointwiseKey, std::string> result;
    if (!std::filesystem::exists(root / "pointwise.tsv")) {
        return result; // A legacy M2 catalog grants matmul support only.
    }
    std::ifstream input(root / "pointwise.tsv");
    std::string line;
    if (!std::getline(input, line) || line != "coral-m3-pointwise-v1") {
        throw std::runtime_error("invalid pointwise catalog header");
    }
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        contracts::PointwiseSpec spec;
        std::string kind, filename, extra;
        std::istringstream fields(line);
        if (!(fields >> kind >> spec.rows >> spec.cols >> filename) || fields >> extra) {
            throw std::runtime_error("invalid pointwise catalog row");
        }
        if (kind == "silu") {
            spec.kind = contracts::PointwiseKind::Silu;
        } else if (kind == "multiply") {
            spec.kind = contracts::PointwiseKind::Multiply;
        } else if (kind == "swiglu") {
            spec.kind = contracts::PointwiseKind::SwiGLU;
        } else {
            throw std::runtime_error("unknown pointwise catalog operation");
        }
        (void)spec.Elements();
        const std::filesystem::path path(filename);
        if (path.filename() != path || path.extension() != ".vmfb") {
            throw std::runtime_error("pointwise profile must name a local VMFB");
        }
        const auto resolved = std::filesystem::canonical(root / path);
        if (resolved.parent_path() != root || !std::filesystem::is_regular_file(resolved)) {
            throw std::runtime_error("pointwise artifact must be a regular file in its directory");
        }
        if (!result.emplace(Key(spec), resolved.string()).second) {
            throw std::runtime_error("duplicate pointwise profile");
        }
    }
    if (result.empty() || !input.eof()) {
        throw std::runtime_error("empty or unreadable pointwise catalog");
    }
    return result;
}
std::map<FFNKey, FFNCatalogEntry> ReadFFNArtifacts(const std::string &directory) {
    const auto root = std::filesystem::canonical(directory);
    std::map<FFNKey, FFNCatalogEntry> result;
    if (!std::filesystem::exists(root / "ffn.tsv")) {
        return result;
    }
    std::ifstream input(root / "ffn.tsv");
    std::string line;
    if (!std::getline(input, line) ||
        (line != "coral-m4-ffn-v1" && line != "coral-m5-ffn-v2")) {
        throw std::runtime_error("invalid FFN catalog header");
    }
    const bool bucket_catalog = line == "coral-m5-ffn-v2";
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        contracts::FFNCompileSpec spec;
        std::string dirname, extra;
        std::istringstream fields(line);
        if (!(fields >> spec.shape.m >> spec.shape.d >> spec.shape.f >> dirname)) {
            throw std::runtime_error("invalid FFN catalog row");
        }
        std::int64_t capacity = spec.shape.m;
        if (bucket_catalog) {
            if (!(fields >> extra >> capacity))
                throw std::runtime_error("bucket catalog requires layout and capacity");
        } else {
            if (!(fields >> extra)) extra = "native";
        }
        if (extra == "transposed") spec.weight_layout = contracts::FFNWeightLayout::Transposed;
        else if (extra != "native") throw std::runtime_error("invalid FFN catalog layout");
        if (fields >> extra) throw std::runtime_error("invalid FFN catalog row");
        contracts::ValidateFFNSpec(spec);
        if (capacity < spec.shape.m) throw std::runtime_error("bucket catalog truncates rows");
        auto compiled = spec;
        compiled.shape.m = capacity;
        contracts::ValidateFFNSpec(compiled);
        const std::filesystem::path path(dirname);
        if (path.filename() != path || path == "." || path == ".." ||
            std::filesystem::is_symlink(root / path) || !std::filesystem::is_directory(root / path)) {
            throw std::runtime_error("FFN profile must name a local package directory");
        }
        if (!result.emplace(Key(spec.shape), FFNCatalogEntry{(root / path).string(), spec.weight_layout, capacity}).second) {
            throw std::runtime_error("duplicate FFN profile");
        }
    }
    if (result.empty() || !input.eof()) {
        throw std::runtime_error("empty or unreadable FFN catalog");
    }
    return result;
}
} // namespace

bool Compatible(const ggml_tensor *op, MatmulShape *shape) noexcept {
    if (!op || op->op != GGML_OP_MUL_MAT || !DenseMatrix(op) ||
        !DenseMatrix(op->src[0]) || !DenseMatrix(op->src[1])) {
        return false;
    }
    const auto *w = op->src[0];
    const auto *x = op->src[1];
    if (w->ne[0] != x->ne[0] || op->ne[0] != w->ne[1] || op->ne[1] != x->ne[1]) {
        return false;
    }
    // Inspect every word so unknown hints or future parameter fields fail shut.
    for (std::size_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(std::int32_t); ++i) {
        const auto value = op->op_params[i];
        if (value != 0 && !((i == 0 || i == 3) && value == GGML_PREC_F32)) {
            return false;
        }
    }
    if (shape) {
        *shape = {static_cast<std::size_t>(x->ne[1]), static_cast<std::size_t>(x->ne[0]),
                  static_cast<std::size_t>(w->ne[1])};
    }
    return true;
}

bool CompatiblePointwise(const ggml_tensor *op, contracts::PointwiseSpec *spec) noexcept {
    if (!op) {
        return false;
    }
    contracts::PointwiseKind kind;
    std::size_t arity = 0;
    std::int32_t parameter = 0;
    if (op->op == GGML_OP_UNARY) {
        kind = contracts::PointwiseKind::Silu;
        arity = 1;
        parameter = GGML_UNARY_OP_SILU;
    } else if (op->op == GGML_OP_MUL) {
        kind = contracts::PointwiseKind::Multiply;
        arity = 2;
    } else if (op->op == GGML_OP_GLU) {
        kind = contracts::PointwiseKind::SwiGLU;
        arity = 2;
        parameter = GGML_GLU_OP_SWIGLU;
    } else {
        return false;
    }
    for (std::size_t word = 0; word < GGML_MAX_OP_PARAMS / sizeof(std::int32_t); ++word) {
        if (op->op_params[word] != (word == 0 ? parameter : 0)) {
            return false;
        }
    }
    for (std::size_t slot = arity; slot < GGML_MAX_SRC; ++slot) {
        if (op->src[slot]) {
            return false;
        }
    }
    for (std::size_t i = 0; i <= arity; ++i) {
        const auto *tensor = i == arity ? op : op->src[i];
        if (!DenseMatrix(tensor) || tensor->view_src || tensor->view_offs ||
            tensor->ne[0] != op->ne[0] || tensor->ne[1] != op->ne[1] ||
            tensor->nb[0] != sizeof(float) ||
            tensor->nb[1] != static_cast<std::size_t>(tensor->ne[0]) * sizeof(float) ||
            tensor->nb[2] != tensor->nb[1] * tensor->ne[1] || tensor->nb[3] != tensor->nb[2]) {
            return false;
        }
    }
    if (spec) {
        *spec = {kind, static_cast<std::size_t>(op->ne[1]), static_cast<std::size_t>(op->ne[0])};
    }
    return true;
}

void Register(const Options &options) {
    if (registration.registered) {
        throw std::logic_error("register Coral only once per process");
    }
    auto artifacts = ReadArtifacts(options.artifact_directory);
    auto pointwise = ReadPointwiseArtifacts(options.artifact_directory);
    auto ffn = ReadFFNArtifacts(options.artifact_directory);
    std::unique_ptr<placement::Policy> placement;
    jit::Optimization optimization;
    if (!options.placement_policy.empty()) {
        const auto start = std::chrono::steady_clock::now();
        placement = placement::Policy::Read(options.placement_policy, options.immutable_model_weights);
        for (const auto &[key, path] : artifacts) {
            const auto &[m, k, n] = key;
            placement->Prepare(PlacementProfile(MatmulShape{m, k, n}, false));
            placement->Prepare(PlacementProfile(MatmulShape{m, k, n}, true));
        }
        for (const auto &[key, path] : pointwise) {
            const auto &[kind, rows, cols] = key;
            placement->Prepare(PlacementProfile(contracts::PointwiseSpec{kind, rows, cols}));
        }
        for (const auto &[key, entry] : ffn) {
            const auto &[m, d, f] = key;
            placement->Prepare(PlacementProfile({m, d, f}, entry.capacity_m, entry.layout, false));
            placement->Prepare(PlacementProfile({m, d, f}, entry.capacity_m, entry.layout, true));
        }
        if (!options.jit_configuration.empty())
            optimization = jit::ReadOptimization(options.jit_configuration);
        registration.stats.placement_initialization_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    registration.placement = std::move(placement);
    registration.placement_jit = std::move(optimization);
    registration.options = options;
    registration.artifacts = std::move(artifacts);
    registration.pointwise_artifacts = std::move(pointwise);
    registration.ffn_artifacts = std::move(ffn);
    auto &device = registration.device;
    device.reg = &registration.reg;
    device.iface.get_name = DeviceName;
    device.iface.get_description = Description;
    device.iface.get_memory = Memory;
    device.iface.get_type = DeviceType;
    device.iface.get_props = Properties;
    device.iface.init_backend = InitBackend;
    device.iface.get_buffer_type = BufferType;
    device.iface.buffer_from_host_ptr = FromHost;
    device.iface.supports_op = SupportsOp;
    device.iface.supports_buft = SupportsBuffer;
    device.iface.offload_op = SupportsOp;
    auto &reg = registration.reg;
    reg.api_version = GGML_BACKEND_API_VERSION;
    reg.iface.get_name = RegName;
    reg.iface.get_device_count = DeviceCount;
    reg.iface.get_device = GetDevice;
    registration.registered = true;
    ggml_backend_register(&reg);
}

void InvalidateModelWeights() {
    if (!registration.registered) throw std::logic_error("Coral backend is not registered");
    if (registration.weight_generation == UINT64_MAX)
        throw std::overflow_error("weight generation exhausted");
    ++registration.weight_generation;
}
Stats GetStats() {
    auto stats = registration.stats;
    if (registration.placement) {
        stats.placement_profiles = registration.placement->profiles();
        stats.placement_queries = registration.placement->queries();
        stats.placement_cache_hits = registration.placement->cache_hits();
        stats.placement_cpu_queries = registration.placement->cpu_queries();
        stats.placement_planning_ms = registration.placement->planning_ms();
    }
    return stats;
}
std::string PlacementReportJSON() {
    if (registration.placement) return registration.placement->ReportJSON(registration.stats.placement_initialization_ms);
    return R"({"schema":"coral.placement-report.v1","enabled":false})";
}
const std::string &LastError() { return registration.error; }

} // namespace coral::ggml_backend
