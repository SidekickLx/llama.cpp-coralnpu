// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>

namespace coral::placement {
enum class Kind { Matmul, Silu, Multiply, SwiGLU, FFN };
enum class Action { Coral, CPU, Members };
struct Profile {
    Kind kind = Kind::Matmul;
    // Matmul: M,K,N. FFN: M,D,F. Pointwise: M,columns,0.
    std::uint64_t m = 0, k = 0, n = 0, capacity = 0;
    bool transposed_weights = false;
    bool reusable_weights = false;
    bool operator<(const Profile &other) const {
        return std::tie(kind, m, k, n, capacity, transposed_weights, reusable_weights) <
               std::tie(other.kind, other.m, other.k, other.n, other.capacity,
                        other.transposed_weights, other.reusable_weights);
    }
};
struct Limits {
    std::uint64_t min_matmul_macs = 0;
    std::uint64_t max_amortized_boundary_bytes = 0;
    std::uint64_t max_ffn_padding_overhead_percent = 0;
    std::uint64_t expected_weight_reuse = 1;
};
struct Decision {
    Action action = Action::Coral;
    const char *reason = "within_limits";
    std::uint64_t macs = 0, activation_bytes = 0, result_bytes = 0;
    std::uint64_t weight_bytes = 0, effective_reuse = 1, boundary_bytes = 0;
    std::uint64_t queries = 0;
};
Decision Evaluate(const Profile &, const Limits &, bool immutable_weights);

// Immutable policy snapshot; cached entries contain metadata only. Single host
// thread, like the GGML adapter. Prepare has no tensor/storage dependencies.
class Policy {
  public:
    static std::unique_ptr<Policy> Read(const std::string &path, bool immutable_weights);
    Policy(Limits, bool immutable_weights);
    void Prepare(const Profile &);
    const Decision &Lookup(const Profile &);
    void Unsupported() { ++unsupported_queries_; }
    void MissingArtifact() { ++missing_artifact_queries_; }
    std::string ReportJSON(double initialization_ms = 0) const;
    std::uint64_t profiles() const { return decisions_.size(); }
    std::uint64_t queries() const { return queries_; }
    std::uint64_t cache_hits() const { return cache_hits_; }
    std::uint64_t cpu_queries() const { return cpu_queries_; }
    double planning_ms() const { return planning_ms_; }
  private:
    Limits limits_;
    bool immutable_weights_;
    std::map<Profile, Decision> decisions_;
    std::uint64_t queries_ = 0, cache_hits_ = 0, cpu_queries_ = 0;
    std::uint64_t unsupported_queries_ = 0, missing_artifact_queries_ = 0;
    double planning_ms_ = 0;
};
} // namespace coral::placement
