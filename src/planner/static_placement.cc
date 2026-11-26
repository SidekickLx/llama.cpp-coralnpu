// SPDX-License-Identifier: MIT
#include "planner/static_placement.h"
#include "artifacts/ffn_artifact.h"
#include "support/strict_json.h"
#include <chrono>
#include <limits>
#include <stdexcept>

namespace coral::placement {
namespace {
using JSON = json::Value;
using Clock = std::chrono::steady_clock;
std::uint64_t Add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a)
        throw std::invalid_argument("placement byte count overflow");
    return a + b;
}
std::uint64_t Mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw std::invalid_argument("placement size overflow");
    return a * b;
}
void Validate(const Limits &l) {
    if (l.min_matmul_macs > (1ull << 60) ||
        l.max_amortized_boundary_bytes > (1ull << 60) ||
        l.max_ffn_padding_overhead_percent > 1000000 ||
        !l.expected_weight_reuse || l.expected_weight_reuse > 1000000)
        throw std::invalid_argument("invalid placement limits");
}
JSON LimitsJSON(const Limits &l) {
    return {{"schema", "coral.placement-policy.v1"},
        {"min_matmul_macs", l.min_matmul_macs},
        {"max_amortized_boundary_bytes", l.max_amortized_boundary_bytes},
        {"max_ffn_padding_overhead_percent", l.max_ffn_padding_overhead_percent},
        {"expected_weight_reuse", l.expected_weight_reuse}};
}
const char *Name(Kind kind) {
    switch (kind) {
    case Kind::Matmul: return "matmul";
    case Kind::Silu: return "silu";
    case Kind::Multiply: return "multiply";
    case Kind::SwiGLU: return "swiglu";
    case Kind::FFN: return "ffn";
    }
    throw std::invalid_argument("unknown placement operation");
}
const char *Name(Action action) {
    switch (action) {
    case Action::Coral: return "coral";
    case Action::CPU: return "cpu";
    case Action::Members: return "coral_members";
    }
    throw std::invalid_argument("unknown placement action");
}
} // namespace
Decision Evaluate(const Profile &p, const Limits &limits, bool immutable) {
    Validate(limits);
    (void)Name(p.kind);
    if (!p.m || !p.k || p.capacity < p.m)
        throw std::invalid_argument("invalid placement shape");
    const bool ffn = p.kind == Kind::FFN;
    const bool matrix = ffn || p.kind == Kind::Matmul;
    if ((!ffn && (p.capacity != p.m || p.transposed_weights)) ||
        (matrix && !p.n) || (!matrix && (p.n || p.reusable_weights)))
        throw std::invalid_argument("invalid placement profile");
    Decision d;
    if (matrix) {
        d.macs = Mul(Mul(p.m, p.k), p.n);
        d.weight_bytes = Mul(Mul(p.k, p.n), 4);
        if (ffn) {
            d.macs = Mul(d.macs, 3);
            d.weight_bytes = Mul(d.weight_bytes, 3);
        }
        d.activation_bytes = Mul(Mul(p.capacity, p.k), 4);
        d.result_bytes = Mul(Mul(p.capacity, ffn ? p.k : p.n), 4);
        d.effective_reuse = immutable && p.reusable_weights ? limits.expected_weight_reuse : 1;
    } else {
        d.result_bytes = Mul(Mul(p.m, p.k), 4);
        d.activation_bytes = Mul(d.result_bytes, p.kind == Kind::Silu ? 1 : 2);
    }
    const auto amortized = d.weight_bytes / d.effective_reuse +
                           (d.weight_bytes % d.effective_reuse != 0);
    d.boundary_bytes = Add(Add(d.activation_bytes, d.result_bytes), amortized);
    if (ffn && Mul(p.capacity - p.m, 100) >
                   Mul(limits.max_ffn_padding_overhead_percent, p.m)) {
        d.reason = "padding_overhead";
    } else if (matrix && d.macs < limits.min_matmul_macs) {
        d.reason = "below_mac_floor";
    } else if (limits.max_amortized_boundary_bytes &&
               d.boundary_bytes > limits.max_amortized_boundary_bytes) {
        d.reason = "boundary_byte_limit";
    } else {
        return d;
    }
    d.action = ffn ? Action::Members : Action::CPU;
    return d;
}
Policy::Policy(Limits limits, bool immutable)
    : limits_(limits), immutable_weights_(immutable) {
    Validate(limits_);
}
std::unique_ptr<Policy> Policy::Read(const std::string &path, bool immutable) {
    const auto start = Clock::now();
    const auto value = json::Read(path, 4096);
    json::Keys(value, {"schema", "min_matmul_macs", "max_amortized_boundary_bytes",
                      "max_ffn_padding_overhead_percent", "expected_weight_reuse"});
    json::Require(value.at("schema") == "coral.placement-policy.v1",
                  "unknown placement policy schema");
    Limits limits;
    limits.min_matmul_macs = json::Integer(value.at("min_matmul_macs"), 0, 1ll << 60);
    limits.max_amortized_boundary_bytes =
        json::Integer(value.at("max_amortized_boundary_bytes"), 0, 1ll << 60);
    limits.max_ffn_padding_overhead_percent =
        json::Integer(value.at("max_ffn_padding_overhead_percent"), 0, 1000000);
    limits.expected_weight_reuse = json::Integer(value.at("expected_weight_reuse"), 1, 1000000);
    auto policy = std::make_unique<Policy>(limits, immutable);
    policy->planning_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return policy;
}
void Policy::Prepare(const Profile &profile) {
    if (decisions_.count(profile)) return;
    if (decisions_.size() == 4096)
        throw std::runtime_error("placement profile cache limit exceeded");
    const auto start = Clock::now();
    decisions_.emplace(profile, Evaluate(profile, limits_, immutable_weights_));
    planning_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
const Decision &Policy::Lookup(const Profile &profile) {
    auto entry = decisions_.find(profile);
    const bool found = entry != decisions_.end();
    if (!found) {
        Prepare(profile);
        entry = decisions_.find(profile);
    }
    auto &decision = entry->second;
    ++queries_;
    cache_hits_ += found;
    ++decision.queries;
    cpu_queries_ += decision.action == Action::CPU;
    return decision;
}
std::string Policy::ReportJSON(double initialization_ms) const {
    const auto configuration = LimitsJSON(limits_);
    const auto identity = json::Canonical(JSON{{"policy", configuration},
                                               {"immutable_weights", immutable_weights_}});
    JSON profiles = JSON::array();
    for (const auto &[p, d] : decisions_) {
        profiles.push_back({
            {"scope", p.kind == Kind::FFN ? "post_split_region" : "pre_split_member"},
            {"kind", Name(p.kind)}, {"m", p.m}, {"k_or_d", p.k}, {"n_or_f", p.n},
            {"capacity_m", p.capacity}, {"weight_layout", p.transposed_weights ? "transposed" : "native"},
            {"reusable_weights", p.reusable_weights}, {"action", Name(d.action)}, {"reason", d.reason},
            {"useful_macs", d.macs}, {"activation_bytes", d.activation_bytes},
            {"result_bytes", d.result_bytes}, {"weight_snapshot_bytes", d.weight_bytes},
            {"effective_weight_reuse", d.effective_reuse},
            {"amortized_boundary_bytes", d.boundary_bytes}, {"queries", d.queries}});
    }
    return JSON{{"schema", "coral.placement-report.v1"}, {"enabled", true},
        {"policy", configuration}, {"immutable_weights", immutable_weights_},
        {"policy_sha256", artifacts::SHA256({identity.begin(), identity.end()})},
        {"profiles", profiles}, {"profiles_planned", decisions_.size()},
        {"queries", queries_}, {"cache_hits", cache_hits_}, {"cpu_queries", cpu_queries_},
        {"unsupported_queries", unsupported_queries_}, {"missing_artifact_queries", missing_artifact_queries_},
        {"planning_ms", planning_ms_}, {"initialization_ms", initialization_ms}}.dump(2);
}
} // namespace coral::placement
