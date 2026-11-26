// SPDX-License-Identifier: MIT
#pragma once
#include "contracts/ffn_artifact.h"
#include "nlohmann/json.hpp"
#include <array>
#include <string>
#include <vector>

namespace coral::validation {
using JSON = nlohmann::json;
struct FFNInputs {
    contracts::FFNCompileSpec spec;
    std::array<std::vector<float>, 4> values;
    std::string source_sha256;
};
struct FFNRunnerOptions {
    std::string artifact;
    contracts::FFNWeightLayout weight_layout = contracts::FFNWeightLayout::Native;
    std::vector<std::string> inputs;
    std::string output;
    std::size_t capacity_m = 0; // Zero keeps the exact input profile.
    std::size_t repeat = 3;
    std::size_t recreate = 1;
    bool skip_weight_readback = false;
    std::size_t weight_budget = 0, host_pool_bytes = 0, intermediate_budget = 0;
    bool hal_cache = false;
    std::string residency_policy = "pin-first";
    bool help = false;
};
FFNRunnerOptions ParseFFNOptions(int argc, char **argv, bool coral);
FFNInputs ReadFFNInputs(const std::string &path);
std::vector<FFNInputs> ReadFFNCases(const std::vector<std::string> &paths);
JSON FFNOutput(const contracts::FFNCompileSpec &, const std::vector<float> &);
JSON FFNOutput(const contracts::FFNCompileSpec &, const float *, std::size_t);
void WriteNewJSON(const std::string &path, const JSON &);
void Require(bool condition, const std::string &message);
} // namespace coral::validation
