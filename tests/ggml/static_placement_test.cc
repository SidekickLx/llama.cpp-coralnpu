// SPDX-License-Identifier: MIT
#include "planner/static_placement.h"
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace coral::placement;
namespace {
void Check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
void Rejected(Profile p, Limits l) {
    bool rejected = false;
    try { Evaluate(p, l, true); }
    catch (const std::invalid_argument &) { rejected = true; }
    Check(rejected, "invalid profile/limits accepted");
}
}
int main() {
    try {
        Profile mat{Kind::Matmul, 1, 16, 8, 1, false, true};
        Limits l;
        auto d = Evaluate(mat, l, false);
        Check(d.macs == 128 && d.boundary_bytes == 608 && d.action == Action::Coral,
              "matmul metrics");
        l.min_matmul_macs = 128;
        Check(Evaluate(mat, l, false).action == Action::Coral, "MAC equality");
        l.min_matmul_macs = 129;
        Check(Evaluate(mat, l, false).action == Action::CPU, "MAC floor");
        l.min_matmul_macs = 0;
        l.expected_weight_reuse = 4;
        l.max_amortized_boundary_bytes = 224;
        Check(Evaluate(mat, l, true).action == Action::Coral, "amortized byte equality");
        Check(Evaluate(mat, l, false).action == Action::CPU, "mutable weights amortized");
        auto dynamic_weight = mat;
        dynamic_weight.reusable_weights = false;
        Check(Evaluate(dynamic_weight, l, true).action == Action::CPU,
              "dynamic operand inherited model-weight reuse");
        --l.max_amortized_boundary_bytes;
        Check(Evaluate(mat, l, true).action == Action::CPU, "byte ceiling");
        l = {};
        Profile ffn{Kind::FFN, 1, 64, 172, 8, true, true};
        d = Evaluate(ffn, l, true);
        Check(d.action == Action::Members && d.macs == 33024 &&
              d.weight_bytes == 132096 && d.boundary_bytes == 136192, "FFN padding metrics");
        l.max_ffn_padding_overhead_percent = 700;
        Check(Evaluate(ffn, l, true).action == Action::Coral, "padding equality");
        --l.max_ffn_padding_overhead_percent;
        Check(Evaluate(ffn, l, true).action == Action::Members, "padding ceiling");
        Profile point{Kind::SwiGLU, 5, 172, 0, 5};
        l.min_matmul_macs = 1ull << 60;
        l.expected_weight_reuse = 100;
        d = Evaluate(point, l, true);
        Check(d.action == Action::Coral && d.boundary_bytes == 10320 &&
              d.effective_reuse == 1, "pointwise admission");
        Profile odd{Kind::Matmul, 1, 1, 1, 1, false, true};
        l = {};
        l.expected_weight_reuse = 3;
        Check(Evaluate(odd, l, true).boundary_bytes == 10, "ceil amortized bytes");
        Policy cache(l, true);
        cache.Prepare(mat);
        cache.Lookup(mat);
        cache.Lookup(mat);
        mat.m = mat.capacity = 2;
        cache.Lookup(mat);
        Check(cache.profiles() == 2 && cache.queries() == 3 && cache.cache_hits() == 2,
              "profile cache shape isolation");
        auto invalid = mat;
        invalid.m = 0;
        Rejected(invalid, l);
        invalid = mat;
        invalid.capacity = 1;
        Rejected(invalid, l);
        invalid = mat;
        invalid.k = std::numeric_limits<std::uint64_t>::max();
        Rejected(invalid, l);
        invalid = point;
        invalid.n = 1;
        Rejected(invalid, l);
        invalid = ffn;
        invalid.capacity = std::numeric_limits<std::uint64_t>::max();
        Rejected(invalid, l);
        l.expected_weight_reuse = 0;
        Rejected(mat, l);
        std::cout << "static placement thresholds, ownership assumptions, overflow and cache: passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
