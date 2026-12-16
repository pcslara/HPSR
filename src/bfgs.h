#ifndef BFGS_H
#define BFGS_H

#include <type_traits>
#include <utility>
#include <vector>

namespace bfgs {

enum class EvalPrecision {
    F64,
    F32
};

struct Options {
    int max_it = 50;
    double tol = 1e-8;
    bool record_history = false;
    EvalPrecision eval_precision = EvalPrecision::F64;

    double fd_step = 6e-6;
    int fd_max_widen = 2;

    double ls_rho = 0.5;
    double ls_c1 = 1e-4;
    int ls_max_iter = 30;
    double min_alpha = 1e-12;

    double curv_yy_min = 1e-24;
    double curv_rel_min = 1e-12;

    static Options forF64(int max_it = 50,
                          double tol = 1e-8,
                          bool record_history = false) noexcept;

    static Options forF32(int max_it = 50,
                          double tol = 1e-5,
                          bool record_history = false) noexcept;
};

namespace detail {

using ObjectiveF64 = double (*)(const void*, const std::vector<double>&);
using ObjectiveF32 = float (*)(const void*, const std::vector<float>&);

std::pair<std::vector<double>, std::vector<std::vector<double>>> bfgs_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts);

std::pair<std::vector<float>, std::vector<std::vector<float>>> bfgs_f32_impl(
    ObjectiveF32 fn,
    const void* ctx,
    const std::vector<float>& x0,
    const Options& opts);

} // namespace detail

template <typename Func>
std::pair<std::vector<double>, std::vector<std::vector<double>>> BFGS(
    Func&& fn,
    const std::vector<double>& x0,
    const Options& opts = Options::forF64()) {
    using FnType = std::remove_reference_t<Func>;
    auto thunk = [](const void* ctx, const std::vector<double>& x) -> double {
        return (*static_cast<const FnType*>(ctx))(x);
    };
    return detail::bfgs_f64_impl(thunk, &fn, x0, opts);
}

template <typename Func>
std::pair<std::vector<float>, std::vector<std::vector<float>>> BFGS(
    Func&& fn,
    const std::vector<float>& x0,
    const Options& opts = Options::forF32()) {
    using FnType = std::remove_reference_t<Func>;
    auto thunk = [](const void* ctx, const std::vector<float>& x) -> float {
        return static_cast<float>((*static_cast<const FnType*>(ctx))(x));
    };
    return detail::bfgs_f32_impl(thunk, &fn, x0, opts);
}

} // namespace bfgs

#endif // BFGS_H