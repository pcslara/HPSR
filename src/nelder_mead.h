#ifndef NELDER_MEAD_H
#define NELDER_MEAD_H

#include <type_traits>
#include <utility>
#include <vector>

namespace nelder_mead {

enum class EvalPrecision {
    F64,
    F32
};

struct Options {
    int max_it = 100;
    double f_tol = 1e-8;
    double x_tol = 1e-8;
    bool record_history = false;
    EvalPrecision eval_precision = EvalPrecision::F64;

    // Coeficientes padrao de Nelder-Mead (reflexao, expansao, contracao, encolhimento)
    double alpha = 1.0;
    double gamma = 2.0;
    double rho = 0.5;
    double sigma = 0.5;

    // Construcao do simplex inicial em torno de x0
    double init_step_rel = 0.05;
    double init_step_abs = 0.025;

    static Options forF64(int max_it = 100,
                          double tol = 1e-8,
                          bool record_history = false) noexcept;

    static Options forF32(int max_it = 80,
                          double tol = 1e-5,
                          bool record_history = false) noexcept;
};

namespace detail {

using ObjectiveF64 = double (*)(const void*, const std::vector<double>&);
using ObjectiveF32 = float (*)(const void*, const std::vector<float>&);

std::pair<std::vector<double>, std::vector<std::vector<double>>> nelder_mead_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts);

std::pair<std::vector<float>, std::vector<std::vector<float>>> nelder_mead_f32_impl(
    ObjectiveF32 fn,
    const void* ctx,
    const std::vector<float>& x0,
    const Options& opts);

} // namespace detail

template <typename Func>
std::pair<std::vector<double>, std::vector<std::vector<double>>> NelderMead(
    Func&& fn,
    const std::vector<double>& x0,
    const Options& opts = Options::forF64()) {
    using FnType = std::remove_reference_t<Func>;
    auto thunk = [](const void* ctx, const std::vector<double>& x) -> double {
        return (*static_cast<const FnType*>(ctx))(x);
    };
    return detail::nelder_mead_f64_impl(thunk, &fn, x0, opts);
}

template <typename Func>
std::pair<std::vector<float>, std::vector<std::vector<float>>> NelderMead(
    Func&& fn,
    const std::vector<float>& x0,
    const Options& opts = Options::forF32()) {
    using FnType = std::remove_reference_t<Func>;
    auto thunk = [](const void* ctx, const std::vector<float>& x) -> float {
        return static_cast<float>((*static_cast<const FnType*>(ctx))(x));
    };
    return detail::nelder_mead_f32_impl(thunk, &fn, x0, opts);
}

} // namespace nelder_mead

#endif // NELDER_MEAD_H