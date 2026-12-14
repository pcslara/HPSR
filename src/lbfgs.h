#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace lbfgs {

enum class EvalPrecision {
    F64,
    F32
};

struct Options {
    int max_it = 100;
    int m = 10;
    double tol = 1e-5;
    bool record_history = false;

    EvalPrecision eval_precision = EvalPrecision::F64;
    double fd_step = 6e-6;         // passo relativo base (~cbrt(eps))
    int fd_max_widen = 2;          // tentativas de alargar h se f(x+-h) cancelar com f(x)
    double ls_rho = 0.5;           // fator de reducao do backtracking
    double ls_c1 = 1e-4;           // constante de Armijo
    int ls_max_iter = 30;
    double min_alpha = 1e-12;
    double curv_yy_min = 1e-24;    // piso de ||y||^2 para aceitar par (s, y)
    double curv_rel_min = 1e-12;   // piso relativo sy > curv_rel_min * ||s|| * ||y||

    static Options forF64(int max_it = 100,
                          int m = 10,
                          double tol = 1e-5,
                          bool record_history = false) noexcept;

    // Usar tanto para vetores float quanto para vetores double cujo kernel avalia em F32
    static Options forF32(int max_it = 100,
                          int m = 10,
                          double tol = 1e-3,
                          bool record_history = false) noexcept;
};

namespace detail {

using ObjectiveF64 = double (*)(const void* ctx, const std::vector<double>& x);
using ObjectiveF32 = double (*)(const void* ctx, const std::vector<float>& x);

std::vector<double> numerical_gradient_f64_impl(ObjectiveF64 fn,
                                                const void* ctx,
                                                const std::vector<double>& x,
                                                const Options& opts);

std::vector<float> numerical_gradient_f32_impl(ObjectiveF32 fn,
                                               const void* ctx,
                                               const std::vector<float>& x,
                                               const Options& opts);

std::pair<std::vector<double>, std::vector<std::vector<double>>> l_bfgs_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts);

std::pair<std::vector<float>, std::vector<std::vector<float>>> l_bfgs_f32_impl(
    ObjectiveF32 fn,
    const void* ctx,
    const std::vector<float>& x0,
    const Options& opts);

} // namespace detail

// =============================================================================
// Gradiente Numerico (F64 e F32)
// =============================================================================

template <typename Func>
std::vector<double> numerical_gradient(const Func& f,
                                       const std::vector<double>& x,
                                       const Options& opts = Options::forF64()) {
    auto trampoline = [](const void* ctx, const std::vector<double>& v) -> double {
        return static_cast<double>((*static_cast<const Func*>(ctx))(v));
    };
    return detail::numerical_gradient_f64_impl(trampoline, &f, x, opts);
}

template <typename Func>
std::vector<float> numerical_gradient(const Func& f,
                                      const std::vector<float>& x,
                                      const Options& opts = Options::forF32()) {
    auto trampoline = [](const void* ctx, const std::vector<float>& v) -> double {
        return static_cast<double>((*static_cast<const Func*>(ctx))(v));
    };
    return detail::numerical_gradient_f32_impl(trampoline, &f, x, opts);
}

// =============================================================================
// L-BFGS (F64 - interface double, suportando avaliacao F64 ou F32 via Options)
// =============================================================================

template <typename Func>
std::pair<std::vector<double>, std::vector<std::vector<double>>> L_bfgs(
    const Func& f,
    const std::vector<double>& x0,
    const Options& opts) {
    auto trampoline = [](const void* ctx, const std::vector<double>& v) -> double {
        return static_cast<double>((*static_cast<const Func*>(ctx))(v));
    };
    return detail::l_bfgs_f64_impl(trampoline, &f, x0, opts);
}

template <typename Func>
std::pair<std::vector<double>, std::vector<std::vector<double>>> L_bfgs(
    const Func& f,
    const std::vector<double>& x0,
    int max_it = 100,
    int m = 10,
    double tol = 1e-5,
    bool record_history = false) {
    return L_bfgs(f, x0, Options::forF64(max_it, m, tol, record_history));
}

// =============================================================================
// L-BFGS (F32 - interface nativa float)
// =============================================================================

template <typename Func>
std::pair<std::vector<float>, std::vector<std::vector<float>>> L_bfgs(
    const Func& f,
    const std::vector<float>& x0,
    const Options& opts) {
    auto trampoline = [](const void* ctx, const std::vector<float>& v) -> double {
        return static_cast<double>((*static_cast<const Func*>(ctx))(v));
    };
    return detail::l_bfgs_f32_impl(trampoline, &f, x0, opts);
}

template <typename Func>
std::pair<std::vector<float>, std::vector<std::vector<float>>> L_bfgs(
    const Func& f,
    const std::vector<float>& x0,
    int max_it = 100,
    int m = 10,
    float tol = 1e-3f,
    bool record_history = false) {
    return L_bfgs(f, x0, Options::forF32(max_it, m, static_cast<double>(tol), record_history));
}

} // namespace lbfgs