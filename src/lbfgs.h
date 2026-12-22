#pragma once

#include <cstddef>
#include <type_traits>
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

    // Sonda embutida (Probe -> Full preservando historico S, Y)
    int probe_iter = 0;               // 0 = desabilitado
    double probe_improve_ratio = 0.0; // exige (fx0 - fx) / fx0 >= probe_improve_ratio
    double probe_auto_pass_fx = 0.0;  // se > 0, promove se fx <= probe_auto_pass_fx
    bool* probe_promoted_out = nullptr;
    double* probe_sec_out = nullptr;
    double* final_fx_out = nullptr;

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
using ValueGradF64 = double (*)(void* ctx, const std::vector<double>& x, std::vector<double>& grad);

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

std::pair<std::vector<double>, std::vector<std::vector<double>>> l_bfgs_f64_grad_impl(
    ObjectiveF64 eval_fn,
    const void* eval_ctx,
    ValueGradF64 vg_fn,
    void* vg_ctx,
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

template <typename EvalFunc, typename ValGradFunc,
          std::enable_if_t<std::is_invocable_r_v<double, ValGradFunc&,
                                                 const std::vector<double>&,
                                                 std::vector<double>&>, int> = 0>
std::pair<std::vector<double>, std::vector<std::vector<double>>> L_bfgs(
    const EvalFunc& eval_fn,
    ValGradFunc&& val_grad_fn,
    const std::vector<double>& x0,
    const Options& opts = Options::forF64()) {
    using VgT = std::remove_reference_t<ValGradFunc>;
    auto eval_thunk = [](const void* ctx, const std::vector<double>& v) -> double {
        return static_cast<double>((*static_cast<const EvalFunc*>(ctx))(v));
    };
    auto vg_thunk = [](void* ctx, const std::vector<double>& v, std::vector<double>& g) -> double {
        return static_cast<double>((*static_cast<VgT*>(ctx))(v, g));
    };
    return detail::l_bfgs_f64_grad_impl(eval_thunk, &eval_fn, vg_thunk, &val_grad_fn, x0, opts);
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