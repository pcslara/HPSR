#ifndef BFGS_H
#define BFGS_H

#include <cstddef>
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

    // Sonda embutida (Probe -> Full sem zerar a Hessiana H)
    int probe_iter = 0;               // 0 = desabilitado
    double probe_improve_ratio = 0.0; // exige (fx0 - fx) / fx0 >= probe_improve_ratio
    double probe_auto_pass_fx = 0.0;  // se > 0, promove se fx <= probe_auto_pass_fx
    bool* probe_promoted_out = nullptr;
    double* probe_sec_out = nullptr;
    double* final_fx_out = nullptr;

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
using ValueGradF64 = double (*)(void*, const std::vector<double>&, std::vector<double>&);

std::pair<std::vector<double>, std::vector<std::vector<double>>> bfgs_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts);

std::pair<std::vector<double>, std::vector<std::vector<double>>> bfgs_f64_grad_impl(
    ObjectiveF64 eval_fn,
    const void* eval_ctx,
    ValueGradF64 vg_fn,
    void* vg_ctx,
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

template <typename EvalFunc, typename ValGradFunc,
          std::enable_if_t<std::is_invocable_r_v<double, ValGradFunc&,
                                                 const std::vector<double>&,
                                                 std::vector<double>&>, int> = 0>
std::pair<std::vector<double>, std::vector<std::vector<double>>> BFGS(
    EvalFunc&& eval_fn,
    ValGradFunc&& val_grad_fn,
    const std::vector<double>& x0,
    const Options& opts = Options::forF64()) {
    using EvalT = std::remove_reference_t<EvalFunc>;
    using VgT   = std::remove_reference_t<ValGradFunc>;
    auto eval_thunk = [](const void* ctx, const std::vector<double>& x) -> double {
        return static_cast<double>((*static_cast<const EvalT*>(ctx))(x));
    };
    auto vg_thunk = [](void* ctx, const std::vector<double>& x, std::vector<double>& g) -> double {
        return static_cast<double>((*static_cast<VgT*>(ctx))(x, g));
    };
    return detail::bfgs_f64_grad_impl(eval_thunk, &eval_fn, vg_thunk, &val_grad_fn, x0, opts);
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