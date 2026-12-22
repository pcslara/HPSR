#include "lbfgs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <type_traits>

namespace lbfgs {

Options Options::forF64(int max_it, int m, double tol, bool record_history) noexcept {
    Options o;
    o.max_it = max_it;
    o.m = m;
    o.tol = tol;
    o.record_history = record_history;
    o.eval_precision = EvalPrecision::F64;
    o.fd_step = 6e-6;       // ~cbrt(DBL_EPSILON)
    o.fd_max_widen = 2;
    o.ls_rho = 0.5;
    o.ls_c1 = 1e-4;
    o.ls_max_iter = 30;
    o.min_alpha = 1e-12;
    o.curv_yy_min = 1e-24;
    o.curv_rel_min = 1e-12;
    return o;
}

Options Options::forF32(int max_it, int m, double tol, bool record_history) noexcept {
    Options o;
    o.max_it = max_it;
    o.m = m;
    o.tol = tol;
    o.record_history = record_history;
    o.eval_precision = EvalPrecision::F32;
    o.fd_step = 5e-3;       // ~cbrt(FLT_EPSILON): evita cancelamento em diferencas centrais F32
    o.fd_max_widen = 2;
    o.ls_rho = 0.5;
    o.ls_c1 = 1e-4;
    o.ls_max_iter = 25;
    o.min_alpha = 1e-6;
    o.curv_yy_min = 1e-12;
    o.curv_rel_min = 1e-6;
    return o;
}

namespace {

inline double dot(const double* a, const double* b, std::size_t n) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline bool all_finite(const std::vector<double>& v) noexcept {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

inline void axpy(double alpha, const double* x, double* y, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

inline double evalEps(EvalPrecision p) noexcept {
    return (p == EvalPrecision::F32)
               ? static_cast<double>(std::numeric_limits<float>::epsilon())
               : std::numeric_limits<double>::epsilon();
}

inline double quantizeScalar(double v, EvalPrecision p) noexcept {
    return (p == EvalPrecision::F32) ? static_cast<double>(static_cast<float>(v)) : v;
}

inline void makePerturbedPoints(double orig,
                                double h,
                                EvalPrecision p,
                                double& x_plus,
                                double& x_minus) noexcept {
    if (p == EvalPrecision::F32) {
        const float orig_f = static_cast<float>(orig);
        float xp = static_cast<float>(orig + h);
        float xm = static_cast<float>(orig - h);
        if (xp == orig_f) {
            xp = std::nextafter(orig_f, std::numeric_limits<float>::infinity());
        }
        if (xm == orig_f) {
            xm = std::nextafter(orig_f, -std::numeric_limits<float>::infinity());
        }
        x_plus = static_cast<double>(xp);
        x_minus = static_cast<double>(xm);
    } else {
        volatile double vp = orig + h;
        volatile double vm = orig - h;
        double xp = vp;
        double xm = vm;
        if (xp == orig) {
            xp = std::nextafter(orig, std::numeric_limits<double>::infinity());
        }
        if (xm == orig) {
            xm = std::nextafter(orig, -std::numeric_limits<double>::infinity());
        }
        x_plus = xp;
        x_minus = xm;
    }
}

inline void two_loop_direction(const std::vector<double>& grad,
                               const std::vector<double>& S,
                               const std::vector<double>& Y,
                               const std::vector<double>& rho,
                               std::vector<double>& alpha_buf,
                               double gamma,
                               std::size_t d,
                               std::size_t cap,
                               std::size_t head,
                               std::size_t count,
                               std::vector<double>& p) noexcept {
    for (std::size_t j = 0; j < d; ++j) {
        p[j] = -grad[j];
    }

    const std::size_t oldest = (head + cap - count) % cap;

    for (std::size_t k = count; k-- > 0;) {
        const std::size_t slot = (oldest + k) % cap;
        const double* s = &S[slot * d];
        const double* y = &Y[slot * d];

        const double a = rho[slot] * dot(s, p.data(), d);
        alpha_buf[k] = a;
        axpy(-a, y, p.data(), d);
    }

    for (std::size_t j = 0; j < d; ++j) {
        p[j] *= gamma;
    }

    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t slot = (oldest + k) % cap;
        const double* s = &S[slot * d];
        const double* y = &Y[slot * d];

        const double beta = rho[slot] * dot(y, p.data(), d);
        axpy(alpha_buf[k] - beta, s, p.data(), d);
    }
}

template <typename EvalFn>
void numerical_gradient_core(const EvalFn& eval,
                             std::vector<double>& x,
                             double fx,
                             const Options& opts,
                             std::vector<double>& grad) {
    const std::size_t n = x.size();
    grad.resize(n);

    const double eps = evalEps(opts.eval_precision);
    const double base_step = (opts.fd_step > 0.0)
                                 ? opts.fd_step
                                 : ((opts.eval_precision == EvalPrecision::F32) ? 5e-3 : 6e-6);

    for (std::size_t i = 0; i < n; ++i) {
        const double orig = quantizeScalar(x[i], opts.eval_precision);
        double h = base_step * std::max(1.0, std::abs(orig));
        double gi = 0.0;

        for (int attempt = 0; attempt <= opts.fd_max_widen; ++attempt) {
            double x_plus = orig;
            double x_minus = orig;
            makePerturbedPoints(orig, h, opts.eval_precision, x_plus, x_minus);

            x[i] = x_plus;
            const double f_plus = eval(x);

            x[i] = x_minus;
            const double f_minus = eval(x);

            x[i] = orig;

            const bool plus_ok = std::isfinite(f_plus);
            const bool minus_ok = std::isfinite(f_minus);

            if (plus_ok && minus_ok) {
                const double dx = x_plus - x_minus;
                if (dx == 0.0) {
                    gi = 0.0;
                    break;
                }

                const double f_scale = std::max({
                    std::isfinite(fx) ? std::abs(fx) : 0.0,
                    std::abs(f_plus),
                    std::abs(f_minus),
                    1e-30
                });
                const double noise_floor = 16.0 * eps * f_scale;

                const bool both_swamped =
                    std::isfinite(fx) &&
                    std::abs(f_plus - fx) <= noise_floor &&
                    std::abs(f_minus - fx) <= noise_floor;

                gi = (f_plus - f_minus) / dx;

                if (both_swamped && attempt < opts.fd_max_widen) {
                    h *= 4.0;
                    continue;
                }
                break;
            }

            if (plus_ok && std::isfinite(fx)) {
                const double dx = x_plus - orig;
                gi = (dx != 0.0) ? ((f_plus - fx) / dx) : 0.0;
                break;
            }
            if (minus_ok && std::isfinite(fx)) {
                const double dx = orig - x_minus;
                gi = (dx != 0.0) ? ((fx - f_minus) / dx) : 0.0;
                break;
            }

            h *= 0.25;
            gi = 0.0;
        }

        grad[i] = std::isfinite(gi) ? gi : 0.0;
    }
}

template <typename EvalFn>
double backtracking_line_search_core(const EvalFn& eval,
                                     const std::vector<double>& x,
                                     double fx,
                                     const std::vector<double>& p,
                                     double dir_deriv,
                                     double init_alpha,
                                     const Options& opts,
                                     std::vector<double>& x_new,
                                     double& fx_new) {
    if (!std::isfinite(dir_deriv) || dir_deriv >= 0.0) {
        return 0.0;
    }

    const std::size_t d = x.size();
    double alpha = init_alpha;

    for (int iter = 0; iter < opts.ls_max_iter && alpha >= opts.min_alpha; ++iter) {
        bool moved = false;
        for (std::size_t j = 0; j < d; ++j) {
            const double cand = quantizeScalar(x[j] + alpha * p[j], opts.eval_precision);
            x_new[j] = cand;
            if (cand != x[j]) {
                moved = true;
            }
        }

        if (!moved) {
            break;
        }

        const double candidate_fx = eval(x_new);
        if (std::isfinite(candidate_fx) &&
            candidate_fx <= fx + opts.ls_c1 * alpha * dir_deriv) {
            fx_new = candidate_fx;
            return alpha;
        }
        alpha *= opts.ls_rho;
    }

    return 0.0;
}

template <typename EvalFn, typename ValGradFn>
std::pair<std::vector<double>, std::vector<std::vector<double>>> l_bfgs_core(
    const EvalFn& eval,
    const ValGradFn& val_grad,
    std::vector<double> x,
    const Options& opts) {
    constexpr bool kHasExactGrad = !std::is_same_v<ValGradFn, std::nullptr_t>;
    const std::size_t d = x.size();
    std::vector<std::vector<double>> x_store;

    if (opts.probe_promoted_out) *opts.probe_promoted_out = false;
    if (opts.probe_sec_out)      *opts.probe_sec_out = 0.0;
    if (opts.final_fx_out)       *opts.final_fx_out = std::numeric_limits<double>::quiet_NaN();

    if (d == 0 || opts.max_it <= 0) {
        return {std::move(x), std::move(x_store)};
    }

    const bool use_probe = (opts.probe_iter > 0 && opts.probe_iter < opts.max_it);
    const auto t_start = std::chrono::steady_clock::now();

    for (double& v : x) {
        v = quantizeScalar(v, opts.eval_precision);
    }

    double fx = eval(x);
    auto finish = [&]() -> std::pair<std::vector<double>, std::vector<std::vector<double>>> {
        if (opts.final_fx_out) *opts.final_fx_out = fx;
        return {std::move(x), std::move(x_store)};
    };

    if (!std::isfinite(fx)) {
        return finish();
    }
    const double fx0 = fx;

    auto compute_grad = [&](std::vector<double>& pt, double f_pt, std::vector<double>& g_out) {
        if constexpr (kHasExactGrad) {
            const double fg = val_grad(pt, g_out);
            if (std::isfinite(fg) && g_out.size() == d && all_finite(g_out)) {
                return;
            }
        }
        numerical_gradient_core(eval, pt, f_pt, opts, g_out);
    };

    std::vector<double> grad(d);
    compute_grad(x, fx, grad);
    double grad_norm = std::sqrt(dot(grad.data(), grad.data(), d));
    if (!std::isfinite(grad_norm)) {
        return finish();
    }

    if (opts.record_history) {
        x_store.reserve(static_cast<std::size_t>(opts.max_it) + 1);
        x_store.push_back(x);
    }

    const std::size_t cap = (opts.m > 0) ? static_cast<std::size_t>(opts.m) : 0;

    std::vector<double> x_new(d);
    std::vector<double> grad_new(d);
    std::vector<double> p(d);
    std::vector<double> S(cap * d);
    std::vector<double> Y(cap * d);
    std::vector<double> rho(cap);
    std::vector<double> alpha_buf(cap);

    std::size_t head = 0;
    std::size_t count = 0;
    double gamma = 1.0;

    auto set_steepest_descent = [&]() {
        for (std::size_t j = 0; j < d; ++j) {
            p[j] = -grad[j];
        }
    };

    for (int it = 0; it < opts.max_it && grad_norm > opts.tol; ++it) {
        double dir_deriv = 0.0;
        if (count == 0) {
            set_steepest_descent();
            dir_deriv = -(grad_norm * grad_norm);
        } else {
            two_loop_direction(grad, S, Y, rho, alpha_buf,
                               gamma, d, cap, head, count, p);
            dir_deriv = dot(grad.data(), p.data(), d);
            if (!std::isfinite(dir_deriv) || dir_deriv >= 0.0) {
                count = 0;
                head = 0;
                gamma = 1.0;
                set_steepest_descent();
                dir_deriv = -(grad_norm * grad_norm);
            }
        }

        double init_alpha = (count == 0) ? (1.0 / std::max(1.0, grad_norm)) : 1.0;
        double fx_new = fx;
        double step = backtracking_line_search_core(
            eval, x, fx, p, dir_deriv, init_alpha, opts, x_new, fx_new);

        if (step == 0.0 && count > 0) {
            count = 0;
            head = 0;
            gamma = 1.0;
            set_steepest_descent();
            dir_deriv = -(grad_norm * grad_norm);
            init_alpha = 1.0 / std::max(1.0, grad_norm);
            step = backtracking_line_search_core(
                eval, x, fx, p, dir_deriv, init_alpha, opts, x_new, fx_new);
        }

        if (step == 0.0) {
            break;
        }

        // Checkpoint Probe -> Full (preservando S, Y e pulando grad_new se rejeitado)
        if (use_probe && (it + 1) == opts.probe_iter) {
            if (opts.probe_sec_out) {
                *opts.probe_sec_out =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            }
            const double rel_gain = (fx0 > 1e-30 && std::isfinite(fx_new))
                                        ? ((fx0 - fx_new) / fx0)
                                        : 0.0;
            const bool pass =
                std::isfinite(fx_new) &&
                (rel_gain >= opts.probe_improve_ratio ||
                 (opts.probe_auto_pass_fx > 0.0 && fx_new <= opts.probe_auto_pass_fx));
            if (!pass) {
                std::swap(x, x_new);
                fx = fx_new;
                if (opts.record_history) {
                    x_store.push_back(x);
                }
                break;
            }
            if (opts.probe_promoted_out) {
                *opts.probe_promoted_out = true;
            }
        }

        // Ultima iteracao: evita calcular grad_new e atualizar (S, Y) sem uso posterior
        if (it + 1 >= opts.max_it) {
            std::swap(x, x_new);
            fx = fx_new;
            if (opts.record_history) {
                x_store.push_back(x);
            }
            break;
        }

        compute_grad(x_new, fx_new, grad_new);
        const double new_grad_norm = std::sqrt(dot(grad_new.data(), grad_new.data(), d));

        if (cap > 0 && std::isfinite(new_grad_norm)) {
            double* s_slot = &S[head * d];
            double* y_slot = &Y[head * d];
            double sy = 0.0;
            double yy = 0.0;
            double ss = 0.0;

            for (std::size_t j = 0; j < d; ++j) {
                const double sj = x_new[j] - x[j];
                const double yj = grad_new[j] - grad[j];
                s_slot[j] = sj;
                y_slot[j] = yj;
                sy += sj * yj;
                yy += yj * yj;
                ss += sj * sj;
            }

            if (std::isfinite(sy) && std::isfinite(yy) &&
                yy > opts.curv_yy_min &&
                sy > opts.curv_rel_min * std::sqrt(ss * yy)) {
                rho[head] = 1.0 / sy;
                gamma = sy / yy;
                head = (head + 1) % cap;
                if (count < cap) {
                    ++count;
                }
            }
        }

        std::swap(x, x_new);
        std::swap(grad, grad_new);
        fx = fx_new;
        grad_norm = new_grad_norm;

        if (opts.record_history) {
            x_store.push_back(x);
        }

        if (!std::isfinite(grad_norm)) {
            break;
        }
    }

    return finish();
}

} // namespace

namespace detail {

std::vector<double> numerical_gradient_f64_impl(ObjectiveF64 fn,
                                                const void* ctx,
                                                const std::vector<double>& x,
                                                const Options& opts) {
    std::vector<double> x_buf = x;
    auto eval = [fn, ctx](const std::vector<double>& v) -> double {
        return fn(ctx, v);
    };
    const double fx = eval(x_buf);
    std::vector<double> grad;
    numerical_gradient_core(eval, x_buf, fx, opts, grad);
    return grad;
}

std::vector<float> numerical_gradient_f32_impl(ObjectiveF32 fn,
                                               const void* ctx,
                                               const std::vector<float>& x,
                                               const Options& opts) {
    Options f32_opts = opts;
    f32_opts.eval_precision = EvalPrecision::F32;

    std::vector<double> x_d(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        x_d[i] = static_cast<double>(x[i]);
    }
    std::vector<float> x_f(x.size());

    auto eval = [fn, ctx, &x_f](const std::vector<double>& v) -> double {
        for (std::size_t i = 0; i < v.size(); ++i) {
            x_f[i] = static_cast<float>(v[i]);
        }
        return fn(ctx, x_f);
    };

    const double fx = eval(x_d);
    std::vector<double> grad_d;
    numerical_gradient_core(eval, x_d, fx, f32_opts, grad_d);

    std::vector<float> grad_f(grad_d.size());
    for (std::size_t i = 0; i < grad_d.size(); ++i) {
        grad_f[i] = static_cast<float>(grad_d[i]);
    }
    return grad_f;
}

std::pair<std::vector<double>, std::vector<std::vector<double>>> l_bfgs_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts) {
    auto eval = [fn, ctx](const std::vector<double>& v) -> double {
        return fn(ctx, v);
    };
    return l_bfgs_core(eval, nullptr, x0, opts);
}

std::pair<std::vector<double>, std::vector<std::vector<double>>> l_bfgs_f64_grad_impl(
    ObjectiveF64 eval_fn,
    const void* eval_ctx,
    ValueGradF64 vg_fn,
    void* vg_ctx,
    const std::vector<double>& x0,
    const Options& opts) {
    auto eval = [eval_fn, eval_ctx](const std::vector<double>& v) -> double {
        return eval_fn(eval_ctx, v);
    };
    auto val_grad = [vg_fn, vg_ctx](const std::vector<double>& v, std::vector<double>& g) -> double {
        return vg_fn(vg_ctx, v, g);
    };
    return l_bfgs_core(eval, val_grad, x0, opts);
}

std::pair<std::vector<float>, std::vector<std::vector<float>>> l_bfgs_f32_impl(
    ObjectiveF32 fn,
    const void* ctx,
    const std::vector<float>& x0,
    const Options& opts) {
    Options f32_opts = opts;
    f32_opts.eval_precision = EvalPrecision::F32;

    std::vector<double> x0_d(x0.size());
    for (std::size_t i = 0; i < x0.size(); ++i) {
        x0_d[i] = static_cast<double>(x0[i]);
    }
    std::vector<float> x_f(x0.size());

    auto eval = [fn, ctx, &x_f](const std::vector<double>& v) -> double {
        for (std::size_t i = 0; i < v.size(); ++i) {
            x_f[i] = static_cast<float>(v[i]);
        }
        return fn(ctx, x_f);
    };

    auto [best_d, hist_d] = l_bfgs_core(eval, nullptr, std::move(x0_d), f32_opts);

    std::vector<float> best_f(best_d.size());
    for (std::size_t i = 0; i < best_d.size(); ++i) {
        best_f[i] = static_cast<float>(best_d[i]);
    }

    std::vector<std::vector<float>> hist_f;
    if (!hist_d.empty()) {
        hist_f.reserve(hist_d.size());
        for (const auto& step_d : hist_d) {
            std::vector<float> step_f(step_d.size());
            for (std::size_t i = 0; i < step_d.size(); ++i) {
                step_f[i] = static_cast<float>(step_d[i]);
            }
            hist_f.push_back(std::move(step_f));
        }
    }

    return {std::move(best_f), std::move(hist_f)};
}

} // namespace detail

} // namespace lbfgs