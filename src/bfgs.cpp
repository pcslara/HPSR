#include "bfgs.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bfgs {

Options Options::forF64(int max_it, double tol, bool record_history) noexcept {
    Options o;
    o.max_it = max_it;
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

Options Options::forF32(int max_it, double tol, bool record_history) noexcept {
    Options o;
    o.max_it = max_it;
    o.tol = tol;
    o.record_history = record_history;
    o.eval_precision = EvalPrecision::F32;
    o.fd_step = 5e-3;       // ~cbrt(FLT_EPSILON)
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

inline void set_identity(std::vector<double>& H, std::size_t d, double scale = 1.0) noexcept {
    std::fill(H.begin(), H.end(), 0.0);
    for (std::size_t i = 0; i < d; ++i) {
        H[i * d + i] = scale;
    }
}

// y_out = H * x_in (H e simetrica d x d)
inline void matvec(const std::vector<double>& H,
                   const double* x_in,
                   double* y_out,
                   std::size_t d) noexcept {
    for (std::size_t i = 0; i < d; ++i) {
        const double* row = &H[i * d];
        double sum = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            sum += row[j] * x_in[j];
        }
        y_out[i] = sum;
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

template <typename EvalFn>
std::pair<std::vector<double>, std::vector<std::vector<double>>> bfgs_core(
    const EvalFn& eval,
    std::vector<double> x,
    const Options& opts) {
    const std::size_t d = x.size();
    std::vector<std::vector<double>> x_store;

    if (d == 0 || opts.max_it <= 0) {
        return {std::move(x), std::move(x_store)};
    }

    for (double& v : x) {
        v = quantizeScalar(v, opts.eval_precision);
    }

    double fx = eval(x);
    if (!std::isfinite(fx)) {
        return {std::move(x), std::move(x_store)};
    }

    std::vector<double> grad(d);
    numerical_gradient_core(eval, x, fx, opts, grad);
    double grad_norm = std::sqrt(dot(grad.data(), grad.data(), d));
    if (!std::isfinite(grad_norm)) {
        return {std::move(x), std::move(x_store)};
    }

    if (opts.record_history) {
        x_store.reserve(static_cast<std::size_t>(opts.max_it) + 1);
        x_store.push_back(x);
    }

    std::vector<double> H(d * d, 0.0);
    set_identity(H, d, 1.0);
    bool has_curvature = false;

    std::vector<double> x_new(d);
    std::vector<double> grad_new(d);
    std::vector<double> p(d);
    std::vector<double> s(d);
    std::vector<double> y(d);
    std::vector<double> Hy(d);

    auto set_steepest_descent = [&]() {
        for (std::size_t j = 0; j < d; ++j) {
            p[j] = -grad[j];
        }
    };

    for (int it = 0; it < opts.max_it && grad_norm > opts.tol; ++it) {
        double dir_deriv = 0.0;
        if (!has_curvature) {
            set_steepest_descent();
            dir_deriv = -(grad_norm * grad_norm);
        } else {
            matvec(H, grad.data(), p.data(), d);
            for (std::size_t j = 0; j < d; ++j) {
                p[j] = -p[j];
            }
            dir_deriv = dot(grad.data(), p.data(), d);
            if (!std::isfinite(dir_deriv) || dir_deriv >= 0.0) {
                set_identity(H, d, 1.0);
                has_curvature = false;
                set_steepest_descent();
                dir_deriv = -(grad_norm * grad_norm);
            }
        }

        double init_alpha = (!has_curvature) ? (1.0 / std::max(1.0, grad_norm)) : 1.0;
        double fx_new = fx;
        double step = backtracking_line_search_core(
            eval, x, fx, p, dir_deriv, init_alpha, opts, x_new, fx_new);

        if (step == 0.0 && has_curvature) {
            set_identity(H, d, 1.0);
            has_curvature = false;
            set_steepest_descent();
            dir_deriv = -(grad_norm * grad_norm);
            init_alpha = 1.0 / std::max(1.0, grad_norm);
            step = backtracking_line_search_core(
                eval, x, fx, p, dir_deriv, init_alpha, opts, x_new, fx_new);
        }

        if (step == 0.0) {
            break;
        }

        numerical_gradient_core(eval, x_new, fx_new, opts, grad_new);
        const double new_grad_norm = std::sqrt(dot(grad_new.data(), grad_new.data(), d));

        if (std::isfinite(new_grad_norm)) {
            double sy = 0.0;
            double yy = 0.0;
            double ss = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                s[j] = x_new[j] - x[j];
                y[j] = grad_new[j] - grad[j];
                sy += s[j] * y[j];
                yy += y[j] * y[j];
                ss += s[j] * s[j];
            }

            if (std::isfinite(sy) && std::isfinite(yy) &&
                yy > opts.curv_yy_min &&
                sy > opts.curv_rel_min * std::sqrt(ss * yy)) {
                if (!has_curvature) {
                    const double gamma = std::clamp(sy / yy, 1e-12, 1e12);
                    set_identity(H, d, gamma);
                }

                matvec(H, y.data(), Hy.data(), d);
                const double yHy = dot(y.data(), Hy.data(), d);
                const double rho = 1.0 / sy;
                const double beta = rho * (1.0 + rho * yHy);

                if (std::isfinite(rho) && std::isfinite(beta)) {
                    for (std::size_t i = 0; i < d; ++i) {
                        const double si = s[i];
                        const double Hyi = Hy[i];
                        double* row = &H[i * d];
                        for (std::size_t j = i; j < d; ++j) {
                            const double updated =
                                row[j] - rho * (si * Hy[j] + Hyi * s[j]) + beta * (si * s[j]);
                            row[j] = updated;
                            H[j * d + i] = updated;
                        }
                    }
                    has_curvature = true;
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

    return {std::move(x), std::move(x_store)};
}

} // namespace

namespace detail {

std::pair<std::vector<double>, std::vector<std::vector<double>>> bfgs_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts) {
    auto eval = [fn, ctx](const std::vector<double>& v) -> double {
        return fn(ctx, v);
    };
    return bfgs_core(eval, x0, opts);
}

std::pair<std::vector<float>, std::vector<std::vector<float>>> bfgs_f32_impl(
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

    auto [best_d, hist_d] = bfgs_core(eval, std::move(x0_d), f32_opts);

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

} // namespace bfgs