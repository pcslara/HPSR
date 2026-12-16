#include "nelder_mead.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace nelder_mead {

Options Options::forF64(int max_it, double tol, bool record_history) noexcept {
    Options o;
    o.max_it = max_it;
    o.f_tol = tol;
    o.x_tol = tol;
    o.record_history = record_history;
    o.eval_precision = EvalPrecision::F64;
    o.alpha = 1.0;
    o.gamma = 2.0;
    o.rho = 0.5;
    o.sigma = 0.5;
    o.init_step_rel = 0.05;
    o.init_step_abs = 0.025;
    return o;
}

Options Options::forF32(int max_it, double tol, bool record_history) noexcept {
    Options o;
    o.max_it = max_it;
    o.f_tol = tol;
    o.x_tol = tol;
    o.record_history = record_history;
    o.eval_precision = EvalPrecision::F32;
    o.alpha = 1.0;
    o.gamma = 2.0;
    o.rho = 0.5;
    o.sigma = 0.5;
    o.init_step_rel = 0.08;
    o.init_step_abs = 0.05;
    return o;
}

namespace {

inline double quantizeScalar(double v, EvalPrecision p) noexcept {
    return (p == EvalPrecision::F32) ? static_cast<double>(static_cast<float>(v)) : v;
}

inline void quantizeVec(std::vector<double>& v, EvalPrecision p) noexcept {
    if (p == EvalPrecision::F32) {
        for (double& x : v) {
            x = static_cast<double>(static_cast<float>(x));
        }
    }
}

template <typename EvalFn>
inline double safeEval(const EvalFn& eval, const std::vector<double>& x) {
    const double val = eval(x);
    return std::isfinite(val) ? val : std::numeric_limits<double>::infinity();
}

template <typename EvalFn>
std::pair<std::vector<double>, std::vector<std::vector<double>>> nelder_mead_core(
    const EvalFn& eval,
    std::vector<double> x0,
    const Options& opts) {
    const std::size_t d = x0.size();
    std::vector<std::vector<double>> x_store;

    if (d == 0 || opts.max_it <= 0) {
        return {std::move(x0), std::move(x_store)};
    }

    quantizeVec(x0, opts.eval_precision);

    const std::size_t n_verts = d + 1;
    std::vector<std::vector<double>> simplex(n_verts, x0);
    std::vector<double> fvals(n_verts, std::numeric_limits<double>::infinity());

    // Vertice 0 = x0; vertices 1..d perturbam cada coordenada
    fvals[0] = safeEval(eval, simplex[0]);
    for (std::size_t i = 0; i < d; ++i) {
        const double base = x0[i];
        const double step = (std::abs(base) > 1e-12)
                                ? (opts.init_step_rel * std::abs(base))
                                : opts.init_step_abs;
        simplex[i + 1][i] = quantizeScalar(base + step, opts.eval_precision);
        if (simplex[i + 1][i] == base) {
            simplex[i + 1][i] = quantizeScalar(base + opts.init_step_abs, opts.eval_precision);
        }
        fvals[i + 1] = safeEval(eval, simplex[i + 1]);
    }

    std::vector<std::size_t> order(n_verts);
    std::iota(order.begin(), order.end(), 0);

    auto sort_simplex = [&]() {
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return fvals[a] < fvals[b];
        });
    };

    sort_simplex();

    if (opts.record_history) {
        x_store.reserve(static_cast<std::size_t>(opts.max_it) + 1);
        x_store.push_back(simplex[order[0]]);
    }

    std::vector<double> centroid(d, 0.0);
    std::vector<double> xr(d, 0.0);
    std::vector<double> xe(d, 0.0);
    std::vector<double> xc(d, 0.0);

    for (int it = 0; it < opts.max_it; ++it) {
        const std::size_t best_idx = order[0];
        const std::size_t second_worst_idx = order[n_verts - 2];
        const std::size_t worst_idx = order[n_verts - 1];

        const double f_best = fvals[best_idx];
        const double f_second_worst = fvals[second_worst_idx];
        const double f_worst = fvals[worst_idx];

        if (!std::isfinite(f_best)) {
            break;
        }

        // Criterio de parada por spread de f e diametro do simplex
        if (std::isfinite(f_worst) && (f_worst - f_best) <= opts.f_tol) {
            double max_dx = 0.0;
            const auto& x_best = simplex[best_idx];
            for (std::size_t k = 1; k < n_verts; ++k) {
                const auto& vk = simplex[order[k]];
                for (std::size_t j = 0; j < d; ++j) {
                    max_dx = std::max(max_dx, std::abs(vk[j] - x_best[j]));
                }
            }
            if (max_dx <= opts.x_tol) {
                break;
            }
        }

        // Centroide dos d melhores vertices (excluindo o pior)
        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (std::size_t k = 0; k < d; ++k) {
            const auto& vk = simplex[order[k]];
            for (std::size_t j = 0; j < d; ++j) {
                centroid[j] += vk[j];
            }
        }
        const double inv_d = 1.0 / static_cast<double>(d);
        for (std::size_t j = 0; j < d; ++j) {
            centroid[j] *= inv_d;
        }

        const auto& x_worst = simplex[worst_idx];

        // 1. Reflexao: xr = c + alpha * (c - x_worst)
        for (std::size_t j = 0; j < d; ++j) {
            xr[j] = quantizeScalar(centroid[j] + opts.alpha * (centroid[j] - x_worst[j]),
                                   opts.eval_precision);
        }
        const double fr = safeEval(eval, xr);

        if (fr < f_best) {
            // 2. Expansao: xe = c + gamma * (xr - c)
            for (std::size_t j = 0; j < d; ++j) {
                xe[j] = quantizeScalar(centroid[j] + opts.gamma * (xr[j] - centroid[j]),
                                       opts.eval_precision);
            }
            const double fe = safeEval(eval, xe);
            if (fe < fr) {
                simplex[worst_idx] = xe;
                fvals[worst_idx] = fe;
            } else {
                simplex[worst_idx] = xr;
                fvals[worst_idx] = fr;
            }
        } else if (fr < f_second_worst) {
            // Aceita reflexao
            simplex[worst_idx] = xr;
            fvals[worst_idx] = fr;
        } else {
            // 3. Contracao (externa se fr < f_worst, interna caso contrario)
            bool do_shrink = false;
            if (fr < f_worst) {
                for (std::size_t j = 0; j < d; ++j) {
                    xc[j] = quantizeScalar(centroid[j] + opts.rho * (xr[j] - centroid[j]),
                                           opts.eval_precision);
                }
                const double fc = safeEval(eval, xc);
                if (fc <= fr) {
                    simplex[worst_idx] = xc;
                    fvals[worst_idx] = fc;
                } else {
                    do_shrink = true;
                }
            } else {
                for (std::size_t j = 0; j < d; ++j) {
                    xc[j] = quantizeScalar(centroid[j] + opts.rho * (x_worst[j] - centroid[j]),
                                           opts.eval_precision);
                }
                const double fc = safeEval(eval, xc);
                if (fc < f_worst) {
                    simplex[worst_idx] = xc;
                    fvals[worst_idx] = fc;
                } else {
                    do_shrink = true;
                }
            }

            // 4. Encolhimento em direcao ao melhor vertice
            if (do_shrink) {
                const auto& x_best = simplex[best_idx];
                for (std::size_t k = 1; k < n_verts; ++k) {
                    const std::size_t idx = order[k];
                    auto& vk = simplex[idx];
                    for (std::size_t j = 0; j < d; ++j) {
                        vk[j] = quantizeScalar(x_best[j] + opts.sigma * (vk[j] - x_best[j]),
                                               opts.eval_precision);
                    }
                    fvals[idx] = safeEval(eval, vk);
                }
            }
        }

        sort_simplex();

        if (opts.record_history) {
            x_store.push_back(simplex[order[0]]);
        }
    }

    return {std::move(simplex[order[0]]), std::move(x_store)};
}

} // namespace

namespace detail {

std::pair<std::vector<double>, std::vector<std::vector<double>>> nelder_mead_f64_impl(
    ObjectiveF64 fn,
    const void* ctx,
    const std::vector<double>& x0,
    const Options& opts) {
    auto eval = [fn, ctx](const std::vector<double>& v) -> double {
        return fn(ctx, v);
    };
    return nelder_mead_core(eval, x0, opts);
}

std::pair<std::vector<float>, std::vector<std::vector<float>>> nelder_mead_f32_impl(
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

    auto [best_d, hist_d] = nelder_mead_core(eval, std::move(x0_d), f32_opts);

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

} // namespace nelder_mead