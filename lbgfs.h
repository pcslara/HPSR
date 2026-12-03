#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace lbgfs {

namespace detail {

inline double dot(const double* a, const double* b, std::size_t n) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy(double alpha, const double* x, double* y, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

template <typename Func>
void numerical_gradient_inplace(const Func& f,
                                std::vector<double>& x,
                                std::vector<double>& grad) {
    // Passo ótimo p/ diferenças centrais em double (~cbrt(DBL_EPSILON))
    constexpr double kEpsBase = 1e-6;
    const std::size_t n = x.size();
    grad.resize(n);

    for (std::size_t i = 0; i < n; ++i) {
        const double orig = x[i];
        const double h = kEpsBase * std::max(1.0, std::abs(orig));

        x[i] = orig + h;
        const double f_plus = f(x);

        x[i] = orig - h;
        const double f_minus = f(x);

        x[i] = orig;
        grad[i] = (f_plus - f_minus) / (2.0 * h);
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
    // Inicia com p = -grad; pela linearidade de H_k, resulta diretamente em p = -H_k * grad
    for (std::size_t j = 0; j < d; ++j) {
        p[j] = -grad[j];
    }

    const std::size_t oldest = (head + cap - count) % cap;

    // Loop reverso: do par mais recente ao mais antigo
    for (std::size_t k = count; k-- > 0;) {
        const std::size_t slot = (oldest + k) % cap;
        const double* s = &S[slot * d];
        const double* y = &Y[slot * d];

        const double a = rho[slot] * dot(s, p.data(), d);
        alpha_buf[k] = a;
        axpy(-a, y, p.data(), d);
    }

    // Escalonamento inicial H_k^0 = gamma * I
    for (std::size_t j = 0; j < d; ++j) {
        p[j] *= gamma;
    }

    // Loop direto: do par mais antigo ao mais recente
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t slot = (oldest + k) % cap;
        const double* s = &S[slot * d];
        const double* y = &Y[slot * d];

        const double beta = rho[slot] * dot(y, p.data(), d);
        axpy(alpha_buf[k] - beta, s, p.data(), d);
    }
}

template <typename Func>
double backtracking_line_search(const Func& f,
                                const std::vector<double>& x,
                                double fx,
                                const std::vector<double>& p,
                                double dir_deriv,
                                double init_alpha,
                                std::vector<double>& x_new,
                                double& fx_new,
                                double rho = 0.5,
                                double c1 = 1e-4,
                                int max_ls_iter = 30) {
    if (!std::isfinite(dir_deriv) || dir_deriv >= 0.0) {
        return 0.0;
    }

    const std::size_t d = x.size();
    double alpha = init_alpha;

    for (int iter = 0; iter < max_ls_iter && alpha >= 1e-12; ++iter) {
        for (std::size_t j = 0; j < d; ++j) {
            x_new[j] = x[j] + alpha * p[j];
        }

        const double candidate_fx = f(x_new);
        if (std::isfinite(candidate_fx) && candidate_fx <= fx + c1 * alpha * dir_deriv) {
            fx_new = candidate_fx;
            return alpha;
        }
        alpha *= rho;
    }

    return 0.0;
}

} // namespace detail

template <typename Func>
std::vector<double> numerical_gradient(const Func& f, const std::vector<double>& x) {
    std::vector<double> x_buf = x;
    std::vector<double> grad;
    detail::numerical_gradient_inplace(f, x_buf, grad);
    return grad;
}

template <typename Func>
std::pair<std::vector<double>, std::vector<std::vector<double>>> L_bfgs(
    const Func& f,
    const std::vector<double>& x0,
    int max_it = 100,
    int m = 10,
    double tol = 1e-5,
    bool record_history = false
) {
    const std::size_t d = x0.size();
    std::vector<double> x = x0;
    std::vector<std::vector<double>> x_store;

    if (d == 0 || max_it <= 0) {
        return {std::move(x), std::move(x_store)};
    }

    double fx = f(x);
    if (!std::isfinite(fx)) {
        return {std::move(x), std::move(x_store)};
    }

    std::vector<double> grad(d);
    detail::numerical_gradient_inplace(f, x, grad);
    double grad_norm = std::sqrt(detail::dot(grad.data(), grad.data(), d));
    if (!std::isfinite(grad_norm)) {
        return {std::move(x), std::move(x_store)};
    }

    if (record_history) {
        x_store.reserve(static_cast<std::size_t>(max_it) + 1);
        x_store.push_back(x);
    }

    const std::size_t cap = (m > 0) ? static_cast<std::size_t>(m) : 0;

    // Buffers pré-alocados (sem alocações dinâmicas dentro do loop)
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

    for (int it = 0; it < max_it && grad_norm > tol; ++it) {
        double dir_deriv = 0.0;
        if (count == 0) {
            set_steepest_descent();
            dir_deriv = -(grad_norm * grad_norm);
        } else {
            detail::two_loop_direction(grad, S, Y, rho, alpha_buf,
                                       gamma, d, cap, head, count, p);
            dir_deriv = detail::dot(grad.data(), p.data(), d);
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
        double step = detail::backtracking_line_search(
            f, x, fx, p, dir_deriv, init_alpha, x_new, fx_new);

        // Se a direção quase-Newton travou, tenta reiniciar com descida mais íngreme
        if (step == 0.0 && count > 0) {
            count = 0;
            head = 0;
            gamma = 1.0;
            set_steepest_descent();
            dir_deriv = -(grad_norm * grad_norm);
            init_alpha = 1.0 / std::max(1.0, grad_norm);
            step = detail::backtracking_line_search(
                f, x, fx, p, dir_deriv, init_alpha, x_new, fx_new);
        }

        if (step == 0.0) {
            break;
        }

        detail::numerical_gradient_inplace(f, x_new, grad_new);
        const double new_grad_norm = std::sqrt(detail::dot(grad_new.data(), grad_new.data(), d));

        // Atualiza histórico (s_k, y_k) escrevendo direto no próximo slot do ring buffer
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

            // Só aceita o par se a curvatura for estritamente positiva e bem condicionada
            if (std::isfinite(sy) && std::isfinite(yy) &&
                yy > 1e-24 && sy > 1e-12 * std::sqrt(ss * yy)) {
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

        if (record_history) {
            x_store.push_back(x);
        }

        if (!std::isfinite(grad_norm)) {
            break;
        }
    }

    return {std::move(x), std::move(x_store)};
}

} // namespace lbgfs
