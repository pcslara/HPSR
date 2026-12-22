#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ast.h"

namespace tape_grad_detail {

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define HPSR_TAPE_HAS_X86_SIMD 1
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
using V4d = double __attribute__((vector_size(32)));
using V8f = float  __attribute__((vector_size(32)));
using VecUnaryF64  = V4d (*)(V4d);
using VecBinaryF64 = V4d (*)(V4d, V4d);
using VecUnaryF32  = V8f (*)(V8f);
using VecBinaryF32 = V8f (*)(V8f, V8f);
#pragma GCC diagnostic pop
#else
#define HPSR_TAPE_HAS_X86_SIMD 0
#endif

enum MathIdx : std::size_t {
    M_EXP = 0,
    M_LOG = 1,
    M_SIN = 2,
    M_COS = 3,
    M_TANH = 4,
    M_ERF  = 5
};

struct LibmvecCache {
    bool hasAvx2 = false;
#if HPSR_TAPE_HAS_X86_SIMD
    VecUnaryF64  u64[6]{};
    VecBinaryF64 pow64 = nullptr;
    VecUnaryF32  u32[6]{};
    VecBinaryF32 pow32 = nullptr;
#endif

    static const LibmvecCache& instance() noexcept {
        static const LibmvecCache tbl = init();
        return tbl;
    }

private:
    static LibmvecCache init() noexcept {
        LibmvecCache t;
#if HPSR_TAPE_HAS_X86_SIMD
        __builtin_cpu_init();
        t.hasAvx2 = __builtin_cpu_supports("avx2");
        if (!t.hasAvx2) return t;

        void* h = dlopen("libmvec.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libmvec.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return t;

        auto sym = [h](const char* name) -> void* { return dlsym(h, name); };
        t.u64[M_EXP]  = reinterpret_cast<VecUnaryF64>(sym("_ZGVdN4v_exp"));
        t.u64[M_LOG]  = reinterpret_cast<VecUnaryF64>(sym("_ZGVdN4v_log"));
        t.u64[M_SIN]  = reinterpret_cast<VecUnaryF64>(sym("_ZGVdN4v_sin"));
        t.u64[M_COS]  = reinterpret_cast<VecUnaryF64>(sym("_ZGVdN4v_cos"));
        t.u64[M_TANH] = reinterpret_cast<VecUnaryF64>(sym("_ZGVdN4v_tanh"));
        t.u64[M_ERF]  = reinterpret_cast<VecUnaryF64>(sym("_ZGVdN4v_erf"));
        t.pow64       = reinterpret_cast<VecBinaryF64>(sym("_ZGVdN4vv_pow"));

        t.u32[M_EXP]  = reinterpret_cast<VecUnaryF32>(sym("_ZGVdN8v_expf"));
        t.u32[M_LOG]  = reinterpret_cast<VecUnaryF32>(sym("_ZGVdN8v_logf"));
        t.u32[M_SIN]  = reinterpret_cast<VecUnaryF32>(sym("_ZGVdN8v_sinf"));
        t.u32[M_COS]  = reinterpret_cast<VecUnaryF32>(sym("_ZGVdN8v_cosf"));
        t.u32[M_TANH] = reinterpret_cast<VecUnaryF32>(sym("_ZGVdN8v_tanhf"));
        t.u32[M_ERF]  = reinterpret_cast<VecUnaryF32>(sym("_ZGVdN8v_erff"));
        t.pow32       = reinterpret_cast<VecBinaryF32>(sym("_ZGVdN8vv_powf"));
#endif
        return t;
    }
};

#if HPSR_TAPE_HAS_X86_SIMD
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"

__attribute__((target("avx2")))
inline void applyVecUnaryF64(VecUnaryF64 vfn, double (*sfn)(double),
                             const double* __restrict__ src,
                             double* __restrict__ dst,
                             std::size_t len) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        V4d x;
        std::memcpy(&x, src + i, sizeof(x));
        V4d y = vfn(x);
        std::memcpy(dst + i, &y, sizeof(y));
    }
    for (; i < len; ++i) dst[i] = sfn(src[i]);
}

__attribute__((target("avx2")))
inline void applyVecBinaryF64(VecBinaryF64 vfn, double (*sfn)(double, double),
                              const double* __restrict__ a,
                              const double* __restrict__ b,
                              double* __restrict__ dst,
                              std::size_t len) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        V4d va, vb;
        std::memcpy(&va, a + i, sizeof(va));
        std::memcpy(&vb, b + i, sizeof(vb));
        V4d y = vfn(va, vb);
        std::memcpy(dst + i, &y, sizeof(y));
    }
    for (; i < len; ++i) dst[i] = sfn(a[i], b[i]);
}

__attribute__((target("avx2")))
inline void applyVecUnaryF32(VecUnaryF32 vfn, float (*sfn)(float),
                             const float* __restrict__ src,
                             float* __restrict__ dst,
                             std::size_t len) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        V8f x;
        std::memcpy(&x, src + i, sizeof(x));
        V8f y = vfn(x);
        std::memcpy(dst + i, &y, sizeof(y));
    }
    for (; i < len; ++i) dst[i] = sfn(src[i]);
}

__attribute__((target("avx2")))
inline void applyVecBinaryF32(VecBinaryF32 vfn, float (*sfn)(float, float),
                              const float* __restrict__ a,
                              const float* __restrict__ b,
                              float* __restrict__ dst,
                              std::size_t len) noexcept {
    std::size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        V8f va, vb;
        std::memcpy(&va, a + i, sizeof(va));
        std::memcpy(&vb, b + i, sizeof(vb));
        V8f y = vfn(va, vb);
        std::memcpy(dst + i, &y, sizeof(y));
    }
    for (; i < len; ++i) dst[i] = sfn(a[i], b[i]);
}

#pragma GCC diagnostic pop
#endif

template <typename T>
inline void evalUnaryMath(MathIdx idx, T (*sfn)(T),
                          const T* __restrict__ src,
                          T* __restrict__ dst,
                          std::size_t len) noexcept {
#if HPSR_TAPE_HAS_X86_SIMD
    const auto& tbl = LibmvecCache::instance();
    if (tbl.hasAvx2) {
        if constexpr (std::is_same_v<T, double>) {
            if (tbl.u64[idx]) { applyVecUnaryF64(tbl.u64[idx], sfn, src, dst, len); return; }
        } else {
            if (tbl.u32[idx]) { applyVecUnaryF32(tbl.u32[idx], sfn, src, dst, len); return; }
        }
    }
#endif
    for (std::size_t i = 0; i < len; ++i) dst[i] = sfn(src[i]);
}

template <typename T>
inline void evalPowMath(const T* __restrict__ a,
                        const T* __restrict__ b,
                        T* __restrict__ dst,
                        std::size_t len) noexcept {
    auto sfn = [](T x, T y) -> T { return std::pow(x, y); };
#if HPSR_TAPE_HAS_X86_SIMD
    const auto& tbl = LibmvecCache::instance();
    if (tbl.hasAvx2) {
        if constexpr (std::is_same_v<T, double>) {
            if (tbl.pow64) { applyVecBinaryF64(tbl.pow64, static_cast<double(*)(double,double)>(&::pow), a, b, dst, len); return; }
        } else {
            if (tbl.pow32) { applyVecBinaryF32(tbl.pow32, static_cast<float(*)(float,float)>(&::powf), a, b, dst, len); return; }
        }
    }
#endif
    for (std::size_t i = 0; i < len; ++i) dst[i] = sfn(a[i], b[i]);
}

} // namespace tape_grad_detail

// =============================================================================
// TapeGrad<T>: Reverse-Mode AD em blocos residentes em L1d (T = double | float)
// Constantes na mesma ordem DFS esquerda->direita de Individual::getConstants().
// Nao compartilhar instancias entre threads OpenMP.
// =============================================================================
template <typename T = double>
class TapeGrad {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>,
                  "TapeGrad suporta apenas double ou float.");

public:
    explicit TapeGrad(const BaseNode* root) {
        if (!root) throw std::invalid_argument("TapeGrad: AST nula.");
        build(root);
        planHoisting();
        val_.resize(tape_.size());
        adj_.resize(tape_.size());
        valPtr_.resize(tape_.size(), nullptr);
        cBuf_.resize(static_cast<std::size_t>(nConst_));
    }

    int numConstants() const noexcept { return nConst_; }

    // Pre-computa uma unica vez todas as subarvores independentes de constantes (!need).
    void prepare(const T* const* X, std::size_t n) {
        hoistedX_ = X;
        hoistedN_ = n;
        hoistReady_ = false;
        if (n == 0 || numHoistRoots_ == 0 || n > kMaxHoistN) return;

        hoisted_.resize(static_cast<std::size_t>(numHoistRoots_));
        for (auto& buf : hoisted_) buf.resize(n);

        for (std::size_t start = 0; start < n; start += kBlock) {
            const std::size_t len = std::min<std::size_t>(kBlock, n - start);
            for (std::size_t t = 0; t < tape_.size(); ++t) {
                const Op& o = tape_[t];
                if (o.need) continue;
                if (o.k == K::Var) {
                    valPtr_[t] = X[o.idx] + start;
                    continue;
                }
                T* __restrict__ v = val_[t].data;
                evalNodeForward(o, v, len);
                valPtr_[t] = v;
                if (o.hoistSlot >= 0) {
                    std::memcpy(hoisted_[static_cast<std::size_t>(o.hoistSlot)].data() + start,
                                v, len * sizeof(T));
                }
            }
        }
        hoistReady_ = true;
    }

    // Retorna o MSE e preenche grad (sempre acumulado em double).
    double operator()(const T* const* X, const T* Y, std::size_t n,
                      const std::vector<double>& c, std::vector<double>& grad) {
        if (c.size() != static_cast<std::size_t>(nConst_)) {
            throw std::invalid_argument("TapeGrad: numero de constantes incorreto.");
        }
        grad.assign(c.size(), 0.0);
        if (n == 0) return 0.0;

        for (std::size_t k = 0; k < c.size(); ++k) {
            cBuf_[k] = static_cast<T>(c[k]);
        }

        if (numHoistRoots_ > 0 && (!hoistReady_ || hoistedX_ != X || hoistedN_ != n)) {
            prepare(X, n);
        }

        const std::size_t root = tape_.size() - 1;
        const bool rootNeedsGrad = tape_[root].need;
        double sse = 0.0;

        for (std::size_t start = 0; start < n; start += kBlock) {
            const std::size_t len = std::min<std::size_t>(kBlock, n - start);
            forwardBlock(X, start, len);

            const T* __restrict__ yPred = valPtr_[root];
            const T* __restrict__ yTrue = Y + start;
            T* __restrict__ dRoot = adj_[root].data;

            for (std::size_t i = 0; i < len; ++i) {
                const T r = yPred[i] - yTrue[i];
                sse += static_cast<double>(r) * static_cast<double>(r);
                dRoot[i] = T(2) * r;
            }

            if (rootNeedsGrad) {
                backwardBlock(len, grad);
            }
        }

        const double invN = 1.0 / static_cast<double>(n);
        for (double& g : grad) g *= invN;
        return sse * invN;
    }

private:
    static constexpr std::size_t kBlock = 64;        // 512B/no em F64, 256B/no em F32 (residente em L1d)
    static constexpr std::size_t kMaxHoistN = 65536; // protege RAM em datasets gigantes

    struct alignas(32) BlockBuf {
        T data[kBlock];
    };

    enum class K : std::uint8_t {
        Var, Const,
        Add, Sub, Mul, Div, Pow,
        Neg, Abs, Square, Cube, Sqrt, Inv, Relu,
        Exp, Log, Sin, Cos, Tanh, Erf
    };

    struct Op {
        K k = K::Var;
        int a = -1;
        int b = -1;
        int idx = -1;
        int hoistSlot = -1;
        bool need = false;
    };

    std::vector<Op> tape_;
    std::vector<BlockBuf> val_;
    std::vector<BlockBuf> adj_;
    std::vector<const T*> valPtr_;
    std::vector<T> cBuf_;

    std::vector<std::vector<T>> hoisted_;
    const T* const* hoistedX_ = nullptr;
    std::size_t hoistedN_ = 0;
    int numHoistRoots_ = 0;
    bool hoistReady_ = false;
    int nConst_ = 0;

    int push(K k, int a, int b, int idx, bool need) {
        tape_.push_back({k, a, b, idx, -1, need});
        return static_cast<int>(tape_.size()) - 1;
    }

    template <class U>
    static bool is(const BaseNode* n) noexcept {
        return dynamic_cast<const U*>(n) != nullptr;
    }

    int build(const BaseNode* n) {
        if (auto* v = dynamic_cast<const VariableNode*>(n)) {
            return push(K::Var, -1, -1, v->id, false);
        }
        if (is<ConstantNode>(n)) {
            return push(K::Const, -1, -1, nConst_++, true);
        }
        if (auto* bin = dynamic_cast<const BinaryNode*>(n)) {
            const int a = build(bin->left);
            const int b = build(bin->right);
            K k = K::Add;
            if (is<AddNode>(n))      k = K::Add;
            else if (is<SubNode>(n)) k = K::Sub;
            else if (is<MulNode>(n)) k = K::Mul;
            else if (is<DivNode>(n)) k = K::Div;
            else if (is<PowNode>(n)) k = K::Pow;
            else throw std::runtime_error("TapeGrad: operador binario nao suportado.");
            return push(k, a, b, -1, tape_[static_cast<std::size_t>(a)].need ||
                                     tape_[static_cast<std::size_t>(b)].need);
        }
        if (auto* un = dynamic_cast<const UnaryNode*>(n)) {
            const int a = build(un->child);
            K k = K::Neg;
            if (is<NegNode>(n))         k = K::Neg;
            else if (is<AbsNode>(n))    k = K::Abs;
            else if (is<SquareNode>(n)) k = K::Square;
            else if (is<CubeNode>(n))   k = K::Cube;
            else if (is<SqrtNode>(n))   k = K::Sqrt;
            else if (is<InvNode>(n))    k = K::Inv;
            else if (is<ReluNode>(n))   k = K::Relu;
            else if (is<ExpNode>(n))    k = K::Exp;
            else if (is<LogNode>(n))    k = K::Log;
            else if (is<SinNode>(n))    k = K::Sin;
            else if (is<CosNode>(n))    k = K::Cos;
            else if (is<TanhNode>(n))   k = K::Tanh;
            else if (is<ErfNode>(n))    k = K::Erf;
            else throw std::runtime_error("TapeGrad: operador unario nao suportado.");
            return push(k, a, -1, -1, tape_[static_cast<std::size_t>(a)].need);
        }
        throw std::runtime_error("TapeGrad: no AST nao suportado.");
    }

    void planHoisting() {
        numHoistRoots_ = 0;
        for (const Op& p : tape_) {
            if (!p.need) continue;
            auto tryMark = [&](int childIdx) {
                if (childIdx < 0) return;
                Op& ch = tape_[static_cast<std::size_t>(childIdx)];
                if (!ch.need && ch.k != K::Var && ch.hoistSlot < 0) {
                    ch.hoistSlot = numHoistRoots_++;
                }
            };
            tryMark(p.a);
            tryMark(p.b);
        }
    }

    void evalNodeForward(const Op& o, T* __restrict__ v, std::size_t len) const noexcept {
        if (o.k == K::Const) {
            const T cv = cBuf_[static_cast<std::size_t>(o.idx)];
            for (std::size_t i = 0; i < len; ++i) v[i] = cv;
            return;
        }
        const T* __restrict__ a = (o.a >= 0) ? valPtr_[static_cast<std::size_t>(o.a)] : nullptr;
        const T* __restrict__ b = (o.b >= 0) ? valPtr_[static_cast<std::size_t>(o.b)] : nullptr;

        using namespace tape_grad_detail;
        switch (o.k) {
            case K::Add:    for (std::size_t i = 0; i < len; ++i) v[i] = a[i] + b[i]; break;
            case K::Sub:    for (std::size_t i = 0; i < len; ++i) v[i] = a[i] - b[i]; break;
            case K::Mul:    for (std::size_t i = 0; i < len; ++i) v[i] = a[i] * b[i]; break;
            case K::Div:    for (std::size_t i = 0; i < len; ++i) v[i] = a[i] / b[i]; break;
            case K::Pow:    evalPowMath(a, b, v, len); break;
            case K::Neg:    for (std::size_t i = 0; i < len; ++i) v[i] = -a[i]; break;
            case K::Abs:    for (std::size_t i = 0; i < len; ++i) v[i] = std::abs(a[i]); break;
            case K::Square: for (std::size_t i = 0; i < len; ++i) v[i] = a[i] * a[i]; break;
            case K::Cube:   for (std::size_t i = 0; i < len; ++i) v[i] = (a[i] * a[i]) * a[i]; break;
            case K::Sqrt:   for (std::size_t i = 0; i < len; ++i) v[i] = std::sqrt(a[i]); break;
            case K::Inv:    for (std::size_t i = 0; i < len; ++i) v[i] = T(1) / a[i]; break;
            case K::Relu:   for (std::size_t i = 0; i < len; ++i) v[i] = (a[i] < T(0)) ? T(0) : a[i]; break;
            case K::Exp:    evalUnaryMath<T>(M_EXP,  static_cast<T(*)(T)>(&std::exp),  a, v, len); break;
            case K::Log:    evalUnaryMath<T>(M_LOG,  static_cast<T(*)(T)>(&std::log),  a, v, len); break;
            case K::Sin:    evalUnaryMath<T>(M_SIN,  static_cast<T(*)(T)>(&std::sin),  a, v, len); break;
            case K::Cos:    evalUnaryMath<T>(M_COS,  static_cast<T(*)(T)>(&std::cos),  a, v, len); break;
            case K::Tanh:   evalUnaryMath<T>(M_TANH, static_cast<T(*)(T)>(&std::tanh), a, v, len); break;
            case K::Erf:    evalUnaryMath<T>(M_ERF, static_cast<T(*)(T)>(&std::erf), a, v, len); break;
            default: break;
        }
    }

    void forwardBlock(const T* const* X, std::size_t start, std::size_t len) noexcept {
        for (std::size_t t = 0; t < tape_.size(); ++t) {
            const Op& o = tape_[t];
            if (hoistReady_ && !o.need) {
                if (o.hoistSlot >= 0) {
                    valPtr_[t] = hoisted_[static_cast<std::size_t>(o.hoistSlot)].data() + start;
                } else if (o.k == K::Var) {
                    valPtr_[t] = X[o.idx] + start;
                }
                continue;
            }
            if (o.k == K::Var) {
                valPtr_[t] = X[o.idx] + start;
                continue;
            }
            T* __restrict__ v = val_[t].data;
            evalNodeForward(o, v, len);
            valPtr_[t] = v;
        }
    }

    void backwardBlock(std::size_t len, std::vector<double>& grad) noexcept {
        using namespace tape_grad_detail;
        for (std::size_t t = tape_.size(); t-- > 0;) {
            const Op& o = tape_[t];
            if (!o.need) continue;

            const T* __restrict__ d = adj_[t].data;
            if (o.k == K::Const) {
                double sum = 0.0;
                for (std::size_t i = 0; i < len; ++i) sum += static_cast<double>(d[i]);
                grad[static_cast<std::size_t>(o.idx)] += sum;
                continue;
            }

            const T* __restrict__ v  = valPtr_[t];
            const T* __restrict__ a  = valPtr_[static_cast<std::size_t>(o.a)];
            T* __restrict__ da       = adj_[static_cast<std::size_t>(o.a)].data;
            const bool na            = tape_[static_cast<std::size_t>(o.a)].need;
            const T* __restrict__ b  = (o.b >= 0) ? valPtr_[static_cast<std::size_t>(o.b)] : nullptr;
            T* __restrict__ db       = (o.b >= 0) ? adj_[static_cast<std::size_t>(o.b)].data : nullptr;
            const bool nb            = (o.b >= 0) && tape_[static_cast<std::size_t>(o.b)].need;

            switch (o.k) {
                case K::Add:
                    if (na) for (std::size_t i = 0; i < len; ++i) da[i] = d[i];
                    if (nb) for (std::size_t i = 0; i < len; ++i) db[i] = d[i];
                    break;
                case K::Sub:
                    if (na) for (std::size_t i = 0; i < len; ++i) da[i] = d[i];
                    if (nb) for (std::size_t i = 0; i < len; ++i) db[i] = -d[i];
                    break;
                case K::Mul:
                    if (na) for (std::size_t i = 0; i < len; ++i) da[i] = d[i] * b[i];
                    if (nb) for (std::size_t i = 0; i < len; ++i) db[i] = d[i] * a[i];
                    break;
                case K::Div:
                    if (na && nb) {
                        for (std::size_t i = 0; i < len; ++i) {
                            const T t0 = d[i] / b[i];
                            da[i] = t0;
                            db[i] = -t0 * v[i];
                        }
                    } else if (na) {
                        for (std::size_t i = 0; i < len; ++i) da[i] = d[i] / b[i];
                    } else if (nb) {
                        for (std::size_t i = 0; i < len; ++i) db[i] = -d[i] * v[i] / b[i];
                    }
                    break;
                case K::Pow:
                    if (na) {
                        for (std::size_t i = 0; i < len; ++i) {
                            if (a[i] != T(0)) {
                                da[i] = d[i] * b[i] * (v[i] / a[i]);
                            } else if (b[i] == T(1)) {
                                da[i] = d[i];
                            } else if (b[i] > T(1) || b[i] == T(0)) {
                                da[i] = T(0);
                            } else {
                                da[i] = d[i] * b[i] * std::pow(a[i], b[i] - T(1));
                            }
                        }
                    }
                    if (nb) {
                        evalUnaryMath<T>(M_LOG, static_cast<T(*)(T)>(&std::log), a, db, len);
                        for (std::size_t i = 0; i < len; ++i) {
                            db[i] = (a[i] > T(0)) ? (d[i] * v[i] * db[i]) : T(0);
                        }
                    }
                    break;
                case K::Neg:
                    for (std::size_t i = 0; i < len; ++i) da[i] = -d[i];
                    break;
                case K::Abs:
                    for (std::size_t i = 0; i < len; ++i) {
                        da[i] = (a[i] > T(0)) ? d[i] : ((a[i] < T(0)) ? -d[i] : T(0));
                    }
                    break;
                case K::Square:
                    for (std::size_t i = 0; i < len; ++i) da[i] = d[i] * (T(2) * a[i]);
                    break;
                case K::Cube:
                    for (std::size_t i = 0; i < len; ++i) da[i] = d[i] * (T(3) * a[i] * a[i]);
                    break;
                case K::Sqrt:
                    for (std::size_t i = 0; i < len; ++i) {
                        da[i] = (v[i] > T(0)) ? (d[i] * T(0.5) / v[i]) : T(0);
                    }
                    break;
                case K::Inv:
                    for (std::size_t i = 0; i < len; ++i) da[i] = -d[i] * (v[i] * v[i]);
                    break;
                case K::Relu:
                    for (std::size_t i = 0; i < len; ++i) da[i] = (a[i] > T(0)) ? d[i] : T(0);
                    break;
                case K::Exp:
                    for (std::size_t i = 0; i < len; ++i) da[i] = d[i] * v[i];
                    break;
                case K::Log:
                    for (std::size_t i = 0; i < len; ++i) da[i] = d[i] / a[i];
                    break;
                case K::Sin:
                    evalUnaryMath<T>(M_COS, static_cast<T(*)(T)>(&std::cos), a, da, len);
                    for (std::size_t i = 0; i < len; ++i) da[i] *= d[i];
                    break;
                case K::Cos:
                    evalUnaryMath<T>(M_SIN, static_cast<T(*)(T)>(&std::sin), a, da, len);
                    for (std::size_t i = 0; i < len; ++i) da[i] = -d[i] * da[i];
                    break;
                case K::Tanh:
                    for (std::size_t i = 0; i < len; ++i) da[i] = d[i] * (T(1) - v[i] * v[i]);
                    break;
                case K::Erf: {
                    constexpr T kTwoOverSqrtPi = static_cast<T>(1.12837916709551257390);
                    alignas(32) T negSq[kBlock];
                    for (std::size_t i = 0; i < len; ++i) negSq[i] = -(a[i] * a[i]);
                    evalUnaryMath<T>(M_EXP, static_cast<T(*)(T)>(&std::exp), negSq, da, len);
                    for (std::size_t i = 0; i < len; ++i) da[i] = d[i] * (kTwoOverSqrtPi * da[i]);
                    break;
                }
                default:
                    break;
            }
        }
    }
};