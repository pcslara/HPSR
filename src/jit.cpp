#include "jit.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <dlfcn.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

struct EncodingTraits {
    int elemBytes;
    uint8_t sibScale;
    uint8_t scalarPP;
    uint8_t vecPP;
    uint8_t sseScalarPx;
    uint8_t wBit;
    uint8_t broadcastOp;
};

constexpr EncodingTraits traitsFor(Precision p) noexcept {
    if (p == Precision::F32) {
        return {4, 0x80, 2, 0, 0xF3, 0, 0x18};
    }
    return {8, 0xC0, 3, 1, 0xF2, 1, 0x19};
}

// Constantes estaticas alinhadas para operadores de hardware e AD reverso
alignas(64) constexpr double   kOneF64           = 1.0;
alignas(64) constexpr float    kOneF32           = 1.0f;
alignas(64) constexpr double   kHalfF64          = 0.5;
alignas(64) constexpr float    kHalfF32          = 0.5f;
alignas(64) constexpr double   kThreeF64         = 3.0;
alignas(64) constexpr float    kThreeF32         = 3.0f;
alignas(64) constexpr double   kTwoOverSqrtPiF64 = 1.12837916709551257389615890312154517;
alignas(64) constexpr float    kTwoOverSqrtPiF32 = 1.12837916709551257389615890312154517f;
alignas(64) constexpr uint64_t kAbsMaskF64       = 0x7FFFFFFFFFFFFFFFULL;
alignas(64) constexpr uint32_t kAbsMaskF32       = 0x7FFFFFFFU;
alignas(64) constexpr uint64_t kSignMaskF64      = 0x8000000000000000ULL;
alignas(64) constexpr uint32_t kSignMaskF32      = 0x80000000U;

// =============================================================================
// Resolucao dinamica da libmvec (glibc) + fallbacks ABI-compativeis
// =============================================================================

void* libmvecHandle() noexcept {
    static void* handle = []() -> void* {
        void* h = dlopen("libmvec.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libmvec.so", RTLD_LAZY | RTLD_LOCAL);
        return h;
    }();
    return handle;
}

void* lookupLibmvec(const char* sym) noexcept {
    void* h = libmvecHandle();
    return h ? dlsym(h, sym) : nullptr;
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"

using V4d  = double __attribute__((vector_size(32)));
using V8f  = float  __attribute__((vector_size(32)));
using V8d  = double __attribute__((vector_size(64)));
using V16f = float  __attribute__((vector_size(64)));

#define DEFINE_VEC_FALLBACK_UNARY(NAME, VEC_T, SCALAR_T, LANES, TARGET_ATTR, FN) \
    __attribute__((target(TARGET_ATTR)))                                         \
    static VEC_T NAME(VEC_T x) {                                                 \
        alignas(64) SCALAR_T in[LANES], out[LANES];                              \
        std::memcpy(in, &x, sizeof(in));                                         \
        for (int i = 0; i < LANES; ++i) out[i] = FN(in[i]);                      \
        VEC_T r;                                                                 \
        std::memcpy(&r, out, sizeof(out));                                       \
        return r;                                                                \
    }

#define DEFINE_VEC_FALLBACK_BINARY(NAME, VEC_T, SCALAR_T, LANES, TARGET_ATTR, FN) \
    __attribute__((target(TARGET_ATTR)))                                          \
    static VEC_T NAME(VEC_T a, VEC_T b) {                                         \
        alignas(64) SCALAR_T ia[LANES], ib[LANES], out[LANES];                    \
        std::memcpy(ia, &a, sizeof(ia));                                          \
        std::memcpy(ib, &b, sizeof(ib));                                          \
        for (int i = 0; i < LANES; ++i) out[i] = FN(ia[i], ib[i]);                \
        VEC_T r;                                                                  \
        std::memcpy(&r, out, sizeof(out));                                        \
        return r;                                                                 \
    }

DEFINE_VEC_FALLBACK_UNARY(fb_avx2_exp_f64,  V4d,  double, 4,  "avx2",    std::exp)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_log_f64,  V4d,  double, 4,  "avx2",    std::log)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_sin_f64,  V4d,  double, 4,  "avx2",    std::sin)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_cos_f64,  V4d,  double, 4,  "avx2",    std::cos)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_tanh_f64, V4d,  double, 4,  "avx2",    std::tanh)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_erf_f64,  V4d,  double, 4,  "avx2",    std::erf)
DEFINE_VEC_FALLBACK_BINARY(fb_avx2_pow_f64, V4d,  double, 4,  "avx2",    std::pow)

DEFINE_VEC_FALLBACK_UNARY(fb_avx2_exp_f32,  V8f,  float,  8,  "avx2",    std::exp)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_log_f32,  V8f,  float,  8,  "avx2",    std::log)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_sin_f32,  V8f,  float,  8,  "avx2",    std::sin)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_cos_f32,  V8f,  float,  8,  "avx2",    std::cos)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_tanh_f32, V8f,  float,  8,  "avx2",    std::tanh)
DEFINE_VEC_FALLBACK_UNARY(fb_avx2_erf_f32,  V8f,  float,  8,  "avx2",    std::erf)
DEFINE_VEC_FALLBACK_BINARY(fb_avx2_pow_f32, V8f,  float,  8,  "avx2",    std::pow)

DEFINE_VEC_FALLBACK_UNARY(fb_avx512_exp_f64,  V8d,  double, 8,  "avx512f", std::exp)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_log_f64,  V8d,  double, 8,  "avx512f", std::log)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_sin_f64,  V8d,  double, 8,  "avx512f", std::sin)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_cos_f64,  V8d,  double, 8,  "avx512f", std::cos)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_tanh_f64, V8d,  double, 8,  "avx512f", std::tanh)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_erf_f64,  V8d,  double, 8,  "avx512f", std::erf)
DEFINE_VEC_FALLBACK_BINARY(fb_avx512_pow_f64, V8d,  double, 8,  "avx512f", std::pow)

DEFINE_VEC_FALLBACK_UNARY(fb_avx512_exp_f32,  V16f, float,  16, "avx512f", std::exp)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_log_f32,  V16f, float,  16, "avx512f", std::log)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_sin_f32,  V16f, float,  16, "avx512f", std::sin)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_cos_f32,  V16f, float,  16, "avx512f", std::cos)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_tanh_f32, V16f, float,  16, "avx512f", std::tanh)
DEFINE_VEC_FALLBACK_UNARY(fb_avx512_erf_f32,  V16f, float,  16, "avx512f", std::erf)
DEFINE_VEC_FALLBACK_BINARY(fb_avx512_pow_f32, V16f, float,  16, "avx512f", std::pow)

#undef DEFINE_VEC_FALLBACK_UNARY
#undef DEFINE_VEC_FALLBACK_BINARY
#pragma GCC diagnostic pop
#endif

} // namespace

// =============================================================================
// JITCodeArena
// =============================================================================

JITCodeArena::JITCodeArena(std::size_t requestedCapacity) {
    const std::size_t pageSize = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    capacity_ = ((requestedCapacity + pageSize - 1) / pageSize) * pageSize;
    void* mem = mmap(nullptr, capacity_,
                     PROT_READ | PROT_WRITE | PROT_EXEC,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem != MAP_FAILED) {
        base_ = static_cast<uint8_t*>(mem);
    } else {
        base_ = nullptr;
        capacity_ = 0;
    }
}

JITCodeArena::~JITCodeArena() {
    if (base_) {
        munmap(base_, capacity_);
        base_ = nullptr;
        capacity_ = 0;
    }
}

void* JITCodeArena::allocate(std::size_t bytes, std::size_t& allocatedSlice) noexcept {
    if (!base_ || bytes == 0) return nullptr;

    if (activeCount_.load(std::memory_order_acquire) == 0) {
        offset_ = 0;
    }

    const std::size_t alignedOffset = (offset_ + (kAlignment - 1)) & ~(kAlignment - 1);
    const std::size_t alignedSize = (bytes + (kAlignment - 1)) & ~(kAlignment - 1);
    if (alignedOffset + alignedSize > capacity_) {
        return nullptr;
    }

    offset_ = alignedOffset + alignedSize;
    allocatedSlice = alignedSize;
    activeCount_.fetch_add(1, std::memory_order_relaxed);
    return base_ + alignedOffset;
}

void JITCodeArena::release() noexcept {
    activeCount_.fetch_sub(1, std::memory_order_release);
}

// =============================================================================
// JIT - Ciclo de Vida e Interface Publica
// =============================================================================

JIT::JIT(BaseNode* ast,
         std::vector<std::string> vars,
         SIMDMode requestedMode,
         bool enableFMA,
         bool debug,
         JITKernel kernel,
         Precision precision)
    : ast_(ast),
      vars_(std::move(vars)),
      mode_(resolveMode(requestedMode)),
      kernel_(kernel),
      precision_(precision),
      enableFMA_(enableFMA && mode_ != SIMDMode::SCALAR_SSE2),
      debug_(debug) {
    if (!ast_) {
        throw std::invalid_argument("JIT: AST pointer is null.");
    }
    compile();
}

JIT JIT::compileBatch(BaseNode* ast,
                      std::vector<std::string> vars,
                      SIMDMode requestedMode,
                      bool enableFMA,
                      bool debug,
                      Precision precision) {
    return JIT(ast, std::move(vars), requestedMode, enableFMA, debug,
               JITKernel::EVAL_BATCH, precision);
}

JIT JIT::compileMSE(BaseNode* ast,
                    std::vector<std::string> vars,
                    SIMDMode requestedMode,
                    bool enableFMA,
                    bool debug,
                    Precision precision) {
    return JIT(ast, std::move(vars), requestedMode, enableFMA, debug,
               JITKernel::FUSED_SSE, precision);
}

JIT JIT::compileMSEGrad(BaseNode* ast,
                        std::vector<std::string> vars,
                        SIMDMode requestedMode,
                        bool enableFMA,
                        bool debug,
                        Precision precision) {
    return JIT(ast, std::move(vars), requestedMode, enableFMA, debug,
               JITKernel::FUSED_SSE_GRAD, precision);
}

std::shared_ptr<JITCodeArena> JIT::threadArena() {
    thread_local std::shared_ptr<JITCodeArena> arena = std::make_shared<JITCodeArena>();
    return arena;
}

JIT::~JIT() {
    releaseCode();
}

JIT::JIT(JIT&& other) noexcept
    : ast_(other.ast_),
      vars_(std::move(other.vars_)),
      mode_(other.mode_),
      kernel_(other.kernel_),
      precision_(other.precision_),
      enableFMA_(other.enableFMA_),
      debug_(other.debug_),
      hasMathCalls_(other.hasMathCalls_),
      frameBytes_(other.frameBytes_),
      numCoeffs_(other.numCoeffs_),
      defaultCoeffsF64_(std::move(other.defaultCoeffsF64_)),
      defaultCoeffsF32_(std::move(other.defaultCoeffsF32_)),
      arena_(std::move(other.arena_)),
      code_(other.code_),
      emittedBytes_(other.emittedBytes_),
      mappedBytes_(other.mappedBytes_) {
    other.code_ = nullptr;
    other.emittedBytes_ = 0;
    other.mappedBytes_ = 0;
    other.numCoeffs_ = 0;
}

JIT& JIT::operator=(JIT&& other) noexcept {
    if (this != &other) {
        releaseCode();
        ast_ = other.ast_;
        vars_ = std::move(other.vars_);
        mode_ = other.mode_;
        kernel_ = other.kernel_;
        precision_ = other.precision_;
        enableFMA_ = other.enableFMA_;
        debug_ = other.debug_;
        hasMathCalls_ = other.hasMathCalls_;
        frameBytes_ = other.frameBytes_;
        numCoeffs_ = other.numCoeffs_;
        defaultCoeffsF64_ = std::move(other.defaultCoeffsF64_);
        defaultCoeffsF32_ = std::move(other.defaultCoeffsF32_);
        arena_ = std::move(other.arena_);
        code_ = other.code_;
        emittedBytes_ = other.emittedBytes_;
        mappedBytes_ = other.mappedBytes_;
        other.code_ = nullptr;
        other.emittedBytes_ = 0;
        other.mappedBytes_ = 0;
        other.numCoeffs_ = 0;
    }
    return *this;
}

void JIT::evalBatch(const double* const* X_cols, double* out, std::size_t n) const {
    evalBatch(X_cols, defaultCoeffsF64_.data(), out, n);
}

void JIT::evalBatch(const double* const* X_cols, const double* coeffs, double* out, std::size_t n) const {
    if (kernel_ != JITKernel::EVAL_BATCH) throw std::logic_error("JIT: kernel nao compilado em EVAL_BATCH.");
    if (precision_ != Precision::F64) throw std::logic_error("JIT: kernel F32 chamado com double.");
    if (n == 0) return;
    getBatchFuncF64()(X_cols, coeffs, out, n);
}

void JIT::evalBatch(const float* const* X_cols, float* out, std::size_t n) const {
    evalBatch(X_cols, defaultCoeffsF32_.data(), out, n);
}

void JIT::evalBatch(const float* const* X_cols, const float* coeffs, float* out, std::size_t n) const {
    if (kernel_ != JITKernel::EVAL_BATCH) throw std::logic_error("JIT: kernel nao compilado em EVAL_BATCH.");
    if (precision_ != Precision::F32) throw std::logic_error("JIT: kernel F64 chamado com float.");
    if (n == 0) return;
    getBatchFuncF32()(X_cols, coeffs, out, n);
}

double JIT::evalSSE(const double* const* X_cols, const double* coeffs, const double* Y, std::size_t n) const {
    if (kernel_ != JITKernel::FUSED_SSE) throw std::logic_error("JIT: kernel nao compilado em FUSED_SSE.");
    if (precision_ != Precision::F64) throw std::logic_error("JIT: kernel F32 chamado com double.");
    if (n == 0) return 0.0;
    return getSSEFuncF64()(X_cols, coeffs, Y, n);
}

double JIT::evalMSE(const double* const* X_cols, const double* coeffs, const double* Y, std::size_t n) const {
    if (n == 0) return 0.0;
    const double sse = evalSSE(X_cols, coeffs, Y, n);
    return std::isfinite(sse) ? (sse / static_cast<double>(n)) : std::numeric_limits<double>::infinity();
}

double JIT::evalMSE(const double* const* X_cols, const double* Y, std::size_t n) const {
    return evalMSE(X_cols, defaultCoeffsF64_.data(), Y, n);
}

float JIT::evalSSE(const float* const* X_cols, const float* coeffs, const float* Y, std::size_t n) const {
    if (kernel_ != JITKernel::FUSED_SSE) throw std::logic_error("JIT: kernel nao compilado em FUSED_SSE.");
    if (precision_ != Precision::F32) throw std::logic_error("JIT: kernel F64 chamado com float.");
    if (n == 0) return 0.0f;
    return getSSEFuncF32()(X_cols, coeffs, Y, n);
}

float JIT::evalMSE(const float* const* X_cols, const float* coeffs, const float* Y, std::size_t n) const {
    if (n == 0) return 0.0f;
    const float sse = evalSSE(X_cols, coeffs, Y, n);
    return std::isfinite(sse) ? (sse / static_cast<float>(n)) : std::numeric_limits<float>::infinity();
}

float JIT::evalMSE(const float* const* X_cols, const float* Y, std::size_t n) const {
    return evalMSE(X_cols, defaultCoeffsF32_.data(), Y, n);
}

double JIT::evalSSEGrad(const double* const* X_cols, const double* coeffs,
                        const double* Y, std::size_t n, double* grad_out) const {
    if (kernel_ != JITKernel::FUSED_SSE_GRAD) throw std::logic_error("JIT: kernel nao compilado em FUSED_SSE_GRAD.");
    if (precision_ != Precision::F64) throw std::logic_error("JIT: kernel F32 chamado com double.");
    if (n == 0) {
        if (grad_out && numCoeffs_ > 0) std::memset(grad_out, 0, numCoeffs_ * sizeof(double));
        return 0.0;
    }
    const double sse = getSSEGradFuncF64()(X_cols, coeffs, Y, n, grad_out);
    if (grad_out) {
        for (std::size_t c = 0; c < numCoeffs_; ++c) {
            grad_out[c] *= 2.0;
        }
    }
    return sse;
}

double JIT::evalMSEGrad(const double* const* X_cols, const double* coeffs,
                        const double* Y, std::size_t n, double* grad_out) const {
    if (kernel_ != JITKernel::FUSED_SSE_GRAD) throw std::logic_error("JIT: kernel nao compilado em FUSED_SSE_GRAD.");
    if (precision_ != Precision::F64) throw std::logic_error("JIT: kernel F32 chamado com double.");
    if (n == 0) {
        if (grad_out && numCoeffs_ > 0) std::memset(grad_out, 0, numCoeffs_ * sizeof(double));
        return 0.0;
    }
    const double sse = getSSEGradFuncF64()(X_cols, coeffs, Y, n, grad_out);
    if (!std::isfinite(sse)) {
        if (grad_out && numCoeffs_ > 0) {
            std::fill(grad_out, grad_out + numCoeffs_, std::numeric_limits<double>::quiet_NaN());
        }
        return std::numeric_limits<double>::infinity();
    }
    const double invN = 1.0 / static_cast<double>(n);
    const double twoInvN = 2.0 * invN;
    if (grad_out) {
        for (std::size_t c = 0; c < numCoeffs_; ++c) {
            grad_out[c] *= twoInvN;
        }
    }
    return sse * invN;
}

double JIT::evalMSEGrad(const double* const* X_cols,
                        const double* Y, std::size_t n, double* grad_out) const {
    return evalMSEGrad(X_cols, defaultCoeffsF64_.data(), Y, n, grad_out);
}

float JIT::evalSSEGrad(const float* const* X_cols, const float* coeffs,
                       const float* Y, std::size_t n, float* grad_out) const {
    if (kernel_ != JITKernel::FUSED_SSE_GRAD) throw std::logic_error("JIT: kernel nao compilado em FUSED_SSE_GRAD.");
    if (precision_ != Precision::F32) throw std::logic_error("JIT: kernel F64 chamado com float.");
    if (n == 0) {
        if (grad_out && numCoeffs_ > 0) std::memset(grad_out, 0, numCoeffs_ * sizeof(float));
        return 0.0f;
    }
    const float sse = getSSEGradFuncF32()(X_cols, coeffs, Y, n, grad_out);
    if (grad_out) {
        for (std::size_t c = 0; c < numCoeffs_; ++c) {
            grad_out[c] *= 2.0f;
        }
    }
    return sse;
}

float JIT::evalMSEGrad(const float* const* X_cols, const float* coeffs,
                       const float* Y, std::size_t n, float* grad_out) const {
    if (kernel_ != JITKernel::FUSED_SSE_GRAD) throw std::logic_error("JIT: kernel nao compilado em FUSED_SSE_GRAD.");
    if (precision_ != Precision::F32) throw std::logic_error("JIT: kernel F64 chamado com float.");
    if (n == 0) {
        if (grad_out && numCoeffs_ > 0) std::memset(grad_out, 0, numCoeffs_ * sizeof(float));
        return 0.0f;
    }
    const float sse = getSSEGradFuncF32()(X_cols, coeffs, Y, n, grad_out);
    if (!std::isfinite(sse)) {
        if (grad_out && numCoeffs_ > 0) {
            std::fill(grad_out, grad_out + numCoeffs_, std::numeric_limits<float>::quiet_NaN());
        }
        return std::numeric_limits<float>::infinity();
    }
    const float invN = 1.0f / static_cast<float>(n);
    const float twoInvN = 2.0f * invN;
    if (grad_out) {
        for (std::size_t c = 0; c < numCoeffs_; ++c) {
            grad_out[c] *= twoInvN;
        }
    }
    return sse * invN;
}

float JIT::evalMSEGrad(const float* const* X_cols,
                       const float* Y, std::size_t n, float* grad_out) const {
    return evalMSEGrad(X_cols, defaultCoeffsF32_.data(), Y, n, grad_out);
}

bool JIT::cpuSupportsAVX2FMA() {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool JIT::cpuSupportsAVX512F() {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

bool JIT::libmvecAvailable() {
    return libmvecHandle() != nullptr;
}

const char* JIT::modeName(SIMDMode m) noexcept {
    switch (m) {
        case SIMDMode::SCALAR_SSE2: return "SCALAR_SSE2";
        case SIMDMode::AVX2_FMA:    return "AVX2_256";
        case SIMDMode::AVX512_FMA:  return "AVX512_512";
        default:                    return "AUTO";
    }
}

const char* JIT::precisionName(Precision p) noexcept {
    switch (p) {
        case Precision::F64: return "F64";
        case Precision::F32: return "F32";
        default:             return "UNKNOWN";
    }
}

SIMDMode JIT::resolveMode(SIMDMode req) {
    if (req == SIMDMode::AUTO) {
        if (cpuSupportsAVX512F()) return SIMDMode::AVX512_FMA;
        if (cpuSupportsAVX2FMA()) return SIMDMode::AVX2_FMA;
        return SIMDMode::SCALAR_SSE2;
    }
    if (req == SIMDMode::AVX512_FMA && !cpuSupportsAVX512F()) throw std::runtime_error("CPU nao suporta AVX-512F.");
    if (req == SIMDMode::AVX2_FMA && !cpuSupportsAVX2FMA()) throw std::runtime_error("CPU nao suporta AVX2+FMA.");
    return req;
}

void JIT::releaseCode() noexcept {
    if (code_) {
        if (arena_) {
            arena_->release();
            arena_.reset();
        } else {
            munmap(code_, mappedBytes_);
        }
        code_ = nullptr;
        emittedBytes_ = 0;
        mappedBytes_ = 0;
    }
}

void JIT::allocExecutable() {
    emittedBytes_ = buf_.size();
    if (emittedBytes_ == 0) throw std::runtime_error("JIT: buffer de codigo vazio.");

    auto arena = threadArena();
    if (arena && arena->isValid()) {
        std::size_t sliceBytes = 0;
        void* ptr = arena->allocate(emittedBytes_, sliceBytes);
        if (ptr) {
            std::memcpy(ptr, buf_.data(), emittedBytes_);
            __builtin___clear_cache(static_cast<char*>(ptr), static_cast<char*>(ptr) + emittedBytes_);
            code_ = ptr;
            mappedBytes_ = sliceBytes;
            arena_ = std::move(arena);
            return;
        }
    }

    const std::size_t pageSize = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    mappedBytes_ = ((emittedBytes_ + pageSize - 1) / pageSize) * pageSize;
    code_ = mmap(nullptr, mappedBytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (code_ == MAP_FAILED) {
        code_ = nullptr;
        emittedBytes_ = 0;
        mappedBytes_ = 0;
        throw std::runtime_error("JIT: mmap falhou.");
    }

    std::memcpy(code_, buf_.data(), emittedBytes_);
    if (mprotect(code_, mappedBytes_, PROT_READ | PROT_EXEC) == -1) {
        munmap(code_, mappedBytes_);
        code_ = nullptr;
        emittedBytes_ = 0;
        mappedBytes_ = 0;
        throw std::runtime_error("JIT: mprotect(PROT_EXEC) falhou.");
    }
    __builtin___clear_cache(static_cast<char*>(code_), static_cast<char*>(code_) + emittedBytes_);
}

// =============================================================================
// Resolucao de Funcoes Matematicas (libm escalar e libmvec vetorial)
// =============================================================================

void* JIT::resolveMathFn(MathFunc fn, SIMDMode mode, Precision prec, LaneWidth w) {
    const bool scalar = (w == LaneWidth::SCALAR || mode == SIMDMode::SCALAR_SSE2);
    const bool f32 = (prec == Precision::F32);

    if (scalar) {
        if (!f32) {
            using U64 = double (*)(double);
            using B64 = double (*)(double, double);
            switch (fn) {
                case MathFunc::EXP:  return reinterpret_cast<void*>(static_cast<U64>(&::exp));
                case MathFunc::LOG:  return reinterpret_cast<void*>(static_cast<U64>(&::log));
                case MathFunc::SIN:  return reinterpret_cast<void*>(static_cast<U64>(&::sin));
                case MathFunc::COS:  return reinterpret_cast<void*>(static_cast<U64>(&::cos));
                case MathFunc::TANH: return reinterpret_cast<void*>(static_cast<U64>(&::tanh));
                case MathFunc::ERF:  return reinterpret_cast<void*>(static_cast<U64>(&::erf));
                case MathFunc::POW:  return reinterpret_cast<void*>(static_cast<B64>(&::pow));
            }
        } else {
            using U32 = float (*)(float);
            using B32 = float (*)(float, float);
            switch (fn) {
                case MathFunc::EXP:  return reinterpret_cast<void*>(static_cast<U32>(&::expf));
                case MathFunc::LOG:  return reinterpret_cast<void*>(static_cast<U32>(&::logf));
                case MathFunc::SIN:  return reinterpret_cast<void*>(static_cast<U32>(&::sinf));
                case MathFunc::COS:  return reinterpret_cast<void*>(static_cast<U32>(&::cosf));
                case MathFunc::TANH: return reinterpret_cast<void*>(static_cast<U32>(&::tanhf));
                case MathFunc::ERF:  return reinterpret_cast<void*>(static_cast<U32>(&::erff));
                case MathFunc::POW:  return reinterpret_cast<void*>(static_cast<B32>(&::powf));
            }
        }
    }

    const bool avx512 = (mode == SIMDMode::AVX512_FMA);
    const char* sym = nullptr;
    void* fallback = nullptr;

    if (!avx512 && !f32) {
        switch (fn) {
            case MathFunc::EXP:  sym = "_ZGVdN4v_exp";  fallback = reinterpret_cast<void*>(&fb_avx2_exp_f64);  break;
            case MathFunc::LOG:  sym = "_ZGVdN4v_log";  fallback = reinterpret_cast<void*>(&fb_avx2_log_f64);  break;
            case MathFunc::SIN:  sym = "_ZGVdN4v_sin";  fallback = reinterpret_cast<void*>(&fb_avx2_sin_f64);  break;
            case MathFunc::COS:  sym = "_ZGVdN4v_cos";  fallback = reinterpret_cast<void*>(&fb_avx2_cos_f64);  break;
            case MathFunc::TANH: sym = "_ZGVdN4v_tanh"; fallback = reinterpret_cast<void*>(&fb_avx2_tanh_f64); break;
            case MathFunc::ERF:  sym = "_ZGVdN4v_erf";  fallback = reinterpret_cast<void*>(&fb_avx2_erf_f64);  break;
            case MathFunc::POW:  sym = "_ZGVdN4vv_pow"; fallback = reinterpret_cast<void*>(&fb_avx2_pow_f64);  break;
        }
    } else if (!avx512 && f32) {
        switch (fn) {
            case MathFunc::EXP:  sym = "_ZGVdN8v_expf";  fallback = reinterpret_cast<void*>(&fb_avx2_exp_f32);  break;
            case MathFunc::LOG:  sym = "_ZGVdN8v_logf";  fallback = reinterpret_cast<void*>(&fb_avx2_log_f32);  break;
            case MathFunc::SIN:  sym = "_ZGVdN8v_sinf";  fallback = reinterpret_cast<void*>(&fb_avx2_sin_f32);  break;
            case MathFunc::COS:  sym = "_ZGVdN8v_cosf";  fallback = reinterpret_cast<void*>(&fb_avx2_cos_f32);  break;
            case MathFunc::TANH: sym = "_ZGVdN8v_tanhf"; fallback = reinterpret_cast<void*>(&fb_avx2_tanh_f32); break;
            case MathFunc::ERF:  sym = "_ZGVdN8v_erff";  fallback = reinterpret_cast<void*>(&fb_avx2_erf_f32);  break;
            case MathFunc::POW:  sym = "_ZGVdN8vv_powf"; fallback = reinterpret_cast<void*>(&fb_avx2_pow_f32);  break;
        }
    } else if (avx512 && !f32) {
        switch (fn) {
            case MathFunc::EXP:  sym = "_ZGVeN8v_exp";  fallback = reinterpret_cast<void*>(&fb_avx512_exp_f64);  break;
            case MathFunc::LOG:  sym = "_ZGVeN8v_log";  fallback = reinterpret_cast<void*>(&fb_avx512_log_f64);  break;
            case MathFunc::SIN:  sym = "_ZGVeN8v_sin";  fallback = reinterpret_cast<void*>(&fb_avx512_sin_f64);  break;
            case MathFunc::COS:  sym = "_ZGVeN8v_cos";  fallback = reinterpret_cast<void*>(&fb_avx512_cos_f64);  break;
            case MathFunc::TANH: sym = "_ZGVeN8v_tanh"; fallback = reinterpret_cast<void*>(&fb_avx512_tanh_f64); break;
            case MathFunc::ERF:  sym = "_ZGVeN8v_erf";  fallback = reinterpret_cast<void*>(&fb_avx512_erf_f64);  break;
            case MathFunc::POW:  sym = "_ZGVeN8vv_pow"; fallback = reinterpret_cast<void*>(&fb_avx512_pow_f64);  break;
        }
    } else {
        switch (fn) {
            case MathFunc::EXP:  sym = "_ZGVeN16v_expf";  fallback = reinterpret_cast<void*>(&fb_avx512_exp_f32);  break;
            case MathFunc::LOG:  sym = "_ZGVeN16v_logf";  fallback = reinterpret_cast<void*>(&fb_avx512_log_f32);  break;
            case MathFunc::SIN:  sym = "_ZGVeN16v_sinf";  fallback = reinterpret_cast<void*>(&fb_avx512_sin_f32);  break;
            case MathFunc::COS:  sym = "_ZGVeN16v_cosf";  fallback = reinterpret_cast<void*>(&fb_avx512_cos_f32);  break;
            case MathFunc::TANH: sym = "_ZGVeN16v_tanhf"; fallback = reinterpret_cast<void*>(&fb_avx512_tanh_f32); break;
            case MathFunc::ERF:  sym = "_ZGVeN16v_erff";  fallback = reinterpret_cast<void*>(&fb_avx512_erf_f32);  break;
            case MathFunc::POW:  sym = "_ZGVeN16vv_powf"; fallback = reinterpret_cast<void*>(&fb_avx512_pow_f32);  break;
        }
    }

    if (void* p = lookupLibmvec(sym)) {
        return p;
    }
    return fallback;
}

// =============================================================================
// Emissores de Baixo Nivel
// =============================================================================

void JIT::emit8(uint8_t b) { buf_.push_back(b); }

void JIT::emit32(int32_t v) {
    uint8_t tmp[4];
    std::memcpy(tmp, &v, 4);
    buf_.insert(buf_.end(), tmp, tmp + 4);
}

void JIT::emit64(uint64_t v) {
    uint8_t tmp[8];
    std::memcpy(tmp, &v, 8);
    buf_.insert(buf_.end(), tmp, tmp + 8);
}

void JIT::patchRel32(std::size_t dispPos, std::size_t targetPos) {
    const int32_t rel = static_cast<int32_t>(
        static_cast<int64_t>(targetPos) - static_cast<int64_t>(dispPos + 4));
    std::memcpy(&buf_[dispPos], &rel, 4);
}

void JIT::emitPushReg(int r) {
    if (r >= 8) emit8(0x41);
    emit8(static_cast<uint8_t>(0x50 + (r & 7)));
}

void JIT::emitPopReg(int r) {
    if (r >= 8) emit8(0x41);
    emit8(static_cast<uint8_t>(0x58 + (r & 7)));
}

void JIT::emitXorR32Self(int r) {
    if (r >= 8) emit8(0x45);
    emit8(0x31);
    emit8(static_cast<uint8_t>(0xC0 | ((r & 7) << 3) | (r & 7)));
}

void JIT::emitMovR64R64(int dst, int src) {
    const uint8_t rex = static_cast<uint8_t>(0x48 | ((src >= 8) ? 0x04 : 0) | ((dst >= 8) ? 0x01 : 0));
    emit8(rex);
    emit8(0x89);
    emit8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

void JIT::emitMovR64Imm64(int dst, uint64_t imm) {
    const uint8_t rex = static_cast<uint8_t>(0x48 | ((dst >= 8) ? 0x01 : 0));
    emit8(rex);
    emit8(static_cast<uint8_t>(0xB8 + (dst & 7)));
    emit64(imm);
}

void JIT::emitAndR64Imm8(int dst, int8_t imm) {
    emit8(static_cast<uint8_t>(0x48 | ((dst >= 8) ? 0x01 : 0)));
    emit8(0x83);
    emit8(static_cast<uint8_t>(0xE0 | (dst & 7)));
    emit8(static_cast<uint8_t>(imm));
}

void JIT::emitAddR64Imm8(int dst, int8_t imm) {
    emit8(static_cast<uint8_t>(0x48 | ((dst >= 8) ? 0x01 : 0)));
    emit8(0x83);
    emit8(static_cast<uint8_t>(0xC0 | (dst & 7)));
    emit8(static_cast<uint8_t>(imm));
}

void JIT::emitSubRspImm32(int32_t bytes) {
    emit8(0x48);
    emit8(0x81);
    emit8(0xEC);
    emit32(bytes);
}

void JIT::emitAddRspImm32(int32_t bytes) {
    emit8(0x48);
    emit8(0x81);
    emit8(0xC4);
    emit32(bytes);
}

void JIT::emitCmpR64R64(int lhs, int rhs) {
    emit8(static_cast<uint8_t>(0x48 | ((rhs >= 8) ? 0x04 : 0) | ((lhs >= 8) ? 0x01 : 0)));
    emit8(0x39);
    emit8(static_cast<uint8_t>(0xC0 | ((rhs & 7) << 3) | (lhs & 7)));
}

std::size_t JIT::emitJaeRel32Placeholder() {
    emit8(0x0F);
    emit8(0x83);
    const std::size_t pos = buf_.size();
    emit32(0);
    return pos;
}

void JIT::emitJmpRel32(std::size_t targetPos) {
    emit8(0xE9);
    const std::size_t pos = buf_.size();
    emit32(0);
    patchRel32(pos, targetPos);
}

void JIT::emitMovR64MemDisp(int dst, int base, int32_t disp) {
    emit8(static_cast<uint8_t>(0x48 | ((dst >= 8) ? 0x04 : 0) | ((base >= 8) ? 0x01 : 0)));
    emit8(0x8B);
    emitBaseDispModRM(dst, base, disp);
}

void JIT::emitStoreGprRspDisp32(int reg, int32_t disp) {
    emit8(static_cast<uint8_t>(0x48 | ((reg >= 8) ? 0x04 : 0)));
    emit8(0x89);
    emit8(static_cast<uint8_t>(0x84 | ((reg & 7) << 3)));
    emit8(0x24);
    emit32(disp);
}

void JIT::emitLoadGprRspDisp32(int reg, int32_t disp) {
    emit8(static_cast<uint8_t>(0x48 | ((reg >= 8) ? 0x04 : 0)));
    emit8(0x8B);
    emit8(static_cast<uint8_t>(0x84 | ((reg & 7) << 3)));
    emit8(0x24);
    emit32(disp);
}

void JIT::emitCallReg(int r) {
    if (r >= 8) emit8(0x41);
    emit8(0xFF);
    emit8(static_cast<uint8_t>(0xD0 | (r & 7)));
}

void JIT::emitBaseDispModRM(int reg, int base, int32_t disp) {
    const uint8_t r = static_cast<uint8_t>(reg & 7);
    const uint8_t b = static_cast<uint8_t>(base & 7);
    if (disp == 0 && b != 5) {
        emit8(static_cast<uint8_t>(0x00 | (r << 3) | b));
    } else if (disp >= -128 && disp <= 127) {
        emit8(static_cast<uint8_t>(0x40 | (r << 3) | b));
        emit8(static_cast<uint8_t>(static_cast<int8_t>(disp)));
    } else {
        emit8(static_cast<uint8_t>(0x80 | (r << 3) | b));
        emit32(disp);
    }
}

void JIT::emitVzeroupper() { emit8(0xC5); emit8(0xF8); emit8(0x77); }
void JIT::emitRet() { emit8(0xC3); }

void JIT::emitVEX3(int reg, int idx, int rm, int vvvv,
                   uint8_t mmmmm, uint8_t W, uint8_t L, uint8_t pp) {
    const uint8_t R = (~(reg >> 3)) & 1;
    const uint8_t X = (~(idx >> 3)) & 1;
    const uint8_t B = (~(rm  >> 3)) & 1;
    emit8(0xC4);
    emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (mmmmm & 0x1F)));
    emit8(static_cast<uint8_t>((W << 7) | (((~vvvv) & 0x0F) << 3) | (L << 2) | (pp & 0x03)));
}

void JIT::emitEVEX_RR(int reg, int vvvv, int rm,
                      uint8_t mm, uint8_t W, uint8_t LL, uint8_t pp) {
    const uint8_t R  = (~(reg  >> 3)) & 1;
    const uint8_t Rp = (~(reg  >> 4)) & 1;
    const uint8_t B  = (~(rm   >> 3)) & 1;
    const uint8_t X  = (~(rm   >> 4)) & 1;
    const uint8_t Vp = (~(vvvv >> 4)) & 1;

    emit8(0x62);
    emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (Rp << 4) | (mm & 0x03)));
    emit8(static_cast<uint8_t>((W << 7) | (((~vvvv) & 0x0F) << 3) | 0x04 | (pp & 0x03)));
    emit8(static_cast<uint8_t>((LL << 5) | (Vp << 3)));
}

void JIT::emitEVEX_Mem(int reg, int index, int base, int vvvv,
                       uint8_t mm, uint8_t W, uint8_t LL, uint8_t pp) {
    const uint8_t R  = (~(reg   >> 3)) & 1;
    const uint8_t Rp = (~(reg   >> 4)) & 1;
    const uint8_t X  = (~(index >> 3)) & 1;
    const uint8_t B  = (~(base  >> 3)) & 1;
    const uint8_t Vp = (~(vvvv  >> 4)) & 1;

    emit8(0x62);
    emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (Rp << 4) | (mm & 0x03)));
    emit8(static_cast<uint8_t>((W << 7) | (((~vvvv) & 0x0F) << 3) | 0x04 | (pp & 0x03)));
    emit8(static_cast<uint8_t>((LL << 5) | (Vp << 3)));
}

// =============================================================================
// Emissores Vetoriais / Escalares
// =============================================================================

void JIT::emitZeroReg(int r) {
    const EncodingTraits t = traitsFor(precision_);
    const uint8_t modrm = static_cast<uint8_t>(0xC0 | ((r & 7) << 3) | (r & 7));

    if (useSSE2()) {
        if (!isF32()) emit8(0x66);
        if (r >= 8) emit8(0x45);
        emit8(0x0F); emit8(0x57); emit8(modrm);
    } else if (useEVEX()) {
        emitEVEX_RR(r, r, r, 1, t.wBit, 2, 1);
        emit8(0xEF); emit8(modrm);
    } else {
        emitVEX3(r, 0, r, r, 1, 0, 1, t.vecPP);
        emit8(0x57); emit8(modrm);
    }
}

void JIT::emitMoveReg(int dst, int src, LaneWidth w) {
    if (dst == src) return;
    const EncodingTraits t = traitsFor(precision_);
    const uint8_t modrm = static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7));

    if (useSSE2()) {
        if (!isF32()) emit8(0x66);
        if (dst >= 8 || src >= 8) {
            emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src >= 8) ? 1 : 0)));
        }
        emit8(0x0F); emit8(0x28); emit8(modrm);
    } else if (useEVEX()) {
        emitEVEX_RR(dst, 0, src, 1, t.wBit, 2, t.vecPP);
        emit8(0x28); emit8(modrm);
    } else {
        const uint8_t L = (w == LaneWidth::VEC_256) ? 1 : 0;
        emitVEX3(dst, 0, src, 0, 1, 0, L, t.vecPP);
        emit8(0x28); emit8(modrm);
    }
}

void JIT::emitStoreVecRspDisp32(int reg, int32_t disp) {
    const uint8_t modrm = static_cast<uint8_t>(0x84 | ((reg & 7) << 3));
    if (useSSE2()) {
        if (reg >= 8) emit8(0x44);
        emit8(0x0F); emit8(0x11); emit8(modrm); emit8(0x24); emit32(disp);
    } else if (useEVEX()) {
        emitEVEX_Mem(reg, 0, 4, 0, /*0F*/ 1, /*W=0*/ 0, /*LL=2*/ 2, /*pp=0*/ 0);
        emit8(0x11); emit8(modrm); emit8(0x24); emit32(disp);
    } else {
        emitVEX3(reg, 0, 4, 0, /*0F*/ 1, /*W=0*/ 0, /*L=1*/ 1, /*pp=0*/ 0);
        emit8(0x11); emit8(modrm); emit8(0x24); emit32(disp);
    }
}

void JIT::emitLoadVecRspDisp32(int reg, int32_t disp) {
    const uint8_t modrm = static_cast<uint8_t>(0x84 | ((reg & 7) << 3));
    if (useSSE2()) {
        if (reg >= 8) emit8(0x44);
        emit8(0x0F); emit8(0x10); emit8(modrm); emit8(0x24); emit32(disp);
    } else if (useEVEX()) {
        emitEVEX_Mem(reg, 0, 4, 0, /*0F*/ 1, /*W=0*/ 0, /*LL=2*/ 2, /*pp=0*/ 0);
        emit8(0x10); emit8(modrm); emit8(0x24); emit32(disp);
    } else {
        emitVEX3(reg, 0, 4, 0, /*0F*/ 1, /*W=0*/ 0, /*L=1*/ 1, /*pp=0*/ 0);
        emit8(0x10); emit8(modrm); emit8(0x24); emit32(disp);
    }
}

void JIT::emitStoreScalarMemDisp(int srcXmm, int baseGpr, int32_t disp) {
    const EncodingTraits t = traitsFor(precision_);
    if (useSSE2()) {
        emit8(t.sseScalarPx);
        const uint8_t rex = static_cast<uint8_t>(
            0x40 | ((srcXmm >= 8) ? 4 : 0) | ((baseGpr >= 8) ? 1 : 0));
        if (rex != 0x40) emit8(rex);
        emit8(0x0F);
        emit8(0x11);
        emitBaseDispModRM(srcXmm, baseGpr, disp);
    } else {
        // VEX3 VMOVSD/VMOVSS (valido em AVX2 e AVX-512 para srcXmm < 16, sem escala EVEX disp8)
        emitVEX3(srcXmm, 0, baseGpr, 0, /*0F*/ 1, 0, 0, t.scalarPP);
        emit8(0x11);
        emitBaseDispModRM(srcXmm, baseGpr, disp);
    }
}

void JIT::emitLoadStaticConst(int dst, const void* ptr, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    emitMovR64Imm64(RAX, reinterpret_cast<uint64_t>(ptr));
    const uint8_t modrm = static_cast<uint8_t>(0x00 | ((dst & 7) << 3) | (RAX & 7));

    if (useSSE2()) {
        emit8(t.sseScalarPx);
        if (dst >= 8) emit8(0x44);
        emit8(0x0F); emit8(0x10); emit8(modrm);
    } else if (useEVEX()) {
        emitEVEX_Mem(dst, 0, RAX, 0, /*0F38*/ 2, t.wBit, /*LL=2*/ 2, /*66*/ 1);
        emit8(t.broadcastOp); emit8(modrm);
    } else {
        if (w == LaneWidth::SCALAR) {
            emitVEX3(dst, 0, RAX, 0, /*0F*/ 1, 0, 0, t.scalarPP);
            emit8(0x10); emit8(modrm);
        } else {
            emitVEX3(dst, 0, RAX, 0, /*0F38*/ 2, 0, 1, /*66*/ 1);
            emit8(t.broadcastOp); emit8(modrm);
        }
    }
}

void JIT::emitLoadIndexed(int dst, int base, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    const uint8_t modrm = static_cast<uint8_t>(0x00 | ((dst & 7) << 3) | 4);
    const uint8_t sib   = static_cast<uint8_t>(t.sibScale | ((regI_ & 7) << 3) | (base & 7));

    if (useSSE2()) {
        emit8(t.sseScalarPx);
        const uint8_t rex = static_cast<uint8_t>(
            0x40 | ((dst >= 8) ? 4 : 0) | ((regI_ >= 8) ? 2 : 0) | ((base >= 8) ? 1 : 0));
        if (rex != 0x40) emit8(rex);
        emit8(0x0F); emit8(0x10); emit8(modrm); emit8(sib);
    } else if (useEVEX()) {
        const bool scalar = (w == LaneWidth::SCALAR);
        emitEVEX_Mem(dst, regI_, base, 0, 1, t.wBit, scalar ? 0 : 2, scalar ? t.scalarPP : t.vecPP);
        emit8(0x10); emit8(modrm); emit8(sib);
    } else {
        const bool scalar = (w == LaneWidth::SCALAR);
        emitVEX3(dst, regI_, base, 0, 1, 0, scalar ? 0 : 1, scalar ? t.scalarPP : t.vecPP);
        emit8(0x10); emit8(modrm); emit8(sib);
    }
}

void JIT::emitStoreIndexed(int src, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    const uint8_t modrm = static_cast<uint8_t>(0x00 | ((src & 7) << 3) | 4);
    const uint8_t sib   = static_cast<uint8_t>(t.sibScale | ((regI_ & 7) << 3) | (regY_ & 7));

    if (useSSE2()) {
        emit8(t.sseScalarPx);
        const uint8_t rex = static_cast<uint8_t>(
            0x40 | ((src >= 8) ? 4 : 0) | ((regI_ >= 8) ? 2 : 0) | ((regY_ >= 8) ? 1 : 0));
        if (rex != 0x40) emit8(rex);
        emit8(0x0F); emit8(0x11); emit8(modrm); emit8(sib);
    } else if (useEVEX()) {
        const bool scalar = (w == LaneWidth::SCALAR);
        emitEVEX_Mem(src, regI_, regY_, 0, 1, t.wBit, scalar ? 0 : 2, scalar ? t.scalarPP : t.vecPP);
        emit8(0x11); emit8(modrm); emit8(sib);
    } else {
        const bool scalar = (w == LaneWidth::SCALAR);
        emitVEX3(src, regI_, regY_, 0, 1, 0, scalar ? 0 : 1, scalar ? t.scalarPP : t.vecPP);
        emit8(0x11); emit8(modrm); emit8(sib);
    }
}

void JIT::emitLoadConst(int dst, int idx, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    const int32_t byteDisp = idx * t.elemBytes;

    if (useSSE2()) {
        emit8(t.sseScalarPx);
        const uint8_t rex = static_cast<uint8_t>(
            0x40 | ((dst >= 8) ? 4 : 0) | ((regC_ >= 8) ? 1 : 0));
        if (rex != 0x40) emit8(rex);
        emit8(0x0F); emit8(0x10);
        emitBaseDispModRM(dst, regC_, byteDisp);
        return;
    }

    const bool scalar = (w == LaneWidth::SCALAR);
    if (useEVEX()) {
        if (scalar) {
            emitEVEX_Mem(dst, 0, regC_, 0, 1, t.wBit, 0, t.scalarPP);
            emit8(0x10);
        } else {
            emitEVEX_Mem(dst, 0, regC_, 0, 2, t.wBit, 2, 1);
            emit8(t.broadcastOp);
        }
        const uint8_t r = static_cast<uint8_t>(dst & 7);
        const uint8_t b = static_cast<uint8_t>(regC_ & 7);
        if (idx == 0 && b != 5) {
            emit8(static_cast<uint8_t>(0x00 | (r << 3) | b));
        } else if (idx >= -128 && idx <= 127) {
            emit8(static_cast<uint8_t>(0x40 | (r << 3) | b));
            emit8(static_cast<uint8_t>(static_cast<int8_t>(idx)));
        } else {
            emit8(static_cast<uint8_t>(0x80 | (r << 3) | b));
            emit32(byteDisp);
        }
    } else {
        if (scalar) {
            emitVEX3(dst, 0, regC_, 0, 1, 0, 0, t.scalarPP);
            emit8(0x10);
        } else {
            emitVEX3(dst, 0, regC_, 0, 2, 0, 1, 1);
            emit8(t.broadcastOp);
        }
        emitBaseDispModRM(dst, regC_, byteDisp);
    }
}

void JIT::emitBinOp(uint8_t opcode, int dst, int src1, int src2, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);

    if (useSSE2()) {
        if (dst == src2 && dst != src1) {
            throw std::logic_error("JIT SSE2: dst faz alias com src2 sendo dst != src1.");
        }
        if (dst != src1) emitMoveReg(dst, src1, w);
        emit8(t.sseScalarPx);
        if (dst >= 8 || src2 >= 8) {
            emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src2 >= 8) ? 1 : 0)));
        }
        emit8(0x0F); emit8(opcode);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
        return;
    }

    const bool scalar = (w == LaneWidth::SCALAR);
    const uint8_t pp  = scalar ? t.scalarPP : t.vecPP;
    if (useEVEX()) {
        emitEVEX_RR(dst, src1, src2, 1, t.wBit, scalar ? 0 : 2, pp);
    } else {
        emitVEX3(dst, 0, src2, src1, 1, 0, scalar ? 0 : 1, pp);
    }
    emit8(opcode);
    emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

void JIT::emitBitwiseOp(bool isXor, int dst, int src1, int src2, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    if (useSSE2()) {
        if (dst == src2 && dst != src1) {
            throw std::logic_error("JIT SSE2: bitwise dst faz alias com src2 sendo dst != src1.");
        }
        if (dst != src1) emitMoveReg(dst, src1, w);
        if (!isF32()) emit8(0x66);
        if (dst >= 8 || src2 >= 8) {
            emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src2 >= 8) ? 1 : 0)));
        }
        emit8(0x0F);
        emit8(isXor ? 0x57 : 0x54);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    } else if (useEVEX()) {
        emitEVEX_RR(dst, src1, src2, /*0F*/ 1, t.wBit, /*LL=2*/ 2, /*66*/ 1);
        emit8(isXor ? 0xEF : 0xDB);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    } else {
        const uint8_t L = (w == LaneWidth::VEC_256) ? 1 : 0;
        emitVEX3(dst, 0, src2, src1, /*0F*/ 1, 0, L, t.vecPP);
        emit8(isXor ? 0x57 : 0x54);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    }
}

void JIT::emitMaskGtZero(int dst, int condReg, int valReg, LaneWidth w) {
    // dst = (condReg > 0.0) ? valReg : 0.0   (usa 0.0 < condReg, imm8 = 1 = LT_OS)
    const EncodingTraits t = traitsFor(precision_);
    const bool scalar = (w == LaneWidth::SCALAR);
    const int zeroReg = allocTemp();
    emitZeroReg(zeroReg);

    if (useSSE2()) {
        // CMPSD/CMPSS zeroReg, condReg, 1  -> zeroReg vira mascara all-1s se 0 < condReg
        emit8(t.sseScalarPx);
        if (zeroReg >= 8 || condReg >= 8) {
            emit8(static_cast<uint8_t>(0x40 | ((zeroReg >= 8) ? 4 : 0) | ((condReg >= 8) ? 1 : 0)));
        }
        emit8(0x0F); emit8(0xC2);
        emit8(static_cast<uint8_t>(0xC0 | ((zeroReg & 7) << 3) | (condReg & 7)));
        emit8(0x01);
        emitBitwiseOp(/*isXor=*/false, dst, valReg, zeroReg, w);
    } else if (useEVEX()) {
        // VCMPPD/PS/SD/SS k1, zeroReg, condReg, 1
        emitEVEX_RR(1 /*k1*/, zeroReg, condReg, /*0F*/ 1, t.wBit,
                    scalar ? 0 : 2, scalar ? t.scalarPP : t.vecPP);
        emit8(0xC2);
        emit8(static_cast<uint8_t>(0xC0 | (1 << 3) | (condReg & 7)));
        emit8(0x01);

        // VMOVAPD/VMOVAPS zmm_dst {k1}{z}, zmm_val  (base AVX-512F, LL=2)
        const uint8_t R  = (~(dst    >> 3)) & 1;
        const uint8_t Rp = (~(dst    >> 4)) & 1;
        const uint8_t B  = (~(valReg >> 3)) & 1;
        const uint8_t X  = (~(valReg >> 4)) & 1;
        emit8(0x62);
        emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (Rp << 4) | 0x01));
        emit8(static_cast<uint8_t>((t.wBit << 7) | (0x0F << 3) | 0x04 | (t.vecPP & 0x03)));
        emit8(static_cast<uint8_t>(0x80 /*z=1*/ | (2 << 5) /*LL=2*/ | (1 << 3) /*Vp=1*/ | 1 /*k1*/));
        emit8(0x28);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (valReg & 7)));
    } else {
        // VCMPPD/PS/SD/SS zeroReg, zeroReg, condReg, 1
        emitVEX3(zeroReg, 0, condReg, zeroReg, /*0F*/ 1, 0,
                 scalar ? 0 : 1, scalar ? t.scalarPP : t.vecPP);
        emit8(0xC2);
        emit8(static_cast<uint8_t>(0xC0 | ((zeroReg & 7) << 3) | (condReg & 7)));
        emit8(0x01);
        emitBitwiseOp(/*isXor=*/false, dst, valReg, zeroReg, w);
    }

    freeTemp(zeroReg);
}

void JIT::emitSqrt(int dst, int src, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    const uint8_t modrm = static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7));

    if (useSSE2()) {
        emit8(t.sseScalarPx);
        if (dst >= 8 || src >= 8) {
            emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src >= 8) ? 1 : 0)));
        }
        emit8(0x0F); emit8(0x51); emit8(modrm);
    } else if (useEVEX()) {
        const bool scalar = (w == LaneWidth::SCALAR);
        const int vvvv = scalar ? src : 0;
        emitEVEX_RR(dst, vvvv, src, 1, t.wBit, scalar ? 0 : 2, scalar ? t.scalarPP : t.vecPP);
        emit8(0x51); emit8(modrm);
    } else {
        const bool scalar = (w == LaneWidth::SCALAR);
        const int vvvv = scalar ? src : 0;
        emitVEX3(dst, 0, src, vvvv, 1, 0, scalar ? 0 : 1, scalar ? t.scalarPP : t.vecPP);
        emit8(0x51); emit8(modrm);
    }
}

void JIT::emitFMAOp(FMAKind kind, bool use231, int dst, int src1, int src2, LaneWidth w) {
    const EncodingTraits t = traitsFor(precision_);
    const bool scalar = (w == LaneWidth::SCALAR);

    uint8_t baseOp = 0;
    switch (kind) {
        case FMAKind::FMADD:  baseOp = use231 ? 0xB8 : 0xA8; break;
        case FMAKind::FMSUB:  baseOp = use231 ? 0xBA : 0xAA; break;
        case FMAKind::FNMADD: baseOp = use231 ? 0xBC : 0xAC; break;
    }
    const uint8_t opcode = scalar ? static_cast<uint8_t>(baseOp + 1) : baseOp;

    if (useEVEX()) {
        emitEVEX_RR(dst, src1, src2, 2, t.wBit, scalar ? 0 : 2, 1);
    } else {
        emitVEX3(dst, 0, src2, src1, 2, t.wBit, scalar ? 0 : 1, 1);
    }
    emit8(opcode);
    emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
}

void JIT::emitMathCall(MathFunc fn, int dst, int arg0, int arg1, uint32_t saveMask, LaneWidth w) {
    const int vb = vecByteWidth();
    const int32_t vecSaveBase = vb; // slot 0 reservado para accSlotDisp_
    const int32_t slotArg0 = vecSaveBase + maxRegs_ * vb;
    const int32_t slotArg1 = slotArg0 + vb;

    // 1) Salva apenas os temporarios vetoriais realmente vivos
    for (int r = 0; r < maxRegs_; ++r) {
        if (saveMask & (1u << r)) {
            emitStoreVecRspDisp32(r, vecSaveBase + r * vb);
        }
    }

    // 2) Posiciona argumentos em reg 0 (e reg 1 se binario) sem tocar na pilha quando possivel
    if (arg1 < 0) {
        if (arg0 != 0) {
            emitMoveReg(0, arg0, w);
        }
    } else if (arg0 != 1 && arg1 != 0) {
        if (arg0 != 0) emitMoveReg(0, arg0, w);
        if (arg1 != 1) emitMoveReg(1, arg1, w);
    } else {
        emitStoreVecRspDisp32(arg0, slotArg0);
        emitStoreVecRspDisp32(arg1, slotArg1);
        emitLoadVecRspDisp32(0, slotArg0);
        emitLoadVecRspDisp32(1, slotArg1);
    }

    if (!useSSE2() && w == LaneWidth::SCALAR) {
        emitVzeroupper();
    }

    // 3) Chamada direta para libmvec (vetorial) ou libm (escalar)
    void* target = resolveMathFn(fn, mode_, precision_, w);
    emitMovR64Imm64(RAX, reinterpret_cast<uint64_t>(target));
    emitCallReg(RAX);

    // 4) Move retorno para dst e restaura apenas os temporarios vivos
    if (dst != 0) {
        emitMoveReg(dst, 0, w);
    }
    for (int r = 0; r < maxRegs_; ++r) {
        if (saveMask & (1u << r)) {
            emitLoadVecRspDisp32(r, vecSaveBase + r * vb);
        }
    }
}

void JIT::emitHorizontalSumToScalar(int acc) {
    if (useSSE2()) return;

    resetTemps();
    freeMask_ &= ~(1u << acc);
    const int tmp = allocTemp();
    const uint8_t modrmTmpAcc = static_cast<uint8_t>(0xC0 | ((tmp & 7) << 3) | (acc & 7));
    const uint8_t modrmAccTmp = static_cast<uint8_t>(0xC0 | ((acc & 7) << 3) | (tmp & 7));

    if (useEVEX()) {
        if (!isF32()) {
            emitEVEX_RR(tmp, acc, acc, 3, 1, 2, 1); emit8(0x23); emit8(modrmTmpAcc); emit8(0x4E);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);
            emitEVEX_RR(tmp, acc, acc, 3, 1, 2, 1); emit8(0x23); emit8(modrmTmpAcc); emit8(0xB1);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);
            emitEVEX_RR(tmp, acc, acc, 1, 1, 2, 1); emit8(0x15); emit8(modrmTmpAcc);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::SCALAR);
        } else {
            emitEVEX_RR(tmp, acc, acc, 3, 0, 2, 1); emit8(0x23); emit8(modrmTmpAcc); emit8(0x4E);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);
            emitEVEX_RR(tmp, acc, acc, 3, 0, 2, 1); emit8(0x23); emit8(modrmTmpAcc); emit8(0xB1);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);
            emitEVEX_RR(tmp, acc, acc, 1, 0, 2, 0); emit8(0xC6); emit8(modrmTmpAcc); emit8(0x0E);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);
            emitEVEX_RR(tmp, acc, acc, 1, 0, 2, 0); emit8(0xC6); emit8(modrmTmpAcc); emit8(0x01);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::SCALAR);
        }
    } else {
        if (!isF32()) {
            emitVEX3(acc, 0, tmp, 0, 3, 0, 1, 1);   emit8(0x19); emit8(modrmAccTmp); emit8(0x01);
            emitVEX3(acc, 0, tmp, acc, 1, 0, 0, 1); emit8(0x58); emit8(modrmAccTmp);
            emitVEX3(tmp, 0, acc, acc, 1, 0, 0, 1); emit8(0x15); emit8(modrmTmpAcc);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::SCALAR);
        } else {
            emitVEX3(acc, 0, tmp, 0, 3, 0, 1, 1);   emit8(0x19); emit8(modrmAccTmp); emit8(0x01);
            emitVEX3(acc, 0, tmp, acc, 1, 0, 0, 0); emit8(0x58); emit8(modrmAccTmp);
            emitVEX3(tmp, 0, acc, acc, 1, 0, 0, 0); emit8(0xC6); emit8(modrmTmpAcc); emit8(0x0E);
            emitVEX3(acc, 0, tmp, acc, 1, 0, 0, 0); emit8(0x58); emit8(modrmAccTmp);
            emitVEX3(tmp, 0, acc, acc, 1, 0, 0, 0); emit8(0xC6); emit8(modrmTmpAcc); emit8(0x01);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::SCALAR);
        }
    }

    freeTemp(tmp);
}

// =============================================================================
// Analise da AST e Alocacao de Registradores
// =============================================================================

bool JIT::isOp(const BaseNode* n, const char* sym) {
    if (!n) return false;
    return n->getIdentifier() == sym;
}

bool JIT::isLeafNode(const BaseNode* n) noexcept {
    return dynamic_cast<const VariableNode*>(n) != nullptr ||
           dynamic_cast<const ConstantNode*>(n) != nullptr;
}

JIT::FMAMatch JIT::matchFMA(BaseNode* node) const {
    if (!enableFMA_) return {};
    auto* bin = dynamic_cast<BinaryNode*>(node);
    if (!bin) return {};

    if (isOp(bin, "+")) {
        if (isOp(bin->left, "*")) {
            auto* mul = dynamic_cast<BinaryNode*>(bin->left);
            return {true, FMAKind::FMADD, mul->left, mul->right, bin->right};
        }
        if (isOp(bin->right, "*")) {
            auto* mul = dynamic_cast<BinaryNode*>(bin->right);
            return {true, FMAKind::FMADD, mul->left, mul->right, bin->left};
        }
    } else if (isOp(bin, "-")) {
        if (isOp(bin->left, "*")) {
            auto* mul = dynamic_cast<BinaryNode*>(bin->left);
            return {true, FMAKind::FMSUB, mul->left, mul->right, bin->right};
        }
        if (isOp(bin->right, "*")) {
            auto* mul = dynamic_cast<BinaryNode*>(bin->right);
            return {true, FMAKind::FNMADD, mul->left, mul->right, bin->left};
        }
    }
    return {};
}

void JIT::analyzeAST(BaseNode* node,
                     std::unordered_map<int, int>& varCounts,
                     std::unordered_map<int, int>& constCounts) {
    if (!node) return;
    if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
        if (dynamic_cast<PowNode*>(bin)) {
            hasMathCalls_ = true;
        }
        analyzeAST(bin->left, varCounts, constCounts);
        analyzeAST(bin->right, varCounts, constCounts);
    } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
        if (dynamic_cast<ExpNode*>(un) || dynamic_cast<LogNode*>(un) ||
            dynamic_cast<SinNode*>(un) || dynamic_cast<CosNode*>(un) ||
            dynamic_cast<TanhNode*>(un) || dynamic_cast<ErfNode*>(un)) {
            hasMathCalls_ = true;
        }
        analyzeAST(un->child, varCounts, constCounts);
    } else if (auto* c = dynamic_cast<ConstantNode*>(node)) {
        const int idx = static_cast<int>(defaultCoeffsF64_.size());
        defaultCoeffsF64_.push_back(c->value);
        defaultCoeffsF32_.push_back(static_cast<float>(c->value));
        constIndex_[c] = idx;
        constCounts[idx]++;
    } else if (auto* v = dynamic_cast<VariableNode*>(node)) {
        varCounts[v->id]++;
    }
}

int JIT::computeTempNeed(BaseNode* node, bool allowFMA) const {
    if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
        if (allowFMA) {
            FMAMatch fma = matchFMA(bin);
            if (fma.matched) {
                int n[3] = {
                    computeTempNeed(fma.a, true),
                    computeTempNeed(fma.b, true),
                    computeTempNeed(fma.c, true)
                };
                std::sort(n, n + 3, std::greater<int>());
                return std::max({n[0], n[1] + 1, n[2] + 2, 1});
            }
        }
        const int nl = computeTempNeed(bin->left, allowFMA);
        const int nr = computeTempNeed(bin->right, allowFMA);
        return (nl == nr) ? (nl + 1) : std::max(nl, nr);
    }
    if (auto* un = dynamic_cast<UnaryNode*>(node)) {
        const int nc = computeTempNeed(un->child, allowFMA);
        if (dynamic_cast<NegNode*>(un) || dynamic_cast<AbsNode*>(un) ||
            dynamic_cast<CubeNode*>(un) || dynamic_cast<InvNode*>(un) ||
            dynamic_cast<ReluNode*>(un)) {
            return std::max(nc, 2);
        }
        return std::max(nc, 1);
    }
    return 1;
}

void JIT::planRegisterPinning(const std::unordered_map<int, int>& varCounts,
                              const std::unordered_map<int, int>& constCounts) {
    maxRegs_ = useEVEX() ? 32 : 16;
    pinnedMask_ = 0;
    accReg_ = -1;
    accSlotDisp_ = -1;
    pinnedConstReg_.clear();
    pinnedVarReg_.clear();
    pinnedConstsOrdered_.clear();
    pinnedVarsOrdered_.clear();

    const bool hasAcc = (kernel_ == JITKernel::FUSED_SSE || kernel_ == JITKernel::FUSED_SSE_GRAD);

    if (hasMathCalls_) {
        // Sem pinning de YMM atravessando chamadas libmvec; acc vai para slot 0 da pilha
        if (hasAcc) {
            accSlotDisp_ = 0;
        }
        return;
    }

    int tempNeed = computeTempNeed(ast_, true);
    if (kernel_ == JITKernel::FUSED_SSE_GRAD) {
        tempNeed = std::max(tempNeed, computeTempNeed(ast_, false));
    }
    const int tempReserve = (kernel_ == JITKernel::FUSED_SSE_GRAD)
                                ? std::max(tempNeed + 2, 4)
                                : std::max(tempNeed + 1, 3);

    int nextPinReg = maxRegs_ - 1;
    int reservedSpecial = 0;

    if (hasAcc) {
        if (kernel_ == JITKernel::FUSED_SSE_GRAD && (tempReserve + 1 > maxRegs_)) {
            accSlotDisp_ = 0;
        } else {
            accReg_ = nextPinReg--;
            pinnedMask_ |= (1u << accReg_);
            reservedSpecial = 1;
        }
    }

    const int pinBudget = std::max(0, maxRegs_ - reservedSpecial - tempReserve);

    int pinned = 0;

    std::vector<std::pair<int, int>> consts(constCounts.begin(), constCounts.end());
    std::sort(consts.begin(), consts.end(),
              [](const auto& a, const auto& b) {
                  return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
              });

    for (const auto& [cIdx, cnt] : consts) {
        (void)cnt;
        if (pinned >= pinBudget) break;
        pinnedConstReg_[cIdx] = nextPinReg;
        pinnedConstsOrdered_.emplace_back(cIdx, nextPinReg);
        pinnedMask_ |= (1u << nextPinReg);
        --nextPinReg;
        ++pinned;
    }

    std::vector<std::pair<int, int>> vars(varCounts.begin(), varCounts.end());
    std::sort(vars.begin(), vars.end(),
              [](const auto& a, const auto& b) {
                  return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
              });

    for (const auto& [vId, cnt] : vars) {
        (void)cnt;
        if (pinned >= pinBudget) break;
        pinnedVarReg_[vId] = nextPinReg;
        pinnedVarsOrdered_.emplace_back(vId, nextPinReg);
        pinnedMask_ |= (1u << nextPinReg);
        --nextPinReg;
        ++pinned;
    }
}

void JIT::resetTemps() noexcept {
    const uint32_t allMask = (maxRegs_ == 32) ? 0xFFFFFFFFu : 0xFFFFu;
    freeMask_ = allMask & ~pinnedMask_;
}

bool JIT::isTemp(int r) const noexcept {
    return (pinnedMask_ & (1u << r)) == 0;
}

int JIT::allocTemp() {
    if (freeMask_ == 0) {
        throw std::runtime_error("JIT: sem registradores vetoriais livres.");
    }
    const int r = __builtin_ctz(freeMask_);
    freeMask_ &= ~(1u << r);
    return r;
}

void JIT::freeTemp(int r) noexcept {
    if (isTemp(r)) {
        freeMask_ |= (1u << r);
    }
}

// =============================================================================
// Analise de Dependencias e Layout do Frame de AD Reverso (FUSED_SSE_GRAD)
// =============================================================================

bool JIT::analyzeGradNeeds(const BaseNode* node) {
    if (!node) return false;

    if (dynamic_cast<const ConstantNode*>(node) != nullptr) {
        needConst_[node] = true;
        return true;
    }
    if (dynamic_cast<const VariableNode*>(node) != nullptr) {
        needConst_[node] = false;
        return false;
    }

    if (auto* bin = dynamic_cast<const BinaryNode*>(node)) {
        const bool needL = analyzeGradNeeds(bin->left);
        const bool needR = analyzeGradNeeds(bin->right);
        const bool need  = needL || needR;
        needConst_[node] = need;

        if (need) {
            if (isOp(node, "*")) {
                if (needL && !isLeafNode(bin->right)) valSlotDisp_.emplace(bin->right, 0);
                if (needR && !isLeafNode(bin->left))  valSlotDisp_.emplace(bin->left,  0);
            } else if (isOp(node, "/")) {
                if (!isLeafNode(bin->right)) valSlotDisp_.emplace(bin->right, 0);
                if (needR)                   valSlotDisp_.emplace(node,       0);
            } else if (dynamic_cast<const PowNode*>(bin)) {
                if (!isLeafNode(bin->left))           valSlotDisp_.emplace(bin->left,  0);
                if (needL && !isLeafNode(bin->right)) valSlotDisp_.emplace(bin->right, 0);
                if (needR)                            valSlotDisp_.emplace(node,       0);
            }
        }
        return need;
    }

    if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
        const bool need = analyzeGradNeeds(un->child);
        needConst_[node] = need;

        if (need) {
            if (dynamic_cast<const ExpNode*>(un)  ||
                dynamic_cast<const SqrtNode*>(un) ||
                dynamic_cast<const InvNode*>(un)  ||
                dynamic_cast<const TanhNode*>(un)) {
                valSlotDisp_.emplace(node, 0); // derivada usa a saida v
            } else if (!dynamic_cast<const NegNode*>(un) && !isLeafNode(un->child)) {
                // square, cube, log, sin, cos, erf, abs, relu usam a entrada u
                valSlotDisp_.emplace(un->child, 0);
            }
        }
        return need;
    }

    return false;
}

int JIT::computeDualDepth(const BaseNode* node) const {
    if (!node) return 0;
    auto it = needConst_.find(node);
    if (it == needConst_.end() || !it->second) return 0;

    if (auto* bin = dynamic_cast<const BinaryNode*>(node)) {
        const bool needL = needConst_.at(bin->left);
        const bool needR = needConst_.at(bin->right);
        const int dL = computeDualDepth(bin->left);
        const int dR = computeDualDepth(bin->right);
        if (needL && needR) {
            return 1 + std::max(dL, dR);
        }
        return std::max(dL, dR);
    }
    if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
        return computeDualDepth(un->child);
    }
    return 0;
}

void JIT::layoutGradFrame(int32_t& cursor) {
    const int32_t vb = vecByteWidth();
    auto allocVecSlot = [&]() -> int32_t {
        const int32_t d = cursor;
        cursor += vb;
        return d;
    };

    gradSlotDisp_.resize(numCoeffs_);
    for (std::size_t c = 0; c < numCoeffs_; ++c) {
        gradSlotDisp_[c] = allocVecSlot();
    }
    for (auto& kv : valSlotDisp_) {
        kv.second = allocVecSlot();
    }
    adjSlotDisp_.resize(static_cast<std::size_t>(maxDualDepth_));
    for (int d = 0; d < maxDualDepth_; ++d) {
        adjSlotDisp_[static_cast<std::size_t>(d)] = allocVecSlot();
    }
    gradOutPtrDisp_ = cursor;
    cursor += 8;
}

// =============================================================================
// Geracao de Codigo Compartilhada (Operadores Unarios e Binarios)
// =============================================================================

int JIT::emitUnaryOp(UnaryNode* un, int rChild, LaneWidth w) {
    // --- Grupo A: Hardware Inline ---
    if (dynamic_cast<SquareNode*>(un)) {
        const int dst = isTemp(rChild) ? rChild : allocTemp();
        emitBinOp(0x59, dst, rChild, rChild, w);
        return dst;
    }
    if (dynamic_cast<CubeNode*>(un)) {
        const int tmp = allocTemp();
        emitBinOp(0x59, tmp, rChild, rChild, w); // tmp = x * x
        emitBinOp(0x59, tmp, tmp, rChild, w);    // tmp = (x * x) * x (dst == src1)
        freeTemp(rChild);
        return tmp;
    }
    if (dynamic_cast<SqrtNode*>(un)) {
        const int dst = isTemp(rChild) ? rChild : allocTemp();
        emitSqrt(dst, rChild, w);
        return dst;
    }
    if (dynamic_cast<NegNode*>(un)) {
        const int maskReg = allocTemp();
        const void* maskPtr = isF32() ? static_cast<const void*>(&kSignMaskF32)
                                      : static_cast<const void*>(&kSignMaskF64);
        emitLoadStaticConst(maskReg, maskPtr, w);
        emitBitwiseOp(/*isXor=*/true, maskReg, maskReg, rChild, w);
        freeTemp(rChild);
        return maskReg;
    }
    if (dynamic_cast<AbsNode*>(un)) {
        const int maskReg = allocTemp();
        const void* maskPtr = isF32() ? static_cast<const void*>(&kAbsMaskF32)
                                      : static_cast<const void*>(&kAbsMaskF64);
        emitLoadStaticConst(maskReg, maskPtr, w);
        emitBitwiseOp(/*isXor=*/false, maskReg, maskReg, rChild, w);
        freeTemp(rChild);
        return maskReg;
    }
    if (dynamic_cast<InvNode*>(un)) {
        const int oneReg = allocTemp();
        const void* onePtr = isF32() ? static_cast<const void*>(&kOneF32)
                                     : static_cast<const void*>(&kOneF64);
        emitLoadStaticConst(oneReg, onePtr, w);
        emitBinOp(0x5E, oneReg, oneReg, rChild, w); // oneReg = 1.0 / x (dst == src1)
        freeTemp(rChild);
        return oneReg;
    }
    if (dynamic_cast<ReluNode*>(un)) {
        const int zeroReg = allocTemp();
        emitZeroReg(zeroReg);
        // vmax(zero, x): mantem x como 2o operando (propaga NaN) com dst == src1
        emitBinOp(0x5F, zeroReg, zeroReg, rChild, w);
        freeTemp(rChild);
        return zeroReg;
    }

    // --- Grupo B: Transcendentais via libmvec / libm ---
    MathFunc mf = MathFunc::EXP;
    if (dynamic_cast<ExpNode*>(un))       mf = MathFunc::EXP;
    else if (dynamic_cast<LogNode*>(un))  mf = MathFunc::LOG;
    else if (dynamic_cast<SinNode*>(un))  mf = MathFunc::SIN;
    else if (dynamic_cast<CosNode*>(un))  mf = MathFunc::COS;
    else if (dynamic_cast<TanhNode*>(un)) mf = MathFunc::TANH;
    else if (dynamic_cast<ErfNode*>(un))  mf = MathFunc::ERF;
    else {
        throw std::runtime_error("JIT: operador unario nao suportado: " + un->getIdentifier());
    }

    const int dst = isTemp(rChild) ? rChild : allocTemp();
    const uint32_t allMask = (maxRegs_ == 32) ? 0xFFFFFFFFu : 0xFFFFu;
    const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
    const uint32_t saveMask = liveMask & ~(1u << dst);
    emitMathCall(mf, dst, rChild, -1, saveMask, w);
    return dst;
}

int JIT::emitBinaryOp(BinaryNode* bin, int rl, int rr, LaneWidth w) {
    if (dynamic_cast<PowNode*>(bin)) {
        int dst = -1;
        if (isTemp(rl)) {
            dst = rl;
            freeTemp(rr);
        } else if (isTemp(rr)) {
            dst = rr;
        } else {
            dst = allocTemp();
        }

        const uint32_t allMask = (maxRegs_ == 32) ? 0xFFFFFFFFu : 0xFFFFu;
        const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
        const uint32_t saveMask = liveMask & ~(1u << dst);
        emitMathCall(MathFunc::POW, dst, rl, rr, saveMask, w);
        return dst;
    }

    uint8_t op = 0;
    bool commutative = false;
    if (isOp(bin, "+"))       { op = 0x58; commutative = true; }
    else if (isOp(bin, "-"))  { op = 0x5C; commutative = false; }
    else if (isOp(bin, "*"))  { op = 0x59; commutative = true; }
    else if (isOp(bin, "/"))  { op = 0x5E; commutative = false; }
    else {
        throw std::runtime_error("JIT: operador nao suportado: " + bin->getIdentifier());
    }

    int dst = -1;
    if (useSSE2()) {
        if (isTemp(rl)) {
            dst = rl;
            emitBinOp(op, dst, rl, rr, w);
            freeTemp(rr);
        } else if (commutative && isTemp(rr)) {
            dst = rr;
            emitBinOp(op, dst, rr, rl, w);
        } else {
            dst = allocTemp();
            emitMoveReg(dst, rl, w);
            emitBinOp(op, dst, dst, rr, w);
            freeTemp(rr);
        }
    } else {
        if (isTemp(rl)) {
            dst = rl;
            emitBinOp(op, dst, rl, rr, w);
            freeTemp(rr);
        } else if (isTemp(rr)) {
            dst = rr;
            emitBinOp(op, dst, rl, rr, w);
        } else {
            dst = allocTemp();
            emitBinOp(op, dst, rl, rr, w);
        }
    }
    return dst;
}

// =============================================================================
// Geracao de Codigo: Forward Padrao (EVAL_BATCH / FUSED_SSE)
// =============================================================================

int JIT::emitExpr(BaseNode* node, LaneWidth w) {
    if (auto* v = dynamic_cast<VariableNode*>(node)) {
        auto it = pinnedVarReg_.find(v->id);
        if (it != pinnedVarReg_.end()) return it->second;
        const int dst = allocTemp();
        emitMovR64MemDisp(RAX, regX_, v->id * 8);
        emitLoadIndexed(dst, RAX, w);
        return dst;
    }

    if (auto* c = dynamic_cast<ConstantNode*>(node)) {
        const int idx = constIndex_.at(c);
        auto it = pinnedConstReg_.find(idx);
        if (it != pinnedConstReg_.end()) return it->second;
        const int dst = allocTemp();
        emitLoadConst(dst, idx, w);
        return dst;
    }

    if (auto* un = dynamic_cast<UnaryNode*>(node)) {
        const int rChild = emitExpr(un->child, w);
        return emitUnaryOp(un, rChild, w);
    }

    if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
        if (!dynamic_cast<PowNode*>(bin)) {
            FMAMatch fma = matchFMA(bin);
            if (fma.matched) {
                BaseNode* nodes[3] = {fma.a, fma.b, fma.c};
                int needs[3] = {
                    computeTempNeed(fma.a, true),
                    computeTempNeed(fma.b, true),
                    computeTempNeed(fma.c, true)
                };
                int order[3] = {0, 1, 2};
                std::sort(order, order + 3, [&](int i, int j) { return needs[i] > needs[j]; });

                int regs[3] = {-1, -1, -1};
                for (int k = 0; k < 3; ++k) {
                    regs[order[k]] = emitExpr(nodes[order[k]], w);
                }

                const int ra = regs[0], rb = regs[1], rc = regs[2];
                int dst = -1;

                if (isTemp(rc)) {
                    dst = rc;
                    emitFMAOp(fma.kind, true, dst, ra, rb, w);
                    freeTemp(ra);
                    freeTemp(rb);
                } else if (isTemp(ra)) {
                    dst = ra;
                    emitFMAOp(fma.kind, false, dst, rb, rc, w);
                    freeTemp(rb);
                    freeTemp(rc);
                } else if (isTemp(rb)) {
                    dst = rb;
                    emitFMAOp(fma.kind, false, dst, ra, rc, w);
                    freeTemp(ra);
                    freeTemp(rc);
                } else {
                    dst = allocTemp();
                    emitMoveReg(dst, rc, w);
                    emitFMAOp(fma.kind, true, dst, ra, rb, w);
                }
                return dst;
            }
        }

        const int nl = computeTempNeed(bin->left, true);
        const int nr = computeTempNeed(bin->right, true);
        int rl, rr;
        if (nl >= nr) {
            rl = emitExpr(bin->left, w);
            rr = emitExpr(bin->right, w);
        } else {
            rr = emitExpr(bin->right, w);
            rl = emitExpr(bin->left, w);
        }
        return emitBinaryOp(bin, rl, rr, w);
    }

    throw std::runtime_error("JIT: tipo de no AST nao suportado.");
}

void JIT::emitIterationBody(LaneWidth w) {
    for (const auto& [vId, reg] : pinnedVarsOrdered_) {
        emitMovR64MemDisp(RAX, regX_, vId * 8);
        emitLoadIndexed(reg, RAX, w);
    }

    resetTemps();
    const int resReg = emitExpr(ast_, w);

    if (kernel_ == JITKernel::EVAL_BATCH) {
        emitStoreIndexed(resReg, w);
        freeTemp(resReg);
        return;
    }

    const int yReg = allocTemp();
    emitLoadIndexed(yReg, regY_, w);

    const bool accInMem = (accSlotDisp_ >= 0);
    int acc = accInMem ? allocTemp() : accReg_;
    if (accInMem) {
        emitLoadVecRspDisp32(acc, accSlotDisp_);
    }

    if (useSSE2()) {
        int diffReg = -1;
        if (isTemp(resReg)) {
            diffReg = resReg;
            emitBinOp(0x5C, diffReg, resReg, yReg, w);
            freeTemp(yReg);
        } else {
            diffReg = allocTemp();
            emitMoveReg(diffReg, resReg, w);
            emitBinOp(0x5C, diffReg, diffReg, yReg, w);
            freeTemp(yReg);
        }
        emitBinOp(0x59, diffReg, diffReg, diffReg, w);
        emitBinOp(0x58, acc, acc, diffReg, w);
        freeTemp(diffReg);
    } else {
        emitBinOp(0x5C, yReg, resReg, yReg, w);
        freeTemp(resReg);

        if (enableFMA_) {
            emitFMAOp(FMAKind::FMADD, true, acc, yReg, yReg, w);
        } else {
            emitBinOp(0x59, yReg, yReg, yReg, w);
            emitBinOp(0x58, acc, acc, yReg, w);
        }
        freeTemp(yReg);
    }

    if (accInMem) {
        emitStoreVecRspDisp32(acc, accSlotDisp_);
        freeTemp(acc);
    }
}

// =============================================================================
// Geracao de Codigo: Forward + Backward Fundidos (FUSED_SSE_GRAD)
// =============================================================================

int JIT::emitForwardGrad(BaseNode* node, LaneWidth w) {
    auto itNeed = needConst_.find(node);
    const bool need = (itNeed != needConst_.end() && itNeed->second);

    int resReg = -1;
    if (!need) {
        // Subarvore sem constantes: avalia com FMA e pinning completos
        resReg = emitExpr(node, w);
    } else if (dynamic_cast<ConstantNode*>(node) || dynamic_cast<VariableNode*>(node)) {
        resReg = emitExpr(node, w);
    } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
        const int rChild = emitForwardGrad(un->child, w);
        resReg = emitUnaryOp(un, rChild, w);
    } else if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
        const int nl = computeTempNeed(bin->left, false);
        const int nr = computeTempNeed(bin->right, false);
        int rl, rr;
        if (nl >= nr) {
            rl = emitForwardGrad(bin->left, w);
            rr = emitForwardGrad(bin->right, w);
        } else {
            rr = emitForwardGrad(bin->right, w);
            rl = emitForwardGrad(bin->left, w);
        }
        resReg = emitBinaryOp(bin, rl, rr, w);
    } else {
        throw std::runtime_error("JIT: tipo de no AST nao suportado em emitForwardGrad.");
    }

    auto itSlot = valSlotDisp_.find(node);
    if (itSlot != valSlotDisp_.end()) {
        emitStoreVecRspDisp32(resReg, itSlot->second);
    }
    return resReg;
}

void JIT::emitReloadValue(const BaseNode* node, int dst, LaneWidth w) {
    if (auto* c = dynamic_cast<const ConstantNode*>(node)) {
        const int idx = constIndex_.at(c);
        auto pit = pinnedConstReg_.find(idx);
        if (pit != pinnedConstReg_.end()) {
            emitMoveReg(dst, pit->second, w);
        } else {
            emitLoadConst(dst, idx, w);
        }
        return;
    }
    if (auto* v = dynamic_cast<const VariableNode*>(node)) {
        auto pit = pinnedVarReg_.find(v->id);
        if (pit != pinnedVarReg_.end()) {
            emitMoveReg(dst, pit->second, w);
        } else {
            emitMovR64MemDisp(RAX, regX_, v->id * 8);
            emitLoadIndexed(dst, RAX, w);
        }
        return;
    }
    emitLoadVecRspDisp32(dst, valSlotDisp_.at(node));
}

void JIT::emitBackwardGrad(const BaseNode* node, int adjReg, int dualDepth, LaneWidth w) {
    if (!node || !needConst_.at(node)) {
        freeTemp(adjReg);
        return;
    }

    // Caso base: folha ConstantNode -> gradSlot[idx] += adjReg
    if (auto* c = dynamic_cast<const ConstantNode*>(node)) {
        const int idx = constIndex_.at(c);
        const int32_t slot = gradSlotDisp_[static_cast<std::size_t>(idx)];
        const int acc = allocTemp();
        emitLoadVecRspDisp32(acc, slot);
        emitBinOp(0x58, acc, acc, adjReg, w);
        emitStoreVecRspDisp32(acc, slot);
        freeTemp(acc);
        freeTemp(adjReg);
        return;
    }

    const void* signMaskPtr = isF32() ? static_cast<const void*>(&kSignMaskF32)
                                      : static_cast<const void*>(&kSignMaskF64);
    const void* onePtr      = isF32() ? static_cast<const void*>(&kOneF32)
                                      : static_cast<const void*>(&kOneF64);
    const void* halfPtr     = isF32() ? static_cast<const void*>(&kHalfF32)
                                      : static_cast<const void*>(&kHalfF64);
    const void* threePtr    = isF32() ? static_cast<const void*>(&kThreeF32)
                                      : static_cast<const void*>(&kThreeF64);
    const void* erfCoeffPtr = isF32() ? static_cast<const void*>(&kTwoOverSqrtPiF32)
                                      : static_cast<const void*>(&kTwoOverSqrtPiF64);

    auto negateInPlace = [&](int r) {
        const int s = allocTemp();
        emitLoadStaticConst(s, signMaskPtr, w);
        emitBitwiseOp(/*isXor=*/true, r, r, s, w);
        freeTemp(s);
    };

    if (auto* bin = dynamic_cast<const BinaryNode*>(node)) {
        const bool needL = needConst_.at(bin->left);
        const bool needR = needConst_.at(bin->right);
        const int32_t dualSlot = (needL && needR) ? adjSlotDisp_[static_cast<std::size_t>(dualDepth)] : -1;

        if (isOp(node, "+")) {
            if (needL && needR) {
                emitStoreVecRspDisp32(adjReg, dualSlot);
                emitBackwardGrad(bin->left, adjReg, dualDepth + 1, w);
                const int rAdj = allocTemp();
                emitLoadVecRspDisp32(rAdj, dualSlot);
                emitBackwardGrad(bin->right, rAdj, dualDepth + 1, w);
            } else {
                emitBackwardGrad(needL ? bin->left : bin->right, adjReg, dualDepth, w);
            }
            return;
        }

        if (isOp(node, "-")) {
            if (needL && needR) {
                emitStoreVecRspDisp32(adjReg, dualSlot);
                emitBackwardGrad(bin->left, adjReg, dualDepth + 1, w);
                const int rAdj = allocTemp();
                emitLoadVecRspDisp32(rAdj, dualSlot);
                negateInPlace(rAdj);
                emitBackwardGrad(bin->right, rAdj, dualDepth + 1, w);
            } else if (needL) {
                emitBackwardGrad(bin->left, adjReg, dualDepth, w);
            } else {
                negateInPlace(adjReg);
                emitBackwardGrad(bin->right, adjReg, dualDepth, w);
            }
            return;
        }

        if (isOp(node, "*")) {
            if (needL && needR) {
                emitStoreVecRspDisp32(adjReg, dualSlot);
                const int tR = allocTemp();
                emitReloadValue(bin->right, tR, w);
                emitBinOp(0x59, adjReg, adjReg, tR, w);
                freeTemp(tR);
                emitBackwardGrad(bin->left, adjReg, dualDepth + 1, w);

                const int rAdj = allocTemp();
                emitLoadVecRspDisp32(rAdj, dualSlot);
                const int tL = allocTemp();
                emitReloadValue(bin->left, tL, w);
                emitBinOp(0x59, rAdj, rAdj, tL, w);
                freeTemp(tL);
                emitBackwardGrad(bin->right, rAdj, dualDepth + 1, w);
            } else {
                const int t = allocTemp();
                emitReloadValue(needL ? bin->right : bin->left, t, w);
                emitBinOp(0x59, adjReg, adjReg, t, w);
                freeTemp(t);
                emitBackwardGrad(needL ? bin->left : bin->right, adjReg, dualDepth, w);
            }
            return;
        }

        if (isOp(node, "/")) {
            // q = adj / R; adjL = q; adjR = -(q * v)
            const int rVal = allocTemp();
            emitReloadValue(bin->right, rVal, w);
            emitBinOp(0x5E, adjReg, adjReg, rVal, w);
            freeTemp(rVal);

            auto makeAdjR = [&](int qReg) {
                const int vVal = allocTemp();
                emitLoadVecRspDisp32(vVal, valSlotDisp_.at(node));
                emitBinOp(0x59, qReg, qReg, vVal, w);
                emitLoadStaticConst(vVal, signMaskPtr, w);
                emitBitwiseOp(/*isXor=*/true, qReg, qReg, vVal, w);
                freeTemp(vVal);
            };

            if (needL && needR) {
                emitStoreVecRspDisp32(adjReg, dualSlot);
                emitBackwardGrad(bin->left, adjReg, dualDepth + 1, w);
                const int q2 = allocTemp();
                emitLoadVecRspDisp32(q2, dualSlot);
                makeAdjR(q2);
                emitBackwardGrad(bin->right, q2, dualDepth + 1, w);
            } else if (needL) {
                emitBackwardGrad(bin->left, adjReg, dualDepth, w);
            } else {
                makeAdjR(adjReg);
                emitBackwardGrad(bin->right, adjReg, dualDepth, w);
            }
            return;
        }

        if (dynamic_cast<const PowNode*>(bin)) {
            const uint32_t allMask = (maxRegs_ == 32) ? 0xFFFFFFFFu : 0xFFFFu;
            if (needL && needR) {
                emitStoreVecRspDisp32(adjReg, dualSlot);
            }
            if (needL) {
                // adjL = adj * R * L^(R - 1)
                const int rL   = allocTemp();
                const int rR   = allocTemp();
                const int rOne = allocTemp();
                const int rRm1 = allocTemp();
                emitReloadValue(bin->left, rL, w);
                emitReloadValue(bin->right, rR, w);
                emitLoadStaticConst(rOne, onePtr, w);
                emitMoveReg(rRm1, rR, w);
                emitBinOp(0x5C, rRm1, rRm1, rOne, w);
                freeTemp(rOne);

                const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
                const uint32_t saveMask = liveMask & ~(1u << rL) & ~(1u << rRm1);
                emitMathCall(MathFunc::POW, rL, rL, rRm1, saveMask, w);
                freeTemp(rRm1);

                emitBinOp(0x59, rL, rL, rR, w);
                freeTemp(rR);
                emitBinOp(0x59, adjReg, adjReg, rL, w);
                freeTemp(rL);
                emitBackwardGrad(bin->left, adjReg, dualDepth + (needR ? 1 : 0), w);
            }
            if (needR) {
                // adjR = adj * v * log(L)
                const int rAdj = needL ? allocTemp() : adjReg;
                if (needL) {
                    emitLoadVecRspDisp32(rAdj, dualSlot);
                }
                const int rL = allocTemp();
                emitReloadValue(bin->left, rL, w);
                const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
                const uint32_t saveMask = liveMask & ~(1u << rL);
                emitMathCall(MathFunc::LOG, rL, rL, -1, saveMask, w);

                const int rV = allocTemp();
                emitLoadVecRspDisp32(rV, valSlotDisp_.at(node));
                emitBinOp(0x59, rL, rL, rV, w);
                freeTemp(rV);
                emitBinOp(0x59, rAdj, rAdj, rL, w);
                freeTemp(rL);
                emitBackwardGrad(bin->right, rAdj, dualDepth + (needL ? 1 : 0), w);
            }
            return;
        }

        throw std::runtime_error("JIT AD: operador binario nao suportado: " + bin->getIdentifier());
    }

    if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
        const uint32_t allMask = (maxRegs_ == 32) ? 0xFFFFFFFFu : 0xFFFFu;

        if (dynamic_cast<const NegNode*>(un)) {
            negateInPlace(adjReg);
        } else if (dynamic_cast<const SquareNode*>(un)) {
            // adj *= 2 * u
            const int u = allocTemp();
            emitReloadValue(un->child, u, w);
            emitBinOp(0x58, u, u, u, w);
            emitBinOp(0x59, adjReg, adjReg, u, w);
            freeTemp(u);
        } else if (dynamic_cast<const CubeNode*>(un)) {
            // adj *= 3 * u^2
            const int u = allocTemp();
            const int k = allocTemp();
            emitReloadValue(un->child, u, w);
            emitBinOp(0x59, u, u, u, w);
            emitLoadStaticConst(k, threePtr, w);
            emitBinOp(0x59, u, u, k, w);
            emitBinOp(0x59, adjReg, adjReg, u, w);
            freeTemp(k);
            freeTemp(u);
        } else if (dynamic_cast<const SqrtNode*>(un)) {
            // adj *= 0.5 / v
            const int v = allocTemp();
            const int k = allocTemp();
            emitLoadVecRspDisp32(v, valSlotDisp_.at(node));
            emitLoadStaticConst(k, halfPtr, w);
            emitBinOp(0x59, adjReg, adjReg, k, w);
            emitBinOp(0x5E, adjReg, adjReg, v, w);
            freeTemp(k);
            freeTemp(v);
        } else if (dynamic_cast<const InvNode*>(un)) {
            // adj *= -v^2
            const int v = allocTemp();
            emitLoadVecRspDisp32(v, valSlotDisp_.at(node));
            emitBinOp(0x59, v, v, v, w);
            emitBinOp(0x59, adjReg, adjReg, v, w);
            emitLoadStaticConst(v, signMaskPtr, w);
            emitBitwiseOp(/*isXor=*/true, adjReg, adjReg, v, w);
            freeTemp(v);
        } else if (dynamic_cast<const ExpNode*>(un)) {
            // adj *= v
            const int v = allocTemp();
            emitLoadVecRspDisp32(v, valSlotDisp_.at(node));
            emitBinOp(0x59, adjReg, adjReg, v, w);
            freeTemp(v);
        } else if (dynamic_cast<const LogNode*>(un)) {
            // adj /= u
            const int u = allocTemp();
            emitReloadValue(un->child, u, w);
            emitBinOp(0x5E, adjReg, adjReg, u, w);
            freeTemp(u);
        } else if (dynamic_cast<const TanhNode*>(un)) {
            // adj *= (1 - v^2)
            const int v = allocTemp();
            const int one = allocTemp();
            emitLoadVecRspDisp32(v, valSlotDisp_.at(node));
            emitLoadStaticConst(one, onePtr, w);
            if (enableFMA_) {
                emitFMAOp(FMAKind::FNMADD, true, one, v, v, w);
            } else {
                emitBinOp(0x59, v, v, v, w);
                emitBinOp(0x5C, one, one, v, w);
            }
            emitBinOp(0x59, adjReg, adjReg, one, w);
            freeTemp(one);
            freeTemp(v);
        } else if (dynamic_cast<const SinNode*>(un)) {
            // adj *= cos(u)
            const int u = allocTemp();
            emitReloadValue(un->child, u, w);
            const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
            const uint32_t saveMask = liveMask & ~(1u << u);
            emitMathCall(MathFunc::COS, u, u, -1, saveMask, w);
            emitBinOp(0x59, adjReg, adjReg, u, w);
            freeTemp(u);
        } else if (dynamic_cast<const CosNode*>(un)) {
            // adj *= -sin(u)
            const int u = allocTemp();
            emitReloadValue(un->child, u, w);
            const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
            const uint32_t saveMask = liveMask & ~(1u << u);
            emitMathCall(MathFunc::SIN, u, u, -1, saveMask, w);
            emitBinOp(0x59, adjReg, adjReg, u, w);
            emitLoadStaticConst(u, signMaskPtr, w);
            emitBitwiseOp(/*isXor=*/true, adjReg, adjReg, u, w);
            freeTemp(u);
        } else if (dynamic_cast<const ErfNode*>(un)) {
            // adj *= (2 / sqrt(pi)) * exp(-u^2)  [vetorizado via libmvec]
            const int u = allocTemp();
            const int s = allocTemp();
            emitReloadValue(un->child, u, w);
            emitBinOp(0x59, u, u, u, w);
            emitLoadStaticConst(s, signMaskPtr, w);
            emitBitwiseOp(/*isXor=*/true, u, u, s, w);
            freeTemp(s);

            const uint32_t liveMask = pinnedMask_ | ((allMask & ~pinnedMask_) & ~freeMask_);
            const uint32_t saveMask = liveMask & ~(1u << u);
            emitMathCall(MathFunc::EXP, u, u, -1, saveMask, w);

            const int k = allocTemp();
            emitLoadStaticConst(k, erfCoeffPtr, w);
            emitBinOp(0x59, u, u, k, w);
            emitBinOp(0x59, adjReg, adjReg, u, w);
            freeTemp(k);
            freeTemp(u);
        } else if (dynamic_cast<const AbsNode*>(un)) {
            // adj *= sign(u)  -> adj ^ (u & signMask)
            const int u = allocTemp();
            const int mask = allocTemp();
            emitReloadValue(un->child, u, w);
            emitLoadStaticConst(mask, signMaskPtr, w);
            emitBitwiseOp(/*isXor=*/false, u, u, mask, w);
            emitBitwiseOp(/*isXor=*/true, adjReg, adjReg, u, w);
            freeTemp(mask);
            freeTemp(u);
        } else if (dynamic_cast<const ReluNode*>(un)) {
            // adj *= (u > 0 ? 1 : 0)
            const int u = allocTemp();
            emitReloadValue(un->child, u, w);
            emitMaskGtZero(adjReg, u, adjReg, w);
            freeTemp(u);
        } else {
            throw std::runtime_error("JIT AD: operador unario nao suportado: " + un->getIdentifier());
        }

        emitBackwardGrad(un->child, adjReg, dualDepth, w);
        return;
    }

    throw std::runtime_error("JIT AD: tipo de no AST nao suportado.");
}

void JIT::emitGradIterationBody(LaneWidth w) {
    for (const auto& [vId, reg] : pinnedVarsOrdered_) {
        emitMovR64MemDisp(RAX, regX_, vId * 8);
        emitLoadIndexed(reg, RAX, w);
    }

    resetTemps();
    const int resReg = emitForwardGrad(ast_, w);

    const int yReg = allocTemp();
    emitLoadIndexed(yReg, regY_, w);

    // Garante que diffReg seja um registrador temporario (nunca sobrescreve pinado)
    int diffReg = -1;
    if (useSSE2()) {
        if (isTemp(resReg)) {
            diffReg = resReg;
            emitBinOp(0x5C, diffReg, resReg, yReg, w);
            freeTemp(yReg);
        } else {
            diffReg = allocTemp();
            emitMoveReg(diffReg, resReg, w);
            emitBinOp(0x5C, diffReg, diffReg, yReg, w);
            freeTemp(yReg);
        }
    } else {
        diffReg = yReg;
        emitBinOp(0x5C, diffReg, resReg, yReg, w);
        freeTemp(resReg);
    }

    // Acumula SSE += diff * diff
    const bool accInMem = (accSlotDisp_ >= 0);
    const int acc = accInMem ? allocTemp() : accReg_;
    if (accInMem) {
        emitLoadVecRspDisp32(acc, accSlotDisp_);
    }

    if (enableFMA_) {
        emitFMAOp(FMAKind::FMADD, true, acc, diffReg, diffReg, w);
    } else {
        const int sq = allocTemp();
        emitBinOp(0x59, sq, diffReg, diffReg, w);
        emitBinOp(0x58, acc, acc, sq, w);
        freeTemp(sq);
    }

    if (accInMem) {
        emitStoreVecRspDisp32(acc, accSlotDisp_);
        freeTemp(acc);
    }

    // Dispara AD reverso usando diff = (y_hat - y) como adjunto inicial (fator 2/n no wrapper C++)
    emitBackwardGrad(ast_, diffReg, 0, w);
}

// =============================================================================
// Compilacao Principal
// =============================================================================

void JIT::compile() {
    buf_.clear();
    buf_.reserve(kernel_ == JITKernel::FUSED_SSE_GRAD ? 2048 : 1024);
    hasMathCalls_ = false;
    frameBytes_ = 0;
    numCoeffs_ = 0;
    gradOutPtrDisp_ = -1;
    gradSlotDisp_.clear();
    adjSlotDisp_.clear();
    needConst_.clear();
    valSlotDisp_.clear();
    maxDualDepth_ = 0;
    defaultCoeffsF64_.clear();
    defaultCoeffsF32_.clear();
    constIndex_.clear();

    std::unordered_map<int, int> varCounts;
    std::unordered_map<int, int> constCounts;
    analyzeAST(ast_, varCounts, constCounts);
    numCoeffs_ = defaultCoeffsF64_.size();
    planRegisterPinning(varCounts, constCounts);

    const bool isGrad = (kernel_ == JITKernel::FUSED_SSE_GRAD);
    const bool isSSE  = (kernel_ == JITKernel::FUSED_SSE || isGrad);

    if (isGrad) {
        analyzeGradNeeds(ast_);
        maxDualDepth_ = computeDualDepth(ast_);
    }

    if (hasMathCalls_) {
        regX_   = RBX;
        regC_   = R13;
        regY_   = R14;
        regN_   = R12;
        regI_   = R15;
        regEnd_ = RBP;
    } else {
        regX_   = RDI;
        regC_   = RSI;
        regY_   = RDX;
        regN_   = RCX;
        regI_   = R8;
        regEnd_ = R9;
    }

    // Calcula tamanho do frame de pilha respeitando area reservada de emitMathCall e alinhamento ABI
    const int32_t vb = vecByteWidth();
    int32_t cursor = 0;
    if (hasMathCalls_) {
        cursor = (maxRegs_ + 3) * vb;
    } else if (accSlotDisp_ >= 0) {
        cursor = vb;
    }

    if (isGrad) {
        layoutGradFrame(cursor);
    }

    if (hasMathCalls_) {
        // 6 pushes (48B) -> rsp = 16k+8; frameBytes_ = 16m+8 garante rsp % 16 == 0 antes de call
        frameBytes_ = ((cursor + 15) & ~15) + 8;
    } else if (cursor > 0) {
        frameBytes_ = (cursor + 15) & ~15;
    } else {
        frameBytes_ = 0;
    }

    const int laneScale = isF32() ? 2 : 1;
    const int simdWidth = (mode_ == SIMDMode::AVX512_FMA) ? (8 * laneScale)
                        : (mode_ == SIMDMode::AVX2_FMA)   ? (4 * laneScale) : 1;
    const LaneWidth vecLane = (mode_ == SIMDMode::AVX512_FMA) ? LaneWidth::VEC_512
                            : (mode_ == SIMDMode::AVX2_FMA)   ? LaneWidth::VEC_256
                                                              : LaneWidth::SCALAR;

    // 1) Prologo
    if (hasMathCalls_) {
        emitPushReg(RBP);
        emitPushReg(RBX);
        emitPushReg(R12);
        emitPushReg(R13);
        emitPushReg(R14);
        emitPushReg(R15);
        emitSubRspImm32(frameBytes_);

        if (isGrad) {
            emitStoreGprRspDisp32(R8, gradOutPtrDisp_);
        }

        emitMovR64R64(regX_, RDI);
        emitMovR64R64(regC_, RSI);
        emitMovR64R64(regY_, RDX);
        emitMovR64R64(regN_, RCX);
    } else if (frameBytes_ > 0) {
        emitSubRspImm32(frameBytes_);
        if (isGrad) {
            // Salva 5o argumento (grad_out em R8) antes de regI_ (R8) ser zerado
            emitStoreGprRspDisp32(R8, gradOutPtrDisp_);
        }
    }

    for (const auto& [cIdx, reg] : pinnedConstsOrdered_) {
        emitLoadConst(reg, cIdx, vecLane);
    }

    if (isSSE) {
        if (accSlotDisp_ >= 0) {
            resetTemps();
            const int z = allocTemp();
            emitZeroReg(z);
            emitStoreVecRspDisp32(z, accSlotDisp_);
            freeTemp(z);
        } else {
            emitZeroReg(accReg_);
        }
    }

    if (isGrad && numCoeffs_ > 0) {
        resetTemps();
        const int z = allocTemp();
        emitZeroReg(z);
        for (std::size_t c = 0; c < numCoeffs_; ++c) {
            emitStoreVecRspDisp32(z, gradSlotDisp_[c]);
        }
        freeTemp(z);
    }

    emitXorR32Self(regI_);

    // 2) Loop vetorizado
    if (simdWidth > 1) {
        emitMovR64R64(regEnd_, regN_);
        emitAndR64Imm8(regEnd_, static_cast<int8_t>(-simdWidth));

        const std::size_t vecLoopStart = buf_.size();
        emitCmpR64R64(regI_, regEnd_);
        const std::size_t jumpToTail = emitJaeRel32Placeholder();

        if (isGrad) {
            emitGradIterationBody(vecLane);
        } else {
            emitIterationBody(vecLane);
        }

        emitAddR64Imm8(regI_, static_cast<int8_t>(simdWidth));
        emitJmpRel32(vecLoopStart);

        patchRel32(jumpToTail, buf_.size());

        if (isSSE) {
            if (accSlotDisp_ >= 0) {
                emitLoadVecRspDisp32(0, accSlotDisp_);
                emitHorizontalSumToScalar(0);
                emitStoreVecRspDisp32(0, accSlotDisp_);
            } else {
                emitHorizontalSumToScalar(accReg_);
            }
        }

        if (isGrad) {
            for (std::size_t c = 0; c < numCoeffs_; ++c) {
                emitLoadVecRspDisp32(0, gradSlotDisp_[c]);
                emitHorizontalSumToScalar(0);
                emitStoreVecRspDisp32(0, gradSlotDisp_[c]);
            }
        }
    }

    // 3) Loop escalar (cauda)
    const std::size_t scalarLoopStart = buf_.size();
    emitCmpR64R64(regI_, regN_);
    const std::size_t jumpToDone = emitJaeRel32Placeholder();

    if (isGrad) {
        emitGradIterationBody(LaneWidth::SCALAR);
    } else {
        emitIterationBody(LaneWidth::SCALAR);
    }

    emitAddR64Imm8(regI_, 1);
    emitJmpRel32(scalarLoopStart);

    patchRel32(jumpToDone, buf_.size());

    // 4) Epilogo
    if (isGrad && numCoeffs_ > 0) {
        const int32_t elemBytes = traitsFor(precision_).elemBytes;
        emitLoadGprRspDisp32(R10, gradOutPtrDisp_);
        for (std::size_t c = 0; c < numCoeffs_; ++c) {
            emitLoadVecRspDisp32(1, gradSlotDisp_[c]);
            emitStoreScalarMemDisp(1, R10, static_cast<int32_t>(c) * elemBytes);
        }
    }

    if (isSSE) {
        if (accSlotDisp_ >= 0) {
            emitLoadVecRspDisp32(0, accSlotDisp_);
        } else {
            emitMoveReg(0, accReg_, LaneWidth::SCALAR);
        }
    }

    if (hasMathCalls_) {
        emitAddRspImm32(frameBytes_);
        emitPopReg(R15);
        emitPopReg(R14);
        emitPopReg(R13);
        emitPopReg(R12);
        emitPopReg(RBX);
        emitPopReg(RBP);
    } else if (frameBytes_ > 0) {
        emitAddRspImm32(frameBytes_);
    }

    if (!useSSE2()) {
        emitVzeroupper();
    }
    emitRet();

    // 5) Publica o codigo
    allocExecutable();

    if (debug_) {
        const char* kName = (kernel_ == JITKernel::FUSED_SSE_GRAD) ? "FUSED_SSE_GRAD"
                          : (kernel_ == JITKernel::FUSED_SSE)      ? "FUSED_SSE"
                                                                   : "EVAL_BATCH";
        std::cout << "[JIT] kernel=" << kName
                  << " | prec=" << precisionName(precision_)
                  << " | mode=" << modeName(mode_)
                  << " | width=" << simdWidth
                  << " | fma=" << (enableFMA_ ? "ON" : "OFF")
                  << " | mathCalls=" << (hasMathCalls_ ? "ON" : "OFF")
                  << " | libmvec=" << (libmvecAvailable() ? "ON" : "FALLBACK")
                  << " | coeffs=" << numCoeffs_
                  << " | valSlots=" << valSlotDisp_.size()
                  << " | frame=" << frameBytes_
                  << " | bytes=" << emittedBytes_ << '\n';
    }
}