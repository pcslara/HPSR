#include "rpn_eval.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstring>

namespace {

constexpr int kMaxStaticSlots = 16;

// Functors binarios
struct AddOp { template <typename T> constexpr T operator()(T a, T b) const noexcept { return a + b; } };
struct SubOp { template <typename T> constexpr T operator()(T a, T b) const noexcept { return a - b; } };
struct MulOp { template <typename T> constexpr T operator()(T a, T b) const noexcept { return a * b; } };
struct DivOp { template <typename T> constexpr T operator()(T a, T b) const noexcept { return a / b; } };
struct PowOp { template <typename T> T operator()(T a, T b) const noexcept { return std::pow(a, b); } };

// Functors unarios
struct NegOp    { template <typename T> constexpr T operator()(T x) const noexcept { return -x; } };
struct AbsOp    { template <typename T> T operator()(T x) const noexcept { return std::abs(x); } };
struct SquareOp { template <typename T> constexpr T operator()(T x) const noexcept { return x * x; } };
struct CubeOp   { template <typename T> constexpr T operator()(T x) const noexcept { return (x * x) * x; } };
struct SqrtOp   { template <typename T> T operator()(T x) const noexcept { return std::sqrt(x); } };
struct InvOp    { template <typename T> constexpr T operator()(T x) const noexcept { return T(1) / x; } };
struct ReluOp {
    template <typename T>
    constexpr T operator()(T x) const noexcept {
        return x > T(0) ? x : T(0);
    }
};
struct ExpOp    { template <typename T> T operator()(T x) const noexcept { return std::exp(x); } };
struct LogOp    { template <typename T> T operator()(T x) const noexcept { return std::log(x); } };
struct SinOp    { template <typename T> T operator()(T x) const noexcept { return std::sin(x); } };
struct CosOp    { template <typename T> T operator()(T x) const noexcept { return std::cos(x); } };
struct TanhOp   { template <typename T> T operator()(T x) const noexcept { return std::tanh(x); } };
struct ErfOp    { template <typename T> T operator()(T x) const noexcept { return std::erf(x); } };

inline bool isFiniteBits(double x) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

inline bool isFiniteBits(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x7F800000U) != 0x7F800000U;
}



template <typename OpFn, typename T, std::size_t FixedLen>
inline void execBinary(T* dst,
                       const T* aPtr, T aVal, bool aScalar,
                       const T* bPtr, T bVal, bool bScalar,
                       std::size_t runtimeLen,
                       OpFn op) noexcept {
    const std::size_t len = (FixedLen > 0) ? FixedLen : runtimeLen;

    if (!aScalar && !bScalar) {
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) dst[k] = op(aPtr[k], bPtr[k]);
    } else if (!aScalar && bScalar) {
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) dst[k] = op(aPtr[k], bVal);
    } else if (aScalar && !bScalar) {
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) dst[k] = op(aVal, bPtr[k]);
    } else {
        const T res = op(aVal, bVal);
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) dst[k] = res;
    }
}

template <typename OpFn, typename T, std::size_t FixedLen>
inline void execUnary(T* dst,
                      const T* aPtr, T aVal, bool aScalar,
                      std::size_t runtimeLen,
                      OpFn op) noexcept {
    const std::size_t len = (FixedLen > 0) ? FixedLen : runtimeLen;

    if (!aScalar) {
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) dst[k] = op(aPtr[k]);
    } else {
        const T res = op(aVal);
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) dst[k] = res;
    }
}

template <typename T, std::size_t FixedLen>
inline T accumulateBlockSSE(const T* predPtr,
                            T predScalar,
                            bool isScalar,
                            const T* yPtr,
                            std::size_t runtimeLen) noexcept {
    const std::size_t len = (FixedLen > 0) ? FixedLen : runtimeLen;
    T blockSSE = T(0);

    if (!isScalar) {
        #pragma omp simd reduction(+:blockSSE)
        for (std::size_t k = 0; k < len; ++k) {
            const T diff = predPtr[k] - yPtr[k];
            blockSSE += diff * diff;
        }
    } else {
        #pragma omp simd reduction(+:blockSSE)
        for (std::size_t k = 0; k < len; ++k) {
            const T diff = predScalar - yPtr[k];
            blockSSE += diff * diff;
        }
    }
    return blockSSE;
}

template <typename T, std::size_t FixedLen>
inline void writeBlockOut(const T* predPtr,
                          T predScalar,
                          bool isScalar,
                          T* outPtr,
                          std::size_t runtimeLen) noexcept {
    const std::size_t len = (FixedLen > 0) ? FixedLen : runtimeLen;
    if (!isScalar) {
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) outPtr[k] = predPtr[k];
    } else {
        #pragma omp simd
        for (std::size_t k = 0; k < len; ++k) outPtr[k] = predScalar;
    }
}

} // namespace

RPNEvaluator::RPNEvaluator(const BaseNode* ast) {
    if (!ast) {
        throw std::invalid_argument("RPNEvaluator: AST pointer is null.");
    }
    std::vector<int> freeSlots;
    rootResult_ = compileNode(ast, freeSlots);
}

RPNEvaluator::Operand RPNEvaluator::compileNode(const BaseNode* node,
                                                std::vector<int>& freeSlots) {
    if (const auto* v = dynamic_cast<const VariableNode*>(node)) {
        return {OperandKind::VAR, v->id};
    }

    if (const auto* c = dynamic_cast<const ConstantNode*>(node)) {
        const int idx = static_cast<int>(defaultCoeffsF64_.size());
        defaultCoeffsF64_.push_back(c->value);
        defaultCoeffsF32_.push_back(static_cast<float>(c->value));
        return {OperandKind::CONST, idx};
    }

    if (const auto* bin = dynamic_cast<const BinaryNode*>(node)) {
        const Operand lhs = compileNode(bin->left, freeSlots);
        const Operand rhs = compileNode(bin->right, freeSlots);

        Op op = Op::ADD;
        if (dynamic_cast<const AddNode*>(bin))      op = Op::ADD;
        else if (dynamic_cast<const SubNode*>(bin)) op = Op::SUB;
        else if (dynamic_cast<const MulNode*>(bin)) op = Op::MUL;
        else if (dynamic_cast<const DivNode*>(bin)) op = Op::DIV;
        else if (dynamic_cast<const PowNode*>(bin)) op = Op::POW;
        else {
            throw std::runtime_error("RPNEvaluator: operador binario nao suportado: " +
                                     bin->getIdentifier());
        }

        int dstSlot = -1;
        if (lhs.kind == OperandKind::SLOT) {
            dstSlot = lhs.idx;
            if (rhs.kind == OperandKind::SLOT && rhs.idx != dstSlot) {
                freeSlots.push_back(rhs.idx);
            }
        } else if (rhs.kind == OperandKind::SLOT) {
            dstSlot = rhs.idx;
        } else if (!freeSlots.empty()) {
            dstSlot = freeSlots.back();
            freeSlots.pop_back();
        } else {
            dstSlot = numSlots_++;
        }

        instrs_.push_back({op, lhs, rhs, dstSlot, false});
        return {OperandKind::SLOT, dstSlot};
    }

    if (const auto* un = dynamic_cast<const UnaryNode*>(node)) {
        const Operand child = compileNode(un->child, freeSlots);

        Op op = Op::NEG;
        if (dynamic_cast<const NegNode*>(un))         op = Op::NEG;
        else if (dynamic_cast<const AbsNode*>(un))    op = Op::ABS;
        else if (dynamic_cast<const SquareNode*>(un)) op = Op::SQUARE;
        else if (dynamic_cast<const CubeNode*>(un))   op = Op::CUBE;
        else if (dynamic_cast<const SqrtNode*>(un))   op = Op::SQRT;
        else if (dynamic_cast<const InvNode*>(un))    op = Op::INV;
        else if (dynamic_cast<const ReluNode*>(un))   op = Op::RELU;
        else if (dynamic_cast<const ExpNode*>(un))    op = Op::EXP;
        else if (dynamic_cast<const LogNode*>(un))    op = Op::LOG;
        else if (dynamic_cast<const SinNode*>(un))    op = Op::SIN;
        else if (dynamic_cast<const CosNode*>(un))    op = Op::COS;
        else if (dynamic_cast<const TanhNode*>(un))   op = Op::TANH;
        else if (dynamic_cast<const ErfNode*>(un))    op = Op::ERF;
        else {
            throw std::runtime_error("RPNEvaluator: operador unario nao suportado: " +
                                     un->getIdentifier());
        }

        int dstSlot = -1;
        if (child.kind == OperandKind::SLOT) {
            dstSlot = child.idx;
        } else if (!freeSlots.empty()) {
            dstSlot = freeSlots.back();
            freeSlots.pop_back();
        } else {
            dstSlot = numSlots_++;
        }

        instrs_.push_back({op, child, {}, dstSlot, true});
        return {OperandKind::SLOT, dstSlot};
    }

    throw std::runtime_error("RPNEvaluator: tipo de no AST nao suportado.");
}

template <typename T, std::size_t BlockSize, std::size_t FixedLen>
const T* RPNEvaluator::evalBlock(const T* const* X_cols,
                                 const T* coeffs,
                                 T* scratch,
                                 std::size_t offset,
                                 std::size_t runtimeLen,
                                 T& scalarOut,
                                 bool& isScalarOut) const noexcept {
    if (instrs_.empty()) {
        if (rootResult_.kind == OperandKind::VAR) {
            isScalarOut = false;
            return X_cols[rootResult_.idx] + offset;
        }
        isScalarOut = true;
        scalarOut = coeffs[rootResult_.idx];
        return nullptr;
    }

    for (const RPNInstr& ins : instrs_) {
        const T* aPtr = nullptr;
        T aVal = T(0);
        bool aScalar = false;
        switch (ins.lhs.kind) {
            case OperandKind::VAR:   aPtr = X_cols[ins.lhs.idx] + offset; break;
            case OperandKind::SLOT:  aPtr = scratch + static_cast<std::size_t>(ins.lhs.idx) * BlockSize; break;
            case OperandKind::CONST: aVal = coeffs[ins.lhs.idx]; aScalar = true; break;
        }

        T* dst = scratch + static_cast<std::size_t>(ins.dstSlot) * BlockSize;

        if (ins.isUnary) {
            switch (ins.op) {
                case Op::NEG:    execUnary<NegOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, NegOp{});    break;
                case Op::ABS:    execUnary<AbsOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, AbsOp{});    break;
                case Op::SQUARE: execUnary<SquareOp, T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, SquareOp{}); break;
                case Op::CUBE:   execUnary<CubeOp,   T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, CubeOp{});   break;
                case Op::SQRT:   execUnary<SqrtOp,   T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, SqrtOp{});   break;
                case Op::INV:    execUnary<InvOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, InvOp{});    break;
                case Op::RELU:   execUnary<ReluOp,   T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, ReluOp{});   break;
                case Op::EXP:    execUnary<ExpOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, ExpOp{});    break;
                case Op::LOG:    execUnary<LogOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, LogOp{});    break;
                case Op::SIN:    execUnary<SinOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, SinOp{});    break;
                case Op::COS:    execUnary<CosOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, CosOp{});    break;
                case Op::TANH:   execUnary<TanhOp,   T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, TanhOp{});   break;
                case Op::ERF:    execUnary<ErfOp,    T, FixedLen>(dst, aPtr, aVal, aScalar, runtimeLen, ErfOp{});   break;
                default: break;
            }
            continue;
        }

        const T* bPtr = nullptr;
        T bVal = T(0);
        bool bScalar = false;
        switch (ins.rhs.kind) {
            case OperandKind::VAR:   bPtr = X_cols[ins.rhs.idx] + offset; break;
            case OperandKind::SLOT:  bPtr = scratch + static_cast<std::size_t>(ins.rhs.idx) * BlockSize; break;
            case OperandKind::CONST: bVal = coeffs[ins.rhs.idx]; bScalar = true; break;
        }

        switch (ins.op) {
            case Op::ADD: execBinary<AddOp, T, FixedLen>(dst, aPtr, aVal, aScalar, bPtr, bVal, bScalar, runtimeLen, AddOp{}); break;
            case Op::SUB: execBinary<SubOp, T, FixedLen>(dst, aPtr, aVal, aScalar, bPtr, bVal, bScalar, runtimeLen, SubOp{}); break;
            case Op::MUL: execBinary<MulOp, T, FixedLen>(dst, aPtr, aVal, aScalar, bPtr, bVal, bScalar, runtimeLen, MulOp{}); break;
            case Op::DIV: execBinary<DivOp, T, FixedLen>(dst, aPtr, aVal, aScalar, bPtr, bVal, bScalar, runtimeLen, DivOp{}); break;
            case Op::POW: execBinary<PowOp, T, FixedLen>(dst, aPtr, aVal, aScalar, bPtr, bVal, bScalar, runtimeLen, PowOp{}); break;
            default: break;
        }
    }

    isScalarOut = false;
    return scratch + static_cast<std::size_t>(rootResult_.idx) * BlockSize;
}

template <typename T, std::size_t BlockSize>
void RPNEvaluator::evalBatchImpl(const T* const* X_cols,
                                 const T* coeffs,
                                 T* out,
                                 std::size_t n) const {
    if (n == 0) return;

    alignas(64) T staticBuf[kMaxStaticSlots * BlockSize];
    std::vector<T> dynamicBuf;
    T* scratch = staticBuf;
    if (numSlots_ > kMaxStaticSlots) {
        dynamicBuf.resize(static_cast<std::size_t>(numSlots_) * BlockSize);
        scratch = dynamicBuf.data();
    }

    std::size_t offset = 0;
    const std::size_t fullLimit = n - (n % BlockSize);

    for (; offset < fullLimit; offset += BlockSize) {
        T scalarRes = T(0);
        bool isScalar = false;
        const T* predPtr = evalBlock<T, BlockSize, BlockSize>(
            X_cols, coeffs, scratch, offset, BlockSize, scalarRes, isScalar);
        writeBlockOut<T, BlockSize>(predPtr, scalarRes, isScalar, out + offset, BlockSize);
    }

    if (offset < n) {
        const std::size_t rem = n - offset;
        T scalarRes = T(0);
        bool isScalar = false;
        const T* predPtr = evalBlock<T, BlockSize, 0>(
            X_cols, coeffs, scratch, offset, rem, scalarRes, isScalar);
        writeBlockOut<T, 0>(predPtr, scalarRes, isScalar, out + offset, rem);
    }
}

template <typename T, std::size_t BlockSize>
T RPNEvaluator::evalSSEImpl(const T* const* X_cols,
                            const T* coeffs,
                            const T* Y,
                            std::size_t n) const {
    if (n == 0) return T(0);

    alignas(64) T staticBuf[kMaxStaticSlots * BlockSize];
    std::vector<T> dynamicBuf;
    T* scratch = staticBuf;
    if (numSlots_ > kMaxStaticSlots) {
        dynamicBuf.resize(static_cast<std::size_t>(numSlots_) * BlockSize);
        scratch = dynamicBuf.data();
    }

    T totalSSE = T(0);
    std::size_t offset = 0;
    const std::size_t fullLimit = n - (n % BlockSize);

    for (; offset < fullLimit; offset += BlockSize) {
        T scalarRes = T(0);
        bool isScalar = false;
        const T* predPtr = evalBlock<T, BlockSize, BlockSize>(
            X_cols, coeffs, scratch, offset, BlockSize, scalarRes, isScalar);
        totalSSE += accumulateBlockSSE<T, BlockSize>(
            predPtr, scalarRes, isScalar, Y + offset, BlockSize);
    }

    if (offset < n) {
        const std::size_t rem = n - offset;
        T scalarRes = T(0);
        bool isScalar = false;
        const T* predPtr = evalBlock<T, BlockSize, 0>(
            X_cols, coeffs, scratch, offset, rem, scalarRes, isScalar);
        totalSSE += accumulateBlockSSE<T, 0>(
            predPtr, scalarRes, isScalar, Y + offset, rem);
    }

    return totalSSE;
}

void RPNEvaluator::evalBatch(const double* const* X_cols, double* out, std::size_t n) const {
    evalBatchImpl<double, kBlockSizeF64>(X_cols, defaultCoeffsF64_.data(), out, n);
}
void RPNEvaluator::evalBatch(const double* const* X_cols, const double* coeffs, double* out, std::size_t n) const {
    evalBatchImpl<double, kBlockSizeF64>(X_cols, coeffs, out, n);
}
void RPNEvaluator::evalBatch(const float* const* X_cols, float* out, std::size_t n) const {
    evalBatchImpl<float, kBlockSizeF32>(X_cols, defaultCoeffsF32_.data(), out, n);
}
void RPNEvaluator::evalBatch(const float* const* X_cols, const float* coeffs, float* out, std::size_t n) const {
    evalBatchImpl<float, kBlockSizeF32>(X_cols, coeffs, out, n);
}
double RPNEvaluator::evalSSE(const double* const* X_cols, const double* coeffs, const double* Y, std::size_t n) const {
    return evalSSEImpl<double, kBlockSizeF64>(X_cols, coeffs, Y, n);
}
double RPNEvaluator::evalMSE(const double* const* X_cols, const double* coeffs, const double* Y, std::size_t n) const {
    if (n == 0) return 0.0;
    const double sse = evalSSE(X_cols, coeffs, Y, n);
    return isFiniteBits(sse) ? (sse / static_cast<double>(n)) : std::numeric_limits<double>::infinity();
}
double RPNEvaluator::evalMSE(const double* const* X_cols, const double* Y, std::size_t n) const {
    return evalMSE(X_cols, defaultCoeffsF64_.data(), Y, n);
}
float RPNEvaluator::evalSSE(const float* const* X_cols, const float* coeffs, const float* Y, std::size_t n) const {
    return evalSSEImpl<float, kBlockSizeF32>(X_cols, coeffs, Y, n);
}
float RPNEvaluator::evalMSE(const float* const* X_cols, const float* coeffs, const float* Y, std::size_t n) const {
    if (n == 0) return 0.0f;
    const float sse = evalSSE(X_cols, coeffs, Y, n);
    return isFiniteBits(sse) ? (sse / static_cast<float>(n)) : std::numeric_limits<float>::infinity();
}
float RPNEvaluator::evalMSE(const float* const* X_cols, const float* Y, std::size_t n) const {
    return evalMSE(X_cols, defaultCoeffsF32_.data(), Y, n);
}