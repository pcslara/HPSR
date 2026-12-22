#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ast.h"

class RPNEvaluator {
public:
    static constexpr std::size_t kBlockSizeF64 = 64;
    static constexpr std::size_t kBlockSizeF32 = 128;

    explicit RPNEvaluator(const BaseNode* ast);

    void evalBatch(const double* const* X_cols, double* out, std::size_t n) const;
    void evalBatch(const double* const* X_cols,
                   const double* coeffs,
                   double* out,
                   std::size_t n) const;

    void evalBatch(const float* const* X_cols, float* out, std::size_t n) const;
    void evalBatch(const float* const* X_cols,
                   const float* coeffs,
                   float* out,
                   std::size_t n) const;

    double evalSSE(const double* const* X_cols,
                   const double* coeffs,
                   const double* Y,
                   std::size_t n) const;
    double evalMSE(const double* const* X_cols,
                   const double* coeffs,
                   const double* Y,
                   std::size_t n) const;
    double evalMSE(const double* const* X_cols,
                   const double* Y,
                   std::size_t n) const;

    float evalSSE(const float* const* X_cols,
                  const float* coeffs,
                  const float* Y,
                  std::size_t n) const;
    float evalMSE(const float* const* X_cols,
                  const float* coeffs,
                  const float* Y,
                  std::size_t n) const;
    float evalMSE(const float* const* X_cols,
                  const float* Y,
                  std::size_t n) const;

    std::size_t numInstructions() const noexcept { return instrs_.size(); }
    int numSlots() const noexcept { return numSlots_; }
    std::size_t numConstants() const noexcept { return defaultCoeffsF64_.size(); }

    const std::vector<double>& defaultCoeffsF64() const noexcept { return defaultCoeffsF64_; }
    const std::vector<float>& defaultCoeffsF32() const noexcept { return defaultCoeffsF32_; }

private:
    enum class Op : uint8_t {
        // Binarios
        ADD = 0,
        SUB,
        MUL,
        DIV,
        POW,
        // Unarios (Hardware)
        NEG,
        ABS,
        SQUARE,
        CUBE,
        SQRT,
        INV,
        RELU,
        // Unarios (Transcendentais)
        EXP,
        LOG,
        SIN,
        COS,
        TANH,
        ERF
    };

    enum class OperandKind : uint8_t {
        VAR = 0,
        CONST = 1,
        SLOT = 2
    };

    struct Operand {
        OperandKind kind = OperandKind::CONST;
        int idx = 0;
    };

    struct RPNInstr {
        Op op = Op::ADD;
        Operand lhs;
        Operand rhs;
        int dstSlot = 0;
        bool isUnary = false;
    };

    std::vector<RPNInstr> instrs_;
    Operand rootResult_;
    int numSlots_ = 0;
    std::vector<double> defaultCoeffsF64_;
    std::vector<float> defaultCoeffsF32_;

    Operand compileNode(const BaseNode* node, std::vector<int>& freeSlots);

    template <typename T, std::size_t BlockSize>
    void evalBatchImpl(const T* const* X_cols,
                       const T* coeffs,
                       T* out,
                       std::size_t n) const;

    template <typename T, std::size_t BlockSize>
    T evalSSEImpl(const T* const* X_cols,
                  const T* coeffs,
                  const T* Y,
                  std::size_t n) const;

    template <typename T, std::size_t BlockSize, std::size_t FixedLen>
    const T* evalBlock(const T* const* X_cols,
                       const T* coeffs,
                       T* scratch,
                       std::size_t offset,
                       std::size_t runtimeLen,
                       T& scalarOut,
                       bool& isScalarOut) const noexcept;
};