#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ast.h"

enum class SIMDMode {
    AUTO,
    SCALAR_SSE2,
    AVX2_FMA,
    AVX512_FMA
};

enum class JITKernel {
    EVAL_BATCH,
    FUSED_SSE,
    FUSED_SSE_GRAD
};

enum class Precision {
    F64,
    F32
};

using JITBatchFuncF64 = void (*)(const double* const* X_cols,
                                 const double* coeffs,
                                 double* out,
                                 std::size_t n);

using JITSSEFuncF64 = double (*)(const double* const* X_cols,
                                 const double* coeffs,
                                 const double* Y,
                                 std::size_t n);

using JITSSEGradFuncF64 = double (*)(const double* const* X_cols,
                                     const double* coeffs,
                                     const double* Y,
                                     std::size_t n,
                                     double* grad_out);

using JITBatchFuncF32 = void (*)(const float* const* X_cols,
                                 const float* coeffs,
                                 float* out,
                                 std::size_t n);

using JITSSEFuncF32 = float (*)(const float* const* X_cols,
                                const float* coeffs,
                                const float* Y,
                                std::size_t n);

using JITSSEGradFuncF32 = float (*)(const float* const* X_cols,
                                    const float* coeffs,
                                    const float* Y,
                                    std::size_t n,
                                    float* grad_out);

using JITBatchFunc   = JITBatchFuncF64;
using JITSSEFunc     = JITSSEFuncF64;
using JITSSEGradFunc = JITSSEGradFuncF64;

class JITCodeArena {
public:
    static constexpr std::size_t kDefaultCapacity = 256 * 1024;
    static constexpr std::size_t kAlignment = 64;

    explicit JITCodeArena(std::size_t requestedCapacity = kDefaultCapacity);
    ~JITCodeArena();

    JITCodeArena(const JITCodeArena&) = delete;
    JITCodeArena& operator=(const JITCodeArena&) = delete;

    bool isValid() const noexcept { return base_ != nullptr; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t usedBytes() const noexcept { return offset_; }
    std::size_t activeKernels() const noexcept {
        return activeCount_.load(std::memory_order_relaxed);
    }

    void* allocate(std::size_t bytes, std::size_t& allocatedSlice) noexcept;
    void release() noexcept;

private:
    uint8_t* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
    std::atomic<std::size_t> activeCount_{0};
};

class JIT {
public:
    JIT(BaseNode* ast,
        std::vector<std::string> vars,
        SIMDMode requestedMode = SIMDMode::AUTO,
        bool enableFMA = true,
        bool debug = false,
        JITKernel kernel = JITKernel::EVAL_BATCH,
        Precision precision = Precision::F64);

    static JIT compileBatch(BaseNode* ast,
                            std::vector<std::string> vars,
                            SIMDMode requestedMode = SIMDMode::AUTO,
                            bool enableFMA = true,
                            bool debug = false,
                            Precision precision = Precision::F64);

    static JIT compileMSE(BaseNode* ast,
                          std::vector<std::string> vars,
                          SIMDMode requestedMode = SIMDMode::AUTO,
                          bool enableFMA = true,
                          bool debug = false,
                          Precision precision = Precision::F64);

    static JIT compileMSEGrad(BaseNode* ast,
                              std::vector<std::string> vars,
                              SIMDMode requestedMode = SIMDMode::AUTO,
                              bool enableFMA = true,
                              bool debug = false,
                              Precision precision = Precision::F64);

    static std::shared_ptr<JITCodeArena> threadArena();

    ~JIT();

    JIT(const JIT&) = delete;
    JIT& operator=(const JIT&) = delete;

    JIT(JIT&& other) noexcept;
    JIT& operator=(JIT&& other) noexcept;

    JITBatchFuncF64   getBatchFunc() const noexcept      { return reinterpret_cast<JITBatchFuncF64>(code_); }
    JITSSEFuncF64     getSSEFunc() const noexcept        { return reinterpret_cast<JITSSEFuncF64>(code_); }
    JITSSEGradFuncF64 getSSEGradFunc() const noexcept    { return reinterpret_cast<JITSSEGradFuncF64>(code_); }
    JITBatchFuncF64   getBatchFuncF64() const noexcept   { return reinterpret_cast<JITBatchFuncF64>(code_); }
    JITSSEFuncF64     getSSEFuncF64() const noexcept     { return reinterpret_cast<JITSSEFuncF64>(code_); }
    JITSSEGradFuncF64 getSSEGradFuncF64() const noexcept { return reinterpret_cast<JITSSEGradFuncF64>(code_); }
    JITBatchFuncF32   getBatchFuncF32() const noexcept   { return reinterpret_cast<JITBatchFuncF32>(code_); }
    JITSSEFuncF32     getSSEFuncF32() const noexcept     { return reinterpret_cast<JITSSEFuncF32>(code_); }
    JITSSEGradFuncF32 getSSEGradFuncF32() const noexcept { return reinterpret_cast<JITSSEGradFuncF32>(code_); }
    void* getFunc() const noexcept { return code_; }

    void evalBatch(const double* const* X_cols, double* out, std::size_t n) const;
    void evalBatch(const double* const* X_cols, const double* coeffs, double* out, std::size_t n) const;

    void evalBatch(const float* const* X_cols, float* out, std::size_t n) const;
    void evalBatch(const float* const* X_cols, const float* coeffs, float* out, std::size_t n) const;

    double evalSSE(const double* const* X_cols, const double* coeffs, const double* Y, std::size_t n) const;
    double evalMSE(const double* const* X_cols, const double* coeffs, const double* Y, std::size_t n) const;
    double evalMSE(const double* const* X_cols, const double* Y, std::size_t n) const;

    float evalSSE(const float* const* X_cols, const float* coeffs, const float* Y, std::size_t n) const;
    float evalMSE(const float* const* X_cols, const float* coeffs, const float* Y, std::size_t n) const;
    float evalMSE(const float* const* X_cols, const float* Y, std::size_t n) const;

    double evalSSEGrad(const double* const* X_cols, const double* coeffs,
                       const double* Y, std::size_t n, double* grad_out) const;
    double evalMSEGrad(const double* const* X_cols, const double* coeffs,
                       const double* Y, std::size_t n, double* grad_out) const;
    double evalMSEGrad(const double* const* X_cols,
                       const double* Y, std::size_t n, double* grad_out) const;

    float evalSSEGrad(const float* const* X_cols, const float* coeffs,
                      const float* Y, std::size_t n, float* grad_out) const;
    float evalMSEGrad(const float* const* X_cols, const float* coeffs,
                      const float* Y, std::size_t n, float* grad_out) const;
    float evalMSEGrad(const float* const* X_cols,
                      const float* Y, std::size_t n, float* grad_out) const;

    SIMDMode activeMode() const noexcept { return mode_; }
    JITKernel kernelType() const noexcept { return kernel_; }
    Precision precision() const noexcept { return precision_; }
    bool fmaEnabled() const noexcept { return enableFMA_; }
    bool usingArena() const noexcept { return arena_ != nullptr; }
    bool hasMathCalls() const noexcept { return hasMathCalls_; }
    std::size_t numCoeffs() const noexcept { return numCoeffs_; }
    std::size_t codeBytes() const noexcept { return emittedBytes_; }
    std::size_t mappedBytes() const noexcept { return mappedBytes_; }

    static bool cpuSupportsAVX2FMA();
    static bool cpuSupportsAVX512F();
    static bool libmvecAvailable();
    static const char* modeName(SIMDMode m) noexcept;
    static const char* precisionName(Precision p) noexcept;

private:
    enum class FMAKind {
        FMADD,
        FMSUB,
        FNMADD
    };

    enum class LaneWidth {
        SCALAR,
        VEC_256,
        VEC_512
    };

    enum class MathFunc {
        EXP,
        LOG,
        SIN,
        COS,
        TANH,
        POW,
        ERF
    };

    struct FMAMatch {
        bool matched = false;
        FMAKind kind = FMAKind::FMADD;
        BaseNode* a = nullptr;
        BaseNode* b = nullptr;
        BaseNode* c = nullptr;
    };

    static constexpr int RAX = 0;
    static constexpr int RCX = 1;
    static constexpr int RDX = 2;
    static constexpr int RBX = 3;
    static constexpr int RBP = 5;
    static constexpr int RSI = 6;
    static constexpr int RDI = 7;
    static constexpr int R8  = 8;
    static constexpr int R9  = 9;
    static constexpr int R10 = 10;
    static constexpr int R12 = 12;
    static constexpr int R13 = 13;
    static constexpr int R14 = 14;
    static constexpr int R15 = 15;

    int regX_   = RDI;
    int regC_   = RSI;
    int regY_   = RDX;
    int regN_   = RCX;
    int regI_   = R8;
    int regEnd_ = R9;
    int32_t accSlotDisp_ = -1;

    BaseNode* ast_ = nullptr;
    std::vector<std::string> vars_;
    SIMDMode mode_ = SIMDMode::SCALAR_SSE2;
    JITKernel kernel_ = JITKernel::EVAL_BATCH;
    Precision precision_ = Precision::F64;
    bool enableFMA_ = false;
    bool debug_ = false;
    bool hasMathCalls_ = false;
    int32_t frameBytes_ = 0;

    // Metadados do kernel FUSED_SSE_GRAD
    std::size_t numCoeffs_ = 0;
    int32_t gradOutPtrDisp_ = -1;
    std::vector<int32_t> gradSlotDisp_;
    std::vector<int32_t> adjSlotDisp_;
    std::unordered_map<const BaseNode*, bool> needConst_;
    std::unordered_map<const BaseNode*, int32_t> valSlotDisp_;
    int maxDualDepth_ = 0;

    std::vector<double> defaultCoeffsF64_;
    std::vector<float> defaultCoeffsF32_;
    std::unordered_map<const ConstantNode*, int> constIndex_;
    std::unordered_map<int, int> pinnedConstReg_;
    std::unordered_map<int, int> pinnedVarReg_;
    std::vector<std::pair<int, int>> pinnedConstsOrdered_;
    std::vector<std::pair<int, int>> pinnedVarsOrdered_;

    int accReg_ = -1;
    uint32_t pinnedMask_ = 0;
    uint32_t freeMask_ = 0;
    int maxRegs_ = 16;

    std::vector<uint8_t> buf_;
    std::shared_ptr<JITCodeArena> arena_;
    void* code_ = nullptr;
    std::size_t emittedBytes_ = 0;
    std::size_t mappedBytes_ = 0;

    static SIMDMode resolveMode(SIMDMode req);
    void releaseCode() noexcept;
    void allocExecutable();

    // Emissores x86-64 de baixo nivel
    void emit8(uint8_t b);
    void emit32(int32_t v);
    void emit64(uint64_t v);
    void patchRel32(std::size_t dispPos, std::size_t targetPos);
    void emitXorR32Self(int r);
    void emitMovR64R64(int dst, int src);
    void emitMovR64Imm64(int dst, uint64_t imm);
    void emitAndR64Imm8(int dst, int8_t imm);
    void emitAddR64Imm8(int dst, int8_t imm);
    void emitSubRspImm32(int32_t bytes);
    void emitAddRspImm32(int32_t bytes);
    void emitCmpR64R64(int lhs, int rhs);
    std::size_t emitJaeRel32Placeholder();
    void emitJmpRel32(std::size_t targetPos);
    void emitMovR64MemDisp(int dst, int base, int32_t disp);
    void emitStoreGprRspDisp32(int reg, int32_t disp);
    void emitLoadGprRspDisp32(int reg, int32_t disp);
    void emitCallReg(int r);
    void emitBaseDispModRM(int reg, int base, int32_t disp);
    void emitVzeroupper();
    void emitRet();

    void emitVEX3(int reg, int idx, int rm, int vvvv,
                  uint8_t mmmmm, uint8_t W, uint8_t L, uint8_t pp);
    void emitEVEX_RR(int reg, int vvvv, int rm,
                     uint8_t mm, uint8_t W, uint8_t LL, uint8_t pp);
    void emitEVEX_Mem(int reg, int index, int base, int vvvv,
                      uint8_t mm, uint8_t W, uint8_t LL, uint8_t pp);

    bool useEVEX() const noexcept { return mode_ == SIMDMode::AVX512_FMA; }
    bool useSSE2() const noexcept { return mode_ == SIMDMode::SCALAR_SSE2; }
    bool isF32() const noexcept { return precision_ == Precision::F32; }
    int vecByteWidth() const noexcept { return useEVEX() ? 64 : (useSSE2() ? 16 : 32); }
    void emitPushReg(int r);
    void emitPopReg(int r);
    void emitZeroReg(int r);
    void emitMoveReg(int dst, int src, LaneWidth w);
    void emitStoreVecRspDisp32(int reg, int32_t disp);
    void emitLoadVecRspDisp32(int reg, int32_t disp);
    void emitStoreScalarMemDisp(int srcXmm, int baseGpr, int32_t disp);
    void emitLoadStaticConst(int dst, const void* ptr, LaneWidth w);
    void emitLoadIndexed(int dst, int base, LaneWidth w);
    void emitStoreIndexed(int src, LaneWidth w);
    void emitLoadConst(int dst, int idx, LaneWidth w);
    void emitBinOp(uint8_t opcode, int dst, int src1, int src2, LaneWidth w);
    void emitBitwiseOp(bool isXor, int dst, int src1, int src2, LaneWidth w);
    void emitMaskGtZero(int dst, int condReg, int valReg, LaneWidth w);
    void emitSqrt(int dst, int src, LaneWidth w);
    void emitFMAOp(FMAKind kind, bool use231, int dst, int src1, int src2, LaneWidth w);
    void emitHorizontalSumToScalar(int acc);
    void emitMathCall(MathFunc fn, int dst, int arg0, int arg1, uint32_t saveMask, LaneWidth w);

    static bool isOp(const BaseNode* n, const char* sym);
    static bool isLeafNode(const BaseNode* n) noexcept;
    static void* resolveMathFn(MathFunc fn, SIMDMode mode, Precision prec, LaneWidth w);
    FMAMatch matchFMA(BaseNode* node) const;
    void analyzeAST(BaseNode* node,
                    std::unordered_map<int, int>& varCounts,
                    std::unordered_map<int, int>& constCounts);
    int computeTempNeed(BaseNode* node, bool allowFMA = true) const;
    void planRegisterPinning(const std::unordered_map<int, int>& varCounts,
                             const std::unordered_map<int, int>& constCounts);

    // Analise e emissao de AD reverso (FUSED_SSE_GRAD)
    bool analyzeGradNeeds(const BaseNode* node);
    int  computeDualDepth(const BaseNode* node) const;
    void layoutGradFrame(int32_t& cursor);
    int  emitUnaryOp(UnaryNode* un, int rChild, LaneWidth w);
    int  emitBinaryOp(BinaryNode* bin, int rl, int rr, LaneWidth w);
    int  emitForwardGrad(BaseNode* node, LaneWidth w);
    void emitReloadValue(const BaseNode* node, int dst, LaneWidth w);
    void emitBackwardGrad(const BaseNode* node, int adjReg, int dualDepth, LaneWidth w);
    void emitGradIterationBody(LaneWidth w);

    void resetTemps() noexcept;
    bool isTemp(int r) const noexcept;
    int allocTemp();
    void freeTemp(int r) noexcept;

    int emitExpr(BaseNode* node, LaneWidth w);
    void emitIterationBody(LaneWidth w);
    void compile();
};