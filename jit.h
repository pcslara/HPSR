#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "ast.h"

enum class SIMDMode {
    AUTO,
    SCALAR_SSE2,
    AVX2_FMA,
    AVX512_FMA
};

// Assinatura ABI System V AMD64 (Linux):
//   rdi = X_cols (SoA: X_cols[var_id][i])
//   rsi = coeffs (constantes na ordem DFS esquerda->direita)
//   rdx = out    (saida: out[i])
//   rcx = n      (numero de amostras)
using JITBatchFunc = void (*)(const double* const* X_cols,
                              const double* coeffs,
                              double* out,
                              std::size_t n);

class JIT {
public:
    JIT(BaseNode* ast,
        std::vector<std::string> vars,
        SIMDMode requestedMode = SIMDMode::AUTO,
        bool enableFMA = true,
        bool debug = false)
        : ast_(ast),
          vars_(std::move(vars)),
          mode_(resolveMode(requestedMode)),
          enableFMA_(enableFMA && mode_ != SIMDMode::SCALAR_SSE2),
          debug_(debug) {
        if (!ast_) {
            throw std::invalid_argument("JIT: AST pointer is null.");
        }
        compile();
    }

    ~JIT() {
        releaseCode();
    }

    JIT(const JIT&) = delete;
    JIT& operator=(const JIT&) = delete;

    JIT(JIT&& other) noexcept
        : ast_(other.ast_),
          vars_(std::move(other.vars_)),
          mode_(other.mode_),
          enableFMA_(other.enableFMA_),
          debug_(other.debug_),
          defaultCoeffs_(std::move(other.defaultCoeffs_)),
          code_(other.code_),
          codeSize_(other.codeSize_) {
        other.code_ = nullptr;
        other.codeSize_ = 0;
    }

    JIT& operator=(JIT&& other) noexcept {
        if (this != &other) {
            releaseCode();
            ast_ = other.ast_;
            vars_ = std::move(other.vars_);
            mode_ = other.mode_;
            enableFMA_ = other.enableFMA_;
            debug_ = other.debug_;
            defaultCoeffs_ = std::move(other.defaultCoeffs_);
            code_ = other.code_;
            codeSize_ = other.codeSize_;
            other.code_ = nullptr;
            other.codeSize_ = 0;
        }
        return *this;
    }

    JITBatchFunc getBatchFunc() const noexcept {
        return reinterpret_cast<JITBatchFunc>(code_);
    }

    // Compatibilidade: ponteiro bruto da função gerada
    void* getFunc() const noexcept { return code_; }

    // Usa as constantes atuais capturadas da AST
    void evalBatch(const double* const* X_cols, double* out, std::size_t n) const {
        getBatchFunc()(X_cols, defaultCoeffs_.data(), out, n);
    }

    // Usa coeficientes externos (ideal para L-BFGS sem recompilar a AST!)
    void evalBatch(const double* const* X_cols,
                   const double* coeffs,
                   double* out,
                   std::size_t n) const {
        getBatchFunc()(X_cols, coeffs, out, n);
    }

    SIMDMode activeMode() const noexcept { return mode_; }
    bool fmaEnabled() const noexcept { return enableFMA_; }
    std::size_t codeBytes() const noexcept { return codeSize_; }

    static bool cpuSupportsAVX2FMA() {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
        return false;
#endif
    }

    static bool cpuSupportsAVX512F() {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f");
#else
        return false;
#endif
    }

    static const char* modeName(SIMDMode m) noexcept {
        switch (m) {
            case SIMDMode::SCALAR_SSE2: return "SCALAR_SSE2";
            case SIMDMode::AVX2_FMA:    return "AVX2_256";
            case SIMDMode::AVX512_FMA:  return "AVX512_512";
            default:                    return "AUTO";
        }
    }

private:
    enum class FMAKind {
        FMADD,   // +(a * b) + c
        FMSUB,   // +(a * b) - c
        FNMADD   // -(a * b) + c  == c - a * b
    };

    enum class LaneWidth {
        SCALAR_64,
        VEC_256,
        VEC_512
    };

    // Registradores GPR (ABI System V AMD64 - todos caller-saved)
    static constexpr int RAX = 0; // ponteiro X_cols[var_id]
    static constexpr int RCX = 1; // arg4: n
    static constexpr int RDX = 2; // arg3: out
    static constexpr int RSI = 6; // arg2: coeffs
    static constexpr int RDI = 7; // arg1: X_cols
    static constexpr int R8  = 8; // indice i do loop
    static constexpr int R9  = 9; // limite vetorizado n & ~(W-1)

    BaseNode* ast_ = nullptr;
    std::vector<std::string> vars_;
    SIMDMode mode_ = SIMDMode::SCALAR_SSE2;
    bool enableFMA_ = false;
    bool debug_ = false;

    std::vector<double> defaultCoeffs_;
    std::unordered_map<const ConstantNode*, int> constIndex_;
    std::unordered_map<int, int> pinnedConstReg_; // const_idx -> reg
    std::unordered_map<int, int> pinnedVarReg_;   // var_id    -> reg
    std::vector<std::pair<int, int>> pinnedConstsOrdered_;
    std::vector<std::pair<int, int>> pinnedVarsOrdered_;

    uint32_t pinnedMask_ = 0;
    uint32_t freeMask_ = 0;
    int maxRegs_ = 16;

    std::vector<uint8_t> buf_;
    void* code_ = nullptr;
    std::size_t codeSize_ = 0;

    static SIMDMode resolveMode(SIMDMode req) {
        if (req == SIMDMode::AUTO) {
            if (cpuSupportsAVX512F()) return SIMDMode::AVX512_FMA;
            if (cpuSupportsAVX2FMA()) return SIMDMode::AVX2_FMA;
            return SIMDMode::SCALAR_SSE2;
        }
        if (req == SIMDMode::AVX512_FMA && !cpuSupportsAVX512F()) {
            throw std::runtime_error("CPU nao suporta AVX-512F.");
        }
        if (req == SIMDMode::AVX2_FMA && !cpuSupportsAVX2FMA()) {
            throw std::runtime_error("CPU nao suporta AVX2+FMA.");
        }
        return req;
    }

    void releaseCode() noexcept {
        if (code_) {
            munmap(code_, codeSize_);
            code_ = nullptr;
            codeSize_ = 0;
        }
    }

    // =========================================================================
    // Emissores de bytes de baixo nivel (x86-64 / SSE2 / VEX / EVEX)
    // =========================================================================

    void emit8(uint8_t b) { buf_.push_back(b); }

    void emit32(int32_t v) {
        uint8_t tmp[4];
        std::memcpy(tmp, &v, 4);
        buf_.insert(buf_.end(), tmp, tmp + 4);
    }

    void patchRel32(std::size_t dispPos, std::size_t targetPos) {
        const int32_t rel = static_cast<int32_t>(
            static_cast<int64_t>(targetPos) - static_cast<int64_t>(dispPos + 4));
        std::memcpy(&buf_[dispPos], &rel, 4);
    }

    // --- GPR (controle do loop e enderecamento) ---

    void emitXorR32Self(int r) {
        if (r >= 8) emit8(0x45); // REX.RB
        emit8(0x31);
        emit8(static_cast<uint8_t>(0xC0 | ((r & 7) << 3) | (r & 7)));
    }

    void emitMovR64R64(int dst, int src) {
        uint8_t rex = 0x48 | ((src >= 8) ? 0x04 : 0) | ((dst >= 8) ? 0x01 : 0);
        emit8(rex);
        emit8(0x89);
        emit8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
    }

    void emitAndR64Imm8(int dst, int8_t imm) {
        uint8_t rex = 0x48 | ((dst >= 8) ? 0x01 : 0);
        emit8(rex);
        emit8(0x83);
        emit8(static_cast<uint8_t>(0xE0 | (dst & 7)));
        emit8(static_cast<uint8_t>(imm));
    }

    void emitAddR64Imm8(int dst, int8_t imm) {
        uint8_t rex = 0x48 | ((dst >= 8) ? 0x01 : 0);
        emit8(rex);
        emit8(0x83);
        emit8(static_cast<uint8_t>(0xC0 | (dst & 7)));
        emit8(static_cast<uint8_t>(imm));
    }

    void emitCmpR64R64(int lhs, int rhs) {
        uint8_t rex = 0x48 | ((rhs >= 8) ? 0x04 : 0) | ((lhs >= 8) ? 0x01 : 0);
        emit8(rex);
        emit8(0x39);
        emit8(static_cast<uint8_t>(0xC0 | ((rhs & 7) << 3) | (lhs & 7)));
    }

    std::size_t emitJaeRel32Placeholder() {
        emit8(0x0F);
        emit8(0x83);
        std::size_t pos = buf_.size();
        emit32(0);
        return pos;
    }

    void emitJmpRel32(std::size_t targetPos) {
        emit8(0xE9);
        std::size_t pos = buf_.size();
        emit32(0);
        patchRel32(pos, targetPos);
    }

    // mov dst, [base + disp] (valido para base != rsp/rbp/r12/r13)
    void emitMovR64MemDisp(int dst, int base, int32_t disp) {
        uint8_t rex = 0x48 | ((dst >= 8) ? 0x04 : 0) | ((base >= 8) ? 0x01 : 0);
        emit8(rex);
        emit8(0x8B);
        emitBaseDispModRM(dst, base, disp);
    }

    void emitBaseDispModRM(int reg, int base, int32_t disp) {
        const uint8_t r = static_cast<uint8_t>(reg & 7);
        const uint8_t b = static_cast<uint8_t>(base & 7);
        if (disp == 0) {
            emit8(static_cast<uint8_t>(0x00 | (r << 3) | b));
        } else if (disp >= -128 && disp <= 127) {
            emit8(static_cast<uint8_t>(0x40 | (r << 3) | b));
            emit8(static_cast<uint8_t>(static_cast<int8_t>(disp)));
        } else {
            emit8(static_cast<uint8_t>(0x80 | (r << 3) | b));
            emit32(disp);
        }
    }

    void emitVzeroupper() {
        emit8(0xC5);
        emit8(0xF8);
        emit8(0x77);
    }

    void emitRet() { emit8(0xC3); }

    // --- Prefixos VEX (3 bytes) e EVEX (4 bytes) ---

    // mmmmm: 1=0F, 2=0F38, 3=0F3A | pp: 0=none, 1=66, 2=F3, 3=F2
    void emitVEX3(int reg, int idx, int rm, int vvvv,
                  uint8_t mmmmm, uint8_t W, uint8_t L, uint8_t pp) {
        const uint8_t R = (~(reg >> 3)) & 1;
        const uint8_t X = (~(idx >> 3)) & 1;
        const uint8_t B = (~(rm  >> 3)) & 1;
        emit8(0xC4);
        emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (mmmmm & 0x1F)));
        emit8(static_cast<uint8_t>((W << 7) | (((~vvvv) & 0x0F) << 3) | (L << 2) | (pp & 0x03)));
    }

    // Reg-Reg EVEX: em mod=11, X carrega bit 4 de rm!
    // LL: 0=128/scalar, 1=256, 2=512
    void emitEVEX_RR(int reg, int vvvv, int rm,
                     uint8_t mm, uint8_t W, uint8_t LL, uint8_t pp) {
        const uint8_t R  = (~(reg  >> 3)) & 1;
        const uint8_t Rp = (~(reg  >> 4)) & 1;
        const uint8_t B  = (~(rm   >> 3)) & 1;
        const uint8_t X  = (~(rm   >> 4)) & 1; // rm[4]
        const uint8_t Vp = (~(vvvv >> 4)) & 1;

        emit8(0x62);
        emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (Rp << 4) | (mm & 0x03)));
        emit8(static_cast<uint8_t>((W << 7) | (((~vvvv) & 0x0F) << 3) | 0x04 | (pp & 0x03)));
        emit8(static_cast<uint8_t>((LL << 5) | (Vp << 3)));
    }

    // Memoria EVEX (base/index sao GPRs 0..15)
    void emitEVEX_Mem(int reg, int index, int base, int vvvv,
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

    // =========================================================================
    // Emissores unificados de operacoes vetoriais/escalares
    // =========================================================================

    bool useEVEX() const noexcept { return mode_ == SIMDMode::AVX512_FMA; }
    bool useSSE2() const noexcept { return mode_ == SIMDMode::SCALAR_SSE2; }

    // Copia registrador -> registrador (vmovapd / movapd)
    void emitMoveReg(int dst, int src, LaneWidth w) {
        if (dst == src) return;
        if (useSSE2()) {
            emit8(0x66);
            if (dst >= 8 || src >= 8) {
                emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src >= 8) ? 1 : 0)));
            }
            emit8(0x0F);
            emit8(0x28);
            emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7)));
        } else if (useEVEX()) {
            uint8_t LL = (w == LaneWidth::VEC_512) ? 2 : 0;
            emitEVEX_RR(dst, 0, src, /*mm=0F*/ 1, /*W=1*/ 1, LL, /*pp=66*/ 1);
            emit8(0x28);
            emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7)));
        } else {
            uint8_t L = (w == LaneWidth::VEC_256) ? 1 : 0;
            emitVEX3(dst, 0, src, 0, /*0F*/ 1, /*W=0*/ 0, L, /*66*/ 1);
            emit8(0x28);
            emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7)));
        }
    }

    // Carrega [base + R8*8] em dst (base = RAX ou RDX)
    void emitLoadIndexed(int dst, int base, LaneWidth w) {
        const uint8_t modrm = static_cast<uint8_t>(0x00 | ((dst & 7) << 3) | 4); // SIB
        const uint8_t sib   = static_cast<uint8_t>(0xC0 | ((R8 & 7) << 3) | (base & 7)); // scale=8

        if (useSSE2()) {
            // movsd xmm, [base + r8*8] -> X=1 sempre (por causa de r8)
            emit8(0xF2);
            emit8(static_cast<uint8_t>(0x42 | ((dst >= 8) ? 4 : 0)));
            emit8(0x0F);
            emit8(0x10);
            emit8(modrm);
            emit8(sib);
        } else if (useEVEX()) {
            const bool scalar = (w == LaneWidth::SCALAR_64);
            const uint8_t pp  = scalar ? 3 /*F2*/ : 1 /*66*/;
            const uint8_t LL  = scalar ? 0 : 2;
            emitEVEX_Mem(dst, R8, base, 0, /*0F*/ 1, /*W=1*/ 1, LL, pp);
            emit8(0x10);
            emit8(modrm);
            emit8(sib);
        } else {
            const bool scalar = (w == LaneWidth::SCALAR_64);
            const uint8_t pp  = scalar ? 3 /*F2*/ : 1 /*66*/;
            const uint8_t L   = scalar ? 0 : 1;
            emitVEX3(dst, R8, base, 0, /*0F*/ 1, /*W=0*/ 0, L, pp);
            emit8(0x10);
            emit8(modrm);
            emit8(sib);
        }
    }

    // Salva src em [RDX + R8*8]
    void emitStoreIndexed(int src, LaneWidth w) {
        const uint8_t modrm = static_cast<uint8_t>(0x00 | ((src & 7) << 3) | 4); // SIB
        const uint8_t sib   = static_cast<uint8_t>(0xC0 | ((R8 & 7) << 3) | (RDX & 7));

        if (useSSE2()) {
            emit8(0xF2);
            emit8(static_cast<uint8_t>(0x42 | ((src >= 8) ? 4 : 0)));
            emit8(0x0F);
            emit8(0x11);
            emit8(modrm);
            emit8(sib);
        } else if (useEVEX()) {
            const bool scalar = (w == LaneWidth::SCALAR_64);
            const uint8_t pp  = scalar ? 3 : 1;
            const uint8_t LL  = scalar ? 0 : 2;
            emitEVEX_Mem(src, R8, RDX, 0, /*0F*/ 1, /*W=1*/ 1, LL, pp);
            emit8(0x11);
            emit8(modrm);
            emit8(sib);
        } else {
            const bool scalar = (w == LaneWidth::SCALAR_64);
            const uint8_t pp  = scalar ? 3 : 1;
            const uint8_t L   = scalar ? 0 : 1;
            emitVEX3(src, R8, RDX, 0, /*0F*/ 1, /*W=0*/ 0, L, pp);
            emit8(0x11);
            emit8(modrm);
            emit8(sib);
        }
    }

    // Carrega constante coeffs[idx] ([RSI + idx*8]) via vbroadcastsd (vetorial) ou movsd/vmovsd (escalar)
    void emitLoadConst(int dst, int idx, LaneWidth w) {
        const int32_t byteDisp = idx * 8;
        if (useSSE2()) {
            emit8(0xF2);
            if (dst >= 8) emit8(0x44);
            emit8(0x0F);
            emit8(0x10);
            emitBaseDispModRM(dst, RSI, byteDisp);
            return;
        }

        const bool scalar = (w == LaneWidth::SCALAR_64);
        if (useEVEX()) {
            if (scalar) {
                emitEVEX_Mem(dst, 0, RSI, 0, /*0F*/ 1, /*W=1*/ 1, /*LL=0*/ 0, /*F2*/ 3);
                emit8(0x10);
            } else {
                // vbroadcastsd zmm, [rsi + disp] (Tuple1 Scalar 64b -> disp8 escalado por 8!)
                emitEVEX_Mem(dst, 0, RSI, 0, /*0F38*/ 2, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
                emit8(0x19);
            }
            const uint8_t r = static_cast<uint8_t>(dst & 7);
            const uint8_t b = static_cast<uint8_t>(RSI & 7);
            if (idx == 0) {
                emit8(static_cast<uint8_t>(0x00 | (r << 3) | b));
            } else if (idx >= -128 && idx <= 127) {
                emit8(static_cast<uint8_t>(0x40 | (r << 3) | b));
                emit8(static_cast<uint8_t>(static_cast<int8_t>(idx))); // EVEX disp8 * 8
            } else {
                emit8(static_cast<uint8_t>(0x80 | (r << 3) | b));
                emit32(byteDisp); // disp32 nao e escalado
            }
        } else {
            if (scalar) {
                emitVEX3(dst, 0, RSI, 0, /*0F*/ 1, /*W=0*/ 0, /*L=0*/ 0, /*F2*/ 3);
                emit8(0x10);
            } else {
                // vbroadcastsd ymm, [rsi + disp] (VEX.256.66.0F38.W0 19 /r)
                emitVEX3(dst, 0, RSI, 0, /*0F38*/ 2, /*W=0*/ 0, /*L=1*/ 1, /*66*/ 1);
                emit8(0x19);
            }
            emitBaseDispModRM(dst, RSI, byteDisp);
        }
    }

    // Operacao binaria: dst = src1 op src2 (op = 0x58 '+', 0x5C '-', 0x59 '*', 0x5E '/')
    void emitBinOp(uint8_t opcode, int dst, int src1, int src2, LaneWidth w) {
        if (useSSE2()) {
            // SSE2 e destrutivo de 2 operandos: dst ja deve conter src1
            if (dst != src1) {
                emitMoveReg(dst, src1, w);
            }
            emit8(0xF2);
            if (dst >= 8 || src2 >= 8) {
                emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src2 >= 8) ? 1 : 0)));
            }
            emit8(0x0F);
            emit8(opcode);
            emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
            return;
        }

        const bool scalar = (w == LaneWidth::SCALAR_64);
        const uint8_t pp  = scalar ? 3 /*F2*/ : 1 /*66*/;
        if (useEVEX()) {
            const uint8_t LL = scalar ? 0 : 2;
            emitEVEX_RR(dst, src1, src2, /*0F*/ 1, /*W=1*/ 1, LL, pp);
        } else {
            const uint8_t L = scalar ? 0 : 1;
            emitVEX3(dst, 0, src2, src1, /*0F*/ 1, /*W=0*/ 0, L, pp);
        }
        emit8(opcode);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    }

    // FMA3 (231 ou 213):
    //   use231=true:  dst = (±src1 * src2) ± dst
    //   use231=false: dst = (±src1 * dst)  ± src2
    void emitFMAOp(FMAKind kind, bool use231, int dst, int src1, int src2, LaneWidth w) {
        const bool scalar = (w == LaneWidth::SCALAR_64);
        uint8_t baseOp = 0;
        switch (kind) {
            case FMAKind::FMADD:  baseOp = use231 ? 0xB8 : 0xA8; break;
            case FMAKind::FMSUB:  baseOp = use231 ? 0xBA : 0xAA; break;
            case FMAKind::FNMADD: baseOp = use231 ? 0xBC : 0xAC; break;
        }
        const uint8_t opcode = scalar ? static_cast<uint8_t>(baseOp + 1) : baseOp;

        if (useEVEX()) {
            const uint8_t LL = scalar ? 0 : 2;
            emitEVEX_RR(dst, src1, src2, /*0F38*/ 2, /*W=1*/ 1, LL, /*66*/ 1);
        } else {
            const uint8_t L = scalar ? 0 : 1;
            emitVEX3(dst, 0, src2, src1, /*0F38*/ 2, /*W=1*/ 1, L, /*66*/ 1);
        }
        emit8(opcode);
        emit8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src2 & 7)));
    }

    // =========================================================================
    // Analise da AST, Deteccao de FMA e Alocacao de Registradores (Ershov)
    // =========================================================================

    static bool isOp(const BaseNode* n, const char* sym) {
        if (!n) return false;
        return const_cast<BaseNode*>(n)->getIdentifier() == sym;
    }

    struct FMAMatch {
        bool matched = false;
        FMAKind kind = FMAKind::FMADD;
        BaseNode* a = nullptr;
        BaseNode* b = nullptr;
        BaseNode* c = nullptr;
    };

    FMAMatch matchFMA(BaseNode* node) const {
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

    void analyzeAST(BaseNode* node,
                    std::unordered_map<int, int>& varCounts,
                    std::unordered_map<int, int>& constCounts) {
        if (!node) return;
        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            analyzeAST(bin->left, varCounts, constCounts);
            analyzeAST(bin->right, varCounts, constCounts);
        } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
            analyzeAST(un->child, varCounts, constCounts);
        } else if (auto* c = dynamic_cast<ConstantNode*>(node)) {
            int idx = static_cast<int>(defaultCoeffs_.size());
            defaultCoeffs_.push_back(c->value);
            constIndex_[c] = idx;
            constCounts[idx]++;
        } else if (auto* v = dynamic_cast<VariableNode*>(node)) {
            varCounts[v->id]++;
        }
    }

    // Pico de registradores temporarios (Ershov) considerando FMA ternario
    int computeTempNeed(BaseNode* node) const {
        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            FMAMatch fma = matchFMA(bin);
            if (fma.matched) {
                int n[3] = {
                    computeTempNeed(fma.a),
                    computeTempNeed(fma.b),
                    computeTempNeed(fma.c)
                };
                std::sort(n, n + 3, std::greater<int>());
                return std::max({n[0], n[1] + 1, n[2] + 2, 1});
            }
            int nl = computeTempNeed(bin->left);
            int nr = computeTempNeed(bin->right);
            return (nl == nr) ? (nl + 1) : std::max(nl, nr);
        }
        return 1;
    }

    void planRegisterPinning(const std::unordered_map<int, int>& varCounts,
                             const std::unordered_map<int, int>& constCounts) {
        maxRegs_ = useEVEX() ? 32 : 16;
        const int tempNeed = computeTempNeed(ast_);
        // Reserva registradores temporarios suficientes (+1 margem p/ operandos fixos)
        const int pinBudget = std::max(0, maxRegs_ - tempNeed - 1);

        int nextPinReg = maxRegs_ - 1;
        int pinned = 0;

        // 1) Prioriza constantes (hoisted para FORA do loop!)
        std::vector<std::pair<int, int>> consts(constCounts.begin(), constCounts.end());
        std::sort(consts.begin(), consts.end(),
                  [](const auto& a, const auto& b) {
                      return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                  });

        for (const auto& [cIdx, cnt] : consts) {
            if (pinned >= pinBudget) break;
            pinnedConstReg_[cIdx] = nextPinReg;
            pinnedConstsOrdered_.emplace_back(cIdx, nextPinReg);
            pinnedMask_ |= (1u << nextPinReg);
            --nextPinReg;
            ++pinned;
        }

        // 2) Depois variaveis (carregadas 1x por iteracao no inicio do loop)
        std::vector<std::pair<int, int>> vars(varCounts.begin(), varCounts.end());
        std::sort(vars.begin(), vars.end(),
                  [](const auto& a, const auto& b) {
                      return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                  });

        for (const auto& [vId, cnt] : vars) {
            if (pinned >= pinBudget) break;
            pinnedVarReg_[vId] = nextPinReg;
            pinnedVarsOrdered_.emplace_back(vId, nextPinReg);
            pinnedMask_ |= (1u << nextPinReg);
            --nextPinReg;
            ++pinned;
        }
    }

    void resetTemps() noexcept {
        uint32_t allMask = (maxRegs_ == 32) ? 0xFFFFFFFFu : 0xFFFFu;
        freeMask_ = allMask & ~pinnedMask_;
    }

    bool isTemp(int r) const noexcept {
        return (pinnedMask_ & (1u << r)) == 0;
    }

    int allocTemp() {
        if (freeMask_ == 0) {
            throw std::runtime_error("JIT: sem registradores vetoriais livres.");
        }
        int r = __builtin_ctz(freeMask_);
        freeMask_ &= ~(1u << r);
        return r;
    }

    void freeTemp(int r) noexcept {
        if (isTemp(r)) {
            freeMask_ |= (1u << r);
        }
    }

    // =========================================================================
    // Geracao de Codigo da Expressao (recursiva, ordem Ershov)
    // =========================================================================

    int emitExpr(BaseNode* node, LaneWidth w) {
        if (auto* v = dynamic_cast<VariableNode*>(node)) {
            auto it = pinnedVarReg_.find(v->id);
            if (it != pinnedVarReg_.end()) {
                return it->second;
            }
            int dst = allocTemp();
            emitMovR64MemDisp(RAX, RDI, v->id * 8);
            emitLoadIndexed(dst, RAX, w);
            return dst;
        }

        if (auto* c = dynamic_cast<ConstantNode*>(node)) {
            int idx = constIndex_.at(c);
            auto it = pinnedConstReg_.find(idx);
            if (it != pinnedConstReg_.end()) {
                return it->second;
            }
            int dst = allocTemp();
            emitLoadConst(dst, idx, w);
            return dst;
        }

        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            // 1) Tenta fundir FMA (a*b + c, a*b - c, c - a*b)
            FMAMatch fma = matchFMA(bin);
            if (fma.matched) {
                BaseNode* nodes[3] = {fma.a, fma.b, fma.c};
                int needs[3] = {
                    computeTempNeed(fma.a),
                    computeTempNeed(fma.b),
                    computeTempNeed(fma.c)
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
                    // 231: dst(=rc) = (±ra * rb) ± rc
                    dst = rc;
                    emitFMAOp(fma.kind, /*use231=*/true, dst, ra, rb, w);
                    freeTemp(ra);
                    freeTemp(rb);
                } else if (isTemp(ra)) {
                    // 213: dst(=ra) = (±rb * ra) ± rc
                    dst = ra;
                    emitFMAOp(fma.kind, /*use231=*/false, dst, rb, rc, w);
                    freeTemp(rb);
                    freeTemp(rc);
                } else if (isTemp(rb)) {
                    // 213: dst(=rb) = (±ra * rb) ± rc
                    dst = rb;
                    emitFMAOp(fma.kind, /*use231=*/false, dst, ra, rc, w);
                    freeTemp(ra);
                    freeTemp(rc);
                } else {
                    // Todos fixos (pinned): copia rc para um temporario e aplica 231
                    dst = allocTemp();
                    emitMoveReg(dst, rc, w);
                    emitFMAOp(fma.kind, /*use231=*/true, dst, ra, rb, w);
                }
                return dst;
            }

            // 2) Operacao binaria padrao (+, -, *, /)
            int nl = computeTempNeed(bin->left);
            int nr = computeTempNeed(bin->right);
            int rl, rr;
            if (nl >= nr) {
                rl = emitExpr(bin->left, w);
                rr = emitExpr(bin->right, w);
            } else {
                rr = emitExpr(bin->right, w);
                rl = emitExpr(bin->left, w);
            }

            uint8_t op = 0;
            bool commutative = false;
            if (isOp(bin, "+"))      { op = 0x58; commutative = true; }
            else if (isOp(bin, "-")) { op = 0x5C; commutative = false; }
            else if (isOp(bin, "*")) { op = 0x59; commutative = true; }
            else if (isOp(bin, "/")) { op = 0x5E; commutative = false; }
            else {
                throw std::runtime_error("JIT: operador nao suportado: " + bin->getIdentifier());
            }

            int dst = -1;
            if (useSSE2()) {
                // SSE2: 2 operandos destrutivos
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
                // VEX/EVEX: 3 operandos nao-destrutivos (zero copias se qualquer filho for temp)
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

        throw std::runtime_error("JIT: tipo de no AST nao suportado.");
    }

    // =========================================================================
    // Pipeline de Compilacao: Prologo -> Loop Vetorizado -> Cauda Escalar -> Ret
    // =========================================================================

    void compile() {
        buf_.clear();
        buf_.reserve(512);

        std::unordered_map<int, int> varCounts;
        std::unordered_map<int, int> constCounts;
        analyzeAST(ast_, varCounts, constCounts);
        planRegisterPinning(varCounts, constCounts);

        const int simdWidth = (mode_ == SIMDMode::AVX512_FMA) ? 8
                            : (mode_ == SIMDMode::AVX2_FMA)   ? 4 : 1;
        const LaneWidth vecLane = (mode_ == SIMDMode::AVX512_FMA) ? LaneWidth::VEC_512
                                : (mode_ == SIMDMode::AVX2_FMA)   ? LaneWidth::VEC_256
                                                                  : LaneWidth::SCALAR_64;

        // 1) Prologo: hoisting de constantes para fora dos loops!
        // Nota: em AVX2/AVX-512, vbroadcastsd ja preenche tambem a lane escalar baixa (xmm),
        // entao a cauda escalar reaproveita os mesmos registradores de constante sem recarregar!
        for (const auto& [cIdx, reg] : pinnedConstsOrdered_) {
            emitLoadConst(reg, cIdx, vecLane);
        }

        // i = 0
        emitXorR32Self(R8);

        // 2) Loop vetorizado (apenas AVX2 / AVX-512)
        if (simdWidth > 1) {
            emitMovR64R64(R9, RCX);
            emitAndR64Imm8(R9, static_cast<int8_t>(-simdWidth));

            const std::size_t vecLoopStart = buf_.size();
            emitCmpR64R64(R8, R9);
            const std::size_t jumpToTail = emitJaeRel32Placeholder();

            for (const auto& [vId, reg] : pinnedVarsOrdered_) {
                emitMovR64MemDisp(RAX, RDI, vId * 8);
                emitLoadIndexed(reg, RAX, vecLane);
            }

            resetTemps();
            int resReg = emitExpr(ast_, vecLane);
            emitStoreIndexed(resReg, vecLane);
            freeTemp(resReg);

            emitAddR64Imm8(R8, static_cast<int8_t>(simdWidth));
            emitJmpRel32(vecLoopStart);

            patchRel32(jumpToTail, buf_.size());
        }

        // 3) Loop escalar (cauda n % W para AVX2/AVX-512, ou loop principal no SSE2)
        const std::size_t scalarLoopStart = buf_.size();
        emitCmpR64R64(R8, RCX);
        const std::size_t jumpToDone = emitJaeRel32Placeholder();

        for (const auto& [vId, reg] : pinnedVarsOrdered_) {
            emitMovR64MemDisp(RAX, RDI, vId * 8);
            emitLoadIndexed(reg, RAX, LaneWidth::SCALAR_64);
        }

        resetTemps();
        int resReg = emitExpr(ast_, LaneWidth::SCALAR_64);
        emitStoreIndexed(resReg, LaneWidth::SCALAR_64);
        freeTemp(resReg);

        emitAddR64Imm8(R8, 1);
        emitJmpRel32(scalarLoopStart);

        patchRel32(jumpToDone, buf_.size());

        // 4) Epilogo
        if (!useSSE2()) {
            emitVzeroupper();
        }
        emitRet();

        // 5) Aloca pagina executavel (W^X)
        const std::size_t pageSize = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
        codeSize_ = ((buf_.size() + pageSize - 1) / pageSize) * pageSize;
        code_ = mmap(nullptr, codeSize_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code_ == MAP_FAILED) {
            code_ = nullptr;
            codeSize_ = 0;
            throw std::runtime_error("JIT: mmap falhou.");
        }

        std::memcpy(code_, buf_.data(), buf_.size());
        if (mprotect(code_, codeSize_, PROT_READ | PROT_EXEC) == -1) {
            releaseCode();
            throw std::runtime_error("JIT: mprotect(PROT_EXEC) falhou.");
        }

        if (debug_) {
            std::cout << "[JIT] mode=" << modeName(mode_)
                      << " | fma=" << (enableFMA_ ? "ON" : "OFF")
                      << " | bytes=" << buf_.size()
                      << " | pinnedConsts=" << pinnedConstsOrdered_.size()
                      << " | pinnedVars=" << pinnedVarsOrdered_.size() << '\n';
        }
    }
};
