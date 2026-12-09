#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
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

enum class JITKernel {
    EVAL_BATCH,
    FUSED_SSE
};

// Assinatura ABI System V AMD64 (Linux):
//   rdi = X_cols (SoA: X_cols[var_id][i])
//   rsi = coeffs (constantes na ordem DFS esquerda->direita)
//   rdx = out (EVAL_BATCH) ou Y (FUSED_SSE)
//   rcx = n (numero de amostras)
using JITBatchFunc = void (*)(const double* const* X_cols,
                              const double* coeffs,
                              double* out,
                              std::size_t n);

using JITSSEFunc = double (*)(const double* const* X_cols,
                              const double* coeffs,
                              const double* Y,
                              std::size_t n);

// Arena executavel fixa por thread (elimina mmap/mprotect/munmap e TLB shootdowns)
class JITCodeArena {
public:
    static constexpr std::size_t kDefaultCapacity = 256 * 1024; // 256 KB por thread
    static constexpr std::size_t kAlignment = 64;               // alinhamento de linha L1i

    explicit JITCodeArena(std::size_t requestedCapacity = kDefaultCapacity) {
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

    ~JITCodeArena() {
        if (base_) {
            munmap(base_, capacity_);
            base_ = nullptr;
            capacity_ = 0;
        }
    }

    JITCodeArena(const JITCodeArena&) = delete;
    JITCodeArena& operator=(const JITCodeArena&) = delete;

    bool isValid() const noexcept { return base_ != nullptr; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t usedBytes() const noexcept { return offset_; }
    std::size_t activeKernels() const noexcept {
        return activeCount_.load(std::memory_order_relaxed);
    }

    void* allocate(std::size_t bytes, std::size_t& allocatedSlice) noexcept {
        if (!base_ || bytes == 0) return nullptr;

        // Nenhum kernel vivo nesta arena -> reaproveita desde o offset 0 (L1i/iTLB quentes)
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

    void release() noexcept {
        activeCount_.fetch_sub(1, std::memory_order_release);
    }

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
        JITKernel kernel = JITKernel::EVAL_BATCH)
        : ast_(ast),
          vars_(std::move(vars)),
          mode_(resolveMode(requestedMode)),
          kernel_(kernel),
          enableFMA_(enableFMA && mode_ != SIMDMode::SCALAR_SSE2),
          debug_(debug) {
        if (!ast_) {
            throw std::invalid_argument("JIT: AST pointer is null.");
        }
        compile();
    }

    static JIT compileBatch(BaseNode* ast,
                            std::vector<std::string> vars,
                            SIMDMode requestedMode = SIMDMode::AUTO,
                            bool enableFMA = true,
                            bool debug = false) {
        return JIT(ast, std::move(vars), requestedMode, enableFMA, debug, JITKernel::EVAL_BATCH);
    }

    static JIT compileMSE(BaseNode* ast,
                          std::vector<std::string> vars,
                          SIMDMode requestedMode = SIMDMode::AUTO,
                          bool enableFMA = true,
                          bool debug = false) {
        return JIT(ast, std::move(vars), requestedMode, enableFMA, debug, JITKernel::FUSED_SSE);
    }

    static std::shared_ptr<JITCodeArena> threadArena() {
        thread_local std::shared_ptr<JITCodeArena> arena = std::make_shared<JITCodeArena>();
        return arena;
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
          kernel_(other.kernel_),
          enableFMA_(other.enableFMA_),
          debug_(other.debug_),
          defaultCoeffs_(std::move(other.defaultCoeffs_)),
          arena_(std::move(other.arena_)),
          code_(other.code_),
          emittedBytes_(other.emittedBytes_),
          mappedBytes_(other.mappedBytes_) {
        other.code_ = nullptr;
        other.emittedBytes_ = 0;
        other.mappedBytes_ = 0;
    }

    JIT& operator=(JIT&& other) noexcept {
        if (this != &other) {
            releaseCode();
            ast_ = other.ast_;
            vars_ = std::move(other.vars_);
            mode_ = other.mode_;
            kernel_ = other.kernel_;
            enableFMA_ = other.enableFMA_;
            debug_ = other.debug_;
            defaultCoeffs_ = std::move(other.defaultCoeffs_);
            arena_ = std::move(other.arena_);
            code_ = other.code_;
            emittedBytes_ = other.emittedBytes_;
            mappedBytes_ = other.mappedBytes_;
            other.code_ = nullptr;
            other.emittedBytes_ = 0;
            other.mappedBytes_ = 0;
        }
        return *this;
    }

    JITBatchFunc getBatchFunc() const noexcept {
        return reinterpret_cast<JITBatchFunc>(code_);
    }

    JITSSEFunc getSSEFunc() const noexcept {
        return reinterpret_cast<JITSSEFunc>(code_);
    }

    void* getFunc() const noexcept { return code_; }

    // --- Modo EVAL_BATCH ---
    void evalBatch(const double* const* X_cols, double* out, std::size_t n) const {
        evalBatch(X_cols, defaultCoeffs_.data(), out, n);
    }

    void evalBatch(const double* const* X_cols,
                   const double* coeffs,
                   double* out,
                   std::size_t n) const {
        if (kernel_ != JITKernel::EVAL_BATCH) {
            throw std::logic_error("JIT: kernel nao compilado em modo EVAL_BATCH.");
        }
        if (n == 0) return;
        getBatchFunc()(X_cols, coeffs, out, n);
    }

    // --- Modo FUSED_SSE / MSE ---
    double evalSSE(const double* const* X_cols,
                   const double* coeffs,
                   const double* Y,
                   std::size_t n) const {
        if (kernel_ != JITKernel::FUSED_SSE) {
            throw std::logic_error("JIT: kernel nao compilado em modo FUSED_SSE.");
        }
        if (n == 0) return 0.0;
        return getSSEFunc()(X_cols, coeffs, Y, n);
    }

    double evalMSE(const double* const* X_cols,
                   const double* coeffs,
                   const double* Y,
                   std::size_t n) const {
        if (n == 0) return 0.0;
        const double sse = evalSSE(X_cols, coeffs, Y, n);
        return std::isfinite(sse)
                   ? (sse / static_cast<double>(n))
                   : std::numeric_limits<double>::infinity();
    }

    double evalMSE(const double* const* X_cols,
                   const double* Y,
                   std::size_t n) const {
        return evalMSE(X_cols, defaultCoeffs_.data(), Y, n);
    }

    SIMDMode activeMode() const noexcept { return mode_; }
    JITKernel kernelType() const noexcept { return kernel_; }
    bool fmaEnabled() const noexcept { return enableFMA_; }
    bool usingArena() const noexcept { return arena_ != nullptr; }
    std::size_t codeBytes() const noexcept { return emittedBytes_; }
    std::size_t mappedBytes() const noexcept { return mappedBytes_; }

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
    static constexpr int RDX = 2; // arg3: out (EVAL_BATCH) ou Y (FUSED_SSE)
    static constexpr int RSI = 6; // arg2: coeffs
    static constexpr int RDI = 7; // arg1: X_cols
    static constexpr int R8  = 8; // indice i do loop
    static constexpr int R9  = 9; // limite vetorizado n & ~(W-1)

    BaseNode* ast_ = nullptr;
    std::vector<std::string> vars_;
    SIMDMode mode_ = SIMDMode::SCALAR_SSE2;
    JITKernel kernel_ = JITKernel::EVAL_BATCH;
    bool enableFMA_ = false;
    bool debug_ = false;

    std::vector<double> defaultCoeffs_;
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

    void allocExecutable() {
        emittedBytes_ = buf_.size();
        if (emittedBytes_ == 0) {
            throw std::runtime_error("JIT: buffer de codigo vazio.");
        }

        // 1) Caminho rapido: arena executavel por thread (zero syscalls / zero TLB shootdowns)
        auto arena = threadArena();
        if (arena && arena->isValid()) {
            std::size_t sliceBytes = 0;
            void* ptr = arena->allocate(emittedBytes_, sliceBytes);
            if (ptr) {
                std::memcpy(ptr, buf_.data(), emittedBytes_);
                __builtin___clear_cache(static_cast<char*>(ptr),
                                        static_cast<char*>(ptr) + emittedBytes_);
                code_ = ptr;
                mappedBytes_ = sliceBytes;
                arena_ = std::move(arena);
                return;
            }
        }

        // 2) Fallback seguro W^X (caso arena esteja lotada ou RWX esteja bloqueado)
        const std::size_t pageSize = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
        mappedBytes_ = ((emittedBytes_ + pageSize - 1) / pageSize) * pageSize;
        code_ = mmap(nullptr, mappedBytes_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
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
        __builtin___clear_cache(static_cast<char*>(code_),
                                static_cast<char*>(code_) + emittedBytes_);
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

    void emitXorR32Self(int r) {
        if (r >= 8) emit8(0x45);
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

    void emitVEX3(int reg, int idx, int rm, int vvvv,
                  uint8_t mmmmm, uint8_t W, uint8_t L, uint8_t pp) {
        const uint8_t R = (~(reg >> 3)) & 1;
        const uint8_t X = (~(idx >> 3)) & 1;
        const uint8_t B = (~(rm  >> 3)) & 1;
        emit8(0xC4);
        emit8(static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (mmmmm & 0x1F)));
        emit8(static_cast<uint8_t>((W << 7) | (((~vvvv) & 0x0F) << 3) | (L << 2) | (pp & 0x03)));
    }

    void emitEVEX_RR(int reg, int vvvv, int rm,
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

    void emitZeroReg(int r) {
        const uint8_t modrm = static_cast<uint8_t>(0xC0 | ((r & 7) << 3) | (r & 7));
        if (useSSE2()) {
            emit8(0x66);
            if (r >= 8) emit8(0x45);
            emit8(0x0F);
            emit8(0x57);
            emit8(modrm);
        } else if (useEVEX()) {
            emitEVEX_RR(r, r, r, /*0F*/ 1, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
            emit8(0xEF);
            emit8(modrm);
        } else {
            emitVEX3(r, 0, r, r, /*0F*/ 1, /*W=0*/ 0, /*L=1*/ 1, /*66*/ 1);
            emit8(0x57);
            emit8(modrm);
        }
    }

    void emitMoveReg(int dst, int src, LaneWidth w) {
        if (dst == src) return;
        const uint8_t modrm = static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7));
        if (useSSE2()) {
            emit8(0x66);
            if (dst >= 8 || src >= 8) {
                emit8(static_cast<uint8_t>(0x40 | ((dst >= 8) ? 4 : 0) | ((src >= 8) ? 1 : 0)));
            }
            emit8(0x0F);
            emit8(0x28);
            emit8(modrm);
        } else if (useEVEX()) {
            emitEVEX_RR(dst, 0, src, /*0F*/ 1, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
            emit8(0x28);
            emit8(modrm);
        } else {
            uint8_t L = (w == LaneWidth::VEC_256) ? 1 : 0;
            emitVEX3(dst, 0, src, 0, /*0F*/ 1, /*W=0*/ 0, L, /*66*/ 1);
            emit8(0x28);
            emit8(modrm);
        }
    }

    void emitLoadIndexed(int dst, int base, LaneWidth w) {
        const uint8_t modrm = static_cast<uint8_t>(0x00 | ((dst & 7) << 3) | 4);
        const uint8_t sib   = static_cast<uint8_t>(0xC0 | ((R8 & 7) << 3) | (base & 7));

        if (useSSE2()) {
            emit8(0xF2);
            emit8(static_cast<uint8_t>(0x42 | ((dst >= 8) ? 4 : 0)));
            emit8(0x0F);
            emit8(0x10);
            emit8(modrm);
            emit8(sib);
        } else if (useEVEX()) {
            const bool scalar = (w == LaneWidth::SCALAR_64);
            const uint8_t pp  = scalar ? 3 : 1;
            const uint8_t LL  = scalar ? 0 : 2;
            emitEVEX_Mem(dst, R8, base, 0, /*0F*/ 1, /*W=1*/ 1, LL, pp);
            emit8(0x10);
            emit8(modrm);
            emit8(sib);
        } else {
            const bool scalar = (w == LaneWidth::SCALAR_64);
            const uint8_t pp  = scalar ? 3 : 1;
            const uint8_t L   = scalar ? 0 : 1;
            emitVEX3(dst, R8, base, 0, /*0F*/ 1, /*W=0*/ 0, L, pp);
            emit8(0x10);
            emit8(modrm);
            emit8(sib);
        }
    }

    void emitStoreIndexed(int src, LaneWidth w) {
        const uint8_t modrm = static_cast<uint8_t>(0x00 | ((src & 7) << 3) | 4);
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
                emitEVEX_Mem(dst, 0, RSI, 0, /*0F38*/ 2, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
                emit8(0x19);
            }
            const uint8_t r = static_cast<uint8_t>(dst & 7);
            const uint8_t b = static_cast<uint8_t>(RSI & 7);
            if (idx == 0) {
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
                emitVEX3(dst, 0, RSI, 0, /*0F*/ 1, /*W=0*/ 0, /*L=0*/ 0, /*F2*/ 3);
                emit8(0x10);
            } else {
                emitVEX3(dst, 0, RSI, 0, /*0F38*/ 2, /*W=0*/ 0, /*L=1*/ 1, /*66*/ 1);
                emit8(0x19);
            }
            emitBaseDispModRM(dst, RSI, byteDisp);
        }
    }

    void emitBinOp(uint8_t opcode, int dst, int src1, int src2, LaneWidth w) {
        if (useSSE2()) {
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
        const uint8_t pp  = scalar ? 3 : 1;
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

    void emitHorizontalSumToScalar(int acc) {
        if (useSSE2()) return;

        resetTemps();
        int tmp = allocTemp();

        if (useEVEX()) {
            // 1) vshuff64x2 zmm[tmp], zmm[acc], zmm[acc], 0x4E
            emitEVEX_RR(tmp, acc, acc, /*0F3A*/ 3, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
            emit8(0x23);
            emit8(static_cast<uint8_t>(0xC0 | ((tmp & 7) << 3) | (acc & 7)));
            emit8(0x4E);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);

            // 2) vshuff64x2 zmm[tmp], zmm[acc], zmm[acc], 0xB1
            emitEVEX_RR(tmp, acc, acc, /*0F3A*/ 3, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
            emit8(0x23);
            emit8(static_cast<uint8_t>(0xC0 | ((tmp & 7) << 3) | (acc & 7)));
            emit8(0xB1);
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::VEC_512);

            // 3) vunpckhpd zmm[tmp], zmm[acc], zmm[acc]
            emitEVEX_RR(tmp, acc, acc, /*0F*/ 1, /*W=1*/ 1, /*LL=2*/ 2, /*66*/ 1);
            emit8(0x15);
            emit8(static_cast<uint8_t>(0xC0 | ((tmp & 7) << 3) | (acc & 7)));

            // 4) vaddsd xmm[acc], xmm[acc], xmm[tmp]
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::SCALAR_64);
        } else {
            // 1) vextractf128 xmm[tmp], ymm[acc], 1
            emitVEX3(acc, 0, tmp, 0, /*0F3A*/ 3, /*W=0*/ 0, /*L=1*/ 1, /*66*/ 1);
            emit8(0x19);
            emit8(static_cast<uint8_t>(0xC0 | ((acc & 7) << 3) | (tmp & 7)));
            emit8(0x01);

            // 2) vaddpd xmm[acc], xmm[acc], xmm[tmp]
            emitVEX3(acc, 0, tmp, acc, /*0F*/ 1, /*W=0*/ 0, /*L=0*/ 0, /*66*/ 1);
            emit8(0x58);
            emit8(static_cast<uint8_t>(0xC0 | ((acc & 7) << 3) | (tmp & 7)));

            // 3) vunpckhpd xmm[tmp], xmm[acc], xmm[acc]
            emitVEX3(tmp, 0, acc, acc, /*0F*/ 1, /*W=0*/ 0, /*L=0*/ 0, /*66*/ 1);
            emit8(0x15);
            emit8(static_cast<uint8_t>(0xC0 | ((tmp & 7) << 3) | (acc & 7)));

            // 4) vaddsd xmm[acc], xmm[acc], xmm[tmp]
            emitBinOp(0x58, acc, acc, tmp, LaneWidth::SCALAR_64);
        }

        freeTemp(tmp);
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
        pinnedMask_ = 0;
        accReg_ = -1;

        int nextPinReg = maxRegs_ - 1;
        int reservedSpecial = 0;

        if (kernel_ == JITKernel::FUSED_SSE) {
            accReg_ = nextPinReg--;
            pinnedMask_ |= (1u << accReg_);
            reservedSpecial = 1;
        }

        const int tempNeed = computeTempNeed(ast_);
        const int tempReserve = std::max(tempNeed + 1, 2);
        const int pinBudget = std::max(0, maxRegs_ - reservedSpecial - tempReserve);

        int pinned = 0;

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
    // Geracao de Codigo da Expressao e Corpo de Iteracao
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
                    dst = rc;
                    emitFMAOp(fma.kind, /*use231=*/true, dst, ra, rb, w);
                    freeTemp(ra);
                    freeTemp(rb);
                } else if (isTemp(ra)) {
                    dst = ra;
                    emitFMAOp(fma.kind, /*use231=*/false, dst, rb, rc, w);
                    freeTemp(rb);
                    freeTemp(rc);
                } else if (isTemp(rb)) {
                    dst = rb;
                    emitFMAOp(fma.kind, /*use231=*/false, dst, ra, rc, w);
                    freeTemp(ra);
                    freeTemp(rc);
                } else {
                    dst = allocTemp();
                    emitMoveReg(dst, rc, w);
                    emitFMAOp(fma.kind, /*use231=*/true, dst, ra, rb, w);
                }
                return dst;
            }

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

        throw std::runtime_error("JIT: tipo de no AST nao suportado.");
    }

    void emitIterationBody(LaneWidth w) {
        for (const auto& [vId, reg] : pinnedVarsOrdered_) {
            emitMovR64MemDisp(RAX, RDI, vId * 8);
            emitLoadIndexed(reg, RAX, w);
        }

        resetTemps();
        int resReg = emitExpr(ast_, w);

        if (kernel_ == JITKernel::EVAL_BATCH) {
            emitStoreIndexed(resReg, w);
            freeTemp(resReg);
            return;
        }

        // FUSED_SSE: diff = resReg - Y[i]; acc += diff * diff
        int yReg = allocTemp();
        emitLoadIndexed(yReg, RDX, w);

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
            emitBinOp(0x58, accReg_, accReg_, diffReg, w);
            freeTemp(diffReg);
        } else {
            emitBinOp(0x5C, yReg, resReg, yReg, w);
            freeTemp(resReg);

            if (enableFMA_) {
                emitFMAOp(FMAKind::FMADD, /*use231=*/true, accReg_, yReg, yReg, w);
            } else {
                emitBinOp(0x59, yReg, yReg, yReg, w);
                emitBinOp(0x58, accReg_, accReg_, yReg, w);
            }
            freeTemp(yReg);
        }
    }

    // =========================================================================
    // Pipeline de Compilacao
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

        // 1) Prologo
        for (const auto& [cIdx, reg] : pinnedConstsOrdered_) {
            emitLoadConst(reg, cIdx, vecLane);
        }
        if (kernel_ == JITKernel::FUSED_SSE) {
            emitZeroReg(accReg_);
        }

        emitXorR32Self(R8);

        // 2) Loop vetorizado (AVX2 / AVX-512)
        if (simdWidth > 1) {
            emitMovR64R64(R9, RCX);
            emitAndR64Imm8(R9, static_cast<int8_t>(-simdWidth));

            const std::size_t vecLoopStart = buf_.size();
            emitCmpR64R64(R8, R9);
            const std::size_t jumpToTail = emitJaeRel32Placeholder();

            emitIterationBody(vecLane);

            emitAddR64Imm8(R8, static_cast<int8_t>(simdWidth));
            emitJmpRel32(vecLoopStart);

            patchRel32(jumpToTail, buf_.size());

            if (kernel_ == JITKernel::FUSED_SSE) {
                emitHorizontalSumToScalar(accReg_);
            }
        }

        // 3) Loop escalar (cauda n % W para AVX2/AVX-512, ou loop principal no SSE2)
        const std::size_t scalarLoopStart = buf_.size();
        emitCmpR64R64(R8, RCX);
        const std::size_t jumpToDone = emitJaeRel32Placeholder();

        emitIterationBody(LaneWidth::SCALAR_64);

        emitAddR64Imm8(R8, 1);
        emitJmpRel32(scalarLoopStart);

        patchRel32(jumpToDone, buf_.size());

        // 4) Epilogo
        if (kernel_ == JITKernel::FUSED_SSE) {
            emitMoveReg(0, accReg_, LaneWidth::SCALAR_64);
        }
        if (!useSSE2()) {
            emitVzeroupper();
        }
        emitRet();

        // 5) Publica o codigo na arena thread-local (ou fallback W^X)
        allocExecutable();

        if (debug_) {
            std::cout << "[JIT] kernel=" << (kernel_ == JITKernel::FUSED_SSE ? "FUSED_SSE" : "EVAL_BATCH")
                      << " | mode=" << modeName(mode_)
                      << " | fma=" << (enableFMA_ ? "ON" : "OFF")
                      << " | arena=" << (usingArena() ? "ON" : "FALLBACK")
                      << " | bytes=" << emittedBytes_
                      << " | pinnedConsts=" << pinnedConstsOrdered_.size()
                      << " | pinnedVars=" << pinnedVarsOrdered_.size() << '\n';
        }
    }
};
