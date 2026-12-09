#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "sr.h"

static volatile double g_sink = 0.0;

struct ExprCase {
    std::string name;
    std::vector<std::string> vars;
    Individual ind;
};

struct SoAData {
    std::vector<std::vector<double>> X_aos;
    std::vector<std::vector<double>> X_cols;
    std::vector<const double*> X_ptrs;
    std::vector<double> y;
};

static SoAData makeData(std::size_t n, std::size_t nVars, unsigned int seed) {
    SoAData d;
    d.X_aos.assign(n, std::vector<double>(nVars));
    d.X_cols.assign(nVars, std::vector<double>(n));
    d.X_ptrs.resize(nVars);
    d.y.resize(n);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> xDist(-1.2, 1.2);
    std::uniform_real_distribution<double> yDist(-2.0, 2.0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < nVars; ++j) {
            double v = xDist(rng);
            d.X_aos[i][j] = v;
            d.X_cols[j][i] = v;
        }
        d.y[i] = yDist(rng);
    }
    for (std::size_t j = 0; j < nVars; ++j) {
        d.X_ptrs[j] = d.X_cols[j].data();
    }
    return d;
}

static double mseInterp(const BaseNode* ast,
                        const std::vector<double>& coeffs,
                        const SoAData& d) {
    const std::size_t n = d.y.size();
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double pred = const_cast<BaseNode*>(ast)->avail(coeffs, d.X_aos[i]);
        double diff = pred - d.y[i];
        sse += diff * diff;
    }
    return sse / static_cast<double>(n);
}

static double mseNormalJIT(const JIT& jitBatch,
                           const std::vector<double>& coeffs,
                           const SoAData& d,
                           std::vector<double>& predBuf) {
    const std::size_t n = d.y.size();
    jitBatch.evalBatch(d.X_ptrs.data(), coeffs.data(), predBuf.data(), n);
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double diff = predBuf[i] - d.y[i];
        sse += diff * diff;
    }
    return sse / static_cast<double>(n);
}

template <typename Fn>
static double benchMedianUs(Fn&& fn, int innerReps, int samples = 11) {
    fn(); // warmup
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(samples));
    for (int s = 0; s < samples; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < innerReps; ++r) {
            fn();
        }
        double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        times.push_back(us / static_cast<double>(innerReps));
    }
    std::sort(times.begin(), times.end());
    return times[static_cast<std::size_t>(samples / 2)];
}

static ExprCase makePolyCase() {
    // Polinomio 3D rico em FMA (sem divisao):
    // ((2.5*x0 - 1.4*x1)*x0 + (0.75*x1 + 3.2)) + (0.9*x2*x0 - 0.6*x2)
    BaseNode* ast = new AddNode(
        new AddNode(
            new MulNode(
                new SubNode(
                    new MulNode(new ConstantNode(2.5, 0), new VariableNode(0)),
                    new MulNode(new ConstantNode(1.4, 1), new VariableNode(1))
                ),
                new VariableNode(0)
            ),
            new AddNode(
                new MulNode(new ConstantNode(0.75, 2), new VariableNode(1)),
                new ConstantNode(3.2, 3)
            )
        ),
        new SubNode(
            new MulNode(
                new ConstantNode(0.9, 4),
                new MulNode(new VariableNode(2), new VariableNode(0))
            ),
            new MulNode(new ConstantNode(0.6, 5), new VariableNode(2))
        )
    );
    return {"Polinomio 3D (FMA-heavy)", {"x0", "x1", "x2"}, Individual(ast)};
}

static ExprCase makeRationalCase() {
    // Racional com divisao:
    // ((2.5*x0 - 1.4*x1)*x0 + (0.75*x1 + 3.2)) / (1.0 + 0.25*x0*x1)
    BaseNode* ast = new DivNode(
        new AddNode(
            new MulNode(
                new SubNode(
                    new MulNode(new ConstantNode(2.5, 0), new VariableNode(0)),
                    new MulNode(new ConstantNode(1.4, 1), new VariableNode(1))
                ),
                new VariableNode(0)
            ),
            new AddNode(
                new MulNode(new ConstantNode(0.75, 2), new VariableNode(1)),
                new ConstantNode(3.2, 3)
            )
        ),
        new AddNode(
            new ConstantNode(1.0, 4),
            new MulNode(
                new ConstantNode(0.25, 5),
                new MulNode(new VariableNode(0), new VariableNode(1))
            )
        )
    );
    return {"Racional 2D (com divisao)", {"x0", "x1"}, Individual(ast)};
}

static bool runCorrectnessSuite(const std::vector<ExprCase*>& cases) {
    std::vector<std::pair<SIMDMode, bool>> configs = {
        {SIMDMode::SCALAR_SSE2, false}
    };
    if (JIT::cpuSupportsAVX2FMA()) {
        configs.push_back({SIMDMode::AVX2_FMA, false});
        configs.push_back({SIMDMode::AVX2_FMA, true});
    }
    if (JIT::cpuSupportsAVX512F()) {
        configs.push_back({SIMDMode::AVX512_FMA, false});
        configs.push_back({SIMDMode::AVX512_FMA, true});
    }

    const std::vector<std::size_t> edgeSizes = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 103};
    double worstRelErr = 0.0;
    bool allOk = true;

    for (const ExprCase* ec : cases) {
        std::vector<double> cDefault = ec->ind.getConstants();
        std::vector<double> cPerturbed = cDefault;
        for (double& v : cPerturbed) v = v * 1.1 + 0.1; // simula passo do L-BFGS

        for (auto [mode, fma] : configs) {
            JIT jitNormal = JIT::compileBatch(ec->ind.ast, ec->vars, mode, fma, false);
            JIT jitFused  = JIT::compileMSE  (ec->ind.ast, ec->vars, mode, fma, false);

            for (std::size_t n : edgeSizes) {
                SoAData d = makeData(n, ec->vars.size(), 100u + static_cast<unsigned>(n));
                std::vector<double> pred(n);

                for (const auto& coeffs : {cDefault, cPerturbed}) {
                    double mRef    = mseInterp(ec->ind.ast, coeffs, d);
                    double mNormal = mseNormalJIT(jitNormal, coeffs, d, pred);
                    double mFused  = jitFused.evalMSE(d.X_ptrs.data(), coeffs.data(), d.y.data(), n);

                    double denom = std::max(1e-12, std::abs(mRef));
                    double eNorm = std::abs(mNormal - mRef) / denom;
                    double eFuse = std::abs(mFused  - mRef) / denom;
                    worstRelErr = std::max({worstRelErr, eNorm, eFuse});

                    if (eNorm > 1e-12 || eFuse > 1e-12 || !std::isfinite(mNormal) || !std::isfinite(mFused)) {
                        std::cerr << "[FAIL] " << ec->name
                                  << " | mode=" << JIT::modeName(mode)
                                  << " | fma=" << (fma ? "ON" : "OFF")
                                  << " | N=" << n
                                  << " | ref=" << mRef
                                  << " | normal=" << mNormal
                                  << " | fused=" << mFused << '\n';
                        allOk = false;
                    }
                }
            }
        }
    }

    std::cout << "[Corretude] " << (allOk ? "PASS" : "FAIL")
              << " | pior erro relativo (bordas + coeffs L-BFGS) = "
              << std::scientific << std::setprecision(2) << worstRelErr << "\n\n";
    return allOk;
}

static void runSizeSweep(const ExprCase& ec) {
    const std::vector<std::size_t> sizes = {203, 2003, 20003, 200003};
    std::vector<double> coeffs = ec.ind.getConstants();

    JIT jitNormal = JIT::compileBatch(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false);
    JIT jitFused  = JIT::compileMSE  (ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false);

    std::cout << "=========================================================================================\n"
              << "Expressao : " << ec.name << "  [SIMD=" << JIT::modeName(jitFused.activeMode()) << "+FMA]\n"
              << "AST       : " << ec.ind.ast->getString() << "\n\n"
              << std::left
              << std::setw(9)  << "N"
              << " | " << std::right << std::setw(11) << "Interp(us)"
              << " | " << std::setw(11) << "Normal(us)"
              << " | " << std::setw(11) << "Fused(us)"
              << " | " << std::setw(9)  << "Norm/Int"
              << " | " << std::setw(9)  << "Fuse/Int"
              << " | " << std::setw(10) << "Fuse/Norm"
              << " | " << std::setw(8)  << "RelErr" << '\n'
              << "-----------------------------------------------------------------------------------------\n";

    for (std::size_t n : sizes) {
        SoAData d = makeData(n, ec.vars.size(), 42u);
        std::vector<double> pred(n);

        // Ajusta repeticoes internas para evitar ruido de resolucao do relogio em N pequeno
        const int interpInner = (n <= 300) ? 200 : (n <= 3000) ? 30 : (n <= 30000) ? 4 : 1;
        const int jitInner    = (n <= 300) ? 4000 : (n <= 3000) ? 600 : (n <= 30000) ? 80 : 12;

        double mRef = 0.0, mNormal = 0.0, mFused = 0.0;

        double tInterp = benchMedianUs([&]() {
            mRef = mseInterp(ec.ind.ast, coeffs, d);
            g_sink = mRef;
        }, interpInner);

        double tNormal = benchMedianUs([&]() {
            mNormal = mseNormalJIT(jitNormal, coeffs, d, pred);
            g_sink = mNormal;
        }, jitInner);

        double tFused = benchMedianUs([&]() {
            mFused = jitFused.evalMSE(d.X_ptrs.data(), coeffs.data(), d.y.data(), n);
            g_sink = mFused;
        }, jitInner);

        double relErr = std::abs(mFused - mRef) / std::max(1e-12, std::abs(mRef));

        std::cout << std::left  << std::setw(9) << n
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(11) << tInterp
                  << " | " << std::setw(11) << tNormal
                  << " | " << std::setw(11) << tFused
                  << " | " << std::setprecision(1) << std::setw(8) << (tInterp / tNormal) << "x"
                  << " | " << std::setw(8) << (tInterp / tFused) << "x"
                  << " | " << std::setprecision(2) << std::setw(9) << (tNormal / tFused) << "x"
                  << " | " << std::scientific << std::setprecision(1) << std::setw(8) << relErr
                  << '\n';
    }
    std::cout << '\n';
}

static void runISABreakdown(const ExprCase& ec, std::size_t n = 200003) {
    SoAData d = makeData(n, ec.vars.size(), 77u);
    std::vector<double> coeffs = ec.ind.getConstants();
    std::vector<double> pred(n);

    std::vector<std::tuple<std::string, SIMDMode, bool>> configs = {
        {"SSE2 (scalar)", SIMDMode::SCALAR_SSE2, false}
    };
    if (JIT::cpuSupportsAVX2FMA()) {
        configs.emplace_back("AVX2 (noFMA)", SIMDMode::AVX2_FMA, false);
        configs.emplace_back("AVX2 + FMA",   SIMDMode::AVX2_FMA, true);
    }
    if (JIT::cpuSupportsAVX512F()) {
        configs.emplace_back("AVX512 (noFMA)", SIMDMode::AVX512_FMA, false);
        configs.emplace_back("AVX512 + FMA",   SIMDMode::AVX512_FMA, true);
    }

    std::cout << "=== Breakdown por ISA (N=" << n << " | " << ec.name << ") ===\n"
              << std::left  << std::setw(16) << "Backend"
              << " | " << std::right << std::setw(11) << "Normal(us)"
              << " | " << std::setw(11) << "Fused(us)"
              << " | " << std::setw(10) << "Fuse/Norm"
              << " | " << std::setw(9)  << "Bytes(N/F)" << '\n'
              << "---------------------------------------------------------------------\n";

    for (const auto& [label, mode, fma] : configs) {
        JIT jN = JIT::compileBatch(ec.ind.ast, ec.vars, mode, fma, false);
        JIT jF = JIT::compileMSE  (ec.ind.ast, ec.vars, mode, fma, false);

        double tN = benchMedianUs([&]() {
            g_sink = mseNormalJIT(jN, coeffs, d, pred);
        }, 12);

        double tF = benchMedianUs([&]() {
            g_sink = jF.evalMSE(d.X_ptrs.data(), coeffs.data(), d.y.data(), n);
        }, 12);

        std::cout << std::left  << std::setw(16) << label
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(11) << tN
                  << " | " << std::setw(11) << tF
                  << " | " << std::setw(9)  << (tN / tF) << "x"
                  << " | " << std::setw(4)  << jN.codeBytes() << "/" << jF.codeBytes()
                  << '\n';
    }
    std::cout << '\n';
}

int main() {
    std::cout << "CPU: AVX2+FMA=" << (JIT::cpuSupportsAVX2FMA() ? "SIM" : "NAO")
              << " | AVX-512F=" << (JIT::cpuSupportsAVX512F() ? "SIM" : "NAO") << "\n\n";

    ExprCase poly = makePolyCase();
    ExprCase rat  = makeRationalCase();

    bool ok = runCorrectnessSuite({&poly, &rat});

    runSizeSweep(poly);
    runSizeSweep(rat);

    runISABreakdown(poly, 200003);
    runISABreakdown(rat, 200003);

    return ok ? 0 : 1;
}
