#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "rpn_eval.h"
#include "sr.h"

static volatile double g_sink = 0.0;

struct ExprCase {
    std::string name;
    std::vector<std::string> vars;
    Individual ind;
    bool hasTranscendental = false;
};

struct SoAData {
    std::vector<std::vector<double>> X_aos_f64;
    std::vector<std::vector<double>> X_cols_f64;
    std::vector<const double*> X_ptrs_f64;
    std::vector<double> y_f64;

    std::vector<std::vector<float>> X_aos_f32;
    std::vector<std::vector<float>> X_cols_f32;
    std::vector<const float*> X_ptrs_f32;
    std::vector<float> y_f32;
};

struct BenchResult {
    double medianUs = 0.0;
    double iqrUs = 0.0;
    int innerReps = 1;
};

static SoAData makeData(std::size_t n, std::size_t nVars, unsigned int seed, bool buildAoS = true) {
    SoAData d;
    if (buildAoS) {
        d.X_aos_f64.assign(n, std::vector<double>(nVars));
        d.X_aos_f32.assign(n, std::vector<float>(nVars));
    }
    d.X_cols_f64.assign(nVars, std::vector<double>(n));
    d.X_ptrs_f64.resize(nVars);
    d.y_f64.resize(n);

    d.X_cols_f32.assign(nVars, std::vector<float>(n));
    d.X_ptrs_f32.resize(nVars);
    d.y_f32.resize(n);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> xDist(-1.2, 1.2);
    std::uniform_real_distribution<double> yDist(-2.0, 2.0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < nVars; ++j) {
            const double v64 = xDist(rng);
            const float v32 = static_cast<float>(v64);
            d.X_cols_f64[j][i] = v64;
            d.X_cols_f32[j][i] = v32;
            if (buildAoS) {
                d.X_aos_f64[i][j] = v64;
                d.X_aos_f32[i][j] = v32;
            }
        }
        const double y64 = yDist(rng);
        d.y_f64[i] = y64;
        d.y_f32[i] = static_cast<float>(y64);
    }

    for (std::size_t j = 0; j < nVars; ++j) {
        d.X_ptrs_f64[j] = d.X_cols_f64[j].data();
        d.X_ptrs_f32[j] = d.X_cols_f32[j].data();
    }
    return d;
}

static double mseAST_F64(const BaseNode* ast,
                         const std::vector<double>& coeffs,
                         const SoAData& d) {
    const std::size_t n = d.y_f64.size();
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double pred = ast->avail(coeffs, d.X_aos_f64[i]);
        const double diff = pred - d.y_f64[i];
        sse += diff * diff;
    }
    return sse / static_cast<double>(n);
}

static float mseAST_F32(const BaseNode* ast,
                        const std::vector<float>& coeffs,
                        const SoAData& d) {
    const std::size_t n = d.y_f32.size();
    float sse = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float pred = ast->avail(coeffs, d.X_aos_f32[i]);
        const float diff = pred - d.y_f32[i];
        sse += diff * diff;
    }
    return sse / static_cast<float>(n);
}

static double mseNormalJIT_F64(const JIT& jitBatch,
                               const std::vector<double>& coeffs,
                               const SoAData& d,
                               std::vector<double>& predBuf) {
    const std::size_t n = d.y_f64.size();
    jitBatch.evalBatch(d.X_ptrs_f64.data(), coeffs.data(), predBuf.data(), n);
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = predBuf[i] - d.y_f64[i];
        sse += diff * diff;
    }
    return sse / static_cast<double>(n);
}

static float mseNormalJIT_F32(const JIT& jitBatch,
                              const std::vector<float>& coeffs,
                              const SoAData& d,
                              std::vector<float>& predBuf) {
    const std::size_t n = d.y_f32.size();
    jitBatch.evalBatch(d.X_ptrs_f32.data(), coeffs.data(), predBuf.data(), n);
    float sse = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float diff = predBuf[i] - d.y_f32[i];
        sse += diff * diff;
    }
    return sse / static_cast<float>(n);
}

static double mseNormalRPN_F64(const RPNEvaluator& rpn,
                               const std::vector<double>& coeffs,
                               const SoAData& d,
                               std::vector<double>& predBuf) {
    const std::size_t n = d.y_f64.size();
    rpn.evalBatch(d.X_ptrs_f64.data(), coeffs.data(), predBuf.data(), n);
    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double diff = predBuf[i] - d.y_f64[i];
        sse += diff * diff;
    }
    return sse / static_cast<double>(n);
}

static float mseNormalRPN_F32(const RPNEvaluator& rpn,
                              const std::vector<float>& coeffs,
                              const SoAData& d,
                              std::vector<float>& predBuf) {
    const std::size_t n = d.y_f32.size();
    rpn.evalBatch(d.X_ptrs_f32.data(), coeffs.data(), predBuf.data(), n);
    float sse = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float diff = predBuf[i] - d.y_f32[i];
        sse += diff * diff;
    }
    return sse / static_cast<float>(n);
}

template <typename Fn>
static BenchResult benchAdaptiveUs(Fn&& fn, double targetTotalMs = 20.0, int samples = 11) {
    const auto tW0 = std::chrono::steady_clock::now();
    fn(); // warmup + estimativa inicial
    double singleUs = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - tW0).count();

    const double perSampleUs = (targetTotalMs * 1000.0) / static_cast<double>(samples);

    int innerReps = 1;
    if (singleUs < perSampleUs) {
        if (singleUs < 50.0) {
            const int probe = 64;
            const auto tp0 = std::chrono::steady_clock::now();
            for (int r = 0; r < probe; ++r) {
                fn();
            }
            const double tpUs = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - tp0).count();
            singleUs = std::max(0.001, tpUs / static_cast<double>(probe));
        }
        innerReps = std::clamp(
            static_cast<int>(std::llround(perSampleUs / std::max(0.001, singleUs))),
            1, 200000);
    }

    int actualSamples = samples;
    if (singleUs > perSampleUs * 12.0) {
        actualSamples = 3;
    } else if (singleUs > perSampleUs * 4.0) {
        actualSamples = std::min(samples, 5);
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(actualSamples));
    for (int s = 0; s < actualSamples; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < innerReps; ++r) {
            fn();
        }
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        times.push_back(us / static_cast<double>(innerReps));
    }

    std::sort(times.begin(), times.end());
    const std::size_t mid = times.size() / 2;
    const std::size_t q1  = times.size() / 4;
    const std::size_t q3  = (3 * times.size()) / 4;
    return {times[mid], times[q3] - times[q1], innerReps};
}

// =============================================================================
// Casos de Teste Compostos
// =============================================================================

static ExprCase makePolyCase() {
    BaseNode* ast = new AddNode(
        new AddNode(
            new MulNode(
                new SubNode(
                    new MulNode(new ConstantNode(2.5, -1), new VariableNode(0)),
                    new MulNode(new ConstantNode(1.4, -1), new VariableNode(1))
                ),
                new VariableNode(0)
            ),
            new AddNode(
                new MulNode(new ConstantNode(0.75, -1), new VariableNode(1)),
                new ConstantNode(3.2, -1)
            )
        ),
        new SubNode(
            new MulNode(
                new ConstantNode(0.9, -1),
                new MulNode(new VariableNode(2), new VariableNode(0))
            ),
            new MulNode(new ConstantNode(0.6, -1), new VariableNode(2))
        )
    );
    return {"Polinomio 3D (FMA-heavy)", {"x0", "x1", "x2"}, Individual(ast), false};
}

static ExprCase makeRationalCase() {
    BaseNode* ast = new DivNode(
        new AddNode(
            new MulNode(
                new SubNode(
                    new MulNode(new ConstantNode(2.5, -1), new VariableNode(0)),
                    new MulNode(new ConstantNode(1.4, -1), new VariableNode(1))
                ),
                new VariableNode(0)
            ),
            new AddNode(
                new MulNode(new ConstantNode(0.75, -1), new VariableNode(1)),
                new ConstantNode(3.2, -1)
            )
        ),
        new AddNode(
            new ConstantNode(1.0, -1),
            new MulNode(
                new ConstantNode(0.25, -1),
                new MulNode(new VariableNode(0), new VariableNode(1))
            )
        )
    );
    return {"Racional 2D (1 divisao)", {"x0", "x1"}, Individual(ast), false};
}

static ExprCase makeDeepRationalCase() {
    BaseNode* term1 = new DivNode(
        new AddNode(
            new MulNode(
                new AddNode(
                    new MulNode(new ConstantNode(1.7, -1), new VariableNode(0)),
                    new MulNode(new ConstantNode(0.8, -1), new VariableNode(1))
                ),
                new SubNode(
                    new VariableNode(2),
                    new MulNode(new ConstantNode(0.5, -1), new VariableNode(3))
                )
            ),
            new MulNode(
                new ConstantNode(2.1, -1),
                new MulNode(new VariableNode(0), new VariableNode(2))
            )
        ),
        new AddNode(
            new AddNode(
                new ConstantNode(2.5, -1),
                new MulNode(
                    new ConstantNode(0.3, -1),
                    new MulNode(new VariableNode(0), new VariableNode(1))
                )
            ),
            new MulNode(
                new ConstantNode(0.2, -1),
                new MulNode(new VariableNode(2), new VariableNode(2))
            )
        )
    );

    BaseNode* term2 = new DivNode(
        new AddNode(
            new SubNode(
                new MulNode(
                    new ConstantNode(0.6, -1),
                    new MulNode(new VariableNode(1), new VariableNode(3))
                ),
                new MulNode(new ConstantNode(1.1, -1), new VariableNode(0))
            ),
            new ConstantNode(0.9, -1)
        ),
        new AddNode(
            new ConstantNode(1.8, -1),
            new MulNode(
                new ConstantNode(0.25, -1),
                new MulNode(new VariableNode(3), new VariableNode(3))
            )
        )
    );

    return {"Racional 4D Profunda (2 divs, 10 consts)",
            {"x0", "x1", "x2", "x3"},
            Individual(new SubNode(term1, term2)),
            false};
}

static ExprCase makeHardwareUnaryCase() {
    // Grupo A (todos os 7 unarios de hardware inline):
    // neg(relu(1.5*x0 - 0.3)) + sqrt(square(x1) + 0.5) * inv(abs(x2) + 1.0) + 0.25 * cube(x0 - x1)
    BaseNode* p1 = new NegNode(
        new ReluNode(
            new SubNode(
                new MulNode(new ConstantNode(1.5, -1), new VariableNode(0)),
                new ConstantNode(0.3, -1)
            )
        )
    );

    BaseNode* p2 = new MulNode(
        new SqrtNode(
            new AddNode(new SquareNode(new VariableNode(1)), new ConstantNode(0.5, -1))
        ),
        new InvNode(
            new AddNode(new AbsNode(new VariableNode(2)), new ConstantNode(1.0, -1))
        )
    );

    BaseNode* p3 = new MulNode(
        new ConstantNode(0.25, -1),
        new CubeNode(new SubNode(new VariableNode(0), new VariableNode(1)))
    );

    return {"Grupo A - Unarios HW (neg,abs,sq,cube,sqrt,inv,relu)",
            {"x0", "x1", "x2"},
            Individual(new AddNode(new AddNode(p1, p2), p3)),
            false};
}

static ExprCase makeTranscendentalCase() {
    // Grupo B (todos os 6 transcendentais + chamadas aninhadas):
    // exp(0.4 * sin(1.5 * x0)) * cos(1.2 * x1) + tanh(log(abs(x2) + 1.0)) + pow(abs(x0) + 0.5, 0.5 * x1 + 1.5)
    BaseNode* t1 = new MulNode(
        new ExpNode(
            new MulNode(
                new ConstantNode(0.4, -1),
                new SinNode(new MulNode(new ConstantNode(1.5, -1), new VariableNode(0)))
            )
        ),
        new CosNode(new MulNode(new ConstantNode(1.2, -1), new VariableNode(1)))
    );

    BaseNode* t2 = new TanhNode(
        new LogNode(
            new AddNode(new AbsNode(new VariableNode(2)), new ConstantNode(1.0, -1))
        )
    );

    BaseNode* t3 = new PowNode(
        new AddNode(new AbsNode(new VariableNode(0)), new ConstantNode(0.5, -1)),
        new AddNode(
            new MulNode(new ConstantNode(0.5, -1), new VariableNode(1)),
            new ConstantNode(1.5, -1)
        )
    );

    return {"Grupo B - Transcendentais (exp,log,sin,cos,tanh,pow)",
            {"x0", "x1", "x2"},
            Individual(new AddNode(new AddNode(t1, t2), t3)),
            true};
}

// =============================================================================
// Suite Unitaria: testa cada um dos 13 novos operadores isoladamente
// =============================================================================

static std::vector<ExprCase> makeUnitOperatorCases() {
    std::vector<ExprCase> units;

    // Grupo A (inline hardware)
    units.push_back({"op:neg",    {"x0"}, Individual(new NegNode(new MulNode(new ConstantNode(1.3, -1), new VariableNode(0)))), false});
    units.push_back({"op:abs",    {"x0"}, Individual(new AbsNode(new SubNode(new VariableNode(0), new ConstantNode(0.25, -1)))), false});
    units.push_back({"op:square", {"x0"}, Individual(new SquareNode(new AddNode(new VariableNode(0), new ConstantNode(0.4, -1)))), false});
    units.push_back({"op:cube",   {"x0"}, Individual(new CubeNode(new SubNode(new VariableNode(0), new ConstantNode(0.2, -1)))), false});
    units.push_back({"op:sqrt",   {"x0"}, Individual(new SqrtNode(new AddNode(new AbsNode(new VariableNode(0)), new ConstantNode(0.5, -1)))), false});
    units.push_back({"op:inv",    {"x0"}, Individual(new InvNode(new AddNode(new AbsNode(new VariableNode(0)), new ConstantNode(0.75, -1)))), false});
    units.push_back({"op:relu",   {"x0"}, Individual(new ReluNode(new SubNode(new VariableNode(0), new ConstantNode(0.15, -1)))), false});

    // Grupo B (transcendentais libmvec / libm)
    units.push_back({"op:exp",    {"x0"}, Individual(new ExpNode(new MulNode(new ConstantNode(0.6, -1), new VariableNode(0)))), true});
    units.push_back({"op:log",    {"x0"}, Individual(new LogNode(new AddNode(new AbsNode(new VariableNode(0)), new ConstantNode(0.5, -1)))), true});
    units.push_back({"op:sin",    {"x0"}, Individual(new SinNode(new MulNode(new ConstantNode(2.1, -1), new VariableNode(0)))), true});
    units.push_back({"op:cos",    {"x0"}, Individual(new CosNode(new MulNode(new ConstantNode(1.9, -1), new VariableNode(0)))), true});
    units.push_back({"op:tanh",   {"x0"}, Individual(new TanhNode(new MulNode(new ConstantNode(1.4, -1), new VariableNode(0)))), true});
    units.push_back({"op:pow",    {"x0", "x1"},
                     Individual(new PowNode(
                         new AddNode(new AbsNode(new VariableNode(0)), new ConstantNode(0.5, -1)),
                         new AddNode(new MulNode(new ConstantNode(0.6, -1), new VariableNode(1)),
                                     new ConstantNode(1.4, -1)))),
                     true});

    return units;
}

static bool validateCaseList(const std::string& label,
                             const std::vector<const ExprCase*>& cases,
                             const std::vector<std::size_t>& edgeSizes) {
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

    double worstJitF64 = 0.0, worstJitF32 = 0.0;
    double worstRpnF64 = 0.0, worstRpnF32 = 0.0;
    bool allOk = true;

    for (const ExprCase* ec : cases) {
        // libmvec tem garantia de <= 4 ULP; tolerancia continua muito estrita
        const double tolF64 = ec->hasTranscendental ? 1e-11 : 1e-12;
        const double tolF32 = ec->hasTranscendental ? 5e-4  : 1e-4;

        const std::vector<double> cDef64 = ec->ind.getConstants();
        std::vector<double> cPert64 = cDef64;
        for (double& v : cPert64) v = v * 1.1 + 0.1;

        std::vector<float> cDef32(cDef64.size());
        std::vector<float> cPert32(cPert64.size());
        for (std::size_t k = 0; k < cDef64.size(); ++k) {
            cDef32[k] = static_cast<float>(cDef64[k]);
            cPert32[k] = static_cast<float>(cPert64[k]);
        }

        RPNEvaluator rpn(ec->ind.ast);

        for (std::size_t n : edgeSizes) {
            const SoAData d = makeData(n, ec->vars.size(), 100u + static_cast<unsigned>(n));
            std::vector<double> pred64(n);
            std::vector<float> pred32(n);

            for (std::size_t cIdx = 0; cIdx < 2; ++cIdx) {
                const auto& coeffs64 = (cIdx == 0) ? cDef64 : cPert64;
                const auto& coeffs32 = (cIdx == 0) ? cDef32 : cPert32;

                const double mRef64  = mseAST_F64(ec->ind.ast, coeffs64, d);
                const double rNorm64 = mseNormalRPN_F64(rpn, coeffs64, d, pred64);
                const double rFuse64 = rpn.evalMSE(d.X_ptrs_f64.data(), coeffs64.data(), d.y_f64.data(), n);
                const double den64   = std::max(1e-12, std::abs(mRef64));
                const double eRN64   = std::abs(rNorm64 - mRef64) / den64;
                const double eRF64   = std::abs(rFuse64 - mRef64) / den64;
                worstRpnF64 = std::max({worstRpnF64, eRN64, eRF64});

                if (eRN64 > tolF64 || eRF64 > tolF64 || !std::isfinite(rNorm64) || !std::isfinite(rFuse64)) {
                    std::cerr << "[FAIL RPN F64] " << ec->name << " | N=" << n
                              << " | ref=" << mRef64 << " | norm=" << rNorm64 << " | fuse=" << rFuse64 << '\n';
                    allOk = false;
                }

                const double mRef32  = static_cast<double>(mseAST_F32(ec->ind.ast, coeffs32, d));
                const double rNorm32 = static_cast<double>(mseNormalRPN_F32(rpn, coeffs32, d, pred32));
                const double rFuse32 = static_cast<double>(
                    rpn.evalMSE(d.X_ptrs_f32.data(), coeffs32.data(), d.y_f32.data(), n));
                const double den32   = std::max(1e-6, std::abs(mRef32));
                const double eRN32   = std::abs(rNorm32 - mRef32) / den32;
                const double eRF32   = std::abs(rFuse32 - mRef32) / den32;
                worstRpnF32 = std::max({worstRpnF32, eRN32, eRF32});

                if (eRN32 > tolF32 || eRF32 > tolF32 || !std::isfinite(rNorm32) || !std::isfinite(rFuse32)) {
                    std::cerr << "[FAIL RPN F32] " << ec->name << " | N=" << n
                              << " | ref=" << mRef32 << " | norm=" << rNorm32 << " | fuse=" << rFuse32 << '\n';
                    allOk = false;
                }
            }
        }

        for (auto [mode, fma] : configs) {
            JIT jNorm64 = JIT::compileBatch(ec->ind.ast, ec->vars, mode, fma, false, Precision::F64);
            JIT jFuse64 = JIT::compileMSE  (ec->ind.ast, ec->vars, mode, fma, false, Precision::F64);
            JIT jNorm32 = JIT::compileBatch(ec->ind.ast, ec->vars, mode, fma, false, Precision::F32);
            JIT jFuse32 = JIT::compileMSE  (ec->ind.ast, ec->vars, mode, fma, false, Precision::F32);

            for (std::size_t n : edgeSizes) {
                const SoAData d = makeData(n, ec->vars.size(), 100u + static_cast<unsigned>(n));
                std::vector<double> pred64(n);
                std::vector<float> pred32(n);

                for (std::size_t cIdx = 0; cIdx < 2; ++cIdx) {
                    const auto& coeffs64 = (cIdx == 0) ? cDef64 : cPert64;
                    const auto& coeffs32 = (cIdx == 0) ? cDef32 : cPert32;

                    const double mRef64  = mseAST_F64(ec->ind.ast, coeffs64, d);
                    const double mNorm64 = mseNormalJIT_F64(jNorm64, coeffs64, d, pred64);
                    const double mFuse64 = jFuse64.evalMSE(d.X_ptrs_f64.data(), coeffs64.data(), d.y_f64.data(), n);
                    const double den64   = std::max(1e-12, std::abs(mRef64));
                    const double eN64    = std::abs(mNorm64 - mRef64) / den64;
                    const double eF64    = std::abs(mFuse64 - mRef64) / den64;
                    worstJitF64 = std::max({worstJitF64, eN64, eF64});

                    if (eN64 > tolF64 || eF64 > tolF64 || !std::isfinite(mNorm64) || !std::isfinite(mFuse64)) {
                        std::cerr << "[FAIL JIT F64] " << ec->name
                                  << " | mode=" << JIT::modeName(mode)
                                  << " | fma=" << (fma ? "ON" : "OFF")
                                  << " | N=" << n << " | ref=" << mRef64
                                  << " | norm=" << mNorm64 << " | fuse=" << mFuse64 << '\n';
                        allOk = false;
                    }

                    const double mRef32  = static_cast<double>(mseAST_F32(ec->ind.ast, coeffs32, d));
                    const double mNorm32 = static_cast<double>(mseNormalJIT_F32(jNorm32, coeffs32, d, pred32));
                    const double mFuse32 = static_cast<double>(
                        jFuse32.evalMSE(d.X_ptrs_f32.data(), coeffs32.data(), d.y_f32.data(), n));
                    const double den32   = std::max(1e-6, std::abs(mRef32));
                    const double eN32    = std::abs(mNorm32 - mRef32) / den32;
                    const double eF32    = std::abs(mFuse32 - mRef32) / den32;
                    worstJitF32 = std::max({worstJitF32, eN32, eF32});

                    if (eN32 > tolF32 || eF32 > tolF32 || !std::isfinite(mNorm32) || !std::isfinite(mFuse32)) {
                        std::cerr << "[FAIL JIT F32] " << ec->name
                                  << " | mode=" << JIT::modeName(mode)
                                  << " | fma=" << (fma ? "ON" : "OFF")
                                  << " | N=" << n << " | ref=" << mRef32
                                  << " | norm=" << mNorm32 << " | fuse=" << mFuse32 << '\n';
                        allOk = false;
                    }
                }
            }
        }
    }

    std::cout << "[" << label << "] " << (allOk ? "PASS" : "FAIL")
              << " | JIT(F64/F32)=" << std::scientific << std::setprecision(2)
              << worstJitF64 << " / " << worstJitF32
              << " | RPN-L1(F64/F32)=" << worstRpnF64 << " / " << worstRpnF32 << '\n';
    return allOk;
}

static void runSizeSweep(const ExprCase& ec, double budgetScale) {
    const std::vector<std::size_t> sizes = {203, 2003, 20003, 200003, 1000003};
    const std::vector<double> coeffs64 = ec.ind.getConstants();
    std::vector<float> coeffs32(coeffs64.size());
    for (std::size_t k = 0; k < coeffs64.size(); ++k) {
        coeffs32[k] = static_cast<float>(coeffs64[k]);
    }

    RPNEvaluator rpn(ec.ind.ast);
    JIT jFuse64 = JIT::compileMSE(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false, Precision::F64);
    JIT jFuse32 = JIT::compileMSE(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false, Precision::F32);

    std::cout << "=============================================================================================================\n"
              << "Expressao : " << ec.name
              << "  [Nos=" << ec.ind.nnodes << ", RPN=" << rpn.numInstructions()
              << " instr / " << rpn.numSlots() << " slots"
              << ", JIT=" << JIT::modeName(jFuse64.activeMode()) << "+FMA"
              << ", mathCalls=" << (jFuse64.hasMathCalls() ? "ON" : "OFF") << "]\n\n"
              << std::left
              << std::setw(9)  << "N"
              << " | " << std::right << std::setw(10) << "AST64(us)"
              << " | " << std::setw(10) << "RPN64(us)"
              << " | " << std::setw(10) << "JIT64(us)"
              << " | " << std::setw(10) << "RPN32(us)"
              << " | " << std::setw(10) << "JIT32(us)"
              << " | " << std::setw(8)  << "R64/J64"
              << " | " << std::setw(8)  << "R32/J32"
              << " | " << std::setw(8)  << "J64/J32" << '\n'
              << "-------------------------------------------------------------------------------------------------------------\n";

    const double budgetMs = 18.0 * budgetScale;

    for (std::size_t n : sizes) {
        const SoAData d = makeData(n, ec.vars.size(), 42u, /*buildAoS=*/true);

        const auto rAst64 = benchAdaptiveUs([&]() {
            g_sink = mseAST_F64(ec.ind.ast, coeffs64, d);
        }, budgetMs);

        const auto rRpn64 = benchAdaptiveUs([&]() {
            g_sink = rpn.evalMSE(d.X_ptrs_f64.data(), coeffs64.data(), d.y_f64.data(), n);
        }, budgetMs);

        const auto rJit64 = benchAdaptiveUs([&]() {
            g_sink = jFuse64.evalMSE(d.X_ptrs_f64.data(), coeffs64.data(), d.y_f64.data(), n);
        }, budgetMs);

        const auto rRpn32 = benchAdaptiveUs([&]() {
            g_sink = static_cast<double>(rpn.evalMSE(d.X_ptrs_f32.data(), coeffs32.data(), d.y_f32.data(), n));
        }, budgetMs);

        const auto rJit32 = benchAdaptiveUs([&]() {
            g_sink = static_cast<double>(jFuse32.evalMSE(d.X_ptrs_f32.data(), coeffs32.data(), d.y_f32.data(), n));
        }, budgetMs);

        std::cout << std::left  << std::setw(9) << n
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << rAst64.medianUs
                  << " | " << std::setw(10) << rRpn64.medianUs
                  << " | " << std::setw(10) << rJit64.medianUs
                  << " | " << std::setw(10) << rRpn32.medianUs
                  << " | " << std::setw(10) << rJit32.medianUs
                  << " | " << std::setw(7)  << (rRpn64.medianUs / rJit64.medianUs) << "x"
                  << " | " << std::setw(7)  << (rRpn32.medianUs / rJit32.medianUs) << "x"
                  << " | " << std::setw(7)  << (rJit64.medianUs / rJit32.medianUs) << "x"
                  << '\n';
    }
    std::cout << '\n';
}

static void runISABreakdown(const ExprCase& ec, std::size_t n, double budgetScale) {
    const SoAData d = makeData(n, ec.vars.size(), 77u, /*buildAoS=*/false);
    const std::vector<double> coeffs64 = ec.ind.getConstants();
    std::vector<float> coeffs32(coeffs64.size());
    for (std::size_t k = 0; k < coeffs64.size(); ++k) {
        coeffs32[k] = static_cast<float>(coeffs64[k]);
    }
    std::vector<double> pred64(n);
    std::vector<float> pred32(n);

    RPNEvaluator rpn(ec.ind.ast);

    std::vector<std::tuple<std::string, SIMDMode, bool>> configs = {
        {"JIT SSE2",       SIMDMode::SCALAR_SSE2, false}
    };
    if (JIT::cpuSupportsAVX2FMA()) {
        configs.emplace_back("JIT AVX2 noFMA", SIMDMode::AVX2_FMA, false);
        configs.emplace_back("JIT AVX2 + FMA", SIMDMode::AVX2_FMA, true);
    }
    if (JIT::cpuSupportsAVX512F()) {
        configs.emplace_back("JIT AVX512 noFMA", SIMDMode::AVX512_FMA, false);
        configs.emplace_back("JIT AVX512 + FMA", SIMDMode::AVX512_FMA, true);
    }

    std::cout << "=== Breakdown por Backend (N=" << n << " | " << ec.name << ") ===\n"
              << std::left  << std::setw(18) << "Backend"
              << " | " << std::right << std::setw(10) << "F64(us)"
              << " | " << std::setw(9)  << "IQR64"
              << " | " << std::setw(10) << "F32(us)"
              << " | " << std::setw(9)  << "IQR32"
              << " | " << std::setw(8)  << "F64/F32"
              << " | " << std::setw(11) << "Info" << '\n'
              << "-------------------------------------------------------------------------------------\n";

    const double budgetMs = 20.0 * budgetScale;

    {
        const auto rF64 = benchAdaptiveUs([&]() {
            g_sink = rpn.evalMSE(d.X_ptrs_f64.data(), coeffs64.data(), d.y_f64.data(), n);
        }, budgetMs);
        const auto rF32 = benchAdaptiveUs([&]() {
            g_sink = static_cast<double>(rpn.evalMSE(d.X_ptrs_f32.data(), coeffs32.data(), d.y_f32.data(), n));
        }, budgetMs);

        std::cout << std::left  << std::setw(18) << "RPN-L1 (Fused)"
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << rF64.medianUs
                  << " | " << std::setw(9)  << rF64.iqrUs
                  << " | " << std::setw(10) << rF32.medianUs
                  << " | " << std::setw(9)  << rF32.iqrUs
                  << " | " << std::setw(7)  << (rF64.medianUs / rF32.medianUs) << "x"
                  << " | " << rpn.numInstructions() << "i/" << rpn.numSlots() << "s\n";

        const auto rB64 = benchAdaptiveUs([&]() {
            g_sink = mseNormalRPN_F64(rpn, coeffs64, d, pred64);
        }, budgetMs);
        const auto rB32 = benchAdaptiveUs([&]() {
            g_sink = static_cast<double>(mseNormalRPN_F32(rpn, coeffs32, d, pred32));
        }, budgetMs);

        std::cout << std::left  << std::setw(18) << "RPN-L1 (Batch)"
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << rB64.medianUs
                  << " | " << std::setw(9)  << rB64.iqrUs
                  << " | " << std::setw(10) << rB32.medianUs
                  << " | " << std::setw(9)  << rB32.iqrUs
                  << " | " << std::setw(7)  << (rB64.medianUs / rB32.medianUs) << "x"
                  << " | " << rpn.numInstructions() << "i/" << rpn.numSlots() << "s\n";
    }

    for (const auto& [label, mode, fma] : configs) {
        JIT j64 = JIT::compileMSE(ec.ind.ast, ec.vars, mode, fma, false, Precision::F64);
        JIT j32 = JIT::compileMSE(ec.ind.ast, ec.vars, mode, fma, false, Precision::F32);

        const auto r64 = benchAdaptiveUs([&]() {
            g_sink = j64.evalMSE(d.X_ptrs_f64.data(), coeffs64.data(), d.y_f64.data(), n);
        }, budgetMs);

        const auto r32 = benchAdaptiveUs([&]() {
            g_sink = static_cast<double>(j32.evalMSE(d.X_ptrs_f32.data(), coeffs32.data(), d.y_f32.data(), n));
        }, budgetMs);

        std::cout << std::left  << std::setw(18) << label
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << r64.medianUs
                  << " | " << std::setw(9)  << r64.iqrUs
                  << " | " << std::setw(10) << r32.medianUs
                  << " | " << std::setw(9)  << r32.iqrUs
                  << " | " << std::setw(7)  << (r64.medianUs / r32.medianUs) << "x"
                  << " | " << j64.codeBytes() << "/" << j32.codeBytes() << "B\n";
    }
    std::cout << '\n';
}

static void runCompileBreakEven(const ExprCase& ec, double budgetScale) {
    const std::vector<std::size_t> sizes = {2003, 20003};
    const std::vector<int> kEvalsList = {1, 50, 250};

    const std::vector<double> cA64 = ec.ind.getConstants();
    std::vector<double> cB64 = cA64;
    for (double& v : cB64) v = v * 1.01 + 0.02;

    std::vector<float> cA32(cA64.size()), cB32(cB64.size());
    for (std::size_t k = 0; k < cA64.size(); ++k) {
        cA32[k] = static_cast<float>(cA64[k]);
        cB32[k] = static_cast<float>(cB64[k]);
    }

    const double budgetMs = 18.0 * budgetScale;

    const auto tPrepRpn = benchAdaptiveUs([&]() {
        RPNEvaluator rpn(ec.ind.ast);
        g_sink = static_cast<double>(rpn.numInstructions());
    }, budgetMs);

    const auto tPrepJit64 = benchAdaptiveUs([&]() {
        JIT j = JIT::compileMSE(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false, Precision::F64);
        g_sink = static_cast<double>(j.codeBytes());
    }, budgetMs);

    const auto tPrepJit32 = benchAdaptiveUs([&]() {
        JIT j = JIT::compileMSE(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false, Precision::F32);
        g_sink = static_cast<double>(j.codeBytes());
    }, budgetMs);

    std::cout << "=== Break-even (Compilacao + K avaliacoes L-BFGS | " << ec.name << ") ===\n"
              << std::fixed << std::setprecision(2)
              << "Custo puro de preparacao: RPN=" << tPrepRpn.medianUs << " us"
              << " | JIT64=" << tPrepJit64.medianUs << " us"
              << " | JIT32=" << tPrepJit32.medianUs << " us\n\n"
              << std::left
              << std::setw(8)  << "N"
              << " | " << std::right << std::setw(5)  << "K"
              << " | " << std::setw(11) << "RPN64(us)"
              << " | " << std::setw(11) << "JIT64(us)"
              << " | " << std::setw(11) << "RPN32(us)"
              << " | " << std::setw(11) << "JIT32(us)"
              << " | " << std::setw(8)  << "R64/J64"
              << " | " << std::setw(8)  << "R32/J32" << '\n'
              << "-----------------------------------------------------------------------------------------\n";

    for (std::size_t n : sizes) {
        const SoAData d = makeData(n, ec.vars.size(), 99u, /*buildAoS=*/false);

        for (int K : kEvalsList) {
            const auto rRpn64 = benchAdaptiveUs([&]() {
                RPNEvaluator rpn(ec.ind.ast);
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    const auto& c = (k & 1) ? cB64 : cA64;
                    acc += rpn.evalMSE(d.X_ptrs_f64.data(), c.data(), d.y_f64.data(), n);
                }
                g_sink = acc;
            }, budgetMs);

            const auto rJit64 = benchAdaptiveUs([&]() {
                JIT j = JIT::compileMSE(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false, Precision::F64);
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    const auto& c = (k & 1) ? cB64 : cA64;
                    acc += j.evalMSE(d.X_ptrs_f64.data(), c.data(), d.y_f64.data(), n);
                }
                g_sink = acc;
            }, budgetMs);

            const auto rRpn32 = benchAdaptiveUs([&]() {
                RPNEvaluator rpn(ec.ind.ast);
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const auto& c = (k & 1) ? cB32 : cA32;
                    acc += rpn.evalMSE(d.X_ptrs_f32.data(), c.data(), d.y_f32.data(), n);
                }
                g_sink = static_cast<double>(acc);
            }, budgetMs);

            const auto rJit32 = benchAdaptiveUs([&]() {
                JIT j = JIT::compileMSE(ec.ind.ast, ec.vars, SIMDMode::AUTO, true, false, Precision::F32);
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const auto& c = (k & 1) ? cB32 : cA32;
                    acc += j.evalMSE(d.X_ptrs_f32.data(), c.data(), d.y_f32.data(), n);
                }
                g_sink = static_cast<double>(acc);
            }, budgetMs);

            std::cout << std::left  << std::setw(8) << n
                      << " | " << std::right << std::setw(5) << K
                      << " | " << std::fixed << std::setprecision(2)
                      << std::setw(11) << rRpn64.medianUs
                      << " | " << std::setw(11) << rJit64.medianUs
                      << " | " << std::setw(11) << rRpn32.medianUs
                      << " | " << std::setw(11) << rJit32.medianUs
                      << " | " << std::setw(7)  << (rRpn64.medianUs / rJit64.medianUs) << "x"
                      << " | " << std::setw(7)  << (rRpn32.medianUs / rJit32.medianUs) << "x"
                      << '\n';
        }
    }
    std::cout << '\n';
}

int main(int argc, char** argv) {
    double budgetScale = 1.0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--scale") {
            budgetScale = std::max(0.1, std::stod(argv[i + 1]));
        }
    }

    const auto tWall0 = std::chrono::steady_clock::now();

    std::cout << "CPU: AVX2+FMA=" << (JIT::cpuSupportsAVX2FMA() ? "SIM" : "NAO")
              << " | AVX-512F=" << (JIT::cpuSupportsAVX512F() ? "SIM" : "NAO")
              << " | libmvec=" << (JIT::libmvecAvailable() ? "SIM" : "NAO (FALLBACK)")
              << " | budgetScale=" << std::fixed << std::setprecision(2) << budgetScale << "\n\n";

    // 1) Corretude unitaria de cada um dos 13 novos operadores
    std::vector<ExprCase> unitCases = makeUnitOperatorCases();
    std::vector<const ExprCase*> unitPtrs;
    unitPtrs.reserve(unitCases.size());
    for (const auto& uc : unitCases) unitPtrs.push_back(&uc);

    const std::vector<std::size_t> unitEdges = {1, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129};
    const bool okUnits = validateCaseList("Corretude 13 Ops Unitarios", unitPtrs, unitEdges);

    // 2) Corretude composta (Polinomio, Racional 2D, Racional 4D, Grupo A HW, Grupo B Transcendentais)
    ExprCase poly  = makePolyCase();
    ExprCase rat   = makeRationalCase();
    ExprCase deep  = makeDeepRationalCase();
    ExprCase hwUn  = makeHardwareUnaryCase();
    ExprCase trans = makeTranscendentalCase();

    const std::vector<std::size_t> compEdges = {
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 103, 127, 128, 129, 257
    };
    const bool okComp = validateCaseList(
        "Corretude 5 Expressoes Compostas", {&poly, &rat, &deep, &hwUn, &trans}, compEdges);
    std::cout << '\n';

    // 3) Varredura de tamanho (L1 -> L2 -> L3 -> DRAM)
    runSizeSweep(poly,  budgetScale);
    runSizeSweep(rat,   budgetScale);
    runSizeSweep(deep,  budgetScale);
    runSizeSweep(hwUn,  budgetScale);
    runSizeSweep(trans, budgetScale);

    // 4) Breakdown por ISA (N=200.003)
    runISABreakdown(hwUn,  200003, budgetScale);
    runISABreakdown(trans, 200003, budgetScale);
    runISABreakdown(deep,  200003, budgetScale);

    // 5) Break-even compilacao + K avaliacoes L-BFGS
    runCompileBreakEven(hwUn,  budgetScale);
    runCompileBreakEven(trans, budgetScale);

    const double totalWallSec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - tWall0).count();
    std::cout << "Tempo total de parede da suite: "
              << std::fixed << std::setprecision(2) << totalWallSec << " s\n";

    return (okUnits && okComp) ? 0 : 1;
}