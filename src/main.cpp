#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "sr.h"

struct Range {
    double lo;
    double hi;
};

struct BenchmarkCase {
    std::string name;
    std::string trueFormula;
    std::vector<std::string> vars;
    std::vector<std::string> ops;
    std::vector<Range> trainRanges;
    std::vector<Range> extrapRanges;
    double noiseLevel; // fração do desvio-padrão de y_clean (ex.: 0.02 = 2%)
    int trainSamples;
    int testSamples;
    std::function<double(const std::vector<double>&)> fn;
};

struct Dataset {
    std::vector<std::vector<double>> X;
    std::vector<double> yClean;
    std::vector<double> yNoisy;
    double noiseVarEmpirical = 0.0;
};

struct EvalMetrics {
    double mse = std::numeric_limits<double>::infinity();
    double r2 = -std::numeric_limits<double>::infinity();
    int invalidCount = 0;
};

double computeStdDev(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double sqSum = 0.0;
    for (double x : v) {
        double d = x - mean;
        sqSum += d * d;
    }
    return std::sqrt(sqSum / static_cast<double>(v.size()));
}

Dataset generateDataset(const std::vector<Range>& ranges,
                        int nSamples,
                        const std::function<double(const std::vector<double>&)>& fn,
                        double noiseLevel,
                        std::mt19937& rng) {
    Dataset ds;
    const std::size_t nVars = ranges.size();
    ds.X.assign(static_cast<std::size_t>(nSamples), std::vector<double>(nVars));
    ds.yClean.resize(static_cast<std::size_t>(nSamples));
    ds.yNoisy.resize(static_cast<std::size_t>(nSamples));

    std::vector<std::uniform_real_distribution<double>> dists;
    dists.reserve(nVars);
    for (const auto& r : ranges) {
        dists.emplace_back(r.lo, r.hi);
    }

    for (int i = 0; i < nSamples; ++i) {
        for (std::size_t j = 0; j < nVars; ++j) {
            ds.X[i][j] = dists[j](rng);
        }
        ds.yClean[i] = fn(ds.X[i]);
    }

    const double sigma = noiseLevel * computeStdDev(ds.yClean);
    if (sigma > 0.0) {
        std::normal_distribution<double> noiseDist(0.0, sigma);
        double noiseSqSum = 0.0;
        for (int i = 0; i < nSamples; ++i) {
            double eps = noiseDist(rng);
            ds.yNoisy[i] = ds.yClean[i] + eps;
            noiseSqSum += eps * eps;
        }
        ds.noiseVarEmpirical = noiseSqSum / static_cast<double>(nSamples);
    } else {
        ds.yNoisy = ds.yClean;
        ds.noiseVarEmpirical = 0.0;
    }

    return ds;
}

EvalMetrics evaluateModel(const Individual& ind,
                          const std::vector<std::vector<double>>& X,
                          const std::vector<double>& yRef) {
    EvalMetrics m;
    const std::size_t n = X.size();
    if (n == 0) return m;

    const double yMean = std::accumulate(yRef.begin(), yRef.end(), 0.0) / static_cast<double>(n);
    double sse = 0.0;
    double sst = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        double pred = ind.ast->avail(X[i]);
        if (!std::isfinite(pred)) {
            ++m.invalidCount;
            continue;
        }
        double err = pred - yRef[i];
        double dev = yRef[i] - yMean;
        sse += err * err;
        sst += dev * dev;
    }

    if (m.invalidCount > 0) {
        return m;
    }

    m.mse = sse / static_cast<double>(n);
    m.r2 = (sst > 1e-15) ? (1.0 - sse / sst) : 1.0;
    return m;
}

void runBenchmark(const BenchmarkCase& bc, unsigned int seed, bool verbose) {
    std::mt19937 rng(seed);

    Dataset train = generateDataset(bc.trainRanges, bc.trainSamples, bc.fn, bc.noiseLevel, rng);
    Dataset testInterp = generateDataset(bc.trainRanges, bc.testSamples, bc.fn, 0.0, rng);
    Dataset testExtrap = generateDataset(bc.extrapRanges, bc.testSamples, bc.fn, 0.0, rng);

    SRConfig cfg;
    cfg.populationSize = 120;
    cfg.maxGenerations = 250;
    cfg.elitismCount = 4;
    cfg.tournamentSize = 4;
    cfg.minInitDepth = 1;
    cfg.maxInitDepth = 4;
    cfg.maxTreeDepth = 7;
    cfg.lbfgsMaxIter = 40;
    cfg.lbfgsHistory = 10;
    cfg.mutationRate = 0.25;
    cfg.hoistMutationProb = 0.25;
    cfg.subtreeMutationProb = 0.25;
    cfg.immigrantRate = 0.10;
    cfg.parsimonyWeight = 1.5;
    cfg.targetCost = 1e-9;
    cfg.useJIT = true;
    cfg.verbose = verbose;

    std::cout << "=======================================================================\n"
              << "Benchmark     : " << bc.name << '\n'
              << "Formula real  : " << bc.trueFormula << '\n'
              << "Amostras      : treino=" << bc.trainSamples
              << " | teste=" << bc.testSamples
              << " | ruido=" << (bc.noiseLevel * 100.0) << "% std(y)"
              << " (piso MSE ~ " << std::scientific << std::setprecision(3)
              << train.noiseVarEmpirical << ")\n"
              << std::defaultfloat;

    auto t0 = std::chrono::steady_clock::now();
    SymbolicRegression sr(bc.vars, bc.ops, train.X, train.yNoisy, cfg);
    Individual best = sr.run();
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    EvalMetrics mTrain = evaluateModel(best, train.X, train.yNoisy);
    EvalMetrics mInterp = evaluateModel(best, testInterp.X, testInterp.yClean);
    EvalMetrics mExtrap = evaluateModel(best, testExtrap.X, testExtrap.yClean);

    std::cout << "Descoberta    : " << best.ast->getString() << '\n'
              << "Estrutura     : folhas=" << best.nleafs
              << " | constantes=" << best.nconstants
              << " | tempo=" << std::fixed << std::setprecision(2) << elapsed << "s\n";

    std::cout << std::scientific << std::setprecision(4)
              << "Treino (ruid) : MSE=" << mTrain.mse
              << " | R2=" << std::fixed << std::setprecision(5) << mTrain.r2 << '\n'
              << std::scientific << std::setprecision(4)
              << "Teste Interp  : MSE=" << mInterp.mse
              << " | R2=" << std::fixed << std::setprecision(5) << mInterp.r2 << '\n'
              << std::scientific << std::setprecision(4)
              << "Teste Extrap  : MSE=" << mExtrap.mse
              << " | R2=" << std::fixed << std::setprecision(5) << mExtrap.r2;

    if (mExtrap.invalidCount > 0) {
        std::cout << " (" << mExtrap.invalidCount << " pontos NaN/Inf)";
    }
    std::cout << "\n\n";
}

int main(int argc, char** argv) {
    std::vector<BenchmarkCase> suite = {
        {
            "1 - Polinomio 2D + variavel distratora (x2)",
            "2.5*x0^2 - 1.4*x0*x1 + 0.75*x1 + 3.2   (x2 irrelevante)",
            {"x0", "x1", "x2"},
            {"+", "-", "*"},
            {{-3.0, 3.0}, {-3.0, 3.0}, {-3.0, 3.0}},
            {{3.0, 6.0}, {3.0, 6.0}, {-5.0, 5.0}},
            0.02, // 2% de ruído gaussiano
            200,
            100,
            [](const std::vector<double>& x) {
                return 2.5 * x[0] * x[0] - 1.4 * x[0] * x[1] + 0.75 * x[1] + 3.2;
            }
        },
        {
            "2 - Adicao Relativistica de Velocidades (racional)",
            "(x0 + x1) / (1 + 0.25*x0*x1)",
            {"x0", "x1"},
            {"+", "-", "*", "/"},
            {{-1.5, 1.5}, {-1.5, 1.5}},
            {{1.5, 3.0}, {1.5, 3.0}},
            0.01, // 1% de ruído gaussiano
            200,
            100,
            [](const std::vector<double>& x) {
                return (x[0] + x[1]) / (1.0 + 0.25 * x[0] * x[1]);
            }
        },
        {
            "3 - Lei de Potencia Inversa 3D (Gravitacao / Coulomb)",
            "1.85 * x0 * x1 / (x2^2)",
            {"x0", "x1", "x2"},
            {"+", "-", "*", "/"},
            {{1.0, 5.0}, {1.0, 5.0}, {1.5, 4.5}},
            {{5.0, 8.0}, {5.0, 8.0}, {1.0, 2.0}},
            0.01, // 1% de ruído gaussiano
            250,
            100,
            [](const std::vector<double>& x) {
                return 1.85 * x[0] * x[1] / (x[2] * x[2]);
            }
        }
    };

    // Uso:
    //   ./sr_bench          -> roda os 3 benchmarks (modo resumido)
    //   ./sr_bench 2        -> roda só o benchmark 2 (modo resumido)
    //   ./sr_bench 2 -v     -> roda só o benchmark 2 mostrando geração a geração
    int selected = 0;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        } else {
            selected = std::atoi(arg.c_str());
        }
    }

    if (selected >= 1 && selected <= static_cast<int>(suite.size())) {
        runBenchmark(suite[selected - 1], 42u + static_cast<unsigned int>(selected), verbose);
    } else {
        for (std::size_t i = 0; i < suite.size(); ++i) {
            runBenchmark(suite[i], 42u + static_cast<unsigned int>(i), verbose);
        }
    }

    return 0;
}
