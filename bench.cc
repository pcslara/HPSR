#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sr.h"

struct CsvDataset {
    std::vector<std::string> vars;
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

struct EvalMetrics {
    double mse = std::numeric_limits<double>::infinity();
    double r2 = -std::numeric_limits<double>::infinity();
    int invalidCount = 0;
};

static std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> tokens;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        std::size_t start = item.find_first_not_of(" \t\r\n");
        std::size_t end = item.find_last_not_of(" \t\r\n");
        if (start == std::string::npos) {
            tokens.emplace_back();
        } else {
            tokens.push_back(item.substr(start, end - start + 1));
        }
    }
    return tokens;
}

static CsvDataset loadCsv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Nao foi possivel abrir CSV: " + path);
    }

    CsvDataset ds;
    std::string line;
    if (!std::getline(file, line)) {
        throw std::runtime_error("CSV vazio: " + path);
    }

    auto headers = splitCsvLine(line);
    if (headers.size() < 2) {
        throw std::runtime_error("CSV precisa de ao menos 1 variavel e coluna alvo y: " + path);
    }
    ds.vars.assign(headers.begin(), headers.end() - 1);
    const std::size_t nVars = ds.vars.size();

    while (std::getline(file, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        auto cols = splitCsvLine(line);
        if (cols.size() != nVars + 1) {
            throw std::runtime_error("Linha com numero invalido de colunas em: " + path);
        }
        std::vector<double> row(nVars);
        for (std::size_t j = 0; j < nVars; ++j) {
            row[j] = std::stod(cols[j]);
        }
        ds.X.push_back(std::move(row));
        ds.y.push_back(std::stod(cols[nVars]));
    }
    return ds;
}

static SIMDMode parseSimdMode(const std::string& s) {
    if (s == "auto")   return SIMDMode::AUTO;
    if (s == "sse2")   return SIMDMode::SCALAR_SSE2;
    if (s == "avx2")   return SIMDMode::AVX2_FMA;
    if (s == "avx512") return SIMDMode::AVX512_FMA;
    throw std::invalid_argument("Modo SIMD invalido: " + s + " (use auto|sse2|avx2|avx512)");
}

static SIMDMode resolveEffectiveSimd(SIMDMode requested) {
    if (requested != SIMDMode::AUTO) return requested;
    if (JIT::cpuSupportsAVX512F()) return SIMDMode::AVX512_FMA;
    if (JIT::cpuSupportsAVX2FMA()) return SIMDMode::AVX2_FMA;
    return SIMDMode::SCALAR_SSE2;
}

static double computeSST(const std::vector<double>& yRef) {
    const std::size_t n = yRef.size();
    if (n == 0) return 0.0;
    const double yMean = std::accumulate(yRef.begin(), yRef.end(), 0.0) / static_cast<double>(n);
    double sst = 0.0;
    for (double v : yRef) {
        double dev = v - yMean;
        sst += dev * dev;
    }
    return sst;
}

static EvalMetrics evaluateModelAST(const Individual& ind, const CsvDataset& ds) {
    EvalMetrics m;
    const std::size_t n = ds.X.size();
    if (n == 0) return m;

    double sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double pred = ind.ast->avail(ds.X[i]);
        if (!std::isfinite(pred)) {
            ++m.invalidCount;
            continue;
        }
        double err = pred - ds.y[i];
        sse += err * err;
    }

    if (m.invalidCount > 0 || !std::isfinite(sse)) return m;

    const double sst = computeSST(ds.y);
    m.mse = sse / static_cast<double>(n);
    m.r2 = (sst > 1e-15) ? (1.0 - sse / sst) : 1.0;
    return m;
}

static EvalMetrics evaluateModelJIT(const Individual& ind,
                                    const CsvDataset& ds,
                                    SIMDMode simdMode,
                                    bool enableFMA) {
    EvalMetrics m;
    const std::size_t n = ds.X.size();
    const std::size_t nVars = ds.vars.size();
    if (n == 0) return m;

    std::vector<std::vector<double>> cols(nVars, std::vector<double>(n));
    std::vector<const double*> ptrs(nVars);
    for (std::size_t j = 0; j < nVars; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            cols[j][i] = ds.X[i][j];
        }
        ptrs[j] = cols[j].data();
    }

    JIT jit = JIT::compileMSE(ind.ast, ds.vars, simdMode, enableFMA);
    const double mse = jit.evalMSE(ptrs.data(), ds.y.data(), n);
    if (!std::isfinite(mse)) {
        m.invalidCount = 1;
        return m;
    }

    const double sst = computeSST(ds.y);
    const double sse = mse * static_cast<double>(n);
    m.mse = mse;
    m.r2 = (sst > 1e-15) ? (1.0 - sse / sst) : 1.0;
    return m;
}

static EvalMetrics evaluateModel(const Individual& ind,
                                 const CsvDataset& ds,
                                 const SRConfig& cfg) {
    if (cfg.useJIT) {
        try {
            return evaluateModelJIT(ind, ds, cfg.simdMode, cfg.enableFMA);
        } catch (const std::runtime_error&) {
        }
    }
    return evaluateModelAST(ind, ds);
}

static void printProfile(const SRStats& st, double totalWallSec) {
    const double sumPhases = st.simpSec + st.optSec + st.fitSec + st.sortSec + st.crossSec;
    const double denom = (sumPhases > 1e-12) ? sumPhases : std::max(1e-12, totalWallSec);
    auto pct = [denom](double s) { return 100.0 * s / denom; };

    std::cout << "\n--- Perfil interno (SRStats) ---\n"
              << "Geracoes      : " << st.generationsRun << '\n'
              << std::fixed << std::setprecision(4)
              << "simp          : " << st.simpSec  << "s (" << std::setprecision(1) << pct(st.simpSec)  << "%)\n"
              << std::fixed << std::setprecision(4)
              << "opt (LBFGS+)  : " << st.optSec   << "s (" << std::setprecision(1) << pct(st.optSec)   << "%)\n"
              << std::fixed << std::setprecision(4)
              << "fit (MSE/BIC) : " << st.fitSec   << "s (" << std::setprecision(1) << pct(st.fitSec)   << "%)\n"
              << std::fixed << std::setprecision(4)
              << "cross/mut     : " << st.crossSec << "s (" << std::setprecision(1) << pct(st.crossSec) << "%)\n"
              << std::fixed << std::setprecision(4)
              << "sort          : " << st.sortSec  << "s (" << std::setprecision(1) << pct(st.sortSec)  << "%)\n"
              << "JIT compila   : " << st.jitCompilations
              << " (" << std::setprecision(4) << st.jitCompileThreadSec << "s thread-acum.)\n"
              << "Kernel MSE    : " << st.kernelEvaluations
              << " (" << std::setprecision(4) << st.kernelEvalThreadSec << "s thread-acum.)\n"
              << "Chamadas LBFGS: " << st.lbfgsCalls << '\n';
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Uso: " << argv[0]
                  << " <train.csv> <interp.csv> <extrap.csv> <ops_csv>"
                  << " [--jit|--no-jit] [--simd auto|sse2|avx2|avx512] [--no-fma]"
                  << " [--pop N] [--gens N] [--patience N] [--parsimony F]"
                  << " [--lbfgs-iter N] [--verify-jit] [--profile] [--machine] [-v]\n";
        return 1;
    }

    const std::string trainPath = argv[1];
    const std::string interpPath = argv[2];
    const std::string extrapPath = argv[3];
    const std::vector<std::string> ops = splitCsvLine(argv[4]);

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
    cfg.earlyStopPatience = 40;
    cfg.mutationRate = 0.25;
    cfg.hoistMutationProb = 0.25;
    cfg.subtreeMutationProb = 0.25;
    cfg.immigrantRate = 0.10;
    cfg.parsimonyWeight = 1.5;
    cfg.targetCost = 1e-9;
    cfg.useJIT = false;
    cfg.simdMode = SIMDMode::AUTO;
    cfg.enableFMA = true;
    cfg.verbose = false;

    bool machineOutput = false;
    bool verifyJIT = false;
    bool showProfile = false;

    try {
        for (int i = 5; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--jit") {
                cfg.useJIT = true;
            } else if (arg == "--no-jit") {
                cfg.useJIT = false;
            } else if (arg == "--simd" && i + 1 < argc) {
                cfg.simdMode = parseSimdMode(argv[++i]);
                cfg.useJIT = true;
            } else if (arg == "--no-fma") {
                cfg.enableFMA = false;
            } else if (arg == "--verify-jit") {
                verifyJIT = true;
            } else if (arg == "--profile") {
                showProfile = true;
            } else if (arg == "--machine") {
                machineOutput = true;
            } else if (arg == "-v" || arg == "--verbose") {
                cfg.verbose = true;
            } else if (arg == "--pop" && i + 1 < argc) {
                cfg.populationSize = std::atoi(argv[++i]);
            } else if (arg == "--gens" && i + 1 < argc) {
                cfg.maxGenerations = std::atoi(argv[++i]);
            } else if (arg == "--patience" && i + 1 < argc) {
                cfg.earlyStopPatience = std::atoi(argv[++i]);
            } else if (arg == "--parsimony" && i + 1 < argc) {
                cfg.parsimonyWeight = std::atof(argv[++i]);
            } else if (arg == "--lbfgs-iter" && i + 1 < argc) {
                cfg.lbfgsMaxIter = std::atoi(argv[++i]);
            }
        }

        CsvDataset train = loadCsv(trainPath);
        CsvDataset interp = loadCsv(interpPath);
        CsvDataset extrap = loadCsv(extrapPath);

        auto t0 = std::chrono::steady_clock::now();
        SymbolicRegression sr(train.vars, ops, train.X, train.y, cfg);
        Individual best = sr.run();
        double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();

        EvalMetrics mTrain = evaluateModel(best, train, cfg);
        EvalMetrics mInterp = evaluateModel(best, interp, cfg);
        EvalMetrics mExtrap = evaluateModel(best, extrap, cfg);

        if (verifyJIT && cfg.useJIT) {
            EvalMetrics refTrain = evaluateModelAST(best, train);
            double denom = std::max(1e-16, std::abs(refTrain.mse));
            double relErr = std::abs(mTrain.mse - refTrain.mse) / denom;
            if (!machineOutput) {
                std::cout << std::scientific << std::setprecision(3)
                          << "Verif JIT/AST : rel_err_mse=" << relErr << '\n';
            } else if (relErr > 1e-9) {
                std::cerr << "[WARN] Divergencia JIT vs AST: rel_err_mse=" << relErr << '\n';
            }
        }

        if (machineOutput) {
            std::cout << std::setprecision(10)
                      << "MACHINE|"
                      << elapsed << "|"
                      << best.nnodes << "|"
                      << best.nleafs << "|"
                      << best.nconstants << "|"
                      << mTrain.mse << "|"
                      << mInterp.mse << "|"
                      << mInterp.r2 << "|"
                      << mExtrap.mse << "|"
                      << mExtrap.r2 << "|"
                      << best.ast->getString() << '\n';
        } else {
            std::cout << "Modo          : ";
            if (cfg.useJIT) {
                SIMDMode eff = resolveEffectiveSimd(cfg.simdMode);
                std::cout << "HSR (JIT FUSED_SSE: " << JIT::modeName(eff)
                          << ", FMA=" << (cfg.enableFMA ? "ON" : "OFF") << ")\n";
            } else {
                std::cout << "HSR (Interpretador)\n";
            }
            std::cout << "Formula       : " << best.ast->getString() << '\n'
                      << "Estrutura     : nos=" << best.nnodes
                      << " | folhas=" << best.nleafs
                      << " | consts=" << best.nconstants << '\n'
                      << "Tempo         : " << std::fixed << std::setprecision(3) << elapsed << "s\n"
                      << std::scientific << std::setprecision(4)
                      << "Treino (ruid) : MSE=" << mTrain.mse << '\n'
                      << "Teste Interp  : MSE=" << mInterp.mse
                      << " | R2=" << std::fixed << std::setprecision(5) << mInterp.r2 << '\n'
                      << std::scientific << std::setprecision(4)
                      << "Teste Extrap  : MSE=" << mExtrap.mse
                      << " | R2=" << std::fixed << std::setprecision(5) << mExtrap.r2 << '\n';

            if (showProfile) {
                printProfile(sr.stats(), elapsed);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Erro: " << e.what() << '\n';
        return 2;
    }

    return 0;
}
