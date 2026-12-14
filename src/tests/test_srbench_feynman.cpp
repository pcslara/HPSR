#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "sr.h"

namespace {

struct DatasetSplit {
    std::string name;
    std::vector<std::string> vars;
    std::vector<std::vector<double>> X_train;
    std::vector<double> y_train;
    std::vector<std::vector<double>> X_test;
    std::vector<double> y_test;
    std::string groundTruth;
};

struct RunSummary {
    std::string backendLabel;
    double trainMse = std::numeric_limits<double>::infinity();
    double testMse = std::numeric_limits<double>::infinity();
    double testR2 = -std::numeric_limits<double>::infinity();
    double wallSec = 0.0;
    int nodes = 0;
    std::string expr;
};

double evalTreeMSE(const BaseNode* ast,
                   const std::vector<std::vector<double>>& X,
                   const std::vector<double>& y) {
    if (!ast || X.empty() || X.size() != y.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double sse = 0.0;
    std::size_t validCount = 0;
    for (std::size_t i = 0; i < X.size(); ++i) {
        const double pred = ast->avail(X[i]);
        if (!std::isfinite(pred) || !std::isfinite(y[i])) continue;
        const double err = pred - y[i];
        sse += err * err;
        ++validCount;
    }
    if (validCount == 0) return std::numeric_limits<double>::infinity();
    const double mse = sse / static_cast<double>(validCount);
    return std::isfinite(mse) ? mse : std::numeric_limits<double>::infinity();
}

double computeR2(const BaseNode* ast,
                 const std::vector<std::vector<double>>& X,
                 const std::vector<double>& y) {
    if (!ast || X.size() < 2 || X.size() != y.size()) {
        return -std::numeric_limits<double>::infinity();
    }
    double meanY = 0.0;
    std::size_t nValid = 0;
    for (double v : y) {
        if (std::isfinite(v)) {
            meanY += v;
            ++nValid;
        }
    }
    if (nValid < 2) return -std::numeric_limits<double>::infinity();
    meanY /= static_cast<double>(nValid);

    double ssRes = 0.0;
    double ssTot = 0.0;
    for (std::size_t i = 0; i < X.size(); ++i) {
        const double pred = ast->avail(X[i]);
        if (!std::isfinite(pred) || !std::isfinite(y[i])) continue;
        const double r = y[i] - pred;
        const double t = y[i] - meanY;
        ssRes += r * r;
        ssTot += t * t;
    }
    if (ssTot <= 0.0 || !std::isfinite(ssRes) || !std::isfinite(ssTot)) {
        return -std::numeric_limits<double>::infinity();
    }
    return 1.0 - (ssRes / ssTot);
}

std::vector<double> parseNumericLine(const std::string& raw) {
    std::string cleaned = raw;
    for (char& ch : cleaned) {
        if (ch == ',' || ch == ';' || ch == '\t') {
            ch = ' ';
        }
    }
    std::istringstream iss(cleaned);
    std::vector<double> row;
    double val = 0.0;
    while (iss >> val) {
        row.push_back(val);
    }
    if (!iss.eof()) {
        return {};
    }
    return row;
}

DatasetSplit loadCSVDataset(const std::string& path, double trainRatio = 0.8, unsigned int seed = 42) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Falha ao abrir arquivo CSV: " + path);
    }

    std::vector<std::vector<double>> allX;
    std::vector<double> allY;
    std::vector<std::string> headerCols;
    std::string line;
    bool firstNonEmpty = true;

    while (std::getline(in, line)) {
        // Remove \r se vier de arquivo CRLF
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        // Ignora linhas vazias ou comentarios
        std::size_t firstChar = line.find_first_not_of(" \t\r\n");
        if (firstChar == std::string::npos || line[firstChar] == '#') {
            continue;
        }

        std::vector<double> nums = parseNumericLine(line);
        if (firstNonEmpty) {
            firstNonEmpty = false;
            if (nums.size() < 2) {
                // Tenta interpretar primeira linha como cabecalho
                std::string tmp = line;
                for (char& ch : tmp) {
                    if (ch == ',' || ch == ';' || ch == '\t') ch = ' ';
                }
                std::istringstream hss(tmp);
                std::string tok;
                while (hss >> tok) headerCols.push_back(tok);
                continue;
            }
        }

        if (nums.size() < 2) continue;
        const std::size_t d = nums.size() - 1;
        std::vector<double> xRow(nums.begin(), nums.begin() + static_cast<std::ptrdiff_t>(d));
        const double yVal = nums.back();
        if (!std::isfinite(yVal) || !std::all_of(xRow.begin(), xRow.end(), [](double v) { return std::isfinite(v); })) {
            continue;
        }
        allX.push_back(std::move(xRow));
        allY.push_back(yVal);
    }

    if (allX.size() < 10) {
        throw std::runtime_error("Dataset insuficiente ou mal formatado em: " + path);
    }

    const std::size_t nTotal = allX.size();
    const std::size_t nFeatures = allX[0].size();

    std::vector<std::size_t> indices(nTotal);
    for (std::size_t i = 0; i < nTotal; ++i) indices[i] = i;
    std::mt19937 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);

    const std::size_t nTrain = std::clamp<std::size_t>(
        static_cast<std::size_t>(static_cast<double>(nTotal) * trainRatio),
        1, nTotal - 1);

    DatasetSplit split;
    split.name = path;
    if (headerCols.size() == nFeatures + 1) {
        split.vars.assign(headerCols.begin(), headerCols.begin() + static_cast<std::ptrdiff_t>(nFeatures));
    } else {
        for (std::size_t j = 0; j < nFeatures; ++j) {
            split.vars.push_back("x" + std::to_string(j));
        }
    }

    split.X_train.reserve(nTrain);
    split.y_train.reserve(nTrain);
    split.X_test.reserve(nTotal - nTrain);
    split.y_test.reserve(nTotal - nTrain);

    for (std::size_t k = 0; k < nTotal; ++k) {
        const std::size_t idx = indices[k];
        if (k < nTrain) {
            split.X_train.push_back(std::move(allX[idx]));
            split.y_train.push_back(allY[idx]);
        } else {
            split.X_test.push_back(std::move(allX[idx]));
            split.y_test.push_back(allY[idx]);
        }
    }
    split.groundTruth = "(arquivo externo)";
    return split;
}

double sampleUniform(std::mt19937_64& rng, double lo, double hi) {
    std::uniform_real_distribution<double> dist(lo, hi);
    return dist(rng);
}

double sampleLogUniform(std::mt19937_64& rng, double lo, double hi) {
    std::uniform_real_distribution<double> dist(std::log(lo), std::log(hi));
    return std::exp(dist(rng));
}

// Gera problemas fisicos inspirados no SRBench / Feynman Symbolic Regression Database
// em faixas realistas (incluindo amostragem log-uniforme para escalas positivas)
std::vector<DatasetSplit> buildFeynmanLikeSuite(std::size_t nSamples,
                                                double noiseRel,
                                                unsigned int baseSeed) {
    struct Spec {
        std::string name;
        std::string gt;
        std::vector<std::string> vars;
        int seedOffset;
        int formulaId;
    };

    const std::vector<Spec> specs = {
        // Feynman I.6.20b / Gaussiana fisica: exp(-0.5 * (x0/x1)^2) / (sqrt(2*pi) * x1)
        {"Feynman-Gaussian-2D",
         "exp(-0.5 * (x0/x1)^2) / (2.50662827463 * x1)",
         {"x0", "x1"}, 101, 0},

        // Feynman I.12.1 / Coulomb-Gravitacao inversa quadratica: 1.75 * x0 * x1 / (x2^2)
        {"Feynman-InvSq-3D",
         "1.75 * x0 * x1 / (x2^2)",
         {"x0", "x1", "x2"}, 202, 1},

        // Feynman I.24.6 / Oscilador harmonico amortecido: 2.4 * exp(-0.35 * x0) * cos(1.8 * x0 + 0.4)
        {"Feynman-DampedOsc-1D",
         "2.4 * exp(-0.35 * x0) * cos(1.8 * x0 + 0.4)",
         {"x0"}, 303, 2},

        // Feynman I.14.4 / Energia elastica + gravidade: 0.5 * x0 * (x1^2) + 1.5 * x2 * x3
        {"Feynman-EnergyMix-4D",
         "0.5 * x0 * square(x1) + 1.5 * x2 * x3",
         {"x0", "x1", "x2", "x3"}, 404, 3},

        // Feynman I.34.8 / Efeito Doppler relativista / nao-linear: 3.0 / (1.0 - 0.35 * cos(x0))
        {"Feynman-ResonantDen-1D",
         "3.0 / (1.0 - 0.35 * cos(x0))",
         {"x0"}, 505, 4},

        // Lei de potencia + saturacao tanh: 1.2 * pow(x0, 0.75) * sqrt(x1) + 0.8 * tanh(1.4 * x2)
        {"Feynman-PowSqrtTanh-3D",
         "1.2 * (x0^0.75) * sqrt(x1) + 0.8 * tanh(1.4 * x2)",
         {"x0", "x1", "x2"}, 606, 5}
    };

    std::vector<DatasetSplit> suite;
    suite.reserve(specs.size());

    const std::size_t nTrain = std::max<std::size_t>(1, (nSamples * 4) / 5);
    const std::size_t nTest = (nSamples > nTrain) ? (nSamples - nTrain) : 1;

    for (const auto& sp : specs) {
        std::mt19937_64 rng(baseSeed + static_cast<unsigned int>(sp.seedOffset));
        std::normal_distribution<double> epsDist(0.0, 1.0);

        auto genPart = [&](std::size_t count,
                           std::vector<std::vector<double>>& outX,
                           std::vector<double>& outY) {
            outX.assign(count, std::vector<double>(sp.vars.size(), 0.0));
            outY.assign(count, 0.0);

            for (std::size_t i = 0; i < count; ++i) {
                double yClean = 0.0;
                switch (sp.formulaId) {
                    case 0: {
                        const double x0 = sampleUniform(rng, -2.5, 2.5);
                        const double x1 = sampleLogUniform(rng, 0.4, 3.0);
                        outX[i] = {x0, x1};
                        constexpr double kInvSqrt2Pi = 0.3989422804014327;
                        yClean = kInvSqrt2Pi * std::exp(-0.5 * (x0 / x1) * (x0 / x1)) / x1;
                        break;
                    }
                    case 1: {
                        const double x0 = sampleLogUniform(rng, 0.5, 4.0);
                        const double x1 = sampleLogUniform(rng, 0.5, 4.0);
                        const double x2 = sampleLogUniform(rng, 0.8, 5.0);
                        outX[i] = {x0, x1, x2};
                        yClean = 1.75 * x0 * x1 / (x2 * x2);
                        break;
                    }
                    case 2: {
                        const double t = sampleUniform(rng, 0.0, 6.0);
                        outX[i] = {t};
                        yClean = 2.4 * std::exp(-0.35 * t) * std::cos(1.8 * t + 0.4);
                        break;
                    }
                    case 3: {
                        const double k = sampleLogUniform(rng, 0.3, 4.0);
                        const double x = sampleUniform(rng, -2.0, 2.0);
                        const double m = sampleLogUniform(rng, 0.5, 3.0);
                        const double h = sampleLogUniform(rng, 0.2, 3.0);
                        outX[i] = {k, x, m, h};
                        yClean = 0.5 * k * x * x + 1.5 * m * h;
                        break;
                    }
                    case 4: {
                        const double theta = sampleUniform(rng, -3.141592653589793, 3.141592653589793);
                        outX[i] = {theta};
                        yClean = 3.0 / (1.0 - 0.35 * std::cos(theta));
                        break;
                    }
                    case 5: {
                        const double a = sampleLogUniform(rng, 0.2, 5.0);
                        const double b = sampleLogUniform(rng, 0.2, 5.0);
                        const double c = sampleUniform(rng, -2.0, 2.0);
                        outX[i] = {a, b, c};
                        yClean = 1.2 * std::pow(a, 0.75) * std::sqrt(b) + 0.8 * std::tanh(1.4 * c);
                        break;
                    }
                    default:
                        break;
                }

                const double noisyY = (noiseRel > 0.0)
                    ? (yClean * (1.0 + noiseRel * epsDist(rng)))
                    : yClean;
                outY[i] = noisyY;
            }
        };

        DatasetSplit ds;
        ds.name = sp.name;
        ds.groundTruth = sp.gt;
        ds.vars = sp.vars;
        genPart(nTrain, ds.X_train, ds.y_train);
        genPart(nTest, ds.X_test, ds.y_test);
        suite.push_back(std::move(ds));
    }

    return suite;
}

RunSummary runSingleBackend(const DatasetSplit& ds,
                            const std::vector<std::string>& ops,
                            const SRConfig& baseCfg,
                            bool useJIT,
                            Precision prec,
                            bool mixed,
                            const std::string& label) {
    SRConfig cfg = baseCfg;
    cfg.useJIT = useJIT;
    cfg.precision = prec;
    cfg.mixedPrecision = mixed;
    cfg.verbose = false;

    const auto t0 = std::chrono::steady_clock::now();
    SymbolicRegression sr(ds.vars, ops, ds.X_train, ds.y_train, cfg);
    Individual best = sr.run();
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    RunSummary res;
    res.backendLabel = label;
    res.wallSec = elapsed;
    res.nodes = best.nnodes;
    res.expr = best.ast ? best.ast->getString() : "<null>";
    res.trainMse = evalTreeMSE(best.ast, ds.X_train, ds.y_train);
    res.testMse = evalTreeMSE(best.ast, ds.X_test, ds.y_test);
    res.testR2 = computeR2(best.ast, ds.X_test, ds.y_test);
    return res;
}

void printUsage() {
    std::cout
        << "Uso: ./test_srbench_feynman [opcoes]\n"
        << "  --csv <caminho>     Carrega dataset externo (CSV/TSV/espaco; ultima coluna = y)\n"
        << "  --samples <N>       Numero total de amostras para suite Feynman sintetica (padrao: 10000)\n"
        << "  --gens <G>          Maximo de geracoes (padrao: 35)\n"
        << "  --pop <P>           Tamanho da populacao (padrao: 120)\n"
        << "  --noise <frac>      Ruido relativo gaussiano em y (padrao: 0.0)\n"
        << "  --seed <S>          Semente base (padrao: 2026)\n"
        << "  --no-ast            Pula o baseline AST escalar para acelerar rodadas longas\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string csvPath;
    std::size_t nSamples = 10000;
    int maxGens = 35;
    int popSize = 120;
    double noiseRel = 0.0;
    unsigned int seed = 2026;
    bool runAST = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--csv" && i + 1 < argc) {
            csvPath = argv[++i];
        } else if (arg == "--samples" && i + 1 < argc) {
            nSamples = static_cast<std::size_t>(std::max<long>(100, std::stol(argv[++i])));
        } else if (arg == "--gens" && i + 1 < argc) {
            maxGens = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--pop" && i + 1 < argc) {
            popSize = std::max(10, std::stoi(argv[++i]));
        } else if (arg == "--noise" && i + 1 < argc) {
            noiseRel = std::max(0.0, std::stod(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<unsigned int>(std::stoul(argv[++i]));
        } else if (arg == "--no-ast") {
            runAST = false;
        }
    }

    // Nucleo + unarios HW + transcendentais da Fase 1
    const std::vector<std::string> ops = {
        "+", "-", "*", "/", "^",
        "neg", "abs", "square", "cube", "sqrt", "inv", "relu",
        "exp", "log", "sin", "cos", "tanh"
    };

    SRConfig baseCfg;
    baseCfg.populationSize = popSize;
    baseCfg.maxGenerations = maxGens;
    baseCfg.maxInitDepth = 4;
    baseCfg.maxTreeDepth = 8;
    baseCfg.lbfgsMaxIter = 40;
    baseCfg.useJIT = true;
    baseCfg.simdMode = SIMDMode::AUTO;
    baseCfg.enableFMA = true;
    baseCfg.targetCost = 1e-10;
    baseCfg.earlyStopPatience = 12;

    std::vector<DatasetSplit> datasets;
    try {
        if (!csvPath.empty()) {
            datasets.push_back(loadCSVDataset(csvPath, 0.8, seed));
        } else {
            datasets = buildFeynmanLikeSuite(nSamples, noiseRel, seed);
        }
    } catch (const std::exception& ex) {
        std::cerr << "[Erro] " << ex.what() << "\n";
        return 1;
    }

    std::cout << "=== HPSR Benchmark SRBench / Feynman ===\n"
              << "Pop=" << popSize << " | Gens=" << maxGens
              << " | Noise=" << noiseRel << " | Seed=" << seed << "\n\n";

    for (const auto& ds : datasets) {
        std::cout << "-------------------------------------------------------------------------------------------------------------\n"
                  << "Problema : " << ds.name
                  << " (nVars=" << ds.vars.size()
                  << ", train=" << ds.X_train.size()
                  << ", test=" << ds.X_test.size() << ")\n"
                  << "Alvo     : " << ds.groundTruth << "\n\n"
                  << std::left << std::setw(14) << "Backend"
                  << " | " << std::right << std::setw(10) << "Tempo(s)"
                  << " | " << std::setw(11) << "TrainMSE"
                  << " | " << std::setw(11) << "TestMSE"
                  << " | " << std::setw(8)  << "TestR2"
                  << " | " << std::setw(5)  << "Nos"
                  << " | " << std::left << "Expressao\n"
                  << "-------------------------------------------------------------------------------------------------------------\n";

        std::vector<RunSummary> runs;
        if (runAST) {
            runs.push_back(runSingleBackend(ds, ops, baseCfg, false, Precision::F64, false, "AST-F64"));
        }
        runs.push_back(runSingleBackend(ds, ops, baseCfg, true, Precision::F64, false, "JIT-F64"));
        runs.push_back(runSingleBackend(ds, ops, baseCfg, true, Precision::F64, true,  "JIT-Mixed"));

        for (const auto& r : runs) {
            std::cout << std::left << std::setw(14) << r.backendLabel
                      << " | " << std::right << std::fixed << std::setprecision(3) << std::setw(10) << r.wallSec
                      << " | " << std::scientific << std::setprecision(2) << std::setw(11) << r.trainMse
                      << " | " << std::setw(11) << r.testMse
                      << " | " << std::fixed << std::setprecision(4) << std::setw(8) << r.testR2
                      << " | " << std::setw(5) << r.nodes
                      << " | " << std::left << r.expr << '\n';
        }
        std::cout << '\n';
    }

    return 0;
}