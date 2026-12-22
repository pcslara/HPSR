#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "sr.h"

namespace {

// ============================================================================
//  ANSI TrueColor (24-bit) Palette
// ============================================================================
struct Theme {
    bool enabled = true;

    std::string c(const char* code) const { return enabled ? std::string(code) : ""; }

    std::string reset()   const { return c("\033[0m"); }
    std::string bold()    const { return c("\033[1m"); }
    std::string dim()     const { return c("\033[2m"); }
    std::string normal()  const { return c("\033[0m"); }
    std::string white()   const { return c("\033[97m"); }

    std::string forest()  const { return c("\033[38;2;19;122;86m"); }  // #137A56
    std::string emerald() const { return c("\033[38;2;30;168;112m"); } // #1EA870
    std::string leaf()    const { return c("\033[38;2;75;195;122m"); } // #4BC37A
    std::string gold()    const { return c("\033[38;2;247;198;84m"); } // #F7C654
    std::string ocean()   const { return c("\033[38;2;34;104;126m"); } // #22687E
};

bool isTerminalStdout() {
#if defined(__unix__) || defined(__APPLE__)
    return isatty(STDOUT_FILENO) != 0;
#else
    return true;
#endif
}

const char* optimizerName(OptimizerType opt) noexcept {
    switch (opt) {
        case OptimizerType::BFGS:          return "BFGS";
        case OptimizerType::NELDER_MEAD:   return "NM";
        case OptimizerType::MIXED_ISLANDS: return "MIXED(BFGS/NM/LBFGS)";
        case OptimizerType::LBFGS:
        default:                           return "L-BFGS";
    }
}

const char* optimizerShortTag(OptimizerType opt) noexcept {
    switch (opt) {
        case OptimizerType::BFGS:          return "BFGS";
        case OptimizerType::NELDER_MEAD:   return "NM";
        case OptimizerType::MIXED_ISLANDS: return "Mixed";
        case OptimizerType::LBFGS:
        default:                           return "L-BFGS";
    }
}

std::string repeatStr(const std::string& s, std::size_t n) {
    std::string out;
    out.reserve(s.size() * n);
    for (std::size_t i = 0; i < n; ++i) out += s;
    return out;
}

std::size_t visibleWidth(const std::string& s) {
    std::size_t w = 0;
    for (std::size_t i = 0; i < s.size(); ) {
        unsigned char ch = static_cast<unsigned char>(s[i]);
        if (ch == 0x1B && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && s[i] != 'm') ++i;
            if (i < s.size()) ++i;
            continue;
        }
        if ((ch & 0xC0) != 0x80) {
            ++w;
        }
        ++i;
    }
    return w;
}

std::string padRight(const std::string& s, std::size_t width) {
    std::size_t w = visibleWidth(s);
    if (w >= width) return s;
    return s + std::string(width - w, ' ');
}

std::string padLeft(const std::string& s, std::size_t width) {
    std::size_t w = visibleWidth(s);
    if (w >= width) return s;
    return std::string(width - w, ' ') + s;
}

std::string truncatePlain(const std::string& s, std::size_t maxCols) {
    if (maxCols == 0) return "";
    std::size_t cols = 0;
    for (unsigned char ch : s) {
        if ((ch & 0xC0) != 0x80) ++cols;
    }
    if (cols <= maxCols) return s;

    const bool withEllipsis = maxCols > 3;
    const std::size_t keepCols = withEllipsis ? (maxCols - 3) : maxCols;
    std::size_t curCols = 0;
    std::size_t cutByte = s.size();
    for (std::size_t i = 0; i < s.size(); ++i) {
        unsigned char ch = static_cast<unsigned char>(s[i]);
        if ((ch & 0xC0) != 0x80) {
            if (curCols == keepCols) {
                cutByte = i;
                break;
            }
            ++curCols;
        }
    }
    return withEllipsis ? (s.substr(0, cutByte) + "...") : s.substr(0, cutByte);
}

std::vector<std::string> wrapText(const std::string& text, std::size_t width) {
    std::vector<std::string> lines;
    if (text.empty()) {
        lines.push_back("");
        return lines;
    }
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t take = std::min(width, text.size() - pos);
        if (pos + take < text.size()) {
            std::size_t spacePos = text.rfind(' ', pos + take);
            if (spacePos != std::string::npos && spacePos > pos + width / 2) {
                take = spacePos - pos;
            }
        }
        lines.push_back(text.substr(pos, take));
        pos += take;
        while (pos < text.size() && text[pos] == ' ') ++pos;
    }
    return lines;
}

std::string formatIntWithCommas(std::uint64_t v) {
    std::string s = std::to_string(v);
    std::string out;
    int count = 0;
    for (auto it = s.rbegin(); it != s.rend(); ++it) {
        if (count > 0 && count % 3 == 0) out.push_back(',');
        out.push_back(*it);
        ++count;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::string formatRate(double val) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (val >= 1e9) oss << (val / 1e9) << " G/s";
    else if (val >= 1e6) oss << (val / 1e6) << " M/s";
    else if (val >= 1e3) oss << (val / 1e3) << " K/s";
    else oss << val << " /s";
    return oss.str();
}

std::string fmtSci(double v, int prec = 2) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmtFix(double v, int prec = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmtCompactFloat(double v) {
    if (v == 0.0) return "0";
    if (std::abs(v) >= 1e4 || std::abs(v) < 1e-2) {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(0) << v;
        return oss.str();
    }
    std::ostringstream oss;
    oss << std::defaultfloat << std::setprecision(3) << v;
    return oss.str();
}

std::string joinTokensCompact(const std::vector<std::string>& items, std::size_t maxChars) {
    if (items.empty()) return "none";
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += ",";
        out += items[i];
    }
    return truncatePlain(out, maxChars);
}

std::string defaultParetoPathFromCsv(const std::string& csvPath) {
    std::size_t slash = csvPath.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? csvPath : csvPath.substr(slash + 1);
    std::size_t dot = base.find_last_of('.');
    std::string stem = (dot == std::string::npos) ? base : base.substr(0, dot);
    if (stem.empty()) stem = "hpsr";
    return stem + "_pareto.csv";
}

std::string makeBar(double frac, int width, const Theme& t, const std::string& color) {
    frac = std::clamp(frac, 0.0, 1.0);
    int filled = static_cast<int>(std::round(frac * width));
    return color + repeatStr("█", filled) + t.dim() + repeatStr("░", width - filled) + t.reset();
}

std::string makeSparkline(const std::vector<double>& logMseHistory, std::size_t maxWidth, const Theme& t) {
    static const char* blocks[] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    if (logMseHistory.empty()) return t.dim() + repeatStr("·", maxWidth) + t.reset();

    std::size_t start = (logMseHistory.size() > maxWidth) ? (logMseHistory.size() - maxWidth) : 0;
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (std::size_t i = start; i < logMseHistory.size(); ++i) {
        if (std::isfinite(logMseHistory[i])) {
            lo = std::min(lo, logMseHistory[i]);
            hi = std::max(hi, logMseHistory[i]);
        }
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        return t.dim() + repeatStr("·", maxWidth) + t.reset();
    }
    double span = std::max(hi - lo, 1e-6);

    std::string out = t.leaf();
    for (std::size_t i = start; i < logMseHistory.size(); ++i) {
        double v = std::isfinite(logMseHistory[i]) ? logMseHistory[i] : hi;
        double norm = std::clamp((v - lo) / span, 0.0, 1.0);
        int idx = static_cast<int>(std::round(norm * 7.0));
        out += blocks[idx];
    }
    std::size_t drawn = logMseHistory.size() - start;
    if (drawn < maxWidth) {
        out += t.reset() + t.dim() + repeatStr("·", maxWidth - drawn);
    }
    out += t.reset();
    return out;
}

int countLeafs(const BaseNode* node) {
    if (!node) return 0;
    if (node->isLeafNode()) return 1;
    if (auto* bin = dynamic_cast<const BinaryNode*>(node)) {
        return countLeafs(bin->left) + countLeafs(bin->right);
    }
    if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
        return countLeafs(un->child);
    }
    return 0;
}

// ============================================================================
//  Dataset & Metrics
// ============================================================================
struct Dataset {
    std::string path;
    std::vector<std::string> vars;
    std::string targetName = "y";
    std::vector<std::vector<double>> X_train;
    std::vector<double> y_train;
    std::vector<std::vector<double>> X_test;
    std::vector<double> y_test;
    std::size_t totalRows = 0;
    double trainVarY = 0.0;
};

struct Metrics {
    double mse  = std::numeric_limits<double>::infinity();
    double rmse = std::numeric_limits<double>::infinity();
    double mae  = std::numeric_limits<double>::infinity();
    double r2   = -std::numeric_limits<double>::infinity();
};

struct CandidateResult {
    int runId = 0;
    int genFound = 0;
    int nodes = 0;
    int leafs = 0;
    int depth = 0;
    int nconstants = 0;
    double bic = std::numeric_limits<double>::infinity();
    double pysrScore = 0.0;
    double wallSec = 0.0;
    Metrics train;
    Metrics test;
    std::string expr;
};

struct AggregatedTiming {
    double totalWallSec = 0.0;
    double lbfgsWallSec = 0.0;
    double evalWallSec  = 0.0;
    double simpWallSec  = 0.0;
    double crossWallSec = 0.0;
    double sortWallSec  = 0.0;
    SRStats completedRunsStats;
};

std::vector<std::string> splitList(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : s) {
        if (ch == ',' || ch == ' ' || ch == ';' || ch == '\t') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(ch);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

std::vector<std::string> splitLineTokens(const std::string& raw, char delim) {
    std::vector<std::string> tokens;
    if (delim == '\0') {
        std::string cleaned = raw;
        for (char& ch : cleaned) {
            if (ch == ',' || ch == ';' || ch == '\t') ch = ' ';
        }
        std::istringstream iss(cleaned);
        std::string tok;
        while (iss >> tok) tokens.push_back(tok);
    } else {
        std::string cur;
        for (char ch : raw) {
            if (ch == delim) {
                tokens.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(ch);
            }
        }
        tokens.push_back(cur);
        for (auto& tok : tokens) {
            std::size_t b = tok.find_first_not_of(" \t\"'");
            std::size_t e = tok.find_last_not_of(" \t\"'");
            tok = (b == std::string::npos) ? "" : tok.substr(b, e - b + 1);
        }
    }
    return tokens;
}

bool tryParseDoubles(const std::vector<std::string>& tokens, std::vector<double>& out) {
    out.clear();
    out.reserve(tokens.size());
    for (const auto& t : tokens) {
        if (t.empty()) return false;
        char* endPtr = nullptr;
        double v = std::strtod(t.c_str(), &endPtr);
        if (endPtr == t.c_str() || *endPtr != '\0' || !std::isfinite(v)) {
            return false;
        }
        out.push_back(v);
    }
    return !out.empty();
}

Dataset loadCSV(const std::string& path,
                double trainRatio,
                int targetColIndex,
                const std::string& targetColName,
                char delimiter,
                unsigned int seed) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + path);
    }

    std::vector<std::vector<double>> rows;
    std::vector<std::string> headerCols;
    std::string line;
    bool firstNonEmpty = true;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::size_t firstChar = line.find_first_not_of(" \t\r\n");
        if (firstChar == std::string::npos || line[firstChar] == '#') continue;

        auto toks = splitLineTokens(line, delimiter);
        std::vector<double> nums;
        bool isNum = tryParseDoubles(toks, nums);

        if (firstNonEmpty) {
            firstNonEmpty = false;
            if (!isNum) {
                headerCols = toks;
                continue;
            }
        }

        if (!isNum || nums.size() < 2) continue;
        if (!rows.empty() && nums.size() != rows.front().size()) continue;
        rows.push_back(std::move(nums));
    }

    if (rows.size() < 4) {
        throw std::runtime_error("Insufficient dataset (< 4 valid rows) in: " + path);
    }

    const std::size_t nCols = rows.front().size();
    int tIdx = (targetColIndex < 0) ? static_cast<int>(nCols) - 1 : targetColIndex;

    if (!targetColName.empty() && headerCols.size() == nCols) {
        auto it = std::find(headerCols.begin(), headerCols.end(), targetColName);
        if (it == headerCols.end()) {
            throw std::runtime_error("Target column '" + targetColName + "' not found in header.");
        }
        tIdx = static_cast<int>(std::distance(headerCols.begin(), it));
    }

    if (tIdx < 0 || tIdx >= static_cast<int>(nCols)) {
        throw std::runtime_error("Target column index out of bounds: " + std::to_string(tIdx));
    }

    Dataset ds;
    ds.path = path;
    ds.totalRows = rows.size();

    if (headerCols.size() == nCols) {
        ds.targetName = headerCols[tIdx];
        for (std::size_t j = 0; j < nCols; ++j) {
            if (static_cast<int>(j) != tIdx) ds.vars.push_back(headerCols[j]);
        }
    } else {
        ds.targetName = "y";
        std::size_t featIdx = 0;
        for (std::size_t j = 0; j < nCols; ++j) {
            if (static_cast<int>(j) != tIdx) ds.vars.push_back("x" + std::to_string(featIdx++));
        }
    }

    std::vector<std::size_t> indices(rows.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);

    std::size_t nTrain = rows.size();
    if (trainRatio < 0.9999) {
        nTrain = std::clamp<std::size_t>(
            static_cast<std::size_t>(static_cast<double>(rows.size()) * trainRatio),
            1, rows.size() - 1);
    }

    ds.X_train.reserve(nTrain);
    ds.y_train.reserve(nTrain);
    ds.X_test.reserve(rows.size() - nTrain);
    ds.y_test.reserve(rows.size() - nTrain);

    for (std::size_t k = 0; k < rows.size(); ++k) {
        const auto& r = rows[indices[k]];
        std::vector<double> xRow;
        xRow.reserve(nCols - 1);
        for (std::size_t j = 0; j < nCols; ++j) {
            if (static_cast<int>(j) != tIdx) xRow.push_back(r[j]);
        }
        double yVal = r[tIdx];
        if (k < nTrain) {
            ds.X_train.push_back(std::move(xRow));
            ds.y_train.push_back(yVal);
        } else {
            ds.X_test.push_back(std::move(xRow));
            ds.y_test.push_back(yVal);
        }
    }

    double meanY = std::accumulate(ds.y_train.begin(), ds.y_train.end(), 0.0) /
                   static_cast<double>(ds.y_train.size());
    double varSum = 0.0;
    for (double v : ds.y_train) {
        double d = v - meanY;
        varSum += d * d;
    }
    ds.trainVarY = varSum / static_cast<double>(ds.y_train.size());

    return ds;
}

Metrics evaluateMetrics(const BaseNode* ast,
                        const std::vector<std::vector<double>>& X,
                        const std::vector<double>& y) {
    Metrics m;
    if (!ast || X.empty() || X.size() != y.size()) return m;

    double meanY = 0.0;
    std::size_t nValid = 0;
    for (double v : y) {
        if (std::isfinite(v)) { meanY += v; ++nValid; }
    }
    if (nValid == 0) return m;
    meanY /= static_cast<double>(nValid);

    double sse = 0.0, sae = 0.0, sst = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < X.size(); ++i) {
        double pred = ast->avail(X[i]);
        if (!std::isfinite(pred) || !std::isfinite(y[i])) continue;
        double err = pred - y[i];
        sse += err * err;
        sae += std::abs(err);
        double dy = y[i] - meanY;
        sst += dy * dy;
        ++count;
    }

    if (count == 0) return m;
    m.mse = sse / static_cast<double>(count);
    m.rmse = std::sqrt(m.mse);
    m.mae = sae / static_cast<double>(count);
    if (sst > 0.0 && std::isfinite(sse)) {
        m.r2 = 1.0 - (sse / sst);
    }
    return m;
}

SRStats addStats(const SRStats& a, const SRStats& b) {
    SRStats s = a;
    s.generationsRun         += b.generationsRun;
    s.totalSec               += b.totalSec;
    s.simpSec                += b.simpSec;
    s.optSec                 += b.optSec;
    s.fitSec                 += b.fitSec;
    s.sortSec                += b.sortSec;
    s.crossSec               += b.crossSec;
    s.migrateSec             += b.migrateSec;
    s.jitCompileThreadSec    += b.jitCompileThreadSec;
    s.kernelEvalThreadSec    += b.kernelEvalThreadSec;
    s.jitCompilations        += b.jitCompilations;
    s.kernelEvaluations      += b.kernelEvaluations;
    s.lbfgsCalls             += b.lbfgsCalls;
    s.migrations             += b.migrations;
    s.islandResets           += b.islandResets;
    s.agedOutCount           += b.agedOutCount;
    s.lbfgsInitScreenSec     += b.lbfgsInitScreenSec;
    s.lbfgsSortPrepSec       += b.lbfgsSortPrepSec;
    s.lbfgsProbeSec          += b.lbfgsProbeSec;
    s.lbfgsFullSec           += b.lbfgsFullSec;
    s.lbfgsPostApplySec      += b.lbfgsPostApplySec;
    s.lbfgsSkippedNoConst    += b.lbfgsSkippedNoConst;
    s.lbfgsSkippedBadFactor  += b.lbfgsSkippedBadFactor;
    s.lbfgsEnteredCandidates += b.lbfgsEnteredCandidates;
    s.lbfgsTopKDirectFull    += b.lbfgsTopKDirectFull;
    s.lbfgsProbeRuns         += b.lbfgsProbeRuns;
    s.lbfgsProbePromoted     += b.lbfgsProbePromoted;
    s.lbfgsProbeRejected     += b.lbfgsProbeRejected;
    s.lbfgsFullRuns          += b.lbfgsFullRuns;
    s.cacheHits              += b.cacheHits;
    s.cacheMisses            += b.cacheMisses;
    s.cacheSkipped           += b.cacheSkipped;
    return s;
}

// ============================================================================
//  CLI Options (HPSR + PySR Aliases)
// ============================================================================
struct CLIOptions {
    std::string csvPath;
    std::string outputCsvPath;
    bool autoSavePareto = true;
    double trainRatio = 0.8;
    int targetColIndex = -1;
    std::string targetColName;
    char delimiter = '\0';
    unsigned int seed = 2026;
    int threads = 0;
    int restarts = 1;
    bool noColor = false;
    bool quiet = false;
    bool showEngineLogs = false;

    std::vector<std::string> binaryOps = {"+", "-", "*", "/", "^"};
    std::vector<std::string> unaryOps  = {
        "neg", "abs", "square", "cube", "sqrt", "inv", "relu",
        "exp", "log", "sin", "cos", "tanh", "erf"
    };

    SRConfig sr;

    CLIOptions() {
        sr.useJIT = true;
        sr.simdMode = SIMDMode::AUTO;
        sr.precision = Precision::F64;
        sr.mixedPrecision = false;
        sr.enableFMA = true;
        sr.verbose = false;
    }
};

std::size_t detectBoxWidth() {
#if defined(__unix__) || defined(__APPLE__)
    struct winsize w{};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col > 60) {
        return std::clamp<std::size_t>(static_cast<std::size_t>(w.ws_col) - 4, 94, 180);
    }
#endif
    return 128;
}

static std::size_t kBoxWidth = 128;

void printHelp(const Theme& t) {
    std::cout << "\n"
              << t.emerald() << t.bold() << "  HPSR — HIGH PERFORMANCE SYMBOLIC REGRESSION" << t.reset()
              << t.forest() << "  " << repeatStr("━", kBoxWidth) << "\n" << t.reset()
              << t.bold() << t.white() << "\nUSAGE:\n" << t.reset()
              << "  hpsr <dataset.csv> [options]\n"
              << "  hpsr --csv <dataset.csv> [options]\n\n"
              << t.gold() << t.bold() << "INPUT & OUTPUT (PySR-Compatible Pareto Archive):\n" << t.reset()
              << "  --csv <path>                            Input CSV/TSV/whitespace file\n"
              << "  --target <name|index>                   Target column (default: last column)\n"
              << "  --delimiter <char>                      Explicit delimiter (default: auto)\n"
              << "  --train-ratio <0..1>                    Train split ratio (default: 0.80; 1.0 = no test split)\n"
              << "  --seed <int>                            Random seed for dataset split (default: 2026)\n"
              << "  --output-csv, --equation-file <path>    Pareto CSV path (default: <dataset>_pareto.csv)\n"
              << "  --no-save                               Disable automatic Pareto CSV saving\n\n"
              << t.leaf() << t.bold() << "OPERATORS (PySR-Compatible):\n" << t.reset()
              << "  --binary-operators <list>               e.g. \"+,-,*,/,^\" (default: all 5)\n"
              << "  --unary-operators <list>                e.g. \"sin,cos,exp,log,sqrt,square\" (default: all 12)\n"
              << "  --ops <list>                            Set all operators in a single list\n\n"
              << t.emerald() << t.bold() << "EVOLUTIONARY ENGINE, AGING & ISLANDS:\n" << t.reset()
              << "  --pop, --population-size <N>            Population size per island (default: 120)\n"
              << "  --gens, --niterations <N>               Max generations (default: 250)\n"
              << "  --islands, --populations <N>            Number of islands with Pareto migration (default: 9)\n"
              << "  --migration-interval <N>                Migrate elites/Pareto every N generations (default: 10)\n"
              << "  --migration-count <N>                   Number of migrants per island (default: 3)\n"
              << "  --island-reset-patience <N>             Reset stagnant island after N gens (default: 45, 0=off)\n"
              << "  --max-age <N>                           Retire elites older than N generations (default: 30, 0=off)\n"
              << "  --age-tournament / --no-age-tournament  Use AFPO (fitness, age) Pareto tournament (default: on)\n"
              << "  --restarts <N>                          Independent full restarts (default: 1)\n"
              << "  --elitism <N>                           Elitism count per island (default: 3)\n"
              << "  --tournament <N>                        Tournament size (default: 3)\n"
              << "  --min-init-depth <N>                    Min initial tree depth (default: 1)\n"
              << "  --max-init-depth <N>                    Max initial tree depth (default: 4)\n"
              << "  --max-depth, --maxdepth <N>             Max tree depth (default: 8)\n"
              << "  --mutation-rate <f>                     Mutation rate (default: 0.25)\n"
              << "  --hoist-prob <f>                        Hoist mutation probability (default: 0.25)\n"
              << "  --insert-prob <f>                       Insert/wrap mutation probability (default: 0.25)\n"
              << "  --subtree-prob <f>                      Subtree mutation probability (default: 0.25)\n"
              << "  --immigrant-rate <f>                    Immigrant fraction per generation (default: 0.10)\n"
              << "  --allow-nested-transcendentals          Allow nested sin/cos/tanh/erf or exp/log (default: forbidden)\n"
              << "  --forbid-nested-transcendentals         Forbid nested sin/cos/tanh/erf or exp/log (default)\n"
              << "  --parsimony <f>                         BIC complexity penalty weight (default: 2.0)\n"
              << "  --target-cost <f>                       Early-stop target MSE (default: 1e-8)\n"
              << "  --patience <N>                          Global early stop after N gens without BIC gain (default: 0)\n\n"
              << t.gold() << t.bold() << "CONSTANT OPTIMIZATION & SKELETON CACHE:\n" << t.reset()
              << "  --optimizer <mode>                      lbfgs | bfgs | nelder-mead | mixed (default: mixed)\n"
              << "  --lbfgs-iter <N>                        Max optimizer iterations per candidate (default: 40)\n"
              << "  --lbfgs-history <N>                     L-BFGS curvature history size (default: 10)\n"
              << "  --lbfgs-probe <N>                       Initial probe iterations (default: 12)\n"
              << "  --lbfgs-topk <N>                        Top-K candidates per island going direct to Full (default: 16)\n"
              << "  --lbfgs-skip-factor <f>                 Skip factor threshold vs island best MSE (default: 1e4)\n"
              << "  --lbfgs-improve-ratio <f>               Min probe reduction ratio for promotion (default: 0.25)\n"
              << "  --bfgs-max-dim <int>                    Max constants for dense BFGS before L-BFGS fallback (default: 16)\n"
              << "  --skeleton-cache / --no-skeleton-cache  Enable/disable canonical skeleton cache (default: on)\n"
              << "  --cache-attempts <N>                    Full runs before reusing skeleton per optimizer (default: 3)\n"
              << "  --cache-max-nodes <N>                   Max AST nodes eligible for cache (default: 28)\n"
              << "  --cache-max-consts <N>                  Max constants eligible for cache (default: 16)\n"
              << "  --cache-max-entries <N>                 Global max cached skeletons across shards (default: 65536)\n\n"
              << t.leaf() << t.bold() << "HARDWARE, JIT & PRECISION:\n" << t.reset()
              << "  --jit / --no-jit                        Enable or disable JIT compilation (default: --jit)\n"
              << "  --precision <f64|f32|mixed>             Evaluation precision (default: f64)\n"
              << "  --fma / --no-fma                        Enable or disable FMA instructions (default: --fma)\n"
              << "  --threads, --procs <N>                  OpenMP thread count (default: auto)\n\n"
              << t.ocean() << t.bold() << "DISPLAY:\n" << t.reset()
              << "  --engine-verbose                        Show internal SymbolicRegression logs (disables TUI)\n"
              << "  --no-color                              Disable ANSI colors\n"
              << "  --quiet                                 Minimal output (champion equation only)\n"
              << "  -h, --help                              Show this help message\n\n";
}

bool parseArgs(int argc, char** argv, CLIOptions& opt, bool& showHelp) {
    bool customOpsUnified = false;
    std::vector<std::string> unifiedOps;

    auto requireVal = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for option: " + flag);
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            showHelp = true;
            return true;
        } else if (a == "--csv") {
            opt.csvPath = requireVal(i, a);
        } else if (a == "--output-csv" || a == "--equation-file") {
            opt.outputCsvPath = requireVal(i, a);
            opt.autoSavePareto = true;
        } else if (a == "--no-save") {
            opt.autoSavePareto = false;
        } else if (a == "--target") {
            std::string val = requireVal(i, a);
            char* endPtr = nullptr;
            long idx = std::strtol(val.c_str(), &endPtr, 10);
            if (endPtr != val.c_str() && *endPtr == '\0') opt.targetColIndex = static_cast<int>(idx);
            else opt.targetColName = val;
        } else if (a == "--delimiter") {
            std::string d = requireVal(i, a);
            opt.delimiter = d.empty() ? '\0' : d[0];
        } else if (a == "--train-ratio") {
            opt.trainRatio = std::clamp(std::stod(requireVal(i, a)), 0.1, 1.0);
        } else if (a == "--seed") {
            opt.seed = static_cast<unsigned int>(std::stoul(requireVal(i, a)));
        } else if (a == "--binary-operators") {
            opt.binaryOps = splitList(requireVal(i, a));
        } else if (a == "--unary-operators") {
            opt.unaryOps = splitList(requireVal(i, a));
        } else if (a == "--ops") {
            customOpsUnified = true;
            unifiedOps = splitList(requireVal(i, a));
        } else if (a == "--pop" || a == "--population-size") {
            opt.sr.populationSize = std::max(4, std::stoi(requireVal(i, a)));
        } else if (a == "--gens" || a == "--niterations") {
            opt.sr.maxGenerations = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--islands" || a == "--populations") {
            opt.sr.numIslands = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--migration-interval") {
            opt.sr.migrationInterval = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--migration-count") {
            opt.sr.migrationCount = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--restarts") {
            opt.restarts = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--elitism") {
            opt.sr.elitismCount = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--tournament") {
            opt.sr.tournamentSize = std::max(2, std::stoi(requireVal(i, a)));
        } else if (a == "--min-init-depth") {
            opt.sr.minInitDepth = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--max-init-depth") {
            opt.sr.maxInitDepth = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--max-depth" || a == "--maxdepth") {
            opt.sr.maxTreeDepth = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--mutation-rate") {
            opt.sr.mutationRate = std::clamp(std::stod(requireVal(i, a)), 0.0, 1.0);
        } else if (a == "--hoist-prob") {
            opt.sr.hoistMutationProb = std::clamp(std::stod(requireVal(i, a)), 0.0, 1.0);
        } else if (a == "--insert-prob") {
            opt.sr.insertMutationProb = std::clamp(std::stod(requireVal(i, a)), 0.0, 1.0);
        } else if (a == "--subtree-prob") {
            opt.sr.subtreeMutationProb = std::clamp(std::stod(requireVal(i, a)), 0.0, 1.0);
        } else if (a == "--immigrant-rate") {
            opt.sr.immigrantRate = std::clamp(std::stod(requireVal(i, a)), 0.0, 1.0);
        } else if (a == "--parsimony") {
            opt.sr.parsimonyWeight = std::max(0.0, std::stod(requireVal(i, a)));
        } else if (a == "--target-cost") {
            opt.sr.targetCost = std::max(0.0, std::stod(requireVal(i, a)));
        } else if (a == "--patience") {
            opt.sr.earlyStopPatience = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--lbfgs-iter") {
            opt.sr.lbfgsMaxIter = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--lbfgs-history") {
            opt.sr.lbfgsHistory = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--lbfgs-probe") {
            opt.sr.lbfgsProbeIter = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--lbfgs-topk") {
            opt.sr.lbfgsTopK = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--lbfgs-skip-factor") {
            opt.sr.lbfgsSkipFactor = std::max(1.0, std::stod(requireVal(i, a)));
        } else if (a == "--lbfgs-improve-ratio") {
            opt.sr.lbfgsImproveRatio = std::clamp(std::stod(requireVal(i, a)), 0.0, 1.0);
        } else if (a == "--island-reset-patience") {
            opt.sr.islandResetPatience = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--max-age") {
            opt.sr.maxIndividualAge = std::max(0, std::stoi(requireVal(i, a)));
        } else if (a == "--age-tournament") {
            opt.sr.ageFitnessTournament = true;
        } else if (a == "--no-age-tournament") {
            opt.sr.ageFitnessTournament = false;
        } else if (a == "--allow-nested-transcendentals") {
            opt.sr.forbidNestedTranscendentals = false;
        } else if (a == "--forbid-nested-transcendentals") {
            opt.sr.forbidNestedTranscendentals = true;
        } else if (a == "--skeleton-cache") {
            opt.sr.enableSkeletonCache = true;
        } else if (a == "--no-skeleton-cache") {
            opt.sr.enableSkeletonCache = false;
        } else if (a == "--cache-attempts") {
            opt.sr.cacheMaxAttempts = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--cache-max-nodes") {
            opt.sr.cacheMaxNodes = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--cache-max-consts") {
            opt.sr.cacheMaxConsts = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--cache-max-entries") {
            opt.sr.cacheMaxEntries =
                static_cast<std::size_t>(std::max<long long>(1, std::stoll(requireVal(i, a))));
        } else if (a == "--optimizer") {
            std::string mode = requireVal(i, a);
            std::transform(mode.begin(), mode.end(), mode.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (mode == "lbfgs" || mode == "l-bfgs") {
                opt.sr.optimizer = OptimizerType::LBFGS;
            } else if (mode == "bfgs") {
                opt.sr.optimizer = OptimizerType::BFGS;
            } else if (mode == "nelder-mead" || mode == "nelder_mead" || mode == "nm") {
                opt.sr.optimizer = OptimizerType::NELDER_MEAD;
            } else if (mode == "mixed" || mode == "heterogeneous" || mode == "mixed-islands") {
                opt.sr.optimizer = OptimizerType::MIXED_ISLANDS;
            } else {
                throw std::runtime_error("Invalid optimizer: " + mode +
                                         " (use lbfgs, bfgs, nelder-mead, or mixed)");
            }
        } else if (a == "--bfgs-max-dim") {
            opt.sr.bfgsMaxDim = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--jit") {
            opt.sr.useJIT = true;
        } else if (a == "--no-jit") {
            opt.sr.useJIT = false;
        } else if (a == "--precision") {
            std::string p = requireVal(i, a);
            if (p == "f64" || p == "F64" || p == "double") {
                opt.sr.precision = Precision::F64;
                opt.sr.mixedPrecision = false;
            } else if (p == "f32" || p == "F32" || p == "float") {
                opt.sr.precision = Precision::F32;
                opt.sr.mixedPrecision = false;
            } else if (p == "mixed" || p == "MIXED") {
                opt.sr.precision = Precision::F64;
                opt.sr.mixedPrecision = true;
            } else {
                throw std::runtime_error("Invalid precision: " + p + " (use f64, f32, or mixed)");
            }
        } else if (a == "--fma") {
            opt.sr.enableFMA = true;
        } else if (a == "--no-fma") {
            opt.sr.enableFMA = false;
        } else if (a == "--threads" || a == "--procs") {
            opt.threads = std::max(1, std::stoi(requireVal(i, a)));
        } else if (a == "--engine-verbose") {
            opt.showEngineLogs = true;
            opt.sr.verbose = true;
        } else if (a == "--no-color") {
            opt.noColor = true;
        } else if (a == "--quiet") {
            opt.quiet = true;
        } else if (!a.empty() && a[0] != '-' && opt.csvPath.empty()) {
            opt.csvPath = a;
        } else {
            throw std::runtime_error("Unknown option: " + a);
        }
    }

    if (customOpsUnified) {
        opt.binaryOps = unifiedOps;
        opt.unaryOps.clear();
    }

    if (opt.autoSavePareto && opt.outputCsvPath.empty() && !opt.csvPath.empty()) {
        opt.outputCsvPath = defaultParetoPathFromCsv(opt.csvPath);
    }

    return !opt.csvPath.empty();
}

// ============================================================================
//  PySR-Compatible Pareto Archive Exporter (Atomic Write)
// ============================================================================
std::string escapeCsvField(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char ch : s) {
        if (ch == '"') out += "\"\"";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

void exportParetoCSV(const std::string& path,
                     const std::vector<CandidateResult>& pareto,
                     bool hasTest) {
    if (path.empty()) return;
    const std::string tmpPath = path + ".tmp";
    std::ofstream out(tmpPath);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to write CSV to: " + path);
    }

    out << "Complexity,Loss,Score,Equation,BIC,Train_R2,Test_Loss,Test_R2,Depth,Constants,Run,Gen,Time_s\n";
    for (const auto& c : pareto) {
        out << c.nodes << ","
            << std::scientific << std::setprecision(10) << c.train.mse << ","
            << std::fixed << std::setprecision(6) << c.pysrScore << ","
            << escapeCsvField(c.expr) << ","
            << std::fixed << std::setprecision(4) << c.bic << ","
            << std::fixed << std::setprecision(6) << c.train.r2 << ",";
        if (hasTest && std::isfinite(c.test.mse)) {
            out << std::scientific << std::setprecision(10) << c.test.mse << ","
                << std::fixed << std::setprecision(6) << c.test.r2 << ",";
        } else {
            out << ",,";
        }
        out << c.depth << ","
            << c.nconstants << ","
            << c.runId << ","
            << c.genFound << ","
            << std::fixed << std::setprecision(3) << c.wallSec << "\n";
    }
    out.flush();
    const bool writeOk = out.good();
    out.close();
    if (!writeOk || out.fail()) {
        std::remove(tmpPath.c_str());
        throw std::runtime_error("Failed while writing Pareto CSV: " + path);
    }
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        throw std::runtime_error("Failed to finalize Pareto CSV: " + path);
    }
}

// ============================================================================
//  Full-Screen Live Dashboard Renderer
// ============================================================================
struct LiveState {
    int currentRun = 1;
    int totalRuns = 1;
    int currentGen = 0;
    int maxGen = 1;
    double elapsedTotalSec = 0.0;
    bool finished = false;
    std::vector<double> logMseHistory;
    CandidateResult globalBest;
    bool hasGlobalBest = false;
    std::vector<CandidateResult> pareto;
    AggregatedTiming timing;
    SRStats liveStats;
};

void renderDashboard(const Theme& t,
                     const Dataset& ds,
                     const CLIOptions& opt,
                     int activeThreads,
                     bool hasTest,
                     const LiveState& st,
                     bool useFullScreen) {
    std::ostringstream out;
    const std::string clrEOL = useFullScreen ? "\033[K" : "";
    const std::size_t innerW = kBoxWidth - 2;

    if (useFullScreen) {
        out << "\033[H";
    }

    // 1. Compact Header Banner
    std::string prec = opt.sr.mixedPrecision ? "MIXED(F32->F64)"
                     : (opt.sr.precision == Precision::F32 ? "FP32" : "FP64");
    std::string backend = (opt.sr.useJIT ? "JIT+SIMD" : "AST") + std::string(opt.sr.enableFMA ? "+FMA" : "");
    std::string statusBadge = st.finished
        ? (t.leaf() + t.bold() + "[ COMPLETED ]" + t.reset())
        : (t.gold() + t.bold() + "[ EVOLVING  ]" + t.reset());

    out << "  " << t.emerald() << t.bold() << "HPSR" << t.reset()
        << t.white() << " HIGH PERFORMANCE SYMBOLIC REGRESSION  " << t.reset()
        << statusBadge << "  "
        << t.ocean() << backend << " · " << prec << " · " << activeThreads << "T" << t.reset() << clrEOL << "\n"
        << "  " << t.forest() << repeatStr("━", kBoxWidth) << t.reset() << clrEOL << "\n";

    // 2. Compact Parameter Strip (3 Fixed-Width Lines)
    int splitTrainPct = static_cast<int>(std::round(opt.trainRatio * 100.0));
    std::string splitTag = hasTest
        ? (std::to_string(splitTrainPct) + "/" + std::to_string(100 - splitTrainPct))
        : "100/0";
    std::string dsShort = ds.path.size() > 16 ? "..." + ds.path.substr(ds.path.size() - 13) : ds.path;

    std::ostringstream pLine1;
    pLine1 << "Data: " << dsShort
           << " (" << ds.totalRows << "x" << ds.vars.size() << ", " << splitTag << ", seed=" << opt.seed << ")"
           << " │ Pop: " << opt.sr.populationSize << "x" << opt.sr.numIslands << "isl"
           << " │ Gens: " << (opt.restarts > 1 ? (std::to_string(opt.restarts) + "x") : "") << opt.sr.maxGenerations
           << " (pat=" << (opt.sr.earlyStopPatience > 0 ? std::to_string(opt.sr.earlyStopPatience) : "off") << ")"
           << " │ Mig: " << opt.sr.migrationCount << "/" << opt.sr.migrationInterval << "g"
           << " │ Rst: " << (opt.sr.islandResetPatience > 0 ? (std::to_string(opt.sr.islandResetPatience) + "g") : "off")
           << " │ Age: " << (opt.sr.maxIndividualAge > 0 ? (std::to_string(opt.sr.maxIndividualAge) + "g") : "off")
           << (opt.sr.ageFitnessTournament ? "(AFPO)" : "(Std)");
    out << "  " << t.normal() << truncatePlain(pLine1.str(), kBoxWidth) << t.reset() << clrEOL << "\n";

    std::ostringstream pLine2;
    pLine2 << "Opt: " << optimizerShortTag(opt.sr.optimizer) << " " << opt.sr.lbfgsMaxIter << "it"
           << " (probe=" << opt.sr.lbfgsProbeIter << "@" << fmtCompactFloat(opt.sr.lbfgsImproveRatio * 100.0) << "%"
           << ", topK=" << opt.sr.lbfgsTopK;
    if (opt.sr.optimizer == OptimizerType::LBFGS || opt.sr.optimizer == OptimizerType::MIXED_ISLANDS) {
        pLine2 << ", hist=" << opt.sr.lbfgsHistory;
    }
    if (opt.sr.optimizer == OptimizerType::BFGS || opt.sr.optimizer == OptimizerType::MIXED_ISLANDS) {
        pLine2 << ", bfgsD<=" << opt.sr.bfgsMaxDim;
    }
    pLine2 << ", skip=" << fmtCompactFloat(opt.sr.lbfgsSkipFactor) << ")"
           << " │ Pars: " << fmtFix(opt.sr.parsimonyWeight, 1)
           << " │ Target: " << fmtCompactFloat(opt.sr.targetCost)
           << " │ Cache: ";
    if (opt.sr.enableSkeletonCache) {
        pLine2 << "on(k=" << opt.sr.cacheMaxAttempts
               << ",<=" << opt.sr.cacheMaxNodes << "n"
               << ",<=" << opt.sr.cacheMaxConsts << "c)";
    } else {
        pLine2 << "off";
    }
    out << "  " << t.ocean() << truncatePlain(pLine2.str(), kBoxWidth) << t.reset() << clrEOL << "\n";

    std::string opsStr = "[" + joinTokensCompact(opt.binaryOps, 24) + "] + [" + joinTokensCompact(opt.unaryOps, 34) + "]";
    std::ostringstream pLine3;
    pLine3 << "Tree: D=" << opt.sr.minInitDepth << ".." << opt.sr.maxInitDepth << "/" << opt.sr.maxTreeDepth
           << " (elit=" << opt.sr.elitismCount << ", tourn=" << opt.sr.tournamentSize << ")"
           << " │ Mut: " << fmtFix(opt.sr.mutationRate, 2)
           << " (h=" << fmtFix(opt.sr.hoistMutationProb, 2)
           << ", i=" << fmtFix(opt.sr.insertMutationProb, 2)
           << ", s=" << fmtFix(opt.sr.subtreeMutationProb, 2)
           << ", imm=" << fmtFix(opt.sr.immigrantRate, 2) << ")"
           << " │ NestedTrig: " << (opt.sr.forbidNestedTranscendentals ? "off" : "on")
           << " │ Ops: " << opsStr;
    out << "  " << t.dim() << truncatePlain(pLine3.str(), kBoxWidth) << t.reset() << clrEOL << "\n";

    // 3. Progress Bar Strip
    int totalGensPlanned = std::max(1, st.totalRuns * st.maxGen);
    int totalGensDone = (st.currentRun - 1) * st.maxGen + st.currentGen;
    double progFrac = st.finished ? 1.0 : std::clamp(static_cast<double>(totalGensDone) / totalGensPlanned, 0.0, 1.0);
    double gensPerSec = (st.elapsedTotalSec > 1e-6) ? (static_cast<double>(totalGensDone) / st.elapsedTotalSec) : 0.0;
    double etaSec = (gensPerSec > 1e-6 && !st.finished) ? ((totalGensPlanned - totalGensDone) / gensPerSec) : 0.0;

    out << "  " << t.normal() << "Progress " << makeBar(progFrac, 30, t, st.finished ? t.leaf() : t.emerald()) << " "
        << t.white() << padLeft(fmtFix(progFrac * 100.0, 1) + "%", 6);
    if (st.totalRuns > 1) {
        out << t.normal() << " │ Run " << t.white() << st.currentRun << "/" << st.totalRuns;
    }
    out << t.normal() << " │ Gen " << t.white() << padLeft(std::to_string(st.currentGen), 3) << "/" << st.maxGen
        << t.normal() << " │ " << t.gold() << fmtFix(st.elapsedTotalSec, 1) << "s"
        << t.normal() << " (ETA " << fmtFix(etaSec, 1) << "s)";
    if (!opt.outputCsvPath.empty()) {
        std::string paretoShort = opt.outputCsvPath.size() > 24
            ? "..." + opt.outputCsvPath.substr(opt.outputCsvPath.size() - 21)
            : opt.outputCsvPath;
        out << t.normal() << " │ Pareto: " << t.leaf() << paretoShort;
    }
    out << t.reset() << clrEOL << "\n";

    // 4. Best Expression Box (Live)
    const std::string champTitle = st.finished ? " * FINAL BEST EXPRESSION " : " * LIVE BEST EXPRESSION ";
    out << "  " << t.gold() << "╔═[" << t.bold() << t.white() << champTitle << t.reset()
        << t.gold() << "]" << repeatStr("═", innerW - 3 - champTitle.size()) << "╗" << t.reset() << clrEOL << "\n";

    auto boxLine = [&](const std::string& s) {
        out << "  " << t.gold() << "║ " << t.reset() << padRight(s, innerW - 2)
            << t.gold() << " ║" << t.reset() << clrEOL << "\n";
    };

    if (st.hasGlobalBest) {
        std::string fullEq = ds.targetName + " = " + st.globalBest.expr;
        auto wrapped = wrapText(fullEq, innerW - 2);
        std::size_t maxEqLines = st.finished ? wrapped.size() : std::min<std::size_t>(wrapped.size(), 3);
        for (std::size_t i = 0; i < maxEqLines; ++i) {
            std::string l = wrapped[i];
            if (!st.finished && i == maxEqLines - 1 && wrapped.size() > maxEqLines) {
                l = truncatePlain(l, innerW - 2);
            }
            boxLine(t.leaf() + t.bold() + l + t.reset());
        }

        out << "  " << t.gold() << "╠" << repeatStr("═", innerW) << "╣" << t.reset() << clrEOL << "\n";

        std::string trainLine =
            t.white() + "Train MSE: " + t.gold() + padRight(fmtSci(st.globalBest.train.mse, 3), 10) +
            t.white() + " │ RMSE: " + padRight(fmtSci(std::sqrt(std::max(0.0, st.globalBest.train.mse)), 3), 10) +
            " │ R2: " + t.leaf() + padRight(fmtFix(st.globalBest.train.r2, 5), 8) +
            t.normal() + " │ N:" + t.white() + padLeft(std::to_string(st.globalBest.nodes), 2) +
            t.normal() + " D:" + t.white() + std::to_string(st.globalBest.depth) +
            t.normal() + " C:" + t.white() + std::to_string(st.globalBest.nconstants) + t.reset();
        boxLine(trainLine);

        if (hasTest && std::isfinite(st.globalBest.test.mse)) {
            std::string testLine =
                t.ocean() + "Test  MSE: " + padRight(fmtSci(st.globalBest.test.mse, 3), 10) +
                " │ RMSE: " + padRight(fmtSci(st.globalBest.test.rmse, 3), 10) +
                " │ R2: " + padRight(fmtFix(st.globalBest.test.r2, 5), 8) +
                t.normal() + " │ Time: " + t.gold() + fmtFix(st.globalBest.wallSec, 2) + " s" + t.reset();
            boxLine(testLine);
        }
    } else {
        boxLine(t.dim() + "Initializing islands & compiling JIT kernels..." + t.reset());
    }

    std::string sparkLine =
        t.normal() + "log10(MSE) Trend: " + makeSparkline(st.logMseHistory, 56, t) +
        t.normal() + "  (" + t.emerald() + fmtFix(gensPerSec, 2) + " gen/s" + t.normal() + ")" + t.reset();
    boxLine(sparkLine);

    out << "  " << t.gold() << "╚" << repeatStr("═", innerW) << "╝" << t.reset() << clrEOL << "\n";

    // 5. Live Pareto Front
    out << "  " << t.gold() << t.bold() << "▸ LIVE PARETO FRONT (NON-DOMINATED ARCHIVE)" << t.reset() << clrEOL << "\n"
        << "  " << t.forest() << repeatStr("─", kBoxWidth) << t.reset() << clrEOL << "\n";

    std::string paretoHdr =
        "  " + padLeft("Nodes", 5) + " │ " +
        padLeft("Score", 7) + " │ " +
        padLeft("Train MSE", 10) + " │ " + padLeft("Train R2", 8);
    if (hasTest) paretoHdr += " │ " + padLeft("Test R2", 8);
    paretoHdr += " │ Expression";
    out << t.bold() << t.white() << paretoHdr << t.reset() << clrEOL << "\n";

    const std::size_t fixedCols = hasTest ? 53 : 42;
    const std::size_t exprWidth = (kBoxWidth > fixedCols) ? (kBoxWidth - fixedCols) : 40;

    std::size_t maxParetoRows = st.finished ? st.pareto.size() : std::min<std::size_t>(st.pareto.size(), 8);
    std::size_t startPareto = (st.pareto.size() > maxParetoRows) ? (st.pareto.size() - maxParetoRows) : 0;
    if (st.pareto.empty()) {
        out << "  " << t.dim() << "(waiting for first generation...)" << t.reset() << clrEOL << "\n";
    } else {
        for (std::size_t i = startPareto; i < st.pareto.size(); ++i) {
            const auto& c = st.pareto[i];
            std::string scoreStr = (i == 0) ? "  0.000" : fmtFix(c.pysrScore, 3);
            out << "  " << t.gold() << padLeft(std::to_string(c.nodes), 5) << t.reset()
                << " │ " << t.emerald() << padLeft(scoreStr, 7) << t.reset()
                << " │ " << t.white() << padLeft(fmtSci(c.train.mse, 2), 10)
                << " │ " << t.leaf() << padLeft(fmtFix(c.train.r2, 5), 8) << t.reset();
            if (hasTest) {
                std::string tr2 = std::isfinite(c.test.r2) ? fmtFix(c.test.r2, 5) : "--";
                out << " │ " << (std::isfinite(c.test.r2) ? t.ocean() : t.dim()) << padLeft(tr2, 8) << t.reset();
            }
            out << " │ " << t.white() << truncatePlain(c.expr, exprWidth) << t.reset() << clrEOL << "\n";
        }
    }

    // 6. Live Profiling & Optimizer Internal Breakdown
    const SRStats& s = st.liveStats;
    const std::string optTag = optimizerShortTag(opt.sr.optimizer);
    double totalW = std::max(st.elapsedTotalSec, 1e-9);
    double optSub = std::max(
        s.lbfgsInitScreenSec + s.lbfgsSortPrepSec + s.lbfgsProbeSec + s.lbfgsFullSec + s.lbfgsPostApplySec,
        1e-9);

    out << "  " << t.gold() << t.bold() << "▸ LIVE ENGINE & " << optimizerName(opt.sr.optimizer) << " TELEMETRY" << t.reset() << clrEOL << "\n"
        << "  " << t.forest() << repeatStr("─", kBoxWidth) << t.reset() << clrEOL << "\n";

    const std::size_t extraMaxW = (kBoxWidth > 54) ? (kBoxWidth - 54) : 30;
    auto barRow = [&](const std::string& label, double val, double denom, const std::string& col, const std::string& extra) {
        double pct = (val / denom) * 100.0;
        out << "  " << t.white() << padRight(label, 14) << t.reset()
            << makeBar(val / denom, 22, t, col) << " "
            << t.white() << padLeft(fmtFix(val, 2) + "s", 7)
            << t.normal() << " (" << padLeft(fmtFix(pct, 1), 5) << "%) "
            << t.dim() << truncatePlain(extra, extraMaxW) << t.reset() << clrEOL << "\n";
    };

    barRow(optTag + " Full",   s.lbfgsFullSec,       optSub, t.gold(),
           formatIntWithCommas(s.lbfgsFullRuns) + " runs (" + formatIntWithCommas(s.lbfgsTopKDirectFull) + " topK)");
    barRow(optTag + " Probe",  s.lbfgsProbeSec,      optSub, t.ocean(),
           formatIntWithCommas(s.lbfgsProbeRuns) + " runs (" + formatIntWithCommas(s.lbfgsProbePromoted) + " prom / " + formatIntWithCommas(s.lbfgsProbeRejected) + " rej)");
    barRow(optTag + " Screen", s.lbfgsInitScreenSec, optSub, t.emerald(),
           formatIntWithCommas(s.lbfgsEnteredCandidates) + " entered | skipNoC=" + formatIntWithCommas(s.lbfgsSkippedNoConst) + " skipFac=" + formatIntWithCommas(s.lbfgsSkippedBadFactor));
    barRow("Fitness/Eval",     st.timing.evalWallSec, totalW, t.leaf(),
           "Simp " + fmtFix(st.timing.simpWallSec, 2) + "s | Cross " + fmtFix(st.timing.crossWallSec, 2) + "s | Mig " + std::to_string(s.migrations) + " | Rst " + std::to_string(s.islandResets) + " | Aged " + formatIntWithCommas(s.agedOutCount));

    double evalRate = static_cast<double>(s.kernelEvaluations) / totalW;
    double jitWallEst = s.jitCompileThreadSec / std::max(1, activeThreads);
    double kernWallEst = s.kernelEvalThreadSec / std::max(1, activeThreads);

    std::ostringstream footerStats;
    footerStats << "JIT Compiles: " << formatIntWithCommas(s.jitCompilations)
                << " (~" << fmtFix(jitWallEst, 2) << "s)"
                << " │ Opt Calls (" << optTag << "): " << formatIntWithCommas(s.lbfgsCalls)
                << " │ Kernel Evals: " << formatIntWithCommas(s.kernelEvaluations)
                << " (" << formatRate(evalRate) << ", ~" << fmtFix(kernWallEst, 2) << "s)";

    std::ostringstream cacheStats;
    if (opt.sr.enableSkeletonCache) {
        const std::uint64_t lookups = s.cacheHits + s.cacheMisses;
        const double hitPct = lookups
            ? (100.0 * static_cast<double>(s.cacheHits) / static_cast<double>(lookups))
            : 0.0;
        cacheStats << "Skel Cache: " << formatIntWithCommas(s.cacheHits) << " hits / "
                   << formatIntWithCommas(s.cacheMisses) << " miss"
                   << " (" << fmtFix(hitPct, 1) << "% hit)"
                   << " │ Skipped: " << formatIntWithCommas(s.cacheSkipped)
                   << " │ Limits: k=" << opt.sr.cacheMaxAttempts
                   << ", <=" << opt.sr.cacheMaxNodes << "n"
                   << ", <=" << opt.sr.cacheMaxConsts << "c"
                   << ", max=" << formatIntWithCommas(static_cast<std::uint64_t>(opt.sr.cacheMaxEntries));
    } else {
        cacheStats << "Skel Cache: disabled";
    }

    out << "  " << t.forest() << repeatStr("─", kBoxWidth) << t.reset() << clrEOL << "\n"
        << "  " << t.normal() << truncatePlain(footerStats.str(), kBoxWidth)
        << t.reset() << clrEOL << "\n"
        << "  " << (opt.sr.enableSkeletonCache ? t.emerald() : t.dim())
        << truncatePlain(cacheStats.str(), kBoxWidth)
        << t.reset() << clrEOL << "\n";

    if (useFullScreen) {
        out << "\033[J";
    }
    std::cout << out.str() << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    CLIOptions opt;
    bool showHelp = false;

    try {
        bool hasInput = parseArgs(argc, argv, opt, showHelp);
        Theme t;
        t.enabled = !opt.noColor && isTerminalStdout();
        kBoxWidth = detectBoxWidth();
        const bool useFullScreen = t.enabled && !opt.quiet && !opt.showEngineLogs;

        if (showHelp || !hasInput) {
            printHelp(t);
            return hasInput ? 0 : 1;
        }

#ifdef _OPENMP
        if (opt.threads > 0) omp_set_num_threads(opt.threads);
        int activeThreads = omp_get_max_threads();
#else
        int activeThreads = 1;
#endif

        Dataset ds = loadCSV(opt.csvPath, opt.trainRatio, opt.targetColIndex,
                             opt.targetColName, opt.delimiter, opt.seed);
        const bool hasTest = !ds.X_test.empty();
        const double nTrainD = static_cast<double>(ds.X_train.size());
        const double logNTrain = std::log(std::max(nTrainD, 2.0));
        const double absTieTol = std::max(1e-15, ds.trainVarY * 1e-12);

        std::vector<std::string> allOps = opt.binaryOps;
        allOps.insert(allOps.end(), opt.unaryOps.begin(), opt.unaryOps.end());

        std::map<int, CandidateResult> bestByNodes;
        LiveState live;
        live.totalRuns = opt.restarts;
        live.maxGen = opt.sr.maxGenerations;

        const auto tGlobalStart = std::chrono::steady_clock::now();

        if (useFullScreen) {
            std::cout << "\033[2J\033[H" << std::flush;
            renderDashboard(t, ds, opt, activeThreads, hasTest, live, true);
        }

        auto scoreOf = [&](const CandidateResult& c) {
            return (hasTest && std::isfinite(c.test.mse)) ? c.test.mse : c.train.mse;
        };

        auto isBetterOverall = [&](const CandidateResult& cand,
                                   const CandidateResult& cur,
                                   double simplerSlack) {
            const double sNew = scoreOf(cand);
            const double sCur = scoreOf(cur);
            if (!std::isfinite(sNew)) return false;
            if (!std::isfinite(sCur)) return true;
            if (cand.nodes == cur.nodes) return sNew < sCur;
            if (cand.nodes < cur.nodes) {
                return sNew <= std::max(sCur * simplerSlack, absTieTol);
            }
            if (sCur <= absTieTol) return false;
            return sNew < sCur * 0.995;
        };

        auto rebuildPareto = [&]() {
            live.pareto.clear();
            double bestMseSoFar = std::numeric_limits<double>::infinity();
            for (const auto& [nodes, cand] : bestByNodes) {
                if (cand.train.mse < bestMseSoFar) {
                    CandidateResult item = cand;
                    if (live.pareto.empty()) {
                        item.pysrScore = 0.0;
                    } else {
                        const double prevLoss = std::max(live.pareto.back().train.mse, 1e-30);
                        const double currLoss = std::max(item.train.mse, 1e-30);
                        const int dNodes = std::max(1, item.nodes - live.pareto.back().nodes);
                        item.pysrScore = -std::log(currLoss / prevLoss) / static_cast<double>(dNodes);
                    }
                    live.pareto.push_back(std::move(item));
                    bestMseSoFar = cand.train.mse;
                }
            }
        };

        auto recordCandidate = [&](int runId, int genFound, double bestCost,
                                   int nodes, int depth, int nconst,
                                   double wallSec, const std::string& expr,
                                   const BaseNode* astNode) -> bool {
            double candTrainMse = bestCost;
            Metrics trainM;
            bool evaluatedAst = false;

            if (astNode) {
                trainM = evaluateMetrics(astNode, ds.X_train, ds.y_train);
                candTrainMse = trainM.mse;
                evaluatedAst = true;
            }

            auto it = bestByNodes.find(nodes);
            const bool missingTestOnPrev =
                hasTest && it != bestByNodes.end() &&
                !std::isfinite(it->second.test.mse) && evaluatedAst &&
                candTrainMse <= it->second.train.mse * 1.0001;
            const bool improvesNodeBucket =
                (it == bestByNodes.end()) ||
                (candTrainMse < it->second.train.mse) ||
                missingTestOnPrev;
            if (!improvesNodeBucket) return false;

            CandidateResult cand;
            cand.runId = runId;
            cand.genFound = genFound;
            cand.nodes = nodes;
            cand.leafs = astNode ? countLeafs(astNode) : std::max(1, (nodes + 1) / 2);
            cand.depth = depth;
            cand.nconstants = nconst;
            cand.wallSec = wallSec;
            cand.expr = expr;

            if (evaluatedAst) {
                cand.train = trainM;
                if (hasTest) cand.test = evaluateMetrics(astNode, ds.X_test, ds.y_test);
            } else {
                cand.train.mse = bestCost;
                cand.train.rmse = std::sqrt(std::max(0.0, bestCost));
                if (ds.trainVarY > 0.0 && std::isfinite(bestCost)) {
                    cand.train.r2 = 1.0 - (bestCost / ds.trainVarY);
                }
            }

            if (std::isfinite(cand.train.mse)) {
                const double mseSafe = std::max(cand.train.mse, 1e-16);
                cand.bic = nTrainD * std::log(mseSafe)
                         + opt.sr.parsimonyWeight * static_cast<double>(cand.leafs) * logNTrain;
            }

            bestByNodes[nodes] = cand;

            if (!live.hasGlobalBest || isBetterOverall(cand, live.globalBest, 1.01)) {
                live.globalBest = cand;
                live.hasGlobalBest = true;
            }
            rebuildPareto();
            return true;
        };

        for (int run = 1; run <= opt.restarts; ++run) {
            const auto tRunStart = std::chrono::steady_clock::now();
            auto tLastGen = tRunStart;
            SRStats prevStats{};
            SRConfig runCfg = opt.sr;
            runCfg.seed = opt.seed + static_cast<unsigned int>(run - 1) * 1000003u;
            SymbolicRegression* srPtr = nullptr;

            live.currentRun = run;
            live.currentGen = 0;

            runCfg.onGeneration = [&](int gen, int maxGen, double bestCost,
                                      int nodes, int depth, int nconst,
                                      const std::string& expr) {
                const auto now = std::chrono::steady_clock::now();
                const double genWall = std::chrono::duration<double>(now - tLastGen).count();
                const double totalElapsed = std::chrono::duration<double>(now - tGlobalStart).count();
                tLastGen = now;

                live.currentGen = gen;
                live.maxGen = maxGen;
                live.elapsedTotalSec = totalElapsed;
                if (std::isfinite(bestCost) && bestCost > 0.0) {
                    live.logMseHistory.push_back(std::log10(bestCost));
                }

                // Garante que a AST avaliada corresponde ao globalBest_ emitido por sr.cpp
                const BaseNode* curAst = nullptr;
                if (srPtr) {
                    const BaseNode* activeBest = srPtr->bestIndividual().ast;
                    if (activeBest && activeBest->getString() == expr) {
                        curAst = activeBest;
                    }
                }

                const bool paretoUpdated = recordCandidate(
                    run, gen, bestCost, nodes, depth, nconst,
                    totalElapsed, expr, curAst);

                if (paretoUpdated && !opt.outputCsvPath.empty()) {
                    exportParetoCSV(opt.outputCsvPath, live.pareto, hasTest);
                }

                if (srPtr) {
                    const SRStats& cur = srPtr->stats();
                    double dOpt   = std::max(0.0, cur.optSec   - prevStats.optSec);
                    double dFit   = std::max(0.0, cur.fitSec   - prevStats.fitSec);
                    double dSimp  = std::max(0.0, cur.simpSec  - prevStats.simpSec);
                    double dCross = std::max(0.0, cur.crossSec - prevStats.crossSec);
                    double dSort  = std::max(0.0, cur.sortSec  - prevStats.sortSec);
                    double dSum   = dOpt + dFit + dSimp + dCross + dSort;
                    if (dSum > 1e-12) {
                        live.timing.lbfgsWallSec += genWall * (dOpt / dSum);
                        live.timing.evalWallSec  += genWall * (dFit / dSum);
                        live.timing.simpWallSec  += genWall * (dSimp / dSum);
                        live.timing.crossWallSec += genWall * (dCross / dSum);
                        live.timing.sortWallSec  += genWall * (dSort / dSum);
                    } else {
                        live.timing.evalWallSec += genWall;
                    }
                    prevStats = cur;
                    live.liveStats = addStats(live.timing.completedRunsStats, cur);
                }

                if (useFullScreen) {
                    renderDashboard(t, ds, opt, activeThreads, hasTest, live, true);
                }
            };

            SymbolicRegression sr(ds.vars, allOps, ds.X_train, ds.y_train, runCfg);
            srPtr = &sr;
            Individual bestInd = sr.run();
            double runWall = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tRunStart).count();

            live.timing.totalWallSec += runWall;
            live.timing.completedRunsStats = addStats(live.timing.completedRunsStats, sr.stats());
            live.liveStats = live.timing.completedRunsStats;
            live.elapsedTotalSec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tGlobalStart).count();

            std::string finalExpr = bestInd.ast ? bestInd.ast->getString() : "<null>";
            recordCandidate(run, sr.stats().generationsRun, bestInd.cost,
                            bestInd.nnodes, bestInd.depth, bestInd.nconstants,
                            live.elapsedTotalSec, finalExpr, bestInd.ast);

            CandidateResult prunedCand;
            prunedCand.runId = run;
            prunedCand.genFound = sr.stats().generationsRun;
            prunedCand.nodes = bestInd.nnodes;
            prunedCand.leafs = bestInd.nleafs;
            prunedCand.depth = bestInd.depth;
            prunedCand.nconstants = bestInd.nconstants;
            prunedCand.wallSec = live.elapsedTotalSec;
            prunedCand.expr = finalExpr;
            prunedCand.train = evaluateMetrics(bestInd.ast, ds.X_train, ds.y_train);
            if (hasTest) prunedCand.test = evaluateMetrics(bestInd.ast, ds.X_test, ds.y_test);
            if (std::isfinite(prunedCand.train.mse)) {
                const double mseSafe = std::max(prunedCand.train.mse, 1e-16);
                prunedCand.bic = nTrainD * std::log(mseSafe)
                               + opt.sr.parsimonyWeight * static_cast<double>(bestInd.nleafs) * logNTrain;
            }

            if (!live.hasGlobalBest || isBetterOverall(prunedCand, live.globalBest, 1.05)) {
                live.globalBest = prunedCand;
                live.hasGlobalBest = true;
            }
        }

        live.finished = true;
        live.elapsedTotalSec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tGlobalStart).count();

        if (!opt.outputCsvPath.empty()) {
            exportParetoCSV(opt.outputCsvPath, live.pareto, hasTest);
        }

        if (opt.quiet) {
            if (live.hasGlobalBest) std::cout << live.globalBest.expr << "\n";
        } else {
            renderDashboard(t, ds, opt, activeThreads, hasTest, live, useFullScreen);
            if (!opt.outputCsvPath.empty()) {
                std::cout << "  " << t.emerald() << "Saved Pareto Archive to: "
                          << t.white() << opt.outputCsvPath << t.reset() << "\n";
            }
            std::cout << "\n";
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "\033[38;2;247;198;84m[HPSR ERROR]\033[0m " << ex.what() << "\n";
        return 1;
    }
}