#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <omp.h>

#include "ast.h"
#include "jit.h"
#include "lbgfs.h"
#include "utils.h"

enum class OpType : int {
    VAR = 0,
    CONST = 1,
    ADD = 2,
    SUB = 3,
    MUL = 4,
    DIV = 5
};

struct SRConfig {
    int populationSize = 80;
    int maxGenerations = 200;
    int elitismCount = 3;
    int tournamentSize = 3;
    int minInitDepth = 1;
    int maxInitDepth = 4;
    int maxTreeDepth = 8;
    int lbfgsMaxIter = 50;
    int lbfgsHistory = 10;
    int earlyStopPatience = 0;          // 0 = desabilitado; >0 = para apos N geracoes sem melhora no BIC
    double mutationRate = 0.25;
    double hoistMutationProb = 0.25;    // poda: promove um filho para o lugar do pai
    double subtreeMutationProb = 0.25;  // substitui o no por uma subarvore nova
    double immigrantRate = 0.10;        // fracao de arvores novas rasas por geracao
    double parsimonyWeight = 2.0;       // peso da complexidade no criterio BIC
    double targetCost = 1e-8;
    bool useJIT = false;
    SIMDMode simdMode = SIMDMode::AUTO;
    bool enableFMA = true;
    bool verbose = true;
    
    int lbfgsProbeIter = 12;             // iteracoes iniciais de sonda antes de liberar o teto
    int lbfgsTopK = 16;                 // top-K por MSE inicial que recebem teto completo
    double lbfgsSkipFactor = 1e4;       // pula L-BFGS se initialMSE > bestCost * lbfgsSkipFactor
    double lbfgsImproveRatio = 0.075;    // exige >=15% de reducao na sonda para continuar ate lbfgsMaxIter
};

struct SRStats {
    int generationsRun = 0;
    double totalSec = 0.0;
    double simpSec = 0.0;
    double optSec = 0.0;
    double fitSec = 0.0;
    double sortSec = 0.0;
    double crossSec = 0.0;

    // Tempo acumulado entre threads OpenMP (dividir por num_threads para tempo de parede)
    double jitCompileThreadSec = 0.0;
    double kernelEvalThreadSec = 0.0;
    std::uint64_t jitCompilations = 0;
    std::uint64_t kernelEvaluations = 0;
    std::uint64_t lbfgsCalls = 0;
};

struct NodeSlot {
    BaseNode** ptr;
    int depth;
    int subtreeHeight;
};

class Individual {
public:
    BaseNode* ast = nullptr;
    double fitness = -std::numeric_limits<double>::infinity();
    double cost = std::numeric_limits<double>::infinity();
    int nleafs = 0;
    int nnodes = 0;
    int depth = 0;
    int nconstants = 0;
    bool dirty = true;
    bool costValid = false;

    Individual() = default;

    explicit Individual(BaseNode* root) : ast(root) {
        updateTreeStats();
    }

    ~Individual() {
        destroyAST(ast);
    }

    Individual(const Individual& other)
        : ast(cloneAST(other.ast)),
          fitness(other.fitness),
          cost(other.cost),
          nleafs(other.nleafs),
          nnodes(other.nnodes),
          depth(other.depth),
          nconstants(other.nconstants),
          dirty(other.dirty),
          costValid(other.costValid) {}

    Individual(Individual&& other) noexcept
        : ast(other.ast),
          fitness(other.fitness),
          cost(other.cost),
          nleafs(other.nleafs),
          nnodes(other.nnodes),
          depth(other.depth),
          nconstants(other.nconstants),
          dirty(other.dirty),
          costValid(other.costValid) {
        other.ast = nullptr;
    }

    Individual& operator=(const Individual& other) {
        if (this != &other) {
            Individual copy(other);
            swap(*this, copy);
        }
        return *this;
    }

    Individual& operator=(Individual&& other) noexcept {
        if (this != &other) {
            destroyAST(ast);
            ast = other.ast;
            fitness = other.fitness;
            cost = other.cost;
            nleafs = other.nleafs;
            nnodes = other.nnodes;
            depth = other.depth;
            nconstants = other.nconstants;
            dirty = other.dirty;
            costValid = other.costValid;
            other.ast = nullptr;
        }
        return *this;
    }

    friend void swap(Individual& a, Individual& b) noexcept {
        using std::swap;
        swap(a.ast, b.ast);
        swap(a.fitness, b.fitness);
        swap(a.cost, b.cost);
        swap(a.nleafs, b.nleafs);
        swap(a.nnodes, b.nnodes);
        swap(a.depth, b.depth);
        swap(a.nconstants, b.nconstants);
        swap(a.dirty, b.dirty);
        swap(a.costValid, b.costValid);
    }

    double getFitness() const noexcept { return fitness; }

    std::vector<double> getConstants() const {
        std::vector<double> constants;
        constants.reserve(static_cast<std::size_t>(nconstants));
        collectConstants(ast, constants);
        return constants;
    }

    void setConstants(const std::vector<double>& constants) {
        std::size_t index = 0;
        setConstantsRecursive(ast, constants, index);
    }

    void updateTreeStats() {
        nleafs = 0;
        nnodes = 0;
        nconstants = 0;
        depth = computeStatsRecursive(ast, 0);
    }

    // Retorna true se a simplificacao alterou o numero de nos ou constantes
    bool simplify() {
        const int oldNodes = nnodes;
        const int oldConsts = nconstants;
        simplifyBottomUp(ast);
        updateTreeStats();
        return (nnodes != oldNodes) || (nconstants != oldConsts);
    }

    void computeCost(const std::vector<std::vector<double>>& X,
                     const std::vector<double>& Y) {
        const std::size_t n = X.size();
        double sse = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double pred = ast->avail(X[i]);
            const double diff = pred - Y[i];
            sse += diff * diff;
        }
        cost = std::isfinite(sse)
                   ? (sse / static_cast<double>(n))
                   : std::numeric_limits<double>::infinity();
        costValid = true;
    }

    void computeCostJIT(const std::vector<std::string>& vars,
                        const double* const* X_ptrs,
                        const std::vector<double>& Y,
                        SIMDMode simdMode = SIMDMode::AUTO,
                        bool enableFMA = true) {
        JIT jit = JIT::compileMSE(ast, vars, simdMode, enableFMA);
        cost = jit.evalMSE(X_ptrs, Y.data(), Y.size());
        costValid = true;
    }

    std::vector<NodeSlot> collectSlots() {
        std::vector<NodeSlot> slots;
        slots.reserve(static_cast<std::size_t>(nnodes));
        collectSlotsRecursive(ast, 0, slots);
        return slots;
    }

    static void destroyAST(BaseNode* node) noexcept {
        if (!node) return;
        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            BaseNode* l = bin->left;
            BaseNode* r = bin->right;
            bin->left = nullptr;
            bin->right = nullptr;
            destroyAST(l);
            destroyAST(r);
        } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
            BaseNode* c = un->child;
            un->child = nullptr;
            destroyAST(c);
        }
        delete node;
    }

    static BaseNode* cloneAST(const BaseNode* node) {
        if (!node) return nullptr;

        if (auto* n = dynamic_cast<const AddNode*>(node)) {
            return new AddNode(cloneAST(n->left), cloneAST(n->right));
        }
        if (auto* n = dynamic_cast<const SubNode*>(node)) {
            return new SubNode(cloneAST(n->left), cloneAST(n->right));
        }
        if (auto* n = dynamic_cast<const MulNode*>(node)) {
            return new MulNode(cloneAST(n->left), cloneAST(n->right));
        }
        if (auto* n = dynamic_cast<const DivNode*>(node)) {
            return new DivNode(cloneAST(n->left), cloneAST(n->right));
        }
        if (auto* n = dynamic_cast<const VariableNode*>(node)) {
            return new VariableNode(n->id);
        }
        if (auto* n = dynamic_cast<const ConstantNode*>(node)) {
            return new ConstantNode(n->value, n->id);
        }
        throw std::runtime_error("Unsupported AST node type in cloneAST");
    }

private:
    static constexpr double kZeroEps = 1e-12;

    struct LinearTerm {
        double coeff;
        BaseNode* expr; // nullptr representa constante pura
    };

    static std::string canonicalKey(const BaseNode* node) {
        if (!node) return "";
        if (auto* v = dynamic_cast<const VariableNode*>(node)) {
            return "V" + std::to_string(v->id);
        }
        if (auto* c = dynamic_cast<const ConstantNode*>(node)) {
            return "C" + std::to_string(c->value);
        }
        if (auto* n = dynamic_cast<const AddNode*>(node)) {
            std::string a = canonicalKey(n->left);
            std::string b = canonicalKey(n->right);
            if (b < a) std::swap(a, b);
            return "(+" + a + "," + b + ")";
        }
        if (auto* n = dynamic_cast<const MulNode*>(node)) {
            std::string a = canonicalKey(n->left);
            std::string b = canonicalKey(n->right);
            if (b < a) std::swap(a, b);
            return "(*" + a + "," + b + ")";
        }
        if (auto* n = dynamic_cast<const SubNode*>(node)) {
            return "(-" + canonicalKey(n->left) + "," + canonicalKey(n->right) + ")";
        }
        if (auto* n = dynamic_cast<const DivNode*>(node)) {
            return "(/" + canonicalKey(n->left) + "," + canonicalKey(n->right) + ")";
        }
        return const_cast<BaseNode*>(node)->getString();
    }

    
    static void extractAddTerms(BaseNode* n, double sign, std::vector<LinearTerm>& terms) {
        if (auto* a = dynamic_cast<AddNode*>(n)) {
            BaseNode* l = a->left;
            BaseNode* r = a->right;
            a->left = nullptr;
            a->right = nullptr;
            delete a;
            extractAddTerms(l, sign, terms);
            extractAddTerms(r, sign, terms);
        } else if (auto* s = dynamic_cast<SubNode*>(n)) {
            BaseNode* l = s->left;
            BaseNode* r = s->right;
            s->left = nullptr;
            s->right = nullptr;
            delete s;
            extractAddTerms(l, sign, terms);
            extractAddTerms(r, -sign, terms);
        } else if (auto* c = dynamic_cast<ConstantNode*>(n)) {
            terms.push_back({sign * c->value, nullptr});
            delete c;
        } else if (auto* m = dynamic_cast<MulNode*>(n)) {
            if (auto* lc = dynamic_cast<ConstantNode*>(m->left)) {
                double v = lc->value;
                BaseNode* rest = m->right;
                m->left = nullptr;
                m->right = nullptr;
                delete lc;
                delete m;
                terms.push_back({sign * v, rest});
            } else if (auto* rc = dynamic_cast<ConstantNode*>(m->right)) {
                double v = rc->value;
                BaseNode* rest = m->left;
                m->left = nullptr;
                m->right = nullptr;
                delete rc;
                delete m;
                terms.push_back({sign * v, rest});
            } else {
                terms.push_back({sign, m});
            }
        } else {
            terms.push_back({sign, n});
        }
    }
    // Extrai (constante, resto_do_produto) se o no for uma multiplicacao com constante
    static bool splitConstMul(BaseNode* n, double& cOut, BaseNode*& restOut) {
        auto* m = dynamic_cast<MulNode*>(n);
        if (!m) return false;

        if (auto* lc = dynamic_cast<ConstantNode*>(m->left)) {
            cOut = lc->value;
            restOut = m->right;
            m->left = nullptr;
            m->right = nullptr;
            delete m;
            delete lc;
            return true;
        }
        if (auto* rc = dynamic_cast<ConstantNode*>(m->right)) {
            cOut = rc->value;
            restOut = m->left;
            m->left = nullptr;
            m->right = nullptr;
            delete m;
            delete rc;
            return true;
        }
        return false;
    }

    // Coleta fatores de uma multiplicacao e puxa constantes de (const / den)
    static void extractMulFactors(BaseNode* n,
                                  double& constProd,
                                  std::vector<BaseNode*>& factors,
                                  int divLiftDepth = 0) {
        if (auto* m = dynamic_cast<MulNode*>(n)) {
            BaseNode* l = m->left;
            BaseNode* r = m->right;
            m->left = nullptr;
            m->right = nullptr;
            delete m;
            extractMulFactors(l, constProd, factors, divLiftDepth);
            extractMulFactors(r, constProd, factors, divLiftDepth);
        } else if (auto* c = dynamic_cast<ConstantNode*>(n)) {
            constProd *= c->value;
            delete c;
        } else if (divLiftDepth < 1) {
            if (auto* d = dynamic_cast<DivNode*>(n)) {
                if (auto* numC = dynamic_cast<ConstantNode*>(d->left)) {
                    const double cVal = numC->value;
                    BaseNode* den = d->right;
                    d->left = nullptr;
                    d->right = nullptr;
                    delete d;
                    delete numC;
                    constProd *= cVal;
                    factors.push_back(new DivNode(new ConstantNode(1.0, -1), den));
                    return;
                }
            }
            factors.push_back(n);
        } else {
            factors.push_back(n);
        }
    }

    static void simplifyMul(BaseNode*& node, int divLiftDepth = 0) {
        double constProd = 1.0;
        std::vector<BaseNode*> factors;
        extractMulFactors(node, constProd, factors, divLiftDepth);

        if (!std::isfinite(constProd)) {
            for (BaseNode* f : factors) destroyAST(f);
            node = new ConstantNode(std::numeric_limits<double>::quiet_NaN(), -1);
            return;
        }
        if (std::abs(constProd) <= kZeroEps) {
            for (BaseNode* f : factors) destroyAST(f);
            node = new ConstantNode(0.0, -1);
            return;
        }
        if (factors.empty()) {
            node = new ConstantNode(constProd, -1);
            return;
        }

        // Se houver exatamente um (1.0 / den) e constProd != 1, dobra constProd direto no numerador
        if (std::abs(constProd - 1.0) > kZeroEps && factors.size() == 1) {
            if (auto* d = dynamic_cast<DivNode*>(factors[0])) {
                if (auto* oneC = dynamic_cast<ConstantNode*>(d->left)) {
                    if (std::abs(oneC->value - 1.0) <= kZeroEps) {
                        BaseNode* den = d->right;
                        d->left = nullptr;
                        d->right = nullptr;
                        delete d;
                        delete oneC;
                        node = new DivNode(new ConstantNode(constProd, -1), den);
                        return;
                    }
                }
            }
        }

        std::vector<std::pair<std::string, BaseNode*>> keyed;
        keyed.reserve(factors.size());
        for (BaseNode* f : factors) {
            keyed.emplace_back(canonicalKey(f), f);
        }
        std::sort(keyed.begin(), keyed.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        BaseNode* acc = keyed[0].second;
        for (std::size_t i = 1; i < keyed.size(); ++i) {
            acc = new MulNode(acc, keyed[i].second);
        }
        if (std::abs(constProd - 1.0) > kZeroEps) {
            acc = new MulNode(new ConstantNode(constProd, -1), acc);
        }
        node = acc;
    }

    // Decompoe um termo linear (sign * expr) em (escalar, vetor de fatores multiplicativos)
    static void decomposeTermFactors(BaseNode* expr,
                                     double sign,
                                     double& coeffOut,
                                     std::vector<BaseNode*>& mulFactors) {
        coeffOut = sign;
        mulFactors.clear();

        double cMul = 1.0;
        std::vector<BaseNode*> rawFactors;
        extractMulFactors(expr, cMul, rawFactors, 1);
        coeffOut *= cMul;
        mulFactors = std::move(rawFactors);
    }

    // Tenta fatorar um fator comum entre dois termos da soma (A*B + C*B -> B*(A + C))
    static bool tryFactorCommonInAdd(std::vector<LinearTerm>& terms, BaseNode*& outNode) {
        const std::size_t m = terms.size();
        if (m < 2) return false;

        struct TermDecomp {
            double coeff;
            std::vector<std::pair<std::string, BaseNode*>> factors;
        };

        std::vector<TermDecomp> decomp(m);
        for (std::size_t i = 0; i < m; ++i) {
            if (!terms[i].expr) {
                // Limpa nos alocados se abortar
                for (std::size_t j = 0; j <= i; ++j) {
                    for (auto& kv : decomp[j].factors) destroyAST(kv.second);
                }
                return false;
            }
            double c = 1.0;
            std::vector<BaseNode*> fs;
            decomposeTermFactors(terms[i].expr, terms[i].coeff, c, fs);
            decomp[i].coeff = c;
            decomp[i].factors.reserve(fs.size());
            for (BaseNode* f : fs) {
                decomp[i].factors.emplace_back(canonicalKey(f), f);
            }
            std::sort(decomp[i].factors.begin(), decomp[i].factors.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        // Procura o fator comum que aparece no maior numero de termos (>= 2)
        std::unordered_map<std::string, int> freq;
        for (const auto& td : decomp) {
            std::unordered_set<std::string> seenInTerm;
            for (const auto& kv : td.factors) {
                if (seenInTerm.insert(kv.first).second) {
                    ++freq[kv.first];
                }
            }
        }

        std::string bestKey;
        int bestCount = 1;
        for (const auto& kv : freq) {
            if (kv.second > bestCount) {
                bestCount = kv.second;
                bestKey = kv.first;
            }
        }

        if (bestCount < 2 || bestKey.empty()) {
            for (auto& td : decomp) {
                for (auto& kv : td.factors) destroyAST(kv.second);
            }
            return false;
        }

        BaseNode* commonFactor = nullptr;
        std::vector<BaseNode*> factoredTerms;
        std::vector<BaseNode*> remainingTerms;

        for (auto& td : decomp) {
            bool hasCommon = false;
            std::vector<BaseNode*> otherFactors;
            otherFactors.reserve(td.factors.size());

            for (auto& kv : td.factors) {
                if (!hasCommon && kv.first == bestKey) {
                    hasCommon = true;
                    if (!commonFactor) {
                        commonFactor = kv.second;
                    } else {
                        destroyAST(kv.second);
                    }
                } else {
                    otherFactors.push_back(kv.second);
                }
            }

            if (hasCommon) {
                BaseNode* inner = new ConstantNode(td.coeff, -1);
                for (BaseNode* of : otherFactors) {
                    inner = new MulNode(inner, of);
                }
                factoredTerms.push_back(inner);
            } else {
                BaseNode* rem = new ConstantNode(td.coeff, -1);
                for (BaseNode* of : otherFactors) {
                    rem = new MulNode(rem, of);
                }
                remainingTerms.push_back(rem);
            }
        }

        if (!commonFactor || factoredTerms.size() < 2) {
            destroyAST(commonFactor);
            for (BaseNode* ft : factoredTerms) destroyAST(ft);
            for (BaseNode* rt : remainingTerms) destroyAST(rt);
            return false;
        }

        BaseNode* sumFactored = factoredTerms[0];
        for (std::size_t i = 1; i < factoredTerms.size(); ++i) {
            sumFactored = new AddNode(sumFactored, factoredTerms[i]);
        }

        BaseNode* result = new MulNode(commonFactor, sumFactored);
        for (BaseNode* rt : remainingTerms) {
            result = new AddNode(result, rt);
        }

        // Destroi os termos originais e re-simplifica a nova arvore
        for (auto& t : terms) {
            destroyAST(t.expr);
            t.expr = nullptr;
        }
        terms.clear();

        simplifyBottomUp(result);
        outNode = result;
        return true;
    }

    static void simplifyAddSub(BaseNode*& node) {
        std::vector<LinearTerm> terms;
        extractAddTerms(node, 1.0, terms);

        double constSum = 0.0;
        std::vector<std::pair<std::string, LinearTerm>> grouped;
        std::unordered_map<std::string, std::size_t> keyToIdx;

        for (auto& t : terms) {
            if (!t.expr) {
                constSum += t.coeff;
                continue;
            }
            std::string key = canonicalKey(t.expr);
            auto it = keyToIdx.find(key);
            if (it != keyToIdx.end()) {
                grouped[it->second].second.coeff += t.coeff;
                destroyAST(t.expr);
            } else {
                keyToIdx.emplace(key, grouped.size());
                grouped.emplace_back(std::move(key), t);
            }
        }

        if (!std::isfinite(constSum)) {
            for (auto& kv : grouped) destroyAST(kv.second.expr);
            node = new ConstantNode(std::numeric_limits<double>::quiet_NaN(), -1);
            return;
        }

        std::sort(grouped.begin(), grouped.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<LinearTerm> activeTerms;
        activeTerms.reserve(grouped.size() + 1);

        for (auto& kv : grouped) {
            double c = kv.second.coeff;
            BaseNode* expr = kv.second.expr;
            if (!std::isfinite(c)) {
                destroyAST(expr);
                for (auto& at : activeTerms) destroyAST(at.expr);
                node = new ConstantNode(std::numeric_limits<double>::quiet_NaN(), -1);
                return;
            }
            if (std::abs(c) <= kZeroEps) {
                destroyAST(expr);
                continue;
            }
            activeTerms.push_back({c, expr});
        }

        if (std::abs(constSum) > kZeroEps) {
            activeTerms.push_back({constSum, new ConstantNode(1.0, -1)});
        }

        if (activeTerms.empty()) {
            node = new ConstantNode(0.0, -1);
            return;
        }

        // Tenta fatorar termos com fator comum antes de montar a soma final
        if (activeTerms.size() >= 2) {
            BaseNode* factoredNode = nullptr;
            if (tryFactorCommonInAdd(activeTerms, factoredNode)) {
                node = factoredNode;
                return;
            }
        }

        std::vector<BaseNode*> addends;
        addends.reserve(activeTerms.size());
        for (auto& at : activeTerms) {
            if (std::abs(at.coeff - 1.0) <= kZeroEps) {
                addends.push_back(at.expr);
            } else {
                addends.push_back(new MulNode(new ConstantNode(at.coeff, -1), at.expr));
            }
        }

        BaseNode* acc = addends[0];
        for (std::size_t i = 1; i < addends.size(); ++i) {
            acc = new AddNode(acc, addends[i]);
        }
        node = acc;
    }
    // Extrai a soma de constantes puras em uma subarvore de + / -
    static double extractConstSumOnly(const BaseNode* n, double sign = 1.0) {
        if (!n) return 0.0;
        if (auto* c = dynamic_cast<const ConstantNode*>(n)) {
            return sign * c->value;
        }
        if (auto* a = dynamic_cast<const AddNode*>(n)) {
            return extractConstSumOnly(a->left, sign) + extractConstSumOnly(a->right, sign);
        }
        if (auto* s = dynamic_cast<const SubNode*>(n)) {
            return extractConstSumOnly(s->left, sign) - extractConstSumOnly(s->right, sign);
        }
        return 0.0;
    }

    // Multiplica uma subarvore por um escalar constante (para normalizar razoes)
    static BaseNode* scaleSubtree(BaseNode* n, double factor) {
        if (!n) return nullptr;
        if (std::abs(factor - 1.0) <= kZeroEps) {
            return n;
        }
        if (auto* c = dynamic_cast<ConstantNode*>(n)) {
            c->value *= factor;
            return c;
        }
        if (auto* a = dynamic_cast<AddNode*>(n)) {
            a->left = scaleSubtree(a->left, factor);
            a->right = scaleSubtree(a->right, factor);
            return a;
        }
        if (auto* s = dynamic_cast<SubNode*>(n)) {
            s->left = scaleSubtree(s->left, factor);
            s->right = scaleSubtree(s->right, factor);
            return s;
        }
        return new MulNode(new ConstantNode(factor, -1), n);
    }

    static bool simplifyDiv(BaseNode*& node) {
        auto* div = dynamic_cast<DivNode*>(node);
        if (!div) return false;

        auto* lc = dynamic_cast<ConstantNode*>(div->left);
        auto* rc = dynamic_cast<ConstantNode*>(div->right);

        // 1) Constante / Constante
        if (lc && rc) {
            const double val = div->operate(lc->value, rc->value);
            if (std::isfinite(val)) {
                destroyAST(node);
                node = new ConstantNode(val, -1);
                return true;
            }
            return false;
        }

        // 2) 0 / expr -> 0
        if (lc && std::abs(lc->value) <= kZeroEps) {
            destroyAST(node);
            node = new ConstantNode(0.0, -1);
            return true;
        }

        // 3) expr / 1 -> expr
        if (rc && std::abs(rc->value - 1.0) <= kZeroEps) {
            BaseNode* kept = div->left;
            div->left = nullptr;
            destroyAST(node);
            node = kept;
            return true;
        }

        // 4) expr / expr -> 1
        if (canonicalKey(div->left) == canonicalKey(div->right)) {
            destroyAST(node);
            node = new ConstantNode(1.0, -1);
            return true;
        }

        // 5) Normalizacao de escala por constante aditiva no denominador
        const double denConst = extractConstSumOnly(div->right, 1.0);
        if (std::isfinite(denConst) && std::abs(denConst) > 1e-4 && std::abs(denConst) < 1e6) {
            const double invScale = 1.0 / denConst;
            if (std::isfinite(invScale) && std::abs(invScale - 1.0) > 1e-6) {
                BaseNode* num = div->left;
                BaseNode* den = div->right;
                div->left = nullptr;
                div->right = nullptr;
                delete div;

                BaseNode* scaledNum = scaleSubtree(num, invScale);
                BaseNode* scaledDen = scaleSubtree(den, invScale);
                node = new DivNode(scaledNum, scaledDen);

                // Re-simplifica os novos nos criados sem entrar em loop infinito de escala
                if (auto* newDiv = dynamic_cast<DivNode*>(node)) {
                    simplifyBottomUp(newDiv->left);
                    simplifyBottomUp(newDiv->right);
                    auto* nlc = dynamic_cast<ConstantNode*>(newDiv->left);
                    auto* nrc = dynamic_cast<ConstantNode*>(newDiv->right);
                    if (nlc && nrc && std::isfinite(newDiv->operate(nlc->value, nrc->value))) {
                        const double v = newDiv->operate(nlc->value, nrc->value);
                        destroyAST(node);
                        node = new ConstantNode(v, -1);
                    }
                }
                return true;
            }
        }

        return false;
    }
    
    static void simplifyBottomUp(BaseNode*& node) {
        if (!node) return;

        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            simplifyBottomUp(bin->left);
            simplifyBottomUp(bin->right);
            
            if (dynamic_cast<MulNode*>(bin)) {
                simplifyMul(node);
                return;
            }
            if (dynamic_cast<AddNode*>(bin) || dynamic_cast<SubNode*>(bin)) {
                simplifyAddSub(node);
                return;
            }
            if (dynamic_cast<DivNode*>(bin)) {
                simplifyDiv(node);
                return;
            }
        } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
            simplifyBottomUp(un->child);
        }
    }

    static void collectConstants(const BaseNode* node, std::vector<double>& constants) {
        if (!node) return;
        if (auto* bin = dynamic_cast<const BinaryNode*>(node)) {
            collectConstants(bin->left, constants);
            collectConstants(bin->right, constants);
        } else if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
            collectConstants(un->child, constants);
        } else if (auto* c = dynamic_cast<const ConstantNode*>(node)) {
            constants.push_back(c->value);
        }
    }

    static void setConstantsRecursive(BaseNode* node,
                                      const std::vector<double>& constants,
                                      std::size_t& index) {
        if (!node) return;
        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            setConstantsRecursive(bin->left, constants, index);
            setConstantsRecursive(bin->right, constants, index);
        } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
            setConstantsRecursive(un->child, constants, index);
        } else if (auto* c = dynamic_cast<ConstantNode*>(node)) {
            if (index < constants.size()) {
                c->value = constants[index];
                c->id = static_cast<int>(index);
                ++index;
            }
        }
    }

    int computeStatsRecursive(BaseNode* node, int currDepth) {
        if (!node) return currDepth;
        ++nnodes;
        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            int dl = computeStatsRecursive(bin->left, currDepth + 1);
            int dr = computeStatsRecursive(bin->right, currDepth + 1);
            return std::max(dl, dr);
        }
        if (auto* un = dynamic_cast<UnaryNode*>(node)) {
            return computeStatsRecursive(un->child, currDepth + 1);
        }
        ++nleafs;
        if (auto* c = dynamic_cast<ConstantNode*>(node)) {
            c->id = nconstants++;
        }
        return currDepth;
    }

    static int collectSlotsRecursive(BaseNode*& node, int currDepth, std::vector<NodeSlot>& out) {
        if (!node) return 0;
        const std::size_t idx = out.size();
        out.push_back({&node, currDepth, 0});

        int h = 0;
        if (auto* bin = dynamic_cast<BinaryNode*>(node)) {
            int hl = collectSlotsRecursive(bin->left, currDepth + 1, out);
            int hr = collectSlotsRecursive(bin->right, currDepth + 1, out);
            h = 1 + std::max(hl, hr);
        } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
            h = 1 + collectSlotsRecursive(un->child, currDepth + 1, out);
        }
        out[idx].subtreeHeight = h;
        return h;
    }
};

class SymbolicRegression {
public:
    SymbolicRegression(const std::vector<std::string>& vars,
                       const std::vector<std::string>& allowedOpStrings,
                       std::vector<std::vector<double>> X,
                       std::vector<double> Y,
                       SRConfig config = {})
        : config(config), X(std::move(X)), Y(std::move(Y)), vars(vars) {
        if (this->X.empty() || this->X.size() != this->Y.size()) {
            throw std::invalid_argument("Dataset X/Y is empty or mismatched.");
        }
        if (this->vars.empty()) {
            throw std::invalid_argument("Variables list cannot be empty.");
        }
        if (this->config.populationSize < 2) {
            throw std::invalid_argument("Population size must be at least 2.");
        }
        for (const auto& row : this->X) {
            if (row.size() < this->vars.size()) {
                throw std::invalid_argument("Dataset row has fewer columns than vars.");
            }
        }

        this->config.elitismCount =
            std::clamp(this->config.elitismCount, 0, this->config.populationSize);
        this->config.tournamentSize =
            std::clamp(this->config.tournamentSize, 1, this->config.populationSize);
        this->config.minInitDepth = std::max(0, this->config.minInitDepth);
        this->config.maxInitDepth = std::max(this->config.minInitDepth, this->config.maxInitDepth);
        this->config.maxTreeDepth = std::max(this->config.maxInitDepth, this->config.maxTreeDepth);

        buildSoA();

        if (this->config.useJIT) {
            (void)JIT::cpuSupportsAVX2FMA();
            (void)JIT::cpuSupportsAVX512F();
            #pragma omp parallel
            {
                (void)JIT::threadArena();
            }
        }

        parseOperators(allowedOpStrings);
        initPopulation();
    }

    SymbolicRegression(const SymbolicRegression&) = delete;
    SymbolicRegression& operator=(const SymbolicRegression&) = delete;

    Individual run() {
        using SteadyClock = std::chrono::steady_clock;
        auto elapsedSec = [](SteadyClock::time_point t0) {
            return std::chrono::duration<double>(SteadyClock::now() - t0).count();
        };

        stats_ = SRStats{};
        const auto tRunStart = SteadyClock::now();

        if (config.verbose && config.useJIT) {
            SIMDMode resolved = config.simdMode;
            if (resolved == SIMDMode::AUTO) {
                resolved = JIT::cpuSupportsAVX512F() ? SIMDMode::AVX512_FMA
                         : JIT::cpuSupportsAVX2FMA() ? SIMDMode::AVX2_FMA
                                                     : SIMDMode::SCALAR_SSE2;
            }
            const bool arenaOk = JIT::threadArena()->isValid();
            std::cout << "[SR] JIT FUSED_SSE ativo: mode=" << JIT::modeName(resolved)
                      << " | fma=" << (config.enableFMA ? "ON" : "OFF")
                      << " | arena=" << (arenaOk ? "ON" : "FALLBACK") << '\n';
        }

        double bestFitnessEver = -std::numeric_limits<double>::infinity();
        int stagnantGens = 0;

        for (int gen = 0; gen < config.maxGenerations; ++gen) {
            ++stats_.generationsRun;

            auto tSimp = SteadyClock::now();
            simplifyPopulation();
            double simpTime = elapsedSec(tSimp);
            stats_.simpSec += simpTime;

            auto tOpt = SteadyClock::now();
            optimizeCoefficients();
            double optTime = elapsedSec(tOpt);
            stats_.optSec += optTime;

            auto tFit = SteadyClock::now();
            updateFitness();
            double fitTime = elapsedSec(tFit);
            stats_.fitSec += fitTime;

            auto tSort = SteadyClock::now();
            sortIndividuals();
            double sortTime = elapsedSec(tSort);
            stats_.sortSec += sortTime;

            if (config.verbose) {
                std::cout << "===================================================================\n"
                          << "Generation " << gen << '\n'
                          << "Best           : " << population[0].ast->getString() << '\n'
                          << "Cost (MSE)     : " << population[0].cost << '\n'
                          << "Fitness (-BIC) : " << population[0].fitness
                          << " (leafs=" << population[0].nleafs
                          << ", consts=" << population[0].nconstants << ")\n"
                          << "Timings (s)    : simp=" << simpTime
                          << " | opt=" << optTime
                          << " | fit=" << fitTime
                          << " | sort=" << sortTime << '\n';
            }

            if (population[0].cost <= config.targetCost) {
                if (config.verbose) {
                    std::cout << "Converged at generation " << gen << ".\n";
                }
                break;
            }

            if (config.earlyStopPatience > 0) {
                if (population[0].fitness > bestFitnessEver + 1e-4) {
                    bestFitnessEver = population[0].fitness;
                    stagnantGens = 0;
                } else if (++stagnantGens >= config.earlyStopPatience) {
                    if (config.verbose) {
                        std::cout << "Early stopping at generation " << gen
                                  << " (" << stagnantGens << " gens without improvement).\n";
                    }
                    break;
                }
            }

            if (gen + 1 < config.maxGenerations) {
                auto tCross = SteadyClock::now();
                crossPopulation();
                stats_.crossSec += elapsedSec(tCross);
            }
        }

        stats_.totalSec = elapsedSec(tRunStart);
        return population[0];
    }

    const Individual& bestIndividual() const { return population.front(); }
    const SRStats& stats() const noexcept { return stats_; }

private:
    SRConfig config;
    SRStats stats_;
    std::vector<Individual> population;
    std::vector<std::vector<double>> X;
    std::vector<double> Y;
    std::vector<std::vector<double>> X_cols_;
    std::vector<const double*> X_ptrs_;
    std::vector<OpType> allowedOperators;
    std::vector<std::string> vars;

    void buildSoA() {
        const std::size_t nSamples = X.size();
        const std::size_t nVars = vars.size();
        X_cols_.assign(nVars, std::vector<double>(nSamples));
        X_ptrs_.resize(nVars);
        for (std::size_t j = 0; j < nVars; ++j) {
            for (std::size_t i = 0; i < nSamples; ++i) {
                X_cols_[j][i] = X[i][j];
            }
            X_ptrs_[j] = X_cols_[j].data();
        }
    }

    static std::mt19937& threadRng() {
        thread_local std::mt19937 rng([] {
            std::random_device rd;
            std::seed_seq seq{
                rd(), rd(),
                static_cast<unsigned int>(omp_get_thread_num()),
                static_cast<unsigned int>(
                    std::chrono::steady_clock::now().time_since_epoch().count())
            };
            return std::mt19937(seq);
        }());
        return rng;
    }

    void parseOperators(const std::vector<std::string>& opStrings) {
        allowedOperators.clear();
        for (const auto& op : opStrings) {
            if (op == "+")      allowedOperators.push_back(OpType::ADD);
            else if (op == "-") allowedOperators.push_back(OpType::SUB);
            else if (op == "*") allowedOperators.push_back(OpType::MUL);
            else if (op == "/") allowedOperators.push_back(OpType::DIV);
        }
        if (allowedOperators.empty()) {
            allowedOperators = {OpType::ADD, OpType::SUB, OpType::MUL, OpType::DIV};
        }
    }

    void initPopulation() {
        population.clear();
        population.reserve(static_cast<std::size_t>(config.populationSize));

        auto& rng = threadRng();
        std::uniform_int_distribution<int> depthDist(config.minInitDepth, config.maxInitDepth);

        for (int i = 0; i < config.populationSize; ++i) {
            int maxD = depthDist(rng);
            BaseNode* root = randomNode(config.minInitDepth, maxD, 0, rng);
            population.emplace_back(root);
        }
    }

    static BaseNode* makeBinaryNode(OpType op, BaseNode* a, BaseNode* b) {
        switch (op) {
            case OpType::ADD: return new AddNode(a, b);
            case OpType::SUB: return new SubNode(a, b);
            case OpType::MUL: return new MulNode(a, b);
            case OpType::DIV: return new DivNode(a, b);
            default: throw std::invalid_argument("Invalid binary operator");
        }
    }

    BaseNode* randomNode(int minDepth, int maxDepth, int currDepth, std::mt19937& rng) const {
        OpType chosen;
        if (currDepth >= maxDepth) {
            chosen = std::bernoulli_distribution(0.5)(rng) ? OpType::CONST : OpType::VAR;
        } else if (currDepth < minDepth) {
            std::uniform_int_distribution<std::size_t> opDist(0, allowedOperators.size() - 1);
            chosen = allowedOperators[opDist(rng)];
        } else {
            const std::size_t totalChoices = allowedOperators.size() + 2;
            std::uniform_int_distribution<std::size_t> dist(0, totalChoices - 1);
            std::size_t pick = dist(rng);
            if (pick < allowedOperators.size()) {
                chosen = allowedOperators[pick];
            } else {
                chosen = (pick == allowedOperators.size()) ? OpType::CONST : OpType::VAR;
            }
        }

        if (chosen == OpType::CONST) {
            std::uniform_real_distribution<double> valDist(-5.0, 5.0);
            return new ConstantNode(valDist(rng), -1);
        }
        if (chosen == OpType::VAR) {
            std::uniform_int_distribution<std::size_t> varDist(0, vars.size() - 1);
            return new VariableNode(static_cast<int>(varDist(rng)));
        }

        BaseNode* left = randomNode(minDepth, maxDepth, currDepth + 1, rng);
        BaseNode* right = randomNode(minDepth, maxDepth, currDepth + 1, rng);
        return makeBinaryNode(chosen, left, right);
    }

    double calculateMSEExact(const Individual& ind, const std::vector<double>& coeffs) const {
        const std::size_t n = X.size();
        double sse = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double pred = ind.ast->avail(coeffs, X[i]);
            const double diff = pred - Y[i];
            sse += diff * diff;
        }
        return std::isfinite(sse)
                   ? (sse / static_cast<double>(n))
                   : std::numeric_limits<double>::infinity();
    }

    void simplifyPopulation() {
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(population.size()); ++i) {
            if (population[i].dirty) {
                population[i].simplify();
                population[i].costValid = false;
            }
        }
    }

    void optimizeCoefficients() {
        if (config.lbfgsMaxIter <= 0) return;
        using SteadyClock = std::chrono::steady_clock;
        const std::size_t n = X.size();
        const double* yPtr = Y.data();

        double bestKnownCost = std::numeric_limits<double>::infinity();
        for (const auto& ind : population) {
            if (std::isfinite(ind.cost) && ind.cost < bestKnownCost) {
                bestKnownCost = ind.cost;
            }
        }

        // Identifica indices dos top-K candidatos elegiveis por MSE inicial rapido
        struct CandRef {
            int idx;
            double estMse;
        };
        std::vector<CandRef> candidates;
        candidates.reserve(population.size());

        std::vector<double> initialMses(population.size(), std::numeric_limits<double>::infinity());
        std::vector<std::vector<double>> initialCoeffsList(population.size());

        double totalCompileSec = 0.0;
        double totalEvalSec = 0.0;
        std::uint64_t totalCompiles = 0;
        std::uint64_t totalEvals = 0;
        std::uint64_t totalLbfgs = 0;

        // Fase 1: avalia initialMSE uma vez e filtra candidatos muito ruins
        #pragma omp parallel reduction(+:totalCompileSec, totalEvalSec, totalCompiles, totalEvals)
        {
            std::vector<CandRef> localCands;
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < static_cast<int>(population.size()); ++i) {
                Individual& ind = population[i];
                if (!ind.dirty || ind.nconstants == 0) continue;

                initialCoeffsList[i] = ind.getConstants();
                double m0 = std::numeric_limits<double>::infinity();

                if (config.useJIT) {
                    try {
                        auto tC = SteadyClock::now();
                        JIT jit = JIT::compileMSE(ind.ast, vars, config.simdMode, config.enableFMA);
                        totalCompileSec += std::chrono::duration<double>(SteadyClock::now() - tC).count();
                        ++totalCompiles;

                        auto tE = SteadyClock::now();
                        m0 = jit.evalMSE(X_ptrs_.data(), initialCoeffsList[i].data(), yPtr, n);
                        totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                        ++totalEvals;
                    } catch (const std::runtime_error&) {
                        auto tE = SteadyClock::now();
                        m0 = calculateMSEExact(ind, initialCoeffsList[i]);
                        totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                        ++totalEvals;
                    }
                } else {
                    auto tE = SteadyClock::now();
                    m0 = calculateMSEExact(ind, initialCoeffsList[i]);
                    totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                    ++totalEvals;
                }

                initialMses[i] = m0;

                const bool wayTooBad =
                    std::isfinite(bestKnownCost) &&
                    config.lbfgsSkipFactor > 0.0 &&
                    (!std::isfinite(m0) || m0 > bestKnownCost * config.lbfgsSkipFactor);

                if (wayTooBad) {
                    // Sem L-BFGS: reaproveita m0 diretamente
                    ind.cost = m0;
                    ind.costValid = true;
                } else if (std::isfinite(m0)) {
                    localCands.push_back({i, m0});
                } else {
                    ind.cost = m0;
                    ind.costValid = true;
                }
            }

            #pragma omp critical
            {
                candidates.insert(candidates.end(), localCands.begin(), localCands.end());
            }
        }

        if (candidates.empty()) {
            stats_.jitCompileThreadSec += totalCompileSec;
            stats_.kernelEvalThreadSec += totalEvalSec;
            stats_.jitCompilations += totalCompiles;
            stats_.kernelEvaluations += totalEvals;
            return;
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const CandRef& a, const CandRef& b) { return a.estMse < b.estMse; });

        std::vector<bool> isTopK(population.size(), false);
        const int kLimit = std::min<int>(config.lbfgsTopK, static_cast<int>(candidates.size()));
        for (int k = 0; k < kLimit; ++k) {
            isTopK[candidates[static_cast<std::size_t>(k)].idx] = true;
        }

        const int probeIter = std::clamp(config.lbfgsProbeIter, 1, config.lbfgsMaxIter);

        // Fase 2: L-BFGS com sonda curta e promocao para candidatos bons/promissores
        #pragma omp parallel reduction(+:totalCompileSec, totalEvalSec, totalCompiles, totalEvals, totalLbfgs)
        {
            #pragma omp for schedule(dynamic)
            for (std::size_t cIdx = 0; cIdx < candidates.size(); ++cIdx) {
                const int i = candidates[cIdx].idx;
                Individual& ind = population[i];
                const double initialMSE = initialMses[i];
                const auto& initialCoeffs = initialCoeffsList[i];

                double optimizedMSE = std::numeric_limits<double>::infinity();
                std::vector<double> optimizedCoeffs;

                auto runBoundedLbfgs = [&](auto&& exactMSEFunc) {
                    auto lbfgsFunc = [&](const std::vector<double>& coeffs) -> double {
                        const double m = exactMSEFunc(coeffs);
                        return std::isfinite(m) ? m : 1e30;
                    };

                    if (isTopK[i] || probeIter >= config.lbfgsMaxIter) {
                        ++totalLbfgs;
                        optimizedCoeffs = lbgfs::L_bfgs(
                            lbfgsFunc, initialCoeffs, config.lbfgsMaxIter, config.lbfgsHistory).first;
                    } else {
                        ++totalLbfgs;
                        auto probeCoeffs = lbgfs::L_bfgs(
                            lbfgsFunc, initialCoeffs, probeIter, config.lbfgsHistory).first;

                        bool probeValid = (probeCoeffs.size() == initialCoeffs.size());
                        for (double v : probeCoeffs) {
                            if (!std::isfinite(v)) {
                                probeValid = false;
                                break;
                            }
                        }

                        double probeMSE = probeValid ? exactMSEFunc(probeCoeffs)
                                                     : std::numeric_limits<double>::infinity();
                        const bool improvedEnough =
                            std::isfinite(probeMSE) &&
                            probeMSE <= initialMSE * (1.0 - config.lbfgsImproveRatio);

                        if (improvedEnough && probeIter < config.lbfgsMaxIter) {
                            ++totalLbfgs;
                            optimizedCoeffs = lbgfs::L_bfgs(
                                lbfgsFunc, probeCoeffs, config.lbfgsMaxIter, config.lbfgsHistory).first;
                        } else {
                            optimizedCoeffs = std::move(probeCoeffs);
                            optimizedMSE = probeMSE;
                        }
                    }

                    bool valid = (optimizedCoeffs.size() == initialCoeffs.size());
                    for (double v : optimizedCoeffs) {
                        if (!std::isfinite(v)) {
                            valid = false;
                            break;
                        }
                    }
                    if (valid && !std::isfinite(optimizedMSE)) {
                        optimizedMSE = exactMSEFunc(optimizedCoeffs);
                    }
                };

                bool usedJIT = false;
                if (config.useJIT) {
                    try {
                        auto tC = SteadyClock::now();
                        JIT jit = JIT::compileMSE(ind.ast, vars, config.simdMode, config.enableFMA);
                        totalCompileSec += std::chrono::duration<double>(SteadyClock::now() - tC).count();
                        ++totalCompiles;
                        usedJIT = true;

                        runBoundedLbfgs([&](const std::vector<double>& coeffs) -> double {
                            auto tE = SteadyClock::now();
                            double mse = jit.evalMSE(X_ptrs_.data(), coeffs.data(), yPtr, n);
                            totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                            ++totalEvals;
                            return mse;
                        });
                    } catch (const std::runtime_error&) {
                        usedJIT = false;
                    }
                }

                if (!usedJIT) {
                    runBoundedLbfgs([&](const std::vector<double>& coeffs) -> double {
                        auto tE = SteadyClock::now();
                        double mse = calculateMSEExact(ind, coeffs);
                        totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                        ++totalEvals;
                        return mse;
                    });
                }

                if (std::isfinite(optimizedMSE) && optimizedMSE < initialMSE) {
                    ind.setConstants(optimizedCoeffs);
                    const bool changed = ind.simplify();
                    ind.cost = optimizedMSE;
                    ind.costValid = !changed;
                } else {
                    ind.cost = initialMSE;
                    ind.costValid = true;
                }
            }
        }

        stats_.jitCompileThreadSec += totalCompileSec;
        stats_.kernelEvalThreadSec += totalEvalSec;
        stats_.jitCompilations += totalCompiles;
        stats_.kernelEvaluations += totalEvals;
        stats_.lbfgsCalls += totalLbfgs;
    }
    
    void updateFitness() {
        using SteadyClock = std::chrono::steady_clock;
        const double n = static_cast<double>(X.size());
        const double logN = std::log(std::max(n, 2.0));

        double totalCompileSec = 0.0;
        double totalEvalSec = 0.0;
        std::uint64_t totalCompiles = 0;
        std::uint64_t totalEvals = 0;

        #pragma omp parallel reduction(+:totalCompileSec, totalEvalSec, totalCompiles, totalEvals)
        {
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < static_cast<int>(population.size()); ++i) {
                Individual& ind = population[i];
                if (!ind.dirty) continue;

                if (!ind.costValid) {
                    if (config.useJIT) {
                        try {
                            auto tC = SteadyClock::now();
                            JIT jit = JIT::compileMSE(ind.ast, vars, config.simdMode, config.enableFMA);
                            totalCompileSec += std::chrono::duration<double>(SteadyClock::now() - tC).count();
                            ++totalCompiles;

                            auto tE = SteadyClock::now();
                            ind.cost = jit.evalMSE(X_ptrs_.data(), Y.data(), X.size());
                            totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                            ++totalEvals;
                            ind.costValid = true;
                        } catch (const std::runtime_error&) {
                            auto tE = SteadyClock::now();
                            ind.computeCost(X, Y);
                            totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                            ++totalEvals;
                        }
                    } else {
                        auto tE = SteadyClock::now();
                        ind.computeCost(X, Y);
                        totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                        ++totalEvals;
                    }
                }

                if (!std::isfinite(ind.cost)) {
                    ind.fitness = -std::numeric_limits<double>::infinity();
                } else {
                    const double mseSafe = std::max(ind.cost, 1e-16);
                    const double bic = n * std::log(mseSafe)
                                     + config.parsimonyWeight * static_cast<double>(ind.nleafs) * logN;
                    ind.fitness = -bic;
                }
                ind.dirty = false;
            }
        }

        stats_.jitCompileThreadSec += totalCompileSec;
        stats_.kernelEvalThreadSec += totalEvalSec;
        stats_.jitCompilations += totalCompiles;
        stats_.kernelEvaluations += totalEvals;
    }

    void sortIndividuals() {
        std::sort(population.begin(), population.end(),
                  [](const Individual& lhs, const Individual& rhs) {
                      return lhs.getFitness() > rhs.getFitness();
                  });
    }

    std::size_t tournamentSelection(std::mt19937& rng) const {
        std::uniform_int_distribution<std::size_t> dist(0, population.size() - 1);
        std::size_t bestIdx = dist(rng);
        double bestFit = population[bestIdx].fitness;

        for (int i = 1; i < config.tournamentSize; ++i) {
            std::size_t candidate = dist(rng);
            if (population[candidate].fitness > bestFit) {
                bestFit = population[candidate].fitness;
                bestIdx = candidate;
            }
        }
        return bestIdx;
    }

    std::pair<Individual, Individual> crossover(const Individual& p1,
                                                const Individual& p2,
                                                std::mt19937& rng) const {
        Individual c1(p1);
        Individual c2(p2);

        auto slots1 = c1.collectSlots();
        auto slots2 = c2.collectSlots();
        if (slots1.empty() || slots2.empty()) {
            return {std::move(c1), std::move(c2)};
        }

        std::uniform_int_distribution<std::size_t> d1(0, slots1.size() - 1);
        std::uniform_int_distribution<std::size_t> d2(0, slots2.size() - 1);

        constexpr int maxAttempts = 8;
        for (int attempt = 0; attempt < maxAttempts; ++attempt) {
            const NodeSlot& s1 = slots1[d1(rng)];
            const NodeSlot& s2 = slots2[d2(rng)];

            if (s1.depth + s2.subtreeHeight <= config.maxTreeDepth &&
                s2.depth + s1.subtreeHeight <= config.maxTreeDepth) {
                std::swap(*s1.ptr, *s2.ptr);
                c1.updateTreeStats();
                c2.updateTreeStats();
                c1.dirty = true;
                c2.dirty = true;
                c1.costValid = false;
                c2.costValid = false;
                break;
            }
        }

        return {std::move(c1), std::move(c2)};
    }

    void mutate(Individual& ind, std::mt19937& rng) const {
        auto slots = ind.collectSlots();
        if (slots.empty()) return;

        std::uniform_real_distribution<double> actionDist(0.0, 1.0);
        const double roll = actionDist(rng);

        bool applied = false;

        if (roll < config.hoistMutationProb) {
            std::vector<std::size_t> internalIdx;
            internalIdx.reserve(slots.size());
            for (std::size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].subtreeHeight > 0) {
                    internalIdx.push_back(i);
                }
            }

            if (!internalIdx.empty()) {
                std::uniform_int_distribution<std::size_t> pickDist(0, internalIdx.size() - 1);
                const NodeSlot& target = slots[internalIdx[pickDist(rng)]];
                BaseNode* current = *target.ptr;

                if (auto* bin = dynamic_cast<BinaryNode*>(current)) {
                    bool keepLeft = std::bernoulli_distribution(0.5)(rng);
                    BaseNode* kept = keepLeft ? bin->left : bin->right;
                    BaseNode* discarded = keepLeft ? bin->right : bin->left;
                    bin->left = nullptr;
                    bin->right = nullptr;
                    delete bin;
                    Individual::destroyAST(discarded);
                    *target.ptr = kept;
                    applied = true;
                } else if (auto* un = dynamic_cast<UnaryNode*>(current)) {
                    BaseNode* kept = un->child;
                    un->child = nullptr;
                    delete un;
                    *target.ptr = kept;
                    applied = true;
                }
            }
        }

        if (!applied && roll < config.hoistMutationProb + config.subtreeMutationProb) {
            std::uniform_int_distribution<std::size_t> slotDist(0, slots.size() - 1);
            const NodeSlot& target = slots[slotDist(rng)];
            int remainingDepth = std::max(0, config.maxTreeDepth - target.depth);
            int maxSubtreeDepth = std::min(3, remainingDepth);
            Individual::destroyAST(*target.ptr);
            *target.ptr = randomNode(0, maxSubtreeDepth, 0, rng);
            applied = true;
        }

        if (!applied) {
            std::uniform_int_distribution<std::size_t> slotDist(0, slots.size() - 1);
            const NodeSlot& target = slots[slotDist(rng)];
            BaseNode* current = *target.ptr;

            if (auto* bin = dynamic_cast<BinaryNode*>(current)) {
                if (allowedOperators.size() > 1) {
                    std::uniform_int_distribution<std::size_t> opDist(
                        0, allowedOperators.size() - 1);
                    OpType newOp = allowedOperators[opDist(rng)];
                    BaseNode* replacement = makeBinaryNode(newOp, bin->left, bin->right);
                    bin->left = nullptr;
                    bin->right = nullptr;
                    delete bin;
                    *target.ptr = replacement;
                }
            } else if (auto* c = dynamic_cast<ConstantNode*>(current)) {
                if (std::bernoulli_distribution(0.8)(rng)) {
                    std::normal_distribution<double> noise(0.0, 1.0);
                    c->value += noise(rng);
                } else {
                    std::uniform_int_distribution<std::size_t> varDist(0, vars.size() - 1);
                    delete c;
                    *target.ptr = new VariableNode(static_cast<int>(varDist(rng)));
                }
            } else if (auto* v = dynamic_cast<VariableNode*>(current)) {
                if (vars.size() > 1 && std::bernoulli_distribution(0.5)(rng)) {
                    std::uniform_int_distribution<std::size_t> varDist(0, vars.size() - 1);
                    v->id = static_cast<int>(varDist(rng));
                } else {
                    std::uniform_real_distribution<double> valDist(-5.0, 5.0);
                    delete v;
                    *target.ptr = new ConstantNode(valDist(rng), -1);
                }
            }
        }

        ind.updateTreeStats();
        ind.dirty = true;
        ind.costValid = false;
    }

    void crossPopulation() {
        const std::size_t popSize = static_cast<std::size_t>(config.populationSize);
        const std::size_t maxElites = static_cast<std::size_t>(config.elitismCount);
        const std::size_t nImmigrants = std::min(
            popSize - maxElites,
            static_cast<std::size_t>(std::round(popSize * config.immigrantRate)));

        std::vector<Individual> nextPop;
        nextPop.reserve(popSize);

        std::unordered_set<std::string> seenElites;
        for (const auto& ind : population) {
            if (nextPop.size() >= maxElites) break;
            std::string repr = ind.ast->getString();
            if (seenElites.insert(repr).second) {
                nextPop.push_back(ind);
            }
        }

        auto& rng = threadRng();

        const int immMin = std::min(config.minInitDepth, 1);
        const int immMax = std::max(immMin, std::min(3, config.maxInitDepth));
        std::uniform_int_distribution<int> immDepthDist(immMin, immMax);
        for (std::size_t i = 0; i < nImmigrants && nextPop.size() < popSize; ++i) {
            nextPop.emplace_back(randomNode(immMin, immDepthDist(rng), 0, rng));
        }

        std::bernoulli_distribution mutDist(config.mutationRate);
        while (nextPop.size() < popSize) {
            std::size_t p1 = tournamentSelection(rng);
            std::size_t p2 = tournamentSelection(rng);
            if (p1 == p2) {
                p2 = (p1 + 1) % popSize;
            }

            auto [child1, child2] = crossover(population[p1], population[p2], rng);

            if (mutDist(rng)) mutate(child1, rng);
            nextPop.push_back(std::move(child1));

            if (nextPop.size() < popSize) {
                if (mutDist(rng)) mutate(child2, rng);
                nextPop.push_back(std::move(child2));
            }
        }

        population = std::move(nextPop);
    }
};
