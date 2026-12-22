#include "sr.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <omp.h>
#include <cstdlib>

#include "tape_grad.h"
#include "lbfgs.h"
#include "bfgs.h"
#include "nelder_mead.h"
#include "utils.h"

namespace {

struct LbfgsDetailedBreakdown {
    double initScreenSec = 0.0;
    double sortPrepSec   = 0.0;
    double probeSec      = 0.0;
    double fullSec       = 0.0;
    double postApplySec  = 0.0;
    double jitCompileSec = 0.0;
    double kernelEvalSec = 0.0;

    std::uint64_t skippedNoConst    = 0;
    std::uint64_t skippedBadFactor  = 0;
    std::uint64_t enteredCandidates = 0;
    std::uint64_t topKDirectFull    = 0;
    std::uint64_t probeRuns         = 0;
    std::uint64_t probePromoted     = 0;
    std::uint64_t probeRejected     = 0;
    std::uint64_t fullRuns          = 0;
    std::uint64_t jitCompiles       = 0;
    std::uint64_t kernelEvals       = 0;
    std::uint64_t lbfgsCalls        = 0;
    std::uint64_t cacheHits         = 0;
    std::uint64_t cacheMisses       = 0;
    std::uint64_t cacheSkipped      = 0;
};

LbfgsDetailedBreakdown g_lastLbfgsBreakdown;

inline void toFloatCoeffs(const std::vector<double>& src, std::vector<float>& dst) {
    dst.resize(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

inline std::uint8_t optimizerBit(OptimizerType opt) noexcept {
    return static_cast<std::uint8_t>(1u << static_cast<unsigned>(opt));
}

// Gera chave canonica (toda constante vira "C") e coleta:
//  - outSlots: ponteiros para ConstantNode::value na ordem canonica
//  - outDfsOrder: indices originais 0..nconstants-1 (ordem DFS esquerda->direita,
//                 identica a Individual::getConstants()/setConstants())
bool canonicalizeSkeleton(BaseNode* node,
                          std::string& outKey,
                          std::vector<double*>& outSlots,
                          std::vector<std::size_t>& outDfsOrder,
                          std::size_t& dfsCursor,
                          int& nodeCount,
                          int maxNodes) {
    if (!node) return false;
    if (++nodeCount > maxNodes) return false;

    if (auto* c = dynamic_cast<ConstantNode*>(node)) {
        outKey = "C";
        outSlots.push_back(&c->value);
        outDfsOrder.push_back(dfsCursor++);
        return true;
    }
    if (auto* v = dynamic_cast<VariableNode*>(node)) {
        outKey = "v" + std::to_string(v->id);
        return true;
    }
    if (auto* u = dynamic_cast<UnaryNode*>(node)) {
        std::string subKey;
        if (!canonicalizeSkeleton(u->child, subKey, outSlots, outDfsOrder, dfsCursor, nodeCount, maxNodes)) {
            return false;
        }
        outKey = u->getIdentifier();
        outKey.push_back('(');
        outKey += subKey;
        outKey.push_back(')');
        return true;
    }
    if (auto* b = dynamic_cast<BinaryNode*>(node)) {
        // Visita left -> right antes de reordenar para manter dfsCursor identico a getConstants()
        std::string lKey, rKey;
        std::vector<double*> lSlots, rSlots;
        std::vector<std::size_t> lOrder, rOrder;
        if (!canonicalizeSkeleton(b->left, lKey, lSlots, lOrder, dfsCursor, nodeCount, maxNodes)) {
            return false;
        }
        if (!canonicalizeSkeleton(b->right, rKey, rSlots, rOrder, dfsCursor, nodeCount, maxNodes)) {
            return false;
        }

        const std::string op = b->getIdentifier();
        if ((op == "+" || op == "*") && lKey > rKey) {
            std::swap(lKey, rKey);
            std::swap(lSlots, rSlots);
            std::swap(lOrder, rOrder);
        }

        outKey = op;
        outKey.push_back('(');
        outKey += lKey;
        outKey.push_back(',');
        outKey += rKey;
        outKey.push_back(')');

        outSlots.insert(outSlots.end(), lSlots.begin(), lSlots.end());
        outSlots.insert(outSlots.end(), rSlots.begin(), rSlots.end());
        outDfsOrder.insert(outDfsOrder.end(), lOrder.begin(), lOrder.end());
        outDfsOrder.insert(outDfsOrder.end(), rOrder.begin(), rOrder.end());
        return true;
    }
    return false;
}

} // namespace

// =============================================================================
// SymbolicRegression::SkeletonCache (32 shards thread-safe)
// =============================================================================
struct SymbolicRegression::SkeletonCache {
    static constexpr std::size_t kShards = 32;

    struct Entry {
        double bestMse = std::numeric_limits<double>::infinity();
        std::vector<double> bestConsts;
        int attempts = 0;
        std::uint8_t triedOptMask = 0;
    };

    struct Shard {
        std::mutex mu;
        std::unordered_map<std::string, Entry> entries;
    };

    std::array<Shard, kShards> shards;
    int maxAttempts = 3;
    std::size_t maxEntriesPerShard = 2048;

    static std::size_t shardIndex(const std::string& key) noexcept {
        return std::hash<std::string>{}(key) & (kShards - 1);
    }

    void reset(int maxAtt, std::size_t maxEntriesTotal) {
        maxAttempts = std::max(1, maxAtt);
        maxEntriesPerShard = std::max<std::size_t>(1, (maxEntriesTotal + kShards - 1) / kShards);
        for (auto& s : shards) {
            std::lock_guard<std::mutex> lock(s.mu);
            s.entries.clear();
        }
    }

    bool tryLookupAndApply(const std::string& key,
                           std::uint8_t optBit,
                           double targetCost,
                           const std::vector<double*>& slots,
                           double& outMse) {
        Shard& s = shards[shardIndex(key)];
        std::lock_guard<std::mutex> lock(s.mu);
        auto it = s.entries.find(key);
        if (it == s.entries.end()) return false;

        const Entry& e = it->second;
        if (!std::isfinite(e.bestMse) || e.bestConsts.size() != slots.size()) {
            return false;
        }

        const bool alreadySolved = (e.bestMse <= targetCost);
        const bool budgetExhausted = (e.attempts >= maxAttempts) && ((e.triedOptMask & optBit) != 0);
        if (!alreadySolved && !budgetExhausted) {
            return false;
        }

        for (std::size_t k = 0; k < slots.size(); ++k) {
            *slots[k] = e.bestConsts[k];
        }
        outMse = e.bestMse;
        return true;
    }

    void recordFull(const std::string& key,
                    std::uint8_t optBit,
                    double mse,
                    const std::vector<double>* coeffs,
                    const std::vector<std::size_t>& dfsOrder) {
        // Permuta para a ordem canonica e valida finitude fora do lock
        std::vector<double> canonVals;
        bool hasValidData = (coeffs != nullptr) &&
                            std::isfinite(mse) &&
                            !dfsOrder.empty() &&
                            (coeffs->size() == dfsOrder.size());
        if (hasValidData) {
            canonVals.resize(dfsOrder.size());
            for (std::size_t k = 0; k < dfsOrder.size(); ++k) {
                const std::size_t srcIdx = dfsOrder[k];
                if (srcIdx >= coeffs->size() || !std::isfinite((*coeffs)[srcIdx])) {
                    hasValidData = false;
                    break;
                }
                canonVals[k] = (*coeffs)[srcIdx];
            }
        }

        Shard& s = shards[shardIndex(key)];
        std::lock_guard<std::mutex> lock(s.mu);
        auto it = s.entries.find(key);
        if (it == s.entries.end()) {
            if (s.entries.size() >= maxEntriesPerShard) {
                return;
            }
            it = s.entries.emplace(key, Entry{}).first;
        }

        Entry& e = it->second;
        ++e.attempts;
        e.triedOptMask |= optBit;
        if (hasValidData && mse < e.bestMse) {
            e.bestMse = mse;
            e.bestConsts = std::move(canonVals);
        }
    }
};

// =============================================================================
// Individual
// =============================================================================

Individual::Individual(BaseNode* root) : ast(root) {
    updateTreeStats();
}

Individual::~Individual() {
    destroyAST(ast);
}

Individual::Individual(const Individual& other)
    : ast(cloneAST(other.ast)),
      fitness(other.fitness),
      cost(other.cost),
      nleafs(other.nleafs),
      nnodes(other.nnodes),
      depth(other.depth),
      nconstants(other.nconstants),
      age(other.age),
      dirty(other.dirty),
      costValid(other.costValid) {}

Individual::Individual(Individual&& other) noexcept
    : ast(other.ast),
      fitness(other.fitness),
      cost(other.cost),
      nleafs(other.nleafs),
      nnodes(other.nnodes),
      depth(other.depth),
      nconstants(other.nconstants),
      age(other.age),
      dirty(other.dirty),
      costValid(other.costValid) {
    other.ast = nullptr;
}

Individual& Individual::operator=(const Individual& other) {
    if (this != &other) {
        Individual copy(other);
        swap(*this, copy);
    }
    return *this;
}

Individual& Individual::operator=(Individual&& other) noexcept {
    if (this != &other) {
        destroyAST(ast);
        ast = other.ast;
        fitness = other.fitness;
        cost = other.cost;
        nleafs = other.nleafs;
        nnodes = other.nnodes;
        depth = other.depth;
        nconstants = other.nconstants;
        age = other.age;
        dirty = other.dirty;
        costValid = other.costValid;
        other.ast = nullptr;
    }
    return *this;
}

void swap(Individual& a, Individual& b) noexcept {
    using std::swap;
    swap(a.ast, b.ast);
    swap(a.fitness, b.fitness);
    swap(a.cost, b.cost);
    swap(a.nleafs, b.nleafs);
    swap(a.nnodes, b.nnodes);
    swap(a.depth, b.depth);
    swap(a.nconstants, b.nconstants);
    swap(a.age, b.age);
    swap(a.dirty, b.dirty);
    swap(a.costValid, b.costValid);
}

std::vector<double> Individual::getConstants() const {
    std::vector<double> constants;
    constants.reserve(static_cast<std::size_t>(nconstants));
    collectConstants(ast, constants);
    return constants;
}

void Individual::setConstants(const std::vector<double>& constants) {
    std::size_t index = 0;
    setConstantsRecursive(ast, constants, index);
}

void Individual::updateTreeStats() {
    nleafs = 0;
    nnodes = 0;
    nconstants = 0;
    depth = computeStatsRecursive(ast, 0);
}

bool Individual::simplify() {
    const int oldNodes = nnodes;
    const int oldConsts = nconstants;
    simplifyBottomUp(ast);
    updateTreeStats();
    return (nnodes != oldNodes) || (nconstants != oldConsts);
}

void Individual::computeCost(const std::vector<std::vector<double>>& X,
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

void Individual::computeCost(const std::vector<std::vector<float>>& X,
                             const std::vector<float>& Y) {
    const std::size_t n = X.size();
    float sse = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        const float pred = ast->avail(X[i]);
        const float diff = pred - Y[i];
        sse += diff * diff;
    }
    cost = std::isfinite(sse)
               ? static_cast<double>(sse / static_cast<float>(n))
               : std::numeric_limits<double>::infinity();
    costValid = true;
}

void Individual::computeCostJIT(const std::vector<std::string>& vars,
                                const double* const* X_ptrs,
                                const std::vector<double>& Y,
                                SIMDMode simdMode,
                                bool enableFMA) {
    JIT jit = JIT::compileMSE(ast, vars, simdMode, enableFMA, false, Precision::F64);
    cost = jit.evalMSE(X_ptrs, Y.data(), Y.size());
    costValid = true;
}

void Individual::computeCostJIT(const std::vector<std::string>& vars,
                                const float* const* X_ptrs,
                                const std::vector<float>& Y,
                                SIMDMode simdMode,
                                bool enableFMA) {
    JIT jit = JIT::compileMSE(ast, vars, simdMode, enableFMA, false, Precision::F32);
    cost = static_cast<double>(jit.evalMSE(X_ptrs, Y.data(), Y.size()));
    costValid = true;
}

std::vector<NodeSlot> Individual::collectSlots() {
    std::vector<NodeSlot> slots;
    slots.reserve(static_cast<std::size_t>(nnodes));
    collectSlotsRecursive(ast, 0, slots);
    return slots;
}

void Individual::destroyAST(BaseNode* node) noexcept {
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

BaseNode* Individual::cloneAST(const BaseNode* node) {
    if (!node) return nullptr;

    if (auto* n = dynamic_cast<const AddNode*>(node))    return new AddNode(cloneAST(n->left), cloneAST(n->right));
    if (auto* n = dynamic_cast<const SubNode*>(node))    return new SubNode(cloneAST(n->left), cloneAST(n->right));
    if (auto* n = dynamic_cast<const MulNode*>(node))    return new MulNode(cloneAST(n->left), cloneAST(n->right));
    if (auto* n = dynamic_cast<const DivNode*>(node))    return new DivNode(cloneAST(n->left), cloneAST(n->right));
    if (auto* n = dynamic_cast<const PowNode*>(node))    return new PowNode(cloneAST(n->left), cloneAST(n->right));

    if (auto* n = dynamic_cast<const NegNode*>(node))    return new NegNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const AbsNode*>(node))    return new AbsNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const SquareNode*>(node)) return new SquareNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const CubeNode*>(node))   return new CubeNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const SqrtNode*>(node))   return new SqrtNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const InvNode*>(node))    return new InvNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const ReluNode*>(node))   return new ReluNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const ExpNode*>(node))    return new ExpNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const LogNode*>(node))    return new LogNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const SinNode*>(node))    return new SinNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const CosNode*>(node))    return new CosNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const TanhNode*>(node))   return new TanhNode(cloneAST(n->child));
    if (auto* n = dynamic_cast<const ErfNode*>(node))    return new ErfNode(cloneAST(n->child));

    if (auto* n = dynamic_cast<const VariableNode*>(node)) return new VariableNode(n->id);
    if (auto* n = dynamic_cast<const ConstantNode*>(node)) return new ConstantNode(n->value, n->id);
    throw std::runtime_error("Unsupported AST node type in cloneAST");
}

std::string Individual::canonicalKey(const BaseNode* node) {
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
    if (auto* n = dynamic_cast<const PowNode*>(node)) {
        return "(^" + canonicalKey(n->left) + "," + canonicalKey(n->right) + ")";
    }
    if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
        return "(" + un->getIdentifier() + "(" + canonicalKey(un->child) + "))";
    }
    return node->getString();
}

bool Individual::simplifyUnary(BaseNode*& node) {
    auto* un = dynamic_cast<UnaryNode*>(node);
    if (!un || !un->child) return false;

    if (auto* c = dynamic_cast<ConstantNode*>(un->child)) {
        const double val = un->operate(c->value);
        if (std::isfinite(val)) {
            destroyAST(node);
            node = new ConstantNode(val, -1);
            return true;
        }
        return false;
    }

    auto replaceWithGrandchild = [&](UnaryNode* outer, UnaryNode* inner) {
        BaseNode* kept = inner->child;
        inner->child = nullptr;
        outer->child = nullptr;
        delete inner;
        delete outer;
        node = kept;
    };

    auto unwrapInner = [&](UnaryNode* outer, UnaryNode* inner) {
        BaseNode* innerChild = inner->child;
        inner->child = nullptr;
        delete inner;
        outer->child = innerChild;
    };

    if (dynamic_cast<NegNode*>(un)) {
        if (auto* inner = dynamic_cast<NegNode*>(un->child)) {
            replaceWithGrandchild(un, inner);
            return true;
        }
    } else if (dynamic_cast<InvNode*>(un)) {
        if (auto* inner = dynamic_cast<InvNode*>(un->child)) {
            replaceWithGrandchild(un, inner);
            return true;
        }
    } else if (dynamic_cast<AbsNode*>(un)) {
        if (dynamic_cast<AbsNode*>(un->child) ||
            dynamic_cast<SquareNode*>(un->child) ||
            dynamic_cast<ExpNode*>(un->child)) {
            BaseNode* kept = un->child;
            un->child = nullptr;
            delete un;
            node = kept;
            return true;
        }
        if (auto* inner = dynamic_cast<NegNode*>(un->child)) {
            unwrapInner(un, inner);
            return true;
        }
    } else if (dynamic_cast<SquareNode*>(un)) {
        if (auto* inner = dynamic_cast<NegNode*>(un->child)) {
            unwrapInner(un, inner);
            return true;
        }
        if (auto* inner = dynamic_cast<AbsNode*>(un->child)) {
            unwrapInner(un, inner);
            return true;
        }
    } else if (dynamic_cast<ReluNode*>(un)) {
        if (dynamic_cast<ReluNode*>(un->child)) {
            BaseNode* kept = un->child;
            un->child = nullptr;
            delete un;
            node = kept;
            return true;
        }
    } else if (dynamic_cast<LogNode*>(un)) {
        if (auto* inner = dynamic_cast<ExpNode*>(un->child)) {
            replaceWithGrandchild(un, inner);
            return true;
        }
    } else if (dynamic_cast<SinNode*>(un) || dynamic_cast<TanhNode*>(un)) {
        if (auto* innerNeg = dynamic_cast<NegNode*>(un->child)) {
            BaseNode* x = innerNeg->child;
            innerNeg->child = nullptr;
            delete innerNeg;
            un->child = x;
            simplifyUnary(node);
            node = new NegNode(node);
            simplifyUnary(node);
            return true;
        }
        if (auto* innerMul = dynamic_cast<MulNode*>(un->child)) {
            auto* lc = dynamic_cast<ConstantNode*>(innerMul->left);
            auto* rc = dynamic_cast<ConstantNode*>(innerMul->right);
            ConstantNode* negConst = (lc && lc->value < -kZeroEps) ? lc
                                   : (rc && rc->value < -kZeroEps) ? rc
                                                                   : nullptr;
            if (negConst) {
                negConst->value = -negConst->value;
                if (std::abs(negConst->value - 1.0) <= kZeroEps) {
                    simplifyMul(un->child);
                }
                simplifyUnary(node);
                node = new NegNode(node);
                simplifyUnary(node);
                return true;
            }
        }
    } else if (dynamic_cast<CosNode*>(un)) {
        if (auto* innerNeg = dynamic_cast<NegNode*>(un->child)) {
            unwrapInner(un, innerNeg);
            simplifyUnary(node);
            return true;
        }
        if (auto* innerMul = dynamic_cast<MulNode*>(un->child)) {
            auto* lc = dynamic_cast<ConstantNode*>(innerMul->left);
            auto* rc = dynamic_cast<ConstantNode*>(innerMul->right);
            ConstantNode* negConst = (lc && lc->value < -kZeroEps) ? lc
                                   : (rc && rc->value < -kZeroEps) ? rc
                                                                   : nullptr;
            if (negConst) {
                negConst->value = -negConst->value;
                if (std::abs(negConst->value - 1.0) <= kZeroEps) {
                    simplifyMul(un->child);
                }
                simplifyUnary(node);
                return true;
            }
        }
    }
    return false;
}

bool Individual::simplifyPow(BaseNode*& node) {
    auto* p = dynamic_cast<PowNode*>(node);
    if (!p) return false;

    auto* lc = dynamic_cast<ConstantNode*>(p->left);
    auto* rc = dynamic_cast<ConstantNode*>(p->right);

    if (lc && rc) {
        const double val = p->operate(lc->value, rc->value);
        if (std::isfinite(val)) {
            destroyAST(node);
            node = new ConstantNode(val, -1);
            return true;
        }
        return false;
    }

    if (rc) {
        const double e = rc->value;
        if (std::abs(e) <= kZeroEps) {
            destroyAST(node);
            node = new ConstantNode(1.0, -1);
            return true;
        }
        if (std::abs(e - 1.0) <= kZeroEps) {
            BaseNode* kept = p->left;
            p->left = nullptr;
            destroyAST(node);
            node = kept;
            return true;
        }
        if (std::abs(e - 2.0) <= kZeroEps) {
            BaseNode* base = p->left;
            p->left = nullptr;
            destroyAST(node);
            node = new SquareNode(base);
            simplifyUnary(node);
            return true;
        }
        if (std::abs(e - 3.0) <= kZeroEps) {
            BaseNode* base = p->left;
            p->left = nullptr;
            destroyAST(node);
            node = new CubeNode(base);
            simplifyUnary(node);
            return true;
        }
        if (std::abs(e + 1.0) <= kZeroEps) {
            BaseNode* base = p->left;
            p->left = nullptr;
            destroyAST(node);
            node = new InvNode(base);
            simplifyUnary(node);
            return true;
        }
    }

    if (lc && std::abs(lc->value - 1.0) <= kZeroEps) {
        destroyAST(node);
        node = new ConstantNode(1.0, -1);
        return true;
    }
    return false;
}

void Individual::extractAddTerms(BaseNode* n, double sign, std::vector<LinearTerm>& terms) {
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
    } else if (auto* neg = dynamic_cast<NegNode*>(n)) {
        BaseNode* child = neg->child;
        neg->child = nullptr;
        delete neg;
        extractAddTerms(child, -sign, terms);
    } else if (auto* c = dynamic_cast<ConstantNode*>(n)) {
        terms.push_back({sign * c->value, nullptr});
        delete c;
    } else if (auto* m = dynamic_cast<MulNode*>(n)) {
        if (auto* lc = dynamic_cast<ConstantNode*>(m->left)) {
            const double v = lc->value;
            BaseNode* rest = m->right;
            m->left = nullptr;
            m->right = nullptr;
            delete lc;
            delete m;
            extractAddTerms(rest, sign * v, terms);
        } else if (auto* rc = dynamic_cast<ConstantNode*>(m->right)) {
            const double v = rc->value;
            BaseNode* rest = m->left;
            m->left = nullptr;
            m->right = nullptr;
            delete rc;
            delete m;
            extractAddTerms(rest, sign * v, terms);
        } else {
            terms.push_back({sign, m});
        }
    } else {
        terms.push_back({sign, n});
    }
}

void Individual::extractMulFactors(BaseNode* n,
                                   double& constProd,
                                   std::vector<BaseNode*>& factors,
                                   int divLiftDepth) {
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
    } else if (auto* neg = dynamic_cast<NegNode*>(n)) {
        BaseNode* child = neg->child;
        neg->child = nullptr;
        delete neg;
        constProd = -constProd;
        extractMulFactors(child, constProd, factors, divLiftDepth);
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

void Individual::simplifyMul(BaseNode*& node, int divLiftDepth) {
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

void Individual::collectMulFactorKeysReadOnly(const BaseNode* n, std::vector<std::string>& keys) {
    if (!n) return;
    if (auto* m = dynamic_cast<const MulNode*>(n)) {
        collectMulFactorKeysReadOnly(m->left, keys);
        collectMulFactorKeysReadOnly(m->right, keys);
    } else if (dynamic_cast<const ConstantNode*>(n)) {
        return;
    } else {
        keys.push_back(canonicalKey(n));
    }
}

void Individual::decomposeTermFactors(BaseNode* expr,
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

bool Individual::tryFactorCommonInAdd(std::vector<LinearTerm>& terms, BaseNode*& outNode) {
    thread_local int factorDepth = 0;
    if (factorDepth >= 2 || terms.size() < 2) return false;

    std::unordered_map<std::string, int> freq;
    for (const auto& t : terms) {
        if (!t.expr) return false;
        std::vector<std::string> keys;
        collectMulFactorKeysReadOnly(t.expr, keys);
        std::unordered_set<std::string> seenInTerm(keys.begin(), keys.end());
        for (const auto& k : seenInTerm) {
            ++freq[k];
        }
    }

    std::string bestKey;
    int bestCount = 1;
    for (const auto& kv : freq) {
        if (kv.second > bestCount ||
            (kv.second == bestCount && (bestKey.empty() || kv.first < bestKey))) {
            bestCount = kv.second;
            bestKey = kv.first;
        }
    }

    if (bestCount < 2 || bestKey.empty()) {
        return false;
    }

    struct TermDecomp {
        double coeff;
        std::vector<std::pair<std::string, BaseNode*>> factors;
    };

    const std::size_t m = terms.size();
    std::vector<TermDecomp> decomp(m);
    for (std::size_t i = 0; i < m; ++i) {
        double c = 1.0;
        std::vector<BaseNode*> fs;
        BaseNode* ownedExpr = terms[i].expr;
        terms[i].expr = nullptr;
        decomposeTermFactors(ownedExpr, terms[i].coeff, c, fs);
        decomp[i].coeff = c;
        decomp[i].factors.reserve(fs.size());
        for (BaseNode* f : fs) {
            decomp[i].factors.emplace_back(canonicalKey(f), f);
        }
        std::sort(decomp[i].factors.begin(), decomp[i].factors.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    terms.clear();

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

        BaseNode* built = new ConstantNode(td.coeff, -1);
        for (BaseNode* of : otherFactors) {
            built = new MulNode(built, of);
        }
        if (hasCommon) {
            factoredTerms.push_back(built);
        } else {
            remainingTerms.push_back(built);
        }
    }

    BaseNode* sumFactored = factoredTerms[0];
    for (std::size_t i = 1; i < factoredTerms.size(); ++i) {
        sumFactored = new AddNode(sumFactored, factoredTerms[i]);
    }

    BaseNode* result = new MulNode(commonFactor, sumFactored);
    for (BaseNode* rt : remainingTerms) {
        result = new AddNode(result, rt);
    }

    ++factorDepth;
    simplifyBottomUp(result);
    --factorDepth;

    outNode = result;
    return true;
}

void Individual::simplifyAddSub(BaseNode*& node) {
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
        if (auto* oneC = dynamic_cast<ConstantNode*>(at.expr)) {
            if (std::abs(oneC->value - 1.0) <= kZeroEps) {
                oneC->value = at.coeff;
                addends.push_back(oneC);
                continue;
            }
        }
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

double Individual::extractConstSumOnly(const BaseNode* n, double sign) {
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

BaseNode* Individual::scaleSubtree(BaseNode* n, double factor) {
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
    if (auto* neg = dynamic_cast<NegNode*>(n)) {
        BaseNode* child = neg->child;
        neg->child = nullptr;
        delete neg;
        return scaleSubtree(child, -factor);
    }
    return new MulNode(new ConstantNode(factor, -1), n);
}

bool Individual::simplifyDiv(BaseNode*& node) {
    auto* div = dynamic_cast<DivNode*>(node);
    if (!div) return false;

    auto* lc = dynamic_cast<ConstantNode*>(div->left);
    auto* rc = dynamic_cast<ConstantNode*>(div->right);

    // 1. Constante / Constante
    if (lc && rc) {
        const double val = div->operate(lc->value, rc->value);
        if (std::isfinite(val)) {
            destroyAST(node);
            node = new ConstantNode(val, -1);
            return true;
        }
        return false;
    }

    // 2. 0 / X -> 0
    if (lc && std::abs(lc->value) <= kZeroEps) {
        destroyAST(node);
        node = new ConstantNode(0.0, -1);
        return true;
    }

    // 3. X / 1 -> X
    if (rc && std::abs(rc->value - 1.0) <= kZeroEps) {
        BaseNode* kept = div->left;
        div->left = nullptr;
        destroyAST(node);
        node = kept;
        return true;
    }

    // 4. X / c -> (1/c) * X
    if (rc && std::isfinite(rc->value) && std::abs(rc->value) > kZeroEps) {
        const double invC = 1.0 / rc->value;
        if (std::isfinite(invC)) {
            BaseNode* num = div->left;
            div->left = nullptr;
            destroyAST(node);
            node = scaleSubtree(num, invC);
            simplifyBottomUp(node);
            return true;
        }
    }

    // 5. X / X -> 1
    if (canonicalKey(div->left) == canonicalKey(div->right)) {
        destroyAST(node);
        node = new ConstantNode(1.0, -1);
        return true;
    }

    // 6a. Divisao aninhada no denominador: A / (B / C) -> (A * C) / B
    if (auto* rDiv = dynamic_cast<DivNode*>(div->right)) {
        BaseNode* a = div->left;
        BaseNode* b = rDiv->left;
        BaseNode* c = rDiv->right;
        div->left = nullptr;
        div->right = nullptr;
        rDiv->left = nullptr;
        rDiv->right = nullptr;
        delete rDiv;
        delete div;

        node = new DivNode(new MulNode(a, c), b);
        simplifyBottomUp(node);
        return true;
    }

    // 6b. Divisao aninhada no numerador: (A / B) / C -> A / (B * C)
    if (auto* lDiv = dynamic_cast<DivNode*>(div->left)) {
        BaseNode* a = lDiv->left;
        BaseNode* b = lDiv->right;
        BaseNode* c = div->right;
        div->left = nullptr;
        div->right = nullptr;
        lDiv->left = nullptr;
        lDiv->right = nullptr;
        delete lDiv;
        delete div;

        node = new DivNode(a, new MulNode(b, c));
        simplifyBottomUp(node);
        return true;
    }

    // 6c. Reciproco no denominador: A / inv(B) -> A * B
    if (auto* rInv = dynamic_cast<InvNode*>(div->right)) {
        BaseNode* a = div->left;
        BaseNode* b = rInv->child;
        div->left = nullptr;
        div->right = nullptr;
        rInv->child = nullptr;
        delete rInv;
        delete div;

        node = new MulNode(a, b);
        simplifyBottomUp(node);
        return true;
    }

    // 6d. Reciproco no numerador: inv(A) / B -> 1 / (A * B)
    if (auto* lInv = dynamic_cast<InvNode*>(div->left)) {
        BaseNode* a = lInv->child;
        BaseNode* b = div->right;
        div->left = nullptr;
        div->right = nullptr;
        lInv->child = nullptr;
        delete lInv;
        delete div;

        node = new DivNode(new ConstantNode(1.0, -1), new MulNode(a, b));
        simplifyBottomUp(node);
        return true;
    }

    // 7. Cancelamento de fatores multiplicativos comuns
    if (dynamic_cast<MulNode*>(div->left) || dynamic_cast<MulNode*>(div->right)) {
        const std::string beforeKey = canonicalKey(div);

        double numConst = 1.0;
        double denConst = 1.0;
        std::vector<BaseNode*> numFactors;
        std::vector<BaseNode*> denFactors;

        BaseNode* rawLeft = div->left;
        BaseNode* rawRight = div->right;
        div->left = nullptr;
        div->right = nullptr;
        delete div;

        extractMulFactors(rawLeft, numConst, numFactors, 1);
        extractMulFactors(rawRight, denConst, denFactors, 1);

        if (!std::isfinite(numConst) || !std::isfinite(denConst) || std::abs(denConst) <= kZeroEps) {
            for (BaseNode* f : numFactors) destroyAST(f);
            for (BaseNode* f : denFactors) destroyAST(f);
            node = new ConstantNode(std::numeric_limits<double>::quiet_NaN(), -1);
            return true;
        }

        if (std::abs(numConst) <= kZeroEps) {
            for (BaseNode* f : numFactors) destroyAST(f);
            for (BaseNode* f : denFactors) destroyAST(f);
            node = new ConstantNode(0.0, -1);
            return true;
        }

        auto sortByKey = [](std::vector<BaseNode*>& vec) {
            std::vector<std::pair<std::string, BaseNode*>> keyed;
            keyed.reserve(vec.size());
            for (BaseNode* f : vec) keyed.emplace_back(canonicalKey(f), f);
            std::sort(keyed.begin(), keyed.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (std::size_t i = 0; i < keyed.size(); ++i) vec[i] = keyed[i].second;
            return keyed;
        };

        auto keyedNum = sortByKey(numFactors);
        auto keyedDen = sortByKey(denFactors);

        std::vector<BaseNode*> keptNum;
        std::vector<BaseNode*> keptDen;
        keptNum.reserve(keyedNum.size());
        keptDen.reserve(keyedDen.size());

        std::size_t i = 0;
        std::size_t j = 0;
        while (i < keyedNum.size() && j < keyedDen.size()) {
            if (keyedNum[i].first == keyedDen[j].first) {
                destroyAST(keyedNum[i].second);
                destroyAST(keyedDen[j].second);
                ++i;
                ++j;
            } else if (keyedNum[i].first < keyedDen[j].first) {
                keptNum.push_back(keyedNum[i].second);
                ++i;
            } else {
                keptDen.push_back(keyedDen[j].second);
                ++j;
            }
        }
        while (i < keyedNum.size()) keptNum.push_back(keyedNum[i++].second);
        while (j < keyedDen.size()) keptDen.push_back(keyedDen[j++].second);

        auto buildProd = [](double coeff, std::vector<BaseNode*>& factors) -> BaseNode* {
            if (!std::isfinite(coeff)) {
                for (BaseNode* f : factors) destroyAST(f);
                return new ConstantNode(std::numeric_limits<double>::quiet_NaN(), -1);
            }
            if (std::abs(coeff) <= kZeroEps) {
                for (BaseNode* f : factors) destroyAST(f);
                return new ConstantNode(0.0, -1);
            }
            if (factors.empty()) {
                return new ConstantNode(coeff, -1);
            }
            BaseNode* acc = factors[0];
            for (std::size_t k = 1; k < factors.size(); ++k) {
                acc = new MulNode(acc, factors[k]);
            }
            if (std::abs(coeff - 1.0) > kZeroEps) {
                acc = new MulNode(new ConstantNode(coeff, -1), acc);
            }
            return acc;
        };

        const double combinedConst = numConst / denConst;
        BaseNode* numNode = buildProd(combinedConst, keptNum);

        if (keptDen.empty()) {
            node = numNode;
            simplifyBottomUp(node);
        } else {
            BaseNode* denNode = buildProd(1.0, keptDen);
            node = new DivNode(numNode, denNode);
        }

        return canonicalKey(node) != beforeKey;
    }

    // 8. Normalizacao de denominador aditivo: N / (c + D) -> (N/c) / (1 + D/c)
    const double denConst = extractConstSumOnly(div->right, 1.0);
    if (std::isfinite(denConst) && std::abs(denConst) > 1e-8 && std::abs(denConst) < 1e30) {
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

            if (auto* newDiv = dynamic_cast<DivNode*>(node)) {
                simplifyBottomUp(newDiv->left);
                simplifyBottomUp(newDiv->right);
                if (auto* nrc = dynamic_cast<ConstantNode*>(newDiv->right)) {
                    if (std::abs(nrc->value - 1.0) <= kZeroEps) {
                        BaseNode* kept = newDiv->left;
                        newDiv->left = nullptr;
                        destroyAST(node);
                        node = kept;
                    }
                }
            }
            return true;
        }
    }

    return false;
}

void Individual::simplifyBottomUp(BaseNode*& node) {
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
        if (dynamic_cast<PowNode*>(bin)) {
            simplifyPow(node);
            return;
        }
    } else if (auto* un = dynamic_cast<UnaryNode*>(node)) {
        simplifyBottomUp(un->child);
        simplifyUnary(node);
    }
}

void Individual::collectConstants(const BaseNode* node, std::vector<double>& constants) {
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

void Individual::setConstantsRecursive(BaseNode* node,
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

int Individual::computeStatsRecursive(BaseNode* node, int currDepth) {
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

int Individual::collectSlotsRecursive(BaseNode*& node, int currDepth, std::vector<NodeSlot>& out) {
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

// =============================================================================
// SymbolicRegression
// =============================================================================

SymbolicRegression::~SymbolicRegression() = default;

SymbolicRegression::SymbolicRegression(const std::vector<std::string>& vars,
                                       const std::vector<std::string>& allowedOpStrings,
                                       std::vector<std::vector<double>> X,
                                       std::vector<double> Y,
                                       SRConfig config)
    : config(config), X(std::move(X)), Y(std::move(Y)), vars(vars) {
    if (this->X.empty() || this->X.size() != this->Y.size()) {
        throw std::invalid_argument("Dataset X/Y is empty or mismatched.");
    }
    if (this->vars.empty()) {
        throw std::invalid_argument("Variables list cannot be empty.");
    }
    for (const auto& row : this->X) {
        if (row.size() < this->vars.size()) {
            throw std::invalid_argument("Dataset row has fewer columns than vars.");
        }
    }

    buildSoAFromF64();
    initCommon(allowedOpStrings);
}

SymbolicRegression::SymbolicRegression(const std::vector<std::string>& vars,
                                       const std::vector<std::string>& allowedOpStrings,
                                       const std::vector<std::vector<float>>& Xf,
                                       const std::vector<float>& Yf,
                                       SRConfig config)
    : config(config), vars(vars) {
    if (Xf.empty() || Xf.size() != Yf.size()) {
        throw std::invalid_argument("Dataset X/Y is empty or mismatched.");
    }
    if (this->vars.empty()) {
        throw std::invalid_argument("Variables list cannot be empty.");
    }
    for (const auto& row : Xf) {
        if (row.size() < this->vars.size()) {
            throw std::invalid_argument("Dataset row has fewer columns than vars.");
        }
    }

    if (!this->config.mixedPrecision) {
        this->config.precision = Precision::F32;
    }

    buildSoAFromF32(Xf, Yf);
    initCommon(allowedOpStrings);
}

void SymbolicRegression::initCommon(const std::vector<std::string>& allowedOpStrings) {
    if (config.populationSize < 2) {
        throw std::invalid_argument("Population size must be at least 2.");
    }

    config.numIslands = std::max(1, config.numIslands);
    config.migrationInterval = std::max(0, config.migrationInterval);
    config.migrationCount = std::clamp(config.migrationCount, 0, config.populationSize);
    config.elitismCount = std::clamp(config.elitismCount, 0, config.populationSize);
    config.tournamentSize = std::clamp(config.tournamentSize, 1, config.populationSize);
    config.minInitDepth = std::max(0, config.minInitDepth);
    config.maxInitDepth = std::max(config.minInitDepth, config.maxInitDepth);
    config.maxTreeDepth = std::max(config.maxInitDepth, config.maxTreeDepth);
    config.maxIndividualAge = std::max(0, config.maxIndividualAge);
    config.cacheMaxAttempts = std::max(1, config.cacheMaxAttempts);
    config.cacheMaxNodes = std::max(1, config.cacheMaxNodes);
    config.cacheMaxConsts = std::max(1, config.cacheMaxConsts);

    skeletonCache_ = std::make_unique<SkeletonCache>();

    if (config.useJIT) {
        (void)JIT::cpuSupportsAVX2FMA();
        (void)JIT::cpuSupportsAVX512F();
        #pragma omp parallel
        {
            (void)JIT::threadArena();
        }
    }
    initRngs();
    parseOperators(allowedOpStrings);
    initPopulation();
    
}

void SymbolicRegression::buildSoAFromF64() {
    const std::size_t nSamples = X.size();
    const std::size_t nVars = vars.size();

    if (needsF64Buffers()) {
        X_cols_f64_.assign(nVars, std::vector<double>(nSamples));
        X_ptrs_f64_.resize(nVars);
        for (std::size_t j = 0; j < nVars; ++j) {
            for (std::size_t i = 0; i < nSamples; ++i) {
                X_cols_f64_[j][i] = X[i][j];
            }
            X_ptrs_f64_[j] = X_cols_f64_[j].data();
        }
    }

    if (needsF32Buffers()) {
        X_cols_f32_.assign(nVars, std::vector<float>(nSamples));
        X_ptrs_f32_.resize(nVars);
        for (std::size_t j = 0; j < nVars; ++j) {
            for (std::size_t i = 0; i < nSamples; ++i) {
                X_cols_f32_[j][i] = static_cast<float>(X[i][j]);
            }
            X_ptrs_f32_[j] = X_cols_f32_[j].data();
        }
        Y_f32_.resize(nSamples);
        for (std::size_t i = 0; i < nSamples; ++i) {
            Y_f32_[i] = static_cast<float>(Y[i]);
        }
    }
}

void SymbolicRegression::buildSoAFromF32(const std::vector<std::vector<float>>& Xf,
                                         const std::vector<float>& Yf) {
    const std::size_t nSamples = Xf.size();
    const std::size_t nVars = vars.size();

    X.assign(nSamples, std::vector<double>(nVars));
    Y.resize(nSamples);
    for (std::size_t i = 0; i < nSamples; ++i) {
        Y[i] = static_cast<double>(Yf[i]);
        for (std::size_t j = 0; j < nVars; ++j) {
            X[i][j] = static_cast<double>(Xf[i][j]);
        }
    }

    if (needsF32Buffers()) {
        X_cols_f32_.assign(nVars, std::vector<float>(nSamples));
        X_ptrs_f32_.resize(nVars);
        for (std::size_t j = 0; j < nVars; ++j) {
            for (std::size_t i = 0; i < nSamples; ++i) {
                X_cols_f32_[j][i] = Xf[i][j];
            }
            X_ptrs_f32_[j] = X_cols_f32_[j].data();
        }
        Y_f32_ = Yf;
    }

    if (needsF64Buffers()) {
        X_cols_f64_.assign(nVars, std::vector<double>(nSamples));
        X_ptrs_f64_.resize(nVars);
        for (std::size_t j = 0; j < nVars; ++j) {
            for (std::size_t i = 0; i < nSamples; ++i) {
                X_cols_f64_[j][i] = X[i][j];
            }
            X_ptrs_f64_[j] = X_cols_f64_[j].data();
        }
    }
}

void SymbolicRegression::initRngs() {
    std::seed_seq globalSeq{
        config.seed,
        0xA5A5A5A5u,
        static_cast<unsigned int>(config.numIslands)
    };
    globalRng_.seed(globalSeq);

    islandRngs_.clear();
    islandRngs_.reserve(static_cast<std::size_t>(config.numIslands));
    for (int isl = 0; isl < config.numIslands; ++isl) {
        std::seed_seq islSeq{
            config.seed,
            0x9E3779B9u,
            static_cast<unsigned int>(isl + 1)
        };
        islandRngs_.emplace_back(islSeq);
    }
}

void SymbolicRegression::parseOperators(const std::vector<std::string>& opStrings) {
    allowedBinaryOps_.clear();
    allowedUnaryOps_.clear();

    for (const auto& op : opStrings) {
        if (op == "+")                      allowedBinaryOps_.push_back(OpType::ADD);
        else if (op == "-")                 allowedBinaryOps_.push_back(OpType::SUB);
        else if (op == "*")                 allowedBinaryOps_.push_back(OpType::MUL);
        else if (op == "/")                 allowedBinaryOps_.push_back(OpType::DIV);
        else if (op == "^" || op == "pow")  allowedBinaryOps_.push_back(OpType::POW);
        else if (op == "neg")               allowedUnaryOps_.push_back(OpType::NEG);
        else if (op == "abs")               allowedUnaryOps_.push_back(OpType::ABS);
        else if (op == "square")            allowedUnaryOps_.push_back(OpType::SQUARE);
        else if (op == "cube")              allowedUnaryOps_.push_back(OpType::CUBE);
        else if (op == "sqrt")              allowedUnaryOps_.push_back(OpType::SQRT);
        else if (op == "inv")               allowedUnaryOps_.push_back(OpType::INV);
        else if (op == "relu")              allowedUnaryOps_.push_back(OpType::RELU);
        else if (op == "exp")               allowedUnaryOps_.push_back(OpType::EXP);
        else if (op == "log" || op == "ln") allowedUnaryOps_.push_back(OpType::LOG);
        else if (op == "sin")               allowedUnaryOps_.push_back(OpType::SIN);
        else if (op == "cos")               allowedUnaryOps_.push_back(OpType::COS);
        else if (op == "tanh")              allowedUnaryOps_.push_back(OpType::TANH);
        else if (op == "erf")               allowedUnaryOps_.push_back(OpType::ERF);
    }
    if (allowedBinaryOps_.empty() && allowedUnaryOps_.empty()) {
        allowedBinaryOps_ = {OpType::ADD, OpType::SUB, OpType::MUL, OpType::DIV};
    }
}

void SymbolicRegression::initPopulation() {
    islands.clear();
    islands.resize(static_cast<std::size_t>(config.numIslands));

    std::uniform_int_distribution<int> depthDist(config.minInitDepth, config.maxInitDepth);

    for (int isl = 0; isl < config.numIslands; ++isl) {
        auto& rng = islandRngs_[static_cast<std::size_t>(isl)];
        auto& pop = islands[static_cast<std::size_t>(isl)];
        pop.reserve(static_cast<std::size_t>(config.populationSize));
        for (int i = 0; i < config.populationSize; ++i) {
            int maxD = depthDist(rng);
            BaseNode* root = randomNode(config.minInitDepth, maxD, 0, rng);
            pop.emplace_back(root); // age = 0
        }
    }
}

BaseNode* SymbolicRegression::makeBinaryNode(OpType op, BaseNode* a, BaseNode* b) {
    switch (op) {
        case OpType::ADD: return new AddNode(a, b);
        case OpType::SUB: return new SubNode(a, b);
        case OpType::MUL: return new MulNode(a, b);
        case OpType::DIV: return new DivNode(a, b);
        case OpType::POW: return new PowNode(a, b);
        default: throw std::invalid_argument("Invalid binary operator");
    }
}

BaseNode* SymbolicRegression::makeUnaryNode(OpType op, BaseNode* child) {
    switch (op) {
        case OpType::NEG:    return new NegNode(child);
        case OpType::ABS:    return new AbsNode(child);
        case OpType::SQUARE: return new SquareNode(child);
        case OpType::CUBE:   return new CubeNode(child);
        case OpType::SQRT:   return new SqrtNode(child);
        case OpType::INV:    return new InvNode(child);
        case OpType::RELU:   return new ReluNode(child);
        case OpType::EXP:    return new ExpNode(child);
        case OpType::LOG:    return new LogNode(child);
        case OpType::SIN:    return new SinNode(child);
        case OpType::COS:    return new CosNode(child);
        case OpType::TANH:   return new TanhNode(child);
        case OpType::ERF:    return new ErfNode(child);
        
        default: throw std::invalid_argument("Invalid unary operator");
    }
}


bool SymbolicRegression::violatesNestedConstraints(const BaseNode* node,
                                                   bool inTrig,
                                                   bool inExpLog) noexcept {
    if (!node) return false;

    const bool isTrig =
        dynamic_cast<const SinNode*>(node) != nullptr ||
        dynamic_cast<const CosNode*>(node) != nullptr ||
        dynamic_cast<const TanhNode*>(node) != nullptr ||
        dynamic_cast<const ErfNode*>(node) != nullptr;

    const bool isExpLog =
        dynamic_cast<const ExpNode*>(node) != nullptr ||
        dynamic_cast<const LogNode*>(node) != nullptr;

    if ((inTrig && isTrig) || (inExpLog && isExpLog)) {
        return true;
    }

    const bool nextTrig = inTrig || isTrig;
    const bool nextExpLog = inExpLog || isExpLog;

    if (auto* bin = dynamic_cast<const BinaryNode*>(node)) {
        return violatesNestedConstraints(bin->left, nextTrig, nextExpLog) ||
               violatesNestedConstraints(bin->right, nextTrig, nextExpLog);
    }
    if (auto* un = dynamic_cast<const UnaryNode*>(node)) {
        return violatesNestedConstraints(un->child, nextTrig, nextExpLog);
    }
    return false;
}

BaseNode* SymbolicRegression::randomNodeConstrained(int minDepth,
                                                    int maxDepth,
                                                    int currDepth,
                                                    std::mt19937& rng,
                                                    bool inTrig,
                                                    bool inExpLog) const {
    auto makeLeaf = [&]() -> BaseNode* {
        if (std::bernoulli_distribution(0.5)(rng)) {
            std::uniform_real_distribution<double> valDist(-5.0, 5.0);
            return new ConstantNode(valDist(rng), -1);
        }
        std::uniform_int_distribution<std::size_t> varDist(0, vars.size() - 1);
        return new VariableNode(static_cast<int>(varDist(rng)));
    };

    if (currDepth >= maxDepth ||
        (currDepth >= minDepth && std::bernoulli_distribution(0.30)(rng))) {
        return makeLeaf();
    }

    std::vector<OpType> validUnary;
    validUnary.reserve(allowedUnaryOps_.size());
    for (OpType op : allowedUnaryOps_) {
        const bool opTrig = (op == OpType::SIN || op == OpType::COS ||
                             op == OpType::TANH || op == OpType::ERF);
        const bool opExpLog = (op == OpType::EXP || op == OpType::LOG);
        if (config.forbidNestedTranscendentals &&
            ((inTrig && opTrig) || (inExpLog && opExpLog))) {
            continue;
        }
        validUnary.push_back(op);
    }

    const bool hasBin = !allowedBinaryOps_.empty();
    const bool hasUn = !validUnary.empty();
    if (!hasBin && !hasUn) {
        return makeLeaf();
    }

    bool chooseUnary = false;
    if (hasBin && hasUn) {
        chooseUnary = std::bernoulli_distribution(0.30)(rng);
    } else {
        chooseUnary = hasUn;
    }

    if (chooseUnary) {
        std::uniform_int_distribution<std::size_t> d(0, validUnary.size() - 1);
        const OpType op = validUnary[d(rng)];
        const bool nextTrig = inTrig || (op == OpType::SIN || op == OpType::COS ||
                                         op == OpType::TANH || op == OpType::ERF);
        const bool nextExpLog = inExpLog || (op == OpType::EXP || op == OpType::LOG);
        BaseNode* child = randomNodeConstrained(minDepth, maxDepth, currDepth + 1, rng, nextTrig, nextExpLog);
        return makeUnaryNode(op, child);
    }

    std::uniform_int_distribution<std::size_t> d(0, allowedBinaryOps_.size() - 1);
    const OpType op = allowedBinaryOps_[d(rng)];
    BaseNode* left = randomNodeConstrained(minDepth, maxDepth, currDepth + 1, rng, inTrig, inExpLog);
    BaseNode* right = randomNodeConstrained(minDepth, maxDepth, currDepth + 1, rng, inTrig, inExpLog);
    return makeBinaryNode(op, left, right);
}

BaseNode* SymbolicRegression::randomNode(int minDepth,
                                         int maxDepth,
                                         int currDepth,
                                         std::mt19937& rng) const {
    return randomNodeConstrained(minDepth, maxDepth, currDepth, rng, false, false);
}

double SymbolicRegression::calculateMSEExact(const Individual& ind,
                                             const std::vector<double>& coeffs,
                                             Precision prec) const {
    const std::size_t n = X.size();
    if (prec == Precision::F32) {
        std::vector<float> coeffsF32;
        toFloatCoeffs(coeffs, coeffsF32);
        std::vector<float> rowF32(vars.size());
        float sse = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < vars.size(); ++j) {
                rowF32[j] = X_cols_f32_[j][i];
            }
            const float pred = ind.ast->avail(coeffsF32, rowF32);
            const float diff = pred - Y_f32_[i];
            sse += diff * diff;
        }
        return std::isfinite(sse)
                   ? static_cast<double>(sse / static_cast<float>(n))
                   : std::numeric_limits<double>::infinity();
    }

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

void SymbolicRegression::simplifyPopulation() {
    std::vector<Individual*> allInds;
    allInds.reserve(islands.size() * static_cast<std::size_t>(config.populationSize));
    for (auto& isl : islands) {
        for (auto& ind : isl) allInds.push_back(&ind);
    }

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < static_cast<int>(allInds.size()); ++i) {
        Individual& ind = *allInds[static_cast<std::size_t>(i)];
        if (ind.dirty) {
            ind.simplify();
            ind.costValid = false;
        }
    }
}

namespace {

inline OptimizerType resolveIslandOptimizer(OptimizerType mode,
                                            int islandIdx,
                                            std::size_t dim,
                                            int bfgsMaxDim) noexcept {
    OptimizerType chosen = mode;
    if (mode == OptimizerType::MIXED_ISLANDS) {
        // Distribuicao ciclica entre ilhas:
        // 0, 3, 6... -> BFGS Denso (polimento forte, desacopla escalas)
        // 1, 4, 7... -> Nelder-Mead (livre de derivadas, atravessa polos)
        // 2, 5, 8... -> L-BFGS (leve e escalavel)
        switch (islandIdx % 3) {
            case 0: chosen = OptimizerType::BFGS; break;
            case 1: chosen = OptimizerType::NELDER_MEAD; break;
            default: chosen = OptimizerType::LBFGS; break;
        }
    }
    if (chosen == OptimizerType::BFGS && static_cast<int>(dim) > bfgsMaxDim) {
        return OptimizerType::LBFGS;
    }
    return chosen;
}

struct OptProbeSpec {
    int probeIter = 0;
    double improveRatio = 0.0;
    double autoPassFx = 0.0;
    bool* promotedOut = nullptr;
    double* probeSecOut = nullptr;
    double* finalFxOut = nullptr;
};

inline bool fusedProbeEnabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("HPSR_FUSED_PROBE");
        return !v || std::string(v) != "0";
    }();
    return enabled;
}

inline bool adGradEnabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("HPSR_AD_GRAD");
        return !v || std::string(v) != "0";
    }();
    return enabled;
}

template <typename EvalFn>
std::vector<double> runConstantOptimizer(OptimizerType opt,
                                         EvalFn&& eval,
                                         const std::vector<double>& x0,
                                         int maxIter,
                                         int lbfgsHistory,
                                         Precision stagePrec,
                                         const OptProbeSpec& probe = {}) {
    const bool isF32 = (stagePrec == Precision::F32);
    switch (opt) {
        case OptimizerType::BFGS: {
            auto opts = isF32 ? bfgs::Options::forF32(maxIter)
                              : bfgs::Options::forF64(maxIter);
            opts.probe_iter          = probe.probeIter;
            opts.probe_improve_ratio = probe.improveRatio;
            opts.probe_auto_pass_fx  = probe.autoPassFx;
            opts.probe_promoted_out  = probe.promotedOut;
            opts.probe_sec_out       = probe.probeSecOut;
            opts.final_fx_out        = probe.finalFxOut;
            return bfgs::BFGS(std::forward<EvalFn>(eval), x0, opts).first;
        }
        case OptimizerType::NELDER_MEAD: {
            const int factor = isF32 ? 2 : 3;
            const int rawIter = std::max(maxIter * factor,
                                         maxIter * static_cast<int>(x0.size()));
            const int nmIter = std::min(rawIter, maxIter * 4);
            const auto opts = isF32 ? nelder_mead::Options::forF32(nmIter)
                                    : nelder_mead::Options::forF64(nmIter);
            return nelder_mead::NelderMead(std::forward<EvalFn>(eval), x0, opts).first;
        }
        case OptimizerType::LBFGS:
        default: {
            auto opts = isF32 ? lbfgs::Options::forF32(maxIter, lbfgsHistory)
                              : lbfgs::Options::forF64(maxIter, lbfgsHistory);
            opts.probe_iter          = probe.probeIter;
            opts.probe_improve_ratio = probe.improveRatio;
            opts.probe_auto_pass_fx  = probe.autoPassFx;
            opts.probe_promoted_out  = probe.promotedOut;
            opts.probe_sec_out       = probe.probeSecOut;
            opts.final_fx_out        = probe.finalFxOut;
            return lbfgs::L_bfgs(std::forward<EvalFn>(eval), x0, opts).first;
        }
    }
}

template <typename EvalFn, typename ValGradFn>
std::vector<double> runConstantOptimizerWithGrad(OptimizerType opt,
                                                 EvalFn&& eval,
                                                 ValGradFn&& valGrad,
                                                 const std::vector<double>& x0,
                                                 int maxIter,
                                                 int lbfgsHistory,
                                                 Precision stagePrec,
                                                 const OptProbeSpec& probe = {}) {
    const bool isF32 = (stagePrec == Precision::F32);
    switch (opt) {
        case OptimizerType::BFGS: {
            auto opts = isF32 ? bfgs::Options::forF32(maxIter)
                              : bfgs::Options::forF64(maxIter);
            opts.probe_iter          = probe.probeIter;
            opts.probe_improve_ratio = probe.improveRatio;
            opts.probe_auto_pass_fx  = probe.autoPassFx;
            opts.probe_promoted_out  = probe.promotedOut;
            opts.probe_sec_out       = probe.probeSecOut;
            opts.final_fx_out        = probe.finalFxOut;
            return bfgs::BFGS(std::forward<EvalFn>(eval),
                              std::forward<ValGradFn>(valGrad),
                              x0, opts).first;
        }
        case OptimizerType::NELDER_MEAD: {
            const int factor = isF32 ? 2 : 3;
            const int rawIter = std::max(maxIter * factor,
                                         maxIter * static_cast<int>(x0.size()));
            const int nmIter = std::min(rawIter, maxIter * 4);
            const auto opts = isF32 ? nelder_mead::Options::forF32(nmIter)
                                    : nelder_mead::Options::forF64(nmIter);
            return nelder_mead::NelderMead(std::forward<EvalFn>(eval), x0, opts).first;
        }
        case OptimizerType::LBFGS:
        default: {
            auto opts = isF32 ? lbfgs::Options::forF32(maxIter, lbfgsHistory)
                              : lbfgs::Options::forF64(maxIter, lbfgsHistory);
            opts.probe_iter          = probe.probeIter;
            opts.probe_improve_ratio = probe.improveRatio;
            opts.probe_auto_pass_fx  = probe.autoPassFx;
            opts.probe_promoted_out  = probe.promotedOut;
            opts.probe_sec_out       = probe.probeSecOut;
            opts.final_fx_out        = probe.finalFxOut;
            return lbfgs::L_bfgs(std::forward<EvalFn>(eval),
                                 std::forward<ValGradFn>(valGrad),
                                 x0, opts).first;
        }
    }
}

} // namespace

void SymbolicRegression::optimizeCoefficients() {
    if (config.lbfgsMaxIter <= 0) return;
    using SteadyClock = std::chrono::steady_clock;
    auto secSince = [](SteadyClock::time_point t0) {
        return std::chrono::duration<double>(SteadyClock::now() - t0).count();
    };

    const std::size_t n = X.size();
    const Precision sPrec = screenPrecision();
    const Precision pPrec = polishPrecision();
    const bool cacheActive = config.enableSkeletonCache && (skeletonCache_ != nullptr);
    const std::size_t cacheMaxConsts = static_cast<std::size_t>(std::max(1, config.cacheMaxConsts));

    std::vector<Individual*> allInds;
    std::vector<int> islandOf;
    allInds.reserve(islands.size() * static_cast<std::size_t>(config.populationSize));
    islandOf.reserve(islands.size() * static_cast<std::size_t>(config.populationSize));

    std::vector<double> bestKnownCostPerIsland(islands.size(), std::numeric_limits<double>::infinity());
    for (std::size_t isl = 0; isl < islands.size(); ++isl) {
        for (auto& ind : islands[isl]) {
            if (std::isfinite(ind.cost) && ind.cost < bestKnownCostPerIsland[isl]) {
                bestKnownCostPerIsland[isl] = ind.cost;
            }
            allInds.push_back(&ind);
            islandOf.push_back(static_cast<int>(isl));
        }
    }

    const std::size_t totalPop = allInds.size();
    struct CandRef {
        int flatIdx;
        double estMse;
    };
    std::vector<CandRef> candidates;
    candidates.reserve(totalPop);

    std::vector<double> initialMses(totalPop, std::numeric_limits<double>::infinity());
    std::vector<std::vector<double>> initialCoeffsList(totalPop);

    // Metadados do cache por individuo (uint8_t evita data race do vector<bool>)
    std::vector<std::uint8_t> skelEligible(cacheActive ? totalPop : 0, 0);
    std::vector<std::string> skelKeys(cacheActive ? totalPop : 0);
    std::vector<std::vector<std::size_t>> skelDfsOrders(cacheActive ? totalPop : 0);

    double totalCompileSec = 0.0;
    double totalEvalSec = 0.0;
    std::uint64_t totalCompiles = 0;
    std::uint64_t totalEvals = 0;
    std::uint64_t totalLbfgs = 0;
    std::uint64_t skippedNoConst = 0;
    std::uint64_t skippedBadFactor = 0;
    std::uint64_t cacheHits = 0;
    std::uint64_t cacheMisses = 0;
    std::uint64_t cacheSkipped = 0;

    // Fase 1: consulta SkeletonCache e avalia initialMSE uma vez
    const auto tInitPhase = SteadyClock::now();
    #pragma omp parallel reduction(+:totalCompileSec, totalEvalSec, totalCompiles, totalEvals, \
                                   skippedNoConst, skippedBadFactor, cacheHits, cacheMisses, cacheSkipped)
    {
        std::vector<CandRef> localCands;
        std::vector<float> localCoeffsF32;

        #pragma omp for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(totalPop); ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            Individual& ind = *allInds[idx];
            if (!ind.dirty) continue;
            if (ind.nconstants == 0) {
                ++skippedNoConst;
                continue;
            }

            if (cacheActive) {
                std::string key;
                std::vector<double*> slots;
                std::vector<std::size_t> dfsOrder;
                std::size_t dfsCursor = 0;
                int nodeCount = 0;

                if (canonicalizeSkeleton(ind.ast, key, slots, dfsOrder, dfsCursor, nodeCount, config.cacheMaxNodes) &&
                    !slots.empty() && slots.size() <= cacheMaxConsts) {
                    const OptimizerType islandOpt = resolveIslandOptimizer(
                        config.optimizer, islandOf[idx], slots.size(), config.bfgsMaxDim);
                    const std::uint8_t oBit = optimizerBit(islandOpt);

                    double cachedMse = 0.0;
                    if (skeletonCache_->tryLookupAndApply(key, oBit, config.targetCost, slots, cachedMse)) {
                        ++cacheHits;
                        const bool changed = ind.simplify();
                        ind.cost = cachedMse;
                        ind.costValid = !changed;
                        continue;
                    }
                    ++cacheMisses;
                    skelEligible[idx] = 1;
                    skelKeys[idx] = std::move(key);
                    skelDfsOrders[idx] = std::move(dfsOrder);
                } else {
                    ++cacheSkipped;
                }
            }

            initialCoeffsList[idx] = ind.getConstants();
            double m0 = std::numeric_limits<double>::infinity();

            if (config.useJIT) {
                try {
                    auto tC = SteadyClock::now();
                    JIT jit = JIT::compileMSE(
                        ind.ast, vars, config.simdMode, config.enableFMA, false, sPrec);
                    totalCompileSec += secSince(tC);
                    ++totalCompiles;

                    auto tE = SteadyClock::now();
                    if (sPrec == Precision::F32) {
                        toFloatCoeffs(initialCoeffsList[idx], localCoeffsF32);
                        m0 = static_cast<double>(
                            jit.evalMSE(X_ptrs_f32_.data(), localCoeffsF32.data(), Y_f32_.data(), n));
                    } else {
                        m0 = jit.evalMSE(X_ptrs_f64_.data(), initialCoeffsList[idx].data(), Y.data(), n);
                    }
                    totalEvalSec += secSince(tE);
                    ++totalEvals;
                } catch (const std::runtime_error&) {
                    auto tE = SteadyClock::now();
                    m0 = calculateMSEExact(ind, initialCoeffsList[idx], sPrec);
                    totalEvalSec += secSince(tE);
                    ++totalEvals;
                }
            } else {
                auto tE = SteadyClock::now();
                m0 = calculateMSEExact(ind, initialCoeffsList[idx], sPrec);
                totalEvalSec += secSince(tE);
                ++totalEvals;
            }

            initialMses[idx] = m0;

            const double bestKnownCost = bestKnownCostPerIsland[static_cast<std::size_t>(islandOf[idx])];
            const bool wayTooBad =
                std::isfinite(bestKnownCost) &&
                config.lbfgsSkipFactor > 0.0 &&
                (!std::isfinite(m0) || m0 > bestKnownCost * config.lbfgsSkipFactor);

            if (wayTooBad || !std::isfinite(m0)) {
                ++skippedBadFactor;
                ind.cost = m0;
                ind.costValid = !config.mixedPrecision;
            } else {
                localCands.push_back({i, m0});
            }
        }

        #pragma omp critical
        {
            candidates.insert(candidates.end(), localCands.begin(), localCands.end());
        }
    }
    const double initScreenWall = secSince(tInitPhase);

    if (candidates.empty()) {
        stats_.jitCompileThreadSec   += totalCompileSec;
        stats_.kernelEvalThreadSec   += totalEvalSec;
        stats_.jitCompilations       += totalCompiles;
        stats_.kernelEvaluations     += totalEvals;
        stats_.lbfgsInitScreenSec    += initScreenWall;
        stats_.lbfgsSkippedNoConst   += skippedNoConst;
        stats_.lbfgsSkippedBadFactor += skippedBadFactor;
        stats_.cacheHits             += cacheHits;
        stats_.cacheMisses           += cacheMisses;
        stats_.cacheSkipped          += cacheSkipped;

        g_lastLbfgsBreakdown.initScreenSec    += initScreenWall;
        g_lastLbfgsBreakdown.skippedNoConst   += skippedNoConst;
        g_lastLbfgsBreakdown.skippedBadFactor += skippedBadFactor;
        g_lastLbfgsBreakdown.jitCompileSec    += totalCompileSec;
        g_lastLbfgsBreakdown.kernelEvalSec    += totalEvalSec;
        g_lastLbfgsBreakdown.jitCompiles      += totalCompiles;
        g_lastLbfgsBreakdown.kernelEvals      += totalEvals;
        g_lastLbfgsBreakdown.cacheHits        += cacheHits;
        g_lastLbfgsBreakdown.cacheMisses      += cacheMisses;
        g_lastLbfgsBreakdown.cacheSkipped     += cacheSkipped;
        return;
    }

    const auto tSortPrep = SteadyClock::now();
    std::sort(candidates.begin(), candidates.end(),
              [](const CandRef& a, const CandRef& b) {
                  if (a.estMse != b.estMse) return a.estMse < b.estMse;
                  return a.flatIdx < b.flatIdx;
              });

    // Marca Top-K por ilha para garantir orcamento justo de otimizacao a cada ilha
    std::vector<bool> isTopK(totalPop, false);
    std::vector<int> topKCountPerIsland(islands.size(), 0);
    for (const auto& c : candidates) {
        const std::size_t isl = static_cast<std::size_t>(islandOf[static_cast<std::size_t>(c.flatIdx)]);
        if (topKCountPerIsland[isl] < config.lbfgsTopK) {
            isTopK[static_cast<std::size_t>(c.flatIdx)] = true;
            ++topKCountPerIsland[isl];
        }
    }
    const double sortPrepWall = secSince(tSortPrep);

    const int probeIter = std::clamp(config.lbfgsProbeIter, 1, config.lbfgsMaxIter);

    double probeWallSum = 0.0;
    double fullWallSum = 0.0;
    double postWallSum = 0.0;
    std::uint64_t topKDirectFull = 0;
    std::uint64_t probeRuns = 0;
    std::uint64_t probePromoted = 0;
    std::uint64_t probeRejected = 0;
    std::uint64_t fullRuns = 0;

    // Fase 2: L-BFGS/BFGS/NM com sonda embutida (Hessiana quente) ou 2 estagios
    #pragma omp parallel reduction(+:totalCompileSec, totalEvalSec, totalCompiles, totalEvals, totalLbfgs, \
                                   probeWallSum, fullWallSum, postWallSum, \
                                   topKDirectFull, probeRuns, probePromoted, probeRejected, fullRuns)
    {
        std::vector<float> coeffsF32Buf;
        std::vector<float> gradF32Buf;

        #pragma omp for schedule(dynamic)
        for (std::size_t cIdx = 0; cIdx < candidates.size(); ++cIdx) {
            const std::size_t i = static_cast<std::size_t>(candidates[cIdx].flatIdx);
            Individual& ind = *allInds[i];
            const int islandIdx = islandOf[i];
            const double initialMSE = initialMses[i];
            const auto& initialCoeffs = initialCoeffsList[i];
            const OptimizerType islandOpt = resolveIslandOptimizer(
                config.optimizer, islandIdx, initialCoeffs.size(), config.bfgsMaxDim);

            auto runLbfgsStage = [&](const std::vector<double>& startCoeffs,
                                     int maxIter,
                                     Precision stagePrec,
                                     std::vector<double>& outCoeffs,
                                     double& outMSE,
                                     double& stageWallAcc,
                                     const OptProbeSpec& probeSpec = {}) {
                const auto tStage = SteadyClock::now();
                auto checkFinite = [](const std::vector<double>& v, std::size_t expected) {
                    if (v.size() != expected) return false;
                    for (double x : v) {
                        if (!std::isfinite(x)) return false;
                    }
                    return true;
                };

                auto invokeOptimizer = [&](auto&& objFunc, bool allowJITGrad) -> std::vector<double> {
                    const bool useJITGrad = allowJITGrad &&
                                            (islandOpt != OptimizerType::NELDER_MEAD);
                    if (!useJITGrad) {
                        return runConstantOptimizer(
                            islandOpt, objFunc, startCoeffs, maxIter,
                            config.lbfgsHistory, stagePrec, probeSpec);
                    }

                    try {
                        auto tCG = SteadyClock::now();
                        JIT jitGrad = JIT::compileMSEGrad(
                            ind.ast, vars, config.simdMode, config.enableFMA, false, stagePrec);
                        totalCompileSec += secSince(tCG);
                        ++totalCompiles;

                        if (stagePrec == Precision::F32) {
                            auto vg = [&](const std::vector<double>& c, std::vector<double>& g) -> double {
                                auto tE = SteadyClock::now();
                                toFloatCoeffs(c, coeffsF32Buf);
                                gradF32Buf.resize(c.size());
                                const float mf = jitGrad.evalMSEGrad(
                                    X_ptrs_f32_.data(), coeffsF32Buf.data(), Y_f32_.data(), n, gradF32Buf.data());
                                g.resize(c.size());
                                for (std::size_t k = 0; k < c.size(); ++k) {
                                    g[k] = static_cast<double>(gradF32Buf[k]);
                                }
                                totalEvalSec += secSince(tE);
                                ++totalEvals;
                                return static_cast<double>(mf);
                            };
                            return runConstantOptimizerWithGrad(
                                islandOpt, objFunc, vg, startCoeffs, maxIter,
                                config.lbfgsHistory, stagePrec, probeSpec);
                        } else {
                            auto vg = [&](const std::vector<double>& c, std::vector<double>& g) -> double {
                                auto tE = SteadyClock::now();
                                g.resize(c.size());
                                const double m = jitGrad.evalMSEGrad(
                                    X_ptrs_f64_.data(), c.data(), Y.data(), n, g.data());
                                totalEvalSec += secSince(tE);
                                ++totalEvals;
                                return m;
                            };
                            return runConstantOptimizerWithGrad(
                                islandOpt, objFunc, vg, startCoeffs, maxIter,
                                config.lbfgsHistory, stagePrec, probeSpec);
                        }
                    } catch (const std::runtime_error&) {
                        return runConstantOptimizer(
                            islandOpt, objFunc, startCoeffs, maxIter,
                            config.lbfgsHistory, stagePrec, probeSpec);
                    }

                    /* --- Codigo antigo (TapeGrad em C++ controlado por adGradEnabled()) ---
                    const bool useAD = adGradEnabled() &&
                                       (islandOpt != OptimizerType::NELDER_MEAD);
                    if (!useAD) {
                        return runConstantOptimizer(
                            islandOpt, objFunc, startCoeffs, maxIter,
                            config.lbfgsHistory, stagePrec, probeSpec);
                    }
                    if (stagePrec == Precision::F32) {
                        TapeGrad<float> tape(ind.ast);
                        auto vg = [&](const std::vector<double>& c, std::vector<double>& g) -> double {
                            auto tE = SteadyClock::now();
                            const double m = tape(X_ptrs_f32_.data(), Y_f32_.data(), n, c, g);
                            totalEvalSec += secSince(tE);
                            ++totalEvals;
                            return m;
                        };
                        return runConstantOptimizerWithGrad(
                            islandOpt, objFunc, vg, startCoeffs, maxIter,
                            config.lbfgsHistory, stagePrec, probeSpec);
                    } else {
                        TapeGrad<double> tape(ind.ast);
                        auto vg = [&](const std::vector<double>& c, std::vector<double>& g) -> double {
                            auto tE = SteadyClock::now();
                            const double m = tape(X_ptrs_f64_.data(), Y.data(), n, c, g);
                            totalEvalSec += secSince(tE);
                            ++totalEvals;
                            return m;
                        };
                        return runConstantOptimizerWithGrad(
                            islandOpt, objFunc, vg, startCoeffs, maxIter,
                            config.lbfgsHistory, stagePrec, probeSpec);
                    }
                    */
                };

                auto finalizeMSE = [&](auto&& exactEval) -> double {
                    if (!checkFinite(outCoeffs, startCoeffs.size())) {
                        return std::numeric_limits<double>::infinity();
                    }
                    if (probeSpec.finalFxOut &&
                        std::isfinite(*probeSpec.finalFxOut) &&
                        *probeSpec.finalFxOut < 1e29) {
                        return *probeSpec.finalFxOut;
                    }
                    return exactEval(outCoeffs);
                };

                bool usedJIT = false;
                if (config.useJIT) {
                    try {
                        auto tC = SteadyClock::now();
                        JIT jit = JIT::compileMSE(
                            ind.ast, vars, config.simdMode, config.enableFMA, false, stagePrec);
                        totalCompileSec += secSince(tC);
                        ++totalCompiles;
                        usedJIT = true;

                        auto exactEval = [&](const std::vector<double>& c) -> double {
                            auto tE = SteadyClock::now();
                            double mse;
                            if (stagePrec == Precision::F32) {
                                toFloatCoeffs(c, coeffsF32Buf);
                                mse = static_cast<double>(
                                    jit.evalMSE(X_ptrs_f32_.data(), coeffsF32Buf.data(), Y_f32_.data(), n));
                            } else {
                                mse = jit.evalMSE(X_ptrs_f64_.data(), c.data(), Y.data(), n);
                            }
                            totalEvalSec += secSince(tE);
                            ++totalEvals;
                            return mse;
                        };

                        auto lbfgsFunc = [&](const std::vector<double>& c) -> double {
                            const double m = exactEval(c);
                            return std::isfinite(m) ? m : 1e30;
                        };

                        ++totalLbfgs;
                        outCoeffs = invokeOptimizer(lbfgsFunc, true);
                        outMSE = finalizeMSE(exactEval);
                    } catch (const std::runtime_error&) {
                        usedJIT = false;
                    }
                }

                if (!usedJIT) {
                    auto exactEval = [&](const std::vector<double>& c) -> double {
                        auto tE = SteadyClock::now();
                        const double mse = calculateMSEExact(ind, c, stagePrec);
                        totalEvalSec += secSince(tE);
                        ++totalEvals;
                        return mse;
                    };

                    auto lbfgsFunc = [&](const std::vector<double>& c) -> double {
                        const double m = exactEval(c);
                        return std::isfinite(m) ? m : 1e30;
                    };

                    ++totalLbfgs;
                    outCoeffs = invokeOptimizer(lbfgsFunc, false);
                    outMSE = finalizeMSE(exactEval);
                }
                stageWallAcc += secSince(tStage);
            };

            double optimizedMSE = std::numeric_limits<double>::infinity();
            std::vector<double> optimizedCoeffs;
            Precision finalStagePrec = pPrec;
            bool ranFull = false;

            if (isTopK[i] || probeIter >= config.lbfgsMaxIter) {
                ++topKDirectFull;
                ++fullRuns;
                ranFull = true;
                double finalFx = std::numeric_limits<double>::quiet_NaN();
                OptProbeSpec spec;
                spec.finalFxOut = &finalFx;
                runLbfgsStage(initialCoeffs, config.lbfgsMaxIter, pPrec,
                              optimizedCoeffs, optimizedMSE, fullWallSum, spec);
                finalStagePrec = pPrec;
            } else {
                const bool canFuseProbe =
                    fusedProbeEnabled() &&
                    (sPrec == pPrec) &&
                    (islandOpt != OptimizerType::NELDER_MEAD) &&
                    (probeIter > 0 && probeIter < config.lbfgsMaxIter);

                if (canFuseProbe) {
                    bool promoted = false;
                    double probeSec = 0.0;
                    double finalFx = std::numeric_limits<double>::quiet_NaN();

                    OptProbeSpec spec;
                    spec.probeIter    = probeIter;
                    spec.improveRatio = config.lbfgsImproveRatio;
                    spec.autoPassFx   = 0.0;
                    spec.promotedOut  = &promoted;
                    spec.probeSecOut  = &probeSec;
                    spec.finalFxOut   = &finalFx;

                    double callWall = 0.0;
                    runLbfgsStage(initialCoeffs, config.lbfgsMaxIter, pPrec,
                                  optimizedCoeffs, optimizedMSE, callWall, spec);

                    ++probeRuns;
                    if (promoted) {
                        ++probePromoted;
                        ++fullRuns;
                        ranFull = true;
                        const double clampedProbe = std::min(probeSec, callWall);
                        probeWallSum += clampedProbe;
                        fullWallSum  += (callWall - clampedProbe);
                    } else {
                        const bool convergedEarly =
                            std::isfinite(optimizedMSE) &&
                            (optimizedMSE <= initialMSE * (1.0 - config.lbfgsImproveRatio) ||
                             initialMSE <= 1e-30);
                        if (convergedEarly) {
                            ranFull = true;
                        }
                        ++probeRejected;
                        probeWallSum += callWall;
                    }
                    finalStagePrec = pPrec;
                } else {
                    ++probeRuns;
                    std::vector<double> probeCoeffs;
                    double probeMSE = std::numeric_limits<double>::infinity();
                    double probeFinalFx = std::numeric_limits<double>::quiet_NaN();
                    OptProbeSpec probeOnlySpec;
                    probeOnlySpec.finalFxOut = &probeFinalFx;
                    runLbfgsStage(initialCoeffs, probeIter, sPrec,
                                  probeCoeffs, probeMSE, probeWallSum, probeOnlySpec);

                    const bool improvedEnough =
                        std::isfinite(probeMSE) &&
                        probeMSE <= initialMSE * (1.0 - config.lbfgsImproveRatio);

                    if (improvedEnough && probeIter < config.lbfgsMaxIter) {
                        ++probePromoted;
                        ++fullRuns;
                        ranFull = true;
                        double fullFinalFx = std::numeric_limits<double>::quiet_NaN();
                        OptProbeSpec fullOnlySpec;
                        fullOnlySpec.finalFxOut = &fullFinalFx;
                        runLbfgsStage(probeCoeffs, config.lbfgsMaxIter - probeIter, pPrec,
                                      optimizedCoeffs, optimizedMSE, fullWallSum, fullOnlySpec);
                        finalStagePrec = pPrec;
                    } else {
                        ++probeRejected;
                        optimizedCoeffs = std::move(probeCoeffs);
                        optimizedMSE = probeMSE;
                        finalStagePrec = sPrec;
                    }
                }
            }

            // Registra no SkeletonCache somente apos otimizacao Full (em polishPrecision)
            if (cacheActive && ranFull && skelEligible[i] && finalStagePrec == pPrec) {
                double recMse = std::numeric_limits<double>::infinity();
                const std::vector<double>* recCoeffs = nullptr;

                if (std::isfinite(optimizedMSE) &&
                    (sPrec != pPrec || optimizedMSE < initialMSE)) {
                    recMse = optimizedMSE;
                    recCoeffs = &optimizedCoeffs;
                } else if (std::isfinite(initialMSE) && sPrec == pPrec) {
                    recMse = initialMSE;
                    recCoeffs = &initialCoeffs;
                }

                skeletonCache_->recordFull(
                    skelKeys[i], optimizerBit(islandOpt), recMse, recCoeffs, skelDfsOrders[i]);
            }

            const auto tPost = SteadyClock::now();
            if (std::isfinite(optimizedMSE) && optimizedMSE < initialMSE) {
                ind.setConstants(optimizedCoeffs);
                const bool changed = ind.simplify();
                ind.cost = optimizedMSE;
                ind.costValid = !changed && (finalStagePrec == pPrec);
            } else {
                ind.cost = initialMSE;
                ind.costValid = (sPrec == pPrec);
            }
            postWallSum += secSince(tPost);
        }
    }

    const int nThreads = std::max(1, omp_get_max_threads());
    stats_.jitCompileThreadSec += totalCompileSec;
    stats_.kernelEvalThreadSec += totalEvalSec;
    stats_.jitCompilations     += totalCompiles;
    stats_.kernelEvaluations   += totalEvals;
    stats_.lbfgsCalls          += totalLbfgs;
    stats_.cacheHits           += cacheHits;
    stats_.cacheMisses         += cacheMisses;
    stats_.cacheSkipped        += cacheSkipped;

    g_lastLbfgsBreakdown.initScreenSec     += initScreenWall;
    g_lastLbfgsBreakdown.sortPrepSec       += sortPrepWall;
    g_lastLbfgsBreakdown.probeSec          += probeWallSum / static_cast<double>(nThreads);
    g_lastLbfgsBreakdown.fullSec           += fullWallSum / static_cast<double>(nThreads);
    g_lastLbfgsBreakdown.postApplySec      += postWallSum / static_cast<double>(nThreads);
    g_lastLbfgsBreakdown.jitCompileSec     += totalCompileSec;
    g_lastLbfgsBreakdown.kernelEvalSec     += totalEvalSec;
    g_lastLbfgsBreakdown.skippedNoConst    += skippedNoConst;
    g_lastLbfgsBreakdown.skippedBadFactor  += skippedBadFactor;
    g_lastLbfgsBreakdown.enteredCandidates += static_cast<std::uint64_t>(candidates.size());
    g_lastLbfgsBreakdown.topKDirectFull    += topKDirectFull;
    g_lastLbfgsBreakdown.probeRuns         += probeRuns;
    g_lastLbfgsBreakdown.probePromoted     += probePromoted;
    g_lastLbfgsBreakdown.probeRejected     += probeRejected;
    g_lastLbfgsBreakdown.fullRuns          += fullRuns;
    g_lastLbfgsBreakdown.jitCompiles       += totalCompiles;
    g_lastLbfgsBreakdown.kernelEvals       += totalEvals;
    g_lastLbfgsBreakdown.lbfgsCalls        += totalLbfgs;
    g_lastLbfgsBreakdown.cacheHits         += cacheHits;
    g_lastLbfgsBreakdown.cacheMisses       += cacheMisses;
    g_lastLbfgsBreakdown.cacheSkipped      += cacheSkipped;

    stats_.lbfgsInitScreenSec     += initScreenWall;
    stats_.lbfgsSortPrepSec       += sortPrepWall;
    stats_.lbfgsProbeSec          += probeWallSum / static_cast<double>(nThreads);
    stats_.lbfgsFullSec           += fullWallSum / static_cast<double>(nThreads);
    stats_.lbfgsPostApplySec      += postWallSum / static_cast<double>(nThreads);
    stats_.lbfgsSkippedNoConst    += skippedNoConst;
    stats_.lbfgsSkippedBadFactor  += skippedBadFactor;
    stats_.lbfgsEnteredCandidates += static_cast<std::uint64_t>(candidates.size());
    stats_.lbfgsTopKDirectFull    += topKDirectFull;
    stats_.lbfgsProbeRuns         += probeRuns;
    stats_.lbfgsProbePromoted     += probePromoted;
    stats_.lbfgsProbeRejected     += probeRejected;
    stats_.lbfgsFullRuns          += fullRuns;

    if (config.verbose) {
        const auto& b = g_lastLbfgsBreakdown;
        std::cout << "[L-BFGS Breakdown] init=" << b.initScreenSec << "s"
                  << " | sort=" << b.sortPrepSec << "s"
                  << " | probe~=" << b.probeSec << "s (" << b.probeRuns << " runs, "
                  << b.probePromoted << " prom, " << b.probeRejected << " rej)"
                  << " | full~=" << b.fullSec << "s (" << b.fullRuns << " runs, "
                  << b.topKDirectFull << " topK)"
                  << " | post~=" << b.postApplySec << "s"
                  << " | skipNoC=" << b.skippedNoConst
                  << " | skipFac=" << b.skippedBadFactor
                  << " | cache=" << b.cacheHits << "H/" << b.cacheMisses << "M/" << b.cacheSkipped << "S"
                  << " | jitC=" << b.jitCompiles << " (" << b.jitCompileSec << "s thr)"
                  << " | evals=" << b.kernelEvals << " (" << b.kernelEvalSec << "s thr)\n";
    }
}

void SymbolicRegression::updateFitness() {
    using SteadyClock = std::chrono::steady_clock;
    const double n = static_cast<double>(X.size());
    const double logN = std::log(std::max(n, 2.0));
    const Precision evalPrec = polishPrecision();

    std::vector<Individual*> allInds;
    allInds.reserve(islands.size() * static_cast<std::size_t>(config.populationSize));
    for (auto& isl : islands) {
        for (auto& ind : isl) allInds.push_back(&ind);
    }

    double totalCompileSec = 0.0;
    double totalEvalSec = 0.0;
    std::uint64_t totalCompiles = 0;
    std::uint64_t totalEvals = 0;

    #pragma omp parallel reduction(+:totalCompileSec, totalEvalSec, totalCompiles, totalEvals)
    {
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(allInds.size()); ++i) {
            Individual& ind = *allInds[static_cast<std::size_t>(i)];
            if (!ind.dirty) continue;

            if (!ind.costValid) {
                if (config.useJIT) {
                    try {
                        auto tC = SteadyClock::now();
                        JIT jit = JIT::compileMSE(
                            ind.ast, vars, config.simdMode, config.enableFMA, false, evalPrec);
                        totalCompileSec += std::chrono::duration<double>(SteadyClock::now() - tC).count();
                        ++totalCompiles;

                        auto tE = SteadyClock::now();
                        if (evalPrec == Precision::F32) {
                            ind.cost = static_cast<double>(
                                jit.evalMSE(X_ptrs_f32_.data(), Y_f32_.data(), Y_f32_.size()));
                        } else {
                            ind.cost = jit.evalMSE(X_ptrs_f64_.data(), Y.data(), Y.size());
                        }
                        totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                        ++totalEvals;
                        ind.costValid = true;
                    } catch (const std::runtime_error&) {
                        auto tE = SteadyClock::now();
                        ind.cost = calculateMSEExact(ind, ind.getConstants(), evalPrec);
                        ind.costValid = true;
                        totalEvalSec += std::chrono::duration<double>(SteadyClock::now() - tE).count();
                        ++totalEvals;
                    }
                } else {
                    auto tE = SteadyClock::now();
                    ind.cost = calculateMSEExact(ind, ind.getConstants(), evalPrec);
                    ind.costValid = true;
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
    stats_.jitCompilations     += totalCompiles;
    stats_.kernelEvaluations   += totalEvals;
}

void SymbolicRegression::sortIndividuals() {
    for (auto& isl : islands) {
        std::stable_sort(isl.begin(), isl.end(),
                         [](const Individual& lhs, const Individual& rhs) {
                             return lhs.getFitness() > rhs.getFitness();
                         });
    }
}

void SymbolicRegression::migrateIslands() {
    const std::size_t nIslands = islands.size();
    if (nIslands <= 1 || config.migrationCount <= 0) return;

    auto& rng = globalRng_;
    const std::size_t targetCount = static_cast<std::size_t>(config.migrationCount);

    // 1) Coleta 1 elite por -BIC e amostra o restante da frente de Pareto local
    std::vector<std::vector<Individual>> outgoing(nIslands);
    for (std::size_t k = 0; k < nIslands; ++k) {
        const auto& srcPop = islands[k];
        if (srcPop.empty()) continue;

        outgoing[k].reserve(targetCount);
        std::unordered_set<std::string> seen;

        // 1a. Melhor elite absoluto por -BIC
        for (const auto& ind : srcPop) {
            if (!ind.ast) continue;
            std::string repr = ind.ast->getString();
            if (seen.insert(repr).second) {
                outgoing[k].push_back(ind);
                break;
            }
        }

        // 1b. Frente de Pareto local (nnodes crescente, MSE estritamente decrescente)
        if (outgoing[k].size() < targetCount) {
            std::vector<const Individual*> bySize;
            bySize.reserve(srcPop.size());
            for (const auto& ind : srcPop) {
                if (ind.ast && std::isfinite(ind.cost)) {
                    bySize.push_back(&ind);
                }
            }
            std::sort(bySize.begin(), bySize.end(),
                      [](const Individual* a, const Individual* b) {
                          if (a->nnodes != b->nnodes) return a->nnodes < b->nnodes;
                          return a->cost < b->cost;
                      });

            std::vector<const Individual*> paretoFront;
            double bestCostSoFar = std::numeric_limits<double>::infinity();
            for (const Individual* cand : bySize) {
                if (cand->cost < bestCostSoFar - 1e-12) {
                    bestCostSoFar = cand->cost;
                    if (seen.find(cand->ast->getString()) == seen.end()) {
                        paretoFront.push_back(cand);
                    }
                }
            }

            std::shuffle(paretoFront.begin(), paretoFront.end(), rng);
            for (const Individual* cand : paretoFront) {
                if (outgoing[k].size() >= targetCount) break;
                if (seen.insert(cand->ast->getString()).second) {
                    outgoing[k].push_back(*cand);
                }
            }
        }

        // 1c. Fallback por -BIC
        if (outgoing[k].size() < targetCount) {
            for (const auto& ind : srcPop) {
                if (outgoing[k].size() >= targetCount) break;
                if (!ind.ast) continue;
                if (seen.insert(ind.ast->getString()).second) {
                    outgoing[k].push_back(ind);
                }
            }
        }
    }

    // 2) Topologia em anel: substitui individuos aleatorios nao-elite no destino
    //    e concede carencia de idade (age = 0) ao emigrante recem-chegado
    for (std::size_t k = 0; k < nIslands; ++k) {
        const std::size_t dst = (k + 1) % nIslands;
        auto& dstPop = islands[dst];
        if (dstPop.size() <= 1 || outgoing[k].empty()) continue;

        std::unordered_set<std::string> existingInDst;
        for (const auto& ind : dstPop) {
            if (ind.ast) existingInDst.insert(ind.ast->getString());
        }

        const std::size_t maxProtected = dstPop.size() - 1;
        const std::size_t eliteProtect = std::min<std::size_t>(
            maxProtected,
            static_cast<std::size_t>(std::max(0, config.elitismCount)));

        std::vector<std::size_t> nonEliteSlots;
        nonEliteSlots.reserve(dstPop.size() - eliteProtect);
        for (std::size_t idx = eliteProtect; idx < dstPop.size(); ++idx) {
            nonEliteSlots.push_back(idx);
        }
        std::shuffle(nonEliteSlots.begin(), nonEliteSlots.end(), rng);

        std::size_t slotPos = 0;
        bool injected = false;
        for (const auto& mig : outgoing[k]) {
            if (slotPos >= nonEliteSlots.size()) break;
            if (!mig.ast) continue;
            std::string repr = mig.ast->getString();
            if (existingInDst.insert(repr).second) {
                Individual immigrant(mig);
                immigrant.age = 0;
                dstPop[nonEliteSlots[slotPos++]] = std::move(immigrant);
                injected = true;
            }
        }

        if (injected) {
            std::sort(dstPop.begin(), dstPop.end(),
                      [](const Individual& lhs, const Individual& rhs) {
                          return lhs.getFitness() > rhs.getFitness();
                      });
        }
    }

    ++stats_.migrations;
}

void SymbolicRegression::updateGlobalHallOfFame() {
    for (const auto& isl : islands) {
        for (const auto& ind : isl) {
            if (!ind.ast || !std::isfinite(ind.cost) || !std::isfinite(ind.fitness)) {
                continue;
            }

            auto it = globalHallOfFame_.find(ind.nnodes);
            if (it == globalHallOfFame_.end() || ind.cost < it->second.cost) {
                globalHallOfFame_[ind.nnodes] = ind;
            }

            if (!hasGlobalBest_ || ind.fitness > globalBest_.fitness) {
                globalBest_ = ind;
                hasGlobalBest_ = true;
            }
        }
    }
}

void SymbolicRegression::resetIsland(std::size_t islandIdx) {
    auto& pop = islands[islandIdx];
    auto& rng = islandRngs_[islandIdx];
    std::uniform_int_distribution<int> depthDist(config.minInitDepth, config.maxInitDepth);

    pop.clear();
    pop.reserve(static_cast<std::size_t>(config.populationSize));
    for (int i = 0; i < config.populationSize; ++i) {
        int maxD = depthDist(rng);
        pop.emplace_back(randomNode(config.minInitDepth, maxD, 0, rng)); // age = 0
    }

    ++stats_.islandResets;
}

std::size_t SymbolicRegression::tournamentSelection(const std::vector<Individual>& island,
                                                    std::mt19937& rng) const {
    const std::size_t n = island.size();
    std::uniform_int_distribution<std::size_t> dist(0, n - 1);

    if (!config.ageFitnessTournament || config.tournamentSize <= 1) {
        std::size_t bestIdx = dist(rng);
        double bestFit = island[bestIdx].fitness;

        for (int i = 1; i < config.tournamentSize; ++i) {
            std::size_t candidate = dist(rng);
            if (island[candidate].fitness > bestFit) {
                bestFit = island[candidate].fitness;
                bestIdx = candidate;
            }
        }
        return bestIdx;
    }

    // Torneio Age-Fitness Pareto Optimization (AFPO):
    // Maximiza fitness (-BIC) e minimiza age (geracoes).
    const int k = std::min<int>(config.tournamentSize, static_cast<int>(n));
    std::size_t poolBuf[32] {};
    std::vector<std::size_t> poolDyn;
    std::size_t* candidates = poolBuf;
    if (k > 32) {
        poolDyn.resize(static_cast<std::size_t>(k));
        candidates = poolDyn.data();
    }

    for (int i = 0; i < k; ++i) {
        candidates[i] = dist(rng);
    }

    auto dominates = [&](std::size_t idxA, std::size_t idxB) noexcept -> bool {
        const Individual& a = island[idxA];
        const Individual& b = island[idxB];
        const bool finA = std::isfinite(a.fitness);
        const bool finB = std::isfinite(b.fitness);
        if (finA != finB) return finA;
        if (!finA && !finB) return a.age < b.age;
        return (a.fitness >= b.fitness && a.age <= b.age) &&
               (a.fitness > b.fitness || a.age < b.age);
    };

    std::size_t frontBuf[32] {};
    std::vector<std::size_t> frontDyn;
    std::size_t* front = frontBuf;
    if (k > 32) {
        frontDyn.resize(static_cast<std::size_t>(k));
        front = frontDyn.data();
    }

    int frontSize = 0;
    for (int i = 0; i < k; ++i) {
        bool isDominated = false;
        for (int j = 0; j < k; ++j) {
            if (i == j) continue;
            if (dominates(candidates[j], candidates[i])) {
                isDominated = true;
                break;
            }
        }
        if (!isDominated) {
            front[frontSize++] = candidates[i];
        }
    }

    if (frontSize <= 0) {
        return candidates[0];
    }
    if (frontSize == 1) {
        return front[0];
    }
    std::uniform_int_distribution<int> frontDist(0, frontSize - 1);
    return front[frontDist(rng)];
}

std::pair<Individual, Individual> SymbolicRegression::crossover(const Individual& p1,
                                                                const Individual& p2,
                                                                std::mt19937& rng) const {
    Individual c1(p1);
    Individual c2(p2);

    auto slots1 = c1.collectSlots();
    auto slots2 = c2.collectSlots();
    if (slots1.empty() || slots2.empty()) {
        c1.age = p1.age + 1;
        c2.age = p2.age + 1;
        return {std::move(c1), std::move(c2)};
    }

    std::uniform_int_distribution<std::size_t> d1(0, slots1.size() - 1);
    std::uniform_int_distribution<std::size_t> d2(0, slots2.size() - 1);

    bool crossed = false;
    constexpr int maxAttempts = 8;
    for (int attempt = 0; attempt < maxAttempts; ++attempt) {
        const NodeSlot& s1 = slots1[d1(rng)];
        const NodeSlot& s2 = slots2[d2(rng)];

        if (s1.depth + s2.subtreeHeight <= config.maxTreeDepth &&
            s2.depth + s1.subtreeHeight <= config.maxTreeDepth) {
            std::swap(*s1.ptr, *s2.ptr);
            if (config.forbidNestedTranscendentals &&
                (violatesNestedConstraints(c1.ast) || violatesNestedConstraints(c2.ast))) {
                std::swap(*s1.ptr, *s2.ptr);
                continue;
            }
            c1.updateTreeStats();
            c2.updateTreeStats();
            c1.age = 0;
            c2.age = 0;
            c1.dirty = true;
            c2.dirty = true;
            c1.costValid = false;
            c2.costValid = false;
            crossed = true;
            break;
        }
    }

    if (!crossed) {
        c1.age = p1.age + 1;
        c2.age = p2.age + 1;
    }

    return {std::move(c1), std::move(c2)};
}

bool SymbolicRegression::mutate(Individual& ind, std::mt19937& rng) const {
    Individual backup;
    if (config.forbidNestedTranscendentals) {
        backup = ind;
    }

    auto slots = ind.collectSlots();
    if (slots.empty()) return false;

    std::uniform_real_distribution<double> actionDist(0.0, 1.0);
    const double roll = actionDist(rng);

    bool applied = false;

    // 1. Hoist mutation (encolhe a arvore promovendo um filho)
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

    // 2. Insert / Wrap mutation (encapsula um no existente sem destrui-lo)
    if (!applied && roll < config.hoistMutationProb + config.insertMutationProb) {
        const bool hasBin = !allowedBinaryOps_.empty();
        const bool hasUn  = !allowedUnaryOps_.empty();

        if (hasBin || hasUn) {
            std::vector<std::size_t> eligibleIdx;
            eligibleIdx.reserve(slots.size());
            for (std::size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].depth + slots[i].subtreeHeight + 1 <= config.maxTreeDepth) {
                    eligibleIdx.push_back(i);
                }
            }

            if (!eligibleIdx.empty()) {
                std::uniform_int_distribution<std::size_t> pickDist(0, eligibleIdx.size() - 1);
                const NodeSlot& target = slots[eligibleIdx[pickDist(rng)]];
                BaseNode* current = *target.ptr;

                bool chooseUnary = false;
                if (hasBin && hasUn) {
                    chooseUnary = std::bernoulli_distribution(0.30)(rng);
                } else {
                    chooseUnary = hasUn;
                }

                if (chooseUnary) {
                    std::uniform_int_distribution<std::size_t> opDist(
                        0, allowedUnaryOps_.size() - 1);
                    *target.ptr = makeUnaryNode(allowedUnaryOps_[opDist(rng)], current);
                } else {
                    std::uniform_int_distribution<std::size_t> opDist(
                        0, allowedBinaryOps_.size() - 1);
                    const OpType op = allowedBinaryOps_[opDist(rng)];

                    const int siblingMaxDepth =
                        (target.depth + 2 <= config.maxTreeDepth &&
                         std::bernoulli_distribution(0.25)(rng))
                            ? 1
                            : 0;
                    BaseNode* sibling = randomNode(0, siblingMaxDepth, 0, rng);

                    if (std::bernoulli_distribution(0.5)(rng)) {
                        *target.ptr = makeBinaryNode(op, current, sibling);
                    } else {
                        *target.ptr = makeBinaryNode(op, sibling, current);
                    }
                }
                applied = true;
            }
        }
    }

    // 3. Subtree mutation (substitui uma subarvore por outra aleatoria)
    if (!applied &&
        roll < config.hoistMutationProb + config.insertMutationProb + config.subtreeMutationProb) {
        std::uniform_int_distribution<std::size_t> slotDist(0, slots.size() - 1);
        const NodeSlot& target = slots[slotDist(rng)];
        int remainingDepth = std::max(0, config.maxTreeDepth - target.depth);
        int maxSubtreeDepth = std::min(3, remainingDepth);
        Individual::destroyAST(*target.ptr);
        *target.ptr = randomNode(0, maxSubtreeDepth, 0, rng);
        applied = true;
    }

    // 4. Point mutation (troca operador, perturba constante ou troca variavel)
    if (!applied) {
        std::uniform_int_distribution<std::size_t> slotDist(0, slots.size() - 1);
        const NodeSlot& target = slots[slotDist(rng)];
        BaseNode* current = *target.ptr;

        if (auto* bin = dynamic_cast<BinaryNode*>(current)) {
            if (allowedBinaryOps_.size() > 1) {
                std::uniform_int_distribution<std::size_t> opDist(
                    0, allowedBinaryOps_.size() - 1);
                OpType newOp = allowedBinaryOps_[opDist(rng)];
                BaseNode* replacement = makeBinaryNode(newOp, bin->left, bin->right);
                bin->left = nullptr;
                bin->right = nullptr;
                delete bin;
                *target.ptr = replacement;
                applied = true;
            }
        } else if (auto* un = dynamic_cast<UnaryNode*>(current)) {
            if (allowedUnaryOps_.size() > 1) {
                std::uniform_int_distribution<std::size_t> opDist(
                    0, allowedUnaryOps_.size() - 1);
                OpType newOp = allowedUnaryOps_[opDist(rng)];
                BaseNode* replacement = makeUnaryNode(newOp, un->child);
                un->child = nullptr;
                delete un;
                *target.ptr = replacement;
                applied = true;
            }
        } else if (auto* c = dynamic_cast<ConstantNode*>(current)) {
            if (std::bernoulli_distribution(0.8)(rng)) {
                if (std::bernoulli_distribution(0.5)(rng)) {
                    std::normal_distribution<double> noise(0.0, 1.0);
                    c->value += noise(rng);
                } else {
                    std::uniform_real_distribution<double> scale(0.5, 1.5);
                    c->value *= scale(rng);
                }
                if (std::bernoulli_distribution(0.10)(rng)) {
                    c->value = -c->value;
                }
                c->value = std::clamp(c->value, -1e4, 1e4);
            } else {
                std::uniform_int_distribution<std::size_t> varDist(0, vars.size() - 1);
                delete c;
                *target.ptr = new VariableNode(static_cast<int>(varDist(rng)));
            }
            applied = true;
        } else if (auto* v = dynamic_cast<VariableNode*>(current)) {
            if (vars.size() > 1 && std::bernoulli_distribution(0.5)(rng)) {
                std::uniform_int_distribution<std::size_t> varDist(0, vars.size() - 1);
                v->id = static_cast<int>(varDist(rng));
            } else {
                std::uniform_real_distribution<double> valDist(-5.0, 5.0);
                delete v;
                *target.ptr = new ConstantNode(valDist(rng), -1);
            }
            applied = true;
        }
    }

    if (!applied) {
        return false;
    }

    if (config.forbidNestedTranscendentals && violatesNestedConstraints(ind.ast)) {
        ind = std::move(backup);
        return false;
    }

    ind.updateTreeStats();
    ind.age = 0;
    ind.dirty = true;
    ind.costValid = false;
    return true;
}
void SymbolicRegression::crossPopulation() {
    const std::size_t popSize = static_cast<std::size_t>(config.populationSize);
    const std::size_t maxElites = static_cast<std::size_t>(config.elitismCount);
    const std::size_t nImmigrants = std::min(
        popSize - maxElites,
        static_cast<std::size_t>(std::round(popSize * config.immigrantRate)));

    const int immMin = std::min(config.minInitDepth, 1);
    const int immMax = std::max(immMin, std::min(3, config.maxInitDepth));

    std::uint64_t retiredThisGen = 0;

    #pragma omp parallel for schedule(static) reduction(+:retiredThisGen)
    for (int islIdx = 0; islIdx < static_cast<int>(islands.size()); ++islIdx) {
        auto& pop = islands[static_cast<std::size_t>(islIdx)];
        auto& rng = islandRngs_[static_cast<std::size_t>(islIdx)];
        std::uniform_int_distribution<int> immDepthDist(immMin, immMax);
        std::bernoulli_distribution mutDist(config.mutationRate);

        std::vector<Individual> nextPop;
        nextPop.reserve(popSize);

        std::unordered_set<std::string> seenElites;
        for (const auto& ind : pop) {
            if (nextPop.size() >= maxElites) break;
            if (!ind.ast) continue;
            if (config.maxIndividualAge > 0 && ind.age >= config.maxIndividualAge) {
                ++retiredThisGen;
                continue;
            }
            std::string repr = ind.ast->getString();
            if (seenElites.insert(repr).second) {
                Individual elite(ind);
                ++elite.age;
                nextPop.push_back(std::move(elite));
            }
        }

        for (std::size_t i = 0; i < nImmigrants && nextPop.size() < popSize; ++i) {
            nextPop.emplace_back(randomNode(immMin, immDepthDist(rng), 0, rng)); // age = 0
        }

        while (nextPop.size() < popSize) {
            std::size_t p1 = tournamentSelection(pop, rng);
            std::size_t p2 = tournamentSelection(pop, rng);
            if (p1 == p2) {
                p2 = (p1 + 1) % popSize;
            }

            auto [child1, child2] = crossover(pop[p1], pop[p2], rng);

            if (mutDist(rng) && mutate(child1, rng)) {
                child1.age = 0;
            }
            nextPop.push_back(std::move(child1));

            if (nextPop.size() < popSize) {
                if (mutDist(rng) && mutate(child2, rng)) {
                    child2.age = 0;
                }
                nextPop.push_back(std::move(child2));
            }
        }

        pop = std::move(nextPop);
    }

    stats_.agedOutCount += retiredThisGen;
}

void SymbolicRegression::pruneConstants(Individual& ind) {
    if (!ind.ast || ind.nconstants == 0) return;

    const std::size_t nSamples = X.size();
    const double n = static_cast<double>(nSamples);
    const double logN = std::log(std::max(n, 2.0));
    const bool canUseJitF64 = config.useJIT && !X_ptrs_f64_.empty();
    const int polishIter = std::max(20, std::min(50, config.lbfgsMaxIter));

    auto evalMSE_F64 = [&](const Individual& cand, const std::vector<double>& coeffs) -> double {
        if (canUseJitF64) {
            try {
                JIT jit = JIT::compileMSE(
                    cand.ast, vars, config.simdMode, config.enableFMA, false, Precision::F64);
                return coeffs.empty()
                           ? jit.evalMSE(X_ptrs_f64_.data(), Y.data(), nSamples)
                           : jit.evalMSE(X_ptrs_f64_.data(), coeffs.data(), Y.data(), nSamples);
            } catch (const std::runtime_error&) {
                // fallback para avaliacao exata na AST
            }
        }
        return calculateMSEExact(cand, coeffs, Precision::F64);
    };

    auto computeFitnessBIC = [&](double mse, int nleafs) -> double {
        if (!std::isfinite(mse)) return -std::numeric_limits<double>::infinity();
        const double mseSafe = std::max(mse, 1e-16);
        const double bic = n * std::log(mseSafe)
                         + config.parsimonyWeight * static_cast<double>(nleafs) * logN;
        return -bic;
    };

    auto polishF64 = [&](Individual& cand) -> double {
        auto coeffs = cand.getConstants();
        if (coeffs.empty()) {
            return evalMSE_F64(cand, coeffs);
        }

        double bestMse = evalMSE_F64(cand, coeffs);
        if (config.lbfgsMaxIter <= 0) return bestMse;

        auto checkFinite = [](const std::vector<double>& v, std::size_t expected) {
            if (v.size() != expected) return false;
            for (double x : v) {
                if (!std::isfinite(x)) return false;
            }
            return true;
        };

        const OptimizerType polishOpt = resolveIslandOptimizer(
            OptimizerType::BFGS, 0, coeffs.size(), config.bfgsMaxDim);

        std::vector<double> optCoeffs;
        double optMse = std::numeric_limits<double>::infinity();
        bool usedJIT = false;

        if (canUseJitF64) {
            try {
                JIT jit = JIT::compileMSE(
                    cand.ast, vars, config.simdMode, config.enableFMA, false, Precision::F64);
                usedJIT = true;

                auto optFunc = [&](const std::vector<double>& c) -> double {
                    const double m = jit.evalMSE(X_ptrs_f64_.data(), c.data(), Y.data(), nSamples);
                    return std::isfinite(m) ? m : 1e30;
                };

                optCoeffs = runConstantOptimizer(
                    polishOpt, optFunc, coeffs, polishIter,
                    config.lbfgsHistory, Precision::F64);

                if (checkFinite(optCoeffs, coeffs.size())) {
                    optMse = jit.evalMSE(X_ptrs_f64_.data(), optCoeffs.data(), Y.data(), nSamples);
                }
            } catch (const std::runtime_error&) {
                usedJIT = false;
            }
        }

        if (!usedJIT) {
            auto optFunc = [&](const std::vector<double>& c) -> double {
                const double m = calculateMSEExact(cand, c, Precision::F64);
                return std::isfinite(m) ? m : 1e30;
            };

            optCoeffs = runConstantOptimizer(
                polishOpt, optFunc, coeffs, polishIter,
                config.lbfgsHistory, Precision::F64);

            if (checkFinite(optCoeffs, coeffs.size())) {
                optMse = calculateMSEExact(cand, optCoeffs, Precision::F64);
            }
        }

        if (std::isfinite(optMse) && optMse < bestMse) {
            cand.setConstants(optCoeffs);
            cand.simplify();
            return optMse;
        }
        return bestMse;
    };

    // Baseline exato em FP64 com polimento final via BFGS Denso
    ind.simplify();
    ind.cost = polishF64(ind);
    ind.fitness = computeFitnessBIC(ind.cost, ind.nleafs);
    ind.costValid = true;
    ind.dirty = false;

    static constexpr double kSnapTargets[3] = {0.0, 1.0, -1.0};

    const int maxPasses = std::max(1, ind.nconstants * 2);
    int pass = 0;
    bool improved = true;

    while (improved && ind.nconstants > 0 && pass < maxPasses) {
        improved = false;
        ++pass;
        const auto baseCoeffs = ind.getConstants();
        const int baseNodes = ind.nnodes;
        const int baseConsts = ind.nconstants;

        for (std::size_t idx = 0; idx < baseCoeffs.size(); ++idx) {
            Individual bestCand;
            bool foundSnap = false;

            for (double target : kSnapTargets) {
                if (std::abs(baseCoeffs[idx] - target) <= 1e-12) continue;

                Individual cand(ind);
                auto testCoeffs = baseCoeffs;
                testCoeffs[idx] = target;
                cand.setConstants(testCoeffs);

                cand.simplify();
                if (cand.nnodes >= baseNodes && cand.nconstants >= baseConsts) continue;

                const double candMse = polishF64(cand);
                if (!std::isfinite(candMse)) continue;
                if (cand.nnodes >= baseNodes && cand.nconstants >= baseConsts) continue;

                const double candFit = computeFitnessBIC(candMse, cand.nleafs);
                const bool bicAccepted = (candFit >= ind.fitness);
                const bool mseNegligible = (candMse <= std::max(ind.cost * 1.05, 1e-12));

                if (bicAccepted || mseNegligible) {
                    cand.cost = candMse;
                    cand.fitness = candFit;
                    cand.costValid = true;
                    cand.dirty = false;

                    if (!foundSnap || cand.fitness > bestCand.fitness) {
                        bestCand = std::move(cand);
                        foundSnap = true;
                    }
                }
            }

            if (foundSnap) {
                ind = std::move(bestCand);
                improved = true;
                break;
            }
        }
    }
}

Individual SymbolicRegression::run() {
    using SteadyClock = std::chrono::steady_clock;
    auto elapsedSec = [](SteadyClock::time_point t0) {
        return std::chrono::duration<double>(SteadyClock::now() - t0).count();
    };

    stats_ = SRStats{};
    g_lastLbfgsBreakdown = LbfgsDetailedBreakdown{};
    globalHallOfFame_.clear();
    hasGlobalBest_ = false;
    if (!skeletonCache_) {
        skeletonCache_ = std::make_unique<SkeletonCache>();
    }
    skeletonCache_->reset(config.cacheMaxAttempts, config.cacheMaxEntries);
    const auto tRunStart = SteadyClock::now();

    if (config.verbose && config.useJIT) {
        SIMDMode resolved = config.simdMode;
        if (resolved == SIMDMode::AUTO) {
            resolved = JIT::cpuSupportsAVX512F() ? SIMDMode::AVX512_FMA
                     : JIT::cpuSupportsAVX2FMA() ? SIMDMode::AVX2_FMA
                                                 : SIMDMode::SCALAR_SSE2;
        }
        const bool arenaOk = JIT::threadArena()->isValid();
        const std::string precLabel = config.mixedPrecision
                                          ? "MIXED(F32->F64)"
                                          : JIT::precisionName(config.precision);
        std::cout << "[SR] JIT FUSED_SSE ativo: mode=" << JIT::modeName(resolved)
                  << " | prec=" << precLabel
                  << " | fma=" << (config.enableFMA ? "ON" : "OFF")
                  << " | islands=" << config.numIslands
                  << " | cache=" << (config.enableSkeletonCache ? "ON" : "OFF")
                  << " (k=" << config.cacheMaxAttempts << ")"
                  << " | arena=" << (arenaOk ? "ON" : "FALLBACK") << '\n';
    }

    double bestFitnessEver = -std::numeric_limits<double>::infinity();
    int stagnantGens = 0;

    std::vector<double> islandBestFitness(
        static_cast<std::size_t>(config.numIslands),
        -std::numeric_limits<double>::infinity());
    std::vector<int> islandStagnantGens(
        static_cast<std::size_t>(config.numIslands), 0);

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

        if (config.numIslands > 1 &&
            config.migrationInterval > 0 &&
            config.migrationCount > 0 &&
            ((gen + 1) % config.migrationInterval == 0)) {
            auto tMig = SteadyClock::now();
            migrateIslands();
            stats_.migrateSec += elapsedSec(tMig);
        }

        updateGlobalHallOfFame();

        if (config.islandResetPatience > 0 && gen + 1 < config.maxGenerations) {
            for (std::size_t isl = 0; isl < islands.size(); ++isl) {
                if (islands[isl].empty()) continue;
                const double islBest = islands[isl][0].fitness;
                if (std::isfinite(islBest) && islBest > islandBestFitness[isl] + 1e-4) {
                    islandBestFitness[isl] = islBest;
                    islandStagnantGens[isl] = 0;
                } else if (++islandStagnantGens[isl] >= config.islandResetPatience) {
                    resetIsland(isl);
                    islandBestFitness[isl] = -std::numeric_limits<double>::infinity();
                    islandStagnantGens[isl] = 0;
                }
            }
        }

        const Individual& best = hasGlobalBest_ ? globalBest_ : bestIndividual();

        if (config.onGeneration) {
            config.onGeneration(
                gen + 1,
                config.maxGenerations,
                best.cost,
                best.nnodes,
                best.depth,
                best.nconstants,
                best.ast ? best.ast->getString() : "<null>"
            );
        }

        if (config.verbose) {
            std::cout << "===================================================================\n"
                      << "Generation " << gen << " (islands=" << config.numIslands << ")\n"
                      << "Best           : " << best.ast->getString() << '\n'
                      << "Cost (MSE)     : " << best.cost << '\n'
                      << "Fitness (-BIC) : " << best.fitness
                      << " (leafs=" << best.nleafs
                      << ", consts=" << best.nconstants << ")\n"
                      << "Timings (s)    : simp=" << simpTime
                      << " | opt=" << optTime
                      << " | fit=" << fitTime
                      << " | sort=" << sortTime << '\n';
        }

        if (best.cost <= config.targetCost) {
            if (config.verbose) {
                std::cout << "Converged at generation " << gen << ".\n";
            }
            break;
        }

        if (config.earlyStopPatience > 0) {
            if (best.fitness > bestFitnessEver + 1e-4) {
                bestFitnessEver = best.fitness;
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

    Individual champion = hasGlobalBest_ ? globalBest_ : bestIndividual();
    pruneConstants(champion);
    stats_.totalSec = elapsedSec(tRunStart);
    return champion;
}