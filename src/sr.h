#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ast.h"
#include "jit.h"

enum class OpType : int {
    VAR = 0,
    CONST = 1,
    // Binarios
    ADD = 2,
    SUB = 3,
    MUL = 4,
    DIV = 5,
    POW = 6,
    // Unarios (Grupo A: Hardware)
    NEG = 7,
    ABS = 8,
    SQUARE = 9,
    CUBE = 10,
    SQRT = 11,
    INV = 12,
    RELU = 13,
    // Unarios (Grupo B: Transcendentais)
    EXP = 14,
    LOG = 15,
    SIN = 16,
    COS = 17,
    TANH = 18,
    ERF = 19
};

enum class OptimizerType {
    LBFGS,
    BFGS,
    NELDER_MEAD,
    MIXED_ISLANDS
};

struct SRConfig {
    int populationSize = 120;            // tamanho da populacao por ilha
    int maxGenerations = 250;
    int elitismCount   = 3;
    int tournamentSize = 3;
    int minInitDepth = 1;
    int maxInitDepth = 4;
    int maxTreeDepth = 7;
    int lbfgsMaxIter = 35;
    int lbfgsHistory = 10;
    int earlyStopPatience = 0;          // 0 = desabilitado; >0 = para apos N geracoes sem melhora no BIC
    double mutationRate = 0.25;
    double hoistMutationProb = 0.25;    // poda: promove um filho para o lugar do pai
    double subtreeMutationProb = 0.25;  // substitui o no por uma subarvore nova
    double immigrantRate = 0.10;        // fracao de arvores novas rasas por geracao
    double parsimonyWeight = 8.0;       // peso da complexidade no criterio BIC
    double targetCost = 1e-8;
    bool useJIT = true;
    SIMDMode simdMode = SIMDMode::AUTO;
    Precision precision = Precision::F64; // Precision::F64 ou Precision::F32
    bool mixedPrecision = false;          // true: triagem e sonda L-BFGS em F32, polimento/BIC em F64
    bool enableFMA = true;
    bool verbose = true;

    unsigned int seed = 2026;           // semente deterministica da evolucao

    int lbfgsProbeIter = 12;            // iteracoes iniciais de sonda antes de liberar o teto
    int lbfgsTopK = 12;                 // top-K por MSE inicial que recebem teto completo
    double lbfgsSkipFactor = 1e4;       // pula L-BFGS se initialMSE > bestCost * lbfgsSkipFactor
    double lbfgsImproveRatio = 0.25;    // exige reducao minima na sonda para continuar ate lbfgsMaxIter

    int numIslands = 9;                 // numero de subpopulacoes independentes
    int migrationInterval = 10;         // migra a cada N geracoes
    int migrationCount = 3;             // quantos elites migram por ilha

    OptimizerType optimizer = OptimizerType::LBFGS;
    int bfgsMaxDim = 16;                // Acima disso, BFGS Denso faz fallback automatico para L-BFGS

    double insertMutationProb = 0.25;

    bool forbidNestedTranscendentals = true;
    int islandResetPatience = 45;       // 0 desativa o reset automatico de ilhas

    int maxIndividualAge = 30;          // 0 desativa aposentadoria por idade
    bool ageFitnessTournament = true;   // torneio Pareto multiobjetivo (fitness, age)

    // Cache de esqueletos simbolicos (memorizacao de constantes por estrutura canonica)
    bool enableSkeletonCache = false;
    int cacheMaxAttempts = 3;           // otimizacoes Full antes de reutilizar (por otimizador)
    int cacheMaxNodes = 28;             // ignora arvores maiores que isso
    int cacheMaxConsts = 16;            // ignora arvores com mais constantes que isso
    std::size_t cacheMaxEntries = 65536;// teto global de entradas (dividido entre shards)

    std::function<void(int gen, int maxGen, double bestCost, int nodes, int depth, int nconst, const std::string& expr)> onGeneration = nullptr;
};

struct SRStats {
    int generationsRun = 0;
    double totalSec = 0.0;
    double simpSec = 0.0;
    double optSec = 0.0;
    double fitSec = 0.0;
    double sortSec = 0.0;
    double crossSec = 0.0;
    double migrateSec = 0.0;

    std::uint64_t islandResets = 0;
    std::uint64_t agedOutCount = 0;

    // Tempo acumulado entre threads OpenMP (dividir por num_threads para tempo de parede)
    double jitCompileThreadSec = 0.0;
    double kernelEvalThreadSec = 0.0;
    std::uint64_t jitCompilations = 0;
    std::uint64_t kernelEvaluations = 0;
    std::uint64_t lbfgsCalls = 0;
    std::uint64_t migrations = 0;

    // Breakdown detalhado de optimizeCoefficients()
    double lbfgsInitScreenSec = 0.0;
    double lbfgsSortPrepSec   = 0.0;
    double lbfgsProbeSec      = 0.0;
    double lbfgsFullSec       = 0.0;
    double lbfgsPostApplySec  = 0.0;

    std::uint64_t lbfgsSkippedNoConst    = 0;
    std::uint64_t lbfgsSkippedBadFactor  = 0;
    std::uint64_t lbfgsEnteredCandidates = 0;
    std::uint64_t lbfgsTopKDirectFull    = 0;
    std::uint64_t lbfgsProbeRuns         = 0;
    std::uint64_t lbfgsProbePromoted     = 0;
    std::uint64_t lbfgsProbeRejected     = 0;
    std::uint64_t lbfgsFullRuns          = 0;

    // Telemetria do Cache de Esqueletos
    std::uint64_t cacheHits    = 0;
    std::uint64_t cacheMisses  = 0;
    std::uint64_t cacheSkipped = 0;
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
    int age = 0;
    bool dirty = true;
    bool costValid = false;

    Individual() = default;
    explicit Individual(BaseNode* root);
    ~Individual();

    Individual(const Individual& other);
    Individual(Individual&& other) noexcept;
    Individual& operator=(const Individual& other);
    Individual& operator=(Individual&& other) noexcept;

    friend void swap(Individual& a, Individual& b) noexcept;

    double getFitness() const noexcept { return fitness; }

    std::vector<double> getConstants() const;
    void setConstants(const std::vector<double>& constants);
    void updateTreeStats();

    bool simplify();

    void computeCost(const std::vector<std::vector<double>>& X,
                     const std::vector<double>& Y);

    void computeCost(const std::vector<std::vector<float>>& X,
                     const std::vector<float>& Y);

    void computeCostJIT(const std::vector<std::string>& vars,
                        const double* const* X_ptrs,
                        const std::vector<double>& Y,
                        SIMDMode simdMode = SIMDMode::AUTO,
                        bool enableFMA = true);

    void computeCostJIT(const std::vector<std::string>& vars,
                        const float* const* X_ptrs,
                        const std::vector<float>& Y,
                        SIMDMode simdMode = SIMDMode::AUTO,
                        bool enableFMA = true);

    std::vector<NodeSlot> collectSlots();

    static void destroyAST(BaseNode* node) noexcept;
    static BaseNode* cloneAST(const BaseNode* node);

private:
    static constexpr double kZeroEps = 1e-12;

    struct LinearTerm {
        double coeff;
        BaseNode* expr; // nullptr representa constante pura
    };

    static std::string canonicalKey(const BaseNode* node);
    static void extractAddTerms(BaseNode* n, double sign, std::vector<LinearTerm>& terms);
    static void extractMulFactors(BaseNode* n,
                                  double& constProd,
                                  std::vector<BaseNode*>& factors,
                                  int divLiftDepth = 0);
    static void simplifyMul(BaseNode*& node, int divLiftDepth = 0);
    static void collectMulFactorKeysReadOnly(const BaseNode* n, std::vector<std::string>& keys);
    static void decomposeTermFactors(BaseNode* expr,
                                     double sign,
                                     double& coeffOut,
                                     std::vector<BaseNode*>& mulFactors);
    static bool tryFactorCommonInAdd(std::vector<LinearTerm>& terms, BaseNode*& outNode);
    static void simplifyAddSub(BaseNode*& node);
    static double extractConstSumOnly(const BaseNode* n, double sign = 1.0);
    static BaseNode* scaleSubtree(BaseNode* n, double factor);
    static bool simplifyDiv(BaseNode*& node);
    static void simplifyBottomUp(BaseNode*& node);

    static void collectConstants(const BaseNode* node, std::vector<double>& constants);
    static void setConstantsRecursive(BaseNode* node,
                                      const std::vector<double>& constants,
                                      std::size_t& index);
    int computeStatsRecursive(BaseNode* node, int currDepth);
    static int collectSlotsRecursive(BaseNode*& node, int currDepth, std::vector<NodeSlot>& out);
    static bool simplifyUnary(BaseNode*& node);
    static bool simplifyPow(BaseNode*& node);
};

class SymbolicRegression {
public:
    SymbolicRegression(const std::vector<std::string>& vars,
                       const std::vector<std::string>& allowedOpStrings,
                       std::vector<std::vector<double>> X,
                       std::vector<double> Y,
                       SRConfig config = {});

    SymbolicRegression(const std::vector<std::string>& vars,
                       const std::vector<std::string>& allowedOpStrings,
                       const std::vector<std::vector<float>>& X,
                       const std::vector<float>& Y,
                       SRConfig config = {});

    ~SymbolicRegression();

    SymbolicRegression(const SymbolicRegression&) = delete;
    SymbolicRegression& operator=(const SymbolicRegression&) = delete;

    Individual run();

    void pruneConstants(Individual& ind);

    const Individual& bestIndividual() const {
        const Individual* best = &islands.front().front();
        for (const auto& isl : islands) {
            if (!isl.empty() && isl.front().getFitness() > best->getFitness()) {
                best = &isl.front();
            }
        }
        return *best;
    }

    const SRStats& stats() const noexcept { return stats_; }

private:
    struct SkeletonCache;

    SRConfig config;
    SRStats stats_;
    std::vector<std::vector<Individual>> islands;

    std::vector<std::vector<double>> X;
    std::vector<double> Y;
    std::vector<std::vector<double>> X_cols_f64_;
    std::vector<const double*> X_ptrs_f64_;

    std::vector<std::vector<float>> X_cols_f32_;
    std::vector<const float*> X_ptrs_f32_;
    std::vector<float> Y_f32_;

    std::vector<OpType> allowedBinaryOps_;
    std::vector<OpType> allowedUnaryOps_;
    std::vector<std::string> vars;

    std::unordered_map<int, Individual> globalHallOfFame_;
    std::unique_ptr<SkeletonCache> skeletonCache_;

    Individual globalBest_;
    bool hasGlobalBest_ = false;

    static bool violatesNestedConstraints(const BaseNode* node,
                                          bool inTrig = false,
                                          bool inExpLog = false) noexcept;

    BaseNode* randomNodeConstrained(int minDepth,
                                    int maxDepth,
                                    int currDepth,
                                    std::mt19937& rng,
                                    bool inTrig,
                                    bool inExpLog) const;

    void updateGlobalHallOfFame();
    void resetIsland(std::size_t islandIdx);
    bool needsF32Buffers() const noexcept {
        return config.precision == Precision::F32 || config.mixedPrecision;
    }

    bool needsF64Buffers() const noexcept {
        return config.precision == Precision::F64 || config.mixedPrecision || !config.useJIT;
    }

    Precision screenPrecision() const noexcept {
        return config.mixedPrecision ? Precision::F32 : config.precision;
    }

    Precision polishPrecision() const noexcept {
        return config.mixedPrecision ? Precision::F64 : config.precision;
    }

    void initCommon(const std::vector<std::string>& allowedOpStrings);
    void buildSoAFromF64();
    void buildSoAFromF32(const std::vector<std::vector<float>>& Xf, const std::vector<float>& Yf);

    std::mt19937 globalRng_;
    std::vector<std::mt19937> islandRngs_;
    
    void initRngs();

    void parseOperators(const std::vector<std::string>& opStrings);
    void initPopulation();

    BaseNode* randomNode(int minDepth, int maxDepth, int currDepth, std::mt19937& rng) const;

    double calculateMSEExact(const Individual& ind,
                             const std::vector<double>& coeffs,
                             Precision prec) const;

    void simplifyPopulation();
    void optimizeCoefficients();
    void updateFitness();
    void sortIndividuals();
    void migrateIslands();
    std::size_t tournamentSelection(const std::vector<Individual>& island, std::mt19937& rng) const;
    std::pair<Individual, Individual> crossover(const Individual& p1,
                                                const Individual& p2,
                                                std::mt19937& rng) const;
    bool mutate(Individual& ind, std::mt19937& rng) const;
    void crossPopulation();

    static BaseNode* makeUnaryNode(OpType op, BaseNode* child);
    static BaseNode* makeBinaryNode(OpType op, BaseNode* a, BaseNode* b);
};