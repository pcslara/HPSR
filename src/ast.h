#pragma once

#include <string>
#include <vector>

class BaseNode {
public:
    bool isLeaf = false;
    int arity = 0;
    int nodeHeight = -1;

    virtual double avail(const std::vector<double>& constants,
                         const std::vector<double>& values) const = 0;
    virtual double avail(const std::vector<double>& values) const = 0;

    virtual float avail(const std::vector<float>& constants,
                        const std::vector<float>& values) const = 0;
    virtual float avail(const std::vector<float>& values) const = 0;

    virtual int height(int currentHeight, int* leafNodes) = 0;

    virtual int precedence() const { return 5; }
    virtual std::string getString() const = 0;
    virtual std::string getIdentifier() const = 0;

    virtual ~BaseNode() = default;

    bool isLeafNode() const noexcept { return isLeaf; }
};

class BinaryNode : public BaseNode {
public:
    BaseNode* left = nullptr;
    BaseNode* right = nullptr;

    BinaryNode(BaseNode* left, BaseNode* right);
    ~BinaryNode() override;

    double avail(const std::vector<double>& constants,
                 const std::vector<double>& values) const override;
    double avail(const std::vector<double>& values) const override;

    float avail(const std::vector<float>& constants,
                const std::vector<float>& values) const override;
    float avail(const std::vector<float>& values) const override;

    virtual double operate(double l, double r) const = 0;
    virtual float operate(float l, float r) const = 0;

    template <typename T>
    static BinaryNode* createInstance(BaseNode* left, BaseNode* right) {
        return new T(left, right);
    }

    int height(int currentHeight, int* leafNodes) override;
    std::string getString() const override;
};

class UnaryNode : public BaseNode {
public:
    BaseNode* child = nullptr;

    explicit UnaryNode(BaseNode* child);
    ~UnaryNode() override;

    double avail(const std::vector<double>& constants,
                 const std::vector<double>& values) const override;
    double avail(const std::vector<double>& values) const override;

    float avail(const std::vector<float>& constants,
                const std::vector<float>& values) const override;
    float avail(const std::vector<float>& values) const override;

    virtual double operate(double value) const = 0;
    virtual float operate(float value) const = 0;

    template <typename T>
    static UnaryNode* createInstance(BaseNode* child) {
        return new T(child);
    }

    int height(int currentHeight, int* leafNodes) override;
    int precedence() const override { return 4; }
    std::string getString() const override;
};

class LeafNode : public BaseNode {
public:
    LeafNode();

    int height(int currentHeight, int* leafNodes) override;
    int precedence() const override { return 5; }
};

// --- Operadores Binarios ---
class AddNode : public BinaryNode {
public:
    AddNode(BaseNode* left, BaseNode* right);
    double operate(double l, double r) const override;
    float operate(float l, float r) const override;
    int precedence() const override { return 1; }
    std::string getIdentifier() const override;
};

class SubNode : public BinaryNode {
public:
    SubNode(BaseNode* left, BaseNode* right);
    double operate(double l, double r) const override;
    float operate(float l, float r) const override;
    int precedence() const override { return 1; }
    std::string getIdentifier() const override;
};

class MulNode : public BinaryNode {
public:
    MulNode(BaseNode* left, BaseNode* right);
    double operate(double l, double r) const override;
    float operate(float l, float r) const override;
    int precedence() const override { return 2; }
    std::string getIdentifier() const override;
};

class DivNode : public BinaryNode {
public:
    DivNode(BaseNode* left, BaseNode* right);
    double operate(double l, double r) const override;
    float operate(float l, float r) const override;
    int precedence() const override { return 2; }
    std::string getIdentifier() const override;
};

class PowNode : public BinaryNode {
public:
    PowNode(BaseNode* left, BaseNode* right);
    double operate(double l, double r) const override;
    float operate(float l, float r) const override;
    int precedence() const override { return 3; }
    std::string getIdentifier() const override;
};

// --- Operadores Unarios (Grupo A: Hardware) ---
class NegNode : public UnaryNode {
public:
    explicit NegNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class AbsNode : public UnaryNode {
public:
    explicit AbsNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class SquareNode : public UnaryNode {
public:
    explicit SquareNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class CubeNode : public UnaryNode {
public:
    explicit CubeNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class SqrtNode : public UnaryNode {
public:
    explicit SqrtNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class InvNode : public UnaryNode {
public:
    explicit InvNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class ReluNode : public UnaryNode {
public:
    explicit ReluNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

// --- Operadores Unarios (Grupo B: Transcendentais) ---
class ExpNode : public UnaryNode {
public:
    explicit ExpNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class LogNode : public UnaryNode {
public:
    explicit LogNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class SinNode : public UnaryNode {
public:
    explicit SinNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class CosNode : public UnaryNode {
public:
    explicit CosNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class TanhNode : public UnaryNode {
public:
    explicit TanhNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};

class ErfNode : public UnaryNode {
public:
    explicit ErfNode(BaseNode* child);
    double operate(double v) const override;
    float operate(float v) const override;
    std::string getIdentifier() const override;
};


// --- Folhas ---
class VariableNode : public LeafNode {
public:
    int id = 0;

    explicit VariableNode(int id);

    double avail(const std::vector<double>& constants,
                 const std::vector<double>& values) const override;
    double avail(const std::vector<double>& values) const override;

    float avail(const std::vector<float>& constants,
                const std::vector<float>& values) const override;
    float avail(const std::vector<float>& values) const override;

    std::string getString() const override;
    std::string getIdentifier() const override;
};

class ConstantNode : public LeafNode {
public:
    double value = 0.0;
    int id = -1;

    ConstantNode(double value, int id = -1);

    double avail(const std::vector<double>& constants,
                 const std::vector<double>& values) const override;
    double avail(const std::vector<double>& values) const override;

    float avail(const std::vector<float>& constants,
                const std::vector<float>& values) const override;
    float avail(const std::vector<float>& values) const override;

    std::string getString() const override;
    std::string getIdentifier() const override;
};