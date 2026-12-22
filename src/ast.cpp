#include "ast.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <iomanip>

namespace {

std::string formatConstant(double v) {
    if (std::abs(v) == 0.0) return "0";
    std::ostringstream oss;
    oss << std::setprecision(6) << v;
    return oss.str();
}

} // namespace


// =============================================================================
// BinaryNode / UnaryNode / LeafNode
// =============================================================================

BinaryNode::BinaryNode(BaseNode* left, BaseNode* right) : left(left), right(right) {
    arity = 2;
    isLeaf = false;
    nodeHeight = -1;
}

BinaryNode::~BinaryNode() {
    delete left;
    delete right;
}

double BinaryNode::avail(const std::vector<double>& constants,
                         const std::vector<double>& values) const {
    return operate(left->avail(constants, values), right->avail(constants, values));
}

double BinaryNode::avail(const std::vector<double>& values) const {
    return operate(left->avail(values), right->avail(values));
}

float BinaryNode::avail(const std::vector<float>& constants,
                        const std::vector<float>& values) const {
    return operate(left->avail(constants, values), right->avail(constants, values));
}

float BinaryNode::avail(const std::vector<float>& values) const {
    return operate(left->avail(values), right->avail(values));
}

int BinaryNode::height(int currentHeight, int* leafNodes) {
    nodeHeight = std::max(left->height(currentHeight + 1, leafNodes),
                          right->height(currentHeight + 1, leafNodes));
    return nodeHeight;
}

std::string BinaryNode::getString() const {
    const std::string op = getIdentifier();
    const int myPrec = precedence();
    const int lp = left->precedence();
    const int rp = right->precedence();

    const bool isSub = (op == "-");
    const bool isAdd = (op == "+");
    const bool isDiv = (op == "/");
    const bool isPow = (op == "^");

    // Trata "a + (-c)" -> "a - c" e "a - (-c)" -> "a + c"
    if (isAdd || isSub) {
        if (auto* rc = dynamic_cast<const ConstantNode*>(right)) {
            if (rc->value < 0.0) {
                std::string lStr = left->getString();
                if (lp < myPrec) lStr = "(" + lStr + ")";
                const std::string flippedOp = isAdd ? " - " : " + ";
                return lStr + flippedOp + formatConstant(-rc->value);
            }
        }
    }

    // Filho esquerdo
    bool wrapLeft = (lp < myPrec) || (isPow && lp == myPrec);
    if (isPow) {
        if (auto* lc = dynamic_cast<const ConstantNode*>(left); lc && lc->value < 0.0) {
            wrapLeft = true; // (-2.5) ^ x
        }
    }

    // Filho direito
    bool wrapRight = (rp < myPrec) || ((isSub || isDiv) && rp == myPrec);
    if (!isAdd && !isSub) {
        if (auto* rc = dynamic_cast<const ConstantNode*>(right); rc && rc->value < 0.0) {
            wrapRight = true; // x * (-1.4) em vez de x * -1.4
        }
    }

    std::string lStr = left->getString();
    std::string rStr = right->getString();
    if (wrapLeft)  lStr = "(" + lStr + ")";
    if (wrapRight) rStr = "(" + rStr + ")";

    return lStr + " " + op + " " + rStr;
}

UnaryNode::UnaryNode(BaseNode* child) : child(child) {
    arity = 1;
    isLeaf = false;
    nodeHeight = -1;
}

UnaryNode::~UnaryNode() {
    delete child;
}

double UnaryNode::avail(const std::vector<double>& constants,
                        const std::vector<double>& values) const {
    return operate(child->avail(constants, values));
}

double UnaryNode::avail(const std::vector<double>& values) const {
    return operate(child->avail(values));
}

float UnaryNode::avail(const std::vector<float>& constants,
                       const std::vector<float>& values) const {
    return operate(child->avail(constants, values));
}

float UnaryNode::avail(const std::vector<float>& values) const {
    return operate(child->avail(values));
}

int UnaryNode::height(int currentHeight, int* leafNodes) {
    nodeHeight = child->height(currentHeight + 1, leafNodes);
    return nodeHeight;
}

std::string UnaryNode::getString() const {
    return getIdentifier() + "(" + child->getString() + ")";
}

LeafNode::LeafNode() {
    arity = 0;
    isLeaf = true;
    nodeHeight = -1;
}

int LeafNode::height(int currentHeight, int* leafNodes) {
    nodeHeight = currentHeight;
    if (leafNodes) {
        (*leafNodes)++;
    }
    return nodeHeight;
}

// =============================================================================
// Operadores Binarios
// =============================================================================

AddNode::AddNode(BaseNode* left, BaseNode* right) : BinaryNode(left, right) {}
double AddNode::operate(double l, double r) const { return l + r; }
float AddNode::operate(float l, float r) const { return l + r; }
std::string AddNode::getIdentifier() const { return "+"; }

SubNode::SubNode(BaseNode* left, BaseNode* right) : BinaryNode(left, right) {}
double SubNode::operate(double l, double r) const { return l - r; }
float SubNode::operate(float l, float r) const { return l - r; }
std::string SubNode::getIdentifier() const { return "-"; }

MulNode::MulNode(BaseNode* left, BaseNode* right) : BinaryNode(left, right) {}
double MulNode::operate(double l, double r) const { return l * r; }
float MulNode::operate(float l, float r) const { return l * r; }
std::string MulNode::getIdentifier() const { return "*"; }

DivNode::DivNode(BaseNode* left, BaseNode* right) : BinaryNode(left, right) {}
double DivNode::operate(double l, double r) const { return l / r; }
float DivNode::operate(float l, float r) const { return l / r; }
std::string DivNode::getIdentifier() const { return "/"; }

PowNode::PowNode(BaseNode* left, BaseNode* right) : BinaryNode(left, right) {}
double PowNode::operate(double l, double r) const { return std::pow(l, r); }
float PowNode::operate(float l, float r) const { return std::pow(l, r); }
std::string PowNode::getIdentifier() const { return "^"; }

// =============================================================================
// Operadores Unarios (Grupo A: Hardware)
// =============================================================================

NegNode::NegNode(BaseNode* child) : UnaryNode(child) {}
double NegNode::operate(double v) const { return -v; }
float NegNode::operate(float v) const { return -v; }
std::string NegNode::getIdentifier() const { return "neg"; }

AbsNode::AbsNode(BaseNode* child) : UnaryNode(child) {}
double AbsNode::operate(double v) const { return std::abs(v); }
float AbsNode::operate(float v) const { return std::abs(v); }
std::string AbsNode::getIdentifier() const { return "abs"; }

SquareNode::SquareNode(BaseNode* child) : UnaryNode(child) {}
double SquareNode::operate(double v) const { return v * v; }
float SquareNode::operate(float v) const { return v * v; }
std::string SquareNode::getIdentifier() const { return "square"; }

CubeNode::CubeNode(BaseNode* child) : UnaryNode(child) {}
double CubeNode::operate(double v) const { return (v * v) * v; }
float CubeNode::operate(float v) const { return (v * v) * v; }
std::string CubeNode::getIdentifier() const { return "cube"; }

SqrtNode::SqrtNode(BaseNode* child) : UnaryNode(child) {}
double SqrtNode::operate(double v) const { return std::sqrt(v); }
float SqrtNode::operate(float v) const { return std::sqrt(v); }
std::string SqrtNode::getIdentifier() const { return "sqrt"; }

InvNode::InvNode(BaseNode* child) : UnaryNode(child) {}
double InvNode::operate(double v) const { return 1.0 / v; }
float InvNode::operate(float v) const { return 1.0f / v; }
std::string InvNode::getIdentifier() const { return "inv"; }

ReluNode::ReluNode(BaseNode* child) : UnaryNode(child) {}
double ReluNode::operate(double v) const { return std::isnan(v) ? v : (v > 0.0 ? v : 0.0); }
float ReluNode::operate(float v) const { return std::isnan(v) ? v : (v > 0.0f ? v : 0.0f); }
std::string ReluNode::getIdentifier() const { return "relu"; }

// =============================================================================
// Operadores Unarios (Grupo B: Transcendentais)
// =============================================================================

ExpNode::ExpNode(BaseNode* child) : UnaryNode(child) {}
double ExpNode::operate(double v) const { return std::exp(v); }
float ExpNode::operate(float v) const { return std::exp(v); }
std::string ExpNode::getIdentifier() const { return "exp"; }

LogNode::LogNode(BaseNode* child) : UnaryNode(child) {}
double LogNode::operate(double v) const { return std::log(v); }
float LogNode::operate(float v) const { return std::log(v); }
std::string LogNode::getIdentifier() const { return "log"; }

SinNode::SinNode(BaseNode* child) : UnaryNode(child) {}
double SinNode::operate(double v) const { return std::sin(v); }
float SinNode::operate(float v) const { return std::sin(v); }
std::string SinNode::getIdentifier() const { return "sin"; }

CosNode::CosNode(BaseNode* child) : UnaryNode(child) {}
double CosNode::operate(double v) const { return std::cos(v); }
float CosNode::operate(float v) const { return std::cos(v); }
std::string CosNode::getIdentifier() const { return "cos"; }

TanhNode::TanhNode(BaseNode* child) : UnaryNode(child) {}
double TanhNode::operate(double v) const { return std::tanh(v); }
float TanhNode::operate(float v) const { return std::tanh(v); }
std::string TanhNode::getIdentifier() const { return "tanh"; }


ErfNode::ErfNode(BaseNode* child) : UnaryNode(child) {}
double ErfNode::operate(double v) const { return std::erf(v); }
float ErfNode::operate(float v) const { return std::erf(v); }
std::string ErfNode::getIdentifier() const { return "erf"; }

// =============================================================================
// Folhas
// =============================================================================

VariableNode::VariableNode(int id) : id(id) {}

double VariableNode::avail(const std::vector<double>&,
                           const std::vector<double>& values) const {
    return values[static_cast<std::size_t>(id)];
}

double VariableNode::avail(const std::vector<double>& values) const {
    return values[static_cast<std::size_t>(id)];
}

float VariableNode::avail(const std::vector<float>&,
                          const std::vector<float>& values) const {
    return values[static_cast<std::size_t>(id)];
}

float VariableNode::avail(const std::vector<float>& values) const {
    return values[static_cast<std::size_t>(id)];
}

std::string VariableNode::getString() const { return "x" + std::to_string(id); }
std::string VariableNode::getIdentifier() const { return "VAR_NODE"; }

ConstantNode::ConstantNode(double value, int id) : value(value), id(id) {}

double ConstantNode::avail(const std::vector<double>& constants,
                           const std::vector<double>&) const {
    if (id < 0 || static_cast<std::size_t>(id) >= constants.size()) {
        throw std::out_of_range("ConstantNode: constant id not initialized or out of range.");
    }
    return constants[static_cast<std::size_t>(id)];
}

double ConstantNode::avail(const std::vector<double>&) const { return value; }

float ConstantNode::avail(const std::vector<float>& constants,
                          const std::vector<float>&) const {
    if (id < 0 || static_cast<std::size_t>(id) >= constants.size()) {
        throw std::out_of_range("ConstantNode: constant id not initialized or out of range.");
    }
    return constants[static_cast<std::size_t>(id)];
}

float ConstantNode::avail(const std::vector<float>&) const {
    return static_cast<float>(value);
}
std::string ConstantNode::getString() const {
    return formatConstant(value);
}
std::string ConstantNode::getIdentifier() const { return "CONST_NODE"; }