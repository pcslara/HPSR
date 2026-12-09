#ifndef __AST_H__
#define __AST_H__

#include <iostream>
#include <vector>
#include <map>

using namespace std;


class BaseNode {

public:     
    bool isLeaf;
    int  arity;
    int  nodeHeight;

    virtual double avail( const vector<double>& constants, const vector<double>& values ) = 0; 
    virtual double avail( const vector<double>& values ) = 0; 


    virtual int height(int currentHeight, int * leafNodes ) = 0;

    virtual string getString() = 0;

    virtual string getIdentifier() = 0;
    
    virtual ~BaseNode() = default;

    bool isLeafNode() { 
        return isLeaf;
    }
};

class BinaryNode : public BaseNode {
public:
    BaseNode* left;
    BaseNode* right;    
    BinaryNode( BaseNode* left, BaseNode* right ) : left ( left ), right( right ){
        arity = 2;
        isLeaf = false;
        nodeHeight = -1;
    }

    virtual double avail( const vector<double>& constants, const vector<double>& values) {
        return operate( left->avail(constants, values), right->avail(constants, values) );
    }

    virtual double avail( const vector<double>& values) {
        return operate( left->avail( values), right->avail( values ) );
    } 

    virtual double operate( double l, double r ) = 0;

    template<typename T> 
    static BinaryNode * createInstance(BaseNode* left, BaseNode* right ) { 
        return new T(left,right); 
    }

    virtual int height(int currentHeight, int * leafNodes ) {
        nodeHeight = max( left->height(currentHeight + 1, leafNodes ), right->height(currentHeight + 1, leafNodes ) );
        return nodeHeight;
    }

    virtual string getString() {
        return "(" + left->getString() + ") " + this->getIdentifier() + " (" + right->getString() + ")";
    } 

    virtual ~BinaryNode() {
        delete left;
        delete right;
    }
};

class UnaryNode : public BaseNode {
public:
    BaseNode* child;   
    UnaryNode( BaseNode* child ) : child ( child ) {
        arity = 1;
        isLeaf = false;
        nodeHeight = -1;
    }
    virtual int height(int currentHeight, int * leafNodes ) {
        nodeHeight = child->height(currentHeight + 1, leafNodes );
        return nodeHeight;
    }

    virtual string getString() {
        return this->getIdentifier() + "(" + child->getString() + ")";
    }

    template<typename T> 
    static UnaryNode * createInstance( BaseNode* child  ) { 
        return new T(child); 
    }

    virtual double operate( double value ) = 0;

    virtual ~UnaryNode() {
        delete child;
    }
};

class LeafNode : public BaseNode {
public:
    LeafNode() {
        arity = 0;
        isLeaf = true;
        nodeHeight = -1;
    }

    virtual int height(int currentHeight, int * leafNodes ) {
        nodeHeight = currentHeight;
        (*leafNodes)++;
        return nodeHeight;
    }
};


class AddNode : public BinaryNode {
public:    
    AddNode(BaseNode* left, BaseNode* right  ) : BinaryNode(left, right ){}
    
    inline virtual double operate( double l, double r ) {
        return l + r;
    }
    virtual string getIdentifier() {
        return "+";
    }
};

class SubNode : public BinaryNode {
public:    
    SubNode(BaseNode* left, BaseNode* right  ) : BinaryNode(left, right ){}
    inline virtual double operate( double l, double r ) {
        return l - r;
    }
    virtual string getIdentifier() {
        return "-";
    } 
};

class MulNode : public BinaryNode {
public:
    MulNode(BaseNode* left, BaseNode* right  ) : BinaryNode(left, right ){}
        
    inline virtual double operate( double l, double r ) {
        //cout << "[MN]" << endl; 
        return l * r;
    }
    virtual string getIdentifier() {
        return "*";
    }
};

class DivNode : public BinaryNode {
public:  
    DivNode(BaseNode* left, BaseNode* right  ) : BinaryNode(left, right ){}
     
    inline virtual double operate( double l, double r ) {
        if( r == 0.0 )
            return 0.0;
        return l / r;
    }
    virtual string getIdentifier() {
        return "/";
    } 
};


class VariableNode : public LeafNode {

public:  
    int id;
  
    VariableNode(int id ) : id( id ) {}
    
    virtual double avail(const vector<double>& constants, const vector<double>& values) {
        //cout << "[VN] RETURNING: " << values[id] << endl;
        return values[id];
    } 

    virtual double avail( const vector<double>& values) {
        return values[id];
    } 

    virtual string getString() {
        return "x" + to_string(id);
    }
   
    virtual string getIdentifier() {
        return "VAR_NODE";
    } 
};

class ConstantNode : public LeafNode{
public: 
    double value;
    // index used to identify this constant inside a AST
    // is used to optimize constants
    int id;
   
    ConstantNode( double value, int id ) : value( value ), id( id ) {}
    
    //ConstantNode( double value ) : value( value ), id( -1 ) {}
    

    virtual double avail(const vector<double>& constants, const vector<double>& values) {
        if( id == -1 ) {
            cout << "IDX Constant not initialized!" << endl;
            exit( 1 );
        }
        return constants[id];
    } 

    virtual double avail(const vector<double>& values) {
        return value;
    } 

    virtual string getString() {
        return to_string( value );
    } 
    virtual string getIdentifier() {
        return "CONST_NODE";
    }
};

#endif
