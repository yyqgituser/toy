#ifndef AST_AST_H_
#define AST_AST_H_

#include <memory>
#include <string>
#include <vector>

namespace toy {

struct Location {
    int line;
    int col;
};

class ToyAstVisitor;

class ToyAstNode {
public:
    Location loc;
    ToyAstNode(Location loc) : loc(loc) {}
    virtual ~ToyAstNode() {}
    virtual void accept(std::shared_ptr<ToyAstVisitor> visitor) = 0;
};

// Expression base
class Expr : public ToyAstNode {
public:
    using ToyAstNode::ToyAstNode;
};

// Number literal: 1.0, 2.5, etc. (Toy uses f64 only)
class NumberExpr : public Expr, public std::enable_shared_from_this<NumberExpr> {
public:
    double value;
    NumberExpr(Location loc, double value) : Expr(loc), value(value) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Tensor literal: [[1, 2], [3, 4]]
class LiteralExpr : public Expr, public std::enable_shared_from_this<LiteralExpr> {
public:
    std::vector<std::shared_ptr<Expr>> values;  // nested NumberExpr or LiteralExpr
    std::vector<int64_t> dims;                  // shape inferred from nesting
    LiteralExpr(Location loc, std::vector<std::shared_ptr<Expr>> values,
                std::vector<int64_t> dims)
        : Expr(loc), values(std::move(values)), dims(std::move(dims)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Variable reference: a, b, x
class VarRef : public Expr, public std::enable_shared_from_this<VarRef> {
public:
    std::string name;
    VarRef(Location loc, const std::string& name) : Expr(loc), name(name) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Binary expression: a + b, a * b
class BinaryExpr : public Expr, public std::enable_shared_from_this<BinaryExpr> {
public:
    char op;  // '+' or '*'
    std::shared_ptr<Expr> lhs;
    std::shared_ptr<Expr> rhs;
    BinaryExpr(Location loc, char op, std::shared_ptr<Expr> lhs, std::shared_ptr<Expr> rhs)
        : Expr(loc), op(op), lhs(std::move(lhs)), rhs(std::move(rhs)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Function call: foo(a, b)
class CallExpr : public Expr, public std::enable_shared_from_this<CallExpr> {
public:
    std::string callee;
    std::shared_ptr<std::vector<std::shared_ptr<Expr>>> args;
    CallExpr(Location loc, const std::string& callee,
             std::shared_ptr<std::vector<std::shared_ptr<Expr>>> args)
        : Expr(loc), callee(callee), args(std::move(args)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Print builtin: print(x)
class PrintExpr : public Expr, public std::enable_shared_from_this<PrintExpr> {
public:
    std::shared_ptr<Expr> arg;
    PrintExpr(Location loc, std::shared_ptr<Expr> arg)
        : Expr(loc), arg(std::move(arg)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Variable declaration: var a<2, 3> = [[1, 2, 3], [4, 5, 6]];
class VarDeclExpr : public Expr, public std::enable_shared_from_this<VarDeclExpr> {
public:
    std::string name;
    std::vector<int64_t> shape;  // optional shape <2,3>; empty if not specified
    std::shared_ptr<Expr> init;
    VarDeclExpr(Location loc, const std::string& name,
                std::vector<int64_t> shape, std::shared_ptr<Expr> init)
        : Expr(loc), name(name), shape(std::move(shape)), init(std::move(init)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Return statement
class ReturnExpr : public Expr, public std::enable_shared_from_this<ReturnExpr> {
public:
    std::shared_ptr<Expr> value;  // nullable (bare return)
    ReturnExpr(Location loc, std::shared_ptr<Expr> value)
        : Expr(loc), value(std::move(value)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Prototype: def foo(a, b)
class PrototypeAST {
public:
    Location loc;
    std::string name;
    std::vector<std::string> args;
    PrototypeAST(Location loc, const std::string& name,
                 std::vector<std::string> args)
        : loc(loc), name(name), args(std::move(args)) {}
};

// Function definition: prototype + body
class FunctionAST : public ToyAstNode, public std::enable_shared_from_this<FunctionAST> {
public:
    std::shared_ptr<PrototypeAST> proto;
    std::shared_ptr<std::vector<std::shared_ptr<Expr>>> body;  // expression list
    FunctionAST(Location loc, std::shared_ptr<PrototypeAST> proto,
                std::shared_ptr<std::vector<std::shared_ptr<Expr>>> body)
        : ToyAstNode(loc), proto(std::move(proto)), body(std::move(body)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Module: top-level list of functions
class ModuleAST : public ToyAstNode, public std::enable_shared_from_this<ModuleAST> {
public:
    std::shared_ptr<std::vector<std::shared_ptr<FunctionAST>>> functions;
    ModuleAST(Location loc,
              std::shared_ptr<std::vector<std::shared_ptr<FunctionAST>>> functions)
        : ToyAstNode(loc), functions(std::move(functions)) {}
    void accept(std::shared_ptr<ToyAstVisitor> visitor) override;
};

// Visitor
class ToyAstVisitor {
public:
    virtual ~ToyAstVisitor() {}
    virtual void visitNumberExpr(std::shared_ptr<NumberExpr> node) {}
    virtual void visitLiteralExpr(std::shared_ptr<LiteralExpr> node) {}
    virtual void visitVarRef(std::shared_ptr<VarRef> node) {}
    virtual void visitBinaryExpr(std::shared_ptr<BinaryExpr> node) {}
    virtual void visitCallExpr(std::shared_ptr<CallExpr> node) {}
    virtual void visitPrintExpr(std::shared_ptr<PrintExpr> node) {}
    virtual void visitVarDeclExpr(std::shared_ptr<VarDeclExpr> node) {}
    virtual void visitReturnExpr(std::shared_ptr<ReturnExpr> node) {}
    virtual void visitFunctionAST(std::shared_ptr<FunctionAST> node) {}
    virtual void visitModuleAST(std::shared_ptr<ModuleAST> node) {}
};

} // namespace toy

#endif
