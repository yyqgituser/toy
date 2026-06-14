#include "builder/ToyNodeBuilder.h"
#include <stdexcept>
#include "ToyToken.h"

using namespace std;
using namespace toy;

namespace builder {

ToyNodeBuilder::ToyNodeBuilder() {}
ToyNodeBuilder::~ToyNodeBuilder() {}

string ToyNodeBuilder::tokenText(shared_ptr<ToyTerminalNode> t) {
    string r;
    for (char32_t c : t->token->text) r.push_back(static_cast<char>(c));
    return r;
}

double ToyNodeBuilder::tokenNumber(shared_ptr<ToyTerminalNode> t) {
    return stod(tokenText(t));
}

Location ToyNodeBuilder::tokenLoc(shared_ptr<ToyTerminalNode> t) {
    return Location{static_cast<int>(t->token->line), static_cast<int>(t->token->column)};
}

void ToyNodeBuilder::handleTerminal(shared_ptr<ToyTerminalNode> node) {
    terminal = node;
}

// ---- Module (left-recursive list) ----

void ToyNodeBuilder::visitModule1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());
    functionList = make_shared<vector<shared_ptr<FunctionAST>>>();
    functionList->push_back(function);
    result = make_shared<ModuleAST>(Location{0, 0}, functionList);
}

void ToyNodeBuilder::visitModule2(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());
    auto list = functionList;
    node->rhs->at(1)->accept(shared_from_this());
    list->push_back(function);
    functionList = list;
    result = make_shared<ModuleAST>(Location{0, 0}, functionList);
}

// ---- FunctionDef ----

void ToyNodeBuilder::visitFunctionDef1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // Prototype -> proto
    node->rhs->at(1)->accept(shared_from_this());   // Block -> exprList
    function = make_shared<FunctionAST>(proto->loc, proto, exprList);
}

// ---- Prototype ----

void ToyNodeBuilder::visitPrototype1(shared_ptr<ToyNonterminalNode> node) {
    // DEF IDENTIFIER LPAREN RPAREN
    node->rhs->at(1)->accept(shared_from_this());
    auto loc = tokenLoc(terminal);
    string name = tokenText(terminal);
    proto = make_shared<PrototypeAST>(loc, name, vector<string>{});
}

void ToyNodeBuilder::visitPrototype2(shared_ptr<ToyNonterminalNode> node) {
    // DEF IDENTIFIER LPAREN ParamList RPAREN
    node->rhs->at(1)->accept(shared_from_this());
    auto loc = tokenLoc(terminal);
    string name = tokenText(terminal);
    node->rhs->at(3)->accept(shared_from_this());   // ParamList -> paramNames
    proto = make_shared<PrototypeAST>(loc, name, paramNames);
}

// ---- ParamList (left-recursive) ----

void ToyNodeBuilder::visitParamList1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // IDENTIFIER
    paramNames.clear();
    paramNames.push_back(tokenText(terminal));
}

void ToyNodeBuilder::visitParamList2(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // ParamList -> paramNames
    node->rhs->at(2)->accept(shared_from_this());   // IDENTIFIER
    paramNames.push_back(tokenText(terminal));
}

// ---- Block ----

void ToyNodeBuilder::visitBlock1(shared_ptr<ToyNonterminalNode> node) {
    // LBRACE RBRACE
    exprList = make_shared<vector<shared_ptr<Expr>>>();
}

void ToyNodeBuilder::visitBlock2(shared_ptr<ToyNonterminalNode> node) {
    // LBRACE ExprList RBRACE
    node->rhs->at(1)->accept(shared_from_this());   // ExprList -> exprList
}

// ---- ExprList (left-recursive) ----

void ToyNodeBuilder::visitExprList1(shared_ptr<ToyNonterminalNode> node) {
    // BlockExpr SEMI
    node->rhs->at(0)->accept(shared_from_this());   // BlockExpr -> expr
    exprList = make_shared<vector<shared_ptr<Expr>>>();
    exprList->push_back(expr);
}

void ToyNodeBuilder::visitExprList2(shared_ptr<ToyNonterminalNode> node) {
    // ExprList BlockExpr SEMI
    node->rhs->at(0)->accept(shared_from_this());   // ExprList -> exprList
    auto list = exprList;
    node->rhs->at(1)->accept(shared_from_this());   // BlockExpr -> expr
    list->push_back(expr);
    exprList = list;
}

// ---- BlockExpr (pass-through) ----

void ToyNodeBuilder::visitBlockExpr1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // VarDecl -> expr
}

void ToyNodeBuilder::visitBlockExpr2(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // ReturnExpr -> expr
}

void ToyNodeBuilder::visitBlockExpr3(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // Expression -> expr
}

// ---- ReturnExpr ----

void ToyNodeBuilder::visitReturnExpr1(shared_ptr<ToyNonterminalNode> node) {
    // RETURN (no value)
    node->rhs->at(0)->accept(shared_from_this());   // RETURN terminal
    expr = make_shared<ReturnExpr>(tokenLoc(terminal), nullptr);
}

void ToyNodeBuilder::visitReturnExpr2(shared_ptr<ToyNonterminalNode> node) {
    // RETURN Expression
    node->rhs->at(0)->accept(shared_from_this());   // RETURN terminal
    auto loc = tokenLoc(terminal);
    node->rhs->at(1)->accept(shared_from_this());   // Expression -> expr
    expr = make_shared<ReturnExpr>(loc, expr);
}

// ---- VarDecl ----

void ToyNodeBuilder::visitVarDecl1(shared_ptr<ToyNonterminalNode> node) {
    // VAR IDENTIFIER EQ Expression
    node->rhs->at(1)->accept(shared_from_this());   // IDENTIFIER
    auto loc = tokenLoc(terminal);
    string name = tokenText(terminal);
    node->rhs->at(3)->accept(shared_from_this());   // Expression -> expr
    expr = make_shared<VarDeclExpr>(loc, name, vector<int64_t>{}, expr);
}

void ToyNodeBuilder::visitVarDecl2(shared_ptr<ToyNonterminalNode> node) {
    // VAR IDENTIFIER ShapeDecl EQ Expression
    node->rhs->at(1)->accept(shared_from_this());   // IDENTIFIER
    auto loc = tokenLoc(terminal);
    string name = tokenText(terminal);
    node->rhs->at(2)->accept(shared_from_this());   // ShapeDecl -> shapeList
    auto shape = shapeList;
    node->rhs->at(4)->accept(shared_from_this());   // Expression -> expr
    expr = make_shared<VarDeclExpr>(loc, name, shape, expr);
}

// ---- ShapeDecl ----

void ToyNodeBuilder::visitShapeDecl1(shared_ptr<ToyNonterminalNode> node) {
    // LANGLE ShapeList RANGLE
    node->rhs->at(1)->accept(shared_from_this());   // ShapeList -> shapeList
}

// ---- ShapeList (left-recursive) ----

void ToyNodeBuilder::visitShapeList1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // NUMBER
    shapeList.clear();
    shapeList.push_back(static_cast<int64_t>(tokenNumber(terminal)));
}

void ToyNodeBuilder::visitShapeList2(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // ShapeList -> shapeList
    node->rhs->at(2)->accept(shared_from_this());   // NUMBER
    shapeList.push_back(static_cast<int64_t>(tokenNumber(terminal)));
}

// ---- Expression (pass-through) ----

void ToyNodeBuilder::visitExpression1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // AdditiveExpression -> expr
}

// ---- AdditiveExpression ----

void ToyNodeBuilder::visitAdditiveExpression1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // MultiplicativeExpression -> expr
}

void ToyNodeBuilder::visitAdditiveExpression2(shared_ptr<ToyNonterminalNode> node) {
    // AdditiveExpression PLUS MultiplicativeExpression
    node->rhs->at(0)->accept(shared_from_this());
    auto left = expr;
    node->rhs->at(2)->accept(shared_from_this());
    auto loc = left->loc;
    expr = make_shared<BinaryExpr>(loc, '+', left, expr);
}

void ToyNodeBuilder::visitAdditiveExpression3(shared_ptr<ToyNonterminalNode> node) {
    // AdditiveExpression MINUS MultiplicativeExpression
    node->rhs->at(0)->accept(shared_from_this());
    auto left = expr;
    node->rhs->at(2)->accept(shared_from_this());
    auto loc = left->loc;
    expr = make_shared<BinaryExpr>(loc, '-', left, expr);
}

// ---- MultiplicativeExpression ----

void ToyNodeBuilder::visitMultiplicativeExpression1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // PrimaryExpression -> expr
}

void ToyNodeBuilder::visitMultiplicativeExpression2(shared_ptr<ToyNonterminalNode> node) {
    // MultiplicativeExpression MULT PrimaryExpression
    node->rhs->at(0)->accept(shared_from_this());
    auto left = expr;
    node->rhs->at(2)->accept(shared_from_this());
    auto loc = left->loc;
    expr = make_shared<BinaryExpr>(loc, '*', left, expr);
}

// ---- PrimaryExpression ----

void ToyNodeBuilder::visitPrimaryExpression1(shared_ptr<ToyNonterminalNode> node) {
    // NUMBER
    node->rhs->at(0)->accept(shared_from_this());
    expr = make_shared<NumberExpr>(tokenLoc(terminal), tokenNumber(terminal));
}

void ToyNodeBuilder::visitPrimaryExpression2(shared_ptr<ToyNonterminalNode> node) {
    // IDENTIFIER (variable reference)
    node->rhs->at(0)->accept(shared_from_this());
    expr = make_shared<VarRef>(tokenLoc(terminal), tokenText(terminal));
}

void ToyNodeBuilder::visitPrimaryExpression3(shared_ptr<ToyNonterminalNode> node) {
    // LPAREN Expression RPAREN
    node->rhs->at(1)->accept(shared_from_this());   // Expression -> expr
}

void ToyNodeBuilder::visitPrimaryExpression4(shared_ptr<ToyNonterminalNode> node) {
    // CallExpression -> expr
    node->rhs->at(0)->accept(shared_from_this());
}

void ToyNodeBuilder::visitPrimaryExpression5(shared_ptr<ToyNonterminalNode> node) {
    // TensorLiteral -> expr
    node->rhs->at(0)->accept(shared_from_this());
}

// ---- CallExpression ----

void ToyNodeBuilder::visitCallExpression1(shared_ptr<ToyNonterminalNode> node) {
    // IDENTIFIER LPAREN RPAREN
    node->rhs->at(0)->accept(shared_from_this());
    auto loc = tokenLoc(terminal);
    string callee = tokenText(terminal);
    auto args = make_shared<vector<shared_ptr<Expr>>>();
    if (callee == "print") {
        // print with no args — error in practice, but construct anyway
        expr = make_shared<PrintExpr>(loc, nullptr);
    } else {
        expr = make_shared<CallExpr>(loc, callee, args);
    }
}

void ToyNodeBuilder::visitCallExpression2(shared_ptr<ToyNonterminalNode> node) {
    // IDENTIFIER LPAREN ArgList RPAREN
    node->rhs->at(0)->accept(shared_from_this());
    auto loc = tokenLoc(terminal);
    string callee = tokenText(terminal);
    node->rhs->at(2)->accept(shared_from_this());   // ArgList -> argList
    if (callee == "print") {
        if (argList->size() == 1) {
            expr = make_shared<PrintExpr>(loc, argList->at(0));
        } else {
            throw runtime_error("print() expects exactly 1 argument");
        }
    } else {
        expr = make_shared<CallExpr>(loc, callee, argList);
    }
}

// ---- ArgList (left-recursive) ----

void ToyNodeBuilder::visitArgList1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // Expression -> expr
    argList = make_shared<vector<shared_ptr<Expr>>>();
    argList->push_back(expr);
}

void ToyNodeBuilder::visitArgList2(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // ArgList -> argList
    auto list = argList;
    node->rhs->at(2)->accept(shared_from_this());   // Expression -> expr
    list->push_back(expr);
    argList = list;
}

// ---- TensorLiteral ----

void ToyNodeBuilder::visitTensorLiteral1(shared_ptr<ToyNonterminalNode> node) {
    // LBRACK LiteralList RBRACK
    node->rhs->at(0)->accept(shared_from_this());   // LBRACK terminal for loc
    auto loc = tokenLoc(terminal);
    node->rhs->at(1)->accept(shared_from_this());   // LiteralList -> literalItems

    auto values = literalItems;

    // compute dims: first dim = count of items at this level
    vector<int64_t> dims;
    dims.push_back(static_cast<int64_t>(values.size()));

    // if nested, append inner dims (assume uniform)
    if (!values.empty()) {
        if (auto nested = dynamic_pointer_cast<LiteralExpr>(values.front())) {
            auto& innerDims = nested->dims;
            dims.insert(dims.end(), innerDims.begin(), innerDims.end());
        }
    }

    auto exprValues = vector<shared_ptr<Expr>>(values.begin(), values.end());
    expr = make_shared<LiteralExpr>(loc, move(exprValues), move(dims));
}

// ---- LiteralList (left-recursive) ----

void ToyNodeBuilder::visitLiteralList1(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // LiteralItem -> expr
    literalItems.clear();
    literalItems.push_back(expr);
}

void ToyNodeBuilder::visitLiteralList2(shared_ptr<ToyNonterminalNode> node) {
    node->rhs->at(0)->accept(shared_from_this());   // LiteralList -> literalItems
    auto list = literalItems;
    node->rhs->at(2)->accept(shared_from_this());   // LiteralItem -> expr
    list.push_back(expr);
    literalItems = list;
}

// ---- LiteralItem ----

void ToyNodeBuilder::visitLiteralItem1(shared_ptr<ToyNonterminalNode> node) {
    // NUMBER
    node->rhs->at(0)->accept(shared_from_this());
    expr = make_shared<NumberExpr>(tokenLoc(terminal), tokenNumber(terminal));
}

void ToyNodeBuilder::visitLiteralItem2(shared_ptr<ToyNonterminalNode> node) {
    // TensorLiteral (recursive)
    node->rhs->at(0)->accept(shared_from_this());   // TensorLiteral -> expr
}

} // namespace builder
