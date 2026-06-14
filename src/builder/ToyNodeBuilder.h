#ifndef BUILDER_TOYNODEBUILDER_H_
#define BUILDER_TOYNODEBUILDER_H_

#include <memory>
#include <string>
#include <vector>
#include "ToySyntaxNodeVisitor.h"
#include "ToyTerminalNode.h"
#include "ToyNonterminalNode.h"
#include "ast/AST.h"

namespace builder {

class ToyNodeBuilder : public toy::ToySyntaxNodeVisitor,
                       public std::enable_shared_from_this<ToyNodeBuilder> {
public:
    ToyNodeBuilder();
    ~ToyNodeBuilder() override;

    std::shared_ptr<toy::ModuleAST> getResult() { return result; }

    void handleTerminal(std::shared_ptr<toy::ToyTerminalNode> node) override;

    void visitModule1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitModule2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitFunctionDef1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrototype1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrototype2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitParamList1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitParamList2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitBlock1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitBlock2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitExprList1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitExprList2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitBlockExpr1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitBlockExpr2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitBlockExpr3(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitReturnExpr1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitReturnExpr2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitVarDecl1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitVarDecl2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitShapeDecl1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitShapeList1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitShapeList2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitExpression1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitAdditiveExpression1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitAdditiveExpression2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitAdditiveExpression3(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitMultiplicativeExpression1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitMultiplicativeExpression2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrimaryExpression1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrimaryExpression2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrimaryExpression3(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrimaryExpression4(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitPrimaryExpression5(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitCallExpression1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitCallExpression2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitArgList1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitArgList2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitTensorLiteral1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitLiteralList1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitLiteralList2(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitLiteralItem1(std::shared_ptr<toy::ToyNonterminalNode> node) override;
    void visitLiteralItem2(std::shared_ptr<toy::ToyNonterminalNode> node) override;

private:
    std::shared_ptr<toy::ModuleAST> result;

    // result slots
    std::shared_ptr<toy::ToyTerminalNode> terminal;
    std::shared_ptr<toy::Expr> expr;
    std::shared_ptr<toy::FunctionAST> function;
    std::shared_ptr<toy::PrototypeAST> proto;
    std::shared_ptr<std::vector<std::shared_ptr<toy::FunctionAST>>> functionList;
    std::shared_ptr<std::vector<std::shared_ptr<toy::Expr>>> exprList;
    std::vector<std::string> paramNames;
    std::vector<int64_t> shapeList;
    std::shared_ptr<std::vector<std::shared_ptr<toy::Expr>>> argList;
    std::vector<std::shared_ptr<toy::Expr>> literalItems;

    std::string tokenText(std::shared_ptr<toy::ToyTerminalNode> t);
    double tokenNumber(std::shared_ptr<toy::ToyTerminalNode> t);
    toy::Location tokenLoc(std::shared_ptr<toy::ToyTerminalNode> t);
};

} // namespace builder

#endif
