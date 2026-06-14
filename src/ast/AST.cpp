#include "ast/AST.h"

namespace toy {

void NumberExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitNumberExpr(shared_from_this()); }
void LiteralExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitLiteralExpr(shared_from_this()); }
void VarRef::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitVarRef(shared_from_this()); }
void BinaryExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitBinaryExpr(shared_from_this()); }
void CallExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitCallExpr(shared_from_this()); }
void PrintExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitPrintExpr(shared_from_this()); }
void VarDeclExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitVarDeclExpr(shared_from_this()); }
void ReturnExpr::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitReturnExpr(shared_from_this()); }
void FunctionAST::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitFunctionAST(shared_from_this()); }
void ModuleAST::accept(std::shared_ptr<ToyAstVisitor> v) { v->visitModuleAST(shared_from_this()); }

} // namespace toy
