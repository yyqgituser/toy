#include "mlirgen/MLIRGen.h"
#include "dialect/ToyDialect.h"
#include "dialect/ToyOps.h"
#include "ast/AST.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

#include <stdexcept>

using namespace std;
using namespace mlir;
using namespace toy;

namespace mlirgen {

// MLIRGen: a ToyAstVisitor that builds MLIR from the Toy AST.
// Same visitor + result-slot pattern as tiny's CodeGen.
class MLIRGenImpl : public ToyAstVisitor,
                    public enable_shared_from_this<MLIRGenImpl> {
public:
    MLIRGenImpl(MLIRContext &context) : builder(&context) {
        context.loadDialect<ToyDialect>();
        context.loadDialect<func::FuncDialect>();
    }

    ModuleOp generate(shared_ptr<ModuleAST> moduleAST) {
        module = ModuleOp::create(loc(0, 0));
        moduleAST->accept(shared_from_this());

        if (failed(verify(module))) {
            module.emitError("module verification failed");
            return nullptr;
        }
        return module;
    }

    // ---- Visitor methods ----

    void visitModuleAST(shared_ptr<ModuleAST> node) override {
        for (auto &fn : *node->functions) {
            fn->accept(shared_from_this());
        }
    }

    void visitFunctionAST(shared_ptr<FunctionAST> node) override {
        symbolTable.clear();

        auto &proto = *node->proto;
        auto funcLoc = loc(proto.loc);

        // All Toy values are f64 tensors (unranked at this stage)
        auto f64Type = builder.getF64Type();
        auto tensorType = UnrankedTensorType::get(f64Type);

        // Build function type: all args are tensor<*xf64>, return tensor<*xf64>
        // (if function body has a return value)
        llvm::SmallVector<Type> argTypes(proto.args.size(), tensorType);
        auto funcType = builder.getFunctionType(argTypes, {tensorType});

        auto funcOp = func::FuncOp::create(funcLoc, proto.name, funcType);

        // If this is main, it returns nothing
        if (proto.name == "main") {
            funcType = builder.getFunctionType(argTypes, {});
            funcOp = func::FuncOp::create(funcLoc, proto.name, funcType);
        }

        module.push_back(funcOp);
        functionMap[proto.name] = funcOp;

        // Create entry block with arguments
        auto *entryBlock = funcOp.addEntryBlock();
        builder.setInsertionPointToStart(entryBlock);

        // Register function arguments in symbol table
        for (size_t i = 0; i < proto.args.size(); i++) {
            symbolTable[proto.args[i]] = entryBlock->getArgument(i);
        }

        // Generate body
        for (auto &expr : *node->body) {
            expr->accept(shared_from_this());
            value = nullptr;  // reset slot between statements
        }

        // If no explicit return at end, add toy.return
        auto &lastBlock = funcOp.getBody().back();
        if (lastBlock.empty() || !lastBlock.back().hasTrait<OpTrait::IsTerminator>()) {
            builder.setInsertionPointToEnd(&lastBlock);
            ReturnOp::create(builder, loc(0, 0));
        }
    }

    void visitNumberExpr(shared_ptr<NumberExpr> node) override {
        auto f64Type = builder.getF64Type();
        // Scalar = tensor<f64> with empty shape (rank 0)
        // But Toy tutorial treats numbers as tensor<1xf64> for simplicity
        // We use a simple scalar attribute and wrap in a tensor
        auto tensorType = RankedTensorType::get({}, f64Type);
        auto attr = DenseElementsAttr::get(tensorType, {node->value});
        value = ConstantOp::create(builder, loc(node->loc), attr).getOperation()->getResult(0);
    }

    void visitLiteralExpr(shared_ptr<LiteralExpr> node) override {
        auto f64Type = builder.getF64Type();
        auto tensorType = RankedTensorType::get(node->dims, f64Type);

        // Collect all leaf values (flatten nested structure)
        llvm::SmallVector<double> flatValues;
        collectLiteralValues(node, flatValues);

        auto attr = DenseElementsAttr::get(tensorType, llvm::ArrayRef(flatValues));
        value = ConstantOp::create(builder, loc(node->loc), attr).getOperation()->getResult(0);
    }

    void visitVarRef(shared_ptr<VarRef> node) override {
        auto it = symbolTable.find(node->name);
        if (it == symbolTable.end()) {
            throw runtime_error("mlirgen: undefined variable '" + node->name + "'");
        }
        value = it->second;
    }

    void visitBinaryExpr(shared_ptr<BinaryExpr> node) override {
        node->lhs->accept(shared_from_this());
        auto lhs = value;
        node->rhs->accept(shared_from_this());
        auto rhs = value;

        auto opLoc = loc(node->loc);
        switch (node->op) {
        case '+':
            value = AddOp::create(builder, opLoc, lhs, rhs).getOperation()->getResult(0);
            break;
        case '*':
            value = MulOp::create(builder, opLoc, lhs, rhs).getOperation()->getResult(0);
            break;
        default:
            throw runtime_error(string("mlirgen: unknown binary op '") + node->op + "'");
        }
    }

    void visitCallExpr(shared_ptr<CallExpr> node) override {
        auto calleeLoc = loc(node->loc);

        llvm::SmallVector<Value> args;
        for (auto &arg : *node->args) {
            arg->accept(shared_from_this());
            args.push_back(value);
        }

        // Special case: transpose is a built-in operation, not a function call
        if (node->callee == "transpose") {
            if (args.size() != 1) {
                throw runtime_error("mlirgen: transpose takes exactly 1 argument");
            }
            value = TransposeOp::create(builder, calleeLoc, args[0]).getOperation()->getResult(0);
            return;
        }

        // Result type: unranked tensor<*xf64>
        auto resultType = UnrankedTensorType::get(builder.getF64Type());
        value = GenericCallOp::create(builder, calleeLoc,
                                      node->callee, TypeRange{resultType}, args)
                    .getOperation()->getResult(0);
    }

    void visitPrintExpr(shared_ptr<PrintExpr> node) override {
        node->arg->accept(shared_from_this());
        PrintOp::create(builder, loc(node->loc), value);
        value = nullptr;
    }

    void visitVarDeclExpr(shared_ptr<VarDeclExpr> node) override {
        // If the init is a LiteralExpr and the VarDecl has a shape, reshape it
        if (!node->shape.empty() && dynamic_pointer_cast<LiteralExpr>(node->init)) {
            auto lit = dynamic_pointer_cast<LiteralExpr>(node->init);
            // Reshape using the VarDecl's shape instead of the literal's
            auto f64Type = builder.getF64Type();
            auto tensorType = RankedTensorType::get(node->shape, f64Type);

            // Collect flat values
            llvm::SmallVector<double> flatValues;
            collectLiteralValues(lit, flatValues);

            auto attr = DenseElementsAttr::get(tensorType, llvm::ArrayRef(flatValues));
            value = ConstantOp::create(builder, loc(node->loc), attr).getOperation()->getResult(0);
        } else {
            node->init->accept(shared_from_this());
        }

        symbolTable[node->name] = value;
        value = nullptr;
    }

    void visitReturnExpr(shared_ptr<ReturnExpr> node) override {
        if (node->value) {
            node->value->accept(shared_from_this());
            ReturnOp::create(builder, loc(node->loc), value);
        } else {
            ReturnOp::create(builder, loc(node->loc));
        }
        value = nullptr;
    }

private:
    ModuleOp module;
    OpBuilder builder;
    Value value;   // expression result slot (same pattern as tiny CodeGen)

    llvm::StringMap<Value> symbolTable;          // variable name -> Value
    llvm::StringMap<func::FuncOp> functionMap;   // function name -> FuncOp

    // Convert AST Location to MLIR Location
    mlir::Location loc(toy::Location astLoc) {
        return FileLineColLoc::get(
            builder.getStringAttr("toy_source"),
            astLoc.line, astLoc.col);
    }

    mlir::Location loc(int line, int col) {
        return FileLineColLoc::get(
            builder.getStringAttr("toy_source"), line, col);
    }

    // Flatten nested LiteralExpr into a list of doubles
    void collectLiteralValues(shared_ptr<Expr> expr,
                              llvm::SmallVector<double> &values) {
        if (auto num = dynamic_pointer_cast<NumberExpr>(expr)) {
            values.push_back(num->value);
        } else if (auto lit = dynamic_pointer_cast<LiteralExpr>(expr)) {
            for (auto &child : lit->values) {
                collectLiteralValues(child, values);
            }
        }
    }
};

// Public interface
OwningOpRef<ModuleOp> mlirGen(MLIRContext &context,
                               shared_ptr<ModuleAST> moduleAST) {
    auto gen = make_shared<MLIRGenImpl>(context);
    auto module = gen->generate(moduleAST);
    if (!module)
        return nullptr;
    return module;
}

} // namespace mlirgen
