#ifndef DIALECT_TOYOPS_H_
#define DIALECT_TOYOPS_H_

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"

namespace toy {

// ============================================================
// toy.constant: zero inputs, one tensor output, one "value" attribute
// ============================================================
class ConstantOp : public mlir::Op<
    ConstantOp,
    mlir::OpTrait::ZeroOperands,
    mlir::OpTrait::OneResult> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.constant"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() {
        static llvm::StringRef names[] = {llvm::StringRef("value")};
        return llvm::ArrayRef(names);
    }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::DenseElementsAttr value);
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::Type resultType, mlir::DenseElementsAttr value);
    static ConstantOp create(mlir::OpBuilder &builder, mlir::Location loc,
                             mlir::DenseElementsAttr value);
    static ConstantOp create(mlir::OpBuilder &builder, mlir::Location loc,
                             mlir::Type resultType, mlir::DenseElementsAttr value);
    mlir::DenseElementsAttr getValue();
    mlir::LogicalResult verify();
};

// ============================================================
// toy.add: two tensor inputs, one tensor output
// ============================================================
class AddOp : public mlir::Op<
    AddOp,
    mlir::OpTrait::NOperands<2>::Impl,
    mlir::OpTrait::OneResult> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.add"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::Value lhs, mlir::Value rhs);
    static AddOp create(mlir::OpBuilder &builder, mlir::Location loc,
                        mlir::Value lhs, mlir::Value rhs);
    mlir::LogicalResult verify();
};

// ============================================================
// toy.mul: two tensor inputs, one tensor output
// ============================================================
class MulOp : public mlir::Op<
    MulOp,
    mlir::OpTrait::NOperands<2>::Impl,
    mlir::OpTrait::OneResult> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.mul"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::Value lhs, mlir::Value rhs);
    static MulOp create(mlir::OpBuilder &builder, mlir::Location loc,
                        mlir::Value lhs, mlir::Value rhs);
    mlir::LogicalResult verify();
};

// ============================================================
// toy.transpose: one tensor input, one tensor output
// ============================================================
class TransposeOp : public mlir::Op<
    TransposeOp,
    mlir::OpTrait::OneOperand,
    mlir::OpTrait::OneResult> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.transpose"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::Value input);
    static TransposeOp create(mlir::OpBuilder &builder, mlir::Location loc,
                              mlir::Value input);
    mlir::Value getInput() { return getOperation()->getOperand(0); }
    mlir::LogicalResult verify();
};

// ============================================================
// toy.print: one tensor input, zero outputs (has side effect)
// ============================================================
class PrintOp : public mlir::Op<
    PrintOp,
    mlir::OpTrait::OneOperand,
    mlir::OpTrait::ZeroResults> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.print"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::Value input);
    static PrintOp create(mlir::OpBuilder &builder, mlir::Location loc,
                          mlir::Value input);
    mlir::LogicalResult verify();
};

// ============================================================
// toy.return: zero or one input, zero outputs (terminator)
// ============================================================
class ReturnOp : public mlir::Op<
    ReturnOp,
    mlir::OpTrait::ZeroResults,
    mlir::OpTrait::IsTerminator,
    mlir::OpTrait::VariadicOperands> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.return"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state);
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      mlir::Value returnVal);
    static ReturnOp create(mlir::OpBuilder &builder, mlir::Location loc);
    static ReturnOp create(mlir::OpBuilder &builder, mlir::Location loc,
                           mlir::Value returnVal);
    bool hasOperand() { return getOperation()->getNumOperands() != 0; }
    mlir::LogicalResult verify();
};

// ============================================================
// toy.generic_call: N inputs, one output, one "callee" attribute
// ============================================================
class GenericCallOp : public mlir::Op<
    GenericCallOp,
    mlir::OpTrait::VariadicOperands,
    mlir::OpTrait::OneResult> {
public:
    using Op::Op;
    static llvm::StringRef getOperationName() { return "toy.generic_call"; }
    static llvm::ArrayRef<llvm::StringRef> getAttributeNames() {
        static llvm::StringRef names[] = {llvm::StringRef("callee")};
        return llvm::ArrayRef(names);
    }
    static void build(mlir::OpBuilder &builder, mlir::OperationState &state,
                      llvm::StringRef callee, mlir::TypeRange resultTypes,
                      mlir::ValueRange args);
    static GenericCallOp create(mlir::OpBuilder &builder, mlir::Location loc,
                                llvm::StringRef callee, mlir::TypeRange resultTypes,
                                mlir::ValueRange args);
    llvm::StringRef getCallee();
    mlir::LogicalResult verify();
};

} // namespace toy

#endif
