#include "dialect/ToyOps.h"

using namespace mlir;

namespace toy {

// helper: create op from state
template<typename OpT>
static OpT createFromState(OpBuilder &builder, OperationState &state) {
    auto *op = builder.create(state);
    auto result = llvm::dyn_cast<OpT>(op);
    assert(result && "builder didn't return the right type");
    return result;
}

// ============================================================
// ConstantOp
// ============================================================

void ConstantOp::build(OpBuilder &builder, OperationState &state,
                       DenseElementsAttr value) {
    state.addTypes(value.getType());
    state.addAttribute("value", value);
}

void ConstantOp::build(OpBuilder &builder, OperationState &state,
                       Type resultType, DenseElementsAttr value) {
    state.addTypes(resultType);
    state.addAttribute("value", value);
}

ConstantOp ConstantOp::create(OpBuilder &builder, Location loc,
                               DenseElementsAttr value) {
    OperationState state(loc, getOperationName());
    build(builder, state, value);
    return createFromState<ConstantOp>(builder, state);
}

ConstantOp ConstantOp::create(OpBuilder &builder, Location loc,
                               Type resultType, DenseElementsAttr value) {
    OperationState state(loc, getOperationName());
    build(builder, state, resultType, value);
    return createFromState<ConstantOp>(builder, state);
}

DenseElementsAttr ConstantOp::getValue() {
    return getOperation()->getAttrOfType<DenseElementsAttr>("value");
}

LogicalResult ConstantOp::verify() {
    auto resultType = getOperation()->getResult(0).getType();
    auto attrType = getValue().getType();
    if (resultType != attrType)
        return emitOpError("result type must match value attribute type");
    return success();
}

// ============================================================
// AddOp
// ============================================================

void AddOp::build(OpBuilder &builder, OperationState &state,
                  Value lhs, Value rhs) {
    state.addTypes(UnrankedTensorType::get(builder.getF64Type()));
    state.addOperands({lhs, rhs});
}

AddOp AddOp::create(OpBuilder &builder, Location loc,
                     Value lhs, Value rhs) {
    OperationState state(loc, getOperationName());
    build(builder, state, lhs, rhs);
    return createFromState<AddOp>(builder, state);
}

LogicalResult AddOp::verify() { return success(); }

// ============================================================
// MulOp
// ============================================================

void MulOp::build(OpBuilder &builder, OperationState &state,
                  Value lhs, Value rhs) {
    state.addTypes(UnrankedTensorType::get(builder.getF64Type()));
    state.addOperands({lhs, rhs});
}

MulOp MulOp::create(OpBuilder &builder, Location loc,
                     Value lhs, Value rhs) {
    OperationState state(loc, getOperationName());
    build(builder, state, lhs, rhs);
    return createFromState<MulOp>(builder, state);
}

LogicalResult MulOp::verify() { return success(); }

// ============================================================
// TransposeOp
// ============================================================

void TransposeOp::build(OpBuilder &builder, OperationState &state,
                        Value input) {
    state.addTypes(UnrankedTensorType::get(builder.getF64Type()));
    state.addOperands(input);
}

TransposeOp TransposeOp::create(OpBuilder &builder, Location loc,
                                 Value input) {
    OperationState state(loc, getOperationName());
    build(builder, state, input);
    return createFromState<TransposeOp>(builder, state);
}

LogicalResult TransposeOp::verify() { return success(); }

// ============================================================
// PrintOp
// ============================================================

void PrintOp::build(OpBuilder &builder, OperationState &state,
                    Value input) {
    state.addOperands(input);
}

PrintOp PrintOp::create(OpBuilder &builder, Location loc,
                         Value input) {
    OperationState state(loc, getOperationName());
    build(builder, state, input);
    return createFromState<PrintOp>(builder, state);
}

LogicalResult PrintOp::verify() { return success(); }

// ============================================================
// ReturnOp
// ============================================================

void ReturnOp::build(OpBuilder &builder, OperationState &state) {
}

void ReturnOp::build(OpBuilder &builder, OperationState &state,
                     Value returnVal) {
    state.addOperands(returnVal);
}

ReturnOp ReturnOp::create(OpBuilder &builder, Location loc) {
    OperationState state(loc, getOperationName());
    build(builder, state);
    return createFromState<ReturnOp>(builder, state);
}

ReturnOp ReturnOp::create(OpBuilder &builder, Location loc,
                           Value returnVal) {
    OperationState state(loc, getOperationName());
    build(builder, state, returnVal);
    return createFromState<ReturnOp>(builder, state);
}

LogicalResult ReturnOp::verify() { return success(); }

// ============================================================
// GenericCallOp
// ============================================================

void GenericCallOp::build(OpBuilder &builder, OperationState &state,
                          StringRef callee, TypeRange resultTypes,
                          ValueRange args) {
    state.addTypes(resultTypes);
    state.addOperands(args);
    state.addAttribute("callee",
                       mlir::SymbolRefAttr::get(builder.getContext(), callee));
}

GenericCallOp GenericCallOp::create(OpBuilder &builder, Location loc,
                                     StringRef callee, TypeRange resultTypes,
                                     ValueRange args) {
    OperationState state(loc, getOperationName());
    build(builder, state, callee, resultTypes, args);
    return createFromState<GenericCallOp>(builder, state);
}

StringRef GenericCallOp::getCallee() {
    return getOperation()->getAttrOfType<SymbolRefAttr>("callee")
        .getRootReference().getValue();
}

LogicalResult GenericCallOp::verify() { return success(); }

} // namespace toy
