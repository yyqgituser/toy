#include "lowering/ShapeInferencePass.h"
#include "dialect/ToyOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace toy;

namespace lowering {

// Try to infer the result shape for a single op.
// Returns true if the op's result type was updated.
static bool inferShape(Operation *op) {
    // toy.constant: shape is already known from the attribute
    if (auto constOp = llvm::dyn_cast<ConstantOp>(op)) {
        // Already ranked, nothing to do
        return false;
    }

    // toy.transpose: output shape = reverse of input shape
    if (auto transposeOp = llvm::dyn_cast<TransposeOp>(op)) {
        auto resultType = transposeOp->getResult(0).getType();
        if (llvm::isa<RankedTensorType>(resultType))
            return false;  // already inferred

        auto inputType = llvm::dyn_cast<RankedTensorType>(
            transposeOp->getOperand(0).getType());
        if (!inputType)
            return false;  // input not yet ranked, try later

        auto shape = inputType.getShape();
        SmallVector<int64_t> reversedShape(shape.rbegin(), shape.rend());
        auto newType = RankedTensorType::get(reversedShape, inputType.getElementType());
        transposeOp->getResult(0).setType(newType);
        return true;
    }

    // toy.add / toy.mul: output shape = input shape (elementwise)
    if (llvm::isa<AddOp>(op) || llvm::isa<MulOp>(op)) {
        auto resultType = op->getResult(0).getType();
        if (llvm::isa<RankedTensorType>(resultType))
            return false;  // already inferred

        auto inputType = llvm::dyn_cast<RankedTensorType>(
            op->getOperand(0).getType());
        if (!inputType)
            return false;  // input not yet ranked

        op->getResult(0).setType(inputType);
        return true;
    }

    return false;
}

struct ShapeInferencePass
    : public PassWrapper<ShapeInferencePass, OperationPass<func::FuncOp>> {

    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShapeInferencePass)

    StringRef getArgument() const final { return "toy-shape-inference"; }
    StringRef getDescription() const final {
        return "Infer shapes for Toy ops (resolve unranked tensors)";
    }

    void runOnOperation() override {
        auto func = getOperation();

        // Iterate until no more changes (fixed-point)
        bool changed = true;
        while (changed) {
            changed = false;
            func.walk([&](Operation *op) {
                if (inferShape(op))
                    changed = true;
            });
        }
    }
};

std::unique_ptr<Pass> createShapeInferencePass() {
    return std::make_unique<ShapeInferencePass>();
}

} // namespace lowering
