#include "lowering/InlinePass.h"
#include "dialect/ToyDialect.h"
#include "dialect/ToyOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace toy;

namespace lowering {

struct ToyInlinePass
    : public PassWrapper<ToyInlinePass, OperationPass<ModuleOp>> {

    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ToyInlinePass)

    StringRef getArgument() const final { return "toy-inline"; }
    StringRef getDescription() const final {
        return "Inline all toy.generic_call ops";
    }

    void runOnOperation() override {
        auto module = getOperation();

        // Collect all user-defined functions (not main)
        llvm::StringMap<func::FuncOp> funcMap;
        for (auto func : module.getOps<func::FuncOp>()) {
            funcMap[func.getName()] = func;
        }

        // Process each function that contains generic_call ops
        bool changed = true;
        while (changed) {
            changed = false;

            // Collect all call ops first (to avoid modifying during walk)
            SmallVector<GenericCallOp> callOps;
            module.walk([&](GenericCallOp callOp) {
                callOps.push_back(callOp);
            });

            for (auto callOp : callOps) {
                auto calleeName = callOp.getCallee();
                auto calleeFunc = funcMap.find(calleeName);
                if (calleeFunc == funcMap.end())
                    continue;

                auto func = calleeFunc->second;

                // Don't inline recursive calls
                if (func == callOp->getParentOfType<func::FuncOp>())
                    continue;

                // Inline: clone the callee's body into the caller
                OpBuilder builder(callOp);

                // Map callee's arguments to the call's operands
                IRMapping mapping;
                auto &calleeBlock = func.getBody().front();
                for (auto [arg, operand] : llvm::zip(calleeBlock.getArguments(),
                                                      callOp->getOperands())) {
                    mapping.map(arg, operand);
                }

                // Clone all ops except the terminator (toy.return / func.return)
                Value returnValue = nullptr;
                for (auto &op : calleeBlock.without_terminator()) {
                    auto *cloned = builder.clone(op, mapping);
                    // Map old results to new results
                    for (auto [oldResult, newResult] :
                         llvm::zip(op.getResults(), cloned->getResults())) {
                        mapping.map(oldResult, newResult);
                    }
                }

                // Handle the return value
                auto terminator = calleeBlock.getTerminator();
                if (terminator && terminator->getNumOperands() > 0) {
                    returnValue = mapping.lookup(terminator->getOperand(0));
                }

                // Replace the call with the return value
                if (returnValue) {
                    callOp->getResult(0).replaceAllUsesWith(returnValue);
                }
                callOp->erase();
                changed = true;
            }
        }

        // Remove functions that are no longer called (except main)
        SmallVector<func::FuncOp> toErase;
        for (auto func : module.getOps<func::FuncOp>()) {
            if (func.getName() != "main" && func.symbolKnownUseEmpty(module))
                toErase.push_back(func);
        }
        for (auto func : toErase)
            func.erase();
    }
};

std::unique_ptr<Pass> createInlinePass() {
    return std::make_unique<ToyInlinePass>();
}

} // namespace lowering
