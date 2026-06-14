#include "lowering/LowerToLLVM.h"
#include "dialect/ToyDialect.h"
#include "dialect/ToyOps.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace toy;

namespace lowering {

// ============================================================
// PrintOp lowering: toy.print -> call @printMemrefF64
// ============================================================
// ============================================================
// Pre-pass: lower toy.print to func.call @printMemrefF64
// (done before full LLVM conversion, so types are still memref)
// ============================================================
struct LowerPrintPass
    : public PassWrapper<LowerPrintPass, OperationPass<ModuleOp>> {

    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerPrintPass)

    StringRef getArgument() const final { return "lower-print"; }
    StringRef getDescription() const final {
        return "Lower toy.print to func.call @printMemrefF64";
    }

    void runOnOperation() override {
        auto module = getOperation();
        auto *context = &getContext();

        // Find the first print op to determine the actual memref type
        Type printMemrefType;
        module.walk([&](PrintOp printOp) {
            if (!printMemrefType)
                printMemrefType = printOp->getOperand(0).getType();
        });

        // If no print ops, nothing to do
        if (!printMemrefType)
            return;

        // Declare printMemrefF64 if needed (using the actual type)
        OpBuilder builder(context);
        auto funcType = FunctionType::get(context, {printMemrefType}, {});

        if (!module.lookupSymbol<func::FuncOp>("printMemrefF64")) {
            builder.setInsertionPointToStart(module.getBody());
            auto func = builder.create<func::FuncOp>(
                module.getLoc(), "printMemrefF64", funcType);
            func.setPrivate();
        }

        // Replace all toy.print ops with func.call
        module.walk([&](PrintOp printOp) {
            builder.setInsertionPoint(printOp);
            builder.create<func::CallOp>(
                printOp.getLoc(), "printMemrefF64",
                TypeRange{}, printOp->getOperands());
            printOp.erase();
        });
    }
};

// ============================================================
// The lowering pass
// ============================================================
struct LowerToLLVMPass
    : public PassWrapper<LowerToLLVMPass, OperationPass<ModuleOp>> {

    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToLLVMPass)

    StringRef getArgument() const final { return "lower-to-llvm"; }
    StringRef getDescription() const final {
        return "Lower from Affine/Arith/MemRef + toy.print to LLVM dialect";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<LLVM::LLVMDialect, scf::SCFDialect,
                         cf::ControlFlowDialect>();
    }

    void runOnOperation() override {
        auto module = getOperation();
        MLIRContext *context = &getContext();

        // Step 1: Lower toy.print -> func.call (pre-pass)
        {
            PassManager pm(context);
            pm.addPass(std::make_unique<LowerPrintPass>());
            if (failed(pm.run(module))) {
                signalPassFailure();
                return;
            }
        }

        // Step 2: Full conversion to LLVM
        LLVMConversionTarget target(*context);
        target.addLegalOp<ModuleOp>();

        LLVMTypeConverter typeConverter(context);

        RewritePatternSet patterns(context);

        // affine -> scf
        populateAffineToStdConversionPatterns(patterns);

        // scf -> cf
        populateSCFToControlFlowConversionPatterns(patterns);

        // arith -> llvm
        arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);

        // memref -> llvm
        populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);

        // func -> llvm
        populateFuncToLLVMConversionPatterns(typeConverter, patterns);

        // cf -> llvm
        cf::populateControlFlowToLLVMConversionPatterns(typeConverter, patterns);

        // Apply full conversion (everything must become LLVM)
        if (failed(applyFullConversion(module, target, std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

std::unique_ptr<Pass> createLowerToLLVMPass() {
    return std::make_unique<LowerToLLVMPass>();
}

} // namespace lowering
