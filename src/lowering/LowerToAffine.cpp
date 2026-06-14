#include "lowering/LowerToAffine.h"
#include "dialect/ToyDialect.h"
#include "dialect/ToyOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace toy;

namespace lowering {

// ============================================================
// Helper: convert TensorType -> MemRefType
// ============================================================
static MemRefType convertTensorToMemRef(RankedTensorType type) {
    return MemRefType::get(type.getShape(), type.getElementType());
}

// Helper: allocate a memref and generate affine loops to fill it.
// bodyBuilder(builder, loc, ivs) returns the Value to store at ivs.
static Value allocAndFill(
    ConversionPatternRewriter &rewriter, Location loc,
    MemRefType memRefType,
    function_ref<Value(OpBuilder &, Location, ValueRange)> bodyBuilder) {

    auto alloc = rewriter.create<memref::AllocOp>(loc, memRefType);

    SmallVector<int64_t> lbs(memRefType.getRank(), 0);
    SmallVector<int64_t> ubs(memRefType.getShape().begin(),
                              memRefType.getShape().end());
    SmallVector<int64_t> steps(memRefType.getRank(), 1);

    affine::buildAffineLoopNest(
        rewriter, loc, lbs, ubs, steps,
        [&](OpBuilder &nestedBuilder, Location nestedLoc, ValueRange ivs) {
            Value val = bodyBuilder(nestedBuilder, nestedLoc, ivs);
            nestedBuilder.create<affine::AffineStoreOp>(nestedLoc, val, alloc,
                                                         ivs);
        });

    return alloc;
}

// ============================================================
// ReturnOp lowering: toy.return -> func.return
// ============================================================
struct ReturnOpLowering : public ConversionPattern {
    ReturnOpLowering(TypeConverter &tc, MLIRContext *ctx)
        : ConversionPattern(tc, ReturnOp::getOperationName(), 1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const override {
        rewriter.replaceOpWithNewOp<func::ReturnOp>(op, operands);
        return success();
    }
};

// ============================================================
// ConstantOp lowering: toy.constant -> memref.alloc + affine.store
// ============================================================
struct ConstantOpLowering : public ConversionPattern {
    ConstantOpLowering(TypeConverter &tc, MLIRContext *ctx)
        : ConversionPattern(tc, ConstantOp::getOperationName(), 1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const override {
        auto constOp = cast<ConstantOp>(op);
        auto constantValue = constOp.getValue();
        auto tensorType = llvm::cast<RankedTensorType>(constantValue.getType());
        auto memRefType = convertTensorToMemRef(tensorType);
        auto loc = op->getLoc();

        auto alloc = rewriter.create<memref::AllocOp>(loc, memRefType);

        auto valueIt = constantValue.value_begin<FloatAttr>();

        auto shape = tensorType.getShape();
        if (shape.empty()) {
            Value val = rewriter.create<arith::ConstantOp>(loc, *valueIt);
            rewriter.create<affine::AffineStoreOp>(loc, val, alloc,
                                                    ValueRange{});
        } else if (shape.size() == 1) {
            for (int64_t i = 0; i < shape[0]; i++) {
                auto idx = rewriter.create<arith::ConstantIndexOp>(loc, i);
                Value val = rewriter.create<arith::ConstantOp>(loc, *valueIt);
                rewriter.create<affine::AffineStoreOp>(loc, val, alloc,
                                                        ValueRange{idx});
                ++valueIt;
            }
        } else if (shape.size() == 2) {
            for (int64_t i = 0; i < shape[0]; i++) {
                for (int64_t j = 0; j < shape[1]; j++) {
                    auto idx0 = rewriter.create<arith::ConstantIndexOp>(loc, i);
                    auto idx1 = rewriter.create<arith::ConstantIndexOp>(loc, j);
                    Value val = rewriter.create<arith::ConstantOp>(loc, *valueIt);
                    rewriter.create<affine::AffineStoreOp>(loc, val, alloc,
                                                            ValueRange{idx0, idx1});
                    ++valueIt;
                }
            }
        }

        rewriter.replaceOp(op, alloc.getResult());
        return success();
    }
};

// ============================================================
// AddOp lowering: toy.add -> affine loops + arith.addf
// ============================================================
struct AddOpLowering : public ConversionPattern {
    AddOpLowering(TypeConverter &tc, MLIRContext *ctx)
        : ConversionPattern(tc, AddOp::getOperationName(), 1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const override {
        auto loc = op->getLoc();
        auto lhs = operands[0];
        auto rhs = operands[1];
        auto memRefType = llvm::cast<MemRefType>(lhs.getType());

        auto result = allocAndFill(
            rewriter, loc, memRefType,
            [&](OpBuilder &b, Location l, ValueRange ivs) -> Value {
                auto lhsVal = b.create<affine::AffineLoadOp>(l, lhs, ivs);
                auto rhsVal = b.create<affine::AffineLoadOp>(l, rhs, ivs);
                return b.create<arith::AddFOp>(l, lhsVal, rhsVal);
            });

        rewriter.replaceOp(op, result);
        return success();
    }
};

// ============================================================
// MulOp lowering: toy.mul -> affine loops + arith.mulf
// ============================================================
struct MulOpLowering : public ConversionPattern {
    MulOpLowering(TypeConverter &tc, MLIRContext *ctx)
        : ConversionPattern(tc, MulOp::getOperationName(), 1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const override {
        auto loc = op->getLoc();
        auto lhs = operands[0];
        auto rhs = operands[1];
        auto memRefType = llvm::cast<MemRefType>(lhs.getType());

        auto result = allocAndFill(
            rewriter, loc, memRefType,
            [&](OpBuilder &b, Location l, ValueRange ivs) -> Value {
                auto lhsVal = b.create<affine::AffineLoadOp>(l, lhs, ivs);
                auto rhsVal = b.create<affine::AffineLoadOp>(l, rhs, ivs);
                return b.create<arith::MulFOp>(l, lhsVal, rhsVal);
            });

        rewriter.replaceOp(op, result);
        return success();
    }
};

// ============================================================
// TransposeOp lowering: toy.transpose -> affine loops with swapped indices
// ============================================================
struct TransposeOpLowering : public ConversionPattern {
    TransposeOpLowering(TypeConverter &tc, MLIRContext *ctx)
        : ConversionPattern(tc, TransposeOp::getOperationName(), 1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const override {
        auto loc = op->getLoc();
        auto input = operands[0];
        auto inputType = llvm::cast<MemRefType>(input.getType());

        // Transpose: swap dimensions
        auto shape = inputType.getShape();
        SmallVector<int64_t> transposedShape(shape.rbegin(), shape.rend());
        auto resultType = MemRefType::get(transposedShape,
                                           inputType.getElementType());

        auto result = allocAndFill(
            rewriter, loc, resultType,
            [&](OpBuilder &b, Location l, ValueRange ivs) -> Value {
                // ivs are the output indices [i, j]
                // read from input with swapped indices [j, i]
                SmallVector<Value> reversedIvs;
                for (int64_t i = ivs.size() - 1; i >= 0; --i)
                    reversedIvs.push_back(ivs[i]);
                return b.create<affine::AffineLoadOp>(l, input, reversedIvs);
            });

        rewriter.replaceOp(op, result);
        return success();
    }
};

// ============================================================
// PrintOp: keep it, but adapt its operand type (tensor -> memref)
// ============================================================
struct PrintOpLowering : public ConversionPattern {
    PrintOpLowering(TypeConverter &tc, MLIRContext *ctx)
        : ConversionPattern(tc, PrintOp::getOperationName(), 1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                  ConversionPatternRewriter &rewriter) const override {
        // Rebuild print with the converted (memref) operand
        rewriter.replaceOpWithNewOp<PrintOp>(op, operands[0]);
        return success();
    }
};

// ============================================================
// The lowering pass
// ============================================================
struct LowerToAffinePass
    : public PassWrapper<LowerToAffinePass, OperationPass<ModuleOp>> {

    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToAffinePass)

    StringRef getArgument() const final { return "lower-to-affine"; }
    StringRef getDescription() const final {
        return "Lower Toy ops to Affine/Arith/MemRef/Func dialects";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<affine::AffineDialect, arith::ArithDialect,
                         func::FuncDialect, memref::MemRefDialect>();
    }

    void runOnOperation() override {
        auto module = getOperation();
        MLIRContext *context = &getContext();

        // 1. Define what's legal after lowering
        ConversionTarget target(*context);
        target.addLegalDialect<affine::AffineDialect, arith::ArithDialect,
                                func::FuncDialect, memref::MemRefDialect>();
        target.addIllegalDialect<ToyDialect>();

        // toy.print is kept (lowered in Ch6), but its operand type must be converted
        target.addDynamicallyLegalOp<PrintOp>([](PrintOp op) {
            return llvm::none_of(op->getOperandTypes(), [](Type type) {
                return llvm::isa<TensorType>(type);
            });
        });

        // func.func is legal only if its signature has been converted
        target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp op) {
            auto funcType = op.getFunctionType();
            return llvm::none_of(funcType.getInputs(), [](Type t) {
                return llvm::isa<TensorType>(t);
            }) && llvm::none_of(funcType.getResults(), [](Type t) {
                return llvm::isa<TensorType>(t);
            });
        });

        target.addDynamicallyLegalOp<func::ReturnOp>([](func::ReturnOp op) {
            return llvm::none_of(op->getOperandTypes(), [](Type type) {
                return llvm::isa<TensorType>(type);
            });
        });

        // 2. Type converter: tensor -> memref
        TypeConverter typeConverter;
        typeConverter.addConversion([](Type type) { return type; });
        typeConverter.addConversion([](RankedTensorType type) -> Type {
            return MemRefType::get(type.getShape(), type.getElementType());
        });
        typeConverter.addConversion([](UnrankedTensorType type) -> Type {
            // Convert unranked tensor to unranked memref
            return UnrankedMemRefType::get(type.getElementType(),
                                            /*memorySpace=*/0);
        });

        // Materializations: handle ranked<->unranked memref casts
        typeConverter.addTargetMaterialization(
            [](OpBuilder &builder, TypeRange resultTypes, ValueRange inputs,
               Location loc, Type originalType) -> SmallVector<Value> {
                if (inputs.size() != 1 || resultTypes.size() != 1)
                    return {};
                auto cast = builder.create<memref::CastOp>(loc, resultTypes[0],
                                                            inputs[0]);
                return SmallVector<Value>{cast.getResult()};
            });
        typeConverter.addSourceMaterialization(
            [](OpBuilder &builder, Type resultType, ValueRange inputs,
               Location loc) -> Value {
                if (inputs.size() != 1)
                    return nullptr;
                auto cast = builder.create<memref::CastOp>(loc, resultType,
                                                            inputs[0]);
                return cast.getResult();
            });

        // 3. Populate patterns
        RewritePatternSet patterns(context);
        patterns.insert<ReturnOpLowering>(typeConverter, context);
        patterns.insert<ConstantOpLowering>(typeConverter, context);
        patterns.insert<AddOpLowering>(typeConverter, context);
        patterns.insert<MulOpLowering>(typeConverter, context);
        patterns.insert<TransposeOpLowering>(typeConverter, context);
        patterns.insert<PrintOpLowering>(typeConverter, context);

        // Also add func dialect type conversion patterns
        populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
            patterns, typeConverter);

        // 4. Apply
        if (failed(applyPartialConversion(module, target,
                                           std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

std::unique_ptr<Pass> createLowerToAffinePass() {
    return std::make_unique<LowerToAffinePass>();
}

} // namespace lowering
