#include "dialect/ToyDialect.h"
#include "dialect/ToyOps.h"

using namespace mlir;

namespace toy {

ToyDialect::ToyDialect(MLIRContext *context)
    : Dialect(getDialectNamespace(), context, TypeID::get<ToyDialect>()) {
    addOperations<
        ConstantOp,
        AddOp,
        MulOp,
        TransposeOp,
        PrintOp,
        ReturnOp,
        GenericCallOp
    >();
}

} // namespace toy
