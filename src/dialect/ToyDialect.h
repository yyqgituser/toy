#ifndef DIALECT_TOYDIALECT_H_
#define DIALECT_TOYDIALECT_H_

#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"

namespace toy {

class ToyDialect : public mlir::Dialect {
public:
    explicit ToyDialect(mlir::MLIRContext *context);

    static llvm::StringRef getDialectNamespace() { return "toy"; }
};

} // namespace toy

#endif
