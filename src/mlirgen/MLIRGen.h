#ifndef MLIRGEN_MLIRGEN_H_
#define MLIRGEN_MLIRGEN_H_

#include <memory>
#include "mlir/IR/BuiltinOps.h"
#include "ast/AST.h"

namespace mlirgen {

// Translate a Toy AST Module into an MLIR Module.
mlir::OwningOpRef<mlir::ModuleOp> mlirGen(mlir::MLIRContext &context,
                                           std::shared_ptr<toy::ModuleAST> module);

} // namespace mlirgen

#endif
