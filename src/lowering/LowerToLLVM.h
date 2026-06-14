#ifndef LOWERING_LOWERTOLLVM_H_
#define LOWERING_LOWERTOLLVM_H_

#include <memory>
#include "mlir/Pass/Pass.h"

namespace lowering {

std::unique_ptr<mlir::Pass> createLowerToLLVMPass();

} // namespace lowering

#endif
