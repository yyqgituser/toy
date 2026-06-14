#ifndef LOWERING_LOWERTOAFFINE_H_
#define LOWERING_LOWERTOAFFINE_H_

#include <memory>
#include "mlir/Pass/Pass.h"

namespace lowering {

std::unique_ptr<mlir::Pass> createLowerToAffinePass();

} // namespace lowering

#endif
