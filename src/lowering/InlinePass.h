#ifndef LOWERING_INLINEPASS_H_
#define LOWERING_INLINEPASS_H_

#include <memory>
#include "mlir/Pass/Pass.h"

namespace lowering {

std::unique_ptr<mlir::Pass> createInlinePass();

} // namespace lowering

#endif
