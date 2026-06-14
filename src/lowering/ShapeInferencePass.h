#ifndef LOWERING_SHAPEINFERENCEPASS_H_
#define LOWERING_SHAPEINFERENCEPASS_H_

#include <memory>
#include "mlir/Pass/Pass.h"

namespace lowering {

std::unique_ptr<mlir::Pass> createShapeInferencePass();

} // namespace lowering

#endif
