#include <iostream>
#include <memory>
#include <string>

#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"

#include "ToyScanner.h"
#include "ToyTokenScanner.h"
#include "ToyParser.h"
#include "builder/ToyNodeBuilder.h"
#include "mlirgen/MLIRGen.h"
#include "lowering/InlinePass.h"
#include "lowering/ShapeInferencePass.h"
#include "lowering/LowerToAffine.h"
#include "lowering/LowerToLLVM.h"

using namespace std;

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Usage: toyc [-emit-mlir] [-lower] [-lower-llvm] [-emit-llvmir] <file.toy>" << endl;
        return 1;
    }

    bool emitMLIR = false;
    bool lower = false;
    bool lowerLLVM = false;
    bool emitLLVMIR = false;
    string path;

    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "-emit-mlir") emitMLIR = true;
        else if (arg == "-lower") lower = true;
        else if (arg == "-lower-llvm") lowerLLVM = true;
        else if (arg == "-emit-llvmir") emitLLVMIR = true;
        else path = arg;
    }

    if (path.empty()) {
        cerr << "Usage: toyc [-emit-mlir] [-lower] [-lower-llvm] [-emit-llvmir] <file.toy>" << endl;
        return 1;
    }

    try {
        // Front end: source -> AST
        auto scanner = make_shared<toy::ToyScanner>(path);
        auto tokenScanner = make_shared<toy::ToyTokenScanner>(scanner);
        toy::ToyParser parser(tokenScanner);
        auto root = parser.parse();

        auto nodeBuilder = make_shared<builder::ToyNodeBuilder>();
        root->accept(nodeBuilder);
        auto moduleAST = nodeBuilder->getResult();

        // MLIRGen: AST -> MLIR
        mlir::MLIRContext context;
        context.disableMultithreading();
        mlir::registerBuiltinDialectTranslation(context);
        mlir::registerLLVMDialectTranslation(context);
        auto module = mlirgen::mlirGen(context, moduleAST);
        if (!module) {
            cerr << "MLIR generation failed" << endl;
            return 1;
        }

        if (!lower && !lowerLLVM && !emitLLVMIR) {
            // Default / -emit-mlir: print Toy MLIR
            module->print(llvm::outs());
            llvm::outs() << "\n";
            return 0;
        }

        // Step 1: Inline all function calls
        {
            mlir::PassManager pm(&context);
            pm.addPass(lowering::createInlinePass());
            if (mlir::failed(pm.run(*module))) {
                cerr << "Inlining failed" << endl;
                return 1;
            }
        }

        // DEBUG: Print after inline to verify
        // module->print(llvm::outs());
        // llvm::outs() << "\n";
        // return 0;

        // Step 2: Shape Inference
        {
            mlir::PassManager pm(&context);
            pm.addNestedPass<mlir::func::FuncOp>(
                lowering::createShapeInferencePass());
            if (mlir::failed(pm.run(*module))) {
                cerr << "Shape inference failed" << endl;
                return 1;
            }
        }

        // Step 3: Lowering Toy -> Affine
        {
            mlir::PassManager pm(&context);
            pm.addPass(lowering::createLowerToAffinePass());
            if (mlir::failed(pm.run(*module))) {
                cerr << "Lowering to Affine failed" << endl;
                return 1;
            }
        }

        if (lower && !lowerLLVM && !emitLLVMIR) {
            module->print(llvm::outs());
            llvm::outs() << "\n";
            return 0;
        }

        // Step 4: Lowering Affine -> LLVM
        {
            mlir::PassManager pm(&context);
            pm.addPass(lowering::createLowerToLLVMPass());
            if (mlir::failed(pm.run(*module))) {
                cerr << "Lowering to LLVM failed" << endl;
                return 1;
            }
        }

        if (lowerLLVM && !emitLLVMIR) {
            module->print(llvm::outs());
            llvm::outs() << "\n";
            return 0;
        }

        // Step 5: Translate to LLVM IR
        {
            llvm::LLVMContext llvmContext;
            auto llvmModule = mlir::translateModuleToLLVMIR(*module, llvmContext);
            if (!llvmModule) {
                cerr << "Translation to LLVM IR failed" << endl;
                return 1;
            }
            llvmModule->print(llvm::outs(), nullptr);
            return 0;
        }

    } catch (const exception &e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
}
