# toy

A Toy language compiler built on MLIR, following the
[MLIR Toy Tutorial](https://mlir.llvm.org/docs/Tutorials/Toy/) with a custom
parser frontend. The compiler takes `.toy` source files through a full
compilation pipeline — from source code to LLVM IR — using progressive lowering
through multiple MLIR dialect levels.

## What toy does

toy compiles `.toy` source through a multi-stage MLIR pipeline:

```
source.toy
  -> Scanner/Parser   (tokens -> syntax tree -> AST)
  -> MLIRGen           (AST -> Toy dialect MLIR)
  -> Inline            (expand function calls)
  -> Shape Inference   (resolve tensor shapes)
  -> Lower to Affine   (Toy ops -> affine loops + memref)
  -> Lower to LLVM     (affine/arith/memref -> LLVM dialect)
  -> Translate         (LLVM dialect -> LLVM IR)
```

Each stage lowers the IR to a more concrete representation, following MLIR's
progressive lowering philosophy.

## Language features

- **Functions**: definition, parameters, recursion, forward references
- **Variables**: `var x = expr;` with optional shape annotation `var x<2,3> = expr;`
- **Tensor literals**: nested arrays `[[1, 2], [3, 4]]` become dense tensors
- **Arithmetic**: element-wise `+`, `-`, `*` on tensors
- **Built-in operations**: `transpose(x)`, `print(x)`
- **Type system**: all values are `f64` tensors; shapes are inferred at compile time

See [GRAMMAR.md](GRAMMAR.md) for the complete language grammar.

## Example

`tests/ast.toy`:

```python
def multiply_transpose(a, b) {
  return transpose(a) * transpose(b);
}

def main() {
  var a<2, 3> = [[1, 2, 3], [4, 5, 6]];
  var b<2, 3> = [1, 2, 3, 4, 5, 6];
  var c = multiply_transpose(a, b);
  print(c);
}
```

Compile and inspect at different stages:

```
> toyc tests/ast.toy                    # Toy MLIR (before lowering)
> toyc -lower tests/ast.toy            # Affine MLIR (loops + memref)
> toyc -lower-llvm tests/ast.toy       # LLVM dialect MLIR
> toyc -emit-llvmir tests/ast.toy      # LLVM IR
```

## Architecture

```
src/
├── ast/           Toy AST node definitions
├── builder/       Syntax tree -> AST conversion
├── dialect/       Toy MLIR dialect and operation definitions
├── mlirgen/       AST -> Toy MLIR translation
├── lowering/      Dialect conversion passes
│   ├── InlinePass           Expand function calls
│   ├── ShapeInferencePass   Resolve unranked tensors
│   ├── LowerToAffine        Toy -> Affine/MemRef/Arith
│   └── LowerToLLVM          Affine -> LLVM dialect
└── main/
    ├── toyc.cpp   Compiler driver
    └── dump.cpp   AST debug tool
```

### Custom Toy dialect

The compiler defines a `toy` dialect with the following operations:

| Operation | Description |
|-----------|-------------|
| `toy.constant` | Create a constant tensor |
| `toy.add` | Element-wise tensor addition |
| `toy.mul` | Element-wise tensor multiplication |
| `toy.transpose` | Tensor transpose |
| `toy.print` | Print a tensor |
| `toy.return` | Return from a function |
| `toy.generic_call` | Call a user-defined function |

These operations are progressively lowered: first to `affine`/`arith`/`memref`
dialects, then to the `llvm` dialect, and finally translated to LLVM IR.

## Building

Requirements:
- Windows x64, Visual Studio 2022 (MSVC, C++20)
- MLIR/LLVM 19.1.7 (at `%USERPROFILE%\llvm-install`)
- csio (at `%USERPROFILE%\.csio-dev`)

```
cmake -B build
cmake --build build --config Release
```

## Tools

- `toyc <file.toy>` — compile a Toy program (default: print Toy MLIR)
- `toyc -emit-mlir <file.toy>` — print Toy dialect MLIR
- `toyc -lower <file.toy>` — lower to Affine dialect and print
- `toyc -lower-llvm <file.toy>` — lower to LLVM dialect and print
- `toyc -emit-llvmir <file.toy>` — emit LLVM IR
- `dump <file.toy>` — dump the parsed AST (for debugging)
