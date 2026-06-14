# Toy Language Grammar

Toy is a minimal tensor language designed for learning MLIR compiler
construction. All values are `f64` tensors. Shapes are inferred at compile time.

## Program structure

A program is a sequence of function definitions. Execution starts at `main()`.

```
program     = function+
function    = "def" name "(" params? ")" block
params      = name ("," name)*
block       = "{" statement* "}"
```

## Statements

Each statement in a function body ends with a semicolon.

```
statement   = var_decl ";"
            | return_stmt ";"
            | expression ";"
```

### Variable declaration

Variables are immutable. An optional shape annotation `<dim, dim, ...>` may be
provided. The initializer is required.

```
var_decl    = "var" name shape? "=" expression
shape       = "<" number ("," number)* ">"
```

Examples:
```python
var a = 42;
var b<2, 3> = [[1, 2, 3], [4, 5, 6]];
var c = transpose(a) * b;
```

### Return

```
return_stmt = "return" expression?
```

## Expressions

### Precedence (low to high)

| Level | Operators | Associativity |
|-------|-----------|---------------|
| 1 | `+` `-` | Left |
| 2 | `*` | Left |

### Primary expressions

```
primary     = number                        # scalar literal
            | "[" literal ("," literal)* "]" # tensor literal (nestable)
            | name                           # variable reference
            | name "(" args? ")"             # function call
            | "(" expression ")"             # grouped expression
```

### Tensor literals

Tensor literals are nested arrays of numbers. The shape is inferred from the
structure. All rows at the same nesting level must have the same length.

```python
42                        # scalar
[1, 2, 3]                 # 1-D tensor, shape <3>
[[1, 2, 3], [4, 5, 6]]    # 2-D tensor, shape <2, 3>
```

### Function calls

```python
transpose(a)               # built-in: transpose a tensor
print(x)                   # built-in: print a tensor
multiply_transpose(a, b)   # user-defined function
```

## Built-in functions

| Function | Description |
|----------|-------------|
| `transpose(x)` | Transpose a tensor (reverse dimensions) |
| `print(x)` | Print a tensor to standard output |

## Types

Toy has a single type: **f64 tensor**. All numbers are 64-bit floating point.
Tensor shapes are inferred by the compiler — the programmer may optionally
annotate shapes on variable declarations, but this is not required.

## Comments

```python
# single-line comment (not supported)
/* block comment */
// line comment
```

## Complete example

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
