# T: the first language of the bootstrap

T is the smallest subset of C that is still comfortable enough to write a
compiler in. seed0 (`stage0/macos-arm64/seed0.s`) interprets it:
`seed0 PROGRAM.c` runs a T program. `stage1/tint.c` is the same interpreter
in standard C. The T programs of the bootstrap are `cc_s.c` (the L0 compiler)
and `vm2arm.c` (VM text to aarch64 machine code).

A T program is also a C program: with `#include "t.h"` at the top it
compiles with clang, gcc or tinyc (use `-fwrapv`), and must behave the same.

## The language

* Every value is a `long` (64 bits). The type names are `long` and, for a
  function whose result is never used, `void` (then it returns with
  `return ;`).
* The top level is a list of
  * `long NAME ;` (a global variable, initially 0),
  * `long NAME ( long a , long b ) ;` (a prototype, needed by C compilers
    for a function that is used before it is defined; T skips it),
  * `long NAME ( long a , long b ) { long x ; long y ; statements }` (a
    function; the local variables, initially 0, come first, one per
    declaration).
* Statements: `{ statements }`, `if (e) statement`, `if (e) statement else
  statement`, `while (e) statement`, `return ;`, `return e ;`, `NAME = e ;`,
  `NAME ( arguments ) ;`.
* Expressions: `u` or `u OP u`, where `OP` is one of `+ - * / & | < ==`
  (`/` is signed; comparisons give 0 or 1). There is no precedence:
  `a + b * c` must be written `a + (b * c)`.
* `u` is a decimal number, a character `'c'` (no escapes), a string
  `"text"` (no escapes, the address of its 0-terminated bytes), a variable,
  a call `NAME ( e , e )`, `( e )`, or the cast `(long) u` (which does
  nothing; C needs it where a string is passed as a number).
* Lines starting with `#` and `//` comments are skipped.
* A local variable or parameter must not have the name of a global variable
  (the interpreter uses shallow binding).
* Two different names must not have the same 64-bit hash (the interpreter
  knows names only by their hash; `tint.c` checks this).

There are no other operators: write `(a == b) == 0` for `a != b`,
`x == 0` for `!x`, `0 - x` for `-x`, `b < a` for `a > b`, `(a < b) == 0`
for `a >= b`, `a & b` or nested `if`s for `&&`, `*` and `/` for shifts.

## Built in functions

| function        | |
|-----------------|-|
| `start(argc, argv)` | the program: called with the arguments (`argv[0]` is the program) |
| `ld(a)`, `st(a, v)` | load / store the 8-byte word at address `a` |
| `ldb(a)`, `stb(a, v)` | load (0 to 255) / store the byte at address `a` |
| `sys(n, a, b, c)` | host function `n` (see `VM.md`): 0 exit, 1 read, 2 write, 3 open, 4 close, 5 alloc |

`t.h` defines them for a C compiler, with `main` calling `start`.
