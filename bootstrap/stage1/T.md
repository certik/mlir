# T: the Stage 1 compiler language

T is the smallest subset of C that is still comfortable enough to write a
compiler in. `seed0` runs a T program via `stage1/t_cc.c` (`seed0 stage1/t_cc.c
PROGRAM.c`), which compiles T to threaded code and executes it. The T programs
of the bootstrap are `cc0.c` (the C0 compiler) and `cc0_x64.c` / `cc0_arm64.c`
(its direct x86_64 / aarch64 code generators).

A T program is also a C program: with `#include "t.h"` at the top it
compiles with clang, gcc or tinyc (use `-fwrapv`), and must behave the same.

## The language

* Every value is a `long` (64 bits). The type names are `long` and, for a
  function whose result is never used, `void` (then it returns with
  `return ;`).
* The top level is a list of
  * `long NAME ;` (a global variable, initially 0),
  * `long NAME ( long a , long b ) ;` (a prototype, needed by C compilers
    for a function that is used before it is defined),
  * `long NAME ( long a , long b ) { long x ; long y ; statements }` (a
    function; the local variables come first, one per declaration, and
    have no particular value until they are set, as in C),
  * `#include "t.h"`.
  The T kernel ignores the top level except for where each name last
  appears: that is how it finds a function, so a function's definition
  must come after its prototype and be the last time its name appears at
  the top level.
* Statements: `if ( e ) { statements }`, optionally followed by
  `else { statements }` or `else if ...`; `while ( e ) { statements }`;
  `return ;`, `return e ;`, `NAME = e ;`, `NAME ( arguments ) ;`. The
  body of an `if`, `else` and `while` is always a `{ }` block.
* Expressions: `u` or `u OP u`, where `OP` is one of `+ - * / & | < ==`
  (`/` is signed; comparisons give 0 or 1). There is no precedence:
  `a + b * c` must be written `a + (b * c)`.
* `u` is a decimal number, a character `'c'` (no escapes), a string
  `"text"` (no escapes, the address of its 0-terminated bytes), a variable,
  a call `NAME ( e , e )`, or `( e )`.
* `//` comments end at the end of the line (which must have a new line).
* Names are made of letters, digits and `_`.
* A local variable or parameter must not have the name of a global variable.
* A program is less than 1 MiB.

There are no other operators: write `(a == b) == 0` for `a != b`,
`x == 0` for `!x`, `0 - x` for `-x`, `b < a` for `a > b`, `(a < b) == 0`
for `a >= b`, `a & b` or nested `if`s for `&&`, `*` and `/` for shifts.

## Built in functions

| name            | |
|-----------------|-|
| `start()` | the program: the function that is called |
| `argv` | a variable: the arguments, ending with 0 (`argv[0]` is the program) |
| `ld(a)`, `st(a, v)` | load / store the 8-byte word at address `a` |
| `ldb(a)`, `stb(a, v)` | load (0 to 255) / store the byte at address `a` |
| `S("text")` | the string as a number (C needs this where a string is passed as a `long`) |
| `sys(n, a, b, c)` | host function `n` (see `stage0/README.md`): 0 exit, 1 read, 2 write, 3 open, 4 close, 5 alloc |

`st` and `stb` give no result. `t.h` defines all of them for a C compiler,
with `main` setting `argv` and calling `start`.

Under `seed0` + `t_cc.c`, `ldb` loads the 8-byte word at `a` and `stb` is an
8-byte read-modify-write that leaves the other 7 bytes unchanged, so both may
access up to 7 bytes after `a`. Allocate byte buffers with at least 8 bytes of
slack.
