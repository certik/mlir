# The Stage 0 C subset (`seed0` + `fc.h`)

`seed0`'s kernel (`stage0/x86_64/kernel.s`, 564 B; `stage0/arm64/kernel.s`,
573 B) compiles and runs `stage1/t_cc.c` — a 280-line compiler for T (`T.md`).

The language is a tiny **stack-based subset of C**: expressions are written in
postfix order on an explicit data stack (similar in execution model to a
threaded-code stack machine / Forth), while every token and construct is valid
C11 when `#include "fc.h"` is compiled with `clang -fwrapv`. There are **zero
`#ifdef`s** in `t_cc.c`: `seed0` and `clang` compile the exact same source file.

## How the same file works in both `seed0` and `clang`

`seed0` reads whitespace-delimited tokens from `FILE`:

* **Defined words** are looked up by 16-bit DJB2 hash (`h = h * 33 + c`) in a
  direct-mapped 65536-slot table at `dict` (`V + 4 MiB`).
* **Undefined words starting with an ASCII digit (`'0'..'9'`)** are parsed as
  unsigned decimal constants and installed as `Pconst` words that push their
  value.
* **Undefined words starting with anything else** are ignored as immediate
  no-ops! That single rule lets `seed0` skip C syntax glue — `#include`,
  `"fc.h"`, `(`, `)`, `;`, `{`, `LIT`, `MAIN` — with zero special-case code in
  the kernel.
* **Macros in `fc.h`** map the kernel's control/definition keywords (`p`, `q`,
  `r`, `s`, `t`, `d`) onto valid C11 (`void`, `}`, forward declarations,
  `if (pop()) {`, `}`, function-pointer literals) and implement the stack
  primitives (`a()`..`o()`) as tiny static C functions.

## Cells, words and threads

* A cell is 8 bytes, little endian; arithmetic wraps modulo 2^64 (`-fwrapv`).
* Each dictionary slot is 32 bytes at `dict + (hash & 0xffff) * 32`; its
  address is its **execution token** (xt):

  | offset | contents |
  |---|---|
  | 0 | **code**: machine address that runs the word (`0` if undefined) |
  | 8 | **body**: thread address for a function (`Ldocol`), or value for a constant (`Pconst`) |
  | 16 | unused |
  | 24 | **flag**: `0` for normal words, `1` for immediate words (`q`..`t`) |

* A **thread** is a contiguous array of 8-byte xts compiled at `here` (`[V+0]`),
  executed sequentially until `n` (`return`).
* The **data stack** starts with `argv` on top; the **return stack** holds
  return thread pointers and temporary values moved via `k` (`>r`) and `l`
  (`r>`).

## Memory layout (`V` = `FILE + 8 MiB`)

| address | contents |
|---|---|
| `V + 0` | `here`: next free byte of compiled code (starts at `V + 160`) |
| `V + 8` | `state`: `0` when executing at top level, `1` when compiling a function |
| `V + 16` | unused |
| `V + 24` | `src`: pointer to next byte of `FILE` |
| `V + 64..79` | interpreter return stub (`[V+64] = V+72`, `[V+72] = Linterp`) |
| `V + 80..159` | free scratch slots for globals |
| `V + 160..` | compiled threaded code (`dict` is at `V + 4 MiB`) |

## The 20 kernel primitives (`'a'`..`'t'`)

Primitives are registered directly at ASCII letters `'a'`..`'t'` (whose 1-char
DJB2 hash is the character code itself), so the kernel needs **no string
table**. Immediate words (`flag = 1`) are `'q'`..`'t'`.

| word | role in `t_cc.c` / `fc.h` | stack effect | semantics |
|---|---|---|---|
| `a` | `vars` | `( -- V )` | push base address `V` (`Pconst`) |
| `b` | `drop` | `( x -- )` | discard top of data stack |
| `c` | `jz` | `( f -- )` | in a thread: if `f == 0` jump to next cell, else skip it |
| `d` | `XT` / `lit` | `( -- xt )` | push the next cell (used for function-pointer literals) |
| `e` | `ld` (`@`) | `( addr -- val )` | load 64-bit cell |
| `f` | `st` (`!`) | `( val addr -- )` | store 64-bit cell |
| `g` | `+` | `( x y -- x+y )` | 64-bit wrapping add |
| `h` | `&` | `( x y -- x&y )` | bitwise AND |
| `i` | `*` | `( x y -- x*y )` | 64-bit wrapping multiply |
| `j` | `<` | `( x y -- f )` | signed `<`: `1` if `x < y`, else `0` |
| `k` | `>r` | `( x -- )` | move top of data stack to return stack |
| `l` | `r>` | `( -- x )` | move top of return stack to data stack |
| `m` | `sys` | `( n a b c -- r )` | call host function `n` with `a, b, c` (see `stage0/README.md`) |
| `n` | `return` | `( -- )` | return from current function thread |
| `o` | `exec` | `( xt -- )` | execute the word at `xt` |
| `p` | `void` (`:`) | `( -- )` | start defining the next word at `here`, set `state = 1` |
| `q` | `}` (immediate) | `( -- )` | compile `n` (`return`), set `state = 0` |
| `r` | `FWD` (immediate) | `( -- )` | forward-declare the next word (skip without starting a definition) |
| `s` | `IF` (immediate) | `( -- patch )` | compile `c` (`jz`) + placeholder cell, push patch address |
| `t` | `THEN` (immediate) | `( patch -- )` | store current `here` into `patch` |

In `t_cc.c`, `/* ... */` comments are not needed by `seed0` (only single-line
or whitespace-free tokens are read), and `t_cc.c` defines readable helpers
(`dup`, `swap`, `over`, `sub`, `eq`, `ldb`, `stb`, `div_`, `L`, `G`, etc.) on
top of these 20 primitives before implementing the T compiler.
