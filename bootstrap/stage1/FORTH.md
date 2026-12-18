# The Forth of seed0

seed0's Forth kernel (`stage0/arm64/forth.s` on aarch64, `stage0/x86_64/forth.s`
on x86_64) runs a Forth program: `seed0 PROGRAM.fs ARGS...`. The bootstrap has
one Forth program, `stage1/t.fs`, which bootstraps a 1-char compiler, then a
full multi-character hash-table Forth (with `<`, `c@`, `c!`, `*`, `/`, and
decimal numbers) in platform-independent Forth, and then compiles a T program
(`T.md`) to threaded code and runs it.

The kernel itself is **interpret-only** and has just **13 single-character
primitives** (`a`..`m`): no compiler (`:` / `;`), no `state`/`flag`, no hash
table, no string table, no decimal number parser, no `<`, no `c@`/`c!`, and no
`*`/`/`. Everything else is built in platform-independent Forth at the top of
`t.fs`.

## Cells, words and threads

* A cell is 8 bytes, little endian. Arithmetic wraps modulo 2^64.
* A **word** in the kernel is a 16-byte record (`dict + 16 * c`), and its
  address is its **execution token** (xt):

  | offset | contents |
  |---|---|
  | 0 | its **code**: the machine address that runs it |
  | 8 | its **body**: for a colon definition, the address of its thread; for a constant, the value |

* A **thread** (the body of a colon definition) is a list of xts, run one
  after the other until `exit`. `0branch` is followed in the thread by the
  address to branch to.
* The **return stack** holds, for every colon definition being run, the
  address of the next cell of the thread that called it. `>r` and `r>` move
  a cell between it and the data stack.

## The source and the outer interpreter

* The source is FILE, followed by zero bytes. The kernel reads one printable
  ASCII byte `c` (`c > 32`) at a time, skipping bytes `1..32`, and exiting with
  the top of the data stack when it hits a `0` byte.
* The outer interpreter always executes `dict + 16 * c`.

## The variables

`k` (`vars`) pushes the address V of the kernel's variables (at `FILE + 8 MiB`):

| address | name | |
|---|---|---|
| V + 0 | scratch | free for programs (`t.fs` uses it for inline `dup`) |
| V + 8 | src | the address of the next byte of the source; programs may change it |
| V + 16 | Ldocol | the machine address of `Ldocol` (so `t.fs` can build colon definitions) |
| V + 32 .. V + 47 | | the kernel's own outer-interpreter thread |
| V + 48 .. | | free for programs (`dict` is at `V + 4 MiB`, with 4 MiB+ of zeroed space after it) |

## The 13 primitives of the kernel

Assigned to consecutive ASCII letters `'a'`..`'m'`. Stack effects are written
`( before -- after )`, top of the stack on the right.

| char | role | effect | |
|---|---|---|---|
| `a` | `drop` | `( a -- )` | |
| `b` | `0branch` | `( f -- )` | branch to the address in the next cell of the thread if f is 0, else skip that cell |
| `c` | `@` | `( a -- n )` | load a 64-bit cell |
| `d` | `!` | `( n a -- )` | store a 64-bit cell |
| `e` | `+` | `( a b -- a+b )` | modulo 2^64 |
| `f` | `nand` | `( a b -- ~(a&b) )` | bitwise NAND (synthesizes `not`, `and`, `or`, `-1`, `0`) |
| `g` | `u2/` | `( a -- a>>1 )` | unsigned logical right shift by 1 (synthesizes `1`, `0<`, `<`, `c@`, `c!`, `*`, `/`) |
| `h` | `>r` | `( a -- )` | to the return stack |
| `i` | `r>` | `( -- a )` | from the return stack |
| `j` | `sys` | `( n a b c -- r )` | host function n with arguments a, b, c (see `VM.md`) |
| `k` | `vars` | `( -- V )` | pushes the variables base V |
| `l` | `next` | `( -- xt )` | reads next non-space char `c` from `src` and pushes `dict + 16 * c` |
| `m` | `exit` | `( -- )` | returns from the colon definition |

At the start, the data stack holds one cell: `argv` (`argv[0]` is FILE). The
data stack has room for at least 4 MiB, and the return stack for at least
512 KiB.
