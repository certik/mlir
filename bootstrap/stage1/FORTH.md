# The Forth of seed0

seed0's Forth kernel (`stage0/arm64/forth.s` on aarch64, `stage0/x86_64/forth.s`
on x86_64) runs a Forth program: `seed0 PROGRAM.fs ARGS...`. The bootstrap has
one Forth program, `stage1/t.fs`, which first bootstraps a full multi-character
hash-table Forth (with `*`, `/`, and decimal numbers) in ~50 lines of
platform-independent Forth, and then compiles a T program (`T.md`) to threaded
code and runs it. This file is the interface between the kernel and `t.fs`.

The kernel itself is intentionally tiny: **17 single-character primitives**
(`a`..`q`), no hash table, no string table, no decimal number parser, and no
`*` or `/`. Everything else is built in platform-independent Forth at the top
of `t.fs`.

## Cells, words and threads

* A cell is 8 bytes, little endian. Arithmetic wraps modulo 2^64.
* A **word** is a 32-byte record, and its address is its **execution
  token** (xt):

  | offset | contents |
  |---|---|
  | 0 | unused by kernel (used as name hash by `t.fs`'s multi-char Forth) |
  | 8 | its **code**: the machine address that runs it |
  | 16 | its **body**: for a colon definition, the address of its thread; for a constant, the value |
  | 24 | its flag: 10 if it is immediate, else 0 |

  To run an xt, the kernel reads only its cells 8 and 16.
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
* The dictionary is a direct-indexed table at `dict`: character `c` is at
  `dict + 32 * c`.
* The outer interpreter compiles the word (appends its xt at `here` and adds 8
  to `here`) if `state` is greater than the word's flag, else it runs the word.

## The variables

`n` (`vars`) pushes the address V of the kernel's variables:

| address | name | |
|---|---|---|
| V + 0 | scratch | free for programs (`t.fs` uses it to define `dup` before any numbers exist) |
| V + 8 | here | where the next cell is compiled; definitions grow upwards from it, with at least 3 MiB of space |
| V + 16 | state | 0 while interpreting, 10 while compiling |
| V + 24 | latest | the word that `o` (`:`) defined last |
| V + 32 | src | the address of the next byte of the source; programs may change it |
| V + 40 | dict | base address of the 1-char dictionary (at V + 4 MiB, with at least 4 MiB of zeroed space after it for `t.fs`'s hash table) |
| V + 48 .. V + 63 | | free for programs |
| V + 64 .. V + 79 | | the kernel's own outer-interpreter thread |
| V + 80 .. V + 127 | | free for programs |

## The 17 primitives of the kernel

Assigned to consecutive ASCII letters `'a'`..`'q'`. Stack effects are written
`( before -- after )`, top of the stack on the right.

| char | role | effect | |
|---|---|---|---|
| `a` | `drop` | `( a -- )` | |
| `b` | `0branch` | `( f -- )` | branch to the address in the next cell of the thread if f is 0, else skip that cell |
| `c` | `@` | `( a -- n )` | load a 64-bit cell |
| `d` | `!` | `( n a -- )` | store a 64-bit cell |
| `e` | `c@` | `( a -- c )` | load unsigned byte (0..255) |
| `f` | `c!` | `( c a -- )` | store the low byte |
| `g` | `+` | `( a b -- a+b )` | modulo 2^64 |
| `h` | `nand` | `( a b -- ~(a&b) )` | bitwise NAND (used to synthesize `not`, `and`, `or`, `-1`, `0`) |
| `i` | `u2/` | `( a -- a>>1 )` | unsigned logical right shift by 1 (used to synthesize `*` and `/`) |
| `j` | `<` | `( a b -- f )` | signed; f is 1 or 0 (used to synthesize `1` via `-1 0 <`) |
| `k` | `>r` | `( a -- )` | to the return stack |
| `l` | `r>` | `( -- a )` | from the return stack |
| `m` | `sys` | `( n a b c -- r )` | host function n with arguments a, b, c (see `VM.md`) |
| `n` | `vars` | `( -- V )` | pushes the variables base V |
| `o` | `:` | `( -- )` | reads the next non-space char `c`, makes `dict[c]` a colon definition at `here`, sets `latest` and `state = 10` |
| `p` | `exit` | `( -- )` | returns from the colon definition |
| `q` | `;` | `( -- )` | immediate (`flag = 10`): compiles `p` (`exit`) and sets `state = 0` |

At the start, the data stack holds one cell: `argv` (`argv[0]` is FILE). The
data stack has room for at least 4 MiB, and the return stack for at least
512 KiB.
