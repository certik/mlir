# The Forth of seed0

seed0's Forth kernel (`stage0/arm64/forth.s` on aarch64, `stage0/x86_64/forth.s`
on x86_64) runs a Forth program: `seed0 PROGRAM.fs ARGS...`. The bootstrap has
one Forth program, `stage1/t.fs`, which bootstraps branchless `0branch`,
branchless `c@`, a 1-char compiler, and a full multi-character hash-table Forth
(with `<`, `c!`, `*`, `/`, and decimal numbers) in platform-independent Forth,
and then compiles a T program (`T.md`) to threaded code and runs it.

The kernel itself is **interpret-only**, **branchless**, and has just **11
single-character primitives** (`a`..`k`): no `0branch`, no `vars`/`Pconst`, no
`next`/whitespace skipping, no compiler (`:` / `;`), no `state`/`flag`, no hash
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
  | 8 | its **body**: for a colon definition, the address of its thread |

* A **thread** (the body of a colon definition) is a list of xts, run one
  after the other until `exit`.
* The **return stack** holds, for every colon definition being run, the
  address of the next cell of the thread that called it. `>r` and `r>` move
  a cell between it and the data stack.

## The source and the outer interpreter

* The source is FILE, followed by zero bytes. The kernel reads one byte `c`
  at a time from `[V + 8]` (`src`), exiting with the top of the data stack on
  `0`, and otherwise jumping directly to `[dict + 16 * c]`.
* There is no whitespace skipping in the kernel; line 1 of `t.fs` has no
  spaces and stores `[V + 32]` (`Linterp`) into `dict[' ']` and `dict['\n']`
  so spaces and newlines become no-ops.

## Startup stack and variables

At the start, the data stack holds two cells: `( argv V )`, where `V = FILE +
8 MiB` and `dict = V + 4 MiB`:

| address | contents |
|---|---|
| V + 0 | free for programs |
| V + 8 | `src`: address of the next byte of FILE; programs may change it |
| V + 16 | `Ldocol`: machine address of `Ldocol` (to create colon definitions) |
| V + 24 | `V + 32` (the 1-cell outer-interpreter thread) |
| V + 32 | `Linterp`: machine address of the outer interpreter |
| V + 40 .. | free for programs (`dict` is at `V + 4 MiB`) |

## The 11 primitives of the kernel

Assigned to consecutive ASCII letters `'a'`..`'k'`. Stack effects are written
`( before -- after )`, top of the stack on the right.

| char | role | effect | |
|---|---|---|---|
| `a` | `drop` | `( a -- )` | |
| `b` | `dup` | `( a -- a a )` | |
| `c` | `@` | `( a -- n )` | load a 64-bit cell |
| `d` | `!` | `( n a -- )` | store a 64-bit cell |
| `e` | `+` | `( a b -- a+b )` | modulo 2^64 |
| `f` | `nand` | `( a b -- ~(a&b) )` | bitwise NAND |
| `g` | `u2/` | `( a -- a>>1 )` | unsigned logical right shift by 1 |
| `h` | `>r` | `( a -- )` | to the return stack |
| `i` | `r>` | `( -- a )` | from the return stack |
| `j` | `sys` | `( n a b c -- r )` | host function n with arguments a, b, c (see `VM.md`) |
| `k` | `exit` | `( -- )` | returns from the colon definition |

The data stack has room for at least 4 MiB, and the return stack for at least
512 KiB.
