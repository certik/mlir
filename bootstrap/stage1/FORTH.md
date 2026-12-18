# The Forth of seed0

seed0's Forth kernel (`stage0/arm64/forth.s` on aarch64, `stage0/x86_64/forth.s`
on x86_64) runs a Forth program: `seed0 PROGRAM.fs ARGS...`. The bootstrap has
one Forth program, `stage1/t.fs`, which bootstraps a multi-character hash-table
Forth with decimal numbers on top of the kernel's 19 single-character
primitives, and then compiles a T program (`T.md`) to threaded code and runs it.

The kernel itself has **19 single-character primitives** (`a`..`s`), a 1-char
whitespace-skipping outer loop, and `:` / `;` compilation — but **no hash
table, no string table, and no decimal number parser**. That keeps the
hand-written machine code small (~460–480 bytes) while keeping the full
stage 0 → stage 2 bootstrap under 0.5 seconds and `t.fs` concise and
platform-independent.

## Cells, words and threads

* A cell is 8 bytes, little endian. Arithmetic wraps modulo 2^64.
* A **word** is a 32-byte record (`dict + 32 * c` for the 1-char dictionary,
  and the same 32-byte layout for `t.fs`'s multi-char hash table), and its
  address is its **execution token** (xt):

  | offset | contents |
  |---|---|
  | 0 | its **code**: the machine address that runs it |
  | 8 | its **body**: for a colon definition, the address of its thread; for a constant (`Pconst`), its value |
  | 16 | free for programs (used for the word's hash in `t.fs`) |
  | 24 | **flag**: `0` for a normal word, nonzero for an **immediate** word |

* A **thread** (the body of a colon definition) is a list of xts, run one
  after the other until `exit`.
* The **return stack** holds, for every colon definition being run, the
  address of the next cell of the thread that called it. `>r` and `r>` move
  a cell between it and the data stack.

## The source and the outer interpreter

* The source is FILE, followed by zero bytes. The kernel skips bytes `<= ' '`
  (exiting with the top of the data stack on `0`) and takes the next single
  byte `c` as a word, looking it up at `dict + 32 * c`.
* If `state` (`[V + 8]`) is `0`, or the word's `flag` (`[xt + 24]`) is
  nonzero, the kernel runs the word. Otherwise it compiles `xt` at `here`
  (`[V + 0]`) and advances `here` by 8.

## Startup stack and variables

At the start, the data stack holds one cell: `( argv )`. The primitive `vars`
(`p`) pushes `V` (`FILE + 8 MiB`); `dict` is at `V + 4 MiB`.

| address | contents |
|---|---|
| V + 0 | `here`: next free byte of the code area (starts at `V + 64`) |
| V + 8 | `state`: `0` when interpreting, nonzero when compiling |
| V + 16 | `latest`: xt of the word most recently started by `:` |
| V + 24 | `src`: address of the next byte of FILE; programs may change it |
| V + 32 .. V + 63 | free for programs |
| V + 64 .. | code area (`here` starts here; `dict` is at `V + 4 MiB`) |

## The 19 primitives of the kernel

Assigned to consecutive ASCII letters `'a'`..`'s'`. Stack effects are written
`( before -- after )`, top of the stack on the right.

| char | role | effect | |
|---|---|---|---|
| `a` | `drop` | `( a -- )` | |
| `b` | `dup` | `( a -- a a )` | |
| `c` | `0branch` | `( f -- )` | in a thread, if `f == 0` jump to the address in the next cell; else skip that cell |
| `d` | `@` | `( a -- n )` | load a 64-bit cell |
| `e` | `!` | `( n a -- )` | store a 64-bit cell |
| `f` | `c@` | `( a -- b )` | load an unsigned byte (zero-extended) |
| `g` | `c!` | `( b a -- )` | store the low byte |
| `h` | `+` | `( a b -- a+b )` | modulo 2^64 |
| `i` | `nand` | `( a b -- ~(a&b) )` | bitwise NAND |
| `j` | `*` | `( a b -- a*b )` | modulo 2^64 |
| `k` | `/` | `( a b -- a/b )` | signed 64-bit division, truncating toward zero |
| `l` | `<` | `( a b -- f )` | signed `<`: `1` if `a < b`, else `0` |
| `m` | `>r` | `( a -- )` | to the return stack |
| `n` | `r>` | `( -- a )` | from the return stack |
| `o` | `sys` | `( n a b c -- r )` | host function n with arguments a, b, c (see `VM.md`) |
| `p` | `vars` | `( -- V )` | push `V` (implemented with `Pconst`, whose code reads `[xt + 8]`) |
| `q` | `:` | `( -- )` | read next 1-char word, start a colon definition at `here`, set `latest` and `state = 1` |
| `r` | `exit` | `( -- )` | return from the colon definition |
| `s` | `;` | `( -- )` | immediate: compile `exit` (`r`) and set `state = 0` |

The data stack has room for at least 4 MiB, and the return stack for at least
512 KiB.
