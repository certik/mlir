# The Forth of seed0

seed0's Forth kernel (`stage0/arm64/forth.s` on aarch64, `stage0/x86_64/forth.s`
on x86_64) runs a Forth program: `seed0 PROGRAM.fs ARGS...`. The bootstrap has
one Forth program, `stage1/t.fs`, which bootstraps a multi-character hash-table
Forth with decimal numbers on top of the kernel's 19 single-character
primitives, and then compiles a T program (`T.md`) to threaded code and runs it.

The kernel itself has **19 primitives** registered under single-character names
`a`..`s` (so no string table is needed: for a 1-char word `c`, its DJB2 hash is
just `c`), a multi-character DJB2 hash-table outer loop, unsigned decimal
number parsing, and `:` / `;` compilation. That keeps the hand-written machine
code small (~552–567 bytes) while keeping the full stage 0 → stage 2 bootstrap
at ~0.37 seconds and `t.fs` at ~182 lines with only a 6-line alias prelude.

## Cells, words and threads

* A cell is 8 bytes, little endian. Arithmetic wraps modulo 2^64.
* A **word** is a 32-byte record in a 65536-slot DJB2 hash table at `dict`
  (`V + 4 MiB`), and its address is its **execution token** (xt):

  | offset | contents |
  |---|---|
  | 0 | its **code**: the machine address that runs it |
  | 8 | its **body**: for a colon definition, the address of its thread; for a constant (`Pconst`), its value |
  | 16 | its **hash**: 64-bit DJB2 hash (`h = h * 33 + c`) |
  | 24 | **flag**: `0` for a normal word, nonzero for an **immediate** word |

* A **thread** (the body of a colon definition) is a list of xts, run one
  after the other until `exit`.
* The **return stack** holds, for every colon definition being run, the
  address of the next cell of the thread that called it. `>r` and `r>` move
  a cell between it and the data stack.

## The source and the outer interpreter

* The source is FILE, followed by zero bytes. The kernel skips bytes `<= ' '`
  (exiting with the top of the data stack on `0`), reads a whitespace-delimited
  word, hashes it with DJB2 (`h = h * 33 + c`), and looks it up by linear
  probing in `dict` starting at `(h & 0xffff) * 32`.
* If the word is undefined (`[xt + 0] == 0`), it is treated as an unsigned
  decimal number and initialized in place as a `Pconst` word.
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
| `i` | `and` | `( a b -- a&b )` | bitwise AND |
| `j` | `*` | `( a b -- a*b )` | modulo 2^64 |
| `k` | `/` | `( a b -- a/b )` | signed 64-bit division, truncating toward zero |
| `l` | `<` | `( a b -- f )` | signed `<`: `1` if `a < b`, else `0` |
| `m` | `>r` | `( a -- )` | to the return stack |
| `n` | `r>` | `( -- a )` | from the return stack |
| `o` | `sys` | `( n a b c -- r )` | host function n with arguments a, b, c (see `VM.md`) |
| `p` | `vars` | `( -- V )` | push `V` (implemented with `Pconst`, whose code reads `[xt + 8]`) |
| `q` | `:` | `( -- )` | read next word, start a colon definition at `here`, set `latest` and `state = 10` |
| `r` | `exit` | `( -- )` | return from the colon definition |
| `s` | `;` | `( -- )` | immediate: compile `exit` (`r`) and set `state = 0` |

The data stack has room for at least 4 MiB, and the return stack for at least
512 KiB.
