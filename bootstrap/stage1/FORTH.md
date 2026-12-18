# The Forth of seed0

seed0's Forth kernel (`stage0/arm64/forth.s` on aarch64) runs a Forth
program: `seed0 PROGRAM.fs ARGS...`. The bootstrap has one Forth program,
`stage1/t.fs`, which compiles a T program (`T.md`) to threaded code and runs
it. This file is the interface between the two. A kernel for another CPU
must implement exactly this, so that the same `t.fs` runs unchanged on
every platform.

The Forth is small and somewhat unusual: the kernel provides 18 words and
numbers; everything else, including `dup`, `swap`, `if`, comments and
`lit`, is defined in Forth at the start of `t.fs`.

## Cells, words and threads

* A cell is 8 bytes, little endian. Arithmetic wraps modulo 2^64.
* A **word** is a 32-byte record, and its address is its **execution
  token** (xt):

  | offset | contents |
  |---|---|
  | 0 | the hash of its name (see below) |
  | 8 | its **code**: the machine address that runs it |
  | 16 | its **body**: for a colon definition, the address of its thread; for a constant, the value |
  | 24 | its flag: 10 if it is immediate, else 0 |

  To run an xt, the kernel reads only its cells 8 and 16. (`t.fs` relies on
  this: it makes xts of its own whose cells 0 and 24 are something else.)
  Programs may read and write all four cells; `t.fs` copies code and body
  cells from one word to another and reads the code cell of a colon
  definition.
* A **thread** (the body of a colon definition) is a list of xts, run one
  after the other until `exit`. `0branch` is followed in the thread by the
  address to branch to.
* The **return stack** holds, for every colon definition being run, the
  address of the next cell of the thread that called it. `>r` and `r>` move
  a cell between it and the data stack, so a word can read and change its
  return address (`t.fs` defines `lit` and `branch` like this).

## The source and the outer interpreter

* The source is FILE, followed by zero bytes. A **name** is a run of bytes
  greater than 32 (space); bytes from 1 to 32 separate names, and a 0 byte
  ends the source. After a name, `src` (below) points just after the byte
  that ended it.
* The hash of a name, starting from h = 0, is h = h * 0x100000001b3 + c for
  each byte c, modulo 2^64. Two names with the same hash are the same word.
  A kernel can keep at least 65536 words.
* The outer interpreter reads a name. If no word has it yet:
  * if the name is a decimal number (only the digits 0-9), it becomes a word
    that pushes the number modulo 2^64 (so `18446744073709551615` is -1);
  * otherwise seed0 exits with status 111.

  It then compiles the word (appends its xt at `here` and adds 8 to `here`)
  if `state` is greater than the word's flag, else it runs the word.
* At the end of the source, seed0 exits with the top of the data stack as
  its status.

## The variables

`vars` pushes the address V of the kernel's variables:

| address | name | |
|---|---|---|
| V + 0 | here | where the next cell is compiled; definitions grow upwards from it, with at least 3 MiB of space |
| V + 8 | state | 0 while interpreting, 10 while compiling |
| V + 16 | latest | the word that `:` defined last |
| V + 24 | src | the address of the next byte of the source; programs may change it |
| V + 32 .. V + 63 | | free for programs (`t.fs` uses V + 32 and V + 40 for `dup` and `swap`) |
| V + 64 .. V + 127 | | the kernel's own |

## The words of the kernel

Stack effects are written ( before -- after ), top of the stack on the
right.

| word | effect | |
|---|---|---|
| `drop` | ( a -- ) | |
| `0branch` | ( f -- ) | branch to the address in the next cell of the thread if f is 0, else skip that cell |
| `@` `!` | ( a -- n ) ( n a -- ) | load, store a cell |
| `c@` `c!` | ( a -- c ) ( c a -- ) | load (0 to 255), store the low byte |
| `+` `*` | ( a b -- a+b ) ( a b -- a*b ) | modulo 2^64 |
| `/` | ( a b -- a/b ) | signed, rounding towards 0; dividing by 0, or -2^63 by -1, is not allowed |
| `and` | ( a b -- a&b ) | |
| `<` | ( a b -- f ) | signed; f is 1 or 0 |
| `>r` `r>` | ( a -- ) ( -- a ) | to and from the return stack |
| `sys` | ( n a b c -- r ) | host function n with the arguments a, b, c (see `VM.md`): 0 exit, 1 read, 2 write, 3 open, 4 close, 5 alloc |
| `vars` | ( -- V ) | the variables |
| `:` | ( -- ) | reads the next name and makes it a colon definition whose thread starts at `here`; sets `latest` and `state` = 10. If the name is already a word, that word is changed, so earlier uses of it run the new definition |
| `exit` | ( -- ) | returns from the colon definition |
| `;` | ( -- ) | immediate: compiles `exit` and sets `state` = 0 |

At the start, the data stack holds one cell: argv, the address of a list of
the addresses of 0-terminated arguments, ending with 0. argv[0] is FILE, so
for `seed0 t.fs PROGRAM.c`, argv[1] is `PROGRAM.c`. The data stack has room
for at least 4 MiB, and the return stack for at least 512 KiB.

There is no `execute`, `dup`, `swap`, `if` or comment in the kernel; `t.fs`
defines them in its first lines, before it can use comments.
