# The bootstrap VM

A small stack machine, in the spirit of Robert Swierczek's
[c4](https://github.com/rswier/c4). It exists so that the first compilers of
the bootstrap can be written in C and still run before any C compiler has
been built: `cc_s` and `cc0` are compiled to VM programs, and every platform
only needs its own copy of the VM (about 300 instructions of assembly; for
arm64 see `stage0/arm64/vm.s`).

`vm.c` implements the same machine in standard C. It is used for development
and cross-checking only; the bootstrap itself runs `vm.s`.

## The machine

Words are 64 bits. Memory is byte addressed and little endian. The machine
has four registers:

| register | meaning |
|----------|---------|
| `a`      | the accumulator: every operation that computes something leaves the result here |
| `sp`     | the stack pointer; the stack grows down and `push x` means `sp -= 8; [sp] = x` |
| `bp`     | the frame pointer |
| `pc`     | the address of the next word of the program |

A program is a sequence of 8-byte words: operations, and operands right
after the operations that take one (written `n` or `l` below). There are 31
operations:

| op      | effect |
|---------|--------|
| `LEA n` | `a = bp + n` |
| `IMM n` | `a = n` |
| `JMP l` | `pc = l` |
| `JSR l` | `push(address of the next operation); pc = l` |
| `BZ l`  | `if a == 0: pc = l` |
| `BNZ l` | `if a != 0: pc = l` |
| `ENT n` | `push(bp); bp = sp; sp = sp - n` |
| `ADJ n` | `sp = sp + n` |
| `LEV`   | `sp = bp; bp = pop(); pc = pop()` |
| `LI`    | `a = the word at a` |
| `LC`    | `a = the byte at a, sign extended` |
| `SI`    | `store the word a at pop()` |
| `SC`    | `store the low byte of a at pop(); a = that byte, sign extended` |
| `PSH`   | `push(a)` |
| `OR` `XOR` `AND` | `a = pop() OP a` (bitwise) |
| `EQ` `NE` `LT` `GT` `LE` `GE` | `a = pop() OP a ? 1 : 0` (signed) |
| `SHL` `SHR` | `a = pop() << (a & 63)`, `a = pop() >> (a & 63)` (arithmetic) |
| `ADD` `SUB` `MUL` | `a = pop() OP a` (wrapping) |
| `DIV` `MOD` | `a = pop() / a`, `a = pop() % a` (signed, rounding toward zero; `a == 0` is undefined) |
| `SYS n` | `z = pop(); y = pop(); x = pop(); a = host function n (x, y, z)` |

There is no `halt`: a program ends by calling host function 0.

### Calls

The compilers use the c4 convention. The caller pushes the arguments from
left to right, does `JSR f` and then `ADJ 8 * (number of arguments)`. The
function starts with `ENT size of locals` and returns with `LEV`; the result
is in `a`. Inside a function with `n` parameters, parameter `i` (counting
from 0) is at `bp + 16 + 8 * (n - 1 - i)` and the locals are below `bp`.

### Start

The VM assembles the program at some address and pushes `argc` and then
`argv` of the program (its own `argv[0]` is the name of the `.vm` file; the
list ends with a 0 pointer), then starts at the first word of the program.
Every compiler output starts with

    JSR @1 PSH IMM 0 PSH PSH SYS 0

that is, `exit(main(argc, argv))`; label 1 is `main`.

## Host functions

The host functions are the only way out of the machine. They are the same
six functions that seed0 gives to every image (see
`stage0/macos-arm64/seed0.s`), so on a new operating system only seed0
changes. Calls always pass three arguments; unused ones are 0. Errors are
negative results.

| n | function | |
|---|----------|-|
| 0 | `exit(code)`         | does not return |
| 1 | `read(fd, buf, n)`   | bytes read, 0 at the end of the file |
| 2 | `write(fd, buf, n)`  | bytes written |
| 3 | `open(path, mode)`   | a file descriptor; mode 0: read, 1: write (create or truncate, permissions 0644) |
| 4 | `close(fd)`          | |
| 5 | `alloc(n)`           | the address of `n` zero bytes of new memory, or 0 |

A C program declares them as

    long host_exit(long code);
    long host_read(long fd, char *buf, long n);
    long host_write(long fd, char *buf, long n);
    long host_open(char *path, long mode);
    long host_close(long fd);
    char *host_alloc(long n);

`cc_s`, `cc0` and `cc1` compile calls to them into `SYS n` (on the VM) or a
call through seed0's table (native code), and `host_libc.c` implements them
for an ordinary C compiler.

## The text format

The VM reads its program as text, so that compiler output can be read and
checked by people (compare c4's `-s` listings). Tokens are separated by
white space (any byte up to and including the space character):

| token      | meaning |
|------------|---------|
| `# ...`    | a comment, up to the end of the line |
| `:N`       | defines label `N` (`0 <= N < 2^20`) as the current address |
| `@N`       | the 8-byte word: the address of label `N` (labels may be used before they are defined) |
| `N`, `-N`  | the 8-byte word: decimal number `N` |
| `'N`       | one byte: decimal number `N` |
| `"text"`   | the bytes of `text` (no escapes; `text` cannot contain `"`) |
| `LEA` ...  | the 8-byte word of an operation (its value is private to the VM) |

The compilers keep words 8-byte aligned: a string is padded with `'0`
bytes. Example: `cc_s` compiles

    long host_write(long fd, char *buf, long n);
    long sq(long x) { return x * x; }
    int main(int argc, char **argv) { host_write(1, "hello\n", 6); return sq(3); }

into (the source lines are copied as comments)

    JSR @1 PSH IMM 0 PSH PSH SYS 0
    # long sq(long x) { return x * x; }
    :2 ENT 0 LEA 16 LI PSH LEA 16 LI MUL LEV LEV
    # int main(int argc, char **argv) { host_write(1, "hello\n", 6); return sq(3); }
    :1 ENT 0 IMM 1 PSH JMP @4 :3 "hello" '10 '0 '0 :4 IMM @3 PSH IMM 6 PSH SYS 2
    IMM 3 PSH JSR @2 ADJ 8 LEV LEV

which prints `hello` and exits with status 9. A string literal is placed in
the code, behind a jump.

## Programs

| file | what |
|------|------|
| `cc_s.c` | the seed compiler: L0 (a small C subset, see the file) to VM text. Written in L0. |
| `cc_s.vm` | `cc_s.c` compiled by itself: the only compiler that is not built from source during the bootstrap. Check: `vm cc_s.vm < cc_s.c` gives `cc_s.vm` again. |
| `cc0.c` | C0 (the subset `cc1` is written in, see the file) to VM text. Written in L0. |
| `vm.c` | the reference VM, in standard C |
| `host_libc.c` | the host functions on top of libc, to build these programs with an ordinary C compiler |
