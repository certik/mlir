# Bootstrapping tinyc on macOS arm64 and Linux x86_64

This directory builds tinyc, a complete C compiler that compiles itself, from
a small hand-checkable seed (16 KiB Mach-O on macOS arm64, 4 KiB ELF on Linux
x86_64). The build is in the spirit of
[bootstrappable.org](https://bootstrappable.org) and
[bcompiler](https://github.com/certik/bcompiler). It needs no C compiler, no
root and no packages, only base system tools (`sh`, `sed`, `xxd`, `dd`, `cmp`,
`bash`):

    sh bootstrap/bootstrap.sh          # or: pixi run -e macos bootstrap_macos / pixi run -e linux bootstrap_linux
    KERNEL=t sh bootstrap/bootstrap.sh # use the direct T kernel instead of Forth + t.fs

The whole chain runs in about a minute. Its last step checks that tinyc
reproduces itself bit for bit. It also checks that the result is identical to
the tinyc that `pixi run selfhost_tinyc_macho_llvm_stage2` builds from clang
(diverse double compiling).

## The chain

| step | input (in this directory) | built by | output | check |
|---|---|---|---|---|
| 0 | `stage0/macos-arm64/loader.hex` + `stage0/arm64/forth.hex` + `forth-sig.hex` (207 instructions) | `sed`, `xxd`, `dd` | `seed0`, 16 KiB Mach-O: runs images and Forth | the kernel verifies the signature's page hashes |
| 1 | `stage1/cc0.c` (1.5k lines of L0) | cc_s (`stage1/cc_s.c`, 920 lines of T, run by `t.fs` on seed0) | `cc0.vm`, VM text | |
| 2 | `cc0.vm` | vm2arm (`stage1/vm2arm.c`, 470 lines of T, run by `t.fs` on seed0) | `cc0`, the C0 compiler, native | `tests/c0_features.c` |
| 3 | `stage2/cc1_*.c` (6.5k lines of C0) | cc0, then vm2arm | `cc1a`, native | |
| 4 | `stage2/cc1_*.c` | cc1a | `cc1`, 258 KB native | `tests/cc1_basic.c`; cc1 compiles itself to a fixpoint |
| 5 | tinyc + corec, about 100k lines of C | cc1 | `tinyc0`, a flat image run by seed0 | |
| 6 | tinyc + corec | tinyc0 | `tinyc1`, Mach-O | |
| 7 | tinyc + corec | tinyc1 | `tinyc2`, Mach-O | `tinyc1 == tinyc2`, and equal to the clang-bootstrapped tinyc |

seed0 is the only hand-written machine code; after it come `t.fs` (170
lines of Forth) and C source: there is no generated code in this directory.
Each step is a small increase in what the language can express:

* **seed0** is the only real Mach-O file, the only code that knows about
  macOS, and the only hand-written machine code. macOS on Apple silicon
  only runs binaries that are signed and loaded through dyld. seed0
  therefore has the minimal set of load commands dyld accepts, plus an
  ad-hoc signature that is only a list of SHA-256 page hashes. Its code has
  two parts (`stage0/README.md`): the **loader** (`stage0/macos-arm64/
  loader.s`, 71 instructions, the only part that depends on macOS) and a
  **kernel** (only depends on the CPU). The loader reads the file named by
  `argv[1]` into memory. Then:
  * If the file starts with a `b` instruction, it is a flat,
    position-independent aarch64 **image**: the loader marks the memory
    executable and jumps to it, passing the remaining arguments and a
    table of six **host functions**: exit, read, write, open, close and
    alloc. Every later stage is such an image, run as `seed0 IMAGE
    args...`, that reaches the system only through these six functions. So
    no later stage deals with Mach-O, code signing or system calls.
  * Otherwise it runs the kernel, which is entered the same way. The
    kernel (`stage0/arm64/forth.s`, 136 instructions) is a small Forth
    (`stage1/FORTH.md`): 18 words, numbers, and an outer interpreter. It
    knows nothing about T or C.
* **t.fs** (`stage1/t.fs`, 170 lines of Forth) first defines the Forth it
  needs (`dup`, `if`, comments and so on), then compiles a **T program** to
  threaded code and runs it: `seed0 t.fs PROGRAM.c`. T (`stage1/T.md`) is
  the smallest C subset that is still comfortable to write a compiler in:
  every value is a `long`, there are functions, globals, locals,
  `if`/`else`/`while` (with `{ }` bodies) and `return`, the binary
  operators `+ - * / & | < ==` (without precedence), numbers, characters
  and strings, and the built in functions `ld`, `st`, `ldb`, `stb`
  (memory), `S` (a string as a number) and `sys` (the host functions). A T
  program is also a C program: with `stage1/t.h` it builds with clang.
  `stage1/tint.c` is a T interpreter in C, which also checks the rules that
  the T kernel relies on without checking them.
* **The T kernel** (`stage0/arm64/t.s`, 277 instructions) is the
  alternative to Forth and `t.fs`: it interprets T directly (`KERNEL=t sh
  bootstrap.sh`, then `seed0 PROGRAM.c`). It splits the program into tokens
  and runs it from the tokens, knowing names only by a hash. It makes seed0
  bigger (348 instructions) but needs no other language. Both kernels give
  byte-identical results, which `dev/check_with_clang.sh` checks.
* **cc_s** compiles L0, a small subset of C (long, char, pointers, enums,
  if/while/return, the usual operators with precedence), to VM text: a
  c4-style stack machine with 31 operations (`stage1/VM.md`). It is written
  in T. Its output lists every source line as a comment followed by its VM
  code.
* **vm2arm** translates VM text to an aarch64 image: every VM operation
  becomes a fixed sequence of instructions, and vm2arm resolves the labels
  itself. It is written in T. No VM interpreter or assembler is needed, and
  on another architecture only vm2arm changes.
* **cc0** compiles C0 to VM text. C0 is the subset cc1 is written in: it
  adds structs, arrays, `for`, `do`, `break`, `continue`, `++`, `--`,
  compound assignments, `?:`, block-scoped declarations with initializers
  and hexadecimal numbers. It has no floats, unions, switch, function
  pointers, typedefs or initialized globals. cc0 is written in L0, so cc_s
  compiles it, and vm2arm turns it into a native program.
* **cc1** is a C11 compiler written in C0. It is enough for tinyc, corec and
  corec-stdlib, and it is its own assembler and linker. Its code generator
  (`cc1_gen.c`) emits a stack-machine IR whose core is the VM's op set, and a
  backend (`cc1_arm64.c`) expands the IR into aarch64 code. Another target
  needs only another backend. cc0 compiles cc1 to `cc1.vm`, vm2arm makes it
  native (`cc1a`), and cc1a compiles cc1 again with cc1's own code
  generator.
* **tinyc0** is all of tinyc compiled by cc1. It is linked with
  `platform_bootstrap.c`, a corec platform layer on top of the six host
  functions. tinyc0 then runs the existing
  `examples/tinyc/selfhost_tinyc_macho_llvm.sh` to produce an ordinary signed
  Mach-O tinyc.

## What is compiled and what is interpreted

Every program in the chain is a flat aarch64 image that seed0 loads and
runs, except three: `t.fs`, `cc_s.c` and `vm2arm.c` are never turned into
machine code. seed0's Forth runs `t.fs`, which compiles the T program to
threaded code (lists of Forth words) every time it is used, and runs it.
Nothing interprets VM text: vm2arm translates it into machine code.

```
t.fs runs cc_s.c:     cc0.c     → cc0.vm     (L0 source → VM text)
t.fs runs vm2arm.c:   cc0.vm    → cc0        (VM text → native C0 compiler)
cc0:                  cc1_*.c   → cc1.vm
t.fs runs vm2arm.c:   cc1.vm    → cc1a       (native cc1; each VM operation expanded)
cc1a:                 cc1_*.c   → cc1        (cc1 rebuilt with its own aarch64 backend)
cc1:                  cc1_*.c   → cc1b       check: cc1b == cc1
cc1:                  tinyc     → tinyc0 → tinyc1 → tinyc2
```

| program | how it is built | what it does |
|---|---|---|
| seed0 | hand-written hex (`sed`, `xxd`, `dd`) | runs images; **interprets** Forth |
| t.fs | none: Forth source, **interpreted** by seed0 | compiles T to threaded code and runs it |
| cc_s | none: T source, compiled by t.fs each time | compiles L0 to VM text |
| vm2arm | none: T source, compiled by t.fs each time | translates VM text to an aarch64 image |
| cc0 | cc_s, then vm2arm | native; compiles C0 to VM text |
| cc1a | cc0, then vm2arm | native; the full C compiler, which emits aarch64 directly |
| cc1 | cc1a | native; the same compiler, now compiled by itself |
| tinyc0, tinyc1, tinyc2 | cc1, tinyc0, tinyc1 | native C compilers |

cc0 is a compiler, but it emits VM text, so its output always goes through
vm2arm. cc1a and cc1 are the same compiler built in two ways: by
cc0 and vm2arm (simple code), and by cc1's own backend. Since both
generate the same code, cc1 compiling itself gives cc1 again.

## What you have to trust

You have to trust the macOS kernel, dyld, `/bin/sh`, `sed`, `xxd` and `dd`.
`bash`, `cat`, `cmp`, `cp` and `mkdir` are only used for plumbing. No byte
enters the chain without its explanation next to it:

* `loader.hex` describes every header field, and `loader.hex` and
  `forth.hex` list every instruction with its offset and assembly; a
  branch also shows the offset it goes to. The signature's page hashes can
  be recomputed with the `head -c ... | tail -c 4096 | shasum -a 256`
  commands written next to them.
* Everything else is source code: t.fs, cc_s, vm2arm, cc0, cc1 and tinyc.
  `dev/check_with_clang.sh` checks that clang builds of them, and the
  reference interpreter `tint.c`, produce byte-identical results at every
  step.

## The image format and calling conventions

* seed0 maps the image read-write, then changes it to read-execute, and jumps
  to offset 0. x0 holds argc and x1 holds argv (both without seed0's own
  entry; x3 holds the image itself). x2 holds the host function table: function n is at x2 + 4n, takes
  x0..x2, returns x0 (negative on error) and changes only x0..x5, x16, x30
  and the flags.
* VM programs are described in `stage1/VM.md`. vm2arm keeps the VM's `a`
  in x0, its stack pointer in x26 (8-byte slots), `bp` in x29, the host
  table in x27 and the data (moved out of the read-only code) at x28.
* cc1 images start with `b start` followed by a 48-byte header. The header
  gives the data size, the initial data's offset and length, and the
  relocation table's offset and count. The startup code allocates the data,
  copies in the initial data, and applies the relocations. Each relocation is
  `offset*2 + is_code`: add the image or data base to the 64-bit word at that
  data offset. It keeps the host table in the first data word, allocates a
  1 GiB stack and calls `main(argc, argv, 0)`. Code reaches data through x28
  plus a 32-bit offset, and reaches functions through `adrp`/`add` or `bl`.
  Arguments sit in 16-byte stack slots with the first argument at the lowest
  address, and results come back in x0 (floating-point values as raw bits).
  A struct result is written through a hidden pointer argument, and a
  `va_list` is a pointer to the next slot. Programs compiled by cc1 never
  call foreign code, so a private convention is fine.

## What we learned about macOS 15 on arm64

The following was established by experiment (`dev/mkseed.py` produces
`seed0`):

* An unsigned arm64 binary is killed with SIGKILL. An ad-hoc signature (a
  CodeDirectory with page hashes, and no certificate) is enough.
* Static binaries (`LC_UNIXTHREAD`) are killed. The binary must use
  `LC_LOAD_DYLINKER`, `LC_MAIN` and `LC_LOAD_DYLIB` (libSystem), be PIE, and
  have a 4 GiB `__PAGEZERO`. It also needs (possibly empty) `LC_SYMTAB` and
  `LC_DYSYMTAB`, or dyld crashes. `LC_BUILD_VERSION` is not required.
  Segments must be aligned to 16 KiB in the file, so the smallest binary
  that works is 16 KiB plus the signature.
* A normal process (not hardened) may map memory RW, write code into it,
  change it to RX with `mprotect` and run it. No `MAP_JIT` or entitlement is
  needed. RWX mappings are refused.
* System calls are `svc #0x80`, with the number in x16. The carry flag is set
  on error, with the errno in x0. **The kernel can overwrite x1**, which holds
  a second return value, so reload x1 after a system call.
* `codesign -s -` on such a hand-made binary produced a file that crashed.
  seed0 therefore carries its own precomputed signature.

## Files

    bootstrap.sh                   the whole chain
    stage0/README.md               how seed0 is put together, and what other platforms need
    stage0/macos-arm64/loader.hex  Mach-O header + loader + host functions (generated by dev/mkseed.py from loader.s)
    stage0/macos-arm64/loader.s    assembly source of the macOS arm64 loader
    stage0/arm64/forth.hex, forth.s    the aarch64 Forth kernel (hex generated from the assembly)
    stage0/arm64/t.hex, t.s        the aarch64 T kernel, the alternative (KERNEL=t)
    stage0/macos-arm64/forth-sig.hex, t-sig.hex   the ad-hoc code signature of seed0 with each kernel
    stage0/linux-x86_64/loader.hex ELF64 header + loader + host functions (generated by dev/mkseed.py from loader.s)
    stage0/linux-x86_64/loader.s   assembly source of the Linux x86_64 loader
    stage0/x86_64/forth.hex, forth.s   the x86_64 Forth kernel (hex generated from the assembly)
    stage0/x86_64/t.hex, t.s       the x86_64 T kernel, the alternative (KERNEL=t)
    stage1/FORTH.md                the Forth that every Forth kernel implements
    stage1/t.fs                    T to threaded code, in Forth
    stage1/T.md                    T, the language of cc_s and vm2*
    stage1/t.h                     builds a T program with an ordinary C compiler (dev only)
    stage1/tint.c                  a T interpreter in standard C, like the T kernel, that checks T's rules (dev only)
    stage1/cc_s.c                  the L0 compiler, written in T
    stage1/vm2arm.c                VM text -> aarch64 image, written in T
    stage1/vm2x64.c                VM text -> x86_64 image, written in T
    stage1/VM.md                   the VM, its text format and the host functions
    stage1/cc0.c                   the C0 compiler, written in L0
    stage1/host_libc.c             the host functions on libc, to build cc0 and cc1 with clang (dev only)
    stage2/cc1_*.c                 the C compiler, written in C0 (concatenated in the order of bootstrap.sh; arm64 or x64 backend)
    stage2/cc1_proto.c             generated prototypes (dev/mkproto.py)
    platform_bootstrap.c           corec platform layer on the host functions, used by tinyc0
    tests/                         C0 and cc1 tests
    dev/                           development aids that need python3/clang; not used by bootstrap.sh

cc1's design (tokenizer, preprocessor with hide sets, recursive descent
parser producing a typed AST, stack-machine code generator) closely follows
Rui Ueyama's [chibicc](https://github.com/rui314/chibicc). cc1 is rewritten in
C0, generates aarch64 code directly, and adds what tinyc needs: `__VA_OPT__`,
GNU `, ## __VA_ARGS__`, `_Generic`, designated and brace-elided initializers,
anonymous members, flexible arrays, and float and double arithmetic with
correctly rounded literal conversion (big-integer arithmetic, since C0 has no
floating point). cc_s and the VM follow Robert Swierczek's
[c4](https://github.com/rswier/c4).

## Development workflow

* After changing `cc1_*.c`, run `python3 dev/mkproto.py` (it regenerates
  `cc1_proto.c`) and `dev/build_cc1_host.sh` for a fast clang build.
* After changing a T program (`cc_s.c`, `vm2arm.c`), build it with clang
  (`clang -fwrapv stage1/cc_s.c`) to test it, then run `bootstrap.sh`.
* After changing `loader.s`, `forth.s` or `t.s`, run `dev/mkseed.py`;
  `dev/asmlisting.py FILE.s | dev/hexcount.py /dev/stdin` counts its
  instructions and data.
* `sh dev/check_with_clang.sh` (after `bootstrap.sh`) checks that both
  kernels, and clang-built tint, cc_s, vm2arm, cc0 and cc1, produce
  byte-identical results.

## Possible next steps

* Shrink the Forth kernel further, or add operator precedence to T (in
  `t.fs`) so that the T programs need fewer parentheses.
* Our own `sed`/`xxd` replacements so that only seed0 and the shell come
  from the system, on every platform (including Windows).
* Linux (x86_64 and aarch64) and Windows: write a loader for the OS, and
  for x86_64 a Forth kernel, a vm2x64 and a cc1 backend. `t.fs`, cc_s, cc0,
  the rest of cc1 and `platform_bootstrap.c` stay the same (see
  `stage0/README.md`).
