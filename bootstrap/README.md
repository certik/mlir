# Bootstrapping tinyc on macOS arm64

This directory builds tinyc, a complete C compiler that compiles itself, from
a 16 KiB hand-checkable Mach-O seed. The build is in the spirit of
[bootstrappable.org](https://bootstrappable.org) and
[bcompiler](https://github.com/certik/bcompiler). It needs no C compiler, no
root and no packages, only tools that ship with macOS:

    sh bootstrap/bootstrap.sh          # or: pixi run -e macos bootstrap_macos

The whole chain runs in about a minute. Its last step checks that tinyc
reproduces itself bit for bit. It also checks that the result is identical to
the tinyc that `pixi run selfhost_tinyc_macho_llvm_stage2` builds from clang
(diverse double compiling).

## The chain

| step | input (in this directory) | built by | output | check |
|---|---|---|---|---|
| 0 | `stage0/macos-arm64/seed0.hex` + `seed0-sig.hex` (241 lines) | `sed`, `xxd`, `dd` | `seed0`, 16 KiB Mach-O | the kernel verifies the signature's page hashes |
| 1 | `stage0/arm64/hex0.hex0` (45 instructions) | `xxd` | `hex0`, 180 bytes | hex0 reproduces itself |
| 2 | `stage0/arm64/hex1.hex0` (123 instructions) | hex0 | `hex1`, 492 bytes | hex1 reproduces hex0 |
| 3 | `stage0/arm64/tint.hex1` (463 instructions) | hex1 | `tint`, the T interpreter, 2 KB | |
| 4 | `stage1/cc0.c` (1.5k lines of L0) | cc_s (`stage1/cc_s.c`, 920 lines of T, run by tint) | `cc0.vm`, VM text | |
| 5 | `cc0.vm` | vm2arm (`stage1/vm2arm.c`, 440 lines of T, run by tint), then hex1 | `cc0`, the C0 compiler, native | `tests/c0_features.c` |
| 6 | `stage2/cc1_*.c` (6.5k lines of C0) | cc0, then vm2arm and hex1 | `cc1a`, native | |
| 7 | `stage2/cc1_*.c` | cc1a | `cc1`, 258 KB native | `tests/cc1_basic.c`; cc1 compiles itself to a fixpoint |
| 8 | tinyc + corec, about 100k lines of C | cc1 | `tinyc0`, a flat image run by seed0 | |
| 9 | tinyc + corec | tinyc0 | `tinyc1`, Mach-O | |
| 10 | tinyc + corec | tinyc1 | `tinyc2`, Mach-O | `tinyc1 == tinyc2`, and equal to the clang-bootstrapped tinyc |

Everything after tint is C source: there is no generated code in this
directory. Each step is a small increase in what the language can express:

* **seed0** is the only real Mach-O file and the only code that knows
  about macOS. macOS on Apple silicon only runs binaries that are signed and
  loaded through dyld. seed0 therefore has the minimal set of load commands
  dyld accepts, plus an ad-hoc signature that is only a list of SHA-256 page
  hashes. Its 76 instructions (`stage0/macos-arm64/seed0.s`) open the file
  named by `argv[1]` and read it into memory. They then mark that memory
  executable and jump to it, passing the remaining arguments and a table of
  six **host functions**: exit, read, write, open, close and alloc. Every
  later stage is a flat, position-independent aarch64 image run as
  `seed0 IMAGE args...` that reaches the system only through these six
  functions. So no later stage deals with Mach-O, code signing or system
  calls, and everything in `stage0/arm64/` works unchanged on any operating
  system with a seed0 for it.
* **hex0** turns hex digits into bytes and skips `#` and `;` comments. The
  listing shows every instruction with its assembly. It is converted once with
  `xxd`, and from then on it builds itself.
* **hex1** adds labels: `:N` defines label N, and `>BN`, `>CN` and `>AN` patch
  the preceding instruction with a `b`/`bl`, `b.cond`/`cbz` or `adr` offset to
  label N. Branches no longer need hand-computed offsets.
* **tint** is the last piece of assembly code. It interprets T
  (`stage1/T.md`), the smallest C subset that is still comfortable to write
  a compiler in: every value is a `long`, there are functions, globals,
  locals, `if`/`while`/`return`, the binary operators `+ - * / & | << >> ==
  != <` (without precedence), numbers, characters and strings, and the
  built in functions `ld`, `st`, `ldb`, `stb` (memory) and `sys` (the host
  functions). tint splits the program into tokens and then runs it from the
  tokens, so it needs no code generation and knows only the 11 instructions
  of the operators. A T program is also a C program: with `stage1/t.h` it
  builds with clang, and `stage1/tint.c` is the same interpreter in C.
* **cc_s** compiles L0, a small subset of C (long, char, pointers, enums,
  if/while/return, the usual operators with precedence), to VM text: a
  c4-style stack machine with 31 operations (`stage1/VM.md`). It is written
  in T. Its output lists every source line as a comment followed by its VM
  code.
* **vm2arm** translates VM text to aarch64 machine code, as hex1 text: every
  VM operation becomes a fixed sequence of instructions. It is written in T.
  No VM interpreter is needed, and on another architecture only vm2arm
  changes.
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
runs, except two: `cc_s.c` and `vm2arm.c` are never turned into machine
code. tint, the only interpreter in the chain, runs them from their source
each time they are used. Nothing interprets VM text: vm2arm translates it
into machine code, and hex1 assembles the result.

```
hex1:                tint.hex1 → tint       (native; interprets T)
tint runs cc_s.c:    cc0.c     → cc0.vm     (L0 source → VM text)
tint runs vm2arm.c:  cc0.vm    → cc0.hex1   (VM text → aarch64 instructions as hex text)
hex1:                cc0.hex1  → cc0        (native C0 compiler)
cc0:                 cc1_*.c   → cc1.vm
tint runs vm2arm.c:  cc1.vm    → cc1a.hex1
hex1:                cc1a.hex1 → cc1a       (native cc1; each VM operation expanded)
cc1a:                cc1_*.c   → cc1        (cc1 rebuilt with its own aarch64 backend)
cc1:                 cc1_*.c   → cc1b       check: cc1b == cc1
cc1:                 tinyc     → tinyc0 → tinyc1 → tinyc2
```

| program | how it is built | what it does |
|---|---|---|
| hex0, hex1 | hand-written hex (`xxd`, then hex0) | assemble hex text into images |
| tint | hex1 assembles `tint.hex1` | **interprets** T |
| cc_s | none: T source, **interpreted** by tint | compiles L0 to VM text |
| vm2arm | none: T source, **interpreted** by tint | translates VM text to aarch64 hex1 text |
| cc0 | cc_s, then vm2arm and hex1 | native; compiles C0 to VM text |
| cc1a | cc0, then vm2arm and hex1 | native; the full C compiler, which emits aarch64 directly |
| cc1 | cc1a | native; the same compiler, now compiled by itself |
| tinyc0, tinyc1, tinyc2 | cc1, tinyc0, tinyc1 | native C compilers |

cc0 is a compiler, but it emits VM text, so its output always goes through
vm2arm and hex1. cc1a and cc1 are the same compiler built in two ways: by
cc0 and vm2arm (simple code), and by cc1's own backend. Since both
generate the same code, cc1 compiling itself gives cc1 again.

## What you have to trust

You have to trust the macOS kernel, dyld, `/bin/sh`, `sed`, `xxd` and `dd`.
`bash`, `cat`, `cmp`, `cp` and `mkdir` are only used for plumbing. No byte
enters the chain without its explanation next to it:

* `seed0.hex` describes every header field, and lists every instruction with
  its assembly. The signature's page hashes can be recomputed with the
  `head -c ... | tail -c 4096 | shasum -a 256` commands written next to them.
* The `.hex0` and `.hex1` files are generated from the `.s` files next to
  them (see `dev/asmlisting.py`). Every line is one instruction and its
  source line. In `tint.hex1`, branch targets are hex1 labels rather than
  offsets.
* Everything else is source code: cc_s, vm2arm, cc0, cc1 and tinyc.
  `dev/check_with_clang.sh` checks that clang builds of them, and the
  reference interpreter `tint.c`, produce byte-identical results at every
  step.

## The image format and calling conventions

* seed0 maps the image read-write, then changes it to read-execute, and jumps
  to offset 0. x0 holds argc and x1 holds argv (both without seed0's own
  entry). x2 holds the host function table: function n is at x2 + 4n, takes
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
    stage0/macos-arm64/seed0.hex   Mach-O header + loader + host functions (generated by dev/mkseed.py from seed0.s)
    stage0/macos-arm64/seed0-sig.hex   its ad-hoc code signature
    stage0/macos-arm64/seed0.s     assembly source of seed0
    stage0/arm64/{hex0,hex1,tint}.s   assembly sources of the OS-independent stage 0 programs
    stage0/arm64/{hex0,hex1}.hex0  their annotated listings (dev/asmlisting.py)
    stage0/arm64/tint.hex1         tint's listing, with hex1 labels (dev/asmlisting.py --hex1)
    stage1/T.md                    T, the language tint runs
    stage1/t.h                     builds a T program with an ordinary C compiler (dev only)
    stage1/tint.c                  tint in standard C (dev only)
    stage1/cc_s.c                  the L0 compiler, written in T
    stage1/vm2arm.c                VM text -> aarch64 hex1 text, written in T
    stage1/VM.md                   the VM, its text format and the host functions
    stage1/cc0.c                   the C0 compiler, written in L0
    stage1/host_libc.c             the host functions on libc, to build cc0 and cc1 with clang (dev only)
    stage2/cc1_*.c                 the C compiler, written in C0 (concatenated in the order of bootstrap.sh)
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
* After changing a `.s` file in stage 0, run `dev/asmlisting.py` (with
  `--hex1` for `tint.s`) or `dev/mkseed.py`; `dev/hexcount.py` counts the
  instructions and data of a listing.
* `sh dev/check_with_clang.sh` (after `bootstrap.sh`) checks that clang-built
  tint, cc_s, vm2arm, cc0 and cc1 produce byte-identical results.

## Possible next steps

* Shrink tint further, and add operator precedence to T (8 instructions)
  so that the T programs need fewer parentheses.
* Our own `sed`/`xxd` replacements so that only seed0 and the shell come
  from the system, on every platform (including Windows).
* Linux (x86_64 and aarch64) and Windows: write a seed0 for the OS (its
  host functions), and for x86_64 a hex0, hex1 and tint, a vm2x64 and a cc1
  backend. cc_s, cc0, the rest of cc1 and `platform_bootstrap.c` stay the
  same.
