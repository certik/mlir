# Bootstrapping tinyc on macOS arm64

This directory builds tinyc, a complete C compiler that compiles itself, from
a 16 KiB hand-checkable Mach-O seed. The build is in the spirit of
[bootstrappable.org](https://bootstrappable.org) and
[bcompiler](https://github.com/certik/bcompiler). It needs no C compiler, no
root and no packages, only tools that ship with macOS:

    sh bootstrap/bootstrap.sh          # or: pixi run -e macos bootstrap_macos

The whole chain runs in under a minute. Its last step checks that tinyc
reproduces itself bit for bit. It also checks that the result is identical to
the tinyc that `pixi run selfhost_tinyc_macho_llvm_stage2` builds from clang
(diverse double compiling).

## The chain

| step | input (in this directory) | built by | output | check |
|---|---|---|---|---|
| 0 | `stage0/seed0.hex` + `seed0-sig.hex` (215 lines) | `sed`, `xxd`, `dd` | `seed0`, 16 KiB Mach-O | the kernel verifies the signature's page hashes |
| 1 | `stage0/hex0.hex0` (44 instructions) | `xxd` | `hex0`, 176 bytes | hex0 reproduces itself |
| 2 | `stage0/hex1.hex0` (122 instructions) | hex0 | `hex1`, 488 bytes | hex1 reproduces hex0 |
| 3 | `stage1/cc0.hex1` (listing of cc0) | hex1 | `cc0`, 48 KB | cc0 compiles `cc0.c` into exactly `cc0.hex1` |
| 4 | `stage2/cc1_*.c` (6.3k lines of C0) | cc0 | `cc1`, 206 KB | `tests/cc1_basic.c`; cc1 compiles itself to a fixpoint |
| 5 | tinyc + corec, about 100k lines of C | cc1 | `tinyc0`, a flat image run by seed0 | |
| 6 | tinyc + corec | tinyc0 | `tinyc1`, Mach-O | |
| 7 | tinyc + corec | tinyc1 | `tinyc2`, Mach-O | `tinyc1 == tinyc2`, and equal to the clang-bootstrapped tinyc |

Each step is a small increase in what the language can express:

* **seed0** is the only real Mach-O file. macOS on Apple silicon only runs
  binaries that are signed and loaded through dyld. seed0 therefore has the
  minimal set of load commands dyld accepts, plus an ad-hoc signature that is
  only a list of SHA-256 page hashes. Its 200 bytes of code (`stage0/seed0.s`)
  open the file named by `argv[1]` and read it into memory. They then mark
  that memory executable and jump to it, passing the remaining arguments.
  Every later stage is a flat, position-independent aarch64 image run as
  `seed0 IMAGE args...`, so no later stage has to deal with Mach-O or code
  signing.
* **hex0** turns hex digits into bytes and skips `#` and `;` comments. The
  listing shows every instruction with its assembly. It is converted once with
  `xxd`, and from then on it builds itself.
* **hex1** adds labels: `:N` defines label N, and `>BN`, `>CN` and `>AN` patch
  the preceding instruction with a `b`/`bl`, `b.cond`/`cbz` or `adr` offset to
  label N. Branches no longer need hand-computed offsets.
* **cc0** compiles C0, a small subset of C, to hex1. C0 has long, char,
  pointers, arrays, structs, enums, all the usual operators and statements,
  and a `__syscall` builtin. It has no floats, unions, switch, function
  pointers, typedefs or initialized globals. cc0's output is commented with
  the source line, and every instruction carries its assembly. That is how
  `stage1/cc0.hex1` is written. You can audit that file against `cc0.c`, and
  `cc0.c` (1.4k lines) is valid C.
* **cc1** is a C11 compiler written in C0. It is enough for tinyc, corec and
  corec-stdlib, and it is its own assembler and linker.
* **tinyc0** is all of tinyc compiled by cc1. It is linked with
  `platform_bootstrap.c`, a corec platform layer that makes raw macOS system
  calls, because a flat image cannot call libSystem. tinyc0 then runs the
  existing `examples/tinyc/selfhost_tinyc_macho_llvm.sh` to produce an
  ordinary signed Mach-O tinyc.

## What you have to trust

You have to trust the macOS kernel, dyld, `/bin/sh`, `sed`, `xxd` and `dd`.
`bash`, `cat`, `cmp`, `tr` and `mkdir` are only used for plumbing. No byte
enters the chain without its explanation next to it:

* `seed0.hex` describes every header field, and lists every instruction with
  its assembly. The signature's page hashes can be recomputed with the
  `head -c ... | tail -c 4096 | shasum -a 256` commands written next to them.
* The `.hex0` files are generated from `stage0/*.s` (see `dev/asmlisting.py`).
  Every line is one instruction and its source line.
* `stage1/cc0.hex1` (16.5k lines) is the biggest single step of trust. Every
  C0 source line appears as a comment, followed by the instructions it
  compiles to, each with its assembly. There are two independent checks:
  1. The bootstrapped cc0 recompiles `cc0.c` into exactly this file
     (`bootstrap.sh`).
  2. cc0 built by clang does the same (`dev/check_with_clang.sh`).
* cc1 and tinyc are source code only.

## The image format and calling conventions

* seed0 maps the image read-write, then changes it to read-execute, and jumps
  to offset 0 with x0 = argc and x1 = argv (both without seed0's own entry).
  Images built by cc0 and cc1 mmap their own data and stack.
* cc0's code is a stack machine: x0 is the accumulator,
  `str x0, [sp, #-16]!` is a push, x28 points to the globals and x29 is the
  frame pointer. Arguments are pushed left to right.
* cc1 images start with `b start` followed by a 48-byte header. The header
  gives the data size, the initial data's offset and length, and the
  relocation table's offset and count. The startup code mmaps the data, copies
  in the initial data, and applies the relocations. Each relocation is
  `offset*2 + is_code`: add the image or data base to the 64-bit word at that
  data offset. It then mmaps a 1 GiB stack and calls `main(argc, argv, envp)`.
  Code reaches data through x28 plus a 32-bit offset, and reaches functions
  through `adrp`/`add` or `bl`. Arguments sit in 16-byte stack slots with the
  first argument at the lowest address, and results come back in x0
  (floating-point values as raw bits). A struct result is written through a
  hidden pointer argument, and a `va_list` is a pointer to the next slot.
  Programs compiled by cc1 never call foreign code, so a private convention is
  fine.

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

    bootstrap.sh            the whole chain
    stage0/seed0.hex        Mach-O header + loader code   (generated by dev/mkseed.py from seed0.s)
    stage0/seed0-sig.hex    its ad-hoc code signature
    stage0/{seed0,hex0,hex1}.s   assembly sources of the stage 0 programs
    stage0/{hex0,hex1}.hex0      their annotated listings (dev/asmlisting.py)
    stage1/rt0.c            C0 runtime (system calls, allocator), prepended to every C0 program
    stage1/cc0.c            the C0 compiler, written in C0
    stage1/cc0.hex1         cc0 compiled by itself (verified fixpoint)
    stage1/rt0_host.c       rt0 on top of libc, to build C0 programs with clang (dev only)
    stage2/cc1_*.c          the C compiler, written in C0 (concatenated in the order of bootstrap.sh)
    stage2/cc1_proto.c      generated prototypes (dev/mkproto.py)
    platform_bootstrap.c    corec platform layer on raw macOS system calls, used by tinyc0
    tests/                  C0 and cc1 tests
    dev/                    development aids that need python3/clang; not used by bootstrap.sh

cc1's design (tokenizer, preprocessor with hide sets, recursive descent
parser producing a typed AST, stack-machine code generator) closely follows
Rui Ueyama's [chibicc](https://github.com/rui314/chibicc). cc1 is rewritten in
C0, generates aarch64 code directly, and adds what tinyc needs: `__VA_OPT__`,
GNU `, ## __VA_ARGS__`, `_Generic`, designated and brace-elided initializers,
anonymous members, flexible arrays, float and double arithmetic with
correctly rounded literal conversion (big-integer arithmetic, since C0 has no
floating point), and builtins such as `__builtin_syscall6`.

## Development workflow

* After changing `cc1_*.c`, run `python3 dev/mkproto.py` (it regenerates
  `cc1_proto.c`) and `dev/build_cc1_host.sh` for a fast clang build.
* After changing `cc0.c`, run `sh dev/check_with_clang.sh --update` to
  regenerate `stage1/cc0.hex1`, then run `bootstrap.sh` to confirm the
  fixpoint.
* After changing a `.s` file in stage 0, run `dev/asmlisting.py` or
  `dev/mkseed.py`.
* `sh dev/check_with_clang.sh` (after `bootstrap.sh`) checks that clang-built
  cc0 and cc1 produce byte-identical results.

## Possible next steps

* Replace the `xxd` step for hex0 with a hex0 written in the seed's own
  terms, so only `sed`/`dd` are needed. The seed itself could also be typed in
  with `printf`.
* Split cc0 into smaller steps, as bcompiler and stage0 do (hex2 with named
  labels, then a macro assembler, then C0). A human would then review an
  assembly listing instead of compiler output. This trades size for
  readability, since every step must be audited.
* Port the same chain to Linux (x86_64 and aarch64): only seed0, the system
  call numbers and `platform_bootstrap.c` are OS-specific.
