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
| 0 | `stage0/macos-arm64/seed0.hex` + `seed0-sig.hex` (241 lines) | `sed`, `xxd`, `dd` | `seed0`, 16 KiB Mach-O | the kernel verifies the signature's page hashes |
| 1 | `stage0/arm64/hex0.hex0` (45 instructions) | `xxd` | `hex0`, 180 bytes | hex0 reproduces itself |
| 2 | `stage0/arm64/hex1.hex0` (123 instructions) | hex0 | `hex1`, 492 bytes | hex1 reproduces hex0 |
| 3 | `stage0/arm64/vm.hex1` (290 instructions) | hex1 | `vm`, the bootstrap VM | |
| 4 | `stage1/cc_s.vm` (VM text, 4.4k operations) | (vm) | the L0 compiler | cc_s compiles `cc_s.c` (850 lines of L0) into exactly `cc_s.vm` |
| 5 | `stage1/cc0.c` (1.5k lines of L0) | cc_s | `cc0.vm`, the C0 compiler | `tests/c0_features.c` |
| 6 | `stage2/cc1_*.c` (6.5k lines of C0) | cc0 | `cc1.vm` | |
| 7 | `stage2/cc1_*.c` | cc1.vm | `cc1`, 258 KB native | `tests/cc1_basic.c`; cc1 compiles itself to a fixpoint |
| 8 | tinyc + corec, about 100k lines of C | cc1 | `tinyc0`, a flat image run by seed0 | |
| 9 | tinyc + corec | tinyc0 | `tinyc1`, Mach-O | |
| 10 | tinyc + corec | tinyc1 | `tinyc2`, Mach-O | `tinyc1 == tinyc2`, and equal to the clang-bootstrapped tinyc |

Everything from step 4 on is C source, apart from the 1.5k-line VM
listing `cc_s.vm`, which is checked by recompiling it from its C source.
Each step is a small increase in what the language can express:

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
* **vm** is a c4-style stack machine with 31 operations and the host
  functions (see `stage1/VM.md`). It reads its program as text: operations by
  name, decimal numbers, numeric labels and comments. Compiler output is
  therefore readable as it is, and the VM is the last piece of assembly code.
  It is 290 instructions: an assembler for the text format, and one 32-byte
  handler per operation. `stage1/vm.c` is the same machine in C.
* **cc_s** compiles L0, a small subset of C (long, char, pointers, enums,
  if/while/return, the usual operators), to VM text. It is written in L0 and
  compiled by itself. `stage1/cc_s.vm` is the result: every source line as a
  comment followed by its VM code. You can audit that file against `cc_s.c`,
  and the bootstrap checks that `cc_s.vm` reproduces itself from `cc_s.c`.
* **cc0** compiles C0 to VM text. C0 is the subset cc1 is written in: it
  adds structs, arrays, `for`, `do`, `break`, `continue`, `++`, `--`,
  compound assignments, `?:`, block-scoped declarations with initializers
  and hexadecimal numbers. It has no floats, unions, switch, function
  pointers, typedefs or initialized globals. cc0 is written in L0, so cc_s
  compiles it.
* **cc1** is a C11 compiler written in C0. It is enough for tinyc, corec and
  corec-stdlib, and it is its own assembler and linker. Its code generator
  (`cc1_gen.c`) emits a stack-machine IR whose core is the VM's op set, and a
  backend (`cc1_arm64.c`) expands the IR into aarch64 code. Another target
  needs only another backend. cc0 compiles cc1 to `cc1.vm`, which runs on the
  VM (in 0.1 s) and compiles cc1 again, now to native code.
* **tinyc0** is all of tinyc compiled by cc1. It is linked with
  `platform_bootstrap.c`, a corec platform layer on top of the six host
  functions. tinyc0 then runs the existing
  `examples/tinyc/selfhost_tinyc_macho_llvm.sh` to produce an ordinary signed
  Mach-O tinyc.

## What you have to trust

You have to trust the macOS kernel, dyld, `/bin/sh`, `sed`, `xxd` and `dd`.
`bash`, `cat`, `cmp`, `cp` and `mkdir` are only used for plumbing. No byte
enters the chain without its explanation next to it:

* `seed0.hex` describes every header field, and lists every instruction with
  its assembly. The signature's page hashes can be recomputed with the
  `head -c ... | tail -c 4096 | shasum -a 256` commands written next to them.
* The `.hex0` and `.hex1` files are generated from the `.s` files next to
  them (see `dev/asmlisting.py`). Every line is one instruction and its
  source line. In `vm.hex1`, branch targets are hex1 labels rather than
  offsets.
* `stage1/cc_s.vm` (1.5k lines) is the only compiler output in the chain.
  Every L0 source line appears as a comment, followed by the VM operations
  it compiles to. There are three independent checks:
  1. The bootstrapped cc_s recompiles `cc_s.c` into exactly this file
     (`bootstrap.sh`).
  2. cc_s built by clang does the same (`dev/check_with_clang.sh`).
  3. On the reference VM `vm.c` built by clang, `cc_s.vm` reaches the same
     fixpoint.
* Everything else is source code: cc_s, cc0, cc1 and tinyc. `dev/check_with_clang.sh`
  checks that clang builds of `vm.c`, cc_s, cc0 and cc1 produce
  byte-identical results at every step.

## The image format and calling conventions

* seed0 maps the image read-write, then changes it to read-execute, and jumps
  to offset 0. x0 holds argc and x1 holds argv (both without seed0's own
  entry). x2 holds the host function table: function n is at x2 + 4n, takes
  x0..x2, returns x0 (negative on error) and changes only x0..x5, x16, x30
  and the flags.
* VM programs are described in `stage1/VM.md`.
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
    stage0/arm64/{hex0,hex1,vm}.s  assembly sources of the OS-independent stage 0 programs
    stage0/arm64/{hex0,hex1}.hex0  their annotated listings (dev/asmlisting.py)
    stage0/arm64/vm.hex1           the VM's listing, with hex1 labels (dev/asmlisting.py --hex1)
    stage1/VM.md                   the VM, its text format and the host functions
    stage1/cc_s.c                  the L0 compiler, written in L0
    stage1/cc_s.vm                 cc_s compiled by itself (verified fixpoint)
    stage1/cc0.c                   the C0 compiler, written in L0
    stage1/vm.c                    the VM in standard C (dev only)
    stage1/host_libc.c             the host functions on libc, to build cc_s, cc0 and cc1 with clang (dev only)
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
* After changing `cc_s.c`, run `sh dev/check_with_clang.sh --update` to
  regenerate `stage1/cc_s.vm`, then run `bootstrap.sh` to confirm the
  fixpoint.
* After changing a `.s` file in stage 0, run `dev/asmlisting.py` (with
  `--hex1` for `vm.s`) or `dev/mkseed.py`.
* `sh dev/check_with_clang.sh` (after `bootstrap.sh`) checks that clang-built
  vm, cc_s, cc0 and cc1 produce byte-identical results.

## Possible next steps

* Shrink the hand-checked parts further: fewer instructions in the VM's
  assembler (for example, a simpler text format for the VM, translated
  by a program running on the VM), and a smaller L0 for cc_s.
* Our own `sed`/`xxd` replacements so that only seed0 and the shell come
  from the system, on every platform (including Windows).
* Linux (x86_64 and aarch64) and Windows: write a seed0 for the OS (its
  host functions), and for x86_64 a hex0, hex1 and VM, plus a cc1 backend.
  Everything from cc_s up, and `platform_bootstrap.c`, stays the same.
