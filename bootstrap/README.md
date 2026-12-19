# Bootstrapping tinyc on macOS arm64 and Linux x86_64

This directory builds `tinyc`, a complete self-hosting C compiler, from a
hand-checkable hexadecimal seed (**884 bytes** on Linux x86_64, padded to one
4 KiB page; **1,625 bytes** on macOS arm64, padded to one 16 KiB page plus a
256-byte ad-hoc SHA-256 signature). The build is in the spirit of
[bootstrappable.org](https://bootstrappable.org) and
[bcompiler](https://github.com/certik/bcompiler).

It needs no C compiler, no root and no packages — only base system tools
(`sh`, `sed`, `xxd`, `dd`, `cat`, `cmp`, `chmod`, `mkdir`, and `bash`, `tr`,
`ls`, `uname` for the final self-host script):

    sh bootstrap/bootstrap.sh

The full chain (stage 0 through self-hosted `tinyc1 == tinyc2`) runs in about
1–1.5 minutes (~72 seconds on Linux x86_64; stages 0 through 2 — up to the
self-hosting native C11 compiler `cc1 == cc1b` — take ~0.5 seconds). The final step checks that `tinyc`
reproduces itself bit for bit, and `dev/check_with_clang.sh` verifies that
compiling every C stage directly with `clang` produces byte-identical outputs
at every step (diverse double compiling).

## The chain

| step | input (in this directory) | built by | output | check |
|---|---|---|---|---|
| 0 | `stage0/<os-cpu>/loader.hex` + `stage0/<cpu>/kernel.hex` (+ `sig.hex` on macOS) | `sed`, `xxd`, `dd` | `seed0`: runs flat native images or `stage1/t_cc.c` | exit 111 check; macOS verifies SHA-256 page hashes |
| 1 | `stage2/cc1_*.c` (~6.5k lines per arch; ~7.2k total of C0) | `cc0.c` (1.8k lines of T, run by `seed0` + `stage1/t_cc.c`) | `cc1.vm`, VM text | `tests/c0_features.c`; `clang` twin matches byte for byte |
| 2 | `cc1.vm` | `vm2x64.c` / `vm2arm.c` (~450 lines of T, run by `seed0` + `stage1/t_cc.c`) | `cc1a`, native | `clang` twin matches byte for byte |
| 3 | `stage2/cc1_*.c` | `cc1a` | `cc1`, native C11 compiler | `tests/cc1_basic.c`; `cc1 == cc1b` fixpoint |
| 4 | `tinyc` + `corec` (~100k lines of C) | `cc1` | `tinyc0`, flat image run by `seed0` | |
| 5 | `tinyc` + `corec` | `tinyc0` | `tinyc1`, native ELF / Mach-O | |
| 6 | `tinyc` + `corec` | `tinyc1` | `tinyc2`, native ELF / Mach-O | `tinyc1 == tinyc2` |

`seed0` is the only hand-written machine code in the entire chain. **Every
file after `seed0` is valid C11 source code** (with zero `#ifdef`s in Stage 1)
that compiles and runs with `clang -fwrapv` as well as through the bootstrap
chain. There is no generated binary code in this directory.

## The three compilers and four C subsets

After `seed0`, the bootstrap consists of **three C compilers** (`t_cc`, `cc0`,
`cc1`), plus the small VM-to-native translator (`vm2x64.c` / `vm2arm.c`, ~450
lines of `T`) that turns `cc0`'s VM text into the first native binary `cc1a`:

```
seed0 (564 B) ─[FC]─> t_cc.c (311 L) ─[T]─> cc0.c + vm2* ─[C0]─> cc1 (7.1k L) ─[C11]─> tinyc
```

| compiler | written in | compiles | output |
|---|---|---|---|
| `stage1/t_cc.c` (311 L) | **FC** (Stage 0 stack-based C) | **T** | threaded code in memory (executed directly by `seed0`) |
| `stage1/cc0.c` (~1.6k L) | **T** | **C0** | stack-VM text (`stage1/VM.md`), translated to native `cc1a` by `vm2x64.c` / `vm2arm.c` |
| `stage2/cc1_*.c` (~7.1k L) | **C0** | **C11** | flat native x86_64 / arm64 images (`cc1 == cc1b`, `tinyc0`) |

Each subset adds just enough of C to write the next compiler cleanly:

1. **FC** (`stage1/FC.md` + `stage1/fc.h`) — *what `t_cc.c` is written in, executed by `seed0`*:
   postfix, explicit-stack C (Forth-like execution, valid C11 via `fc.h`, zero
   `#ifdef`s) built on 20 single-letter primitives (`a`..`t`). No local
   variables, infix expressions, structs, arrays, or string literals.
2. **T** (`stage1/T.md` + `stage1/t.h`) — *compiled by `t_cc.c`; what `cc0.c` and `vm2*.c` are written in*:
   infix C functions with parameters, locals, globals, `if`/`else`/`while`, and
   `return`; a single 64-bit `long` type (plus `void`); 8 binary operators
   (`+ - * / & | < ==`) with no precedence (explicit parentheses); memory via
   `ld`/`st`/`ldb`/`stb`, strings via `S("...")`, OS via `sys`. No structs,
   arrays, pointers, `enum`, `break`/`continue`, `switch`, or string escapes.
3. **C0** — *compiled by `cc0.c`; what `cc1` is written in*:
   adds `char`, `int`, `struct`, pointers (`*`, `&`, `->`, `.`, `[]`), 1D
   arrays, `enum`, `sizeof(type)`, casts, hex literals, string/char escapes,
   `break`/`continue`, postfix `++`/`--`, `?:`, full C operator precedence
   (`!=`, `<=`, `>=`, `&&`, `||`, `%`, `<<`, `>>`, `^`, `~`, `!`, unary `-`),
   and block scoping. No preprocessor (`#...` lines are skipped), `unsigned`,
   `float`/`double`, `union`, `typedef`, `switch`, function pointers, struct
   copies, or global initializers.
4. **C11** — *compiled by `cc1`; what `tinyc` + `corec` + `corec-stdlib` (~100k lines) are written in*:
   full C11 preprocessor (`#include`, `#if`, `#define`, variadic macros,
   `__VA_OPT__`, hide sets), `unsigned` / `short` / `float` / `double` /
   `_Bool`, `typedef`, `union`, `switch`/`case`, `for`/`do`, function pointers,
   variadic functions (`va_arg`/`va_copy`), struct value pass/return,
   designated & compound initializers, `_Generic`, weak/inline functions, and
   the GNU extensions used by `corec`/`tinyc`.

Each stage in detail:

* **seed0** (`stage0/`) is the only executable format header, the only OS
  syscall code, and the only hand-written machine code. It has two parts
  (`stage0/README.md`):
  * the **loader** (`stage0/linux-x86_64/loader.s`, 200 B of code + 120 B ELF64
    header; `stage0/macos-arm64/loader.s`, 284 B of code + 768 B Mach-O header),
    which reads `argv[1]` into memory. If the file starts with a native branch
    marker (`jmp rel32` / `0xe9` on x86_64, `b` / byte 3 `0x14` on arm64), it
    is a flat, position-independent **image**: the loader marks it executable
    and jumps to it, passing the remaining arguments and a table of six **host
    functions** (`exit`, `read`, `write`, `open`, `close`, `alloc`). Every
    later stage is such an image, run as `seed0 IMAGE args...`, so no later
    stage deals with ELF, Mach-O, code signing, or system calls.
  * the **kernel** (`stage0/x86_64/kernel.s`, **564 B**; `stage0/arm64/kernel.s`,
    **573 B**), which runs when `argv[1]` is source text rather than a native
    image. It is a tiny stack-based C subset compiler (`stage1/FC.md`): 20
    single-letter primitives (`a`..`t`), a direct-mapped 65536-slot DJB2 hash
    table, decimal numbers, and threaded-code compilation. Its syntax is
    postfix and stack-oriented (similar to Forth in execution model), while
    remaining 100% valid C11 when paired with `stage1/fc.h`.
* **t_cc.c** (`stage1/t_cc.c`, 280 lines of stack-based C) is the first C
  program executed by `seed0` (`seed0 stage1/t_cc.c PROGRAM.c`). It is
  platform-independent, has zero `#ifdef`s, and compiles identically with
  `clang -fwrapv` (via `stage1/fc.h`) and with `seed0`. It compiles a **T**
  program (`stage1/T.md`) to threaded code and runs it. T is a small, readable
  C subset: `long` values, functions, globals, locals, `if`/`else`/`while`,
  `return`, binary operators `+ - * / & | < ==`, literals, and built-ins `ld`,
  `st`, `ldb`, `stb`, `S`, `sys`. Every T program also compiles with `clang`
  using `stage1/t.h`.
* **cc0** (`stage1/cc0.c`, 1.8k lines of T) compiles **C0** (structs, arrays,
  `for`, `do`, `break`, `continue`, `++`, `--`, compound assignments, `?:`,
  block-scoped declarations with initializers, and hex literals) to **VM text**:
  a c4-style stack machine with 31 operations (`stage1/VM.md`).
* **vm2x64 / vm2arm** (`stage1/vm2x64.c`, 433 lines; `stage1/vm2arm.c`, 472
  lines, both written in T) translate VM text directly into a flat x86_64 or
  aarch64 image, expanding each VM operation to a fixed instruction sequence
  and resolving labels in memory. No VM interpreter or assembler is needed.
* **cc1** (`stage2/cc1_*.c`, ~6.5k lines per arch, ~7.2k total of C0) is a C11 compiler with its own
  assembler and linker, capable of compiling `tinyc`, `corec`, and
  `corec-stdlib`. Its code generator (`cc1_gen.c`) emits a stack-machine IR
  and a target backend (`cc1_x64.c` or `cc1_arm64.c`) lowers it directly to
  native machine code. `cc0` compiles `cc1` to `cc1.vm`, `vm2*` turns it into
  native `cc1a`, `cc1a` compiles `cc1` with its own backend to produce `cc1`,
  and `cc1` compiles itself to `cc1b` (`cc1 == cc1b`).
* **tinyc0** is `tinyc` + `corec` compiled by `cc1` and linked with
  `platform_bootstrap.c` (a `corec` platform layer over the six host
  functions). `tinyc0` compiles `tinyc` into a standalone ELF/Mach-O
  executable `tinyc1`, which compiles itself into `tinyc2` (`tinyc1 == tinyc2`).

## What is compiled and what is interpreted

Every program in the chain is a flat native image that `seed0` loads and runs,
except three: `t_cc.c`, `cc0.c`, and `vm2*.c` are compiled to threaded code in
memory by `seed0` / `t_cc.c` and executed directly. Nothing interprets VM text:
`vm2x64` / `vm2arm` translates it straight to native machine code.

```
seed0 + t_cc.c runs cc0.c:    cc1_*.c   -> cc1.vm     (C0 source -> VM text)
seed0 + t_cc.c runs vm2*.c:   cc1.vm    -> cc1a       (VM text -> native cc1)
cc1a:                         cc1_*.c   -> cc1        (cc1 rebuilt with its own backend)
cc1:                          cc1_*.c   -> cc1b       check: cc1b == cc1
cc1:                          tinyc     -> tinyc0 -> tinyc1 -> tinyc2
```

| program | how it is built | what it does |
|---|---|---|
| `seed0` | hand-written hex (`sed`, `xxd`, `dd`) | runs native images; compiles & runs `t_cc.c` |
| `t_cc.c` | compiled to threaded code by `seed0` | compiles T programs to threaded code and runs them |
| `cc0.c` | compiled to threaded code by `t_cc.c` | compiles C0 to VM text |
| `vm2x64.c` / `vm2arm.c` | compiled to threaded code by `t_cc.c` | translates VM text to a native image |
| `cc1a` | `cc0`, then `vm2*` | native; C11 compiler (simple VM expansion) |
| `cc1` | `cc1a` | native; C11 compiler compiled by its own backend |
| `tinyc0`, `tinyc1`, `tinyc2` | `cc1`, `tinyc0`, `tinyc1` | native C compilers |

## What you have to trust

You have to trust the OS kernel (and `dyld` on macOS), `/bin/sh`, `sed`,
`xxd`, and `dd`. `bash`, `cat`, `cmp`, `chmod`, `mkdir`, `tr`, `ls`, and
`uname` are only used for plumbing. Every byte of `seed0` is documented inline:

* `loader.hex` annotates every ELF64 / Mach-O header field, and both
  `loader.hex` and `kernel.hex` list every instruction with its offset,
  assembly, and branch targets. On macOS, `sig.hex` lists the SHA-256 page
  hashes with the `shasum -a 256` commands to verify them.
* Everything after `seed0` is portable C11 source (`t_cc.c`, `cc0.c`,
  `vm2*.c`, `cc1_*.c`, `tinyc`). Running `sh bootstrap/dev/check_with_clang.sh`
  after `bootstrap.sh` compiles every one of those stages with `clang` and
  checks that every intermediate artifact (`cc1.vm`, `cc1a`, `cc1`,
  `tinyc0.bin`) is byte-identical.

## Image format and calling conventions

* `seed0` maps the image read-write, changes it to read-execute, and jumps to
  offset 0 (see `stage0/README.md` for exact entry registers on arm64 and
  x86_64). Host functions are accessed through the table pointer passed in
  `x2` (arm64) or `rdx` (x86_64).
* VM programs are described in `stage1/VM.md`.
* `cc1` images start with a jump to `start` followed by a 48-byte header
  giving data size, initial data offset/length, and relocation table
  offset/count. The startup code allocates data, copies initial data, applies
  relocations, saves the host table in the first data word, allocates a stack,
  and calls `main(argc, argv, 0)`.

## macOS arm64 notes

* Apple silicon kills unsigned binaries (`SIGKILL`); an ad-hoc CodeDirectory
  signature with SHA-256 page hashes (`sig.hex`, no certificate) is sufficient.
* Static binaries (`LC_UNIXTHREAD`) are rejected; `seed0` uses the minimal set
  of load commands `dyld` accepts (`__PAGEZERO`, `__TEXT`, `__LINKEDIT`, empty
  `LC_SYMTAB`/`LC_DYSYMTAB`, `LC_LOAD_DYLINKER`, `LC_MAIN`, `LC_LOAD_DYLIB`
  for `libSystem.B.dylib`, `LC_CODE_SIGNATURE`). Segments are 16 KiB aligned.
* A non-hardened process may `mmap` memory RW, write code, `mprotect` to RX,
  and execute it without `MAP_JIT` or entitlements (RWX is refused).
* Syscalls use `svc #0x80` with the number in `x16`, carry set on error, and
  may clobber `x1`.

## Files

    bootstrap.sh                     the full bootstrap chain
    stage0/README.md                 seed0 layout, calling conventions, porting notes
    stage0/linux-x86_64/loader.hex   ELF64 header + loader + host functions (from loader.s)
    stage0/linux-x86_64/loader.s     Linux x86_64 loader assembly
    stage0/x86_64/kernel.hex         x86_64 stage0 kernel (564 B, from kernel.s)
    stage0/x86_64/kernel.s           x86_64 stage0 kernel assembly
    stage0/macos-arm64/loader.hex    Mach-O header + loader + host functions (from loader.s)
    stage0/macos-arm64/loader.s      macOS arm64 loader assembly
    stage0/macos-arm64/sig.hex       ad-hoc SHA-256 code signature for macOS seed0
    stage0/arm64/kernel.hex          aarch64 stage0 kernel (573 B, from kernel.s)
    stage0/arm64/kernel.s            aarch64 stage0 kernel assembly
    stage1/FC.md                     the stack-based C subset executed by seed0
    stage1/fc.h                      C11 runtime header for t_cc.c (clang verification)
    stage1/t_cc.c                    T compiler written in stack-based C (280 lines)
    stage1/T.md                      T, the language of cc0.c and vm2*.c
    stage1/t.h                       C11 runtime header for T programs (clang verification)
    stage1/cc0.c                     C0 compiler, written in T
    stage1/vm2x64.c                  VM text -> x86_64 image, written in T
    stage1/vm2arm.c                  VM text -> aarch64 image, written in T
    stage1/VM.md                     the VM, its text format, and the host functions
    stage1/host_libc.c               host functions over libc for clang builds of cc1
    stage2/cc1_*.c                   C11 compiler written in C0 (x64 and arm64 backends)
    stage2/cc1_proto.c               generated prototypes (dev/mkproto.py)
    platform_bootstrap.c             corec platform layer over the six host functions
    tests/                           C0 and cc1 tests
    dev/                             development/verification scripts (not used by bootstrap.sh)

`cc1`'s design closely follows Rui Ueyama's
[chibicc](https://github.com/rui314/chibicc), rewritten in C0 with direct
x86_64 and aarch64 backends and the C11 features needed by `tinyc`. `cc0` and
the VM follow Robert Swierczek's [c4](https://github.com/rswier/c4).

## Development workflow

* After changing `cc1_*.c`, run `python3 bootstrap/dev/mkproto.py` (updates
  `cc1_proto.c`) and `bootstrap/dev/build_cc1_host.sh` for a fast clang build.
* After changing `t_cc.c`, `cc0.c`, or `vm2*.c`, test directly with
  `clang -O1 -fwrapv`, then run `sh bootstrap/bootstrap.sh`.
* After changing `loader.s` or `kernel.s`, run `python3 bootstrap/dev/mkseed.py`
  to regenerate the annotated `.hex` files (and `sig.hex` on macOS).
* Run `sh bootstrap/dev/check_with_clang.sh` after `bootstrap.sh` to verify
  that clang-built `t_cc`, `cc0`, `vm2*`, and `cc1` all produce
  byte-identical outputs.
