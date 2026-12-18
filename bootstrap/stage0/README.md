# stage0: seed0, the hand-written code

seed0 is the only hand-written machine code of the bootstrap. It has two
parts, kept in separate files so that each can be shared:

* the **loader**, which depends on the operating system and the CPU: the
  executable's header, reading FILE, running an image, and the six host
  functions.
  * `macos-arm64/loader.s` (71 instructions, 16 KiB Mach-O + ad-hoc signature)
  * `linux-x86_64/loader.s` (200 bytes, 4 KiB static ELF64, no signature)
* a **kernel**, which depends only on the CPU: it runs a FILE that is not an
  image. There are two per CPU, and either one bootstraps everything:
  * `arm64/forth.s` (133 instructions, 20 bytes of data, 552 bytes total) and
    `x86_64/forth.s` (159 instructions, 20 bytes of data, 567 bytes total): a
    compact 19-word multi-char Forth (`stage1/FORTH.md`, DJB2 hash table +
    decimal numbers, no string table — primitives start as `'a'..'s'`). T
    programs are run as `seed0 stage1/t.fs PROGRAM.c`: `t.fs`, which is the
    same on every CPU, aliases the primitives and compiles T to threaded code.
    This is the default.
  * `arm64/t.s` (277 instructions, 121 bytes of data) and `x86_64/t.s`
    (1141 bytes): a T interpreter. T programs are run as `seed0 PROGRAM.c`.

`bootstrap.sh` builds seed0 from the hex files, which list every byte with
its assembly; `KERNEL=t` selects the T kernel.

On macOS arm64:

    sed 's/[#;].*//' macos-arm64/loader.hex arm64/forth.hex | xxd -r -p | dd bs=16384 conv=sync > seed0
    sed 's/[#;].*//' macos-arm64/forth-sig.hex | xxd -r -p >> seed0

(macOS needs a code signature, `forth-sig.hex` or `t-sig.hex`, whose page
hashes depend on the whole file.)

On Linux x86_64:

    sed 's/[#;].*//' linux-x86_64/loader.hex x86_64/forth.hex | xxd -r -p | dd bs=4096 conv=sync > seed0

`dev/check_with_clang.sh` checks that both kernels give byte-identical results.

## The loader and the kernel

The kernel follows the loader directly and uses nothing of it but its first
byte: the loader enters a kernel the same way it enters an image.

### aarch64

| register | |
|---|---|
| x0 | argc - 1 |
| x1 | &argv[1]: the arguments from FILE on (argv[0] is FILE), ending with 0 |
| x2 | the host function table: function n is at x2 + 4n (see `stage1/VM.md`) |
| x3 | FILE, followed by zero bytes, at the start of 1 GiB of read/write memory that the kernel may use |

An image is a FILE that starts with a `b` instruction (its byte 3 is `0x14`);
the loader makes it executable and jumps to it instead of the kernel. Host
function `n` takes arguments in `x0..x2`, returns `x0` (negative on error),
and clobbers only `x0..x5`, `x16`, `x30` and the flags.

### x86_64

| register | |
|---|---|
| rdi | argc - 1 |
| rsi | &argv[1]: the arguments from FILE on (argv[0] is FILE), ending with 0 |
| rdx | the host function table: function n is at rdx + 2n (see `stage1/VM.md`) |
| rcx | FILE, followed by zero bytes, at the start of 1 GiB of read/write memory that the kernel may use |

An image is a FILE that starts with a `jmp rel32` instruction (its byte 0 is
`0xe9`); the loader makes it executable and jumps to it instead of the kernel.
Host function `n` is a 2-byte `jmp rel8` entry at `rdx + 2n`, takes arguments
in `rdi`, `rsi`, `rdx`, returns `rax` (negative on error), and preserves
`rbx`, `rbp`, `rsp`, `r12..r15`.

Both never return: they end by calling host function 0, `exit`.

## Other platforms

Everything after seed0 reaches the system only through the host functions,
and images contain no executable format. A new platform therefore needs:

| | per OS + CPU | per CPU | the same everywhere |
|---|---|---|---|
| hand-written | the loader and host functions | the Forth kernel (FORTH.md) | |
| source | | `vm2arm.c` / `vm2x64.c` (VM text to machine code), the cc1 backend `cc1_arm64.c` / `cc1_x64.c` | `t.fs`, `cc_s.c`, `cc0.c`, the rest of cc1, `platform_bootstrap.c` |

Linux on aarch64 would reuse `arm64/forth.hex` unchanged with a Linux loader.
Windows on x86_64 can reuse `x86_64/forth.hex`, `vm2x64.c` and `cc1_x64.c`
unchanged with a PE loader. The same `cc0.vm` comes out of `cc_s` on every
platform.
