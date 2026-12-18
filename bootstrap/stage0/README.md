# stage0: seed0, the hand-written code

seed0 is the only hand-written machine code of the bootstrap. It has two
parts, kept in separate files so that each can be shared:

* the **loader**, which depends on the operating system and the CPU: the
  executable's header, reading FILE, running an image, and the six host
  functions. `macos-arm64/loader.s` (71 instructions).
* a **kernel**, which depends only on the CPU: it runs a FILE that is not an
  image. There are two, and either one bootstraps everything:
  * `arm64/forth.s` (136 instructions and 77 bytes of names): a Forth
    (`stage1/FORTH.md`). T programs are run as `seed0 stage1/t.fs PROGRAM.c`:
    `t.fs`, which is the same on every CPU, compiles T to threaded code.
    This is the default.
  * `arm64/t.s` (277 instructions and 121 bytes of data): a T interpreter.
    T programs are run as `seed0 PROGRAM.c`.

So seed0 is 207 instructions with the Forth kernel, or 348 with the T
kernel. `bootstrap.sh` builds it from the hex files, which list every byte
with its assembly; `KERNEL=t` selects the T kernel:

    sed 's/[#;].*//' macos-arm64/loader.hex arm64/forth.hex | xxd -r -p | dd bs=16384 conv=sync > seed0
    sed 's/[#;].*//' macos-arm64/forth-sig.hex | xxd -r -p >> seed0

(macOS needs a code signature, `forth-sig.hex` or `t-sig.hex`, whose page
hashes depend on the whole file.) `dev/check_with_clang.sh` checks that both
kernels give byte-identical results.

## The loader and the kernel

The kernel follows the loader directly and uses nothing of it but its first
byte: the loader enters a kernel the same way it enters an image. On
aarch64, both are entered with

| register | |
|---|---|
| x0 | argc - 1 |
| x1 | &argv[1]: the arguments from FILE on (argv[0] is FILE), ending with 0 |
| x2 | the host function table: function n is at x2 + 4n (see `stage1/VM.md`) |
| x3 | FILE, followed by zero bytes, at the start of 1 GiB of read/write memory that the kernel may use |

and never return: they end by calling host function 0, exit. An image is a
FILE that starts with a `b` instruction (its byte 3 is 0x14); the loader
makes it executable and jumps to it instead of the kernel.

## Other platforms

Everything after seed0 reaches the system only through the host functions,
and images contain no executable format. A new platform therefore needs:

| | per OS + CPU | per CPU | the same everywhere |
|---|---|---|---|
| hand-written | the loader and host functions | the Forth kernel (FORTH.md) | |
| source | | `vm2arm.c` (VM text to machine code), the cc1 backend `cc1_arm64.c` | `t.fs`, `cc_s.c`, `cc0.c`, the rest of cc1, `platform_bootstrap.c` |

Linux on aarch64 would reuse `arm64/forth.hex` unchanged with a Linux
loader. On x86_64 the kernels and the code generators are new, and the same
`cc0.vm` must come out of `cc_s` on every platform.
