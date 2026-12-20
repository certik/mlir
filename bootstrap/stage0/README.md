# stage0: seed0, the hand-written machine code

`seed0` is the only hand-written machine code in the bootstrap. It is split
into two files so OS code and CPU code are cleanly separated:

* the **loader**, which depends on the OS and CPU: the executable header,
  reading `argv[1]` into memory, launching native images, and the six host
  functions (`exit`, `read`, `write`, `open`, `close`, `alloc`):
  * `linux-x86_64/loader.s` (120 B ELF64 header + 200 B code = 320 B)
  * `macos-arm64/loader.s` (768 B Mach-O header/padding + 284 B code = 1,052 B)
  * `windows-x86_64/loader.s` (896 B PE32+ header/imports + 566 B code = 1,462 B)
* the **kernel**, which depends only on the CPU: a tiny stack-based C subset
  compiler (`stage1/FC.md`) that runs when `argv[1]` is source text
  (`stage1/t_cc.c`) rather than a native image:
  * `x86_64/kernel.s` (**564 B** total; Linux `seed0` is 884 B, Windows `seed0.exe` is 2,026 B before 4 KiB padding)
  * `arm64/kernel.s` (**573 B** total; macOS `seed0` is 1,625 B before 16 KiB page padding)

`bootstrap.sh` assembles `seed0` directly from the annotated `.hex` files:

On Linux x86_64:

    sed 's/[#;].*//' linux-x86_64/loader.hex x86_64/kernel.hex | xxd -r -p | dd bs=4096 conv=sync > seed0

On Windows x86_64 (Git Bash / MSYS2):

    sed 's/[#;].*//' windows-x86_64/loader.hex x86_64/kernel.hex | xxd -r -p | dd bs=4096 conv=sync > seed0.exe

On macOS arm64 (which requires an ad-hoc SHA-256 page-hash signature in `sig.hex`):

    sed 's/[#;].*//' macos-arm64/loader.hex arm64/kernel.hex | xxd -r -p | dd bs=16384 conv=sync > seed0
    sed 's/[#;].*//' macos-arm64/sig.hex | xxd -r -p >> seed0

## The loader and the kernel

The kernel immediately follows the loader and is entered with the exact same
register convention as a native image.

### aarch64

| register | |
|---|---|
| `x0` | `argc - 1` |
| `x1` | `&argv[1]`: arguments starting at FILE (`argv[0]` is FILE), NULL-terminated |
| `x2` | host function table: function `n` is at `x2 + 4*n` (see below) |
| `x3` | FILE, followed by zero bytes, at the start of 1 GiB of RW memory |

An image is a FILE starting with an aarch64 `b` instruction (byte 3 is `0x14`);
the loader marks it RX and jumps to it instead of the kernel. Host function `n`
takes arguments in `x0..x2`, returns `x0` (negative on error), and clobbers
only `x0..x5`, `x16`, `x30`, and flags.

### x86_64

| register | |
|---|---|
| `rdi` | `argc - 1` |
| `rsi` | `&argv[1]`: arguments starting at FILE (`argv[0]` is FILE), NULL-terminated |
| `rdx` | host function table: function `n` is at `rdx + 2*n` (see below) |
| `rcx` | FILE, followed by zero bytes, at the start of 1 GiB of RW memory |

An image is a FILE starting with `jmp rel32` (byte 0 is `0xe9`); the loader
marks it RX and jumps to it instead of the kernel. Host function `n` is a
2-byte `jmp rel8` entry at `rdx + 2*n`, takes arguments in `rdi`, `rsi`, `rdx`,
returns `rax` (negative on error), and preserves `rbx`, `rbp`, `rsp`,
`r12..r15`.

Neither images nor the kernel return: both end by calling host function 0 (`exit`).

## Host functions

Calls always pass three arguments (unused ones are 0); errors return negative values.

| `n` | function | semantics |
|---|---|---|
| 0 | `exit(code)` | exit process (does not return) |
| 1 | `read(fd, buf, n)` | bytes read, `0` at EOF |
| 2 | `write(fd, buf, n)` | bytes written |
| 3 | `open(path, mode)` | fd; mode `0`: read, `1`: write (create/truncate, `0644`) |
| 4 | `close(fd)` | close fd |
| 5 | `alloc(n)` | address of `n` zero bytes (exits 111 on failure) |

## Porting to other platforms

Everything after `seed0` reaches the OS only through the six host functions,
and flat images contain no executable format. A new platform needs:

| | per OS + CPU | per CPU | shared everywhere |
|---|---|---|---|
| hand-written | `loader.s` / `loader.hex` | `kernel.s` / `kernel.hex` (`stage1/FC.md`) | |
| C source | | `cc0_<arch>.c`, `cc1_<arch>.c` | `t_cc.c`, `cc0.c`, the rest of `cc1`, `platform_bootstrap.c` |

Linux on aarch64 can reuse `arm64/kernel.hex`, `cc0_arm64.c`, and `cc1_arm64.c`
unchanged with a Linux aarch64 loader. Windows on x86_64 reuses
`x86_64/kernel.hex`, `cc0_x64.c`, and `cc1_x64.c` unchanged with its PE32+ loader.
