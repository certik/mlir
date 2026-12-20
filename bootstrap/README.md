# Bootstrapping tinyc

This directory bootstraps `tinyc` (a self-hosting C11 compiler) from a
hand-checkable hexadecimal seed using the
[`bootstrap-c`](https://github.com/certik/bootstrap-c) git submodule:

```sh
sh bootstrap/bootstrap.sh
```

No C compiler, no root, and no packages are required — only base system tools.
The full chain runs in **~4 seconds** on Linux x86_64:

1. **`bootstrap-c` (`BOOTSTRAP_FAST=1`)**: assembles `seed0` from hex
   (`884 B` Linux x86_64, `1,625 B` macOS arm64, `2,026 B` Windows x86_64) and
   bootstraps `seed0 -> t_cc -> cc0 -> cc1a -> cc1` (a native C11 compiler).
   Full fixpoint, test-suite, and clang DDC verification of `seed0`/`cc0`/`cc1`
   are tested directly in `certik/bootstrap-c`.
2. **`tinyc0`**: `cc1` compiles `tinyc` + `corec` + `corec-stdlib` linked with
   `platform_bootstrap.c` (a `corec` platform layer over `seed0`'s six host
   functions) into a flat image run by `seed0`.
3. **`tinyc1 == tinyc2`**: `tinyc0` compiles `tinyc` into a standalone ELF /
   Mach-O executable `tinyc1`, which compiles itself into `tinyc2` and verifies
   bit-for-bit identity (`tinyc1 == tinyc2`).

## Diverse double compiling (DDC) check

To verify that the hex-bootstrapped `tinyc1` is bit-for-bit identical to a
`tinyc` built from `clang`:

```sh
sh bootstrap/check_ddc_tinyc.sh
```

## Files

```
bootstrap/
  bootstrap.sh             runs bootstrap-c (fast) -> tinyc0 -> tinyc1 == tinyc2
  platform_bootstrap.c     corec platform layer over seed0's six host functions
  check_ddc_tinyc.sh       DDC check: bootstrapped tinyc1 == clang-built tinyc_ref2
  README.md                this file
../bootstrap-c/            git submodule (https://github.com/certik/bootstrap-c)
```
