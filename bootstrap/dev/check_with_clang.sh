#!/bin/sh
# Development aid (needs clang): diverse double compiling of the C stages.
#
# First, both kernels of seed0 (Forth running stage1/t.fs, and T) must run
# cc_s and vm2arm to exactly the files in out/: two independent
# hand-written implementations of T agree.
#
# tint.c (seed0's T interpreter in C), cc_s.c, vm2arm.c, cc0.c and cc1_*.c
# are ordinary C, so clang can build them too (T programs with stage1/t.h,
# the others with stage1/host_libc.c). Each clang-built program must produce exactly what
# its bootstrapped twin produced in out/:
#   * clang-built cc_s, and cc_s on the reference interpreter tint.c, give
#     out/cc0.vm;
#   * clang-built vm2arm, and vm2arm on tint.c, give out/cc0 and out/cc1a;
#   * clang-built cc0 gives out/cc1.vm;
#   * clang-built cc1 gives out/cc1 and out/tinyc0.bin.
# Run bootstrap.sh first.
set -eu
B=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$B/.." && pwd)
O=$B/out
C=$O/clang
S=$B/stage1
mkdir -p "$C"
for k in forth t; do
    sed 's/[#;].*//' "$B/stage0/macos-arm64/loader.hex" "$B/stage0/arm64/$k.hex" | xxd -r -p |
        dd bs=16384 conv=sync 2>/dev/null > "$C/seed0-$k"
    sed 's/[#;].*//' "$B/stage0/macos-arm64/$k-sig.hex" | xxd -r -p >> "$C/seed0-$k"
    chmod +x "$C/seed0-$k"
    run=""
    [ $k = forth ] && run="$S/t.fs"
    # shellcheck disable=SC2086
    "$C/seed0-$k" $run "$S/cc_s.c" < "$S/cc0.c" | cmp - "$O/cc0.vm"
    # shellcheck disable=SC2086
    "$C/seed0-$k" $run "$S/vm2arm.c" < "$O/cc0.vm" | cmp - "$O/cc0"
    # shellcheck disable=SC2086
    "$C/seed0-$k" $run "$S/vm2arm.c" < "$O/cc1.vm" | cmp - "$O/cc1a"
done
echo "seed0 with the Forth kernel and with the T kernel produce the same cc0.vm, cc0 and cc1a: ok"
CFLAGS="-std=c11 -w -O1 -fwrapv"
clang $CFLAGS -o "$C/tint" "$S/tint.c"
clang $CFLAGS -o "$C/cc_s" "$S/cc_s.c"
clang $CFLAGS -o "$C/vm2arm" "$S/vm2arm.c"
"$C/cc_s" < "$S/cc0.c" | cmp - "$O/cc0.vm"
echo "clang-built cc_s produces the same cc0.vm: ok"
"$C/tint" "$S/cc_s.c" < "$S/cc0.c" | cmp - "$O/cc0.vm"
echo "cc_s on the reference interpreter (tint.c) produces the same cc0.vm: ok"
for f in cc0 cc1a; do
    vm=$O/$f.vm
    [ $f = cc1a ] && vm=$O/cc1.vm
    "$C/vm2arm" < "$vm" | cmp - "$O/$f"
    "$C/tint" "$S/vm2arm.c" < "$vm" | cmp - "$O/$f"
done
echo "clang-built vm2arm, and vm2arm on tint.c, produce the same cc0 and cc1a: ok"
clang $CFLAGS -o "$C/cc0" "$S/cc0.c" "$S/host_libc.c"
"$C/cc0" < "$O/cc1_all.c" | cmp - "$O/cc1.vm"
echo "clang-built cc0 produces the same cc1.vm: ok"
"$B/dev/build_cc1_host.sh" "$C/cc1_host"
"$C/cc1_host" -o "$C/cc1" "$O/cc1_all.c"
cmp "$C/cc1" "$O/cc1"
echo "clang-built cc1 produces the same native cc1: ok"
cd "$R"
. examples/tinyc/tinyc_sources.sh
STDLIB_C_FILES="corec-stdlib/stdlib/stdio.c corec-stdlib/stdlib/stdlib.c corec-stdlib/stdlib/printf.c corec-stdlib/stdlib/string_impl.c"
# shellcheck disable=SC2086
"$C/cc1_host" -I corec -I corec-stdlib/stdlib -I . -o "$C/tinyc0.bin" \
    $COREC_C_FILES $STDLIB_C_FILES $TINYC_C_FILES $NATIVE_C_FILES bootstrap/platform_bootstrap.c
cmp "$C/tinyc0.bin" "$O/tinyc0.bin"
echo "clang-built cc1 produces the same tinyc0 as the bootstrapped cc1: ok"
