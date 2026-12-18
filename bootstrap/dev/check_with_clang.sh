#!/bin/sh
# Development aid (needs clang): diverse double compiling of the C stages.
#
# First, both kernels of seed0 (Forth running stage1/t.fs, and T) must run
# cc_s and vm2arm/vm2x64 to exactly the files in out/: two independent
# hand-written implementations of T agree.
#
# tint.c (seed0's T interpreter in C), cc_s.c, vm2*.c, cc0.c and cc1_*.c
# are ordinary C, so clang can build them too (T programs with stage1/t.h,
# the others with stage1/host_libc.c). Each clang-built program must produce
# exactly what its bootstrapped twin produced in out/.
# Run bootstrap.sh first.
set -eu
B=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$B/.." && pwd)
O=$B/out
C=$O/clang
S=$B/stage1
CC=${CC:-clang}
mkdir -p "$C"

UNAME_S=$(uname -s)
UNAME_M=$(uname -m)
case "$UNAME_S:$UNAME_M" in
    Darwin:arm64)
        OS_DIR=$B/stage0/macos-arm64
        CPU_DIR=$B/stage0/arm64
        VM2_NAME=vm2arm
        TINYC_DEFS=""
        ;;
    Linux:x86_64)
        OS_DIR=$B/stage0/linux-x86_64
        CPU_DIR=$B/stage0/x86_64
        VM2_NAME=vm2x64
        TINYC_DEFS="-DTINYC_ENABLE_ELF=1"
        ;;
    *)
        printf 'unsupported platform %s/%s\n' "$UNAME_S" "$UNAME_M" >&2
        exit 1
        ;;
esac

for k in forth t; do
    if [ "$UNAME_S" = Darwin ]; then
        sed 's/[#;].*//' "$OS_DIR/loader.hex" "$CPU_DIR/$k.hex" | xxd -r -p |
            dd bs=16384 conv=sync 2>/dev/null > "$C/seed0-$k"
        sed 's/[#;].*//' "$OS_DIR/$k-sig.hex" | xxd -r -p >> "$C/seed0-$k"
    else
        sed 's/[#;].*//' "$OS_DIR/loader.hex" "$CPU_DIR/$k.hex" | xxd -r -p |
            dd bs=4096 conv=sync 2>/dev/null > "$C/seed0-$k"
    fi
    chmod +x "$C/seed0-$k"
    run=""
    [ "$k" = forth ] && run="$S/t0_cc.c $S/t1_cc.c"
    # shellcheck disable=SC2086
    "$C/seed0-$k" $run "$S/cc_s.c" < "$S/cc0.c" | cmp - "$O/cc0.vm"
    # shellcheck disable=SC2086
    "$C/seed0-$k" $run "$S/$VM2_NAME.c" < "$O/cc0.vm" | cmp - "$O/cc0"
    # shellcheck disable=SC2086
    "$C/seed0-$k" $run "$S/$VM2_NAME.c" < "$O/cc1.vm" | cmp - "$O/cc1a"
done
echo "seed0 with the Forth kernel and with the T kernel produce the same cc0.vm, cc0 and cc1a: ok"
CFLAGS="-std=c11 -w -O1 -fwrapv"
"$CC" $CFLAGS -o "$C/tint" "$S/tint.c"
"$CC" $CFLAGS -o "$C/cc_s" "$S/cc_s.c"
"$CC" $CFLAGS -o "$C/$VM2_NAME" "$S/$VM2_NAME.c"
"$C/cc_s" < "$S/cc0.c" | cmp - "$O/cc0.vm"
echo "clang-built cc_s produces the same cc0.vm: ok"
"$C/tint" "$S/cc_s.c" < "$S/cc0.c" | cmp - "$O/cc0.vm"
echo "cc_s on the reference interpreter (tint.c) produces the same cc0.vm: ok"
for f in cc0 cc1a; do
    vm=$O/$f.vm
    [ "$f" = cc1a ] && vm=$O/cc1.vm
    "$C/$VM2_NAME" < "$vm" | cmp - "$O/$f"
    "$C/tint" "$S/$VM2_NAME.c" < "$vm" | cmp - "$O/$f"
done
echo "clang-built $VM2_NAME, and $VM2_NAME on tint.c, produce the same cc0 and cc1a: ok"
"$CC" $CFLAGS -o "$C/cc0" "$S/cc0.c" "$S/host_libc.c"
"$C/cc0" < "$O/cc1_all.c" | cmp - "$O/cc1.vm"
echo "clang-built cc0 produces the same cc1.vm: ok"
CC="$CC" "$B/dev/build_cc1_host.sh" "$C/cc1_host"
"$C/cc1_host" -o "$C/cc1" "$O/cc1_all.c"
cmp "$C/cc1" "$O/cc1"
echo "clang-built cc1 produces the same native cc1: ok"
cd "$R"
. examples/tinyc/tinyc_sources.sh
STDLIB_C_FILES="corec-stdlib/stdlib/stdio.c corec-stdlib/stdlib/stdlib.c corec-stdlib/stdlib/printf.c corec-stdlib/stdlib/string_impl.c"
# shellcheck disable=SC2086
"$C/cc1_host" $TINYC_DEFS -I corec -I corec-stdlib/stdlib -I . -o "$C/tinyc0.bin" \
    $COREC_C_FILES $STDLIB_C_FILES $TINYC_C_FILES $NATIVE_C_FILES bootstrap/platform_bootstrap.c
cmp "$C/tinyc0.bin" "$O/tinyc0.bin"
echo "clang-built cc1 produces the same tinyc0 as the bootstrapped cc1: ok"
