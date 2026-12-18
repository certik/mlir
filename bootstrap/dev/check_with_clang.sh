#!/bin/sh
# Development aid (needs clang): diverse double compiling of the C stages.
#
# vm.c, cc_s.c, cc0.c and cc1_*.c are ordinary C, so clang can build them
# too (the host functions come from stage1/host_libc.c). Each clang-built
# program must produce exactly what its bootstrapped twin produced in out/:
#   * the reference VM (vm.c) runs cc_s.vm to the same fixpoint;
#   * clang-built cc_s gives stage1/cc_s.vm and out/cc0.vm;
#   * clang-built cc0 gives out/cc1.vm;
#   * clang-built cc1 gives out/cc1 and out/tinyc0.bin.
# Run bootstrap.sh first. With --update, rewrite stage1/cc_s.vm from the
# clang-built cc_s (after changing cc_s.c).
set -eu
B=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$B/.." && pwd)
O=$B/out
C=$O/clang
S=$B/stage1
mkdir -p "$C"
CFLAGS="-std=c11 -w -O1 -fwrapv"
clang $CFLAGS -o "$C/cc_s" "$S/cc_s.c" "$S/host_libc.c"
if [ "${1:-}" = --update ]; then
    "$C/cc_s" < "$S/cc_s.c" > "$S/cc_s.vm"
    echo "updated stage1/cc_s.vm"
    exit 0
fi
"$C/cc_s" < "$S/cc_s.c" | cmp - "$S/cc_s.vm"
echo "clang-built cc_s produces stage1/cc_s.vm: ok"
clang $CFLAGS -o "$C/vm" "$S/vm.c"
"$C/vm" "$S/cc_s.vm" < "$S/cc_s.c" | cmp - "$S/cc_s.vm"
echo "reference VM (vm.c) runs cc_s.vm to its fixpoint: ok"
"$C/cc_s" < "$S/cc0.c" | cmp - "$O/cc0.vm"
echo "clang-built cc_s produces the same cc0.vm: ok"
clang $CFLAGS -o "$C/cc0" "$S/cc0.c" "$S/host_libc.c"
"$C/cc0" < "$O/cc1_all.c" | cmp - "$O/cc1.vm"
echo "clang-built cc0 produces the same cc1.vm: ok"
"$C/vm" "$O/cc1.vm" -o "$C/cc1.by_vm_c" "$O/cc1_all.c"
cmp "$C/cc1.by_vm_c" "$O/cc1"
echo "cc1.vm on the reference VM produces the same native cc1: ok"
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
