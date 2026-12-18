#!/bin/sh
# Development aid (needs clang): diverse double compiling of the C stages.
#
# cc0.c and cc1_*.c are ordinary C, so clang can build them too. A
# clang-built cc0 must produce exactly stage1/cc0.hex1, and a clang-built
# cc1 must produce exactly the same tinyc0 image as the bootstrapped cc1.
# Run bootstrap.sh first (it provides out/). With --update, rewrite
# stage1/cc0.hex1 from the clang-built cc0 (after changing cc0.c).
set -eu
B=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$B/.." && pwd)
O=$B/out
mkdir -p "$O/clang"
cat "$B/stage1/rt0_host.c" "$B/stage1/cc0.c" > "$O/clang/cc0_host.c"
clang -w -O1 -o "$O/clang/cc0_host" "$O/clang/cc0_host.c"
cat "$B/stage1/rt0.c" "$B/stage1/cc0.c" | "$O/clang/cc0_host" > "$O/clang/cc0.hex1"
if [ "${1:-}" = --update ]; then
    cp "$O/clang/cc0.hex1" "$B/stage1/cc0.hex1"
    echo "updated stage1/cc0.hex1"
    exit 0
fi
cmp "$O/clang/cc0.hex1" "$B/stage1/cc0.hex1"
echo "clang-built cc0 produces stage1/cc0.hex1: ok"
"$B/dev/build_cc1_host.sh" "$O/clang/cc1_host"
cd "$R"
. examples/tinyc/tinyc_sources.sh
STDLIB_C_FILES="corec-stdlib/stdlib/stdio.c corec-stdlib/stdlib/stdlib.c corec-stdlib/stdlib/printf.c corec-stdlib/stdlib/string_impl.c"
# shellcheck disable=SC2086
"$O/clang/cc1_host" -I corec -I corec-stdlib/stdlib -I . -o "$O/clang/tinyc0.bin" \
    $COREC_C_FILES $STDLIB_C_FILES $TINYC_C_FILES $NATIVE_C_FILES bootstrap/platform_bootstrap.c
cmp "$O/clang/tinyc0.bin" "$O/tinyc0.bin"
echo "clang-built cc1 produces the same tinyc0 as the bootstrapped cc1: ok"
