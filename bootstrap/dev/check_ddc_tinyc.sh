#!/bin/sh
# Diverse double compiling (DDC) check for tinyc:
# builds a reference tinyc via clang (build_tinyc_native.sh -> selfhost twice)
# and verifies it is byte-identical to the bootstrapped bootstrap/out/tinyc1.
# Run bootstrap/bootstrap.sh first.
set -eu
B=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$B/.." && pwd)
O=${1:-$B/out}
D=$O/ddc
CC=${CC:-clang}
mkdir -p "$D"

UNAME_S=$(uname -s)
UNAME_M=$(uname -m)
case "$UNAME_S:$UNAME_M" in
    Darwin:arm64)
        PLATFORM_C=corec/platform/platform_macos.c
        PLATFORM_OBJ=platform_macos.o
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_macho_llvm.sh
        ;;
    Linux:x86_64)
        PLATFORM_C=corec/platform/platform_linux.c
        PLATFORM_OBJ=platform_linux.o
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_elf.sh
        ;;
    *)
        printf 'unsupported platform %s/%s\n' "$UNAME_S" "$UNAME_M" >&2
        exit 1
        ;;
esac

[ -x "$O/tinyc1" ] || { printf 'missing %s/tinyc1; run bootstrap/bootstrap.sh first\n' "$O" >&2; exit 1; }

cd "$R"
echo "[ddc] building reference tinyc_native with $CC"
CC="$CC" PLATFORM_C="$PLATFORM_C" PLATFORM_OBJ="$PLATFORM_OBJ" bash examples/tinyc/build_tinyc_native.sh
mv tinyc_native "$D/tinyc_native"
rm -f ./*.o

echo "[ddc] self-hosting reference tinyc (stage 1)"
bash "$SELFHOST_SH" "$D/tinyc_native" "$D/tinyc_ref1" "$D/stage1" > "$D/ref1.log" 2>&1 \
    || { tail -20 "$D/ref1.log"; exit 1; }

echo "[ddc] self-hosting reference tinyc (stage 2)"
bash "$SELFHOST_SH" "$D/tinyc_ref1" "$D/tinyc_ref2" "$D/stage2" > "$D/ref2.log" 2>&1 \
    || { tail -20 "$D/ref2.log"; exit 1; }

cmp "$D/tinyc_ref2" "$O/tinyc1"
echo "[ddc] bootstrapped tinyc1 is byte-identical to clang-built tinyc_ref2: ok"
