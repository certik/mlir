#!/bin/sh
#
# Bootstrap tinyc from a hand-checkable hexadecimal seed via the bootstrap-c
# submodule (https://github.com/certik/bootstrap-c).
#
#     sh bootstrap/bootstrap.sh [OUTDIR]        (default: bootstrap/out)
#
# Uses only base system tools (no C compiler, no root, no packages):
#   1. bootstrap-c (BOOTSTRAP_FAST=1): hex seed -> seed0 -> cc0 -> cc1a -> cc1
#   2. tinyc0: cc1 compiles tinyc + corec (flat image run by seed0)
#   3. tinyc1: tinyc0 compiles tinyc into a standalone ELF / Mach-O executable
#   4. tinyc2: tinyc1 compiles tinyc again; check tinyc1 == tinyc2

set -eu

B=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$B/.." && pwd)
O=${1:-$B/out}
mkdir -p "$O"
O=$(cd "$O" && pwd)

say() { printf '[bootstrap] %s\n' "$*"; }
fail() { printf '[bootstrap] FAILED: %s\n' "$*" >&2; exit 1; }

[ -f "$R/bootstrap-c/bootstrap.sh" ] || fail "missing bootstrap-c submodule (run: git submodule update --init bootstrap-c)"

# Stage 0..2: fast bootstrap to native C11 compiler cc1 (single cc1a -> cc1 build;
# full fixpoint, test-suite, and clang DDC verification live in certik/bootstrap-c).
BOOTSTRAP_FAST=1 sh "$R/bootstrap-c/bootstrap.sh" "$O"

UNAME_S=$(uname -s)
UNAME_M=$(uname -m)
case "$UNAME_S:$UNAME_M" in
    Darwin:arm64)
        TINYC_DEFS=""
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_macho_llvm.sh
        REF_BINS="tinyc_stage2_macho_llvm tinyc_stage1_macho_llvm"
        EXE_FMT="a Mach-O"
        ;;
    Linux:x86_64)
        TINYC_DEFS="-DTINYC_ENABLE_ELF=1"
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_elf.sh
        REF_BINS="tinyc_stage2_elf tinyc_stage1_elf"
        EXE_FMT="an ELF"
        ;;
    MINGW*:x86_64|MSYS*:x86_64|CYGWIN*:x86_64)
        exit 0
        ;;
    *)
        fail "unsupported platform $UNAME_S/$UNAME_M"
        ;;
esac

SEED="$O/seed0"

# ---------------------------------------------------------------- tinyc
cd "$R"
. examples/tinyc/tinyc_sources.sh
STDLIB_C_FILES="corec-stdlib/stdlib/stdio.c corec-stdlib/stdlib/stdlib.c corec-stdlib/stdlib/printf.c corec-stdlib/stdlib/string_impl.c"
say "tinyc0: compile tinyc + corec with cc1 (flat image, run by seed0)"
# shellcheck disable=SC2086
"$SEED" "$O/cc1" $TINYC_DEFS -I corec -I corec-stdlib/stdlib -I . -o "$O/tinyc0.bin" \
    $COREC_C_FILES $STDLIB_C_FILES $TINYC_C_FILES $NATIVE_C_FILES bootstrap/platform_bootstrap.c
printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$SEED" "$O/tinyc0.bin" > "$O/tinyc0"
chmod +x "$O/tinyc0"

say "tinyc1: tinyc0 compiles tinyc into $EXE_FMT executable"
bash "$SELFHOST_SH" "$O/tinyc0" "$O/tinyc1" "$O/stage_tinyc1" > "$O/tinyc1.log" 2>&1 \
    || { tail -20 "$O/tinyc1.log"; fail "tinyc1"; }

say "tinyc2: tinyc1 compiles tinyc again"
bash "$SELFHOST_SH" "$O/tinyc1" "$O/tinyc2" "$O/stage_tinyc2" > "$O/tinyc2.log" 2>&1 \
    || { tail -20 "$O/tinyc2.log"; fail "tinyc2"; }
cmp "$O/tinyc1" "$O/tinyc2" || fail "tinyc1 and tinyc2 differ"
say "tinyc1 == tinyc2: tinyc is bootstrapped -> $O/tinyc1"

# Diverse double compiling: compare with the build that started from clang.
for ref in $REF_BINS; do
    if [ -f "$R/$ref" ]; then
        if cmp -s "$O/tinyc1" "$R/$ref"; then
            say "tinyc1 is identical to ./$ref (built from clang)"
        else
            say "note: tinyc1 differs from ./$ref (stale build?)"
        fi
        break
    fi
done
