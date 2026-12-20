#!/bin/sh
#
# Bootstrap tinyc on macOS arm64 or Linux x86_64 from a hand-checkable hex seed.
#
#     sh bootstrap/bootstrap.sh [OUTDIR]        (default: bootstrap/out)
#
# Uses only the base system: sh, sed, xxd, dd, cat, cmp, chmod, mkdir
# (and bash, tr, ls, uname for the existing selfhost script). No compiler, no
# packages. Every stage is built by the previous one and checked; see
# bootstrap/README.md for what each step proves.
#
#   stage0/<os-cpu>/loader.hex + stage0/<cpu>/kernel.hex
#                           --sed|xxd|dd->  seed0  (runs native images or stage1/t_cc.c)
#   stage1/t_cc.c           (compiles and runs a T program on seed0; also valid C11 via fc.h)
#   stage1/cc0_<arch>.c + stage1/cc0.c  (C0 -> native image, a T program)
#                           --cc0(T)--->  cc0     (native, check: cc0 == cc0b, tests/c0_features.c)
#   stage2/cc1_*.c          --cc0------>  cc1a    (native)
#   stage2/cc1_*.c          --cc1a----->  cc1     (native)              check: tests, cc1 fixpoint
#   tinyc sources           --cc1------>  tinyc0  (flat image)
#   tinyc sources           --tinyc0--->  tinyc1  (Mach-O / ELF)
#   tinyc sources           --tinyc1--->  tinyc2  (Mach-O / ELF)        check: tinyc1 == tinyc2

set -eu

B=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$B/.." && pwd)
O=${1:-$B/out}
mkdir -p "$O"
O=$(cd "$O" && pwd)

UNAME_S=$(uname -s)
UNAME_M=$(uname -m)
SEED_NAME=seed0
STOP_AFTER_CC1=0
case "$UNAME_S:$UNAME_M" in
    Darwin:arm64)
        OS_DIR=$B/stage0/macos-arm64
        CPU_DIR=$B/stage0/arm64
        CC0_ARCH=$B/stage1/cc0_arm64.c
        CC1_ARCH=arm64
        TINYC_DEFS=""
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_macho_llvm.sh
        REF_BINS="tinyc_stage2_macho_llvm tinyc_stage1_macho_llvm"
        EXE_FMT="a Mach-O"
        ;;
    Linux:x86_64)
        OS_DIR=$B/stage0/linux-x86_64
        CPU_DIR=$B/stage0/x86_64
        CC0_ARCH=$B/stage1/cc0_x64.c
        CC1_ARCH=x64
        TINYC_DEFS="-DTINYC_ENABLE_ELF=1"
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_elf.sh
        REF_BINS="tinyc_stage2_elf tinyc_stage1_elf"
        EXE_FMT="an ELF"
        ;;
    MINGW*:x86_64|MSYS*:x86_64|CYGWIN*:x86_64)
        B=$(cd "$B" && pwd -W)
        R=$(cd "$R" && pwd -W)
        O=$(cd "$O" && pwd -W)
        OS_DIR=$B/stage0/windows-x86_64
        CPU_DIR=$B/stage0/x86_64
        CC0_ARCH=$B/stage1/cc0_x64.c
        CC1_ARCH=x64
        SEED_NAME=seed0.exe
        STOP_AFTER_CC1=1
        ;;
    *)
        printf '[bootstrap] FAILED: unsupported platform %s/%s\n' "$UNAME_S" "$UNAME_M" >&2
        exit 1
        ;;
esac

say() { printf '[bootstrap] %s\n' "$*"; }
fail() { printf '[bootstrap] FAILED: %s\n' "$*" >&2; exit 1; }
# Remove comments (# or ; to the end of the line) and turn hex into bytes.
unhex() { sed 's/[#;].*//' "$@" | xxd -r -p; }

# ---------------------------------------------------------------- stage 0
if [ "$UNAME_S" = Darwin ]; then
    say "seed0: assemble the Mach-O seed from loader.hex + kernel.hex + sig.hex"
    unhex "$OS_DIR/loader.hex" "$CPU_DIR/kernel.hex" | dd bs=16384 conv=sync 2>/dev/null > "$O/$SEED_NAME"
    unhex "$OS_DIR/sig.hex" >> "$O/$SEED_NAME"
elif [ "$SEED_NAME" = seed0.exe ]; then
    say "seed0: assemble the PE32+ seed from loader.hex + kernel.hex"
    unhex "$OS_DIR/loader.hex" "$CPU_DIR/kernel.hex" | dd bs=4096 conv=sync 2>/dev/null > "$O/$SEED_NAME"
else
    say "seed0: assemble the ELF seed from loader.hex + kernel.hex"
    unhex "$OS_DIR/loader.hex" "$CPU_DIR/kernel.hex" | dd bs=4096 conv=sync 2>/dev/null > "$O/$SEED_NAME"
fi
chmod +x "$O/$SEED_NAME"
# Sanity check: seed0 without FILE must exit 111.
set +e
"$O/$SEED_NAME" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" = 111 ] || fail "seed0 does not run (exit code $rc, expected 111)"
SEED="$O/$SEED_NAME"

# Run a T program: seed0 runs stage1/t_cc.c, which compiles and runs it.
T() { "$SEED" "$B/stage1/t_cc.c" "$@"; }

# ---------------------------------------------------------------- stage 1
cat "$B/stage1/cc0.c" "$CC0_ARCH" > "$O/cc0_all.c"
cat "$B/stage1/t_c0.c" "$O/cc0_all.c" > "$O/cc0_self.c"
say "cc0: self-compile stage1/cc0.c ($(basename "$CC0_ARCH")) to native image (cc0)"
T "$O/cc0_all.c" < "$O/cc0_self.c" > "$O/cc0"

say "cc0: native cc0 compiles itself (cc0 -> cc0b) and check cc0 == cc0b"
"$SEED" "$O/cc0" < "$O/cc0_self.c" > "$O/cc0b"
cmp "$O/cc0" "$O/cc0b" || fail "cc0 does not reach a fixpoint"

say "cc0: test native cc0 on tests/c0_features.c"
"$SEED" "$O/cc0" < "$B/tests/c0_features.c" > "$O/c0_features"
set +e
"$SEED" "$O/c0_features" > "$O/c0_features.out"
rc=$?
set -e
[ "$rc" = 3 ] || fail "tests/c0_features.c: exit code $rc, expected 3"
cmp "$O/c0_features.out" "$B/tests/c0_features.expected" || fail "tests/c0_features.c: wrong output"

# ---------------------------------------------------------------- stage 2
CC1_SRC="defs proto util lex pp type parse gen $CC1_ARCH main"
: > "$O/cc1_all.c"
for f in $CC1_SRC; do cat "$B/stage2/cc1_$f.c" >> "$O/cc1_all.c"; done
say "cc1: compile stage2/cc1_*.c directly to native image with native cc0 (cc1a)"
"$SEED" "$O/cc0" < "$O/cc1_all.c" > "$O/cc1a"

say "cc1: cc1a compiles cc1 to native code"
"$SEED" "$O/cc1a" -o "$O/cc1" "$O/cc1_all.c"

say "cc1: run tests/cc1_basic.c"
"$SEED" "$O/cc1" -o "$O/cc1_basic" "$B/tests/cc1_basic.c"
"$SEED" "$O/cc1_basic" > "$O/cc1_basic.out" || { cat "$O/cc1_basic.out"; fail "tests/cc1_basic.c"; }
tail -1 "$O/cc1_basic.out"

say "cc1: native cc1 compiles itself (cc1 -> cc1b) and check cc1 == cc1b"
"$SEED" "$O/cc1" -o "$O/cc1b" "$O/cc1_all.c"
cmp "$O/cc1" "$O/cc1b" || fail "cc1 does not reach a fixpoint"

if [ "$STOP_AFTER_CC1" = 1 ]; then
    say "cc1 == cc1b: cc1 is bootstrapped -> $O/cc1"
    exit 0
fi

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
            say "tinyc1 is identical to ./$ref (built from clang via tinyc.wasm)"
        else
            say "note: tinyc1 differs from ./$ref (stale build?)"
        fi
        break
    fi
done
