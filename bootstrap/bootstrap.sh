#!/bin/sh
#
# Bootstrap tinyc on macOS arm64 or Linux x86_64 from a hand-checkable hex seed.
#
#     sh bootstrap/bootstrap.sh [OUTDIR]        (default: bootstrap/out)
#     KERNEL=t sh bootstrap/bootstrap.sh       (seed0 with the T kernel)
#
# Uses only the base system: sh, sed, xxd, dd, cat, cmp, chmod, mkdir, cp
# (and bash for the existing selfhost script). No compiler, no root, no
# packages. Every stage is built by the previous one and checked; see
# bootstrap/README.md for what each step proves.
#
#   stage0/<os-cpu>/loader.hex + stage0/<cpu>/KERNEL.hex
#                           --sed|xxd|dd->  seed0  (runs an image, or a Forth / T program)
#   stage1/t.fs             (Forth: compiles and runs a T program; with KERNEL=t, seed0 interprets T itself)
#   stage1/cc0.c            --cc_s----->  cc0.vm  (cc_s.c: L0 -> VM text, a T program)
#   cc0.vm                  --vm2*----->  cc0     (vm2arm.c / vm2x64.c: VM text -> native image, a T program)
#                                                                       check: tests/c0_features.c
#   stage2/cc1_*.c          --cc0------>  cc1.vm  --vm2*--->  cc1a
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
case "$UNAME_S:$UNAME_M" in
    Darwin:arm64)
        OS_DIR=$B/stage0/macos-arm64
        CPU_DIR=$B/stage0/arm64
        VM2=$B/stage1/vm2arm.c
        CC1_ARCH=arm64
        TINYC_DEFS=""
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_macho_llvm.sh
        REF_BINS="tinyc_stage2_macho_llvm tinyc_stage1_macho_llvm"
        EXE_FMT="Mach-O"
        ;;
    Linux:x86_64)
        OS_DIR=$B/stage0/linux-x86_64
        CPU_DIR=$B/stage0/x86_64
        VM2=$B/stage1/vm2x64.c
        CC1_ARCH=x64
        TINYC_DEFS="-DTINYC_ENABLE_ELF=1"
        SELFHOST_SH=examples/tinyc/selfhost_tinyc_elf.sh
        REF_BINS="tinyc_stage2_elf tinyc_stage1_elf"
        EXE_FMT="ELF"
        ;;
    *)
        printf '[bootstrap] FAILED: unsupported platform %s/%s\n' "$UNAME_S" "$UNAME_M" >&2
        exit 1
        ;;
esac

KERNEL=${KERNEL:-forth}
case $KERNEL in forth|t) ;; *) printf 'KERNEL must be forth or t\n' >&2; exit 1;; esac

say() { printf '[bootstrap] %s\n' "$*"; }
fail() { printf '[bootstrap] FAILED: %s\n' "$*" >&2; exit 1; }
# Remove comments (# or ; to the end of the line) and turn hex into bytes.
unhex() { sed 's/[#;].*//' "$@" | xxd -r -p; }

# ---------------------------------------------------------------- stage 0
if [ "$UNAME_S" = Darwin ]; then
    say "seed0: assemble the Mach-O seed from loader.hex + $KERNEL.hex + $KERNEL-sig.hex"
    unhex "$OS_DIR/loader.hex" "$CPU_DIR/$KERNEL.hex" | dd bs=16384 conv=sync 2>/dev/null > "$O/seed0"
    unhex "$OS_DIR/$KERNEL-sig.hex" >> "$O/seed0"
else
    say "seed0: assemble the ELF seed from loader.hex + $KERNEL.hex"
    unhex "$OS_DIR/loader.hex" "$CPU_DIR/$KERNEL.hex" | dd bs=4096 conv=sync 2>/dev/null > "$O/seed0"
fi
chmod +x "$O/seed0"
# Sanity check: seed0 without FILE must exit 111.
set +e
"$O/seed0" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" = 111 ] || fail "seed0 does not run (exit code $rc, expected 111)"
SEED="$O/seed0"

# Run a T program: seed0 runs t.fs (Forth), which compiles and runs it, or
# with the T kernel seed0 interprets it.
if [ "$KERNEL" = forth ]; then
    T() { "$SEED" "$B/stage1/t0_cc.c" "$B/stage1/t1_cc.c" "$@"; }
else
    T() { "$SEED" "$@"; }
fi
# VM program -> native image: vm2arm / vm2x64 (a T program)
v2n() { T "$VM2" < "$1" > "$2"; }

# ---------------------------------------------------------------- stage 1
say "cc0: compile stage1/cc0.c with cc_s, translate it with $(basename "$VM2") (T programs, run by seed0 with $KERNEL)"
T "$B/stage1/cc_s.c" < "$B/stage1/cc0.c" > "$O/cc0.vm"
v2n "$O/cc0.vm" "$O/cc0"
"$SEED" "$O/cc0" < "$B/tests/c0_features.c" > "$O/c0_features.vm"
v2n "$O/c0_features.vm" "$O/c0_features"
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
say "cc1: compile stage2/cc1_*.c with cc0, translate with $(basename "$VM2") (cc1a)"
"$SEED" "$O/cc0" < "$O/cc1_all.c" > "$O/cc1.vm"
v2n "$O/cc1.vm" "$O/cc1a"

say "cc1: cc1a compiles cc1 to native code"
"$SEED" "$O/cc1a" -o "$O/cc1" "$O/cc1_all.c"

say "cc1: run tests/cc1_basic.c"
"$SEED" "$O/cc1" -o "$O/cc1_basic" "$B/tests/cc1_basic.c"
"$SEED" "$O/cc1_basic" > "$O/cc1_basic.out" || { cat "$O/cc1_basic.out"; fail "tests/cc1_basic.c"; }
tail -1 "$O/cc1_basic.out"

say "cc1: native cc1 compiles itself (cc1 -> cc1b) and check cc1 == cc1b"
"$SEED" "$O/cc1" -o "$O/cc1b" "$O/cc1_all.c"
cmp "$O/cc1" "$O/cc1b" || fail "cc1 does not reach a fixpoint"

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

say "tinyc1: tinyc0 compiles tinyc into a $EXE_FMT executable"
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
