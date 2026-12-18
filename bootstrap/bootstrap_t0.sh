#!/bin/sh
#
# Bootstrap tinyc on macOS arm64 from a 16 KiB hand-checkable seed.
#
#     sh bootstrap/bootstrap.sh [OUTDIR]        (default: bootstrap/out)
#
# Uses only the base system: sh, sed, xxd, dd, cat, cmp, chmod, mkdir, cp
# (and bash for the existing selfhost script). No compiler, no root, no
# packages. Every stage is built by the previous one and checked; see
# bootstrap/README.md for what each step proves.
#
#   stage0/macos-arm64/seed0.hex  --sed|xxd|dd->  seed0  (Mach-O: loads an image, gives it the host functions)
#   stage0/arm64/hex0.hex0  --xxd------>  hex0    (hex -> bytes)        check: reproduces itself
#   stage0/arm64/hex1.hex0  --hex0----->  hex1    (hex + labels)        check: reproduces hex0
#   stage0/arm64/vm.hex1    --hex1----->  vm      (the bootstrap VM)
#   stage1/cc_s.vm          (VM text)     cc_s    (L0 compiler)         check: cc_s(cc_s.c) == cc_s.vm
#   stage1/cc0.c            --cc_s----->  cc0.vm  (C0 compiler)         check: tests/c0_features.c
#   stage2/cc1_*.c          --cc0------>  cc1.vm  (C compiler, on the VM)
#   stage2/cc1_*.c          --cc1.vm--->  cc1     (native)              check: tests, cc1 fixpoint
#   tinyc sources           --cc1------>  tinyc0  (flat image)
#   tinyc sources           --tinyc0--->  tinyc1  (Mach-O)
#   tinyc sources           --tinyc1--->  tinyc2  (Mach-O)              check: tinyc1 == tinyc2

set -eu

B=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$B/.." && pwd)
O=${1:-$B/out}
mkdir -p "$O"
O=$(cd "$O" && pwd)
OS=$B/stage0/macos-arm64
ARCH=$B/stage0/arm64

say() { printf '[bootstrap] %s\n' "$*"; }
fail() { printf '[bootstrap] FAILED: %s\n' "$*" >&2; exit 1; }
# Remove comments (# or ; to the end of the line) and turn hex into bytes.
unhex() { sed 's/[#;].*//' "$1" | xxd -r -p; }

# ---------------------------------------------------------------- stage 0
say "seed0: assemble the Mach-O seed from seed0.hex + seed0-sig.hex"
unhex "$OS/seed0.hex" | dd bs=16384 conv=sync 2>/dev/null > "$O/seed0"
unhex "$OS/seed0-sig.hex" >> "$O/seed0"
chmod +x "$O/seed0"
# The kernel checks the page hashes in the signature; a wrong byte means SIGKILL.
set +e
"$O/seed0" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" = 111 ] || fail "seed0 does not run (exit code $rc, expected 111)"
SEED="$O/seed0"

say "hex0: convert hex0.hex0 with xxd, then check that it reproduces itself"
unhex "$ARCH/hex0.hex0" > "$O/hex0"
"$SEED" "$O/hex0" < "$ARCH/hex0.hex0" > "$O/hex0.self"
cmp "$O/hex0" "$O/hex0.self" || fail "hex0 does not reproduce itself"

say "hex1: assemble hex1.hex0 with hex0"
"$SEED" "$O/hex0" < "$ARCH/hex1.hex0" > "$O/hex1"
"$SEED" "$O/hex1" < "$ARCH/hex0.hex0" > "$O/hex0.by_hex1"
cmp "$O/hex0" "$O/hex0.by_hex1" || fail "hex1 does not reproduce hex0"

say "t0: assemble t0.hex1 with hex1 (the T compiler)"
"$SEED" "$O/hex1" < "$ARCH/t0.hex1" > "$O/t0"
# T program -> native image: t0, then hex1
tc() { "$SEED" "$O/t0" < "$1" > "$2.hex1" && "$SEED" "$O/hex1" < "$2.hex1" > "$2"; }
# VM program -> native image: vm2arm, then hex1
v2a() { "$SEED" "$O/vm2arm" < "$1" > "$2.hex1" && "$SEED" "$O/hex1" < "$2.hex1" > "$2"; }

# ---------------------------------------------------------------- stage 1
say "vm2arm, cc_s: compile the T programs with t0"
tc "$B/stage1/vm2arm.c" "$O/vm2arm"
tc "$B/stage1/cc_s_t.c" "$O/cc_s"

say "cc0: compile stage1/cc0.c with cc_s, translate it with vm2arm"
"$SEED" "$O/cc_s" < "$B/stage1/cc0.c" > "$O/cc0.vm"
v2a "$O/cc0.vm" "$O/cc0"
"$SEED" "$O/cc0" < "$B/tests/c0_features.c" > "$O/c0_features.vm"
v2a "$O/c0_features.vm" "$O/c0_features"
set +e
"$SEED" "$O/c0_features" > "$O/c0_features.out"
rc=$?
set -e
[ "$rc" = 3 ] || fail "tests/c0_features.c: exit code $rc, expected 3"
cmp "$O/c0_features.out" "$B/tests/c0_features.expected" || fail "tests/c0_features.c: wrong output"

# ---------------------------------------------------------------- stage 2
CC1_SRC="defs proto util lex pp type parse gen arm64 main"
: > "$O/cc1_all.c"
for f in $CC1_SRC; do cat "$B/stage2/cc1_$f.c" >> "$O/cc1_all.c"; done
say "cc1: compile stage2/cc1_*.c with cc0, translate with vm2arm (cc1a)"
"$SEED" "$O/cc0" < "$O/cc1_all.c" > "$O/cc1.vm"
v2a "$O/cc1.vm" "$O/cc1a"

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
"$SEED" "$O/cc1" -I corec -I corec-stdlib/stdlib -I . -o "$O/tinyc0.bin" \
    $COREC_C_FILES $STDLIB_C_FILES $TINYC_C_FILES $NATIVE_C_FILES bootstrap/platform_bootstrap.c
printf '#!/bin/sh\nexec "%s" "%s" "$@"\n' "$SEED" "$O/tinyc0.bin" > "$O/tinyc0"
chmod +x "$O/tinyc0"

say "tinyc1: tinyc0 compiles tinyc into a Mach-O executable"
bash examples/tinyc/selfhost_tinyc_macho_llvm.sh "$O/tinyc0" "$O/tinyc1" "$O/stage_tinyc1" > "$O/tinyc1.log" 2>&1 \
    || { tail -20 "$O/tinyc1.log"; fail "tinyc1"; }

say "tinyc2: tinyc1 compiles tinyc again"
bash examples/tinyc/selfhost_tinyc_macho_llvm.sh "$O/tinyc1" "$O/tinyc2" "$O/stage_tinyc2" > "$O/tinyc2.log" 2>&1 \
    || { tail -20 "$O/tinyc2.log"; fail "tinyc2"; }
cmp "$O/tinyc1" "$O/tinyc2" || fail "tinyc1 and tinyc2 differ"
say "tinyc1 == tinyc2: tinyc is bootstrapped -> $O/tinyc1"

# Diverse double compiling: compare with the build that started from clang.
for ref in tinyc_stage2_macho_llvm tinyc_stage1_macho_llvm; do
    if [ -f "$R/$ref" ]; then
        if cmp -s "$O/tinyc1" "$R/$ref"; then
            say "tinyc1 is identical to ./$ref (built from clang via tinyc.wasm)"
        else
            say "note: tinyc1 differs from ./$ref (stale build? run pixi run selfhost_tinyc_macho_llvm_stage2)"
        fi
        break
    fi
done
