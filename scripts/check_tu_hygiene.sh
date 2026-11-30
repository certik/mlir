#!/usr/bin/env bash
# Per-translation-unit hygiene check for the native tinyC compiler sources.
#
# build_tinyc_release.sh #includes most of the compiler into ONE translation
# unit ("unity build"). In such a TU a .c file can accidentally compile only
# because an earlier .c in the same TU defined a helper, macro, type or
# #include it never pulled in itself. This script guarantees that cannot
# happen: every .c file must compile ON ITS OWN, using only what its own
# #included headers declare, with -Werror.
#
#  1. Every .c from examples/tinyc/tinyc_sources.sh (all of them, not only the
#     unity subset), tests/upstream_main.c and $PLATFORM_C is compiled
#     separately with -fsyntax-only -Wmissing-prototypes -Wundef
#     -Werror=implicit-function-declaration -Werror, once as the debug native
#     build compiles it (-DMLIR_API_CHECKS) and once as the release builds do
#     (-DNDEBUG).
#  2. Every project-owned header is compiled alone (`#include "<hdr>"` from
#     stdin), with the same flags and define variants, to check that it is
#     self-contained.
#
# What the flags buy:
#   * Compiling each .c separately with -Werror=implicit-function-declaration
#     catches a type, macro or function that a file only gets from an earlier
#     .c in the unity TU.
#   * -Wmissing-prototypes makes every external function either static or
#     declared before its definition. That declaration should be in the
#     header its callers include; the flag alone does not enforce that (a
#     declaration earlier in the same .c also satisfies it, and a caller can
#     still write its own `extern` prototype). For a function defined in the
#     unity TU, such a local redeclaration cannot silently disagree with the
#     definition, though: the definition and every redeclaration meet in that
#     one TU, so a mismatch is a "conflicting types" error. A file that also
#     includes the declaring header gets the same error in its own compile.
#   * -Wundef catches a `#if FOO` on a macro the file never defines or
#     includes, which in the unity TU could silently pick up a macro leaked
#     by an earlier .c.
# Any diagnostic (warning or error) fails the check. Runs in well under a
# second on a multi-core machine.
#
# Usage (from the repo root, inside a pixi env that sets $CC and $PLATFORM_C):
#     bash scripts/check_tu_hygiene.sh

set -euo pipefail

cd "$(dirname "$0")/.."

: "${CC:?CC must be set (run via pixi)}"
: "${PLATFORM_C:?PLATFORM_C must be set (run via pixi)}"

. examples/tinyc/tinyc_sources.sh

FLAGS="-fsyntax-only -I corec -I . -Wmissing-prototypes -Wundef -Werror=implicit-function-declaration -Werror"

JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

# Sanity check: the unity subset must be a subset of the full native list.
for f in $UNITY_NATIVE_C_FILES; do
    case " $NATIVE_C_FILES " in
        *" $f "*) ;;
        *) echo "check_tu_hygiene: $f is in UNITY_NATIVE_C_FILES but not in NATIVE_C_FILES" >&2; exit 1 ;;
    esac
done

# Project-owned headers. Excluded on purpose:
#   * corec-stdlib/**: vendored libc replacement (separate repo, built only for
#     the wasm/selfhost targets with its own include path).
#   * tests/**, examples/tinyc/tests/**: tinyC test inputs, not part of the
#     compiler.
#   * Every header in the four globs below is currently self-contained, so no
#     header in them is excluded. If one ever has to be (e.g. an X-macro
#     include fragment meant to be #included mid-file), add it to
#     HEADER_EXCLUDES with a comment saying why.
HEADER_EXCLUDES=""
HEADERS=""
for h in *.h examples/tinyc/*.h corec/base/*.h corec/platform/*.h; do
    case " $HEADER_EXCLUDES " in
        *" $h "*) continue ;;
    esac
    HEADERS="$HEADERS $h"
done

OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/check_tu_hygiene.XXXXXX")"
trap 'rm -rf "$OUT_DIR"' EXIT

# One job per line: "<kind> <defines> <path>". <defines> uses ',' as the
# separator so each line stays three whitespace-separated fields.
{
    for f in $COREC_C_FILES $TINYC_C_FILES $NATIVE_C_FILES tests/upstream_main.c; do
        echo "c -DMLIR_API_CHECKS $f"
        echo "c -DNDEBUG $f"
    done
    echo "c -DPLATFORM_SKIP_ENTRY,-DMLIR_API_CHECKS $PLATFORM_C"
    echo "c -DPLATFORM_SKIP_ENTRY,-DNDEBUG $PLATFORM_C"
    for h in $HEADERS; do
        echo "h -DMLIR_API_CHECKS $h"
        echo "h -DNDEBUG $h"
    done
} > "$OUT_DIR/jobs"

# Each job writes its diagnostics to $OUT_DIR/<n>.log; a non-empty log or a
# non-zero exit status is a failure.
run_one() {
    kind="$1"; defs="$2"; path="$3"; out="$4"
    defs="$(echo "$defs" | tr ',' ' ')"
    if [ "$kind" = "c" ]; then
        # shellcheck disable=SC2086
        $CC $FLAGS $defs "$path" > "$out" 2>&1 || echo "(exit status $?)" >> "$out"
    else
        # shellcheck disable=SC2086
        printf '#include "%s"\n' "$path" | $CC $FLAGS -x c - > "$out" 2>&1 || echo "(exit status $?)" >> "$out"
    fi
    if [ -s "$out" ]; then
        { echo "=== FAIL: $kind $path $defs"; cat "$out"; } > "$out.fail"
    fi
}
export -f run_one
export CC FLAGS

n=0
while read -r kind defs path; do
    n=$((n + 1))
    printf '%s\0%s\0%s\0%s\0' "$kind" "$defs" "$path" "$OUT_DIR/$n.log"
done < "$OUT_DIR/jobs" | xargs -0 -n 4 -P "$JOBS" bash -c 'run_one "$@"' _

total="$(wc -l < "$OUT_DIR/jobs" | tr -d ' ')"
fails=0
for f in "$OUT_DIR"/*.fail; do
    [ -e "$f" ] || continue
    cat "$f" >&2
    fails=$((fails + 1))
done

if [ "$fails" -ne 0 ]; then
    echo "check_tu_hygiene: $fails of $total checks FAILED (each .c must compile on its own with $FLAGS; each header must be self-contained)" >&2
    exit 1
fi
echo "check_tu_hygiene: all $total checks passed (each .c compiled separately, debug + release defines; headers self-contained)"
