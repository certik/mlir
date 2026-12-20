#!/usr/bin/env bash
#
# Self-host the tinyC compiler into a native Mach-O ARM64 binary directly
# through the LLVM -> aarch64 -> Mach-O backend (single invocation, no wasm
# round-trip):
#   C -> MLIR -> llvm -> aarch64 -> Mach-O
# via `tinyc --emit=macho --macho-backend=llvm --host-platform corec/platform/platform_macos.c`.
#
# Usage:
#   selfhost_tinyc_macho_llvm.sh <INPUT_TINYC> <OUTPUT_TINYC_MACHO> <STAGE_DIR>
#
# `<INPUT_TINYC>` ending in `.wasm` is invoked via `wasmtime --dir .`.
# Anything else is invoked directly (must be an executable native
# Mach-O binary built by a prior stage).
#
# The source set mirrors `selfhost_tinyc_wasm.py` exactly so stage-2
# and stage-3 binaries can be compared bit-for-bit to verify
# self-hosting reproducibility through the llvm backend.

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: $0 INPUT_TINYC OUTPUT_TINYC_MACHO STAGE_DIR" >&2
    exit 2
fi

INPUT_TINYC="$1"
OUTPUT_MACHO="$2"
STAGE_DIR="$3"

if [ ! -e "$INPUT_TINYC" ]; then
    echo "error: input compiler not found: $INPUT_TINYC" >&2
    exit 1
fi

mkdir -p "$STAGE_DIR"

case "$INPUT_TINYC" in
    *.wasm)
        TINYC_INVOKE=(wasmtime --dir . --dir "$STAGE_DIR" "$INPUT_TINYC")
        ;;
    *)
        TINYC_INVOKE=("$INPUT_TINYC")
        ;;
esac

. examples/tinyc/tinyc_sources.sh
COREC_STDLIB_C_FILES=(
    corec-stdlib/stdlib/stdio.c
    corec-stdlib/stdlib/stdlib.c
    corec-stdlib/stdlib/printf.c
    corec-stdlib/stdlib/string_impl.c
)
MACHO_NATIVE_C_FILES=()
for f in $NATIVE_C_FILES; do
    case "$f" in
        mlir_llvm_to_x64.c|mlir_elf.c) ;;
        *) MACHO_NATIVE_C_FILES+=("$f") ;;
    esac
done
# shellcheck disable=SC2206
ALL_SOURCES=(
    $COREC_C_FILES
    "${COREC_STDLIB_C_FILES[@]}"
    $TINYC_C_FILES
    "${MACHO_NATIVE_C_FILES[@]}"
)

INCLUDES=(-I corec -I corec-stdlib/stdlib -I .)

printf '[selfhost-macho-llvm] --emit=macho --macho-backend=llvm -> %s\n' "$OUTPUT_MACHO"
"${TINYC_INVOKE[@]}" \
    --emit=macho --macho-backend=llvm \
    --host-platform corec/platform/platform_macos.c \
    "${INCLUDES[@]}" \
    -o "$OUTPUT_MACHO" \
    "${ALL_SOURCES[@]}"

chmod +x "$OUTPUT_MACHO"
ls -l "$OUTPUT_MACHO"
