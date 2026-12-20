#!/usr/bin/env bash
#
# Self-host the tinyC compiler into a native Linux ELF binary directly
# through the LLVM -> x86_64 -> ELF backend (single invocation, no wasm
# round-trip):
#   C -> MLIR -> llvm -> x86_64 -> ELF
# via `tinyc --emit=elf --host-platform=corec/platform/platform_linux.c`.
#
# Usage:
#   selfhost_tinyc_elf.sh <INPUT_TINYC> <OUTPUT_TINYC_ELF> <STAGE_DIR>
#
# `<INPUT_TINYC>` ending in `.wasm` is invoked via `wasmtime --dir .`.
# Anything else is invoked directly (must be an executable native tinyC
# binary built by a prior stage).

set -euo pipefail

# Run every stage with the usual 8 MiB default stack, even from a shell that
# raised it, so the self-host check catches native frames growing back to the
# point where the self-hosted compiler needs more stack.
ulimit -S -s 8192 2>/dev/null || true

if [ "$#" -ne 3 ]; then
    echo "usage: $0 INPUT_TINYC OUTPUT_TINYC_ELF STAGE_DIR" >&2
    exit 2
fi

if [ "$(uname)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
    echo "error: this self-host path is Linux/x86_64 only." >&2
    exit 1
fi

INPUT_TINYC="$1"
OUTPUT_ELF="$2"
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
# shellcheck disable=SC2206
ALL_SOURCES=(
    $COREC_C_FILES
    "${COREC_STDLIB_C_FILES[@]}"
    $TINYC_C_FILES
    $NATIVE_C_FILES
)

INCLUDES=(-I corec -I corec-stdlib/stdlib -I .)

printf '[selfhost-elf] --emit=elf -> %s\n' "$OUTPUT_ELF"
"${TINYC_INVOKE[@]}" \
    --emit=elf \
    --host-platform corec/platform/platform_linux.c \
    -DTINYC_ENABLE_ELF=1 \
    -DCOREC_STDLIB_PROVIDES_MEM=1 \
    "${INCLUDES[@]}" \
    -o "$OUTPUT_ELF" \
    "${ALL_SOURCES[@]}"

chmod +x "$OUTPUT_ELF"
ls -l "$OUTPUT_ELF"
