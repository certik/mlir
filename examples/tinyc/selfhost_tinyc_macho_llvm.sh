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

# Source set mirrors `selfhost_tinyc_wasm.py`. Keep these in sync.
COREC_C_FILES=(
    corec/base/io.c
    corec/base/buddy.c
    corec/base/arena.c
    corec/base/scratch.c
    corec/base/format.c
    corec/base/math.c
    corec/base/string.c
    corec/base/strbuf.c
    corec/base/mem.c
    corec/base/numconv.c
    corec/base/assert.c
    corec/base/exit.c
)
COREC_STDLIB_C_FILES=(
    corec-stdlib/stdlib/stdio.c
    corec-stdlib/stdlib/stdlib.c
    corec-stdlib/stdlib/printf.c
    corec-stdlib/stdlib/string_impl.c
)
TINYC_C_FILES=(
    examples/tinyc/lex.c
    examples/tinyc/preprocess.c
    examples/tinyc/parse.c
    examples/tinyc/emit.c
    examples/tinyc/driver.c
)
NATIVE_C_FILES=(
    mlir_api_impl.c
    mlir_op_names.c
    mlir_lower_to_llvm.c
    mlir_translate_to_llvm_ir.c
    mlir_translate_to_wasm.c
    mlir_wasm_to_wat.c
    mlir_wasm_to_macho.c
    mlir_llvm_to_wasmssa.c
    mlir_llvm_global_init.c
    mlir_wasmssa_to_wasmstack.c
    mlir_wasmstack_to_bin.c
    mlir_wasm_link.c
    mlir_wasm_to_wasmstack.c
    mlir_wasmstack_to_wasmssa.c
    mlir_wasmssa_to_llvm.c
    mlir_llvm_mem2reg.c mlir_llvm_load_cse.c mlir_llvm_arith_gvn.c mlir_llvm_dce.c
    mlir_llvm_opt.c
    mlir_regalloc.c
    mlir_llvm_to_aarch64.c
    mlir_aarch64_asm.c
    mlir_aarch64_to_macho.c
    tokenizer.c
    mlir_parser.c
    op_parsers.c
    mlir_classic_printer.c
    mlir_generic_printer.c
    mlir_lift_cf_to_scf.c
)
ALL_SOURCES=(
    "${COREC_C_FILES[@]}"
    "${COREC_STDLIB_C_FILES[@]}"
    "${TINYC_C_FILES[@]}"
    "${NATIVE_C_FILES[@]}"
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
