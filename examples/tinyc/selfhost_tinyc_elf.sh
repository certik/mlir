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
    mlir_llvm_mem2reg.c
    mlir_llvm_load_cse.c
    mlir_llvm_arith_gvn.c
    mlir_llvm_dce.c
    mlir_llvm_opt.c
    mlir_regalloc.c
    mlir_llvm_to_aarch64.c
    mlir_aarch64_asm.c
    mlir_aarch64_to_macho.c
    mlir_llvm_to_x64.c
    mlir_elf.c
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
