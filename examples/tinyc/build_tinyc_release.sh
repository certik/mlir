#!/usr/bin/env bash
set -e

# Release build of the tinyC compiler using single-TU ("unity") compilation for
# the entire hot compilation pipeline (corec + mlir_api_impl.c + MLIR lowering,
# LLVM opt passes, regalloc, x64/ELF backend + tinyC frontend). Because
# mlir_api_impl.c is #included in the same translation unit as all callers,
# every MLIR C-API accessor and builder is inlined directly at -O3 without
# requiring LTO.
#
# Output binary: ./tinyc_release.

case "$(uname)" in
    Linux) GROUP_START="-Wl,--start-group"; GROUP_END="-Wl,--end-group" ;;
    *)     GROUP_START="";                  GROUP_END="" ;;
esac

OPT_FLAGS="-O3 -DNDEBUG -march=native"

# Cold/secondary backends and text parser/printer compiled separately.
EXTRA_C_FILES="mlir_translate_to_llvm_ir.c mlir_translate_to_wasm.c mlir_wasm_to_wat.c mlir_wasm_to_macho.c mlir_llvm_to_wasmssa.c mlir_llvm_global_init.c mlir_wasmssa_to_wasmstack.c mlir_wasmstack_to_bin.c mlir_wasm_link.c mlir_wasm_to_wasmstack.c mlir_wasmstack_to_wasmssa.c mlir_wasmssa_to_llvm.c mlir_llvm_to_aarch64.c mlir_aarch64_asm.c mlir_aarch64_to_macho.c tokenizer.c mlir_parser.c op_parsers.c mlir_classic_printer.c mlir_generic_printer.c mlir_lift_cf_to_scf.c"

OBJ_DIR="build_release_unity"
rm -rf "$OBJ_DIR"
mkdir -p "$OBJ_DIR"

cat > "$OBJ_DIR/tinyc_unity.c" <<EOF
#define PLATFORM_SKIP_ENTRY 1
#include "corec/base/io.c"
#include "corec/base/buddy.c"
#include "corec/base/arena.c"
#include "corec/base/scratch.c"
#include "corec/base/format.c"
#include "corec/base/math.c"
#include "corec/base/string.c"
#include "corec/base/strbuf.c"
#include "corec/base/mem.c"
#include "corec/base/numconv.c"
#include "corec/base/assert.c"
#include "corec/base/exit.c"
#include "$PLATFORM_C"
#include "mlir_api_impl.c"
#include "mlir_op_names.c"
#include "mlir_lower_to_llvm.c"
#include "mlir_llvm_mem2reg.c"
#include "mlir_llvm_load_cse.c"
#include "mlir_llvm_arith_gvn.c"
#include "mlir_llvm_dce.c"
#include "mlir_llvm_opt.c"
#include "mlir_regalloc.c"
#include "mlir_llvm_to_x64.c"
#include "mlir_elf.c"
#include "examples/tinyc/lex.c"
#include "examples/tinyc/preprocess.c"
#include "examples/tinyc/parse.c"
#include "examples/tinyc/emit.c"
#include "examples/tinyc/driver.c"
EOF

$CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/upstream_main.o" tests/upstream_main.c
$CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/tinyc_unity.o" "$OBJ_DIR/tinyc_unity.c"

EXTRA_OBJS=""
for f in $EXTRA_C_FILES; do
    base="$(basename "$f" .c).o"
    $CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/$base" "$f"
    EXTRA_OBJS="$EXTRA_OBJS $OBJ_DIR/$base"
done

$CC $OPT_FLAGS -o tinyc_release \
    "$OBJ_DIR/upstream_main.o" \
    "$OBJ_DIR/tinyc_unity.o" \
    $EXTRA_OBJS \
    $GROUP_START $GROUP_END -lm

echo "Built tinyc_release (single-TU -O3 -march=native)."
ls -l tinyc_release
