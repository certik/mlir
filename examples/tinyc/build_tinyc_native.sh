#!/usr/bin/env bash
set -e

# Build the tinyC example compiler against the NATIVE MLIR backend
# (mlir_api_impl.c) instead of upstream LLVM/MLIR. The native backend
# gets its lowering + LLVM-IR translation from mlir_lower_to_llvm.c and
# mlir_translate_to_llvm_ir.c, both written against the public
# mlir_api.h surface.
#
# Output binary: ./tinyc_native.

case "$(uname)" in
    Linux) GROUP_START="-Wl,--start-group"; GROUP_END="-Wl,--end-group" ;;
    *)     GROUP_START="";                  GROUP_END="" ;;
esac

. examples/tinyc/tinyc_sources.sh

$CC -c -g -DMLIR_API_CHECKS -I corec -I . $COREC_C_FILES $TINYC_C_FILES $NATIVE_C_FILES tests/upstream_main.c
$CC -c -g -I corec -I . -DPLATFORM_SKIP_ENTRY -DCOREC_STDLIB_PROVIDES_MEM=1 $PLATFORM_C

OBJS=""
for f in $TINYC_C_FILES $NATIVE_C_FILES $COREC_C_FILES; do
    OBJS="$OBJS $(basename "$f" .c).o"
done

$CC -g -o tinyc_native upstream_main.o $OBJS $PLATFORM_OBJ \
    $GROUP_START $GROUP_END -lm
