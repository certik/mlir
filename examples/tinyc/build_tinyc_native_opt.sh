#!/usr/bin/env bash
set -e

# Optimized build of the tinyC example compiler against the NATIVE MLIR
# backend (mlir_api_impl.c). Mirrors build_tinyc_native.sh but compiles
# with -O3 -flto -DNDEBUG to produce the fastest possible binary. Used
# by the bench_tinyc_compile benchmark to measure raw native-pipeline
# throughput.
#
# Output binary: ./tinyc_native_opt.

case "$(uname)" in
    Linux) GROUP_START="-Wl,--start-group"; GROUP_END="-Wl,--end-group" ;;
    *)     GROUP_START="";                  GROUP_END="" ;;
esac

OPT_FLAGS="-O3 -DNDEBUG -flto -march=native"

. examples/tinyc/tinyc_sources.sh

OBJ_DIR="build_opt_native"
rm -rf "$OBJ_DIR"
mkdir -p "$OBJ_DIR"

$CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/upstream_main.o" tests/upstream_main.c
OBJS=""
for f in $TINYC_C_FILES $NATIVE_C_FILES $COREC_C_FILES; do
    base="$(basename "$f" .c).o"
    $CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/$base" "$f"
    OBJS="$OBJS $OBJ_DIR/$base"
done
$CC $OPT_FLAGS -c -I corec -I . -DPLATFORM_SKIP_ENTRY -DCOREC_STDLIB_PROVIDES_MEM=1 -o "$OBJ_DIR/$PLATFORM_OBJ" $PLATFORM_C

$CC $OPT_FLAGS -o tinyc_native_opt \
    "$OBJ_DIR"/upstream_main.o $OBJS "$OBJ_DIR"/$PLATFORM_OBJ \
    $GROUP_START $GROUP_END -lm

echo "Built tinyc_native_opt with -O3 -flto."
ls -l tinyc_native_opt
