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

. examples/tinyc/tinyc_sources.sh

# A unity TU would happily compile a .c that only works because an earlier .c
# in the same TU defined something it never declared. Fail fast if any .c
# does not compile on its own (see scripts/check_tu_hygiene.sh).
bash scripts/check_tu_hygiene.sh

OBJ_DIR="build_release_unity"
rm -rf "$OBJ_DIR"
mkdir -p "$OBJ_DIR"

# The unity TU: corec, the platform layer, the hot native MLIR files
# ($UNITY_NATIVE_C_FILES) and the tinyC frontend, in that order. The rest of
# $NATIVE_C_FILES (cold/secondary backends, text parser/printer) is compiled
# separately below.
{
    echo "#define PLATFORM_SKIP_ENTRY 1"
    echo "#define COREC_STDLIB_PROVIDES_MEM 1"
    for f in $COREC_C_FILES "$PLATFORM_C" $UNITY_NATIVE_C_FILES $TINYC_C_FILES; do
        echo "#include \"$f\""
    done
} > "$OBJ_DIR/tinyc_unity.c"

$CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/upstream_main.o" tests/upstream_main.c
$CC $OPT_FLAGS -c -I corec -I . -o "$OBJ_DIR/tinyc_unity.o" "$OBJ_DIR/tinyc_unity.c"

EXTRA_OBJS=""
for f in $SEPARATE_NATIVE_C_FILES; do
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
