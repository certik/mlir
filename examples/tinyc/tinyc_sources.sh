# Single source of truth for the C sources that make up the native tinyC
# compiler (tinyc_native, tinyc_native_opt, tinyc_release) and the per-TU
# hygiene check. Source this file from bash (paths are relative to the repo
# root):
#
#     . examples/tinyc/tinyc_sources.sh
#
# Lists are whitespace-separated strings (no file name contains spaces) so they
# can be used unquoted as `$COREC_C_FILES` or turned into arrays with
# `read -ra arr <<< "$COREC_C_FILES"`. $PLATFORM_C (from the pixi environment)
# is not part of these lists; it is always compiled with -DPLATFORM_SKIP_ENTRY.

COREC_C_FILES="corec/base/io.c corec/base/buddy.c corec/base/arena.c corec/base/scratch.c corec/base/format.c corec/base/math.c corec/base/string.c corec/base/strbuf.c corec/base/mem.c corec/base/numconv.c corec/base/assert.c corec/base/exit.c"

TINYC_C_FILES="examples/tinyc/lex.c examples/tinyc/preprocess.c examples/tinyc/parse.c examples/tinyc/emit.c examples/tinyc/driver.c"

NATIVE_C_FILES="mlir_api_impl.c mlir_op_names.c mlir_lower_to_llvm.c mlir_translate_to_llvm_ir.c mlir_translate_to_wasm.c mlir_wasm_to_wat.c mlir_wasm_to_macho.c mlir_llvm_to_wasmssa.c mlir_llvm_global_init.c mlir_wasmssa_to_wasmstack.c mlir_wasmstack_to_bin.c mlir_wasm_link.c mlir_wasm_to_wasmstack.c mlir_wasmstack_to_wasmssa.c mlir_wasmssa_to_llvm.c mlir_llvm_mem2reg.c mlir_llvm_load_cse.c mlir_llvm_arith_gvn.c mlir_llvm_dce.c mlir_llvm_opt.c mlir_regalloc.c mlir_llvm_to_aarch64.c mlir_aarch64_asm.c mlir_aarch64_to_macho.c mlir_llvm_to_x64.c mlir_elf.c tokenizer.c mlir_parser.c op_parsers.c mlir_classic_printer.c mlir_generic_printer.c mlir_lift_cf_to_scf.c"

# The hot subset of NATIVE_C_FILES that build_tinyc_release.sh #includes into
# its single ("unity") translation unit, in include order. The unity TU is:
#   all of $COREC_C_FILES, $PLATFORM_C, $UNITY_NATIVE_C_FILES, $TINYC_C_FILES
# Every file must also compile on its own (see scripts/check_tu_hygiene.sh).
UNITY_NATIVE_C_FILES="mlir_api_impl.c mlir_op_names.c mlir_lower_to_llvm.c mlir_llvm_mem2reg.c mlir_llvm_load_cse.c mlir_llvm_arith_gvn.c mlir_llvm_dce.c mlir_llvm_opt.c mlir_regalloc.c mlir_llvm_to_x64.c mlir_elf.c"

# NATIVE_C_FILES minus UNITY_NATIVE_C_FILES (cold/secondary backends, text
# parser/printer), compiled as separate translation units by the release build.
SEPARATE_NATIVE_C_FILES=""
for _tinyc_src_f in $NATIVE_C_FILES; do
    case " $UNITY_NATIVE_C_FILES " in
        *" $_tinyc_src_f "*) ;;
        *) SEPARATE_NATIVE_C_FILES="$SEPARATE_NATIVE_C_FILES $_tinyc_src_f" ;;
    esac
done
unset _tinyc_src_f
