// Agnostic C port of upstream MLIR's transformCFGToSCF
// (mlir/lib/Transforms/Utils/CFGToSCF.cpp). Plays the role of upstream's
// `ControlFlowToSCFTransformation` (specifically the wasm-flavored
// variant defined in mlir_api_impl_upstream.cpp's `CFGToSCFForWasm`)
// while running against either backend through the mlir_api.h surface.
//
// The CFG to lift is expressed either with cf.br / cf.cond_br / cf.switch or
// (MLIR_LiftCfToScfOptions.llvm_cfg) with llvm.br / llvm.cond_br /
// llvm.switch; the comments below say "cf.*" for both. The wasm backend
// (mlir_llvm_to_wasmssa.c) is the in-tree user and runs the LLVM flavour on
// its LLVM-dialect-only input.
//
// Algorithm reference: Bahmann, Reissmann, Jahre, Meyer (2015), "Perfect
// Reconstructability of Control Flow from Demand Dependence Graphs",
// ACM TACO 11(4):66. https://doi.org/10.1145/2693261
//
// Layout (~3260 LOC). The big pieces, in order:
//   - Edge / EdgeMultiplexer scaffolding (M3-M4).
//   - cf.* / scf.* op constructor helpers.
//   - get_switch_value / get_undef_value (cached i32-const / typed
//     zero hoisted to the function's entry block).
//   - Tarjan SCC analysis + cycle edge classification.
//   - Cooper-Harvey-Kennedy iterative dominance.
//   - create_single_exit_blocks_for_return_like_into  (M5).
//   - transform_to_reduce_loop  (ctx, LCSSA-like SSA escape fixup, M6).
//   - transform_cycles_to_scf_loops  (ctx, M7: SCC -> scf.while).
//   - transform_to_structured_cf_branches  (ctx, M8: cf.cond_br -> scf.if,
//     cf.switch -> scf.index_switch, + inline continuation synthesis
//     for nested arms that all terminate cleanly).
//   - transform_cfg_to_scf_region (ctx, M9 worklist driver).
//   - walk_and_transform_regions (ctx, post-order walk over every op-region).
//   - erase_unreachable_blocks.
//
// See `mlir_lift_cf_to_scf.h` for the documented limitations.

#include "mlir_lift_cf_to_scf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <base/arena.h>
#include <base/format.h>
#include <base/io.h>
#include <base/scratch.h>
#include <base/string.h>
#include <platform/platform.h>

// ============================================================================
// Edge: (from_block, successor_index). Mirrors upstream's `Edge` class.
// ============================================================================
typedef struct {
    MLIR_BlockHandle from_block;
    size_t           succ_idx;
} Edge;

// File-scope helper structs (tinyC parser does not support function-local
// type declarations, so these are pulled up to translation-unit scope).
typedef struct { size_t v; size_t next_succ; size_t n_succ; } SccFrame;
typedef struct { MLIR_BlockHandle block; MLIR_OpHandle term; } ExitTermRec;
typedef struct {
    MLIR_BlockHandle block;
    MLIR_ValueHandle *vals;
    size_t n_vals;
} EmptyBlockRec;
typedef struct { MLIR_OpHandle op; size_t succ_idx; } PredRec;

static MLIR_BlockHandle edge_successor(MLIR_Context *ctx, Edge e) {
    MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, e.from_block);
    if (term == MLIR_INVALID_HANDLE) return MLIR_INVALID_HANDLE;
    return MLIR_GetOpSuccessor(ctx, term, e.succ_idx);
}

// Forward declarations for cross-references between EdgeMultiplexer and
// LiftState. Full definitions appear below.
typedef struct LiftState_S       LiftState;
typedef struct TypedValueEntry_S TypedValueEntry;

// ============================================================================
// Switch value / undef value caches. Mirror the typedUndefCache and
// switchValueCache lambdas of transformCFGToSCF in CFGToSCF.cpp:1309-1338.
// ============================================================================
struct TypedValueEntry_S {
    MLIR_TypeHandle  type;
    MLIR_ValueHandle value;
};

struct LiftState_S {
    MLIR_Context     *ctx;
    Arena            *arena;
    MLIR_OpHandle     fn_op;        // func.func or llvm.func being processed
    MLIR_BlockHandle  entry_block;  // first block of the region under lift
    MLIR_TypeHandle   i32_ty;       // cached i32 type
    MLIR_LocationHandle unk_loc;    // cached unknown location
    // Dialect of the branch ops this lift reads and synthesizes: false for
    // cf.br / cf.cond_br / cf.switch, true for llvm.br / llvm.cond_br /
    // llvm.switch (see MLIR_LiftCfToScfOptions).
    bool              llvm_cfg;

    // Cached llvm.mlir.constant of i32 for switch flag values.
    MLIR_ValueHandle *switch_value_cache;
    size_t            switch_value_cache_n;
    size_t            switch_value_cache_cap;

    // Cached llvm.mlir.undef per type.
    TypedValueEntry  *undef_cache;
    size_t            undef_cache_n;
    size_t            undef_cache_cap;

    // Monotonically-increasing counter for fresh `%lift_N` SSA names.
    // Lives per-LiftState so each function gets a private counter and the
    // implementation is reentrant-safe in principle (the driver is still
    // single-threaded today, but this avoids a hidden file-scope global).
    uint64_t          ssa_counter;
};

static MLIR_ValueHandle get_switch_value(LiftState *st, unsigned v);
static MLIR_ValueHandle get_undef_value(LiftState *st, MLIR_TypeHandle ty);
static string           fresh_ssa_name(LiftState *st);
static void             lift_state_init(LiftState *st, MLIR_Context *ctx,
                                        Arena *arena, MLIR_OpHandle fn_op,
                                        MLIR_BlockHandle entry_block);

// Forward declaration of branch op constructor used by EdgeMultiplexer
// (defined further down with the other op constructors).
static MLIR_OpHandle create_cf_switch_in_block(MLIR_Context *ctx, Arena *arena,
                                               bool llvm_cfg,
                                               MLIR_BlockHandle in_block,
                                               MLIR_ValueHandle flag,
                                               MLIR_BlockHandle dflt_dst,
                                               MLIR_ValueHandle *dflt_args, size_t n_dflt_args,
                                               const int32_t *case_values,
                                               MLIR_BlockHandle *case_dsts,
                                               MLIR_ValueHandle **case_args,
                                               size_t *n_case_args,
                                               size_t n_cases,
                                               MLIR_LocationHandle loc);

static MLIR_OpHandle create_cf_cond_br_in_block(MLIR_Context *ctx, Arena *arena,
                                                bool llvm_cfg,
                                                MLIR_BlockHandle in_block,
                                                MLIR_ValueHandle cond,
                                                MLIR_BlockHandle t_dst,
                                                MLIR_ValueHandle *t_args, size_t n_t_args,
                                                MLIR_BlockHandle f_dst,
                                                MLIR_ValueHandle *f_args, size_t n_f_args,
                                                MLIR_LocationHandle loc);

static MLIR_OpHandle create_scf_yield(MLIR_Context *ctx, Arena *arena,
                                      MLIR_BlockHandle in_block,
                                      MLIR_ValueHandle *args, size_t n_args,
                                      MLIR_LocationHandle loc);

static MLIR_OpHandle create_scf_condition(MLIR_Context *ctx, Arena *arena,
                                          MLIR_BlockHandle in_block,
                                          MLIR_ValueHandle cond,
                                          MLIR_ValueHandle *payload, size_t n_payload,
                                          MLIR_LocationHandle loc);

// ============================================================================
// EdgeMultiplexer (port of CFGToSCF.cpp:212-387).
//
// A multiplexer takes N "entry edges" (each leading to one of several
// distinct entry blocks) and funnels them through a single new
// multiplexer block carrying:
//   - the UNION of all distinct entry blocks' arguments,
//   - optionally a discriminator i32 arg (only when >1 distinct entries),
//   - optionally `n_extra_args` extra args at the end (for the latch case
//     where we add a `shouldRepeat` flag).
//
// edge_multiplexer_redirect_edge(ctx) retargets an existing edge to the
// multiplexer, passing the original successor operands into THIS edge's
// slot of the union and undef into all other slots.
//
// edge_multiplexer_create_switch(ctx) emits a cf.switch in the SUPPLIED
// destination block (typically the multiplexer block itself, or a
// downstream exit-dispatch block) that dispatches to the original
// successors based on the discriminator.
// ============================================================================
typedef struct {
    MLIR_BlockHandle  mux_block;
    // Distinct entry-block list. block_arg_off[i] is the offset in
    // `mux_block`'s arg list where the args of `entries[i]` start.
    MLIR_BlockHandle *entries;
    size_t           *block_arg_off;
    size_t            n_entries;
    // Index of the discriminator in mux_block's args, or SIZE_MAX if
    // single-entry (no discriminator needed).
    size_t            discriminator_idx;
    // Number of extra args appended at the very end of mux_block's args.
    size_t            n_extra_args;
    // Cached getters.
    LiftState        *st;
} EdgeMultiplexer;

// Find the index in `m->entries` of the given block, or SIZE_MAX.
static size_t edge_multiplexer_entry_index(const EdgeMultiplexer *m,
                                           MLIR_BlockHandle block) {
    for (size_t i = 0; i < m->n_entries; ++i) {
        if (m->entries[i] == block) return i;
    }
    return SIZE_MAX;
}

// Copy block_arg types from `src` into `dst`. Mirrors upstream's
// `addBlockArgumentsFromOther`.
static void mux_copy_block_args(MLIR_Context *ctx,
                                MLIR_BlockHandle dst, MLIR_BlockHandle src,
                                MLIR_LocationHandle loc) {
    size_t n = MLIR_GetBlockNumArgs(ctx, src);
    for (size_t i = 0; i < n; ++i) {
        MLIR_ValueHandle a = MLIR_GetBlockArg(ctx, src, i);
        MLIR_AddBlockArgument(ctx, dst, MLIR_GetValueType(ctx, a), loc);
    }
}

// Construct a multiplexer block targeted by all edges in `entry_blocks`
// (which may contain duplicates — the multiplexer only allocates one
// slot per distinct entry block). `n_extra_args` is the number of extra
// args (e.g. 1 for the latch's shouldRepeat flag); the types of these
// extras are i32 by convention (matches what
// `create_single_exiting_latch` needs).
//
// The new block is inserted immediately AFTER the first entry block in
// the parent region.
//
// Note: this only constructs the multiplexer. Use
// `edge_multiplexer_redirect_edge` to actually route an existing edge
// to it, and `edge_multiplexer_create_switch` to install the dispatch
// in a downstream block.
static EdgeMultiplexer edge_multiplexer_create(MLIR_Context *ctx, LiftState *st,
                                               MLIR_LocationHandle loc,
                                               const MLIR_BlockHandle *entry_blocks,
                                               size_t n_entries_in,
                                               size_t n_extra_args) {
    EdgeMultiplexer m = {0};
    m.st = st;
    m.discriminator_idx = SIZE_MAX;
    m.n_extra_args = n_extra_args;
    m.mux_block = MLIR_CreateBlock(st->ctx);

    // Insert the mux block right after the first entry block in its
    // parent region. (The parent is shared by all entry blocks.)
    MLIR_RegionHandle parent_region = MLIR_GetBlockParentRegion(ctx, entry_blocks[0]);
    MLIR_InsertRegionBlockAfter(st->ctx, parent_region, m.mux_block, entry_blocks[0]);

    // Deduplicate entry blocks while preserving insertion order, and
    // record the arg offset for each distinct entry block.
    m.entries = arena_new_array(st->arena, MLIR_BlockHandle, n_entries_in ? n_entries_in : 1);
    m.block_arg_off = arena_new_array(st->arena, size_t, n_entries_in ? n_entries_in : 1);
    size_t current_offset = 0;
    for (size_t i = 0; i < n_entries_in; ++i) {
        MLIR_BlockHandle b = entry_blocks[i];
        // Skip if already inserted.
        if (edge_multiplexer_entry_index(&m, b) != SIZE_MAX) continue;
        m.entries[m.n_entries] = b;
        m.block_arg_off[m.n_entries] = current_offset;
        m.n_entries++;
        mux_copy_block_args(st->ctx, m.mux_block, b, loc);
        current_offset += MLIR_GetBlockNumArgs(ctx, b);
    }

    // Add a discriminator if there is more than one distinct entry.
    if (m.n_entries > 1) {
        MLIR_AddBlockArgument(st->ctx, m.mux_block, st->i32_ty, loc);
        m.discriminator_idx = current_offset;
        current_offset += 1;
    }

    // Add the extra args (i32 each).
    for (size_t i = 0; i < n_extra_args; ++i) {
        MLIR_AddBlockArgument(st->ctx, m.mux_block, st->i32_ty, loc);
    }

    return m;
}

// Redirect the given edge to the multiplexer block. The edge's
// successor MUST be one of the entries passed to
// edge_multiplexer_create. `extra_args` provides values for the extra
// slots (must have exactly m.n_extra_args entries).
static void edge_multiplexer_redirect_edge(MLIR_Context *ctx, EdgeMultiplexer *m, Edge edge,
                                           MLIR_ValueHandle *extra_args,
                                           size_t n_extra_args_in) {
    if (n_extra_args_in != m->n_extra_args) return;
    MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, edge.from_block);
    if (term == MLIR_INVALID_HANDLE) return;
    MLIR_BlockHandle orig_succ = MLIR_GetOpSuccessor(ctx, term, edge.succ_idx);
    size_t entry_idx = edge_multiplexer_entry_index(m, orig_succ);
    if (entry_idx == SIZE_MAX) return;

    size_t n_mux_args = MLIR_GetBlockNumArgs(ctx, m->mux_block);
    size_t my_off     = m->block_arg_off[entry_idx];
    size_t my_n_args  = MLIR_GetBlockNumArgs(ctx, m->entries[entry_idx]);
    size_t extra_off  = n_mux_args - m->n_extra_args;

    // Capture original successor operands before mutation.
    size_t n_orig = MLIR_GetOpNumSuccessorOperands(ctx, term, edge.succ_idx);
    MLIR_ValueHandle *orig = n_orig
        ? arena_new_array(m->st->arena, MLIR_ValueHandle, n_orig) : NULL;
    for (size_t i = 0; i < n_orig; ++i) {
        orig[i] = MLIR_GetOpSuccessorOperand(ctx, term, edge.succ_idx, i);
    }

    // Build new operand list of length n_mux_args.
    MLIR_ValueHandle *new_ops = n_mux_args
        ? arena_new_array(m->st->arena, MLIR_ValueHandle, n_mux_args) : NULL;
    for (size_t i = 0; i < n_mux_args; ++i) {
        if (i >= my_off && i < my_off + my_n_args) {
            // Original arg slot.
            size_t local = i - my_off;
            new_ops[i] = (local < n_orig) ? orig[local]
                                          : get_undef_value(m->st, MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, m->mux_block, i)));
            continue;
        }
        if (m->discriminator_idx != SIZE_MAX && i == m->discriminator_idx) {
            new_ops[i] = get_switch_value(m->st, (unsigned)entry_idx);
            continue;
        }
        if (i >= extra_off) {
            new_ops[i] = extra_args[i - extra_off];
            continue;
        }
        // Other entry's slot or padding: undef.
        new_ops[i] = get_undef_value(m->st, MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, m->mux_block, i)));
    }

    // Apply.
    MLIR_SetOpSuccessor(m->st->ctx, term, edge.succ_idx, m->mux_block);
    MLIR_SetOpSuccessorOperands(m->st->ctx, term, edge.succ_idx, new_ops, n_mux_args);
}

// Emit a cf.switch in `in_block` that dispatches to the original
// successors of the multiplexer (excluding any blocks in `excluded`).
// The switch reads the discriminator block-arg (or, if no
// discriminator, a freshly-built constant 0 that effectively forces
// the default arm). `in_block` MUST be dominated by the multiplexer
// block — typically it IS the multiplexer block, or the latch's exit
// block in createSingleExitingLatch.
static void edge_multiplexer_create_switch(MLIR_Context *ctx, EdgeMultiplexer *m,
                                           MLIR_BlockHandle in_block,
                                           MLIR_LocationHandle loc,
                                           const MLIR_BlockHandle *excluded,
                                           size_t n_excluded) {
    // Decide which entries to dispatch.
    MLIR_BlockHandle *case_dsts = arena_new_array(m->st->arena, MLIR_BlockHandle, m->n_entries);
    MLIR_ValueHandle **case_args = arena_new_array(m->st->arena, MLIR_ValueHandle *, m->n_entries);
    size_t *n_case_args = arena_new_array(m->st->arena, size_t, m->n_entries);
    int32_t *case_values = arena_new_array(m->st->arena, int32_t, m->n_entries);
    size_t n_pick = 0;
    for (size_t i = 0; i < m->n_entries; ++i) {
        bool skip = false;
        for (size_t j = 0; j < n_excluded; ++j) {
            if (m->entries[i] == excluded[j]) { skip = true; break; }
        }
        if (skip) continue;
        size_t off = m->block_arg_off[i];
        size_t na  = MLIR_GetBlockNumArgs(ctx, m->entries[i]);
        MLIR_ValueHandle *args = na ? arena_new_array(m->st->arena, MLIR_ValueHandle, na) : NULL;
        for (size_t k = 0; k < na; ++k) {
            args[k] = MLIR_GetBlockArg(ctx, m->mux_block, off + k);
        }
        case_dsts[n_pick] = m->entries[i];
        case_args[n_pick] = args;
        n_case_args[n_pick] = na;
        case_values[n_pick] = (int32_t)i;
        n_pick++;
    }

    // Need at least one survivor.
    if (n_pick == 0) return;

    // Decide discriminator value.
    MLIR_ValueHandle disc_v;
    if (m->discriminator_idx != SIZE_MAX) {
        disc_v = MLIR_GetBlockArg(ctx, m->mux_block, m->discriminator_idx);
    } else {
        disc_v = get_switch_value(m->st, 0);
    }

    // The LAST surviving entry becomes the default case.
    MLIR_BlockHandle dflt_dst = case_dsts[n_pick - 1];
    MLIR_ValueHandle *dflt_args = case_args[n_pick - 1];
    size_t n_dflt = n_case_args[n_pick - 1];
    n_pick -= 1;

    create_cf_switch_in_block(m->st->ctx, m->st->arena, m->st->llvm_cfg,
                              in_block, disc_v,
                              dflt_dst, dflt_args, n_dflt,
                              case_values, case_dsts, case_args, n_case_args,
                              n_pick, loc);
}


// Forward declarations for the cached value providers + lift-state init.
// Implementations live near the bottom of the file alongside the cache
// invalidation policy.
static MLIR_ValueHandle get_switch_value(LiftState *st, unsigned v);
static MLIR_ValueHandle get_undef_value(LiftState *st, MLIR_TypeHandle ty);

// ============================================================================
// Helper: append a fresh cf.br op to the end of `in_block` jumping to
// `dst` with `args` as branch operands.
// ============================================================================
static MLIR_OpHandle create_cf_br_in_block(MLIR_Context *ctx, Arena *arena,
                                           bool llvm_cfg,
                                           MLIR_BlockHandle in_block,
                                           MLIR_BlockHandle dst,
                                           MLIR_ValueHandle *args, size_t n_args,
                                           MLIR_LocationHandle loc) {
    (void)arena;
    MLIR_Builder b = MLIR_BuilderAtEnd(ctx, in_block);
    b.loc = loc;
    MLIR_OpHandle op = MLIR_BuildBr(&b, llvm_cfg ? OP_TYPE_LLVM_BR : OP_TYPE_CF_BR,
                                    dst, args, (uint32_t)n_args);
    return op;
}

// ============================================================================
// ReturnLikeExitCombiner port (CFGToSCF.cpp:417-466). Two return-like
// terminators are "equivalent" if they have the same op type and the same
// operand-type signature. (tinyc's universe: func.return / llvm.return,
// where every return inside a function shares one operand-type
// signature, so each function collapses to one shared exit block.)
// ============================================================================
typedef struct {
    MLIR_OpType       op_type;
    MLIR_TypeHandle  *operand_types;  // arena-owned
    size_t            n_operand_types;
    MLIR_BlockHandle  exit_block;
    MLIR_OpHandle     exit_terminator; // the moved-in return op
} CombinerEntry;

typedef struct {
    CombinerEntry *entries;
    size_t         n_entries;
    size_t         cap;
    MLIR_RegionHandle region;
    Arena         *arena;
    bool           llvm_cfg;      // branch-op dialect (see LiftState)
} Combiner;

static bool combiner_signature_matches(MLIR_Context *ctx, const CombinerEntry *e,
                                       MLIR_OpHandle op) {
    if (e->op_type != MLIR_GetOpType(ctx, op)) return false;
    size_t no = MLIR_GetOpNumOperands(ctx, op);
    if (no != e->n_operand_types) return false;
    for (size_t i = 0; i < no; ++i) {
        MLIR_ValueHandle v = MLIR_GetOpOperand(ctx, op, i);
        if (MLIR_GetValueType(ctx, v) != e->operand_types[i]) return false;
    }
    return true;
}

static CombinerEntry *combiner_find(MLIR_Context *ctx, Combiner *c, MLIR_OpHandle op) {
    for (size_t i = 0; i < c->n_entries; ++i) {
        if (combiner_signature_matches(ctx, &c->entries[i], op))
            return &c->entries[i];
    }
    return NULL;
}

static CombinerEntry *combiner_add_new(MLIR_Context *ctx, Combiner *c,
                                       MLIR_OpHandle return_op) {
    if (c->n_entries == c->cap) {
        size_t new_cap = c->cap ? c->cap * 2 : 4;
        CombinerEntry *new_arr = arena_new_array(c->arena, CombinerEntry, new_cap);
        if (c->entries)
            memcpy(new_arr, c->entries, sizeof(CombinerEntry) * c->n_entries);
        c->entries = new_arr;
        c->cap = new_cap;
    }
    CombinerEntry *e = &c->entries[c->n_entries++];
    e->op_type = MLIR_GetOpType(ctx, return_op);
    e->n_operand_types = MLIR_GetOpNumOperands(ctx, return_op);
    e->operand_types = e->n_operand_types
        ? arena_new_array(c->arena, MLIR_TypeHandle, e->n_operand_types)
        : NULL;
    for (size_t i = 0; i < e->n_operand_types; ++i) {
        e->operand_types[i] = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, return_op, i));
    }
    e->exit_block = MLIR_CreateBlock(ctx);
    e->exit_terminator = MLIR_INVALID_HANDLE;
    MLIR_LocationHandle loc = MLIR_GetOpLocation(ctx, return_op);
    // Add a block argument for each operand type.
    for (size_t i = 0; i < e->n_operand_types; ++i) {
        MLIR_AddBlockArgument(ctx, e->exit_block, e->operand_types[i], loc);
    }
    MLIR_InsertRegionBlockBefore(ctx, c->region, e->exit_block, MLIR_INVALID_HANDLE);
    return e;
}

// Replace `return_op` (located at the end of its block) with a cf.br to
// the matching shared exit block, forwarding the original operands.
// First occurrence of a signature creates the exit block and moves the
// return op there; subsequent occurrences just create the cf.br and
// erase the local return op.
static void combiner_combine_exit(MLIR_Context *ctx, Combiner *c,
                                  MLIR_OpHandle return_op) {
    MLIR_BlockHandle from_block = MLIR_INVALID_HANDLE;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, c->region);
    for (size_t bi = 0; bi < nb && from_block == MLIR_INVALID_HANDLE; ++bi) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, c->region, bi);
        size_t no = MLIR_GetBlockNumOps(ctx, b);
        for (size_t oi = 0; oi < no; ++oi) {
            if (MLIR_GetBlockOp(ctx, b, oi) == return_op) {
                from_block = b;
                break;
            }
        }
    }
    if (from_block == MLIR_INVALID_HANDLE) return;

    MLIR_LocationHandle loc = MLIR_GetOpLocation(ctx, return_op);
    size_t n_ops = MLIR_GetOpNumOperands(ctx, return_op);
    MLIR_ValueHandle *operands = n_ops
        ? arena_new_array(c->arena, MLIR_ValueHandle, n_ops) : NULL;
    for (size_t i = 0; i < n_ops; ++i) {
        operands[i] = MLIR_GetOpOperand(ctx, return_op, i);
    }

    CombinerEntry *e = combiner_find(ctx, c, return_op);
    bool inserted = (e == NULL);
    if (inserted) {
        e = combiner_add_new(ctx, c, return_op);
    }

    // The return op is still at the end of `from_block`. Erase it, then
    // append the cf.br.
    MLIR_EraseOp(ctx, return_op);
    create_cf_br_in_block(ctx, c->arena, c->llvm_cfg, from_block,
                          e->exit_block, operands, n_ops, loc);

    if (inserted) {
        // First occurrence: install a fresh return op in the new exit
        // block whose operands are the exit block's arguments. We don't
        // need to "move" the original — we already erased it; just
        // synthesize a new one of the same op type with the same operand
        // count. For tinyc the universe is {func.return, llvm.return}, both
        // of which take only operands and no attributes/results.
        MLIR_ValueHandle *args = e->n_operand_types
            ? arena_new_array(c->arena, MLIR_ValueHandle, e->n_operand_types)
            : NULL;
        for (size_t i = 0; i < e->n_operand_types; ++i) {
            args[i] = MLIR_GetBlockArg(ctx, e->exit_block, i);
        }
        MLIR_OpSpec ret_spec = {0};
        ret_spec.type = e->op_type;
        ret_spec.operands = args;
        ret_spec.n_operands = (uint32_t)e->n_operand_types;
        ret_spec.loc = loc;
        MLIR_OpHandle new_ret = MLIR_CreateOpFromSpec(ctx, &ret_spec);
        MLIR_AppendBlockOp(ctx, e->exit_block, new_ret);
        e->exit_terminator = new_ret;
    }
}

// Top-level driver: scan every block of `region`; for each block with no
// successors (block ending in a return-like op), funnel through the
// combiner. Mirrors CFGToSCF.cpp:1221-1234.
//
// The combiner is reset whenever `region` differs from the region it was
// last keyed against. This keeps exit_blocks region-scoped: a func.return
// in region X must never be redirected (via cf.br) to an exit_block that
// lives in region Y, since cf.br cannot cross region boundaries.
static void create_single_exit_blocks_for_return_like_into(MLIR_Context *ctx,
                                                            Arena *arena,
                                                            MLIR_RegionHandle region,
                                                            Combiner *c) {
    if (c->region != region) {
        c->entries = NULL;
        c->n_entries = 0;
        c->cap = 0;
    }
    c->region = region;
    c->arena = arena;

    // Snapshot blocks first (the loop mutates the region by appending
    // new exit blocks at the end).
    size_t snapshot_n = MLIR_GetRegionNumBlocks(ctx, region);
    MLIR_BlockHandle *snapshot = arena_new_array(arena, MLIR_BlockHandle,
                                                 snapshot_n ? snapshot_n : 1);
    for (size_t i = 0; i < snapshot_n; ++i) {
        snapshot[i] = MLIR_GetRegionBlock(ctx, region, i);
    }

    for (size_t i = 0; i < snapshot_n; ++i) {
        MLIR_BlockHandle b = snapshot[i];
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term == MLIR_INVALID_HANDLE) continue;
        if (MLIR_GetOpNumSuccessors(ctx, term) != 0) continue;
        // Only act on the recognized return-like ops; leave other
        // zero-successor terminators (e.g. cf.assert, unreachable) alone.
        // We also funnel scf.yield for sub-regions (else of scf.if etc.)
        // so the inner cf.cond_br chain has a single continuation block.
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt != OP_TYPE_FUNC_RETURN && tt != OP_TYPE_LLVM_RETURN &&
            tt != OP_TYPE_SCF_YIELD) continue;
        combiner_combine_exit(ctx, c, term);
    }
}

// Note: create_single_exit_blocks_for_return_like_into is the workhorse;
// the no-`_into` variant existed for the legacy pattern-based lifter and
// has been removed along with that path.

// ============================================================================
// createSingleEntryBlock + createSingleExitingLatch  (CFGToSCF.cpp:513-635).
//
// `create_single_entry_block` funnels N entry edges of a region (e.g. all
// edges entering a cycle) through a single synthetic block carrying the
// union of distinct-entry args + an i32 discriminator. Returns the
// EdgeMultiplexer that owns the synthetic block.
//
// `create_single_exiting_latch` turns a multi-back-edge / multi-exit-edge
// loop into a structured one with exactly one back edge and one exit edge
// originating from a freshly-built latch block. The latch carries a
// `shouldRepeat: i32` discriminator passed by every redirected edge:
//   - back edges pass shouldRepeat=1, exit edges pass shouldRepeat=0.
// The latch branches on shouldRepeat to either the loop header (one back
// edge) or to a separate exit block which then dispatches by switch to the
// original exit destinations.
// ============================================================================
typedef struct {
    MLIR_BlockHandle latch_block;
    MLIR_ValueHandle condition;     // i32 'shouldRepeat'
    MLIR_BlockHandle exit_block;
    bool             ok;
} StructuredLoopProps;

static EdgeMultiplexer create_single_entry_block(MLIR_Context *ctx, LiftState *st,
                                                 const Edge *entry_edges,
                                                 size_t n_entry_edges,
                                                 MLIR_LocationHandle loc) {
    MLIR_BlockHandle *succs = arena_new_array(st->arena, MLIR_BlockHandle,
                                              n_entry_edges ? n_entry_edges : 1);
    for (size_t i = 0; i < n_entry_edges; ++i) {
        succs[i] = edge_successor(ctx, entry_edges[i]);
    }

    EdgeMultiplexer m = edge_multiplexer_create(ctx, st, loc, succs, n_entry_edges,
                                                /*n_extra_args=*/0);

    for (size_t i = 0; i < n_entry_edges; ++i) {
        edge_multiplexer_redirect_edge(ctx, &m, entry_edges[i], NULL, 0);
    }

    edge_multiplexer_create_switch(ctx, &m, m.mux_block, loc,
                                   /*excluded=*/NULL, /*n_excluded=*/0);
    return m;
}

// Emit a return-like terminator carrying undef values for each result of
// the surrounding function. Used as the fallback terminator for the
// statically-infinite-loop case in create_single_exiting_latch. Mirrors
// CFGToSCFForWasm::createUnreachableTerminator in mlir_api_impl_upstream.cpp.
static MLIR_OpHandle create_unreachable_terminator(MLIR_Context *ctx, LiftState *st,
                                                   MLIR_BlockHandle block,
                                                   MLIR_LocationHandle loc) {
    bool is_llvm = MLIR_GetOpType(ctx, st->fn_op) == OP_TYPE_LLVM_FUNC;

    MLIR_AttributeHandle ty_attr =
        MLIR_GetOpAttr(ctx, st->fn_op, MLIR_KEY_FUNCTION_TYPE);
    MLIR_TypeHandle fn_ty = (ty_attr == MLIR_INVALID_HANDLE)
        ? MLIR_INVALID_HANDLE : MLIR_GetAttributeType(ctx, ty_attr);
    size_t n_res = (fn_ty == MLIR_INVALID_HANDLE)
        ? 0 : MLIR_GetTypeFunctionNumResults(ctx, fn_ty);

    MLIR_ValueHandle *args = n_res
        ? arena_new_array(st->arena, MLIR_ValueHandle, n_res) : NULL;
    for (size_t i = 0; i < n_res; ++i) {
        MLIR_TypeHandle rt = MLIR_GetTypeFunctionResult(ctx, fn_ty, i);
        args[i] = get_undef_value(st, rt);
    }

    MLIR_OpType ot = is_llvm ? OP_TYPE_LLVM_RETURN : OP_TYPE_FUNC_RETURN;
    MLIR_OpSpec ret_spec = {0};
    ret_spec.type = ot;
    ret_spec.operands = args;
    ret_spec.n_operands = (uint32_t)n_res;
    ret_spec.loc = loc;
    MLIR_OpHandle ret = MLIR_CreateOpFromSpec(st->ctx, &ret_spec);
    MLIR_AppendBlockOp(st->ctx, block, ret);
    return ret;
}

static StructuredLoopProps create_single_exiting_latch(MLIR_Context *ctx, 
    LiftState *st, Combiner *exit_combiner,
    const Edge *back_edges, size_t n_back,
    const Edge *exit_edges, size_t n_exit,
    MLIR_LocationHandle loc)
{
    StructuredLoopProps res = {0};
    if (n_back == 0) return res;

    // All back edges point to the same loop header (precondition).
    MLIR_BlockHandle loop_header = edge_successor(ctx, back_edges[0]);

    // Multiplexer: successors = [back-edge dests..., exit-edge dests...],
    // with one trailing extra i32 arg (shouldRepeat).
    size_t n_all = n_back + n_exit;
    MLIR_BlockHandle *succs = arena_new_array(st->arena, MLIR_BlockHandle,
                                              n_all ? n_all : 1);
    for (size_t i = 0; i < n_back; ++i) {
        succs[i] = edge_successor(ctx, back_edges[i]);
    }
    for (size_t i = 0; i < n_exit; ++i) {
        succs[n_back + i] = edge_successor(ctx, exit_edges[i]);
    }
    EdgeMultiplexer mux = edge_multiplexer_create(ctx, st, loc, succs, n_all,
                                                  /*n_extra_args=*/1);
    MLIR_BlockHandle latch = mux.mux_block;

    // Fresh exit block placed immediately after the latch.
    MLIR_BlockHandle exit_block = MLIR_CreateBlock(st->ctx);
    MLIR_InsertRegionBlockAfter(st->ctx, MLIR_GetBlockParentRegion(ctx, latch),
                                exit_block, latch);

    // Redirect back edges with shouldRepeat=1, exit edges with shouldRepeat=0.
    {
        MLIR_ValueHandle one = get_switch_value(st, 1);
        MLIR_ValueHandle zero = get_switch_value(st, 0);
        for (size_t i = 0; i < n_back; ++i) {
            edge_multiplexer_redirect_edge(ctx, &mux, back_edges[i], &one, 1);
        }
        for (size_t i = 0; i < n_exit; ++i) {
            edge_multiplexer_redirect_edge(ctx, &mux, exit_edges[i], &zero, 1);
        }
    }

    // shouldRepeat is the *last* block-arg of the latch.
    size_t n_latch_args = MLIR_GetBlockNumArgs(ctx, latch);
    MLIR_ValueHandle should_repeat = MLIR_GetBlockArg(ctx, latch, n_latch_args - 1);

    // cf.cond_br shouldRepeat, loop_header(first N args), exit_block()
    size_t n_hdr_args = MLIR_GetBlockNumArgs(ctx, loop_header);
    MLIR_ValueHandle *hdr_args = n_hdr_args
        ? arena_new_array(st->arena, MLIR_ValueHandle, n_hdr_args) : NULL;
    for (size_t i = 0; i < n_hdr_args; ++i) {
        hdr_args[i] = MLIR_GetBlockArg(ctx, latch, i);
    }
    create_cf_cond_br_in_block(st->ctx, st->arena, st->llvm_cfg, latch,
                               should_repeat,
                               loop_header, hdr_args, n_hdr_args,
                               exit_block, NULL, 0, loc);

    if (n_exit > 0) {
        // Dispatch from exit_block to the original exit destinations.
        // Exclude loop_header (it must already be reachable via back edge).
        edge_multiplexer_create_switch(ctx, &mux, exit_block, loc,
                                       /*excluded=*/&loop_header,
                                       /*n_excluded=*/1);
    } else {
        // Statically infinite loop: terminate exit_block with a fresh
        // return op carrying undef args, then fold it via the combiner so
        // it shares the function's single exit block.
        MLIR_OpHandle term = create_unreachable_terminator(ctx, st, exit_block, loc);
        combiner_combine_exit(st->ctx, exit_combiner, term);
    }

    res.latch_block = latch;
    res.condition   = should_repeat;
    res.exit_block  = exit_block;
    res.ok          = true;
    return res;
}

// ============================================================================
// or llvm.func body. The lift algorithm runs once per such region.
// ============================================================================
// ============================================================================
// BlockMap: block handle -> dense index, open addressing. The analyses below
// ask "which index does this block have?" / "have I seen this block?" once
// per CFG edge; answering by a linear scan (or by MLIR_GetBlockNumPredecessors,
// which itself scans the whole region) makes them quadratic in the number of
// blocks of a region. That matters now that the lift runs on whole flat
// function CFGs.
// ============================================================================
typedef struct {
    Arena            *arena;
    MLIR_BlockHandle *keys;   // MLIR_INVALID_HANDLE = empty slot
    size_t           *vals;
    size_t            cap;    // power of two
    size_t            n;      // number of stored keys (kept <= cap / 2)
} BlockMap;

static void block_map_alloc(BlockMap *m, size_t cap) {
    m->cap = cap;
    m->keys = arena_new_array(m->arena, MLIR_BlockHandle, cap);
    m->vals = arena_new_array(m->arena, size_t, cap);
    for (size_t i = 0; i < cap; ++i) m->keys[i] = MLIR_INVALID_HANDLE;
}

// `n_expected` is only a sizing hint; the map grows as needed.
static void block_map_init(Arena *arena, BlockMap *m, size_t n_expected) {
    size_t cap = 16;
    while (cap < 2 * n_expected + 2) cap *= 2;
    m->arena = arena;
    m->n = 0;
    block_map_alloc(m, cap);
}

static size_t block_map_slot(const BlockMap *m, MLIR_BlockHandle b) {
    size_t h = (size_t)(b ^ (b >> 4));
    h ^= h >> 15;
    h *= (size_t)0x9E3779B1u;
    h ^= h >> 13;
    size_t i = h & (m->cap - 1);
    while (m->keys[i] != MLIR_INVALID_HANDLE && m->keys[i] != b)
        i = (i + 1) & (m->cap - 1);
    return i;
}

// Returns the value stored for `b`, or SIZE_MAX if absent.
static size_t block_map_get(const BlockMap *m, MLIR_BlockHandle b) {
    size_t i = block_map_slot(m, b);
    return m->keys[i] == b ? m->vals[i] : SIZE_MAX;
}

// Inserts b -> v unless `b` is already present. Returns true if inserted.
static bool block_map_insert(BlockMap *m, MLIR_BlockHandle b, size_t v) {
    size_t i = block_map_slot(m, b);
    if (m->keys[i] == b) return false;
    if ((m->n + 1) * 2 > m->cap) {
        // Keep the load factor <= 1/2 so probing always terminates.
        MLIR_BlockHandle *old_keys = m->keys;
        size_t *old_vals = m->vals;
        size_t old_cap = m->cap;
        block_map_alloc(m, old_cap * 2);
        for (size_t k = 0; k < old_cap; ++k) {
            if (old_keys[k] == MLIR_INVALID_HANDLE) continue;
            size_t j = block_map_slot(m, old_keys[k]);
            m->keys[j] = old_keys[k];
            m->vals[j] = old_vals[k];
        }
        i = block_map_slot(m, b);
    }
    m->keys[i] = b;
    m->vals[i] = v;
    m->n++;
    return true;
}

// Fills `m` with every block of `region` that is the target of some block's
// terminator, i.e. every block with at least one predecessor. One pass over
// the region's edges, equivalent to asking MLIR_GetBlockNumPredecessors(ctx, b) != 0
// for each block (which costs a region scan per block).
static void collect_blocks_with_preds(MLIR_Context *ctx, Arena *arena, MLIR_RegionHandle region,
                                      BlockMap *m) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    block_map_init(arena, m, nb);
    for (size_t bi = 0; bi < nb; ++bi) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, bi);
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t i = 0; i < ns; ++i) {
            MLIR_BlockHandle succ = MLIR_GetOpSuccessor(ctx, term, i);
            if (succ == MLIR_INVALID_HANDLE) continue;
            if (MLIR_GetBlockParentRegion(ctx, succ) != region) continue;
            block_map_insert(m, succ, 0);
        }
    }
}

static bool op_is_func_like(MLIR_Context *ctx, MLIR_OpHandle op) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    return t == OP_TYPE_FUNC_FUNC || t == OP_TYPE_LLVM_FUNC;
}

// Returns true iff `op` is one of the branch ops the algorithm cares about:
// cf.br / cf.cond_br / cf.switch, or (llvm_cfg) their LLVM-dialect
// counterparts llvm.br / llvm.cond_br / llvm.switch. The two families have
// the same shape through mlir_api.h (successors + per-successor operands,
// the condition / flag as operand 0, `case_values` on the switch), so the
// rest of the algorithm is dialect-agnostic. Exactly one family is accepted
// per run: a branch op of the other family fails check_preconditions.
static bool op_is_cf_branch(MLIR_Context *ctx, MLIR_OpHandle op, bool llvm_cfg) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    if (llvm_cfg)
        return t == OP_TYPE_LLVM_BR || t == OP_TYPE_LLVM_COND_BR ||
               t == OP_TYPE_LLVM_SWITCH;
    return t == OP_TYPE_CF_BR || t == OP_TYPE_CF_COND_BR || t == OP_TYPE_CF_SWITCH;
}

// Returns true iff the given region contains any cf.* branch op that we
// would have to lift. Used by the fast path.
static bool region_has_cf_branch(MLIR_Context *ctx, MLIR_RegionHandle region, bool llvm_cfg) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    for (size_t bi = 0; bi < nb; ++bi) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, bi);
        size_t no = MLIR_GetBlockNumOps(ctx, b);
        for (size_t oi = 0; oi < no; ++oi) {
            MLIR_OpHandle o = MLIR_GetBlockOp(ctx, b, oi);
            if (op_is_cf_branch(ctx, o, llvm_cfg)) return true;
            // Recurse into nested regions (e.g. scf.if/scf.while produced
            // by an earlier iteration of the algorithm).
            size_t nr = MLIR_GetOpNumRegions(ctx, o);
            for (size_t ri = 0; ri < nr; ++ri) {
                if (region_has_cf_branch(ctx, MLIR_GetOpRegion(ctx, o, ri), llvm_cfg))
                    return true;
            }
        }
    }
    return false;
}

// ============================================================================
// Port of checkTransformationPreconditions (CFGToSCF.cpp:1237-1297).
// Returns true on success, false on a violated precondition.
// ============================================================================
static bool check_preconditions(MLIR_Context *ctx, Arena *arena, MLIR_RegionHandle region,
                                bool llvm_cfg) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    Scratch scratch = scratch_begin_avoid_conflict(arena);
    BlockMap has_pred;
    collect_blocks_with_preds(ctx, scratch.arena, region, &has_pred);
    bool all_reachable = true;
    for (size_t bi = 1; bi < nb && all_reachable; ++bi) {
        if (block_map_get(&has_pred, MLIR_GetRegionBlock(ctx, region, bi)) == SIZE_MAX)
            all_reachable = false;   // non-entry block without predecessors
    }
    scratch_end(scratch);
    if (!all_reachable) return false;
    for (size_t bi = 0; bi < nb; ++bi) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, bi);
        size_t no = MLIR_GetBlockNumOps(ctx, b);
        for (size_t oi = 0; oi < no; ++oi) {
            MLIR_OpHandle o = MLIR_GetBlockOp(ctx, b, oi);
            if (MLIR_GetOpNumSuccessors(ctx, o) == 0) continue;
            // We accept only the selected family of branch ops as
            // branch-op-interface carriers. Anything else with successors
            // is unsupported.
            if (!op_is_cf_branch(ctx, o, llvm_cfg)) {
                return false;
            }
            // cf.* ops have no operation-produced successor operands.
        }
    }
    return true;
}

// ============================================================================
// Tarjan SCC (analysis only; no IR mutation).
//
// Computes strongly-connected components of the cf graph rooted at the
// region's entry block. The result is a dense per-block SCC id and, for
// each SCC, the list of blocks comprising it (in reverse-topological
// order, the standard Tarjan output order). SCCs of size 1 with no
// self-edge are still returned (with `is_cycle=false`); only those are
// "non-cycle" SCCs.
//
// Iterative implementation (no recursion) so deep CFGs don't blow the
// host stack.
// ============================================================================
typedef struct {
    size_t            n_blocks;     // number of reachable blocks
    MLIR_BlockHandle *blocks;       // dense list, indexed by per-block id
    size_t           *scc_of;       // per-block: scc index this block belongs to
    size_t            n_sccs;
    size_t           *scc_starts;   // length n_sccs+1; scc i = blocks_in_sccs[scc_starts[i]..scc_starts[i+1]]
    size_t           *blocks_in_sccs; // permutation of [0..n_blocks)
    bool             *scc_is_cycle; // length n_sccs; true if SCC has size>=2 OR has a self-edge
    BlockMap          dense;        // block -> dense index [0..n_blocks)
} SccResult;

// Look up the dense index of a block in `blocks[0..n)`. Returns SIZE_MAX if not found.
static size_t scc_block_index(MLIR_BlockHandle *blocks, size_t n, MLIR_BlockHandle b) {
    for (size_t i = 0; i < n; ++i) if (blocks[i] == b) return i;
    return SIZE_MAX;
}

// Walks the cf graph from the region's entry, collecting all reachable
// blocks in `out_blocks` and returning their count.
static size_t scc_collect_reachable(MLIR_Context *ctx, Arena *arena, MLIR_RegionHandle region,
                                    MLIR_BlockHandle **out_blocks) {
    size_t cap = MLIR_GetRegionNumBlocks(ctx, region);
    if (cap == 0) { *out_blocks = NULL; return 0; }
    MLIR_BlockHandle *list = arena_new_array(arena, MLIR_BlockHandle, cap);
    size_t n = 0;
    Scratch tmp = scratch_begin_avoid_conflict(arena);
    BlockMap seen;
    block_map_init(tmp.arena, &seen, cap);
    // BFS from entry.
    MLIR_BlockHandle entry = MLIR_GetRegionBlock(ctx, region, 0);
    list[n++] = entry;
    block_map_insert(&seen, entry, 0);
    for (size_t head = 0; head < n; ++head) {
        MLIR_BlockHandle b = list[head];
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t i = 0; i < ns; ++i) {
            MLIR_BlockHandle s = MLIR_GetOpSuccessor(ctx, term, i);
            if (s == MLIR_INVALID_HANDLE) continue;
            // Only follow successors that live in this region; cross-region
            // successors (e.g., exit edges left dangling after a partial M7
            // transform) are handled by the caller, not us.
            if (MLIR_GetBlockParentRegion(ctx, s) != region) continue;
            if (block_map_get(&seen, s) != SIZE_MAX) continue;
            if (n >= cap) break; // shouldn't happen for a well-formed region
            block_map_insert(&seen, s, n);
            list[n++] = s;
        }
    }
    scratch_end(tmp);
    *out_blocks = list;
    return n;
}

// Iterative Tarjan SCC. Returns the reverse-topological order of SCCs
// (i.e. SCC[0] is a "leaf" with no out-edges to other SCCs).
static SccResult scc_compute(MLIR_Context *ctx, Arena *arena, MLIR_RegionHandle region) {
    SccResult r = {0};
    MLIR_BlockHandle *blocks = NULL;
    size_t n = scc_collect_reachable(ctx, arena, region, &blocks);
    r.n_blocks = n;
    r.blocks = blocks;
    if (n == 0) return r;
    Scratch tmp = scratch_begin_avoid_conflict(arena);
    BlockMap dense;   // block -> index into `blocks`
    block_map_init(arena, &dense, n);
    for (size_t i = 0; i < n; ++i) block_map_insert(&dense, blocks[i], i);
    r.dense = dense;

    size_t *index_of    = arena_new_array(arena, size_t, n);
    size_t *lowlink     = arena_new_array(arena, size_t, n);
    bool   *on_stack    = arena_new_array(arena, bool,   n);
    size_t *tarjan_stk  = arena_new_array(arena, size_t, n);
    size_t  tarjan_top  = 0;
    size_t  next_index  = 1; // 0 means "undefined"
    for (size_t i = 0; i < n; ++i) {
        index_of[i] = 0;
        lowlink[i]  = 0;
        on_stack[i] = false;
    }
    r.scc_of         = arena_new_array(arena, size_t, n);
    r.blocks_in_sccs = arena_new_array(arena, size_t, n);
    // Upper bound on number of SCCs: n.
    size_t *scc_starts_tmp = arena_new_array(arena, size_t, n + 1);
    bool   *scc_is_cycle_tmp = arena_new_array(arena, bool, n);
    size_t  n_sccs_out = 0;
    size_t  blocks_out = 0;

    // Iterative DFS frame (SccFrame is declared at file scope).
    SccFrame *frames = arena_new_array(arena, SccFrame, n);

    for (size_t root = 0; root < n; ++root) {
        if (index_of[root]) continue;
        // strongconnect(root) — iterative.
        size_t fp = 0;
        // Push initial frame.
        index_of[root] = next_index;
        lowlink[root]  = next_index;
        next_index++;
        tarjan_stk[tarjan_top++] = root;
        on_stack[root] = true;
        {
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, blocks[root]);
            size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
            frames[fp].v = root;
            frames[fp].next_succ = 0;
            frames[fp].n_succ = ns;
            fp++;
        }
        while (fp > 0) {
            SccFrame *cur = &frames[fp - 1];
            if (cur->next_succ < cur->n_succ) {
                MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, blocks[cur->v]);
                MLIR_BlockHandle succ = MLIR_GetOpSuccessor(ctx, term, cur->next_succ);
                cur->next_succ++;
                size_t w = block_map_get(&dense, succ);
                if (w == SIZE_MAX) continue; // unreachable from entry — skip
                if (index_of[w] == 0) {
                    // Recurse into w.
                    index_of[w] = next_index;
                    lowlink[w]  = next_index;
                    next_index++;
                    tarjan_stk[tarjan_top++] = w;
                    on_stack[w] = true;
                    MLIR_OpHandle wterm = MLIR_GetBlockTerminator(ctx, blocks[w]);
                    size_t wns = (wterm == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, wterm);
                    frames[fp].v = w;
                    frames[fp].next_succ = 0;
                    frames[fp].n_succ = wns;
                    fp++;
                } else if (on_stack[w]) {
                    if (index_of[w] < lowlink[cur->v]) {
                        lowlink[cur->v] = index_of[w];
                    }
                }
                continue;
            }
            // All successors visited. Update parent's lowlink with ours.
            size_t v = cur->v;
            size_t v_low = lowlink[v];
            // If v is the root of an SCC, pop it.
            if (lowlink[v] == index_of[v]) {
                size_t scc_id = n_sccs_out;
                scc_starts_tmp[n_sccs_out] = blocks_out;
                size_t scc_size = 0;
                while (tarjan_top > 0) {
                    size_t w = tarjan_stk[--tarjan_top];
                    on_stack[w] = false;
                    r.scc_of[w] = scc_id;
                    r.blocks_in_sccs[blocks_out++] = w;
                    scc_size++;
                    if (w == v) break;
                }
                // Mark cyclic if size >= 2 OR contains a self-edge.
                bool cyclic = (scc_size >= 2);
                if (!cyclic) {
                    MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, blocks[v]);
                    size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
                    for (size_t i = 0; i < ns; ++i) {
                        if (MLIR_GetOpSuccessor(ctx, term, i) == blocks[v]) {
                            cyclic = true; break;
                        }
                    }
                }
                scc_is_cycle_tmp[n_sccs_out] = cyclic;
                n_sccs_out++;
            }
            fp--;
            if (fp > 0) {
                SccFrame *par = &frames[fp - 1];
                if (v_low < lowlink[par->v]) lowlink[par->v] = v_low;
            }
        }
    }
    scc_starts_tmp[n_sccs_out] = blocks_out;

    r.n_sccs        = n_sccs_out;
    r.scc_starts    = arena_new_array(arena, size_t, n_sccs_out + 1);
    r.scc_is_cycle  = arena_new_array(arena, bool,   n_sccs_out);
    for (size_t i = 0; i < n_sccs_out; ++i) {
        r.scc_starts[i]   = scc_starts_tmp[i];
        r.scc_is_cycle[i] = scc_is_cycle_tmp[i];
    }
    r.scc_starts[n_sccs_out] = scc_starts_tmp[n_sccs_out];
    scratch_end(tmp);
    return r;
}

// Returns true iff `block` is in the SCC `scc_id`. O(1) via r->dense.
static bool scc_contains(const SccResult *r, size_t scc_id, MLIR_BlockHandle block) {
    size_t bi = block_map_get(&r->dense, block);
    if (bi == SIZE_MAX) return false;
    return r->scc_of[bi] == scc_id;
}

// ============================================================================
// Cycle edges (port of CFGToSCF.cpp:475-511 calculateCycleEdges).
//
//   entry_edges:  src ∉ SCC, dst ∈ SCC. Each represents an external
//                 predecessor entering the loop.
//   back_edges:   src ∈ SCC, dst is one of the entry-targets (header).
//                 Each represents an iteration restart.
//   exit_edges:   src ∈ SCC, dst ∉ SCC. Each represents a way to leave
//                 the loop.
//
// All edges are stored as (from_block, succ_idx) so we can mutate them
// later via MLIR_SetOpSuccessor.
// ============================================================================
typedef struct {
    Edge   *entry;   size_t n_entry;
    Edge   *back;    size_t n_back;
    Edge   *exit;    size_t n_exit;
    // Distinct destination blocks of entry edges. The "header set"
    // upstream uses to identify back-edges.
    MLIR_BlockHandle *entry_dsts; size_t n_entry_dsts;
} CycleEdges;

static bool ce_contains_block(MLIR_BlockHandle *list, size_t n, MLIR_BlockHandle b) {
    for (size_t i = 0; i < n; ++i) if (list[i] == b) return true;
    return false;
}

static CycleEdges calculate_cycle_edges(MLIR_Context *ctx, Arena *arena, const SccResult *r,
                                        size_t scc_id) {
    CycleEdges out = {0};
    size_t cap = 0;
    for (size_t i = r->scc_starts[scc_id]; i < r->scc_starts[scc_id + 1]; ++i) {
        MLIR_BlockHandle b = r->blocks[r->blocks_in_sccs[i]];
        cap += MLIR_GetBlockNumPredecessors(ctx, b);
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term != MLIR_INVALID_HANDLE) cap += MLIR_GetOpNumSuccessors(ctx, term);
    }
    if (cap == 0) cap = 1;
    out.entry = arena_new_array(arena, Edge, cap);
    out.back  = arena_new_array(arena, Edge, cap);
    out.exit  = arena_new_array(arena, Edge, cap);
    out.entry_dsts = arena_new_array(arena, MLIR_BlockHandle, cap);

    // First pass: entry + exit edges.
    for (size_t i = r->scc_starts[scc_id]; i < r->scc_starts[scc_id + 1]; ++i) {
        MLIR_BlockHandle b = r->blocks[r->blocks_in_sccs[i]];
        // Entry: predecessors of b not in this SCC.
        size_t np = MLIR_GetBlockNumPredecessors(ctx, b);
        for (size_t pi = 0; pi < np; ++pi) {
            size_t succ_idx = 0;
            MLIR_BlockHandle p = MLIR_GetBlockPredecessor(ctx, b, pi, &succ_idx);
            if (p == MLIR_INVALID_HANDLE) continue;
            if (scc_contains(r, scc_id, p)) continue;
            out.entry[out.n_entry++] = (Edge){p, succ_idx};
            if (!ce_contains_block(out.entry_dsts, out.n_entry_dsts, b)) {
                out.entry_dsts[out.n_entry_dsts++] = b;
            }
        }
        // Exit: successors of b not in this SCC.
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; ++si) {
            MLIR_BlockHandle s = MLIR_GetOpSuccessor(ctx, term, si);
            if (s == MLIR_INVALID_HANDLE) continue;
            if (scc_contains(r, scc_id, s)) continue;
            out.exit[out.n_exit++] = (Edge){b, si};
        }
    }

    // Second pass: back edges. An edge (src in SCC, dst in SCC) is a
    // back-edge iff dst is one of the entry-targets (header set).
    for (size_t i = r->scc_starts[scc_id]; i < r->scc_starts[scc_id + 1]; ++i) {
        MLIR_BlockHandle b = r->blocks[r->blocks_in_sccs[i]];
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; ++si) {
            MLIR_BlockHandle s = MLIR_GetOpSuccessor(ctx, term, si);
            if (s == MLIR_INVALID_HANDLE) continue;
            if (!ce_contains_block(out.entry_dsts, out.n_entry_dsts, s)) continue;
            out.back[out.n_back++] = (Edge){b, si};
        }
    }
    // If the SCC has NO external entry edges (e.g. an entire region
    // that is itself a loop reached only through its "entry block"
    // which is in the SCC), treat the first block of the SCC as the
    // synthetic header so we still find back-edges and can do
    // multiplexing. This matches how upstream's scc_iterator returns
    // such SCCs.
    if (out.n_entry == 0 && out.n_entry_dsts == 0) {
        // Use the SCC's first block as header.
        MLIR_BlockHandle hdr = r->blocks[r->blocks_in_sccs[r->scc_starts[scc_id]]];
        out.entry_dsts[out.n_entry_dsts++] = hdr;
        for (size_t i = r->scc_starts[scc_id]; i < r->scc_starts[scc_id + 1]; ++i) {
            MLIR_BlockHandle b = r->blocks[r->blocks_in_sccs[i]];
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
            if (term == MLIR_INVALID_HANDLE) continue;
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns; ++si) {
                MLIR_BlockHandle s = MLIR_GetOpSuccessor(ctx, term, si);
                if (s == hdr) out.back[out.n_back++] = (Edge){b, si};
            }
        }
    }
    return out;
}


// exactly one successor reached via cf.br, replace that successor's
// block-arg uses with the cf.br's branch operands, splice the
// successor's ops into `region_entry`, drop the cf.br, and erase the
// (now empty, no-predecessors) successor block. Returns true if a
// splice happened.
// ============================================================================
// Legacy pattern-based lifters (try_splice_single_successor,
// fold_linear_chain, fold_linear_chain_region, try_lift_simple_if,
// fold_simple_ifs, try_lift_simple_while, try_lift_if_one_arm,
// try_split_diamond_merge, try_lift_self_loop_while,
// try_duplicate_passthrough_block, fold_simple_loops_and_ifs) have
// been removed -- the faithful CFGToSCF port (M5/M7/M8/M9) handles all
// patterns the legacy code did, plus break/continue/early-return and
// cf.switch lifting.

static string fresh_ssa_name(LiftState *st) {
    return format(st->arena, str_lit("%lift_{}"),
                  (int64_t)(st->ssa_counter++));
}

static MLIR_OpHandle create_scf_yield(MLIR_Context *ctx, Arena *arena,
                                      MLIR_BlockHandle in_block,
                                      MLIR_ValueHandle *args, size_t n_args,
                                      MLIR_LocationHandle loc) {
    MLIR_ValueHandle *operand_arr = n_args
        ? arena_new_array(arena, MLIR_ValueHandle, n_args) : NULL;
    for (size_t i = 0; i < n_args; ++i) operand_arr[i] = args[i];
    MLIR_OpSpec y_spec = {0};
    y_spec.type = OP_TYPE_SCF_YIELD;
    y_spec.operands = operand_arr;
    y_spec.n_operands = (uint32_t)n_args;
    y_spec.loc = loc;
    MLIR_OpHandle y = MLIR_CreateOpFromSpec(ctx, &y_spec);
    MLIR_AppendBlockOp(ctx, in_block, y);
    return y;
}

// ============================================================================
// DominanceInfo (Cooper-Harvey-Kennedy iterative algorithm, "A Simple,
// Fast Dominance Algorithm", SPLP 2001).
//
// Supports both forward dominance and post-dominance over a single
// region's block CFG. Used by transformToReduceLoop (forward dom) and
// transformToStructuredCFBranches (post-dom). All node indices in the
// returned struct are *postorder* indices: a node's postorder index is
// always smaller than its dominator's postorder index, so intersect()
// walks toward the root by repeatedly stepping b = idom[b].
//
// Post-dominance is computed on the reverse CFG. When the original CFG
// has multiple "leaf" blocks (no successors), we synthesize a single
// virtual exit at postorder index n_real that is the artificial post-
// dom root; otherwise the unique leaf is the root.
// ============================================================================
typedef struct {
    Arena            *arena;
    bool              is_post;
    MLIR_BlockHandle *po_blocks;     // [n_total] real blocks first (in postorder), then virtual exit if any
    size_t            n_total;       // n_real + (virt? 1 : 0)
    size_t            n_real;        // count of real blocks
    size_t            root_po;       // postorder index of root (entry for fwd, virt/leaf for post)
    size_t           *idom;          // [n_total] -> postorder index of immediate dominator
    bool              has_virt;      // true if a virtual exit was added (post-dom only)
    // O(1) handle -> postorder index map (built during DFS in dom_compute).
    BlockMap          po_map;
    // CSR dominator-tree children (built in O(n) in dom_compute for O(|subtree|) collection).
    size_t           *child_off;     // [n_real + 1]
    size_t           *children;      // [n_real]
} DomInfo;

// Returns SIZE_MAX if `b` is not in the region (or is the virtual exit
// pseudo-block). O(1) via the BlockMap built during dom_dfs_postorder.
static size_t dom_po_index_of(const DomInfo *d, MLIR_BlockHandle b) {
    if (b == MLIR_INVALID_HANDLE || d->po_map.cap == 0) return SIZE_MAX;
    return block_map_get(&d->po_map, b);
}

// Intersect two postorder indices on the dominator tree. Both must have
// idom set (!= SIZE_MAX). Returns their nearest common ancestor.
static size_t dom_intersect(const DomInfo *d, size_t b1, size_t b2) {
    while (b1 != b2) {
        while (b1 < b2) b1 = d->idom[b1];
        while (b2 < b1) b2 = d->idom[b2];
    }
    return b1;
}

// True if `a` dominates `b`. Walks b's idom chain looking for a.
static bool dom_dominates(const DomInfo *d, MLIR_BlockHandle a,
                          MLIR_BlockHandle b) {
    size_t ai = dom_po_index_of(d, a);
    size_t bi = dom_po_index_of(d, b);
    if (ai == SIZE_MAX || bi == SIZE_MAX) return false;
    while (bi != d->root_po) {
        if (bi == ai) return true;
        bi = d->idom[bi];
        if (bi == SIZE_MAX) return false;
    }
    return bi == ai;
}

// DFS post-order traversal helper. Frame-based, iterative.
typedef struct {
    MLIR_BlockHandle block;
    size_t           next_child;     // next neighbor index to recurse into
} DomFrame;

// Collect blocks in DFS-post-order starting from `root`. `is_post`
// controls neighbor direction (postdom uses original successors of the
// reverse CFG = original predecessors, but we're computing dom on the
// reverse graph so we walk from the post-dom root which is virt/leaf...).
//
// Concretely:
//   - forward dom: walk from entry following SUCCESSORS.
//   - postdom:     walk from virt/leaf following PREDECESSORS-in-original
//                  (which are SUCCESSORS in the reverse graph).
static void dom_dfs_postorder(MLIR_Context *ctx, MLIR_BlockHandle root,
                              const MLIR_BlockHandle *leaf_blocks,
                              size_t n_leaves,
                              bool is_post,
                              bool root_is_virt,
                              size_t nb_hint,
                              MLIR_BlockHandle *out_blocks, size_t *out_n,
                              BlockMap *out_po_map,
                              Arena *arena) {
    size_t stack_cap = nb_hint > 16 ? nb_hint : 16;
    DomFrame *stack = arena_new_array(arena, DomFrame, stack_cap);
    size_t sp = 0;

    BlockMap v_set;
    block_map_init(arena, &v_set, stack_cap);

    if (root_is_virt) {
        for (size_t i = 0; i < n_leaves; ++i) {
            if (!block_map_insert(&v_set, leaf_blocks[i], 0)) continue;
            if (sp == stack_cap) {
                size_t nc = stack_cap * 2;
                DomFrame *ns = arena_new_array(arena, DomFrame, nc);
                memcpy(ns, stack, sizeof(DomFrame) * sp);
                stack = ns; stack_cap = nc;
            }
            stack[sp].block = leaf_blocks[i];
            stack[sp].next_child = 0;
            sp++;
        }
    } else {
        block_map_insert(&v_set, root, 0);
        stack[sp].block = root;
        stack[sp].next_child = 0;
        sp++;
    }

    size_t out_count = 0;

    while (sp > 0) {
        DomFrame *fr = &stack[sp - 1];
        MLIR_BlockHandle b = fr->block;

        size_t nn;
        MLIR_OpHandle term = MLIR_INVALID_HANDLE;
        if (!is_post) {
            term = MLIR_GetBlockTerminator(ctx, b);
            nn = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
        } else {
            nn = MLIR_GetBlockNumPredecessors(ctx, b);
        }

        if (fr->next_child < nn) {
            MLIR_BlockHandle child;
            if (!is_post) {
                child = MLIR_GetOpSuccessor(ctx, term, fr->next_child);
            } else {
                child = MLIR_GetBlockPredecessor(ctx, b, fr->next_child, NULL);
            }
            fr->next_child++;
            if (child == MLIR_INVALID_HANDLE) continue;
            if (!block_map_insert(&v_set, child, 0)) continue;
            if (sp == stack_cap) {
                size_t nc = stack_cap * 2;
                DomFrame *ns = arena_new_array(arena, DomFrame, nc);
                memcpy(ns, stack, sizeof(DomFrame) * sp);
                stack = ns; stack_cap = nc;
            }
            stack[sp].block = child;
            stack[sp].next_child = 0;
            sp++;
        } else {
            // Record exact postorder index directly in v_set (reused by dom_compute).
            size_t slot = block_map_slot(&v_set, b);
            v_set.vals[slot] = out_count;
            out_blocks[out_count++] = b;
            sp--;
        }
    }

    *out_n = out_count;
    *out_po_map = v_set;
}

static DomInfo dom_compute_ex(MLIR_Context *ctx, Arena *arena, MLIR_RegionHandle region,
                              bool is_post, bool is_dag) {
    DomInfo d = {0};
    d.arena = arena;
    d.is_post = is_post;

    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    if (nb == 0) {
        return d;
    }

    MLIR_BlockHandle entry = MLIR_GetRegionBlock(ctx, region, 0);
    MLIR_BlockHandle *leaves = NULL;
    size_t n_leaves = 0;
    if (is_post) {
        leaves = arena_new_array(arena, MLIR_BlockHandle, nb);
        for (size_t i = 0; i < nb; ++i) {
            MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, i);
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
            size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
            if (ns == 0) leaves[n_leaves++] = b;
        }
    }
    bool need_virt = is_post && n_leaves != 1;

    MLIR_BlockHandle *po = arena_new_array(arena, MLIR_BlockHandle, nb + 1);
    size_t po_n = 0;
    BlockMap po_map;
    MLIR_BlockHandle root_for_dfs = is_post ? (need_virt ? MLIR_INVALID_HANDLE : leaves[0]) : entry;
    dom_dfs_postorder(ctx, root_for_dfs, leaves, n_leaves, is_post, need_virt,
                      nb, po, &po_n, &po_map, arena);

    d.n_real = po_n;
    d.has_virt = need_virt;
    d.n_total = po_n + (need_virt ? 1 : 0);
    d.po_blocks = po;
    if (need_virt) {
        d.po_blocks[po_n] = MLIR_INVALID_HANDLE;
        d.root_po = po_n;
    } else {
        d.root_po = po_n - 1;
    }

    // Reuse po_map built during DFS directly (zero second hash table).
    d.po_map = po_map;
    #define PO_INDEX_OF(H, OUT) do {                                          \
        MLIR_BlockHandle _h = (H);                                           \
        (OUT) = (_h == MLIR_INVALID_HANDLE) ? SIZE_MAX : block_map_get(&d.po_map, _h); \
    } while (0)

    // Build CSR neighbor lists in 2 flat allocations instead of n_real separate ones.
    size_t *nbr_off = arena_new_array(arena, size_t, d.n_total + 1);
    memset(nbr_off, 0, sizeof(size_t) * (d.n_total + 1));
    size_t *nbr_data = NULL;
    if (!is_post) {
        for (size_t i = 0; i < d.n_real; ++i) {
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, d.po_blocks[i]);
            size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t k = 0; k < ns; ++k) {
                size_t si; PO_INDEX_OF(MLIR_GetOpSuccessor(ctx, term, k), si);
                if (si != SIZE_MAX) nbr_off[si + 1]++;
            }
        }
        for (size_t i = 0; i < d.n_total; ++i) nbr_off[i + 1] += nbr_off[i];
        size_t total_edges = nbr_off[d.n_total];
        nbr_data = arena_new_array(arena, size_t, total_edges ? total_edges : 1);
        size_t *cur_off = arena_new_array(arena, size_t, d.n_total);
        memcpy(cur_off, nbr_off, sizeof(size_t) * d.n_total);
        for (size_t i = 0; i < d.n_real; ++i) {
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, d.po_blocks[i]);
            size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t k = 0; k < ns; ++k) {
                size_t si; PO_INDEX_OF(MLIR_GetOpSuccessor(ctx, term, k), si);
                if (si != SIZE_MAX) nbr_data[cur_off[si]++] = i;
            }
        }
    } else {
        for (size_t i = 0; i < d.n_real; ++i) {
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, d.po_blocks[i]);
            size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
            size_t cnt = 0;
            for (size_t k = 0; k < ns; ++k) {
                size_t si; PO_INDEX_OF(MLIR_GetOpSuccessor(ctx, term, k), si);
                if (si != SIZE_MAX) cnt++;
            }
            if (ns == 0 && need_virt) cnt++;
            nbr_off[i + 1] = cnt;
        }
        for (size_t i = 0; i < d.n_total; ++i) nbr_off[i + 1] += nbr_off[i];
        size_t total_edges = nbr_off[d.n_total];
        nbr_data = arena_new_array(arena, size_t, total_edges ? total_edges : 1);
        for (size_t i = 0; i < d.n_real; ++i) {
            size_t pos = nbr_off[i];
            MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, d.po_blocks[i]);
            size_t ns = (term == MLIR_INVALID_HANDLE) ? 0 : MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t k = 0; k < ns; ++k) {
                size_t si; PO_INDEX_OF(MLIR_GetOpSuccessor(ctx, term, k), si);
                if (si != SIZE_MAX) nbr_data[pos++] = si;
            }
            if (ns == 0 && need_virt) nbr_data[pos++] = po_n;
        }
    }
    #undef PO_INDEX_OF

    // Initialize idom.
    d.idom = arena_new_array(arena, size_t, d.n_total);
    for (size_t i = 0; i < d.n_total; ++i) d.idom[i] = SIZE_MAX;
    d.idom[d.root_po] = d.root_po;

    // Iterate in reverse-postorder (highest po first), skipping root.
    // On a DAG, RPO is a topological order so a single pass is exact.
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t k = 0; k < d.n_total; ++k) {
            size_t i = d.n_total - 1 - k;
            if (i == d.root_po) continue;
            size_t new_id = SIZE_MAX;
            size_t e0 = nbr_off[i], e1 = nbr_off[i + 1];
            for (size_t j = e0; j < e1; ++j) {
                size_t p = nbr_data[j];
                if (d.idom[p] == SIZE_MAX) continue;
                if (new_id == SIZE_MAX) new_id = p;
                else new_id = dom_intersect(&d, new_id, p);
            }
            if (new_id != SIZE_MAX && d.idom[i] != new_id) {
                d.idom[i] = new_id;
                changed = true;
            }
        }
        if (is_dag) break;
    }

    // Build CSR dominator-tree child list in O(n_real) for O(|subtree|) queries.
    d.child_off = arena_new_array(arena, size_t, d.n_real + 1);
    memset(d.child_off, 0, sizeof(size_t) * (d.n_real + 1));
    for (size_t i = 0; i < d.n_real; ++i) {
        size_t p = d.idom[i];
        if (p != i && p < d.n_real) d.child_off[p + 1]++;
    }
    for (size_t i = 0; i < d.n_real; ++i) d.child_off[i + 1] += d.child_off[i];
    d.children = arena_new_array(arena, size_t, d.n_real ? d.n_real : 1);
    size_t *ccur = arena_new_array(arena, size_t, d.n_real ? d.n_real : 1);
    if (d.n_real) memcpy(ccur, d.child_off, sizeof(size_t) * d.n_real);
    for (size_t i = 0; i < d.n_real; ++i) {
        size_t p = d.idom[i];
        if (p != i && p < d.n_real) d.children[ccur[p]++] = i;
    }

    return d;
}

static DomInfo dom_compute(MLIR_Context *ctx, Arena *arena, MLIR_RegionHandle region,
                           bool is_post) {
    return dom_compute_ex(ctx, arena, region, is_post, /*is_dag=*/false);
}

// ============================================================================
// transformToReduceLoop  (CFGToSCF.cpp:654-794).
//
// Given a STRUCTURED loop (single back edge + single exit edge originating
// from the same latch block) and the set of blocks that belong to the
// loop, rewrites the loop into REDUCE FORM:
//   (0) No values defined inside the loop are used outside the loop —
//       outside uses are routed through new exit-block arguments.
//   (1) The block arguments + successor operands of the exit block equal
//       the block arguments of the loop header + the successor operands
//       of the back edge. This is what scf.while requires for its results.
//
// Returns the array of values to be passed to the loop header along the
// (sole) back edge in `out_lhso` / `*out_n_lhso`.
//
// Assumptions (created by create_single_exiting_latch):
// - exit_block has zero block arguments at entry to this function and
//   exactly one predecessor (the latch).
// - latch is the only block branching to both loop_header (back) and
//   exit_block (exit).
// ============================================================================

static bool block_set_contains(const MLIR_BlockHandle *list, size_t n,
                               MLIR_BlockHandle b) {
    for (size_t i = 0; i < n; ++i) if (list[i] == b) return true;
    return false;
}

// Walk up the block→region→op chain from `start_block` until we land in
// `target_region`; return the block at that level, or INVALID. (When the
// use is in a nested scf.if/scf.while body, we want to know which of the
// loop's blocks contains it.) Currently the API does not expose
// region→op walk, so we approximate: if the start_block is directly in
// target_region, return it; otherwise treat as "external". For tinyc
// cycles we lift bottom-up (innermost first), so by the time the outer
// cycle is processed, an inner cycle's body is encapsulated in scf.while
// — its values can no longer escape directly.
static MLIR_BlockHandle find_block_at_region_level(MLIR_Context *ctx, MLIR_BlockHandle start_block,
                                                   MLIR_RegionHandle target_region) {
    if (start_block == MLIR_INVALID_HANDLE) return MLIR_INVALID_HANDLE;
    MLIR_RegionHandle r = MLIR_GetBlockParentRegion(ctx, start_block);
    if (r == target_region) return start_block;
    return MLIR_INVALID_HANDLE;
}

// Single "use" of a value: which op owns it, at what operand index.
typedef struct { MLIR_OpHandle op; size_t operand_idx; } UseRecord;

// Snapshot all uses of `v` into a fresh arena array, since the use list
// may be invalidated when we start mutating operands.
static UseRecord *snapshot_uses(LiftState *st, MLIR_ValueHandle v, size_t *out_n) {
    MLIR_Context *ctx = st->ctx;
    size_t nu = MLIR_GetValueNumUses(ctx, v);
    *out_n = nu;
    if (nu == 0) return NULL;
    UseRecord *uses = arena_new_array(st->arena, UseRecord, nu);
    size_t i = 0;
    for (MLIR_UseHandle u = MLIR_GetValueFirstUse(ctx, v);
         u != MLIR_INVALID_HANDLE && i < nu;
         u = MLIR_GetUseNext(ctx, u), ++i) {
        uses[i].op = MLIR_GetUseOwner(ctx, u);
        uses[i].operand_idx = MLIR_GetUseOperandIndex(ctx, u);
    }
    *out_n = i;
    return uses;
}

// State threaded through check_value.
typedef struct {
    LiftState        *st;
    const DomInfo    *dom;
    MLIR_BlockHandle  loop_header;
    MLIR_BlockHandle  exit_block;
    MLIR_BlockHandle  latch;
    MLIR_RegionHandle loop_region;
    const MLIR_BlockHandle *loop_blocks;
    size_t                  n_loop_blocks;
    BlockMap                loop_set;

    // Growable list of values to be passed to loop_header via the back
    // edge. Initialized from the latch's existing back-edge operands.
    MLIR_ValueHandle *lhso;
    size_t            n_lhso;
    size_t            cap_lhso;

    MLIR_LocationHandle loc;
} ReduceCtx;

static void rctx_lhso_push(ReduceCtx *r, MLIR_ValueHandle v) {
    if (r->n_lhso == r->cap_lhso) {
        size_t nc = r->cap_lhso ? r->cap_lhso * 2 : 16;
        MLIR_ValueHandle *na = arena_new_array(r->st->arena, MLIR_ValueHandle, nc);
        if (r->n_lhso) memcpy(na, r->lhso, sizeof(MLIR_ValueHandle) * r->n_lhso);
        r->lhso = na; r->cap_lhso = nc;
    }
    r->lhso[r->n_lhso++] = v;
}

// Replace one use (op operand) with `replacement`.
static void replace_use(LiftState *st, UseRecord u, MLIR_ValueHandle replacement) {
    if (u.op == MLIR_INVALID_HANDLE) return;
    MLIR_SetOpOperand(st->ctx, u.op, u.operand_idx, replacement);
}

// Per upstream's `checkValue` — replace every external use of `value`
// with a fresh exit_block argument (lazily created). Also extends latch
// + loop_header with the same argument so the value is forwarded along
// the back edge (requirement 1 of reduce form).
static void check_value(MLIR_Context *ctx, ReduceCtx *r, MLIR_ValueHandle value) {
    if (value == MLIR_INVALID_HANDLE) return;

    // Fast zero-alloc pre-check: 99% of values defined in a loop have all uses
    // inside the loop; avoid snapshot_uses allocation unless an external use exists.
    MLIR_UseHandle u_first = MLIR_GetValueFirstUse(ctx, value);
    if (u_first == MLIR_INVALID_HANDLE) return;
    MLIR_BlockHandle def_blk_fast = MLIR_GetValueParentBlock(ctx, value);
    bool has_external = false;
    for (MLIR_UseHandle u = u_first; u != MLIR_INVALID_HANDLE; u = MLIR_GetUseNext(ctx, u)) {
        MLIR_OpHandle owner = MLIR_GetUseOwner(ctx, u);
        if (owner == MLIR_INVALID_HANDLE) continue;
        MLIR_BlockHandle ob = MLIR_GetOpParentBlock(ctx, owner);
        if (ob == def_blk_fast) continue;
        MLIR_BlockHandle curr = find_block_at_region_level(ctx, ob, r->loop_region);
        if (curr == MLIR_INVALID_HANDLE) continue;
        if (block_map_get(&r->loop_set, curr) != SIZE_MAX) continue;
        has_external = true;
        break;
    }
    if (!has_external) return;

    MLIR_TypeHandle ty = MLIR_GetValueType(ctx, value);

    MLIR_ValueHandle block_arg = MLIR_INVALID_HANDLE;
    size_t n_uses = 0;
    UseRecord *uses = snapshot_uses(r->st, value, &n_uses);

    for (size_t i = 0; i < n_uses; ++i) {
        MLIR_OpHandle owner = uses[i].op;
        if (owner == MLIR_INVALID_HANDLE) continue;
        MLIR_BlockHandle owner_block = MLIR_GetOpParentBlock(ctx, owner);
        if (owner_block == def_blk_fast) continue;
        MLIR_BlockHandle curr = find_block_at_region_level(ctx, owner_block, r->loop_region);
        if (curr == MLIR_INVALID_HANDLE) {
            continue;
        }
        if (block_map_get(&r->loop_set, curr) != SIZE_MAX)
            continue;

        // External use found. Lazily build the exit/loop-header args.
        if (block_arg == MLIR_INVALID_HANDLE) {
            block_arg = MLIR_AddBlockArgument(r->st->ctx, r->exit_block, ty, r->loc);
            MLIR_AddBlockArgument(r->st->ctx, r->loop_header, ty, r->loc);

            // The argument we *flow* along latch's exit edge. If `value`
            // is not a block-arg of latch and some predecessor of the
            // latch is not dominated by value's defining block, we need
            // a fresh latch arg + per-pred forwarding.
            MLIR_ValueHandle argument = value;
            MLIR_BlockHandle def_block = MLIR_GetValueParentBlock(ctx, value);
            if (def_block != r->latch) {
                bool need_latch_arg = false;
                size_t np = MLIR_GetBlockNumPredecessors(ctx, r->latch);
                for (size_t k = 0; k < np && !need_latch_arg; ++k) {
                    MLIR_BlockHandle p = MLIR_GetBlockPredecessor(ctx, r->latch, k, NULL);
                    if (!dom_dominates(r->dom, def_block, p)) need_latch_arg = true;
                }
                if (need_latch_arg) {
                    argument = MLIR_AddBlockArgument(r->st->ctx, r->latch, ty, r->loc);
                    for (size_t k = 0; k < np; ++k) {
                        size_t pred_succ_idx = 0;
                        MLIR_BlockHandle p = MLIR_GetBlockPredecessor(ctx, r->latch, k, &pred_succ_idx);
                        MLIR_OpHandle pterm = MLIR_GetBlockTerminator(ctx, p);
                        MLIR_ValueHandle forwarded =
                            dom_dominates(r->dom, def_block, p)
                                ? value : get_undef_value(r->st, ty);
                        MLIR_AppendOpSuccessorOperand(r->st->ctx, pterm,
                                                     pred_succ_idx, forwarded);
                    }
                }
            }

            rctx_lhso_push(r, argument);
            // Append `argument` to EVERY successor operand list of latch:
            // both the back edge (so the new loop_header arg is fed) and
            // the exit edge (so the new exit_block arg is fed).
            MLIR_OpHandle latch_term = MLIR_GetBlockTerminator(ctx, r->latch);
            size_t n_succ = MLIR_GetOpNumSuccessors(ctx, latch_term);
            for (size_t s = 0; s < n_succ; ++s) {
                MLIR_AppendOpSuccessorOperand(r->st->ctx, latch_term, s, argument);
            }
        }

        replace_use(r->st, uses[i], block_arg);
    }
}

static MLIR_ValueHandle *transform_to_reduce_loop(MLIR_Context *ctx, 
    LiftState *st, const DomInfo *dom,
    MLIR_BlockHandle loop_header,
    MLIR_BlockHandle exit_block,
    const MLIR_BlockHandle *loop_blocks, size_t n_loop_blocks,
    size_t *out_n_lhso,
    MLIR_LocationHandle loc)
{
    *out_n_lhso = 0;
    if (MLIR_GetBlockNumPredecessors(ctx, exit_block) != 1) return NULL;
    MLIR_BlockHandle latch = MLIR_GetBlockPredecessor(ctx, exit_block, 0, NULL);
    MLIR_OpHandle latch_term = MLIR_GetBlockTerminator(ctx, latch);
    if (latch_term == MLIR_INVALID_HANDLE) return NULL;
    if (MLIR_GetOpNumSuccessors(ctx, latch_term) != 2) return NULL;

    size_t lh_idx = 0, ex_idx = 1;
    if (MLIR_GetOpSuccessor(ctx, latch_term, lh_idx) != loop_header) {
        lh_idx = 1; ex_idx = 0;
    }
    if (MLIR_GetOpSuccessor(ctx, latch_term, lh_idx) != loop_header) return NULL;
    if (MLIR_GetOpSuccessor(ctx, latch_term, ex_idx) != exit_block) return NULL;

    // Snapshot the existing loop_header successor operands of latch.
    size_t n_init = MLIR_GetOpNumSuccessorOperands(ctx, latch_term, lh_idx);
    ReduceCtx r = {0};
    r.st = st;
    r.dom = dom;
    r.loop_header = loop_header;
    r.exit_block = exit_block;
    r.latch = latch;
    r.loop_region = MLIR_GetBlockParentRegion(ctx, loop_header);
    r.loop_blocks = loop_blocks;
    r.n_loop_blocks = n_loop_blocks;
    block_map_init(st->arena, &r.loop_set, n_loop_blocks > 8 ? n_loop_blocks : 8);
    for (size_t i = 0; i < n_loop_blocks; ++i) {
        block_map_insert(&r.loop_set, loop_blocks[i], i);
    }
    r.loc = loc;
    r.cap_lhso = n_init + 16;
    r.lhso = arena_new_array(st->arena, MLIR_ValueHandle, r.cap_lhso);
    for (size_t i = 0; i < n_init; ++i) {
        r.lhso[i] = MLIR_GetOpSuccessorOperand(ctx, latch_term, lh_idx, i);
    }
    r.n_lhso = n_init;

    // (4) For each value passed along the back edge already, add an exit
    // block arg + extend latch's exit edge with that value so external
    // uses can be routed through.
    for (size_t i = 0; i < n_init; ++i) {
        MLIR_ValueHandle v = r.lhso[i];
        MLIR_TypeHandle ty = MLIR_GetValueType(ctx, v);
        MLIR_ValueHandle exit_arg = MLIR_AddBlockArgument(st->ctx, exit_block, ty, loc);
        MLIR_AppendOpSuccessorOperand(st->ctx, latch_term, ex_idx, v);

        // Replace v's external uses with exit_arg.
        size_t n_uses = 0;
        UseRecord *uses = snapshot_uses(st, v, &n_uses);
        for (size_t u = 0; u < n_uses; ++u) {
            MLIR_OpHandle owner = uses[u].op;
            if (owner == MLIR_INVALID_HANDLE) continue;
            MLIR_BlockHandle ob = MLIR_GetOpParentBlock(ctx, owner);
            MLIR_BlockHandle curr = find_block_at_region_level(ctx, ob, r.loop_region);
            if (curr == MLIR_INVALID_HANDLE) continue;
            if (block_map_get(&r.loop_set, curr) != SIZE_MAX) continue;
            // Don't replace the use that IS the back-edge successor operand
            // we just iterated past: we still want that operand to be the
            // original value `v`. But by definition, that use is *inside*
            // the loop (the latch's terminator), so it would have been
            // skipped by the loop-membership check above.
            replace_use(st, uses[u], exit_arg);
        }
    }

    // (5)-(6) Snapshot loop-header/latch args BEFORE mutation, then for
    // each value defined inside the loop, route external uses through
    // exit_block.
    size_t n_latch_args_prior = MLIR_GetBlockNumArgs(ctx, latch);
    MLIR_ValueHandle *latch_args_prior =
        n_latch_args_prior
            ? arena_new_array(st->arena, MLIR_ValueHandle, n_latch_args_prior)
            : NULL;
    for (size_t i = 0; i < n_latch_args_prior; ++i) {
        latch_args_prior[i] = MLIR_GetBlockArg(ctx, latch, i);
    }

    size_t n_lh_args_prior = MLIR_GetBlockNumArgs(ctx, loop_header);
    MLIR_ValueHandle *lh_args_prior =
        n_lh_args_prior
            ? arena_new_array(st->arena, MLIR_ValueHandle, n_lh_args_prior)
            : NULL;
    for (size_t i = 0; i < n_lh_args_prior; ++i) {
        lh_args_prior[i] = MLIR_GetBlockArg(ctx, loop_header, i);
    }

    for (size_t i = 0; i < n_loop_blocks; ++i) {
        MLIR_BlockHandle B = loop_blocks[i];

        if (B == latch) {
            for (size_t j = 0; j < n_latch_args_prior; ++j)
                check_value(ctx, &r, latch_args_prior[j]);
        } else if (B == loop_header) {
            for (size_t j = 0; j < n_lh_args_prior; ++j)
                check_value(ctx, &r, lh_args_prior[j]);
        } else {
            size_t na = MLIR_GetBlockNumArgs(ctx, B);
            for (size_t j = 0; j < na; ++j)
                check_value(ctx, &r, MLIR_GetBlockArg(ctx, B, j));
        }

        size_t no = MLIR_GetBlockNumOps(ctx, B);
        for (size_t j = 0; j < no; ++j) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, B, j);
            size_t nr = MLIR_GetOpNumResults(ctx, op);
            for (size_t k = 0; k < nr; ++k) {
                check_value(ctx, &r, MLIR_GetOpResult(ctx, op, k));
            }
        }
    }

    // (7) For each pred of loop_header other than latch: pad with undef
    // for the args that were appended above.
    size_t n_lh_args_now = MLIR_GetBlockNumArgs(ctx, loop_header);
    size_t n_lh_preds = MLIR_GetBlockNumPredecessors(ctx, loop_header);
    for (size_t i = 0; i < n_lh_preds; ++i) {
        size_t pred_succ_idx = 0;
        MLIR_BlockHandle pred = MLIR_GetBlockPredecessor(ctx, loop_header, i,
                                                         &pred_succ_idx);
        if (pred == latch) continue;
        MLIR_OpHandle pterm = MLIR_GetBlockTerminator(ctx, pred);
        size_t cur_n = MLIR_GetOpNumSuccessorOperands(ctx, pterm, pred_succ_idx);
        for (size_t k = cur_n; k < n_lh_args_now; ++k) {
            MLIR_TypeHandle ty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, loop_header, k));
            MLIR_AppendOpSuccessorOperand(st->ctx, pterm, pred_succ_idx,
                                          get_undef_value(st, ty));
        }
    }

    *out_n_lhso = r.n_lhso;
    return r.lhso;
}

// ============================================================================
// llvm.trunc helper (truncate i32 shouldRepeat -> i1 for scf.condition).
// ============================================================================
static MLIR_ValueHandle create_llvm_trunc(LiftState *st, MLIR_BlockHandle in_block,
                                          MLIR_ValueHandle src,
                                          MLIR_TypeHandle dst_ty,
                                          MLIR_LocationHandle loc) {
    MLIR_OpSpec trunc_spec = {0};
    trunc_spec.type = OP_TYPE_LLVM_TRUNC;
    trunc_spec.operands = &src;
    trunc_spec.n_operands = 1;
    trunc_spec.result_types = &dst_ty;
    trunc_spec.n_results = 1;
    trunc_spec.loc = loc;
    MLIR_OpHandle op = MLIR_CreateOpFromSpec(st->ctx, &trunc_spec);
    MLIR_AppendBlockOp(st->ctx, in_block, op);
    MLIR_ValueHandle results[1] = { MLIR_GetOpResult(st->ctx, op, 0) };
    return results[0];
}

// Replace every branch successor in `region` whose target is `old_block`
// with `new_block`. Successor operand lists are left untouched. Used to
// redirect entry edges from outside-the-loop to the new scf.while parent
// block once the loop body has been moved into a fresh region.
static void replace_block_successor_uses(MLIR_Context *ctx,
                                         MLIR_RegionHandle region,
                                         MLIR_BlockHandle old_block,
                                         MLIR_BlockHandle new_block) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    for (size_t i = 0; i < nb; ++i) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, i);
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
        if (term == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t s = 0; s < ns; ++s) {
            if (MLIR_GetOpSuccessor(ctx, term, s) == old_block)
                MLIR_SetOpSuccessor(ctx, term, s, new_block);
        }
    }
}

// ============================================================================
// transformCyclesToSCFLoops  (CFGToSCF.cpp:797-893).
//
// Identifies every outermost cycle (Tarjan SCC with a back edge) in the
// region rooted at `region_entry` and turns each one into an scf.while
// in do-while form. Returns the list of entry blocks of the freshly-
// created scf.while *body* regions (one per cycle) so the recursive
// driver can structuralize them further. NULL on failure.
//
// For each non-trivial SCC:
//   1. If multi-entry: build EdgeMultiplexer over entry+back edges so
//      we get a single loop_header (the mux block).
//   2. createSingleExitingLatch: multiplex back+exit edges through a
//      latch carrying a shouldRepeat i32 discriminator; dispatch exits
//      to a fresh exit_block.
//   3. Compute forward dominance, then transformToReduceLoop for the
//      LCSSA-like fixup so all values leaving the loop flow through
//      exit_block args + loop_header args + back-edge succ operands.
//   4. Make a newLoopParentBlock (replacement for loop_header), move
//      header/body/latch into a fresh region, replace latch's cf.cond_br
//      with llvm.trunc+scf.condition, wrap everything in scf.while
//      attached to newLoopParentBlock with a trivial after-region.
//   5. RAUW the exit_block's args with the scf.while results, splice
//      the post-exit ops into newLoopParentBlock, erase the exit_block.
//   6. Redirect outside-the-loop branches that targeted loop_header to
//      target newLoopParentBlock instead.
// ============================================================================
static MLIR_BlockHandle *transform_cycles_to_scf_loops(MLIR_Context *ctx, 
    LiftState *st, Combiner *combiner, MLIR_BlockHandle region_entry,
    size_t *out_n_new)
{
    *out_n_new = 0;
    MLIR_RegionHandle region = MLIR_GetBlockParentRegion(ctx, region_entry);
    Arena *arena = st->arena;

    SccResult scc = scc_compute(ctx, arena, region);

    MLIR_BlockHandle *new_sub_regions = NULL;
    size_t n_new = 0, cap_new = 0;

    MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(st->ctx, 1, false);

    for (size_t scc_id = 0; scc_id < scc.n_sccs; ++scc_id) {
        if (!scc.scc_is_cycle[scc_id]) continue;

        // Snapshot SCC's block set.
        size_t s_start = scc.scc_starts[scc_id];
        size_t s_end   = scc.scc_starts[scc_id + 1];
        size_t s_n     = s_end - s_start;
        size_t s_cap   = s_n + 4;
        MLIR_BlockHandle *scc_blocks = arena_new_array(arena, MLIR_BlockHandle, s_cap);
        for (size_t i = 0; i < s_n; ++i) {
            scc_blocks[i] = scc.blocks[scc.blocks_in_sccs[s_start + i]];
        }
        #define SCC_INSERT(b_) do { \
            bool _f = false; \
            for (size_t _i = 0; _i < s_n; ++_i) if (scc_blocks[_i] == (b_)) { _f = true; break; } \
            if (!_f) { \
                if (s_n == s_cap) { \
                    size_t _nc = s_cap * 2; \
                    MLIR_BlockHandle *_nb = arena_new_array(arena, MLIR_BlockHandle, _nc); \
                    memcpy(_nb, scc_blocks, sizeof(MLIR_BlockHandle) * s_n); \
                    scc_blocks = _nb; s_cap = _nc; \
                } \
                scc_blocks[s_n++] = (b_); \
            } \
        } while (0)

        CycleEdges edges = calculate_cycle_edges(ctx, arena, &scc, scc_id);
        if (edges.n_entry == 0 || edges.n_back == 0) continue;

        MLIR_BlockHandle loop_header = edge_successor(ctx, edges.entry[0]);
        MLIR_LocationHandle hdr_loc =
            MLIR_GetOpLocation(ctx, MLIR_GetBlockTerminator(ctx, loop_header));

        // (1) Single entry block via multiplexer if needed.
        if (edges.n_entry > 1) {
            size_t n_edges = edges.n_entry + edges.n_back;
            Edge *combined = arena_new_array(arena, Edge, n_edges);
            memcpy(combined, edges.entry, sizeof(Edge) * edges.n_entry);
            memcpy(combined + edges.n_entry, edges.back, sizeof(Edge) * edges.n_back);
            EdgeMultiplexer mux = create_single_entry_block(ctx, st, combined, n_edges, hdr_loc);
            loop_header = mux.mux_block;
        }
        SCC_INSERT(loop_header);

        // (2) Single exiting latch.
        MLIR_LocationHandle back_loc =
            MLIR_GetOpLocation(ctx, MLIR_GetBlockTerminator(ctx, edges.back[0].from_block));
        StructuredLoopProps props = create_single_exiting_latch(ctx, 
            st, combiner, edges.back, edges.n_back, edges.exit, edges.n_exit, back_loc);
        if (!props.ok) return NULL;
        MLIR_BlockHandle latch = props.latch_block;
        MLIR_BlockHandle exit_block = props.exit_block;
        SCC_INSERT(latch);
        SCC_INSERT(loop_header);

        // (3) Forward dominance + transformToReduceLoop.
        DomInfo dom = dom_compute(ctx, arena, region, /*is_post=*/false);
        size_t n_iter = 0;
        MLIR_ValueHandle *iter_vals = transform_to_reduce_loop(ctx, 
            st, &dom, loop_header, exit_block, scc_blocks, s_n,
            &n_iter, hdr_loc);
        if (iter_vals == NULL && n_iter > 0) return NULL;

        // (4) newLoopParentBlock with copies of loop_header's args; insert
        //     before loop_header (still in region at this point).
        size_t n_lh_args = MLIR_GetBlockNumArgs(ctx, loop_header);
        MLIR_BlockHandle newLPB = MLIR_CreateBlock(st->ctx);
        MLIR_InsertRegionBlockBefore(st->ctx, region, newLPB, loop_header);
        MLIR_ValueHandle *lpb_args = n_lh_args
            ? arena_new_array(arena, MLIR_ValueHandle, n_lh_args) : NULL;
        MLIR_TypeHandle *iter_arg_types = n_lh_args
            ? arena_new_array(arena, MLIR_TypeHandle, n_lh_args) : NULL;
        for (size_t i = 0; i < n_lh_args; ++i) {
            iter_arg_types[i] = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, loop_header, i));
            lpb_args[i] = MLIR_AddBlockArgument(st->ctx, newLPB,
                                                iter_arg_types[i], hdr_loc);
        }

        // Move blocks (header first, others, latch last) into the body region in one batch.
        MLIR_RegionHandle body_region = MLIR_CreateRegion(st->ctx);
        MLIR_BlockHandle *ordered = arena_new_array(arena, MLIR_BlockHandle, s_n + 2);
        size_t n_ord = 0;
        ordered[n_ord++] = (latch == loop_header) ? latch : loop_header;
        for (size_t i = 0; i < s_n; ++i) {
            MLIR_BlockHandle b = scc_blocks[i];
            if (b == loop_header || b == latch) continue;
            ordered[n_ord++] = b;
        }
        if (latch != loop_header) {
            ordered[n_ord++] = latch;
        }
        MLIR_MoveBlocksToRegionEnd(st->ctx, ordered, n_ord, body_region);

        // (5) Replace latch's terminator with scf.condition.
        MLIR_OpHandle old_latch_term = MLIR_GetBlockTerminator(ctx, latch);
        MLIR_LocationHandle latch_loc = MLIR_GetOpLocation(ctx, old_latch_term);
        MLIR_EraseOp(st->ctx, old_latch_term);

        MLIR_ValueHandle should_repeat_i1 =
            create_llvm_trunc(st, latch, props.condition, i1_ty, latch_loc);
        create_scf_condition(st->ctx, arena, latch, should_repeat_i1,
                             iter_vals, n_iter, latch_loc);

        // (6) Build the after-region: single block with same arg types as
        //     init args, terminated by scf.yield args.
        MLIR_RegionHandle after_region = MLIR_CreateRegion(st->ctx);
        MLIR_BlockHandle after_block = MLIR_CreateBlock(st->ctx);
        MLIR_AppendRegionBlock(st->ctx, after_region, after_block);
        MLIR_ValueHandle *after_args = n_lh_args
            ? arena_new_array(arena, MLIR_ValueHandle, n_lh_args) : NULL;
        for (size_t i = 0; i < n_lh_args; ++i) {
            after_args[i] = MLIR_AddBlockArgument(st->ctx, after_block,
                                                  iter_arg_types[i], hdr_loc);
        }
        create_scf_yield(st->ctx, arena, after_block, after_args, n_lh_args,
                         hdr_loc);

        // (7) Build scf.while in newLPB. Results match iter args types.
        MLIR_RegionHandle regions[2] = { body_region, after_region };
        MLIR_OpSpec while_spec = {0};
        while_spec.type = OP_TYPE_SCF_WHILE;
        while_spec.operands = lpb_args;
        while_spec.n_operands = (uint32_t)n_lh_args;
        while_spec.result_types = iter_arg_types;
        while_spec.n_results = (uint32_t)n_lh_args;
        while_spec.regions = regions;
        while_spec.n_regions = 2;
        while_spec.loc = hdr_loc;
        MLIR_OpHandle scf_while = MLIR_CreateOpFromSpec(st->ctx, &while_spec);
        MLIR_AppendBlockOp(st->ctx, newLPB, scf_while);
        MLIR_ValueHandle *results = n_lh_args
            ? arena_new_array(arena, MLIR_ValueHandle, n_lh_args) : NULL;
        for (size_t i = 0; i < n_lh_args; ++i) {
            results[i] = MLIR_GetOpResult(st->ctx, scf_while, i);
        }

        // (8) RAUW exit_block's args with scf.while results.
        size_t n_exit_args = MLIR_GetBlockNumArgs(ctx, exit_block);
        size_t n_share = n_exit_args < n_lh_args ? n_exit_args : n_lh_args;
        for (size_t i = 0; i < n_share; ++i) {
            MLIR_ReplaceAllUsesOfValue(st->ctx, MLIR_GetBlockArg(ctx, exit_block, i),
                                       results[i]);
        }

        // (9) Redirect predecessors of loop_header (now in scf.while body)
        //     that are still in `region` to target newLPB instead.
        replace_block_successor_uses(st->ctx, region, loop_header, newLPB);

        // (10) Splice exit_block's ops into newLPB, erase exit_block.
        MLIR_SpliceBlockOps(st->ctx, newLPB, exit_block);
        MLIR_EraseBlock(st->ctx, exit_block);

        // Record the body's entry block for the recursive driver.
        if (n_new == cap_new) {
            size_t nc = cap_new ? cap_new * 2 : 4;
            MLIR_BlockHandle *na = arena_new_array(arena, MLIR_BlockHandle, nc);
            if (n_new) memcpy(na, new_sub_regions, sizeof(MLIR_BlockHandle) * n_new);
            new_sub_regions = na; cap_new = nc;
        }
        new_sub_regions[n_new++] = loop_header;

        #undef SCC_INSERT
    }

    *out_n_new = n_new;
    return new_sub_regions;
}

// ============================================================================
// transformToStructuredCFBranches  (CFGToSCF.cpp:944-1216).
//
// Transforms the first occurrence of conditional control flow at
// `region_entry` into structured scf.if / scf.index_switch ops.
// Returns the list of new sub-region entry blocks the recursive driver
// needs to descend into. NULL on failure. When *out_n_new == SIZE_MAX
// the caller should treat that as "no progress / not lifted" (we did not
// recognize this branch op shape — switch).
// ============================================================================
static bool is_region_exit_block(MLIR_Context *ctx, MLIR_BlockHandle b) {
    MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, b);
    if (term == MLIR_INVALID_HANDLE) return true;
    return MLIR_GetOpNumSuccessors(ctx, term) == 0;
}

// `parent_block` and `to_redirect_idx` together describe an edge in the
// successor list of `parent_term`. Mutate to point at `new_succ`.
static void edge_set_succ(MLIR_Context *ctx, MLIR_OpHandle parent_term,
                          size_t succ_idx, MLIR_BlockHandle new_succ) {
    MLIR_SetOpSuccessor(ctx, parent_term, succ_idx, new_succ);
}

// Append a block to a dynamic block set if not already present. Returns
// new size.
static size_t block_set_insert(Arena *arena, MLIR_BlockHandle **set,
                               size_t n, size_t *cap, MLIR_BlockHandle b) {
    if (block_set_contains(*set, n, b)) return n;
    if (n == *cap) {
        size_t nc = *cap ? *cap * 2 : 8;
        MLIR_BlockHandle *nb = arena_new_array(arena, MLIR_BlockHandle, nc);
        if (n) memcpy(nb, *set, sizeof(MLIR_BlockHandle) * n);
        *set = nb; *cap = nc;
    }
    (*set)[n++] = b;
    return n;
}

// DFS-collect all blocks dominated by `root` in the forward dominance
// tree. `dom` must be forward dominance over the parent region of `root`.
// Output is appended to *out (arena-allocated, grows dynamically).
static size_t collect_dominated_blocks(Arena *arena, const DomInfo *dom,
                                       MLIR_BlockHandle root,
                                       MLIR_BlockHandle **out,
                                       size_t n, size_t *cap) {
    size_t n_in = dom->n_real;
    size_t r_idx = dom_po_index_of(dom, root);
    if (r_idx == SIZE_MAX) return n;
    size_t *stack = arena_new_array(arena, size_t, n_in ? n_in : 1);
    size_t sp = 0;
    stack[sp++] = r_idx;
    while (sp > 0) {
        size_t cur = stack[--sp];
        MLIR_BlockHandle b = dom->po_blocks[cur];
        // A dominator tree DFS visits each node in the subtree exactly once.
        if (n == *cap) {
            size_t nc = *cap ? (*cap) * 2 : 8;
            MLIR_BlockHandle *na = arena_new_array(arena, MLIR_BlockHandle, nc);
            if (n) memcpy(na, *out, sizeof(MLIR_BlockHandle) * n);
            *out = na; *cap = nc;
        }
        (*out)[n++] = b;
        size_t ce = dom->child_off[cur + 1];
        for (size_t ci = dom->child_off[cur]; ci < ce; ++ci) {
            stack[sp++] = dom->children[ci];
        }
    }
    return n;
}

// Holds the result of transform_to_structured_cf_branches.
typedef struct {
    MLIR_BlockHandle *new_sub_regions;
    size_t            n_new_sub_regions;
    bool              ok;
    bool              made_progress;   // false: branch shape unhandled, no IR change
} BranchXformResult;

static BranchXformResult transform_to_structured_cf_branches(MLIR_Context *ctx,
    LiftState *st, Arena *arena, MLIR_BlockHandle region_entry, MLIR_RegionHandle cur_region)
{
    BranchXformResult res = {0};
    res.ok = true;
    res.made_progress = true;

    MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, region_entry);
    if (term == MLIR_INVALID_HANDLE) { res.ok = false; return res; }
    size_t num_succ = MLIR_GetOpNumSuccessors(ctx, term);

    // Trivial: 0 successors (return-like).
    if (num_succ == 0) return res;

    // Single successor: splice and replace successor args with operands.
    if (num_succ == 1) {
        MLIR_BlockHandle succ = MLIR_GetOpSuccessor(ctx, term, 0);
        if (succ == region_entry) { res.ok = false; return res; }  // self-loop
        size_t n_args = MLIR_GetBlockNumArgs(ctx, succ);
        size_t n_so   = MLIR_GetOpNumSuccessorOperands(ctx, term, 0);
        size_t n_share = n_args < n_so ? n_args : n_so;
        for (size_t i = 0; i < n_share; ++i) {
            MLIR_ValueHandle old_v = MLIR_GetBlockArg(ctx, succ, i);
            MLIR_ValueHandle new_v = MLIR_GetOpSuccessorOperand(ctx, term, 0, i);
            MLIR_ReplaceAllUsesOfValue(st->ctx, old_v, new_v);
        }
        MLIR_EraseOp(st->ctx, term);
        MLIR_SpliceBlockOps(st->ctx, region_entry, succ);
        // succ must have no remaining preds now (was uniquely entered).
        if (MLIR_GetBlockNumPredecessors(ctx, succ) == 0) {
            MLIR_EraseBlock(st->ctx, succ);
        }
        res.new_sub_regions = arena_new_array(arena, MLIR_BlockHandle, 1);
        res.new_sub_regions[0] = region_entry;
        res.n_new_sub_regions = 1;
        return res;
    }

    // Multi-successor. cf.cond_br -> scf.if; cf.switch -> scf.index_switch.
    // Any other multi-successor terminator is left in place and we recurse
    // into the children.
    MLIR_OpType term_type = MLIR_GetOpType(ctx, term);
    bool is_cond_br = term_type == (st->llvm_cfg ? OP_TYPE_LLVM_COND_BR : OP_TYPE_CF_COND_BR);
    bool is_switch  = term_type == (st->llvm_cfg ? OP_TYPE_LLVM_SWITCH : OP_TYPE_CF_SWITCH);
    if (!is_cond_br && !is_switch) {
        // Not lifted; caller's worklist should still try children.
        res.made_progress = false;
        MLIR_BlockHandle *succs = arena_new_array(arena, MLIR_BlockHandle, num_succ);
        for (size_t i = 0; i < num_succ; ++i) succs[i] = MLIR_GetOpSuccessor(ctx, term, i);
        res.new_sub_regions = succs;
        res.n_new_sub_regions = num_succ;
        return res;
    }

    MLIR_BlockHandle **branch_regions = arena_new_array(arena, MLIR_BlockHandle*, num_succ);
    size_t *n_br = arena_new_array(arena, size_t, num_succ);
    size_t *cap_br = arena_new_array(arena, size_t, num_succ);
    memset(branch_regions, 0, sizeof(MLIR_BlockHandle*) * num_succ);
    memset(n_br, 0, sizeof(size_t) * num_succ);
    memset(cap_br, 0, sizeof(size_t) * num_succ);

    MLIR_BlockHandle continuation = MLIR_INVALID_HANDLE;
    bool fast_matched = false;

    // O(1) fast path for simple if-then, if-else, 2-arm diamonds, and
    // 1-block early-exit splits: avoids dom_compute + BlockMap completely.
    if (is_cond_br && num_succ == 2) {
        MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, term, 0);
        MLIR_BlockHandle s1 = MLIR_GetOpSuccessor(ctx, term, 1);
        if (s0 != s1 && s0 != region_entry && s1 != region_entry) {
            size_t np0 = MLIR_GetBlockNumPredecessors(ctx, s0);
            size_t np1 = MLIR_GetBlockNumPredecessors(ctx, s1);
            MLIR_OpHandle t0 = (np0 == 1) ? MLIR_GetBlockTerminator(ctx, s0) : MLIR_INVALID_HANDLE;
            MLIR_OpHandle t1 = (np1 == 1) ? MLIR_GetBlockTerminator(ctx, s1) : MLIR_INVALID_HANDLE;
            size_t ns0 = (t0 != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, t0) : 0;
            size_t ns1 = (t1 != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, t1) : 0;
            if (np0 == 1 && ns0 == 1 && MLIR_GetOpSuccessor(ctx, t0, 0) == s1 && np1 >= 2) {
                branch_regions[0] = arena_new_array(arena, MLIR_BlockHandle, 1);
                branch_regions[0][0] = s0;
                n_br[0] = 1;
                continuation = s1;
                fast_matched = true;
            } else if (np1 == 1 && ns1 == 1 && MLIR_GetOpSuccessor(ctx, t1, 0) == s0 && np0 >= 2) {
                branch_regions[1] = arena_new_array(arena, MLIR_BlockHandle, 1);
                branch_regions[1][0] = s1;
                n_br[1] = 1;
                continuation = s0;
                fast_matched = true;
            } else if (np0 == 1 && ns0 == 1 && np1 == 1 && ns1 == 1) {
                MLIR_BlockHandle m0 = MLIR_GetOpSuccessor(ctx, t0, 0);
                MLIR_BlockHandle m1 = MLIR_GetOpSuccessor(ctx, t1, 0);
                if (m0 == m1 && m0 != region_entry && m0 != s0 && m0 != s1 &&
                    MLIR_GetBlockNumPredecessors(ctx, m0) >= 2) {
                    branch_regions[0] = arena_new_array(arena, MLIR_BlockHandle, 1);
                    branch_regions[0][0] = s0;
                    n_br[0] = 1;
                    branch_regions[1] = arena_new_array(arena, MLIR_BlockHandle, 1);
                    branch_regions[1][0] = s1;
                    n_br[1] = 1;
                    continuation = m0;
                    fast_matched = true;
                }
            }
            // Fast path for `if (cond) { 1-block -> exit } <rest of region>`:
            // when one arm jumps straight to the region's unique exit block `ex`
            // (n_succs == 0, n_preds >= 2) and the other arm has np == 1, the other
            // arm dominates all remaining blocks in the DAG region.
            if (!fast_matched && np0 == 1 && np1 == 1) {
                int short_arm = -1;
                MLIR_BlockHandle ex = MLIR_INVALID_HANDLE;
                if (ns0 == 1) {
                    MLIR_BlockHandle c0 = MLIR_GetOpSuccessor(ctx, t0, 0);
                    if (c0 != region_entry && c0 != s0 && c0 != s1) {
                        MLIR_OpHandle tex = MLIR_GetBlockTerminator(ctx, c0);
                        size_t nsex = (tex != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, tex) : 0;
                        if (nsex == 0 && MLIR_GetBlockNumPredecessors(ctx, c0) >= 2) {
                            short_arm = 0; ex = c0;
                        }
                    }
                }
                if (short_arm < 0 && ns1 == 1) {
                    MLIR_BlockHandle c1 = MLIR_GetOpSuccessor(ctx, t1, 0);
                    if (c1 != region_entry && c1 != s0 && c1 != s1) {
                        MLIR_OpHandle tex = MLIR_GetBlockTerminator(ctx, c1);
                        size_t nsex = (tex != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, tex) : 0;
                        if (nsex == 0 && MLIR_GetBlockNumPredecessors(ctx, c1) >= 2) {
                            short_arm = 1; ex = c1;
                        }
                    }
                }
                if (short_arm >= 0) {
                    MLIR_BlockHandle s_short = (short_arm == 0) ? s0 : s1;
                    MLIR_BlockHandle s_long  = (short_arm == 0) ? s1 : s0;
                    size_t nb_reg = MLIR_GetRegionNumBlocks(ctx, cur_region);
                    MLIR_BlockHandle *long_arr = arena_new_array(arena, MLIR_BlockHandle, nb_reg);
                    size_t n_long = 0;
                    long_arr[n_long++] = s_long;
                    bool ok_fast = true;
                    for (size_t bi = 0; bi < nb_reg; ++bi) {
                        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, cur_region, bi);
                        if (b == region_entry || b == s_short || b == s_long || b == ex) continue;
                        MLIR_OpHandle bt = MLIR_GetBlockTerminator(ctx, b);
                        size_t bns = (bt != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, bt) : 0;
                        if (bns == 0 || MLIR_GetBlockNumPredecessors(ctx, b) == 0) {
                            ok_fast = false;
                            break;
                        }
                        long_arr[n_long++] = b;
                    }
                    if (ok_fast) {
                        branch_regions[short_arm] = arena_new_array(arena, MLIR_BlockHandle, 1);
                        branch_regions[short_arm][0] = s_short;
                        n_br[short_arm] = 1;
                        branch_regions[1 - short_arm] = long_arr;
                        n_br[1 - short_arm] = n_long;
                        continuation = ex;
                        fast_matched = true;
                    }
                }
            }
        }
    }

    if (!fast_matched) {
    DomInfo dom_val = dom_compute_ex(ctx, arena, cur_region, /*is_post=*/false, /*is_dag=*/true);
    const DomInfo *dom = &dom_val;

    // Compute branch regions: blocks dominated by each successor edge.
    // Edge dominates iff region_entry is the unique predecessor of succ.
    BlockMap not_continuation;
    block_map_init(arena, &not_continuation, dom->n_real > 8 ? dom->n_real : 8);
    block_map_insert(&not_continuation, region_entry, 0);

    for (size_t i = 0; i < num_succ; ++i) {
        MLIR_BlockHandle succ = MLIR_GetOpSuccessor(ctx, term, i);
        if (MLIR_GetBlockNumPredecessors(ctx, succ) != 1) continue;
        // succ is solely dominated by region_entry; collect dom-subtree.
        n_br[i] = collect_dominated_blocks(arena, dom, succ,
                                           &branch_regions[i], n_br[i], &cap_br[i]);
        for (size_t k = 0; k < n_br[i]; ++k) {
            block_map_insert(&not_continuation, branch_regions[i][k], 0);
        }
    }

    // Collect continuation edges. Each entry: (from_block, succ_idx).
    Edge *cont_edges = NULL;
    size_t n_ce = 0, cap_ce = 0;
    bool cont_post_dom_all = true;
    bool no_succ_has_cont_edge = true;

    for (size_t i = 0; i < num_succ; ++i) {
        if (n_br[i] == 0) {
            // Empty branch region: succ itself is in continuation.
            if (n_ce == cap_ce) {
                size_t nc = cap_ce ? cap_ce * 2 : 4;
                Edge *na = arena_new_array(arena, Edge, nc);
                if (n_ce) memcpy(na, cont_edges, sizeof(Edge) * n_ce);
                cont_edges = na; cap_ce = nc;
            }
            cont_edges[n_ce++] = (Edge){ .from_block = region_entry, .succ_idx = i };
            no_succ_has_cont_edge = false;
            continue;
        }
        for (size_t k = 0; k < n_br[i]; ++k) {
            MLIR_BlockHandle b = branch_regions[i][k];
            if (is_region_exit_block(ctx, b)) {
                cont_post_dom_all = false;
                // Add all incoming edges from outside the branch region
                // as continuation edges (we'll join return-likes through mux).
                size_t np = MLIR_GetBlockNumPredecessors(ctx, b);
                for (size_t p = 0; p < np; ++p) {
                    size_t pred_succ_idx = 0;
                    MLIR_BlockHandle pred = MLIR_GetBlockPredecessor(ctx, b, p, &pred_succ_idx);
                    if (n_ce == cap_ce) {
                        size_t nc = cap_ce ? cap_ce * 2 : 4;
                        Edge *na = arena_new_array(arena, Edge, nc);
                        if (n_ce) memcpy(na, cont_edges, sizeof(Edge) * n_ce);
                        cont_edges = na; cap_ce = nc;
                    }
                    cont_edges[n_ce++] = (Edge){ .from_block = pred, .succ_idx = pred_succ_idx };
                }
                continue;
            }
            MLIR_OpHandle bterm = MLIR_GetBlockTerminator(ctx, b);
            if (bterm == MLIR_INVALID_HANDLE) continue;
            size_t bns = MLIR_GetOpNumSuccessors(ctx, bterm);
            for (size_t s = 0; s < bns; ++s) {
                MLIR_BlockHandle bs = MLIR_GetOpSuccessor(ctx, bterm, s);
                if (block_map_get(&not_continuation, bs) != SIZE_MAX) continue;
                if (n_ce == cap_ce) {
                    size_t nc = cap_ce ? cap_ce * 2 : 4;
                    Edge *na = arena_new_array(arena, Edge, nc);
                    if (n_ce) memcpy(na, cont_edges, sizeof(Edge) * n_ce);
                    cont_edges = na; cap_ce = nc;
                }
                cont_edges[n_ce++] = (Edge){ .from_block = b, .succ_idx = s };
                no_succ_has_cont_edge = false;
            }
        }
    }

    // Case 2: no continuation edge — branches all end in return-likes
    // (e.g. scf.yield in a sub-region created by a previous lift, or
    // func.return at the top level if M5 didn't run).
    //
    // If every region-exit terminator in every branch arm has the same
    // op name and operand signature, we can synthesize a common
    // continuation: a fresh block taking those operand types as block
    // args and emitting the same terminator op using them. Each exit
    // terminator gets rewritten to `cf.br(operands) -> continuation`.
    // After this rewrite the worklist will re-enter M8 on `region_entry`
    // with a real continuation in place, and the main lift path fires.
    if (no_succ_has_cont_edge) {
        // Collect (block, term) pairs for every exit terminator in
        // every arm, and verify signature match. ExitTermRec is
        // declared at file scope (tinyC parser limitation).
        size_t cap_et = 0, n_et = 0;
        ExitTermRec *exit_terms = NULL;
        MLIR_OpType canon_type = OP_TYPE_UNREGISTERED;
        size_t canon_n_ops = 0;
        MLIR_TypeHandle *canon_types = NULL;
        bool all_match = true;
        bool any_exit = false;
        for (size_t i = 0; i < num_succ && all_match; ++i) {
            for (size_t k = 0; k < n_br[i] && all_match; ++k) {
                MLIR_BlockHandle b = branch_regions[i][k];
                if (!is_region_exit_block(ctx, b)) continue;
                MLIR_OpHandle t = MLIR_GetBlockTerminator(ctx, b);
                if (t == MLIR_INVALID_HANDLE) { all_match = false; break; }
                MLIR_OpType tt = MLIR_GetOpType(ctx, t);
                size_t no = MLIR_GetOpNumOperands(ctx, t);
                if (!any_exit) {
                    canon_type = tt;
                    canon_n_ops = no;
                    canon_types = no ? arena_new_array(arena, MLIR_TypeHandle, no) : NULL;
                    for (size_t a = 0; a < no; ++a)
                        canon_types[a] = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, t, a));
                    any_exit = true;
                } else {
                    if (canon_type != tt || canon_n_ops != no) {
                        all_match = false; break;
                    }
                    for (size_t a = 0; a < no; ++a) {
                        if (canon_types[a] != MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, t, a))) {
                            all_match = false; break;
                        }
                    }
                }
                if (n_et == cap_et) {
                    size_t nc = cap_et ? cap_et * 2 : 4;
                    ExitTermRec *na = arena_new_array(arena, ExitTermRec, nc);
                    if (n_et) memcpy(na, exit_terms, sizeof(ExitTermRec) * n_et);
                    exit_terms = na; cap_et = nc;
                }
                exit_terms[n_et].block = b;
                exit_terms[n_et].term = t;
                n_et++;
            }
        }

        if (all_match && any_exit) {
            // Synthesize the continuation.
            MLIR_LocationHandle loc = MLIR_GetOpLocation(ctx, exit_terms[0].term);
            MLIR_BlockHandle cont = MLIR_CreateBlock(st->ctx);
            for (size_t a = 0; a < canon_n_ops; ++a)
                MLIR_AddBlockArgument(st->ctx, cont, canon_types[a], loc);
            MLIR_RegionHandle parent_region = MLIR_GetBlockParentRegion(ctx, region_entry);
            MLIR_InsertRegionBlockBefore(st->ctx, parent_region, cont,
                                         MLIR_INVALID_HANDLE);
            MLIR_ValueHandle *cargs = canon_n_ops
                ? arena_new_array(arena, MLIR_ValueHandle, canon_n_ops) : NULL;
            for (size_t a = 0; a < canon_n_ops; ++a)
                cargs[a] = MLIR_GetBlockArg(ctx, cont, a);
            // Same op as the exit terminators (all of type canon_type).
            MLIR_OpSpec cspec = {0};
            cspec.type = canon_type;
            cspec.operands = cargs;
            cspec.n_operands = (uint32_t)canon_n_ops;
            cspec.loc = loc;
            MLIR_OpHandle cterm = MLIR_CreateOpFromSpec(st->ctx, &cspec);
            MLIR_AppendBlockOp(st->ctx, cont, cterm);

            // Replace each exit terminator with cf.br(operands) -> cont.
            for (size_t i = 0; i < n_et; ++i) {
                MLIR_OpHandle t = exit_terms[i].term;
                size_t no = MLIR_GetOpNumOperands(ctx, t);
                MLIR_ValueHandle *ops = no
                    ? arena_new_array(arena, MLIR_ValueHandle, no) : NULL;
                for (size_t a = 0; a < no; ++a)
                    ops[a] = MLIR_GetOpOperand(ctx, t, a);
                MLIR_LocationHandle tloc = MLIR_GetOpLocation(ctx, t);
                MLIR_BlockHandle bb = exit_terms[i].block;
                MLIR_EraseOp(st->ctx, t);
                create_cf_br_in_block(st->ctx, arena, st->llvm_cfg, bb, cont,
                                      ops, no, tloc);
            }

            // Re-queue region_entry; next pass will lift normally.
            res.new_sub_regions = arena_new_array(arena, MLIR_BlockHandle, 1);
            res.new_sub_regions[0] = region_entry;
            res.n_new_sub_regions = 1;
            return res;
        }

        // Fallback: recurse into each successor as a single-entry
        // single-exit subregion (unchanged from before).
        MLIR_BlockHandle *out = arena_new_array(arena, MLIR_BlockHandle, num_succ);
        for (size_t i = 0; i < num_succ; ++i) out[i] = MLIR_GetOpSuccessor(ctx, term, i);
        res.new_sub_regions = out;
        res.n_new_sub_regions = num_succ;
        return res;
    }

    // Find unique continuation block (or NULL).
    bool single = true;
    for (size_t i = 0; i < n_ce; ++i) {
        MLIR_BlockHandle s = MLIR_GetOpSuccessor(ctx, 
            MLIR_GetBlockTerminator(ctx, cont_edges[i].from_block), cont_edges[i].succ_idx);
        if (continuation == MLIR_INVALID_HANDLE) continuation = s;
        else if (continuation != s) { single = false; break; }
    }

    if (!single || !cont_post_dom_all) {
        MLIR_LocationHandle loc = MLIR_GetOpLocation(ctx, 
            MLIR_GetBlockTerminator(ctx, cont_edges[0].from_block));
        EdgeMultiplexer mux = create_single_entry_block(ctx, st, cont_edges, n_ce, loc);
        continuation = mux.mux_block;
    }

    // Case 3: not fully post-dominated — re-process this same region_entry
    // after the mux block is in place.
    if (!cont_post_dom_all) {
        res.new_sub_regions = arena_new_array(arena, MLIR_BlockHandle, 1);
        res.new_sub_regions[0] = region_entry;
        res.n_new_sub_regions = 1;
        return res;
    }
    } // end if (!fast_matched)

    // Build conditional regions. For each successor:
    //   - empty branch region: a single dummy block carrying entry-edge operands.
    //   - non-empty:           run createSingleExitBranchRegion logic.
    //
    // Each region's entry block carries args matching the entry-edge's
    // successor operands. We RAUW those args with the operand values and
    // erase the args (they are "redundant" since the dominating entry
    // edge supplies a specific value).
    MLIR_RegionHandle *regions = arena_new_array(arena, MLIR_RegionHandle, num_succ);

    // Empty blocks created by case logic: each carries the values it
    // needs to yield to the structured op (EmptyBlockRec at file scope).
    EmptyBlockRec *empty_blocks = NULL;
    size_t n_eb = 0, cap_eb = 0;

    MLIR_BlockHandle *new_sub = arena_new_array(arena, MLIR_BlockHandle, num_succ + 1);
    size_t n_new = 0;

    // Snapshot the cf.br terminators of branch_regions[i][k] that point to
    // `continuation`. These need their cf.br → scf.yield rewrite once the
    // scf.if op exists. We collect them here, *before* MoveBlockToRegionEnd
    // takes the blocks out of `continuation`'s region — afterwards
    // MLIR_GetBlockNumPredecessors(ctx, continuation) can no longer see them
    // (predecessor lookup is region-scoped). PredRec is at file scope.
    // The upper bound on entries is the total number of terminator
    // successor slots (a cf.switch terminator can contribute multiple
    // edges into `continuation` from a single branch block).
    size_t max_preds = 0;
    for (size_t i = 0; i < num_succ; ++i) {
        for (size_t k = 0; k < n_br[i]; ++k) {
            MLIR_OpHandle bterm = MLIR_GetBlockTerminator(ctx, branch_regions[i][k]);
            if (bterm == MLIR_INVALID_HANDLE) continue;
            max_preds += MLIR_GetOpNumSuccessors(ctx, bterm);
        }
    }
    PredRec *preds = max_preds
        ? arena_new_array(arena, PredRec, max_preds) : NULL;
    size_t n_preds = 0;
    for (size_t i = 0; i < num_succ; ++i) {
        for (size_t k = 0; k < n_br[i]; ++k) {
            MLIR_BlockHandle b = branch_regions[i][k];
            MLIR_OpHandle bterm = MLIR_GetBlockTerminator(ctx, b);
            if (bterm == MLIR_INVALID_HANDLE) continue;
            size_t bns = MLIR_GetOpNumSuccessors(ctx, bterm);
            for (size_t s = 0; s < bns; ++s) {
                if (MLIR_GetOpSuccessor(ctx, bterm, s) == continuation) {
                    preds[n_preds].op = bterm;
                    preds[n_preds].succ_idx = s;
                    n_preds++;
                }
            }
        }
    }

    for (size_t i = 0; i < num_succ; ++i) {
        regions[i] = MLIR_CreateRegion(st->ctx);
        if (n_br[i] == 0) {
            // Dummy block carrying entry-edge operands.
            size_t n_eop = MLIR_GetOpNumSuccessorOperands(ctx, term, i);
            MLIR_ValueHandle *vals = n_eop
                ? arena_new_array(arena, MLIR_ValueHandle, n_eop) : NULL;
            for (size_t k = 0; k < n_eop; ++k)
                vals[k] = MLIR_GetOpSuccessorOperand(ctx, term, i, k);
            MLIR_BlockHandle eb = MLIR_CreateBlock(st->ctx);
            MLIR_AppendRegionBlock(st->ctx, regions[i], eb);
            if (n_eb == cap_eb) {
                size_t nc = cap_eb ? cap_eb * 2 : 4;
                EmptyBlockRec *na = arena_new_array(arena, EmptyBlockRec, nc);
                if (n_eb) memcpy(na, empty_blocks, sizeof(EmptyBlockRec) * n_eb);
                empty_blocks = na; cap_eb = nc;
            }
            empty_blocks[n_eb].block = eb;
            empty_blocks[n_eb].vals = vals;
            empty_blocks[n_eb].n_vals = n_eop;
            n_eb++;
            continue;
        }

        // createSingleExitBranchRegion: find blocks-with-edge-to-continuation,
        // and if more than one such edge exists, route them through a fresh
        // exit block.
        MLIR_BlockHandle single_exit = MLIR_INVALID_HANDLE;
        bool have_prev = false;
        size_t prev_blk_idx = 0; size_t prev_succ_idx = 0;
        for (size_t k = 0; k < n_br[i]; ++k) {
            MLIR_BlockHandle b = branch_regions[i][k];
            MLIR_OpHandle bterm = MLIR_GetBlockTerminator(ctx, b);
            if (bterm == MLIR_INVALID_HANDLE) continue;
            size_t bns = MLIR_GetOpNumSuccessors(ctx, bterm);
            for (size_t s = 0; s < bns; ++s) {
                if (MLIR_GetOpSuccessor(ctx, bterm, s) != continuation) continue;
                if (!have_prev) {
                    have_prev = true;
                    prev_blk_idx = k; prev_succ_idx = s;
                    continue;
                }
                if (single_exit == MLIR_INVALID_HANDLE) {
                    single_exit = MLIR_CreateBlock(st->ctx);
                    size_t n_cont_args = MLIR_GetBlockNumArgs(ctx, continuation);
                    MLIR_ValueHandle *seb_args = n_cont_args
                        ? arena_new_array(arena, MLIR_ValueHandle, n_cont_args) : NULL;
                    for (size_t a = 0; a < n_cont_args; ++a) {
                        MLIR_TypeHandle ty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, continuation, a));
                        seb_args[a] = MLIR_AddBlockArgument(st->ctx, single_exit, ty,
                                                            MLIR_GetOpLocation(ctx, bterm));
                    }
                    // Redirect the first matching edge to single_exit.
                    MLIR_BlockHandle prev_b = branch_regions[i][prev_blk_idx];
                    edge_set_succ(st->ctx, MLIR_GetBlockTerminator(ctx, prev_b),
                                  prev_succ_idx, single_exit);
                    if (n_eb == cap_eb) {
                        size_t nc = cap_eb ? cap_eb * 2 : 4;
                        EmptyBlockRec *na = arena_new_array(arena, EmptyBlockRec, nc);
                        if (n_eb) memcpy(na, empty_blocks, sizeof(EmptyBlockRec) * n_eb);
                        empty_blocks = na; cap_eb = nc;
                    }
                    empty_blocks[n_eb].block = single_exit;
                    empty_blocks[n_eb].vals = seb_args;
                    empty_blocks[n_eb].n_vals = n_cont_args;
                    n_eb++;
                }
                edge_set_succ(st->ctx, bterm, s, single_exit);
            }
        }

        // Move branch region's blocks into `regions[i]` in a single O(N) batch.
        MLIR_MoveBlocksToRegionEnd(st->ctx, branch_regions[i], n_br[i], regions[i]);
        if (single_exit != MLIR_INVALID_HANDLE) {
            MLIR_MoveBlockToRegionEnd(st->ctx, single_exit, regions[i]);
        }

        // The first block in regions[i] is the entry. Replace its args
        // with the entry-edge operands and erase them.
        MLIR_BlockHandle entry_b = MLIR_GetRegionBlock(ctx, regions[i], 0);
        size_t n_eargs = MLIR_GetBlockNumArgs(ctx, entry_b);
        size_t n_eop   = MLIR_GetOpNumSuccessorOperands(ctx, term, i);
        size_t n_share = n_eargs < n_eop ? n_eargs : n_eop;
        for (size_t a = 0; a < n_share; ++a) {
            MLIR_ValueHandle nv = MLIR_GetOpSuccessorOperand(ctx, term, i, a);
            MLIR_ReplaceAllUsesOfValue(st->ctx, MLIR_GetBlockArg(ctx, entry_b, a), nv);
        }
        if (n_eargs) MLIR_EraseBlockArguments(st->ctx, entry_b, 0, n_eargs);

        new_sub[n_new++] = entry_b;
    }

    // Build the structured branch op:
    //   cf.cond_br -> scf.if  (regions = [then, else])
    //   cf.switch  -> scf.index_switch  (regions = [case0, ..., caseN-1, default];
    //                                     CFGToSCF reorders so the default
    //                                     (= our regions[0]) goes LAST and
    //                                     case_values map onto cases attr).
    size_t n_cont_args = MLIR_GetBlockNumArgs(ctx, continuation);
    MLIR_TypeHandle *result_types = n_cont_args
        ? arena_new_array(arena, MLIR_TypeHandle, n_cont_args) : NULL;
    for (size_t i = 0; i < n_cont_args; ++i)
        result_types[i] = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, continuation, i));

    MLIR_LocationHandle term_loc = MLIR_GetOpLocation(ctx, term);

    MLIR_OpHandle if_op;
    if (is_cond_br) {
        // cf.cond_br operand 0 is the i1 condition; succs are [then, else].
        MLIR_ValueHandle cond_v = MLIR_GetOpOperand(ctx, term, 0);
        MLIR_OpSpec if_spec = {0};
        if_spec.type = OP_TYPE_SCF_IF;
        if_spec.operands = &cond_v;
        if_spec.n_operands = 1;
        if_spec.result_types = result_types;
        if_spec.n_results = (uint32_t)n_cont_args;
        if_spec.regions = regions;
        if_spec.n_regions = 2;
        if_spec.loc = term_loc;
        if_op = MLIR_CreateOpFromSpec(st->ctx, &if_spec);
        MLIR_AppendBlockOp(st->ctx, region_entry, if_op);
    } else {
        // cf.switch: operand 0 is the i32 flag; succs are [default, case0..caseN-1].
        // case_values attr (DenseI32Array) gives the case values.
        // Upstream's scf.index_switch takes an `index` selector, which would
        // need an arith.index_castui here. The consumers of this lift are
        // LLVM-dialect backends (wasm, aarch64) that compare the selector as
        // a 32-bit value, so hand them the i32 flag directly: no cast op, and
        // no extend/wrap pair in the generated code for every switch.
        // regions = [case0..caseN-1, default], and a `cases` DenseI64Array attr.
        MLIR_ValueHandle flag = MLIR_GetOpOperand(ctx, term, 0);

        // The case_values attribute: a dense i32 array.
        size_t n_cases = num_succ - 1;
        int64_t *cases_i64 = n_cases
            ? arena_new_array(arena, int64_t, n_cases) : NULL;
        bool parsed = false;
        MLIR_AttributeHandle cva = MLIR_GetOpAttr(ctx, term, MLIR_KEY_CASE_VALUES);
        if (cva != MLIR_INVALID_HANDLE) {
            size_t n_parsed = MLIR_GetAttributeDenseSize(st->ctx, cva);
            if (n_parsed > n_cases) n_parsed = n_cases;
            for (size_t k = 0; k < n_parsed; k++)
                cases_i64[k] = MLIR_GetAttributeDenseElement(st->ctx, cva, k);
            parsed = (n_parsed == n_cases);
        }
        if (!parsed) {
            // Couldn't parse - bail out. Should not happen.
            res.ok = false;
            return res;
        }

        // scf.index_switch region order: regions[0] = default,
        // regions[1..N] = case 0..N-1 (matches cf.switch's successor
        // order, where succs[0] = default, succs[1..N] = cases).
        MLIR_NamedAttr cases_attr = MLIR_Named(MLIR_KEY_CASES, MLIR_CreateAttributeDenseI64Array(
            st->ctx, cases_i64, n_cases));
        MLIR_OpSpec sw_spec = {0};
        sw_spec.type = OP_TYPE_SCF_INDEX_SWITCH;
        sw_spec.operands = &flag;
        sw_spec.n_operands = 1;
        sw_spec.result_types = result_types;
        sw_spec.n_results = (uint32_t)n_cont_args;
        sw_spec.attrs = &cases_attr;
        sw_spec.n_attrs = 1;
        sw_spec.regions = regions;
        sw_spec.n_regions = (uint32_t)num_succ;
        sw_spec.loc = term_loc;
        if_op = MLIR_CreateOpFromSpec(st->ctx, &sw_spec);
        MLIR_AppendBlockOp(st->ctx, region_entry, if_op);
    }

    MLIR_ValueHandle *if_results = n_cont_args
        ? arena_new_array(arena, MLIR_ValueHandle, n_cont_args) : NULL;
    for (size_t i = 0; i < n_cont_args; ++i) {
        if_results[i] = MLIR_GetOpResult(st->ctx, if_op, i);
    }

    // Erase the original cf.cond_br / cf.switch.
    MLIR_EraseOp(st->ctx, term);

    // Emit scf.yield in each empty block. We do this for both
    // newly-created exit blocks and dummy blocks for empty branch regions.
    for (size_t i = 0; i < n_eb; ++i) {
        create_scf_yield(st->ctx, arena, empty_blocks[i].block,
                         empty_blocks[i].vals, empty_blocks[i].n_vals, term_loc);
    }

    // Any remaining users of `continuation` (cf.br from branch-region
    // tails that flow into the continuation) must be replaced with
    // scf.yield carrying their successor-operands. We use the pred
    // snapshot taken before MoveBlockToRegionEnd dragged these tails
    // out of `continuation`'s region.
    //
    // Note: between the snapshot and here, createSingleExitBranchRegion
    // may have redirected some edges to a single_exit_block (those
    // become unconditional cf.br -> single_exit, which itself gets a
    // scf.yield via empty_blocks). For those entries the snapshot's
    // (op, succ_idx) no longer points to `continuation`, so we skip
    // them — the scf.yield is already emitted in single_exit.
    for (size_t i = 0; i < n_preds; ++i) {
        MLIR_OpHandle u = preds[i].op;
        if (MLIR_GetOpSuccessor(ctx, u, preds[i].succ_idx) != continuation)
            continue;
        // The terminator must be unconditional (cf.br) at this point —
        // any conditional cf.cond_br with an edge to continuation got
        // redirected through single_exit (or, if it was the sole edge,
        // would have an edge to continuation but the other arm would
        // still be inside the branch region, which violates
        // single-entry single-exit; createSingleExitBranchRegion only
        // permits one direct cf.br to continuation per branch region).
        size_t n_so = MLIR_GetOpNumSuccessorOperands(ctx, u, preds[i].succ_idx);
        MLIR_ValueHandle *vals = n_so
            ? arena_new_array(arena, MLIR_ValueHandle, n_so) : NULL;
        for (size_t k = 0; k < n_so; ++k)
            vals[k] = MLIR_GetOpSuccessorOperand(ctx, u, preds[i].succ_idx, k);
        MLIR_BlockHandle ub = MLIR_GetOpParentBlock(ctx, u);
        MLIR_LocationHandle uloc = MLIR_GetOpLocation(ctx, u);
        MLIR_EraseOp(st->ctx, u);
        create_scf_yield(st->ctx, arena, ub, vals, n_so, uloc);
    }

    // RAUW continuation's block args with scf.if's results, then splice
    // continuation into region_entry and erase it.
    for (size_t i = 0; i < n_cont_args; ++i) {
        MLIR_ReplaceAllUsesOfValue(st->ctx, MLIR_GetBlockArg(ctx, continuation, i),
                                   if_results[i]);
    }
    MLIR_SpliceBlockOps(st->ctx, region_entry, continuation);
    MLIR_EraseBlock(st->ctx, continuation);

    new_sub[n_new++] = region_entry;
    res.new_sub_regions = new_sub;
    res.n_new_sub_regions = n_new;
    return res;
}

// ============================================================================
// scf.condition op constructor used by M7 (latch) and the loop builder.
// scf.condition takes (cond: i1, payload...) and lives in scf.while's
// before-region; the payload becomes both scf.while's results and the
// after-region's block args.
// ============================================================================

static MLIR_OpHandle create_scf_condition(MLIR_Context *ctx, Arena *arena,
                                          MLIR_BlockHandle in_block,
                                          MLIR_ValueHandle cond,
                                          MLIR_ValueHandle *payload, size_t n_payload,
                                          MLIR_LocationHandle loc) {
    size_t n_ops = 1 + n_payload;
    MLIR_ValueHandle *operands = arena_new_array(arena, MLIR_ValueHandle, n_ops);
    operands[0] = cond;
    for (size_t i = 0; i < n_payload; ++i) operands[1 + i] = payload[i];
    MLIR_OpSpec c_spec = {0};
    c_spec.type = OP_TYPE_SCF_CONDITION;
    c_spec.operands = operands;
    c_spec.n_operands = (uint32_t)n_ops;
    c_spec.loc = loc;
    MLIR_OpHandle c = MLIR_CreateOpFromSpec(ctx, &c_spec);
    MLIR_AppendBlockOp(ctx, in_block, c);
    return c;
}

// ============================================================================
// transform_cfg_to_scf_region  (ctx, CFGToSCF.cpp:1300-1376).
//
// Drives the worklist that turns the cf graph of a single region into
// ============================================================================
// M9 driver: top-level worklist over the function body. Run M5
// (single-exit-blocks-for-return-like) once, then for each region entry
// run M7 (cycles -> scf.while) and M8 (cf.cond_br -> scf.if,
// cf.switch -> scf.index_switch). Newly-created sub-regions get pushed
// onto the worklist so the algorithm reaches a fixed point.
// ============================================================================
typedef struct {
    MLIR_BlockHandle block;
    bool needs_scc;
} LiftWlEntry;

static bool transform_cfg_to_scf_region(MLIR_Context *ctx, LiftState *st, Combiner *combiner,
                                        MLIR_RegionHandle region) {
    if (MLIR_GetRegionNumBlocks(ctx, region) == 0) return false;
    if (MLIR_GetRegionNumBlocks(ctx, region) == 1) return false;

    if (!check_preconditions(ctx, st->arena, region, st->llvm_cfg)) return false;
    create_single_exit_blocks_for_return_like_into(st->ctx, st->arena, region,
                                                   combiner);

    Arena *arena = st->arena;
    LiftWlEntry *worklist = arena_new_array(arena, LiftWlEntry, 32);
    size_t wl_n = 0, wl_cap = 32;
    worklist[wl_n].block = MLIR_GetRegionBlock(ctx, region, 0);
    worklist[wl_n].needs_scc = true;
    wl_n++;

    bool changed_any = false;
    size_t safety_iter = 0;
    size_t safety_limit = 4096;
    while (wl_n > 0 && safety_iter++ < safety_limit) {
        LiftWlEntry ent = worklist[--wl_n];
        MLIR_BlockHandle cur = ent.block;
        MLIR_RegionHandle cur_region = MLIR_GetBlockParentRegion(ctx, cur);
        if (MLIR_GetRegionNumBlocks(ctx, cur_region) <= 1) continue;

        // Fast path: fuse trivial unique-pred 1-successor chain before SCC/dom.
        for (;;) {
            MLIR_OpHandle t0 = MLIR_GetBlockTerminator(ctx, cur);
            if (t0 == MLIR_INVALID_HANDLE || MLIR_GetOpNumSuccessors(ctx, t0) != 1) break;
            MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, t0, 0);
            if (s0 == cur || MLIR_GetBlockNumPredecessors(ctx, s0) != 1) break;
            size_t n_args = MLIR_GetBlockNumArgs(ctx, s0);
            size_t n_so   = MLIR_GetOpNumSuccessorOperands(ctx, t0, 0);
            size_t n_share = n_args < n_so ? n_args : n_so;
            for (size_t i = 0; i < n_share; ++i) {
                MLIR_ValueHandle old_v = MLIR_GetBlockArg(ctx, s0, i);
                MLIR_ValueHandle new_v = MLIR_GetOpSuccessorOperand(ctx, t0, 0, i);
                MLIR_ReplaceAllUsesOfValue(st->ctx, old_v, new_v);
            }
            MLIR_EraseOp(st->ctx, t0);
            MLIR_SpliceBlockOps(st->ctx, cur, s0);
            MLIR_EraseBlock(st->ctx, s0);
            changed_any = true;
        }
        if (MLIR_GetRegionNumBlocks(ctx, cur_region) <= 1) continue;

        // M7: cycles -> scf.while. Only needed for initial region and loop body
        // sub-regions created by M7 (M8 only partitions DAGs into DAGs).
        if (ent.needs_scc) {
            size_t n_new7 = 0;
            MLIR_BlockHandle *new7 =
                transform_cycles_to_scf_loops(ctx, st, combiner, cur, &n_new7);
            for (size_t i = 0; i < n_new7; ++i) {
                if (wl_n == wl_cap) {
                    size_t nc = wl_cap * 2;
                    LiftWlEntry *nw = arena_new_array(arena, LiftWlEntry, nc);
                    memcpy(nw, worklist, sizeof(LiftWlEntry) * wl_n);
                    worklist = nw; wl_cap = nc;
                }
                worklist[wl_n].block = new7[i];
                worklist[wl_n].needs_scc = true;
                wl_n++;
            }
            if (n_new7) changed_any = true;
        }

        // M8: cond_br -> scf.if; cf.switch -> scf.index_switch.
        // Allocate per-iteration DomInfo & temporary arrays on a Scratch arena
        // so memory is reclaimed immediately and stays L1-hot.
        Scratch iter_tmp = scratch_begin_avoid_conflict(arena);
        BranchXformResult r =
            transform_to_structured_cf_branches(ctx, st, iter_tmp.arena, cur, cur_region);
        if (r.ok) {
            if (r.made_progress) changed_any = true;
            for (size_t i = 0; i < r.n_new_sub_regions; ++i) {
                if (r.new_sub_regions[i] == cur && !r.made_progress) continue;
                if (wl_n == wl_cap) {
                    size_t nc = wl_cap * 2;
                    LiftWlEntry *nw = arena_new_array(arena, LiftWlEntry, nc);
                    memcpy(nw, worklist, sizeof(LiftWlEntry) * wl_n);
                    worklist = nw; wl_cap = nc;
                }
                worklist[wl_n].block = r.new_sub_regions[i];
                worklist[wl_n].needs_scc = false;
                wl_n++;
            }
        }
        scratch_end(iter_tmp);
    }
    if (wl_n > 0) {
        // Worklist still non-empty after `safety_limit` iterations.
        // The remaining cf.* ops will fail downstream (wasmssa-lower
        // rejects unstructured CFGs with a hard error); surface the
        // cause here so the user can attribute it correctly. We use
        // the corec io primitives rather than libc <stdio.h> because
        // the native parser binary is built with `-nostdlib -nostdinc`.
        string fn_op_name = MLIR_GetOpTypeName(st->ctx, MLIR_GetOpType(ctx, st->fn_op));
        string fn_sym_name = str_lit("?");
        MLIR_AttributeHandle sa =
            MLIR_GetOpAttr(ctx, st->fn_op, MLIR_KEY_SYM_NAME);
        if (sa != MLIR_INVALID_HANDLE &&
            MLIR_GetAttributeKind(ctx, sa) == MLIR_ATTR_KIND_STRING) {
            string s = MLIR_GetAttributeString(ctx, sa);
            if (s.size > 0) fn_sym_name = s;
        }
        Scratch scratch = scratch_begin_avoid_conflict(st->arena);
        string msg = format(
            scratch.arena,
            str_lit("lift-cf-to-scf: bailing out of {} @{} after {} "
                    "worklist iterations (safety cap = {}); {} branch op(s) "
                    "will remain in this region\n"),
            fn_op_name, fn_sym_name,
            (int64_t)safety_iter, (int64_t)safety_limit, (int64_t)wl_n);
        ciovec_t iov = {.buf = msg.str, .buf_len = msg.size};
        write_all(PLATFORM_STDERR_FD, &iov, 1);
        scratch_end(scratch);
    }
    return changed_any;
}

// Walk every region of every op in `region` recursively (post-order),
// calling `transform_cfg_to_scf_region` on each. Matches upstream's
// `funcOp->walk<PostOrder>` over all op-regions inside the function.
static void walk_and_transform_regions(MLIR_Context *ctx, LiftState *st, Combiner *combiner,
                                       MLIR_RegionHandle region) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    for (size_t bi = 0; bi < nb; ++bi) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, bi);
        size_t no = MLIR_GetBlockNumOps(ctx, b);
        for (size_t oi = 0; oi < no; ++oi) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, b, oi);
            size_t nr = MLIR_GetOpNumRegions(ctx, op);
            for (size_t ri = 0; ri < nr; ++ri) {
                MLIR_RegionHandle sub = MLIR_GetOpRegion(ctx, op, ri);
                walk_and_transform_regions(ctx, st, combiner, sub);
            }
        }
    }
    transform_cfg_to_scf_region(ctx, st, combiner, region);
}

// Erase non-entry blocks with no predecessors, iterating to fixed point
// (erasing one may leave another unreachable). Mirrors upstream's
// `eraseUnreachableBlocks`.
static void erase_unreachable_blocks(MLIR_Context *ctx, Arena *arena,
                                     MLIR_RegionHandle region) {
    bool changed = true;
    while (changed) {
        changed = false;
        size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
        if (nb < 2) break;
        // One pass finds every block that currently has no predecessor;
        // erase them all, then look again (their out-edges are gone, which
        // may have orphaned further blocks).
        Scratch scratch = scratch_begin_avoid_conflict(arena);
        BlockMap has_pred;
        collect_blocks_with_preds(ctx, scratch.arena, region, &has_pred);
        MLIR_BlockHandle *dead =
            arena_new_array(scratch.arena, MLIR_BlockHandle, nb);
        size_t n_dead = 0;
        for (size_t bi = 1; bi < nb; ++bi) {   // block 0 is the entry
            MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, region, bi);
            if (block_map_get(&has_pred, b) == SIZE_MAX) dead[n_dead++] = b;
        }
        for (size_t i = 0; i < n_dead; ++i) MLIR_EraseBlock(ctx, dead[i]);
        if (n_dead) changed = true;
        scratch_end(scratch);
    }
}

bool MLIR_LiftCfToScfNative(MLIR_Context *ctx, MLIR_OpHandle module,
                            const MLIR_LiftCfToScfOptions *options) {
    if (module == MLIR_INVALID_HANDLE) return false;
    bool llvm_cfg = options && options->llvm_cfg;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return true;

    Arena *scratch = arena_create(65536);
    MLIR_RegionHandle mod_body = MLIR_GetOpRegion(ctx, module, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, mod_body);
    for (size_t bi = 0; bi < nb; ++bi) {
        MLIR_BlockHandle b = MLIR_GetRegionBlock(ctx, mod_body, bi);
        size_t no = MLIR_GetBlockNumOps(ctx, b);
        for (size_t oi = 0; oi < no; ++oi) {
            MLIR_OpHandle o = MLIR_GetBlockOp(ctx, b, oi);
            if (!op_is_func_like(ctx, o)) continue;
            if (MLIR_GetOpNumRegions(ctx, o) == 0) continue;
            MLIR_RegionHandle body = MLIR_GetOpRegion(ctx, o, 0);
            if (MLIR_GetRegionNumBlocks(ctx, body) == 0) continue;
            erase_unreachable_blocks(ctx, scratch, body);
            if (!check_preconditions(ctx, scratch, body, llvm_cfg)) {
                arena_destroy(scratch);
                return false;
            }
            if (!region_has_cf_branch(ctx, body, llvm_cfg)) continue;
            LiftState st = {0};
            MLIR_BlockHandle entry = MLIR_GetRegionBlock(ctx, body, 0);
            lift_state_init(&st, ctx, scratch, o, entry);
            st.llvm_cfg = llvm_cfg;
            Combiner combiner = {0};
            combiner.llvm_cfg = llvm_cfg;
            walk_and_transform_regions(ctx, &st, &combiner, body);
        }
    }
    arena_destroy(scratch);
    return true;
}

// ---------------------------------------------------------------------------
// LiftState init + cached constant/undef value providers.
// ---------------------------------------------------------------------------
static void lift_state_init(LiftState *st, MLIR_Context *ctx, Arena *arena,
                            MLIR_OpHandle fn_op, MLIR_BlockHandle entry_block) {
    memset(st, 0, sizeof(*st));
    st->ctx = ctx;
    st->arena = arena;
    st->fn_op = fn_op;
    st->entry_block = entry_block;
    st->i32_ty = MLIR_CreateTypeInteger(ctx, 32, true);
    st->unk_loc = MLIR_INVALID_HANDLE;
    if (MLIR_GetBlockNumOps(ctx, entry_block) > 0) {
        st->unk_loc = MLIR_GetOpLocation(ctx, MLIR_GetBlockOp(ctx, entry_block, 0));
    }
}

// Emit a fresh `llvm.mlir.constant <v> : i32` op inserted at the BEGINNING of
// the function entry block. Used to lazily build the switchValueCache.
// Mirrors `CFGToSCFForWasm::getCFGSwitchValue`.
static MLIR_ValueHandle get_switch_value(LiftState *st, unsigned v) {
    if (v < st->switch_value_cache_n) {
        MLIR_ValueHandle cached = st->switch_value_cache[v];
        if (cached != MLIR_INVALID_HANDLE) return cached;
    }
    // Grow cache if needed.
    if (v >= st->switch_value_cache_cap) {
        size_t new_cap = st->switch_value_cache_cap ? st->switch_value_cache_cap : 4;
        while (new_cap <= v) new_cap *= 2;
        MLIR_ValueHandle *na = arena_new_array(st->arena, MLIR_ValueHandle, new_cap);
        for (size_t i = 0; i < new_cap; ++i) na[i] = MLIR_INVALID_HANDLE;
        for (size_t i = 0; i < st->switch_value_cache_n; ++i)
            na[i] = st->switch_value_cache[i];
        st->switch_value_cache = na;
        st->switch_value_cache_cap = new_cap;
    }
    if (v >= st->switch_value_cache_n) st->switch_value_cache_n = v + 1;

    // Build `llvm.mlir.constant <v> : i32` and insert at start of entry.
    MLIR_NamedAttr val = MLIR_Named(MLIR_KEY_VALUE, MLIR_CreateAttributeInteger(
        st->ctx, (int64_t)(int32_t)v, st->i32_ty));
    MLIR_OpSpec cspec = {0};
    cspec.type = OP_TYPE_LLVM_MLIR_CONSTANT;
    cspec.result_types = &st->i32_ty;
    cspec.n_results = 1;
    cspec.attrs = &val;
    cspec.n_attrs = 1;
    cspec.loc = st->unk_loc;
    MLIR_OpHandle op = MLIR_CreateOpFromSpec(st->ctx, &cspec);
    MLIR_ValueHandle r = MLIR_GetOpResult(st->ctx, op, 0);
    MLIR_InsertBlockOpAtIndex(st->ctx, st->entry_block, op, 0);
    st->switch_value_cache[v] = r;
    return r;
}

// Emit a fresh `llvm.mlir.undef : T` op at the start of the entry block
// and cache it per-type. Mirrors `getUndefValue` / `ub.poison` in the
// upstream wasm-flavored interface (we use llvm.mlir.undef because our
// generic printer + native parser understands it, and wasmssa-lower
// already supports llvm.mlir.undef -> typed zero).
static MLIR_ValueHandle get_undef_value(LiftState *st, MLIR_TypeHandle ty) {
    for (size_t i = 0; i < st->undef_cache_n; ++i) {
        if (st->undef_cache[i].type == ty) return st->undef_cache[i].value;
    }
    if (st->undef_cache_n == st->undef_cache_cap) {
        size_t new_cap = st->undef_cache_cap ? st->undef_cache_cap * 2 : 8;
        TypedValueEntry *na = arena_new_array(st->arena, TypedValueEntry, new_cap);
        for (size_t i = 0; i < st->undef_cache_n; ++i) na[i] = st->undef_cache[i];
        st->undef_cache = na;
        st->undef_cache_cap = new_cap;
    }
    MLIR_OpSpec uspec = {0};
    uspec.type = OP_TYPE_LLVM_MLIR_UNDEF;
    uspec.result_types = &ty;
    uspec.n_results = 1;
    uspec.loc = st->unk_loc;
    MLIR_OpHandle op = MLIR_CreateOpFromSpec(st->ctx, &uspec);
    MLIR_ValueHandle r = MLIR_GetOpResult(st->ctx, op, 0);
    MLIR_InsertBlockOpAtIndex(st->ctx, st->entry_block, op, 0);
    TypedValueEntry e = { ty, r };
    st->undef_cache[st->undef_cache_n++] = e;
    return r;
}

// ---------------------------------------------------------------------------
// Branch-op constructors.
// ---------------------------------------------------------------------------

// Emit `cf.cond_br %cond, ^t(t_args...), ^f(f_args...)` at the end of
// `in_block`. Returns the new op handle.
static MLIR_OpHandle create_cf_cond_br_in_block(MLIR_Context *ctx, Arena *arena,
                                                bool llvm_cfg,
                                                MLIR_BlockHandle in_block,
                                                MLIR_ValueHandle cond,
                                                MLIR_BlockHandle t_dst,
                                                MLIR_ValueHandle *t_args, size_t n_t_args,
                                                MLIR_BlockHandle f_dst,
                                                MLIR_ValueHandle *f_args, size_t n_f_args,
                                                MLIR_LocationHandle loc) {
    (void)arena;
    MLIR_Builder b = MLIR_BuilderAtEnd(ctx, in_block);
    b.loc = loc;
    return MLIR_BuildCondBr(&b, llvm_cfg ? OP_TYPE_LLVM_COND_BR : OP_TYPE_CF_COND_BR,
                            cond, t_dst, t_args, (uint32_t)n_t_args,
                            f_dst, f_args, (uint32_t)n_f_args);
}

// Emit `cf.switch %flag : i32, [ default: ^dflt(args), Vi: ^Bi(args), ... ]`
// at the end of `in_block`. `case_values` and `case_dests`/`case_args` are
// parallel arrays of length `n_cases`. The default destination + args
// come last in the successor list (per MLIR's cf.SwitchOp printing
// convention). Returns the new op handle.
//
// Operands: [flag] followed by all per-case+default operand values
// flattened (cf.switch is variadic with `operand_segment_sizes` listing
// per-segment counts). Successors: [default, case0, case1, ...].
// case_values is a DenseI32ArrayAttr; case_operand_segments is a
// DenseI32ArrayAttr listing the number of operands per case.
static MLIR_OpHandle create_cf_switch_in_block(MLIR_Context *ctx, Arena *arena,
                                               bool llvm_cfg,
                                               MLIR_BlockHandle in_block,
                                               MLIR_ValueHandle flag,
                                               MLIR_BlockHandle dflt_dst,
                                               MLIR_ValueHandle *dflt_args, size_t n_dflt_args,
                                               const int32_t *case_values,
                                               MLIR_BlockHandle *case_dsts,
                                               MLIR_ValueHandle **case_args,
                                               size_t *n_case_args,
                                               size_t n_cases,
                                               MLIR_LocationHandle loc) {
    size_t n_succ = 1 + n_cases;
    MLIR_BlockHandle *succs = arena_new_array(arena, MLIR_BlockHandle, n_succ);
    uint32_t *snums = arena_new_array(arena, uint32_t, n_succ);
    succs[0] = dflt_dst;
    snums[0] = (uint32_t)n_dflt_args;
    size_t total_ops = 1 + n_dflt_args;
    for (size_t i = 0; i < n_cases; ++i) {
        succs[1 + i] = case_dsts[i];
        snums[1 + i] = (uint32_t)n_case_args[i];
        total_ops += n_case_args[i];
    }
    MLIR_ValueHandle *ops = arena_new_array(arena, MLIR_ValueHandle, total_ops);
    size_t idx = 0;
    ops[idx++] = flag;
    for (size_t j = 0; j < n_dflt_args; ++j) ops[idx++] = dflt_args[j];
    for (size_t i = 0; i < n_cases; ++i) {
        for (size_t j = 0; j < n_case_args[i]; ++j) ops[idx++] = case_args[i][j];
    }
    // Attribute: case_values: array<i32: V0, V1, ...>.
    MLIR_NamedAttr ca = MLIR_Named(MLIR_KEY_CASE_VALUES, MLIR_CreateAttributeDenseI32Array(
        ctx, case_values, n_cases));
    MLIR_OpSpec sw_spec = {0};
    sw_spec.type = llvm_cfg ? OP_TYPE_LLVM_SWITCH : OP_TYPE_CF_SWITCH;
    sw_spec.operands = ops;
    sw_spec.n_operands = (uint32_t)total_ops;
    sw_spec.attrs = &ca;
    sw_spec.n_attrs = 1;
    sw_spec.successors = succs;
    sw_spec.n_successors = (uint32_t)n_succ;
    sw_spec.successor_operand_counts = snums;
    sw_spec.loc = loc;
    MLIR_OpHandle op = MLIR_CreateOpFromSpec(ctx, &sw_spec);
    MLIR_AppendBlockOp(ctx, in_block, op);
    return op;
}

static bool mlir_pass_lift_cf_to_scf_run(MLIR_PassContext *pc, MLIR_OpHandle mod, void *state) {
    return MLIR_LiftCfToScf(pc->ctx, mod, (const MLIR_LiftCfToScfOptions *)state);
}

MLIR_Pass MLIR_PassLiftCfToScf(const MLIR_LiftCfToScfOptions *options) {
    MLIR_Pass p;
    p.name = str_lit("lift-cf-to-scf");
    p.anchor = MLIR_ANCHOR_MODULE;
    p.run = mlir_pass_lift_cf_to_scf_run;
    p.state = (void *)options;
    return p;
}
