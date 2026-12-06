// Whole-function dead-code elimination for the wasm->llvm->aarch64 (from-wasm)
// pipeline. See header for rationale.
//
// Runs in the no_def_use_tracking pipeline (examples/tinyc/driver.c), so it may
// NOT rely on MLIR_GetValueNumUses / RAUW. Instead it computes use counts by an
// explicit sweep over every op operand and terminator successor-operand, then a
// worklist erases zero-use pure ops and decrements their operands, re-queueing
// the operand-defining ops (which may themselves become dead).
#include "mlir_llvm_dce.h"
#include "mlir_passes.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// uintptr -> int64 open-addressing map (value handle -> use count). Key 0 is
// reserved as "empty" (no valid value handle is 0).
// ---------------------------------------------------------------------------
typedef struct { uintptr_t *keys; int64_t *vals; size_t cap, n; } DceMap;

static void dcemap_init(DceMap *m, size_t hint) {
    m->cap = 64; while (m->cap < hint * 2) m->cap <<= 1;
    m->keys = (uintptr_t *)calloc(m->cap, sizeof(uintptr_t));
    m->vals = (int64_t *)calloc(m->cap, sizeof(int64_t));
    m->n = 0;
}
static void dcemap_free(DceMap *m) { free(m->keys); free(m->vals); }
static size_t dcemap_slot(uintptr_t *keys, size_t cap, uintptr_t k) {
    size_t i = (size_t)((k * 0x9E3779B97F4A7C15ull) & (cap - 1));
    while (keys[i] && keys[i] != k) i = (i + 1) & (cap - 1);
    return i;
}
static void dcemap_grow(DceMap *m) {
    size_t nc = m->cap << 1;
    uintptr_t *nk = (uintptr_t *)calloc(nc, sizeof(uintptr_t));
    int64_t *nv = (int64_t *)calloc(nc, sizeof(int64_t));
    for (size_t i = 0; i < m->cap; i++) if (m->keys[i]) {
        size_t j = dcemap_slot(nk, nc, m->keys[i]);
        nk[j] = m->keys[i]; nv[j] = m->vals[i];
    }
    free(m->keys); free(m->vals);
    m->keys = nk; m->vals = nv; m->cap = nc;
}
static void dcemap_put(DceMap *m, uintptr_t k, int64_t v) {
    if ((m->n + 1) * 2 >= m->cap) dcemap_grow(m);
    size_t i = dcemap_slot(m->keys, m->cap, k);
    if (!m->keys[i]) { m->keys[i] = k; m->n++; }
    m->vals[i] = v;
}
static bool dcemap_get(DceMap *m, uintptr_t k, int64_t *out) {
    size_t i = dcemap_slot(m->keys, m->cap, k);
    if (!m->keys[i]) return false;
    if (out) *out = m->vals[i];
    return true;
}

// A worklist entry: a pure single-result op and its result, captured while
// the op was live. An op can be queued more than once (e.g. `add %x, %x`), and
// an erased op's handle is dead (MLIR_EraseOp), so erasing an op sets its
// result's count in `uses` to -1: the count lookup every entry needs anyway
// then skips the stale entries without touching the op.
typedef struct { MLIR_OpHandle op; MLIR_ValueHandle res; } DceItem;

typedef struct { DceItem *v; size_t n, cap; } DceList;

// Queue `op` if it can be erased at all (one result, pure or non-volatile load).
static void dce_push(MLIR_Context *ctx, DceList *wl, MLIR_OpHandle op) {
    if (op == MLIR_INVALID_HANDLE) return;
    if (MLIR_GetOpNumResults(ctx, op) != 1) return;
    if (!MLIR_OpHasTrait(ctx, op, MLIR_T_PURE)) {
        if (!(MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_LOAD &&
              MLIR_GetOpNumAttributes(ctx, op) == 0))
            return;
    }
    if (wl->n == wl->cap) {
        wl->cap = wl->cap ? wl->cap * 2 : 256;
        wl->v = (DceItem *)realloc(wl->v, wl->cap * sizeof(DceItem));
    }
    wl->v[wl->n].op = op;
    wl->v[wl->n].res = MLIR_GetOpResult(ctx, op, 0);
    wl->n++;
}

// Worklist DCE driver: erase zero-use pure single-result ops, decrement their
// operands in `uses`, and re-queue operand-defining ops. `seeds` is the initial
// worklist (any op handle; non-pure / live ops are filtered).
static void dce_worklist(MLIR_Context *ctx, DceMap *uses,
                         MLIR_OpHandle *seeds, size_t nseed) {
    DceList wl = {0};
    for (size_t i = 0; i < nseed; i++) dce_push(ctx, &wl, seeds[i]);
    while (wl.n > 0) {
        DceItem it = wl.v[--wl.n];
        int64_t cnt = 0; dcemap_get(uses, (uintptr_t)it.res, &cnt);
        if (cnt != 0) continue;  // used, or already erased (-1)
        MLIR_OpHandle op = it.op;
        size_t non = MLIR_GetOpNumOperands(ctx, op);
        MLIR_OpHandle *defs = (MLIR_OpHandle *)malloc((non ? non : 1) * sizeof(MLIR_OpHandle));
        for (size_t kk = 0; kk < non; kk++) {
            MLIR_ValueHandle v = MLIR_GetOpOperand(ctx, op, kk);
            defs[kk] = (MLIR_GetValueKind(ctx, v) == MLIR_VALUE_OP_RESULT) ? MLIR_GetValueDefiningOp(ctx, v) : MLIR_INVALID_HANDLE;
            int64_t c0 = 0; dcemap_get(uses, (uintptr_t)v, &c0);
            if (c0 > 0) dcemap_put(uses, (uintptr_t)v, c0 - 1);
        }
        MLIR_EraseOp(ctx, op);
        dcemap_put(uses, (uintptr_t)it.res, -1);
        for (size_t kk = 0; kk < non; kk++) dce_push(ctx, &wl, defs[kk]);
        free(defs);
    }
    free(wl.v);
}

// uintptr -> index map for block-handle -> region-block-index lookups.
static bool dce_blkidx(MLIR_Context *ctx, MLIR_RegionHandle region, size_t nb,
                       MLIR_BlockHandle b, size_t *out) {
    for (size_t i = 0; i < nb; i++)
        if (MLIR_GetRegionBlock(ctx, region, i) == b) { *out = i; return true; }
    return false;
}

// Remove block arguments that have no uses, fixing up every predecessor edge's
// successor-operand list to match. The tinyC loop lowering threads a dead
// loop-result value through a block argument that is stored (an edge copy /
// spill) every iteration but never read; removing it deletes one dead store per
// loop iteration. Returns DCE seeds (defining ops of the removed edge operands,
// which may now be dead) via `*seeds`/`*nseed` (caller frees).
static void dce_dead_block_args(MLIR_Context *ctx, MLIR_RegionHandle region,
                                size_t nb, DceMap *uses,
                                MLIR_OpHandle **seeds, size_t *nseed) {
    *seeds = NULL; *nseed = 0; size_t cseed = 0;
    // Block-handle -> region-block-index, built once (O(nb)).
    DceMap b2i; dcemap_init(&b2i, nb);
    for (size_t bi = 0; bi < nb; bi++)
        dcemap_put(&b2i, (uintptr_t)MLIR_GetRegionBlock(ctx, region, bi), (int64_t)bi);
    // Predecessor list per block: parallel arrays of (op, succ_idx). Edges are
    // stable across this pass (only operands are removed, never successors), so
    // build once. Indexed by region-block index.
    typedef struct { MLIR_OpHandle *ops; size_t *succ; size_t n, cap; } PredList;
    PredList *preds = (PredList *)calloc(nb, sizeof(PredList));
    for (size_t bi = 0; bi < nb; bi++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, region, bi);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
            for (size_t s = 0; s < ns; s++) {
                int64_t ti;
                if (!dcemap_get(&b2i, (uintptr_t)MLIR_GetOpSuccessor(ctx, op, s), &ti)) continue;
                PredList *p = &preds[ti];
                if (p->n == p->cap) {
                    p->cap = p->cap ? p->cap * 2 : 4;
                    p->ops = (MLIR_OpHandle *)realloc(p->ops, p->cap * sizeof(MLIR_OpHandle));
                    p->succ = (size_t *)realloc(p->succ, p->cap * sizeof(size_t));
                }
                p->ops[p->n] = op; p->succ[p->n] = s; p->n++;
            }
        }
    }

    // Skip block 0 (function entry: its args are the ABI parameters).
    for (size_t bi = 1; bi < nb; bi++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, region, bi);
        size_t na = MLIR_GetBlockNumArgs(ctx, bk);
        // High -> low so erasing an arg never shifts a not-yet-processed index.
        for (size_t ai = na; ai-- > 0; ) {
            MLIR_ValueHandle arg = MLIR_GetBlockArg(ctx, bk, ai);
            int64_t cnt = 0; dcemap_get(uses, (uintptr_t)arg, &cnt);
            if (cnt != 0) continue;                       // live block-arg
            // Rewrite each predecessor edge: drop the operand at index `ai`.
            PredList *p = &preds[bi];
            for (size_t k = 0; k < p->n; k++) {
                MLIR_OpHandle op = p->ops[k]; size_t s = p->succ[k];
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                if (ai >= nso) continue;                  // defensive
                MLIR_ValueHandle *nv = (MLIR_ValueHandle *)malloc((nso ? nso : 1) * sizeof(MLIR_ValueHandle));
                size_t m = 0;
                for (size_t j = 0; j < nso; j++) {
                    MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(ctx, op, s, j);
                    if (j == ai) {
                        int64_t c0 = 0; dcemap_get(uses, (uintptr_t)v, &c0);
                        if (c0 > 0) dcemap_put(uses, (uintptr_t)v, c0 - 1);
                        if (MLIR_GetValueKind(ctx, v) == MLIR_VALUE_OP_RESULT) {
                            if (*nseed == cseed) { cseed = cseed ? cseed * 2 : 64; *seeds = (MLIR_OpHandle *)realloc(*seeds, cseed * sizeof(MLIR_OpHandle)); }
                            (*seeds)[(*nseed)++] = MLIR_GetValueDefiningOp(ctx, v);
                        }
                        continue;
                    }
                    nv[m++] = v;
                }
                MLIR_SetOpSuccessorOperands(ctx, op, s, nv, m);
                free(nv);
            }
            MLIR_EraseBlockArguments(ctx, bk, ai, 1);
        }
    }

    for (size_t bi = 0; bi < nb; bi++) { free(preds[bi].ops); free(preds[bi].succ); }
    free(preds);
    dcemap_free(&b2i);
}

static void dce_run_region(MLIR_Context *ctx, MLIR_RegionHandle region) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    if (nb == 0) return;

    // 1. Count uses of every value across regular operands AND terminator
    //    successor-operands (block-arg edge values).
    DceMap uses; dcemap_init(&uses, 1024);
    for (MLIR_BlockHandle bk = MLIR_GetRegionFirstBlock(ctx, region);
         bk != MLIR_INVALID_HANDLE; bk = MLIR_GetBlockNext(ctx, bk)) {
        for (MLIR_OpHandle op = MLIR_GetBlockFirstOp(ctx, bk);
             op != MLIR_INVALID_HANDLE; op = MLIR_GetOpNext(ctx, op)) {
            size_t non = MLIR_GetOpNumOperands(ctx, op);
            for (size_t kk = 0; kk < non; kk++) {
                MLIR_ValueHandle v = MLIR_GetOpOperand(ctx, op, kk);
                int64_t c0 = 0; dcemap_get(&uses, (uintptr_t)v, &c0);
                dcemap_put(&uses, (uintptr_t)v, c0 + 1);
            }
            size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
            for (size_t s = 0; s < ns; s++) {
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                for (size_t kk = 0; kk < nso; kk++) {
                    MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(ctx, op, s, kk);
                    int64_t c0 = 0; dcemap_get(&uses, (uintptr_t)v, &c0);
                    dcemap_put(&uses, (uintptr_t)v, c0 + 1);
                }
            }
        }
    }

    // 2. Seed a worklist with every op and erase zero-use pure ops transitively.
    MLIR_OpHandle *all = NULL; size_t nall = 0, call = 0;
    for (MLIR_BlockHandle bk = MLIR_GetRegionFirstBlock(ctx, region);
         bk != MLIR_INVALID_HANDLE; bk = MLIR_GetBlockNext(ctx, bk)) {
        for (MLIR_OpHandle op = MLIR_GetBlockFirstOp(ctx, bk);
             op != MLIR_INVALID_HANDLE; op = MLIR_GetOpNext(ctx, op)) {
            if (nall == call) { call = call ? call * 2 : 256; all = (MLIR_OpHandle *)realloc(all, call * sizeof(MLIR_OpHandle)); }
            all[nall++] = op;
        }
    }
    dce_worklist(ctx, &uses, all, nall);
    free(all);

    // 3. Dead block-argument elimination (gated): removes loop-carried dead
    //    block args (and their per-iteration edge stores), then re-DCEs the now
    //    detached values that fed those edges.
    if (!getenv("TINYC_NO_DEADARG")) {
        MLIR_OpHandle *seeds = NULL; size_t nseed = 0;
        dce_dead_block_args(ctx, region, nb, &uses, &seeds, &nseed);
        if (nseed) dce_worklist(ctx, &uses, seeds, nseed);
        free(seeds);
    }

    dcemap_free(&uses);
}

void mlir_llvm_dce(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_DCE")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t nops = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        MLIR_OpType ft = MLIR_GetOpType(ctx, op);
        if (ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, op) == 0) continue;
        dce_run_region(ctx, MLIR_GetOpRegion(ctx, op, 0));
    }
}

static bool mlir_pass_dce_run(MLIR_PassContext *pc, MLIR_OpHandle fn, void *state) {
    (void)state;
    if (getenv("TINYC_NO_DCE")) return true;
    MLIR_OpType ft = MLIR_GetOpType(pc->ctx, fn);
    if (ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) return true;
    if (MLIR_GetOpNumRegions(pc->ctx, fn) == 0) return true;
    dce_run_region(pc->ctx, MLIR_GetOpRegion(pc->ctx, fn, 0));
    return true;
}

MLIR_Pass MLIR_PassDCE(void) {
    MLIR_Pass p;
    p.name = str_lit("llvm-dce");
    p.anchor = MLIR_ANCHOR_FUNCTION;
    p.run = mlir_pass_dce_run;
    p.state = NULL;
    return p;
}
