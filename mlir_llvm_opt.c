// LLVM-dialect optimization passes for -O1/-O2 (LICM).
// Plain C99 (no VLAs, no function pointers) so tinyC self-host compiles it.

#include "mlir_llvm_opt.h"
#include "mlir_llvm_dce.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <base/buddy.h>

// ---------------------------------------------------------------------------
// Small open-addressed set of MLIR_ValueHandle (0 = empty, ~0 = tombstone).
// ---------------------------------------------------------------------------
typedef struct {
    uintptr_t *k;
    size_t cap, n;
} OptVSet;

static void vset_init(OptVSet *s, size_t want) {
    size_t cap = 32;
    while (cap < want * 2) cap *= 2;
    s->k = (uintptr_t *)calloc(cap, sizeof(uintptr_t));
    s->cap = cap;
    s->n = 0;
}

static void vset_free(OptVSet *s) {
    free(s->k);
    s->k = NULL;
    s->cap = 0;
    s->n = 0;
}

static void vset_grow(OptVSet *s) {
    size_t ncap = s->cap * 2;
    uintptr_t *nk = (uintptr_t *)calloc(ncap, sizeof(uintptr_t));
    size_t mask = ncap - 1;
    for (size_t i = 0; i < s->cap; i++) {
        uintptr_t v = s->k[i];
        if (!v || v == ~(uintptr_t)0) continue;
        size_t j = (v * 1099511628211ull) & mask;
        while (nk[j]) j = (j + 1) & mask;
        nk[j] = v;
    }
    free(s->k);
    s->k = nk;
    s->cap = ncap;
}

static void vset_add(OptVSet *s, MLIR_ValueHandle vh) {
    uintptr_t v = (uintptr_t)vh;
    if (!v) return;
    if ((s->n + 1) * 2 >= s->cap) vset_grow(s);
    size_t mask = s->cap - 1;
    size_t j = (v * 1099511628211ull) & mask;
    size_t first_tomb = ~(size_t)0;
    while (s->k[j]) {
        if (s->k[j] == v) return;
        if (s->k[j] == ~(uintptr_t)0 && first_tomb == ~(size_t)0) first_tomb = j;
        j = (j + 1) & mask;
    }
    if (first_tomb != ~(size_t)0) j = first_tomb;
    s->k[j] = v;
    s->n++;
}

static bool vset_has(const OptVSet *s, MLIR_ValueHandle vh) {
    uintptr_t v = (uintptr_t)vh;
    if (!v || s->cap == 0) return false;
    size_t mask = s->cap - 1;
    size_t j = (v * 1099511628211ull) & mask;
    while (s->k[j]) {
        if (s->k[j] == v) return true;
        j = (j + 1) & mask;
    }
    return false;
}

static void vset_del(OptVSet *s, MLIR_ValueHandle vh) {
    uintptr_t v = (uintptr_t)vh;
    if (!v || s->cap == 0) return;
    size_t mask = s->cap - 1;
    size_t j = (v * 1099511628211ull) & mask;
    while (s->k[j]) {
        if (s->k[j] == v) { s->k[j] = ~(uintptr_t)0; return; }
        j = (j + 1) & mask;
    }
}

// Pure, non-trapping, single-result LLVM ops that are always safe to hoist
// into a dominating preheader even if the loop executes 0 times.
// Excludes rematerialized constants/addressof/zero/null/undef (x64 remats them
// for free, so hoisting them would only increase register pressure).
static bool licm_is_hoistable(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (MLIR_GetOpNumResults(ctx, op) != 1) return false;
    switch (MLIR_GetOpType(ctx, op)) {
    case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB: case OP_TYPE_LLVM_MUL:
    case OP_TYPE_LLVM_AND: case OP_TYPE_LLVM_OR:  case OP_TYPE_LLVM_XOR:
    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR:
    case OP_TYPE_LLVM_SEXT: case OP_TYPE_LLVM_ZEXT: case OP_TYPE_LLVM_TRUNC:
    case OP_TYPE_LLVM_INTTOPTR: case OP_TYPE_LLVM_PTRTOINT: case OP_TYPE_LLVM_BITCAST:
    case OP_TYPE_LLVM_GEP:
        // Do NOT hoist constant-offset GEPs: on x86-64 `[base + disp]` folds
        // for free into load/store addressing modes, whereas hoisting creates a
        // long-lived pointer that increases register pressure and spills.
        return MLIR_GetOpNumOperands(ctx, op) > 1;
    case OP_TYPE_LLVM_ICMP: case OP_TYPE_LLVM_SELECT:
    case OP_TYPE_LLVM_FADD: case OP_TYPE_LLVM_FSUB: case OP_TYPE_LLVM_FMUL:
    case OP_TYPE_LLVM_FNEG: case OP_TYPE_LLVM_FPEXT: case OP_TYPE_LLVM_FPTRUNC:
    case OP_TYPE_LLVM_SITOFP: case OP_TYPE_LLVM_UITOFP: case OP_TYPE_LLVM_FCMP:
        return true;
    default:
        return false;
    }
}

static bool licm_is_remat_const(MLIR_Context *ctx, MLIR_OpHandle op) {
    switch (MLIR_GetOpType(ctx, op)) {
    case OP_TYPE_LLVM_MLIR_CONSTANT:
    case OP_TYPE_LLVM_MLIR_ADDRESSOF:
    case OP_TYPE_LLVM_MLIR_ZERO:
    case OP_TYPE_LLVM_MLIR_NULL:
    case OP_TYPE_LLVM_MLIR_UNDEF:
        return true;
    default:
        return false;
    }
}

// Structural value equivalence (up to depth 3) for LICM accumulator promotion
// when `g_pp` in preheader and hoisted `g_acc` have distinct but identical index
// expressions (e.g. `gep(C, add(i*N, j))` before DomCSE merges the two adds).
static bool licm_same_val(MLIR_Context *ctx, MLIR_ValueHandle a, MLIR_ValueHandle b, int depth) {
    if (a == b) return true;
    if (depth <= 0) return false;
    MLIR_OpHandle oa = MLIR_GetValueDefiningOp(ctx, a);
    MLIR_OpHandle ob = MLIR_GetValueDefiningOp(ctx, b);
    if (oa == MLIR_INVALID_HANDLE || ob == MLIR_INVALID_HANDLE) return false;
    MLIR_OpType ta = MLIR_GetOpType(ctx, oa);
    if (ta != MLIR_GetOpType(ctx, ob)) return false;
    if (MLIR_GetValueType(ctx, a) != MLIR_GetValueType(ctx, b)) return false;
    if (ta == OP_TYPE_LLVM_MLIR_CONSTANT) {
        MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, oa, MLIR_KEY_VALUE);
        MLIR_AttributeHandle vb = MLIR_GetOpAttr(ctx, ob, MLIR_KEY_VALUE);
        return va != MLIR_INVALID_HANDLE && vb != MLIR_INVALID_HANDLE &&
               MLIR_GetAttributeInteger(ctx, va) == MLIR_GetAttributeInteger(ctx, vb);
    }
    if (ta != OP_TYPE_LLVM_ADD && ta != OP_TYPE_LLVM_SUB && ta != OP_TYPE_LLVM_MUL &&
        ta != OP_TYPE_LLVM_SHL && ta != OP_TYPE_LLVM_LSHR && ta != OP_TYPE_LLVM_ASHR &&
        ta != OP_TYPE_LLVM_AND && ta != OP_TYPE_LLVM_OR && ta != OP_TYPE_LLVM_XOR &&
        ta != OP_TYPE_LLVM_SEXT && ta != OP_TYPE_LLVM_ZEXT && ta != OP_TYPE_LLVM_TRUNC &&
        ta != OP_TYPE_LLVM_GEP)
        return false;
    size_t nop = MLIR_GetOpNumOperands(ctx, oa);
    if (nop != MLIR_GetOpNumOperands(ctx, ob)) return false;
    if (ta == OP_TYPE_LLVM_GEP) {
        MLIR_AttributeHandle e1 = MLIR_GetOpAttr(ctx, oa, MLIR_KEY_ELEM_TYPE);
        MLIR_AttributeHandle e2 = MLIR_GetOpAttr(ctx, ob, MLIR_KEY_ELEM_TYPE);
        if (e1 == MLIR_INVALID_HANDLE || e2 == MLIR_INVALID_HANDLE ||
            MLIR_GetAttributeTypeValue(ctx, e1) != MLIR_GetAttributeTypeValue(ctx, e2))
            return false;
        MLIR_AttributeHandle r1 = MLIR_GetOpAttr(ctx, oa, MLIR_KEY_RAW_CONSTANT_INDICES);
        MLIR_AttributeHandle r2 = MLIR_GetOpAttr(ctx, ob, MLIR_KEY_RAW_CONSTANT_INDICES);
        if (r1 != MLIR_INVALID_HANDLE && r2 != MLIR_INVALID_HANDLE) {
            int32_t c1[16], c2[16];
            size_t n1 = MLIR_GetAttributeDenseI32(ctx, r1, c1, 16);
            size_t n2 = MLIR_GetAttributeDenseI32(ctx, r2, c2, 16);
            if (n1 == 0 || n1 != n2) return false;
            for (size_t k = 0; k < n1; k++) if (c1[k] != c2[k]) return false;
        } else if (r1 != r2) {
            return false;
        }
    }
    for (size_t k = 0; k < nop; k++) {
        if (!licm_same_val(ctx, MLIR_GetOpOperand(ctx, oa, k), MLIR_GetOpOperand(ctx, ob, k), depth - 1))
            return false;
    }
    return true;
}

static void licm_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 2 || nb > 1024) return;

    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);

    // Block handle -> current 0..nb-1 index (MLIR_GetBlockIndex can be stale after MLIR_EraseBlock).
    size_t bhcap = 16;
    while (bhcap < nb * 2) bhcap *= 2;
    uintptr_t *bhk = (uintptr_t *)calloc(bhcap, sizeof(uintptr_t));
    size_t    *bhv = (size_t    *)malloc(bhcap * sizeof(size_t));
    size_t bhmask = bhcap - 1;
    for (size_t b = 0; b < nb; b++) {
        uintptr_t k = (uintptr_t)blks[b];
        size_t s = (k * 1099511628211ull) & bhmask;
        while (bhk[s]) s = (s + 1) & bhmask;
        bhk[s] = k; bhv[s] = b;
    }

    // 1. Build predecessor lists (CSR format).
    size_t *pred_cnt = (size_t *)calloc(nb, sizeof(size_t));
    size_t total_edges = 0;
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle t = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
        for (size_t s = 0; s < ns; s++) {
            uintptr_t tk = (uintptr_t)MLIR_GetOpSuccessor(ctx, t, s);
            size_t slot = (tk * 1099511628211ull) & bhmask;
            while (bhk[slot]) {
                if (bhk[slot] == tk) { pred_cnt[bhv[slot]]++; total_edges++; break; }
                slot = (slot + 1) & bhmask;
            }
        }
    }
    size_t *pred_off = (size_t *)malloc((nb + 1) * sizeof(size_t));
    pred_off[0] = 0;
    for (size_t b = 0; b < nb; b++) pred_off[b + 1] = pred_off[b] + pred_cnt[b];
    size_t *preds = (size_t *)malloc((total_edges ? total_edges : 1) * sizeof(size_t));
    memset(pred_cnt, 0, nb * sizeof(size_t));
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle t = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
        for (size_t s = 0; s < ns; s++) {
            uintptr_t tk = (uintptr_t)MLIR_GetOpSuccessor(ctx, t, s);
            size_t slot = (tk * 1099511628211ull) & bhmask;
            while (bhk[slot]) {
                if (bhk[slot] == tk) {
                    size_t ti = bhv[slot];
                    preds[pred_off[ti] + pred_cnt[ti]++] = b;
                    break;
                }
                slot = (slot + 1) & bhmask;
            }
        }
    }

    // 2. Compute dominator bitsets.
    size_t words = (nb + 63) / 64;
    uint64_t *dom = (uint64_t *)malloc(nb * words * sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)malloc(words * sizeof(uint64_t));
    // Entry block 0: dom[0] = {0}; all others: all 1s.
    memset(dom, 0, words * sizeof(uint64_t));
    dom[0] = 1ull;
    for (size_t b = 1; b < nb; b++) {
        for (size_t w = 0; w < words; w++) dom[b * words + w] = ~0ull;
    }
    bool changed = true;
    int iter = 0;
    while (changed && iter < 64) {
        changed = false;
        iter++;
        for (size_t b = 1; b < nb; b++) {
            size_t p0 = pred_off[b], p1 = pred_off[b + 1];
            if (p0 == p1) continue; // unreachable
            for (size_t w = 0; w < words; w++) tmp[w] = ~0ull;
            for (size_t pi = p0; pi < p1; pi++) {
                size_t p = preds[pi];
                for (size_t w = 0; w < words; w++) tmp[w] &= dom[p * words + w];
            }
            tmp[b >> 6] |= (1ull << (b & 63));
            for (size_t w = 0; w < words; w++) {
                if (dom[b * words + w] != tmp[w]) {
                    dom[b * words + w] = tmp[w];
                    changed = true;
                }
            }
        }
    }

    // 3. Process natural loops (innermost-first by iterating headers in reverse).
    uint8_t *in_loop_blk = (uint8_t *)malloc(nb);
    size_t *stack = (size_t *)malloc(nb * sizeof(size_t));

    for (size_t h_rev = nb; h_rev > 0; h_rev--) {
        size_t hdr = h_rev - 1;
        // Check if hdr has any back-edge (pred p dominated by hdr).
        bool has_backedge = false;
        for (size_t pi = pred_off[hdr]; pi < pred_off[hdr + 1]; pi++) {
            size_t p = preds[pi];
            if (dom[p * words + (hdr >> 6)] & (1ull << (hdr & 63))) {
                has_backedge = true;
                break;
            }
        }
        if (!has_backedge) continue;

        // Collect all blocks in the natural loop of `hdr`.
        memset(in_loop_blk, 0, nb);
        in_loop_blk[hdr] = 1;
        size_t sp = 0;
        for (size_t pi = pred_off[hdr]; pi < pred_off[hdr + 1]; pi++) {
            size_t p = preds[pi];
            if ((dom[p * words + (hdr >> 6)] & (1ull << (hdr & 63))) && !in_loop_blk[p]) {
                in_loop_blk[p] = 1;
                stack[sp++] = p;
            }
        }
        while (sp > 0) {
            size_t cur = stack[--sp];
            for (size_t pi = pred_off[cur]; pi < pred_off[cur + 1]; pi++) {
                size_t p = preds[pi];
                if (!in_loop_blk[p]) {
                    in_loop_blk[p] = 1;
                    stack[sp++] = p;
                }
            }
        }

        // Find unique outside predecessor `pre` with unconditional llvm.br -> hdr.
        size_t pre = ~(size_t)0;
        bool pre_ok = true;
        for (size_t pi = pred_off[hdr]; pi < pred_off[hdr + 1]; pi++) {
            size_t p = preds[pi];
            if (in_loop_blk[p]) continue;
            if (pre == ~(size_t)0) pre = p;
            else if (pre != p) { pre_ok = false; break; }
        }
        if (!pre_ok || pre == ~(size_t)0) continue;
        size_t pre_no = MLIR_GetBlockNumOps(ctx, blks[pre]);
        if (pre_no == 0) continue;
        MLIR_OpHandle pre_term = MLIR_GetBlockOp(ctx, blks[pre], pre_no - 1);
        if (MLIR_GetOpType(ctx, pre_term) != OP_TYPE_LLVM_BR) continue;

        // Collect all values defined inside the loop.
        OptVSet in_loop;
        vset_init(&in_loop, 64);
        for (size_t b = 0; b < nb; b++) {
            if (!in_loop_blk[b]) continue;
            size_t na = MLIR_GetBlockNumArgs(ctx, blks[b]);
            for (size_t a = 0; a < na; a++)
                vset_add(&in_loop, MLIR_GetBlockArg(ctx, blks[b], a));
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                if (MLIR_GetOpNumResults(ctx, op) == 1 && !licm_is_remat_const(ctx, op))
                    vset_add(&in_loop, MLIR_GetOpResult(ctx, op, 0));
            }
        }

        // Iteratively hoist invariant ops (and any remat consts they directly depend on).
        for (int round = 0; round < 4; round++) {
            bool moved_any = false;
            for (size_t b = 0; b < nb; b++) {
                if (!in_loop_blk[b]) continue;
                size_t i = 0;
                while (i + 1 < MLIR_GetBlockNumOps(ctx, blks[b])) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                    bool is_hoist = licm_is_hoistable(ctx, op) ||
                                    (nb <= 64 && MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_MLIR_ADDRESSOF);
                    if (!is_hoist) { i++; continue; }
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    bool inv = true;
                    for (size_t k = 0; k < nop; k++) {
                        if (vset_has(&in_loop, MLIR_GetOpOperand(ctx, op, k))) {
                            inv = false;
                            break;
                        }
                    }
                    if (!inv) { i++; continue; }

                    // Also ensure any remat-const operand defined in a loop block
                    // is moved to `pre` before `op` so dominance is preserved!
                    for (size_t k = 0; k < nop; k++) {
                        MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                        MLIR_OpHandle odef = MLIR_GetValueDefiningOp(ctx, ov);
                        if (odef != MLIR_INVALID_HANDLE && licm_is_remat_const(ctx, odef)) {
                            MLIR_BlockHandle ob = MLIR_GetOpParentBlock(ctx, odef);
                            if (ob != MLIR_INVALID_HANDLE) {
                                uintptr_t obk = (uintptr_t)ob;
                                size_t oslot = (obk * 1099511628211ull) & bhmask;
                                size_t obi = nb;
                                while (bhk[oslot]) {
                                    if (bhk[oslot] == obk) { obi = bhv[oslot]; break; }
                                    oslot = (oslot + 1) & bhmask;
                                }
                                if (obi < nb && in_loop_blk[obi]) {
                                    MLIR_DetachOp(ctx, odef);
                                    size_t ins_pos = MLIR_GetBlockNumOps(ctx, blks[pre]) - 1;
                                    MLIR_InsertBlockOpAtIndex(ctx, blks[pre], odef, ins_pos);
                                    if (obi == b && i > 0) i--;
                                }
                            }
                        }
                    }

                    MLIR_DetachOp(ctx, op);
                    size_t ins_pos = MLIR_GetBlockNumOps(ctx, blks[pre]) - 1;
                    MLIR_InsertBlockOpAtIndex(ctx, blks[pre], op, ins_pos);
                    vset_del(&in_loop, MLIR_GetOpResult(ctx, op, 0));
                    moved_any = true;
                    // Do not increment `i`: next op shifted into slot `i`.
                }
            }
            if (!moved_any) break;
        }
        // Loop-invariant memory accumulator scalar promotion (e.g. `C[i*N+j] = 0; for (k) C[i*N+j] += A[...]*B[...];`):
        // Promotes read-modify-write accumulators in simple 2-block inner loops into a
        // register-resident SSA block arg, eliminating the 5-cycle store-forwarding chain.
        {
            size_t loop_cnt = 0, body = nb;
            for (size_t b = 0; b < nb; b++) {
                if (!in_loop_blk[b]) continue;
                loop_cnt++;
                if (b != hdr) body = b;
            }
            if (loop_cnt == 2 && body < nb) {
                size_t hdr_no = MLIR_GetBlockNumOps(ctx, blks[hdr]);
                size_t body_no = MLIR_GetBlockNumOps(ctx, blks[body]);
                MLIR_OpHandle hdr_term = hdr_no ? MLIR_GetBlockOp(ctx, blks[hdr], hdr_no - 1) : MLIR_INVALID_HANDLE;
                MLIR_OpHandle body_term = body_no ? MLIR_GetBlockOp(ctx, blks[body], body_no - 1) : MLIR_INVALID_HANDLE;
                if (hdr_term != MLIR_INVALID_HANDLE && body_term != MLIR_INVALID_HANDLE &&
                    MLIR_GetOpType(ctx, hdr_term) == OP_TYPE_LLVM_COND_BR &&
                    MLIR_GetOpType(ctx, body_term) == OP_TYPE_LLVM_BR &&
                    MLIR_GetOpSuccessor(ctx, body_term, 0) == blks[hdr] &&
                    MLIR_GetOpSuccessor(ctx, hdr_term, 0) == blks[body]) {
                    MLIR_BlockHandle exit_bh = MLIR_GetOpSuccessor(ctx, hdr_term, 1);
                    size_t exit_b = nb;
                    {
                        uintptr_t ek = (uintptr_t)exit_bh;
                        size_t es = (ek * 1099511628211ull) & bhmask;
                        while (bhk[es]) { if (bhk[es] == ek) { exit_b = bhv[es]; break; } es = (es + 1) & bhmask; }
                    }
                    // Require unique exit dominated by hdr (pred_cnt[exit_b] == 1).
                    if (exit_b < nb && !in_loop_blk[exit_b] &&
                        pred_off[exit_b + 1] - pred_off[exit_b] == 1 &&
                        preds[pred_off[exit_b]] == hdr) {
                        bool ok = true;
                        // Header must have no calls or stores.
                        for (size_t i = 0; i < hdr_no; i++) {
                            MLIR_OpType ot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blks[hdr], i));
                            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL ||
                                ot == OP_TYPE_LLVM_STORE || ot == OP_TYPE_LLVM_LOAD) { ok = false; break; }
                        }
                        // Find the single store in `body` to a loop-invariant pointer.
                        MLIR_OpHandle st_op = MLIR_INVALID_HANDLE;
                        size_t st_idx = 0;
                        for (size_t i = 0; i < body_no && ok; i++) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[body], i);
                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) { ok = false; break; }
                            if (ot == OP_TYPE_LLVM_STORE) {
                                if (st_op != MLIR_INVALID_HANDLE) { ok = false; break; }
                                st_op = op; st_idx = i;
                            }
                        }
                        if (ok && st_op != MLIR_INVALID_HANDLE) {
                            MLIR_ValueHandle st_val = MLIR_GetOpOperand(ctx, st_op, 0);
                            MLIR_ValueHandle acc_ptr = MLIR_GetOpOperand(ctx, st_op, 1);
                            MLIR_TypeHandle acc_ty = MLIR_GetValueType(ctx, st_val);
                            MLIR_TypeKind ak = MLIR_GetTypeKind(ctx, acc_ty);
                            bool acc_scalar = (ak == MLIR_TYPE_KIND_INTEGER && MLIR_GetTypeWidth(ctx, acc_ty) >= 16);
                            if (acc_scalar && !vset_has(&in_loop, acc_ptr)) {
                                // Check all loads in `body`: either matching `load(acc_ptr)` before `st_op`,
                                // or a non-byte load of a strictly different type (C TBAA non-aliasing).
                                MLIR_OpHandle acc_loads[8];
                                size_t n_acc_loads = 0;
                                for (size_t i = 0; i < body_no && ok; i++) {
                                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[body], i);
                                    if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_LOAD) continue;
                                    MLIR_ValueHandle lp = MLIR_GetOpOperand(ctx, op, 0);
                                    MLIR_TypeHandle lt = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0));
                                    if (lp == acc_ptr) {
                                        if (lt != acc_ty || i >= st_idx || n_acc_loads >= 8) { ok = false; break; }
                                        acc_loads[n_acc_loads++] = op;
                                    } else {
                                        // Must be a different non-byte type (char* may alias anything).
                                        if (lt == acc_ty) { ok = false; break; }
                                        if (MLIR_GetTypeKind(ctx, lt) == MLIR_TYPE_KIND_INTEGER &&
                                            MLIR_GetTypeWidth(ctx, lt) <= 8) { ok = false; break; }
                                    }
                                }
                                // Helper: check if two pointers are the same SSA value or identical GEPs.
                                // Require a dominating store to `acc_ptr` in `pre` (with no calls/other stores after it)
                                // so `acc_ptr` is provably valid/writable even if the loop executes 0 times.
                                MLIR_OpHandle pre_st = MLIR_INVALID_HANDLE;
                                if (ok && n_acc_loads > 0) {
                                    MLIR_OpHandle g_acc = MLIR_GetValueDefiningOp(ctx, acc_ptr);
                                    size_t pno = MLIR_GetBlockNumOps(ctx, blks[pre]);
                                    for (size_t pi = pno; pi-- > 0; ) {
                                        MLIR_OpHandle pop = MLIR_GetBlockOp(ctx, blks[pre], pi);
                                        MLIR_OpType pot = MLIR_GetOpType(ctx, pop);
                                        if (pot == OP_TYPE_LLVM_STORE) {
                                            MLIR_ValueHandle pp = MLIR_GetOpOperand(ctx, pop, 1);
                                            bool same_p = licm_same_val(ctx, pp, acc_ptr, 3);
                                            if (same_p &&
                                                MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, pop, 0)) == acc_ty) {
                                                pre_st = pop;
                                            }
                                            break;
                                        }
                                        if (pot == OP_TYPE_LLVM_CALL || pot == OP_TYPE_FUNC_CALL) break;
                                    }
                                }
                                if (ok && pre_st != MLIR_INVALID_HANDLE) {
                                    MLIR_ValueHandle init_val = MLIR_GetOpOperand(ctx, pre_st, 0);
                                    MLIR_ValueHandle acc_phi = MLIR_AddBlockArgument(ctx, blks[hdr], acc_ty, MLIR_INVALID_HANDLE);
                                    // Append init_val to pre_term -> hdr
                                    {
                                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, pre_term, 0);
                                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc((nso + 1) * sizeof(MLIR_ValueHandle));
                                        for (size_t k = 0; k < nso; k++) vals[k] = MLIR_GetOpSuccessorOperand(ctx, pre_term, 0, k);
                                        vals[nso] = init_val;
                                        MLIR_SetOpSuccessorOperands(ctx, pre_term, 0, vals, nso + 1);
                                        free(vals);
                                    }
                                    // Append st_val to body_term -> hdr
                                    {
                                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, body_term, 0);
                                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc((nso + 1) * sizeof(MLIR_ValueHandle));
                                        for (size_t k = 0; k < nso; k++) vals[k] = MLIR_GetOpSuccessorOperand(ctx, body_term, 0, k);
                                        vals[nso] = st_val;
                                        MLIR_SetOpSuccessorOperands(ctx, body_term, 0, vals, nso + 1);
                                        free(vals);
                                    }
                                    // Replace all `load(acc_ptr)` in `body` with `acc_phi` and detach them.
                                    for (size_t li = 0; li < n_acc_loads; li++) {
                                        MLIR_ValueHandle lv = MLIR_GetOpResult(ctx, acc_loads[li], 0);
                                        MLIR_ReplaceAllUsesOfValue(ctx, lv, acc_phi);
                                        // Also sweep `body` directly in case def-use tracking is off.
                                        size_t bno_cur = MLIR_GetBlockNumOps(ctx, blks[body]);
                                        for (size_t bi = 0; bi < bno_cur; bi++) {
                                            MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, blks[body], bi);
                                            size_t bnop = MLIR_GetOpNumOperands(ctx, bop);
                                            for (size_t k = 0; k < bnop; k++)
                                                if (MLIR_GetOpOperand(ctx, bop, k) == lv)
                                                    MLIR_SetOpOperand(ctx, bop, k, acc_phi);
                                        }
                                        MLIR_DetachOp(ctx, acc_loads[li]);
                                    }
                                    // Insert final `store acc_phi, acc_ptr` at entry of `exit_bh`.
                                    MLIR_ValueHandle st_ops[2] = { acc_phi, acc_ptr };
                                    MLIR_OpSpec sp;
                                    memset(&sp, 0, sizeof(sp));
                                    sp.type = OP_TYPE_LLVM_STORE;
                                    sp.operands = st_ops;
                                    sp.n_operands = 2;
                                    MLIR_OpHandle ex_st = MLIR_CreateOpFromSpec(ctx, &sp);
                                    MLIR_InsertBlockOpAtIndex(ctx, exit_bh, ex_st, 0);
                                    // Detach body store and preheader store.
                                    MLIR_DetachOp(ctx, st_op);
                                    MLIR_DetachOp(ctx, pre_st);
                                }
                            }
                        }
                    }
                }
            }
        }
        vset_free(&in_loop);
    }

    // 4. Lightweight Dominator-Tree CSE for pure unary/binary ops + addressof (when nb <= 64).
    //    Deduplicates identical pure ops in blocks dominated by an earlier identical op.
    if (nb <= 256) {
        typedef struct {
            MLIR_OpType ty;
            MLIR_TypeHandle rty;
            MLIR_ValueHandle a0, a1;
            int64_t extra; // predicate for icmp, or hash for addressof
            string gname;
            size_t def_blk;
            MLIR_ValueHandle res;
        } DomEnt;
        size_t cap = 256, cnt = 0;
        DomEnt *ents = (DomEnt *)malloc(cap * sizeof(DomEnt));
        if (ents) {
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle bk = blks[b];
                size_t i = 0;
                while (i < MLIR_GetBlockNumOps(ctx, bk)) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    bool ok = (ot == OP_TYPE_LLVM_SEXT || ot == OP_TYPE_LLVM_ZEXT || ot == OP_TYPE_LLVM_TRUNC ||
                               ot == OP_TYPE_LLVM_ADD  || ot == OP_TYPE_LLVM_SUB  || ot == OP_TYPE_LLVM_MUL  ||
                               ot == OP_TYPE_LLVM_AND  || ot == OP_TYPE_LLVM_OR   || ot == OP_TYPE_LLVM_XOR  ||
                               ot == OP_TYPE_LLVM_SHL  || ot == OP_TYPE_LLVM_LSHR || ot == OP_TYPE_LLVM_ASHR ||
                               (nb <= 64 && ot == OP_TYPE_LLVM_MLIR_ADDRESSOF));
                    if (!ok || MLIR_GetOpNumResults(ctx, op) != 1) { i++; continue; }
                    MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
                    MLIR_TypeHandle rty = MLIR_GetValueType(ctx, r);
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    MLIR_ValueHandle a0 = nop >= 1 ? MLIR_GetOpOperand(ctx, op, 0) : MLIR_INVALID_HANDLE;
                    MLIR_ValueHandle a1 = nop >= 2 ? MLIR_GetOpOperand(ctx, op, 1) : MLIR_INVALID_HANDLE;
                    if ((ot == OP_TYPE_LLVM_ADD || ot == OP_TYPE_LLVM_MUL ||
                         ot == OP_TYPE_LLVM_AND || ot == OP_TYPE_LLVM_OR || ot == OP_TYPE_LLVM_XOR) &&
                        (uintptr_t)a1 < (uintptr_t)a0) {
                        MLIR_ValueHandle t = a0; a0 = a1; a1 = t;
                    }
                    string gn = {0};
                    if (ot == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                        MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_NAME);
                        if (a == MLIR_INVALID_HANDLE) a = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
                        if (a != MLIR_INVALID_HANDLE) gn = MLIR_GetAttributeString(ctx, a);
                        if (!gn.size) { i++; continue; }
                    }
                    MLIR_ValueHandle hit = MLIR_INVALID_HANDLE;
                    for (size_t e = 0; e < cnt; e++) {
                        if (ents[e].ty != ot || ents[e].rty != rty) continue;
                        if (ot == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                            if (ents[e].gname.size != gn.size ||
                                memcmp(ents[e].gname.str, gn.str, gn.size) != 0) continue;
                        } else {
                            if (ents[e].a0 != a0 || ents[e].a1 != a1) continue;
                        }
                        size_t db = ents[e].def_blk;
                        if (db == b || (dom[b * words + (db >> 6)] & (1ull << (db & 63)))) {
                            hit = ents[e].res;
                            break;
                        }
                    }
                    if (hit != MLIR_INVALID_HANDLE) {
                        MLIR_ReplaceAllUsesOfValue(ctx, r, hit);
                        MLIR_DetachOp(ctx, op);
                        continue;
                    }
                    if (cnt < 2048) {
                        if (cnt == cap) {
                            cap *= 2;
                            ents = (DomEnt *)realloc(ents, cap * sizeof(DomEnt));
                        }
                        ents[cnt].ty = ot; ents[cnt].rty = rty;
                        ents[cnt].a0 = a0; ents[cnt].a1 = a1;
                        ents[cnt].extra = 0; ents[cnt].gname = gn;
                        ents[cnt].def_blk = b; ents[cnt].res = r;
                        cnt++;
                    }
                    i++;
                }
            }
            free(ents);
        }
    }

    free(bhk); free(bhv);
    free(stack);
    free(in_loop_blk);
    free(tmp);
    free(dom);
    free(preds);
    free(pred_off);
    free(pred_cnt);
    free(blks);
}

void mlir_llvm_licm(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_LICM")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        MLIR_OpType ft = MLIR_GetOpType(ctx, fn);
        if (ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) continue;
        licm_func(ctx, fn);
    }
}

// ---------------------------------------------------------------------------
// Shared helpers for inliner & TRE.
// ---------------------------------------------------------------------------
static string opt_strip_at(string s) {
    if (s.size && s.str[0] == '@') { s.str++; s.size--; }
    return s;
}

static string opt_attr_str(MLIR_Context *ctx, MLIR_OpHandle op, MLIR_AttrKey key) {
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, op, key);
    return a ? MLIR_GetAttributeString(ctx, a) : (string){0};
}

static bool opt_str_eq(string a, string b) {
    return a.size == b.size && (a.size == 0 || memcmp(a.str, b.str, a.size) == 0);
}

static uint32_t opt_str_hash(string s) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < s.size; i++) {
        h ^= (uint32_t)(unsigned char)s.str[i];
        h *= 16777619u;
    }
    return h;
}

static size_t opt_count_uses_in_region(MLIR_Context *ctx, MLIR_RegionHandle reg, MLIR_ValueHandle v) {
    size_t uses = 0;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++)
                if (MLIR_GetOpOperand(ctx, op, k) == v) uses++;
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    for (size_t k = 0; k < nso; k++)
                        if (MLIR_GetOpSuccessorOperand(ctx, op, s, k) == v) uses++;
                }
            }
        }
    }
    return uses;
}

static void opt_replace_uses_in_region(MLIR_Context *ctx, MLIR_RegionHandle reg,
                                       MLIR_ValueHandle old_v, MLIR_ValueHandle new_v) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                if (MLIR_GetOpOperand(ctx, op, k) == old_v)
                    MLIR_SetOpOperand(ctx, op, k, new_v);
            }
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    bool any = false;
                    for (size_t k = 0; k < nso; k++) {
                        if (MLIR_GetOpSuccessorOperand(ctx, op, s, k) == old_v) { any = true; break; }
                    }
                    if (any) {
                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                        for (size_t k = 0; k < nso; k++) {
                            MLIR_ValueHandle x = MLIR_GetOpSuccessorOperand(ctx, op, s, k);
                            vals[k] = (x == old_v) ? new_v : x;
                        }
                        MLIR_SetOpSuccessorOperands(ctx, op, s, vals, nso);
                        free(vals);
                    }
                }
            }
        }
    }
}

static MLIR_OpHandle opt_create_br(MLIR_Context *ctx, MLIR_BlockHandle target,
                                   const MLIR_ValueHandle *args, size_t n_args) {
    MLIR_OpSpec s;
    memset(&s, 0, sizeof(s));
    uint32_t cnt = (uint32_t)n_args;
    s.type = OP_TYPE_LLVM_BR;
    s.operands = n_args ? args : NULL;
    s.n_operands = cnt;
    s.successors = &target;
    s.n_successors = 1;
    s.successor_operand_counts = n_args ? &cnt : NULL;
    return MLIR_CreateOpFromSpec(ctx, &s);
}

// ---------------------------------------------------------------------------
// Tail-recursion elimination (direct + accumulator ADD/MUL) on flat `llvm` CFGs.
// Turns e.g. `fib(n-1) + fib(n-2)` into an accumulator loop (halving calls).
// ---------------------------------------------------------------------------
static void tre_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) return;
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb == 0) return;
    string sym = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
    if (!sym.size) return;

    MLIR_BlockHandle bb0 = MLIR_GetRegionBlock(ctx, reg, 0);
    size_t na = MLIR_GetBlockNumArgs(ctx, bb0);

    // Reject functions with allocas or varargs (stack addresses could escape).
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpType t = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, bk, i));
            if (t == OP_TYPE_LLVM_ALLOCA || t == OP_TYPE_LLVM_INTR_VASTART) return;
        }
    }

    // Scan return blocks for direct or accumulator (ADD/MUL) self-tail-calls.
    bool has_direct = false;
    MLIR_OpType acc_kind = (MLIR_OpType)0;
    MLIR_TypeHandle acc_ty = MLIR_INVALID_HANDLE;

    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no < 2) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt != OP_TYPE_LLVM_RETURN && tt != OP_TYPE_FUNC_RETURN) continue;
        size_t rno = MLIR_GetOpNumOperands(ctx, term);

        // Direct tail call?
        MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, bk, no - 2);
        MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
        if ((pt == OP_TYPE_LLVM_CALL || pt == OP_TYPE_FUNC_CALL) &&
            MLIR_GetOpNumOperands(ctx, prev) == na) {
            string cn = opt_strip_at(opt_attr_str(ctx, prev, MLIR_KEY_CALLEE));
            if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, prev, MLIR_KEY_CALLEE_NAME));
            if (opt_str_eq(cn, sym)) {
                bool match = (rno == 0 && MLIR_GetOpNumResults(ctx, prev) == 0) ||
                             (rno == 1 && MLIR_GetOpNumResults(ctx, prev) == 1 &&
                              MLIR_GetOpOperand(ctx, term, 0) == MLIR_GetOpResult(ctx, prev, 0));
                if (match) { has_direct = true; continue; }
            }
        }
        // Accumulator tail call: `c = call @sym(...); acc = add/mul(other, c); return acc`
        if (rno == 1 && no >= 3 && (pt == OP_TYPE_LLVM_ADD || pt == OP_TYPE_LLVM_MUL)) {
            MLIR_ValueHandle rv = MLIR_GetOpOperand(ctx, term, 0);
            if (MLIR_GetOpResult(ctx, prev, 0) == rv) {
                MLIR_TypeHandle ty = MLIR_GetValueType(ctx, rv);
                if (MLIR_GetTypeKind(ctx, ty) == MLIR_TYPE_KIND_INTEGER) {
                    MLIR_OpHandle call_op = MLIR_GetBlockOp(ctx, bk, no - 3);
                    MLIR_OpType ct = MLIR_GetOpType(ctx, call_op);
                    if ((ct == OP_TYPE_LLVM_CALL || ct == OP_TYPE_FUNC_CALL) &&
                        MLIR_GetOpNumOperands(ctx, call_op) == na &&
                        MLIR_GetOpNumResults(ctx, call_op) == 1) {
                        string cn = opt_strip_at(opt_attr_str(ctx, call_op, MLIR_KEY_CALLEE));
                        if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, call_op, MLIR_KEY_CALLEE_NAME));
                        MLIR_ValueHandle cr = MLIR_GetOpResult(ctx, call_op, 0);
                        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, prev, 0);
                        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, prev, 1);
                        if (opt_str_eq(cn, sym) && (a0 == cr || a1 == cr) && a0 != a1 &&
                            opt_count_uses_in_region(ctx, reg, cr) == 1 &&
                            opt_count_uses_in_region(ctx, reg, rv) == 1) {
                            if (acc_kind == (MLIR_OpType)0) { acc_kind = pt; acc_ty = ty; }
                            else if (acc_kind != pt) return; // mixed ops
                        }
                    }
                }
            }
        }
    }
    if (!has_direct && acc_kind == (MLIR_OpType)0) return;
    if (has_direct && acc_kind != (MLIR_OpType)0) return; // keep simple

    // Create new entry block before old `bb0`.
    MLIR_BlockHandle new_entry = MLIR_CreateBlock(ctx);
    MLIR_InsertRegionBlockBefore(ctx, reg, new_entry, bb0);
    MLIR_ValueHandle *entry_args = (MLIR_ValueHandle *)malloc((na + 1) * sizeof(MLIR_ValueHandle));
    for (size_t a = 0; a < na; a++) {
        entry_args[a] = MLIR_AddBlockArgument(ctx, new_entry,
                                              MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, bb0, a)),
                                              MLIR_INVALID_HANDLE);
    }

    MLIR_ValueHandle acc_arg = MLIR_INVALID_HANDLE;
    size_t br_na = na;
    if (acc_kind != (MLIR_OpType)0) {
        acc_arg = MLIR_AddBlockArgument(ctx, bb0, acc_ty, MLIR_INVALID_HANDLE);
        // Materialize identity constant (0 for ADD, 1 for MUL) in new_entry.
        MLIR_Builder bd = MLIR_BuilderAtEnd(ctx, new_entry);
        MLIR_ValueHandle init = MLIR_BuildNullaryAttr(&bd, OP_TYPE_LLVM_MLIR_CONSTANT, acc_ty,
            MLIR_KEY_VALUE, MLIR_CreateAttributeInteger(ctx, acc_kind == OP_TYPE_LLVM_ADD ? 0 : 1, acc_ty));
        entry_args[na] = init;
        br_na = na + 1;
    }
    MLIR_AppendBlockOp(ctx, new_entry, opt_create_br(ctx, bb0, br_na ? entry_args : NULL, br_na));
    free(entry_args);

    // Rewrite every return block (skipping new_entry at index 0).
    size_t nb2 = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 1; b < nb2; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt != OP_TYPE_LLVM_RETURN && tt != OP_TYPE_FUNC_RETURN) continue;
        size_t rno = MLIR_GetOpNumOperands(ctx, term);

        if (has_direct && no >= 2) {
            MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, bk, no - 2);
            MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
            if ((pt == OP_TYPE_LLVM_CALL || pt == OP_TYPE_FUNC_CALL) &&
                MLIR_GetOpNumOperands(ctx, prev) == na) {
                string cn = opt_strip_at(opt_attr_str(ctx, prev, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, prev, MLIR_KEY_CALLEE_NAME));
                bool match = opt_str_eq(cn, sym) &&
                             ((rno == 0 && MLIR_GetOpNumResults(ctx, prev) == 0) ||
                              (rno == 1 && MLIR_GetOpNumResults(ctx, prev) == 1 &&
                               MLIR_GetOpOperand(ctx, term, 0) == MLIR_GetOpResult(ctx, prev, 0)));
                if (match) {
                    MLIR_ValueHandle *args = na ? (MLIR_ValueHandle *)malloc(na * sizeof(MLIR_ValueHandle)) : NULL;
                    for (size_t a = 0; a < na; a++) args[a] = MLIR_GetOpOperand(ctx, prev, a);
                    MLIR_OpHandle br = opt_create_br(ctx, bb0, args, na);
                    free(args);
                    MLIR_EraseOp(ctx, term);
                    MLIR_EraseOp(ctx, prev);
                    MLIR_AppendBlockOp(ctx, bk, br);
                    continue;
                }
            }
        }
        if (acc_kind != (MLIR_OpType)0) {
            bool is_acc_tail = false;
            if (rno == 1 && no >= 3) {
                MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, bk, no - 2);
                MLIR_OpHandle call_op = MLIR_GetBlockOp(ctx, bk, no - 3);
                MLIR_OpType ct = MLIR_GetOpType(ctx, call_op);
                if (MLIR_GetOpType(ctx, prev) == acc_kind &&
                    MLIR_GetOpResult(ctx, prev, 0) == MLIR_GetOpOperand(ctx, term, 0) &&
                    (ct == OP_TYPE_LLVM_CALL || ct == OP_TYPE_FUNC_CALL) &&
                    MLIR_GetOpNumOperands(ctx, call_op) == na &&
                    MLIR_GetOpNumResults(ctx, call_op) == 1) {
                    string cn = opt_strip_at(opt_attr_str(ctx, call_op, MLIR_KEY_CALLEE));
                    if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, call_op, MLIR_KEY_CALLEE_NAME));
                    MLIR_ValueHandle cr = MLIR_GetOpResult(ctx, call_op, 0);
                    MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, prev, 0);
                    MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, prev, 1);
                    if (opt_str_eq(cn, sym) && (a0 == cr || a1 == cr) && a0 != a1) {
                        MLIR_ValueHandle other = (a0 == cr) ? a1 : a0;
                        MLIR_ValueHandle *args = (MLIR_ValueHandle *)malloc((na + 1) * sizeof(MLIR_ValueHandle));
                        for (size_t a = 0; a < na; a++) args[a] = MLIR_GetOpOperand(ctx, call_op, a);
                        MLIR_EraseOp(ctx, term);
                        MLIR_EraseOp(ctx, prev);
                        MLIR_EraseOp(ctx, call_op);
                        MLIR_Builder bd = MLIR_BuilderAtEnd(ctx, bk);
                        MLIR_ValueHandle next_acc = MLIR_BuildBinary(&bd, acc_kind, acc_ty, acc_arg, other);
                        args[na] = next_acc;
                        MLIR_AppendBlockOp(ctx, bk, opt_create_br(ctx, bb0, args, na + 1));
                        free(args);
                        is_acc_tail = true;
                    }
                }
            }
            if (!is_acc_tail && rno == 1) {
                // Non-tail return: combine with accumulator (`rv + acc_arg`).
                MLIR_ValueHandle rv = MLIR_GetOpOperand(ctx, term, 0);
                MLIR_OpSpec sp;
                memset(&sp, 0, sizeof(sp));
                MLIR_ValueHandle ops2[2] = { rv, acc_arg };
                sp.type = acc_kind;
                sp.operands = ops2;
                sp.n_operands = 2;
                sp.result_types = &acc_ty;
                sp.n_results = 1;
                MLIR_OpHandle comb = MLIR_CreateOpFromSpec(ctx, &sp);
                MLIR_InsertBlockOpAtIndex(ctx, bk, comb, no - 1);
                MLIR_SetOpOperand(ctx, term, 0, MLIR_GetOpResult(ctx, comb, 0));
            }
        }
    }
}

void mlir_llvm_tre(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_TRE")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        tre_func(ctx, fn);
    }
}

// ---------------------------------------------------------------------------
// Simplify-CFG: thread branches through empty forwarding blocks & erase dead
// unreachable blocks.
// ---------------------------------------------------------------------------
static void simplify_cfg_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3) return;

    MLIR_BlockHandle entry = MLIR_GetRegionBlock(ctx, reg, 0);

    for (int iter = 0; iter < 4; iter++) {
        bool changed = false;
        nb = MLIR_GetRegionNumBlocks(ctx, reg);
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            if (no == 0) continue;
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            MLIR_OpType tt = MLIR_GetOpType(ctx, term);
            if (tt != OP_TYPE_LLVM_BR && tt != OP_TYPE_LLVM_COND_BR) continue;
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            bool need_rebuild = false;
            MLIR_BlockHandle new_succ[2];
            MLIR_ValueHandle new_sops[2][64];
            uint32_t new_nso[2];
            for (size_t si = 0; si < ns && si < 2; si++) {
                MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, term, si);
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term, si);
                new_succ[si] = tgt;
                new_nso[si] = (uint32_t)nso;
                if (nso <= 64) {
                    for (size_t k = 0; k < nso; k++)
                        new_sops[si][k] = MLIR_GetOpSuccessorOperand(ctx, term, si, k);
                }
                if (tgt == entry || tgt == bk || nso > 64) continue;
                if (MLIR_GetBlockNumOps(ctx, tgt) != 1) continue;
                MLIR_OpHandle tterm = MLIR_GetBlockOp(ctx, tgt, 0);
                if (MLIR_GetOpType(ctx, tterm) != OP_TYPE_LLVM_BR) continue;
                MLIR_BlockHandle dst = MLIR_GetOpSuccessor(ctx, tterm, 0);
                if (dst == tgt) continue;
                size_t tnso = MLIR_GetOpNumSuccessorOperands(ctx, tterm, 0);
                if (tnso > 64) continue;
                // Avoid creating a cond_br with both arms going to the same block.
                if (tt == OP_TYPE_LLVM_COND_BR) {
                    MLIR_BlockHandle other = MLIR_GetOpSuccessor(ctx, term, 1 - si);
                    if (other == dst) continue;
                }
                size_t tna = MLIR_GetBlockNumArgs(ctx, tgt);
                if (tna != nso) continue;
                // Ensure none of tgt's block args are referenced outside tgt's terminator
                // (otherwise bypassing tgt would break SSA dominance).
                bool arg_escapes = false;
                if (tna > 0) {
                    for (size_t ob = 0; ob < nb && !arg_escapes; ob++) {
                        MLIR_BlockHandle obk = MLIR_GetRegionBlock(ctx, reg, ob);
                        if (obk == tgt) continue;
                        size_t ono = MLIR_GetBlockNumOps(ctx, obk);
                        for (size_t oi = 0; oi < ono && !arg_escapes; oi++) {
                            MLIR_OpHandle oop = MLIR_GetBlockOp(ctx, obk, oi);
                            size_t onop = MLIR_GetOpNumOperands(ctx, oop);
                            for (size_t k = 0; k < onop && !arg_escapes; k++) {
                                MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, oop, k);
                                for (size_t a = 0; a < tna; a++)
                                    if (ov == MLIR_GetBlockArg(ctx, tgt, a)) { arg_escapes = true; break; }
                            }
                            if (oi + 1 == ono && !arg_escapes) {
                                size_t ons = MLIR_GetOpNumSuccessors(ctx, oop);
                                for (size_t osi = 0; osi < ons && !arg_escapes; osi++) {
                                    size_t onso = MLIR_GetOpNumSuccessorOperands(ctx, oop, osi);
                                    for (size_t k = 0; k < onso && !arg_escapes; k++) {
                                        MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, oop, osi, k);
                                        for (size_t a = 0; a < tna; a++)
                                            if (ov == MLIR_GetBlockArg(ctx, tgt, a)) { arg_escapes = true; break; }
                                    }
                                }
                            }
                        }
                    }
                }
                if (arg_escapes) continue;
                for (size_t k = 0; k < tnso; k++) {
                    MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(ctx, tterm, 0, k);
                    for (size_t a = 0; a < tna; a++) {
                        if (v == MLIR_GetBlockArg(ctx, tgt, a)) {
                            v = MLIR_GetOpSuccessorOperand(ctx, term, si, a);
                            break;
                        }
                    }
                    new_sops[si][k] = v;
                }
                new_succ[si] = dst;
                new_nso[si] = (uint32_t)tnso;
                need_rebuild = true;
            }
            if (!need_rebuild) continue;
            if (tt == OP_TYPE_LLVM_COND_BR && new_succ[0] == new_succ[1]) continue;

            MLIR_ValueHandle flat_ops[129];
            size_t n_flat = 0;
            if (tt == OP_TYPE_LLVM_COND_BR) {
                flat_ops[n_flat++] = MLIR_GetOpOperand(ctx, term, 0);
            }
            for (size_t si = 0; si < ns; si++) {
                for (size_t k = 0; k < new_nso[si]; k++)
                    flat_ops[n_flat++] = new_sops[si][k];
            }
            MLIR_OpSpec sp;
            memset(&sp, 0, sizeof(sp));
            sp.type = tt;
            sp.operands = flat_ops;
            sp.n_operands = n_flat;
            sp.successors = new_succ;
            sp.n_successors = ns;
            sp.successor_operand_counts = new_nso;
            MLIR_OpHandle nt = MLIR_CreateOpFromSpec(ctx, &sp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, nt, no - 1);
            MLIR_DetachOp(ctx, term);
            changed = true;
        }
        if (!changed) break;
    }

    // BFS from entry block and erase unreachable blocks.
    nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb <= 1) return;
    size_t hcap = 16;
    while (hcap < nb * 2) hcap *= 2;
    uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
    int32_t   *hv = (int32_t   *)malloc(hcap * sizeof(int32_t));
    uint8_t   *vis = (uint8_t  *)calloc(nb, 1);
    size_t    *q   = (size_t   *)malloc(nb * sizeof(size_t));
    if (hk && hv && vis && q) {
        size_t hmask = hcap - 1;
        for (size_t b = 0; b < nb; b++) {
            uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
            size_t s = (k * 1099511628211ull) & hmask;
            while (hk[s]) s = (s + 1) & hmask;
            hk[s] = k; hv[s] = (int32_t)b;
        }
        size_t qh = 0, qt = 0;
        vis[0] = 1; q[qt++] = 0;
        while (qh < qt) {
            size_t b = q[qh++];
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            if (no == 0) continue;
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns; si++) {
                uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
                size_t s = (sk * 1099511628211ull) & hmask;
                while (hk[s]) {
                    if (hk[s] == sk) {
                        size_t tb = (size_t)hv[s];
                        if (!vis[tb]) { vis[tb] = 1; q[qt++] = tb; }
                        break;
                    }
                    s = (s + 1) & hmask;
                }
            }
        }
        for (size_t b = nb; b-- > 1; ) {
            if (!vis[b]) {
                MLIR_EraseBlock(ctx, MLIR_GetRegionBlock(ctx, reg, b));
            }
        }
    }
    free(hk); free(hv); free(vis); free(q);

    // Merge single-predecessor unconditional branch chains (`B -> br(args) -> C`
    // where `pred_cnt[C] == 1 && C != entry && C != B`).
    for (int miter = 0; miter < 4; miter++) {
        nb = MLIR_GetRegionNumBlocks(ctx, reg);
        if (nb < 2) break;
        size_t mcap = 16;
        while (mcap < nb * 2) mcap *= 2;
        uintptr_t *mhk = (uintptr_t *)calloc(mcap, sizeof(uintptr_t));
        size_t    *mhv = (size_t    *)malloc(mcap * sizeof(size_t));
        uint32_t  *mpc = (uint32_t  *)calloc(nb, sizeof(uint32_t));
        if (!mhk || !mhv || !mpc) { free(mhk); free(mhv); free(mpc); break; }
        size_t mmask = mcap - 1;
        for (size_t b = 0; b < nb; b++) {
            uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
            size_t s = (k * 1099511628211ull) & mmask;
            while (mhk[s]) s = (s + 1) & mmask;
            mhk[s] = k; mhv[s] = b;
        }
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            if (no == 0) continue;
            MLIR_OpHandle t = MLIR_GetBlockOp(ctx, bk, no - 1);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
            for (size_t si = 0; si < ns; si++) {
                uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, t, si);
                size_t s = (sk * 1099511628211ull) & mmask;
                while (mhk[s]) { if (mhk[s] == sk) { mpc[mhv[s]]++; break; } s = (s + 1) & mmask; }
            }
        }
        bool merged = false;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            if (no == 0) continue;
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_BR) continue;
            MLIR_BlockHandle dst = MLIR_GetOpSuccessor(ctx, term, 0);
            if (dst == entry || dst == bk) continue;
            uintptr_t dk = (uintptr_t)dst;
            size_t s = (dk * 1099511628211ull) & mmask;
            size_t di = nb;
            while (mhk[s]) { if (mhk[s] == dk) { di = mhv[s]; break; } s = (s + 1) & mmask; }
            if (di >= nb || mpc[di] != 1) continue;
            size_t dna = MLIR_GetBlockNumArgs(ctx, dst);
            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term, 0);
            if (dna != nso) continue;
            for (size_t a = 0; a < dna; a++) {
                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetBlockArg(ctx, dst, a),
                                           MLIR_GetOpSuccessorOperand(ctx, term, 0, a));
            }
            MLIR_DetachOp(ctx, term);
            while (MLIR_GetBlockNumOps(ctx, dst) > 0) {
                MLIR_OpHandle mop = MLIR_GetBlockOp(ctx, dst, 0);
                MLIR_MoveOpToBlockEnd(ctx, mop, bk);
            }
            MLIR_EraseBlock(ctx, dst);
            merged = true;
            break;
        }
        free(mhk); free(mhv); free(mpc);
        if (!merged) break;
    }

    // Hot-fallthrough RPO layout for small/medium loop functions where an exit/return
    // block sits strictly before a loop backedge (e.g. CoreMark core_state_transition).
    nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb >= 4 && nb <= 64) {
        MLIR_BlockHandle blks[64];
        uint8_t is_ret[64];
        size_t max_latch = 0;
        bool has_ret_in_loop = false;
        size_t ret_preds = 0;
        for (size_t b = 0; b < nb; b++) {
            blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            is_ret[b] = 0;
            if (no == 0) continue;
            MLIR_OpHandle t = MLIR_GetBlockOp(ctx, blks[b], no - 1);
            MLIR_OpType tt = MLIR_GetOpType(ctx, t);
            if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) {
                is_ret[b] = 1;
            } else {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
                for (size_t si = 0; si < ns; si++) {
                    size_t ti = MLIR_GetBlockIndex(ctx, MLIR_GetOpSuccessor(ctx, t, si));
                    if (ti <= b && b > max_latch) max_latch = b;
                }
            }
        }
        for (size_t b = 1; b < max_latch; b++) {
            if (is_ret[b]) { has_ret_in_loop = true; break; }
        }
        if (has_ret_in_loop) {
            for (size_t b = 0; b < nb; b++) {
                MLIR_OpHandle t = MLIR_GetBlockTerminator(ctx, blks[b]);
                if (t == MLIR_INVALID_HANDLE) continue;
                size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
                for (size_t si = 0; si < ns; si++) {
                    size_t ti = MLIR_GetBlockIndex(ctx, MLIR_GetOpSuccessor(ctx, t, si));
                    if (ti < nb && is_ret[ti]) ret_preds++;
                }
            }
        }
        if (has_ret_in_loop && ret_preds >= 2) {
            uint8_t vis[64];
            memset(vis, 0, nb);
            size_t post[64], n_post = 0;
            size_t st_b[64], st_si[64], sp = 0;
            vis[0] = 1;
            st_b[0] = 0; st_si[0] = 0; sp = 1;
            while (sp > 0) {
                size_t cur = st_b[sp - 1];
                MLIR_OpHandle t = MLIR_GetBlockTerminator(ctx, blks[cur]);
                size_t ns = (t != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, t) : 0;
                // Build ordered successor list: put is_ret successors FIRST so in post-order
                // they finish FIRST -> in RPO they are placed LAST (at the end of the function)!
                size_t ord[64];
                size_t nord = 0;
                for (size_t pass = 0; pass < 2; pass++) {
                    for (size_t si = 0; si < ns && nord < 64; si++) {
                        size_t ti = MLIR_GetBlockIndex(ctx, MLIR_GetOpSuccessor(ctx, t, si));
                        if (ti >= nb) continue;
                        if ((is_ret[ti] != 0) == (pass == 0)) ord[nord++] = ti;
                    }
                }
                bool pushed = false;
                while (st_si[sp - 1] < nord) {
                    size_t nxt = ord[st_si[sp - 1]++];
                    if (!vis[nxt]) {
                        vis[nxt] = 1;
                        st_b[sp] = nxt; st_si[sp] = 0; sp++;
                        pushed = true;
                        break;
                    }
                }
                if (!pushed) {
                    post[n_post++] = cur;
                    sp--;
                }
            }
            // Reverse post-order -> RPO (entry block 0 is post[n_post - 1]).
            MLIR_BlockHandle rpo[64];
            size_t n_rpo = 0;
            for (size_t i = n_post; i-- > 0; ) {
                if (post[i] != 0) rpo[n_rpo++] = blks[post[i]];
            }
            if (n_rpo > 0) {
                MLIR_MoveBlocksToRegionEnd(ctx, rpo, n_rpo, reg);
            }
        }
    }
}

static bool ifcvt_is_cheap_pure(MLIR_Context *ctx, MLIR_OpHandle op) {
    switch (MLIR_GetOpType(ctx, op)) {
    case OP_TYPE_LLVM_MLIR_CONSTANT:
    case OP_TYPE_LLVM_MLIR_ZERO:
    case OP_TYPE_LLVM_MLIR_NULL:
    case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB:
    case OP_TYPE_LLVM_AND: case OP_TYPE_LLVM_OR:  case OP_TYPE_LLVM_XOR:
    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR:
    case OP_TYPE_LLVM_SEXT: case OP_TYPE_LLVM_ZEXT: case OP_TYPE_LLVM_TRUNC:
        return true;
    default:
        return false;
    }
}

static bool cf_get_int_const(MLIR_Context *ctx, MLIR_ValueHandle v, int64_t *out, uint32_t *out_w);
static inline int64_t cf_sext(int64_t v, uint32_t w);
static inline int64_t cf_mask(int64_t v, uint32_t w);
static MLIR_ValueHandle cf_make_int_const(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                          size_t idx, MLIR_TypeHandle ty, int64_t val);

// Decode a constant-bound integer comparison `icmp pred(x, C)` (or swapped `C, x`)
// into a normalized inclusive bound on `x`:
//   dir = +1: lower bound (x >= bound), dir = -1: upper bound (x <= bound).
static bool range_parse_icmp(MLIR_Context *ctx, MLIR_OpHandle op,
                             MLIR_ValueHandle *out_x, int *out_dir,
                             bool *out_signed, int64_t *out_bound, uint32_t *out_w) {
    if (op == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_ICMP) return false;
    MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
    int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
    if (pred < 2 || pred > 9) return false; // 2:slt 3:sle 4:sgt 5:sge 6:ult 7:ule 8:ugt 9:uge
    MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, op, 0);
    MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, op, 1);
    int64_t c = 0; uint32_t cw = 0;
    MLIR_ValueHandle xv = MLIR_INVALID_HANDLE;
    if (cf_get_int_const(ctx, o1, &c, &cw)) {
        xv = o0;
    } else if (cf_get_int_const(ctx, o0, &c, &cw)) {
        xv = o1;
        if (pred == 2) pred = 4; else if (pred == 4) pred = 2;
        else if (pred == 3) pred = 5; else if (pred == 5) pred = 3;
        else if (pred == 6) pred = 8; else if (pred == 8) pred = 6;
        else if (pred == 7) pred = 9; else if (pred == 9) pred = 7;
    } else {
        return false;
    }
    MLIR_TypeHandle xty = MLIR_GetValueType(ctx, xv);
    if (MLIR_GetTypeKind(ctx, xty) != MLIR_TYPE_KIND_INTEGER) return false;
    uint32_t w = MLIR_GetTypeWidth(ctx, xty);
    if (w != 8 && w != 16 && w != 32 && w != 64) return false;
    bool is_sig = (pred <= 5);
    int64_t sc = cf_sext(c, w);
    uint64_t uc = (uint64_t)cf_mask(c, w);
    int64_t smin = (w == 64) ? INT64_MIN : -(1ll << (w - 1));
    int64_t smax = (w == 64) ? INT64_MAX :  ((1ll << (w - 1)) - 1ll);
    uint64_t umax = (w == 64) ? UINT64_MAX : ((1ull << w) - 1ull);
    int dir = 0;
    int64_t bnd = 0;
    if (pred == 5 /*sge*/)      { dir = +1; bnd = sc; }
    else if (pred == 4 /*sgt*/) { if (sc == smax) return false; dir = +1; bnd = sc + 1; }
    else if (pred == 3 /*sle*/) { dir = -1; bnd = sc; }
    else if (pred == 2 /*slt*/) { if (sc == smin) return false; dir = -1; bnd = sc - 1; }
    else if (pred == 9 /*uge*/) { dir = +1; bnd = (int64_t)uc; }
    else if (pred == 8 /*ugt*/) { if (uc == umax) return false; dir = +1; bnd = (int64_t)(uc + 1u); }
    else if (pred == 7 /*ule*/) { dir = -1; bnd = (int64_t)uc; }
    else if (pred == 6 /*ult*/) { if (uc == 0u) return false; dir = -1; bnd = (int64_t)(uc - 1u); }
    else return false;
    *out_x = xv; *out_dir = dir; *out_signed = is_sig; *out_bound = bnd; *out_w = w;
    return true;
}

static bool range_combine_bounds(int dir1, bool sig1, int64_t b1,
                                 int dir2, bool sig2, int64_t b2,
                                 uint32_t w, bool is_or,
                                 int64_t *out_lo, uint64_t *out_span) {
    if (sig1 != sig2 || dir1 == dir2) return false;
    if (is_or) {
        int64_t smin = (w == 64) ? INT64_MIN : -(1ll << (w - 1));
        int64_t smax = (w == 64) ? INT64_MAX :  ((1ll << (w - 1)) - 1ll);
        uint64_t umax = (w == 64) ? UINT64_MAX : ((1ull << w) - 1ull);
        int64_t ub_orig = (dir1 == -1) ? b1 : b2;
        int64_t lb_orig = (dir1 == +1) ? b1 : b2;
        if (sig1) {
            if (ub_orig == smax || lb_orig == smin) return false;
            int64_t lo = ub_orig + 1, hi = lb_orig - 1;
            if (lo > hi) return false;
            uint64_t sp = (uint64_t)hi - (uint64_t)lo;
            *out_lo = cf_mask(lo, w); *out_span = (uint64_t)cf_mask((int64_t)sp, w);
            return true;
        } else {
            uint64_t uo = (uint64_t)cf_mask(ub_orig, w), lo_o = (uint64_t)cf_mask(lb_orig, w);
            if (uo == umax || lo_o == 0u) return false;
            uint64_t lo = uo + 1u, hi = lo_o - 1u;
            if (lo > hi) return false;
            *out_lo = (int64_t)lo; *out_span = hi - lo;
            return true;
        }
    } else {
        int64_t lo = (dir1 == +1) ? b1 : b2;
        int64_t hi = (dir1 == -1) ? b1 : b2;
        if (sig1) {
            if (lo > hi) return false;
            uint64_t sp = (uint64_t)hi - (uint64_t)lo;
            *out_lo = cf_mask(lo, w); *out_span = (uint64_t)cf_mask((int64_t)sp, w);
            return true;
        } else {
            uint64_t ulo = (uint64_t)cf_mask(lo, w), uhi = (uint64_t)cf_mask(hi, w);
            if (ulo > uhi) return false;
            *out_lo = (int64_t)ulo; *out_span = uhi - ulo;
            return true;
        }
    }
}

static MLIR_ValueHandle range_emit_check(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                         size_t *pos, MLIR_ValueHandle xv,
                                         int64_t lo, uint64_t span, bool is_or) {
    MLIR_TypeHandle xty = MLIR_GetValueType(ctx, xv);
    MLIR_ValueHandle shifted = xv;
    if (lo != 0) {
        MLIR_ValueHandle lov = cf_make_int_const(ctx, bk, (*pos)++, xty, lo);
        MLIR_ValueHandle sops[2] = { xv, lov };
        MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
        ssp.type = OP_TYPE_LLVM_SUB; ssp.operands = sops; ssp.n_operands = 2;
        ssp.result_types = &xty; ssp.n_results = 1;
        MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
        MLIR_InsertBlockOpAtIndex(ctx, bk, sop, (*pos)++);
        shifted = MLIR_GetOpResult(ctx, sop, 0);
    }
    MLIR_ValueHandle spv = cf_make_int_const(ctx, bk, (*pos)++, xty, (int64_t)span);
    MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
    MLIR_ValueHandle cops[2] = { shifted, spv };
    MLIR_NamedAttr pa = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, is_or ? 8 : 7, MLIR_CreateTypeInteger(ctx, 64, false)));
    MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
    csp.type = OP_TYPE_LLVM_ICMP; csp.operands = cops; csp.n_operands = 2;
    csp.result_types = &i1_ty; csp.n_results = 1;
    csp.attrs = &pa; csp.n_attrs = 1;
    MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
    MLIR_InsertBlockOpAtIndex(ctx, bk, cop, (*pos)++);
    return MLIR_GetOpResult(ctx, cop, 0);
}

// If-conversion: convert small 1-arm triangle diamonds (`if (c) x = pure(x);`)
// into branchless `llvm.select` (-> `cmov`), eliminating unpredictable branches
// (e.g. CoreMark's `crcu8` 50/50 CRC polynomial branch), and fold integer range
// checks (`x >= A && x <= B` / `x < A || x > B`) into single unsigned checks.
static void if_convert_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3) return;

    // Count predecessors of each block.
    size_t hcap = 16;
    while (hcap < nb * 2) hcap *= 2;
    uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
    int32_t   *hv = (int32_t   *)malloc(hcap * sizeof(int32_t));
    uint32_t  *pc = (uint32_t  *)calloc(nb, sizeof(uint32_t));
    if (!hk || !hv || !pc) { free(hk); free(hv); free(pc); return; }
    size_t hmask = hcap - 1;
    for (size_t b = 0; b < nb; b++) {
        uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
        size_t s = (k * 1099511628211ull) & hmask;
        while (hk[s]) s = (s + 1) & hmask;
        hk[s] = k; hv[s] = (int32_t)b;
    }
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
            size_t s = (sk * 1099511628211ull) & hmask;
            while (hk[s]) { if (hk[s] == sk) { pc[hv[s]]++; break; } s = (s + 1) & hmask; }
        }
    }

    // Pass 0: Fold 2-block integer range checks (`x >= A && x <= B` or `x < A || x > B`)
    // into a single unsigned check `(uint)(x - lo) <= span` (or `> span`).
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_COND_BR) continue;
        MLIR_OpHandle c1_op = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, term, 0));
        MLIR_ValueHandle x1; int dir1; bool sig1; int64_t b1; uint32_t w1;
        if (!range_parse_icmp(ctx, c1_op, &x1, &dir1, &sig1, &b1, &w1)) continue;
        MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, term, 0);
        MLIR_BlockHandle s1 = MLIR_GetOpSuccessor(ctx, term, 1);
        size_t nso0 = MLIR_GetOpNumSuccessorOperands(ctx, term, 0);
        size_t nso1 = MLIR_GetOpNumSuccessorOperands(ctx, term, 1);
        for (int arm = 0; arm < 2; arm++) {
            bool is_or = (arm == 1);
            MLIR_BlockHandle arm_blk = is_or ? s1 : s0;
            MLIR_BlockHandle alt_blk = is_or ? s0 : s1;
            size_t arm_nso = is_or ? nso1 : nso0;
            size_t alt_nso = is_or ? nso0 : nso1;
            if (arm_nso != 0 || arm_blk == bk || arm_blk == alt_blk) continue;
            if (MLIR_GetBlockNumArgs(ctx, arm_blk) != 0) continue;
            uintptr_t ak = (uintptr_t)arm_blk;
            size_t s = (ak * 1099511628211ull) & hmask;
            int32_t abi = -1;
            while (hk[s]) { if (hk[s] == ak) { abi = hv[s]; break; } s = (s + 1) & hmask; }
            if (abi <= 0 || pc[abi] != 1) continue;

            size_t ano = MLIR_GetBlockNumOps(ctx, arm_blk);
            if (ano < 2 || ano > 6) continue;
            MLIR_OpHandle aterm = MLIR_GetBlockOp(ctx, arm_blk, ano - 1);
            MLIR_OpType att = MLIR_GetOpType(ctx, aterm);

            MLIR_OpHandle c2_op = MLIR_INVALID_HANDLE;
            MLIR_OpHandle zext_op = MLIR_INVALID_HANDLE;
            bool arm_ok = true;
            for (size_t i = 0; i + 1 < ano; i++) {
                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, arm_blk, i);
                MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                if (at == OP_TYPE_LLVM_MLIR_CONSTANT || at == OP_TYPE_LLVM_MLIR_ZERO) continue;
                if (at == OP_TYPE_LLVM_ICMP && c2_op == MLIR_INVALID_HANDLE) { c2_op = aop; continue; }
                if ((at == OP_TYPE_LLVM_ZEXT || at == OP_TYPE_LLVM_SELECT) && zext_op == MLIR_INVALID_HANDLE) {
                    zext_op = aop; continue;
                }
                arm_ok = false; break;
            }
            if (!arm_ok || c2_op == MLIR_INVALID_HANDLE) continue;
            MLIR_ValueHandle x2; int dir2; bool sig2; int64_t b2; uint32_t w2;
            if (!range_parse_icmp(ctx, c2_op, &x2, &dir2, &sig2, &b2, &w2)) continue;
            if (x2 != x1 || w2 != w1) continue;
            int64_t lo = 0; uint64_t span = 0;
            if (!range_combine_bounds(dir1, sig1, b1, dir2, sig2, b2, w1, is_or, &lo, &span)) continue;

            // Form A: short-circuit value diamond -> `br ^alt_blk(zext(c2))` or `select(c2, 1, 0)`
            if (att == OP_TYPE_LLVM_BR && alt_nso == 1 &&
                MLIR_GetOpSuccessor(ctx, aterm, 0) == alt_blk &&
                MLIR_GetOpNumSuccessorOperands(ctx, aterm, 0) == 1 &&
                MLIR_GetBlockNumArgs(ctx, alt_blk) == 1) {
                int64_t sc = 0;
                if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, term, is_or ? 0 : 1, 0), &sc, NULL))
                    continue;
                if ((!is_or && sc != 0) || (is_or && sc != 1)) continue;
                MLIR_ValueHandle av = MLIR_GetOpSuccessorOperand(ctx, aterm, 0, 0);
                MLIR_ValueHandle c2_res = MLIR_GetOpResult(ctx, c2_op, 0);
                bool match_v = (av == c2_res && zext_op == MLIR_INVALID_HANDLE);
                if (!match_v && zext_op != MLIR_INVALID_HANDLE &&
                    MLIR_GetOpResult(ctx, zext_op, 0) == av &&
                    MLIR_GetOpOperand(ctx, zext_op, 0) == c2_res) {
                    if (MLIR_GetOpType(ctx, zext_op) == OP_TYPE_LLVM_ZEXT) {
                        match_v = true;
                    } else if (MLIR_GetOpType(ctx, zext_op) == OP_TYPE_LLVM_SELECT) {
                        int64_t vt = 0, vf = 0;
                        if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, zext_op, 1), &vt, NULL) && vt == 1 &&
                            cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, zext_op, 2), &vf, NULL) && vf == 0)
                            match_v = true;
                    }
                }
                if (!match_v) continue;

                size_t ins = no - 1;
                MLIR_ValueHandle rcond = range_emit_check(ctx, bk, &ins, x1, lo, span, is_or);
                MLIR_ValueHandle out_v = rcond;
                MLIR_TypeHandle mty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, alt_blk, 0));
                if (MLIR_GetTypeKind(ctx, mty) == MLIR_TYPE_KIND_INTEGER &&
                    MLIR_GetTypeWidth(ctx, mty) > 1) {
                    MLIR_OpSpec zsp; memset(&zsp, 0, sizeof(zsp));
                    zsp.type = OP_TYPE_LLVM_ZEXT; zsp.operands = &rcond; zsp.n_operands = 1;
                    zsp.result_types = &mty; zsp.n_results = 1;
                    MLIR_OpHandle zop = MLIR_CreateOpFromSpec(ctx, &zsp);
                    MLIR_InsertBlockOpAtIndex(ctx, bk, zop, ins++);
                    out_v = MLIR_GetOpResult(ctx, zop, 0);
                }
                uint32_t one = 1;
                MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                bsp.type = OP_TYPE_LLVM_BR; bsp.operands = &out_v; bsp.n_operands = 1;
                bsp.successors = &alt_blk; bsp.n_successors = 1;
                bsp.successor_operand_counts = &one;
                MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &bsp), ins);
                MLIR_DetachOp(ctx, term);
                pc[abi] = 0;
                break;
            }

            // Form B: short-circuit branch-to-T/F
            if (att == OP_TYPE_LLVM_COND_BR && zext_op == MLIR_INVALID_HANDLE &&
                MLIR_GetOpOperand(ctx, aterm, 0) == MLIR_GetOpResult(ctx, c2_op, 0)) {
                size_t shared_arm = is_or ? 0 : 1;
                if (MLIR_GetOpSuccessor(ctx, aterm, shared_arm) != alt_blk) continue;
                if (MLIR_GetOpNumSuccessorOperands(ctx, aterm, shared_arm) != alt_nso) continue;
                bool ops_eq = true;
                for (size_t k = 0; k < alt_nso; k++) {
                    if (MLIR_GetOpSuccessorOperand(ctx, aterm, shared_arm, k) !=
                        MLIR_GetOpSuccessorOperand(ctx, term, is_or ? 0 : 1, k)) {
                        ops_eq = false; break;
                    }
                }
                if (!ops_eq) continue;
                size_t an0 = MLIR_GetOpNumSuccessorOperands(ctx, aterm, 0);
                size_t an1 = MLIR_GetOpNumSuccessorOperands(ctx, aterm, 1);
                if (an0 + an1 > 64) continue;
                MLIR_ValueHandle cb_ops[65];
                size_t ins = no - 1;
                cb_ops[0] = range_emit_check(ctx, bk, &ins, x1, lo, span, is_or);
                size_t nf = 1;
                for (size_t k = 0; k < an0; k++) cb_ops[nf++] = MLIR_GetOpSuccessorOperand(ctx, aterm, 0, k);
                for (size_t k = 0; k < an1; k++) cb_ops[nf++] = MLIR_GetOpSuccessorOperand(ctx, aterm, 1, k);
                MLIR_BlockHandle succs[2] = { MLIR_GetOpSuccessor(ctx, aterm, 0), MLIR_GetOpSuccessor(ctx, aterm, 1) };
                uint32_t cnts[2] = { (uint32_t)an0, (uint32_t)an1 };
                MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                csp.type = OP_TYPE_LLVM_COND_BR; csp.operands = cb_ops; csp.n_operands = nf;
                csp.successors = succs; csp.n_successors = 2;
                csp.successor_operand_counts = cnts;
                MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &csp), ins);
                MLIR_DetachOp(ctx, term);
                pc[abi] = 0;
                break;
            }
        }
    }

    // Dual-range power-of-2 bit-fold:
    //   ((uint)(x - A) <= span) || ((uint)(x - B) <= span)  (or `> span && > span`)
    // when A ^ B = bit (single power of 2), (A & bit) == 0, (B & bit) == bit,
    // and ((A + span) & bit) == 0  (e.g. isalpha: 'A'..'Z' || 'a'..'z', isxdigit: 'A'..'F' || 'a'..'f')
    // => ((uint)((x | bit) - B) <= span)  (or `> span`).
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_COND_BR) continue;
        MLIR_OpHandle c1_op = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, term, 0));
        if (c1_op == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, c1_op) != OP_TYPE_LLVM_ICMP) continue;
        MLIR_AttributeHandle pa1 = MLIR_GetOpAttr(ctx, c1_op, MLIR_KEY_PREDICATE);
        int64_t p1 = pa1 ? MLIR_GetAttributeInteger(ctx, pa1) : -1;
        if (p1 != 7 /*ule*/ && p1 != 8 /*ugt*/) continue;
        bool is_or = (p1 == 7);
        int64_t sp1 = 0; uint32_t w1 = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, c1_op, 1), &sp1, &w1)) continue;
        if (w1 != 32 && w1 != 64) continue;
        uint64_t span1 = (uint64_t)cf_mask(sp1, w1);
        if (span1 == 0 || span1 >= (1ull << (w1 - 1))) continue;
        MLIR_OpHandle s1_op = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, c1_op, 0));
        if (s1_op == MLIR_INVALID_HANDLE) continue;
        MLIR_OpType s1t = MLIR_GetOpType(ctx, s1_op);
        if (s1t != OP_TYPE_LLVM_SUB && s1t != OP_TYPE_LLVM_ADD) continue;
        int64_t b1c = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, s1_op, 1), &b1c, NULL)) continue;
        MLIR_ValueHandle x1 = MLIR_GetOpOperand(ctx, s1_op, 0);
        uint64_t base1 = (uint64_t)cf_mask((s1t == OP_TYPE_LLVM_SUB) ? b1c : -b1c, w1);

        MLIR_BlockHandle arm_blk = MLIR_GetOpSuccessor(ctx, term, is_or ? 1 : 0);
        MLIR_BlockHandle alt_blk = MLIR_GetOpSuccessor(ctx, term, is_or ? 0 : 1);
        size_t arm_nso = MLIR_GetOpNumSuccessorOperands(ctx, term, is_or ? 1 : 0);
        size_t alt_nso = MLIR_GetOpNumSuccessorOperands(ctx, term, is_or ? 0 : 1);
        if (arm_nso != 0 || arm_blk == bk || arm_blk == alt_blk) continue;
        if (MLIR_GetBlockNumArgs(ctx, arm_blk) != 0) continue;
        uintptr_t ak = (uintptr_t)arm_blk;
        size_t s = (ak * 1099511628211ull) & hmask;
        int32_t abi = -1;
        while (hk[s]) { if (hk[s] == ak) { abi = hv[s]; break; } s = (s + 1) & hmask; }
        if (abi <= 0 || pc[abi] != 1) continue;

        size_t ano = MLIR_GetBlockNumOps(ctx, arm_blk);
        if (ano < 3 || ano > 8) continue;
        MLIR_OpHandle aterm = MLIR_GetBlockOp(ctx, arm_blk, ano - 1);
        MLIR_OpType att = MLIR_GetOpType(ctx, aterm);

        MLIR_OpHandle s2_op = MLIR_INVALID_HANDLE, c2_op = MLIR_INVALID_HANDLE, zext_op = MLIR_INVALID_HANDLE;
        bool arm_ok = true;
        for (size_t i = 0; i + 1 < ano; i++) {
            MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, arm_blk, i);
            MLIR_OpType at = MLIR_GetOpType(ctx, aop);
            if (at == OP_TYPE_LLVM_MLIR_CONSTANT || at == OP_TYPE_LLVM_MLIR_ZERO) continue;
            if ((at == OP_TYPE_LLVM_SUB || at == OP_TYPE_LLVM_ADD) && s2_op == MLIR_INVALID_HANDLE) { s2_op = aop; continue; }
            if (at == OP_TYPE_LLVM_ICMP && c2_op == MLIR_INVALID_HANDLE) { c2_op = aop; continue; }
            if ((at == OP_TYPE_LLVM_ZEXT || at == OP_TYPE_LLVM_SELECT) && zext_op == MLIR_INVALID_HANDLE) { zext_op = aop; continue; }
            arm_ok = false; break;
        }
        if (!arm_ok || s2_op == MLIR_INVALID_HANDLE || c2_op == MLIR_INVALID_HANDLE) continue;
        MLIR_AttributeHandle pa2 = MLIR_GetOpAttr(ctx, c2_op, MLIR_KEY_PREDICATE);
        int64_t p2 = pa2 ? MLIR_GetAttributeInteger(ctx, pa2) : -1;
        if (p2 != p1) continue;
        int64_t sp2 = 0; uint32_t w2 = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, c2_op, 1), &sp2, &w2)) continue;
        if (w2 != w1 || (uint64_t)cf_mask(sp2, w2) != span1) continue;
        if (MLIR_GetOpOperand(ctx, c2_op, 0) != MLIR_GetOpResult(ctx, s2_op, 0)) continue;
        if (MLIR_GetOpOperand(ctx, s2_op, 0) != x1) continue;
        int64_t b2c = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, s2_op, 1), &b2c, NULL)) continue;
        uint64_t base2 = (uint64_t)cf_mask((MLIR_GetOpType(ctx, s2_op) == OP_TYPE_LLVM_SUB) ? b2c : -b2c, w1);

        uint64_t lo = (base1 < base2) ? base1 : base2;
        uint64_t hi = (base1 < base2) ? base2 : base1;
        uint64_t bit = lo ^ hi;
        if (bit == 0 || (bit & (bit - 1)) != 0) continue;
        if ((lo & bit) != 0 || (hi & bit) != bit) continue;
        if (lo + span1 < lo || ((lo + span1) & bit) != 0) continue;

        // Form A: short-circuit value diamond -> `br ^alt_blk(zext/select(c2))`
        if (att == OP_TYPE_LLVM_BR && alt_nso == 1 &&
            MLIR_GetOpSuccessor(ctx, aterm, 0) == alt_blk &&
            MLIR_GetOpNumSuccessorOperands(ctx, aterm, 0) == 1 &&
            MLIR_GetBlockNumArgs(ctx, alt_blk) == 1) {
            int64_t sc = 0;
            if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, term, is_or ? 0 : 1, 0), &sc, NULL))
                continue;
            if ((!is_or && sc != 0) || (is_or && sc != 1)) continue;
            MLIR_ValueHandle av = MLIR_GetOpSuccessorOperand(ctx, aterm, 0, 0);
            MLIR_ValueHandle c2_res = MLIR_GetOpResult(ctx, c2_op, 0);
            bool match_v = (av == c2_res && zext_op == MLIR_INVALID_HANDLE);
            if (!match_v && zext_op != MLIR_INVALID_HANDLE &&
                MLIR_GetOpResult(ctx, zext_op, 0) == av &&
                MLIR_GetOpOperand(ctx, zext_op, 0) == c2_res) {
                if (MLIR_GetOpType(ctx, zext_op) == OP_TYPE_LLVM_ZEXT) match_v = true;
                else if (MLIR_GetOpType(ctx, zext_op) == OP_TYPE_LLVM_SELECT) {
                    int64_t vt = 0, vf = 0;
                    if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, zext_op, 1), &vt, NULL) && vt == 1 &&
                        cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, zext_op, 2), &vf, NULL) && vf == 0)
                        match_v = true;
                }
            }
            if (!match_v) continue;

            size_t ins = no - 1;
            MLIR_TypeHandle xty = MLIR_GetValueType(ctx, x1);
            MLIR_ValueHandle bv = cf_make_int_const(ctx, bk, ins++, xty, (int64_t)bit);
            MLIR_ValueHandle or_ops[2] = { x1, bv };
            MLIR_OpSpec osp; memset(&osp, 0, sizeof(osp));
            osp.type = OP_TYPE_LLVM_OR; osp.operands = or_ops; osp.n_operands = 2;
            osp.result_types = &xty; osp.n_results = 1;
            MLIR_OpHandle oop = MLIR_CreateOpFromSpec(ctx, &osp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, oop, ins++);
            MLIR_ValueHandle rcond = range_emit_check(ctx, bk, &ins, MLIR_GetOpResult(ctx, oop, 0), (int64_t)hi, span1, !is_or);
            MLIR_ValueHandle out_v = rcond;
            MLIR_TypeHandle mty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, alt_blk, 0));
            if (MLIR_GetTypeKind(ctx, mty) == MLIR_TYPE_KIND_INTEGER &&
                MLIR_GetTypeWidth(ctx, mty) > 1) {
                MLIR_OpSpec zsp; memset(&zsp, 0, sizeof(zsp));
                zsp.type = OP_TYPE_LLVM_ZEXT; zsp.operands = &rcond; zsp.n_operands = 1;
                zsp.result_types = &mty; zsp.n_results = 1;
                MLIR_OpHandle zop = MLIR_CreateOpFromSpec(ctx, &zsp);
                MLIR_InsertBlockOpAtIndex(ctx, bk, zop, ins++);
                out_v = MLIR_GetOpResult(ctx, zop, 0);
            }
            uint32_t one = 1;
            MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
            bsp.type = OP_TYPE_LLVM_BR; bsp.operands = &out_v; bsp.n_operands = 1;
            bsp.successors = &alt_blk; bsp.n_successors = 1;
            bsp.successor_operand_counts = &one;
            MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &bsp), ins);
            MLIR_DetachOp(ctx, term);
            pc[abi] = 0;
            continue;
        }

        // Form B: short-circuit branch-to-T/F
        if (att == OP_TYPE_LLVM_COND_BR && zext_op == MLIR_INVALID_HANDLE &&
            MLIR_GetOpOperand(ctx, aterm, 0) == MLIR_GetOpResult(ctx, c2_op, 0)) {
            size_t shared_arm = is_or ? 0 : 1;
            if (MLIR_GetOpSuccessor(ctx, aterm, shared_arm) != alt_blk) continue;
            if (MLIR_GetOpNumSuccessorOperands(ctx, aterm, shared_arm) != alt_nso) continue;
            bool ops_eq = true;
            for (size_t k = 0; k < alt_nso; k++) {
                if (MLIR_GetOpSuccessorOperand(ctx, aterm, shared_arm, k) !=
                    MLIR_GetOpSuccessorOperand(ctx, term, is_or ? 0 : 1, k)) {
                    ops_eq = false; break;
                }
            }
            if (!ops_eq) continue;
            size_t an0 = MLIR_GetOpNumSuccessorOperands(ctx, aterm, 0);
            size_t an1 = MLIR_GetOpNumSuccessorOperands(ctx, aterm, 1);
            if (an0 + an1 > 64) continue;
            MLIR_ValueHandle cb_ops[65];
            size_t ins = no - 1;
            MLIR_TypeHandle xty = MLIR_GetValueType(ctx, x1);
            MLIR_ValueHandle bv = cf_make_int_const(ctx, bk, ins++, xty, (int64_t)bit);
            MLIR_ValueHandle or_ops[2] = { x1, bv };
            MLIR_OpSpec osp; memset(&osp, 0, sizeof(osp));
            osp.type = OP_TYPE_LLVM_OR; osp.operands = or_ops; osp.n_operands = 2;
            osp.result_types = &xty; osp.n_results = 1;
            MLIR_OpHandle oop = MLIR_CreateOpFromSpec(ctx, &osp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, oop, ins++);
            cb_ops[0] = range_emit_check(ctx, bk, &ins, MLIR_GetOpResult(ctx, oop, 0), (int64_t)hi, span1, !is_or);
            size_t nf = 1;
            for (size_t k = 0; k < an0; k++) cb_ops[nf++] = MLIR_GetOpSuccessorOperand(ctx, aterm, 0, k);
            for (size_t k = 0; k < an1; k++) cb_ops[nf++] = MLIR_GetOpSuccessorOperand(ctx, aterm, 1, k);
            MLIR_BlockHandle succs[2] = { MLIR_GetOpSuccessor(ctx, aterm, 0), MLIR_GetOpSuccessor(ctx, aterm, 1) };
            uint32_t cnts[2] = { (uint32_t)an0, (uint32_t)an1 };
            MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
            csp.type = OP_TYPE_LLVM_COND_BR; csp.operands = cb_ops; csp.n_operands = nf;
            csp.successors = succs; csp.n_successors = 2;
            csp.successor_operand_counts = cnts;
            MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &csp), ins);
            MLIR_DetachOp(ctx, term);
            pc[abi] = 0;
        }
    }

    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_COND_BR) continue;
        MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, term, 0);
        MLIR_BlockHandle s1 = MLIR_GetOpSuccessor(ctx, term, 1);
        size_t nso0 = MLIR_GetOpNumSuccessorOperands(ctx, term, 0);
        size_t nso1 = MLIR_GetOpNumSuccessorOperands(ctx, term, 1);

        // Try both orientations: arm=0 is the single-pred small block, merge=s1 (or vice versa).
        for (int arm = 0; arm < 2; arm++) {
            MLIR_BlockHandle arm_blk = (arm == 0) ? s0 : s1;
            MLIR_BlockHandle mrg_blk = (arm == 0) ? s1 : s0;
            size_t arm_nso = (arm == 0) ? nso0 : nso1;
            size_t mrg_nso = (arm == 0) ? nso1 : nso0;
            if (arm_nso != 0 || mrg_nso != 1 || arm_blk == bk || arm_blk == mrg_blk) continue;
            if (MLIR_GetBlockNumArgs(ctx, arm_blk) != 0) continue;
            if (MLIR_GetBlockNumArgs(ctx, mrg_blk) != 1) continue;
            // Lookup arm_blk pred count
            uintptr_t ak = (uintptr_t)arm_blk;
            size_t s = (ak * 1099511628211ull) & hmask;
            int32_t abi = -1;
            while (hk[s]) { if (hk[s] == ak) { abi = hv[s]; break; } s = (s + 1) & hmask; }
            if (abi <= 0 || pc[abi] != 1) continue;

            size_t ano = MLIR_GetBlockNumOps(ctx, arm_blk);
            if (ano < 2 || ano > 8) continue;
            MLIR_OpHandle aterm = MLIR_GetBlockOp(ctx, arm_blk, ano - 1);
            if (MLIR_GetOpType(ctx, aterm) != OP_TYPE_LLVM_BR ||
                MLIR_GetOpSuccessor(ctx, aterm, 0) != mrg_blk ||
                MLIR_GetOpNumSuccessorOperands(ctx, aterm, 0) != 1)
                continue;
            // Only convert integer/pointer selects (avoid float select).
            MLIR_ValueHandle mrg_arg = MLIR_GetBlockArg(ctx, mrg_blk, 0);
            MLIR_TypeHandle mrg_ty = MLIR_GetValueType(ctx, mrg_arg);
            MLIR_TypeKind mk = MLIR_GetTypeKind(ctx, mrg_ty);
            if (mk != MLIR_TYPE_KIND_INTEGER && mk != MLIR_TYPE_KIND_LLVM_POINTER) continue;

            bool all_cheap = true;
            int n_real = 0;
            for (size_t i = 0; i + 1 < ano; i++) {
                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, arm_blk, i);
                if (!ifcvt_is_cheap_pure(ctx, aop)) { all_cheap = false; break; }
                MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                if (at != OP_TYPE_LLVM_MLIR_CONSTANT && at != OP_TYPE_LLVM_MLIR_ZERO &&
                    at != OP_TYPE_LLVM_MLIR_NULL)
                    n_real++;
            }
            if (!all_cheap || n_real == 0 || n_real > 3) continue;

            // Hoist arm_blk's ops into bk before term!
            size_t insert_pos = no - 1;
            for (size_t i = 0; i + 1 < ano; i++) {
                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, arm_blk, 0);
                MLIR_DetachOp(ctx, aop);
                MLIR_InsertBlockOpAtIndex(ctx, bk, aop, insert_pos++);
            }
            MLIR_ValueHandle cond    = MLIR_GetOpOperand(ctx, term, 0);
            MLIR_ValueHandle arm_val = MLIR_GetOpSuccessorOperand(ctx, aterm, 0, 0);
            MLIR_ValueHandle old_val = MLIR_GetOpSuccessorOperand(ctx, term, (size_t)(1 - arm), 0);
            MLIR_ValueHandle sel_ops[3];
            sel_ops[0] = cond;
            sel_ops[1] = (arm == 0) ? arm_val : old_val;
            sel_ops[2] = (arm == 0) ? old_val : arm_val;
            MLIR_OpSpec ssp;
            memset(&ssp, 0, sizeof(ssp));
            ssp.type = OP_TYPE_LLVM_SELECT;
            ssp.operands = sel_ops;
            ssp.n_operands = 3;
            ssp.result_types = &mrg_ty;
            ssp.n_results = 1;
            MLIR_OpHandle sel_op = MLIR_CreateOpFromSpec(ctx, &ssp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, sel_op, insert_pos++);

            MLIR_ValueHandle sel_res = MLIR_GetOpResult(ctx, sel_op, 0);
            uint32_t one = 1;
            MLIR_OpSpec bsp;
            memset(&bsp, 0, sizeof(bsp));
            bsp.type = OP_TYPE_LLVM_BR;
            bsp.operands = &sel_res;
            bsp.n_operands = 1;
            bsp.successors = &mrg_blk;
            bsp.n_successors = 1;
            bsp.successor_operand_counts = &one;
            MLIR_OpHandle new_br = MLIR_CreateOpFromSpec(ctx, &bsp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, new_br, insert_pos);
            MLIR_DetachOp(ctx, term);
            break;
        }

        // Also handle 2-arm symmetric diamonds (`if (c) { ... } else { ... }`)
        // merging into `mrg_blk` with 1 or 2 integer/pointer block args (e.g. crcu8!).
        if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, bk, MLIR_GetBlockNumOps(ctx, bk) - 1)) == OP_TYPE_LLVM_COND_BR &&
            nso0 == 0 && nso1 == 0 && s0 != bk && s1 != bk && s0 != s1 &&
            MLIR_GetBlockNumArgs(ctx, s0) == 0 && MLIR_GetBlockNumArgs(ctx, s1) == 0) {
            int32_t bi0 = -1, bi1 = -1;
            uintptr_t k0 = (uintptr_t)s0, k1 = (uintptr_t)s1;
            size_t st = (k0 * 1099511628211ull) & hmask;
            while (hk[st]) { if (hk[st] == k0) { bi0 = hv[st]; break; } st = (st + 1) & hmask; }
            st = (k1 * 1099511628211ull) & hmask;
            while (hk[st]) { if (hk[st] == k1) { bi1 = hv[st]; break; } st = (st + 1) & hmask; }
            if (bi0 > 0 && bi1 > 0 && pc[bi0] == 1 && pc[bi1] == 1) {
                size_t no0 = MLIR_GetBlockNumOps(ctx, s0), no1 = MLIR_GetBlockNumOps(ctx, s1);
                if (no0 >= 1 && no0 <= 8 && no1 >= 1 && no1 <= 8) {
                    MLIR_OpHandle t0 = MLIR_GetBlockOp(ctx, s0, no0 - 1);
                    MLIR_OpHandle t1 = MLIR_GetBlockOp(ctx, s1, no1 - 1);
                    if (MLIR_GetOpType(ctx, t0) == OP_TYPE_LLVM_BR &&
                        MLIR_GetOpType(ctx, t1) == OP_TYPE_LLVM_BR) {
                        MLIR_BlockHandle m0 = MLIR_GetOpSuccessor(ctx, t0, 0);
                        MLIR_BlockHandle m1 = MLIR_GetOpSuccessor(ctx, t1, 0);
                        size_t mn = MLIR_GetOpNumSuccessorOperands(ctx, t0, 0);
                        if (m0 == m1 && mn >= 1 && mn <= 2 &&
                            MLIR_GetOpNumSuccessorOperands(ctx, t1, 0) == mn &&
                            MLIR_GetBlockNumArgs(ctx, m0) == mn) {
                            bool ok_types = true;
                            for (size_t a = 0; a < mn; a++) {
                                MLIR_TypeKind mk = MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, m0, a)));
                                if (mk != MLIR_TYPE_KIND_INTEGER && mk != MLIR_TYPE_KIND_LLVM_POINTER) { ok_types = false; break; }
                            }
                            bool ok_ops = ok_types;
                            int n_real = 0;
                            for (size_t i = 0; i + 1 < no0 && ok_ops; i++) {
                                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s0, i);
                                if (!ifcvt_is_cheap_pure(ctx, aop)) { ok_ops = false; break; }
                                MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                                if (at != OP_TYPE_LLVM_MLIR_CONSTANT && at != OP_TYPE_LLVM_MLIR_ZERO && at != OP_TYPE_LLVM_MLIR_NULL) n_real++;
                            }
                            for (size_t i = 0; i + 1 < no1 && ok_ops; i++) {
                                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s1, i);
                                if (!ifcvt_is_cheap_pure(ctx, aop)) { ok_ops = false; break; }
                                MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                                if (at != OP_TYPE_LLVM_MLIR_CONSTANT && at != OP_TYPE_LLVM_MLIR_ZERO && at != OP_TYPE_LLVM_MLIR_NULL) n_real++;
                            }
                            if (ok_ops && n_real <= 5) {
                                size_t insert_pos = MLIR_GetBlockNumOps(ctx, bk) - 1;
                                for (size_t i = 0; i + 1 < no0; i++) {
                                    MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s0, 0);
                                    MLIR_DetachOp(ctx, aop);
                                    MLIR_InsertBlockOpAtIndex(ctx, bk, aop, insert_pos++);
                                }
                                for (size_t i = 0; i + 1 < no1; i++) {
                                    MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s1, 0);
                                    MLIR_DetachOp(ctx, aop);
                                    MLIR_InsertBlockOpAtIndex(ctx, bk, aop, insert_pos++);
                                }
                                MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, term, 0);
                                MLIR_ValueHandle br_args[2];
                                for (size_t a = 0; a < mn; a++) {
                                    MLIR_ValueHandle v0 = MLIR_GetOpSuccessorOperand(ctx, t0, 0, a);
                                    MLIR_ValueHandle v1 = MLIR_GetOpSuccessorOperand(ctx, t1, 0, a);
                                    if (v0 == v1) {
                                        br_args[a] = v0;
                                    } else {
                                        MLIR_TypeHandle rty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, m0, a));
                                        MLIR_ValueHandle sops[3] = { cond, v0, v1 };
                                        MLIR_OpSpec ssp;
                                        memset(&ssp, 0, sizeof(ssp));
                                        ssp.type = OP_TYPE_LLVM_SELECT;
                                        ssp.operands = sops;
                                        ssp.n_operands = 3;
                                        ssp.result_types = &rty;
                                        ssp.n_results = 1;
                                        MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, sop, insert_pos++);
                                        br_args[a] = MLIR_GetOpResult(ctx, sop, 0);
                                    }
                                }
                                uint32_t mn32 = (uint32_t)mn;
                                MLIR_OpSpec bsp;
                                memset(&bsp, 0, sizeof(bsp));
                                bsp.type = OP_TYPE_LLVM_BR;
                                bsp.operands = br_args;
                                bsp.n_operands = mn;
                                bsp.successors = &m0;
                                bsp.n_successors = 1;
                                bsp.successor_operand_counts = &mn32;
                                MLIR_OpHandle new_br = MLIR_CreateOpFromSpec(ctx, &bsp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, new_br, insert_pos);
                                MLIR_DetachOp(ctx, term);
                            }
                        }
                    }
                }
            }
        }
    }
    free(hk); free(hv); free(pc);
}

// Unwrap redundant `icmp ne(select(c1, 1, 0), 0)` / `icmp ne(zext(c1:i1), 0)` -> `c1`.
// emit.c wraps C comparisons in select(1,0) for int-typed expressions; unwrapping
// them lets if-conversion and select lowering use `c1` directly without extra cmovs.
static void unwrap_bool_selects_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_ICMP) continue;
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
            if (!pa || MLIR_GetAttributeInteger(ctx, pa) != 1) continue; // ne
            MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
            MLIR_OpHandle d1 = MLIR_GetValueDefiningOp(ctx, a1);
            if (d1 == MLIR_INVALID_HANDLE) continue;
            MLIR_OpType dt1 = MLIR_GetOpType(ctx, d1);
            int64_t c1_val = -1;
            if (dt1 == OP_TYPE_LLVM_MLIR_ZERO) c1_val = 0;
            else if (dt1 == OP_TYPE_LLVM_MLIR_CONSTANT) {
                MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, d1, MLIR_KEY_VALUE);
                if (va != MLIR_INVALID_HANDLE) c1_val = MLIR_GetAttributeInteger(ctx, va);
            }
            if (c1_val != 0) continue;
            MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
            MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, a0);
            if (d0 == MLIR_INVALID_HANDLE) continue;
            MLIR_OpType dt0 = MLIR_GetOpType(ctx, d0);
            MLIR_ValueHandle inner = MLIR_INVALID_HANDLE;
            if (dt0 == OP_TYPE_LLVM_SELECT) {
                MLIR_ValueHandle st = MLIR_GetOpOperand(ctx, d0, 1);
                MLIR_ValueHandle sf = MLIR_GetOpOperand(ctx, d0, 2);
                MLIR_OpHandle dst = MLIR_GetValueDefiningOp(ctx, st);
                MLIR_OpHandle dsf = MLIR_GetValueDefiningOp(ctx, sf);
                if (dst != MLIR_INVALID_HANDLE && dsf != MLIR_INVALID_HANDLE &&
                    MLIR_GetOpType(ctx, dst) == OP_TYPE_LLVM_MLIR_CONSTANT &&
                    (MLIR_GetOpType(ctx, dsf) == OP_TYPE_LLVM_MLIR_CONSTANT ||
                     MLIR_GetOpType(ctx, dsf) == OP_TYPE_LLVM_MLIR_ZERO)) {
                    MLIR_AttributeHandle vat = MLIR_GetOpAttr(ctx, dst, MLIR_KEY_VALUE);
                    int64_t vt = vat ? MLIR_GetAttributeInteger(ctx, vat) : -1;
                    int64_t vf = 0;
                    if (MLIR_GetOpType(ctx, dsf) == OP_TYPE_LLVM_MLIR_CONSTANT) {
                        MLIR_AttributeHandle vaf = MLIR_GetOpAttr(ctx, dsf, MLIR_KEY_VALUE);
                        vf = vaf ? MLIR_GetAttributeInteger(ctx, vaf) : -1;
                    }
                    if (vt == 1 && vf == 0) inner = MLIR_GetOpOperand(ctx, d0, 0);
                }
            } else if (dt0 == OP_TYPE_LLVM_ZEXT) {
                MLIR_ValueHandle z0 = MLIR_GetOpOperand(ctx, d0, 0);
                MLIR_TypeHandle zt = MLIR_GetValueType(ctx, z0);
                if (MLIR_GetTypeKind(ctx, zt) == MLIR_TYPE_KIND_INTEGER &&
                    MLIR_GetTypeWidth(ctx, zt) == 1)
                    inner = z0;
            }
            if (inner != MLIR_INVALID_HANDLE) {
                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, op, 0), inner);
            }
        }
    }
}

void mlir_llvm_simplify_cfg(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_SIMPLIFY_CFG")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        unwrap_bool_selects_func(ctx, fn);
        if_convert_func(ctx, fn);
        unwrap_bool_selects_func(ctx, fn);
        simplify_cfg_func(ctx, fn);
    }
}

// ---------------------------------------------------------------------------
// Constant folding, algebraic identities, and constant-branch folding.
// ---------------------------------------------------------------------------
static bool cf_get_int_const(MLIR_Context *ctx, MLIR_ValueHandle v, int64_t *out, uint32_t *out_w) {
    MLIR_TypeHandle ty = MLIR_GetValueType(ctx, v);
    if (MLIR_GetTypeKind(ctx, ty) != MLIR_TYPE_KIND_INTEGER) return false;
    uint32_t w = MLIR_GetTypeWidth(ctx, ty);
    if (w == 0 || w > 64) return false;
    MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, v);
    if (def == MLIR_INVALID_HANDLE) return false;
    MLIR_OpType dt = MLIR_GetOpType(ctx, def);
    int64_t val = 0;
    if (dt == OP_TYPE_LLVM_MLIR_ZERO) {
        val = 0;
    } else if (dt == OP_TYPE_LLVM_MLIR_CONSTANT) {
        MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, def, MLIR_KEY_VALUE);
        if (va == MLIR_INVALID_HANDLE) return false;
        val = MLIR_GetAttributeInteger(ctx, va);
    } else {
        return false;
    }
    if (w < 64) val = (int64_t)((uint64_t)val & ((1ull << w) - 1ull));
    *out = val;
    if (out_w) *out_w = w;
    return true;
}

static inline int64_t cf_sext(int64_t v, uint32_t w) {
    if (w >= 64) return v;
    uint64_t mask = (1ull << w) - 1ull;
    uint64_t sign = 1ull << (w - 1);
    return (int64_t)((((uint64_t)v & mask) ^ sign) - sign);
}

static inline int64_t cf_mask(int64_t v, uint32_t w) {
    if (w >= 64) return v;
    return (int64_t)((uint64_t)v & ((1ull << w) - 1ull));
}

static MLIR_ValueHandle cf_make_int_const(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                          size_t idx, MLIR_TypeHandle ty, int64_t val) {
    MLIR_NamedAttr attr = MLIR_Named(MLIR_KEY_VALUE, MLIR_CreateAttributeInteger(ctx, val, ty));
    MLIR_OpSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.type = OP_TYPE_LLVM_MLIR_CONSTANT;
    sp.result_types = &ty;
    sp.n_results = 1;
    sp.attrs = &attr;
    sp.n_attrs = 1;
    MLIR_OpHandle c = MLIR_CreateOpFromSpec(ctx, &sp);
    MLIR_InsertBlockOpAtIndex(ctx, bk, c, idx);
    return MLIR_GetOpResult(ctx, c, 0);
}

static MLIR_ValueHandle cf_unwrap_bool_i1(MLIR_Context *ctx, MLIR_ValueHandle v) {
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) return MLIR_INVALID_HANDLE;
    MLIR_OpType dt = MLIR_GetOpType(ctx, d);
    if (dt == OP_TYPE_LLVM_ZEXT) {
        MLIR_ValueHandle bv = MLIR_GetOpOperand(ctx, d, 0);
        MLIR_TypeHandle bty = MLIR_GetValueType(ctx, bv);
        if (MLIR_GetTypeKind(ctx, bty) == MLIR_TYPE_KIND_INTEGER &&
            MLIR_GetTypeWidth(ctx, bty) == 1)
            return bv;
    } else if (dt == OP_TYPE_LLVM_SELECT && MLIR_GetOpNumOperands(ctx, d) == 3) {
        int64_t vt = 0, vf = 0;
        if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d, 1), &vt, NULL) && vt == 1 &&
            cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d, 2), &vf, NULL) && vf == 0) {
            MLIR_ValueHandle bv = MLIR_GetOpOperand(ctx, d, 0);
            MLIR_TypeHandle bty = MLIR_GetValueType(ctx, bv);
            if (MLIR_GetTypeKind(ctx, bty) == MLIR_TYPE_KIND_INTEGER &&
                MLIR_GetTypeWidth(ctx, bty) == 1)
                return bv;
        }
    }
    return MLIR_INVALID_HANDLE;
}

// Upper bound on bits that may be 1 in `v` (memoized per-pass so deep unrolled
// chains like CoreMark's 16-bit crcu16 resolve in O(N) time with no depth cliff).
#define CF_KM_SZ 512u
static MLIR_ValueHandle g_cf_km_k[CF_KM_SZ];
static uint64_t         g_cf_km_v[CF_KM_SZ];
static uint32_t         g_cf_km_gen[CF_KM_SZ];
static uint32_t         g_cf_km_cur_gen = 1;

static uint64_t cf_known_mask(MLIR_Context *ctx, MLIR_ValueHandle v, uint32_t rw, int depth) {
    uint64_t all = (rw >= 64) ? ~(uint64_t)0 : ((1ull << rw) - 1ull);
    int64_t c = 0;
    if (cf_get_int_const(ctx, v, &c, NULL)) return (uint64_t)cf_mask(c, rw);
    if (depth <= 0) return all;
    size_t slot = (((uintptr_t)v * 11400714819323198485ull) >> 55) & (CF_KM_SZ - 1u);
    if (g_cf_km_gen[slot] == g_cf_km_cur_gen && g_cf_km_k[slot] == v)
        return g_cf_km_v[slot] & all;
    // Mark in-progress as `all` to guard against any cycle in CFG.
    g_cf_km_gen[slot] = g_cf_km_cur_gen;
    g_cf_km_k[slot] = v;
    g_cf_km_v[slot] = all;
    uint64_t res = all;
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d != MLIR_INVALID_HANDLE) {
        MLIR_OpType dt = MLIR_GetOpType(ctx, d);
        if (dt == OP_TYPE_LLVM_ZEXT) {
            MLIR_TypeHandle sty = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, d, 0));
            if (MLIR_GetTypeKind(ctx, sty) == MLIR_TYPE_KIND_INTEGER) {
                uint32_t sw = MLIR_GetTypeWidth(ctx, sty);
                if (sw > 0 && sw < rw) res = (1ull << sw) - 1ull;
            }
        } else if (dt == OP_TYPE_LLVM_AND && MLIR_GetOpNumOperands(ctx, d) == 2) {
            res = cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 0), rw, depth - 1) &
                  cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 1), rw, depth - 1);
        } else if ((dt == OP_TYPE_LLVM_OR || dt == OP_TYPE_LLVM_XOR) && MLIR_GetOpNumOperands(ctx, d) == 2) {
            res = cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 0), rw, depth - 1) |
                  cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 1), rw, depth - 1);
        } else if (dt == OP_TYPE_LLVM_LSHR && MLIR_GetOpNumOperands(ctx, d) == 2) {
            int64_t sh = 0;
            if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d, 1), &sh, NULL) && sh >= 0 && (uint32_t)sh < rw)
                res = cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 0), rw, depth - 1) >> (uint32_t)sh;
        } else if (dt == OP_TYPE_LLVM_ASHR && MLIR_GetOpNumOperands(ctx, d) == 2) {
            int64_t sh = 0;
            if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d, 1), &sh, NULL) && sh >= 0 && (uint32_t)sh < rw) {
                uint64_t m0 = cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 0), rw, depth - 1);
                if ((m0 & (1ull << (rw - 1))) == 0) res = m0 >> (uint32_t)sh;
            }
        } else if (dt == OP_TYPE_LLVM_SELECT && MLIR_GetOpNumOperands(ctx, d) == 3) {
            res = cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 1), rw, depth - 1) |
                  cf_known_mask(ctx, MLIR_GetOpOperand(ctx, d, 2), rw, depth - 1);
        }
    }
    g_cf_km_gen[slot] = g_cf_km_cur_gen;
    g_cf_km_k[slot] = v;
    g_cf_km_v[slot] = res;
    return res & all;
}

static void constfold_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (int round = 0; round < 4; round++) {
        bool changed = false;
        g_cf_km_cur_gen++;
        if (g_cf_km_cur_gen == 0) { memset(g_cf_km_gen, 0, sizeof(g_cf_km_gen)); g_cf_km_cur_gen = 1; }
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t i = 0;
            while (i < MLIR_GetBlockNumOps(ctx, bk)) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);

                // Constant-condition branch folding: cond_br(const) -> br
                if (ot == OP_TYPE_LLVM_COND_BR) {
                    int64_t cc = 0;
                    if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, op, 0), &cc, NULL)) {
                        size_t arm = (cc != 0) ? 0 : 1;
                        MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, op, arm);
                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, arm);
                        if (nso <= 64) {
                            MLIR_ValueHandle sops[64];
                            for (size_t k = 0; k < nso; k++)
                                sops[k] = MLIR_GetOpSuccessorOperand(ctx, op, arm, k);
                            uint32_t nso32 = (uint32_t)nso;
                            MLIR_OpSpec bsp;
                            memset(&bsp, 0, sizeof(bsp));
                            bsp.type = OP_TYPE_LLVM_BR;
                            bsp.operands = sops;
                            bsp.n_operands = nso;
                            bsp.successors = &tgt;
                            bsp.n_successors = 1;
                            bsp.successor_operand_counts = &nso32;
                            MLIR_OpHandle nbr = MLIR_CreateOpFromSpec(ctx, &bsp);
                            MLIR_InsertBlockOpAtIndex(ctx, bk, nbr, i);
                            MLIR_DetachOp(ctx, op);
                            changed = true;
                            continue;
                        }
                    }
                    i++;
                    continue;
                }

                if (MLIR_GetOpNumResults(ctx, op) != 1) { i++; continue; }
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                MLIR_TypeHandle rty = MLIR_GetValueType(ctx, res);
                MLIR_TypeKind rk = MLIR_GetTypeKind(ctx, rty);

                // Casts of integer constants: sext / zext / trunc / sitofp / uitofp
                if (ot == OP_TYPE_LLVM_SEXT || ot == OP_TYPE_LLVM_ZEXT || ot == OP_TYPE_LLVM_TRUNC) {
                    int64_t c0 = 0; uint32_t sw = 0;
                    MLIR_ValueHandle src = MLIR_GetOpOperand(ctx, op, 0);
                    if (rk == MLIR_TYPE_KIND_INTEGER &&
                        cf_get_int_const(ctx, src, &c0, &sw)) {
                        uint32_t rw = MLIR_GetTypeWidth(ctx, rty);
                        int64_t rv = (ot == OP_TYPE_LLVM_SEXT) ? cf_mask(cf_sext(c0, sw), rw)
                                                               : cf_mask(c0, rw);
                        MLIR_ValueHandle nv = cf_make_int_const(ctx, bk, i, rty, rv);
                        MLIR_ReplaceAllUsesOfValue(ctx, res, nv);
                        MLIR_DetachOp(ctx, op);
                        changed = true;
                        continue;
                    }
                    // sext/zext (bool -> iN) -> zext (i1 -> iM)
                    if ((ot == OP_TYPE_LLVM_SEXT || ot == OP_TYPE_LLVM_ZEXT) &&
                        rk == MLIR_TYPE_KIND_INTEGER) {
                        MLIR_ValueHandle b1 = cf_unwrap_bool_i1(ctx, src);
                        if (b1 != MLIR_INVALID_HANDLE) {
                            MLIR_OpSpec sp;
                            memset(&sp, 0, sizeof(sp));
                            sp.type = OP_TYPE_LLVM_ZEXT;
                            sp.operands = &b1;
                            sp.n_operands = 1;
                            sp.result_types = &rty;
                            sp.n_results = 1;
                            MLIR_OpHandle nz = MLIR_CreateOpFromSpec(ctx, &sp);
                            MLIR_InsertBlockOpAtIndex(ctx, bk, nz, i);
                            MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, nz, 0));
                            MLIR_DetachOp(ctx, op);
                            changed = true;
                            continue;
                        }
                    }
                    i++; continue;
                }
                if (ot == OP_TYPE_LLVM_SITOFP || ot == OP_TYPE_LLVM_UITOFP) {
                    int64_t c0 = 0; uint32_t sw = 0;
                    if (rk == MLIR_TYPE_KIND_FLOAT &&
                        cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, op, 0), &c0, &sw)) {
                        double dv = (ot == OP_TYPE_LLVM_SITOFP)
                            ? (double)cf_sext(c0, sw)
                            : (double)(uint64_t)cf_mask(c0, sw);
                        MLIR_NamedAttr attr = MLIR_Named(MLIR_KEY_VALUE, MLIR_CreateAttributeFloat(ctx, dv, rty));
                        MLIR_OpSpec sp;
                        memset(&sp, 0, sizeof(sp));
                        sp.type = OP_TYPE_LLVM_MLIR_CONSTANT;
                        sp.result_types = &rty;
                        sp.n_results = 1;
                        sp.attrs = &attr;
                        sp.n_attrs = 1;
                        MLIR_OpHandle c = MLIR_CreateOpFromSpec(ctx, &sp);
                        MLIR_InsertBlockOpAtIndex(ctx, bk, c, i);
                        MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, c, 0));
                        MLIR_DetachOp(ctx, op);
                        changed = true;
                        continue;
                    }
                    i++; continue;
                }
                if (ot == OP_TYPE_LLVM_FNEG && rk == MLIR_TYPE_KIND_FLOAT &&
                    MLIR_GetOpNumOperands(ctx, op) == 1) {
                    MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
                    if (def != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, def) == OP_TYPE_LLVM_MLIR_CONSTANT) {
                        MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, def, MLIR_KEY_VALUE);
                        if (va != MLIR_INVALID_HANDLE) {
                            double dv = -MLIR_GetAttributeFloat(ctx, va);
                            MLIR_NamedAttr attr = MLIR_Named(MLIR_KEY_VALUE, MLIR_CreateAttributeFloat(ctx, dv, rty));
                            MLIR_OpSpec sp;
                            memset(&sp, 0, sizeof(sp));
                            sp.type = OP_TYPE_LLVM_MLIR_CONSTANT;
                            sp.result_types = &rty;
                            sp.n_results = 1;
                            sp.attrs = &attr;
                            sp.n_attrs = 1;
                            MLIR_OpHandle c = MLIR_CreateOpFromSpec(ctx, &sp);
                            MLIR_InsertBlockOpAtIndex(ctx, bk, c, i);
                            MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, c, 0));
                            MLIR_DetachOp(ctx, op);
                            changed = true;
                            continue;
                        }
                    }
                    i++; continue;
                }

                // Post-increment `gep(p, const) ; load(p)` -> `load(p) ; gep(p, const)`
                // so `p` dies at the gep and can coalesce with `p_next` (e.g. `*(pc++)`).
                if (ot == OP_TYPE_LLVM_GEP && i + 1 < MLIR_GetBlockNumOps(ctx, bk)) {
                    MLIR_OpHandle nxt = MLIR_GetBlockOp(ctx, bk, i + 1);
                    if (MLIR_GetOpType(ctx, nxt) == OP_TYPE_LLVM_LOAD &&
                        MLIR_GetOpOperand(ctx, nxt, 0) == MLIR_GetOpOperand(ctx, op, 0)) {
                        MLIR_DetachOp(ctx, nxt);
                        MLIR_InsertBlockOpAtIndex(ctx, bk, nxt, i);
                        i += 2;
                        continue;
                    }
                }

                // GEP `trunc i64 X to i32` -> `i64 X` when X is a non-negative i64
                // loop IV bounded by `<= INT32_MAX` (e.g. sieve inner loop).
                if (ot == OP_TYPE_LLVM_GEP && MLIR_GetOpNumOperands(ctx, op) == 2) {
                    MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, op, 1);
                    MLIR_OpHandle tr = MLIR_GetValueDefiningOp(ctx, iv);
                    if (tr != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, tr) == OP_TYPE_LLVM_TRUNC &&
                        MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, iv)) == MLIR_TYPE_KIND_INTEGER &&
                        MLIR_GetTypeWidth(ctx, MLIR_GetValueType(ctx, iv)) == 32) {
                        MLIR_ValueHandle xv = MLIR_GetOpOperand(ctx, tr, 0);
                        MLIR_TypeHandle xty = MLIR_GetValueType(ctx, xv);
                        if (MLIR_GetTypeKind(ctx, xty) == MLIR_TYPE_KIND_INTEGER &&
                            MLIR_GetTypeWidth(ctx, xty) == 64 &&
                            MLIR_GetValueDefiningOp(ctx, xv) == MLIR_INVALID_HANDLE) {
                            // Verify `xv` is a block arg of a single-predecessor header `hdr`
                            // that branches to `bk` on `icmp sle/slt xv, C` (0 <= C <= INT32_MAX)
                            // with non-negative init and non-negative step.
                            for (size_t hb = 0; hb < nb; hb++) {
                                MLIR_BlockHandle hbk = MLIR_GetRegionBlock(ctx, reg, hb);
                                size_t hna = MLIR_GetBlockNumArgs(ctx, hbk);
                                int arg_k = -1;
                                for (size_t a = 0; a < hna; a++)
                                    if (MLIR_GetBlockArg(ctx, hbk, a) == xv) { arg_k = (int)a; break; }
                                if (arg_k < 0) continue;
                                size_t hno = MLIR_GetBlockNumOps(ctx, hbk);
                                if (hno < 2) break;
                                MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hbk, hno - 1);
                                if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR ||
                                    MLIR_GetOpSuccessor(ctx, hterm, 0) != bk) break;
                                MLIR_OpHandle hicmp = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, hterm, 0));
                                if (hicmp == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, hicmp) != OP_TYPE_LLVM_ICMP) break;
                                MLIR_AttributeHandle hpa = MLIR_GetOpAttr(ctx, hicmp, MLIR_KEY_PREDICATE);
                                int64_t hpred = hpa ? MLIR_GetAttributeInteger(ctx, hpa) : -1;
                                int64_t lim = 0;
                                if ((hpred != 2 && hpred != 3) ||
                                    MLIR_GetOpOperand(ctx, hicmp, 0) != xv ||
                                    !cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, hicmp, 1), &lim, NULL) ||
                                    lim < 0 || lim > 0x7fffffffll) break;
                                // Check all incoming values to (hbk, arg_k) are non-negative or `add(xv, nonneg)`.
                                bool all_ok = true;
                                for (size_t pb = 0; pb < nb && all_ok; pb++) {
                                    MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, reg, pb);
                                    size_t pno = MLIR_GetBlockNumOps(ctx, pbk);
                                    if (pno == 0) continue;
                                    MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, pbk, pno - 1);
                                    size_t pns = MLIR_GetOpNumSuccessors(ctx, pterm);
                                    for (size_t ps = 0; ps < pns && all_ok; ps++) {
                                        if (MLIR_GetOpSuccessor(ctx, pterm, ps) != hbk) continue;
                                        if ((size_t)arg_k >= MLIR_GetOpNumSuccessorOperands(ctx, pterm, ps)) { all_ok = false; break; }
                                        MLIR_ValueHandle inc = MLIR_GetOpSuccessorOperand(ctx, pterm, ps, (size_t)arg_k);
                                        int64_t ic = 0;
                                        if (cf_get_int_const(ctx, inc, &ic, NULL)) {
                                            if (ic < 0 || ic > 0x7fffffffll) all_ok = false;
                                            continue;
                                        }
                                        MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, inc);
                                        if (id == MLIR_INVALID_HANDLE) { all_ok = false; break; }
                                        MLIR_OpType idt = MLIR_GetOpType(ctx, id);
                                        if (idt == OP_TYPE_LLVM_MUL &&
                                            MLIR_GetOpOperand(ctx, id, 0) == MLIR_GetOpOperand(ctx, id, 1)) {
                                            // x*x >= 0 (provided no i64 overflow; sext(i32)^2 <= 2^62,
                                            // or widened i64 loop IV).
                                            MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 0));
                                            if (sd != MLIR_INVALID_HANDLE &&
                                                (MLIR_GetOpType(ctx, sd) != OP_TYPE_LLVM_SEXT ||
                                                 MLIR_GetTypeWidth(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, sd, 0))) > 32))
                                                all_ok = false;
                                        } else if (idt == OP_TYPE_LLVM_ADD && MLIR_GetOpOperand(ctx, id, 0) == xv) {
                                            MLIR_ValueHandle step = MLIR_GetOpOperand(ctx, id, 1);
                                            int64_t sc = 0;
                                            if (cf_get_int_const(ctx, step, &sc, NULL)) {
                                                if (sc < 0 || sc > 0x7fffffffll) all_ok = false;
                                            } else {
                                                MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, step);
                                                if (sd != MLIR_INVALID_HANDLE &&
                                                    (MLIR_GetOpType(ctx, sd) != OP_TYPE_LLVM_SEXT ||
                                                     MLIR_GetTypeWidth(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, sd, 0))) > 32))
                                                    all_ok = false;
                                            }
                                        } else {
                                            all_ok = false;
                                        }
                                    }
                                }
                                if (all_ok) {
                                    MLIR_SetOpOperand(ctx, op, 1, xv);
                                    changed = true;
                                }
                                break;
                            }
                        }
                    }
                }

                // Select folding
                if (ot == OP_TYPE_LLVM_SELECT) {
                    MLIR_ValueHandle vc = MLIR_GetOpOperand(ctx, op, 0);
                    MLIR_ValueHandle vt = MLIR_GetOpOperand(ctx, op, 1);
                    MLIR_ValueHandle vf = MLIR_GetOpOperand(ctx, op, 2);
                    int64_t cc = 0;
                    if (vt == vf) {
                        MLIR_ReplaceAllUsesOfValue(ctx, res, vt);
                        MLIR_DetachOp(ctx, op);
                        changed = true; continue;
                    }
                    if (cf_get_int_const(ctx, vc, &cc, NULL)) {
                        MLIR_ReplaceAllUsesOfValue(ctx, res, cc != 0 ? vt : vf);
                        MLIR_DetachOp(ctx, op);
                        changed = true; continue;
                    }
                    // Fold `select(c, add(x, 1), x)` -> `add(x, zext(c))` and
                    // `select(c, x, add(x, 1))` -> `add(x, zext(xor(c, 1)))`
                    // (eliminates 3-cycle lea+test+cmov dependency chain -> 1-cycle add).
                    if (rk == MLIR_TYPE_KIND_INTEGER && MLIR_GetTypeWidth(ctx, rty) >= 16) {
                        bool sel_folded = false;
                        for (int side = 0; side < 2 && !sel_folded; side++) {
                            MLIR_ValueHandle v_inc = side == 0 ? vt : vf;
                            MLIR_ValueHandle v_base = side == 0 ? vf : vt;
                            MLIR_OpHandle dop = MLIR_GetValueDefiningOp(ctx, v_inc);
                            int64_t one_c = 0;
                            if (dop != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, dop) == OP_TYPE_LLVM_ADD &&
                                MLIR_GetOpOperand(ctx, dop, 0) == v_base &&
                                cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, dop, 1), &one_c, NULL) &&
                                one_c == 1) {
                                size_t ins = i;
                                MLIR_ValueHandle bit = vc;
                                if (side == 1) {
                                    // Invert i1 condition (prefer inverting defining icmp predicate directly).
                                    MLIR_OpHandle cd = MLIR_GetValueDefiningOp(ctx, vc);
                                    bool inv_done = false;
                                    if (cd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, cd) == OP_TYPE_LLVM_ICMP) {
                                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, cd, MLIR_KEY_PREDICATE);
                                        int64_t pr = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
                                        static const int64_t inv_p[10] = { 1, 0, 5, 4, 3, 2, 9, 8, 7, 6 };
                                        if (pr >= 0 && pr <= 9) {
                                            MLIR_ValueHandle iops[2] = { MLIR_GetOpOperand(ctx, cd, 0), MLIR_GetOpOperand(ctx, cd, 1) };
                                            MLIR_TypeHandle i1t = MLIR_GetValueType(ctx, vc);
                                            MLIR_NamedAttr ia = MLIR_Named(MLIR_KEY_PREDICATE,
                                                MLIR_CreateAttributeInteger(ctx, inv_p[pr], MLIR_CreateTypeInteger(ctx, 64, false)));
                                            MLIR_OpSpec isp; memset(&isp, 0, sizeof(isp));
                                            isp.type = OP_TYPE_LLVM_ICMP;
                                            isp.operands = iops; isp.n_operands = 2;
                                            isp.result_types = &i1t; isp.n_results = 1;
                                            isp.attrs = &ia; isp.n_attrs = 1;
                                            MLIR_OpHandle nic = MLIR_CreateOpFromSpec(ctx, &isp);
                                            MLIR_InsertBlockOpAtIndex(ctx, bk, nic, ins++);
                                            bit = MLIR_GetOpResult(ctx, nic, 0);
                                            inv_done = true;
                                        }
                                    }
                                    if (!inv_done) {
                                        MLIR_TypeHandle i1t = MLIR_GetValueType(ctx, vc);
                                        MLIR_ValueHandle c1 = cf_make_int_const(ctx, bk, ins++, i1t, 1);
                                        MLIR_ValueHandle xops[2] = { vc, c1 };
                                        MLIR_OpSpec xsp; memset(&xsp, 0, sizeof(xsp));
                                        xsp.type = OP_TYPE_LLVM_XOR;
                                        xsp.operands = xops; xsp.n_operands = 2;
                                        xsp.result_types = &i1t; xsp.n_results = 1;
                                        MLIR_OpHandle xop = MLIR_CreateOpFromSpec(ctx, &xsp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, xop, ins++);
                                        bit = MLIR_GetOpResult(ctx, xop, 0);
                                    }
                                }
                                MLIR_OpSpec zsp; memset(&zsp, 0, sizeof(zsp));
                                zsp.type = OP_TYPE_LLVM_ZEXT;
                                zsp.operands = &bit; zsp.n_operands = 1;
                                zsp.result_types = &rty; zsp.n_results = 1;
                                MLIR_OpHandle zop = MLIR_CreateOpFromSpec(ctx, &zsp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, zop, ins++);
                                MLIR_ValueHandle zv = MLIR_GetOpResult(ctx, zop, 0);

                                MLIR_ValueHandle aops[2] = { v_base, zv };
                                MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
                                asp.type = OP_TYPE_LLVM_ADD;
                                asp.operands = aops; asp.n_operands = 2;
                                asp.result_types = &rty; asp.n_results = 1;
                                MLIR_OpHandle aop = MLIR_CreateOpFromSpec(ctx, &asp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, aop, ins++);
                                MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, aop, 0));
                                MLIR_DetachOp(ctx, op);
                                changed = true;
                                i = ins;
                                sel_folded = true;
                            }
                        }
                        if (sel_folded) continue;
                    }
                    // Collapse nested same-condition select chain:
                    //   s1 = select(c, xor(x, K1), x)
                    //   sh = ashr/lshr(s1, shc)   (where x is non-negative if ashr)
                    //   select(c, or(sh, K2), sh) ->
                    //     sx = ashr/lshr(x, shc)
                    //     select(c, xor(sx, (K1 >> shc) | K2), sx)  [when (sx & K2) == 0]
                    // Collapses 2 cmovs + 2 tests + or into 1 cmov + 1 test + xor (CoreMark crcu16!).
                    MLIR_OpHandle dt = MLIR_GetValueDefiningOp(ctx, vt);
                    MLIR_OpHandle df = MLIR_GetValueDefiningOp(ctx, vf);
                    if (dt != MLIR_INVALID_HANDLE && df != MLIR_INVALID_HANDLE &&
                        MLIR_GetOpType(ctx, dt) == OP_TYPE_LLVM_OR &&
                        MLIR_GetOpOperand(ctx, dt, 0) == vf &&
                        (MLIR_GetOpType(ctx, df) == OP_TYPE_LLVM_ASHR || MLIR_GetOpType(ctx, df) == OP_TYPE_LLVM_LSHR)) {
                        int64_t k2 = 0, shc = 0;
                        uint32_t rw_s = MLIR_GetTypeWidth(ctx, rty);
                        if (rw_s > 0 && rw_s <= 64 &&
                            cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, dt, 1), &k2, NULL) &&
                            cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, df, 1), &shc, NULL) &&
                            shc > 0 && (uint32_t)shc < rw_s) {
                            MLIR_OpHandle s1 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, df, 0));
                            if (s1 != MLIR_INVALID_HANDLE &&
                                MLIR_GetOpType(ctx, s1) == OP_TYPE_LLVM_SELECT &&
                                MLIR_GetOpOperand(ctx, s1, 0) == vc) {
                                MLIR_ValueHandle s1t = MLIR_GetOpOperand(ctx, s1, 1);
                                MLIR_ValueHandle s1f = MLIR_GetOpOperand(ctx, s1, 2);
                                MLIR_OpHandle xop = MLIR_GetValueDefiningOp(ctx, s1t);
                                int64_t k1 = 0;
                                if (xop != MLIR_INVALID_HANDLE &&
                                    MLIR_GetOpType(ctx, xop) == OP_TYPE_LLVM_XOR &&
                                    MLIR_GetOpOperand(ctx, xop, 0) == s1f &&
                                    cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, xop, 1), &k1, NULL)) {
                                    uint64_t xm = cf_known_mask(ctx, s1f, rw_s, 64);
                                    uint64_t uk1 = (uint64_t)cf_mask(k1, rw_s);
                                    uint64_t uk2 = (uint64_t)cf_mask(k2, rw_s);
                                    uint64_t sign_bit = 1ull << (rw_s - 1);
                                    bool shift_ok = (MLIR_GetOpType(ctx, df) == OP_TYPE_LLVM_LSHR) ||
                                                    (((xm | uk1) & sign_bit) == 0);
                                    uint64_t sxm = xm >> (uint32_t)shc;
                                    uint64_t k1s = uk1 >> (uint32_t)shc;
                                    if (shift_ok && (sxm & uk2) == 0 && (k1s & uk2) == 0) {
                                        size_t ins = i;
                                        MLIR_ValueHandle sh_ops[2] = { s1f, MLIR_GetOpOperand(ctx, df, 1) };
                                        MLIR_OpSpec sh_sp; memset(&sh_sp, 0, sizeof(sh_sp));
                                        sh_sp.type = MLIR_GetOpType(ctx, df);
                                        sh_sp.operands = sh_ops; sh_sp.n_operands = 2;
                                        sh_sp.result_types = &rty; sh_sp.n_results = 1;
                                        MLIR_OpHandle sx = MLIR_CreateOpFromSpec(ctx, &sh_sp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, sx, ins++);
                                        MLIR_ValueHandle sxv = MLIR_GetOpResult(ctx, sx, 0);

                                        MLIR_ValueHandle kc = cf_make_int_const(ctx, bk, ins++, rty, cf_mask((int64_t)(k1s | uk2), rw_s));
                                        MLIR_ValueHandle xr_ops[2] = { sxv, kc };
                                        MLIR_OpSpec xr_sp; memset(&xr_sp, 0, sizeof(xr_sp));
                                        xr_sp.type = OP_TYPE_LLVM_XOR;
                                        xr_sp.operands = xr_ops; xr_sp.n_operands = 2;
                                        xr_sp.result_types = &rty; xr_sp.n_results = 1;
                                        MLIR_OpHandle xrn = MLIR_CreateOpFromSpec(ctx, &xr_sp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, xrn, ins++);

                                        MLIR_SetOpOperand(ctx, op, 1, MLIR_GetOpResult(ctx, xrn, 0));
                                        MLIR_SetOpOperand(ctx, op, 2, sxv);
                                        changed = true;
                                        i = ins + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    i++; continue;
                }

                // Integer binary ops + icmp
                if (MLIR_GetOpNumOperands(ctx, op) == 2 && rk == MLIR_TYPE_KIND_INTEGER) {
                    MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
                    MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
                    int64_t c0 = 0, c1 = 0;
                    uint32_t w0 = 0, w1 = 0;
                    bool k0 = cf_get_int_const(ctx, a0, &c0, &w0);
                    bool k1 = cf_get_int_const(ctx, a1, &c1, &w1);
                    uint32_t rw = MLIR_GetTypeWidth(ctx, rty);

                    // Canonicalize commutative integer binops & icmp so constants are on the RHS.
                    if (k0 && !k1 &&
                        (ot == OP_TYPE_LLVM_ADD || ot == OP_TYPE_LLVM_MUL ||
                         ot == OP_TYPE_LLVM_AND || ot == OP_TYPE_LLVM_OR || ot == OP_TYPE_LLVM_XOR)) {
                        MLIR_SetOpOperand(ctx, op, 0, a1);
                        MLIR_SetOpOperand(ctx, op, 1, a0);
                        MLIR_ValueHandle tv = a0; a0 = a1; a1 = tv;
                        int64_t tc = c0; c0 = c1; c1 = tc;
                        uint32_t tw = w0; w0 = w1; w1 = tw;
                        k0 = false; k1 = true;
                        changed = true;
                    } else if (ot == OP_TYPE_LLVM_ICMP && k0 && !k1) {
                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
                        if (pred >= 0 && pred <= 9) {
                            static const int64_t swap_p[10] = { 0, 1, 4, 5, 2, 3, 8, 9, 6, 7 };
                            MLIR_SetOpOperand(ctx, op, 0, a1);
                            MLIR_SetOpOperand(ctx, op, 1, a0);
                            MLIR_SetOpAttr(ctx, op, MLIR_KEY_PREDICATE,
                                           MLIR_CreateAttributeInteger(ctx, swap_p[pred], MLIR_CreateTypeInteger(ctx, 64, false)));
                            MLIR_ValueHandle tv = a0; a0 = a1; a1 = tv;
                            int64_t tc = c0; c0 = c1; c1 = tc;
                            uint32_t tw = w0; w0 = w1; w1 = tw;
                            k0 = false; k1 = true;
                            changed = true;
                        }
                    }

                    if (ot == OP_TYPE_LLVM_ICMP && k0 && k1) {
                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : 0;
                        int64_t s0 = cf_sext(c0, w0), s1 = cf_sext(c1, w0);
                        uint64_t u0 = (uint64_t)cf_mask(c0, w0), u1 = (uint64_t)cf_mask(c1, w0);
                        int64_t rv = 0;
                        switch (pred) {
                        case 0: rv = (u0 == u1); break;
                        case 1: rv = (u0 != u1); break;
                        case 2: rv = (s0 <  s1); break;
                        case 3: rv = (s0 <= s1); break;
                        case 4: rv = (s0 >  s1); break;
                        case 5: rv = (s0 >= s1); break;
                        case 6: rv = (u0 <  u1); break;
                        case 7: rv = (u0 <= u1); break;
                        case 8: rv = (u0 >  u1); break;
                        case 9: rv = (u0 >= u1); break;
                        default: break;
                        }
                        MLIR_ValueHandle nv = cf_make_int_const(ctx, bk, i, rty, rv);
                        MLIR_ReplaceAllUsesOfValue(ctx, res, nv);
                        MLIR_DetachOp(ctx, op);
                        changed = true; continue;
                    }

                    // Both constant -> fold!
                    if (k0 && k1 && rw > 0 && rw <= 64) {
                        uint64_t u0 = (uint64_t)cf_mask(c0, rw), u1 = (uint64_t)cf_mask(c1, rw);
                        int64_t s0 = cf_sext(c0, rw), s1 = cf_sext(c1, rw);
                        bool folded = true;
                        uint64_t ur = 0;
                        switch (ot) {
                        case OP_TYPE_LLVM_ADD:  ur = u0 + u1; break;
                        case OP_TYPE_LLVM_SUB:  ur = u0 - u1; break;
                        case OP_TYPE_LLVM_MUL:  ur = u0 * u1; break;
                        case OP_TYPE_LLVM_AND:  ur = u0 & u1; break;
                        case OP_TYPE_LLVM_OR:   ur = u0 | u1; break;
                        case OP_TYPE_LLVM_XOR:  ur = u0 ^ u1; break;
                        case OP_TYPE_LLVM_SHL:  ur = (u1 < rw) ? (u0 << u1) : 0; break;
                        case OP_TYPE_LLVM_LSHR: ur = (u1 < rw) ? (u0 >> u1) : 0; break;
                        case OP_TYPE_LLVM_ASHR: ur = (u1 < rw) ? (uint64_t)(s0 >> u1) : (s0 < 0 ? ~(uint64_t)0 : 0); break;
                        case OP_TYPE_LLVM_UDIV: if (u1 != 0) ur = u0 / u1; else folded = false; break;
                        case OP_TYPE_LLVM_UREM: if (u1 != 0) ur = u0 % u1; else folded = false; break;
                        case OP_TYPE_LLVM_SDIV:
                            if (s1 != 0 && !(rw == 64 && s0 == INT64_MIN && s1 == -1))
                                ur = (uint64_t)(s0 / s1);
                            else folded = false;
                            break;
                        case OP_TYPE_LLVM_SREM:
                            if (s1 != 0 && !(rw == 64 && s0 == INT64_MIN && s1 == -1))
                                ur = (uint64_t)(s0 % s1);
                            else folded = false;
                            break;
                        default: folded = false; break;
                        }
                        if (folded) {
                            MLIR_ValueHandle nv = cf_make_int_const(ctx, bk, i, rty, cf_mask((int64_t)ur, rw));
                            MLIR_ReplaceAllUsesOfValue(ctx, res, nv);
                            MLIR_DetachOp(ctx, op);
                            changed = true; continue;
                        }
                    }

                    // Algebraic identities (one operand constant or a0 == a1)
                    MLIR_ValueHandle repl = MLIR_INVALID_HANDLE;
                    bool repl_zero = false;
                    if (k1 && c1 == 0) {
                        if (ot == OP_TYPE_LLVM_ADD || ot == OP_TYPE_LLVM_SUB ||
                            ot == OP_TYPE_LLVM_OR  || ot == OP_TYPE_LLVM_XOR ||
                            ot == OP_TYPE_LLVM_SHL || ot == OP_TYPE_LLVM_LSHR || ot == OP_TYPE_LLVM_ASHR)
                            repl = a0;
                        else if (ot == OP_TYPE_LLVM_MUL || ot == OP_TYPE_LLVM_AND)
                            repl_zero = true;
                    } else if (k0 && c0 == 0) {
                        if (ot == OP_TYPE_LLVM_ADD || ot == OP_TYPE_LLVM_OR || ot == OP_TYPE_LLVM_XOR)
                            repl = a1;
                        else if (ot == OP_TYPE_LLVM_MUL || ot == OP_TYPE_LLVM_AND)
                            repl_zero = true;
                    } else if (k1 && c1 == 1 && (ot == OP_TYPE_LLVM_MUL || ot == OP_TYPE_LLVM_SDIV || ot == OP_TYPE_LLVM_UDIV)) {
                        repl = a0;
                    } else if (k0 && c0 == 1 && ot == OP_TYPE_LLVM_MUL) {
                        repl = a1;
                    } else if (a0 == a1) {
                        if (ot == OP_TYPE_LLVM_SUB || ot == OP_TYPE_LLVM_XOR) repl_zero = true;
                        else if (ot == OP_TYPE_LLVM_AND || ot == OP_TYPE_LLVM_OR) repl = a0;
                    }
                    // Redundant mask elimination & nested AND combining:
                    //   and(x, C) -> x when all possibly-set bits of x are already inside C
                    //   and(and(x, C1), C2) -> and(x, C1 & C2)
                    if (ot == OP_TYPE_LLVM_AND && k1 && rw > 0 && rw <= 64) {
                        uint64_t m1 = (uint64_t)cf_mask(c1, rw);
                        if ((m1 & 1ull) && cf_unwrap_bool_i1(ctx, a0) != MLIR_INVALID_HANDLE) {
                            repl = a0;
                        } else if ((cf_known_mask(ctx, a0, rw, 64) & ~m1) == 0) {
                            repl = a0;
                        } else {
                            MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, a0);
                            if (d0 != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, d0) == OP_TYPE_LLVM_AND &&
                                MLIR_GetOpNumOperands(ctx, d0) == 2) {
                                int64_t ic = 0;
                                if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d0, 1), &ic, NULL)) {
                                    uint64_t m0 = (uint64_t)cf_mask(ic, rw);
                                    uint64_t comb = m0 & m1;
                                    if (comb == m0) {
                                        repl = a0;
                                    } else {
                                        MLIR_ValueHandle nc = cf_make_int_const(ctx, bk, i, rty, cf_mask((int64_t)comb, rw));
                                        MLIR_SetOpOperand(ctx, op, 0, MLIR_GetOpOperand(ctx, d0, 0));
                                        MLIR_SetOpOperand(ctx, op, 1, nc);
                                        changed = true;
                                        i += 2;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // Combine matching `urem/srem(x, C)` + `udiv/sdiv(x, C)` in the same block:
                    // rewrite `rem(x, C)` -> `sub(x, mul(div_res, C))` so `x / C` (e.g. `v / 10`
                    // in decimal formatting loops) is computed once instead of twice.
                    if ((ot == OP_TYPE_LLVM_UREM || ot == OP_TYPE_LLVM_SREM) &&
                        !k0 && k1 && (rw == 32 || rw == 64)) {
                        uint64_t u1 = (uint64_t)cf_mask(c1, rw);
                        int64_t  s1 = cf_sext(c1, rw);
                        bool c_ok = (ot == OP_TYPE_LLVM_UREM)
                            ? (u1 > 1 && (u1 & (u1 - 1)) != 0)
                            : (s1 != 0 && s1 != 1 && s1 != -1);
                        if (c_ok) {
                            MLIR_OpType div_ot = (ot == OP_TYPE_LLVM_UREM) ? OP_TYPE_LLVM_UDIV : OP_TYPE_LLVM_SDIV;
                            size_t bno_cur = MLIR_GetBlockNumOps(ctx, bk);
                            MLIR_OpHandle found_div = MLIR_INVALID_HANDLE;
                            size_t found_j = bno_cur;
                            for (size_t jj = 0; jj < bno_cur; jj++) {
                                if (jj == i) continue;
                                MLIR_OpHandle oj = MLIR_GetBlockOp(ctx, bk, jj);
                                if (MLIR_GetOpType(ctx, oj) != div_ot || MLIR_GetOpNumOperands(ctx, oj) != 2) continue;
                                if (MLIR_GetOpOperand(ctx, oj, 0) != a0) continue;
                                int64_t dc = 0; uint32_t dw = 0;
                                if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, oj, 1), &dc, &dw)) continue;
                                if (dw != rw || cf_mask(dc, rw) != cf_mask(c1, rw)) continue;
                                found_div = oj; found_j = jj; break;
                            }
                            if (found_div != MLIR_INVALID_HANDLE) {
                                MLIR_ValueHandle qv = MLIR_GetOpResult(ctx, found_div, 0);
                                if (found_j > i) {
                                    MLIR_ValueHandle dops[2] = { a0, a1 };
                                    MLIR_OpSpec dsp; memset(&dsp, 0, sizeof(dsp));
                                    dsp.type = div_ot;
                                    dsp.operands = dops; dsp.n_operands = 2;
                                    dsp.result_types = &rty; dsp.n_results = 1;
                                    MLIR_OpHandle new_div = MLIR_CreateOpFromSpec(ctx, &dsp);
                                    MLIR_InsertBlockOpAtIndex(ctx, bk, new_div, i);
                                    i++;
                                    MLIR_ValueHandle new_q = MLIR_GetOpResult(ctx, new_div, 0);
                                    MLIR_ReplaceAllUsesOfValue(ctx, qv, new_q);
                                    MLIR_DetachOp(ctx, found_div);
                                    qv = new_q;
                                }
                                MLIR_ValueHandle mops[2] = { qv, a1 };
                                MLIR_OpSpec msp; memset(&msp, 0, sizeof(msp));
                                msp.type = OP_TYPE_LLVM_MUL;
                                msp.operands = mops; msp.n_operands = 2;
                                msp.result_types = &rty; msp.n_results = 1;
                                MLIR_OpHandle mop = MLIR_CreateOpFromSpec(ctx, &msp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, mop, i);
                                i++;
                                MLIR_ValueHandle prod = MLIR_GetOpResult(ctx, mop, 0);
                                MLIR_ValueHandle sops[2] = { a0, prod };
                                MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                                ssp.type = OP_TYPE_LLVM_SUB;
                                ssp.operands = sops; ssp.n_operands = 2;
                                ssp.result_types = &rty; ssp.n_results = 1;
                                MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, sop, i);
                                i++;
                                MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, sop, 0));
                                MLIR_DetachOp(ctx, op);
                                changed = true;
                                continue;
                            }
                        }
                    }

                    // Factor common bitmask out of XOR: `xor(and(x, C), and(y, C))` -> `and(xor(x, y), C)`
                    // (saves 1 `and` + 1 `mov` per bit in CoreMark `crcu16`).
                    if (ot == OP_TYPE_LLVM_XOR && !k0 && !k1 && rw > 0 && rw <= 64) {
                        MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, a0);
                        MLIR_OpHandle d1 = MLIR_GetValueDefiningOp(ctx, a1);
                        if (d0 != MLIR_INVALID_HANDLE && d1 != MLIR_INVALID_HANDLE &&
                            MLIR_GetOpType(ctx, d0) == OP_TYPE_LLVM_AND &&
                            MLIR_GetOpType(ctx, d1) == OP_TYPE_LLVM_AND) {
                            int64_t m0 = 0, m1 = 0;
                            if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d0, 1), &m0, NULL) &&
                                cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d1, 1), &m1, NULL) &&
                                cf_mask(m0, rw) == cf_mask(m1, rw)) {
                                MLIR_ValueHandle xops[2] = { MLIR_GetOpOperand(ctx, d0, 0), MLIR_GetOpOperand(ctx, d1, 0) };
                                MLIR_OpSpec xsp; memset(&xsp, 0, sizeof(xsp));
                                xsp.type = OP_TYPE_LLVM_XOR; xsp.operands = xops; xsp.n_operands = 2;
                                xsp.result_types = &rty; xsp.n_results = 1;
                                MLIR_OpHandle xop = MLIR_CreateOpFromSpec(ctx, &xsp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, xop, i);
                                MLIR_ValueHandle aops[2] = { MLIR_GetOpResult(ctx, xop, 0), MLIR_GetOpOperand(ctx, d0, 1) };
                                MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
                                asp.type = OP_TYPE_LLVM_AND; asp.operands = aops; asp.n_operands = 2;
                                asp.result_types = &rty; asp.n_results = 1;
                                MLIR_OpHandle aop = MLIR_CreateOpFromSpec(ctx, &asp);
                                MLIR_InsertBlockOpAtIndex(ctx, bk, aop, i + 1);
                                MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, aop, 0));
                                MLIR_DetachOp(ctx, op);
                                changed = true;
                                i += 2;
                                continue;
                            }
                        }
                    }

                    // Boolean round-trip elimination:
                    //   icmp ne (zext/select i1 %b to iW), 0 -> %b
                    //   icmp eq (zext/select i1 %b to iW), 1 -> %b
                    if (ot == OP_TYPE_LLVM_ICMP && k1 && rw == 1) {
                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
                        if ((pred == 1 /*ne*/ && c1 == 0) || (pred == 0 /*eq*/ && c1 == 1)) {
                            MLIR_ValueHandle bv = cf_unwrap_bool_i1(ctx, a0);
                            if (bv != MLIR_INVALID_HANDLE) repl = bv;
                        } else if ((pred == 0 /*eq*/ && c1 == 0) || (pred == 1 /*ne*/ && c1 == 1)) {
                            MLIR_ValueHandle bv = cf_unwrap_bool_i1(ctx, a0);
                            MLIR_OpHandle bop = (bv != MLIR_INVALID_HANDLE) ? MLIR_GetValueDefiningOp(ctx, bv) : MLIR_INVALID_HANDLE;
                            if (bop != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, bop) == OP_TYPE_LLVM_ICMP) {
                                MLIR_AttributeHandle bpa = MLIR_GetOpAttr(ctx, bop, MLIR_KEY_PREDICATE);
                                int64_t bpred = bpa ? MLIR_GetAttributeInteger(ctx, bpa) : -1;
                                static const int64_t inv_pred[10] = { 1, 0, 5, 4, 3, 2, 9, 8, 7, 6 };
                                if (bpred >= 0 && bpred < 10) {
                                    MLIR_SetOpOperand(ctx, op, 0, MLIR_GetOpOperand(ctx, bop, 0));
                                    MLIR_SetOpOperand(ctx, op, 1, MLIR_GetOpOperand(ctx, bop, 1));
                                    MLIR_SetOpAttr(ctx, op, MLIR_KEY_PREDICATE,
                                                   MLIR_CreateAttributeInteger(ctx, inv_pred[bpred], MLIR_CreateTypeInteger(ctx, 64, false)));
                                    changed = true;
                                    i++;
                                    continue;
                                }
                            }
                        }
                        if (repl == MLIR_INVALID_HANDLE && pred == 0 /*eq*/ && c1 == 1 &&
                            w1 > 1 && w1 <= 64 && cf_known_mask(ctx, a0, w1, 2) <= 1ull) {
                            // `icmp eq (0/1 val), 1` -> `icmp ne (0/1 val), 0` (enables `test; cmovne`!).
                            MLIR_TypeHandle aty = MLIR_GetValueType(ctx, a0);
                            MLIR_ValueHandle z = cf_make_int_const(ctx, bk, i, aty, 0);
                            MLIR_SetOpOperand(ctx, op, 1, z);
                            MLIR_SetOpAttr(ctx, op, MLIR_KEY_PREDICATE,
                                           MLIR_CreateAttributeInteger(ctx, 1 /*ne*/, MLIR_CreateTypeInteger(ctx, 64, false)));
                            changed = true;
                            i += 2;
                            continue;
                        }
                        // Impossible-constant block-arg folding:
                        // If `a0` is a block arg of `b_def > 0` whose incoming values
                        // (recursively through up to 2 pass-through block args) are ONLY
                        // `a0` itself or integer constants != c1, then `a0 == c1` is always false!
                        if (repl == MLIR_INVALID_HANDLE && (pred == 0 || pred == 1) &&
                            MLIR_GetValueDefiningOp(ctx, a0) == MLIR_INVALID_HANDLE && nb <= 64) {
                            MLIR_BlockHandle def_b = MLIR_INVALID_HANDLE;
                            size_t def_ai = 0;
                            for (size_t bb = 1; bb < nb && def_b == MLIR_INVALID_HANDLE; bb++) {
                                MLIR_BlockHandle tb = MLIR_GetRegionBlock(ctx, reg, bb);
                                size_t tna = MLIR_GetBlockNumArgs(ctx, tb);
                                for (size_t a = 0; a < tna; a++) {
                                    if (MLIR_GetBlockArg(ctx, tb, a) == a0) { def_b = tb; def_ai = a; break; }
                                }
                            }
                            if (def_b != MLIR_INVALID_HANDLE) {
                                // BFS over incoming phi values (max 8 visited block args).
                                MLIR_BlockHandle q_blk[8]; size_t q_ai[8];
                                size_t qh = 0, qt = 0;
                                q_blk[qt] = def_b; q_ai[qt] = def_ai; qt++;
                                bool never_eq = true;
                                uint64_t target_u = (uint64_t)cf_mask(c1, w1);
                                while (qh < qt && never_eq) {
                                    MLIR_BlockHandle cur_b = q_blk[qh];
                                    size_t cur_ai = q_ai[qh];
                                    qh++;
                                    size_t cur_na = MLIR_GetBlockNumArgs(ctx, cur_b);
                                    for (size_t pb = 0; pb < nb && never_eq; pb++) {
                                        MLIR_BlockHandle pblk = MLIR_GetRegionBlock(ctx, reg, pb);
                                        MLIR_OpHandle pt = MLIR_GetBlockTerminator(ctx, pblk);
                                        if (pt == MLIR_INVALID_HANDLE) continue;
                                        size_t pns = MLIR_GetOpNumSuccessors(ctx, pt);
                                        for (size_t ps = 0; ps < pns && never_eq; ps++) {
                                            if (MLIR_GetOpSuccessor(ctx, pt, ps) != cur_b) continue;
                                            if (MLIR_GetOpNumSuccessorOperands(ctx, pt, ps) != cur_na) { never_eq = false; break; }
                                            MLIR_ValueHandle iv = MLIR_GetOpSuccessorOperand(ctx, pt, ps, cur_ai);
                                            if (iv == a0) continue;
                                            int64_t ic = 0;
                                            if (cf_get_int_const(ctx, iv, &ic, NULL)) {
                                                if ((uint64_t)cf_mask(ic, w1) == target_u) never_eq = false;
                                            } else if (MLIR_GetValueDefiningOp(ctx, iv) == MLIR_INVALID_HANDLE) {
                                                MLIR_BlockHandle nb_b = MLIR_INVALID_HANDLE; size_t nb_ai = 0;
                                                for (size_t xb = 1; xb < nb && nb_b == MLIR_INVALID_HANDLE; xb++) {
                                                    MLIR_BlockHandle xblk = MLIR_GetRegionBlock(ctx, reg, xb);
                                                    size_t xna = MLIR_GetBlockNumArgs(ctx, xblk);
                                                    for (size_t xa = 0; xa < xna; xa++)
                                                        if (MLIR_GetBlockArg(ctx, xblk, xa) == iv) { nb_b = xblk; nb_ai = xa; break; }
                                                }
                                                if (nb_b == MLIR_INVALID_HANDLE) { never_eq = false; break; }
                                                bool seen_q = false;
                                                for (size_t qi = 0; qi < qt; qi++)
                                                    if (q_blk[qi] == nb_b && q_ai[qi] == nb_ai) { seen_q = true; break; }
                                                if (!seen_q) {
                                                    if (qt >= 8) { never_eq = false; break; }
                                                    q_blk[qt] = nb_b; q_ai[qt] = nb_ai; qt++;
                                                }
                                            } else {
                                                never_eq = false;
                                            }
                                        }
                                    }
                                }
                                if (never_eq) {
                                    int64_t rv = (pred == 1) ? 1 : 0;
                                    MLIR_ValueHandle cv = cf_make_int_const(ctx, bk, i, rty, rv);
                                    MLIR_ReplaceAllUsesOfValue(ctx, res, cv);
                                    MLIR_DetachOp(ctx, op);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                        // Bit-test folding: icmp eq/ne (and (ashr/lshr x, K), M), 0
                        // -> icmp eq/ne (and x, M << K), 0 (turns `sar; and; test` into `test $imm`!).
                        if (repl == MLIR_INVALID_HANDLE && (pred == 0 || pred == 1) && c1 == 0) {
                            MLIR_OpHandle d_and = MLIR_GetValueDefiningOp(ctx, a0);
                            if (d_and != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, d_and) == OP_TYPE_LLVM_AND) {
                                int64_t m_c = 0; uint32_t mw = 0;
                                if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d_and, 1), &m_c, &mw) &&
                                    (mw == 32 || mw == 64) && m_c > 0 && m_c <= 0xffff) {
                                    MLIR_OpHandle d_sh = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, d_and, 0));
                                    if (d_sh != MLIR_INVALID_HANDLE &&
                                        (MLIR_GetOpType(ctx, d_sh) == OP_TYPE_LLVM_ASHR ||
                                         MLIR_GetOpType(ctx, d_sh) == OP_TYPE_LLVM_LSHR)) {
                                        int64_t k_c = 0;
                                        if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d_sh, 1), &k_c, NULL) &&
                                            k_c > 0 && k_c < 31 && ((uint64_t)m_c << (uint64_t)k_c) <= 0x7fffffffull) {
                                            MLIR_ValueHandle x_v = MLIR_GetOpOperand(ctx, d_sh, 0);
                                            MLIR_TypeHandle x_ty = MLIR_GetValueType(ctx, x_v);
                                            int64_t new_m = (int64_t)((uint64_t)m_c << (uint64_t)k_c);
                                            MLIR_ValueHandle mc_v = cf_make_int_const(ctx, bk, i, x_ty, new_m);
                                            MLIR_ValueHandle aops[2] = { x_v, mc_v };
                                            MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
                                            asp.type = OP_TYPE_LLVM_AND;
                                            asp.operands = aops; asp.n_operands = 2;
                                            asp.result_types = &x_ty; asp.n_results = 1;
                                            MLIR_OpHandle new_and = MLIR_CreateOpFromSpec(ctx, &asp);
                                            MLIR_InsertBlockOpAtIndex(ctx, bk, new_and, i + 1);
                                            MLIR_SetOpOperand(ctx, op, 0, MLIR_GetOpResult(ctx, new_and, 0));
                                            i += 3;
                                            changed = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Range-check folding:
                    //   and(bool(icmp sge/uge x, LO), bool(icmp sle/ule x, HI))
                    //     -> zext(icmp ule (sub x, LO), (HI - LO))
                    //   (also handles direct i1 `and(icmp, icmp)` -> `icmp ule`).
                    // Turns e.g. CoreMark's `ee_isdigit(c)` from 15 insns into 3 insns!
                    if (ot == OP_TYPE_LLVM_AND && repl == MLIR_INVALID_HANDLE && !repl_zero &&
                        (rw == 1 || rw == 32 || rw == 64)) {
                        MLIR_OpHandle d0 = MLIR_INVALID_HANDLE, d1 = MLIR_INVALID_HANDLE;
                        bool wrap_zext = (rw > 1);
                        if (wrap_zext) {
                            MLIR_ValueHandle b0 = cf_unwrap_bool_i1(ctx, a0);
                            MLIR_ValueHandle b1 = cf_unwrap_bool_i1(ctx, a1);
                            if (b0 != MLIR_INVALID_HANDLE && b1 != MLIR_INVALID_HANDLE) {
                                d0 = MLIR_GetValueDefiningOp(ctx, b0);
                                d1 = MLIR_GetValueDefiningOp(ctx, b1);
                            }
                        } else {
                            d0 = MLIR_GetValueDefiningOp(ctx, a0);
                            d1 = MLIR_GetValueDefiningOp(ctx, a1);
                        }
                        if (d0 != MLIR_INVALID_HANDLE && d1 != MLIR_INVALID_HANDLE &&
                            MLIR_GetOpType(ctx, d0) == OP_TYPE_LLVM_ICMP &&
                            MLIR_GetOpType(ctx, d1) == OP_TYPE_LLVM_ICMP) {
                            MLIR_ValueHandle x0 = MLIR_GetOpOperand(ctx, d0, 0);
                            MLIR_ValueHandle x1 = MLIR_GetOpOperand(ctx, d1, 0);
                            int64_t k_lo = 0, k_hi = 0; uint32_t xw = 0;
                            if (x0 == x1 &&
                                cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d0, 1), &k_lo, &xw) &&
                                cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d1, 1), &k_hi, NULL) &&
                                (xw == 32 || xw == 64)) {
                                MLIR_AttributeHandle pa0 = MLIR_GetOpAttr(ctx, d0, MLIR_KEY_PREDICATE);
                                MLIR_AttributeHandle pa1 = MLIR_GetOpAttr(ctx, d1, MLIR_KEY_PREDICATE);
                                int64_t p0 = pa0 ? MLIR_GetAttributeInteger(ctx, pa0) : -1;
                                int64_t p1 = pa1 ? MLIR_GetAttributeInteger(ctx, pa1) : -1;
                                // Canonicalize so (p0, k_lo) is the lower bound and (p1, k_hi) is the upper bound.
                                if ((p0 == 3 || p0 == 7) && (p1 == 5 || p1 == 9)) {
                                    int64_t tp = p0; p0 = p1; p1 = tp;
                                    int64_t tk = k_lo; k_lo = k_hi; k_hi = tk;
                                }
                                bool is_signed = (p0 == 5 /*sge*/ && p1 == 3 /*sle*/);
                                bool is_unsigned = (p0 == 9 /*uge*/ && p1 == 7 /*ule*/);
                                bool range_ok = false;
                                uint64_t diff = 0;
                                if (is_signed) {
                                    int64_t slo = cf_sext(k_lo, xw), shi = cf_sext(k_hi, xw);
                                    if (slo <= shi) {
                                        diff = (uint64_t)shi - (uint64_t)slo;
                                        range_ok = (xw == 64) ? (diff < (1ull << 63)) : (diff < (1ull << 31));
                                    }
                                } else if (is_unsigned) {
                                    uint64_t ulo = (uint64_t)cf_mask(k_lo, xw), uhi = (uint64_t)cf_mask(k_hi, xw);
                                    if (ulo <= uhi) {
                                        diff = uhi - ulo;
                                        range_ok = true;
                                    }
                                }
                                if (range_ok) {
                                    MLIR_TypeHandle xty = MLIR_GetValueType(ctx, x0);
                                    MLIR_ValueHandle sub_v = x0;
                                    if (cf_mask(k_lo, xw) != 0) {
                                        MLIR_ValueHandle lo_c = cf_make_int_const(ctx, bk, i, xty, cf_mask(k_lo, xw));
                                        i++;
                                        MLIR_ValueHandle sops[2] = { x0, lo_c };
                                        MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                                        ssp.type = OP_TYPE_LLVM_SUB;
                                        ssp.operands = sops; ssp.n_operands = 2;
                                        ssp.result_types = &xty; ssp.n_results = 1;
                                        MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, sop, i);
                                        i++;
                                        sub_v = MLIR_GetOpResult(ctx, sop, 0);
                                    }
                                    MLIR_ValueHandle diff_c = cf_make_int_const(ctx, bk, i, xty, cf_mask((int64_t)diff, xw));
                                    i++;
                                    MLIR_TypeHandle i1ty = MLIR_CreateTypeInteger(ctx, 1, false);
                                    MLIR_TypeHandle i64ty = MLIR_CreateTypeInteger(ctx, 64, false);
                                    MLIR_NamedAttr pattr = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, 7 /*ule*/, i64ty));
                                    MLIR_ValueHandle cops[2] = { sub_v, diff_c };
                                    MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                                    csp.type = OP_TYPE_LLVM_ICMP;
                                    csp.operands = cops; csp.n_operands = 2;
                                    csp.result_types = &i1ty; csp.n_results = 1;
                                    csp.attrs = &pattr; csp.n_attrs = 1;
                                    MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
                                    MLIR_InsertBlockOpAtIndex(ctx, bk, cop, i);
                                    i++;
                                    MLIR_ValueHandle cmp_v = MLIR_GetOpResult(ctx, cop, 0);
                                    MLIR_ValueHandle out_v = cmp_v;
                                    if (wrap_zext) {
                                        MLIR_OpSpec zsp; memset(&zsp, 0, sizeof(zsp));
                                        zsp.type = OP_TYPE_LLVM_ZEXT;
                                        zsp.operands = &cmp_v; zsp.n_operands = 1;
                                        zsp.result_types = &rty; zsp.n_results = 1;
                                        MLIR_OpHandle zop = MLIR_CreateOpFromSpec(ctx, &zsp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, zop, i);
                                        i++;
                                        out_v = MLIR_GetOpResult(ctx, zop, 0);
                                    }
                                    MLIR_ReplaceAllUsesOfValue(ctx, res, out_v);
                                    MLIR_DetachOp(ctx, op);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }

                    if (repl_zero) {
                        MLIR_ValueHandle nv = cf_make_int_const(ctx, bk, i, rty, 0);
                        MLIR_ReplaceAllUsesOfValue(ctx, res, nv);
                        MLIR_DetachOp(ctx, op);
                        changed = true; continue;
                    }
                    if (repl != MLIR_INVALID_HANDLE) {
                        MLIR_ReplaceAllUsesOfValue(ctx, res, repl);
                        MLIR_DetachOp(ctx, op);
                        changed = true; continue;
                    }
                }
                i++;
            }
        }
        if (!changed) break;
    }
}

static MLIR_OpHandle unroll_clone_op(MLIR_Context *ctx, MLIR_OpHandle src,
                                     const MLIR_ValueHandle *old_v,
                                     const MLIR_ValueHandle *new_v, size_t n_map);

// Constant-arg exit threading (for small/medium functions, nb <= 64):
// If loop header H checks `cond_br(c0) -> (^chk1, ^exit(e_sops))`, `^chk1` checks
// `icmp eq/ne(H_arg_k, K) -> (^chk2, ^exit(e_sops))` with identical `^exit` + operands,
// `^exit` is a small call-free return block (<= 8 ops, no successors), and pure latch L
// (<= 4 pure ops, no calls/stores/loads/allocas) forwards `L_arg_j -> H_arg_k`, then
// any predecessor P of L passing constant C that triggers `^exit` can jump directly
// to a shared exit trampoline `^texit` that executes L's pure ops (e.g. `str + 1`)
// followed by `^exit`'s body with H's args mapped to L's outputs (so `str` -> `str + 1`
// and `state` -> `C`).
static void const_blockarg_thread_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 4 || nb > 64) return;

    MLIR_BlockHandle blks[64];
    for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);

    for (size_t h = 1; h < nb; h++) {
        MLIR_BlockHandle hblk = blks[h];
        size_t hna = MLIR_GetBlockNumArgs(ctx, hblk);
        if (hna == 0 || hna > 8) continue;
        MLIR_OpHandle hterm = MLIR_GetBlockTerminator(ctx, hblk);
        if (hterm == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR) continue;

        for (size_t c1_arm = 0; c1_arm < 2; c1_arm++) {
            size_t ex_arm = 1 - c1_arm;
            MLIR_BlockHandle chk1 = MLIR_GetOpSuccessor(ctx, hterm, c1_arm);
            MLIR_BlockHandle exit_b = MLIR_GetOpSuccessor(ctx, hterm, ex_arm);
            if (chk1 == hblk || chk1 == exit_b || MLIR_GetBlockNumArgs(ctx, chk1) != 0) continue;
            if (MLIR_GetOpNumSuccessorOperands(ctx, hterm, c1_arm) != 0) continue;
            size_t n_ex = MLIR_GetOpNumSuccessorOperands(ctx, hterm, ex_arm);
            if (n_ex > 8 || n_ex != MLIR_GetBlockNumArgs(ctx, exit_b)) continue;

            // Verify `exit_b` is a small call-free return block (no successors).
            size_t ex_no = MLIR_GetBlockNumOps(ctx, exit_b);
            if (ex_no == 0 || ex_no > 8) continue;
            MLIR_OpHandle ex_term = MLIR_GetBlockOp(ctx, exit_b, ex_no - 1);
            MLIR_OpType ex_tt = MLIR_GetOpType(ctx, ex_term);
            if (ex_tt != OP_TYPE_LLVM_RETURN && ex_tt != OP_TYPE_FUNC_RETURN) continue;
            bool ex_ok = true;
            for (size_t i = 0; i < ex_no; i++) {
                MLIR_OpHandle eo = MLIR_GetBlockOp(ctx, exit_b, i);
                MLIR_OpType eot = MLIR_GetOpType(ctx, eo);
                if (MLIR_GetOpNumRegions(ctx, eo) > 0 || MLIR_GetOpNumOperands(ctx, eo) > 16 ||
                    MLIR_GetOpNumResults(ctx, eo) > 1 || MLIR_GetOpNumAttributes(ctx, eo) > 8 ||
                    eot == OP_TYPE_LLVM_CALL || eot == OP_TYPE_FUNC_CALL || eot == OP_TYPE_LLVM_ALLOCA) {
                    ex_ok = false; break;
                }
            }
            if (!ex_ok) continue;

            size_t c1no = MLIR_GetBlockNumOps(ctx, chk1);
            if (c1no < 2 || c1no > 4) continue;
            MLIR_OpHandle c1term = MLIR_GetBlockOp(ctx, chk1, c1no - 1);
            if (MLIR_GetOpType(ctx, c1term) != OP_TYPE_LLVM_COND_BR) continue;

            // Check if one arm of c1term goes to `exit_b` with identical operands.
            int c1_ex_arm = -1;
            for (size_t a = 0; a < 2; a++) {
                if (MLIR_GetOpSuccessor(ctx, c1term, a) == exit_b &&
                    MLIR_GetOpNumSuccessorOperands(ctx, c1term, a) == n_ex) {
                    bool same = true;
                    for (size_t k = 0; k < n_ex; k++) {
                        if (MLIR_GetOpSuccessorOperand(ctx, c1term, a, k) !=
                            MLIR_GetOpSuccessorOperand(ctx, hterm, ex_arm, k)) {
                            same = false; break;
                        }
                    }
                    if (same) { c1_ex_arm = (int)a; break; }
                }
            }
            if (c1_ex_arm < 0) continue;

            // Verify chk1 is pure icmp eq/ne(H_arg_k, K).
            MLIR_ValueHandle c1cond = MLIR_GetOpOperand(ctx, c1term, 0);
            MLIR_OpHandle icmp = MLIR_INVALID_HANDLE;
            bool c1_ok = true;
            for (size_t i = 0; i + 1 < c1no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, chk1, i);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                if (ot == OP_TYPE_LLVM_MLIR_CONSTANT || ot == OP_TYPE_LLVM_MLIR_ZERO) continue;
                if (ot == OP_TYPE_LLVM_ICMP && icmp == MLIR_INVALID_HANDLE &&
                    MLIR_GetOpResult(ctx, op, 0) == c1cond)
                    icmp = op;
                else { c1_ok = false; break; }
            }
            if (!c1_ok || icmp == MLIR_INVALID_HANDLE) continue;
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp, MLIR_KEY_PREDICATE);
            int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
            if (pred != 0 && pred != 1) continue; // eq or ne

            MLIR_ValueHandle lhs = MLIR_GetOpOperand(ctx, icmp, 0);
            MLIR_ValueHandle rhs = MLIR_GetOpOperand(ctx, icmp, 1);
            int64_t K = 0; uint32_t Kw = 0;
            MLIR_ValueHandle arg_v = MLIR_INVALID_HANDLE;
            if (cf_get_int_const(ctx, rhs, &K, &Kw)) arg_v = lhs;
            else if (cf_get_int_const(ctx, lhs, &K, &Kw)) arg_v = rhs;
            else continue;
            size_t h_arg_k = hna;
            for (size_t a = 0; a < hna; a++)
                if (MLIR_GetBlockArg(ctx, hblk, a) == arg_v) { h_arg_k = a; break; }
            if (h_arg_k >= hna) continue;

            // `exit_b` is taken when `(arg_v == K)` if (pred==0 && c1_ex_arm==0) || (pred==1 && c1_ex_arm==1).
            bool exit_on_eq = ((pred == 0 && c1_ex_arm == 0) || (pred == 1 && c1_ex_arm == 1));
            if (!exit_on_eq) continue;

            // Ensure no op in `hblk` has side effects (only pure ops / non-volatile loads).
            bool h_pure = true;
            size_t hno = MLIR_GetBlockNumOps(ctx, hblk);
            for (size_t i = 0; i + 1 < hno; i++) {
                MLIR_OpType ot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, hblk, i));
                if (ot == OP_TYPE_LLVM_STORE || ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL ||
                    ot == OP_TYPE_LLVM_ALLOCA) { h_pure = false; break; }
            }
            if (!h_pure) continue;

            // Find pure latch block L (`br ^hblk(l_sops...)`, <= 4 pure ops) where L_arg_j -> H_arg_k.
            for (size_t li = 1; li < nb; li++) {
                if (li == h) continue;
                MLIR_BlockHandle lblk = blks[li];
                size_t lna = MLIR_GetBlockNumArgs(ctx, lblk);
                if (lna == 0 || lna > 4) continue;
                size_t lno = MLIR_GetBlockNumOps(ctx, lblk);
                if (lno == 0 || lno > 5) continue;
                MLIR_OpHandle lterm = MLIR_GetBlockOp(ctx, lblk, lno - 1);
                if (MLIR_GetOpType(ctx, lterm) != OP_TYPE_LLVM_BR ||
                    MLIR_GetOpSuccessor(ctx, lterm, 0) != hblk ||
                    MLIR_GetOpNumSuccessorOperands(ctx, lterm, 0) != hna) continue;

                // Check all non-terminator ops in L are pure & clonable.
                bool l_pure = true;
                for (size_t i = 0; i + 1 < lno; i++) {
                    MLIR_OpHandle lo = MLIR_GetBlockOp(ctx, lblk, i);
                    MLIR_OpType lot = MLIR_GetOpType(ctx, lo);
                    if (MLIR_GetOpNumRegions(ctx, lo) > 0 || MLIR_GetOpNumOperands(ctx, lo) > 16 ||
                        MLIR_GetOpNumResults(ctx, lo) > 1 || MLIR_GetOpNumAttributes(ctx, lo) > 8 ||
                        lot == OP_TYPE_LLVM_STORE || lot == OP_TYPE_LLVM_LOAD ||
                        lot == OP_TYPE_LLVM_CALL || lot == OP_TYPE_FUNC_CALL || lot == OP_TYPE_LLVM_ALLOCA) {
                        l_pure = false; break;
                    }
                }
                if (!l_pure) continue;

                MLIR_ValueHandle passed_k = MLIR_GetOpSuccessorOperand(ctx, lterm, 0, h_arg_k);
                size_t l_arg_j = lna;
                for (size_t a = 0; a < lna; a++)
                    if (MLIR_GetBlockArg(ctx, lblk, a) == passed_k) { l_arg_j = a; break; }
                if (l_arg_j >= lna) continue;

                // Only thread if lna == 1 (so the shared trampoline needs no extra block args).
                if (lna != 1) continue;

                // Check if any predecessor P of L passes constant K to L_arg_j.
                MLIR_BlockHandle texit = MLIR_INVALID_HANDLE;
                for (size_t p = 0; p < nb; p++) {
                    if (p == li) continue;
                    MLIR_BlockHandle pblk = blks[p];
                    MLIR_OpHandle pterm = MLIR_GetBlockTerminator(ctx, pblk);
                    if (pterm == MLIR_INVALID_HANDLE) continue;
                    if (MLIR_GetOpType(ctx, pterm) != OP_TYPE_LLVM_BR) continue;
                    if (MLIR_GetOpSuccessor(ctx, pterm, 0) != lblk ||
                        MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != 1) continue;
                    int64_t cv = 0;
                    if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, pterm, 0, 0), &cv, NULL))
                        continue;
                    if (cf_mask(cv, Kw) != cf_mask(K, Kw)) continue;

                    if (texit == MLIR_INVALID_HANDLE) {
                        // Build shared exit trampoline `^texit` at end of region:
                        // 1) Clone L's pure ops with L_arg_0 -> K_const
                        // 2) Clone exit_b's ops with H_arg_m -> L_sops'[m] and exit_b_arg_q -> mapped(e_sops[q])
                        texit = MLIR_CreateBlock(ctx);
                        MLIR_InsertRegionBlockBefore(ctx, reg, texit, exit_b);
                        size_t tpos = 0;
                        MLIR_ValueHandle old_v[32], new_v[32];
                        size_t n_map = 0;
                        MLIR_ValueHandle k_val = cf_make_int_const(ctx, texit, tpos++,
                            MLIR_GetValueType(ctx, arg_v), K);
                        old_v[n_map] = MLIR_GetBlockArg(ctx, lblk, 0);
                        new_v[n_map] = k_val;
                        n_map++;
                        for (size_t i = 0; i + 1 < lno; i++) {
                            MLIR_OpHandle lo = MLIR_GetBlockOp(ctx, lblk, i);
                            MLIR_OpHandle cl = unroll_clone_op(ctx, lo, old_v, new_v, n_map);
                            MLIR_InsertBlockOpAtIndex(ctx, texit, cl, tpos++);
                            if (MLIR_GetOpNumResults(ctx, lo) == 1) {
                                old_v[n_map] = MLIR_GetOpResult(ctx, lo, 0);
                                new_v[n_map] = MLIR_GetOpResult(ctx, cl, 0);
                                n_map++;
                            }
                        }
                        // Map H_arg_m -> cloned L_sops[m].
                        MLIR_ValueHandle h_mapped[8];
                        for (size_t m = 0; m < hna; m++) {
                            MLIR_ValueHandle lv = MLIR_GetOpSuccessorOperand(ctx, lterm, 0, m);
                            for (size_t mi = 0; mi < n_map; mi++)
                                if (old_v[mi] == lv) { lv = new_v[mi]; break; }
                            h_mapped[m] = lv;
                        }
                        MLIR_ValueHandle ex_old[32], ex_new[32];
                        size_t ex_map = 0;
                        for (size_t m = 0; m < hna; m++) {
                            ex_old[ex_map] = MLIR_GetBlockArg(ctx, hblk, m);
                            ex_new[ex_map] = h_mapped[m];
                            ex_map++;
                        }
                        for (size_t q = 0; q < n_ex; q++) {
                            MLIR_ValueHandle ev = MLIR_GetOpSuccessorOperand(ctx, hterm, ex_arm, q);
                            for (size_t m = 0; m < hna; m++)
                                if (MLIR_GetBlockArg(ctx, hblk, m) == ev) { ev = h_mapped[m]; break; }
                            ex_old[ex_map] = MLIR_GetBlockArg(ctx, exit_b, q);
                            ex_new[ex_map] = ev;
                            ex_map++;
                        }
                        for (size_t i = 0; i < ex_no; i++) {
                            MLIR_OpHandle eo = MLIR_GetBlockOp(ctx, exit_b, i);
                            MLIR_OpHandle cl = unroll_clone_op(ctx, eo, ex_old, ex_new, ex_map);
                            MLIR_InsertBlockOpAtIndex(ctx, texit, cl, tpos++);
                            if (MLIR_GetOpNumResults(ctx, eo) == 1) {
                                ex_old[ex_map] = MLIR_GetOpResult(ctx, eo, 0);
                                ex_new[ex_map] = MLIR_GetOpResult(ctx, cl, 0);
                                ex_map++;
                            }
                        }
                    }

                    // Rewrite P's `br ^lblk(K)` -> `br ^texit`.
                    MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                    bsp.type = OP_TYPE_LLVM_BR;
                    bsp.successors = &texit; bsp.n_successors = 1;
                    uint32_t zero_cnt = 0;
                    bsp.successor_operand_counts = &zero_cnt;
                    MLIR_OpHandle nbr = MLIR_CreateOpFromSpec(ctx, &bsp);
                    MLIR_InsertBlockOpAtIndex(ctx, pblk, nbr, MLIR_GetBlockNumOps(ctx, pblk) - 1);
                    MLIR_DetachOp(ctx, pterm);
                }
                // Also thread 2-hop pass-throughs: `P -> M(K)` where `M(%m)` has <= 8
                // clonable ops and ends in `br ^L(%m)` (e.g. CoreMark bb37 -> bb41 -> bb42(1)).
                if (texit != MLIR_INVALID_HANDLE) {
                    for (size_t mi = 1; mi < nb; mi++) {
                        if (mi == li || mi == h) continue;
                        MLIR_BlockHandle mblk = blks[mi];
                        if (MLIR_GetBlockNumArgs(ctx, mblk) != 1) continue;
                        size_t mno = MLIR_GetBlockNumOps(ctx, mblk);
                        if (mno < 2 || mno > 8) continue;
                        MLIR_OpHandle mterm = MLIR_GetBlockOp(ctx, mblk, mno - 1);
                        if (MLIR_GetOpType(ctx, mterm) != OP_TYPE_LLVM_BR ||
                            MLIR_GetOpSuccessor(ctx, mterm, 0) != lblk ||
                            MLIR_GetOpNumSuccessorOperands(ctx, mterm, 0) != 1) continue;
                        MLIR_ValueHandle marg = MLIR_GetBlockArg(ctx, mblk, 0);
                        if (MLIR_GetOpSuccessorOperand(ctx, mterm, 0, 0) != marg) continue;
                        bool m_ok = true;
                        for (size_t i = 0; i + 1 < mno; i++) {
                            MLIR_OpHandle mo = MLIR_GetBlockOp(ctx, mblk, i);
                            MLIR_OpType mot = MLIR_GetOpType(ctx, mo);
                            if (MLIR_GetOpNumRegions(ctx, mo) > 0 || MLIR_GetOpNumOperands(ctx, mo) > 16 ||
                                MLIR_GetOpNumResults(ctx, mo) > 1 || MLIR_GetOpNumAttributes(ctx, mo) > 8 ||
                                mot == OP_TYPE_LLVM_CALL || mot == OP_TYPE_FUNC_CALL || mot == OP_TYPE_LLVM_ALLOCA) {
                                m_ok = false; break;
                            }
                        }
                        if (!m_ok) continue;
                        for (size_t p = 0; p < nb; p++) {
                            if (p == mi || p == li) continue;
                            MLIR_BlockHandle pblk = blks[p];
                            MLIR_OpHandle pterm = MLIR_GetBlockTerminator(ctx, pblk);
                            if (pterm == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, pterm) != OP_TYPE_LLVM_BR) continue;
                            if (MLIR_GetOpSuccessor(ctx, pterm, 0) != mblk ||
                                MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != 1) continue;
                            int64_t cv = 0;
                            if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, pterm, 0, 0), &cv, NULL))
                                continue;
                            if (cf_mask(cv, Kw) != cf_mask(K, Kw)) continue;
                            size_t pins = MLIR_GetBlockNumOps(ctx, pblk) - 1;
                            MLIR_ValueHandle old_v[16], new_v[16];
                            size_t n_map = 0;
                            old_v[n_map] = marg;
                            new_v[n_map] = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, 0);
                            n_map++;
                            for (size_t i = 0; i + 1 < mno; i++) {
                                MLIR_OpHandle mo = MLIR_GetBlockOp(ctx, mblk, i);
                                MLIR_OpHandle cl = unroll_clone_op(ctx, mo, old_v, new_v, n_map);
                                MLIR_InsertBlockOpAtIndex(ctx, pblk, cl, pins++);
                                if (MLIR_GetOpNumResults(ctx, mo) == 1) {
                                    old_v[n_map] = MLIR_GetOpResult(ctx, mo, 0);
                                    new_v[n_map] = MLIR_GetOpResult(ctx, cl, 0);
                                    n_map++;
                                }
                            }
                            MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                            bsp.type = OP_TYPE_LLVM_BR;
                            bsp.successors = &texit; bsp.n_successors = 1;
                            uint32_t zero_cnt = 0;
                            bsp.successor_operand_counts = &zero_cnt;
                            MLIR_OpHandle nbr = MLIR_CreateOpFromSpec(ctx, &bsp);
                            MLIR_InsertBlockOpAtIndex(ctx, pblk, nbr, pins);
                            MLIR_DetachOp(ctx, pterm);
                        }
                    }
                }
            }
        }
    }
}

void mlir_llvm_constfold(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_CONSTFOLD")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        constfold_func(ctx, fn);
        const_blockarg_thread_func(ctx, fn);
    }
}

// ---------------------------------------------------------------------------
// Exact-trip-count loop unrolling:
//   - Complete unroll for small constant trip counts (2..8, e.g. CoreMark crcu8)
//   - 4x unroll for constant trip counts >= 16 divisible by 4 (e.g. matmul 256)
// Matches a single-body-block (or body+latch) counted loop:
//   ^pre: br(init_iv, init_args...) [^H]
//   ^H(iv, accs...): cond = icmp slt/sle(iv, lim) ; cond_br(cond) [^B, ^E]
//   ^B: <pure/mem ops, no calls/allocas, <= 32 ops> ; iv_next = add(iv, step) ; br(iv_next, accs_next...) [^H]
// ---------------------------------------------------------------------------
static MLIR_OpHandle unroll_clone_op(MLIR_Context *ctx, MLIR_OpHandle src,
                                     const MLIR_ValueHandle *old_v,
                                     const MLIR_ValueHandle *new_v, size_t n_map) {
    MLIR_OpType ot = MLIR_GetOpType(ctx, src);
    size_t nop = MLIR_GetOpNumOperands(ctx, src);
    MLIR_ValueHandle ops[16];
    for (size_t k = 0; k < nop && k < 16; k++) {
        MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, src, k);
        for (size_t m = 0; m < n_map; m++) {
            if (old_v[m] == ov) { ov = new_v[m]; break; }
        }
        ops[k] = ov;
    }
    size_t nr = MLIR_GetOpNumResults(ctx, src);
    MLIR_TypeHandle rty[2];
    for (size_t r = 0; r < nr && r < 2; r++)
        rty[r] = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, src, r));
    size_t na = MLIR_GetOpNumAttributes(ctx, src);
    MLIR_NamedAttr attrs[8];
    for (size_t a = 0; a < na && a < 8; a++) {
        attrs[a].key = MLIR_GetOpAttributeKey(ctx, src, a);
        attrs[a].value = MLIR_GetOpAttribute(ctx, src, a);
    }
    MLIR_OpSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.type = ot;
    sp.operands = ops;
    sp.n_operands = nop;
    sp.result_types = rty;
    sp.n_results = nr;
    sp.attrs = attrs;
    sp.n_attrs = na;
    return MLIR_CreateOpFromSpec(ctx, &sp);
}


typedef struct {
    MLIR_OpHandle fn;
    string        name;
    uint32_t      n_args;
    uint32_t      n_calls;
    bool          addr_taken;
    uint8_t       state[16];  // 0=unseen, 1=const range [min_v..max_v], 2=bottom
    int64_t       min_v[16];
    int64_t       max_v[16];
    uint32_t      width[16];
} IpcpFn;

static uint64_t ipcp_hash(string s) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < s.size; i++) {
        h ^= (uint8_t)s.str[i];
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

static bool ipcp_str_eq(string a, string b) {
    return a.size == b.size && (a.size == 0 || memcmp(a.str, b.str, a.size) == 0);
}

void mlir_llvm_ipcp(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_IPCP")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n_mod = MLIR_GetBlockNumOps(ctx, mb);
    if (n_mod == 0) return;

    // 1. Collect all internal (static) defined functions into a hash table.
    size_t n_fns = 0;
    for (size_t i = 0; i < n_mod; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
        if (ot != OP_TYPE_LLVM_FUNC && ot != OP_TYPE_FUNC_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, op) == 0) continue;
        if (MLIR_GetOpAttr(ctx, op, MLIR_KEY_LLVM_LINKAGE) == MLIR_INVALID_HANDLE) continue;
        n_fns++;
    }
    if (n_fns == 0) return;

    IpcpFn *fns = (IpcpFn *)calloc(n_fns, sizeof(IpcpFn));
    size_t hcap = 16;
    while (hcap < n_fns * 2) hcap *= 2;
    size_t hmask = hcap - 1;
    int32_t *htab = (int32_t *)malloc(hcap * sizeof(int32_t));
    for (size_t i = 0; i < hcap; i++) htab[i] = -1;

    size_t fi = 0;
    for (size_t i = 0; i < n_mod; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
        if (ot != OP_TYPE_LLVM_FUNC && ot != OP_TYPE_FUNC_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, op) == 0) continue;
        if (MLIR_GetOpAttr(ctx, op, MLIR_KEY_LLVM_LINKAGE) == MLIR_INVALID_HANDLE) continue;
        MLIR_RegionHandle r = MLIR_GetOpRegion(ctx, op, 0);
        if (MLIR_GetRegionNumBlocks(ctx, r) == 0) continue;
        string nm = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_SYM_NAME));
        if (!nm.size) continue;
        MLIR_BlockHandle entry = MLIR_GetRegionBlock(ctx, r, 0);
        size_t na = MLIR_GetBlockNumArgs(ctx, entry);
        fns[fi].fn = op;
        fns[fi].name = nm;
        fns[fi].n_args = (uint32_t)na;
        for (size_t a = 0; a < na && a < 16; a++) {
            MLIR_TypeHandle aty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, entry, a));
            if (MLIR_GetTypeKind(ctx, aty) == MLIR_TYPE_KIND_INTEGER) {
                uint32_t w = (uint32_t)MLIR_GetTypeWidth(ctx, aty);
                if (w >= 1 && w <= 64) { fns[fi].width[a] = w; continue; }
            }
            fns[fi].state[a] = 2; // non-integer: ignore
        }
        size_t s = (size_t)(ipcp_hash(nm) & hmask);
        while (htab[s] >= 0) s = (s + 1) & hmask;
        htab[s] = (int32_t)fi;
        fi++;
    }
    n_fns = fi;
    if (n_fns == 0) { free(fns); free(htab); return; }

    // 2. Scan all ops in all functions and global initializers for ADDRESSOF and direct CALLs.
    for (size_t mi = 0; mi < n_mod; mi++) {
        MLIR_OpHandle top = MLIR_GetBlockOp(ctx, mb, mi);
        size_t nr = MLIR_GetOpNumRegions(ctx, top);
        for (size_t ri = 0; ri < nr; ri++) {
            MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, top, ri);
            size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, blk);
                for (size_t oi = 0; oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    if (ot == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                        string gn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_GLOBAL_NAME));
                        if (!gn.size) continue;
                        size_t s = (size_t)(ipcp_hash(gn) & hmask);
                        while (htab[s] >= 0) {
                            if (ipcp_str_eq(fns[htab[s]].name, gn)) {
                                fns[htab[s]].addr_taken = true;
                                break;
                            }
                            s = (s + 1) & hmask;
                        }
                    } else if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                        string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                        if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                        if (!cn.size) continue;
                        size_t s = (size_t)(ipcp_hash(cn) & hmask);
                        int32_t idx = -1;
                        while (htab[s] >= 0) {
                            if (ipcp_str_eq(fns[htab[s]].name, cn)) { idx = htab[s]; break; }
                            s = (s + 1) & hmask;
                        }
                        if (idx < 0) continue;
                        IpcpFn *f = &fns[idx];
                        f->n_calls++;
                        size_t nops = MLIR_GetOpNumOperands(ctx, op);
                        if (nops != f->n_args) {
                            for (size_t a = 0; a < 16; a++) f->state[a] = 2;
                            continue;
                        }
                        for (size_t a = 0; a < nops && a < 16; a++) {
                            if (f->state[a] == 2) continue;
                            int64_t cv = 0;
                            if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, op, a), &cv, NULL)) {
                                int64_t sc = cf_sext(cv, (int)f->width[a]);
                                if (f->state[a] == 0) {
                                    f->min_v[a] = f->max_v[a] = sc;
                                    f->state[a] = 1;
                                } else {
                                    if (sc < f->min_v[a]) f->min_v[a] = sc;
                                    if (sc > f->max_v[a]) f->max_v[a] = sc;
                                }
                            } else {
                                f->state[a] = 2;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Apply constant substitution and range-based ICMP folding to each eligible static function.
    MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
    for (size_t i = 0; i < n_fns; i++) {
        IpcpFn *f = &fns[i];
        if (f->addr_taken || f->n_calls == 0 || f->n_args == 0) continue;
        MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, f->fn, 0);
        size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
        if (nb == 0) continue;
        MLIR_BlockHandle entry = MLIR_GetRegionBlock(ctx, reg, 0);
        size_t lim_a = f->n_args < 16 ? f->n_args : 16;
        bool has_range = false;
        for (size_t a = 0; a < lim_a; a++) {
            if (f->state[a] != 1) continue;
            MLIR_ValueHandle arg = MLIR_GetBlockArg(ctx, entry, a);
            if (f->min_v[a] == f->max_v[a]) {
                MLIR_TypeHandle aty = MLIR_GetValueType(ctx, arg);
                MLIR_ValueHandle cv = cf_make_int_const(ctx, entry, 0, aty, f->min_v[a]);
                MLIR_ReplaceAllUsesOfValue(ctx, arg, cv);
            } else {
                has_range = true;
            }
        }
        if (!has_range) continue;

        // Fold `icmp pred (arg [+- K]), C` when provably constant across `[min_v..max_v]`.
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
            for (size_t oi = 0; oi < MLIR_GetBlockNumOps(ctx, blk); ) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
                if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_ICMP) { oi++; continue; }
                MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
                int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
                if (pred < 0 || pred > 5) { oi++; continue; } // eq, ne, slt, sle, sgt, sge
                MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, op, 0);
                MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, op, 1);
                int64_t c1 = 0;
                if (!cf_get_int_const(ctx, o1, &c1, NULL)) { oi++; continue; }

                MLIR_ValueHandle base_v = o0;
                int64_t delta = 0;
                MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, o0);
                if (d0 != MLIR_INVALID_HANDLE) {
                    MLIR_OpType dt = MLIR_GetOpType(ctx, d0);
                    int64_t kc = 0;
                    if ((dt == OP_TYPE_LLVM_ADD || dt == OP_TYPE_LLVM_SUB) &&
                        cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d0, 1), &kc, NULL)) {
                        base_v = MLIR_GetOpOperand(ctx, d0, 0);
                        MLIR_TypeHandle bt = MLIR_GetValueType(ctx, base_v);
                        int bw = (MLIR_GetTypeKind(ctx, bt) == MLIR_TYPE_KIND_INTEGER) ? (int)MLIR_GetTypeWidth(ctx, bt) : 0;
                        if (bw > 0 && bw <= 64) {
                            int64_t sk = cf_sext(kc, bw);
                            delta = (dt == OP_TYPE_LLVM_ADD) ? sk : -sk;
                        }
                    }
                }
                int matched = -1;
                for (size_t a = 0; a < lim_a; a++) {
                    if (f->state[a] == 1 && f->min_v[a] < f->max_v[a] &&
                        MLIR_GetBlockArg(ctx, entry, a) == base_v) {
                        matched = (int)a; break;
                    }
                }
                if (matched < 0) { oi++; continue; }
                int w = (int)f->width[matched];
                if (w < 8 || w > 64) { oi++; continue; }
                int64_t wmin = (w == 64) ? INT64_MIN : -(1ll << (w - 1));
                int64_t wmax = (w == 64) ? INT64_MAX :  ((1ll << (w - 1)) - 1ll);
                // Guard against overflow when applying delta.
                if (delta > 0 && (f->max_v[matched] > wmax - delta)) { oi++; continue; }
                if (delta < 0 && (f->min_v[matched] < wmin - delta)) { oi++; continue; }
                int64_t rlo = f->min_v[matched] + delta;
                int64_t rhi = f->max_v[matched] + delta;
                int64_t sc = cf_sext(c1, w);
                int res_bit = -1;
                if (pred == 0 /*eq*/)      { if (sc < rlo || sc > rhi) res_bit = 0; }
                else if (pred == 1 /*ne*/) { if (sc < rlo || sc > rhi) res_bit = 1; }
                else if (pred == 2 /*slt*/){ if (rhi < sc) res_bit = 1; else if (rlo >= sc) res_bit = 0; }
                else if (pred == 3 /*sle*/){ if (rhi <= sc) res_bit = 1; else if (rlo > sc) res_bit = 0; }
                else if (pred == 4 /*sgt*/){ if (rlo > sc) res_bit = 1; else if (rhi <= sc) res_bit = 0; }
                else if (pred == 5 /*sge*/){ if (rlo >= sc) res_bit = 1; else if (rhi < sc) res_bit = 0; }
                if (res_bit >= 0) {
                    MLIR_ValueHandle cv = cf_make_int_const(ctx, blk, oi, i1_ty, res_bit);
                    MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, op, 0), cv);
                    MLIR_DetachOp(ctx, op);
                    oi++; // skip newly inserted constant
                    continue;
                }
                oi++;
            }
        }
    }

    free(fns);
    free(htab);
}
