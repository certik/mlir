// LLVM-dialect optimization passes for -O1/-O2 (LICM).
// Plain C99 (no VLAs, no function pointers) so tinyC self-host compiles it.

#include "mlir_llvm_opt.h"
#include "mlir_llvm_dce.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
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
    case OP_TYPE_LLVM_ICMP:
    case OP_TYPE_LLVM_FCMP: {
        // Do not hoist a compare that fuses with a same-block cond_br/select:
        // hoisting breaks cmp+b.cc/csel fusion, emits cset in the preheader,
        // and creates a live-across-loop i1 that often spills in large loops.
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        if (MLIR_GetValueNumUses(ctx, r) == 1) {
            MLIR_OpHandle u = MLIR_GetValueUseOwner(ctx, r, 0, NULL);
            MLIR_OpType ut = MLIR_GetOpType(ctx, u);
            if ((ut == OP_TYPE_LLVM_COND_BR || ut == OP_TYPE_LLVM_SELECT) &&
                MLIR_GetOpParentBlock(ctx, u) == MLIR_GetOpParentBlock(ctx, op))
                return false;
        }
        return true;
    }
    case OP_TYPE_LLVM_SELECT:
    case OP_TYPE_LLVM_FADD: case OP_TYPE_LLVM_FSUB: case OP_TYPE_LLVM_FMUL:
    case OP_TYPE_LLVM_FNEG: case OP_TYPE_LLVM_FPEXT: case OP_TYPE_LLVM_FPTRUNC:
    case OP_TYPE_LLVM_SITOFP: case OP_TYPE_LLVM_UITOFP:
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

typedef struct {
    string *names;
    size_t  n;
    size_t *ht;
    size_t  hmask;
} LicmNoEscGlobals;

static bool licm_is_noesc_global(const LicmNoEscGlobals *g, string name) {
    if (!g || g->n == 0 || !name.size) return false;
    if (name.str[0] == '@') { name.str++; name.size--; }
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < name.size; i++) { h ^= (uint8_t)name.str[i]; h *= 16777619u; }
    size_t slot = h & g->hmask;
    while (g->ht[slot]) {
        string s = g->names[g->ht[slot] - 1];
        if (s.size == name.size && memcmp(s.str, name.str, s.size) == 0) return true;
        slot = (slot + 1) & g->hmask;
    }
    return false;
}

static bool licm_get_addressof_global(MLIR_Context *ctx, MLIR_ValueHandle ptr, string *out) {
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, ptr);
    if (d == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, d) != OP_TYPE_LLVM_MLIR_ADDRESSOF) return false;
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, d, MLIR_KEY_GLOBAL_NAME);
    if (!a) a = MLIR_GetOpAttr(ctx, d, MLIR_KEY_VALUE);
    if (!a) return false;
    string s = MLIR_GetAttributeString(ctx, a);
    if (s.size && s.str[0] == '@') { s.str++; s.size--; }
    if (!s.size) return false;
    *out = s;
    return true;
}

static bool spec_call_is_local_only(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                    MLIR_OpHandle call_op, MLIR_BlockHandle caller_entry,
                                    uint32_t caller_local_mask, int depth);

static MLIR_ValueHandle licm_strip_ptr(MLIR_Context *ctx, MLIR_ValueHandle v) {
    for (int hop = 0; hop < 8; hop++) {
        MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
        if (d == MLIR_INVALID_HANDLE) break;
        MLIR_OpType t = MLIR_GetOpType(ctx, d);
        if ((t == OP_TYPE_LLVM_GEP || t == OP_TYPE_LLVM_BITCAST) &&
            MLIR_GetOpNumOperands(ctx, d) >= 1) {
            v = MLIR_GetOpOperand(ctx, d, 0);
            continue;
        }
        break;
    }
    return v;
}

static bool licm_alloca_non_escaping(MLIR_Context *ctx, MLIR_BlockHandle mod_blk,
                                     MLIR_ValueHandle aval, int depth) {
    if (!MLIR_HasContextDefUseTracking(ctx) || depth > 3) return false;
    for (MLIR_UseHandle u = MLIR_GetValueFirstUse(ctx, aval);
         u != MLIR_INVALID_HANDLE; u = MLIR_GetUseNext(ctx, u)) {
        MLIR_OpHandle uop = MLIR_GetUseOwner(ctx, u);
        size_t idx = MLIR_GetUseOperandIndex(ctx, u);
        MLIR_OpType ut = MLIR_GetOpType(ctx, uop);
        if (ut == OP_TYPE_LLVM_LOAD && idx == 0) continue;
        if (ut == OP_TYPE_LLVM_STORE && idx == 1) continue;
        if ((ut == OP_TYPE_LLVM_GEP || ut == OP_TYPE_LLVM_BITCAST) && idx == 0 &&
            MLIR_GetOpNumResults(ctx, uop) == 1) {
            if (!licm_alloca_non_escaping(ctx, mod_blk, MLIR_GetOpResult(ctx, uop, 0), depth + 1))
                return false;
            continue;
        }
        if (ut == OP_TYPE_LLVM_CALL || ut == OP_TYPE_FUNC_CALL) {
            if (spec_call_is_local_only(ctx, mod_blk, uop, MLIR_INVALID_HANDLE, 0, 0))
                continue;
        }
        return false;
    }
    return true;
}

static bool licm_op_clobbers_nonlocal(MLIR_Context *ctx, MLIR_BlockHandle mod_blk,
                                      MLIR_OpHandle op) {
    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
    if (ot == OP_TYPE_LLVM_UNREACHABLE) return true;
    if (ot == OP_TYPE_LLVM_STORE) {
        MLIR_ValueHandle base = licm_strip_ptr(ctx, MLIR_GetOpOperand(ctx, op, 1));
        MLIR_OpHandle bd = MLIR_GetValueDefiningOp(ctx, base);
        if (bd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, bd) == OP_TYPE_LLVM_ALLOCA &&
            licm_alloca_non_escaping(ctx, mod_blk, base, 0))
            return false;
        return true;
    }
    if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
        if (!spec_call_is_local_only(ctx, mod_blk, op, MLIR_INVALID_HANDLE, 0, 0))
            return true;
        // Verify any local-alloca argument passed to this call is non-escaping.
        size_t nop = MLIR_GetOpNumOperands(ctx, op);
        for (size_t k = 0; k < nop; k++) {
            MLIR_ValueHandle base = licm_strip_ptr(ctx, MLIR_GetOpOperand(ctx, op, k));
            MLIR_OpHandle bd = MLIR_GetValueDefiningOp(ctx, base);
            if (bd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, bd) == OP_TYPE_LLVM_ALLOCA &&
                !licm_alloca_non_escaping(ctx, mod_blk, base, 0))
                return true;
        }
        return false;
    }
    return false;
}

static void licm_func(MLIR_Context *ctx, MLIR_OpHandle fn, const LicmNoEscGlobals *noesc) {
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
        MLIR_OpType pre_tt = MLIR_GetOpType(ctx, pre_term);
        bool pre_is_cond = (pre_tt == OP_TYPE_LLVM_COND_BR);
        if (pre_tt != OP_TYPE_LLVM_BR && !pre_is_cond) continue;
        bool hdr_has_call = false;
        {
            size_t hno = MLIR_GetBlockNumOps(ctx, blks[hdr]);
            for (size_t hi = 0; hi < hno; hi++) {
                MLIR_OpType hot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blks[hdr], hi));
                if (hot == OP_TYPE_LLVM_CALL || hot == OP_TYPE_FUNC_CALL) { hdr_has_call = true; break; }
            }
        }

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

        // Check whether this natural loop is call-free (for non-escaped global load hoisting).
        bool loop_has_call = false;
        if (noesc && noesc->n > 0) {
            for (size_t b = 0; b < nb && !loop_has_call; b++) {
                if (!in_loop_blk[b]) continue;
                size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                for (size_t i = 0; i < no; i++) {
                    MLIR_OpType ot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blks[b], i));
                    if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) { loop_has_call = true; break; }
                }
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
                    bool is_hoist = !pre_is_cond && licm_is_hoistable(ctx, op);
                    // Hoist loads from non-escaped internal globals in call-free loops
                    // when no store in the loop writes to that global.
                    if (!is_hoist && !pre_is_cond && !loop_has_call && noesc && noesc->n > 0 &&
                        MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_LOAD &&
                        MLIR_GetOpNumResults(ctx, op) == 1 &&
                        MLIR_GetOpNumAttributes(ctx, op) == 0) {
                        string gname;
                        if (licm_get_addressof_global(ctx, MLIR_GetOpOperand(ctx, op, 0), &gname) &&
                            licm_is_noesc_global(noesc, gname)) {
                            bool written = false;
                            for (size_t b2 = 0; b2 < nb && !written; b2++) {
                                if (!in_loop_blk[b2]) continue;
                                size_t no2 = MLIR_GetBlockNumOps(ctx, blks[b2]);
                                for (size_t i2 = 0; i2 < no2; i2++) {
                                    MLIR_OpHandle o2 = MLIR_GetBlockOp(ctx, blks[b2], i2);
                                    if (MLIR_GetOpType(ctx, o2) != OP_TYPE_LLVM_STORE) continue;
                                    string sg;
                                    if (licm_get_addressof_global(ctx, MLIR_GetOpOperand(ctx, o2, 1), &sg) &&
                                        sg.size == gname.size && memcmp(sg.str, gname.str, sg.size) == 0) {
                                        written = true; break;
                                    }
                                }
                            }
                            if (!written) {
                                // Ensure the defining addressof is outside the loop (hoist it first if needed).
                                MLIR_OpHandle adef = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
                                if (adef != MLIR_INVALID_HANDLE && vset_has(&in_loop, MLIR_GetOpOperand(ctx, op, 0))) {
                                    MLIR_BlockHandle ab = MLIR_GetOpParentBlock(ctx, adef);
                                    MLIR_DetachOp(ctx, adef);
                                    size_t ins_pos = MLIR_GetBlockNumOps(ctx, blks[pre]) - 1;
                                    MLIR_InsertBlockOpAtIndex(ctx, blks[pre], adef, ins_pos);
                                    vset_del(&in_loop, MLIR_GetOpResult(ctx, adef, 0));
                                    if (ab == blks[b] && i > 0) i--;
                                }
                                is_hoist = true;
                            }
                        }
                    }
                    if (!is_hoist && !hdr_has_call && nb <= 192 && MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                        // Only hoist ADDRESSOF if block `b` is not solely fed by a call-containing block
                        // (avoid hoisting cold guard addresses like `dirty_cont` into hot prologues).
                        bool cold_call_only = (b != hdr && pred_off[b] < pred_off[b + 1]);
                        for (size_t pi = pred_off[b]; pi < pred_off[b + 1] && cold_call_only; pi++) {
                            size_t pb = preds[pi];
                            bool pb_has_call = false;
                            size_t pno = MLIR_GetBlockNumOps(ctx, blks[pb]);
                            for (size_t pk = 0; pk < pno; pk++) {
                                MLIR_OpType pot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blks[pb], pk));
                                if (pot == OP_TYPE_LLVM_CALL || pot == OP_TYPE_FUNC_CALL) { pb_has_call = true; break; }
                            }
                            if (!pb_has_call) cold_call_only = false;
                        }
                        if (!cold_call_only) is_hoist = true;
                    }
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
        if (!pre_is_cond) {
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
                                        MLIR_EraseOp(ctx, acc_loads[li]);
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
                                    MLIR_EraseOp(ctx, st_op);
                                    MLIR_EraseOp(ctx, pre_st);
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
                               (nb <= 192 && ot == OP_TYPE_LLVM_MLIR_ADDRESSOF));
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
                        MLIR_EraseOp(ctx, op);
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

    // 4. Single-use cold load sinking (nb <= 256):
    // If a non-volatile `llvm.load` in block D is used exclusively in a single
    // strictly-dominated block U != D that does not post-dominate D and is not
    // in an inner loop below D, and no store or non-readonly call can execute
    // between the load in D and its first use in U, sink the load (and its
    // single-use GEP, if defined in D) into U.
    if (nb <= 256) {
        MLIR_BlockHandle mod_blk = MLIR_GetOpParentBlock(ctx, fn);
        uint8_t *blk_clob = (uint8_t *)calloc(nb, 1);
        uint8_t *blk_clob_nl = (uint8_t *)calloc(nb, 1);
        for (size_t b = 0; b < nb; b++) {
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                if (ot == OP_TYPE_LLVM_STORE || ot == OP_TYPE_LLVM_UNREACHABLE) {
                    blk_clob[b] = 1;
                } else if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                    MLIR_AttributeHandle ca = MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE);
                    if (!ca) ca = MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE_NAME);
                    string cn = ca ? MLIR_GetAttributeString(ctx, ca) : (string){0};
                    if (cn.size && cn.str[0] == '@') { cn.str++; cn.size--; }
                    bool ro = (cn.size == 6 && (memcmp(cn.str, "memcmp", 6) == 0 ||
                                                memcmp(cn.str, "strcmp", 6) == 0 ||
                                                memcmp(cn.str, "strlen", 6) == 0)) ||
                              (cn.size == 11 && (memcmp(cn.str, "base_memcmp", 11) == 0 ||
                                                 memcmp(cn.str, "base_strcmp", 11) == 0 ||
                                                 memcmp(cn.str, "base_strlen", 11) == 0));
                    if (!ro) blk_clob[b] = 1;
                }
                if (!blk_clob_nl[b] && licm_op_clobbers_nonlocal(ctx, mod_blk, op))
                    blk_clob_nl[b] = 1;
                if (blk_clob[b] && blk_clob_nl[b]) break;
            }
        }
        uint8_t *vis_s = (uint8_t *)malloc(nb);
        for (size_t d = 0; d < nb; d++) {
            size_t i = 0;
            while (i + 1 < MLIR_GetBlockNumOps(ctx, blks[d])) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[d], i);
                if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_LOAD ||
                    MLIR_GetOpNumResults(ctx, op) != 1 ||
                    MLIR_GetOpNumAttributes(ctx, op) != 0) {
                    i++; continue;
                }
                MLIR_ValueHandle lbase = licm_strip_ptr(ctx, MLIR_GetOpOperand(ctx, op, 0));
                MLIR_OpHandle lbd = MLIR_GetValueDefiningOp(ctx, lbase);
                bool load_nonlocal = !(lbd != MLIR_INVALID_HANDLE &&
                                       MLIR_GetOpType(ctx, lbd) == OP_TYPE_LLVM_ALLOCA);
                const uint8_t *clob_arr = load_nonlocal ? blk_clob_nl : blk_clob;
                MLIR_ValueHandle lv = MLIR_GetOpResult(ctx, op, 0);
                // Find unique use block `u_idx != d`.
                size_t u_idx = nb;
                bool multi_blk = false;
                size_t first_use_idx = ~(size_t)0;
                for (size_t b = 0; b < nb && !multi_blk; b++) {
                    size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                    for (size_t k = 0; k < no; k++) {
                        MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blks[b], k);
                        bool used = false;
                        size_t unop = MLIR_GetOpNumOperands(ctx, uop);
                        for (size_t m = 0; m < unop; m++)
                            if (MLIR_GetOpOperand(ctx, uop, m) == lv) { used = true; break; }
                        if (!used && k + 1 == no) {
                            size_t uns = MLIR_GetOpNumSuccessors(ctx, uop);
                            for (size_t s = 0; s < uns && !used; s++) {
                                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, uop, s);
                                for (size_t m = 0; m < nso; m++)
                                    if (MLIR_GetOpSuccessorOperand(ctx, uop, s, m) == lv) { used = true; break; }
                            }
                        }
                        if (used) {
                            if (u_idx == nb) { u_idx = b; first_use_idx = k; }
                            else if (u_idx != b) { multi_blk = true; break; }
                        }
                    }
                }
                if (multi_blk || u_idx == nb || u_idx == d) { i++; continue; }
                // Require `d` strictly dominates `u_idx`.
                if (!(dom[u_idx * words + (d >> 6)] & (1ull << (d & 63)))) { i++; continue; }
                // Require no clobber in `d` after `op`.
                bool clob = false;
                size_t d_no = MLIR_GetBlockNumOps(ctx, blks[d]);
                for (size_t k = i + 1; k < d_no; k++) {
                    MLIR_OpHandle dop = MLIR_GetBlockOp(ctx, blks[d], k);
                    if (load_nonlocal) {
                        if (licm_op_clobbers_nonlocal(ctx, mod_blk, dop)) { clob = true; break; }
                    } else {
                        MLIR_OpType dot = MLIR_GetOpType(ctx, dop);
                        if (dot == OP_TYPE_LLVM_STORE || dot == OP_TYPE_LLVM_CALL ||
                            dot == OP_TYPE_FUNC_CALL || dot == OP_TYPE_LLVM_UNREACHABLE) {
                            clob = true; break;
                        }
                    }
                }
                if (clob) { i++; continue; }
                // Try sinking into `u_idx`, or if blocked by an intervening clobber (e.g. a
                // cold call before the use), walk up strict dominators `idom(target)` while
                // `target != d` to sink into a dominating cold guard block!
                size_t sink_b = u_idx;
                bool can_sink = false;
                for (int hop = 0; hop < 4 && sink_b != d; hop++) {
                    bool clob_u = false;
                    if (sink_b == u_idx) {
                        for (size_t k = 0; k < first_use_idx; k++) {
                            MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blks[sink_b], k);
                            if (load_nonlocal) {
                                if (licm_op_clobbers_nonlocal(ctx, mod_blk, uop)) { clob_u = true; break; }
                            } else {
                                MLIR_OpType uot = MLIR_GetOpType(ctx, uop);
                                if (uot == OP_TYPE_LLVM_STORE || uot == OP_TYPE_LLVM_CALL ||
                                    uot == OP_TYPE_FUNC_CALL || uot == OP_TYPE_LLVM_UNREACHABLE) {
                                    clob_u = true; break;
                                }
                            }
                        }
                    }
                    bool ok_path = !clob_u;
                    if (ok_path) {
                        memset(vis_s, 0, nb);
                        size_t sp_s = 0;
                        for (size_t pi = pred_off[sink_b]; pi < pred_off[sink_b + 1]; pi++) {
                            size_t p = preds[pi];
                            if (p == sink_b) { ok_path = false; break; }
                            if (p != d && !vis_s[p]) { vis_s[p] = 1; stack[sp_s++] = p; }
                        }
                        while (sp_s > 0 && ok_path) {
                            size_t cur = stack[--sp_s];
                            if (clob_arr[cur]) { ok_path = false; break; }
                            for (size_t pi = pred_off[cur]; pi < pred_off[cur + 1]; pi++) {
                                size_t p = preds[pi];
                                if (p == sink_b) { ok_path = false; break; }
                                if (p != d && !vis_s[p]) { vis_s[p] = 1; stack[sp_s++] = p; }
                            }
                        }
                    }
                    if (ok_path) {
                        // Require `sink_b` does NOT post-dominate `d`.
                        memset(vis_s, 0, nb);
                        size_t sp_s = 0;
                        vis_s[d] = 1; stack[sp_s++] = d;
                        bool avoids_u = false;
                        while (sp_s > 0 && !avoids_u) {
                            size_t cur = stack[--sp_s];
                            size_t cno = MLIR_GetBlockNumOps(ctx, blks[cur]);
                            if (cno == 0) { avoids_u = true; break; }
                            MLIR_OpHandle ct = MLIR_GetBlockOp(ctx, blks[cur], cno - 1);
                            MLIR_OpType ctt = MLIR_GetOpType(ctx, ct);
                            if (ctt == OP_TYPE_LLVM_RETURN || ctt == OP_TYPE_FUNC_RETURN) {
                                avoids_u = true; break;
                            }
                            size_t cns = MLIR_GetOpNumSuccessors(ctx, ct);
                            for (size_t s = 0; s < cns; s++) {
                                uintptr_t tk = (uintptr_t)MLIR_GetOpSuccessor(ctx, ct, s);
                                size_t slot = (tk * 1099511628211ull) & bhmask;
                                size_t si = nb;
                                while (bhk[slot]) {
                                    if (bhk[slot] == tk) { si = bhv[slot]; break; }
                                    slot = (slot + 1) & bhmask;
                                }
                                if (si == sink_b || si >= nb) continue;
                                if (si == d) { avoids_u = true; break; }
                                if (!vis_s[si]) { vis_s[si] = 1; stack[sp_s++] = si; }
                            }
                        }
                        if (avoids_u) { can_sink = true; break; }
                    }
                    // Find immediate dominator of `sink_b` (strict dom dominated by all other strict doms).
                    size_t next_id = nb;
                    for (size_t cand = 0; cand < nb; cand++) {
                        if (cand == sink_b) continue;
                        if (!(dom[sink_b * words + (cand >> 6)] & (1ull << (cand & 63)))) continue;
                        if (!(dom[cand * words + (d >> 6)] & (1ull << (d & 63)))) continue;
                        if (next_id == nb || (dom[cand * words + (next_id >> 6)] & (1ull << (next_id & 63))))
                            next_id = cand;
                    }
                    if (next_id == nb || next_id == d) break;
                    sink_b = next_id;
                }
                if (!can_sink) { i++; continue; }
                // Sink `op` to start of `sink_b`!
                MLIR_DetachOp(ctx, op);
                MLIR_InsertBlockOpAtIndex(ctx, blks[sink_b], op, 0);
                // Do not increment `i`: next op shifted into slot `i`.
            }
        }
        free(vis_s);
        free(blk_clob_nl);
        free(blk_clob);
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

    // Collect internal-linkage globals whose addresses are ONLY used directly as
    // pointer operands of `llvm.load`/`llvm.store` (never escaped to calls/GEPs/stores).
    LicmNoEscGlobals noesc = {0};
    string *gnames = (string *)malloc((n ? n : 1) * sizeof(string));
    uint8_t *gesc = (uint8_t *)calloc(n ? n : 1, 1);
    size_t ng = 0;
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_MLIR_GLOBAL) continue;
        MLIR_AttributeHandle la = MLIR_GetOpAttr(ctx, op, MLIR_KEY_LINKAGE);
        if (la == MLIR_INVALID_HANDLE) la = MLIR_GetOpAttr(ctx, op, MLIR_KEY_LLVM_LINKAGE);
        if (la == MLIR_INVALID_HANDLE) continue;
        string ls = MLIR_GetAttributeAsString(ctx, la);
        if (ls.size < 23 || memcmp(ls.str, "#llvm.linkage<internal>", 23) != 0) continue;
        MLIR_AttributeHandle sa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME);
        if (sa == MLIR_INVALID_HANDLE) continue;
        string sn = MLIR_GetAttributeString(ctx, sa);
        if (sn.size && sn.str[0] == '@') { sn.str++; sn.size--; }
        if (!sn.size) continue;
        gnames[ng++] = sn;
    }
    if (ng > 0) {
        size_t hcap = 16;
        while (hcap < ng * 2) hcap *= 2;
        size_t *ht = (size_t *)calloc(hcap, sizeof(size_t));
        size_t hmask = hcap - 1;
        for (size_t i = 0; i < ng; i++) {
            uint32_t h = 2166136261u;
            for (size_t k = 0; k < gnames[i].size; k++) { h ^= (uint8_t)gnames[i].str[k]; h *= 16777619u; }
            size_t slot = h & hmask;
            while (ht[slot]) slot = (slot + 1) & hmask;
            ht[slot] = i + 1;
        }
        // Scan all functions to mark any global whose addressof escapes.
        for (size_t fi = 0; fi < n; fi++) {
            MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, fi);
            MLIR_OpType ft = MLIR_GetOpType(ctx, fn);
            if ((ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) || MLIR_GetOpNumRegions(ctx, fn) == 0) continue;
            MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, fn, 0);
            size_t nb_f = MLIR_GetRegionNumBlocks(ctx, rg);
            // Collect addressof ops referencing any candidate internal global.
            for (size_t b = 0; b < nb_f; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, rg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                for (size_t oi = 0; oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    for (size_t k = 0; k < nop; k++) {
                        if ((ot == OP_TYPE_LLVM_LOAD && k == 0) || (ot == OP_TYPE_LLVM_STORE && k == 1))
                            continue;
                        string gn;
                        if (licm_get_addressof_global(ctx, MLIR_GetOpOperand(ctx, op, k), &gn)) {
                            uint32_t h = 2166136261u;
                            for (size_t c = 0; c < gn.size; c++) { h ^= (uint8_t)gn.str[c]; h *= 16777619u; }
                            size_t slot = h & hmask;
                            while (ht[slot]) {
                                size_t gi = ht[slot] - 1;
                                if (gnames[gi].size == gn.size && memcmp(gnames[gi].str, gn.str, gn.size) == 0) {
                                    gesc[gi] = 1; break;
                                }
                                slot = (slot + 1) & hmask;
                            }
                        }
                    }
                    if (oi + 1 == no) {
                        size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                        for (size_t s = 0; s < ns; s++) {
                            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                            for (size_t k = 0; k < nso; k++) {
                                string gn;
                                if (licm_get_addressof_global(ctx, MLIR_GetOpSuccessorOperand(ctx, op, s, k), &gn)) {
                                    uint32_t h = 2166136261u;
                                    for (size_t c = 0; c < gn.size; c++) { h ^= (uint8_t)gn.str[c]; h *= 16777619u; }
                                    size_t slot = h & hmask;
                                    while (ht[slot]) {
                                        size_t gi = ht[slot] - 1;
                                        if (gnames[gi].size == gn.size && memcmp(gnames[gi].str, gn.str, gn.size) == 0) {
                                            gesc[gi] = 1; break;
                                        }
                                        slot = (slot + 1) & hmask;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Compact non-escaped globals into `noesc`.
        size_t nne = 0;
        for (size_t i = 0; i < ng; i++) if (!gesc[i]) gnames[nne++] = gnames[i];
        free(ht);
        if (nne > 0) {
            size_t ncap = 16;
            while (ncap < nne * 2) ncap *= 2;
            noesc.names = gnames;
            noesc.n = nne;
            noesc.ht = (size_t *)calloc(ncap, sizeof(size_t));
            noesc.hmask = ncap - 1;
            for (size_t i = 0; i < nne; i++) {
                uint32_t h = 2166136261u;
                for (size_t k = 0; k < gnames[i].size; k++) { h ^= (uint8_t)gnames[i].str[k]; h *= 16777619u; }
                size_t slot = h & noesc.hmask;
                while (noesc.ht[slot]) slot = (slot + 1) & noesc.hmask;
                noesc.ht[slot] = i + 1;
            }
        }
    }

    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        MLIR_OpType ft = MLIR_GetOpType(ctx, fn);
        if (ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) continue;
        licm_func(ctx, fn, noesc.n ? &noesc : NULL);
    }
    free(noesc.ht);
    free(gesc);
    free(gnames);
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
// Value -> Value map for cloning during inlining.
// ---------------------------------------------------------------------------
typedef struct {
    uintptr_t *k;
    MLIR_ValueHandle *v;
    size_t cap, n;
} OptVMap;

static void opt_vmap_init(OptVMap *m, size_t want) {
    size_t cap = 32;
    while (cap < want * 2) cap *= 2;
    m->k = (uintptr_t *)calloc(cap, sizeof(uintptr_t));
    m->v = (MLIR_ValueHandle *)malloc(cap * sizeof(MLIR_ValueHandle));
    m->cap = cap;
    m->n = 0;
}

static void opt_vmap_free(OptVMap *m) {
    free(m->k); free(m->v);
    m->k = NULL; m->v = NULL; m->cap = 0; m->n = 0;
}

static void opt_vmap_put(OptVMap *m, MLIR_ValueHandle key, MLIR_ValueHandle val) {
    if ((m->n + 1) * 2 >= m->cap) {
        size_t ncap = m->cap * 2;
        uintptr_t *nk = (uintptr_t *)calloc(ncap, sizeof(uintptr_t));
        MLIR_ValueHandle *nv = (MLIR_ValueHandle *)malloc(ncap * sizeof(MLIR_ValueHandle));
        size_t mask = ncap - 1;
        for (size_t i = 0; i < m->cap; i++) {
            if (!m->k[i]) continue;
            size_t j = (m->k[i] * 1099511628211ull) & mask;
            while (nk[j]) j = (j + 1) & mask;
            nk[j] = m->k[i]; nv[j] = m->v[i];
        }
        free(m->k); free(m->v);
        m->k = nk; m->v = nv; m->cap = ncap;
    }
    uintptr_t k = (uintptr_t)key;
    size_t mask = m->cap - 1;
    size_t j = (k * 1099511628211ull) & mask;
    while (m->k[j]) {
        if (m->k[j] == k) { m->v[j] = val; return; }
        j = (j + 1) & mask;
    }
    m->k[j] = k; m->v[j] = val; m->n++;
}

static MLIR_ValueHandle opt_vmap_get(const OptVMap *m, MLIR_ValueHandle key) {
    uintptr_t k = (uintptr_t)key;
    if (!k || m->cap == 0) return key;
    size_t mask = m->cap - 1;
    size_t j = (k * 1099511628211ull) & mask;
    while (m->k[j]) {
        if (m->k[j] == k) return m->v[j];
        j = (j + 1) & mask;
    }
    return key;
}

// ---------------------------------------------------------------------------
// Small-function inliner on flat `llvm`-dialect CFGs.
// ---------------------------------------------------------------------------
typedef struct {
    string name;
    MLIR_OpHandle fn;
    size_t n_ops;
    size_t n_blocks;
    bool has_alloca;
    bool only_devirt;  // larger callee with indirect call: inline only if call passes addressof!
    bool is_fast_ret;  // larger callee with fast-path early return: defer to later rounds so small wrappers inline first!
    bool has_loop;     // callee contains a back-edge (loop): defer & avoid bloating looping callers!
    bool can_partial;    // entry block is pure + cond_br to a tiny call-free return arm (eligible for partial inlining)
    bool only_partial;   // too large for full inlining; only eligible for partial inlining
    bool need_const_arg; // medium callee with calls: inline only when call passes a constant arg (e.g. lua_callk, lua_settop)
    bool only_few_calls; // call-free loop-free internal helper (151..240 ops): inline only when <= 2 call sites
    bool has_call;       // callee contains at least one call op
    bool only_large_once;// multi-block callee with call-free fast path (e.g. luaD_precall): inline once into large dispatch caller
    uint8_t max_internal_calls; // internal-linkage callee inlineable only when total module call sites <= this (1 or 2)
} InlCand;

static bool inl_op_is_pure_for_partial(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (MLIR_GetOpNumRegions(ctx, op) > 0) return false;
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL ||
        t == OP_TYPE_LLVM_STORE || t == OP_TYPE_LLVM_ALLOCA ||
        t == OP_TYPE_LLVM_INTR_VASTART || t == OP_TYPE_LLVM_INTR_VAEND ||
        t == OP_TYPE_LLVM_INTR_VACOPY || t == OP_TYPE_LLVM_UNREACHABLE)
        return false;
    return true;
}

// Check if `val` is used as an operand of any op in `blk` (optionally ignoring
// `llvm.store(_, val)` init stores in `e0` when `ignore_store_ptr` is true).
static bool inl_val_used_in_block(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                  MLIR_ValueHandle val, bool ignore_store_ptr) {
    size_t no = MLIR_GetBlockNumOps(ctx, blk);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
        if (ignore_store_ptr && MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_STORE &&
            MLIR_GetOpNumOperands(ctx, op) == 2 &&
            MLIR_GetOpOperand(ctx, op, 1) == val &&
            MLIR_GetOpOperand(ctx, op, 0) != val)
            continue;
        size_t nop = MLIR_GetOpNumOperands(ctx, op);
        for (size_t k = 0; k < nop; k++)
            if (MLIR_GetOpOperand(ctx, op, k) == val) return true;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
        for (size_t si = 0; si < ns; si++) {
            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
            for (size_t k = 0; k < nso; k++)
                if (MLIR_GetOpSuccessorOperand(ctx, op, si, k) == val) return true;
        }
    }
    return false;
}

static bool inl_is_inline_mem_name(string name);

static bool inl_blk_is_fast_ret_leaf(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                     MLIR_BlockHandle e0, MLIR_BlockHandle sb,
                                     const MLIR_ValueHandle *slow_allocas, size_t n_sa,
                                     MLIR_OpHandle *out_ret_op) {
    if (blk == e0 || blk == sb || MLIR_GetBlockNumArgs(ctx, blk) != 0) return false;
    size_t bno = MLIR_GetBlockNumOps(ctx, blk);
    if (bno == 0 || bno > 16) return false;
    for (size_t k = 0; k + 1 < bno; k++) {
        MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, k);
        if (MLIR_GetOpNumRegions(ctx, sop) > 0) return false;
        MLIR_OpType kt = MLIR_GetOpType(ctx, sop);
        if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL) {
            string cn = opt_strip_at(opt_attr_str(ctx, sop, MLIR_KEY_CALLEE));
            if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, sop, MLIR_KEY_CALLEE_NAME));
            if (!cn.size || !inl_is_inline_mem_name(cn)) return false;
        } else if (kt == OP_TYPE_LLVM_ALLOCA || kt == OP_TYPE_LLVM_UNREACHABLE ||
                   kt == OP_TYPE_LLVM_INTR_VASTART || kt == OP_TYPE_LLVM_INTR_VAEND ||
                   kt == OP_TYPE_LLVM_INTR_VACOPY) {
            return false;
        }
    }
    if (n_sa > 0) {
        for (size_t k = 0; k < n_sa; k++)
            if (inl_val_used_in_block(ctx, blk, slow_allocas[k], false)) return false;
    }
    MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blk, bno - 1);
    MLIR_OpType tt = MLIR_GetOpType(ctx, term);
    if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) {
        if (out_ret_op) *out_ret_op = term;
        return true;
    }
    // Follow up to 2 empty 0-arg unconditional branches to a 1-op return block.
    MLIR_OpHandle cur_br = term;
    for (int hop = 0; hop < 2; hop++) {
        if (MLIR_GetOpType(ctx, cur_br) != OP_TYPE_LLVM_BR) return false;
        if (MLIR_GetOpNumSuccessorOperands(ctx, cur_br, 0) != 0) return false;
        MLIR_BlockHandle dst = MLIR_GetOpSuccessor(ctx, cur_br, 0);
        if (dst == e0 || dst == sb || MLIR_GetBlockNumArgs(ctx, dst) != 0) return false;
        if (MLIR_GetBlockNumOps(ctx, dst) != 1) return false;
        MLIR_OpHandle dop = MLIR_GetBlockOp(ctx, dst, 0);
        MLIR_OpType dt = MLIR_GetOpType(ctx, dop);
        if (dt == OP_TYPE_LLVM_RETURN || dt == OP_TYPE_FUNC_RETURN) {
            if (out_ret_op) *out_ret_op = dop;
            return true;
        }
        cur_br = dop;
    }
    return false;
}

// Check if `reg`'s entry block `e0` is pure (no calls/stores except dead init
// stores to slow-path-only allocas), <= 20 ops, ends in `cond_br`, and has a
// tiny call-free early-return successor arm `fast_si` (1 guard: `e0 -> sb`,
// 2 guards: `e0 -> mid_blk -> rb`, or 2-arm fast diamond: `e0 -> mid_blk -> {sb0, sb1}`
// signaled via `*out_mid_fast_si = 2`, e.g. SQLite `sqlite3_str_append`).
static bool inl_find_fast_ret_arm(MLIR_Context *ctx, MLIR_RegionHandle reg,
                                  size_t *out_fast_si, MLIR_BlockHandle *out_ret_blk,
                                  MLIR_BlockHandle *out_mid_blk, size_t *out_mid_fast_si) {
    if (out_mid_blk) *out_mid_blk = MLIR_INVALID_HANDLE;
    if (out_mid_fast_si) *out_mid_fast_si = 0;
    MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
    size_t e0n = MLIR_GetBlockNumOps(ctx, e0);
    if (e0n < 2 || e0n > 20) return false;
    MLIR_OpHandle et = MLIR_GetBlockOp(ctx, e0, e0n - 1);
    if (MLIR_GetOpType(ctx, et) != OP_TYPE_LLVM_COND_BR) return false;
    MLIR_ValueHandle slow_allocas[4];
    size_t n_sa = 0;
    for (size_t i = 0; i + 1 < e0n; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, e0, i);
        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
        if (ot == OP_TYPE_LLVM_ALLOCA) {
            if (n_sa >= 4 || MLIR_GetOpNumResults(ctx, op) != 1) return false;
            MLIR_ValueHandle av = MLIR_GetOpResult(ctx, op, 0);
            if (inl_val_used_in_block(ctx, e0, av, true)) return false;
            slow_allocas[n_sa++] = av;
            continue;
        }
        if (ot == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, op) == 2) {
            MLIR_ValueHandle ptr = MLIR_GetOpOperand(ctx, op, 1);
            bool is_sa = false;
            for (size_t k = 0; k < n_sa; k++)
                if (slow_allocas[k] == ptr) { is_sa = true; break; }
            if (is_sa) continue;
            return false;
        }
        if (!inl_op_is_pure_for_partial(ctx, op)) return false;
    }
    // Check symmetric 2-branch fast-return guards: BOTH successors of `e0` are small
    // pure `cond_br` guards that each have a fast-return leaf (e.g. Lua `classend`
    // handling BOTH `'%'` -> `p+1` and `default` -> `p` inline, leaving only `'['`
    // and errors out-of-line). Signaled via `*out_mid_fast_si = 3`.
    if (MLIR_GetOpNumSuccessorOperands(ctx, et, 0) == 0 &&
        MLIR_GetOpNumSuccessorOperands(ctx, et, 1) == 0) {
        MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, et, 0);
        MLIR_BlockHandle s1 = MLIR_GetOpSuccessor(ctx, et, 1);
        if (s0 != e0 && s1 != e0 && s0 != s1 &&
            MLIR_GetBlockNumArgs(ctx, s0) == 0 && MLIR_GetBlockNumArgs(ctx, s1) == 0) {
            MLIR_BlockHandle sbs[2] = { s0, s1 };
            size_t fsi[2] = { 99, 99 };
            MLIR_BlockHandle flf[2] = { MLIR_INVALID_HANDLE, MLIR_INVALID_HANDLE };
            bool both_ok = true;
            for (int arm = 0; arm < 2 && both_ok; arm++) {
                MLIR_BlockHandle sb = sbs[arm];
                size_t sno = MLIR_GetBlockNumOps(ctx, sb);
                if (sno == 0 || sno > 14) { both_ok = false; break; }
                for (size_t k = 0; k + 1 < sno; k++) {
                    if (!inl_op_is_pure_for_partial(ctx, MLIR_GetBlockOp(ctx, sb, k))) { both_ok = false; break; }
                }
                if (!both_ok) break;
                if (n_sa > 0) {
                    for (size_t k = 0; k < n_sa; k++)
                        if (inl_val_used_in_block(ctx, sb, slow_allocas[k], false)) { both_ok = false; break; }
                }
                if (!both_ok) break;
                MLIR_OpHandle st_op = MLIR_GetBlockOp(ctx, sb, sno - 1);
                if (MLIR_GetOpType(ctx, st_op) != OP_TYPE_LLVM_COND_BR) { both_ok = false; break; }
                bool found_leaf = false;
                for (size_t si2 = 0; si2 < 2; si2++) {
                    if (MLIR_GetOpNumSuccessorOperands(ctx, st_op, si2) != 0) continue;
                    MLIR_BlockHandle lf = MLIR_GetOpSuccessor(ctx, st_op, si2);
                    if (lf == s0 || lf == s1) continue;
                    if (inl_blk_is_fast_ret_leaf(ctx, lf, e0, sb, slow_allocas, n_sa, NULL)) {
                        fsi[arm] = si2;
                        flf[arm] = lf;
                        found_leaf = true;
                        break;
                    }
                }
                if (!found_leaf) both_ok = false;
            }
            if (both_ok) {
                if (out_fast_si) *out_fast_si = fsi[0] | (fsi[1] << 2);
                if (out_mid_blk) *out_mid_blk = s0;
                if (out_mid_fast_si) *out_mid_fast_si = 3;
                if (out_ret_blk) *out_ret_blk = flf[0];
                return true;
            }
        }
    }
    for (size_t si = 0; si < 2; si++) {
        if (MLIR_GetOpNumSuccessorOperands(ctx, et, si) != 0) continue;
        MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, et, si);
        if (sb == e0 || MLIR_GetBlockNumArgs(ctx, sb) != 0) continue;
        size_t sno = MLIR_GetBlockNumOps(ctx, sb);
        if (sno == 0 || sno > 14) continue;
        if (n_sa > 0) {
            bool uses_a = false;
            for (size_t k = 0; k < n_sa; k++)
                if (inl_val_used_in_block(ctx, sb, slow_allocas[k], false)) { uses_a = true; break; }
            if (uses_a) continue;
        }
        bool bad = false;
        bool sb_pure = (sno <= 14);
        for (size_t k = 0; k + 1 < sno; k++) {
            MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, sb, k);
            if (MLIR_GetOpNumRegions(ctx, sop) > 0) { bad = true; break; }
            MLIR_OpType kt = MLIR_GetOpType(ctx, sop);
            if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL) {
                string cn = opt_strip_at(opt_attr_str(ctx, sop, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, sop, MLIR_KEY_CALLEE_NAME));
                if (!cn.size || !inl_is_inline_mem_name(cn)) { bad = true; break; }
            } else if (kt == OP_TYPE_LLVM_ALLOCA || kt == OP_TYPE_LLVM_UNREACHABLE ||
                       kt == OP_TYPE_LLVM_INTR_VASTART || kt == OP_TYPE_LLVM_INTR_VAEND ||
                       kt == OP_TYPE_LLVM_INTR_VACOPY) { bad = true; break; }
            if (sb_pure && !inl_op_is_pure_for_partial(ctx, sop)) sb_pure = false;
        }
        if (bad) continue;
        MLIR_OpHandle st_op = MLIR_GetBlockOp(ctx, sb, sno - 1);
        MLIR_OpType st = MLIR_GetOpType(ctx, st_op);
        if (st == OP_TYPE_LLVM_RETURN || st == OP_TYPE_FUNC_RETURN) {
            if (out_fast_si) *out_fast_si = si;
            if (out_ret_blk) *out_ret_blk = MLIR_INVALID_HANDLE;
            return true;
        }
        if (st == OP_TYPE_LLVM_COND_BR && sb_pure) {
            // Check 2-arm fast diamond first: BOTH successors of `sb` are fast-return leaves
            // (e.g. SQLite `sqlite3_str_append` fast path: if (N != 0) memcpy; return;).
            if (MLIR_GetOpNumSuccessorOperands(ctx, st_op, 0) == 0 &&
                MLIR_GetOpNumSuccessorOperands(ctx, st_op, 1) == 0) {
                MLIR_BlockHandle d0 = MLIR_GetOpSuccessor(ctx, st_op, 0);
                MLIR_BlockHandle d1 = MLIR_GetOpSuccessor(ctx, st_op, 1);
                MLIR_OpHandle r0 = MLIR_INVALID_HANDLE, r1 = MLIR_INVALID_HANDLE;
                if (d0 != d1 &&
                    inl_blk_is_fast_ret_leaf(ctx, d0, e0, sb, slow_allocas, n_sa, &r0) &&
                    inl_blk_is_fast_ret_leaf(ctx, d1, e0, sb, slow_allocas, n_sa, &r1)) {
                    if (out_fast_si) *out_fast_si = si;
                    if (out_mid_blk) *out_mid_blk = sb;
                    if (out_mid_fast_si) *out_mid_fast_si = 2;
                    if (out_ret_blk) *out_ret_blk = d0;
                    return true;
                }
            }
            for (size_t si2 = 0; si2 < 2; si2++) {
                if (MLIR_GetOpNumSuccessorOperands(ctx, st_op, si2) != 0) continue;
                MLIR_BlockHandle sb2 = MLIR_GetOpSuccessor(ctx, st_op, si2);
                if (sb2 == e0 || sb2 == sb || MLIR_GetBlockNumArgs(ctx, sb2) != 0) continue;
                size_t s2no = MLIR_GetBlockNumOps(ctx, sb2);
                if (s2no == 0 || s2no > 10) continue;
                MLIR_OpType s2t = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, sb2, s2no - 1));
                if (s2t != OP_TYPE_LLVM_RETURN && s2t != OP_TYPE_FUNC_RETURN) continue;
                bool s2bad = false;
                for (size_t k = 0; k + 1 < s2no; k++) {
                    MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, sb2, k);
                    if (MLIR_GetOpNumRegions(ctx, sop) > 0) { s2bad = true; break; }
                    MLIR_OpType kt = MLIR_GetOpType(ctx, sop);
                    if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL ||
                        kt == OP_TYPE_LLVM_ALLOCA || kt == OP_TYPE_LLVM_UNREACHABLE ||
                        kt == OP_TYPE_LLVM_INTR_VASTART || kt == OP_TYPE_LLVM_INTR_VAEND ||
                        kt == OP_TYPE_LLVM_INTR_VACOPY) { s2bad = true; break; }
                }
                if (!s2bad && n_sa > 0) {
                    for (size_t k = 0; k < n_sa; k++)
                        if (inl_val_used_in_block(ctx, sb2, slow_allocas[k], false)) { s2bad = true; break; }
                }
                if (!s2bad) {
                    if (out_fast_si) *out_fast_si = si;
                    if (out_mid_blk) *out_mid_blk = sb;
                    if (out_mid_fast_si) *out_mid_fast_si = si2;
                    if (out_ret_blk) *out_ret_blk = sb2;
                    return true;
                }
            }
        }
        if (st == OP_TYPE_LLVM_BR) {
            MLIR_BlockHandle rb = MLIR_GetOpSuccessor(ctx, st_op, 0);
            size_t rno = (rb != e0 && rb != sb) ? MLIR_GetBlockNumOps(ctx, rb) : 0;
            size_t rna = (rno > 0) ? MLIR_GetBlockNumArgs(ctx, rb) : 99;
            if (rno >= 1 && rno <= 10 && sno + rno <= 18 && rna <= 2 &&
                MLIR_GetOpNumSuccessorOperands(ctx, st_op, 0) == rna) {
                MLIR_OpType rt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, rb, rno - 1));
                if (rt == OP_TYPE_LLVM_RETURN || rt == OP_TYPE_FUNC_RETURN) {
                    bool rbad = false;
                    for (size_t k = 0; k + 1 < rno; k++) {
                        MLIR_OpHandle rop = MLIR_GetBlockOp(ctx, rb, k);
                        if (MLIR_GetOpNumRegions(ctx, rop) > 0) { rbad = true; break; }
                        MLIR_OpType kt = MLIR_GetOpType(ctx, rop);
                        if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL ||
                            kt == OP_TYPE_LLVM_ALLOCA || kt == OP_TYPE_LLVM_UNREACHABLE ||
                            kt == OP_TYPE_LLVM_INTR_VASTART || kt == OP_TYPE_LLVM_INTR_VAEND ||
                            kt == OP_TYPE_LLVM_INTR_VACOPY) { rbad = true; break; }
                    }
                    if (!rbad && n_sa > 0) {
                        for (size_t k = 0; k < n_sa; k++)
                            if (inl_val_used_in_block(ctx, rb, slow_allocas[k], false)) { rbad = true; break; }
                    }
                    if (!rbad) {
                        if (out_fast_si) *out_fast_si = si;
                        if (out_ret_blk) *out_ret_blk = rb;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

static bool opt_fn_has_internal_linkage(MLIR_Context *ctx, MLIR_OpHandle fn) {
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_LINKAGE);
    if (a == MLIR_INVALID_HANDLE) a = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_LLVM_LINKAGE);
    if (a == MLIR_INVALID_HANDLE) return false;
    string s = MLIR_GetAttributeAsString(ctx, a);
    return s.size >= 23 && memcmp(s.str, "#llvm.linkage<internal>", 23) == 0;
}

static bool inl_is_inline_mem_name(string name) {
    return (name.size == 6 && (memcmp(name.str, "memcpy", 6) == 0 || memcmp(name.str, "memset", 6) == 0 ||
                               memcmp(name.str, "memcmp", 6) == 0 || memcmp(name.str, "strcmp", 6) == 0 ||
                               memcmp(name.str, "strlen", 6) == 0)) ||
           (name.size == 11 && (memcmp(name.str, "base_memcpy", 11) == 0 || memcmp(name.str, "base_memset", 11) == 0 ||
                                memcmp(name.str, "base_memcmp", 11) == 0 || memcmp(name.str, "base_strcmp", 11) == 0 ||
                                memcmp(name.str, "base_strlen", 11) == 0));
}

static bool inl_check_candidate(MLIR_Context *ctx, MLIR_OpHandle fn, InlCand *out) {
    memset(out, 0, sizeof(*out));
    if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) return false;
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return false;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb == 0) return false;
    string name = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
    if (name.size == 0) return false;
    if (name.size == 4 && memcmp(name.str, "main", 4) == 0) return false;
    if (name.size > 15 && memcmp(name.str, "__cold_outline_", 15) == 0) return false;
    if (name.size > 12 && memcmp(name.str, "__cold_slow_", 12) == 0) return false;
    if (name.size > 11 && memcmp(name.str, "__spec_ind_", 11) == 0) return false;
    // Never inline stdlib mem/str primitives: the native backends lower direct calls to
    // fast inline/overlapping sequences instead of byte-by-byte C loops.
    if (inl_is_inline_mem_name(name) ||
        (name.size == 7 && memcmp(name.str, "memmove", 7) == 0) ||
        (name.size == 12 && memcmp(name.str, "base_memmove", 12) == 0))
        return false;
    // Skip vararg functions.
    MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_FUNCTION_TYPE);
    if (fta != MLIR_INVALID_HANDLE) {
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, fta);
        if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, ft)) return false;
    }
    bool is_internal = opt_fn_has_internal_linkage(ctx, fn);
    bool can_partial = (nb >= 3) && inl_find_fast_ret_arm(ctx, reg, NULL, NULL, NULL, NULL);
    size_t max_nb = is_internal ? 160 : 44;
    size_t max_ops = is_internal ? 640 : 240;
    if (nb > max_nb) {
        if (!can_partial) return false;
        out->name = name; out->fn = fn; out->n_ops = 0; out->n_blocks = nb;
        out->has_alloca = false; out->only_devirt = false; out->is_fast_ret = true;
        out->has_loop = true; out->can_partial = true; out->only_partial = true;
        out->need_const_arg = false; out->only_few_calls = false;
        return true;
    }
    size_t total_ops = 0;
    bool has_alloca = false;
    bool has_agg_alloca = false;
    bool has_call = false;
    bool has_indirect_call = false;
    bool has_loop = false;
    bool blk_has_call[160] = {0};
    size_t n_real_calls = 0;
    MLIR_BlockHandle blk_arr[160];
    for (size_t b = 0; b < nb; b++) blk_arr[b] = MLIR_GetRegionBlock(ctx, reg, b);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = blk_arr[b];
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        total_ops += no;
        if (total_ops > max_ops) {
            if (!can_partial) return false;
            out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
            out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
            out->has_loop = true; out->can_partial = true; out->only_partial = true;
            out->need_const_arg = false; out->only_few_calls = false;
            return true;
        }
        if (no > 0 && !has_loop) {
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns && !has_loop; si++) {
                MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
                for (size_t pb = 0; pb <= b; pb++)
                    if (blk_arr[pb] == sb) { has_loop = true; break; }
            }
        }
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            if (MLIR_GetOpNumRegions(ctx, op) > 0) return false;
            MLIR_OpType t = MLIR_GetOpType(ctx, op);
            if (t == OP_TYPE_LLVM_INTR_VASTART || t == OP_TYPE_LLVM_INTR_VAEND ||
                t == OP_TYPE_LLVM_INTR_VACOPY || t == OP_TYPE_LLVM_UNREACHABLE)
                return false;
            if (t == OP_TYPE_LLVM_ALLOCA) {
                has_alloca = true;
                // Don't inline callees with large aggregate stack buffers (e.g. sqlite3CorruptError's
                // 600-byte log struct into moveToChild), which bloat hot callers' stack frames.
                MLIR_AttributeHandle ea = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
                if (ea != MLIR_INVALID_HANDLE) {
                    MLIR_TypeHandle ety = MLIR_GetAttributeTypeValue(ctx, ea);
                    MLIR_TypeKind ek = MLIR_GetTypeKind(ctx, ety);
                    if (ek == MLIR_TYPE_KIND_LLVM_STRUCT || ek == MLIR_TYPE_KIND_LLVM_ARRAY)
                        has_agg_alloca = true;
                    if (ek == MLIR_TYPE_KIND_LLVM_STRUCT && MLIR_GetTypeLLVMStructNumFields(ctx, ety) > 4)
                        return false;
                    if (ek == MLIR_TYPE_KIND_LLVM_ARRAY && MLIR_GetTypeNumElements(ctx, ety) >= 16)
                        return false;
                }
            }
            if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL) {
                has_call = true;
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                if (!cn.size) {
                    has_indirect_call = true;
                    blk_has_call[b] = true;
                    n_real_calls++;
                } else {
                    if (opt_str_eq(cn, name)) return false; // skip directly recursive callee
                    if (!inl_is_inline_mem_name(cn)) {
                        blk_has_call[b] = true;
                        n_real_calls++;
                    }
                }
            }
        }
    }
    bool only_devirt = false;
    bool is_fast_ret = false;
    bool need_const_arg = false;
    bool only_few_calls = false;
    bool only_large_once = false;
    // Detect fast-path early-return callee (e.g. CoreMark calc_func, Lua luaH_getint/luaH_getshortstr):
    // entry block ends in cond_br where one successor is a small call-free block (<= 14 ops)
    // ending in RETURN or an unconditional BR to a pure 1-op RETURN block.
    bool has_fast_ret = false;
    if (nb <= 28 && total_ops <= 200) {
        MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
        size_t e0n = MLIR_GetBlockNumOps(ctx, e0);
        if (e0n > 0) {
            MLIR_OpHandle et = MLIR_GetBlockOp(ctx, e0, e0n - 1);
            if (MLIR_GetOpType(ctx, et) == OP_TYPE_LLVM_COND_BR) {
                for (size_t si = 0; si < 2; si++) {
                    MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, et, si);
                    size_t sno = MLIR_GetBlockNumOps(ctx, sb);
                    if (sno > 0 && sno <= 14) {
                        MLIR_OpHandle st_op = MLIR_GetBlockOp(ctx, sb, sno - 1);
                        MLIR_OpType st = MLIR_GetOpType(ctx, st_op);
                        bool rets = (st == OP_TYPE_LLVM_RETURN || st == OP_TYPE_FUNC_RETURN);
                        if (!rets && st == OP_TYPE_LLVM_BR) {
                            MLIR_BlockHandle rb = MLIR_GetOpSuccessor(ctx, st_op, 0);
                            size_t rno = MLIR_GetBlockNumOps(ctx, rb);
                            if (rno == 1) {
                                MLIR_OpType rt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, rb, 0));
                                if (rt == OP_TYPE_LLVM_RETURN || rt == OP_TYPE_FUNC_RETURN) rets = true;
                            }
                        }
                        if (rets) {
                            bool sc = false;
                            for (size_t k = 0; k < sno; k++) {
                                MLIR_OpType kt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, sb, k));
                                if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL) { sc = true; break; }
                            }
                            if (!sc) { has_fast_ret = true; break; }
                        }
                    }
                }
            }
        }
    }
    // Check whether a call-free path exists from entry to return (BFS over <= 160 blocks).
    bool has_call_free_path = false;
    if (n_real_calls == 0) {
        has_call_free_path = true;
    } else if (!blk_has_call[0]) {
        bool vis[160] = {0};
        size_t q[160];
        size_t qh = 0, qt = 0;
        vis[0] = true;
        q[qt++] = 0;
        while (qh < qt && !has_call_free_path) {
            size_t u = q[qh++];
            MLIR_BlockHandle ub = blk_arr[u];
            size_t uno = MLIR_GetBlockNumOps(ctx, ub);
            if (uno == 0) continue;
            MLIR_OpHandle ut = MLIR_GetBlockOp(ctx, ub, uno - 1);
            MLIR_OpType utt = MLIR_GetOpType(ctx, ut);
            if (utt == OP_TYPE_LLVM_RETURN || utt == OP_TYPE_FUNC_RETURN) {
                has_call_free_path = true;
                break;
            }
            size_t ns = MLIR_GetOpNumSuccessors(ctx, ut);
            for (size_t si = 0; si < ns; si++) {
                MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, ut, si);
                for (size_t v = 0; v < nb; v++) {
                    if (blk_arr[v] == sb && !vis[v] && !blk_has_call[v]) {
                        vis[v] = true;
                        q[qt++] = v;
                        break;
                    }
                }
            }
        }
    }
    // Single/two-call-site static helper bonus (applied in round == 3 after
    // bottom-up and hot-dispatch inlining complete):
    //  - <= 48 blocks, <= 240 ops: inline when <= 2 call sites (or 1 if > 5 calls / agg alloca)
    //  - <= 160 blocks, <= 640 ops: inline when == 1 call site into a thin wrapper caller (<= 150 ops)
    uint8_t max_internal_calls = 0;
    uint8_t internal_fallback = (is_internal && nb <= 160 && total_ops <= 640)
        ? ((!has_indirect_call && !has_agg_alloca && nb <= 48 && total_ops <= 240 && n_real_calls <= 5) ? 2u : 1u)
        : 0u;
    bool only_internal_rule = false;
    if (nb > 44 || total_ops > 240) {
        if (internal_fallback > 0) {
            max_internal_calls = internal_fallback;
            only_internal_rule = true;
        } else if (can_partial) {
            out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
            out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
            out->has_loop = has_loop; out->can_partial = true; out->only_partial = true;
            out->need_const_arg = false; out->only_few_calls = false;
            return true;
        } else {
            return false;
        }
    } else if (has_call) {
        if (has_indirect_call) {
            if ((nb == 1 && total_ops <= 24 && !has_alloca) ||
                (has_call_free_path && !has_loop && !has_alloca && nb <= 10 && total_ops <= 36)) {
                if (nb > 1) is_fast_ret = true;
            } else if (nb <= 28 && total_ops <= 160) {
                only_devirt = true;
            } else if (can_partial) {
                out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
                out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
                out->has_loop = has_loop; out->can_partial = true; out->only_partial = true;
                out->need_const_arg = false; out->only_few_calls = false;
                return true;
            } else {
                return false;
            }
        } else if (has_agg_alloca && nb >= 4 && n_real_calls >= 2 &&
                   !(has_call_free_path && !has_loop && nb <= 28 && total_ops <= 160 && n_real_calls <= 2)) {
            // Stack-allocating multi-call slow/error handler (e.g. luaE_checkcstack
            // with vararg alloca): never full-inline, but allow partial fast-path
            // inlining (e.g. Lua `classend`) which skips the slow allocas & calls.
            if (!can_partial) return false;
            out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
            out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
            out->has_loop = has_loop; out->can_partial = true; out->only_partial = true;
            out->need_const_arg = false; out->only_few_calls = false;
            return true;
        } else if (nb > 8 || total_ops > 50) {
            if (nb <= 28 && has_fast_ret && total_ops <= 180) {
                is_fast_ret = true;
            } else if ((nb <= 14 && total_ops <= 115 && n_real_calls <= 2) ||
                       (nb <= 8 && total_ops <= 70 && is_internal)) {
                need_const_arg = true;
            } else if (has_call_free_path && nb <= 36 && total_ops <= 220) {
                is_fast_ret = true;
                only_large_once = true;
                if (!has_loop && n_real_calls <= 2) need_const_arg = true;
                if (internal_fallback > 0) max_internal_calls = internal_fallback;
            } else if (internal_fallback > 0) {
                max_internal_calls = internal_fallback;
                only_internal_rule = true;
            } else if (can_partial) {
                out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
                out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
                out->has_loop = has_loop; out->can_partial = true; out->only_partial = true;
                out->need_const_arg = false; out->only_few_calls = false;
                return true;
            } else {
                return false;
            }
        } else if (has_loop && !has_alloca && nb <= 8 && total_ops <= 40 && is_internal) {
            only_few_calls = true;
        }
    } else {
        if (nb > 28) {
            if (internal_fallback > 0) {
                max_internal_calls = internal_fallback;
                only_internal_rule = true;
            } else if (can_partial) {
                out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
                out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
                out->has_loop = has_loop; out->can_partial = true; out->only_partial = true;
                out->need_const_arg = false; out->only_few_calls = false;
                return true;
            } else {
                return false;
            }
        } else if (has_fast_ret && total_ops <= 180) {
            if (has_loop) is_fast_ret = true;
        } else if (nb > 20 || total_ops > 150) {
            if (!has_loop && nb <= 20 && total_ops <= 240 && is_internal) {
                only_few_calls = true;
            } else if (internal_fallback > 0) {
                max_internal_calls = internal_fallback;
                only_internal_rule = true;
            } else if (can_partial) {
                out->name = name; out->fn = fn; out->n_ops = total_ops; out->n_blocks = nb;
                out->has_alloca = has_agg_alloca; out->only_devirt = false; out->is_fast_ret = true;
                out->has_loop = has_loop; out->can_partial = true; out->only_partial = true;
                out->need_const_arg = false; out->only_few_calls = false;
                return true;
            } else {
                return false;
            }
        }
    }
    out->name = name;
    out->fn = fn;
    out->n_ops = total_ops;
    out->n_blocks = nb;
    out->has_alloca = has_agg_alloca;
    out->only_devirt = only_devirt;
    out->is_fast_ret = is_fast_ret;
    out->has_call = has_call;
    out->has_loop = has_loop;
    out->can_partial = can_partial;
    out->only_partial = only_internal_rule;
    out->need_const_arg = need_const_arg;
    out->only_few_calls = only_few_calls;
    out->only_large_once = only_large_once;
    out->max_internal_calls = max_internal_calls;
    return true;
}

// Devirtualize indirect `llvm.call %fnptr(args...)` where `%fnptr` is
// `llvm.mlir.addressof @foo` into direct `llvm.call @foo(args...)`.
static void inl_devirt_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_CALL) continue;
            if (MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE) != MLIR_INVALID_HANDLE ||
                MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE_NAME) != MLIR_INVALID_HANDLE)
                continue;
            MLIR_AttributeHandle vct = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VAR_CALLEE_TYPE);
            if (vct != MLIR_INVALID_HANDLE) {
                MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, vct);
                if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, ft))
                    continue;
            }
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            if (nop < 1 || nop > 16) continue;
            MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
            if (def == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, def) != OP_TYPE_LLVM_MLIR_ADDRESSOF)
                continue;
            MLIR_AttributeHandle gname = MLIR_GetOpAttr(ctx, def, MLIR_KEY_GLOBAL_NAME);
            if (gname == MLIR_INVALID_HANDLE) gname = MLIR_GetOpAttr(ctx, def, MLIR_KEY_VALUE);
            if (gname == MLIR_INVALID_HANDLE) continue;
            MLIR_ValueHandle args[16];
            for (size_t k = 1; k < nop; k++) args[k - 1] = MLIR_GetOpOperand(ctx, op, k);
            size_t nres = MLIR_GetOpNumResults(ctx, op);
            MLIR_TypeHandle rty = nres ? MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0)) : MLIR_INVALID_HANDLE;
            MLIR_NamedAttr attr = MLIR_Named(MLIR_KEY_CALLEE, gname);
            MLIR_OpSpec sp;
            memset(&sp, 0, sizeof(sp));
            sp.type = OP_TYPE_LLVM_CALL;
            sp.operands = (nop > 1) ? args : NULL;
            sp.n_operands = nop - 1;
            sp.result_types = nres ? &rty : NULL;
            sp.n_results = nres;
            sp.attrs = &attr;
            sp.n_attrs = 1;
            MLIR_OpHandle dcall = MLIR_CreateOpFromSpec(ctx, &sp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, dcall, i);
            if (nres == 1)
                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, op, 0), MLIR_GetOpResult(ctx, dcall, 0));
            MLIR_EraseOp(ctx, op);
        }
    }
}

static bool inl_inline_region(MLIR_Context *ctx, MLIR_RegionHandle caller_reg,
                              MLIR_BlockHandle call_blk, size_t call_idx,
                              MLIR_OpHandle call_op, MLIR_RegionHandle creg) {
    size_t cnb = MLIR_GetRegionNumBlocks(ctx, creg);
    MLIR_BlockHandle centry = MLIR_GetRegionBlock(ctx, creg, 0);
    size_t c_na = MLIR_GetBlockNumArgs(ctx, centry);
    size_t call_nop = MLIR_GetOpNumOperands(ctx, call_op);
    if (call_nop != c_na) return false;

    // Verify return arity/type matches call_op.
    size_t call_nres = MLIR_GetOpNumResults(ctx, call_op);
    MLIR_TypeHandle call_rty = call_nres ? MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, call_op, 0))
                                         : MLIR_INVALID_HANDLE;
    for (size_t b = 0; b < cnb; b++) {
        MLIR_BlockHandle cb = MLIR_GetRegionBlock(ctx, creg, b);
        size_t cno = MLIR_GetBlockNumOps(ctx, cb);
        if (cno == 0) return false;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, cb, cno - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) {
            size_t rno = MLIR_GetOpNumOperands(ctx, term);
            if (call_nres == 0 && rno != 0) {
                // OK: caller ignores return value.
            } else if (call_nres == 1) {
                if (rno != 1) return false;
                if (MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, term, 0)) != call_rty) return false;
            }
        }
    }
    // Verify argument types match callee entry block args.
    for (size_t a = 0; a < c_na; a++) {
        if (MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, call_op, a)) !=
            MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, centry, a)))
            return false;
    }

    // 1. Split `call_blk` after `call_idx` into `cont_blk`.
    MLIR_BlockHandle cont_blk = MLIR_CreateBlock(ctx);
    MLIR_InsertRegionBlockAfter(ctx, caller_reg, cont_blk, call_blk);
    MLIR_ValueHandle ret_arg = MLIR_INVALID_HANDLE;
    if (call_nres == 1) {
        ret_arg = MLIR_AddBlockArgument(ctx, cont_blk, call_rty, MLIR_INVALID_HANDLE);
        opt_replace_uses_in_region(ctx, caller_reg, MLIR_GetOpResult(ctx, call_op, 0), ret_arg);
    }
    // Move all ops after `call_idx` from `call_blk` into `cont_blk`.
    while (MLIR_GetBlockNumOps(ctx, call_blk) > call_idx + 1) {
        MLIR_OpHandle mv = MLIR_GetBlockOp(ctx, call_blk, call_idx + 1);
        MLIR_MoveOpToBlockEnd(ctx, mv, cont_blk);
    }

    // 2. Create cloned blocks for callee and map block args.
    MLIR_BlockHandle *cblks = (MLIR_BlockHandle *)malloc(cnb * sizeof(MLIR_BlockHandle));
    OptVMap vmap;
    opt_vmap_init(&vmap, 64);
    for (size_t a = 0; a < c_na; a++) {
        opt_vmap_put(&vmap, MLIR_GetBlockArg(ctx, centry, a), MLIR_GetOpOperand(ctx, call_op, a));
    }
    for (size_t b = 0; b < cnb; b++) {
        cblks[b] = MLIR_CreateBlock(ctx);
        MLIR_InsertRegionBlockBefore(ctx, caller_reg, cblks[b], cont_blk);
        if (b > 0) {
            MLIR_BlockHandle orig_b = MLIR_GetRegionBlock(ctx, creg, b);
            size_t bna = MLIR_GetBlockNumArgs(ctx, orig_b);
            for (size_t a = 0; a < bna; a++) {
                MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, orig_b, a);
                MLIR_ValueHandle na = MLIR_AddBlockArgument(ctx, cblks[b], MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
                opt_vmap_put(&vmap, oa, na);
            }
        }
    }

    // 3. Clone ops of each callee block.
    MLIR_BlockHandle caller_entry = MLIR_GetRegionBlock(ctx, caller_reg, 0);
    for (size_t b = 0; b < cnb; b++) {
        MLIR_BlockHandle orig_b = MLIR_GetRegionBlock(ctx, creg, b);
        size_t cno = MLIR_GetBlockNumOps(ctx, orig_b);
        for (size_t i = 0; i < cno; i++) {
            MLIR_OpHandle orig = MLIR_GetBlockOp(ctx, orig_b, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, orig);
            if (ty == OP_TYPE_LLVM_RETURN || ty == OP_TYPE_FUNC_RETURN) {
                MLIR_ValueHandle rv = MLIR_INVALID_HANDLE;
                size_t rn = 0;
                if (call_nres == 1) {
                    rv = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, orig, 0));
                    rn = 1;
                }
                MLIR_OpHandle br = opt_create_br(ctx, cont_blk, rn ? &rv : NULL, rn);
                MLIR_AppendBlockOp(ctx, cblks[b], br);
                continue;
            }
            size_t nop = MLIR_GetOpNumOperands(ctx, orig);
            size_t nres = MLIR_GetOpNumResults(ctx, orig);
            size_t nattr = MLIR_GetOpNumAttributes(ctx, orig);
            size_t nsucc = MLIR_GetOpNumSuccessors(ctx, orig);

            MLIR_BlockHandle succ_buf[4];
            uint32_t sops_cnt[4];
            size_t total_sops = 0;
            if (nsucc > 4) continue;
            for (size_t s = 0; s < nsucc; s++) {
                size_t si = MLIR_GetBlockIndex(ctx, MLIR_GetOpSuccessor(ctx, orig, s));
                succ_buf[s] = cblks[si];
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, orig, s);
                sops_cnt[s] = (uint32_t)nso;
                total_sops += nso;
            }

            size_t total_ops = nop + total_sops;
            MLIR_ValueHandle ops_buf[32];
            MLIR_ValueHandle *ops = total_ops <= 32 ? ops_buf : (MLIR_ValueHandle *)malloc(total_ops * sizeof(MLIR_ValueHandle));
            for (size_t k = 0; k < nop; k++) ops[k] = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, orig, k));
            size_t pos = nop;
            for (size_t s = 0; s < nsucc; s++) {
                for (size_t k = 0; k < sops_cnt[s]; k++)
                    ops[pos++] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, orig, s, k));
            }

            MLIR_TypeHandle rty_buf[4];
            MLIR_TypeHandle *rtys = nres <= 4 ? rty_buf : (MLIR_TypeHandle *)malloc(nres * sizeof(MLIR_TypeHandle));
            for (size_t k = 0; k < nres; k++) rtys[k] = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, orig, k));

            MLIR_NamedAttr attr_buf[16];
            MLIR_NamedAttr *attrs = nattr <= 16 ? attr_buf : (MLIR_NamedAttr *)malloc(nattr * sizeof(MLIR_NamedAttr));
            for (size_t k = 0; k < nattr; k++) {
                attrs[k].key = MLIR_GetOpAttributeKey(ctx, orig, k);
                attrs[k].value = MLIR_GetOpAttribute(ctx, orig, k);
            }

            bool hoist_alloca = false;
            if (ty == OP_TYPE_LLVM_ALLOCA && nop == 1) {
                MLIR_ValueHandle orig_cnt = MLIR_GetOpOperand(ctx, orig, 0);
                MLIR_OpHandle cdef = MLIR_GetValueDefiningOp(ctx, orig_cnt);
                if (cdef != MLIR_INVALID_HANDLE &&
                    MLIR_GetOpType(ctx, cdef) == OP_TYPE_LLVM_MLIR_CONSTANT) {
                    MLIR_AttributeHandle ca = MLIR_GetOpAttr(ctx, cdef, MLIR_KEY_VALUE);
                    if (ca != MLIR_INVALID_HANDLE) {
                        MLIR_TypeHandle cty = MLIR_GetValueType(ctx, orig_cnt);
                        MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_VALUE, ca);
                        MLIR_OpSpec csp;
                        memset(&csp, 0, sizeof(csp));
                        csp.type = OP_TYPE_LLVM_MLIR_CONSTANT;
                        csp.result_types = &cty;
                        csp.n_results = 1;
                        csp.attrs = &cattr;
                        csp.n_attrs = 1;
                        MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
                        MLIR_InsertBlockOpAtIndex(ctx, caller_entry, cop, 0);
                        ops[0] = MLIR_GetOpResult(ctx, cop, 0);
                        hoist_alloca = true;
                    }
                }
            }

            MLIR_OpSpec sp;
            memset(&sp, 0, sizeof(sp));
            sp.type = ty;
            sp.operands = total_ops ? ops : NULL;
            sp.n_operands = (uint32_t)total_ops;
            sp.result_types = nres ? rtys : NULL;
            sp.n_results = (uint32_t)nres;
            sp.attrs = nattr ? attrs : NULL;
            sp.n_attrs = (uint32_t)nattr;
            sp.successors = nsucc ? succ_buf : NULL;
            sp.n_successors = (uint32_t)nsucc;
            sp.successor_operand_counts = (nsucc && total_sops) ? sops_cnt : NULL;

            MLIR_OpHandle cloned = MLIR_CreateOpFromSpec(ctx, &sp);
            for (size_t k = 0; k < nres; k++)
                opt_vmap_put(&vmap, MLIR_GetOpResult(ctx, orig, k), MLIR_GetOpResult(ctx, cloned, k));

            if (hoist_alloca) {
                // Hoist cloned constant-size alloca to caller's entry block (right after its count const)
                // so stack doesn't grow in loops and SSA dominance is preserved.
                MLIR_InsertBlockOpAtIndex(ctx, caller_entry, cloned, 1);
            } else {
                MLIR_AppendBlockOp(ctx, cblks[b], cloned);
            }

            if (ops != ops_buf) free(ops);
            if (rtys != rty_buf) free(rtys);
            if (attrs != attr_buf) free(attrs);
        }
    }

    // 3b. Fixup pass: rewrite any forward-referenced operand (when callee's
    //     blocks are not in dominance/RPO order) using the now-complete vmap.
    for (size_t b = 0; b < cnb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, cblks[b]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, cblks[b], i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                MLIR_ValueHandle nv = opt_vmap_get(&vmap, ov);
                if (nv != ov) MLIR_SetOpOperand(ctx, op, k, nv);
            }
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    bool any = false;
                    for (size_t k = 0; k < nso; k++) {
                        MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, s, k);
                        if (opt_vmap_get(&vmap, ov) != ov) { any = true; break; }
                    }
                    if (any) {
                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                        for (size_t k = 0; k < nso; k++)
                            vals[k] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, op, s, k));
                        MLIR_SetOpSuccessorOperands(ctx, op, s, vals, nso);
                        free(vals);
                    }
                }
            }
        }
    }

    // 4. Replace `call_op` in `call_blk` with `llvm.br() [^cblks[0]]`.
    MLIR_OpHandle entry_br = opt_create_br(ctx, cblks[0], NULL, 0);
    MLIR_AppendBlockOp(ctx, call_blk, entry_br);
    MLIR_EraseOp(ctx, call_op);

    opt_vmap_free(&vmap);
    free(cblks);
    return true;
}

static bool inl_inline_call(MLIR_Context *ctx, MLIR_RegionHandle caller_reg,
                            MLIR_BlockHandle call_blk, size_t call_idx,
                            MLIR_OpHandle call_op, MLIR_OpHandle callee_fn) {
    return inl_inline_region(ctx, caller_reg, call_blk, call_idx, call_op,
                             MLIR_GetOpRegion(ctx, callee_fn, 0));
}

static bool inl_clone_nonterm_op(MLIR_Context *ctx, MLIR_OpHandle orig,
                                 MLIR_BlockHandle dst_blk, OptVMap *vmap) {
    size_t nop = MLIR_GetOpNumOperands(ctx, orig);
    size_t nres = MLIR_GetOpNumResults(ctx, orig);
    size_t nattr = MLIR_GetOpNumAttributes(ctx, orig);
    MLIR_ValueHandle ops_buf[32];
    MLIR_ValueHandle *ops = nop <= 32 ? ops_buf : (MLIR_ValueHandle *)malloc(nop * sizeof(MLIR_ValueHandle));
    for (size_t k = 0; k < nop; k++) ops[k] = opt_vmap_get(vmap, MLIR_GetOpOperand(ctx, orig, k));
    MLIR_TypeHandle rty_buf[4];
    MLIR_TypeHandle *rtys = nres <= 4 ? rty_buf : (MLIR_TypeHandle *)malloc(nres * sizeof(MLIR_TypeHandle));
    for (size_t k = 0; k < nres; k++) rtys[k] = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, orig, k));
    MLIR_NamedAttr attr_buf[16];
    MLIR_NamedAttr *attrs = nattr <= 16 ? attr_buf : (MLIR_NamedAttr *)malloc(nattr * sizeof(MLIR_NamedAttr));
    for (size_t k = 0; k < nattr; k++) {
        attrs[k].key = MLIR_GetOpAttributeKey(ctx, orig, k);
        attrs[k].value = MLIR_GetOpAttribute(ctx, orig, k);
    }
    MLIR_OpSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.type = MLIR_GetOpType(ctx, orig);
    sp.operands = nop ? ops : NULL;
    sp.n_operands = (uint32_t)nop;
    sp.result_types = nres ? rtys : NULL;
    sp.n_results = (uint32_t)nres;
    sp.attrs = nattr ? attrs : NULL;
    sp.n_attrs = (uint32_t)nattr;
    MLIR_OpHandle cl = MLIR_CreateOpFromSpec(ctx, &sp);
    if (ops != ops_buf) free(ops);
    if (rtys != rty_buf) free(rtys);
    if (attrs != attr_buf) free(attrs);
    if (cl == MLIR_INVALID_HANDLE) return false;
    MLIR_AppendBlockOp(ctx, dst_blk, cl);
    for (size_t k = 0; k < nres; k++)
        opt_vmap_put(vmap, MLIR_GetOpResult(ctx, orig, k), MLIR_GetOpResult(ctx, cl, k));
    return true;
}

// Partially inline ONLY the pure entry-block check + tiny call-free early-return arm
// of `callee_fn` at `call_op`, leaving the original `call_op` on the cold fallback path.
static bool inl_partial_inline_call(MLIR_Context *ctx, MLIR_RegionHandle caller_reg,
                                    MLIR_BlockHandle call_blk, size_t call_idx,
                                    MLIR_OpHandle call_op, MLIR_OpHandle callee_fn,
                                    MLIR_BlockHandle *out_slow_blk) {
    MLIR_RegionHandle creg = MLIR_GetOpRegion(ctx, callee_fn, 0);
    MLIR_BlockHandle centry = MLIR_GetRegionBlock(ctx, creg, 0);
    size_t c_na = MLIR_GetBlockNumArgs(ctx, centry);
    size_t call_nop = MLIR_GetOpNumOperands(ctx, call_op);
    if (call_nop != c_na) return false;
    for (size_t a = 0; a < c_na; a++) {
        if (MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, call_op, a)) !=
            MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, centry, a)))
            return false;
    }
    size_t fast_si = 0, mid_fast_si = 0;
    MLIR_BlockHandle rb = MLIR_INVALID_HANDLE;
    MLIR_BlockHandle mid_blk = MLIR_INVALID_HANDLE;
    if (!inl_find_fast_ret_arm(ctx, creg, &fast_si, &rb, &mid_blk, &mid_fast_si)) return false;

    size_t e0n = MLIR_GetBlockNumOps(ctx, centry);
    MLIR_OpHandle et = MLIR_GetBlockOp(ctx, centry, e0n - 1);
    bool is_two_branch = (mid_blk != MLIR_INVALID_HANDLE && mid_fast_si == 3);
    MLIR_BlockHandle sb = is_two_branch ? MLIR_GetOpSuccessor(ctx, et, 0)
                                        : MLIR_GetOpSuccessor(ctx, et, fast_si);
    MLIR_BlockHandle sb_alt = is_two_branch ? MLIR_GetOpSuccessor(ctx, et, 1) : MLIR_INVALID_HANDLE;
    size_t sno = MLIR_GetBlockNumOps(ctx, sb);
    MLIR_OpHandle st = MLIR_GetBlockOp(ctx, sb, sno - 1);
    size_t sb_alt_no = is_two_branch ? MLIR_GetBlockNumOps(ctx, sb_alt) : 0;
    MLIR_OpHandle st_alt = is_two_branch ? MLIR_GetBlockOp(ctx, sb_alt, sb_alt_no - 1) : MLIR_INVALID_HANDLE;

    size_t call_nres = MLIR_GetOpNumResults(ctx, call_op);
    MLIR_TypeHandle call_rty = call_nres ? MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, call_op, 0))
                                         : MLIR_INVALID_HANDLE;
    MLIR_ValueHandle orig_rv = MLIR_INVALID_HANDLE;
    MLIR_ValueHandle orig_rv1 = MLIR_INVALID_HANDLE;
    size_t fsi0 = is_two_branch ? (fast_si & 3u) : 0;
    size_t fsi1 = is_two_branch ? ((fast_si >> 2) & 3u) : 0;
    MLIR_BlockHandle d1_blk = (mid_blk != MLIR_INVALID_HANDLE && mid_fast_si == 2)
                              ? MLIR_GetOpSuccessor(ctx, st, 1)
                              : (is_two_branch ? MLIR_GetOpSuccessor(ctx, st_alt, fsi1) : MLIR_INVALID_HANDLE);
    size_t rno = (rb != MLIR_INVALID_HANDLE) ? MLIR_GetBlockNumOps(ctx, rb) : 0;
    size_t d1no = (d1_blk != MLIR_INVALID_HANDLE) ? MLIR_GetBlockNumOps(ctx, d1_blk) : 0;
    if (call_nres == 1) {
        if (mid_blk != MLIR_INVALID_HANDLE && (mid_fast_si == 2 || mid_fast_si == 3)) {
            MLIR_OpHandle r0 = MLIR_INVALID_HANDLE, r1 = MLIR_INVALID_HANDLE;
            if (!inl_blk_is_fast_ret_leaf(ctx, rb, centry, sb, NULL, 0, &r0) ||
                !inl_blk_is_fast_ret_leaf(ctx, d1_blk, centry, is_two_branch ? sb_alt : sb, NULL, 0, &r1))
                return false;
            if (MLIR_GetOpNumOperands(ctx, r0) != 1 || MLIR_GetOpNumOperands(ctx, r1) != 1)
                return false;
            orig_rv = MLIR_GetOpOperand(ctx, r0, 0);
            orig_rv1 = MLIR_GetOpOperand(ctx, r1, 0);
            if (MLIR_GetValueType(ctx, orig_rv) != call_rty ||
                MLIR_GetValueType(ctx, orig_rv1) != call_rty)
                return false;
        } else {
            MLIR_OpHandle ret_op = (rb == MLIR_INVALID_HANDLE) ? st : MLIR_GetBlockOp(ctx, rb, rno - 1);
            if (MLIR_GetOpNumOperands(ctx, ret_op) != 1) return false;
            orig_rv = MLIR_GetOpOperand(ctx, ret_op, 0);
            if (MLIR_GetValueType(ctx, orig_rv) != call_rty) return false;
        }
    }

    // 1. Split `call_blk` after `call_idx` into `cont_blk`.
    MLIR_BlockHandle cont_blk = MLIR_CreateBlock(ctx);
    MLIR_InsertRegionBlockAfter(ctx, caller_reg, cont_blk, call_blk);
    MLIR_ValueHandle ret_arg = MLIR_INVALID_HANDLE;
    if (call_nres == 1) {
        ret_arg = MLIR_AddBlockArgument(ctx, cont_blk, call_rty, MLIR_INVALID_HANDLE);
        opt_replace_uses_in_region(ctx, caller_reg, MLIR_GetOpResult(ctx, call_op, 0), ret_arg);
    }
    while (MLIR_GetBlockNumOps(ctx, call_blk) > call_idx + 1) {
        MLIR_OpHandle mv = MLIR_GetBlockOp(ctx, call_blk, call_idx + 1);
        MLIR_MoveOpToBlockEnd(ctx, mv, cont_blk);
    }

    // 2. Create `mid_new` (optional), `mid1_new` (for 2-branch), `fast_blk`,
    //    `fast1_blk` (for 2-arm diamond/2-branch), and `slow_blk` before `cont_blk`.
    MLIR_BlockHandle mid_new = MLIR_INVALID_HANDLE;
    MLIR_BlockHandle mid1_new = MLIR_INVALID_HANDLE;
    MLIR_BlockHandle fast1_blk = MLIR_INVALID_HANDLE;
    if (mid_blk != MLIR_INVALID_HANDLE) {
        mid_new = MLIR_CreateBlock(ctx);
        MLIR_InsertRegionBlockBefore(ctx, caller_reg, mid_new, cont_blk);
    }
    if (is_two_branch) {
        mid1_new = MLIR_CreateBlock(ctx);
        MLIR_InsertRegionBlockBefore(ctx, caller_reg, mid1_new, cont_blk);
    }
    MLIR_BlockHandle fast_blk = MLIR_CreateBlock(ctx);
    MLIR_InsertRegionBlockBefore(ctx, caller_reg, fast_blk, cont_blk);
    if (d1_blk != MLIR_INVALID_HANDLE) {
        fast1_blk = MLIR_CreateBlock(ctx);
        MLIR_InsertRegionBlockBefore(ctx, caller_reg, fast1_blk, cont_blk);
    }
    MLIR_BlockHandle slow_blk = MLIR_CreateBlock(ctx);
    MLIR_InsertRegionBlockBefore(ctx, caller_reg, slow_blk, cont_blk);

    OptVMap vmap;
    opt_vmap_init(&vmap, 32);
    for (size_t a = 0; a < c_na; a++)
        opt_vmap_put(&vmap, MLIR_GetBlockArg(ctx, centry, a), MLIR_GetOpOperand(ctx, call_op, a));

    MLIR_MoveOpToBlockEnd(ctx, call_op, slow_blk);
    {
        MLIR_ValueHandle crv = call_nres == 1 ? MLIR_GetOpResult(ctx, call_op, 0) : MLIR_INVALID_HANDLE;
        MLIR_OpHandle sbr = opt_create_br(ctx, cont_blk, call_nres == 1 ? &crv : NULL, call_nres == 1 ? 1 : 0);
        MLIR_AppendBlockOp(ctx, slow_blk, sbr);
    }

    // 3. Clone `centry` non-terminator ops (skipping slow-path-only allocas and
    //    their init stores) into `call_blk` and emit `cond_br`.
    for (size_t k = 0; k + 1 < e0n; k++) {
        MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, centry, k);
        MLIR_OpType cot = MLIR_GetOpType(ctx, cop);
        if (cot == OP_TYPE_LLVM_ALLOCA || cot == OP_TYPE_LLVM_STORE) continue;
        inl_clone_nonterm_op(ctx, cop, call_blk, &vmap);
    }
    {
        MLIR_ValueHandle cond_v = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, et, 0));
        MLIR_BlockHandle succs[2];
        if (is_two_branch) {
            succs[0] = mid_new;
            succs[1] = mid1_new;
        } else {
            MLIR_BlockHandle next_fast = (mid_new != MLIR_INVALID_HANDLE) ? mid_new : fast_blk;
            succs[0] = (fast_si == 0) ? next_fast : slow_blk;
            succs[1] = (fast_si == 0) ? slow_blk : next_fast;
        }
        uint32_t scnt[2] = { 0, 0 };
        MLIR_OpSpec csp;
        memset(&csp, 0, sizeof(csp));
        csp.type = OP_TYPE_LLVM_COND_BR;
        csp.operands = &cond_v; csp.n_operands = 1;
        csp.successors = succs; csp.n_successors = 2;
        csp.successor_operand_counts = scnt;
        MLIR_AppendBlockOp(ctx, call_blk, MLIR_CreateOpFromSpec(ctx, &csp));
    }

    // 4. Clone 2nd guard (`mid_blk`, and `sb_alt` for 2-branch) if present, then
    //    fast-return ops into `fast_blk` (and `fast1_blk` for 2-arm diamond/2-branch).
    if (mid_new != MLIR_INVALID_HANDLE) {
        for (size_t k = 0; k + 1 < sno; k++)
            inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, sb, k), mid_new, &vmap);
        MLIR_ValueHandle mcond = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, st, 0));
        MLIR_BlockHandle msuccs[2];
        if (mid_fast_si == 2) {
            msuccs[0] = fast_blk;
            msuccs[1] = fast1_blk;
        } else if (is_two_branch) {
            msuccs[0] = (fsi0 == 0) ? fast_blk : slow_blk;
            msuccs[1] = (fsi0 == 0) ? slow_blk : fast_blk;
        } else {
            msuccs[0] = (mid_fast_si == 0) ? fast_blk : slow_blk;
            msuccs[1] = (mid_fast_si == 0) ? slow_blk : fast_blk;
        }
        uint32_t mscnt[2] = { 0, 0 };
        MLIR_OpSpec mcsp;
        memset(&mcsp, 0, sizeof(mcsp));
        mcsp.type = OP_TYPE_LLVM_COND_BR;
        mcsp.operands = &mcond; mcsp.n_operands = 1;
        mcsp.successors = msuccs; mcsp.n_successors = 2;
        mcsp.successor_operand_counts = mscnt;
        MLIR_AppendBlockOp(ctx, mid_new, MLIR_CreateOpFromSpec(ctx, &mcsp));
        for (size_t k = 0; k + 1 < rno; k++)
            inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, rb, k), fast_blk, &vmap);
        {
            MLIR_ValueHandle frv = call_nres == 1 ? opt_vmap_get(&vmap, orig_rv) : MLIR_INVALID_HANDLE;
            MLIR_OpHandle fbr = opt_create_br(ctx, cont_blk, call_nres == 1 ? &frv : NULL, call_nres == 1 ? 1 : 0);
            MLIR_AppendBlockOp(ctx, fast_blk, fbr);
        }
        if (is_two_branch) {
            for (size_t k = 0; k + 1 < sb_alt_no; k++)
                inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, sb_alt, k), mid1_new, &vmap);
            MLIR_ValueHandle m1cond = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, st_alt, 0));
            MLIR_BlockHandle m1succs[2] = { (fsi1 == 0) ? fast1_blk : slow_blk,
                                            (fsi1 == 0) ? slow_blk : fast1_blk };
            MLIR_OpSpec m1csp;
            memset(&m1csp, 0, sizeof(m1csp));
            m1csp.type = OP_TYPE_LLVM_COND_BR;
            m1csp.operands = &m1cond; m1csp.n_operands = 1;
            m1csp.successors = m1succs; m1csp.n_successors = 2;
            m1csp.successor_operand_counts = mscnt;
            MLIR_AppendBlockOp(ctx, mid1_new, MLIR_CreateOpFromSpec(ctx, &m1csp));
        }
        if (fast1_blk != MLIR_INVALID_HANDLE) {
            for (size_t k = 0; k + 1 < d1no; k++)
                inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, d1_blk, k), fast1_blk, &vmap);
            MLIR_ValueHandle frv1 = call_nres == 1 ? opt_vmap_get(&vmap, orig_rv1) : MLIR_INVALID_HANDLE;
            MLIR_OpHandle fbr1 = opt_create_br(ctx, cont_blk, call_nres == 1 ? &frv1 : NULL, call_nres == 1 ? 1 : 0);
            MLIR_AppendBlockOp(ctx, fast1_blk, fbr1);
        }
    } else {
        for (size_t k = 0; k + 1 < sno; k++)
            inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, sb, k), fast_blk, &vmap);
        if (rb != MLIR_INVALID_HANDLE) {
            size_t rna = MLIR_GetBlockNumArgs(ctx, rb);
            for (size_t a = 0; a < rna; a++) {
                MLIR_ValueHandle sv = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, st, 0, a));
                opt_vmap_put(&vmap, MLIR_GetBlockArg(ctx, rb, a), sv);
            }
            for (size_t k = 0; k + 1 < rno; k++)
                inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, rb, k), fast_blk, &vmap);
        }
        {
            MLIR_ValueHandle frv = call_nres == 1 ? opt_vmap_get(&vmap, orig_rv) : MLIR_INVALID_HANDLE;
            MLIR_OpHandle fbr = opt_create_br(ctx, cont_blk, call_nres == 1 ? &frv : NULL, call_nres == 1 ? 1 : 0);
            MLIR_AppendBlockOp(ctx, fast_blk, fbr);
        }
    }

    opt_vmap_free(&vmap);
    if (out_slow_blk) *out_slow_blk = slow_blk;
    return true;
}

static bool outline_val_in_s(MLIR_Context *ctx, const MLIR_BlockHandle *blks,
                             const uint8_t *in_s, size_t nb, MLIR_ValueHandle v) {
    MLIR_OpHandle dv = MLIR_GetValueDefiningOp(ctx, v);
    if (dv != MLIR_INVALID_HANDLE) {
        MLIR_BlockHandle db = MLIR_GetOpParentBlock(ctx, dv);
        for (size_t sbi = 0; sbi < nb; sbi++)
            if (in_s[sbi] && blks[sbi] == db) return true;
        return false;
    }
    for (size_t sbi = 0; sbi < nb; sbi++) {
        if (!in_s[sbi]) continue;
        size_t na = MLIR_GetBlockNumArgs(ctx, blks[sbi]);
        for (size_t a = 0; a < na; a++)
            if (MLIR_GetBlockArg(ctx, blks[sbi], a) == v) return true;
    }
    return false;
}

static bool inl_is_tail_call(MLIR_Context *ctx, MLIR_BlockHandle bk, size_t i, size_t cno, MLIR_OpHandle op);

// Outline a cold call sub-CFG (e.g. buddy_alloc_order's OOM/heap-grow path, or
// sqlite3_free's bMemstat cold tail-return path) from an otherwise call-free
// function into an internal `__cold_outline_<id>` helper. This removes
// callee-saved saves/restores and frame setup from the hot fast path and makes
// the slimmed function eligible for leaf-frame elision and inlining.
static bool outline_cold_func(MLIR_Context *ctx, MLIR_BlockHandle mb,
                              MLIR_OpHandle fn, uint32_t *next_id) {
    if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) return false;
    string fname = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
    if (fname.size > 15 && memcmp(fname.str, "__cold_outline_", 15) == 0) return false;
    if (fname.size > 12 && memcmp(fname.str, "__cold_slow_", 12) == 0) return false;
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return false;
    bool fn_ret_void = false;
    MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_FUNCTION_TYPE);
    if (fta != MLIR_INVALID_HANDLE) {
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, fta);
        if (ft != MLIR_INVALID_HANDLE) {
            if (MLIR_GetTypeFunctionIsVarArg(ctx, ft)) return false;
            if (MLIR_GetTypeFunctionNumResults(ctx, ft) == 0) {
                fn_ret_void = true;
            } else if (MLIR_GetTypeFunctionNumResults(ctx, ft) == 1) {
                MLIR_TypeHandle rty = MLIR_GetTypeFunctionResult(ctx, ft, 0);
                if (MLIR_GetTypeKind(ctx, rty) == MLIR_TYPE_KIND_LLVM_VOID)
                    fn_ret_void = true;
            }
        }
    }
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 64) return false;

    MLIR_BlockHandle blks[64];
    uint32_t pred_cnt[64];
    uint32_t blk_calls[64];
    uint32_t tot_calls = 0;
    bool has_alloca = false;
    for (size_t b = 0; b < nb; b++) {
        blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        pred_cnt[b] = 0;
        blk_calls[b] = 0;
    }
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
            MLIR_OpType t = MLIR_GetOpType(ctx, op);
            if (t == OP_TYPE_LLVM_INTR_VASTART || t == OP_TYPE_LLVM_INTR_VAEND ||
                t == OP_TYPE_LLVM_INTR_VACOPY)
                return false;
            if (t == OP_TYPE_LLVM_ALLOCA) has_alloca = true;
            if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL) {
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                bool is_inline_mem = (cn.size == 6 && (memcmp(cn.str, "memcpy", 6) == 0 ||
                                                       memcmp(cn.str, "memset", 6) == 0)) ||
                                     (cn.size == 7 && memcmp(cn.str, "memmove", 7) == 0);
                if (!is_inline_mem && !inl_is_tail_call(ctx, blks[b], i, no, op)) {
                    blk_calls[b]++;
                    tot_calls++;
                }
            }
        }
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
            for (size_t tb = 0; tb < nb; tb++)
                if (blks[tb] == sb) { pred_cnt[tb]++; break; }
        }
    }
    if (tot_calls == 0u) return false;

    size_t best_hdr = nb;
    uint32_t best_s_blks = UINT32_MAX, best_s_ops = UINT32_MAX;
    bool best_is_tail_ret = false;
    uint8_t best_in_s[64];
    MLIR_BlockHandle best_exit_blk = MLIR_INVALID_HANDLE;
    MLIR_OpHandle best_exit_term = MLIR_INVALID_HANDLE;

    for (size_t hdr = 1; hdr < nb; hdr++) {
        if (pred_cnt[hdr] != 1u || MLIR_GetBlockNumArgs(ctx, blks[hdr]) != 0) continue;
        uint8_t in_s[64];
        memset(in_s, 0, sizeof(in_s));
        in_s[hdr] = 1;
        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t u = 1; u < nb; u++) {
                if (in_s[u] || pred_cnt[u] == 0) continue;
                bool all_in = true;
                for (size_t pb = 0; pb < nb && all_in; pb++) {
                    if (in_s[pb]) continue;
                    size_t pno = MLIR_GetBlockNumOps(ctx, blks[pb]);
                    if (pno == 0) continue;
                    MLIR_OpHandle pt = MLIR_GetBlockOp(ctx, blks[pb], pno - 1);
                    size_t pns = MLIR_GetOpNumSuccessors(ctx, pt);
                    for (size_t si = 0; si < pns; si++) {
                        if (MLIR_GetOpSuccessor(ctx, pt, si) == blks[u]) { all_in = false; break; }
                    }
                }
                if (all_in) { in_s[u] = 1; grew = true; }
            }
        }

        uint32_t s_calls = 0, s_ops = 0, s_blks = 0;
        for (size_t b = 0; b < nb; b++) {
            if (!in_s[b]) continue;
            s_blks++;
            s_calls += blk_calls[b];
            s_ops += (uint32_t)MLIR_GetBlockNumOps(ctx, blks[b]);
        }
        // Require ALL non-tail calls in `fn` to live inside this cold sub-CFG.
        if (s_calls != tot_calls) continue;

        // Check exits: either
        //   Mode 1 (rejoin): 1 external BR exit, 0 returns, tot_calls >= 6, s_ops >= 16
        //   Mode 2 (void tail-return): 0 external exits, >=1 void returns, tot_calls >= 1,
        //                              s_ops >= 10, !has_alloca, fn_ret_void, and strictly
        //                              a minority cold corner (`s_blks * 2 < nb`).
        MLIR_BlockHandle exit_blk = MLIR_INVALID_HANDLE;
        MLIR_OpHandle exit_term = MLIR_INVALID_HANDLE;
        size_t n_ext_exits = 0, n_rets = 0;
        bool s_ok = true;
        for (size_t b = 0; b < nb && s_ok; b++) {
            if (!in_s[b]) continue;
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            if (no == 0) { s_ok = false; break; }
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
            MLIR_OpType tt = MLIR_GetOpType(ctx, term);
            if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) {
                if (MLIR_GetOpNumOperands(ctx, term) != 0) { s_ok = false; break; }
                n_rets++;
                continue;
            }
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns; si++) {
                MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
                size_t tb = nb;
                for (size_t k = 0; k < nb; k++) if (blks[k] == sb) { tb = k; break; }
                if (tb >= nb) { s_ok = false; break; }
                if (!in_s[tb]) {
                    if (tt != OP_TYPE_LLVM_BR) { s_ok = false; break; }
                    // Treat an unconditional branch to a 1-op void `llvm.return()` block
                    // as a void tail-return exit (e.g. `sqlite3_free`'s `bMemstat` arm).
                    if (MLIR_GetBlockNumOps(ctx, sb) == 1 &&
                        MLIR_GetOpNumSuccessorOperands(ctx, term, si) == 0) {
                        MLIR_OpHandle rop = MLIR_GetBlockOp(ctx, sb, 0);
                        MLIR_OpType rtt = MLIR_GetOpType(ctx, rop);
                        if ((rtt == OP_TYPE_LLVM_RETURN || rtt == OP_TYPE_FUNC_RETURN) &&
                            MLIR_GetOpNumOperands(ctx, rop) == 0) {
                            n_rets++;
                            continue;
                        }
                    }
                    n_ext_exits++;
                    exit_blk = sb;
                    exit_term = term;
                }
            }
        }
        bool is_tail_ret = false;
        if (s_ok && n_ext_exits == 1u && n_rets == 0u && exit_blk != MLIR_INVALID_HANDLE &&
            tot_calls >= 6u && s_ops >= 16u && nb >= 4u) {
            is_tail_ret = false;
        } else if (s_ok && n_ext_exits == 0u && n_rets >= 1u && fn_ret_void && !has_alloca &&
                   s_ops >= 10u && s_blks * 2u < nb) {
            // Do not outline a call-free guard header that has a call-free fast-return arm
            // (e.g. `if (flags & MEM_Str) { flags &= ~...; return; }` in `applyAffinity`):
            // keep the fast check inline in the leaf caller and let the inner cold call block outline.
            bool hdr_fast_ret = false;
            if (blk_calls[hdr] == 0) {
                size_t hno = MLIR_GetBlockNumOps(ctx, blks[hdr]);
                if (hno > 0) {
                    MLIR_OpHandle ht = MLIR_GetBlockOp(ctx, blks[hdr], hno - 1);
                    if (MLIR_GetOpType(ctx, ht) == OP_TYPE_LLVM_COND_BR) {
                        for (size_t si = 0; si < 2 && !hdr_fast_ret; si++) {
                            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, ht, si);
                            size_t sno = MLIR_GetBlockNumOps(ctx, sb);
                            if (sno == 0 || sno > 12) continue;
                            bool has_c = false;
                            for (size_t k = 0; k < sno; k++) {
                                MLIR_OpType kt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, sb, k));
                                if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL) { has_c = true; break; }
                            }
                            if (has_c) continue;
                            MLIR_OpHandle st = MLIR_GetBlockOp(ctx, sb, sno - 1);
                            MLIR_OpType stt = MLIR_GetOpType(ctx, st);
                            if (stt == OP_TYPE_LLVM_RETURN || stt == OP_TYPE_FUNC_RETURN) {
                                hdr_fast_ret = true;
                            } else if (stt == OP_TYPE_LLVM_BR && MLIR_GetOpNumSuccessors(ctx, st) == 1) {
                                MLIR_BlockHandle rb = MLIR_GetOpSuccessor(ctx, st, 0);
                                if (MLIR_GetBlockNumOps(ctx, rb) == 1) {
                                    MLIR_OpType rtt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, rb, 0));
                                    if (rtt == OP_TYPE_LLVM_RETURN || rtt == OP_TYPE_FUNC_RETURN)
                                        hdr_fast_ret = true;
                                }
                            }
                        }
                    }
                }
            }
            if (hdr_fast_ret) continue;
            is_tail_ret = true;
        } else {
            continue;
        }
        if (s_blks < best_s_blks || (s_blks == best_s_blks && s_ops < best_s_ops)) {
            best_hdr = hdr;
            best_s_blks = s_blks;
            best_s_ops = s_ops;
            best_is_tail_ret = is_tail_ret;
            memcpy(best_in_s, in_s, sizeof(in_s));
            best_exit_blk = exit_blk;
            best_exit_term = exit_term;
        }
    }
    if (best_hdr < nb) {
        size_t hdr = best_hdr;
        bool is_tail_ret = best_is_tail_ret;
        uint8_t in_s[64];
        memcpy(in_s, best_in_s, sizeof(in_s));
        MLIR_BlockHandle exit_blk = best_exit_blk;
        MLIR_OpHandle exit_term = best_exit_term;
        bool s_ok = true;

        // Verify no value defined inside S is used outside S (or in exit_term's successor operands).
        for (size_t b = 0; b < nb && s_ok; b++) {
            if (in_s[b]) continue;
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t i = 0; i < no && s_ok; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                size_t nop = MLIR_GetOpNumOperands(ctx, op);
                for (size_t k = 0; k < nop; k++) {
                    if (outline_val_in_s(ctx, blks, in_s, nb, MLIR_GetOpOperand(ctx, op, k))) {
                        s_ok = false; break;
                    }
                }
                if (i + 1 == no && s_ok) {
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t si = 0; si < ns && s_ok; si++) {
                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                        for (size_t k = 0; k < nso; k++) {
                            if (outline_val_in_s(ctx, blks, in_s, nb, MLIR_GetOpSuccessorOperand(ctx, op, si, k))) {
                                s_ok = false; break;
                            }
                        }
                    }
                }
            }
        }
        size_t n_exit_args = (!is_tail_ret && exit_term != MLIR_INVALID_HANDLE)
            ? MLIR_GetOpNumSuccessorOperands(ctx, exit_term, 0) : 0;
        MLIR_ValueHandle exit_args[16];
        if (n_exit_args > 16) return false;
        for (size_t k = 0; k < n_exit_args && s_ok; k++) {
            MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(ctx, exit_term, 0, k);
            exit_args[k] = v;
            if (outline_val_in_s(ctx, blks, in_s, nb, v)) { s_ok = false; break; }
        }
        if (!s_ok) return false;

        // Collect external values used inside S: split into remat ops (to clone) vs live-in args (<= 4).
        MLIR_ValueHandle live_in[4];
        size_t n_in = 0;
        MLIR_OpHandle remat_ops[64];
        size_t n_remat = 0;
        for (size_t b = 0; b < nb && s_ok; b++) {
            if (!in_s[b]) continue;
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t i = 0; i < no && s_ok; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                if (op == exit_term) continue; // replaced by llvm.return()
                size_t nop = MLIR_GetOpNumOperands(ctx, op);
                for (size_t k = 0; k < nop && s_ok; k++) {
                    MLIR_ValueHandle v = MLIR_GetOpOperand(ctx, op, k);
                    MLIR_OpHandle dv = MLIR_GetValueDefiningOp(ctx, v);
                    bool def_in_s = false;
                    if (dv != MLIR_INVALID_HANDLE) {
                        MLIR_BlockHandle db = MLIR_GetOpParentBlock(ctx, dv);
                        for (size_t sbi = 0; sbi < nb; sbi++)
                            if (in_s[sbi] && blks[sbi] == db) { def_in_s = true; break; }
                    } else {
                        for (size_t sbi = 0; sbi < nb && !def_in_s; sbi++) {
                            if (!in_s[sbi]) continue;
                            size_t na = MLIR_GetBlockNumArgs(ctx, blks[sbi]);
                            for (size_t a = 0; a < na; a++)
                                if (MLIR_GetBlockArg(ctx, blks[sbi], a) == v) { def_in_s = true; break; }
                        }
                    }
                    if (def_in_s) continue;
                    if (dv != MLIR_INVALID_HANDLE) {
                        MLIR_OpType dt = MLIR_GetOpType(ctx, dv);
                        if (dt == OP_TYPE_LLVM_ALLOCA) { s_ok = false; break; }
                        if (dt == OP_TYPE_LLVM_MLIR_CONSTANT || dt == OP_TYPE_LLVM_MLIR_ZERO ||
                            dt == OP_TYPE_LLVM_MLIR_NULL || dt == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                            bool seen = false;
                            for (size_t r = 0; r < n_remat; r++) if (remat_ops[r] == dv) { seen = true; break; }
                            if (!seen) {
                                if (n_remat >= 64) { s_ok = false; break; }
                                remat_ops[n_remat++] = dv;
                            }
                            continue;
                        }
                    }
                    bool seen = false;
                    for (size_t l = 0; l < n_in; l++) if (live_in[l] == v) { seen = true; break; }
                    if (!seen) {
                        if (n_in >= 4) { s_ok = false; break; }
                        live_in[n_in++] = v;
                    }
                }
                if (i + 1 == no && s_ok) {
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t si = 0; si < ns && s_ok; si++) {
                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                        for (size_t k = 0; k < nso && s_ok; k++) {
                            MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                            MLIR_OpHandle dv = MLIR_GetValueDefiningOp(ctx, v);
                            bool def_in_s = false;
                            if (dv != MLIR_INVALID_HANDLE) {
                                MLIR_BlockHandle db = MLIR_GetOpParentBlock(ctx, dv);
                                for (size_t sbi = 0; sbi < nb; sbi++)
                                    if (in_s[sbi] && blks[sbi] == db) { def_in_s = true; break; }
                            } else {
                                for (size_t sbi = 0; sbi < nb && !def_in_s; sbi++) {
                                    if (!in_s[sbi]) continue;
                                    size_t na = MLIR_GetBlockNumArgs(ctx, blks[sbi]);
                                    for (size_t a = 0; a < na; a++)
                                        if (MLIR_GetBlockArg(ctx, blks[sbi], a) == v) { def_in_s = true; break; }
                                }
                            }
                            if (def_in_s) continue;
                            if (dv != MLIR_INVALID_HANDLE) {
                                MLIR_OpType dt = MLIR_GetOpType(ctx, dv);
                                if (dt == OP_TYPE_LLVM_ALLOCA) { s_ok = false; break; }
                                if (dt == OP_TYPE_LLVM_MLIR_CONSTANT || dt == OP_TYPE_LLVM_MLIR_ZERO ||
                                    dt == OP_TYPE_LLVM_MLIR_NULL || dt == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                                    bool seen = false;
                                    for (size_t r = 0; r < n_remat; r++) if (remat_ops[r] == dv) { seen = true; break; }
                                    if (!seen) {
                                        if (n_remat >= 64) { s_ok = false; break; }
                                        remat_ops[n_remat++] = dv;
                                    }
                                    continue;
                                }
                            }
                            bool seen = false;
                            for (size_t l = 0; l < n_in; l++) if (live_in[l] == v) { seen = true; break; }
                            if (!seen) {
                                if (n_in >= 4) { s_ok = false; break; }
                                live_in[n_in++] = v;
                            }
                        }
                    }
                }
            }
        }
        if (!s_ok) return false;

        // Build outlined function `@__cold_outline_<id>`.
        char name_buf[48];
        memcpy(name_buf, "__cold_outline_", 15);
        uint32_t oid = (*next_id)++;
        char digs[16]; int nd = 0;
        do { digs[nd++] = (char)('0' + (oid % 10u)); oid /= 10u; } while (oid > 0);
        int nlen = 15;
        while (nd > 0) name_buf[nlen++] = digs[--nd];
        name_buf[nlen] = '\0';
        string cname = { name_buf, (size_t)nlen };
        MLIR_TypeHandle arg_tys[4];
        for (size_t l = 0; l < n_in; l++) arg_tys[l] = MLIR_GetValueType(ctx, live_in[l]);
        MLIR_TypeHandle void_ty = MLIR_CreateTypeLLVMVoid(ctx);
        MLIR_TypeHandle fty = MLIR_CreateTypeLLVMFunction(ctx, void_ty, n_in ? arg_tys : NULL, n_in, false);
        MLIR_RegionHandle nreg = MLIR_CreateRegion(ctx);
        MLIR_BlockHandle e0 = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, nreg, e0);

        OptVMap vmap;
        opt_vmap_init(&vmap, 64);
        for (size_t l = 0; l < n_in; l++) {
            MLIR_ValueHandle a = MLIR_AddBlockArgument(ctx, e0, arg_tys[l], MLIR_INVALID_HANDLE);
            opt_vmap_put(&vmap, live_in[l], a);
        }
        for (size_t r = 0; r < n_remat; r++) {
            inl_clone_nonterm_op(ctx, remat_ops[r], e0, &vmap);
        }
        MLIR_BlockHandle new_blks[64];
        for (size_t b = 0; b < nb; b++) {
            if (!in_s[b]) { new_blks[b] = MLIR_INVALID_HANDLE; continue; }
            MLIR_BlockHandle nbk = MLIR_CreateBlock(ctx);
            MLIR_AppendRegionBlock(ctx, nreg, nbk);
            new_blks[b] = nbk;
            size_t na = MLIR_GetBlockNumArgs(ctx, blks[b]);
            for (size_t a = 0; a < na; a++) {
                MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, blks[b], a);
                MLIR_ValueHandle na_v = MLIR_AddBlockArgument(ctx, nbk, MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
                opt_vmap_put(&vmap, oa, na_v);
            }
        }
        MLIR_AppendBlockOp(ctx, e0, opt_create_br(ctx, new_blks[hdr], NULL, 0));

        // Compute RPO order of blocks inside S starting from `hdr` so every dominating
        // definition is cloned into `vmap` before any of its uses.
        uint32_t s_rpo[64];
        size_t n_srpo = 0;
        {
            uint8_t svis[64]; memset(svis, 0, sizeof(svis));
            uint32_t sb_stk[64], ssi_stk[64];
            size_t ssp = 0;
            svis[hdr] = 1; sb_stk[ssp] = (uint32_t)hdr; ssi_stk[ssp] = 0; ssp++;
            while (ssp > 0) {
                uint32_t cur = sb_stk[ssp - 1];
                uint32_t si = ssi_stk[ssp - 1];
                size_t cno = MLIR_GetBlockNumOps(ctx, blks[cur]);
                MLIR_OpHandle ct = (cno > 0) ? MLIR_GetBlockOp(ctx, blks[cur], cno - 1) : MLIR_INVALID_HANDLE;
                size_t cns = (ct != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, ct) : 0;
                if (si < cns) {
                    ssi_stk[ssp - 1] = si + 1;
                    MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, ct, si);
                    for (size_t k = 0; k < nb; k++) {
                        if (blks[k] == sb && in_s[k] && !svis[k]) {
                            svis[k] = 1; sb_stk[ssp] = (uint32_t)k; ssi_stk[ssp] = 0; ssp++;
                            break;
                        }
                    }
                } else {
                    ssp--;
                    s_rpo[n_srpo++] = cur;
                }
            }
            for (size_t i = 0; i < n_srpo / 2; i++) {
                uint32_t tmp = s_rpo[i]; s_rpo[i] = s_rpo[n_srpo - 1 - i]; s_rpo[n_srpo - 1 - i] = tmp;
            }
        }
        // Clone all ops of S into new_blks in RPO order.
        for (size_t ri = 0; ri < n_srpo; ri++) {
            size_t b = s_rpo[ri];
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t i = 0; i + 1 < no; i++) {
                inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, blks[b], i), new_blks[b], &vmap);
            }
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
            bool term_is_ret_exit = (term == exit_term);
            if (!term_is_ret_exit && is_tail_ret &&
                MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_BR &&
                MLIR_GetOpNumSuccessors(ctx, term) == 1) {
                MLIR_BlockHandle osb = MLIR_GetOpSuccessor(ctx, term, 0);
                size_t tk = nb;
                for (size_t k = 0; k < nb; k++) if (blks[k] == osb) { tk = k; break; }
                if (tk < nb && !in_s[tk]) term_is_ret_exit = true;
            }
            if (term_is_ret_exit) {
                MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
                rsp.type = OP_TYPE_LLVM_RETURN;
                MLIR_AppendBlockOp(ctx, new_blks[b], MLIR_CreateOpFromSpec(ctx, &rsp));
            } else {
                MLIR_OpType tt = MLIR_GetOpType(ctx, term);
                size_t nop = MLIR_GetOpNumOperands(ctx, term);
                size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
                MLIR_ValueHandle ops_buf[65];
                MLIR_BlockHandle succ_buf[8];
                uint32_t cnt_buf[8];
                size_t nf = 0;
                for (size_t k = 0; k < nop && nf < 65; k++)
                    ops_buf[nf++] = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, term, k));
                for (size_t si = 0; si < ns && si < 8; si++) {
                    MLIR_BlockHandle osb = MLIR_GetOpSuccessor(ctx, term, si);
                    MLIR_BlockHandle nsb = osb;
                    for (size_t k = 0; k < nb; k++) if (blks[k] == osb) { nsb = new_blks[k]; break; }
                    succ_buf[si] = nsb;
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term, si);
                    cnt_buf[si] = (uint32_t)nso;
                    for (size_t k = 0; k < nso && nf < 65; k++)
                        ops_buf[nf++] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, term, si, k));
                }
                MLIR_OpSpec tsp; memset(&tsp, 0, sizeof(tsp));
                tsp.type = tt;
                tsp.operands = nf ? ops_buf : NULL; tsp.n_operands = nf;
                tsp.successors = ns ? succ_buf : NULL; tsp.n_successors = ns;
                tsp.successor_operand_counts = ns ? cnt_buf : NULL;
                MLIR_AppendBlockOp(ctx, new_blks[b], MLIR_CreateOpFromSpec(ctx, &tsp));
            }
        }
        opt_vmap_free(&vmap);

        MLIR_NamedAttr fn_attrs[3] = {
            MLIR_Named(MLIR_KEY_SYM_NAME, MLIR_CreateAttributeString(ctx, cname)),
            MLIR_Named(MLIR_KEY_FUNCTION_TYPE, MLIR_CreateAttributeType(ctx, fty)),
            MLIR_Named(MLIR_KEY_LINKAGE, MLIR_CreateAttributeLLVMLinkageInternal(ctx)),
        };
        MLIR_OpSpec fsp; memset(&fsp, 0, sizeof(fsp));
        fsp.type = OP_TYPE_LLVM_FUNC;
        fsp.attrs = fn_attrs; fsp.n_attrs = 3;
        fsp.regions = &nreg; fsp.n_regions = 1;
        MLIR_AppendBlockOp(ctx, mb, MLIR_CreateOpFromSpec(ctx, &fsp));

        // Rewrite `blks[hdr]` in original `fn` to: `call @__cold_outline_<id>(live_in...) ; br ^exit_blk(exit_args...)`.
        // First erase terminators of `blks[hdr]` and all dead blocks in `in_s` so
        // no block targets another dead block, then erase dead blocks (dropping their
        // op uses), then erase the remaining ops in `blks[hdr]` in reverse order.
        {
            size_t hno = MLIR_GetBlockNumOps(ctx, blks[hdr]);
            if (hno > 0) MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blks[hdr], hno - 1));
        }
        for (size_t b = 1; b < nb; b++) {
            if (in_s[b] && b != hdr) {
                size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                if (no > 0) MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blks[b], no - 1));
            }
        }
        for (size_t b = nb; b-- > 1; ) {
            if (in_s[b] && b != hdr) MLIR_EraseBlock(ctx, blks[b]);
        }
        for (size_t k = MLIR_GetBlockNumOps(ctx, blks[hdr]); k-- > 0; )
            MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blks[hdr], k));

        char callee_buf[50];
        callee_buf[0] = '@';
        memcpy(callee_buf + 1, name_buf, (size_t)nlen);
        string callee_s = { callee_buf, (size_t)nlen + 1 };
        MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_CALLEE, MLIR_CreateAttributeString(ctx, callee_s));
        MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
        csp.type = OP_TYPE_LLVM_CALL;
        csp.operands = n_in ? live_in : NULL; csp.n_operands = n_in;
        csp.attrs = &cattr; csp.n_attrs = 1;
        MLIR_AppendBlockOp(ctx, blks[hdr], MLIR_CreateOpFromSpec(ctx, &csp));
        if (is_tail_ret) {
            MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
            rsp.type = OP_TYPE_LLVM_RETURN;
            MLIR_AppendBlockOp(ctx, blks[hdr], MLIR_CreateOpFromSpec(ctx, &rsp));
        } else {
            MLIR_AppendBlockOp(ctx, blks[hdr], opt_create_br(ctx, exit_blk, n_exit_args ? exit_args : NULL, n_exit_args));
        }
        return true;
    }
    return false;
}

// Pure-guard fast-path splitting (IR-level shrink-wrapping):
// If a function `fn` has real non-tail calls (or slow-path allocas) that force a
// stack frame and callee-saved register spills on every invocation, yet possesses a
// side-effect-free guard prefix `P[0..plen-1]` leading into a closed, call-free,
// alloca-free fast-tail sub-CFG `T[0..nt-1]` that performs real state updates
// (`>= 1` store/inline-mem) and returns, move `fn`'s original body into an internal
// `@__cold_slow_<id>` helper and rewrite `fn` as a tiny zero-frame leaf wrapper
// whose guard side exits sibling-tail-call `@__cold_slow_<id>`.
typedef struct {
    MLIR_BlockHandle P[8];
    size_t edge_si[8];
    size_t plen;
    MLIR_BlockHandle T[6];
    size_t nt;
    size_t call_guards;
    bool found;
} SplitFastPath;

static bool split_blk_has_call(MLIR_Context *ctx, MLIR_BlockHandle blk) {
    size_t no = MLIR_GetBlockNumOps(ctx, blk);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpType ot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i));
        if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) return true;
    }
    return false;
}

static bool split_val_in_blks(MLIR_Context *ctx, MLIR_ValueHandle v,
                              const MLIR_BlockHandle *P, size_t plen,
                              const MLIR_BlockHandle *T, size_t nt,
                              const MLIR_ValueHandle *slow_allocas, size_t n_sa) {
    for (size_t k = 0; k < n_sa; k++)
        if (slow_allocas[k] == v) return false;
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) {
        // Block argument: must belong to P[0..plen-1] or T[0..nt-1].
        for (size_t i = 0; i < plen; i++) {
            size_t na = MLIR_GetBlockNumArgs(ctx, P[i]);
            for (size_t a = 0; a < na; a++)
                if (MLIR_GetBlockArg(ctx, P[i], a) == v) return true;
        }
        for (size_t i = 0; i < nt; i++) {
            size_t na = MLIR_GetBlockNumArgs(ctx, T[i]);
            for (size_t a = 0; a < na; a++)
                if (MLIR_GetBlockArg(ctx, T[i], a) == v) return true;
        }
        return false;
    }
    MLIR_BlockHandle db = MLIR_GetOpParentBlock(ctx, d);
    for (size_t i = 0; i < plen; i++) if (P[i] == db) return true;
    for (size_t i = 0; i < nt; i++)   if (T[i] == db) return true;
    return false;
}

static bool split_try_fast_tail(MLIR_Context *ctx, MLIR_BlockHandle t_entry,
                                const MLIR_BlockHandle *P, size_t plen,
                                const MLIR_ValueHandle *slow_allocas, size_t n_sa,
                                size_t total_nb, MLIR_BlockHandle out_T[6], size_t *out_nt) {
    for (size_t i = 0; i < plen; i++) if (P[i] == t_entry) return false;
    MLIR_BlockHandle q[6];
    size_t nq = 0;
    q[nq++] = t_entry;
    size_t t_ops = 0, t_stores = 0, t_rets = 0;
    for (size_t qi = 0; qi < nq; qi++) {
        MLIR_BlockHandle u = q[qi];
        size_t no = MLIR_GetBlockNumOps(ctx, u);
        if (no == 0 || t_ops + no > 48) return false;
        t_ops += no;
        for (size_t i = 0; i + 1 < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, u, i);
            if (MLIR_GetOpNumRegions(ctx, op) > 0) return false;
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_ALLOCA || ot == OP_TYPE_LLVM_UNREACHABLE ||
                ot == OP_TYPE_LLVM_INTR_VASTART || ot == OP_TYPE_LLVM_INTR_VAEND ||
                ot == OP_TYPE_LLVM_INTR_VACOPY)
                return false;
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                bool is_imem = (cn.size == 6 && (memcmp(cn.str, "memcpy", 6) == 0 ||
                                                 memcmp(cn.str, "memset", 6) == 0)) ||
                               (cn.size == 7 && memcmp(cn.str, "memmove", 7) == 0);
                if (!is_imem) return false;
                t_stores++;
            } else if (ot == OP_TYPE_LLVM_STORE) {
                t_stores++;
            }
        }
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, u, no - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) {
            t_rets++;
        } else if (tt == OP_TYPE_LLVM_BR || tt == OP_TYPE_LLVM_COND_BR) {
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns; si++) {
                MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
                if (sb == t_entry) return false; // no backedge to t_entry
                if (MLIR_GetBlockNumArgs(ctx, sb) > 16) return false;
                for (size_t i = 0; i < plen; i++) if (P[i] == sb) return false;
                bool seen = false;
                for (size_t j = 0; j < nq; j++) if (q[j] == sb) { seen = true; break; }
                if (!seen) {
                    if (nq >= 6) return false;
                    q[nq++] = sb;
                }
            }
        } else {
            return false;
        }
    }
    if (t_rets == 0 || t_stores == 0) return false;
    // Reject deep (>=3-guard) single-store early-out shortcuts (e.g. B-tree cursor
    // cache-hit shortcuts like `*pRes = -1; return 0;` in `sqlite3BtreeTableMoveto`).
    if (t_stores == 1 && plen >= 3) return false;
    if (plen + nq + 2 > total_nb) return false;
    // Verify every operand in T is defined inside P U T and never touches slow_allocas.
    for (size_t qi = 0; qi < nq; qi++) {
        MLIR_BlockHandle u = q[qi];
        size_t no = MLIR_GetBlockNumOps(ctx, u);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, u, i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                if (!split_val_in_blks(ctx, MLIR_GetOpOperand(ctx, op, k), P, plen, q, nq, slow_allocas, n_sa))
                    return false;
            }
        }
    }
    for (size_t qi = 0; qi < nq; qi++) out_T[qi] = q[qi];
    *out_nt = nq;
    return true;
}

static void split_dfs_prefix(MLIR_Context *ctx, MLIR_BlockHandle cur, size_t depth,
                             size_t prefix_ops, bool had_cond,
                             MLIR_BlockHandle cur_P[8], size_t cur_esi[8],
                             const MLIR_ValueHandle *slow_allocas, size_t n_sa,
                             size_t total_nb, int *budget, SplitFastPath *best) {
    if (depth >= 8 || *budget <= 0) return;
    (*budget)--;
    size_t no = MLIR_GetBlockNumOps(ctx, cur);
    if (no == 0 || no > 48 || prefix_ops + no > 96) return;
    cur_P[depth] = cur;
    // Check every non-terminator op in `cur` is pure (or skipped entry alloca) and
    // only uses values defined in cur_P[0..depth] (and never slow_allocas).
    for (size_t i = 0; i + 1 < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, cur, i);
        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
        if (depth == 0 && ot == OP_TYPE_LLVM_ALLOCA) continue;
        if (depth == 0 && ot == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, op) == 2 &&
            MLIR_GetOpNumAttributes(ctx, op) == 0) {
            MLIR_ValueHandle ptr = MLIR_GetOpOperand(ctx, op, 1);
            bool is_sa = false;
            for (size_t k = 0; k < n_sa; k++)
                if (slow_allocas[k] == ptr) { is_sa = true; break; }
            if (is_sa) {
                MLIR_OpHandle vd = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
                if (vd != MLIR_INVALID_HANDLE) {
                    MLIR_OpType vt = MLIR_GetOpType(ctx, vd);
                    if (vt == OP_TYPE_LLVM_MLIR_CONSTANT || vt == OP_TYPE_LLVM_MLIR_ZERO ||
                        vt == OP_TYPE_LLVM_MLIR_NULL)
                        continue;
                }
            }
        }
        if (!inl_op_is_pure_for_partial(ctx, op)) return;
        size_t nop = MLIR_GetOpNumOperands(ctx, op);
        for (size_t k = 0; k < nop; k++) {
            if (!split_val_in_blks(ctx, MLIR_GetOpOperand(ctx, op, k), cur_P, depth + 1, NULL, 0, slow_allocas, n_sa))
                return;
        }
    }
    MLIR_OpHandle term = MLIR_GetBlockOp(ctx, cur, no - 1);
    MLIR_OpType tt = MLIR_GetOpType(ctx, term);
    if (tt != OP_TYPE_LLVM_BR && tt != OP_TYPE_LLVM_COND_BR) return;
    // Never treat an entry pointer argument `== NULL` guard arm, OR a non-constant
    // runtime-key equality guard arm (`field == arg`, e.g. `info.nKey == intKey`
    // cache-hit shortcut in `sqlite3BtreeTableMoveto`), as the hot fast path.
    int skip_null_si = -1;
    if (tt == OP_TYPE_LLVM_COND_BR) {
        MLIR_ValueHandle cv = MLIR_GetOpOperand(ctx, term, 0);
        if (!split_val_in_blks(ctx, cv, cur_P, depth + 1, NULL, 0, slow_allocas, n_sa))
            return;
        MLIR_OpHandle cd = MLIR_GetValueDefiningOp(ctx, cv);
        if (cd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, cd) == OP_TYPE_LLVM_FCMP)
            return;
        if (cd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, cd) == OP_TYPE_LLVM_ICMP) {
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, cd, MLIR_KEY_PREDICATE);
            int64_t pred = (pa != MLIR_INVALID_HANDLE) ? MLIR_GetAttributeInteger(ctx, pa) : -1;
            if (pred == 0 || pred == 1) {
                MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, cd, 0);
                MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, cd, 1);
                MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, o0);
                MLIR_OpHandle d1 = MLIR_GetValueDefiningOp(ctx, o1);
                MLIR_OpType t0 = (d0 != MLIR_INVALID_HANDLE) ? MLIR_GetOpType(ctx, d0) : (MLIR_OpType)0;
                MLIR_OpType t1 = (d1 != MLIR_INVALID_HANDLE) ? MLIR_GetOpType(ctx, d1) : (MLIR_OpType)0;
                bool o0_null = (d0 != MLIR_INVALID_HANDLE) && (t0 == OP_TYPE_LLVM_MLIR_ZERO || t0 == OP_TYPE_LLVM_MLIR_NULL);
                bool o1_null = (d1 != MLIR_INVALID_HANDLE) && (t1 == OP_TYPE_LLVM_MLIR_ZERO || t1 == OP_TYPE_LLVM_MLIR_NULL);
                bool o0_const = o0_null || ((d0 != MLIR_INVALID_HANDLE) && (t0 == OP_TYPE_LLVM_MLIR_CONSTANT || t0 == OP_TYPE_LLVM_MLIR_ADDRESSOF));
                bool o1_const = o1_null || ((d1 != MLIR_INVALID_HANDLE) && (t1 == OP_TYPE_LLVM_MLIR_CONSTANT || t1 == OP_TYPE_LLVM_MLIR_ADDRESSOF));
                if (!o0_const && !o1_const) {
                    skip_null_si = (pred == 0) ? 0 : 1;
                } else {
                    MLIR_ValueHandle pv = o1_null ? o0 : (o0_null ? o1 : MLIR_INVALID_HANDLE);
                    if (pv != MLIR_INVALID_HANDLE &&
                        MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, pv)) == MLIR_TYPE_KIND_LLVM_POINTER &&
                        MLIR_GetValueDefiningOp(ctx, pv) == MLIR_INVALID_HANDLE) {
                        size_t ena = MLIR_GetBlockNumArgs(ctx, cur_P[0]);
                        for (size_t ea = 0; ea < ena; ea++) {
                            if (MLIR_GetBlockArg(ctx, cur_P[0], ea) == pv) {
                                skip_null_si = (pred == 0) ? 0 : 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    bool next_had_cond = had_cond || (tt == OP_TYPE_LLVM_COND_BR);
    size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
    for (size_t si = 0; si < ns; si++) {
        if ((int)si == skip_null_si) continue;
        MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
        // Verify successor operands on this edge are defined in cur_P[0..depth].
        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term, si);
        bool edge_ok = (nso == MLIR_GetBlockNumArgs(ctx, sb));
        for (size_t k = 0; k < nso && edge_ok; k++) {
            if (!split_val_in_blks(ctx, MLIR_GetOpSuccessorOperand(ctx, term, si, k),
                                   cur_P, depth + 1, NULL, 0, slow_allocas, n_sa))
                edge_ok = false;
        }
        if (!edge_ok) continue;
        bool in_p = false;
        for (size_t i = 0; i <= depth; i++) if (cur_P[i] == sb) { in_p = true; break; }
        if (in_p) continue;
        cur_esi[depth] = si;
        if (next_had_cond) {
            MLIR_BlockHandle cand_T[6];
            size_t cand_nt = 0;
            if (split_try_fast_tail(ctx, sb, cur_P, depth + 1, slow_allocas, n_sa, total_nb, cand_T, &cand_nt)) {
                size_t cg = 0;
                for (size_t i = 0; i <= depth; i++) {
                    size_t pno = MLIR_GetBlockNumOps(ctx, cur_P[i]);
                    MLIR_OpHandle pt = MLIR_GetBlockOp(ctx, cur_P[i], pno - 1);
                    if (MLIR_GetOpType(ctx, pt) == OP_TYPE_LLVM_COND_BR &&
                        split_blk_has_call(ctx, MLIR_GetOpSuccessor(ctx, pt, 1 - cur_esi[i])))
                        cg++;
                }
                size_t tot_blks = depth + 1 + cand_nt;
                size_t best_blks = best->plen + best->nt;
                if (!best->found || tot_blks < best_blks ||
                    (tot_blks == best_blks && cg < best->call_guards)) {
                    best->found = true;
                    best->plen = depth + 1;
                    for (size_t i = 0; i < best->plen; i++) {
                        best->P[i] = cur_P[i];
                        best->edge_si[i] = cur_esi[i];
                    }
                    best->nt = cand_nt;
                    for (size_t i = 0; i < cand_nt; i++) best->T[i] = cand_T[i];
                    best->call_guards = cg;
                }
                continue;
            }
        }
        split_dfs_prefix(ctx, sb, depth + 1, prefix_ops + no, next_had_cond,
                         cur_P, cur_esi, slow_allocas, n_sa, total_nb, budget, best);
    }
}

static bool split_cold_slowpath_func(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                     MLIR_OpHandle fn, uint32_t *next_id) {
    string fname = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
    if (fname.size == 0) return false;
    if (fname.size == 4 && memcmp(fname.str, "main", 4) == 0) return false;
    if (fname.size > 15 && memcmp(fname.str, "__cold_outline_", 15) == 0) return false;
    if (fname.size > 12 && memcmp(fname.str, "__cold_slow_", 12) == 0) return false;
    if (fname.size > 11 && memcmp(fname.str, "__spec_ind_", 11) == 0) return false;
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return false;
    MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_FUNCTION_TYPE);
    if (fta == MLIR_INVALID_HANDLE) return false;
    MLIR_TypeHandle fty = MLIR_GetAttributeTypeValue(ctx, fta);
    if (fty == MLIR_INVALID_HANDLE || MLIR_GetTypeFunctionIsVarArg(ctx, fty)) return false;

    bool ret_void = true;
    MLIR_TypeHandle ret_ty = MLIR_INVALID_HANDLE;
    size_t nres = MLIR_GetTypeFunctionNumResults(ctx, fty);
    if (nres == 1) {
        ret_ty = MLIR_GetTypeFunctionResult(ctx, fty, 0);
        MLIR_TypeKind rk = MLIR_GetTypeKind(ctx, ret_ty);
        if (rk == MLIR_TYPE_KIND_LLVM_VOID) ret_void = true;
        else if (rk == MLIR_TYPE_KIND_INTEGER || rk == MLIR_TYPE_KIND_LLVM_POINTER) ret_void = false;
        else return false;
    } else if (nres > 1) {
        return false;
    }

    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 8 || nb > 96) return false;
    MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
    size_t n_args = MLIR_GetBlockNumArgs(ctx, e0);
    if (n_args > 6) return false;
    for (size_t a = 0; a < n_args; a++) {
        MLIR_TypeKind ak = MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, e0, a)));
        if (ak != MLIR_TYPE_KIND_INTEGER && ak != MLIR_TYPE_KIND_LLVM_POINTER) return false;
    }

    // Require at least 2 real non-tail calls (or >=1 non-tail call + entry allocas)
    // so splitting genuinely eliminates a heavy stack frame on the hot fast path.
    size_t n_nontail_calls = 0;
    MLIR_ValueHandle slow_allocas[16];
    size_t n_sa = 0;
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, blk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_INTR_VASTART || ot == OP_TYPE_LLVM_INTR_VAEND ||
                ot == OP_TYPE_LLVM_INTR_VACOPY)
                return false;
            if (b == 0 && ot == OP_TYPE_LLVM_ALLOCA) {
                if (n_sa >= 16 || MLIR_GetOpNumResults(ctx, op) != 1) return false;
                slow_allocas[n_sa++] = MLIR_GetOpResult(ctx, op, 0);
            }
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                bool is_imem = (cn.size == 6 && (memcmp(cn.str, "memcpy", 6) == 0 ||
                                                 memcmp(cn.str, "memset", 6) == 0)) ||
                               (cn.size == 7 && memcmp(cn.str, "memmove", 7) == 0);
                if (!is_imem && !inl_is_tail_call(ctx, blk, i, no, op))
                    n_nontail_calls++;
            }
        }
    }
    if (n_nontail_calls < 2 && !(n_nontail_calls >= 1 && n_sa > 0)) return false;

    SplitFastPath best;
    memset(&best, 0, sizeof(best));
    MLIR_BlockHandle cur_P[8];
    size_t cur_esi[8];
    int budget = 64;
    split_dfs_prefix(ctx, e0, 0, 0, false, cur_P, cur_esi, slow_allocas, n_sa, nb, &budget, &best);
    if (!best.found) return false;

    // Move all original blocks of `fn` into `@__cold_slow_<id>` (O(nb), zero slow-path cloning!).
    char name_buf[48];
    memcpy(name_buf, "__cold_slow_", 12);
    uint32_t oid = (*next_id)++;
    char digs[16]; int nd = 0;
    do { digs[nd++] = (char)('0' + (oid % 10u)); oid /= 10u; } while (oid > 0);
    int nlen = 12;
    while (nd > 0) name_buf[nlen++] = digs[--nd];
    name_buf[nlen] = '\0';
    string cname = { name_buf, (size_t)nlen };

    MLIR_BlockHandle orig_blks[96];
    for (size_t b = 0; b < nb; b++) orig_blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
    MLIR_RegionHandle slow_reg = MLIR_CreateRegion(ctx);
    MLIR_MoveBlocksToRegionEnd(ctx, orig_blks, nb, slow_reg);

    MLIR_NamedAttr fn_attrs[3] = {
        MLIR_Named(MLIR_KEY_SYM_NAME, MLIR_CreateAttributeString(ctx, cname)),
        MLIR_Named(MLIR_KEY_FUNCTION_TYPE, fta),
        MLIR_Named(MLIR_KEY_LINKAGE, MLIR_CreateAttributeLLVMLinkageInternal(ctx)),
    };
    MLIR_OpSpec fsp; memset(&fsp, 0, sizeof(fsp));
    fsp.type = OP_TYPE_LLVM_FUNC;
    fsp.attrs = fn_attrs; fsp.n_attrs = 3;
    fsp.regions = &slow_reg; fsp.n_regions = 1;
    MLIR_AppendBlockOp(ctx, mb, MLIR_CreateOpFromSpec(ctx, &fsp));

    // Build tiny fast-path leaf wrapper in `fn`'s region `reg`:
    //   new_P[0..plen-1] -> new_T[0..nt-1]  (side exits -> slow_blk)
    MLIR_BlockHandle new_P[8], new_T[6];
    for (size_t i = 0; i < best.plen; i++) {
        new_P[i] = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, reg, new_P[i]);
    }
    for (size_t i = 0; i < best.nt; i++) {
        new_T[i] = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, reg, new_T[i]);
    }
    MLIR_BlockHandle slow_blk = MLIR_CreateBlock(ctx);
    MLIR_AppendRegionBlock(ctx, reg, slow_blk);

    OptVMap vmap;
    opt_vmap_init(&vmap, 64);
    MLIR_ValueHandle new_args[6];
    for (size_t a = 0; a < n_args; a++) {
        MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, best.P[0], a);
        new_args[a] = MLIR_AddBlockArgument(ctx, new_P[0], MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
        opt_vmap_put(&vmap, oa, new_args[a]);
    }
    // Create block args for T[1..nt-1] up front so backedges/forward edges resolve cleanly.
    for (size_t j = 1; j < best.nt; j++) {
        size_t tna = MLIR_GetBlockNumArgs(ctx, best.T[j]);
        for (size_t a = 0; a < tna; a++) {
            MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, best.T[j], a);
            MLIR_ValueHandle na = MLIR_AddBlockArgument(ctx, new_T[j], MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
            opt_vmap_put(&vmap, oa, na);
        }
    }
    // Clone guard prefix P[0..plen-1].
    for (size_t i = 0; i < best.plen; i++) {
        if (i > 0) {
            MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, best.P[i - 1], MLIR_GetBlockNumOps(ctx, best.P[i - 1]) - 1);
            size_t pna = MLIR_GetBlockNumArgs(ctx, best.P[i]);
            for (size_t a = 0; a < pna; a++) {
                MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, best.P[i], a);
                MLIR_ValueHandle ev = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, pterm, best.edge_si[i - 1], a));
                opt_vmap_put(&vmap, oa, ev);
            }
        }
        size_t no = MLIR_GetBlockNumOps(ctx, best.P[i]);
        for (size_t oi = 0; oi + 1 < no; oi++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, best.P[i], oi);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (i == 0 && ot == OP_TYPE_LLVM_ALLOCA) continue;
            if (i == 0 && ot == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, op) == 2 &&
                MLIR_GetOpNumAttributes(ctx, op) == 0) {
                MLIR_ValueHandle ptr = MLIR_GetOpOperand(ctx, op, 1);
                bool is_sa = false;
                for (size_t k = 0; k < n_sa; k++)
                    if (slow_allocas[k] == ptr) { is_sa = true; break; }
                if (is_sa) continue;
            }
            inl_clone_nonterm_op(ctx, op, new_P[i], &vmap);
        }
        MLIR_BlockHandle nxt_fast = (i + 1 < best.plen) ? new_P[i + 1] : new_T[0];
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, best.P[i], no - 1);
        if (MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_BR) {
            MLIR_AppendBlockOp(ctx, new_P[i], opt_create_br(ctx, nxt_fast, NULL, 0));
        } else {
            MLIR_ValueHandle cond = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, term, 0));
            MLIR_BlockHandle sc[2];
            uint32_t scnt[2] = { 0, 0 };
            if (best.edge_si[i] == 0) { sc[0] = nxt_fast; sc[1] = slow_blk; }
            else                      { sc[0] = slow_blk; sc[1] = nxt_fast; }
            MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
            csp.type = OP_TYPE_LLVM_COND_BR;
            csp.operands = &cond; csp.n_operands = 1;
            csp.successors = sc; csp.n_successors = 2;
            csp.successor_operand_counts = scnt;
            MLIR_AppendBlockOp(ctx, new_P[i], MLIR_CreateOpFromSpec(ctx, &csp));
        }
    }
    // Bind T[0]'s block args to the concrete edge operands from P[plen-1] -> T[0].
    {
        MLIR_OpHandle lterm = MLIR_GetBlockOp(ctx, best.P[best.plen - 1],
                                              MLIR_GetBlockNumOps(ctx, best.P[best.plen - 1]) - 1);
        size_t t0na = MLIR_GetBlockNumArgs(ctx, best.T[0]);
        for (size_t a = 0; a < t0na; a++) {
            MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, best.T[0], a);
            MLIR_ValueHandle ev = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, lterm, best.edge_si[best.plen - 1], a));
            opt_vmap_put(&vmap, oa, ev);
        }
    }
    // Clone all non-terminator ops of T[0..nt-1] first, then all terminators.
    for (size_t j = 0; j < best.nt; j++) {
        size_t no = MLIR_GetBlockNumOps(ctx, best.T[j]);
        for (size_t oi = 0; oi + 1 < no; oi++)
            inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, best.T[j], oi), new_T[j], &vmap);
    }
    for (size_t j = 0; j < best.nt; j++) {
        size_t no = MLIR_GetBlockNumOps(ctx, best.T[j]);
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, best.T[j], no - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) {
            size_t rnop = MLIR_GetOpNumOperands(ctx, term);
            MLIR_ValueHandle rv = (rnop == 1) ? opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, term, 0)) : MLIR_INVALID_HANDLE;
            MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
            rsp.type = tt;
            rsp.operands = rnop ? &rv : NULL; rsp.n_operands = rnop;
            MLIR_AppendBlockOp(ctx, new_T[j], MLIR_CreateOpFromSpec(ctx, &rsp));
        } else {
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            MLIR_BlockHandle succ_buf[2];
            uint32_t cnt_buf[2];
            MLIR_ValueHandle ops_buf[65];
            size_t nf = 0;
            if (tt == OP_TYPE_LLVM_COND_BR)
                ops_buf[nf++] = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, term, 0));
            for (size_t si = 0; si < ns; si++) {
                MLIR_BlockHandle os = MLIR_GetOpSuccessor(ctx, term, si);
                MLIR_BlockHandle nsb = os;
                for (size_t k = 0; k < best.nt; k++) if (best.T[k] == os) { nsb = new_T[k]; break; }
                succ_buf[si] = nsb;
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term, si);
                cnt_buf[si] = (uint32_t)nso;
                for (size_t k = 0; k < nso && nf < 65; k++)
                    ops_buf[nf++] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, term, si, k));
            }
            MLIR_OpSpec tsp; memset(&tsp, 0, sizeof(tsp));
            tsp.type = tt;
            tsp.operands = nf ? ops_buf : NULL; tsp.n_operands = nf;
            tsp.successors = succ_buf; tsp.n_successors = ns;
            tsp.successor_operand_counts = cnt_buf;
            MLIR_AppendBlockOp(ctx, new_T[j], MLIR_CreateOpFromSpec(ctx, &tsp));
        }
    }
    opt_vmap_free(&vmap);

    // Build `slow_blk`: sibling tail call to `@__cold_slow_<id>(new_args...)`.
    char callee_buf[50];
    callee_buf[0] = '@';
    memcpy(callee_buf + 1, name_buf, (size_t)nlen);
    string callee_s = { callee_buf, (size_t)nlen + 1 };
    MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_CALLEE, MLIR_CreateAttributeString(ctx, callee_s));
    MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
    csp.type = OP_TYPE_LLVM_CALL;
    csp.operands = n_args ? new_args : NULL; csp.n_operands = n_args;
    csp.result_types = ret_void ? NULL : &ret_ty;
    csp.n_results = ret_void ? 0 : 1;
    csp.attrs = &cattr; csp.n_attrs = 1;
    MLIR_OpHandle call_op = MLIR_CreateOpFromSpec(ctx, &csp);
    MLIR_AppendBlockOp(ctx, slow_blk, call_op);
    MLIR_ValueHandle call_rv = ret_void ? MLIR_INVALID_HANDLE : MLIR_GetOpResult(ctx, call_op, 0);
    MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
    rsp.type = OP_TYPE_LLVM_RETURN;
    rsp.operands = ret_void ? NULL : &call_rv;
    rsp.n_operands = ret_void ? 0 : 1;
    MLIR_AppendBlockOp(ctx, slow_blk, MLIR_CreateOpFromSpec(ctx, &rsp));
    return true;
}

static uint32_t g_outline_id = 0;

// Inline tiny fast-path wrappers produced by `split_cold_slowpath_func` (wrappers
// ending in a cold tail-call to `@__cold_slow_*`, <= 50 ops, <= 10 blocks, no loops
// or allocas) into small/medium callers (<= 450 ops). Keeps huge VM loops like
// `luaV_execute` / `sqlite3VdbeExec` untouched while turning callers such as
// `sqlite3_bind_*` (+ `vdbeUnbind`) and `sqlite3_reset` (+ `sqlite3VdbeReset`)
// into zero-frame leaves and exposing CSE across the inlined guard prefix.
static void inline_cold_split_wrappers(MLIR_Context *ctx, MLIR_BlockHandle mb) {
    size_t n_fns = MLIR_GetBlockNumOps(ctx, mb);
    MLIR_OpHandle wrap_fns[256];
    string wrap_names[256];
    size_t wrap_ops[256];
    size_t n_wrap = 0;
    for (size_t i = 0; i < n_fns && n_wrap < 256; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC || MLIR_GetOpNumRegions(ctx, fn) == 0)
            continue;
        MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
        size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
        if (nb < 2 || nb > 18) continue;
        bool calls_cold_slow = false;
        bool bad = false;
        size_t tot_ops = 0;
        for (size_t b = 0; b < nb && !bad; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            tot_ops += no;
            if (tot_ops > 90) { bad = true; break; }
            for (size_t oi = 0; oi < no; oi++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                if (ot == OP_TYPE_LLVM_ALLOCA || ot == OP_TYPE_LLVM_INTR_VASTART) { bad = true; break; }
                if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                    string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                    if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                    if (cn.size > 12 && memcmp(cn.str, "__cold_slow_", 12) == 0)
                        calls_cold_slow = true;
                    else
                        { bad = true; break; }
                }
            }
        }
        if (bad || !calls_cold_slow) continue;
        string sym = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
        if (!sym.size) continue;
        wrap_fns[n_wrap] = fn;
        wrap_names[n_wrap] = sym;
        wrap_ops[n_wrap] = tot_ops;
        n_wrap++;
    }
    if (n_wrap == 0) return;

    for (size_t fi = 0; fi < n_fns; fi++) {
        MLIR_OpHandle caller = MLIR_GetBlockOp(ctx, mb, fi);
        if (MLIR_GetOpType(ctx, caller) != OP_TYPE_LLVM_FUNC || MLIR_GetOpNumRegions(ctx, caller) == 0)
            continue;
        MLIR_RegionHandle creg = MLIR_GetOpRegion(ctx, caller, 0);
        size_t cnb = MLIR_GetRegionNumBlocks(ctx, creg);
        size_t caller_ops = 0;
        for (size_t b = 0; b < cnb; b++) caller_ops += MLIR_GetBlockNumOps(ctx, MLIR_GetRegionBlock(ctx, creg, b));
        if (caller_ops == 0 || caller_ops > 450) continue;
        for (size_t b = 0; b < MLIR_GetRegionNumBlocks(ctx, creg); b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, creg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t oi = 0; oi < no; oi++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                if (ot != OP_TYPE_LLVM_CALL && ot != OP_TYPE_FUNC_CALL) continue;
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                if (!cn.size) continue;
                for (size_t w = 0; w < n_wrap; w++) {
                    if (wrap_fns[w] == caller) continue;
                    if (opt_str_eq(cn, wrap_names[w]) && caller_ops + wrap_ops[w] <= 550) {
                        if (inl_inline_call(ctx, creg, bk, oi, op, wrap_fns[w])) {
                            caller_ops += wrap_ops[w];
                            goto next_blk;
                        }
                        break;
                    }
                }
            }
        next_blk:;
        }
    }
}

static void outline_cold_module(MLIR_Context *ctx, MLIR_OpHandle module, bool allow_split) {
    if (getenv("TINYC_NO_OUTLINE_COLD")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n_fns = MLIR_GetBlockNumOps(ctx, mb);
    bool any_split = false;
    for (size_t i = 0; i < n_fns; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        if (!outline_cold_func(ctx, mb, fn, &g_outline_id) && allow_split) {
            if (split_cold_slowpath_func(ctx, mb, fn, &g_outline_id))
                any_split = true;
        }
    }
    if (any_split) inline_cold_split_wrappers(ctx, mb);
}

static bool inl_is_tail_call(MLIR_Context *ctx, MLIR_BlockHandle bk, size_t i, size_t cno, MLIR_OpHandle op) {
    size_t cn_r = MLIR_GetOpNumResults(ctx, op);
    if (i + 2 == cno) {
        MLIR_OpHandle nx = MLIR_GetBlockOp(ctx, bk, i + 1);
        MLIR_OpType nt = MLIR_GetOpType(ctx, nx);
        if (nt == OP_TYPE_LLVM_RETURN) {
            size_t rn = MLIR_GetOpNumOperands(ctx, nx);
            return (rn == 0 && cn_r == 0) ||
                   (rn == 1 && cn_r == 1 && MLIR_GetOpOperand(ctx, nx, 0) == MLIR_GetOpResult(ctx, op, 0));
        }
        if (nt == OP_TYPE_LLVM_BR && MLIR_GetOpNumSuccessors(ctx, nx) == 1) {
            MLIR_BlockHandle rb = MLIR_GetOpSuccessor(ctx, nx, 0);
            size_t rno = MLIR_GetBlockNumOps(ctx, rb);
            if (rno == 1 && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, rb, 0)) == OP_TYPE_LLVM_RETURN) {
                MLIR_OpHandle ret = MLIR_GetBlockOp(ctx, rb, 0);
                size_t rn = MLIR_GetOpNumOperands(ctx, ret);
                if (rn == 0 && cn_r == 0) return true;
                if (rn == 1 && cn_r == 1 && MLIR_GetBlockNumArgs(ctx, rb) == 1 &&
                    MLIR_GetOpNumSuccessorOperands(ctx, nx, 0) == 1 &&
                    MLIR_GetOpSuccessorOperand(ctx, nx, 0, 0) == MLIR_GetOpResult(ctx, op, 0) &&
                    MLIR_GetOpOperand(ctx, ret, 0) == MLIR_GetBlockArg(ctx, rb, 0))
                    return true;
            }
        }
    } else if (i + 3 == cno && cn_r == 1) {
        MLIR_OpHandle st = MLIR_GetBlockOp(ctx, bk, i + 1);
        MLIR_OpHandle br = MLIR_GetBlockOp(ctx, bk, i + 2);
        if (MLIR_GetOpType(ctx, st) == OP_TYPE_LLVM_STORE &&
            MLIR_GetOpOperand(ctx, st, 0) == MLIR_GetOpResult(ctx, op, 0) &&
            MLIR_GetOpType(ctx, br) == OP_TYPE_LLVM_BR &&
            MLIR_GetOpNumSuccessors(ctx, br) == 1 &&
            MLIR_GetOpNumSuccessorOperands(ctx, br, 0) == 0) {
            MLIR_ValueHandle slot = MLIR_GetOpOperand(ctx, st, 1);
            MLIR_BlockHandle rb = MLIR_GetOpSuccessor(ctx, br, 0);
            if (MLIR_GetBlockNumOps(ctx, rb) == 2) {
                MLIR_OpHandle ld = MLIR_GetBlockOp(ctx, rb, 0);
                MLIR_OpHandle ret = MLIR_GetBlockOp(ctx, rb, 1);
                if (MLIR_GetOpType(ctx, ld) == OP_TYPE_LLVM_LOAD &&
                    MLIR_GetOpOperand(ctx, ld, 0) == slot &&
                    MLIR_GetOpType(ctx, ret) == OP_TYPE_LLVM_RETURN &&
                    MLIR_GetOpNumOperands(ctx, ret) == 1 &&
                    MLIR_GetOpOperand(ctx, ret, 0) == MLIR_GetOpResult(ctx, ld, 0))
                    return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Loop-invariant indirect-call function specialization (`spec_indirect_loop_module`).
//
// When a small internal looping function `M` executes a single indirect call
// inside its loop via `%fp = load ptr, gep(%StructTy, %param, 0, fld)` (where
// that load is guaranteed to execute on entry), and the module stores up to 2
// call-free-path candidate functions `@T_k` into `gep(%StructTy, _, 0, fld)`:
//   1. Clone `M` into `@__spec_ind_<id>` per `@T_k`, hoist `addressof @T_k` to
//      entry, guard the indirect call (`if (%fp == @T_k) call @T_k(...) else
//      call %fp(...)`), and immediately inline `@T_k` into the fast arm.
//   2. Clone unmodified `M` into `@__spec_ind_fb_<id>` as fallback.
//   3. Rewrite `M` into a zero-frame sibling-tail-call dispatcher:
//        if (%fp0 == @T_0) return @__spec_ind_0(args...)
//        else if (%fp0 == @T_1) return @__spec_ind_1(args...)
//        else return @__spec_ind_fb(args...)
// This is 100% sound without alias assumptions (the guard inside each clone
// preserves semantics even if a callback mutates the struct field mid-loop)
// while keeping the hot specialized loop out-of-line with zero register bloat
// in `M`'s callers.
// ---------------------------------------------------------------------------
static bool cf_get_int_const(MLIR_Context *ctx, MLIR_ValueHandle v, int64_t *out, uint32_t *out_w);
static MLIR_ValueHandle cf_make_int_const(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                          size_t idx, MLIR_TypeHandle ty, int64_t val);

static bool spec_parse_struct_field_gep(MLIR_Context *ctx, MLIR_OpHandle gep_op,
                                        MLIR_TypeHandle *out_sty,
                                        MLIR_ValueHandle *out_base,
                                        int32_t *out_fld) {
    if (gep_op == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, gep_op) != OP_TYPE_LLVM_GEP)
        return false;
    size_t nop = MLIR_GetOpNumOperands(ctx, gep_op);
    if (nop < 1) return false;
    MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gep_op, MLIR_KEY_ELEM_TYPE);
    if (eta == MLIR_INVALID_HANDLE) return false;
    MLIR_TypeHandle sty = MLIR_GetAttributeTypeValue(ctx, eta);
    if (sty == MLIR_INVALID_HANDLE || MLIR_GetTypeKind(ctx, sty) != MLIR_TYPE_KIND_LLVM_STRUCT)
        return false;
    MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, gep_op, MLIR_KEY_RAW_CONSTANT_INDICES);
    if (ria != MLIR_INVALID_HANDLE) {
        int32_t c[16];
        size_t nc = MLIR_GetAttributeDenseI32(ctx, ria, c, 16);
        if (nc != 2 || c[0] != 0 || c[1] < 0 || c[1] == INT32_MIN) return false;
        *out_sty = sty;
        *out_base = MLIR_GetOpOperand(ctx, gep_op, 0);
        *out_fld = c[1];
        return true;
    }
    if (nop == 3) {
        int64_t i0 = 0, i1 = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, gep_op, 1), &i0, NULL)) return false;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, gep_op, 2), &i1, NULL)) return false;
        if (i0 != 0 || i1 < 0 || i1 > INT32_MAX) return false;
        *out_sty = sty;
        *out_base = MLIR_GetOpOperand(ctx, gep_op, 0);
        *out_fld = (int32_t)i1;
        return true;
    }
    return false;
}

static bool spec_target_eligible(MLIR_Context *ctx, MLIR_OpHandle tfn, MLIR_OpHandle icall_op) {
    if (tfn == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, tfn) != OP_TYPE_LLVM_FUNC) return false;
    if (MLIR_GetOpNumRegions(ctx, tfn) == 0) return false;
    MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, tfn, MLIR_KEY_FUNCTION_TYPE);
    if (fta != MLIR_INVALID_HANDLE) {
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, fta);
        if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, ft)) return false;
    }
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, tfn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb == 0 || nb > 40) return false;
    MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
    size_t c_na = MLIR_GetBlockNumArgs(ctx, e0);
    size_t inop = MLIR_GetOpNumOperands(ctx, icall_op);
    if (inop < 1 || inop - 1 != c_na) return false;
    for (size_t a = 0; a < c_na; a++) {
        if (MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, icall_op, a + 1)) !=
            MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, e0, a)))
            return false;
    }
    size_t inres = MLIR_GetOpNumResults(ctx, icall_op);
    MLIR_TypeHandle irty = inres ? MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, icall_op, 0))
                                 : MLIR_INVALID_HANDLE;
    string tname = opt_attr_str(ctx, tfn, MLIR_KEY_SYM_NAME);
    if (!tname.size) return false;

    MLIR_BlockHandle blks[40];
    bool blk_has_call[40] = {0};
    size_t total_ops = 0;
    for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) return false;
        total_ops += no;
        if (total_ops > 220) return false;
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
            if (MLIR_GetOpNumRegions(ctx, op) > 0) return false;
            MLIR_OpType t = MLIR_GetOpType(ctx, op);
            if (t == OP_TYPE_LLVM_INTR_VASTART || t == OP_TYPE_LLVM_INTR_VAEND ||
                t == OP_TYPE_LLVM_INTR_VACOPY || t == OP_TYPE_LLVM_UNREACHABLE)
                return false;
            if (t == OP_TYPE_LLVM_ALLOCA) {
                MLIR_AttributeHandle ea = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
                if (ea != MLIR_INVALID_HANDLE) {
                    MLIR_TypeHandle ety = MLIR_GetAttributeTypeValue(ctx, ea);
                    MLIR_TypeKind ek = MLIR_GetTypeKind(ctx, ety);
                    if (ek == MLIR_TYPE_KIND_LLVM_STRUCT && MLIR_GetTypeLLVMStructNumFields(ctx, ety) > 4)
                        return false;
                    if (ek == MLIR_TYPE_KIND_LLVM_ARRAY && MLIR_GetTypeNumElements(ctx, ety) >= 16)
                        return false;
                }
            }
            if (t == OP_TYPE_LLVM_RETURN || t == OP_TYPE_FUNC_RETURN) {
                size_t rno = MLIR_GetOpNumOperands(ctx, op);
                if (inres == 1) {
                    if (rno != 1 || MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 0)) != irty)
                        return false;
                }
            }
            if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL) {
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                if (!cn.size) {
                    blk_has_call[b] = true;
                } else {
                    if (opt_str_eq(cn, tname)) return false;
                    if (!inl_is_inline_mem_name(cn)) blk_has_call[b] = true;
                }
            }
        }
    }
    // Require a call-free path from entry to return (so specialization actually avoids calls).
    if (blk_has_call[0]) return false;
    bool vis[40] = {0};
    size_t q[40], qh = 0, qt = 0;
    vis[0] = true; q[qt++] = 0;
    while (qh < qt) {
        size_t u = q[qh++];
        size_t uno = MLIR_GetBlockNumOps(ctx, blks[u]);
        MLIR_OpHandle ut = MLIR_GetBlockOp(ctx, blks[u], uno - 1);
        MLIR_OpType utt = MLIR_GetOpType(ctx, ut);
        if (utt == OP_TYPE_LLVM_RETURN || utt == OP_TYPE_FUNC_RETURN) return true;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, ut);
        for (size_t si = 0; si < ns; si++) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, ut, si);
            for (size_t v = 0; v < nb; v++) {
                if (blks[v] == sb && !vis[v] && !blk_has_call[v]) {
                    vis[v] = true; q[qt++] = v; break;
                }
            }
        }
    }
    return false;
}

static MLIR_OpHandle spec_find_func_by_name(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                            size_t n_fns, string name) {
    for (size_t i = 0; i < n_fns; i++) {
        MLIR_OpHandle f = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, f) != OP_TYPE_LLVM_FUNC) continue;
        if (opt_str_eq(opt_attr_str(ctx, f, MLIR_KEY_SYM_NAME), name)) return f;
    }
    return MLIR_INVALID_HANDLE;
}

static void spec_try_add_target(MLIR_Context *ctx, MLIR_BlockHandle mb, size_t n_fns,
                                MLIR_ValueHandle v, MLIR_OpHandle icall_op,
                                MLIR_OpHandle *t_fns, string *t_names, size_t *nt) {
    if (*nt >= 2) return;
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, d) != OP_TYPE_LLVM_MLIR_ADDRESSOF) return;
    string gn = opt_strip_at(opt_attr_str(ctx, d, MLIR_KEY_GLOBAL_NAME));
    if (!gn.size) gn = opt_strip_at(opt_attr_str(ctx, d, MLIR_KEY_VALUE));
    if (!gn.size) return;
    MLIR_OpHandle tf = spec_find_func_by_name(ctx, mb, n_fns, gn);
    if (tf == MLIR_INVALID_HANDLE) return;
    for (size_t k = 0; k < *nt; k++) if (t_fns[k] == tf) return;
    if (!spec_target_eligible(ctx, tf, icall_op)) return;
    t_fns[*nt] = tf;
    t_names[*nt] = opt_attr_str(ctx, tf, MLIR_KEY_SYM_NAME);
    (*nt)++;
}

static bool spec_ptr_disjoint_from_struct(MLIR_Context *ctx, MLIR_RegionHandle reg,
                                          MLIR_ValueHandle ptr, MLIR_TypeHandle sty, int depth) {
    if (depth > 4) return false;
    MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, ptr);
    if (def != MLIR_INVALID_HANDLE) {
        MLIR_OpType dt = MLIR_GetOpType(ctx, def);
        if (dt == OP_TYPE_LLVM_ALLOCA) return true;
        if (dt == OP_TYPE_LLVM_GEP) {
            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, def, MLIR_KEY_ELEM_TYPE);
            if (eta != MLIR_INVALID_HANDLE) {
                MLIR_TypeHandle ety = MLIR_GetAttributeTypeValue(ctx, eta);
                if (ety != MLIR_INVALID_HANDLE && MLIR_GetTypeKind(ctx, ety) == MLIR_TYPE_KIND_LLVM_STRUCT &&
                    ety != sty)
                    return true;
            }
            return spec_ptr_disjoint_from_struct(ctx, reg, MLIR_GetOpOperand(ctx, def, 0), sty, depth + 1);
        }
        return false;
    }
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    MLIR_BlockHandle pblk = MLIR_INVALID_HANDLE;
    size_t parg = 0;
    for (size_t b = 0; b < nb && pblk == MLIR_INVALID_HANDLE; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t na = MLIR_GetBlockNumArgs(ctx, bk);
        for (size_t a = 0; a < na; a++) {
            if (MLIR_GetBlockArg(ctx, bk, a) == ptr) {
                if (b == 0) return false;
                pblk = bk; parg = a; break;
            }
        }
    }
    if (pblk == MLIR_INVALID_HANDLE) return false;
    bool any = false;
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            if (MLIR_GetOpSuccessor(ctx, term, si) == pblk) {
                if (parg >= MLIR_GetOpNumSuccessorOperands(ctx, term, si)) return false;
                MLIR_ValueHandle iv = MLIR_GetOpSuccessorOperand(ctx, term, si, parg);
                any = true;
                if (iv == ptr) continue;
                if (!spec_ptr_disjoint_from_struct(ctx, reg, iv, sty, depth + 1)) return false;
            }
        }
    }
    return any;
}

static bool spec_is_readonly_mem_name(string name) {
    return (name.size == 6 && (memcmp(name.str, "memcmp", 6) == 0 ||
                               memcmp(name.str, "strcmp", 6) == 0 ||
                               memcmp(name.str, "strlen", 6) == 0)) ||
           (name.size == 11 && (memcmp(name.str, "base_memcmp", 11) == 0 ||
                                memcmp(name.str, "base_strcmp", 11) == 0 ||
                                memcmp(name.str, "base_strlen", 11) == 0));
}

static bool spec_val_is_local_alloca_or_param(MLIR_Context *ctx, MLIR_BlockHandle entry,
                                              MLIR_ValueHandle v, uint32_t local_param_mask) {
    for (int hop = 0; hop < 4 && v != MLIR_INVALID_HANDLE; hop++) {
        MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, v);
        if (def == MLIR_INVALID_HANDLE) {
            if (entry != MLIR_INVALID_HANDLE && local_param_mask) {
                size_t na = MLIR_GetBlockNumArgs(ctx, entry);
                for (size_t a = 0; a < na && a < 16; a++) {
                    if (((local_param_mask >> a) & 1u) && MLIR_GetBlockArg(ctx, entry, a) == v)
                        return true;
                }
            }
            return false;
        }
        MLIR_OpType dt = MLIR_GetOpType(ctx, def);
        if (dt == OP_TYPE_LLVM_ALLOCA) return true;
        if ((dt == OP_TYPE_LLVM_GEP || dt == OP_TYPE_LLVM_BITCAST) &&
            MLIR_GetOpNumOperands(ctx, def) >= 1) {
            v = MLIR_GetOpOperand(ctx, def, 0);
            continue;
        }
        return false;
    }
    return false;
}

// True if `call_op` is provably read-only on non-local memory (either a known
// read-only mem function or a small in-module helper that only writes to its
// own stack allocas or caller-passed local stack allocas, e.g. out-param parsers).
static bool spec_call_is_local_only(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                    MLIR_OpHandle call_op, MLIR_BlockHandle caller_entry,
                                    uint32_t caller_local_mask, int depth) {
    string cn = opt_strip_at(opt_attr_str(ctx, call_op, MLIR_KEY_CALLEE));
    if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, call_op, MLIR_KEY_CALLEE_NAME));
    if (!cn.size) return false;
    if (spec_is_readonly_mem_name(cn)) return true;
    if (depth >= 3 || mb == MLIR_INVALID_HANDLE) return false;
    MLIR_OpHandle cfn = MLIR_INVALID_HANDLE;
    size_t nm = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < nm; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_FUNC) continue;
        string sn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_SYM_NAME));
        if (sn.size == cn.size && memcmp(sn.str, cn.str, cn.size) == 0) {
            cfn = op; break;
        }
    }
    if (cfn == MLIR_INVALID_HANDLE || MLIR_GetOpNumRegions(ctx, cfn) == 0) return false;
    MLIR_RegionHandle creg = MLIR_GetOpRegion(ctx, cfn, 0);
    size_t cnb = MLIR_GetRegionNumBlocks(ctx, creg);
    if (cnb == 0 || cnb > 64) return false;
    MLIR_BlockHandle ce0 = MLIR_GetRegionBlock(ctx, creg, 0);
    uint32_t local_mask = 0;
    size_t nop = MLIR_GetOpNumOperands(ctx, call_op);
    for (size_t a = 0; a < nop && a < 16; a++) {
        if (spec_val_is_local_alloca_or_param(ctx, caller_entry,
                                              MLIR_GetOpOperand(ctx, call_op, a),
                                              caller_local_mask))
            local_mask |= (1u << a);
    }
    for (size_t b = 0; b < cnb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, creg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_STORE) {
                if (!spec_val_is_local_alloca_or_param(ctx, ce0,
                                                       MLIR_GetOpOperand(ctx, op, 1),
                                                       local_mask))
                    return false;
            } else if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                if (!spec_call_is_local_only(ctx, mb, op, ce0, local_mask, depth + 1))
                    return false;
            } else if (!MLIR_OpHasTrait(ctx, op, MLIR_T_PURE) &&
                       ot != OP_TYPE_LLVM_LOAD && ot != OP_TYPE_LLVM_ALLOCA &&
                       ot != OP_TYPE_LLVM_BR && ot != OP_TYPE_LLVM_COND_BR &&
                       ot != OP_TYPE_LLVM_SWITCH && ot != OP_TYPE_LLVM_RETURN &&
                       ot != OP_TYPE_FUNC_RETURN && ot != OP_TYPE_LLVM_UNREACHABLE) {
                return false;
            }
        }
    }
    return true;
}

static bool spec_fast_stores_disjoint(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                      MLIR_RegionHandle sreg, MLIR_RegionHandle nreg,
                                      const MLIR_BlockHandle *tblks, size_t tnb,
                                      MLIR_TypeHandle sty) {
    if (sreg != MLIR_INVALID_HANDLE) {
        size_t nb = MLIR_GetRegionNumBlocks(ctx, sreg);
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, sreg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_STORE) continue;
                if (!spec_ptr_disjoint_from_struct(ctx, sreg, MLIR_GetOpOperand(ctx, op, 1), sty, 0))
                    return false;
            }
        }
    }
    for (size_t u = 0; u < tnb; u++) {
        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                // Any store after a mutating call in `tblks[u]` exits via `dirty_cont`
                // which re-verifies every hoisted pointer before resuming the fast loop.
                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) break;
            }
            if (ot != OP_TYPE_LLVM_STORE) continue;
            if (!spec_ptr_disjoint_from_struct(ctx, nreg, MLIR_GetOpOperand(ctx, op, 1), sty, 0))
                return false;
        }
    }
    return true;
}

static void spec_replace_uses_in_blocks(MLIR_Context *ctx, const MLIR_BlockHandle *blks,
                                        size_t nblks, MLIR_ValueHandle old_v, MLIR_ValueHandle new_v) {
    for (size_t b = 0; b < nblks; b++) {
        MLIR_BlockHandle bk = blks[b];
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
                    for (size_t k = 0; k < nso; k++)
                        if (MLIR_GetOpSuccessorOperand(ctx, op, s, k) == old_v) { any = true; break; }
                    if (any) {
                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                        for (size_t k = 0; k < nso; k++) {
                            MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, s, k);
                            vals[k] = (ov == old_v) ? new_v : ov;
                        }
                        MLIR_SetOpSuccessorOperands(ctx, op, s, vals, nso);
                        free(vals);
                    }
                }
            }
        }
    }
}

static bool spec_val_used_after_icall(MLIR_Context *ctx, MLIR_RegionHandle reg,
                                      MLIR_BlockHandle icall_blk, size_t icall_idx,
                                      MLIR_ValueHandle v) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        size_t start = (bk == icall_blk) ? (icall_idx + 1) : 0;
        for (size_t i = start; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++)
                if (MLIR_GetOpOperand(ctx, op, k) == v) return true;
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    for (size_t k = 0; k < nso; k++)
                        if (MLIR_GetOpSuccessorOperand(ctx, op, s, k) == v) return true;
                }
            }
        }
    }
    return false;
}

// Returns:
//   2 = strictly loop-invariant (no mutating calls in fn or target_fn)
//   1 = call-guarded loop-invariant (only cold non-readonly calls in target_fn;
//       guard checked only after cold calls return, bailing to a cold fallback loop)
//   0 = not loop-invariant (use per-iteration guard)
static int spec_field_is_loop_invariant(MLIR_Context *ctx, MLIR_BlockHandle mb, MLIR_OpHandle fn,
                                        MLIR_ValueHandle base_p, MLIR_TypeHandle sty,
                                        MLIR_OpHandle icall_op, MLIR_OpHandle target_fn) {
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    MLIR_BlockHandle icall_blk = MLIR_GetOpParentBlock(ctx, icall_op);
    size_t icall_idx = 0;
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            if (op == icall_op) icall_idx = i;
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_STORE) {
                if (!spec_ptr_disjoint_from_struct(ctx, reg, MLIR_GetOpOperand(ctx, op, 1), sty, 0))
                    return 0;
            } else if ((ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) && op != icall_op) {
                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) return 0;
            }
        }
    }
    if (MLIR_GetOpNumRegions(ctx, target_fn) == 0) return 0;
    MLIR_RegionHandle treg = MLIR_GetOpRegion(ctx, target_fn, 0);
    size_t tnb = MLIR_GetRegionNumBlocks(ctx, treg);
    if (tnb == 0 || tnb > 80) return 0;
    MLIR_BlockHandle te0 = MLIR_GetRegionBlock(ctx, treg, 0);
    size_t tna = MLIR_GetBlockNumArgs(ctx, te0);
    size_t inop = MLIR_GetOpNumOperands(ctx, icall_op);
    if (inop != tna + 1) return 0;
    MLIR_ValueHandle p_targs[8];
    size_t n_pt = 0;
    for (size_t a = 0; a < tna; a++) {
        if (MLIR_GetOpOperand(ctx, icall_op, a + 1) == base_p && n_pt < 8)
            p_targs[n_pt++] = MLIR_GetBlockArg(ctx, te0, a);
    }
    bool has_mut_call = false;
    bool t_has_mut[80] = {0};
    MLIR_BlockHandle tblks[80];
    for (size_t b = 0; b < tnb; b++) tblks[b] = MLIR_GetRegionBlock(ctx, treg, b);
    for (size_t b = 0; b < tnb; b++) {
        MLIR_BlockHandle bk = tblks[b];
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_STORE) {
                MLIR_ValueHandle sp = MLIR_GetOpOperand(ctx, op, 1);
                for (size_t k = 0; k < n_pt; k++) if (sp == p_targs[k]) return 0;
                if (!spec_ptr_disjoint_from_struct(ctx, treg, sp, sty, 0)) {
                    MLIR_TypeHandle vty = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 0));
                    if (MLIR_GetTypeKind(ctx, vty) == MLIR_TYPE_KIND_LLVM_POINTER ||
                        (MLIR_GetTypeKind(ctx, vty) == MLIR_TYPE_KIND_INTEGER && MLIR_GetTypeWidth(ctx, vty) <= 8))
                        return 0;
                }
            } else if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                if (spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) continue;
                if (b == 0) return 0; // call in entry block isn't cold
                has_mut_call = true;
                t_has_mut[b] = true;
            }
        }
    }
    if (!has_mut_call) return 2;

    // For call-guarded mode (1), require:
    //  - every mutating-call block in target_fn ends in RETURN or `br ^ret_blk(val)`
    //    where `^ret_blk` is a 1-op RETURN block (so we can redirect only dirty edges
    //    to `dirty_cont` without routing clean paths through the check);
    //  - fn's entry block 0 branches unconditionally to `icall_blk` (so `icall_blk`
    //    dominates all loop blocks `b >= 1`);
    //  - no op result defined in `icall_blk` before `icall_op` is used after `icall_op`;
    //  - `icall_blk` has <= 12 block args.
    for (size_t b = 0; b < tnb; b++) {
        if (!t_has_mut[b]) continue;
        size_t no = MLIR_GetBlockNumOps(ctx, tblks[b]);
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, tblks[b], no - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        if (tt == OP_TYPE_LLVM_RETURN || tt == OP_TYPE_FUNC_RETURN) continue;
        if (tt == OP_TYPE_LLVM_BR && MLIR_GetOpNumSuccessors(ctx, term) == 1) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, 0);
            bool ok_exit = false;
            for (int hop = 0; hop < 4; hop++) {
                bool sb_mut = false;
                for (size_t k = 0; k < tnb; k++) {
                    if (tblks[k] == sb && t_has_mut[k]) { sb_mut = true; break; }
                }
                if (sb_mut) { ok_exit = true; break; }
                size_t sno = MLIR_GetBlockNumOps(ctx, sb);
                if (sno != 1) break;
                MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, sb, 0);
                MLIR_OpType st = MLIR_GetOpType(ctx, sop);
                if (st == OP_TYPE_LLVM_RETURN || st == OP_TYPE_FUNC_RETURN) { ok_exit = true; break; }
                if (st == OP_TYPE_LLVM_BR && MLIR_GetOpNumSuccessors(ctx, sop) == 1) {
                    sb = MLIR_GetOpSuccessor(ctx, sop, 0);
                    continue;
                }
                break;
            }
            if (ok_exit) continue;
        }
        return 0;
    }
    MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
    size_t e0n = MLIR_GetBlockNumOps(ctx, e0);
    if (e0n == 0) return 0;
    MLIR_OpHandle e0t = MLIR_GetBlockOp(ctx, e0, e0n - 1);
    if (MLIR_GetOpType(ctx, e0t) != OP_TYPE_LLVM_BR ||
        MLIR_GetOpNumSuccessors(ctx, e0t) != 1 ||
        MLIR_GetOpSuccessor(ctx, e0t, 0) != icall_blk)
        return 0;
    if (MLIR_GetBlockNumArgs(ctx, icall_blk) > 12) return 0;
    for (size_t i = 0; i < icall_idx; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, icall_blk, i);
        size_t nr = MLIR_GetOpNumResults(ctx, op);
        for (size_t r = 0; r < nr; r++) {
            if (spec_val_used_after_icall(ctx, reg, icall_blk, icall_idx, MLIR_GetOpResult(ctx, op, r)))
                return 0;
        }
    }
    return 1;
}

static MLIR_OpHandle spec_emit_struct_field_load(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                                 size_t ins_pos, MLIR_TypeHandle sty,
                                                 MLIR_ValueHandle base, int32_t fld,
                                                 MLIR_TypeHandle ptr_ty, MLIR_TypeHandle load_ty) {
    int32_t raws[2] = { 0, fld };
    MLIR_NamedAttr gattrs[2] = {
        MLIR_Named(MLIR_KEY_ELEM_TYPE, MLIR_CreateAttributeType(ctx, sty)),
        MLIR_Named(MLIR_KEY_RAW_CONSTANT_INDICES, MLIR_CreateAttributeDenseI32Array(ctx, raws, 2))
    };
    MLIR_OpSpec gsp; memset(&gsp, 0, sizeof(gsp));
    gsp.type = OP_TYPE_LLVM_GEP;
    gsp.operands = &base; gsp.n_operands = 1;
    gsp.result_types = &ptr_ty; gsp.n_results = 1;
    gsp.attrs = gattrs; gsp.n_attrs = 2;
    MLIR_OpHandle gop = MLIR_CreateOpFromSpec(ctx, &gsp);
    MLIR_InsertBlockOpAtIndex(ctx, blk, gop, ins_pos);
    MLIR_ValueHandle gv = MLIR_GetOpResult(ctx, gop, 0);

    MLIR_OpSpec lsp; memset(&lsp, 0, sizeof(lsp));
    lsp.type = OP_TYPE_LLVM_LOAD;
    lsp.operands = &gv; lsp.n_operands = 1;
    lsp.result_types = &load_ty; lsp.n_results = 1;
    MLIR_OpHandle lop = MLIR_CreateOpFromSpec(ctx, &lsp);
    MLIR_InsertBlockOpAtIndex(ctx, blk, lop, ins_pos + 1);
    return lop;
}

static bool spec_ptr_deref_guaranteed(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                      const MLIR_BlockHandle *tblks,
                                      size_t ntb, MLIR_BlockHandle n_cont, MLIR_ValueHandle ptr_v) {
    bool derefs[80] = {0};
    for (size_t u = 0; u < ntb; u++) {
        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) break;
            }
            if (ot == OP_TYPE_LLVM_LOAD) {
                MLIR_ValueHandle lp = MLIR_GetOpOperand(ctx, op, 0);
                if (lp == ptr_v) { derefs[u] = true; break; }
                MLIR_OpHandle gd = MLIR_GetValueDefiningOp(ctx, lp);
                if (gd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, gd) == OP_TYPE_LLVM_GEP &&
                    MLIR_GetOpOperand(ctx, gd, 0) == ptr_v) {
                    derefs[u] = true; break;
                }
            }
        }
    }
    if (derefs[0]) return true;
    bool vis[80] = {0};
    size_t q[80], qh = 0, qt = 0;
    vis[0] = true; q[qt++] = 0;
    while (qh < qt) {
        size_t u = q[qh++];
        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
        if (no == 0) return false;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, tblks[u], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
            if (sb == n_cont) return false; // reached exit without dereferencing ptr_v
            for (size_t v = 0; v < ntb; v++) {
                if (tblks[v] == sb) {
                    if (!derefs[v] && !vis[v]) { vis[v] = true; q[qt++] = v; }
                    break;
                }
            }
        }
    }
    return true;
}

static bool spec_arm_always_calls_nonlocal(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                           const MLIR_BlockHandle *tblks, size_t ntb,
                                           MLIR_BlockHandle n_cont, MLIR_BlockHandle start_blk) {
    size_t sidx = ntb;
    for (size_t u = 0; u < ntb; u++) if (tblks[u] == start_blk) { sidx = u; break; }
    if (sidx == ntb) return false;
    bool vis[80];
    memset(vis, 0, sizeof(vis));
    size_t q[80], qh = 0, qt = 0;
    vis[sidx] = true; q[qt++] = sidx;
    bool saw_call = false;
    while (qh < qt) {
        size_t u = q[qh++];
        if (qt > 16) return false;
        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
        if (no == 0) return false;
        bool blk_calls = false;
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) {
                    blk_calls = true;
                    saw_call = true;
                    break;
                }
            }
        }
        if (blk_calls) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, tblks[u], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        if (ns == 0) return false;
        for (size_t si = 0; si < ns; si++) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
            if (sb == n_cont) return false;
            size_t v = ntb;
            for (size_t k = 0; k < ntb; k++) if (tblks[k] == sb) { v = k; break; }
            if (v == ntb) return false;
            if (!vis[v]) { vis[v] = true; q[qt++] = v; }
        }
    }
    return saw_call;
}

static bool spec_clone_func_with_guard(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                       MLIR_OpHandle src_fn, string new_name,
                                       MLIR_OpHandle icall_orig,
                                       MLIR_OpHandle target_fn, string target_name,
                                       int inv_mode, MLIR_TypeHandle sty,
                                       MLIR_ValueHandle orig_base_p, int32_t fld) {
    MLIR_RegionHandle sreg = MLIR_GetOpRegion(ctx, src_fn, 0);
    size_t snb = MLIR_GetRegionNumBlocks(ctx, sreg);
    MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, src_fn, MLIR_KEY_FUNCTION_TYPE);
    if (fta == MLIR_INVALID_HANDLE) return false;

    MLIR_RegionHandle nreg = MLIR_CreateRegion(ctx);
    MLIR_BlockHandle *sblks = (MLIR_BlockHandle *)malloc(snb * sizeof(MLIR_BlockHandle));
    MLIR_BlockHandle *nblks = (MLIR_BlockHandle *)malloc(snb * sizeof(MLIR_BlockHandle));
    OptVMap vmap;
    opt_vmap_init(&vmap, 64);

    for (size_t b = 0; b < snb; b++) {
        sblks[b] = MLIR_GetRegionBlock(ctx, sreg, b);
        nblks[b] = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, nreg, nblks[b]);
        size_t na = MLIR_GetBlockNumArgs(ctx, sblks[b]);
        for (size_t a = 0; a < na; a++) {
            MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, sblks[b], a);
            MLIR_ValueHandle na_v = MLIR_AddBlockArgument(ctx, nblks[b], MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
            opt_vmap_put(&vmap, oa, na_v);
        }
    }

    MLIR_OpHandle cloned_icall = MLIR_INVALID_HANDLE;
    MLIR_BlockHandle cloned_icall_blk = MLIR_INVALID_HANDLE;
    size_t cloned_icall_idx = 0;

    for (size_t b = 0; b < snb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, sblks[b]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle orig = MLIR_GetBlockOp(ctx, sblks[b], i);
            size_t nop = MLIR_GetOpNumOperands(ctx, orig);
            size_t nres = MLIR_GetOpNumResults(ctx, orig);
            size_t nattr = MLIR_GetOpNumAttributes(ctx, orig);
            size_t nsucc = MLIR_GetOpNumSuccessors(ctx, orig);

            MLIR_ValueHandle ops_buf[64];
            size_t total_sops = 0;
            uint32_t scnt_buf[16];
            MLIR_BlockHandle succ_buf[16];
            for (size_t si = 0; si < nsucc && si < 16; si++) {
                MLIR_BlockHandle osb = MLIR_GetOpSuccessor(ctx, orig, si);
                MLIR_BlockHandle nsb = osb;
                for (size_t k = 0; k < snb; k++) if (sblks[k] == osb) { nsb = nblks[k]; break; }
                succ_buf[si] = nsb;
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, orig, si);
                scnt_buf[si] = (uint32_t)nso;
                total_sops += nso;
            }
            size_t tot_ops = nop + total_sops;
            MLIR_ValueHandle *ops = tot_ops <= 64 ? ops_buf : (MLIR_ValueHandle *)malloc(tot_ops * sizeof(MLIR_ValueHandle));
            size_t p = 0;
            for (size_t k = 0; k < nop; k++) ops[p++] = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, orig, k));
            for (size_t si = 0; si < nsucc && si < 16; si++) {
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, orig, si);
                for (size_t k = 0; k < nso; k++)
                    ops[p++] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, orig, si, k));
            }
            MLIR_TypeHandle rty_buf[8];
            MLIR_TypeHandle *rtys = nres <= 8 ? rty_buf : (MLIR_TypeHandle *)malloc(nres * sizeof(MLIR_TypeHandle));
            for (size_t k = 0; k < nres; k++) rtys[k] = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, orig, k));
            MLIR_NamedAttr attr_buf[16];
            MLIR_NamedAttr *attrs = nattr <= 16 ? attr_buf : (MLIR_NamedAttr *)malloc(nattr * sizeof(MLIR_NamedAttr));
            for (size_t k = 0; k < nattr; k++) {
                attrs[k].key = MLIR_GetOpAttributeKey(ctx, orig, k);
                attrs[k].value = MLIR_GetOpAttribute(ctx, orig, k);
            }
            MLIR_OpSpec sp; memset(&sp, 0, sizeof(sp));
            sp.type = MLIR_GetOpType(ctx, orig);
            sp.operands = tot_ops ? ops : NULL; sp.n_operands = tot_ops;
            sp.result_types = nres ? rtys : NULL; sp.n_results = nres;
            sp.attrs = nattr ? attrs : NULL; sp.n_attrs = nattr;
            sp.successors = nsucc ? succ_buf : NULL; sp.n_successors = (uint32_t)nsucc;
            sp.successor_operand_counts = (nsucc && total_sops) ? scnt_buf : NULL;
            MLIR_OpHandle cloned = MLIR_CreateOpFromSpec(ctx, &sp);
            for (size_t k = 0; k < nres; k++)
                opt_vmap_put(&vmap, MLIR_GetOpResult(ctx, orig, k), MLIR_GetOpResult(ctx, cloned, k));
            if (orig == icall_orig) {
                cloned_icall = cloned;
                cloned_icall_blk = nblks[b];
                cloned_icall_idx = MLIR_GetBlockNumOps(ctx, nblks[b]);
            }
            MLIR_AppendBlockOp(ctx, nblks[b], cloned);
            if (ops != ops_buf) free(ops);
            if (rtys != rty_buf) free(rtys);
            if (attrs != attr_buf) free(attrs);
        }
    }
    // Fixup forward operand references.
    for (size_t b = 0; b < snb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, nblks[b]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, nblks[b], i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                MLIR_ValueHandle nv = opt_vmap_get(&vmap, ov);
                if (nv != ov) MLIR_SetOpOperand(ctx, op, k, nv);
            }
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    bool any = false;
                    for (size_t k = 0; k < nso; k++) {
                        MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, s, k);
                        if (opt_vmap_get(&vmap, ov) != ov) { any = true; break; }
                    }
                    if (any) {
                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                        for (size_t k = 0; k < nso; k++)
                            vals[k] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, op, s, k));
                        MLIR_SetOpSuccessorOperands(ctx, op, s, vals, nso);
                        free(vals);
                    }
                }
            }
        }
    }
    MLIR_ValueHandle n_base_p = (orig_base_p != MLIR_INVALID_HANDLE) ? opt_vmap_get(&vmap, orig_base_p) : MLIR_INVALID_HANDLE;
    size_t cloned_icall_bidx = 0;
    for (size_t b = 0; b < snb; b++) if (nblks[b] == cloned_icall_blk) { cloned_icall_bidx = b; break; }
    opt_vmap_free(&vmap);

    // If specializing for `target_fn`, emit either call-guarded/direct devirt +
    // invariant struct-chain load hoisting (inv_mode >= 1) or per-iteration guarded
    // devirt (inv_mode == 0), and inline `target_fn`!
    if (target_fn != MLIR_INVALID_HANDLE && cloned_icall != MLIR_INVALID_HANDLE) {
        size_t inop = MLIR_GetOpNumOperands(ctx, cloned_icall);
        size_t inres = MLIR_GetOpNumResults(ctx, cloned_icall);
        MLIR_TypeHandle ptr_ty = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, cloned_icall, 0));
        MLIR_TypeHandle irty = inres ? MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, cloned_icall, 0))
                                     : MLIR_INVALID_HANDLE;

        char at_buf[256];
        size_t tn_len = target_name.size < 254 ? target_name.size : 254;
        at_buf[0] = '@';
        memcpy(at_buf + 1, target_name.str, tn_len);
        string at_name = { at_buf, tn_len + 1 };
        MLIR_AttributeHandle gattr_val = MLIR_CreateAttributeString(ctx, at_name);

        MLIR_ValueHandle dargs[16];
        for (size_t k = 1; k < inop && k <= 16; k++) dargs[k - 1] = MLIR_GetOpOperand(ctx, cloned_icall, k);

        if (inv_mode >= 1) {
            // For call-guarded mode (inv_mode == 1), first append a cold unmodified
            // fallback loop `fb_blks[1..snb-1]` sharing `nblks[0]`'s entry allocas/args.
            MLIR_BlockHandle fb_after_icall = MLIR_INVALID_HANDLE;
            MLIR_BlockHandle fb_entry = MLIR_INVALID_HANDLE;
            size_t hdr_na = MLIR_GetBlockNumArgs(ctx, cloned_icall_blk);
            MLIR_ValueHandle n_hdr_args[12];
            for (size_t a = 0; a < hdr_na && a < 12; a++)
                n_hdr_args[a] = MLIR_GetBlockArg(ctx, cloned_icall_blk, a);

            if (inv_mode == 1) {
                MLIR_BlockHandle *fb_blks = (MLIR_BlockHandle *)malloc(snb * sizeof(MLIR_BlockHandle));
                OptVMap fvmap;
                opt_vmap_init(&fvmap, 64);
                fb_blks[0] = nblks[0];
                // Map sblks[0] entry args & op results to nblks[0]'s exact counterparts.
                size_t e0a = MLIR_GetBlockNumArgs(ctx, sblks[0]);
                for (size_t a = 0; a < e0a; a++)
                    opt_vmap_put(&fvmap, MLIR_GetBlockArg(ctx, sblks[0], a), MLIR_GetBlockArg(ctx, nblks[0], a));
                size_t e0no = MLIR_GetBlockNumOps(ctx, sblks[0]);
                for (size_t i = 0; i < e0no; i++) {
                    MLIR_OpHandle so = MLIR_GetBlockOp(ctx, sblks[0], i);
                    MLIR_OpHandle no_op = MLIR_GetBlockOp(ctx, nblks[0], i);
                    size_t nr = MLIR_GetOpNumResults(ctx, so);
                    for (size_t r = 0; r < nr; r++)
                        opt_vmap_put(&fvmap, MLIR_GetOpResult(ctx, so, r), MLIR_GetOpResult(ctx, no_op, r));
                }
                for (size_t b = 1; b < snb; b++) {
                    fb_blks[b] = MLIR_CreateBlock(ctx);
                    MLIR_AppendRegionBlock(ctx, nreg, fb_blks[b]);
                    size_t na = MLIR_GetBlockNumArgs(ctx, sblks[b]);
                    for (size_t a = 0; a < na; a++) {
                        MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, sblks[b], a);
                        MLIR_ValueHandle na_v = MLIR_AddBlockArgument(ctx, fb_blks[b], MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
                        opt_vmap_put(&fvmap, oa, na_v);
                    }
                }
                MLIR_OpHandle fb_icall = MLIR_INVALID_HANDLE;
                size_t fb_icall_idx = 0;
                for (size_t b = 1; b < snb; b++) {
                    size_t no = MLIR_GetBlockNumOps(ctx, sblks[b]);
                    for (size_t i = 0; i < no; i++) {
                        MLIR_OpHandle orig = MLIR_GetBlockOp(ctx, sblks[b], i);
                        size_t nop = MLIR_GetOpNumOperands(ctx, orig);
                        size_t nres = MLIR_GetOpNumResults(ctx, orig);
                        size_t nattr = MLIR_GetOpNumAttributes(ctx, orig);
                        size_t nsucc = MLIR_GetOpNumSuccessors(ctx, orig);
                        MLIR_ValueHandle ops_buf[64];
                        size_t total_sops = 0;
                        uint32_t scnt_buf[16];
                        MLIR_BlockHandle succ_buf[16];
                        for (size_t si = 0; si < nsucc && si < 16; si++) {
                            MLIR_BlockHandle osb = MLIR_GetOpSuccessor(ctx, orig, si);
                            MLIR_BlockHandle nsb = osb;
                            for (size_t k = 0; k < snb; k++) if (sblks[k] == osb) { nsb = fb_blks[k]; break; }
                            succ_buf[si] = nsb;
                            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, orig, si);
                            scnt_buf[si] = (uint32_t)nso;
                            total_sops += nso;
                        }
                        size_t tot_ops = nop + total_sops;
                        MLIR_ValueHandle *ops = tot_ops <= 64 ? ops_buf : (MLIR_ValueHandle *)malloc(tot_ops * sizeof(MLIR_ValueHandle));
                        size_t p = 0;
                        for (size_t k = 0; k < nop; k++) ops[p++] = opt_vmap_get(&fvmap, MLIR_GetOpOperand(ctx, orig, k));
                        for (size_t si = 0; si < nsucc && si < 16; si++) {
                            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, orig, si);
                            for (size_t k = 0; k < nso; k++)
                                ops[p++] = opt_vmap_get(&fvmap, MLIR_GetOpSuccessorOperand(ctx, orig, si, k));
                        }
                        MLIR_TypeHandle rty_buf[8];
                        MLIR_TypeHandle *rtys = nres <= 8 ? rty_buf : (MLIR_TypeHandle *)malloc(nres * sizeof(MLIR_TypeHandle));
                        for (size_t k = 0; k < nres; k++) rtys[k] = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, orig, k));
                        MLIR_NamedAttr attr_buf[16];
                        MLIR_NamedAttr *attrs = nattr <= 16 ? attr_buf : (MLIR_NamedAttr *)malloc(nattr * sizeof(MLIR_NamedAttr));
                        for (size_t k = 0; k < nattr; k++) {
                            attrs[k].key = MLIR_GetOpAttributeKey(ctx, orig, k);
                            attrs[k].value = MLIR_GetOpAttribute(ctx, orig, k);
                        }
                        MLIR_OpSpec sp; memset(&sp, 0, sizeof(sp));
                        sp.type = MLIR_GetOpType(ctx, orig);
                        sp.operands = tot_ops ? ops : NULL; sp.n_operands = tot_ops;
                        sp.result_types = nres ? rtys : NULL; sp.n_results = nres;
                        sp.attrs = nattr ? attrs : NULL; sp.n_attrs = nattr;
                        sp.successors = nsucc ? succ_buf : NULL; sp.n_successors = (uint32_t)nsucc;
                        sp.successor_operand_counts = (nsucc && total_sops) ? scnt_buf : NULL;
                        MLIR_OpHandle cloned = MLIR_CreateOpFromSpec(ctx, &sp);
                        for (size_t k = 0; k < nres; k++)
                            opt_vmap_put(&fvmap, MLIR_GetOpResult(ctx, orig, k), MLIR_GetOpResult(ctx, cloned, k));
                        if (orig == icall_orig) {
                            fb_icall = cloned;
                            fb_icall_idx = MLIR_GetBlockNumOps(ctx, fb_blks[b]);
                        }
                        MLIR_AppendBlockOp(ctx, fb_blks[b], cloned);
                        if (ops != ops_buf) free(ops);
                        if (rtys != rty_buf) free(rtys);
                        if (attrs != attr_buf) free(attrs);
                    }
                }
                for (size_t b = 1; b < snb; b++) {
                    size_t no = MLIR_GetBlockNumOps(ctx, fb_blks[b]);
                    for (size_t i = 0; i < no; i++) {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, fb_blks[b], i);
                        size_t nop = MLIR_GetOpNumOperands(ctx, op);
                        for (size_t k = 0; k < nop; k++) {
                            MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                            MLIR_ValueHandle nv = opt_vmap_get(&fvmap, ov);
                            if (nv != ov) MLIR_SetOpOperand(ctx, op, k, nv);
                        }
                        if (i + 1 == no) {
                            size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                            for (size_t s = 0; s < ns; s++) {
                                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                                bool any = false;
                                for (size_t k = 0; k < nso; k++)
                                    if (opt_vmap_get(&fvmap, MLIR_GetOpSuccessorOperand(ctx, op, s, k)) !=
                                        MLIR_GetOpSuccessorOperand(ctx, op, s, k)) { any = true; break; }
                                if (any) {
                                    MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                                    for (size_t k = 0; k < nso; k++)
                                        vals[k] = opt_vmap_get(&fvmap, MLIR_GetOpSuccessorOperand(ctx, op, s, k));
                                    MLIR_SetOpSuccessorOperands(ctx, op, s, vals, nso);
                                    free(vals);
                                }
                            }
                        }
                    }
                }
                opt_vmap_free(&fvmap);

                // Split `fb_blks[cloned_icall_bidx]` after `fb_icall` into `fb_after_icall(res?, hdr_args...)`.
                MLIR_BlockHandle fb_ib = fb_blks[cloned_icall_bidx];
                fb_after_icall = MLIR_CreateBlock(ctx);
                MLIR_InsertRegionBlockAfter(ctx, nreg, fb_after_icall, fb_ib);
                while (MLIR_GetBlockNumOps(ctx, fb_ib) > fb_icall_idx + 1) {
                    MLIR_OpHandle mv = MLIR_GetBlockOp(ctx, fb_ib, fb_icall_idx + 1);
                    MLIR_MoveOpToBlockEnd(ctx, mv, fb_after_icall);
                }
                // Build block list of post-icall fb blocks (fb_after_icall + all fb_blks[b != cloned_icall_bidx]).
                MLIR_BlockHandle fb_post[20];
                size_t n_fb_post = 0;
                fb_post[n_fb_post++] = fb_after_icall;
                for (size_t b = 1; b < snb && n_fb_post < 20; b++)
                    if (b != cloned_icall_bidx) fb_post[n_fb_post++] = fb_blks[b];

                MLIR_ValueHandle fb_br_args[16];
                size_t n_fb_br = 0;
                if (inres == 1) {
                    MLIR_ValueHandle fb_ret = MLIR_AddBlockArgument(ctx, fb_after_icall, irty, MLIR_INVALID_HANDLE);
                    spec_replace_uses_in_blocks(ctx, fb_post, n_fb_post, MLIR_GetOpResult(ctx, fb_icall, 0), fb_ret);
                    fb_br_args[n_fb_br++] = MLIR_GetOpResult(ctx, fb_icall, 0);
                }
                for (size_t a = 0; a < hdr_na; a++) {
                    MLIR_ValueHandle old_ha = MLIR_GetBlockArg(ctx, fb_ib, a);
                    MLIR_ValueHandle new_ha = MLIR_AddBlockArgument(ctx, fb_after_icall, MLIR_GetValueType(ctx, old_ha), MLIR_INVALID_HANDLE);
                    spec_replace_uses_in_blocks(ctx, fb_post, n_fb_post, old_ha, new_ha);
                    fb_br_args[n_fb_br++] = old_ha;
                }
                MLIR_AppendBlockOp(ctx, fb_ib, opt_create_br(ctx, fb_after_icall, n_fb_br ? fb_br_args : NULL, n_fb_br));
                fb_entry = fb_blks[1];
                free(fb_blks);
            }

            // Replace `cloned_icall` with direct call, erase dead `fp` load/GEP, and inline `target_fn`.
            MLIR_ValueHandle old_fp_v = MLIR_GetOpOperand(ctx, cloned_icall, 0);
            MLIR_OpHandle old_fp_ld = MLIR_GetValueDefiningOp(ctx, old_fp_v);
            size_t tnb = MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, target_fn, 0));
            MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_CALLEE, gattr_val);
            MLIR_OpSpec dsp; memset(&dsp, 0, sizeof(dsp));
            dsp.type = OP_TYPE_LLVM_CALL;
            dsp.operands = (inop > 1) ? dargs : NULL; dsp.n_operands = inop - 1;
            dsp.result_types = inres ? &irty : NULL; dsp.n_results = inres;
            dsp.attrs = &cattr; dsp.n_attrs = 1;
            MLIR_OpHandle dcall = MLIR_CreateOpFromSpec(ctx, &dsp);
            MLIR_InsertBlockOpAtIndex(ctx, cloned_icall_blk, dcall, cloned_icall_idx);
            if (inres == 1)
                opt_replace_uses_in_region(ctx, nreg, MLIR_GetOpResult(ctx, cloned_icall, 0),
                                           MLIR_GetOpResult(ctx, dcall, 0));
            MLIR_EraseOp(ctx, cloned_icall);
            if (old_fp_ld != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, old_fp_ld) == OP_TYPE_LLVM_LOAD &&
                MLIR_GetOpParentBlock(ctx, old_fp_ld) == cloned_icall_blk) {
                MLIR_ValueHandle old_fp_ptr = MLIR_GetOpOperand(ctx, old_fp_ld, 0);
                MLIR_OpHandle old_fp_gep = MLIR_GetValueDefiningOp(ctx, old_fp_ptr);
                // Verify `old_fp_v` has no remaining uses in `nreg` before erasing.
                bool fp_used = false;
                size_t cnb_chk = MLIR_GetRegionNumBlocks(ctx, nreg);
                for (size_t cb = 0; cb < cnb_chk && !fp_used; cb++) {
                    MLIR_BlockHandle cbk = MLIR_GetRegionBlock(ctx, nreg, cb);
                    size_t cno = MLIR_GetBlockNumOps(ctx, cbk);
                    for (size_t ci = 0; ci < cno && !fp_used; ci++) {
                        MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, cbk, ci);
                        size_t cnop = MLIR_GetOpNumOperands(ctx, cop);
                        for (size_t ck = 0; ck < cnop; ck++)
                            if (MLIR_GetOpOperand(ctx, cop, ck) == old_fp_v) { fp_used = true; break; }
                    }
                }
                if (!fp_used) {
                    MLIR_EraseOp(ctx, old_fp_ld);
                    if (cloned_icall_idx > 0) cloned_icall_idx--;
                    if (old_fp_gep != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, old_fp_gep) == OP_TYPE_LLVM_GEP &&
                        MLIR_GetOpParentBlock(ctx, old_fp_gep) == cloned_icall_blk) {
                        bool gp_used = false;
                        for (size_t cb = 0; cb < cnb_chk && !gp_used; cb++) {
                            MLIR_BlockHandle cbk = MLIR_GetRegionBlock(ctx, nreg, cb);
                            size_t cno = MLIR_GetBlockNumOps(ctx, cbk);
                            for (size_t ci = 0; ci < cno && !gp_used; ci++) {
                                MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, cbk, ci);
                                size_t cnop = MLIR_GetOpNumOperands(ctx, cop);
                                for (size_t ck = 0; ck < cnop; ck++)
                                    if (MLIR_GetOpOperand(ctx, cop, ck) == old_fp_ptr) { gp_used = true; break; }
                            }
                        }
                        if (!gp_used) {
                            MLIR_EraseOp(ctx, old_fp_gep);
                            if (cloned_icall_idx > 0) cloned_icall_idx--;
                        }
                    }
                }
            }
            // Recompute exact index of `dcall` in `cloned_icall_blk` before inlining.
            size_t dcall_idx = cloned_icall_idx;
            for (size_t ci = 0; ci < MLIR_GetBlockNumOps(ctx, cloned_icall_blk); ci++)
                if (MLIR_GetBlockOp(ctx, cloned_icall_blk, ci) == dcall) { dcall_idx = ci; break; }
            inl_inline_call(ctx, nreg, cloned_icall_blk, dcall_idx, dcall, target_fn);

            // Locate inlined target blocks `tblks[0..tnb-1]` and continuation `n_cont`.
            size_t cur_nb = MLIR_GetRegionNumBlocks(ctx, nreg);
            size_t ib_pos = cur_nb;
            for (size_t b = 0; b < cur_nb; b++)
                if (MLIR_GetRegionBlock(ctx, nreg, b) == cloned_icall_blk) { ib_pos = b; break; }
            MLIR_BlockHandle tblks[80];
            MLIR_BlockHandle n_cont = MLIR_INVALID_HANDLE;
            if (ib_pos + tnb + 1 < cur_nb && tnb <= 80) {
                for (size_t u = 0; u < tnb; u++)
                    tblks[u] = MLIR_GetRegionBlock(ctx, nreg, ib_pos + 1 + u);
                n_cont = MLIR_GetRegionBlock(ctx, nreg, ib_pos + 1 + tnb);
            }

            // Hoist guaranteed-dereferenced disjoint struct-field load chains from
            // `tblks` into `nblks[0]` (checked in `dirty_cont` if `inv_mode == 1`).
            typedef struct {
                MLIR_ValueHandle val;
                MLIR_TypeHandle sty;
                MLIR_ValueHandle base;
                int32_t fld;
                MLIR_TypeHandle lty;
                bool deref_guaranteed;
                bool is_deref;
            } SpecHoist;
            SpecHoist hoisted[12];
            size_t n_hoisted = 0;
            MLIR_BlockHandle hoist_blk = nblks[0];
            if (n_base_p != MLIR_INVALID_HANDLE && n_cont != MLIR_INVALID_HANDLE) {
                hoisted[0].val = n_base_p;
                hoisted[0].sty = MLIR_INVALID_HANDLE;
                hoisted[0].base = MLIR_INVALID_HANDLE;
                hoisted[0].fld = 0;
                hoisted[0].lty = ptr_ty;
                hoisted[0].deref_guaranteed = true;
                hoisted[0].is_deref = false;
                n_hoisted = 1;

                MLIR_RegionHandle treg = MLIR_GetOpRegion(ctx, target_fn, 0);
                for (int hround = 0; hround < 4 && n_hoisted < 12; hround++) {
                    bool any_new = false;
                    for (size_t u = 0; u < tnb && n_hoisted < 12; u++) {
                        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                        for (size_t i = 0; i < no && n_hoisted < 12; ) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) break;
                            }
                            if (ot != OP_TYPE_LLVM_LOAD || MLIR_GetOpNumResults(ctx, op) != 1) { i++; continue; }
                            MLIR_OpHandle gop = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
                            MLIR_TypeHandle gsty; MLIR_ValueHandle gbase; int32_t gfld;
                            if (!spec_parse_struct_field_gep(ctx, gop, &gsty, &gbase, &gfld)) { i++; continue; }
                            bool base_ok = false;
                            for (size_t h = 0; h < n_hoisted; h++)
                                if (hoisted[h].val == gbase && hoisted[h].deref_guaranteed) { base_ok = true; break; }
                            if (!base_ok) { i++; continue; }
                            MLIR_ValueHandle lv = MLIR_GetOpResult(ctx, op, 0);
                            MLIR_TypeHandle lty = MLIR_GetValueType(ctx, lv);
                            // Only hoist pointer-type chain loads (e.g. pTask->pSorter->pKeyInfo->aSortFlags)
                            // to avoid wasting callee-saved regs/prologue loads on cold integer fields.
                            if (MLIR_GetTypeKind(ctx, lty) != MLIR_TYPE_KIND_LLVM_POINTER) { i++; continue; }
                            // Already hoisted?
                            MLIR_ValueHandle existing = MLIR_INVALID_HANDLE;
                            for (size_t h = 1; h < n_hoisted; h++) {
                                if (!hoisted[h].is_deref && hoisted[h].sty == gsty && hoisted[h].base == gbase &&
                                    hoisted[h].fld == gfld && hoisted[h].lty == lty) {
                                    existing = hoisted[h].val; break;
                                }
                            }
                            if (existing != MLIR_INVALID_HANDLE) {
                                spec_replace_uses_in_blocks(ctx, tblks, tnb, lv, existing);
                                MLIR_EraseOp(ctx, op);
                                no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                                continue;
                            }
                            if (!spec_fast_stores_disjoint(ctx, mb, sreg, nreg, tblks, tnb, gsty)) { i++; continue; }
                            // Emit hoisted load at end of hoist_blk (before its terminator).
                            size_t e0n = MLIR_GetBlockNumOps(ctx, hoist_blk);
                            MLIR_OpHandle hl = spec_emit_struct_field_load(ctx, hoist_blk, e0n - 1,
                                                                           gsty, gbase, gfld, ptr_ty, lty);
                            MLIR_ValueHandle hv = MLIR_GetOpResult(ctx, hl, 0);
                            // Replace this load and ALL matching loads across `tblks` BEFORE deref check!
                            for (size_t u2 = 0; u2 < tnb; u2++) {
                                size_t no2 = MLIR_GetBlockNumOps(ctx, tblks[u2]);
                                for (size_t i2 = 0; i2 < no2; ) {
                                    MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, tblks[u2], i2);
                                    MLIR_OpType ot2 = MLIR_GetOpType(ctx, op2);
                                    if (ot2 == OP_TYPE_LLVM_CALL || ot2 == OP_TYPE_FUNC_CALL) {
                                        if (!spec_call_is_local_only(ctx, mb, op2, MLIR_INVALID_HANDLE, 0, 0)) break;
                                    }
                                    if (ot2 == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumResults(ctx, op2) == 1) {
                                        MLIR_OpHandle g2 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op2, 0));
                                        MLIR_TypeHandle gs2; MLIR_ValueHandle gb2; int32_t gf2;
                                        MLIR_ValueHandle lv2 = MLIR_GetOpResult(ctx, op2, 0);
                                        if (spec_parse_struct_field_gep(ctx, g2, &gs2, &gb2, &gf2) &&
                                            gs2 == gsty && gb2 == gbase && gf2 == gfld &&
                                            MLIR_GetValueType(ctx, lv2) == lty) {
                                            spec_replace_uses_in_blocks(ctx, tblks, tnb, lv2, hv);
                                            MLIR_EraseOp(ctx, op2);
                                            no2 = MLIR_GetBlockNumOps(ctx, tblks[u2]);
                                            continue;
                                        }
                                    }
                                    i2++;
                                }
                            }
                            bool dguar = (MLIR_GetTypeKind(ctx, lty) == MLIR_TYPE_KIND_LLVM_POINTER) &&
                                         spec_ptr_deref_guaranteed(ctx, mb, tblks, tnb, n_cont, hv);
                            hoisted[n_hoisted].val = hv;
                            hoisted[n_hoisted].sty = gsty;
                            hoisted[n_hoisted].base = gbase;
                            hoisted[n_hoisted].fld = gfld;
                            hoisted[n_hoisted].lty = lty;
                            hoisted[n_hoisted].deref_guaranteed = dguar;
                            hoisted[n_hoisted].is_deref = false;
                            n_hoisted++;
                            any_new = true;
                            no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                            // `op` was erased; re-inspect index `i`.
                        }
                    }
                    if (!any_new) break;
                }

                // Also hoist a direct scalar load `*p` (e.g. `pKeyInfo->aSortFlags[0]`) from a
                // hoisted pointer `p` when `fb_entry` is available for a null-guard in the
                // preheader and no fast-path store writes to `lty` or aliases `p`'s owning struct.
                size_t n_ptr_hoisted = n_hoisted;
                for (size_t h = 1; h < n_ptr_hoisted && n_hoisted < 12; h++) {
                    if (hoisted[h].is_deref || MLIR_GetTypeKind(ctx, hoisted[h].lty) != MLIR_TYPE_KIND_LLVM_POINTER)
                        continue;
                    if (fb_entry == MLIR_INVALID_HANDLE) continue;
                    // Check `hoist_blk` ends in unconditional BR to `nblks[1]`.
                    size_t hno = MLIR_GetBlockNumOps(ctx, hoist_blk);
                    if (hno == 0) continue;
                    MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hoist_blk, hno - 1);
                    if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_BR ||
                        MLIR_GetOpNumSuccessors(ctx, hterm) != 1 ||
                        MLIR_GetOpSuccessor(ctx, hterm, 0) != nblks[1])
                        continue;
                    MLIR_ValueHandle pval = hoisted[h].val;
                    // Find scalar load from `pval` in `tblks`.
                    MLIR_TypeHandle scalar_ty = MLIR_INVALID_HANDLE;
                    for (size_t u = 0; u < tnb && scalar_ty == MLIR_INVALID_HANDLE; u++) {
                        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                        for (size_t i = 0; i < no; i++) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) break;
                            }
                            if (ot != OP_TYPE_LLVM_LOAD || MLIR_GetOpNumResults(ctx, op) != 1 ||
                                MLIR_GetOpNumAttributes(ctx, op) != 0)
                                continue;
                            MLIR_ValueHandle lp = MLIR_GetOpOperand(ctx, op, 0);
                            if (lp != pval) continue;
                            MLIR_TypeHandle lty = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0));
                            if (MLIR_GetTypeKind(ctx, lty) == MLIR_TYPE_KIND_INTEGER) {
                                scalar_ty = lty;
                                break;
                            }
                        }
                    }
                    if (scalar_ty == MLIR_INVALID_HANDLE) continue;
                    // Verify no fast-path store writes a value of type `scalar_ty` to non-local memory.
                    bool store_ok = spec_fast_stores_disjoint(ctx, mb, sreg, nreg, tblks, tnb, hoisted[h].sty);
                    if (store_ok && sreg != MLIR_INVALID_HANDLE) {
                        MLIR_BlockHandle se0 = MLIR_GetRegionBlock(ctx, sreg, 0);
                        size_t snb_s = MLIR_GetRegionNumBlocks(ctx, sreg);
                        for (size_t b = 1; b < snb_s && store_ok; b++) {
                            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, sreg, b);
                            size_t no = MLIR_GetBlockNumOps(ctx, bk);
                            for (size_t i = 0; i < no; i++) {
                                MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, bk, i);
                                if (MLIR_GetOpType(ctx, sop) != OP_TYPE_LLVM_STORE) continue;
                                if (spec_val_is_local_alloca_or_param(ctx, se0, MLIR_GetOpOperand(ctx, sop, 1), 0))
                                    continue;
                                if (MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, sop, 0)) == scalar_ty) {
                                    store_ok = false; break;
                                }
                            }
                        }
                    }
                    for (size_t u = 0; u < tnb && store_ok; u++) {
                        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                        for (size_t i = 0; i < no; i++) {
                            MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, tblks[u], i);
                            MLIR_OpType sot = MLIR_GetOpType(ctx, sop);
                            if (sot == OP_TYPE_LLVM_CALL || sot == OP_TYPE_FUNC_CALL) {
                                if (!spec_call_is_local_only(ctx, mb, sop, MLIR_INVALID_HANDLE, 0, 0)) break;
                            }
                            if (sot != OP_TYPE_LLVM_STORE) continue;
                            if (spec_val_is_local_alloca_or_param(ctx, nblks[0], MLIR_GetOpOperand(ctx, sop, 1), 0))
                                continue;
                            if (MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, sop, 0)) == scalar_ty) {
                                store_ok = false; break;
                            }
                        }
                    }
                    if (!store_ok) continue;

                    // Emit null-guard in `hoist_blk`: if `pval == NULL`, branch straight to `fb_entry(init_args...)`.
                    size_t init_nso = MLIR_GetOpNumSuccessorOperands(ctx, hterm, 0);
                    if (init_nso > 16) continue;
                    MLIR_ValueHandle init_args[16];
                    for (size_t k = 0; k < init_nso; k++)
                        init_args[k] = MLIR_GetOpSuccessorOperand(ctx, hterm, 0, k);
                    MLIR_BlockHandle next_h = MLIR_CreateBlock(ctx);
                    MLIR_InsertRegionBlockAfter(ctx, nreg, next_h, hoist_blk);
                    MLIR_EraseOp(ctx, hterm);

                    MLIR_OpSpec zsp; memset(&zsp, 0, sizeof(zsp));
                    zsp.type = OP_TYPE_LLVM_MLIR_ZERO;
                    zsp.result_types = &ptr_ty; zsp.n_results = 1;
                    MLIR_OpHandle zop = MLIR_CreateOpFromSpec(ctx, &zsp);
                    MLIR_AppendBlockOp(ctx, hoist_blk, zop);
                    MLIR_TypeHandle i1_ty_g = MLIR_CreateTypeInteger(ctx, 1, false);
                    MLIR_ValueHandle nc_ops[2] = { pval, MLIR_GetOpResult(ctx, zop, 0) };
                    MLIR_NamedAttr npa = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, 0 /*eq*/, MLIR_CreateTypeInteger(ctx, 64, false)));
                    MLIR_OpSpec nc_sp; memset(&nc_sp, 0, sizeof(nc_sp));
                    nc_sp.type = OP_TYPE_LLVM_ICMP; nc_sp.operands = nc_ops; nc_sp.n_operands = 2;
                    nc_sp.result_types = &i1_ty_g; nc_sp.n_results = 1;
                    nc_sp.attrs = &npa; nc_sp.n_attrs = 1;
                    MLIR_OpHandle ncop = MLIR_CreateOpFromSpec(ctx, &nc_sp);
                    MLIR_AppendBlockOp(ctx, hoist_blk, ncop);

                    MLIR_BlockHandle gsuccs[2] = { fb_entry, next_h };
                    uint32_t gscnt[2] = { (uint32_t)init_nso, 0 };
                    MLIR_ValueHandle gcb_ops[20];
                    gcb_ops[0] = MLIR_GetOpResult(ctx, ncop, 0);
                    for (size_t k = 0; k < init_nso; k++) gcb_ops[1 + k] = init_args[k];
                    MLIR_OpSpec gbr_sp; memset(&gbr_sp, 0, sizeof(gbr_sp));
                    gbr_sp.type = OP_TYPE_LLVM_COND_BR; gbr_sp.operands = gcb_ops; gbr_sp.n_operands = 1 + init_nso;
                    gbr_sp.successors = gsuccs; gbr_sp.n_successors = 2;
                    gbr_sp.successor_operand_counts = gscnt;
                    MLIR_AppendBlockOp(ctx, hoist_blk, MLIR_CreateOpFromSpec(ctx, &gbr_sp));

                    // In `next_h`, emit `*pval` load. If `*pval` is a boolean flag (only tested
                    // against 0 in `tblks`), unswitch on `*pval == 0` (bailing to `fb_entry` if
                    // non-zero) and fold constant `0` throughout the specialized loop!
                    MLIR_OpSpec dlsp; memset(&dlsp, 0, sizeof(dlsp));
                    dlsp.type = OP_TYPE_LLVM_LOAD;
                    dlsp.operands = &pval; dlsp.n_operands = 1;
                    dlsp.result_types = &scalar_ty; dlsp.n_results = 1;
                    MLIR_OpHandle dlop = MLIR_CreateOpFromSpec(ctx, &dlsp);
                    MLIR_AppendBlockOp(ctx, next_h, dlop);
                    MLIR_ValueHandle dhv = MLIR_GetOpResult(ctx, dlop, 0);

                    bool is_bool_flag = (MLIR_GetTypeWidth(ctx, scalar_ty) <= 32);
                    for (size_t u2 = 0; u2 < tnb && is_bool_flag; u2++) {
                        size_t no2 = MLIR_GetBlockNumOps(ctx, tblks[u2]);
                        for (size_t i2 = 0; i2 < no2 && is_bool_flag; i2++) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, tblks[u2], i2);
                            MLIR_OpType ot2 = MLIR_GetOpType(ctx, op2);
                            if (ot2 == OP_TYPE_LLVM_CALL || ot2 == OP_TYPE_FUNC_CALL) {
                                if (!spec_call_is_local_only(ctx, mb, op2, MLIR_INVALID_HANDLE, 0, 0)) break;
                            }
                            if (ot2 == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumResults(ctx, op2) == 1 &&
                                MLIR_GetOpNumAttributes(ctx, op2) == 0 &&
                                MLIR_GetOpOperand(ctx, op2, 0) == pval &&
                                MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op2, 0)) == scalar_ty) {
                                MLIR_ValueHandle lv2 = MLIR_GetOpResult(ctx, op2, 0);
                                // Check every use of `lv2` (allowing zext/sext -> icmp eq/ne 0).
                                if (!MLIR_HasContextDefUseTracking(ctx)) { is_bool_flag = false; break; }
                                for (MLIR_UseHandle uu = MLIR_GetValueFirstUse(ctx, lv2);
                                     uu != MLIR_INVALID_HANDLE && is_bool_flag; uu = MLIR_GetUseNext(ctx, uu)) {
                                    MLIR_OpHandle uop = MLIR_GetUseOwner(ctx, uu);
                                    MLIR_OpType uot = MLIR_GetOpType(ctx, uop);
                                    MLIR_ValueHandle cur_u = lv2;
                                    if ((uot == OP_TYPE_LLVM_ZEXT || uot == OP_TYPE_LLVM_SEXT) &&
                                        MLIR_GetOpNumResults(ctx, uop) == 1) {
                                        cur_u = MLIR_GetOpResult(ctx, uop, 0);
                                        for (MLIR_UseHandle uu2 = MLIR_GetValueFirstUse(ctx, cur_u);
                                             uu2 != MLIR_INVALID_HANDLE; uu2 = MLIR_GetUseNext(ctx, uu2)) {
                                            MLIR_OpHandle u2op = MLIR_GetUseOwner(ctx, uu2);
                                            if (MLIR_GetOpType(ctx, u2op) != OP_TYPE_LLVM_ICMP) { is_bool_flag = false; break; }
                                            MLIR_AttributeHandle upa = MLIR_GetOpAttr(ctx, u2op, MLIR_KEY_PREDICATE);
                                            int64_t up = upa ? MLIR_GetAttributeInteger(ctx, upa) : -1;
                                            int64_t uc = -1;
                                            MLIR_ValueHandle oth = MLIR_GetOpOperand(ctx, u2op, 0) == cur_u
                                                ? MLIR_GetOpOperand(ctx, u2op, 1) : MLIR_GetOpOperand(ctx, u2op, 0);
                                            if ((up != 0 && up != 1) || !cf_get_int_const(ctx, oth, &uc, NULL) || uc != 0) {
                                                is_bool_flag = false; break;
                                            }
                                        }
                                    } else if (uot == OP_TYPE_LLVM_ICMP) {
                                        MLIR_AttributeHandle upa = MLIR_GetOpAttr(ctx, uop, MLIR_KEY_PREDICATE);
                                        int64_t up = upa ? MLIR_GetAttributeInteger(ctx, upa) : -1;
                                        int64_t uc = -1;
                                        MLIR_ValueHandle oth = MLIR_GetOpOperand(ctx, uop, 0) == cur_u
                                            ? MLIR_GetOpOperand(ctx, uop, 1) : MLIR_GetOpOperand(ctx, uop, 0);
                                        if ((up != 0 && up != 1) || !cf_get_int_const(ctx, oth, &uc, NULL) || uc != 0)
                                            is_bool_flag = false;
                                    } else {
                                        is_bool_flag = false;
                                    }
                                }
                            }
                        }
                    }

                    MLIR_ValueHandle repl_v = dhv;
                    if (is_bool_flag) {
                        MLIR_ValueHandle zint = cf_make_int_const(ctx, next_h, MLIR_GetBlockNumOps(ctx, next_h), scalar_ty, 0);
                        MLIR_ValueHandle zc_ops[2] = { dhv, zint };
                        MLIR_NamedAttr zpa = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, 1 /*ne*/, MLIR_CreateTypeInteger(ctx, 64, false)));
                        MLIR_OpSpec zc_sp; memset(&zc_sp, 0, sizeof(zc_sp));
                        zc_sp.type = OP_TYPE_LLVM_ICMP; zc_sp.operands = zc_ops; zc_sp.n_operands = 2;
                        zc_sp.result_types = &i1_ty_g; zc_sp.n_results = 1;
                        zc_sp.attrs = &zpa; zc_sp.n_attrs = 1;
                        MLIR_OpHandle zcop = MLIR_CreateOpFromSpec(ctx, &zc_sp);
                        MLIR_AppendBlockOp(ctx, next_h, zcop);

                        MLIR_BlockHandle next_h2 = MLIR_CreateBlock(ctx);
                        MLIR_InsertRegionBlockAfter(ctx, nreg, next_h2, next_h);
                        MLIR_BlockHandle zsuccs[2] = { fb_entry, next_h2 };
                        uint32_t zscnt[2] = { (uint32_t)init_nso, 0 };
                        MLIR_ValueHandle zcb_ops[20];
                        zcb_ops[0] = MLIR_GetOpResult(ctx, zcop, 0);
                        for (size_t k = 0; k < init_nso; k++) zcb_ops[1 + k] = init_args[k];
                        MLIR_OpSpec zbr_sp; memset(&zbr_sp, 0, sizeof(zbr_sp));
                        zbr_sp.type = OP_TYPE_LLVM_COND_BR; zbr_sp.operands = zcb_ops; zbr_sp.n_operands = 1 + init_nso;
                        zbr_sp.successors = zsuccs; zbr_sp.n_successors = 2;
                        zbr_sp.successor_operand_counts = zscnt;
                        MLIR_AppendBlockOp(ctx, next_h, MLIR_CreateOpFromSpec(ctx, &zbr_sp));
                        MLIR_AppendBlockOp(ctx, next_h2, opt_create_br(ctx, nblks[1], init_nso ? init_args : NULL, init_nso));
                        hoist_blk = next_h2;
                        repl_v = zint;
                    } else {
                        MLIR_AppendBlockOp(ctx, next_h, opt_create_br(ctx, nblks[1], init_nso ? init_args : NULL, init_nso));
                        hoist_blk = next_h;
                    }

                    // Replace all matching `*pval` loads in `tblks` before dirty calls!
                    for (size_t u2 = 0; u2 < tnb; u2++) {
                        size_t no2 = MLIR_GetBlockNumOps(ctx, tblks[u2]);
                        for (size_t i2 = 0; i2 < no2; ) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, tblks[u2], i2);
                            MLIR_OpType ot2 = MLIR_GetOpType(ctx, op2);
                            if (ot2 == OP_TYPE_LLVM_CALL || ot2 == OP_TYPE_FUNC_CALL) {
                                if (!spec_call_is_local_only(ctx, mb, op2, MLIR_INVALID_HANDLE, 0, 0)) break;
                            }
                            if (ot2 == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumResults(ctx, op2) == 1 &&
                                MLIR_GetOpNumAttributes(ctx, op2) == 0 &&
                                MLIR_GetOpOperand(ctx, op2, 0) == pval &&
                                MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op2, 0)) == scalar_ty) {
                                spec_replace_uses_in_blocks(ctx, tblks, tnb, MLIR_GetOpResult(ctx, op2, 0), repl_v);
                                MLIR_EraseOp(ctx, op2);
                                no2 = MLIR_GetBlockNumOps(ctx, tblks[u2]);
                                continue;
                            }
                            i2++;
                        }
                    }

                    hoisted[n_hoisted].val = repl_v;
                    hoisted[n_hoisted].sty = MLIR_INVALID_HANDLE;
                    hoisted[n_hoisted].base = pval;
                    hoisted[n_hoisted].fld = 0;
                    hoisted[n_hoisted].lty = scalar_ty;
                    hoisted[n_hoisted].deref_guaranteed = false;
                    hoisted[n_hoisted].is_deref = true;
                    n_hoisted++;
                }

                // Also unswitch invariant scalar integer struct fields (e.g. `pKeyInfo->nKeyField > 1`)
                // on guaranteed-dereferenced hoisted pointers when all uses in `tblks` compare against
                // a constant and one arm always leads to a non-local cold call (e.g. tie-breaker tail).
                // Bailing to `fb_entry` in the preheader eliminates the cold call & reloads from the fast loop.
                static const int64_t spec_swap_pred[10] = { 0, 1, 4, 5, 2, 3, 8, 9, 6, 7 };
                for (size_t h = 0; h < n_ptr_hoisted && n_hoisted < 12; h++) {
                    if (hoisted[h].is_deref || !hoisted[h].deref_guaranteed ||
                        MLIR_GetTypeKind(ctx, hoisted[h].lty) != MLIR_TYPE_KIND_LLVM_POINTER)
                        continue;
                    if (fb_entry == MLIR_INVALID_HANDLE || !MLIR_HasContextDefUseTracking(ctx)) continue;
                    MLIR_ValueHandle base_v = hoisted[h].val;
                    MLIR_TypeHandle tried_sty[4];
                    int32_t tried_fld[4];
                    size_t n_tried = 0;
                    for (size_t u = 0; u < tnb && n_hoisted < 12 && n_tried < 4; u++) {
                        size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                        for (size_t i = 0; i < no && n_hoisted < 12 && n_tried < 4; i++) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                                if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) break;
                            }
                            if (ot != OP_TYPE_LLVM_LOAD || MLIR_GetOpNumResults(ctx, op) != 1 ||
                                MLIR_GetOpNumAttributes(ctx, op) != 0)
                                continue;
                            MLIR_OpHandle gop = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
                            MLIR_TypeHandle gsty; MLIR_ValueHandle gbase; int32_t gfld;
                            if (!spec_parse_struct_field_gep(ctx, gop, &gsty, &gbase, &gfld) || gbase != base_v)
                                continue;
                            MLIR_TypeHandle scalar_ty = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0));
                            if (MLIR_GetTypeKind(ctx, scalar_ty) != MLIR_TYPE_KIND_INTEGER ||
                                MLIR_GetTypeWidth(ctx, scalar_ty) > 32)
                                continue;
                            bool seen = false;
                            for (size_t t = 0; t < n_tried; t++)
                                if (tried_sty[t] == gsty && tried_fld[t] == gfld) { seen = true; break; }
                            for (size_t hh = 1; hh < n_hoisted && !seen; hh++)
                                if (!hoisted[hh].is_deref && hoisted[hh].sty == gsty &&
                                    hoisted[hh].base == base_v && hoisted[hh].fld == gfld)
                                    seen = true;
                            if (seen) continue;
                            tried_sty[n_tried] = gsty;
                            tried_fld[n_tried] = gfld;
                            n_tried++;

                            size_t hno = MLIR_GetBlockNumOps(ctx, hoist_blk);
                            if (hno == 0) continue;
                            MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hoist_blk, hno - 1);
                            if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_BR ||
                                MLIR_GetOpNumSuccessors(ctx, hterm) != 1 ||
                                MLIR_GetOpSuccessor(ctx, hterm, 0) != nblks[1])
                                continue;
                            size_t init_nso = MLIR_GetOpNumSuccessorOperands(ctx, hterm, 0);
                            if (init_nso > 16) continue;
                            if (!spec_fast_stores_disjoint(ctx, mb, sreg, nreg, tblks, tnb, gsty)) continue;

                            bool ok = true;
                            bool has_cmp = false;
                            MLIR_OpType ext_op = (MLIR_OpType)0;
                            MLIR_TypeHandle ext_ty = MLIR_INVALID_HANDLE;
                            int64_t norm_pred = -1;
                            int64_t cmp_k = 0;
                            int cold_arm = -1;
                            MLIR_OpHandle icmp_ops[8];
                            size_t n_icmps = 0;

                            for (size_t u2 = 0; u2 < tnb && ok; u2++) {
                                size_t no2 = MLIR_GetBlockNumOps(ctx, tblks[u2]);
                                for (size_t i2 = 0; i2 < no2 && ok; i2++) {
                                    MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, tblks[u2], i2);
                                    MLIR_OpType ot2 = MLIR_GetOpType(ctx, op2);
                                    if (ot2 == OP_TYPE_LLVM_CALL || ot2 == OP_TYPE_FUNC_CALL) {
                                        if (!spec_call_is_local_only(ctx, mb, op2, MLIR_INVALID_HANDLE, 0, 0)) break;
                                    }
                                    if (ot2 != OP_TYPE_LLVM_LOAD || MLIR_GetOpNumResults(ctx, op2) != 1 ||
                                        MLIR_GetOpNumAttributes(ctx, op2) != 0)
                                        continue;
                                    MLIR_OpHandle g2 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op2, 0));
                                    MLIR_TypeHandle gs2; MLIR_ValueHandle gb2; int32_t gf2;
                                    if (!spec_parse_struct_field_gep(ctx, g2, &gs2, &gb2, &gf2) ||
                                        gs2 != gsty || gb2 != base_v || gf2 != gfld)
                                        continue;
                                    MLIR_ValueHandle lv2 = MLIR_GetOpResult(ctx, op2, 0);
                                    if (MLIR_GetValueType(ctx, lv2) != scalar_ty) { ok = false; break; }
                                    for (MLIR_UseHandle uu = MLIR_GetValueFirstUse(ctx, lv2);
                                         uu != MLIR_INVALID_HANDLE && ok; uu = MLIR_GetUseNext(ctx, uu)) {
                                        MLIR_OpHandle uop = MLIR_GetUseOwner(ctx, uu);
                                        MLIR_OpType uot = MLIR_GetOpType(ctx, uop);
                                        MLIR_OpHandle cmp_list[8];
                                        MLIR_ValueHandle cmp_val[8];
                                        size_t n_cl = 0;
                                        MLIR_OpType cur_ext = (MLIR_OpType)0;
                                        MLIR_TypeHandle cur_ety = MLIR_INVALID_HANDLE;
                                        if ((uot == OP_TYPE_LLVM_ZEXT || uot == OP_TYPE_LLVM_SEXT) &&
                                            MLIR_GetOpNumResults(ctx, uop) == 1) {
                                            cur_ext = uot;
                                            MLIR_ValueHandle ev = MLIR_GetOpResult(ctx, uop, 0);
                                            cur_ety = MLIR_GetValueType(ctx, ev);
                                            for (MLIR_UseHandle uu2 = MLIR_GetValueFirstUse(ctx, ev);
                                                 uu2 != MLIR_INVALID_HANDLE; uu2 = MLIR_GetUseNext(ctx, uu2)) {
                                                MLIR_OpHandle u2op = MLIR_GetUseOwner(ctx, uu2);
                                                if (MLIR_GetOpType(ctx, u2op) != OP_TYPE_LLVM_ICMP || n_cl >= 8) {
                                                    ok = false; break;
                                                }
                                                cmp_list[n_cl] = u2op;
                                                cmp_val[n_cl] = ev;
                                                n_cl++;
                                            }
                                            if (n_cl == 0) ok = false;
                                        } else if (uot == OP_TYPE_LLVM_ICMP) {
                                            cmp_list[0] = uop;
                                            cmp_val[0] = lv2;
                                            n_cl = 1;
                                        } else {
                                            ok = false;
                                        }
                                        for (size_t ci = 0; ci < n_cl && ok; ci++) {
                                            MLIR_OpHandle ic = cmp_list[ci];
                                            MLIR_ValueHandle cv = cmp_val[ci];
                                            MLIR_AttributeHandle upa = MLIR_GetOpAttr(ctx, ic, MLIR_KEY_PREDICATE);
                                            int64_t up = upa ? MLIR_GetAttributeInteger(ctx, upa) : -1;
                                            if (up < 0 || up > 9) { ok = false; break; }
                                            MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, ic, 0);
                                            MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, ic, 1);
                                            MLIR_ValueHandle oth = (o0 == cv) ? o1 : o0;
                                            if (o0 != cv && o1 != cv) { ok = false; break; }
                                            int64_t np = (o0 == cv) ? up : spec_swap_pred[up];
                                            int64_t kv = 0;
                                            if (!cf_get_int_const(ctx, oth, &kv, NULL)) { ok = false; break; }
                                            if (!has_cmp) {
                                                has_cmp = true;
                                                ext_op = cur_ext;
                                                ext_ty = cur_ety;
                                                norm_pred = np;
                                                cmp_k = kv;
                                            } else if (ext_op != cur_ext || ext_ty != cur_ety ||
                                                       norm_pred != np || cmp_k != kv) {
                                                ok = false; break;
                                            }
                                            bool dup = false;
                                            for (size_t m = 0; m < n_icmps; m++)
                                                if (icmp_ops[m] == ic) { dup = true; break; }
                                            if (!dup) {
                                                if (n_icmps >= 8) { ok = false; break; }
                                                icmp_ops[n_icmps++] = ic;
                                            }
                                            MLIR_ValueHandle icr = MLIR_GetOpResult(ctx, ic, 0);
                                            for (MLIR_UseHandle cu = MLIR_GetValueFirstUse(ctx, icr);
                                                 cu != MLIR_INVALID_HANDLE && ok; cu = MLIR_GetUseNext(ctx, cu)) {
                                                MLIR_OpHandle br_op = MLIR_GetUseOwner(ctx, cu);
                                                if (MLIR_GetOpType(ctx, br_op) != OP_TYPE_LLVM_COND_BR ||
                                                    MLIR_GetOpOperand(ctx, br_op, 0) != icr)
                                                    continue;
                                                bool a0 = spec_arm_always_calls_nonlocal(ctx, mb, tblks, tnb, n_cont,
                                                                                         MLIR_GetOpSuccessor(ctx, br_op, 0));
                                                bool a1 = spec_arm_always_calls_nonlocal(ctx, mb, tblks, tnb, n_cont,
                                                                                         MLIR_GetOpSuccessor(ctx, br_op, 1));
                                                if (a0 && !a1) {
                                                    if (cold_arm < 0) cold_arm = 0;
                                                    else if (cold_arm != 0) ok = false;
                                                } else if (a1 && !a0) {
                                                    if (cold_arm < 0) cold_arm = 1;
                                                    else if (cold_arm != 1) ok = false;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (!ok || !has_cmp || cold_arm < 0 || n_icmps == 0) continue;

                            MLIR_ValueHandle init_args[16];
                            for (size_t k = 0; k < init_nso; k++)
                                init_args[k] = MLIR_GetOpSuccessorOperand(ctx, hterm, 0, k);
                            MLIR_BlockHandle next_h = MLIR_CreateBlock(ctx);
                            MLIR_InsertRegionBlockAfter(ctx, nreg, next_h, hoist_blk);
                            MLIR_EraseOp(ctx, hterm);

                            MLIR_OpHandle dhop = spec_emit_struct_field_load(ctx, hoist_blk,
                                                                             MLIR_GetBlockNumOps(ctx, hoist_blk),
                                                                             gsty, base_v, gfld, ptr_ty, scalar_ty);
                            MLIR_ValueHandle dhv = MLIR_GetOpResult(ctx, dhop, 0);
                            MLIR_ValueHandle cmp_lhs = dhv;
                            MLIR_TypeHandle cmp_ty = scalar_ty;
                            if (ext_op != (MLIR_OpType)0) {
                                MLIR_OpSpec esp; memset(&esp, 0, sizeof(esp));
                                esp.type = ext_op;
                                esp.operands = &dhv; esp.n_operands = 1;
                                esp.result_types = &ext_ty; esp.n_results = 1;
                                MLIR_OpHandle eop = MLIR_CreateOpFromSpec(ctx, &esp);
                                MLIR_AppendBlockOp(ctx, hoist_blk, eop);
                                cmp_lhs = MLIR_GetOpResult(ctx, eop, 0);
                                cmp_ty = ext_ty;
                            }
                            MLIR_ValueHandle kval = cf_make_int_const(ctx, hoist_blk,
                                                                      MLIR_GetBlockNumOps(ctx, hoist_blk),
                                                                      cmp_ty, cmp_k);
                            MLIR_TypeHandle i1_ty_g = MLIR_CreateTypeInteger(ctx, 1, false);
                            MLIR_ValueHandle fc_ops[2] = { cmp_lhs, kval };
                            MLIR_NamedAttr fpa = MLIR_Named(MLIR_KEY_PREDICATE,
                                MLIR_CreateAttributeInteger(ctx, norm_pred, MLIR_CreateTypeInteger(ctx, 64, false)));
                            MLIR_OpSpec fc_sp; memset(&fc_sp, 0, sizeof(fc_sp));
                            fc_sp.type = OP_TYPE_LLVM_ICMP; fc_sp.operands = fc_ops; fc_sp.n_operands = 2;
                            fc_sp.result_types = &i1_ty_g; fc_sp.n_results = 1;
                            fc_sp.attrs = &fpa; fc_sp.n_attrs = 1;
                            MLIR_OpHandle fcop = MLIR_CreateOpFromSpec(ctx, &fc_sp);
                            MLIR_AppendBlockOp(ctx, hoist_blk, fcop);

                            MLIR_BlockHandle fsuccs[2];
                            uint32_t fscnt[2];
                            if (cold_arm == 0) {
                                fsuccs[0] = fb_entry; fsuccs[1] = next_h;
                                fscnt[0] = (uint32_t)init_nso; fscnt[1] = 0;
                            } else {
                                fsuccs[0] = next_h; fsuccs[1] = fb_entry;
                                fscnt[0] = 0; fscnt[1] = (uint32_t)init_nso;
                            }
                            MLIR_ValueHandle fcb_ops[20];
                            fcb_ops[0] = MLIR_GetOpResult(ctx, fcop, 0);
                            for (size_t k = 0; k < init_nso; k++) fcb_ops[1 + k] = init_args[k];
                            MLIR_OpSpec fbr_sp; memset(&fbr_sp, 0, sizeof(fbr_sp));
                            fbr_sp.type = OP_TYPE_LLVM_COND_BR; fbr_sp.operands = fcb_ops; fbr_sp.n_operands = 1 + init_nso;
                            fbr_sp.successors = fsuccs; fbr_sp.n_successors = 2;
                            fbr_sp.successor_operand_counts = fscnt;
                            MLIR_AppendBlockOp(ctx, hoist_blk, MLIR_CreateOpFromSpec(ctx, &fbr_sp));

                            MLIR_ValueHandle safe_i1 = cf_make_int_const(ctx, next_h, 0, i1_ty_g,
                                                                         cold_arm == 0 ? 0 : 1);
                            MLIR_AppendBlockOp(ctx, next_h, opt_create_br(ctx, nblks[1],
                                                                          init_nso ? init_args : NULL, init_nso));
                            hoist_blk = next_h;

                            for (size_t m = 0; m < n_icmps; m++) {
                                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, icmp_ops[m], 0), safe_i1);
                                MLIR_EraseOp(ctx, icmp_ops[m]);
                            }
                            hoisted[n_hoisted].val = dhv;
                            hoisted[n_hoisted].sty = gsty;
                            hoisted[n_hoisted].base = base_v;
                            hoisted[n_hoisted].fld = gfld;
                            hoisted[n_hoisted].lty = scalar_ty;
                            hoisted[n_hoisted].deref_guaranteed = false;
                            hoisted[n_hoisted].is_deref = false;
                            n_hoisted++;
                            no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                        }
                    }
                }
            }

            // For call-guarded mode (inv_mode == 1), redirect dirty call blocks to
            // `dirty_cont`, which verifies `fp == @target_name` and all hoisted values
            // before returning to `n_cont`, or bails to `fb_after_icall`.
            if (inv_mode == 1 && n_cont != MLIR_INVALID_HANDLE && fb_after_icall != MLIR_INVALID_HANDLE) {
                MLIR_BlockHandle dirty_cont = MLIR_CreateBlock(ctx);
                MLIR_InsertRegionBlockBefore(ctx, nreg, dirty_cont, fb_after_icall);
                MLIR_ValueHandle d_res = inres == 1 ? MLIR_AddBlockArgument(ctx, dirty_cont, irty, MLIR_INVALID_HANDLE)
                                                    : MLIR_INVALID_HANDLE;
                for (size_t u = 0; u < tnb; u++) {
                    bool has_mut = false;
                    size_t no = MLIR_GetBlockNumOps(ctx, tblks[u]);
                    for (size_t i = 0; i < no; i++) {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tblks[u], i);
                        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                        if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                            if (!spec_call_is_local_only(ctx, mb, op, MLIR_INVALID_HANDLE, 0, 0)) { has_mut = true; break; }
                        }
                    }
                    if (!has_mut || no == 0) continue;
                    MLIR_OpHandle term = MLIR_GetBlockOp(ctx, tblks[u], no - 1);
                    if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_BR || MLIR_GetOpNumSuccessors(ctx, term) != 1)
                        continue;
                    MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, 0);
                    MLIR_ValueHandle cur_arg = (inres == 1 && MLIR_GetOpNumSuccessorOperands(ctx, term, 0) == 1)
                                               ? MLIR_GetOpSuccessorOperand(ctx, term, 0, 0)
                                               : MLIR_INVALID_HANDLE;
                    MLIR_ValueHandle rv = MLIR_INVALID_HANDLE;
                    bool redir = false;
                    for (int hop = 0; hop < 4; hop++) {
                        if (sb == n_cont) {
                            rv = cur_arg;
                            redir = true;
                            break;
                        }
                        if (MLIR_GetBlockNumOps(ctx, sb) != 1) break;
                        MLIR_OpHandle st = MLIR_GetBlockOp(ctx, sb, 0);
                        if (MLIR_GetOpType(ctx, st) != OP_TYPE_LLVM_BR ||
                            MLIR_GetOpNumSuccessors(ctx, st) != 1)
                            break;
                        if (inres == 1) {
                            if (MLIR_GetOpNumSuccessorOperands(ctx, st, 0) == 1) {
                                MLIR_ValueHandle so = MLIR_GetOpSuccessorOperand(ctx, st, 0, 0);
                                if (MLIR_GetBlockNumArgs(ctx, sb) == 1 && so == MLIR_GetBlockArg(ctx, sb, 0))
                                    cur_arg = cur_arg; // forward incoming arg
                                else
                                    cur_arg = so;
                            } else {
                                cur_arg = MLIR_INVALID_HANDLE;
                            }
                        }
                        sb = MLIR_GetOpSuccessor(ctx, st, 0);
                    }
                    if (redir) {
                        MLIR_EraseOp(ctx, term);
                        MLIR_AppendBlockOp(ctx, tblks[u], opt_create_br(ctx, dirty_cont, inres == 1 ? &rv : NULL, inres == 1 ? 1 : 0));
                    }
                }

                // Build bailout operand list for `fb_after_icall(d_res?, n_hdr_args...)`.
                MLIR_ValueHandle bail_args[16];
                size_t n_bail = 0;
                if (inres == 1) bail_args[n_bail++] = d_res;
                for (size_t a = 0; a < hdr_na; a++) bail_args[n_bail++] = n_hdr_args[a];

                MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
                MLIR_BlockHandle cur_chk = dirty_cont;

                // Check 0: `load(gep(sty, n_base_p, 0, fld)) == @target_name`.
                MLIR_OpHandle fp_ld = spec_emit_struct_field_load(ctx, cur_chk, 0, sty, n_base_p, fld, ptr_ty, ptr_ty);
                MLIR_ValueHandle fp_now = MLIR_GetOpResult(ctx, fp_ld, 0);
                MLIR_NamedAttr aattr = MLIR_Named(MLIR_KEY_GLOBAL_NAME, gattr_val);
                MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
                asp.type = OP_TYPE_LLVM_MLIR_ADDRESSOF;
                asp.result_types = &ptr_ty; asp.n_results = 1;
                asp.attrs = &aattr; asp.n_attrs = 1;
                MLIR_OpHandle aop = MLIR_CreateOpFromSpec(ctx, &asp);
                MLIR_AppendBlockOp(ctx, cur_chk, aop);
                MLIR_ValueHandle taddr = MLIR_GetOpResult(ctx, aop, 0);

                MLIR_ValueHandle cops0[2] = { fp_now, taddr };
                MLIR_NamedAttr cpa = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, 0 /*eq*/, MLIR_CreateTypeInteger(ctx, 64, false)));
                MLIR_OpSpec cmp_sp; memset(&cmp_sp, 0, sizeof(cmp_sp));
                cmp_sp.type = OP_TYPE_LLVM_ICMP; cmp_sp.operands = cops0; cmp_sp.n_operands = 2;
                cmp_sp.result_types = &i1_ty; cmp_sp.n_results = 1;
                cmp_sp.attrs = &cpa; cmp_sp.n_attrs = 1;
                MLIR_OpHandle cmp0 = MLIR_CreateOpFromSpec(ctx, &cmp_sp);
                MLIR_AppendBlockOp(ctx, cur_chk, cmp0);
                MLIR_ValueHandle cnd = MLIR_GetOpResult(ctx, cmp0, 0);

                // Checks 1..n_hoisted-1: verify each hoisted field is unchanged.
                for (size_t h = 1; h < n_hoisted; h++) {
                    MLIR_BlockHandle next_chk = MLIR_CreateBlock(ctx);
                    MLIR_InsertRegionBlockAfter(ctx, nreg, next_chk, cur_chk);
                    MLIR_BlockHandle csuccs[2] = { next_chk, fb_after_icall };
                    uint32_t cscnt[2] = { 0, (uint32_t)n_bail };
                    MLIR_ValueHandle cb_ops[20];
                    cb_ops[0] = cnd;
                    for (size_t k = 0; k < n_bail; k++) cb_ops[1 + k] = bail_args[k];
                    MLIR_OpSpec cbr_sp; memset(&cbr_sp, 0, sizeof(cbr_sp));
                    cbr_sp.type = OP_TYPE_LLVM_COND_BR; cbr_sp.operands = cb_ops; cbr_sp.n_operands = 1 + n_bail;
                    cbr_sp.successors = csuccs; cbr_sp.n_successors = 2;
                    cbr_sp.successor_operand_counts = cscnt;
                    MLIR_AppendBlockOp(ctx, cur_chk, MLIR_CreateOpFromSpec(ctx, &cbr_sp));

                    cur_chk = next_chk;
                    MLIR_OpHandle hld;
                    if (hoisted[h].is_deref) {
                        MLIR_OpSpec dlsp; memset(&dlsp, 0, sizeof(dlsp));
                        dlsp.type = OP_TYPE_LLVM_LOAD;
                        dlsp.operands = &hoisted[h].base; dlsp.n_operands = 1;
                        dlsp.result_types = &hoisted[h].lty; dlsp.n_results = 1;
                        hld = MLIR_CreateOpFromSpec(ctx, &dlsp);
                        MLIR_AppendBlockOp(ctx, cur_chk, hld);
                    } else {
                        hld = spec_emit_struct_field_load(ctx, cur_chk, 0,
                                                          hoisted[h].sty, hoisted[h].base,
                                                          hoisted[h].fld, ptr_ty, hoisted[h].lty);
                    }
                    MLIR_ValueHandle hnow = MLIR_GetOpResult(ctx, hld, 0);
                    MLIR_ValueHandle hcops[2] = { hnow, hoisted[h].val };
                    cmp_sp.operands = hcops;
                    MLIR_OpHandle hcmp = MLIR_CreateOpFromSpec(ctx, &cmp_sp);
                    MLIR_AppendBlockOp(ctx, cur_chk, hcmp);
                    cnd = MLIR_GetOpResult(ctx, hcmp, 0);
                }

                // Final check: pass -> `n_cont(d_res?)`, fail -> `fb_after_icall(d_res?, n_hdr_args...)`.
                MLIR_BlockHandle fsuccs[2] = { n_cont, fb_after_icall };
                uint32_t fscnt[2] = { (uint32_t)(inres == 1 ? 1 : 0), (uint32_t)n_bail };
                MLIR_ValueHandle fb_ops[24];
                size_t p = 0;
                fb_ops[p++] = cnd;
                if (inres == 1) fb_ops[p++] = d_res;
                for (size_t k = 0; k < n_bail; k++) fb_ops[p++] = bail_args[k];
                MLIR_OpSpec fcbr_sp; memset(&fcbr_sp, 0, sizeof(fcbr_sp));
                fcbr_sp.type = OP_TYPE_LLVM_COND_BR; fcbr_sp.operands = fb_ops; fcbr_sp.n_operands = p;
                fcbr_sp.successors = fsuccs; fcbr_sp.n_successors = 2;
                fcbr_sp.successor_operand_counts = fscnt;
                MLIR_AppendBlockOp(ctx, cur_chk, MLIR_CreateOpFromSpec(ctx, &fcbr_sp));
            }
        } else {
            // Hoist `addressof @target_name` to start of `nblks[0]` (outside loop).
            MLIR_NamedAttr aattr = MLIR_Named(MLIR_KEY_GLOBAL_NAME, gattr_val);
            MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
            asp.type = OP_TYPE_LLVM_MLIR_ADDRESSOF;
            asp.result_types = &ptr_ty; asp.n_results = 1;
            asp.attrs = &aattr; asp.n_attrs = 1;
            MLIR_OpHandle aop = MLIR_CreateOpFromSpec(ctx, &asp);
            MLIR_InsertBlockOpAtIndex(ctx, nblks[0], aop, 0);
            MLIR_ValueHandle taddr = MLIR_GetOpResult(ctx, aop, 0);

            // Split `cloned_icall_blk` after `cloned_icall` into `merge_blk`.
            MLIR_BlockHandle merge_blk = MLIR_CreateBlock(ctx);
            MLIR_InsertRegionBlockAfter(ctx, nreg, merge_blk, cloned_icall_blk);
            MLIR_ValueHandle ret_arg = MLIR_INVALID_HANDLE;
            if (inres == 1) {
                ret_arg = MLIR_AddBlockArgument(ctx, merge_blk, irty, MLIR_INVALID_HANDLE);
                opt_replace_uses_in_region(ctx, nreg, MLIR_GetOpResult(ctx, cloned_icall, 0), ret_arg);
            }
            while (MLIR_GetBlockNumOps(ctx, cloned_icall_blk) > cloned_icall_idx + 1) {
                MLIR_OpHandle mv = MLIR_GetBlockOp(ctx, cloned_icall_blk, cloned_icall_idx + 1);
                MLIR_MoveOpToBlockEnd(ctx, mv, merge_blk);
            }

            MLIR_BlockHandle fast_blk = MLIR_CreateBlock(ctx);
            MLIR_BlockHandle slow_blk = MLIR_CreateBlock(ctx);
            MLIR_InsertRegionBlockBefore(ctx, nreg, fast_blk, merge_blk);
            MLIR_InsertRegionBlockAfter(ctx, nreg, slow_blk, nblks[snb - 1]); // cold at end!

            MLIR_ValueHandle fp_v = MLIR_GetOpOperand(ctx, cloned_icall, 0);

            // Move `cloned_icall` into `slow_blk` + branch to `merge_blk`.
            MLIR_MoveOpToBlockEnd(ctx, cloned_icall, slow_blk);
            MLIR_ValueHandle sres = inres == 1 ? MLIR_GetOpResult(ctx, cloned_icall, 0) : MLIR_INVALID_HANDLE;
            MLIR_AppendBlockOp(ctx, slow_blk, opt_create_br(ctx, merge_blk, inres == 1 ? &sres : NULL, inres == 1 ? 1 : 0));

            // Emit `icmp eq fp_v, taddr` + `cond_br` in `cloned_icall_blk`.
            MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
            MLIR_ValueHandle cops[2] = { fp_v, taddr };
            MLIR_NamedAttr cpa = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, 0 /*eq*/, MLIR_CreateTypeInteger(ctx, 64, false)));
            MLIR_OpSpec cmp_sp; memset(&cmp_sp, 0, sizeof(cmp_sp));
            cmp_sp.type = OP_TYPE_LLVM_ICMP; cmp_sp.operands = cops; cmp_sp.n_operands = 2;
            cmp_sp.result_types = &i1_ty; cmp_sp.n_results = 1;
            cmp_sp.attrs = &cpa; cmp_sp.n_attrs = 1;
            MLIR_OpHandle cmp_op = MLIR_CreateOpFromSpec(ctx, &cmp_sp);
            MLIR_AppendBlockOp(ctx, cloned_icall_blk, cmp_op);
            MLIR_ValueHandle cnd = MLIR_GetOpResult(ctx, cmp_op, 0);
            MLIR_BlockHandle csuccs[2] = { fast_blk, slow_blk };
            uint32_t cscnt[2] = { 0, 0 };
            MLIR_OpSpec cbr_sp; memset(&cbr_sp, 0, sizeof(cbr_sp));
            cbr_sp.type = OP_TYPE_LLVM_COND_BR; cbr_sp.operands = &cnd; cbr_sp.n_operands = 1;
            cbr_sp.successors = csuccs; cbr_sp.n_successors = 2;
            cbr_sp.successor_operand_counts = cscnt;
            MLIR_AppendBlockOp(ctx, cloned_icall_blk, MLIR_CreateOpFromSpec(ctx, &cbr_sp));

            // Emit direct call to `@target_name` in `fast_blk` + branch to `merge_blk`, then inline it!
            MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_CALLEE, gattr_val);
            MLIR_OpSpec dsp; memset(&dsp, 0, sizeof(dsp));
            dsp.type = OP_TYPE_LLVM_CALL;
            dsp.operands = (inop > 1) ? dargs : NULL; dsp.n_operands = inop - 1;
            dsp.result_types = inres ? &irty : NULL; dsp.n_results = inres;
            dsp.attrs = &cattr; dsp.n_attrs = 1;
            MLIR_OpHandle dcall = MLIR_CreateOpFromSpec(ctx, &dsp);
            MLIR_AppendBlockOp(ctx, fast_blk, dcall);
            MLIR_ValueHandle dres = inres == 1 ? MLIR_GetOpResult(ctx, dcall, 0) : MLIR_INVALID_HANDLE;
            MLIR_AppendBlockOp(ctx, fast_blk, opt_create_br(ctx, merge_blk, inres == 1 ? &dres : NULL, inres == 1 ? 1 : 0));

            inl_inline_call(ctx, nreg, fast_blk, 0, dcall, target_fn);
        }
    }

    free(sblks);
    free(nblks);

    MLIR_NamedAttr fn_attrs[3] = {
        MLIR_Named(MLIR_KEY_SYM_NAME, MLIR_CreateAttributeString(ctx, new_name)),
        MLIR_Named(MLIR_KEY_FUNCTION_TYPE, fta),
        MLIR_Named(MLIR_KEY_LINKAGE, MLIR_CreateAttributeLLVMLinkageInternal(ctx)),
    };
    MLIR_OpSpec fsp; memset(&fsp, 0, sizeof(fsp));
    fsp.type = OP_TYPE_LLVM_FUNC;
    fsp.attrs = fn_attrs; fsp.n_attrs = 3;
    fsp.regions = &nreg; fsp.n_regions = 1;
    MLIR_AppendBlockOp(ctx, mb, MLIR_CreateOpFromSpec(ctx, &fsp));
    return true;
}

static void spec_indirect_loop_module(MLIR_Context *ctx, MLIR_BlockHandle mb) {
    if (getenv("TINYC_NO_SPEC_INDIRECT")) return;
    size_t orig_n_fns = MLIR_GetBlockNumOps(ctx, mb);
    static uint32_t g_spec_id = 0;

    for (size_t fi = 0; fi < orig_n_fns; fi++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, fi);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, fn) == 0) continue;
        if (!opt_fn_has_internal_linkage(ctx, fn)) continue;
        string fname = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
        if (!fname.size) continue;
        if (fname.size > 11 && memcmp(fname.str, "__spec_ind_", 11) == 0) continue;
        if (fname.size > 15 && memcmp(fname.str, "__cold_outline_", 15) == 0) continue;
        if (fname.size > 12 && memcmp(fname.str, "__cold_slow_", 12) == 0) continue;
        MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_FUNCTION_TYPE);
        if (fta == MLIR_INVALID_HANDLE) continue;
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, fta);
        if (ft == MLIR_INVALID_HANDLE || MLIR_GetTypeFunctionIsVarArg(ctx, ft)) continue;

        MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
        size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
        if (nb < 2 || nb > 16) continue;
        MLIR_BlockHandle blks[16];
        for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        size_t na = MLIR_GetBlockNumArgs(ctx, blks[0]);
        if (na == 0 || na > 8) continue;

        size_t total_ops = 0;
        bool has_loop = false;
        bool bad = false;
        size_t n_real_calls = 0;
        MLIR_OpHandle icall_op = MLIR_INVALID_HANDLE;
        size_t icall_blk_idx = 0;
        MLIR_TypeHandle ret_ty = MLIR_INVALID_HANDLE;
        bool has_ret_val = false;
        bool seen_ret = false;

        for (size_t b = 0; b < nb && !bad; b++) {
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            if (no == 0) { bad = true; break; }
            total_ops += no;
            if (total_ops > 80) { bad = true; break; }
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns; si++) {
                MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, si);
                for (size_t pb = 0; pb <= b; pb++)
                    if (blks[pb] == sb) { has_loop = true; break; }
            }
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                if (MLIR_GetOpNumRegions(ctx, op) > 0) { bad = true; break; }
                MLIR_OpType t = MLIR_GetOpType(ctx, op);
                if (t == OP_TYPE_LLVM_INTR_VASTART || t == OP_TYPE_LLVM_INTR_VAEND ||
                    t == OP_TYPE_LLVM_INTR_VACOPY) { bad = true; break; }
                if (t == OP_TYPE_LLVM_RETURN || t == OP_TYPE_FUNC_RETURN) {
                    size_t rno = MLIR_GetOpNumOperands(ctx, op);
                    if (!seen_ret) {
                        seen_ret = true;
                        has_ret_val = (rno == 1);
                        if (has_ret_val) ret_ty = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 0));
                    } else if (has_ret_val != (rno == 1)) {
                        bad = true; break;
                    }
                }
                if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL) {
                    string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                    if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                    if (!cn.size) {
                        n_real_calls++;
                        icall_op = op;
                        icall_blk_idx = b;
                    } else if (!inl_is_inline_mem_name(cn)) {
                        n_real_calls++;
                    }
                }
            }
        }
        if (bad || !has_loop || !seen_ret || n_real_calls != 1 || icall_op == MLIR_INVALID_HANDLE || icall_blk_idx == 0)
            continue;
        MLIR_AttributeHandle vct = MLIR_GetOpAttr(ctx, icall_op, MLIR_KEY_VAR_CALLEE_TYPE);
        if (vct != MLIR_INVALID_HANDLE) {
            MLIR_TypeHandle vft = MLIR_GetAttributeTypeValue(ctx, vct);
            if (vft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, vft)) continue;
        }
        size_t inop = MLIR_GetOpNumOperands(ctx, icall_op);
        if (inop < 1 || inop > 16) continue;

        // Check `%fp = load ptr, gep(%StructTy, %a_p, 0, fld)`.
        MLIR_OpHandle ld_op = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, icall_op, 0));
        if (ld_op == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, ld_op) != OP_TYPE_LLVM_LOAD) continue;
        MLIR_OpHandle gep_op = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, ld_op, 0));
        MLIR_TypeHandle sty = MLIR_INVALID_HANDLE;
        MLIR_ValueHandle base_p = MLIR_INVALID_HANDLE;
        int32_t fld = -1;
        if (!spec_parse_struct_field_gep(ctx, gep_op, &sty, &base_p, &fld)) continue;
        int p_idx = -1;
        for (size_t a = 0; a < na; a++) {
            if (MLIR_GetBlockArg(ctx, blks[0], a) == base_p) { p_idx = (int)a; break; }
        }
        if (p_idx < 0) continue;

        // Soundness: ensure `ld_op` is guaranteed to execute on entry (no conditional skip
        // and no prior trap/call/load before `ld_op` in entry->ld_blk), so hoisting the
        // initial load into M's entry dispatcher cannot introduce a new fault.
        MLIR_BlockHandle ld_blk = MLIR_GetOpParentBlock(ctx, ld_op);
        bool load_guaranteed = false;
        if (ld_blk == blks[0]) {
            load_guaranteed = true;
            size_t e0n = MLIR_GetBlockNumOps(ctx, blks[0]);
            for (size_t i = 0; i < e0n; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, blks[0], i);
                if (o == ld_op) break;
                MLIR_OpType ot = MLIR_GetOpType(ctx, o);
                if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL || ot == OP_TYPE_LLVM_LOAD) {
                    load_guaranteed = false; break;
                }
            }
        } else {
            size_t e0n = MLIR_GetBlockNumOps(ctx, blks[0]);
            MLIR_OpHandle e0t = MLIR_GetBlockOp(ctx, blks[0], e0n - 1);
            if (MLIR_GetOpType(ctx, e0t) == OP_TYPE_LLVM_BR &&
                MLIR_GetOpNumSuccessors(ctx, e0t) == 1 &&
                MLIR_GetOpSuccessor(ctx, e0t, 0) == ld_blk) {
                load_guaranteed = true;
                for (size_t i = 0; i + 1 < e0n; i++) {
                    MLIR_OpType ot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blks[0], i));
                    if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL || ot == OP_TYPE_LLVM_LOAD) {
                        load_guaranteed = false; break;
                    }
                }
                size_t lbn = MLIR_GetBlockNumOps(ctx, ld_blk);
                for (size_t i = 0; i < lbn && load_guaranteed; i++) {
                    MLIR_OpHandle o = MLIR_GetBlockOp(ctx, ld_blk, i);
                    if (o == ld_op) break;
                    MLIR_OpType ot = MLIR_GetOpType(ctx, o);
                    if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL || ot == OP_TYPE_LLVM_LOAD) {
                        load_guaranteed = false; break;
                    }
                }
            }
        }
        if (!load_guaranteed) continue;

        // Scan module for candidate targets stored into `gep(sty, _, 0, fld)`.
        MLIR_OpHandle t_fns[2];
        string t_names[2];
        size_t nt = 0;
        for (size_t sfi = 0; sfi < orig_n_fns && nt < 2; sfi++) {
            MLIR_OpHandle sf = MLIR_GetBlockOp(ctx, mb, sfi);
            if (MLIR_GetOpType(ctx, sf) != OP_TYPE_LLVM_FUNC || MLIR_GetOpNumRegions(ctx, sf) == 0) continue;
            MLIR_RegionHandle srg = MLIR_GetOpRegion(ctx, sf, 0);
            size_t snb = MLIR_GetRegionNumBlocks(ctx, srg);
            for (size_t sb = 0; sb < snb && nt < 2; sb++) {
                MLIR_BlockHandle sbk = MLIR_GetRegionBlock(ctx, srg, sb);
                size_t sno = MLIR_GetBlockNumOps(ctx, sbk);
                for (size_t soi = 0; soi < sno && nt < 2; soi++) {
                    MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, sbk, soi);
                    if (MLIR_GetOpType(ctx, sop) != OP_TYPE_LLVM_STORE) continue;
                    MLIR_OpHandle pg = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, sop, 1));
                    MLIR_TypeHandle psty; MLIR_ValueHandle pbase; int32_t pfld;
                    if (!spec_parse_struct_field_gep(ctx, pg, &psty, &pbase, &pfld)) continue;
                    if (psty != sty || pfld != fld) continue;
                    MLIR_ValueHandle sv = MLIR_GetOpOperand(ctx, sop, 0);
                    spec_try_add_target(ctx, mb, orig_n_fns, sv, icall_op, t_fns, t_names, &nt);
                    // Handle phi (block arg) or select feeding the store (e.g. after inlining a getter).
                    MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, sv);
                    if (sd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, sd) == OP_TYPE_LLVM_SELECT) {
                        spec_try_add_target(ctx, mb, orig_n_fns, MLIR_GetOpOperand(ctx, sd, 1), icall_op, t_fns, t_names, &nt);
                        spec_try_add_target(ctx, mb, orig_n_fns, MLIR_GetOpOperand(ctx, sd, 2), icall_op, t_fns, t_names, &nt);
                    } else if (sd == MLIR_INVALID_HANDLE) {
                        // Find block & arg index of `sv` in `srg` and scan incoming successor operands.
                        MLIR_BlockHandle phi_blk = MLIR_INVALID_HANDLE;
                        size_t phi_idx = 0;
                        for (size_t pb = 0; pb < snb && phi_blk == MLIR_INVALID_HANDLE; pb++) {
                            MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, srg, pb);
                            size_t pna = MLIR_GetBlockNumArgs(ctx, pbk);
                            for (size_t pa = 0; pa < pna; pa++) {
                                if (MLIR_GetBlockArg(ctx, pbk, pa) == sv) {
                                    phi_blk = pbk; phi_idx = pa; break;
                                }
                            }
                        }
                        if (phi_blk != MLIR_INVALID_HANDLE) {
                            for (size_t pb = 0; pb < snb && nt < 2; pb++) {
                                MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, srg, pb);
                                size_t pno = MLIR_GetBlockNumOps(ctx, pbk);
                                if (pno == 0) continue;
                                MLIR_OpHandle pt = MLIR_GetBlockOp(ctx, pbk, pno - 1);
                                size_t pns = MLIR_GetOpNumSuccessors(ctx, pt);
                                for (size_t psi = 0; psi < pns && nt < 2; psi++) {
                                    if (MLIR_GetOpSuccessor(ctx, pt, psi) == phi_blk &&
                                        phi_idx < MLIR_GetOpNumSuccessorOperands(ctx, pt, psi)) {
                                        spec_try_add_target(ctx, mb, orig_n_fns,
                                            MLIR_GetOpSuccessorOperand(ctx, pt, psi, phi_idx),
                                            icall_op, t_fns, t_names, &nt);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (nt == 0) continue;

        // Save types/attrs needed to build M's dispatcher before erasing M's body.
        MLIR_TypeHandle ptr_ty = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, ld_op, 0));
        MLIR_ValueHandle entry_args[8];
        for (size_t a = 0; a < na; a++) entry_args[a] = MLIR_GetBlockArg(ctx, blks[0], a);

        // Clone specialized variants + unmodified fallback.
        char spec_names_buf[3 * 48];
        string spec_names[3];
        for (size_t k = 0; k <= nt; k++) {
            char *sbuf = &spec_names_buf[k * 48];
            uint32_t sid = g_spec_id++;
            int nlen = 0;
            if (k < nt) {
                memcpy(sbuf, "__spec_ind_", 11);
                nlen = 11;
            } else {
                memcpy(sbuf, "__spec_ind_fb_", 14);
                nlen = 14;
            }
            char digs[16]; int nd = 0;
            do { digs[nd++] = (char)('0' + (sid % 10u)); sid /= 10u; } while (sid > 0);
            while (nd > 0) sbuf[nlen++] = digs[--nd];
            sbuf[nlen] = '\0';
            spec_names[k].str = sbuf;
            spec_names[k].size = (size_t)nlen;

            if (k < nt) {
                int inv_mode = spec_field_is_loop_invariant(ctx, mb, fn, base_p, sty, icall_op, t_fns[k]);
                spec_clone_func_with_guard(ctx, mb, fn, spec_names[k], icall_op, t_fns[k], t_names[k],
                                           inv_mode, sty, base_p, fld);
            } else {
                string empty_s = { NULL, 0 };
                spec_clone_func_with_guard(ctx, mb, fn, spec_names[k], MLIR_INVALID_HANDLE, MLIR_INVALID_HANDLE, empty_s,
                                           0, MLIR_INVALID_HANDLE, MLIR_INVALID_HANDLE, 0);
            }
        }

        // Rewrite `fn` into a zero-frame sibling-tail-call dispatcher.
        for (size_t b = 0; b < nb; b++) {
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            if (no > 0) MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blks[b], no - 1));
        }
        for (size_t b = nb; b-- > 1; ) MLIR_EraseBlock(ctx, blks[b]);
        for (size_t k = MLIR_GetBlockNumOps(ctx, blks[0]); k-- > 0; )
            MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blks[0], k));

        // Emit `g0 = gep sty, entry_args[p_idx], 0, fld; fp0 = load ptr, g0`.
        int32_t raws[2] = { 0, fld };
        MLIR_NamedAttr gattrs[2] = {
            MLIR_Named(MLIR_KEY_ELEM_TYPE, MLIR_CreateAttributeType(ctx, sty)),
            MLIR_Named(MLIR_KEY_RAW_CONSTANT_INDICES, MLIR_CreateAttributeDenseI32Array(ctx, raws, 2))
        };
        MLIR_OpSpec gsp; memset(&gsp, 0, sizeof(gsp));
        gsp.type = OP_TYPE_LLVM_GEP;
        gsp.operands = &entry_args[p_idx]; gsp.n_operands = 1;
        gsp.result_types = &ptr_ty; gsp.n_results = 1;
        gsp.attrs = gattrs; gsp.n_attrs = 2;
        MLIR_OpHandle g0 = MLIR_CreateOpFromSpec(ctx, &gsp);
        MLIR_AppendBlockOp(ctx, blks[0], g0);
        MLIR_ValueHandle g0v = MLIR_GetOpResult(ctx, g0, 0);

        MLIR_OpSpec lsp; memset(&lsp, 0, sizeof(lsp));
        lsp.type = OP_TYPE_LLVM_LOAD;
        lsp.operands = &g0v; lsp.n_operands = 1;
        lsp.result_types = &ptr_ty; lsp.n_results = 1;
        MLIR_OpHandle l0 = MLIR_CreateOpFromSpec(ctx, &lsp);
        MLIR_AppendBlockOp(ctx, blks[0], l0);
        MLIR_ValueHandle fp0 = MLIR_GetOpResult(ctx, l0, 0);

        MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
        MLIR_BlockHandle cur_chk = blks[0];
        for (size_t k = 0; k < nt; k++) {
            MLIR_BlockHandle disp_blk = MLIR_CreateBlock(ctx);
            MLIR_BlockHandle next_blk = MLIR_CreateBlock(ctx);
            MLIR_AppendRegionBlock(ctx, reg, disp_blk);
            MLIR_AppendRegionBlock(ctx, reg, next_blk);

            char ta_buf[256];
            size_t tlen = t_names[k].size < 254 ? t_names[k].size : 254;
            ta_buf[0] = '@'; memcpy(ta_buf + 1, t_names[k].str, tlen);
            string ta_s = { ta_buf, tlen + 1 };
            MLIR_NamedAttr aattr = MLIR_Named(MLIR_KEY_GLOBAL_NAME, MLIR_CreateAttributeString(ctx, ta_s));
            MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
            asp.type = OP_TYPE_LLVM_MLIR_ADDRESSOF;
            asp.result_types = &ptr_ty; asp.n_results = 1;
            asp.attrs = &aattr; asp.n_attrs = 1;
            MLIR_OpHandle aop = MLIR_CreateOpFromSpec(ctx, &asp);
            MLIR_AppendBlockOp(ctx, cur_chk, aop);
            MLIR_ValueHandle tav = MLIR_GetOpResult(ctx, aop, 0);

            MLIR_ValueHandle cops[2] = { fp0, tav };
            MLIR_NamedAttr cpa = MLIR_Named(MLIR_KEY_PREDICATE, MLIR_CreateAttributeInteger(ctx, 0 /*eq*/, MLIR_CreateTypeInteger(ctx, 64, false)));
            MLIR_OpSpec cmp_sp; memset(&cmp_sp, 0, sizeof(cmp_sp));
            cmp_sp.type = OP_TYPE_LLVM_ICMP; cmp_sp.operands = cops; cmp_sp.n_operands = 2;
            cmp_sp.result_types = &i1_ty; cmp_sp.n_results = 1;
            cmp_sp.attrs = &cpa; cmp_sp.n_attrs = 1;
            MLIR_OpHandle cmp_op = MLIR_CreateOpFromSpec(ctx, &cmp_sp);
            MLIR_AppendBlockOp(ctx, cur_chk, cmp_op);
            MLIR_ValueHandle cnd = MLIR_GetOpResult(ctx, cmp_op, 0);

            MLIR_BlockHandle csuccs[2] = { disp_blk, next_blk };
            uint32_t cscnt[2] = { 0, 0 };
            MLIR_OpSpec cbr_sp; memset(&cbr_sp, 0, sizeof(cbr_sp));
            cbr_sp.type = OP_TYPE_LLVM_COND_BR; cbr_sp.operands = &cnd; cbr_sp.n_operands = 1;
            cbr_sp.successors = csuccs; cbr_sp.n_successors = 2;
            cbr_sp.successor_operand_counts = cscnt;
            MLIR_AppendBlockOp(ctx, cur_chk, MLIR_CreateOpFromSpec(ctx, &cbr_sp));

            // Emit tail call in `disp_blk`.
            char cal_buf[52];
            cal_buf[0] = '@'; memcpy(cal_buf + 1, spec_names[k].str, spec_names[k].size);
            string cal_s = { cal_buf, spec_names[k].size + 1 };
            MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_CALLEE, MLIR_CreateAttributeString(ctx, cal_s));
            MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
            csp.type = OP_TYPE_LLVM_CALL;
            csp.operands = entry_args; csp.n_operands = na;
            csp.result_types = has_ret_val ? &ret_ty : NULL; csp.n_results = has_ret_val ? 1 : 0;
            csp.attrs = &cattr; csp.n_attrs = 1;
            MLIR_OpHandle tc = MLIR_CreateOpFromSpec(ctx, &csp);
            MLIR_AppendBlockOp(ctx, disp_blk, tc);
            MLIR_ValueHandle rv = has_ret_val ? MLIR_GetOpResult(ctx, tc, 0) : MLIR_INVALID_HANDLE;
            MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
            rsp.type = OP_TYPE_LLVM_RETURN;
            rsp.operands = has_ret_val ? &rv : NULL; rsp.n_operands = has_ret_val ? 1 : 0;
            MLIR_AppendBlockOp(ctx, disp_blk, MLIR_CreateOpFromSpec(ctx, &rsp));

            cur_chk = next_blk;
        }
        // Fallback tail call in final `cur_chk`.
        {
            char cal_buf[52];
            cal_buf[0] = '@'; memcpy(cal_buf + 1, spec_names[nt].str, spec_names[nt].size);
            string cal_s = { cal_buf, spec_names[nt].size + 1 };
            MLIR_NamedAttr cattr = MLIR_Named(MLIR_KEY_CALLEE, MLIR_CreateAttributeString(ctx, cal_s));
            MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
            csp.type = OP_TYPE_LLVM_CALL;
            csp.operands = entry_args; csp.n_operands = na;
            csp.result_types = has_ret_val ? &ret_ty : NULL; csp.n_results = has_ret_val ? 1 : 0;
            csp.attrs = &cattr; csp.n_attrs = 1;
            MLIR_OpHandle tc = MLIR_CreateOpFromSpec(ctx, &csp);
            MLIR_AppendBlockOp(ctx, cur_chk, tc);
            MLIR_ValueHandle rv = has_ret_val ? MLIR_GetOpResult(ctx, tc, 0) : MLIR_INVALID_HANDLE;
            MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
            rsp.type = OP_TYPE_LLVM_RETURN;
            rsp.operands = has_ret_val ? &rv : NULL; rsp.n_operands = has_ret_val ? 1 : 0;
            MLIR_AppendBlockOp(ctx, cur_chk, MLIR_CreateOpFromSpec(ctx, &rsp));
        }
    }
}

void mlir_llvm_inline(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_INLINE")) return;
    outline_cold_module(ctx, module, false);
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n_fns = MLIR_GetBlockNumOps(ctx, mb);
    if (n_fns == 0) return;

    for (int round = 0; round < 4; round++) {
        // Devirtualize any indirect calls to known function addresses first.
        for (size_t fi = 0; fi < n_fns; fi++) {
            MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, fi);
            if (MLIR_GetOpType(ctx, fn) == OP_TYPE_LLVM_FUNC) inl_devirt_func(ctx, fn);
        }
        // Collect candidate callees into a hash table.
        InlCand *cands = (InlCand *)malloc(n_fns * sizeof(InlCand));
        size_t nc = 0;
        for (size_t i = 0; i < n_fns; i++) {
            MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
            if (inl_check_candidate(ctx, fn, &cands[nc])) nc++;
        }
        if (nc == 0) { free(cands); break; }

        size_t hcap = 64;
        while (hcap < nc * 2) hcap *= 2;
        size_t *ht = (size_t *)calloc(hcap, sizeof(size_t));
        size_t hmask = hcap - 1;
        for (size_t i = 0; i < nc; i++) {
            size_t j = opt_str_hash(cands[i].name) & hmask;
            while (ht[j]) j = (j + 1) & hmask;
            ht[j] = i + 1;
        }

        uint32_t *call_cnt = (uint32_t *)calloc(nc, sizeof(uint32_t));
        uint32_t *inl_used = (uint32_t *)calloc(nc, sizeof(uint32_t));
        bool any_few = false;
        for (size_t i = 0; i < nc; i++) if (cands[i].only_few_calls || cands[i].only_devirt || cands[i].max_internal_calls > 0) { any_few = true; break; }
        if (any_few) {
            for (size_t fi = 0; fi < n_fns; fi++) {
                MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, fi);
                if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC || MLIR_GetOpNumRegions(ctx, fn) == 0) continue;
                MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, fn, 0);
                size_t nb_f = MLIR_GetRegionNumBlocks(ctx, rg);
                for (size_t b = 0; b < nb_f; b++) {
                    MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, rg, b);
                    size_t no = MLIR_GetBlockNumOps(ctx, bk);
                    for (size_t oi = 0; oi < no; oi++) {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                        if (ot != OP_TYPE_LLVM_CALL && ot != OP_TYPE_FUNC_CALL) continue;
                        string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                        if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                        if (!cn.size) continue;
                        size_t j = opt_str_hash(cn) & hmask;
                        while (ht[j]) {
                            size_t ci = ht[j] - 1;
                            if (opt_str_eq(cands[ci].name, cn)) { call_cnt[ci]++; break; }
                            j = (j + 1) & hmask;
                        }
                    }
                }
            }
        }

        bool inlined_any = false;
        for (size_t fi = 0; fi < n_fns; fi++) {
            MLIR_OpHandle caller = MLIR_GetBlockOp(ctx, mb, fi);
            if (MLIR_GetOpType(ctx, caller) != OP_TYPE_LLVM_FUNC) continue;
            if (MLIR_GetOpNumRegions(ctx, caller) == 0) continue;
            MLIR_RegionHandle creg = MLIR_GetOpRegion(ctx, caller, 0);
            size_t cnb = MLIR_GetRegionNumBlocks(ctx, creg);
            if (cnb == 0) continue;
            string caller_name = opt_attr_str(ctx, caller, MLIR_KEY_SYM_NAME);
            size_t caller_ops = 0;
            bool caller_has_loop = false;
            for (size_t b = 0; b < cnb; b++) {
                MLIR_BlockHandle cbk = MLIR_GetRegionBlock(ctx, creg, b);
                size_t cno = MLIR_GetBlockNumOps(ctx, cbk);
                caller_ops += cno;
                if (cno > 0 && !caller_has_loop && cnb <= 128) {
                    MLIR_OpHandle ct = MLIR_GetBlockOp(ctx, cbk, cno - 1);
                    size_t cns = MLIR_GetOpNumSuccessors(ctx, ct);
                    for (size_t si = 0; si < cns && !caller_has_loop; si++) {
                        MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, ct, si);
                        for (size_t pb = 0; pb <= b; pb++)
                            if (MLIR_GetRegionBlock(ctx, creg, pb) == sb) { caller_has_loop = true; break; }
                    }
                }
            }
            if (cnb > 128) caller_has_loop = true;
            bool is_large_caller = (caller_ops > 2000);
            if (caller_ops > (round == 3 ? 25000u : 18000u)) continue;
            size_t caller_lim = is_large_caller ? (caller_ops > 9000 ? caller_ops + 2500 : 13000) : 2000;
            int max_inl = is_large_caller ? (caller_ops > 8500 ? 160 : 80) : 20;

            // Count how many times each candidate callee is called within this caller.
            // Repeatedly full-inlining a large `is_fast_ret` callee (>= 3 call sites in
            // the same caller, e.g. lua_seti/lua_geti in auxsort, prepbuffsize in
            // str_format) bloats the caller and explodes register spills; prefer partial
            // inlining (fast path only) or leaving out-of-line instead.
            uint16_t *per_caller_cnt = (uint16_t *)calloc(nc, sizeof(uint16_t));
            bool caller_has_nontail_call = false;
            if (per_caller_cnt) {
                for (size_t b = 0; b < cnb; b++) {
                    MLIR_BlockHandle cbk = MLIR_GetRegionBlock(ctx, creg, b);
                    size_t cno = MLIR_GetBlockNumOps(ctx, cbk);
                    for (size_t oi = 0; oi < cno; oi++) {
                        MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, cbk, oi);
                        MLIR_OpType cot = MLIR_GetOpType(ctx, cop);
                        if (cot != OP_TYPE_LLVM_CALL && cot != OP_TYPE_FUNC_CALL) continue;
                        if (!caller_has_nontail_call) {
                            if (!inl_is_tail_call(ctx, cbk, oi, cno, cop))
                                caller_has_nontail_call = true;
                        }
                        string cn = opt_strip_at(opt_attr_str(ctx, cop, MLIR_KEY_CALLEE));
                        if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, cop, MLIR_KEY_CALLEE_NAME));
                        if (!cn.size) continue;
                        size_t cj = opt_str_hash(cn) & hmask;
                        while (ht[cj]) {
                            size_t ci = ht[cj] - 1;
                            if (opt_str_eq(cands[ci].name, cn)) {
                                if (per_caller_cnt[ci] < 65535u) per_caller_cnt[ci]++;
                                break;
                            }
                            cj = (cj + 1) & hmask;
                        }
                    }
                }
            }

            int n_inlined = 0;
            MLIR_BlockHandle partial_slow[256];
            size_t n_pslow = 0;
            for (size_t b = 0; b < MLIR_GetRegionNumBlocks(ctx, creg) && caller_ops <= caller_lim && n_inlined < max_inl; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, creg, b);
                bool is_pslow = false;
                for (size_t ps = 0; ps < n_pslow; ps++) if (partial_slow[ps] == bk) { is_pslow = true; break; }
                if (is_pslow) continue;
                for (size_t i = 0; i < MLIR_GetBlockNumOps(ctx, bk) && caller_ops <= caller_lim && n_inlined < max_inl; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    if (ot != OP_TYPE_LLVM_CALL && ot != OP_TYPE_FUNC_CALL) continue;
                    string cname = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                    if (!cname.size) cname = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                    if (!cname.size || opt_str_eq(cname, caller_name)) continue;

                    // Lookup in candidate hash table.
                    size_t j = opt_str_hash(cname) & hmask;
                    InlCand *found = NULL;
                    while (ht[j]) {
                        InlCand *c = &cands[ht[j] - 1];
                        if (opt_str_eq(c->name, cname)) { found = c; break; }
                        j = (j + 1) & hmask;
                    }
                    if (!found) continue;
                    bool many_in_caller = per_caller_cnt && !is_large_caller &&
                        found->has_call && found->is_fast_ret && found->n_ops > 80 &&
                        per_caller_cnt[found - cands] >= 3u;
                    bool leaf_tail_poison = false;
                    if (!caller_has_nontail_call && caller_ops > 40 && found->has_call && !found->only_devirt) {
                        size_t bk_no = MLIR_GetBlockNumOps(ctx, bk);
                        if (inl_is_tail_call(ctx, bk, i, bk_no, op))
                            leaf_tail_poison = true;
                    }
                    bool early_single_loop = (found->only_few_calls && found->has_loop &&
                                              found->has_call && !is_large_caller &&
                                              call_cnt[found - cands] == 1u);
                    bool large_const_ok = (found->only_large_once && found->need_const_arg &&
                                           !is_large_caller && caller_ops <= 2000 &&
                                           per_caller_cnt && per_caller_cnt[found - cands] <= 2u);
                    size_t f_ci = (size_t)(found - cands);
                    bool internal_few_ok = false;
                    if (found->max_internal_calls > 0 &&
                        !is_large_caller && !many_in_caller && !leaf_tail_poison &&
                        call_cnt[f_ci] >= 1u &&
                        call_cnt[f_ci] <= (uint32_t)found->max_internal_calls &&
                        inl_used[f_ci] < call_cnt[f_ci]) {
                        if (call_cnt[f_ci] == 1u && caller_ops <= 100 &&
                            !opt_fn_has_internal_linkage(ctx, caller))
                            internal_few_ok = true;
                        else if (round >= 2 && call_cnt[f_ci] == 1u && caller_ops <= 150)
                            internal_few_ok = true;
                        else if (round == 3 && found->n_blocks <= 48 && found->n_ops <= 240)
                            internal_few_ok = (caller_ops <= 450 && (caller_ops + found->n_ops) <= 750);
                    }
                    bool reject_full = !internal_few_ok && (found->only_partial || many_in_caller || leaf_tail_poison ||
                        (found->only_large_once && !large_const_ok &&
                         (!(is_large_caller || (caller_ops <= 150 && !caller_has_loop && !(found->has_loop && found->has_call))) ||
                          !per_caller_cnt || per_caller_cnt[found - cands] != 1u ||
                          found->n_blocks > 36 || found->n_ops > 220)) ||
                        (found->has_loop && found->has_alloca && !caller_has_loop && caller_ops <= 40) ||
                        (found->only_few_calls && !early_single_loop && (round < 2 || is_large_caller || call_cnt[found - cands] > (found->has_loop && found->has_call ? 1u : 2u))) ||
                        (round < 2 && !found->only_devirt && !early_single_loop && (found->is_fast_ret || found->has_loop || found->n_ops > 30 || found->need_const_arg)) ||
                        (round == 2 && !found->only_devirt && !found->need_const_arg && !found->only_large_once && !early_single_loop && found->has_loop) ||
                        (found->has_loop && !found->only_devirt && !found->is_fast_ret && !found->need_const_arg &&
                         !(found->only_few_calls && call_cnt[found - cands] == 1u) && caller_has_loop &&
                         found->n_ops > (found->has_call ? 20u : 45u)) ||
                        (is_large_caller && !found->only_large_once && (found->n_ops > 200 || found->n_blocks > 28)) ||
                        (caller_ops > 5000 && found->has_loop && !found->only_large_once) ||
                        (caller_ops > 8500 && !found->only_large_once &&
                         !(per_caller_cnt && per_caller_cnt[found - cands] == 1u &&
                           !found->has_loop && !found->has_alloca &&
                           found->n_ops <= 90 && found->n_blocks <= 14) &&
                         (found->n_ops > 45 || found->n_blocks > 8 || (found->has_call && found->n_ops > 32))));
                    if (!reject_full && found->need_const_arg && !internal_few_ok &&
                        !(found->only_large_once && !large_const_ok)) {
                        bool has_const = false;
                        size_t cnop = MLIR_GetOpNumOperands(ctx, op);
                        for (size_t k = 0; k < cnop; k++) {
                            MLIR_OpHandle ad = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, k));
                            if (ad != MLIR_INVALID_HANDLE) {
                                MLIR_OpType at = MLIR_GetOpType(ctx, ad);
                                if (at == OP_TYPE_LLVM_MLIR_CONSTANT || at == OP_TYPE_LLVM_MLIR_ZERO ||
                                    at == OP_TYPE_LLVM_MLIR_NULL) {
                                    has_const = true; break;
                                }
                            }
                        }
                        if ((!has_const || caller_ops > 2000) &&
                            !(is_large_caller && per_caller_cnt &&
                              per_caller_cnt[found - cands] == 1u &&
                              !found->has_loop && !found->has_alloca &&
                              found->n_ops <= 90))
                            reject_full = true;
                    }
                    if (!reject_full && found->only_devirt) {
                        bool passes_fnptr = false;
                        size_t cnop = MLIR_GetOpNumOperands(ctx, op);
                        for (size_t k = 0; k < cnop; k++) {
                            MLIR_OpHandle ad = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, k));
                            if (ad != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, ad) == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                                passes_fnptr = true; break;
                            }
                        }
                        bool few_internal = (!is_large_caller && round >= 2 &&
                                             found->has_loop && caller_has_loop &&
                                             found->n_ops <= 110 && call_cnt[found - cands] <= 2u &&
                                             opt_fn_has_internal_linkage(ctx, found->fn));
                        if (!passes_fnptr && !few_internal) reject_full = true;
                    }
                    if (reject_full) {
                        if (round == 3 && found->can_partial && n_pslow < 256) {
                            MLIR_BlockHandle sb_out = MLIR_INVALID_HANDLE;
                            if (inl_partial_inline_call(ctx, creg, bk, i, op, found->fn, &sb_out)) {
                                partial_slow[n_pslow++] = sb_out;
                                caller_ops += 16;
                                n_inlined++;
                                inlined_any = true;
                                break;
                            }
                        }
                        continue;
                    }
                    if (inl_inline_call(ctx, creg, bk, i, op, found->fn)) {
                        inl_used[f_ci]++;
                        caller_ops += found->n_ops;
                        n_inlined++;
                        inlined_any = true;
                        break; // `bk` was split; remaining ops are now in `cont_blk` (visited later)
                    }
                }
            }
            if (per_caller_cnt) free(per_caller_cnt);
        }
        free(inl_used);
        free(call_cnt);
        free(ht);
        free(cands);
        if (round == 1) {
            spec_indirect_loop_module(ctx, mb);
            n_fns = MLIR_GetBlockNumOps(ctx, mb);
        }
        if (!inlined_any && round >= 3) break;
    }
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

// Self-recursive inlining for tiny pure single-self-call recursive functions
// (e.g. `fib` after accumulator TRE). Unrolling 4 levels keeps the nested
// accumulator loops in callee-saved registers with zero stack spills while
// drastically reducing recursive call count.
static void self_inline_rec_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) return;
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    string sym = opt_attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
    if (!sym.size) return;
    if (sym.size == 4 && memcmp(sym.str, "main", 4) == 0) return;
    if (sym.size > 15 && memcmp(sym.str, "__cold_outline_", 15) == 0) return;
    if (sym.size > 12 && memcmp(sym.str, "__cold_slow_", 12) == 0) return;
    if (sym.size > 11 && memcmp(sym.str, "__spec_ind_", 11) == 0) return;
    MLIR_AttributeHandle fta = MLIR_GetOpAttr(ctx, fn, MLIR_KEY_FUNCTION_TYPE);
    if (fta != MLIR_INVALID_HANDLE) {
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, fta);
        if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, ft)) return;
    }

    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 2 || nb > 6) return;
    MLIR_BlockHandle bb0 = MLIR_GetRegionBlock(ctx, reg, 0);
    size_t na = MLIR_GetBlockNumArgs(ctx, bb0);
    if (na == 0 || na > 2) return;

    MLIR_BlockHandle orig_blks[6];
    size_t total_ops = 0;
    size_t n_self_calls = 0;
    for (size_t b = 0; b < nb; b++) {
        orig_blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, orig_blks[b]);
        if (no == 0) return;
        total_ops += no;
        if (total_ops > 24) return;
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, orig_blks[b], i);
            if (MLIR_GetOpNumRegions(ctx, op) > 0) return;
            MLIR_OpType t = MLIR_GetOpType(ctx, op);
            if (t == OP_TYPE_LLVM_ALLOCA || t == OP_TYPE_LLVM_LOAD || t == OP_TYPE_LLVM_STORE ||
                t == OP_TYPE_LLVM_INTR_VASTART || t == OP_TYPE_LLVM_INTR_VAEND ||
                t == OP_TYPE_LLVM_INTR_VACOPY || t == OP_TYPE_LLVM_UNREACHABLE)
                return;
            if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL) {
                string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                if (!opt_str_eq(cn, sym) || MLIR_GetOpNumOperands(ctx, op) != na) return;
                n_self_calls++;
            }
        }
    }
    if (n_self_calls != 1) return;

    // Snapshot `reg` into a detached region `snap_reg`.
    MLIR_RegionHandle snap_reg = MLIR_CreateRegion(ctx);
    MLIR_BlockHandle sblks[6];
    OptVMap vmap;
    opt_vmap_init(&vmap, 64);
    for (size_t b = 0; b < nb; b++) {
        sblks[b] = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, snap_reg, sblks[b]);
        size_t bna = MLIR_GetBlockNumArgs(ctx, orig_blks[b]);
        for (size_t a = 0; a < bna; a++) {
            MLIR_ValueHandle oa = MLIR_GetBlockArg(ctx, orig_blks[b], a);
            MLIR_ValueHandle ca = MLIR_AddBlockArgument(ctx, sblks[b], MLIR_GetValueType(ctx, oa), MLIR_INVALID_HANDLE);
            opt_vmap_put(&vmap, oa, ca);
        }
    }
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, orig_blks[b]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle orig = MLIR_GetBlockOp(ctx, orig_blks[b], i);
            size_t nop = MLIR_GetOpNumOperands(ctx, orig);
            size_t nres = MLIR_GetOpNumResults(ctx, orig);
            size_t nattr = MLIR_GetOpNumAttributes(ctx, orig);
            size_t nsucc = MLIR_GetOpNumSuccessors(ctx, orig);
            if (nsucc > 4 || nres > 4 || nattr > 16) { opt_vmap_free(&vmap); return; }

            MLIR_BlockHandle succ_buf[4];
            uint32_t sops_cnt[4];
            size_t total_sops = 0;
            for (size_t s = 0; s < nsucc; s++) {
                MLIR_BlockHandle os = MLIR_GetOpSuccessor(ctx, orig, s);
                size_t si = nb;
                for (size_t k = 0; k < nb; k++) if (orig_blks[k] == os) { si = k; break; }
                if (si >= nb) { opt_vmap_free(&vmap); return; }
                succ_buf[s] = sblks[si];
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, orig, s);
                sops_cnt[s] = (uint32_t)nso;
                total_sops += nso;
            }
            size_t tot_o = nop + total_sops;
            MLIR_ValueHandle ops_buf[32];
            MLIR_ValueHandle *ops = tot_o <= 32 ? ops_buf : (MLIR_ValueHandle *)malloc(tot_o * sizeof(MLIR_ValueHandle));
            for (size_t k = 0; k < nop; k++) ops[k] = opt_vmap_get(&vmap, MLIR_GetOpOperand(ctx, orig, k));
            size_t pos = nop;
            for (size_t s = 0; s < nsucc; s++) {
                for (size_t k = 0; k < sops_cnt[s]; k++)
                    ops[pos++] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, orig, s, k));
            }
            MLIR_TypeHandle rtys[4];
            for (size_t k = 0; k < nres; k++) rtys[k] = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, orig, k));
            MLIR_NamedAttr attrs[16];
            for (size_t k = 0; k < nattr; k++) {
                attrs[k].key = MLIR_GetOpAttributeKey(ctx, orig, k);
                attrs[k].value = MLIR_GetOpAttribute(ctx, orig, k);
            }
            MLIR_OpSpec sp;
            memset(&sp, 0, sizeof(sp));
            sp.type = MLIR_GetOpType(ctx, orig);
            sp.operands = tot_o ? ops : NULL;
            sp.n_operands = (uint32_t)tot_o;
            sp.result_types = nres ? rtys : NULL;
            sp.n_results = (uint32_t)nres;
            sp.attrs = nattr ? attrs : NULL;
            sp.n_attrs = (uint32_t)nattr;
            sp.successors = nsucc ? succ_buf : NULL;
            sp.n_successors = (uint32_t)nsucc;
            sp.successor_operand_counts = (nsucc && total_sops) ? sops_cnt : NULL;
            MLIR_OpHandle cloned = MLIR_CreateOpFromSpec(ctx, &sp);
            for (size_t k = 0; k < nres; k++)
                opt_vmap_put(&vmap, MLIR_GetOpResult(ctx, orig, k), MLIR_GetOpResult(ctx, cloned, k));
            MLIR_AppendBlockOp(ctx, sblks[b], cloned);
            if (ops != ops_buf) free(ops);
        }
    }
    // Fix up any forward-referenced values across blocks in `snap_reg`.
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, sblks[b]);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, sblks[b], i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                MLIR_ValueHandle nv = opt_vmap_get(&vmap, ov);
                if (nv != ov) MLIR_SetOpOperand(ctx, op, k, nv);
            }
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    bool any = false;
                    for (size_t k = 0; k < nso; k++) {
                        MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, s, k);
                        if (opt_vmap_get(&vmap, ov) != ov) { any = true; break; }
                    }
                    if (any) {
                        MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                        for (size_t k = 0; k < nso; k++)
                            vals[k] = opt_vmap_get(&vmap, MLIR_GetOpSuccessorOperand(ctx, op, s, k));
                        MLIR_SetOpSuccessorOperands(ctx, op, s, vals, nso);
                        free(vals);
                    }
                }
            }
        }
    }
    opt_vmap_free(&vmap);

    // Inline `snap_reg` into the single remaining self-call up to 4 levels deep.
    for (int depth = 0; depth < 4; depth++) {
        MLIR_BlockHandle cblk = MLIR_INVALID_HANDLE;
        size_t cidx = 0;
        MLIR_OpHandle cop = MLIR_INVALID_HANDLE;
        size_t cur_nb = MLIR_GetRegionNumBlocks(ctx, reg);
        for (size_t b = 0; b < cur_nb && cop == MLIR_INVALID_HANDLE; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                MLIR_OpType t = MLIR_GetOpType(ctx, op);
                if (t == OP_TYPE_LLVM_CALL || t == OP_TYPE_FUNC_CALL) {
                    string cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE));
                    if (!cn.size) cn = opt_strip_at(opt_attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                    if (opt_str_eq(cn, sym)) { cblk = bk; cidx = i; cop = op; break; }
                }
            }
        }
        if (cop == MLIR_INVALID_HANDLE) break;
        if (!inl_inline_region(ctx, reg, cblk, cidx, cop, snap_reg)) break;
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
        self_inline_rec_func(ctx, fn);
    }
}

// ---------------------------------------------------------------------------
// Simplify-CFG: thread branches through empty forwarding blocks & erase dead
// unreachable blocks.
// ---------------------------------------------------------------------------
static void erase_unreachable_blocks_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb <= 1) return;
    MLIR_BlockHandle *ublks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    uint8_t *uvis = (uint8_t *)calloc(nb, 1);
    size_t  *uq   = (size_t *)malloc(nb * sizeof(size_t));
    if (ublks && uvis && uq) {
        for (size_t b = 0; b < nb; b++) ublks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        size_t qh = 0, qt = 0;
        uvis[0] = 1; uq[qt++] = 0;
        while (qh < qt) {
            size_t u = uq[qh++];
            size_t no = MLIR_GetBlockNumOps(ctx, ublks[u]);
            if (no == 0) continue;
            MLIR_OpHandle t = MLIR_GetBlockOp(ctx, ublks[u], no - 1);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
            for (size_t si = 0; si < ns; si++) {
                size_t ti = MLIR_GetBlockIndex(ctx, MLIR_GetOpSuccessor(ctx, t, si));
                if (ti < nb && !uvis[ti]) { uvis[ti] = 1; uq[qt++] = ti; }
            }
        }
        if (qt < nb) {
            for (size_t b = 1; b < nb; b++) {
                if (!uvis[b]) {
                    size_t no = MLIR_GetBlockNumOps(ctx, ublks[b]);
                    if (no > 0) MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, ublks[b], no - 1));
                }
            }
            for (size_t b = nb; b-- > 1; ) {
                if (!uvis[b]) MLIR_EraseBlock(ctx, ublks[b]);
            }
        }
    }
    free(ublks); free(uvis); free(uq);
}

static inline int64_t cf_mask(int64_t v, uint32_t w);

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
            MLIR_EraseOp(ctx, term);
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
        // Erase terminators in all unreachable blocks first so no unreachable
        // block still targets another when MLIR_EraseBlock runs.
        for (size_t b = 1; b < nb; b++) {
            if (!vis[b]) {
                MLIR_BlockHandle ub = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, ub);
                if (no > 0) MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, ub, no - 1));
            }
        }
        for (size_t b = nb; b-- > 1; ) {
            if (!vis[b]) {
                MLIR_EraseBlock(ctx, MLIR_GetRegionBlock(ctx, reg, b));
            }
        }
    }
    free(hk); free(hv); free(vis); free(q);

    erase_unreachable_blocks_func(ctx, fn);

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
            MLIR_EraseOp(ctx, term);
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
    case OP_TYPE_LLVM_ICMP: case OP_TYPE_LLVM_SELECT:
        return true;
    default:
        return false;
    }
}

static bool cf_get_int_const(MLIR_Context *ctx, MLIR_ValueHandle v, int64_t *out, uint32_t *out_w);
static MLIR_ValueHandle cf_make_int_const(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                          size_t idx, MLIR_TypeHandle ty, int64_t val);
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
static void if_convert_func(MLIR_Context *ctx, MLIR_OpHandle fn, bool select_only) {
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
    MLIR_BlockHandle *dead_blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    size_t n_dead = 0;
    if (!hk || !hv || !pc || !dead_blks) { free(hk); free(hv); free(pc); free(dead_blks); return; }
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
    if (!select_only) {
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
                MLIR_EraseOp(ctx, term);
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
                bool aops_ok = true;
                for (size_t s2 = 0; s2 < 2 && aops_ok; s2++) {
                    size_t an = (s2 == 0) ? an0 : an1;
                    for (size_t k = 0; k < an; k++) {
                        MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, aterm, s2, k);
                        MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, sv);
                        if (sd != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, sd) == arm_blk &&
                            !cf_get_int_const(ctx, sv, NULL, NULL)) {
                            aops_ok = false; break;
                        }
                    }
                }
                if (!aops_ok) continue;
                MLIR_ValueHandle cb_ops[65];
                size_t ins = no - 1;
                cb_ops[0] = range_emit_check(ctx, bk, &ins, x1, lo, span, is_or);
                size_t nf = 1;
                for (size_t s2 = 0; s2 < 2; s2++) {
                    size_t an = (s2 == 0) ? an0 : an1;
                    for (size_t k = 0; k < an; k++) {
                        MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, aterm, s2, k);
                        MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, sv);
                        int64_t scv = 0;
                        if (sd != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, sd) == arm_blk &&
                            cf_get_int_const(ctx, sv, &scv, NULL))
                            sv = cf_make_int_const(ctx, bk, ins++, MLIR_GetValueType(ctx, sv), scv);
                        cb_ops[nf++] = sv;
                    }
                }
                MLIR_BlockHandle succs[2] = { MLIR_GetOpSuccessor(ctx, aterm, 0), MLIR_GetOpSuccessor(ctx, aterm, 1) };
                uint32_t cnts[2] = { (uint32_t)an0, (uint32_t)an1 };
                MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                csp.type = OP_TYPE_LLVM_COND_BR; csp.operands = cb_ops; csp.n_operands = nf;
                csp.successors = succs; csp.n_successors = 2;
                csp.successor_operand_counts = cnts;
                MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &csp), ins);
                MLIR_EraseOp(ctx, term);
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
            MLIR_EraseOp(ctx, term);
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
            bool aops_ok = true;
            for (size_t s2 = 0; s2 < 2 && aops_ok; s2++) {
                size_t an = (s2 == 0) ? an0 : an1;
                for (size_t k = 0; k < an; k++) {
                    MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, aterm, s2, k);
                    MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, sv);
                    if (sd != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, sd) == arm_blk &&
                        !cf_get_int_const(ctx, sv, NULL, NULL)) {
                        aops_ok = false; break;
                    }
                }
            }
            if (!aops_ok) continue;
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
            for (size_t s2 = 0; s2 < 2; s2++) {
                size_t an = (s2 == 0) ? an0 : an1;
                for (size_t k = 0; k < an; k++) {
                    MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, aterm, s2, k);
                    MLIR_OpHandle sd = MLIR_GetValueDefiningOp(ctx, sv);
                    int64_t scv = 0;
                    if (sd != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, sd) == arm_blk &&
                        cf_get_int_const(ctx, sv, &scv, NULL))
                        sv = cf_make_int_const(ctx, bk, ins++, MLIR_GetValueType(ctx, sv), scv);
                    cb_ops[nf++] = sv;
                }
            }
            MLIR_BlockHandle succs[2] = { MLIR_GetOpSuccessor(ctx, aterm, 0), MLIR_GetOpSuccessor(ctx, aterm, 1) };
            uint32_t cnts[2] = { (uint32_t)an0, (uint32_t)an1 };
            MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
            csp.type = OP_TYPE_LLVM_COND_BR; csp.operands = cb_ops; csp.n_operands = nf;
            csp.successors = succs; csp.n_successors = 2;
            csp.successor_operand_counts = cnts;
            MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &csp), ins);
            MLIR_EraseOp(ctx, term);
            pc[abi] = 0;
        }
    }
    } // !select_only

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

        // Same-target cond_br `%c, ^mrg(v0...), ^mrg(v1...)` -> `llvm.select` + `br ^mrg(...)`.
        // Only if-convert when the condition compares two non-constant operands (e.g.
        // `buddy < blk` min/max) rather than a predictable flag/bit-test guard (`x & 0x80`).
        if (s0 == s1 && s0 != bk && nso0 == nso1 && nso0 >= 1 && nso0 <= 2 &&
            MLIR_GetBlockNumArgs(ctx, s0) == nso0) {
            MLIR_ValueHandle cond0 = MLIR_GetOpOperand(ctx, term, 0);
            MLIR_OpHandle cdef0 = MLIR_GetValueDefiningOp(ctx, cond0);
            bool cond_is_two_var_cmp = false;
            if (cdef0 != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, cdef0) == OP_TYPE_LLVM_ICMP) {
                int64_t dummy_c = 0;
                if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, cdef0, 0), &dummy_c, NULL) &&
                    !cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, cdef0, 1), &dummy_c, NULL))
                    cond_is_two_var_cmp = true;
            }
            bool ok_types = cond_is_two_var_cmp;
            for (size_t a = 0; a < nso0 && ok_types; a++) {
                MLIR_TypeKind mk = MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, s0, a)));
                if (mk != MLIR_TYPE_KIND_INTEGER && mk != MLIR_TYPE_KIND_LLVM_POINTER) { ok_types = false; break; }
            }
            if (ok_types) {
                size_t insert_pos = no - 1;
                MLIR_ValueHandle cond = cond0;
                MLIR_ValueHandle br_args[2];
                for (size_t a = 0; a < nso0; a++) {
                    MLIR_ValueHandle v0 = MLIR_GetOpSuccessorOperand(ctx, term, 0, a);
                    MLIR_ValueHandle v1 = MLIR_GetOpSuccessorOperand(ctx, term, 1, a);
                    if (v0 == v1) {
                        br_args[a] = v0;
                    } else {
                        MLIR_TypeHandle rty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, s0, a));
                        MLIR_ValueHandle sops[3] = { cond, v0, v1 };
                        MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                        ssp.type = OP_TYPE_LLVM_SELECT;
                        ssp.operands = sops; ssp.n_operands = 3;
                        ssp.result_types = &rty; ssp.n_results = 1;
                        MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                        MLIR_InsertBlockOpAtIndex(ctx, bk, sop, insert_pos++);
                        br_args[a] = MLIR_GetOpResult(ctx, sop, 0);
                    }
                }
                uint32_t mn32 = (uint32_t)nso0;
                MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                bsp.type = OP_TYPE_LLVM_BR;
                bsp.operands = br_args; bsp.n_operands = nso0;
                bsp.successors = &s0; bsp.n_successors = 1;
                bsp.successor_operand_counts = &mn32;
                MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &bsp), insert_pos);
                MLIR_EraseOp(ctx, term);
                continue;
            }
        }

        // Try both orientations: arm=0 is the single-pred small block, merge=s1 (or vice versa).
        for (int arm = 0; arm < 2; arm++) {
            MLIR_BlockHandle arm_blk = (arm == 0) ? s0 : s1;
            MLIR_BlockHandle mrg_blk = (arm == 0) ? s1 : s0;
            size_t arm_nso = (arm == 0) ? nso0 : nso1;
            size_t mrg_nso = (arm == 0) ? nso1 : nso0;
            if (arm_nso != 0 || mrg_nso < 1 || mrg_nso > 2 || arm_blk == bk || arm_blk == mrg_blk) continue;
            if (MLIR_GetBlockNumArgs(ctx, arm_blk) != 0) continue;
            if (MLIR_GetBlockNumArgs(ctx, mrg_blk) != mrg_nso) continue;
            // Lookup arm_blk pred count
            uintptr_t ak = (uintptr_t)arm_blk;
            size_t s = (ak * 1099511628211ull) & hmask;
            int32_t abi = -1;
            while (hk[s]) { if (hk[s] == ak) { abi = hv[s]; break; } s = (s + 1) & hmask; }
            if (abi <= 0 || pc[abi] != 1) continue;

            size_t ano = MLIR_GetBlockNumOps(ctx, arm_blk);
            if (ano < 1 || ano > 8) continue;
            MLIR_OpHandle aterm = MLIR_GetBlockOp(ctx, arm_blk, ano - 1);
            if (MLIR_GetOpType(ctx, aterm) != OP_TYPE_LLVM_BR ||
                MLIR_GetOpSuccessor(ctx, aterm, 0) != mrg_blk ||
                MLIR_GetOpNumSuccessorOperands(ctx, aterm, 0) != mrg_nso)
                continue;
            // Only convert integer/pointer selects (avoid float select).
            bool ok_types = true;
            for (size_t a = 0; a < mrg_nso; a++) {
                MLIR_TypeKind mk = MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, mrg_blk, a)));
                if (mk != MLIR_TYPE_KIND_INTEGER && mk != MLIR_TYPE_KIND_LLVM_POINTER) { ok_types = false; break; }
            }
            if (!ok_types) continue;

            bool all_cheap = true;
            int n_real = 0;
            for (size_t i = 0; i + 1 < ano; i++) {
                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, arm_blk, i);
                if (!ifcvt_is_cheap_pure(ctx, aop)) { all_cheap = false; break; }
                MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                // Avoid nesting a select inside a triangle arm (turns a predictable
                // guard like `if ((a ^ b) & 0x80) r = (a & 0x80) ? -1 : 1` into a
                // deep serial cset/csel chain on the critical path).
                if (at == OP_TYPE_LLVM_SELECT) { all_cheap = false; break; }
                if (at != OP_TYPE_LLVM_MLIR_CONSTANT && at != OP_TYPE_LLVM_MLIR_ZERO &&
                    at != OP_TYPE_LLVM_MLIR_NULL)
                    n_real++;
            }
            if (!all_cheap || n_real > 4) continue;
            // For empty/const-only arms (`n_real == 0`), only if-convert 2-variable
            // comparisons (e.g. `if (buddy < blk) blk = buddy;`), not predictable
            // constant/bit-test guards (`if (p[0] & 0x80) res = -1;`).
            if (n_real == 0) {
                MLIR_ValueHandle cond0 = MLIR_GetOpOperand(ctx, term, 0);
                MLIR_OpHandle cdef0 = MLIR_GetValueDefiningOp(ctx, cond0);
                int64_t dummy_c = 0;
                if (cdef0 == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, cdef0) != OP_TYPE_LLVM_ICMP ||
                    cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, cdef0, 0), &dummy_c, NULL) ||
                    cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, cdef0, 1), &dummy_c, NULL))
                    continue;
            }

            // Hoist arm_blk's ops into bk before term!
            size_t insert_pos = no - 1;
            for (size_t i = 0; i + 1 < ano; i++) {
                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, arm_blk, 0);
                MLIR_DetachOp(ctx, aop);
                MLIR_InsertBlockOpAtIndex(ctx, bk, aop, insert_pos++);
            }
            MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, term, 0);
            MLIR_ValueHandle br_args[2];
            for (size_t a = 0; a < mrg_nso; a++) {
                MLIR_ValueHandle arm_val = MLIR_GetOpSuccessorOperand(ctx, aterm, 0, a);
                MLIR_ValueHandle old_val = MLIR_GetOpSuccessorOperand(ctx, term, (size_t)(1 - arm), a);
                if (arm_val == old_val) {
                    br_args[a] = old_val;
                } else {
                    MLIR_TypeHandle mrg_ty = MLIR_GetValueType(ctx, MLIR_GetBlockArg(ctx, mrg_blk, a));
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
                    br_args[a] = MLIR_GetOpResult(ctx, sel_op, 0);
                }
            }
            uint32_t mn32 = (uint32_t)mrg_nso;
            MLIR_OpSpec bsp;
            memset(&bsp, 0, sizeof(bsp));
            bsp.type = OP_TYPE_LLVM_BR;
            bsp.operands = br_args;
            bsp.n_operands = mrg_nso;
            bsp.successors = &mrg_blk;
            bsp.n_successors = 1;
            bsp.successor_operand_counts = &mn32;
            MLIR_OpHandle new_br = MLIR_CreateOpFromSpec(ctx, &bsp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, new_br, insert_pos);
            MLIR_EraseOp(ctx, term);
            MLIR_EraseOp(ctx, aterm);
            pc[abi] = 0;
            dead_blks[n_dead++] = arm_blk;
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
                                MLIR_EraseOp(ctx, term);
                                MLIR_EraseOp(ctx, t0);
                                MLIR_EraseOp(ctx, t1);
                                pc[bi0] = 0;
                                pc[bi1] = 0;
                                dead_blks[n_dead++] = s0;
                                dead_blks[n_dead++] = s1;
                            }
                        } else if (m0 == m1 && mn == 0 &&
                                   MLIR_GetOpNumSuccessorOperands(ctx, t1, 0) == 0 &&
                                   MLIR_GetBlockNumArgs(ctx, m0) == 0 &&
                                   no0 >= 2 && no1 >= 2) {
                            // 2-arm diamond store-address select (`if (c) *p0 = v; else *p1 = v;`),
                            // optionally hoisting a shared load of `v` from an identical pointer
                            // present in both arms (e.g. doubly-linked-list unlink in buddy_free).
                            MLIR_OpHandle st0 = MLIR_GetBlockOp(ctx, s0, no0 - 2);
                            MLIR_OpHandle st1 = MLIR_GetBlockOp(ctx, s1, no1 - 2);
                            if (MLIR_GetOpType(ctx, st0) == OP_TYPE_LLVM_STORE &&
                                MLIR_GetOpType(ctx, st1) == OP_TYPE_LLVM_STORE &&
                                MLIR_GetOpNumAttributes(ctx, st0) == 0 &&
                                MLIR_GetOpNumAttributes(ctx, st1) == 0) {
                                MLIR_ValueHandle sv0 = MLIR_GetOpOperand(ctx, st0, 0);
                                MLIR_ValueHandle sp0 = MLIR_GetOpOperand(ctx, st0, 1);
                                MLIR_ValueHandle sv1 = MLIR_GetOpOperand(ctx, st1, 0);
                                MLIR_ValueHandle sp1 = MLIR_GetOpOperand(ctx, st1, 1);
                                if (MLIR_GetValueType(ctx, sv0) == MLIR_GetValueType(ctx, sv1)) {
                                    MLIR_OpHandle ld0 = MLIR_INVALID_HANDLE, ld1 = MLIR_INVALID_HANDLE;
                                    bool ok_st = true;
                                    for (size_t i = 0; i + 2 < no0 && ok_st; i++) {
                                        MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s0, i);
                                        MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                                        if (at == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumAttributes(ctx, aop) == 0 &&
                                            ld0 == MLIR_INVALID_HANDLE) {
                                            ld0 = aop;
                                        } else if (!ifcvt_is_cheap_pure(ctx, aop) && at != OP_TYPE_LLVM_GEP &&
                                                   at != OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                                            ok_st = false;
                                        }
                                    }
                                    for (size_t i = 0; i + 2 < no1 && ok_st; i++) {
                                        MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s1, i);
                                        MLIR_OpType at = MLIR_GetOpType(ctx, aop);
                                        if (at == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumAttributes(ctx, aop) == 0 &&
                                            ld1 == MLIR_INVALID_HANDLE) {
                                            ld1 = aop;
                                        } else if (!ifcvt_is_cheap_pure(ctx, aop) && at != OP_TYPE_LLVM_GEP &&
                                                   at != OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                                            ok_st = false;
                                        }
                                    }
                                    MLIR_ValueHandle common_sv = MLIR_INVALID_HANDLE;
                                    if (ok_st && ld0 == MLIR_INVALID_HANDLE && ld1 == MLIR_INVALID_HANDLE && sv0 == sv1) {
                                        common_sv = sv0;
                                    } else if (ok_st && ld0 != MLIR_INVALID_HANDLE && ld1 != MLIR_INVALID_HANDLE &&
                                               sv0 == MLIR_GetOpResult(ctx, ld0, 0) &&
                                               sv1 == MLIR_GetOpResult(ctx, ld1, 0)) {
                                        // Allow identical load addresses (either same ValueHandle or
                                        // two identical constant-offset GEPs from the same base).
                                        MLIR_ValueHandle lp0 = MLIR_GetOpOperand(ctx, ld0, 0);
                                        MLIR_ValueHandle lp1 = MLIR_GetOpOperand(ctx, ld1, 0);
                                        bool same_lp = (lp0 == lp1);
                                        if (!same_lp) {
                                            MLIR_OpHandle g0 = MLIR_GetValueDefiningOp(ctx, lp0);
                                            MLIR_OpHandle g1 = MLIR_GetValueDefiningOp(ctx, lp1);
                                            if (g0 != MLIR_INVALID_HANDLE && g1 != MLIR_INVALID_HANDLE &&
                                                MLIR_GetOpType(ctx, g0) == OP_TYPE_LLVM_GEP &&
                                                MLIR_GetOpType(ctx, g1) == OP_TYPE_LLVM_GEP &&
                                                MLIR_GetOpNumOperands(ctx, g0) == 1 &&
                                                MLIR_GetOpNumOperands(ctx, g1) == 1 &&
                                                MLIR_GetOpOperand(ctx, g0, 0) == MLIR_GetOpOperand(ctx, g1, 0) &&
                                                MLIR_GetOpAttr(ctx, g0, MLIR_KEY_ELEM_TYPE) == MLIR_GetOpAttr(ctx, g1, MLIR_KEY_ELEM_TYPE)) {
                                                MLIR_AttributeHandle r0 = MLIR_GetOpAttr(ctx, g0, MLIR_KEY_RAW_CONSTANT_INDICES);
                                                MLIR_AttributeHandle r1 = MLIR_GetOpAttr(ctx, g1, MLIR_KEY_RAW_CONSTANT_INDICES);
                                                bool rci_eq = (r0 == r1);
                                                if (!rci_eq && r0 != MLIR_INVALID_HANDLE && r1 != MLIR_INVALID_HANDLE) {
                                                    string rs0 = MLIR_GetAttributeString(ctx, r0);
                                                    string rs1 = MLIR_GetAttributeString(ctx, r1);
                                                    rci_eq = (rs0.size == rs1.size &&
                                                              (rs0.size == 0 || memcmp(rs0.str, rs1.str, rs0.size) == 0));
                                                }
                                                // Verify base pointer is defined outside s0/s1.
                                                MLIR_OpHandle bd = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, g0, 0));
                                                MLIR_BlockHandle bb = (bd != MLIR_INVALID_HANDLE) ? MLIR_GetOpParentBlock(ctx, bd) : MLIR_INVALID_HANDLE;
                                                if (rci_eq && bb != s0 && bb != s1) same_lp = true;
                                            }
                                        } else {
                                            MLIR_OpHandle bd = MLIR_GetValueDefiningOp(ctx, lp0);
                                            MLIR_BlockHandle bb = (bd != MLIR_INVALID_HANDLE) ? MLIR_GetOpParentBlock(ctx, bd) : MLIR_INVALID_HANDLE;
                                            if (bb == s0 || bb == s1) same_lp = false;
                                        }
                                        if (same_lp) common_sv = sv0;
                                    }
                                    if (common_sv != MLIR_INVALID_HANDLE) {
                                        size_t insert_pos = MLIR_GetBlockNumOps(ctx, bk) - 1;
                                        for (size_t i = 0; i + 2 < no0; i++) {
                                            MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s0, 0);
                                            MLIR_DetachOp(ctx, aop);
                                            MLIR_InsertBlockOpAtIndex(ctx, bk, aop, insert_pos++);
                                        }
                                        for (size_t i = 0; i + 2 < no1; i++) {
                                            MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, s1, 0);
                                            if (aop == ld1) {
                                                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, ld1, 0), common_sv);
                                                MLIR_EraseOp(ctx, ld1);
                                                continue;
                                            }
                                            MLIR_DetachOp(ctx, aop);
                                            MLIR_InsertBlockOpAtIndex(ctx, bk, aop, insert_pos++);
                                        }
                                        MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, term, 0);
                                        MLIR_TypeHandle pty = MLIR_GetValueType(ctx, sp0);
                                        MLIR_ValueHandle sops[3] = { cond, sp0, sp1 };
                                        MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                                        ssp.type = OP_TYPE_LLVM_SELECT;
                                        ssp.operands = sops; ssp.n_operands = 3;
                                        ssp.result_types = &pty; ssp.n_results = 1;
                                        MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, sop, insert_pos++);
                                        MLIR_ValueHandle st_ops[2] = { common_sv, MLIR_GetOpResult(ctx, sop, 0) };
                                        MLIR_OpSpec stsp; memset(&stsp, 0, sizeof(stsp));
                                        stsp.type = OP_TYPE_LLVM_STORE;
                                        stsp.operands = st_ops; stsp.n_operands = 2;
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &stsp), insert_pos++);
                                        MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                                        bsp.type = OP_TYPE_LLVM_BR;
                                        bsp.successors = &m0; bsp.n_successors = 1;
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, MLIR_CreateOpFromSpec(ctx, &bsp), insert_pos);
                                        MLIR_EraseOp(ctx, term);
                                        MLIR_EraseOp(ctx, st0);
                                        MLIR_EraseOp(ctx, st1);
                                        MLIR_EraseOp(ctx, t0);
                                        MLIR_EraseOp(ctx, t1);
                                        pc[bi0] = 0;
                                        pc[bi1] = 0;
                                        dead_blks[n_dead++] = s0;
                                        dead_blks[n_dead++] = s1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (size_t d = 0; d < n_dead; d++) MLIR_EraseBlock(ctx, dead_blks[d]);
    free(dead_blks); free(hk); free(hv); free(pc);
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

static int64_t dom_icmp_inv(int64_t p) {
    switch (p) {
    case 0: return 1; case 1: return 0; // eq <-> ne
    case 2: return 5; case 5: return 2; // slt <-> sge
    case 3: return 4; case 4: return 3; // sle <-> sgt
    case 6: return 9; case 9: return 6; // ult <-> uge
    case 7: return 8; case 8: return 7; // ule <-> ugt
    default: return -1;
    }
}

static int64_t dom_icmp_swap(int64_t p) {
    switch (p) {
    case 0: return 0; case 1: return 1;
    case 2: return 4; case 4: return 2; // slt <-> sgt
    case 3: return 5; case 5: return 3; // sle <-> sge
    case 6: return 8; case 8: return 6; // ult <-> ugt
    case 7: return 9; case 9: return 7; // ule <-> uge
    default: return -1;
    }
}

// Given that `eff_p(A, B)` is known TRUE, return 1 if `q_p(A, B)` is guaranteed TRUE,
// 0 if guaranteed FALSE, or -1 if unknown.
static int dom_icmp_implies(int64_t eff_p, int64_t q_p) {
    if (eff_p == q_p) return 1;
    if (eff_p == dom_icmp_inv(q_p)) return 0;
    if (eff_p == 0) { // A == B
        if (q_p == 3 || q_p == 5 || q_p == 7 || q_p == 9) return 1;
        return 0;
    }
    if (eff_p == 2) { // A <s B
        if (q_p == 1 || q_p == 3) return 1;
        if (q_p == 0 || q_p == 4 || q_p == 5) return 0;
    } else if (eff_p == 4) { // A >s B
        if (q_p == 1 || q_p == 5) return 1;
        if (q_p == 0 || q_p == 2 || q_p == 3) return 0;
    } else if (eff_p == 6) { // A <u B
        if (q_p == 1 || q_p == 7) return 1;
        if (q_p == 0 || q_p == 8 || q_p == 9) return 0;
    } else if (eff_p == 8) { // A >u B
        if (q_p == 1 || q_p == 9) return 1;
        if (q_p == 0 || q_p == 6 || q_p == 7) return 0;
    }
    return -1;
}

static bool dom_get_ic(MLIR_Context *ctx, MLIR_ValueHandle v, int64_t *out, uint32_t *out_w) {
    MLIR_TypeHandle ty = MLIR_GetValueType(ctx, v);
    if (MLIR_GetTypeKind(ctx, ty) != MLIR_TYPE_KIND_INTEGER) return false;
    uint32_t w = MLIR_GetTypeWidth(ctx, ty);
    if (w == 0 || w > 64) return false;
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) return false;
    MLIR_OpType dt = MLIR_GetOpType(ctx, d);
    int64_t val = 0;
    if (dt == OP_TYPE_LLVM_MLIR_ZERO) val = 0;
    else if (dt == OP_TYPE_LLVM_MLIR_CONSTANT) {
        MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, d, MLIR_KEY_VALUE);
        if (va == MLIR_INVALID_HANDLE) return false;
        val = MLIR_GetAttributeInteger(ctx, va);
    } else return false;
    if (w < 64) val = (int64_t)((uint64_t)val & ((1ull << w) - 1ull));
    if (out) *out = val;
    if (out_w) *out_w = w;
    return true;
}

static int dom_eval_const_icmp(int64_t p, int64_t a, int64_t b, uint32_t w) {
    uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
    if (w < 64) { uint64_t m = (1ull << w) - 1ull; ua &= m; ub &= m; }
    int64_t sa = (w < 64 && (ua & (1ull << (w - 1)))) ? (int64_t)(ua | (~0ull << w)) : (int64_t)ua;
    int64_t sb = (w < 64 && (ub & (1ull << (w - 1)))) ? (int64_t)(ub | (~0ull << w)) : (int64_t)ub;
    switch (p) {
    case 0: return ua == ub ? 1 : 0;
    case 1: return ua != ub ? 1 : 0;
    case 2: return sa <  sb ? 1 : 0;
    case 3: return sa <= sb ? 1 : 0;
    case 4: return sa >  sb ? 1 : 0;
    case 5: return sa >= sb ? 1 : 0;
    case 6: return ua <  ub ? 1 : 0;
    case 7: return ua <= ub ? 1 : 0;
    case 8: return ua >  ub ? 1 : 0;
    case 9: return ua >= ub ? 1 : 0;
    default: return -1;
    }
}

// Dominated-edge `icmp` propagation along single-predecessor chains (depth <= 8).
// Eliminates redundant checks proved by dominating `cond_br(icmp ...)` guards
// (e.g. duplicate tag checks in luaV_execute, duplicate bounds checks in lua_geti,
// and redundant `cbz` after `cbnz` in SQLite vdbeSorterCompareInt).
static bool dom_edge_icmp_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return false;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 2) return false;

    size_t hcap = 16;
    while (hcap < nb * 2) hcap <<= 1;
    size_t hmask = hcap - 1;
    uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
    int32_t   *hv = (int32_t *)malloc(hcap * sizeof(int32_t));
    uint32_t  *pc = (uint32_t *)calloc(nb, sizeof(uint32_t));
    int32_t   *pblk = (int32_t *)malloc(nb * sizeof(int32_t));
    int8_t    *parm = (int8_t *)malloc(nb * sizeof(int8_t)); // 0=true, 1=false, 2=uncond
    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    if (!hk || !hv || !pc || !pblk || !parm || !blks) {
        free(hk); free(hv); free(pc); free(pblk); free(parm); free(blks);
        return false;
    }
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        blks[b] = bk;
        pblk[b] = -1;
        parm[b] = -1;
        uintptr_t k = (uintptr_t)bk;
        size_t s = (k * 1099511628211ull) & hmask;
        while (hk[s]) s = (s + 1) & hmask;
        hk[s] = k; hv[s] = (int32_t)b;
    }
    pc[0] = 1; // entry has external pred
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        MLIR_OpType tt = MLIR_GetOpType(ctx, term);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
            size_t s = (sk * 1099511628211ull) & hmask;
            while (hk[s]) {
                if (hk[s] == sk) {
                    int32_t tb = hv[s];
                    pc[tb]++;
                    pblk[tb] = (int32_t)b;
                    if (tt == OP_TYPE_LLVM_COND_BR && ns == 2) parm[tb] = (int8_t)si;
                    else if (tt == OP_TYPE_LLVM_BR && ns == 1) parm[tb] = 2;
                    else parm[tb] = -1;
                    break;
                }
                s = (s + 1) & hmask;
            }
        }
    }

    bool changed = false;
    MLIR_TypeHandle i1_ty = MLIR_INVALID_HANDLE;
    for (size_t b = 1; b < nb; b++) {
        if (pc[b] != 1u || pblk[b] < 0) continue;
        MLIR_BlockHandle bk = blks[b];
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_ICMP) continue;
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
            if (pa == MLIR_INVALID_HANDLE) continue;
            int64_t qp = MLIR_GetAttributeInteger(ctx, pa);
            MLIR_ValueHandle ql = MLIR_GetOpOperand(ctx, op, 0);
            MLIR_ValueHandle qr = MLIR_GetOpOperand(ctx, op, 1);

            int folded = -1;
            int32_t cur = (int32_t)b;
            for (int depth = 0; depth < 8 && cur > 0 && pc[cur] == 1u && pblk[cur] >= 0 && folded < 0; depth++) {
                int32_t pb = pblk[cur];
                int8_t arm = parm[cur];
                // Unwrap 1-pred block argument on ql/qr when stepping from cur to pb.
                MLIR_BlockHandle cbk = blks[cur];
                size_t cna = MLIR_GetBlockNumArgs(ctx, cbk);
                if (cna > 0 && (arm == 0 || arm == 1 || arm == 2)) {
                    MLIR_OpHandle pterm0 = MLIR_GetBlockOp(ctx, blks[pb], MLIR_GetBlockNumOps(ctx, blks[pb]) - 1);
                    size_t psi = (arm == 2) ? 0u : (size_t)arm;
                    if (MLIR_GetOpNumSuccessorOperands(ctx, pterm0, psi) == cna) {
                        for (size_t a = 0; a < cna; a++) {
                            MLIR_ValueHandle ba = MLIR_GetBlockArg(ctx, cbk, a);
                            if (ql == ba) ql = MLIR_GetOpSuccessorOperand(ctx, pterm0, psi, a);
                            if (qr == ba) qr = MLIR_GetOpSuccessorOperand(ctx, pterm0, psi, a);
                        }
                    }
                }
                if (arm == 0 || arm == 1) {
                    size_t pno = MLIR_GetBlockNumOps(ctx, blks[pb]);
                    if (pno > 0) {
                        MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, blks[pb], pno - 1);
                        if (MLIR_GetOpType(ctx, pterm) == OP_TYPE_LLVM_COND_BR) {
                            MLIR_ValueHandle pcond = MLIR_GetOpOperand(ctx, pterm, 0);
                            MLIR_OpHandle pd = MLIR_GetValueDefiningOp(ctx, pcond);
                            if (pd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, pd) == OP_TYPE_LLVM_ICMP) {
                                MLIR_AttributeHandle ppa = MLIR_GetOpAttr(ctx, pd, MLIR_KEY_PREDICATE);
                                if (ppa != MLIR_INVALID_HANDLE) {
                                    int64_t pp = MLIR_GetAttributeInteger(ctx, ppa);
                                    int64_t eff_p = (arm == 0) ? pp : dom_icmp_inv(pp);
                                    MLIR_ValueHandle pl = MLIR_GetOpOperand(ctx, pd, 0);
                                    MLIR_ValueHandle pr = MLIR_GetOpOperand(ctx, pd, 1);
                                    if (eff_p >= 0) {
                                        if (ql == pl && qr == pr) {
                                            folded = dom_icmp_implies(eff_p, qp);
                                        } else if (ql == pr && qr == pl) {
                                            int64_t sp = dom_icmp_swap(qp);
                                            if (sp >= 0) folded = dom_icmp_implies(eff_p, sp);
                                        } else if (ql == pl) {
                                            int64_t c1 = 0, c2 = 0; uint32_t w1 = 0, w2 = 0;
                                            if (dom_get_ic(ctx, pr, &c1, &w1) && dom_get_ic(ctx, qr, &c2, &w2) && w1 == w2) {
                                                if (eff_p == 0) {
                                                    folded = dom_eval_const_icmp(qp, c1, c2, w1);
                                                } else if (eff_p == 1 && c1 == c2) {
                                                    if (qp == 0) folded = 0;
                                                    else if (qp == 1) folded = 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                cur = pb;
            }
            if (folded >= 0) {
                if (i1_ty == MLIR_INVALID_HANDLE) i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
                MLIR_NamedAttr ca = MLIR_Named(MLIR_KEY_VALUE, MLIR_CreateAttributeInteger(ctx, (int64_t)folded, i1_ty));
                MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                csp.type = OP_TYPE_LLVM_MLIR_CONSTANT;
                csp.result_types = &i1_ty; csp.n_results = 1;
                csp.attrs = &ca; csp.n_attrs = 1;
                MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
                MLIR_InsertBlockOpAtIndex(ctx, bk, cop, i);
                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, op, 0), MLIR_GetOpResult(ctx, cop, 0));
                MLIR_EraseOp(ctx, op);
                changed = true;
            }
        }
    }
    free(hk); free(hv); free(pc); free(pblk); free(parm); free(blks);
    return changed;
}

// Erase stores to entry-block stack allocas in blocks that lie completely outside
// the forward and backward reachability cone of every non-store use of that alloca
// (e.g. `bCached = 0` in a specialized fast loop after unswitching eliminates the
// cold tie-breaker call, leaving `&bCached` only used on the disjoint fallback branch).
static void elim_dead_branch_alloca_stores(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 128) return;
    MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
    MLIR_ValueHandle allocas[16];
    size_t n_al = 0;
    size_t e0n = MLIR_GetBlockNumOps(ctx, e0);
    for (size_t i = 0; i < e0n && n_al < 16; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, e0, i);
        if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_ALLOCA && MLIR_GetOpNumResults(ctx, op) == 1)
            allocas[n_al++] = MLIR_GetOpResult(ctx, op, 0);
    }
    if (n_al == 0) return;

    MLIR_BlockHandle blks[128];
    for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);

    // Precompute block-to-index adjacency (each block has <= 2 normal succs; fallback to scan).
    bool has_switch = false;
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        if (MLIR_GetOpNumSuccessors(ctx, term) > 8) { has_switch = true; break; }
    }
    if (has_switch) return;

    uint8_t succ_cnt[128];
    uint8_t succ_idx[128 * 8];
    for (size_t b = 0; b < nb; b++) {
        succ_cnt[b] = 0;
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t s = 0; s < ns; s++) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, term, s);
            for (size_t k = 0; k < nb; k++) {
                if (blks[k] == sb) { succ_idx[b * 8 + succ_cnt[b]++] = (uint8_t)k; break; }
            }
        }
    }

    for (size_t ai = 0; ai < n_al; ai++) {
        MLIR_ValueHandle av = allocas[ai];
        bool has_esc[128];
        bool has_st[128];
        memset(has_esc, 0, nb);
        memset(has_st, 0, nb);
        bool any_st = false;
        for (size_t b = 0; b < nb; b++) {
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t oi = 0; oi < no; oi++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                size_t nop = MLIR_GetOpNumOperands(ctx, op);
                if (ot == OP_TYPE_LLVM_STORE && nop == 2 &&
                    MLIR_GetOpNumAttributes(ctx, op) == 0 &&
                    MLIR_GetOpOperand(ctx, op, 1) == av &&
                    MLIR_GetOpOperand(ctx, op, 0) != av) {
                    has_st[b] = true;
                    any_st = true;
                    continue;
                }
                for (size_t k = 0; k < nop; k++) {
                    if (MLIR_GetOpOperand(ctx, op, k) == av) { has_esc[b] = true; break; }
                }
                if (!has_esc[b] && oi + 1 == no) {
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t s = 0; s < ns && !has_esc[b]; s++) {
                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                        for (size_t k = 0; k < nso; k++)
                            if (MLIR_GetOpSuccessorOperand(ctx, op, s, k) == av) { has_esc[b] = true; break; }
                    }
                }
            }
        }
        if (!any_st) continue;

        // Forward BFS from `has_esc` (`reached_from_esc`) and backward BFS (`can_reach_esc`).
        bool fwd[128], bwd[128];
        memset(fwd, 0, nb);
        memset(bwd, 0, nb);
        uint8_t q[128];
        size_t qh = 0, qt = 0;
        for (size_t b = 0; b < nb; b++) if (has_esc[b]) { fwd[b] = true; q[qt++] = (uint8_t)b; }
        while (qh < qt) {
            size_t u = q[qh++];
            for (size_t s = 0; s < succ_cnt[u]; s++) {
                size_t v = succ_idx[u * 8 + s];
                if (!fwd[v]) { fwd[v] = true; q[qt++] = (uint8_t)v; }
            }
        }
        qh = 0; qt = 0;
        for (size_t b = 0; b < nb; b++) if (has_esc[b]) { bwd[b] = true; q[qt++] = (uint8_t)b; }
        while (qh < qt) {
            size_t v = q[qh++];
            for (size_t u = 0; u < nb; u++) {
                if (bwd[u]) continue;
                for (size_t s = 0; s < succ_cnt[u]; s++) {
                    if (succ_idx[u * 8 + s] == v) { bwd[u] = true; q[qt++] = (uint8_t)u; break; }
                }
            }
        }

        for (size_t b = 0; b < nb; b++) {
            if (!has_st[b] || fwd[b] || bwd[b]) continue;
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            for (size_t oi = 0; oi < no; ) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_STORE &&
                    MLIR_GetOpNumOperands(ctx, op) == 2 &&
                    MLIR_GetOpNumAttributes(ctx, op) == 0 &&
                    MLIR_GetOpOperand(ctx, op, 1) == av &&
                    MLIR_GetOpOperand(ctx, op, 0) != av) {
                    MLIR_EraseOp(ctx, op);
                    no = MLIR_GetBlockNumOps(ctx, blks[b]);
                    continue;
                }
                oi++;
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
        dom_edge_icmp_func(ctx, fn);
        if_convert_func(ctx, fn, false);
        unwrap_bool_selects_func(ctx, fn);
        simplify_cfg_func(ctx, fn);
        if (dom_edge_icmp_func(ctx, fn))
            simplify_cfg_func(ctx, fn);
        if_convert_func(ctx, fn, true);
        unwrap_bool_selects_func(ctx, fn);
        simplify_cfg_func(ctx, fn);
        elim_dead_branch_alloca_stores(ctx, fn);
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
    if (out) *out = val;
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
                            MLIR_EraseOp(ctx, op);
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
                        MLIR_EraseOp(ctx, op);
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
                            MLIR_EraseOp(ctx, op);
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
                        MLIR_EraseOp(ctx, op);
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
                            MLIR_EraseOp(ctx, op);
                            changed = true;
                            continue;
                        }
                    }
                    i++; continue;
                }

                // Zero-offset `llvm.getelementptr base, 0, ...` -> `base`.
                if (ot == OP_TYPE_LLVM_GEP && MLIR_GetOpNumOperands(ctx, op) >= 1 &&
                    MLIR_GetOpNumResults(ctx, op) == 1) {
                    MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, op, MLIR_KEY_RAW_CONSTANT_INDICES);
                    if (ria != MLIR_INVALID_HANDLE) {
                        size_t dsz = MLIR_GetAttributeDenseSize(ctx, ria);
                        if (dsz > 0 && dsz <= 64) {
                            int32_t cidx[64];
                            size_t n_idx = MLIR_GetAttributeDenseI32(ctx, ria, cidx, 64);
                            size_t op_i = 1;
                            size_t n_ops = MLIR_GetOpNumOperands(ctx, op);
                            bool all_zero = (n_idx == dsz);
                            for (size_t k = 0; k < n_idx && all_zero; k++) {
                                if (cidx[k] == (int32_t)0x80000000) {
                                    int64_t cv = 0;
                                    if (op_i >= n_ops ||
                                        !cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, op, op_i++), &cv, NULL) ||
                                        cv != 0)
                                        all_zero = false;
                                } else if (cidx[k] != 0) {
                                    all_zero = false;
                                }
                            }
                            if (all_zero) {
                                MLIR_ValueHandle base = MLIR_GetOpOperand(ctx, op, 0);
                                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                                if (MLIR_GetValueType(ctx, res) == MLIR_GetValueType(ctx, base)) {
                                    MLIR_ReplaceAllUsesOfValue(ctx, res, base);
                                    MLIR_EraseOp(ctx, op);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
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
                        MLIR_EraseOp(ctx, op);
                        changed = true; continue;
                    }
                    if (cf_get_int_const(ctx, vc, &cc, NULL)) {
                        MLIR_ReplaceAllUsesOfValue(ctx, res, cc != 0 ? vt : vf);
                        MLIR_EraseOp(ctx, op);
                        changed = true; continue;
                    }
                    // Fold `select(c: i1, 1, 0)` -> `zext(c)` so bool-to-int selects
                    // emit a single `cset` or fuse directly into `cond_br` without `csel`.
                    if (rk == MLIR_TYPE_KIND_INTEGER && MLIR_GetTypeWidth(ctx, rty) > 1) {
                        int64_t tc = 0, fc = 0;
                        MLIR_TypeHandle cty = MLIR_GetValueType(ctx, vc);
                        if (MLIR_GetTypeKind(ctx, cty) == MLIR_TYPE_KIND_INTEGER &&
                            MLIR_GetTypeWidth(ctx, cty) == 1 &&
                            cf_get_int_const(ctx, vt, &tc, NULL) && tc == 1 &&
                            cf_get_int_const(ctx, vf, &fc, NULL) && fc == 0) {
                            MLIR_OpSpec zsp; memset(&zsp, 0, sizeof(zsp));
                            zsp.type = OP_TYPE_LLVM_ZEXT;
                            zsp.operands = &vc; zsp.n_operands = 1;
                            zsp.result_types = &rty; zsp.n_results = 1;
                            MLIR_OpHandle zop = MLIR_CreateOpFromSpec(ctx, &zsp);
                            MLIR_InsertBlockOpAtIndex(ctx, bk, zop, i);
                            MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, zop, 0));
                            MLIR_EraseOp(ctx, op);
                            changed = true; continue;
                        }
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
                                MLIR_EraseOp(ctx, op);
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
                        MLIR_EraseOp(ctx, op);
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
                            MLIR_EraseOp(ctx, op);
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
                    } else if (ot == OP_TYPE_LLVM_MUL && rw > 0 && rw <= 64 &&
                               ((k1 && cf_sext(c1, rw) == -1) || (k0 && cf_sext(c0, rw) == -1))) {
                        MLIR_ValueHandle neg_x = (k1 && cf_sext(c1, rw) == -1) ? a0 : a1;
                        MLIR_ValueHandle zv = cf_make_int_const(ctx, bk, i, rty, 0);
                        i++;
                        MLIR_ValueHandle sops[2] = { zv, neg_x };
                        MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                        ssp.type = OP_TYPE_LLVM_SUB;
                        ssp.operands = sops; ssp.n_operands = 2;
                        ssp.result_types = &rty; ssp.n_results = 1;
                        MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                        MLIR_InsertBlockOpAtIndex(ctx, bk, sop, i);
                        i++;
                        MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, sop, 0));
                        MLIR_EraseOp(ctx, op);
                        changed = true; continue;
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

                    // Reassociate nested add/sub with constant RHS:
                    //   (x +- C1) +- C2 -> x + (d)  or  x - (-d)  or  x (if d == 0).
                    if ((ot == OP_TYPE_LLVM_ADD || ot == OP_TYPE_LLVM_SUB) &&
                        !k0 && k1 && !repl && !repl_zero && rw > 0 && rw <= 64) {
                        MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, a0);
                        if (d0 != MLIR_INVALID_HANDLE && MLIR_GetOpNumOperands(ctx, d0) == 2) {
                            MLIR_OpType dt0 = MLIR_GetOpType(ctx, d0);
                            if (dt0 == OP_TYPE_LLVM_ADD || dt0 == OP_TYPE_LLVM_SUB) {
                                int64_t ic = 0;
                                MLIR_ValueHandle x = MLIR_GetOpOperand(ctx, d0, 0);
                                if (cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d0, 1), &ic, NULL) &&
                                    !cf_get_int_const(ctx, x, NULL, NULL)) {
                                    uint64_t u_in = (uint64_t)cf_mask(ic, rw);
                                    uint64_t u_ou = (uint64_t)cf_mask(c1, rw);
                                    uint64_t s_in = (dt0 == OP_TYPE_LLVM_ADD) ? u_in : (uint64_t)0 - u_in;
                                    uint64_t s_ou = (ot  == OP_TYPE_LLVM_ADD) ? u_ou : (uint64_t)0 - u_ou;
                                    uint64_t net = (uint64_t)cf_mask((int64_t)(s_in + s_ou), rw);
                                    if (net == 0) {
                                        repl = x;
                                    } else {
                                        int64_t snet = cf_sext((int64_t)net, rw);
                                        MLIR_OpType new_ot = (snet < 0) ? OP_TYPE_LLVM_SUB : OP_TYPE_LLVM_ADD;
                                        int64_t new_c = (snet < 0) ? cf_mask((int64_t)((uint64_t)0 - net), rw) : (int64_t)net;
                                        MLIR_ValueHandle nc = cf_make_int_const(ctx, bk, i, rty, new_c);
                                        MLIR_ValueHandle nops[2] = { x, nc };
                                        MLIR_OpSpec nsp; memset(&nsp, 0, sizeof(nsp));
                                        nsp.type = new_ot;
                                        nsp.operands = nops; nsp.n_operands = 2;
                                        nsp.result_types = &rty; nsp.n_results = 1;
                                        MLIR_OpHandle nop = MLIR_CreateOpFromSpec(ctx, &nsp);
                                        MLIR_InsertBlockOpAtIndex(ctx, bk, nop, i + 1);
                                        MLIR_ReplaceAllUsesOfValue(ctx, res, MLIR_GetOpResult(ctx, nop, 0));
                                        MLIR_EraseOp(ctx, op);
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
                                    MLIR_EraseOp(ctx, found_div);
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
                                MLIR_EraseOp(ctx, op);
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
                                MLIR_EraseOp(ctx, op);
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
                                    MLIR_EraseOp(ctx, op);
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
                                    MLIR_EraseOp(ctx, op);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }

                    if (repl_zero) {
                        MLIR_ValueHandle nv = cf_make_int_const(ctx, bk, i, rty, 0);
                        MLIR_ReplaceAllUsesOfValue(ctx, res, nv);
                        MLIR_EraseOp(ctx, op);
                        changed = true; continue;
                    }
                    if (repl != MLIR_INVALID_HANDLE) {
                        MLIR_ReplaceAllUsesOfValue(ctx, res, repl);
                        MLIR_EraseOp(ctx, op);
                        changed = true; continue;
                    }
                }
                i++;
            }
        }
        if (!changed) break;
    }
    // Same-block div+rem fusion: when a block computes both `r = urem(a, b)` and
    // `q = udiv(a, b)` (or `srem` + `sdiv`) with the same `(a, b)`, reuse `q` via
    // `r = a - q * b` (fused into a single `msub` on AArch64), saving a full hardware divide.
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        for (size_t i = 0; i < MLIR_GetBlockNumOps(ctx, bk); i++) {
            MLIR_OpHandle rop = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType rot = MLIR_GetOpType(ctx, rop);
            if ((rot != OP_TYPE_LLVM_UREM && rot != OP_TYPE_LLVM_SREM) ||
                MLIR_GetOpNumOperands(ctx, rop) != 2 || MLIR_GetOpNumResults(ctx, rop) != 1)
                continue;
            MLIR_ValueHandle a = MLIR_GetOpOperand(ctx, rop, 0);
            MLIR_ValueHandle d = MLIR_GetOpOperand(ctx, rop, 1);
            int64_t dc = 0;
            if (cf_get_int_const(ctx, d, &dc, NULL)) continue;
            MLIR_OpType qwant = (rot == OP_TYPE_LLVM_UREM) ? OP_TYPE_LLVM_UDIV : OP_TYPE_LLVM_SDIV;
            MLIR_ValueHandle rres = MLIR_GetOpResult(ctx, rop, 0);
            MLIR_TypeHandle rty = MLIR_GetValueType(ctx, rres);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            size_t qi = no;
            for (size_t j = 0; j < no; j++) {
                MLIR_OpHandle cand = MLIR_GetBlockOp(ctx, bk, j);
                if (MLIR_GetOpType(ctx, cand) == qwant &&
                    MLIR_GetOpNumOperands(ctx, cand) == 2 &&
                    MLIR_GetOpNumResults(ctx, cand) == 1 &&
                    MLIR_GetOpOperand(ctx, cand, 0) == a &&
                    MLIR_GetOpOperand(ctx, cand, 1) == d &&
                    MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, cand, 0)) == rty) {
                    qi = j;
                    break;
                }
            }
            if (qi >= no) continue;
            MLIR_OpHandle qop = MLIR_GetBlockOp(ctx, bk, qi);
            MLIR_ValueHandle qv = MLIR_GetOpResult(ctx, qop, 0);
            if (qi > i) {
                // `rop` (`urem`/`srem`) already executes on `(a, d)` at index `i`, so computing
                // `q = udiv/sdiv(a, d)` at index `i` has identical trapping semantics and dominates `qi`.
                MLIR_ValueHandle qops[2] = { a, d };
                MLIR_OpSpec qsp; memset(&qsp, 0, sizeof(qsp));
                qsp.type = qwant;
                qsp.operands = qops; qsp.n_operands = 2;
                qsp.result_types = &rty; qsp.n_results = 1;
                MLIR_OpHandle nq = MLIR_CreateOpFromSpec(ctx, &qsp);
                MLIR_InsertBlockOpAtIndex(ctx, bk, nq, i);
                MLIR_ValueHandle nqv = MLIR_GetOpResult(ctx, nq, 0);
                MLIR_ReplaceAllUsesOfValue(ctx, qv, nqv);
                MLIR_EraseOp(ctx, qop);
                qv = nqv;
                i++;
            }
            MLIR_ValueHandle mops[2] = { qv, d };
            MLIR_OpSpec msp; memset(&msp, 0, sizeof(msp));
            msp.type = OP_TYPE_LLVM_MUL;
            msp.operands = mops; msp.n_operands = 2;
            msp.result_types = &rty; msp.n_results = 1;
            MLIR_OpHandle mop = MLIR_CreateOpFromSpec(ctx, &msp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, mop, i);
            i++;
            MLIR_ValueHandle sops[2] = { a, MLIR_GetOpResult(ctx, mop, 0) };
            MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
            ssp.type = OP_TYPE_LLVM_SUB;
            ssp.operands = sops; ssp.n_operands = 2;
            ssp.result_types = &rty; ssp.n_results = 1;
            MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
            MLIR_InsertBlockOpAtIndex(ctx, bk, sop, i);
            MLIR_ReplaceAllUsesOfValue(ctx, rres, MLIR_GetOpResult(ctx, sop, 0));
            MLIR_EraseOp(ctx, rop);
        }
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
                    MLIR_EraseOp(ctx, pterm);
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
                            MLIR_EraseOp(ctx, pterm);
                        }
                    }
                }
            }
        }
    }
}

// Phi-condition jump threading (O(nb), works for any function size including
// luaV_execute / sqlite3VdbeExec):
// If block `J(%a0..%an)` has only optional constants + optional single `icmp` on
// `%ak` + `cond_br %cond, ^T(t_sops), ^F(f_sops)`, then any predecessor `P` ending
// in `br ^J(p_sops)` with constant `p_sops[k]` bypasses `J` directly to `^T` or `^F`.
typedef struct {
    bool valid;
    uint8_t arg_k;
    uint8_t has_icmp;
    int8_t pred;
    uint32_t width;
    int64_t rhs_c;
    MLIR_BlockHandle succ[2];
    MLIR_OpHandle term;
    MLIR_ValueHandle dead_zext;
} ConstCondJoinInfo;

static bool ccj_eval(const ConstCondJoinInfo *ji, int64_t cp) {
    if (!ji->has_icmp) return cp != 0;
    uint32_t w = ji->width ? ji->width : 32u;
    int64_t s0 = cf_sext(cp, w), s1 = cf_sext(ji->rhs_c, w);
    uint64_t u0 = (uint64_t)cf_mask(cp, w), u1 = (uint64_t)cf_mask(ji->rhs_c, w);
    switch (ji->pred) {
    case 0: return u0 == u1;
    case 1: return u0 != u1;
    case 2: return s0 <  s1;
    case 3: return s0 <= s1;
    case 4: return s0 >  s1;
    case 5: return s0 >= s1;
    case 6: return u0 <  u1;
    case 7: return u0 <= u1;
    case 8: return u0 >  u1;
    case 9: return u0 >= u1;
    default: return false;
    }
}

static void thread_const_cond_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3) return;
    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    ConstCondJoinInfo *info = (ConstCondJoinInfo *)calloc(nb, sizeof(ConstCondJoinInfo));
    for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);

    // Open-addressing map BlockHandle -> index for O(1) lookup.
    size_t cap = 16; while (cap < nb * 2u) cap *= 2u;
    MLIR_BlockHandle *bk_k = (MLIR_BlockHandle *)calloc(cap, sizeof(MLIR_BlockHandle));
    uint32_t *bk_v = (uint32_t *)malloc(cap * sizeof(uint32_t));
    for (size_t b = 0; b < nb; b++) {
        size_t h = ((size_t)blks[b] * 2654435761u) & (cap - 1u);
        while (bk_k[h] != MLIR_INVALID_HANDLE) h = (h + 1u) & (cap - 1u);
        bk_k[h] = blks[b]; bk_v[h] = (uint32_t)b;
    }

    size_t n_valid = 0;
    for (size_t b = 1; b < nb; b++) {
        MLIR_BlockHandle J = blks[b];
        size_t jna = MLIR_GetBlockNumArgs(ctx, J);
        if (jna == 0 || jna > 8) continue;
        size_t jno = MLIR_GetBlockNumOps(ctx, J);
        if (jno == 0 || jno > 16) continue;
        MLIR_OpHandle jterm = MLIR_GetBlockOp(ctx, J, jno - 1);
        if (MLIR_GetOpType(ctx, jterm) != OP_TYPE_LLVM_COND_BR) continue;
        MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, jterm, 0);
        MLIR_OpHandle icmp = MLIR_INVALID_HANDLE;
        MLIR_ValueHandle dead_zext = MLIR_INVALID_HANDLE;
        bool ok = true;
        for (size_t i = 0; i + 1 < jno; i++) {
            MLIR_OpHandle o = MLIR_GetBlockOp(ctx, J, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, o);
            if (ot == OP_TYPE_LLVM_MLIR_CONSTANT || ot == OP_TYPE_LLVM_MLIR_ZERO) continue;
            if (ot == OP_TYPE_LLVM_ICMP && icmp == MLIR_INVALID_HANDLE &&
                MLIR_GetOpNumResults(ctx, o) == 1 && MLIR_GetOpResult(ctx, o, 0) == cond) {
                icmp = o;
                continue;
            }
            // Allow a single dead `zext(cond)` left behind by `unwrap_bool_selects_func`
            // before final DCE (disqualified below if used outside `J`).
            if (ot == OP_TYPE_LLVM_ZEXT && dead_zext == MLIR_INVALID_HANDLE &&
                MLIR_GetOpNumOperands(ctx, o) == 1 && MLIR_GetOpNumResults(ctx, o) == 1 &&
                MLIR_GetOpOperand(ctx, o, 0) == cond) {
                dead_zext = MLIR_GetOpResult(ctx, o, 0);
                continue;
            }
            ok = false; break;
        }
        if (!ok) continue;

        int arg_k = -1;
        ConstCondJoinInfo ji;
        memset(&ji, 0, sizeof(ji));
        if (icmp == MLIR_INVALID_HANDLE) {
            for (size_t a = 0; a < jna; a++)
                if (MLIR_GetBlockArg(ctx, J, a) == cond) { arg_k = (int)a; break; }
            if (arg_k < 0) continue;
            ji.has_icmp = 0;
        } else {
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp, MLIR_KEY_PREDICATE);
            int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
            if (pred < 0 || pred > 9) continue;
            MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, icmp, 0);
            MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, icmp, 1);
            int64_t kc = 0; uint32_t kw = 0;
            MLIR_ValueHandle av = MLIR_INVALID_HANDLE;
            if (cf_get_int_const(ctx, a1, &kc, &kw)) {
                av = a0;
            } else if (cf_get_int_const(ctx, a0, &kc, &kw)) {
                static const int64_t swap_p[10] = { 0, 1, 4, 5, 2, 3, 8, 9, 6, 7 };
                pred = swap_p[pred];
                av = a1;
            } else {
                continue;
            }
            for (size_t a = 0; a < jna; a++)
                if (MLIR_GetBlockArg(ctx, J, a) == av) { arg_k = (int)a; break; }
            if (arg_k < 0) continue;
            ji.has_icmp = 1;
            ji.pred = (int8_t)pred;
            ji.width = kw;
            ji.rhs_c = kc;
        }
        // Check successor operands: must be J_arg, integer constant, or defined outside J.
        for (size_t arm = 0; arm < 2 && ok; arm++) {
            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, jterm, arm);
            if (nso > 32) { ok = false; break; }
            for (size_t q = 0; q < nso && ok; q++) {
                MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, jterm, arm, q);
                MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, sv);
                if (def != MLIR_INVALID_HANDLE &&
                    MLIR_GetOpParentBlock(ctx, def) == J &&
                    !cf_get_int_const(ctx, sv, NULL, NULL)) {
                    ok = false;
                }
            }
        }
        if (!ok) continue;
        ji.valid = true;
        ji.arg_k = (uint8_t)arg_k;
        ji.succ[0] = MLIR_GetOpSuccessor(ctx, jterm, 0);
        ji.succ[1] = MLIR_GetOpSuccessor(ctx, jterm, 1);
        ji.term = jterm;
        ji.dead_zext = dead_zext;
        info[b] = ji;
        n_valid++;
    }

    if (n_valid > 0) {
        // SSA dominance safety: disqualify any candidate J if any of its block args
        // (or its local icmp/zext results) is used in any block B != J.
        size_t n_jvals = 0;
        for (size_t b = 1; b < nb; b++) {
            if (!info[b].valid) continue;
            n_jvals += MLIR_GetBlockNumArgs(ctx, blks[b]) + 2u;
        }
        size_t vcap = 16; while (vcap < n_jvals * 2u) vcap *= 2u;
        MLIR_ValueHandle *vk = (MLIR_ValueHandle *)calloc(vcap, sizeof(MLIR_ValueHandle));
        uint32_t *vb = (uint32_t *)malloc(vcap * sizeof(uint32_t));
        for (size_t b = 1; b < nb; b++) {
            if (!info[b].valid) continue;
            MLIR_BlockHandle J = blks[b];
            size_t jna = MLIR_GetBlockNumArgs(ctx, J);
            for (size_t a = 0; a < jna; a++) {
                MLIR_ValueHandle av = MLIR_GetBlockArg(ctx, J, a);
                size_t h = ((size_t)av * 2654435761u) & (vcap - 1u);
                while (vk[h] != MLIR_INVALID_HANDLE) h = (h + 1u) & (vcap - 1u);
                vk[h] = av; vb[h] = (uint32_t)b;
            }
            if (info[b].has_icmp) {
                MLIR_ValueHandle cv = MLIR_GetOpOperand(ctx, info[b].term, 0);
                size_t h = ((size_t)cv * 2654435761u) & (vcap - 1u);
                while (vk[h] != MLIR_INVALID_HANDLE && vk[h] != cv) h = (h + 1u) & (vcap - 1u);
                if (vk[h] == MLIR_INVALID_HANDLE) { vk[h] = cv; vb[h] = (uint32_t)b; }
            }
            if (info[b].dead_zext != MLIR_INVALID_HANDLE) {
                MLIR_ValueHandle zv = info[b].dead_zext;
                size_t h = ((size_t)zv * 2654435761u) & (vcap - 1u);
                while (vk[h] != MLIR_INVALID_HANDLE && vk[h] != zv) h = (h + 1u) & (vcap - 1u);
                if (vk[h] == MLIR_INVALID_HANDLE) { vk[h] = zv; vb[h] = (uint32_t)b; }
            }
        }
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle B = blks[b];
            size_t bno = MLIR_GetBlockNumOps(ctx, B);
            for (size_t i = 0; i < bno; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, B, i);
                size_t nop = MLIR_GetOpNumOperands(ctx, op);
                for (size_t k = 0; k < nop; k++) {
                    MLIR_ValueHandle v = MLIR_GetOpOperand(ctx, op, k);
                    size_t h = ((size_t)v * 2654435761u) & (vcap - 1u);
                    while (vk[h] != MLIR_INVALID_HANDLE && vk[h] != v) h = (h + 1u) & (vcap - 1u);
                    if (vk[h] == v && vb[h] != (uint32_t)b) info[vb[h]].valid = false;
                }
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t s = 0; s < ns; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                    for (size_t k = 0; k < nso; k++) {
                        MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(ctx, op, s, k);
                        size_t h = ((size_t)v * 2654435761u) & (vcap - 1u);
                        while (vk[h] != MLIR_INVALID_HANDLE && vk[h] != v) h = (h + 1u) & (vcap - 1u);
                        if (vk[h] == v && vb[h] != (uint32_t)b) info[vb[h]].valid = false;
                    }
                }
            }
        }
        free(vb); free(vk);

        for (int round = 0; round < 2; round++) {
            bool changed = false;
            for (size_t p = 0; p < nb; p++) {
                MLIR_BlockHandle P = blks[p];
                if (p > 0 && MLIR_GetBlockNumPredecessors(ctx, P) == 0) continue;
                size_t pno = MLIR_GetBlockNumOps(ctx, P);
                if (pno == 0) continue;
                MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, P, pno - 1);
                MLIR_OpType ptt = MLIR_GetOpType(ctx, pterm);
                if (ptt == OP_TYPE_LLVM_COND_BR) {
                    // Thread any arm `arm_p` of `cond_br` targeting `J` with constant `arg_k`.
                    bool arm_hit[2] = { false, false };
                    MLIR_BlockHandle new_s[2];
                    MLIR_ValueHandle new_ops[64];
                    size_t new_nso[2] = { 0, 0 };
                    size_t pins = pno - 1;
                    for (size_t ap = 0; ap < 2; ap++) {
                        new_s[ap] = MLIR_GetOpSuccessor(ctx, pterm, ap);
                        new_nso[ap] = MLIR_GetOpNumSuccessorOperands(ctx, pterm, ap);
                        if (new_nso[ap] > 32) { arm_hit[0] = arm_hit[1] = false; break; }
                        for (size_t q = 0; q < new_nso[ap]; q++)
                            new_ops[ap * 32 + q] = MLIR_GetOpSuccessorOperand(ctx, pterm, ap, q);
                        MLIR_BlockHandle J = new_s[ap];
                        if (J == P) continue;
                        size_t h = ((size_t)J * 2654435761u) & (cap - 1u);
                        while (bk_k[h] != MLIR_INVALID_HANDLE && bk_k[h] != J) h = (h + 1u) & (cap - 1u);
                        if (bk_k[h] != J) continue;
                        uint32_t jb = bk_v[h];
                        if (!info[jb].valid) continue;
                        size_t jna = MLIR_GetBlockNumArgs(ctx, J);
                        if (new_nso[ap] != jna) continue;
                        int64_t cp = 0;
                        if (!cf_get_int_const(ctx, new_ops[ap * 32 + info[jb].arg_k], &cp, NULL))
                            continue;
                        size_t arm = ccj_eval(&info[jb], cp) ? 0 : 1;
                        MLIR_BlockHandle dst = info[jb].succ[arm];
                        if (dst == J) continue;
                        size_t dst_nso = MLIR_GetOpNumSuccessorOperands(ctx, info[jb].term, arm);
                        if (dst_nso > 32) continue;
                        MLIR_ValueHandle mapped[32];
                        for (size_t q = 0; q < dst_nso; q++) {
                            MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, info[jb].term, arm, q);
                            bool is_jarg = false;
                            for (size_t a = 0; a < jna; a++) {
                                if (MLIR_GetBlockArg(ctx, J, a) == sv) {
                                    mapped[q] = new_ops[ap * 32 + a];
                                    is_jarg = true;
                                    break;
                                }
                            }
                            if (!is_jarg) {
                                int64_t cv = 0;
                                if (cf_get_int_const(ctx, sv, &cv, NULL))
                                    mapped[q] = cf_make_int_const(ctx, P, pins++, MLIR_GetValueType(ctx, sv), cv);
                                else
                                    mapped[q] = sv;
                            }
                        }
                        new_s[ap] = dst;
                        new_nso[ap] = dst_nso;
                        for (size_t q = 0; q < dst_nso; q++) new_ops[ap * 32 + q] = mapped[q];
                        arm_hit[ap] = true;
                    }
                    if (arm_hit[0] || arm_hit[1]) {
                        MLIR_ValueHandle cb_ops[65];
                        size_t cn = 0;
                        cb_ops[cn++] = MLIR_GetOpOperand(ctx, pterm, 0);
                        for (size_t q = 0; q < new_nso[0]; q++) cb_ops[cn++] = new_ops[q];
                        for (size_t q = 0; q < new_nso[1]; q++) cb_ops[cn++] = new_ops[32 + q];
                        uint32_t scnts[2] = { (uint32_t)new_nso[0], (uint32_t)new_nso[1] };
                        MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                        csp.type = OP_TYPE_LLVM_COND_BR;
                        csp.operands = cb_ops; csp.n_operands = cn;
                        csp.successors = new_s; csp.n_successors = 2;
                        csp.successor_operand_counts = scnts;
                        MLIR_OpHandle ncb = MLIR_CreateOpFromSpec(ctx, &csp);
                        MLIR_InsertBlockOpAtIndex(ctx, P, ncb, pins);
                        MLIR_EraseOp(ctx, pterm);
                        info[p].valid = false;
                        changed = true;
                    }
                    continue;
                }
                if (ptt != OP_TYPE_LLVM_BR) continue;
                MLIR_BlockHandle J = MLIR_GetOpSuccessor(ctx, pterm, 0);
                if (J == P) continue;
                size_t h = ((size_t)J * 2654435761u) & (cap - 1u);
                while (bk_k[h] != MLIR_INVALID_HANDLE && bk_k[h] != J) h = (h + 1u) & (cap - 1u);
                if (bk_k[h] != J) continue;
                uint32_t jb = bk_v[h];
                if (!info[jb].valid) continue;
                size_t jna = MLIR_GetBlockNumArgs(ctx, J);
                if (MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != jna) continue;
                MLIR_ValueHandle arg_v = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, info[jb].arg_k);
                int64_t cp = 0;
                if (!cf_get_int_const(ctx, arg_v, &cp, NULL)) {
                    // Also thread `br J(select(c, K1, K2))` -> `cond_br c, dst1, dst2`
                    // (e.g. `res = (v1 & 0x80) ? -1 : 1; if (res <= 0) ...` -> `tbnz v1, #7`).
                    MLIR_OpHandle sdef = MLIR_GetValueDefiningOp(ctx, arg_v);
                    int64_t c1 = 0, c2 = 0;
                    if (sdef != MLIR_INVALID_HANDLE &&
                        MLIR_GetOpType(ctx, sdef) == OP_TYPE_LLVM_SELECT &&
                        MLIR_GetOpNumOperands(ctx, sdef) == 3 &&
                        MLIR_GetOpNumSuccessorOperands(ctx, info[jb].term, 0) == 0 &&
                        MLIR_GetOpNumSuccessorOperands(ctx, info[jb].term, 1) == 0 &&
                        cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, sdef, 1), &c1, NULL) &&
                        cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, sdef, 2), &c2, NULL)) {
                        size_t a1 = ccj_eval(&info[jb], c1) ? 0 : 1;
                        size_t a2 = ccj_eval(&info[jb], c2) ? 0 : 1;
                        MLIR_BlockHandle d1 = info[jb].succ[a1];
                        MLIR_BlockHandle d2 = info[jb].succ[a2];
                        if (d1 != J && d2 != J) {
                            MLIR_OpHandle nterm;
                            if (d1 == d2) {
                                nterm = opt_create_br(ctx, d1, NULL, 0);
                            } else {
                                MLIR_ValueHandle sc_cond = MLIR_GetOpOperand(ctx, sdef, 0);
                                MLIR_BlockHandle sc_s[2] = { d1, d2 };
                                uint32_t sc_cnt[2] = { 0, 0 };
                                MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                                ssp.type = OP_TYPE_LLVM_COND_BR;
                                ssp.operands = &sc_cond; ssp.n_operands = 1;
                                ssp.successors = sc_s; ssp.n_successors = 2;
                                ssp.successor_operand_counts = sc_cnt;
                                nterm = MLIR_CreateOpFromSpec(ctx, &ssp);
                            }
                            MLIR_InsertBlockOpAtIndex(ctx, P, nterm, pno - 1);
                            MLIR_EraseOp(ctx, pterm);
                            changed = true;
                        }
                    }
                    continue;
                }
                size_t arm = ccj_eval(&info[jb], cp) ? 0 : 1;
                MLIR_BlockHandle dst = info[jb].succ[arm];
                if (dst == J) continue;
                size_t dst_nso = MLIR_GetOpNumSuccessorOperands(ctx, info[jb].term, arm);
                MLIR_ValueHandle mapped[32];
                size_t pins = pno - 1;
                size_t jno = MLIR_GetBlockNumOps(ctx, J);
                for (size_t q = 0; q < dst_nso; q++) {
                    MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, info[jb].term, arm, q);
                    bool is_jarg = false;
                    for (size_t a = 0; a < jna; a++) {
                        if (MLIR_GetBlockArg(ctx, J, a) == sv) {
                            mapped[q] = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, a);
                            is_jarg = true;
                            break;
                        }
                    }
                    if (!is_jarg) {
                        int64_t cv = 0;
                        if (cf_get_int_const(ctx, sv, &cv, NULL))
                            mapped[q] = cf_make_int_const(ctx, P, pins++, MLIR_GetValueType(ctx, sv), cv);
                        else
                            mapped[q] = sv;
                    }
                }
                uint32_t nso32 = (uint32_t)dst_nso;
                MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                bsp.type = OP_TYPE_LLVM_BR;
                bsp.operands = dst_nso ? mapped : NULL;
                bsp.n_operands = dst_nso;
                bsp.successors = &dst;
                bsp.n_successors = 1;
                bsp.successor_operand_counts = &nso32;
                MLIR_OpHandle nbr = MLIR_CreateOpFromSpec(ctx, &bsp);
                MLIR_InsertBlockOpAtIndex(ctx, P, nbr, pins);
                MLIR_EraseOp(ctx, pterm);
                changed = true;
            }
            if (!changed) break;
        }
    }
    free(bk_v); free(bk_k); free(info); free(blks);
    erase_unreachable_blocks_func(ctx, fn);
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
        thread_const_cond_func(ctx, fn);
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

static void unroll_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 512) return;

    // Count predecessors for each block.
    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    uint32_t *pred_cnt = (uint32_t *)calloc(nb, sizeof(uint32_t));
    size_t *pred_a = (size_t *)malloc(nb * sizeof(size_t));
    size_t *pred_b = (size_t *)malloc(nb * sizeof(size_t));
    if (!blks || !pred_cnt || !pred_a || !pred_b) {
        free(blks); free(pred_cnt); free(pred_a); free(pred_b); return;
    }
    size_t bhcap = 16;
    while (bhcap < nb * 2) bhcap *= 2;
    uintptr_t *bhk = (uintptr_t *)calloc(bhcap, sizeof(uintptr_t));
    size_t    *bhv = (size_t    *)malloc(bhcap * sizeof(size_t));
    size_t bhmask = bhcap - 1;
    for (size_t b = 0; b < nb; b++) {
        blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        uintptr_t k = (uintptr_t)blks[b];
        size_t s = (k * 1099511628211ull) & bhmask;
        while (bhk[s]) s = (s + 1) & bhmask;
        bhk[s] = k; bhv[s] = b;
    }
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle t = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
        for (size_t si = 0; si < ns; si++) {
            uintptr_t tk = (uintptr_t)MLIR_GetOpSuccessor(ctx, t, si);
            size_t s = (tk * 1099511628211ull) & bhmask;
            while (bhk[s]) {
                if (bhk[s] == tk) {
                    size_t ti = bhv[s];
                    if (pred_cnt[ti] == 0) pred_a[ti] = b;
                    else if (pred_cnt[ti] == 1) pred_b[ti] = b;
                    pred_cnt[ti]++;
                    break;
                }
                s = (s + 1) & bhmask;
            }
        }
    }

    for (size_t h = 1; h < nb; h++) {
        if (pred_cnt[h] != 2) continue;
        MLIR_BlockHandle hblk = blks[h];
        size_t hna = MLIR_GetBlockNumArgs(ctx, hblk);
        if (hna == 0 || hna > 8) continue;
        size_t hno = MLIR_GetBlockNumOps(ctx, hblk);
        if (hno < 2 || hno > 4) continue;
        MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hblk, hno - 1);
        if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, hterm, 0) != 0) continue;

        // Header must have only constants + 1 icmp(iv, lim_const) + cond_br.
        MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, hterm, 0);
        MLIR_OpHandle icmp = MLIR_INVALID_HANDLE;
        bool h_ok = true;
        for (size_t i = 0; i + 1 < hno; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, hblk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_MLIR_CONSTANT || ot == OP_TYPE_LLVM_MLIR_ZERO) continue;
            if (ot == OP_TYPE_LLVM_ICMP && icmp == MLIR_INVALID_HANDLE &&
                MLIR_GetOpResult(ctx, op, 0) == cond) {
                icmp = op;
            } else { h_ok = false; break; }
        }
        if (!h_ok || icmp == MLIR_INVALID_HANDLE) continue;
        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp, MLIR_KEY_PREDICATE);
        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
        if (pred != 2 && pred != 3 && pred != 6) continue; // slt, sle, or ult

        MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, icmp, 0);
        MLIR_ValueHandle lim_v = MLIR_GetOpOperand(ctx, icmp, 1);
        MLIR_TypeHandle iv_ty = MLIR_GetValueType(ctx, iv);
        if (MLIR_GetTypeKind(ctx, iv_ty) != MLIR_TYPE_KIND_INTEGER) continue;
        uint32_t iv_w = MLIR_GetTypeWidth(ctx, iv_ty);
        if (iv_w == 0 || iv_w > 64) continue;
        int64_t lim_c = 0;
        bool has_const_lim = cf_get_int_const(ctx, lim_v, &lim_c, NULL);
        if (has_const_lim) lim_c = cf_sext(lim_c, iv_w);

        // Find which block arg of hblk is `iv`.
        size_t iv_arg = hna;
        for (size_t a = 0; a < hna; a++)
            if (MLIR_GetBlockArg(ctx, hblk, a) == iv) { iv_arg = a; break; }
        if (iv_arg >= hna) continue;

        MLIR_BlockHandle bblk = MLIR_GetOpSuccessor(ctx, hterm, 0);
        MLIR_BlockHandle eblk = MLIR_GetOpSuccessor(ctx, hterm, 1);
        if (bblk == hblk || bblk == eblk || MLIR_GetBlockNumArgs(ctx, bblk) != 0) continue;
        // Lookup body block index
        size_t bi = nb;
        uintptr_t bk_key = (uintptr_t)bblk;
        size_t s = (bk_key * 1099511628211ull) & bhmask;
        while (bhk[s]) { if (bhk[s] == bk_key) { bi = bhv[s]; break; } s = (s + 1) & bhmask; }
        if (bi >= nb || pred_cnt[bi] != 1) continue;

        // Identify latch block (either bblk itself or a single-pred latch block).
        size_t bno = MLIR_GetBlockNumOps(ctx, bblk);
        if (bno < 2 || bno > 48) continue;
        MLIR_OpHandle bterm = MLIR_GetBlockOp(ctx, bblk, bno - 1);
        if (MLIR_GetOpType(ctx, bterm) != OP_TYPE_LLVM_BR) continue;
        MLIR_BlockHandle lblk = MLIR_INVALID_HANDLE;
        size_t li = nb;
        MLIR_OpHandle lterm = bterm;
        if (MLIR_GetOpSuccessor(ctx, bterm, 0) != hblk) {
            if (MLIR_GetOpNumSuccessorOperands(ctx, bterm, 0) != 0) continue;
            lblk = MLIR_GetOpSuccessor(ctx, bterm, 0);
            if (lblk == bblk || lblk == eblk || MLIR_GetBlockNumArgs(ctx, lblk) != 0) continue;
            uintptr_t lk = (uintptr_t)lblk;
            size_t ls = (lk * 1099511628211ull) & bhmask;
            while (bhk[ls]) { if (bhk[ls] == lk) { li = bhv[ls]; break; } ls = (ls + 1) & bhmask; }
            if (li >= nb || pred_cnt[li] != 1) continue;
            size_t lno = MLIR_GetBlockNumOps(ctx, lblk);
            if (lno < 2 || lno > 16) continue;
            lterm = MLIR_GetBlockOp(ctx, lblk, lno - 1);
            if (MLIR_GetOpType(ctx, lterm) != OP_TYPE_LLVM_BR ||
                MLIR_GetOpSuccessor(ctx, lterm, 0) != hblk) continue;
        }
        if (MLIR_GetOpNumSuccessorOperands(ctx, lterm, 0) != hna) continue;

        // Identify preheader (the other predecessor of hblk).
        size_t latch_idx = (lblk != MLIR_INVALID_HANDLE) ? li : bi;
        size_t pre_idx = (pred_a[h] == latch_idx) ? pred_b[h] : (pred_b[h] == latch_idx ? pred_a[h] : nb);
        if (pre_idx >= nb) continue;
        MLIR_BlockHandle pre_blk = blks[pre_idx];
        size_t pno = MLIR_GetBlockNumOps(ctx, pre_blk);
        if (pno == 0) continue;
        MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, pre_blk, pno - 1);
        if (MLIR_GetOpType(ctx, pterm) != OP_TYPE_LLVM_BR ||
            MLIR_GetOpSuccessor(ctx, pterm, 0) != hblk ||
            MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != hna) continue;

        int64_t init_c = 0;
        bool has_const_init = cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, pterm, 0, iv_arg), &init_c, NULL);
        if (has_const_init) init_c = cf_sext(init_c, iv_w);

        // Verify iv_next = add(iv, step) (or and(add(iv, step_const), mask) for narrow unsigned iv).
        MLIR_ValueHandle iv_next = MLIR_GetOpSuccessorOperand(ctx, lterm, 0, iv_arg);
        MLIR_OpHandle iv_add = MLIR_GetValueDefiningOp(ctx, iv_next);
        bool masked_iv = false;
        if (iv_add != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, iv_add) == OP_TYPE_LLVM_AND) {
            int64_t mask_c = 0;
            if (has_const_lim &&
                cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, iv_add, 1), &mask_c, NULL) &&
                lim_c >= 0 && lim_c < mask_c && (mask_c & (mask_c + 1)) == 0) {
                iv_add = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, iv_add, 0));
                masked_iv = true;
            }
        }
        if (iv_add == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, iv_add) != OP_TYPE_LLVM_ADD) continue;
        if (MLIR_GetOpOperand(ctx, iv_add, 0) != iv) continue;
        MLIR_ValueHandle step_v = MLIR_GetOpOperand(ctx, iv_add, 1);
        int64_t step_c = 0;
        bool has_const_step = cf_get_int_const(ctx, step_v, &step_c, NULL);
        if (has_const_step) step_c = cf_sext(step_c, iv_w);

        // Collect all body (+ latch) ops and check they are safe to clone (no calls/allocas/regions, <= 48 ops).
        MLIR_OpHandle body_ops[64];
        size_t n_body = 0;
        bool body_ok = true;
        MLIR_BlockHandle sblks[2] = { bblk, lblk };
        for (int sbi = 0; sbi < 2 && body_ok; sbi++) {
            if (sblks[sbi] == MLIR_INVALID_HANDLE) continue;
            size_t sno = MLIR_GetBlockNumOps(ctx, sblks[sbi]);
            for (size_t i = 0; i + 1 < sno; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, sblks[sbi], i);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                if (MLIR_GetOpNumRegions(ctx, op) > 0 || MLIR_GetOpNumOperands(ctx, op) > 16 ||
                    MLIR_GetOpNumResults(ctx, op) > 1 || MLIR_GetOpNumAttributes(ctx, op) > 8 ||
                    ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL || ot == OP_TYPE_LLVM_ALLOCA) {
                    body_ok = false; break;
                }
                if (n_body >= 48) { body_ok = false; break; }
                body_ops[n_body++] = op;
            }
        }
        if (!body_ok || n_body == 0) continue;

        // Decide static unroll factor or runtime 2x/4x unroll:
        size_t factor = 0;
        bool complete = false;
        size_t runtime_uf = 0;
        if (has_const_init && has_const_lim && has_const_step && step_c > 0 &&
            (pred == 2 || pred == 3 || ((pred == 6 || pred == 7) && init_c >= 0 && lim_c >= 0))) {
            int64_t diff = lim_c - init_c + ((pred == 3 || pred == 7) ? 1 : 0);
            if (diff > 0 && (diff % step_c) == 0) {
                int64_t trips = diff / step_c;
                if (trips >= 2 && trips <= 8 && n_body * (size_t)trips <= 256) {
                    factor = (size_t)trips;
                    complete = true;
                } else if (trips >= 16 && (trips % 4) == 0 && n_body <= 32) {
                    factor = 4;
                }
            }
        }
        if (factor == 0 && !masked_iv && n_body <= 28 && hna <= 4) {
            bool ok_rt = false;
            if ((pred == 2 || pred == 6) && has_const_init && init_c == 0 &&
                has_const_step && step_c == 1 && iv_w >= 32) {
                ok_rt = true;
            } else if (pred == 3 && iv_w == 64 && has_const_lim && lim_c > 0 && lim_c <= 0x3fffffffll &&
                       n_body <= 6 && hna == 1) {
                // Loop-invariant proven-positive step (e.g. sieve inner marking loop `j += i`).
                bool step_pos = (has_const_step && step_c > 0 && step_c <= 0x3fffffffll);
                if (!step_pos && MLIR_GetValueDefiningOp(ctx, step_v) == MLIR_INVALID_HANDLE) {
                    for (size_t oh = 1; oh < nb && !step_pos; oh++) {
                        if (oh == h || pred_cnt[oh] != 2) continue;
                        MLIR_BlockHandle ob = blks[oh];
                        size_t ona = MLIR_GetBlockNumArgs(ctx, ob);
                        for (size_t oa = 0; oa < ona; oa++) {
                            if (MLIR_GetBlockArg(ctx, ob, oa) != step_v) continue;
                            size_t opreds[2] = { pred_a[oh], pred_b[oh] };
                            bool saw_init = false, saw_inc = false;
                            for (int pi = 0; pi < 2; pi++) {
                                MLIR_OpHandle pt = MLIR_GetBlockTerminator(ctx, blks[opreds[pi]]);
                                if (pt == MLIR_INVALID_HANDLE) continue;
                                size_t pns = MLIR_GetOpNumSuccessors(ctx, pt);
                                for (size_t ps = 0; ps < pns; ps++) {
                                    if (MLIR_GetOpSuccessor(ctx, pt, ps) != ob) continue;
                                    if (MLIR_GetOpNumSuccessorOperands(ctx, pt, ps) != ona) continue;
                                    MLIR_ValueHandle pv = MLIR_GetOpSuccessorOperand(ctx, pt, ps, oa);
                                    int64_t ic = 0;
                                    if (cf_get_int_const(ctx, pv, &ic, NULL) && ic > 0 && ic <= 0x3fffffffll) {
                                        saw_init = true;
                                    } else {
                                        MLIR_OpHandle pd = MLIR_GetValueDefiningOp(ctx, pv);
                                        if (pd != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, pd) == OP_TYPE_LLVM_ADD) {
                                            MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, pd, 0);
                                            MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, pd, 1);
                                            int64_t sc = 0;
                                            if ((o0 == step_v && cf_get_int_const(ctx, o1, &sc, NULL) && sc > 0 && sc <= 16) ||
                                                (o1 == step_v && cf_get_int_const(ctx, o0, &sc, NULL) && sc > 0 && sc <= 16))
                                                saw_inc = true;
                                        }
                                    }
                                }
                            }
                            if (saw_init && saw_inc) step_pos = true;
                        }
                    }
                }
                if (step_pos) ok_rt = true;
            }
            if (ok_rt) {
                MLIR_OpHandle ldef = MLIR_GetValueDefiningOp(ctx, lim_v);
                MLIR_BlockHandle lblk_def = (ldef != MLIR_INVALID_HANDLE) ? MLIR_GetOpParentBlock(ctx, ldef) : MLIR_INVALID_HANDLE;
                bool lim_ok = has_const_lim || (ldef == MLIR_INVALID_HANDLE) ||
                              (lblk_def != hblk && lblk_def != bblk && lblk_def != lblk);
                if (lim_ok) {
                    for (size_t a = 0; a < hna; a++)
                        if (MLIR_GetBlockArg(ctx, hblk, a) == lim_v) { lim_ok = false; break; }
                }
                if (lim_ok) {
                    if (pred == 3 && n_body <= 6 && hna == 1) runtime_uf = 4;
                    else if ((pred == 2 || pred == 6) && iv_w == 64 && has_const_step && step_c == 1 &&
                             n_body <= 20 && hna <= 3) runtime_uf = 4;
                    else runtime_uf = 2;
                }
            }
        }
        if (factor == 0 && runtime_uf == 0) continue;

        // Verify no body-defined value escapes outside {bblk, lblk} (only header block args may be live out!).
        bool body_escapes = false;
        for (size_t ob = 0; ob < nb && !body_escapes; ob++) {
            if (ob == bi || ob == li) continue;
            size_t ono = MLIR_GetBlockNumOps(ctx, blks[ob]);
            for (size_t oi = 0; oi < ono && !body_escapes; oi++) {
                MLIR_OpHandle oop = MLIR_GetBlockOp(ctx, blks[ob], oi);
                size_t onop = MLIR_GetOpNumOperands(ctx, oop);
                for (size_t k = 0; k < onop && !body_escapes; k++) {
                    MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, oop, k);
                    for (size_t j = 0; j < n_body; j++) {
                        if (MLIR_GetOpNumResults(ctx, body_ops[j]) == 1 &&
                            MLIR_GetOpResult(ctx, body_ops[j], 0) == ov) { body_escapes = true; break; }
                    }
                }
                if (oi + 1 == ono && !body_escapes) {
                    size_t ons = MLIR_GetOpNumSuccessors(ctx, oop);
                    for (size_t osi = 0; osi < ons && !body_escapes; osi++) {
                        size_t onso = MLIR_GetOpNumSuccessorOperands(ctx, oop, osi);
                        for (size_t k = 0; k < onso && !body_escapes; k++) {
                            MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, oop, osi, k);
                            for (size_t j = 0; j < n_body; j++) {
                                if (MLIR_GetOpNumResults(ctx, body_ops[j]) == 1 &&
                                    MLIR_GetOpResult(ctx, body_ops[j], 0) == ov) { body_escapes = true; break; }
                            }
                        }
                    }
                }
            }
        }
        if (body_escapes) continue;

        MLIR_ValueHandle hargs[8], init_vals[8], back_vals[8], cur_vals[8];
        for (size_t a = 0; a < hna; a++) {
            hargs[a] = MLIR_GetBlockArg(ctx, hblk, a);
            init_vals[a] = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, a);
            back_vals[a] = MLIR_GetOpSuccessorOperand(ctx, lterm, 0, a);
            cur_vals[a] = back_vals[a];
        }

        if (runtime_uf > 0) {
            // Runtime 2x/4x unroll: insert `h2blk(iv2, accs2...)` + `b2blk` before `hblk`.
            // For guarded 4x (`pred == 3 && iv_w == 64 && has_const_lim`), emit an entry
            // guard `if (init <= lim)` in `pre_blk` -> `h2pre` (computing `lim2 = lim - 3*step`)
            // else -> `eblk`, so zero-trip loops (like sieve's 282k primes > sqrt(N)) skip
            // all unroll setup!
            bool use_h2pre = (runtime_uf == 4 && pred == 3);
            MLIR_BlockHandle h2pre = MLIR_INVALID_HANDLE;
            MLIR_BlockHandle h2blk = MLIR_CreateBlock(ctx);
            MLIR_BlockHandle b2blk = MLIR_CreateBlock(ctx);
            if (use_h2pre) {
                h2pre = MLIR_CreateBlock(ctx);
                MLIR_InsertRegionBlockBefore(ctx, reg, h2pre, hblk);
            }
            MLIR_InsertRegionBlockBefore(ctx, reg, h2blk, hblk);
            MLIR_InsertRegionBlockBefore(ctx, reg, b2blk, hblk);
            MLIR_ValueHandle h2args[8];
            for (size_t a = 0; a < hna; a++)
                h2args[a] = MLIR_AddBlockArgument(ctx, h2blk, MLIR_GetValueType(ctx, hargs[a]), MLIR_INVALID_HANDLE);

            size_t h2pos = 0;
            MLIR_ValueHandle cmp_lhs = h2args[iv_arg];
            MLIR_ValueHandle cmp_rhs = lim_v;
            MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
            if (use_h2pre) {
                // Build h2pre: step3 = step + step + step; lim2 = lim_c - step3; br ^h2blk(init_vals)
                size_t p2 = 0;
                MLIR_ValueHandle step_k = step_v;
                if (has_const_step) {
                    step_k = cf_make_int_const(ctx, h2pre, p2++, iv_ty, step_c * 3ll);
                } else {
                    MLIR_ValueHandle s2ops[2] = { step_v, step_v };
                    MLIR_OpSpec s2sp; memset(&s2sp, 0, sizeof(s2sp));
                    s2sp.type = OP_TYPE_LLVM_ADD; s2sp.operands = s2ops; s2sp.n_operands = 2;
                    s2sp.result_types = &iv_ty; s2sp.n_results = 1;
                    MLIR_OpHandle s2op = MLIR_CreateOpFromSpec(ctx, &s2sp);
                    MLIR_InsertBlockOpAtIndex(ctx, h2pre, s2op, p2++);
                    MLIR_ValueHandle step2 = MLIR_GetOpResult(ctx, s2op, 0);
                    MLIR_ValueHandle s3ops[2] = { step2, step_v };
                    MLIR_OpSpec s3sp; memset(&s3sp, 0, sizeof(s3sp));
                    s3sp.type = OP_TYPE_LLVM_ADD; s3sp.operands = s3ops; s3sp.n_operands = 2;
                    s3sp.result_types = &iv_ty; s3sp.n_results = 1;
                    MLIR_OpHandle s3op = MLIR_CreateOpFromSpec(ctx, &s3sp);
                    MLIR_InsertBlockOpAtIndex(ctx, h2pre, s3op, p2++);
                    step_k = MLIR_GetOpResult(ctx, s3op, 0);
                }
                MLIR_ValueHandle lim_p = cf_make_int_const(ctx, h2pre, p2++, iv_ty, lim_c);
                MLIR_ValueHandle sub_ops[2] = { lim_p, step_k };
                MLIR_OpSpec sub_sp; memset(&sub_sp, 0, sizeof(sub_sp));
                sub_sp.type = OP_TYPE_LLVM_SUB; sub_sp.operands = sub_ops; sub_sp.n_operands = 2;
                sub_sp.result_types = &iv_ty; sub_sp.n_results = 1;
                MLIR_OpHandle sub_op = MLIR_CreateOpFromSpec(ctx, &sub_sp);
                MLIR_InsertBlockOpAtIndex(ctx, h2pre, sub_op, p2++);
                cmp_rhs = MLIR_GetOpResult(ctx, sub_op, 0);
                uint32_t hna32_p = (uint32_t)hna;
                MLIR_OpSpec p2sp; memset(&p2sp, 0, sizeof(p2sp));
                p2sp.type = OP_TYPE_LLVM_BR;
                p2sp.operands = init_vals; p2sp.n_operands = hna;
                p2sp.successors = &h2blk; p2sp.n_successors = 1;
                p2sp.successor_operand_counts = &hna32_p;
                MLIR_InsertBlockOpAtIndex(ctx, h2pre, MLIR_CreateOpFromSpec(ctx, &p2sp), p2);
            } else {
                MLIR_ValueHandle step_h2 = step_v;
                if (has_const_step) {
                    step_h2 = cf_make_int_const(ctx, h2blk, h2pos++, iv_ty,
                                                step_c * (int64_t)(runtime_uf - 1));
                }
                if (has_const_lim) {
                    cmp_rhs = cf_make_int_const(ctx, h2blk, h2pos++, iv_ty, lim_c);
                }
                MLIR_ValueHandle aops[2] = { h2args[iv_arg], step_h2 };
                MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
                asp.type = OP_TYPE_LLVM_ADD; asp.operands = aops; asp.n_operands = 2;
                asp.result_types = &iv_ty; asp.n_results = 1;
                MLIR_OpHandle aop = MLIR_CreateOpFromSpec(ctx, &asp);
                MLIR_InsertBlockOpAtIndex(ctx, h2blk, aop, h2pos++);
                cmp_lhs = MLIR_GetOpResult(ctx, aop, 0);
            }

            MLIR_ValueHandle cops[2] = { cmp_lhs, cmp_rhs };
            MLIR_NamedAttr pattr = MLIR_Named(MLIR_KEY_PREDICATE, pa);
            MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
            csp.type = OP_TYPE_LLVM_ICMP; csp.operands = cops; csp.n_operands = 2;
            csp.result_types = &i1_ty; csp.n_results = 1;
            csp.attrs = &pattr; csp.n_attrs = 1;
            MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
            MLIR_InsertBlockOpAtIndex(ctx, h2blk, cop, h2pos++);
            MLIR_ValueHandle cond2 = MLIR_GetOpResult(ctx, cop, 0);

            MLIR_ValueHandle cb_ops[9];
            cb_ops[0] = cond2;
            for (size_t a = 0; a < hna; a++) cb_ops[1 + a] = h2args[a];
            MLIR_BlockHandle cb_succs[2] = { b2blk, hblk };
            uint32_t cb_cnts[2] = { 0, (uint32_t)hna };
            MLIR_OpSpec cbsp; memset(&cbsp, 0, sizeof(cbsp));
            cbsp.type = OP_TYPE_LLVM_COND_BR;
            cbsp.operands = cb_ops; cbsp.n_operands = 1 + hna;
            cbsp.successors = cb_succs; cbsp.n_successors = 2;
            cbsp.successor_operand_counts = cb_cnts;
            MLIR_OpHandle cb2 = MLIR_CreateOpFromSpec(ctx, &cbsp);
            MLIR_InsertBlockOpAtIndex(ctx, h2blk, cb2, h2pos);

            // Build b2blk: `runtime_uf` cloned copies of body_ops, then br ^h2blk(cur_vals).
            // For runtime_uf == 4, detect pure integer-add reduction block args
            // (`acc_next = add(acc, term)` with no other uses of `acc` or `acc_next`
            // in body_ops) and reassociate `((((acc+t0)+t1)+t2)+t3)` into a balanced
            // tree `acc + ((t0+t1) + (t2+t3))` to break the 4-deep MADD latency chain.
            MLIR_OpHandle red_op[8];
            MLIR_ValueHandle red_term[8];
            MLIR_ValueHandle red_terms[8][4];
            for (size_t a = 0; a < hna; a++) {
                red_op[a] = MLIR_INVALID_HANDLE;
                red_term[a] = MLIR_INVALID_HANDLE;
                if (runtime_uf != 4 || a == iv_arg) continue;
                if (MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, hargs[a])) != MLIR_TYPE_KIND_INTEGER) continue;
                MLIR_OpHandle aop = MLIR_GetValueDefiningOp(ctx, back_vals[a]);
                if (aop == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, aop) != OP_TYPE_LLVM_ADD) continue;
                bool in_body = false;
                for (size_t j = 0; j < n_body; j++) if (body_ops[j] == aop) { in_body = true; break; }
                if (!in_body) continue;
                MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, aop, 0);
                MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, aop, 1);
                MLIR_ValueHandle tv = (o0 == hargs[a]) ? o1 : ((o1 == hargs[a]) ? o0 : MLIR_INVALID_HANDLE);
                if (tv == MLIR_INVALID_HANDLE || tv == hargs[a]) continue;
                bool other_use = false;
                for (size_t j = 0; j < n_body && !other_use; j++) {
                    if (body_ops[j] == aop) continue;
                    size_t nop = MLIR_GetOpNumOperands(ctx, body_ops[j]);
                    for (size_t k = 0; k < nop; k++) {
                        MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, body_ops[j], k);
                        if (ov == hargs[a] || ov == back_vals[a]) { other_use = true; break; }
                    }
                }
                if (other_use) continue;
                red_op[a] = aop;
                red_term[a] = tv;
            }
            size_t b2pos = 0;
            for (size_t a = 0; a < hna; a++) cur_vals[a] = h2args[a];
            for (size_t u = 0; u < runtime_uf; u++) {
                MLIR_ValueHandle old_v[64], new_v[64];
                size_t n_map = 0;
                for (size_t a = 0; a < hna; a++) {
                    old_v[n_map] = hargs[a];
                    new_v[n_map] = cur_vals[a];
                    n_map++;
                }
                for (size_t j = 0; j < n_body; j++) {
                    bool skip_red = false;
                    for (size_t a = 0; a < hna; a++)
                        if (red_op[a] == body_ops[j]) { skip_red = true; break; }
                    if (skip_red) continue;
                    MLIR_OpHandle cl = unroll_clone_op(ctx, body_ops[j], old_v, new_v, n_map);
                    MLIR_InsertBlockOpAtIndex(ctx, b2blk, cl, b2pos++);
                    if (MLIR_GetOpNumResults(ctx, body_ops[j]) == 1) {
                        old_v[n_map] = MLIR_GetOpResult(ctx, body_ops[j], 0);
                        new_v[n_map] = MLIR_GetOpResult(ctx, cl, 0);
                        n_map++;
                    }
                }
                for (size_t a = 0; a < hna; a++) {
                    if (red_op[a] != MLIR_INVALID_HANDLE) {
                        MLIR_ValueHandle tv = red_term[a];
                        for (size_t m = 0; m < n_map; m++)
                            if (old_v[m] == tv) { tv = new_v[m]; break; }
                        red_terms[a][u] = tv;
                        continue;
                    }
                    MLIR_ValueHandle nv = back_vals[a];
                    for (size_t m = 0; m < n_map; m++) {
                        if (old_v[m] == nv) { nv = new_v[m]; break; }
                    }
                    cur_vals[a] = nv;
                }
            }
            for (size_t a = 0; a < hna; a++) {
                if (red_op[a] == MLIR_INVALID_HANDLE) continue;
                MLIR_TypeHandle rty = MLIR_GetValueType(ctx, hargs[a]);
                MLIR_OpSpec rsp; memset(&rsp, 0, sizeof(rsp));
                rsp.type = OP_TYPE_LLVM_ADD; rsp.n_operands = 2;
                rsp.result_types = &rty; rsp.n_results = 1;
                MLIR_ValueHandle p01[2] = { red_terms[a][0], red_terms[a][1] };
                rsp.operands = p01;
                MLIR_OpHandle s01_op = MLIR_CreateOpFromSpec(ctx, &rsp);
                MLIR_InsertBlockOpAtIndex(ctx, b2blk, s01_op, b2pos++);
                MLIR_ValueHandle p23[2] = { red_terms[a][2], red_terms[a][3] };
                rsp.operands = p23;
                MLIR_OpHandle s23_op = MLIR_CreateOpFromSpec(ctx, &rsp);
                MLIR_InsertBlockOpAtIndex(ctx, b2blk, s23_op, b2pos++);
                MLIR_ValueHandle p03[2] = { MLIR_GetOpResult(ctx, s01_op, 0), MLIR_GetOpResult(ctx, s23_op, 0) };
                rsp.operands = p03;
                MLIR_OpHandle s03_op = MLIR_CreateOpFromSpec(ctx, &rsp);
                MLIR_InsertBlockOpAtIndex(ctx, b2blk, s03_op, b2pos++);
                MLIR_ValueHandle pfin[2] = { h2args[a], MLIR_GetOpResult(ctx, s03_op, 0) };
                rsp.operands = pfin;
                MLIR_OpHandle fin_op = MLIR_CreateOpFromSpec(ctx, &rsp);
                MLIR_InsertBlockOpAtIndex(ctx, b2blk, fin_op, b2pos++);
                cur_vals[a] = MLIR_GetOpResult(ctx, fin_op, 0);
            }
            uint32_t hna32 = (uint32_t)hna;
            MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
            bsp.type = OP_TYPE_LLVM_BR;
            bsp.operands = cur_vals; bsp.n_operands = hna;
            bsp.successors = &h2blk; bsp.n_successors = 1;
            bsp.successor_operand_counts = &hna32;
            MLIR_OpHandle b2t = MLIR_CreateOpFromSpec(ctx, &bsp);
            MLIR_InsertBlockOpAtIndex(ctx, b2blk, b2t, b2pos);

            // Redirect pre_blk: either guarded `if (init <= lim) -> h2pre else -> eblk`, or direct `br ^h2blk(init_vals)`.
            if (use_h2pre) {
                size_t pins = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
                MLIR_ValueHandle lim_g = cf_make_int_const(ctx, pre_blk, pins++, iv_ty, lim_c);
                MLIR_ValueHandle gops[2] = { init_vals[iv_arg], lim_g };
                MLIR_OpSpec gsp; memset(&gsp, 0, sizeof(gsp));
                gsp.type = OP_TYPE_LLVM_ICMP; gsp.operands = gops; gsp.n_operands = 2;
                gsp.result_types = &i1_ty; gsp.n_results = 1;
                gsp.attrs = &pattr; gsp.n_attrs = 1;
                MLIR_OpHandle gop = MLIR_CreateOpFromSpec(ctx, &gsp);
                MLIR_InsertBlockOpAtIndex(ctx, pre_blk, gop, pins++);
                MLIR_ValueHandle gcond = MLIR_GetOpResult(ctx, gop, 0);
                size_t nex = MLIR_GetOpNumSuccessorOperands(ctx, hterm, 1);
                MLIR_ValueHandle gcb_ops[9];
                gcb_ops[0] = gcond;
                for (size_t k = 0; k < nex && k < 8; k++) {
                    MLIR_ValueHandle ev = MLIR_GetOpSuccessorOperand(ctx, hterm, 1, k);
                    for (size_t a = 0; a < hna; a++)
                        if (hargs[a] == ev) { ev = init_vals[a]; break; }
                    gcb_ops[1 + k] = ev;
                }
                MLIR_BlockHandle g_succs[2] = { h2pre, eblk };
                uint32_t g_cnts[2] = { 0, (uint32_t)nex };
                MLIR_OpSpec gcb; memset(&gcb, 0, sizeof(gcb));
                gcb.type = OP_TYPE_LLVM_COND_BR;
                gcb.operands = gcb_ops; gcb.n_operands = 1 + nex;
                gcb.successors = g_succs; gcb.n_successors = 2;
                gcb.successor_operand_counts = g_cnts;
                MLIR_InsertBlockOpAtIndex(ctx, pre_blk, MLIR_CreateOpFromSpec(ctx, &gcb), pins);
                MLIR_EraseOp(ctx, pterm);
            } else {
                MLIR_OpSpec psp; memset(&psp, 0, sizeof(psp));
                psp.type = OP_TYPE_LLVM_BR;
                psp.operands = init_vals; psp.n_operands = hna;
                psp.successors = &h2blk; psp.n_successors = 1;
                psp.successor_operand_counts = &hna32;
                MLIR_OpHandle new_pt = MLIR_CreateOpFromSpec(ctx, &psp);
                MLIR_InsertBlockOpAtIndex(ctx, pre_blk, new_pt, MLIR_GetBlockNumOps(ctx, pre_blk) - 1);
                MLIR_EraseOp(ctx, pterm);
            }
            continue;
        }

        if (complete && MLIR_GetOpNumSuccessorOperands(ctx, hterm, 1) == 0) {
            // Complete unroll: clone all `factor` iterations into pre_blk, bypass loop completely!
            size_t ins_pos = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
            for (size_t a = 0; a < hna; a++) cur_vals[a] = init_vals[a];
            for (size_t u = 0; u < factor; u++) {
                MLIR_ValueHandle old_v[64], new_v[64];
                size_t n_map = 0;
                for (size_t a = 0; a < hna; a++) {
                    old_v[n_map] = hargs[a];
                    new_v[n_map] = cur_vals[a];
                    n_map++;
                }
                for (size_t j = 0; j < n_body; j++) {
                    MLIR_OpHandle cl = unroll_clone_op(ctx, body_ops[j], old_v, new_v, n_map);
                    MLIR_InsertBlockOpAtIndex(ctx, pre_blk, cl, ins_pos++);
                    if (MLIR_GetOpNumResults(ctx, body_ops[j]) == 1) {
                        old_v[n_map] = MLIR_GetOpResult(ctx, body_ops[j], 0);
                        new_v[n_map] = MLIR_GetOpResult(ctx, cl, 0);
                        n_map++;
                    }
                }
                for (size_t a = 0; a < hna; a++) {
                    MLIR_ValueHandle nv = back_vals[a];
                    for (size_t m = 0; m < n_map; m++) {
                        if (old_v[m] == nv) { nv = new_v[m]; break; }
                    }
                    cur_vals[a] = nv;
                }
            }
            for (size_t a = 0; a < hna; a++) {
                MLIR_ReplaceAllUsesOfValue(ctx, hargs[a], cur_vals[a]);
            }
            uint32_t zero = 0;
            MLIR_OpSpec nbsp;
            memset(&nbsp, 0, sizeof(nbsp));
            nbsp.type = OP_TYPE_LLVM_BR;
            nbsp.successors = &eblk;
            nbsp.n_successors = 1;
            nbsp.successor_operand_counts = &zero;
            MLIR_OpHandle new_pt = MLIR_CreateOpFromSpec(ctx, &nbsp);
            MLIR_InsertBlockOpAtIndex(ctx, pre_blk, new_pt, ins_pos);
            MLIR_EraseOp(ctx, pterm);
            continue;
        }

        // Static partial unroll: clone body_ops (factor - 1) additional times into latch_blk before lterm!
        MLIR_BlockHandle ins_blk = (lblk != MLIR_INVALID_HANDLE) ? lblk : bblk;
        size_t ins_pos = MLIR_GetBlockNumOps(ctx, ins_blk) - 1;

        for (size_t u = 1; u < factor; u++) {
            MLIR_ValueHandle old_v[64], new_v[64];
            size_t n_map = 0;
            for (size_t a = 0; a < hna; a++) {
                old_v[n_map] = hargs[a];
                new_v[n_map] = cur_vals[a];
                n_map++;
            }
            for (size_t j = 0; j < n_body; j++) {
                MLIR_OpHandle cl = unroll_clone_op(ctx, body_ops[j], old_v, new_v, n_map);
                MLIR_InsertBlockOpAtIndex(ctx, ins_blk, cl, ins_pos++);
                if (MLIR_GetOpNumResults(ctx, body_ops[j]) == 1) {
                    old_v[n_map] = MLIR_GetOpResult(ctx, body_ops[j], 0);
                    new_v[n_map] = MLIR_GetOpResult(ctx, cl, 0);
                    n_map++;
                }
            }
            for (size_t a = 0; a < hna; a++) {
                MLIR_ValueHandle nv = back_vals[a];
                for (size_t m = 0; m < n_map; m++) {
                    if (old_v[m] == nv) { nv = new_v[m]; break; }
                }
                cur_vals[a] = nv;
            }
        }

        // Update lterm's successor operands to the final unrolled values!
        uint32_t hna32 = (uint32_t)hna;
        MLIR_OpSpec nbsp;
        memset(&nbsp, 0, sizeof(nbsp));
        nbsp.type = OP_TYPE_LLVM_BR;
        nbsp.operands = cur_vals;
        nbsp.n_operands = hna;
        nbsp.successors = &hblk;
        nbsp.n_successors = 1;
        nbsp.successor_operand_counts = &hna32;
        MLIR_OpHandle new_lt = MLIR_CreateOpFromSpec(ctx, &nbsp);
        MLIR_InsertBlockOpAtIndex(ctx, ins_blk, new_lt, ins_pos);
        MLIR_EraseOp(ctx, lterm);
    }

    free(bhk); free(bhv);
    free(blks); free(pred_cnt); free(pred_a); free(pred_b);
}

// Loop induction-variable strength reduction:
// In a simple 2-block counted loop (`hblk` with preheader `pre_blk` and body
// `bblk`, `iv_next = add(iv, 1)`), replace `mul(iv, step)` (where `step` is
// loop-invariant) with a loop-carried accumulator `sr += step` (eliminates
// `imul` from 2D matrix inner loops like CoreMark `matrix_mul_*`).
static void iv_sr_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 512) return;

    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    uint32_t *pred_cnt = (uint32_t *)calloc(nb, sizeof(uint32_t));
    size_t   *pred_a   = (size_t   *)malloc(nb * sizeof(size_t));
    size_t   *pred_b   = (size_t   *)malloc(nb * sizeof(size_t));
    size_t bhcap = 16;
    while (bhcap < nb * 2) bhcap *= 2;
    uintptr_t *bhk = (uintptr_t *)calloc(bhcap, sizeof(uintptr_t));
    size_t    *bhv = (size_t    *)malloc(bhcap * sizeof(size_t));
    size_t bhmask = bhcap - 1;
    for (size_t b = 0; b < nb; b++) {
        blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        uintptr_t k = (uintptr_t)blks[b];
        size_t s = (k * 1099511628211ull) & bhmask;
        while (bhk[s]) s = (s + 1) & bhmask;
        bhk[s] = k; bhv[s] = b;
    }
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            uintptr_t k = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
            size_t s = (k * 1099511628211ull) & bhmask;
            while (bhk[s]) {
                if (bhk[s] == k) {
                    size_t ti = bhv[s];
                    if (pred_cnt[ti] == 0) pred_a[ti] = b;
                    else if (pred_cnt[ti] == 1) pred_b[ti] = b;
                    pred_cnt[ti]++;
                    break;
                }
                s = (s + 1) & bhmask;
            }
        }
    }

    for (size_t h = 1; h < nb; h++) {
        if (pred_cnt[h] != 2) continue;
        MLIR_BlockHandle hblk = blks[h];
        size_t hna = MLIR_GetBlockNumArgs(ctx, hblk);
        if (hna == 0 || hna >= 7) continue;
        size_t hno = MLIR_GetBlockNumOps(ctx, hblk);
        if (hno < 2) continue;
        MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hblk, hno - 1);
        if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, hterm, 0) != 0) continue;
        MLIR_BlockHandle bblk = MLIR_GetOpSuccessor(ctx, hterm, 0);
        if (bblk == hblk || MLIR_GetBlockNumArgs(ctx, bblk) != 0) continue;
        size_t bi = nb;
        uintptr_t bk_key = (uintptr_t)bblk;
        size_t s = (bk_key * 1099511628211ull) & bhmask;
        while (bhk[s]) { if (bhk[s] == bk_key) { bi = bhv[s]; break; } s = (s + 1) & bhmask; }
        if (bi >= nb || pred_cnt[bi] != 1) continue;
        size_t bno = MLIR_GetBlockNumOps(ctx, bblk);
        if (bno < 2) continue;
        MLIR_OpHandle bterm = MLIR_GetBlockOp(ctx, bblk, bno - 1);
        if (MLIR_GetOpType(ctx, bterm) != OP_TYPE_LLVM_BR ||
            MLIR_GetOpSuccessor(ctx, bterm, 0) != hblk ||
            MLIR_GetOpNumSuccessorOperands(ctx, bterm, 0) != hna) continue;

        size_t pre_idx = (pred_a[h] == bi) ? pred_b[h] : (pred_b[h] == bi ? pred_a[h] : nb);
        if (pre_idx >= nb) continue;
        MLIR_BlockHandle pre_blk = blks[pre_idx];
        size_t pno = MLIR_GetBlockNumOps(ctx, pre_blk);
        if (pno == 0) continue;
        MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, pre_blk, pno - 1);
        if (MLIR_GetOpType(ctx, pterm) != OP_TYPE_LLVM_BR ||
            MLIR_GetOpSuccessor(ctx, pterm, 0) != hblk ||
            MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != hna) continue;

        // Find an IV block arg with `iv_next = add(iv, 1)`.
        for (size_t a = 0; a < hna; a++) {
            MLIR_ValueHandle iv = MLIR_GetBlockArg(ctx, hblk, a);
            MLIR_TypeHandle iv_ty = MLIR_GetValueType(ctx, iv);
            if (MLIR_GetTypeKind(ctx, iv_ty) != MLIR_TYPE_KIND_INTEGER) continue;
            MLIR_ValueHandle iv_next = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, a);
            MLIR_OpHandle iv_add = MLIR_GetValueDefiningOp(ctx, iv_next);
            if (iv_add == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, iv_add) != OP_TYPE_LLVM_ADD) continue;
            int64_t step_c = 0;
            if (MLIR_GetOpOperand(ctx, iv_add, 0) != iv ||
                !cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, iv_add, 1), &step_c, NULL) ||
                step_c != 1) continue;

            // Scan bblk for `mul(iv, inv)` or `mul(inv, iv)` where `inv` is loop-invariant & non-const.
            for (size_t i = 0; i + 1 < bno; i++) {
                MLIR_OpHandle mop = MLIR_GetBlockOp(ctx, bblk, i);
                if (MLIR_GetOpType(ctx, mop) != OP_TYPE_LLVM_MUL) continue;
                MLIR_ValueHandle m0 = MLIR_GetOpOperand(ctx, mop, 0);
                MLIR_ValueHandle m1 = MLIR_GetOpOperand(ctx, mop, 1);
                MLIR_ValueHandle inv = (m0 == iv) ? m1 : (m1 == iv ? m0 : MLIR_INVALID_HANDLE);
                if (inv == MLIR_INVALID_HANDLE) continue;
                int64_t inv_c = 0;
                if (cf_get_int_const(ctx, inv, &inv_c, NULL)) continue;
                // Check `inv` is not defined in hblk or bblk.
                bool is_inv = true;
                MLIR_OpHandle idef = MLIR_GetValueDefiningOp(ctx, inv);
                if (idef == MLIR_INVALID_HANDLE) {
                    for (size_t ha = 0; ha < hna; ha++)
                        if (MLIR_GetBlockArg(ctx, hblk, ha) == inv) { is_inv = false; break; }
                } else {
                    for (size_t k = 0; k < hno && is_inv; k++)
                        if (MLIR_GetBlockOp(ctx, hblk, k) == idef) is_inv = false;
                    for (size_t k = 0; k < bno && is_inv; k++)
                        if (MLIR_GetBlockOp(ctx, bblk, k) == idef) is_inv = false;
                }
                if (!is_inv) continue;

                // Promote `mul(iv, inv)` to a new block arg `sr_arg`!
                MLIR_ValueHandle sr_arg = MLIR_AddBlockArgument(ctx, hblk, iv_ty, MLIR_INVALID_HANDLE);
                MLIR_ValueHandle iv_init = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, a);
                int64_t init_c = 0;
                MLIR_ValueHandle sr_init;
                size_t p_ins = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
                if (cf_get_int_const(ctx, iv_init, &init_c, NULL) && init_c == 0) {
                    sr_init = cf_make_int_const(ctx, pre_blk, p_ins, iv_ty, 0);
                } else {
                    MLIR_ValueHandle mops[2] = { iv_init, inv };
                    MLIR_OpSpec msp;
                    memset(&msp, 0, sizeof(msp));
                    msp.type = OP_TYPE_LLVM_MUL;
                    msp.operands = mops; msp.n_operands = 2;
                    msp.result_types = &iv_ty; msp.n_results = 1;
                    MLIR_OpHandle im = MLIR_CreateOpFromSpec(ctx, &msp);
                    MLIR_InsertBlockOpAtIndex(ctx, pre_blk, im, p_ins);
                    sr_init = MLIR_GetOpResult(ctx, im, 0);
                }

                // Update pterm with appended sr_init.
                MLIR_ValueHandle new_pargs[8];
                for (size_t ha = 0; ha < hna; ha++)
                    new_pargs[ha] = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, ha);
                new_pargs[hna] = sr_init;
                MLIR_SetOpSuccessorOperands(ctx, pterm, 0, new_pargs, hna + 1);

                // In bblk before bterm: emit `sr_next = add(sr_arg, inv)` and update bterm.
                MLIR_ValueHandle aops[2] = { sr_arg, inv };
                MLIR_OpSpec asp;
                memset(&asp, 0, sizeof(asp));
                asp.type = OP_TYPE_LLVM_ADD;
                asp.operands = aops; asp.n_operands = 2;
                asp.result_types = &iv_ty; asp.n_results = 1;
                MLIR_OpHandle sr_add = MLIR_CreateOpFromSpec(ctx, &asp);
                MLIR_InsertBlockOpAtIndex(ctx, bblk, sr_add, MLIR_GetBlockNumOps(ctx, bblk) - 1);
                MLIR_ValueHandle new_bargs[8];
                for (size_t ha = 0; ha < hna; ha++)
                    new_bargs[ha] = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, ha);
                new_bargs[hna] = MLIR_GetOpResult(ctx, sr_add, 0);
                MLIR_SetOpSuccessorOperands(ctx, bterm, 0, new_bargs, hna + 1);

                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, mop, 0), sr_arg);
                MLIR_EraseOp(ctx, mop);
                hna++;
                bno = MLIR_GetBlockNumOps(ctx, bblk);
                break; // one SR per loop to keep register pressure clean
            }
            break;
        }

        // Invariant-offset GEP base hoisting:
        //   gep(base, [sext|zext](add(inv, var))) where `base` and `inv` are loop-invariant
        //   -> hoist `base2 = gep(base, [sext|zext](inv))` into `pre_blk`, replace with
        //      `gep(base2, [sext|zext](var))`! Eliminates `add` + index remat in 2D matrix
        //      loops (CoreMark `matrix_mul_matrix`, `matrix_mul_matrix_bitextract`, `matmul`).
        bno = MLIR_GetBlockNumOps(ctx, bblk);
        for (size_t i = 0; i + 1 < bno; i++) {
            MLIR_OpHandle gop = MLIR_GetBlockOp(ctx, bblk, i);
            if (MLIR_GetOpType(ctx, gop) != OP_TYPE_LLVM_GEP) continue;
            if (MLIR_GetOpNumOperands(ctx, gop) != 2 || MLIR_GetOpNumResults(ctx, gop) != 1) continue;
            MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_RAW_CONSTANT_INDICES);
            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_ELEM_TYPE);
            if (!ria || !eta) continue;
            int32_t cidx[4];
            if (MLIR_GetAttributeDenseI32(ctx, ria, cidx, 4) != 1 || cidx[0] != (int32_t)0x80000000) continue;

            MLIR_ValueHandle base_v = MLIR_GetOpOperand(ctx, gop, 0);
            MLIR_ValueHandle idx_v  = MLIR_GetOpOperand(ctx, gop, 1);
            // Check `base_v` is loop-invariant (not defined in hblk or bblk).
            bool base_inv = true;
            MLIR_OpHandle bdef = MLIR_GetValueDefiningOp(ctx, base_v);
            if (bdef == MLIR_INVALID_HANDLE) {
                for (size_t ha = 0; ha < hna; ha++)
                    if (MLIR_GetBlockArg(ctx, hblk, ha) == base_v) { base_inv = false; break; }
            } else {
                for (size_t k = 0; k < hno && base_inv; k++)
                    if (MLIR_GetBlockOp(ctx, hblk, k) == bdef) base_inv = false;
                for (size_t k = 0; k < bno && base_inv; k++)
                    if (MLIR_GetBlockOp(ctx, bblk, k) == bdef) base_inv = false;
            }
            if (!base_inv) continue;

            // Unwrap optional sext/zext around `add(a0, a1)`.
            MLIR_OpType cast_ty = (MLIR_OpType)0;
            MLIR_TypeHandle idx_ty = MLIR_GetValueType(ctx, idx_v);
            MLIR_ValueHandle add_v = idx_v;
            MLIR_OpHandle adef = MLIR_GetValueDefiningOp(ctx, add_v);
            if (adef != MLIR_INVALID_HANDLE &&
                (MLIR_GetOpType(ctx, adef) == OP_TYPE_LLVM_SEXT ||
                 MLIR_GetOpType(ctx, adef) == OP_TYPE_LLVM_ZEXT)) {
                cast_ty = MLIR_GetOpType(ctx, adef);
                add_v = MLIR_GetOpOperand(ctx, adef, 0);
                adef = MLIR_GetValueDefiningOp(ctx, add_v);
            }
            if (adef == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, adef) != OP_TYPE_LLVM_ADD) continue;
            // Require `adef` to be in `bblk`.
            bool adef_in_b = false;
            for (size_t k = 0; k < bno; k++)
                if (MLIR_GetBlockOp(ctx, bblk, k) == adef) { adef_in_b = true; break; }
            if (!adef_in_b) continue;

            MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, adef, 0);
            MLIR_ValueHandle o1 = MLIR_GetOpOperand(ctx, adef, 1);
            // Determine which operand is loop-invariant (non-const) and which is varying.
            MLIR_ValueHandle inv_o = MLIR_INVALID_HANDLE, var_o = MLIR_INVALID_HANDLE;
            for (int side = 0; side < 2; side++) {
                MLIR_ValueHandle cand = (side == 0) ? o0 : o1;
                MLIR_ValueHandle other = (side == 0) ? o1 : o0;
                int64_t cc = 0;
                if (cf_get_int_const(ctx, cand, &cc, NULL)) continue;
                bool c_inv = true;
                MLIR_OpHandle cdef = MLIR_GetValueDefiningOp(ctx, cand);
                if (cdef == MLIR_INVALID_HANDLE) {
                    for (size_t ha = 0; ha < hna; ha++)
                        if (MLIR_GetBlockArg(ctx, hblk, ha) == cand) { c_inv = false; break; }
                } else {
                    for (size_t k = 0; k < hno && c_inv; k++)
                        if (MLIR_GetBlockOp(ctx, hblk, k) == cdef) c_inv = false;
                    for (size_t k = 0; k < bno && c_inv; k++)
                        if (MLIR_GetBlockOp(ctx, bblk, k) == cdef) c_inv = false;
                }
                if (c_inv) { inv_o = cand; var_o = other; break; }
            }
            if (inv_o == MLIR_INVALID_HANDLE) continue;
            // Only hoist if `var_o` is a block arg of `hblk` (direct IV!).
            bool var_is_barg = false;
            for (size_t ha = 0; ha < hna; ha++)
                if (MLIR_GetBlockArg(ctx, hblk, ha) == var_o) { var_is_barg = true; break; }
            if (!var_is_barg) continue;

            // Emit `inv_idx = [cast](inv_o)` and `base2 = gep(base_v, inv_idx)` in `pre_blk`.
            size_t p_ins = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
            MLIR_ValueHandle inv_idx = inv_o;
            if (cast_ty != (MLIR_OpType)0) {
                MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                csp.type = cast_ty; csp.operands = &inv_o; csp.n_operands = 1;
                csp.result_types = &idx_ty; csp.n_results = 1;
                MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
                MLIR_InsertBlockOpAtIndex(ctx, pre_blk, cop, p_ins++);
                inv_idx = MLIR_GetOpResult(ctx, cop, 0);
            }
            MLIR_TypeHandle ptr_ty = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, gop, 0));
            MLIR_ValueHandle gops[2] = { base_v, inv_idx };
            MLIR_NamedAttr gattrs[2] = {
                MLIR_Named(MLIR_KEY_ELEM_TYPE, eta),
                MLIR_Named(MLIR_KEY_RAW_CONSTANT_INDICES, ria)
            };
            MLIR_OpSpec gsp; memset(&gsp, 0, sizeof(gsp));
            gsp.type = OP_TYPE_LLVM_GEP; gsp.operands = gops; gsp.n_operands = 2;
            gsp.result_types = &ptr_ty; gsp.n_results = 1;
            gsp.attrs = gattrs; gsp.n_attrs = 2;
            MLIR_OpHandle pre_gep = MLIR_CreateOpFromSpec(ctx, &gsp);
            MLIR_InsertBlockOpAtIndex(ctx, pre_blk, pre_gep, p_ins);
            MLIR_ValueHandle base2 = MLIR_GetOpResult(ctx, pre_gep, 0);

            // Emit `var_idx = [cast](var_o)` in `bblk` before `gop` and update `gop` operands!
            MLIR_ValueHandle var_idx = var_o;
            if (cast_ty != (MLIR_OpType)0) {
                MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                csp.type = cast_ty; csp.operands = &var_o; csp.n_operands = 1;
                csp.result_types = &idx_ty; csp.n_results = 1;
                MLIR_OpHandle cop = MLIR_CreateOpFromSpec(ctx, &csp);
                MLIR_InsertBlockOpAtIndex(ctx, bblk, cop, i);
                i++;
                bno = MLIR_GetBlockNumOps(ctx, bblk);
                var_idx = MLIR_GetOpResult(ctx, cop, 0);
            }
            MLIR_SetOpOperand(ctx, gop, 0, base2);
            MLIR_SetOpOperand(ctx, gop, 1, var_idx);
        }
    }

    free(bhk); free(bhv);
    free(blks); free(pred_cnt); free(pred_a); free(pred_b);
}

// Widen 32-bit loop induction variables (`iv_next = add/sub(iv, +-1)`) used in
// `llvm.getelementptr` / `llvm.sext` to `i64`, eliminating `movsxd` inside hot
// inner loops (e.g. qsort partition loops, sieve outer loop, matrix loops).
static void iv_widen_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 256) return;

    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    uint32_t *pred_cnt = (uint32_t *)calloc(nb, sizeof(uint32_t));
    size_t   *pred_a   = (size_t   *)malloc(nb * sizeof(size_t));
    size_t   *pred_b   = (size_t   *)malloc(nb * sizeof(size_t));
    size_t bhcap = 16;
    while (bhcap < nb * 2) bhcap *= 2;
    uintptr_t *bhk = (uintptr_t *)calloc(bhcap, sizeof(uintptr_t));
    size_t    *bhv = (size_t    *)malloc(bhcap * sizeof(size_t));
    size_t bhmask = bhcap - 1;
    for (size_t b = 0; b < nb; b++) {
        blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
        uintptr_t k = (uintptr_t)blks[b];
        size_t s = (k * 1099511628211ull) & bhmask;
        while (bhk[s]) s = (s + 1) & bhmask;
        bhk[s] = k; bhv[s] = b;
    }
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            uintptr_t k = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
            size_t s = (k * 1099511628211ull) & bhmask;
            while (bhk[s]) {
                if (bhk[s] == k) {
                    size_t ti = bhv[s];
                    if (pred_cnt[ti] == 0) pred_a[ti] = b;
                    else if (pred_cnt[ti] == 1) pred_b[ti] = b;
                    pred_cnt[ti]++;
                    break;
                }
                s = (s + 1) & bhmask;
            }
        }
    }

    MLIR_TypeHandle i64_ty = MLIR_CreateTypeInteger(ctx, 64, false);

    for (size_t h = 1; h < nb; h++) {
        if (pred_cnt[h] != 2) continue;
        MLIR_BlockHandle hblk = blks[h];
        size_t hna = MLIR_GetBlockNumArgs(ctx, hblk);
        if (hna == 0 || hna >= 7) continue;
        size_t hno = MLIR_GetBlockNumOps(ctx, hblk);
        if (hno == 0) continue;
        MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hblk, hno - 1);
        if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR) continue;

        // Identify latch (backedge > h, unconditional br to hblk) and preheader.
        size_t latch_idx = nb, pre_idx = nb;
        size_t p_cand[2] = { pred_a[h], pred_b[h] };
        for (int pi = 0; pi < 2; pi++) {
            size_t bi = p_cand[pi];
            size_t bno = MLIR_GetBlockNumOps(ctx, blks[bi]);
            if (bi > h && bno > 0) {
                MLIR_OpHandle bt = MLIR_GetBlockOp(ctx, blks[bi], bno - 1);
                if (MLIR_GetOpType(ctx, bt) == OP_TYPE_LLVM_BR &&
                    MLIR_GetOpSuccessor(ctx, bt, 0) == hblk &&
                    MLIR_GetOpNumSuccessorOperands(ctx, bt, 0) == hna) {
                    latch_idx = bi;
                    pre_idx = p_cand[1 - pi];
                    break;
                }
            }
        }
        if (latch_idx >= nb || pre_idx >= nb || pre_idx == latch_idx) continue;

        MLIR_BlockHandle pre_blk = blks[pre_idx];
        MLIR_BlockHandle latch_blk = blks[latch_idx];
        size_t pno = MLIR_GetBlockNumOps(ctx, pre_blk);
        size_t lno = MLIR_GetBlockNumOps(ctx, latch_blk);
        if (pno == 0 || lno == 0) continue;
        MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, pre_blk, pno - 1);
        MLIR_OpHandle bterm = MLIR_GetBlockOp(ctx, latch_blk, lno - 1);
        size_t pns = MLIR_GetOpNumSuccessors(ctx, pterm);
        size_t pre_si = pns;
        for (size_t si = 0; si < pns; si++) {
            if (MLIR_GetOpSuccessor(ctx, pterm, si) == hblk) {
                if (pre_si != pns) { pre_si = pns; break; } // duplicate edge
                pre_si = si;
            }
        }
        if (pre_si >= pns || MLIR_GetOpNumSuccessorOperands(ctx, pterm, pre_si) != hna) continue;

        // Check if this is a simple 2-block loop (hblk + latch_blk) with a single-pred exit.
        bool is_two_blk = false;
        size_t exit_idx = nb;
        {
            MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, hterm, 0);
            MLIR_BlockHandle s1 = MLIR_GetOpSuccessor(ctx, hterm, 1);
            if (s0 == latch_blk && pred_cnt[latch_idx] == 1) {
                is_two_blk = true;
                uintptr_t k = (uintptr_t)s1;
                size_t s = (k * 1099511628211ull) & bhmask;
                while (bhk[s]) { if (bhk[s] == k) { exit_idx = bhv[s]; break; } s = (s + 1) & bhmask; }
            } else if (s1 == latch_blk && pred_cnt[latch_idx] == 1) {
                is_two_blk = true;
                uintptr_t k = (uintptr_t)s0;
                size_t s = (k * 1099511628211ull) & bhmask;
                while (bhk[s]) { if (bhk[s] == k) { exit_idx = bhv[s]; break; } s = (s + 1) & bhmask; }
            }
        }
        bool exit_dom = exit_idx < nb && exit_idx != h && exit_idx != latch_idx &&
                        (pred_cnt[exit_idx] == 1 ||
                         (pred_cnt[exit_idx] == 2 &&
                          ((pred_a[exit_idx] == h && pred_b[exit_idx] > exit_idx) ||
                           (pred_b[exit_idx] == h && pred_a[exit_idx] > exit_idx))));
        bool can_exit_trunc = is_two_blk && exit_dom;

        // Skip pure byte-store memset loops (`for (i=0; i<=N; i++) a[i] = C;`)
        // so the x64 backend's `rep stosb` memset recognizer still matches them.
        if (is_two_blk) {
            bool has_i8_store = false, has_load = false;
            for (size_t li = 0; li < lno; li++) {
                MLIR_OpHandle lop = MLIR_GetBlockOp(ctx, latch_blk, li);
                MLIR_OpType lot = MLIR_GetOpType(ctx, lop);
                if (lot == OP_TYPE_LLVM_LOAD) has_load = true;
                else if (lot == OP_TYPE_LLVM_STORE) {
                    MLIR_TypeHandle st = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, lop, 0));
                    if (MLIR_GetTypeKind(ctx, st) == MLIR_TYPE_KIND_INTEGER &&
                        MLIR_GetTypeWidth(ctx, st) == 8) has_i8_store = true;
                }
            }
            for (size_t hi = 0; hi < hno; hi++)
                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, hblk, hi)) == OP_TYPE_LLVM_LOAD) has_load = true;
            if (has_i8_store && !has_load) continue;
        }

        for (size_t a = 0; a < hna; a++) {
            MLIR_ValueHandle iv = MLIR_GetBlockArg(ctx, hblk, a);
            MLIR_TypeHandle iv_ty = MLIR_GetValueType(ctx, iv);
            if (MLIR_GetTypeKind(ctx, iv_ty) != MLIR_TYPE_KIND_INTEGER ||
                MLIR_GetTypeWidth(ctx, iv_ty) != 32) continue;

            MLIR_ValueHandle iv_next = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, a);
            MLIR_OpHandle iv_step_op = MLIR_GetValueDefiningOp(ctx, iv_next);
            if (iv_step_op == MLIR_INVALID_HANDLE) continue;
            MLIR_OpType st_ty = MLIR_GetOpType(ctx, iv_step_op);
            if (st_ty != OP_TYPE_LLVM_ADD && st_ty != OP_TYPE_LLVM_SUB) continue;
            // Must be defined in latch_blk and compute iv +- 1.
            bool in_latch = false;
            for (size_t li = 0; li + 1 < lno; li++)
                if (MLIR_GetBlockOp(ctx, latch_blk, li) == iv_step_op) { in_latch = true; break; }
            if (!in_latch) continue;
            int64_t step_c = 0;
            if (MLIR_GetOpOperand(ctx, iv_step_op, 0) != iv ||
                !cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, iv_step_op, 1), &step_c, NULL))
                continue;
            int64_t step = (st_ty == OP_TYPE_LLVM_ADD) ? cf_sext(step_c, 32) : -cf_sext(step_c, 32);
            if (step != 1 && step != -1) continue;

            // Check if iv_init is constant 0 (needed for non-const slt/ult bound widening).
            MLIR_ValueHandle iv_init_chk = MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, a);
            int64_t init_c_chk = 0;
            bool is_zero_init = cf_get_int_const(ctx, iv_init_chk, &init_c_chk, NULL) && init_c_chk == 0;

            // Verify all uses of `iv` and `iv_next` across the function.
            bool ok = true;
            bool saw_ult = false, saw_signed_ext = false;
            size_t gep_or_sext = 0;
            bool has_outside = false;
            for (size_t b = 0; b < nb && ok; b++) {
                size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                bool in_2blk = is_two_blk && (b == h || b == latch_idx);
                for (size_t oi = 0; oi < no && ok; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    bool uses_iv = false, uses_next = false;
                    for (size_t k = 0; k < nop; k++) {
                        MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                        if (ov == iv) uses_iv = true;
                        if (ov == iv_next) uses_next = true;
                    }
                    size_t nsu = MLIR_GetOpNumSuccessors(ctx, op);
                    bool succ_iv = false, succ_next = false;
                    for (size_t si = 0; si < nsu; si++) {
                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                        for (size_t k = 0; k < nso; k++) {
                            MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                            if (ov == iv) succ_iv = true;
                            if (ov == iv_next && !(op == bterm && si == 0 && k == a)) succ_next = true;
                        }
                    }
                    if (uses_next || succ_next) { ok = false; break; }
                    if (!uses_iv && !succ_iv) continue;
                    if (op == iv_step_op) continue;
                    if (is_two_blk && !in_2blk) {
                        if (!can_exit_trunc) { ok = false; break; }
                        has_outside = true;
                        continue;
                    }
                    if (succ_iv) { ok = false; break; }
                    if (ot == OP_TYPE_LLVM_GEP) {
                        if (MLIR_GetOpOperand(ctx, op, 0) == iv) { ok = false; break; }
                        gep_or_sext++;
                    } else if (ot == OP_TYPE_LLVM_SEXT) {
                        MLIR_TypeHandle rt = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0));
                        if (MLIR_GetTypeKind(ctx, rt) != MLIR_TYPE_KIND_INTEGER ||
                            MLIR_GetTypeWidth(ctx, rt) != 64) { ok = false; break; }
                        saw_signed_ext = true;
                        gep_or_sext++;
                    } else if (ot == OP_TYPE_LLVM_ZEXT) {
                        MLIR_TypeHandle rt = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0));
                        if (!is_zero_init || step != 1 ||
                            MLIR_GetTypeKind(ctx, rt) != MLIR_TYPE_KIND_INTEGER ||
                            MLIR_GetTypeWidth(ctx, rt) != 64) { ok = false; break; }
                        gep_or_sext++;
                    } else if (ot == OP_TYPE_LLVM_ICMP) {
                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
                        bool iv_on_lhs = (MLIR_GetOpOperand(ctx, op, 0) == iv);
                        MLIR_ValueHandle other = iv_on_lhs ? MLIR_GetOpOperand(ctx, op, 1) : MLIR_GetOpOperand(ctx, op, 0);
                        int64_t bc = 0;
                        if (pred >= 2 && pred <= 5 && cf_get_int_const(ctx, other, &bc, NULL)) {
                            int64_t sbc = cf_sext(bc, 32);
                            if (sbc <= -2147483647ll || sbc >= 2147483647ll) { ok = false; break; }
                        } else if ((pred == 2 || pred == 6) && iv_on_lhs && is_zero_init && step == 1) {
                            // Loop-invariant non-const upper bound `iv < N` (signed slt or unsigned ult)
                            // guarding entry into the loop body (either 2-block loop or 3-block early-exit loop).
                            bool hdr_guard = (b == h &&
                                              MLIR_GetOpResult(ctx, op, 0) == MLIR_GetOpOperand(ctx, hterm, 0));
                            bool s0_to_latch = false;
                            if (hdr_guard) {
                                MLIR_BlockHandle hs0 = MLIR_GetOpSuccessor(ctx, hterm, 0);
                                if (hs0 == latch_blk) {
                                    s0_to_latch = true;
                                } else {
                                    size_t s0no = MLIR_GetBlockNumOps(ctx, hs0);
                                    if (s0no > 0) {
                                        MLIR_OpHandle s0t = MLIR_GetBlockOp(ctx, hs0, s0no - 1);
                                        for (size_t si = 0; si < MLIR_GetOpNumSuccessors(ctx, s0t); si++)
                                            if (MLIR_GetOpSuccessor(ctx, s0t, si) == latch_blk)
                                                s0_to_latch = true;
                                    }
                                }
                            }
                            bool other_inv = false;
                            if (is_two_blk) {
                                other_inv = true;
                                MLIR_OpHandle odef = MLIR_GetValueDefiningOp(ctx, other);
                                if (odef == MLIR_INVALID_HANDLE) {
                                    for (size_t ha = 0; ha < hna; ha++)
                                        if (MLIR_GetBlockArg(ctx, hblk, ha) == other) { other_inv = false; break; }
                                } else {
                                    for (size_t k = 0; k < hno && other_inv; k++)
                                        if (MLIR_GetBlockOp(ctx, hblk, k) == odef) other_inv = false;
                                    for (size_t k = 0; k < lno && other_inv; k++)
                                        if (MLIR_GetBlockOp(ctx, latch_blk, k) == odef) other_inv = false;
                                }
                            } else if (s0_to_latch) {
                                MLIR_OpHandle odef = MLIR_GetValueDefiningOp(ctx, other);
                                if (odef == MLIR_INVALID_HANDLE) {
                                    for (size_t ea = 0; ea < MLIR_GetBlockNumArgs(ctx, blks[0]); ea++)
                                        if (MLIR_GetBlockArg(ctx, blks[0], ea) == other) { other_inv = true; break; }
                                    for (size_t pa = 0; !other_inv && pa < MLIR_GetBlockNumArgs(ctx, pre_blk); pa++)
                                        if (MLIR_GetBlockArg(ctx, pre_blk, pa) == other) { other_inv = true; break; }
                                } else {
                                    for (size_t k = 0; k < pno; k++)
                                        if (MLIR_GetBlockOp(ctx, pre_blk, k) == odef) { other_inv = true; break; }
                                    size_t e0n = MLIR_GetBlockNumOps(ctx, blks[0]);
                                    for (size_t k = 0; !other_inv && k < e0n; k++)
                                        if (MLIR_GetBlockOp(ctx, blks[0], k) == odef) { other_inv = true; break; }
                                }
                            }
                            if (!other_inv) { ok = false; break; }
                            if (pred == 6) saw_ult = true;
                        } else {
                            ok = false; break;
                        }
                    } else {
                        ok = false; break;
                    }
                }
            }
            if (!ok || gep_or_sext == 0 || (saw_ult && saw_signed_ext)) continue;

            // Widen! Add `iv64` block arg to hblk.
            MLIR_ValueHandle iv64 = MLIR_AddBlockArgument(ctx, hblk, i64_ty, MLIR_INVALID_HANDLE);
            // Preheader: iv64_init = sext(iv_init) -> i64
            // If pre_blk is itself a loop header (pred_cnt == 2 with a backedge) and
            // iv_init is not defined in pre_blk, hoist the sext into pre_blk's own entry
            // predecessor so we don't inject instructions into an adjacent inner loop!
            MLIR_ValueHandle iv_init = MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, a);
            MLIR_BlockHandle sext_blk = pre_blk;
            if (pred_cnt[pre_idx] == 2) {
                size_t pp = nb;
                if (pred_a[pre_idx] < pre_idx && pred_b[pre_idx] > pre_idx) pp = pred_a[pre_idx];
                else if (pred_b[pre_idx] < pre_idx && pred_a[pre_idx] > pre_idx) pp = pred_b[pre_idx];
                if (pp < nb) {
                    bool def_in_pre = false;
                    MLIR_OpHandle idop = MLIR_GetValueDefiningOp(ctx, iv_init);
                    if (idop == MLIR_INVALID_HANDLE) {
                        for (size_t pa = 0; pa < MLIR_GetBlockNumArgs(ctx, pre_blk); pa++)
                            if (MLIR_GetBlockArg(ctx, pre_blk, pa) == iv_init) { def_in_pre = true; break; }
                    } else {
                        for (size_t pi = 0; pi < pno; pi++)
                            if (MLIR_GetBlockOp(ctx, pre_blk, pi) == idop) { def_in_pre = true; break; }
                    }
                    if (!def_in_pre) sext_blk = blks[pp];
                }
            }
            size_t p_ins = MLIR_GetBlockNumOps(ctx, sext_blk) - 1;
            MLIR_OpHandle sterm = MLIR_GetBlockOp(ctx, sext_blk, p_ins);
            if (MLIR_GetOpType(ctx, sterm) == OP_TYPE_LLVM_COND_BR && p_ins > 0) {
                MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, sext_blk, p_ins - 1);
                if (MLIR_GetOpType(ctx, prev) == OP_TYPE_LLVM_ICMP &&
                    MLIR_GetOpResult(ctx, prev, 0) == MLIR_GetOpOperand(ctx, sterm, 0))
                    p_ins--;
            }
            MLIR_ValueHandle iv64_init;
            int64_t init_c = 0;
            if (cf_get_int_const(ctx, iv_init, &init_c, NULL)) {
                iv64_init = cf_make_int_const(ctx, sext_blk, p_ins, i64_ty, cf_sext(init_c, 32));
            } else {
                MLIR_OpSpec ssp;
                memset(&ssp, 0, sizeof(ssp));
                ssp.type = OP_TYPE_LLVM_SEXT;
                ssp.operands = &iv_init; ssp.n_operands = 1;
                ssp.result_types = &i64_ty; ssp.n_results = 1;
                MLIR_OpHandle sop = MLIR_CreateOpFromSpec(ctx, &ssp);
                MLIR_InsertBlockOpAtIndex(ctx, sext_blk, sop, p_ins);
                iv64_init = MLIR_GetOpResult(ctx, sop, 0);
            }
            {
                MLIR_ValueHandle new_pargs[8];
                for (size_t ha = 0; ha < hna; ha++)
                    new_pargs[ha] = MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, ha);
                new_pargs[hna] = iv64_init;
                MLIR_SetOpSuccessorOperands(ctx, pterm, pre_si, new_pargs, hna + 1);
            }
            // Latch: iv64_next = add(iv64, step) -> i64
            size_t l_ins = MLIR_GetBlockNumOps(ctx, latch_blk) - 1;
            MLIR_ValueHandle c_step = cf_make_int_const(ctx, latch_blk, l_ins, i64_ty, step);
            MLIR_ValueHandle aops[2] = { iv64, c_step };
            MLIR_OpSpec asp;
            memset(&asp, 0, sizeof(asp));
            asp.type = OP_TYPE_LLVM_ADD;
            asp.operands = aops; asp.n_operands = 2;
            asp.result_types = &i64_ty; asp.n_results = 1;
            MLIR_OpHandle add64 = MLIR_CreateOpFromSpec(ctx, &asp);
            MLIR_InsertBlockOpAtIndex(ctx, latch_blk, add64, l_ins + 1);
            {
                MLIR_ValueHandle dead_zero = cf_make_int_const(ctx, latch_blk, l_ins, iv_ty, 0);
                MLIR_ValueHandle new_bargs[8];
                for (size_t ha = 0; ha < hna; ha++)
                    new_bargs[ha] = (ha == a) ? dead_zero : MLIR_GetOpSuccessorOperand(ctx, bterm, 0, ha);
                new_bargs[hna] = MLIR_GetOpResult(ctx, add64, 0);
                MLIR_SetOpSuccessorOperands(ctx, bterm, 0, new_bargs, hna + 1);
            }
            MLIR_EraseOp(ctx, iv_step_op);

            // If there are outside uses (2-block loop), emit `trunc i64 iv64 -> i32` in exit_blk
            // (or in exit_blk's single-pred exit if exit_blk is itself a loop header that doesn't use iv!).
            MLIR_ValueHandle iv_trunc = MLIR_INVALID_HANDLE;
            if (has_outside) {
                MLIR_BlockHandle trunc_blk = blks[exit_idx];
                if (pred_cnt[exit_idx] == 2) {
                    bool used_in_exit = false;
                    size_t eno = MLIR_GetBlockNumOps(ctx, trunc_blk);
                    for (size_t ei = 0; ei < eno && !used_in_exit; ei++) {
                        MLIR_OpHandle eop = MLIR_GetBlockOp(ctx, trunc_blk, ei);
                        for (size_t k = 0; k < MLIR_GetOpNumOperands(ctx, eop); k++)
                            if (MLIR_GetOpOperand(ctx, eop, k) == iv) used_in_exit = true;
                        for (size_t si = 0; si < MLIR_GetOpNumSuccessors(ctx, eop); si++)
                            for (size_t k = 0; k < MLIR_GetOpNumSuccessorOperands(ctx, eop, si); k++)
                                if (MLIR_GetOpSuccessorOperand(ctx, eop, si, k) == iv) used_in_exit = true;
                    }
                    if (!used_in_exit && eno > 0) {
                        MLIR_OpHandle eterm = MLIR_GetBlockOp(ctx, trunc_blk, eno - 1);
                        if (MLIR_GetOpType(ctx, eterm) == OP_TYPE_LLVM_COND_BR) {
                            for (size_t si = 0; si < 2; si++) {
                                MLIR_BlockHandle es = MLIR_GetOpSuccessor(ctx, eterm, si);
                                size_t esi = nb;
                                uintptr_t ek = (uintptr_t)es;
                                size_t eslot = (ek * 1099511628211ull) & bhmask;
                                while (bhk[eslot]) { if (bhk[eslot] == ek) { esi = bhv[eslot]; break; } eslot = (eslot + 1) & bhmask; }
                                if (esi < nb && pred_cnt[esi] == 1 && esi != pred_a[exit_idx] && esi != pred_b[exit_idx]) {
                                    trunc_blk = es;
                                    break;
                                }
                            }
                        }
                    }
                }
                MLIR_OpSpec tsp;
                memset(&tsp, 0, sizeof(tsp));
                tsp.type = OP_TYPE_LLVM_TRUNC;
                tsp.operands = &iv64; tsp.n_operands = 1;
                tsp.result_types = &iv_ty; tsp.n_results = 1;
                MLIR_OpHandle top = MLIR_CreateOpFromSpec(ctx, &tsp);
                MLIR_InsertBlockOpAtIndex(ctx, trunc_blk, top, 0);
                iv_trunc = MLIR_GetOpResult(ctx, top, 0);
            }

            // Rewrite all uses of `iv`.
            MLIR_ValueHandle widened_lim32 = MLIR_INVALID_HANDLE;
            MLIR_ValueHandle widened_lim64 = MLIR_INVALID_HANDLE;
            for (size_t b = 0; b < nb; b++) {
                bool in_2blk = is_two_blk && (b == h || b == latch_idx);
                for (size_t oi = 0; oi < MLIR_GetBlockNumOps(ctx, blks[b]); ) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                    if (op == bterm) { oi++; continue; }
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    if (is_two_blk && !in_2blk) {
                        size_t nop = MLIR_GetOpNumOperands(ctx, op);
                        for (size_t k = 0; k < nop; k++)
                            if (MLIR_GetOpOperand(ctx, op, k) == iv)
                                MLIR_SetOpOperand(ctx, op, k, iv_trunc);
                        size_t nsu = MLIR_GetOpNumSuccessors(ctx, op);
                        for (size_t si = 0; si < nsu; si++) {
                            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                            bool ch = false;
                            for (size_t k = 0; k < nso; k++)
                                if (MLIR_GetOpSuccessorOperand(ctx, op, si, k) == iv) ch = true;
                            if (ch) {
                                MLIR_ValueHandle *sv = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                                for (size_t k = 0; k < nso; k++) {
                                    MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                                    sv[k] = (ov == iv) ? iv_trunc : ov;
                                }
                                MLIR_SetOpSuccessorOperands(ctx, op, si, sv, nso);
                                free(sv);
                            }
                        }
                        oi++; continue;
                    }
                    if (ot == OP_TYPE_LLVM_GEP) {
                        size_t nop = MLIR_GetOpNumOperands(ctx, op);
                        for (size_t k = 1; k < nop; k++)
                            if (MLIR_GetOpOperand(ctx, op, k) == iv)
                                MLIR_SetOpOperand(ctx, op, k, iv64);
                        oi++; continue;
                    }
                    if ((ot == OP_TYPE_LLVM_SEXT || ot == OP_TYPE_LLVM_ZEXT) &&
                        MLIR_GetOpOperand(ctx, op, 0) == iv) {
                        MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, op, 0), iv64);
                        MLIR_EraseOp(ctx, op);
                        continue;
                    }
                    if (ot == OP_TYPE_LLVM_ICMP &&
                        (MLIR_GetOpOperand(ctx, op, 0) == iv || MLIR_GetOpOperand(ctx, op, 1) == iv)) {
                        size_t iv_pos = (MLIR_GetOpOperand(ctx, op, 0) == iv) ? 0 : 1;
                        MLIR_ValueHandle other = MLIR_GetOpOperand(ctx, op, 1 - iv_pos);
                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
                        int64_t bc = 0;
                        if (cf_get_int_const(ctx, other, &bc, NULL)) {
                            int64_t cval = (pred == 6) ? (int64_t)((uint64_t)bc & 0xffffffffull) : cf_sext(bc, 32);
                            MLIR_ValueHandle c64 = cf_make_int_const(ctx, blks[b], oi, i64_ty, cval);
                            MLIR_SetOpOperand(ctx, op, iv_pos, iv64);
                            MLIR_SetOpOperand(ctx, op, 1 - iv_pos, c64);
                            oi += 2; continue;
                        } else {
                            // Hoist sext/zext of loop-invariant bound `other` into `pre_blk`.
                            size_t pins = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
                            MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
                            bsp.type = (pred == 6) ? OP_TYPE_LLVM_ZEXT : OP_TYPE_LLVM_SEXT;
                            bsp.operands = &other; bsp.n_operands = 1;
                            bsp.result_types = &i64_ty; bsp.n_results = 1;
                            MLIR_OpHandle bop = MLIR_CreateOpFromSpec(ctx, &bsp);
                            MLIR_InsertBlockOpAtIndex(ctx, pre_blk, bop, pins);
                            MLIR_ValueHandle bres = MLIR_GetOpResult(ctx, bop, 0);
                            widened_lim32 = other;
                            widened_lim64 = bres;
                            MLIR_SetOpOperand(ctx, op, iv_pos, iv64);
                            MLIR_SetOpOperand(ctx, op, 1 - iv_pos, bres);
                            oi++; continue;
                        }
                    }
                    oi++;
                }
            }
            hna++;

            // Peel iteration 0 of 3-block read-only early-exit `for (i = 0; i < N; i++)`
            // scan loops (e.g. byte-wise compare loops where `N` is small or loaded from
            // memory). Peeling `i = 0` issues `base[0]` loads immediately in parallel with
            // `N`, lets load-CSE eliminate duplicate `base[0]` reloads on the early-exit
            // path, and avoids loop overhead completely when `N == 1` or byte 0 differs.
            bool peeled_iter0 = false;
            if (!is_two_blk && !has_outside && is_zero_init && step == 1 && !saw_ult &&
                widened_lim64 != MLIR_INVALID_HANDLE) {
                MLIR_BlockHandle hs0 = MLIR_GetOpSuccessor(ctx, hterm, 0);
                MLIR_BlockHandle hs1 = MLIR_GetOpSuccessor(ctx, hterm, 1);
                size_t body_si = 2;
                MLIR_BlockHandle body_blk = MLIR_INVALID_HANDLE, exit_blk = MLIR_INVALID_HANDLE;
                size_t body_idx = nb;
                for (size_t si = 0; si < 2; si++) {
                    MLIR_BlockHandle cand = (si == 0) ? hs0 : hs1;
                    uintptr_t ck = (uintptr_t)cand;
                    size_t cs = (ck * 1099511628211ull) & bhmask;
                    size_t ci = nb;
                    while (bhk[cs]) { if (bhk[cs] == ck) { ci = bhv[cs]; break; } cs = (cs + 1) & bhmask; }
                    if (ci < nb && pred_cnt[ci] == 1 && MLIR_GetBlockNumArgs(ctx, cand) == 0 &&
                        MLIR_GetOpNumSuccessorOperands(ctx, hterm, si) == 0) {
                        size_t cno = MLIR_GetBlockNumOps(ctx, cand);
                        if (cno >= 2 && cno <= 16) {
                            MLIR_OpHandle ct = MLIR_GetBlockOp(ctx, cand, cno - 1);
                            if (MLIR_GetOpType(ctx, ct) == OP_TYPE_LLVM_COND_BR &&
                                (MLIR_GetOpSuccessor(ctx, ct, 0) == latch_blk ||
                                 MLIR_GetOpSuccessor(ctx, ct, 1) == latch_blk)) {
                                body_si = si;
                                body_blk = cand;
                                body_idx = ci;
                                exit_blk = (si == 0) ? hs1 : hs0;
                                break;
                            }
                        }
                    }
                }
                if (body_si < 2 && body_blk != MLIR_INVALID_HANDLE && exit_blk != MLIR_INVALID_HANDLE &&
                    pred_cnt[latch_idx] == 1 && MLIR_GetBlockNumArgs(ctx, latch_blk) == 0) {
                    // Verify `hblk` only computes `cmp_op` (slt iv64, widened_lim64) + constants,
                    // `body_blk` is read-only (no stores/calls/allocas), and `latch_blk` only
                    // advances `iv64` while keeping other `hblk` args invariant.
                    bool p_ok = true;
                    MLIR_OpHandle h_cmp = MLIR_INVALID_HANDLE;
                    size_t h_cur_no = MLIR_GetBlockNumOps(ctx, hblk);
                    for (size_t hi = 0; hi + 1 < h_cur_no; hi++) {
                        MLIR_OpHandle hop = MLIR_GetBlockOp(ctx, hblk, hi);
                        MLIR_OpType hot = MLIR_GetOpType(ctx, hop);
                        if (hot == OP_TYPE_LLVM_ICMP && h_cmp == MLIR_INVALID_HANDLE &&
                            MLIR_GetOpResult(ctx, hop, 0) == MLIR_GetOpOperand(ctx, hterm, 0) &&
                            MLIR_GetOpOperand(ctx, hop, 0) == iv64 &&
                            MLIR_GetOpOperand(ctx, hop, 1) == widened_lim64) {
                            MLIR_AttributeHandle hpa = MLIR_GetOpAttr(ctx, hop, MLIR_KEY_PREDICATE);
                            if (hpa && MLIR_GetAttributeInteger(ctx, hpa) == 2 /*slt*/) h_cmp = hop;
                            else { p_ok = false; break; }
                        } else if (hot == OP_TYPE_LLVM_MLIR_CONSTANT || hot == OP_TYPE_LLVM_MLIR_ZERO) {
                            continue;
                        } else {
                            p_ok = false; break;
                        }
                    }
                    if (h_cmp == MLIR_INVALID_HANDLE || body_si != 0) p_ok = false;
                    // Verify `body_blk` is read-only and has 0 succ operands on its edge to `latch_blk`.
                    size_t bno_p = MLIR_GetBlockNumOps(ctx, body_blk);
                    MLIR_OpHandle bterm_p = MLIR_GetBlockOp(ctx, body_blk, bno_p - 1);
                    size_t latch_si = (MLIR_GetOpSuccessor(ctx, bterm_p, 0) == latch_blk) ? 0 : 1;
                    if (MLIR_GetOpNumSuccessorOperands(ctx, bterm_p, latch_si) != 0) p_ok = false;
                    for (size_t bi = 0; bi + 1 < bno_p && p_ok; bi++) {
                        MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, body_blk, bi);
                        MLIR_OpType bot = MLIR_GetOpType(ctx, bop);
                        if (bot == OP_TYPE_LLVM_STORE || bot == OP_TYPE_LLVM_CALL ||
                            bot == OP_TYPE_FUNC_CALL || bot == OP_TYPE_LLVM_ALLOCA ||
                            bot == OP_TYPE_LLVM_UNREACHABLE) {
                            p_ok = false; break;
                        }
                    }
                    // Verify `latch_blk` only updates `iv64` via `add64` and passes either
                    // invariant `hblk` args, `body_blk`-defined values, or constants.
                    size_t cur_hna = MLIR_GetBlockNumArgs(ctx, hblk);
                    if (cur_hna > 8 || MLIR_GetOpNumSuccessorOperands(ctx, bterm, 0) != cur_hna ||
                        MLIR_GetOpNumSuccessorOperands(ctx, pterm, pre_si) != cur_hna)
                        p_ok = false;
                    MLIR_ValueHandle init_hargs[8];
                    MLIR_ValueHandle latch_hargs[8];
                    if (p_ok) {
                        for (size_t k = 0; k < cur_hna; k++) {
                            init_hargs[k] = MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, k);
                            MLIR_ValueHandle harg = MLIR_GetBlockArg(ctx, hblk, k);
                            MLIR_ValueHandle larg = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, k);
                            latch_hargs[k] = larg;
                            if (k == cur_hna - 1) {
                                if (harg != iv64 || larg != MLIR_GetOpResult(ctx, add64, 0)) { p_ok = false; break; }
                            } else if (k != a && larg != harg) {
                                MLIR_OpHandle ld = MLIR_GetValueDefiningOp(ctx, larg);
                                int64_t lc = 0;
                                bool ok_l = false;
                                if (ld != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, ld) == body_blk)
                                    ok_l = true;
                                else if (cf_get_int_const(ctx, larg, &lc, NULL))
                                    ok_l = true;
                                if (!ok_l) { p_ok = false; break; }
                            }
                        }
                    }
                    // Verify `exit_blk` edge operands are not defined inside `hblk` (except hblk args).
                    size_t exit_nso = MLIR_GetOpNumSuccessorOperands(ctx, hterm, 1);
                    if (exit_nso > 8) p_ok = false;
                    MLIR_ValueHandle orig_exit_args[8];
                    bool orig_exit_is_hconst[8];
                    int64_t orig_exit_cval[8];
                    MLIR_ValueHandle peel_exit_args[8];
                    bool can_dowhile = true;
                    if (p_ok) {
                        MLIR_ValueHandle hcmp_v = MLIR_GetOpResult(ctx, h_cmp, 0);
                        for (size_t bb = 0; bb < nb && can_dowhile; bb++) {
                            size_t bbno = MLIR_GetBlockNumOps(ctx, blks[bb]);
                            for (size_t oi = 0; oi < bbno && can_dowhile; oi++) {
                                MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blks[bb], oi);
                                if (uop == hterm) continue;
                                size_t unop = MLIR_GetOpNumOperands(ctx, uop);
                                for (size_t m = 0; m < unop; m++)
                                    if (MLIR_GetOpOperand(ctx, uop, m) == hcmp_v) { can_dowhile = false; break; }
                                if (oi + 1 == bbno && can_dowhile) {
                                    size_t uns = MLIR_GetOpNumSuccessors(ctx, uop);
                                    for (size_t si = 0; si < uns && can_dowhile; si++) {
                                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, uop, si);
                                        for (size_t m = 0; m < nso; m++)
                                            if (MLIR_GetOpSuccessorOperand(ctx, uop, si, m) == hcmp_v) { can_dowhile = false; break; }
                                    }
                                }
                            }
                        }
                        for (size_t k = 0; k < exit_nso; k++) {
                            MLIR_ValueHandle ev = MLIR_GetOpSuccessorOperand(ctx, hterm, 1, k);
                            orig_exit_args[k] = ev;
                            orig_exit_is_hconst[k] = false;
                            orig_exit_cval[k] = 0;
                            if (ev == MLIR_GetBlockArg(ctx, hblk, a)) can_dowhile = false;
                            MLIR_OpHandle ed = MLIR_GetValueDefiningOp(ctx, ev);
                            if (ed != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, ed) == hblk) {
                                int64_t ec = 0;
                                if (!cf_get_int_const(ctx, ev, &ec, NULL)) { p_ok = false; break; }
                                orig_exit_is_hconst[k] = true;
                                orig_exit_cval[k] = ec;
                                peel_exit_args[k] = ev; // constant to re-emit below
                            } else {
                                peel_exit_args[k] = ev;
                                for (size_t ha = 0; ha < cur_hna; ha++)
                                    if (MLIR_GetBlockArg(ctx, hblk, ha) == ev) { peel_exit_args[k] = init_hargs[ha]; break; }
                            }
                        }
                    }
                    // Verify `pterm` is BR or COND_BR.
                    MLIR_OpType ptt = MLIR_GetOpType(ctx, pterm);
                    if (ptt != OP_TYPE_LLVM_BR && ptt != OP_TYPE_LLVM_COND_BR) p_ok = false;
                    // Only peel when `body_blk` actually loads from a GEP using `iv64`, and collect
                    // any `body_blk`-defined values used outside `body_blk`/`latch_blk` so we can
                    // thread them as block args of `early_blk` (preserving SSA dominance!).
                    MLIR_BlockHandle early_blk = MLIR_GetOpSuccessor(ctx, bterm_p, 1 - latch_si);
                    size_t early_idx = nb;
                    {
                        uintptr_t ek = (uintptr_t)early_blk;
                        size_t es = (ek * 1099511628211ull) & bhmask;
                        while (bhk[es]) { if (bhk[es] == ek) { early_idx = bhv[es]; break; } es = (es + 1) & bhmask; }
                    }
                    bool has_iv_gep = false;
                    MLIR_ValueHandle body_lo[4];
                    size_t n_body_lo = 0;
                    for (size_t bi = 0; bi + 1 < bno_p && p_ok; bi++) {
                        MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, body_blk, bi);
                        if (MLIR_GetOpType(ctx, bop) == OP_TYPE_LLVM_GEP &&
                            MLIR_GetOpNumOperands(ctx, bop) == 2 &&
                            MLIR_GetOpOperand(ctx, bop, 1) == iv64)
                            has_iv_gep = true;
                        if (MLIR_GetOpNumResults(ctx, bop) == 1) {
                            MLIR_ValueHandle bv = MLIR_GetOpResult(ctx, bop, 0);
                            bool used_ext = false;
                            for (size_t bb = 0; bb < nb && p_ok; bb++) {
                                if (bb == body_idx) continue;
                                size_t bbno = MLIR_GetBlockNumOps(ctx, blks[bb]);
                                for (size_t oi = 0; oi < bbno; oi++) {
                                    MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blks[bb], oi);
                                    size_t unop = MLIR_GetOpNumOperands(ctx, uop);
                                    for (size_t m = 0; m < unop; m++) {
                                        if (MLIR_GetOpOperand(ctx, uop, m) == bv) {
                                            if (bb == latch_idx) { p_ok = false; break; }
                                            used_ext = true;
                                        }
                                    }
                                    if (!p_ok) break;
                                    if (oi + 1 == bbno && bb != latch_idx) {
                                        size_t uns = MLIR_GetOpNumSuccessors(ctx, uop);
                                        for (size_t si = 0; si < uns; si++) {
                                            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, uop, si);
                                            for (size_t m = 0; m < nso; m++)
                                                if (MLIR_GetOpSuccessorOperand(ctx, uop, si, m) == bv) used_ext = true;
                                        }
                                    }
                                }
                            }
                            if (used_ext) {
                                if (early_idx >= nb || pred_cnt[early_idx] != 1 || n_body_lo >= 4) {
                                    p_ok = false; break;
                                }
                                body_lo[n_body_lo++] = bv;
                            }
                        }
                    }
                    if (p_ok && has_iv_gep) {
                        // Thread `body_lo[0..n_body_lo-1]` as new block args of `early_blk`
                        // before cloning `peel_body`, replacing all external uses with the new args.
                        size_t orig_early_nso = MLIR_GetOpNumSuccessorOperands(ctx, bterm_p, 1 - latch_si);
                        if (orig_early_nso + n_body_lo > 8) continue;
                        if (n_body_lo > 0) {
                            MLIR_ValueHandle new_e_sops[8];
                            for (size_t k = 0; k < orig_early_nso; k++)
                                new_e_sops[k] = MLIR_GetOpSuccessorOperand(ctx, bterm_p, 1 - latch_si, k);
                            for (size_t m = 0; m < n_body_lo; m++) {
                                MLIR_ValueHandle ba = MLIR_AddBlockArgument(
                                    ctx, early_blk, MLIR_GetValueType(ctx, body_lo[m]), MLIR_INVALID_HANDLE);
                                for (size_t bb = 0; bb < nb; bb++) {
                                    if (bb == body_idx || bb == latch_idx) continue;
                                    size_t bbno = MLIR_GetBlockNumOps(ctx, blks[bb]);
                                    for (size_t oi = 0; oi < bbno; oi++) {
                                        MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blks[bb], oi);
                                        size_t unop = MLIR_GetOpNumOperands(ctx, uop);
                                        for (size_t k = 0; k < unop; k++)
                                            if (MLIR_GetOpOperand(ctx, uop, k) == body_lo[m])
                                                MLIR_SetOpOperand(ctx, uop, k, ba);
                                        if (oi + 1 == bbno) {
                                            size_t uns = MLIR_GetOpNumSuccessors(ctx, uop);
                                            for (size_t si = 0; si < uns; si++) {
                                                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, uop, si);
                                                bool any_m = false;
                                                for (size_t k = 0; k < nso; k++)
                                                    if (MLIR_GetOpSuccessorOperand(ctx, uop, si, k) == body_lo[m]) { any_m = true; break; }
                                                if (any_m) {
                                                    MLIR_ValueHandle *sbuf = (MLIR_ValueHandle *)malloc(nso * sizeof(MLIR_ValueHandle));
                                                    for (size_t k = 0; k < nso; k++) {
                                                        MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, uop, si, k);
                                                        sbuf[k] = (sv == body_lo[m]) ? ba : sv;
                                                    }
                                                    MLIR_SetOpSuccessorOperands(ctx, uop, si, sbuf, nso);
                                                    free(sbuf);
                                                }
                                            }
                                        }
                                    }
                                }
                                new_e_sops[orig_early_nso + m] = body_lo[m];
                            }
                            MLIR_SetOpSuccessorOperands(ctx, bterm_p, 1 - latch_si, new_e_sops, orig_early_nso + n_body_lo);
                        }
                        MLIR_BlockHandle peel_chk = MLIR_CreateBlock(ctx);
                        MLIR_BlockHandle peel_body = MLIR_CreateBlock(ctx);
                        MLIR_InsertRegionBlockBefore(ctx, reg, peel_chk, hblk);
                        MLIR_InsertRegionBlockBefore(ctx, reg, peel_body, hblk);

                        // Build `peel_chk`: if (0 < widened_lim64) goto peel_body else goto exit_blk(init...).
                        // When `widened_lim32` is provably non-negative (e.g. zext i8/i16 -> i32),
                        // `0 < widened_lim64` simplifies to `widened_lim64 != 0` (single `cbz` on AArch64).
                        bool peel_lim_nonneg = false;
                        MLIR_OpHandle pldef = MLIR_GetValueDefiningOp(ctx, widened_lim32);
                        if (pldef != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, pldef) == OP_TYPE_LLVM_ZEXT) {
                            MLIR_TypeHandle pst = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, pldef, 0));
                            if (MLIR_GetTypeKind(ctx, pst) == MLIR_TYPE_KIND_INTEGER &&
                                MLIR_GetTypeWidth(ctx, pst) < 32)
                                peel_lim_nonneg = true;
                        }
                        MLIR_ValueHandle z64 = cf_make_int_const(ctx, peel_chk, 0, i64_ty, 0);
                        MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
                        MLIR_ValueHandle c0_ops[2] = {
                            peel_lim_nonneg ? widened_lim64 : z64,
                            peel_lim_nonneg ? z64 : widened_lim64
                        };
                        MLIR_NamedAttr pa_slt = MLIR_Named(MLIR_KEY_PREDICATE,
                            MLIR_CreateAttributeInteger(ctx, peel_lim_nonneg ? 1 /*ne*/ : 2 /*slt*/, i64_ty));
                        MLIR_OpSpec c0sp; memset(&c0sp, 0, sizeof(c0sp));
                        c0sp.type = OP_TYPE_LLVM_ICMP; c0sp.operands = c0_ops; c0sp.n_operands = 2;
                        c0sp.result_types = &i1_ty; c0sp.n_results = 1;
                        c0sp.attrs = &pa_slt; c0sp.n_attrs = 1;
                        MLIR_OpHandle c0op = MLIR_CreateOpFromSpec(ctx, &c0sp);
                        MLIR_AppendBlockOp(ctx, peel_chk, c0op);
                        for (size_t k = 0; k < exit_nso; k++) {
                            MLIR_OpHandle ed = MLIR_GetValueDefiningOp(ctx, peel_exit_args[k]);
                            if (ed != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, ed) == hblk) {
                                int64_t ec = 0;
                                cf_get_int_const(ctx, peel_exit_args[k], &ec, NULL);
                                peel_exit_args[k] = cf_make_int_const(ctx, peel_chk, MLIR_GetBlockNumOps(ctx, peel_chk),
                                                                      MLIR_GetValueType(ctx, peel_exit_args[k]), ec);
                            }
                        }
                        MLIR_ValueHandle pc_ops[12];
                        pc_ops[0] = MLIR_GetOpResult(ctx, c0op, 0);
                        for (size_t k = 0; k < exit_nso; k++) pc_ops[1 + k] = peel_exit_args[k];
                        MLIR_BlockHandle pc_succs[2] = { peel_body, exit_blk };
                        uint32_t pc_scnts[2] = { 0, (uint32_t)exit_nso };
                        MLIR_OpSpec pcbsp; memset(&pcbsp, 0, sizeof(pcbsp));
                        pcbsp.type = OP_TYPE_LLVM_COND_BR; pcbsp.operands = pc_ops; pcbsp.n_operands = 1 + exit_nso;
                        pcbsp.successors = pc_succs; pcbsp.n_successors = 2;
                        pcbsp.successor_operand_counts = pc_scnts;
                        MLIR_AppendBlockOp(ctx, peel_chk, MLIR_CreateOpFromSpec(ctx, &pcbsp));

                        // Build `peel_body`: clone `body_blk` ops with `iv64 -> z64` and `hblk args -> init_hargs`.
                        OptVMap pvmap;
                        opt_vmap_init(&pvmap, 32);
                        for (size_t k = 0; k < cur_hna; k++)
                            opt_vmap_put(&pvmap, MLIR_GetBlockArg(ctx, hblk, k),
                                         (k == cur_hna - 1) ? z64 : init_hargs[k]);
                        for (size_t bi = 0; bi + 1 < bno_p; bi++)
                            inl_clone_nonterm_op(ctx, MLIR_GetBlockOp(ctx, body_blk, bi), peel_body, &pvmap);

                        MLIR_ValueHandle next_hargs[8];
                        for (size_t k = 0; k < cur_hna; k++) {
                            if (k == cur_hna - 1) {
                                next_hargs[k] = MLIR_INVALID_HANDLE;
                            } else if (k == a) {
                                next_hargs[k] = init_hargs[k];
                            } else {
                                MLIR_ValueHandle larg = latch_hargs[k];
                                MLIR_OpHandle ld = MLIR_GetValueDefiningOp(ctx, larg);
                                int64_t lc = 0;
                                if (ld != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, ld) == latch_blk &&
                                    cf_get_int_const(ctx, larg, &lc, NULL)) {
                                    next_hargs[k] = cf_make_int_const(ctx, peel_body, MLIR_GetBlockNumOps(ctx, peel_body),
                                                                      MLIR_GetValueType(ctx, larg), lc);
                                } else {
                                    next_hargs[k] = opt_vmap_get(&pvmap, larg);
                                }
                            }
                        }

                        size_t early_nso = MLIR_GetOpNumSuccessorOperands(ctx, bterm_p, 1 - latch_si);
                        MLIR_ValueHandle pb_ops[20];
                        size_t pn = 0;
                        pb_ops[pn++] = opt_vmap_get(&pvmap, MLIR_GetOpOperand(ctx, bterm_p, 0));
                        MLIR_BlockHandle pb_succs[2];
                        uint32_t pb_scnts[2];
                        if (can_dowhile) {
                            // Convert the post-peel loop to a bottom-tested do-while loop:
                            //   peel_body -> peel_chk1 (`lim64 > 1 ? peel_enter : exit_blk`)
                            //   peel_enter -> hblk(iv=1) -> body_blk -> latch_blk (`iv+1 < lim64 ? hblk : exit_blk`)
                            // Avoids `mov iv, #1` on `N == 1` AND skips the redundant iter-1 header check on `N >= 2`!
                            MLIR_BlockHandle peel_chk1 = MLIR_CreateBlock(ctx);
                            MLIR_BlockHandle peel_enter = MLIR_CreateBlock(ctx);
                            MLIR_InsertRegionBlockBefore(ctx, reg, peel_chk1, hblk);
                            MLIR_InsertRegionBlockBefore(ctx, reg, peel_enter, hblk);

                            for (size_t si = 0; si < 2; si++) {
                                if (si == latch_si) {
                                    pb_succs[si] = peel_chk1;
                                    pb_scnts[si] = 0;
                                } else {
                                    pb_succs[si] = early_blk;
                                    pb_scnts[si] = (uint32_t)early_nso;
                                    for (size_t k = 0; k < early_nso; k++)
                                        pb_ops[pn++] = opt_vmap_get(&pvmap, MLIR_GetOpSuccessorOperand(ctx, bterm_p, si, k));
                                }
                            }
                            MLIR_OpSpec pbtsp; memset(&pbtsp, 0, sizeof(pbtsp));
                            pbtsp.type = OP_TYPE_LLVM_COND_BR; pbtsp.operands = pb_ops; pbtsp.n_operands = pn;
                            pbtsp.successors = pb_succs; pbtsp.n_successors = 2;
                            pbtsp.successor_operand_counts = pb_scnts;
                            MLIR_AppendBlockOp(ctx, peel_body, MLIR_CreateOpFromSpec(ctx, &pbtsp));
                            opt_vmap_free(&pvmap);

                            // Build `peel_chk1`: `if (widened_lim64 > 1) goto peel_enter else goto exit_blk(peel1_exit_args...)`.
                            MLIR_ValueHandle one64_chk = cf_make_int_const(ctx, peel_chk1, 0, i64_ty, 1);
                            MLIR_ValueHandle c1_ops[2] = { widened_lim64, one64_chk };
                            MLIR_NamedAttr pa_sgt = MLIR_Named(MLIR_KEY_PREDICATE,
                                MLIR_CreateAttributeInteger(ctx, 4 /*sgt*/, i64_ty));
                            MLIR_OpSpec c1sp; memset(&c1sp, 0, sizeof(c1sp));
                            c1sp.type = OP_TYPE_LLVM_ICMP; c1sp.operands = c1_ops; c1sp.n_operands = 2;
                            c1sp.result_types = &i1_ty; c1sp.n_results = 1;
                            c1sp.attrs = &pa_sgt; c1sp.n_attrs = 1;
                            MLIR_OpHandle c1op = MLIR_CreateOpFromSpec(ctx, &c1sp);
                            MLIR_AppendBlockOp(ctx, peel_chk1, c1op);

                            MLIR_ValueHandle p1_ops[12];
                            p1_ops[0] = MLIR_GetOpResult(ctx, c1op, 0);
                            for (size_t k = 0; k < exit_nso; k++) {
                                if (orig_exit_is_hconst[k]) {
                                    p1_ops[1 + k] = cf_make_int_const(ctx, peel_chk1, MLIR_GetBlockNumOps(ctx, peel_chk1),
                                                                      MLIR_GetValueType(ctx, orig_exit_args[k]), orig_exit_cval[k]);
                                } else {
                                    MLIR_ValueHandle pv = orig_exit_args[k];
                                    for (size_t ha = 0; ha < cur_hna; ha++) {
                                        if (MLIR_GetBlockArg(ctx, hblk, ha) == pv) {
                                            pv = (ha == cur_hna - 1) ? one64_chk : next_hargs[ha];
                                            break;
                                        }
                                    }
                                    p1_ops[1 + k] = pv;
                                }
                            }
                            MLIR_BlockHandle p1_succs[2] = { peel_enter, exit_blk };
                            uint32_t p1_scnts[2] = { 0, (uint32_t)exit_nso };
                            MLIR_OpSpec p1sp; memset(&p1sp, 0, sizeof(p1sp));
                            p1sp.type = OP_TYPE_LLVM_COND_BR; p1sp.operands = p1_ops; p1sp.n_operands = 1 + exit_nso;
                            p1sp.successors = p1_succs; p1sp.n_successors = 2;
                            p1sp.successor_operand_counts = p1_scnts;
                            MLIR_AppendBlockOp(ctx, peel_chk1, MLIR_CreateOpFromSpec(ctx, &p1sp));

                            // Build `peel_enter`: materialize `iv64 = 1` and enter `hblk(next_hargs...)`.
                            next_hargs[cur_hna - 1] = cf_make_int_const(ctx, peel_enter, 0, i64_ty, 1);
                            MLIR_AppendBlockOp(ctx, peel_enter, opt_create_br(ctx, hblk, next_hargs, cur_hna));

                            // Rewrite `latch_blk` terminator to bottom-test `add64 < widened_lim64`.
                            MLIR_ValueHandle add64_v = MLIR_GetOpResult(ctx, add64, 0);
                            MLIR_EraseOp(ctx, bterm);
                            MLIR_ValueHandle c2_ops[2] = { add64_v, widened_lim64 };
                            MLIR_NamedAttr pa_slt2 = MLIR_Named(MLIR_KEY_PREDICATE,
                                MLIR_CreateAttributeInteger(ctx, 2 /*slt*/, i64_ty));
                            MLIR_OpSpec c2sp; memset(&c2sp, 0, sizeof(c2sp));
                            c2sp.type = OP_TYPE_LLVM_ICMP; c2sp.operands = c2_ops; c2sp.n_operands = 2;
                            c2sp.result_types = &i1_ty; c2sp.n_results = 1;
                            c2sp.attrs = &pa_slt2; c2sp.n_attrs = 1;
                            MLIR_OpHandle c2op = MLIR_CreateOpFromSpec(ctx, &c2sp);
                            MLIR_AppendBlockOp(ctx, latch_blk, c2op);

                            MLIR_ValueHandle l_ops[20];
                            size_t ln = 0;
                            l_ops[ln++] = MLIR_GetOpResult(ctx, c2op, 0);
                            for (size_t k = 0; k < cur_hna; k++) l_ops[ln++] = latch_hargs[k];
                            for (size_t k = 0; k < exit_nso; k++) {
                                if (orig_exit_is_hconst[k]) {
                                    l_ops[ln++] = cf_make_int_const(ctx, latch_blk, MLIR_GetBlockNumOps(ctx, latch_blk),
                                                                    MLIR_GetValueType(ctx, orig_exit_args[k]), orig_exit_cval[k]);
                                } else {
                                    MLIR_ValueHandle lv = orig_exit_args[k];
                                    for (size_t ha = 0; ha < cur_hna; ha++) {
                                        if (MLIR_GetBlockArg(ctx, hblk, ha) == lv) { lv = latch_hargs[ha]; break; }
                                    }
                                    l_ops[ln++] = lv;
                                }
                            }
                            MLIR_BlockHandle l_succs[2] = { hblk, exit_blk };
                            uint32_t l_scnts[2] = { (uint32_t)cur_hna, (uint32_t)exit_nso };
                            MLIR_OpSpec lsp; memset(&lsp, 0, sizeof(lsp));
                            lsp.type = OP_TYPE_LLVM_COND_BR; lsp.operands = l_ops; lsp.n_operands = ln;
                            lsp.successors = l_succs; lsp.n_successors = 2;
                            lsp.successor_operand_counts = l_scnts;
                            MLIR_AppendBlockOp(ctx, latch_blk, MLIR_CreateOpFromSpec(ctx, &lsp));

                            // Simplify `hblk` to unconditional `br body_blk` (merged by simplify_cfg).
                            MLIR_EraseOp(ctx, hterm);
                            MLIR_EraseOp(ctx, h_cmp);
                            MLIR_AppendBlockOp(ctx, hblk, opt_create_br(ctx, body_blk, NULL, 0));
                        } else {
                            next_hargs[cur_hna - 1] = cf_make_int_const(ctx, peel_body, MLIR_GetBlockNumOps(ctx, peel_body), i64_ty, 1);
                            for (size_t si = 0; si < 2; si++) {
                                if (si == latch_si) {
                                    pb_succs[si] = hblk;
                                    pb_scnts[si] = (uint32_t)cur_hna;
                                    for (size_t k = 0; k < cur_hna; k++) pb_ops[pn++] = next_hargs[k];
                                } else {
                                    pb_succs[si] = early_blk;
                                    pb_scnts[si] = (uint32_t)early_nso;
                                    for (size_t k = 0; k < early_nso; k++)
                                        pb_ops[pn++] = opt_vmap_get(&pvmap, MLIR_GetOpSuccessorOperand(ctx, bterm_p, si, k));
                                }
                            }
                            MLIR_OpSpec pbtsp; memset(&pbtsp, 0, sizeof(pbtsp));
                            pbtsp.type = OP_TYPE_LLVM_COND_BR; pbtsp.operands = pb_ops; pbtsp.n_operands = pn;
                            pbtsp.successors = pb_succs; pbtsp.n_successors = 2;
                            pbtsp.successor_operand_counts = pb_scnts;
                            MLIR_AppendBlockOp(ctx, peel_body, MLIR_CreateOpFromSpec(ctx, &pbtsp));
                            opt_vmap_free(&pvmap);
                        }

                        // Retarget `pre_blk` edge `pre_si` from `hblk(init_hargs...)` to `peel_chk()`.
                        if (ptt == OP_TYPE_LLVM_BR) {
                            MLIR_EraseOp(ctx, pterm);
                            MLIR_AppendBlockOp(ctx, pre_blk, opt_create_br(ctx, peel_chk, NULL, 0));
                        } else {
                            MLIR_ValueHandle np_ops[20];
                            size_t npn = 0;
                            np_ops[npn++] = MLIR_GetOpOperand(ctx, pterm, 0);
                            MLIR_BlockHandle np_succs[2];
                            uint32_t np_scnts[2];
                            for (size_t si = 0; si < 2; si++) {
                                if (si == pre_si) {
                                    np_succs[si] = peel_chk;
                                    np_scnts[si] = 0;
                                } else {
                                    np_succs[si] = MLIR_GetOpSuccessor(ctx, pterm, si);
                                    size_t onso = MLIR_GetOpNumSuccessorOperands(ctx, pterm, si);
                                    np_scnts[si] = (uint32_t)onso;
                                    for (size_t k = 0; k < onso; k++)
                                        np_ops[npn++] = MLIR_GetOpSuccessorOperand(ctx, pterm, si, k);
                                }
                            }
                            MLIR_EraseOp(ctx, pterm);
                            MLIR_OpSpec nptsp; memset(&nptsp, 0, sizeof(nptsp));
                            nptsp.type = OP_TYPE_LLVM_COND_BR; nptsp.operands = np_ops; nptsp.n_operands = npn;
                            nptsp.successors = np_succs; nptsp.n_successors = 2;
                            nptsp.successor_operand_counts = np_scnts;
                            MLIR_AppendBlockOp(ctx, pre_blk, MLIR_CreateOpFromSpec(ctx, &nptsp));
                        }
                        peeled_iter0 = true;
                        break; // `pterm` replaced; done with this loop header
                    }
                }
            }

            // Negative-countdown strength reduction for early-exit `for (i = 0; i < N; i++)`
            // scan loops (`base[i]`): transform `i = 0..N-1` (`add + cmp + b.lt`) into
            // `k = -N..0`, `base_end = base + N`, `base_end[k]`, `adds k, #1; b.ne`.
            if (!peeled_iter0 && !is_two_blk && !has_outside && is_zero_init && step == 1 && !saw_ult &&
                widened_lim64 != MLIR_INVALID_HANDLE) {
                MLIR_OpHandle geps[4];
                size_t n_geps = 0;
                MLIR_OpHandle cmp_op = MLIR_INVALID_HANDLE;
                bool neg_ok = true;
                for (size_t b = 0; b < nb && neg_ok; b++) {
                    size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                    for (size_t oi = 0; oi < no && neg_ok; oi++) {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                        if (op == add64 || op == bterm) continue;
                        bool uses = false;
                        size_t nop = MLIR_GetOpNumOperands(ctx, op);
                        for (size_t k = 0; k < nop; k++)
                            if (MLIR_GetOpOperand(ctx, op, k) == iv64) uses = true;
                        if (oi + 1 == no) {
                            size_t nsu = MLIR_GetOpNumSuccessors(ctx, op);
                            for (size_t si = 0; si < nsu; si++)
                                for (size_t k = 0; k < MLIR_GetOpNumSuccessorOperands(ctx, op, si); k++)
                                    if (MLIR_GetOpSuccessorOperand(ctx, op, si, k) == iv64) { neg_ok = false; break; }
                        }
                        if (!uses) continue;
                        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                        if (ot == OP_TYPE_LLVM_ICMP && b == h && cmp_op == MLIR_INVALID_HANDLE &&
                            MLIR_GetOpResult(ctx, op, 0) == MLIR_GetOpOperand(ctx, hterm, 0) &&
                            MLIR_GetOpOperand(ctx, op, 0) == iv64 &&
                            MLIR_GetOpOperand(ctx, op, 1) == widened_lim64) {
                            cmp_op = op;
                        } else if (ot == OP_TYPE_LLVM_GEP && nop == 2 &&
                                   MLIR_GetOpOperand(ctx, op, 1) == iv64 &&
                                   MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE) != MLIR_INVALID_HANDLE &&
                                   n_geps < 4) {
                            MLIR_ValueHandle gb = MLIR_GetOpOperand(ctx, op, 0);
                            MLIR_OpHandle gbd = MLIR_GetValueDefiningOp(ctx, gb);
                            bool dom_pre = false;
                            if (gbd == MLIR_INVALID_HANDLE) {
                                for (size_t ea = 0; ea < MLIR_GetBlockNumArgs(ctx, blks[0]); ea++)
                                    if (MLIR_GetBlockArg(ctx, blks[0], ea) == gb) dom_pre = true;
                                for (size_t pa = 0; !dom_pre && pa < MLIR_GetBlockNumArgs(ctx, pre_blk); pa++)
                                    if (MLIR_GetBlockArg(ctx, pre_blk, pa) == gb) dom_pre = true;
                                if (!dom_pre && pred_cnt[pre_idx] == 1) {
                                    MLIR_BlockHandle pp = blks[pred_a[pre_idx]];
                                    for (size_t pa = 0; pa < MLIR_GetBlockNumArgs(ctx, pp); pa++)
                                        if (MLIR_GetBlockArg(ctx, pp, pa) == gb) dom_pre = true;
                                }
                            } else {
                                MLIR_BlockHandle pb = MLIR_GetOpParentBlock(ctx, gbd);
                                if (pb == blks[0] || pb == pre_blk ||
                                    (pred_cnt[pre_idx] == 1 && pb == blks[pred_a[pre_idx]]))
                                    dom_pre = true;
                            }
                            if (!dom_pre) neg_ok = false;
                            else geps[n_geps++] = op;
                        } else {
                            neg_ok = false;
                        }
                    }
                }
                if (neg_ok && cmp_op != MLIR_INVALID_HANDLE && n_geps > 0) {
                    // Check if `widened_lim32` is provably >= 0 (e.g. zext i8/i16 -> i32).
                    bool lim_nonneg = false;
                    MLIR_OpHandle ldef = MLIR_GetValueDefiningOp(ctx, widened_lim32);
                    if (ldef != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, ldef) == OP_TYPE_LLVM_ZEXT) {
                        MLIR_TypeHandle st = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, ldef, 0));
                        if (MLIR_GetTypeKind(ctx, st) == MLIR_TYPE_KIND_INTEGER &&
                            MLIR_GetTypeWidth(ctx, st) < 32)
                            lim_nonneg = true;
                    }
                    size_t pins = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
                    MLIR_ValueHandle z64 = cf_make_int_const(ctx, pre_blk, pins, i64_ty, 0);
                    pins++;
                    MLIR_ValueHandle sub_ops[2] = { z64, widened_lim64 };
                    MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
                    ssp.type = OP_TYPE_LLVM_SUB;
                    ssp.operands = sub_ops; ssp.n_operands = 2;
                    ssp.result_types = &i64_ty; ssp.n_results = 1;
                    MLIR_OpHandle neg_op = MLIR_CreateOpFromSpec(ctx, &ssp);
                    MLIR_InsertBlockOpAtIndex(ctx, pre_blk, neg_op, pins++);
                    MLIR_ValueHandle neg_init = MLIR_GetOpResult(ctx, neg_op, 0);
                    if (!lim_nonneg) {
                        MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
                        MLIR_ValueHandle cops[2] = { widened_lim64, z64 };
                        MLIR_NamedAttr pa_gt = MLIR_Named(MLIR_KEY_PREDICATE,
                            MLIR_CreateAttributeInteger(ctx, 4 /* sgt */, MLIR_CreateTypeInteger(ctx, 64, false)));
                        MLIR_OpSpec csp; memset(&csp, 0, sizeof(csp));
                        csp.type = OP_TYPE_LLVM_ICMP;
                        csp.operands = cops; csp.n_operands = 2;
                        csp.result_types = &i1_ty; csp.n_results = 1;
                        csp.attrs = &pa_gt; csp.n_attrs = 1;
                        MLIR_OpHandle gt_op = MLIR_CreateOpFromSpec(ctx, &csp);
                        MLIR_InsertBlockOpAtIndex(ctx, pre_blk, gt_op, pins++);
                        MLIR_ValueHandle sel_ops[3] = { MLIR_GetOpResult(ctx, gt_op, 0), neg_init, z64 };
                        MLIR_OpSpec slsp; memset(&slsp, 0, sizeof(slsp));
                        slsp.type = OP_TYPE_LLVM_SELECT;
                        slsp.operands = sel_ops; slsp.n_operands = 3;
                        slsp.result_types = &i64_ty; slsp.n_results = 1;
                        MLIR_OpHandle sel_op = MLIR_CreateOpFromSpec(ctx, &slsp);
                        MLIR_InsertBlockOpAtIndex(ctx, pre_blk, sel_op, pins++);
                        neg_init = MLIR_GetOpResult(ctx, sel_op, 0);
                    }
                    // Shift each GEP base to `base + widened_lim64` in `pre_blk`.
                    for (size_t gi = 0; gi < n_geps; gi++) {
                        MLIR_OpHandle gop = geps[gi];
                        MLIR_ValueHandle gbase = MLIR_GetOpOperand(ctx, gop, 0);
                        MLIR_TypeHandle rty = MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, gop, 0));
                        MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_ELEM_TYPE);
                        MLIR_NamedAttr ga[2];
                        size_t nga = 0;
                        ga[nga++] = MLIR_Named(MLIR_KEY_ELEM_TYPE, eta);
                        MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_RAW_CONSTANT_INDICES);
                        if (ria != MLIR_INVALID_HANDLE)
                            ga[nga++] = MLIR_Named(MLIR_KEY_RAW_CONSTANT_INDICES, ria);
                        MLIR_ValueHandle gops[2] = { gbase, widened_lim64 };
                        MLIR_OpSpec gsp; memset(&gsp, 0, sizeof(gsp));
                        gsp.type = OP_TYPE_LLVM_GEP;
                        gsp.operands = gops; gsp.n_operands = 2;
                        gsp.result_types = &rty; gsp.n_results = 1;
                        gsp.attrs = ga; gsp.n_attrs = nga;
                        MLIR_OpHandle bend = MLIR_CreateOpFromSpec(ctx, &gsp);
                        MLIR_InsertBlockOpAtIndex(ctx, pre_blk, bend, pins++);
                        MLIR_SetOpOperand(ctx, gop, 0, MLIR_GetOpResult(ctx, bend, 0));
                    }
                    // Replace preheader's `iv64` init operand with `neg_init`.
                    {
                        MLIR_ValueHandle new_pargs[8];
                        for (size_t ha = 0; ha < hna; ha++)
                            new_pargs[ha] = (ha == hna - 1) ? neg_init
                                                            : MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, ha);
                        MLIR_SetOpSuccessorOperands(ctx, pterm, pre_si, new_pargs, hna);
                    }
                    // Replace header `icmp slt(iv64, lim)` with `icmp ne(iv64, 0)`.
                    size_t ci_pos = 0;
                    for (size_t hi = 0; hi < MLIR_GetBlockNumOps(ctx, hblk); hi++)
                        if (MLIR_GetBlockOp(ctx, hblk, hi) == cmp_op) { ci_pos = hi; break; }
                    MLIR_ValueHandle hz0 = cf_make_int_const(ctx, hblk, ci_pos, i64_ty, 0);
                    MLIR_SetOpOperand(ctx, cmp_op, 1, hz0);
                    MLIR_SetOpAttr(ctx, cmp_op, MLIR_KEY_PREDICATE,
                        MLIR_CreateAttributeInteger(ctx, 1 /* ne */, MLIR_CreateTypeInteger(ctx, 64, false)));
                }
            }

            // Secondary strided IV widening (e.g. `kn = 0; kn += N` in matrix_mul_matrix):
            // If this 2-block loop widened `iv < lim32` to `iv64 < lim64`, also widen any
            // 0-initialized `i32` block arg `kn` updated by `kn + lim32` in `latch_blk`
            // whose only other uses are `gep` or `sext i32->i64` inside the loop!
            if (is_two_blk && widened_lim32 != MLIR_INVALID_HANDLE && hna < 7) {
                size_t lno2 = MLIR_GetBlockNumOps(ctx, latch_blk);
                for (size_t sa = 0; sa < hna - 1; sa++) {
                    if (sa == a) continue;
                    MLIR_ValueHandle sv = MLIR_GetBlockArg(ctx, hblk, sa);
                    MLIR_TypeHandle sv_ty = MLIR_GetValueType(ctx, sv);
                    if (MLIR_GetTypeKind(ctx, sv_ty) != MLIR_TYPE_KIND_INTEGER ||
                        MLIR_GetTypeWidth(ctx, sv_ty) != 32) continue;
                    int64_t sinit = 0;
                    if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, sa), &sinit, NULL) ||
                        sinit != 0) continue;
                    MLIR_ValueHandle sv_next = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, sa);
                    MLIR_OpHandle s_op = MLIR_GetValueDefiningOp(ctx, sv_next);
                    if (s_op == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, s_op) != OP_TYPE_LLVM_ADD) continue;
                    bool s_in_latch = false;
                    for (size_t li = 0; li + 1 < lno2; li++)
                        if (MLIR_GetBlockOp(ctx, latch_blk, li) == s_op) { s_in_latch = true; break; }
                    if (!s_in_latch) continue;
                    MLIR_ValueHandle so0 = MLIR_GetOpOperand(ctx, s_op, 0);
                    MLIR_ValueHandle so1 = MLIR_GetOpOperand(ctx, s_op, 1);
                    if (!((so0 == sv && so1 == widened_lim32) || (so1 == sv && so0 == widened_lim32))) continue;

                    bool sok = true;
                    size_t s_gep = 0;
                    for (size_t b = 0; b < nb && sok; b++) {
                        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                        for (size_t oi = 0; oi < no && sok; oi++) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                            if (op == s_op) continue;
                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                            bool uses_s = false, uses_sn = false;
                            for (size_t k = 0; k < MLIR_GetOpNumOperands(ctx, op); k++) {
                                MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                                if (ov == sv) uses_s = true;
                                if (ov == sv_next) uses_sn = true;
                            }
                            for (size_t si = 0; si < MLIR_GetOpNumSuccessors(ctx, op); si++) {
                                for (size_t k = 0; k < MLIR_GetOpNumSuccessorOperands(ctx, op, si); k++) {
                                    MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                                    if (ov == sv) { sok = false; break; }
                                    if (ov == sv_next && !(op == bterm && si == 0 && k == sa)) { sok = false; break; }
                                }
                            }
                            if (!sok || uses_sn) { sok = false; break; }
                            if (!uses_s) continue;
                            if (b != h && b != latch_idx) { sok = false; break; }
                            if (ot == OP_TYPE_LLVM_GEP && MLIR_GetOpOperand(ctx, op, 0) != sv) s_gep++;
                            else if (ot == OP_TYPE_LLVM_SEXT &&
                                     MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0))) == MLIR_TYPE_KIND_INTEGER &&
                                     MLIR_GetTypeWidth(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0))) == 64) s_gep++;
                            else { sok = false; break; }
                        }
                    }
                    if (!sok || s_gep == 0) continue;

                    MLIR_ValueHandle sv64 = MLIR_AddBlockArgument(ctx, hblk, i64_ty, MLIR_INVALID_HANDLE);
                    size_t pins = MLIR_GetBlockNumOps(ctx, pre_blk) - 1;
                    MLIR_ValueHandle z64 = cf_make_int_const(ctx, pre_blk, pins, i64_ty, 0);
                    MLIR_ValueHandle np[8];
                    for (size_t ha = 0; ha < hna; ha++)
                        np[ha] = MLIR_GetOpSuccessorOperand(ctx, pterm, pre_si, ha);
                    np[hna] = z64;
                    MLIR_SetOpSuccessorOperands(ctx, pterm, pre_si, np, hna + 1);

                    size_t lins = MLIR_GetBlockNumOps(ctx, latch_blk) - 1;
                    MLIR_ValueHandle dz = cf_make_int_const(ctx, latch_blk, lins, sv_ty, 0);
                    MLIR_ValueHandle saops[2] = { sv64, widened_lim64 };
                    MLIR_OpSpec sasp; memset(&sasp, 0, sizeof(sasp));
                    sasp.type = OP_TYPE_LLVM_ADD; sasp.operands = saops; sasp.n_operands = 2;
                    sasp.result_types = &i64_ty; sasp.n_results = 1;
                    MLIR_OpHandle sadd64 = MLIR_CreateOpFromSpec(ctx, &sasp);
                    MLIR_InsertBlockOpAtIndex(ctx, latch_blk, sadd64, lins + 1);
                    MLIR_ValueHandle nb_args[8];
                    for (size_t ha = 0; ha < hna; ha++)
                        nb_args[ha] = (ha == sa) ? dz : MLIR_GetOpSuccessorOperand(ctx, bterm, 0, ha);
                    nb_args[hna] = MLIR_GetOpResult(ctx, sadd64, 0);
                    MLIR_SetOpSuccessorOperands(ctx, bterm, 0, nb_args, hna + 1);
                    MLIR_EraseOp(ctx, s_op);

                    for (size_t bi = 0; bi < 2; bi++) {
                        MLIR_BlockHandle tb = (bi == 0) ? hblk : latch_blk;
                        for (size_t oi = 0; oi < MLIR_GetBlockNumOps(ctx, tb); ) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, tb, oi);
                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                            if (ot == OP_TYPE_LLVM_GEP) {
                                for (size_t k = 1; k < MLIR_GetOpNumOperands(ctx, op); k++)
                                    if (MLIR_GetOpOperand(ctx, op, k) == sv)
                                        MLIR_SetOpOperand(ctx, op, k, sv64);
                                oi++;
                            } else if (ot == OP_TYPE_LLVM_SEXT && MLIR_GetOpOperand(ctx, op, 0) == sv) {
                                MLIR_ReplaceAllUsesOfValue(ctx, MLIR_GetOpResult(ctx, op, 0), sv64);
                                MLIR_EraseOp(ctx, op);
                            } else {
                                oi++;
                            }
                        }
                    }
                    hna++;
                    break;
                }
            }
            break;
        }
    }

    free(bhk); free(bhv);
    free(blks); free(pred_cnt); free(pred_a); free(pred_b);
}

// ---------------------------------------------------------------------------
// Monotone-guard loop splitting:
//   Splits a counted loop `for (iv = init; iv <= lim; iv += 1)` containing a
//   monotonically-decreasing guard `if (iv * iv <= lim) { inner_loop }` inside
//   an `if (cond)` arm that updates an accumulator `acc`:
//     1) Phase 1: `for (iv = init; iv <= isqrt(lim); iv += 1)` (full body)
//     2) Phase 2: `for (iv = isqrt(lim)+1; iv <= lim; iv += 1)` (guard is
//        provably false -> inner loop eliminated, `acc` update if-converted to
//        branchless `select`, and eligible for 4x unrolling by `unroll_func`!).
// ---------------------------------------------------------------------------
static bool split_monotone_loop_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return false;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 5 || nb > 24) return false;

    MLIR_BlockHandle blks[64];
    size_t pred_cnt[64], pred_a[64], pred_b[64];
    memset(pred_cnt, 0, nb * sizeof(size_t));
    for (size_t b = 0; b < nb; b++) blks[b] = MLIR_GetRegionBlock(ctx, reg, b);
    for (size_t b = 0; b < nb; b++) {
        MLIR_OpHandle t = MLIR_GetBlockTerminator(ctx, blks[b]);
        if (t == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
        for (size_t si = 0; si < ns; si++) {
            MLIR_BlockHandle sb = MLIR_GetOpSuccessor(ctx, t, si);
            for (size_t k = 0; k < nb; k++) {
                if (blks[k] == sb) {
                    if (pred_cnt[k] == 0) pred_a[k] = b;
                    else if (pred_cnt[k] == 1) pred_b[k] = b;
                    pred_cnt[k]++;
                    break;
                }
            }
        }
    }

    for (size_t h = 1; h < nb; h++) {
        if (pred_cnt[h] != 2) continue;
        MLIR_BlockHandle hblk = blks[h];
        size_t hna = MLIR_GetBlockNumArgs(ctx, hblk);
        if (hna < 2 || hna > 3) continue;
        size_t hno = MLIR_GetBlockNumOps(ctx, hblk);
        if (hno < 2 || hno > 6) continue;
        MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hblk, hno - 1);
        if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, hterm, 0) != 0 ||
            MLIR_GetOpNumSuccessorOperands(ctx, hterm, 1) != 0) continue;

        MLIR_ValueHandle hcond = MLIR_GetOpOperand(ctx, hterm, 0);
        MLIR_OpHandle hicmp = MLIR_GetValueDefiningOp(ctx, hcond);
        if (hicmp == MLIR_INVALID_HANDLE || MLIR_GetOpParentBlock(ctx, hicmp) != hblk ||
            MLIR_GetOpType(ctx, hicmp) != OP_TYPE_LLVM_ICMP) continue;
        MLIR_AttributeHandle hpa = MLIR_GetOpAttr(ctx, hicmp, MLIR_KEY_PREDICATE);
        int64_t hpred = hpa ? MLIR_GetAttributeInteger(ctx, hpa) : -1;
        if (hpred != 3 /*sle*/ && hpred != 2 /*slt*/) continue;

        MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, hicmp, 0);
        MLIR_ValueHandle lim_v = MLIR_GetOpOperand(ctx, hicmp, 1);
        int64_t lim_c = 0;
        if (!cf_get_int_const(ctx, lim_v, &lim_c, NULL) || lim_c < 16 || lim_c > 0x7fffffffll) continue;
        MLIR_TypeHandle iv_ty = MLIR_GetValueType(ctx, iv);
        if (MLIR_GetTypeKind(ctx, iv_ty) != MLIR_TYPE_KIND_INTEGER) continue;
        uint32_t iv_w = MLIR_GetTypeWidth(ctx, iv_ty);
        if (iv_w != 64 && iv_w != 32) continue;

        size_t iv_arg = hna, acc_arg = hna;
        for (size_t a = 0; a < hna; a++)
            if (MLIR_GetBlockArg(ctx, hblk, a) == iv) { iv_arg = a; break; }
        if (iv_arg >= hna) continue;
        // Pick the live non-iv accumulator block arg (ignoring any dead pre-DCE arg from iv_widen).
        for (size_t a = 0; a < hna; a++) {
            if (a == iv_arg) continue;
            MLIR_ValueHandle cand = MLIR_GetBlockArg(ctx, hblk, a);
            bool used = false;
            for (size_t b = 0; b < nb && !used; b++) {
                size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                for (size_t i = 0; i < no && !used; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], i);
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    for (size_t k = 0; k < nop; k++)
                        if (MLIR_GetOpOperand(ctx, op, k) == cand) { used = true; break; }
                }
            }
            if (used) {
                if (acc_arg < hna) { acc_arg = hna + 1; break; } // >1 live acc
                acc_arg = a;
            }
        }
        if (acc_arg >= hna) continue;
        MLIR_ValueHandle acc = MLIR_GetBlockArg(ctx, hblk, acc_arg);
        MLIR_TypeHandle acc_ty = MLIR_GetValueType(ctx, acc);

        MLIR_BlockHandle bblk = MLIR_GetOpSuccessor(ctx, hterm, 0);
        MLIR_BlockHandle eblk = MLIR_GetOpSuccessor(ctx, hterm, 1);
        size_t bi = nb, ei = nb;
        for (size_t k = 0; k < nb; k++) {
            if (blks[k] == bblk) bi = k;
            if (blks[k] == eblk) ei = k;
        }
        if (bi >= nb || ei >= nb || pred_cnt[bi] != 1 || pred_cnt[ei] != 1) continue;
        if (MLIR_GetBlockNumArgs(ctx, bblk) != 0 || MLIR_GetBlockNumArgs(ctx, eblk) != 0) continue;

        // `bblk` must be pure/loads-only (<= 10 ops) ending in `cond_br` to (latch, then_blk) or (then_blk, latch).
        size_t bno = MLIR_GetBlockNumOps(ctx, bblk);
        if (bno < 2 || bno > 10) continue;
        MLIR_OpHandle bterm = MLIR_GetBlockOp(ctx, bblk, bno - 1);
        if (MLIR_GetOpType(ctx, bterm) != OP_TYPE_LLVM_COND_BR) continue;
        bool b_ok = true;
        for (size_t i = 0; i + 1 < bno; i++) {
            MLIR_OpHandle bo = MLIR_GetBlockOp(ctx, bblk, i);
            MLIR_OpType bot = MLIR_GetOpType(ctx, bo);
            if (!MLIR_OpHasTrait(ctx, bo, MLIR_T_PURE) && bot != OP_TYPE_LLVM_LOAD) { b_ok = false; break; }
            if (MLIR_GetOpNumRegions(ctx, bo) > 0 || MLIR_GetOpNumOperands(ctx, bo) > 16 ||
                MLIR_GetOpNumResults(ctx, bo) > 1) { b_ok = false; break; }
        }
        if (!b_ok) continue;

        // Identify latch (one of pred_a[h], pred_b[h]) and preheader (the other).
        size_t latch_i = nb, pre_i = nb;
        MLIR_BlockHandle s0 = MLIR_GetOpSuccessor(ctx, bterm, 0);
        MLIR_BlockHandle s1 = MLIR_GetOpSuccessor(ctx, bterm, 1);
        bool then_on_false = false;
        MLIR_BlockHandle tblk = MLIR_INVALID_HANDLE;
        if (s0 == blks[pred_a[h]] || s0 == blks[pred_b[h]]) {
            latch_i = (s0 == blks[pred_a[h]]) ? pred_a[h] : pred_b[h];
            pre_i   = (latch_i == pred_a[h]) ? pred_b[h] : pred_a[h];
            tblk = s1;
            then_on_false = true;
        } else if (s1 == blks[pred_a[h]] || s1 == blks[pred_b[h]]) {
            latch_i = (s1 == blks[pred_a[h]]) ? pred_a[h] : pred_b[h];
            pre_i   = (latch_i == pred_a[h]) ? pred_b[h] : pred_a[h];
            tblk = s0;
            then_on_false = false;
        } else continue;

        MLIR_BlockHandle lblk = blks[latch_i];
        MLIR_BlockHandle pblk = blks[pre_i];
        size_t ti = nb;
        for (size_t k = 0; k < nb; k++) if (blks[k] == tblk) { ti = k; break; }
        if (ti >= nb || pred_cnt[ti] != 1 || MLIR_GetBlockNumArgs(ctx, tblk) != 0) continue;

        // Verify preheader passes constant init_c >= 0 to iv_arg.
        MLIR_OpHandle pterm = MLIR_GetBlockTerminator(ctx, pblk);
        if (pterm == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, pterm) != OP_TYPE_LLVM_BR ||
            MLIR_GetOpSuccessor(ctx, pterm, 0) != hblk ||
            MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != hna) continue;
        int64_t init_c = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, pterm, 0, iv_arg), &init_c, NULL) ||
            init_c < 0) continue;

        // Verify latch has 1 block arg (`acc_merged`), `iv_next = add(iv, 1)`, `br ^hblk(acc_merged, iv_next)`.
        if (MLIR_GetBlockNumArgs(ctx, lblk) != 1) continue;
        MLIR_ValueHandle l_acc = MLIR_GetBlockArg(ctx, lblk, 0);
        size_t lno = MLIR_GetBlockNumOps(ctx, lblk);
        if (lno < 2 || lno > 5) continue;
        MLIR_OpHandle lterm = MLIR_GetBlockOp(ctx, lblk, lno - 1);
        if (MLIR_GetOpType(ctx, lterm) != OP_TYPE_LLVM_BR ||
            MLIR_GetOpSuccessor(ctx, lterm, 0) != hblk ||
            MLIR_GetOpNumSuccessorOperands(ctx, lterm, 0) != hna) continue;
        if (MLIR_GetOpSuccessorOperand(ctx, lterm, 0, acc_arg) != l_acc) continue;
        MLIR_ValueHandle iv_next = MLIR_GetOpSuccessorOperand(ctx, lterm, 0, iv_arg);
        MLIR_OpHandle iv_add = MLIR_GetValueDefiningOp(ctx, iv_next);
        int64_t step_c = 0;
        if (iv_add == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, iv_add) != OP_TYPE_LLVM_ADD ||
            MLIR_GetOpOperand(ctx, iv_add, 0) != iv ||
            !cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, iv_add, 1), &step_c, NULL) ||
            step_c != 1) continue;
        // Verify `bblk -> lblk` passes `acc` unchanged.
        size_t b_to_l_si = then_on_false ? 0 : 1;
        if (MLIR_GetOpNumSuccessorOperands(ctx, bterm, b_to_l_si) != 1 ||
            MLIR_GetOpSuccessorOperand(ctx, bterm, b_to_l_si, 0) != acc) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, bterm, 1 - b_to_l_si) != 0) continue;

        // Verify `tblk` has pure ops + `sq = mul(iv, iv)` + `g = icmp sle/slt(sq, lim_c)`
        // + `cond_br(g, ^inner, ^lblk(acc_inc))`.
        size_t tno = MLIR_GetBlockNumOps(ctx, tblk);
        if (tno < 4 || tno > 10) continue;
        MLIR_OpHandle tterm = MLIR_GetBlockOp(ctx, tblk, tno - 1);
        if (MLIR_GetOpType(ctx, tterm) != OP_TYPE_LLVM_COND_BR) continue;
        if (MLIR_GetOpSuccessor(ctx, tterm, 1) != lblk ||
            MLIR_GetOpNumSuccessorOperands(ctx, tterm, 1) != 1) continue;
        MLIR_ValueHandle acc_inc = MLIR_GetOpSuccessorOperand(ctx, tterm, 1, 0);
        MLIR_ValueHandle gcond = MLIR_GetOpOperand(ctx, tterm, 0);
        MLIR_OpHandle gicmp = MLIR_GetValueDefiningOp(ctx, gcond);
        if (gicmp == MLIR_INVALID_HANDLE || MLIR_GetOpParentBlock(ctx, gicmp) != tblk ||
            MLIR_GetOpType(ctx, gicmp) != OP_TYPE_LLVM_ICMP) continue;
        MLIR_AttributeHandle gpa = MLIR_GetOpAttr(ctx, gicmp, MLIR_KEY_PREDICATE);
        int64_t gpred = gpa ? MLIR_GetAttributeInteger(ctx, gpa) : -1;
        if (gpred != 3 /*sle*/ && gpred != 2 /*slt*/) continue;
        int64_t glim = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, gicmp, 1), &glim, NULL) || glim != lim_c) continue;
        MLIR_OpHandle sq_op = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, gicmp, 0));
        if (sq_op == MLIR_INVALID_HANDLE || MLIR_GetOpParentBlock(ctx, sq_op) != tblk ||
            MLIR_GetOpType(ctx, sq_op) != OP_TYPE_LLVM_MUL ||
            MLIR_GetOpOperand(ctx, sq_op, 0) != iv || MLIR_GetOpOperand(ctx, sq_op, 1) != iv) continue;
        // Ensure all other ops in `tblk` are pure and clonable.
        bool t_ok = true;
        for (size_t i = 0; i + 1 < tno; i++) {
            MLIR_OpHandle to = MLIR_GetBlockOp(ctx, tblk, i);
            if (!MLIR_OpHasTrait(ctx, to, MLIR_T_PURE) || MLIR_GetOpNumRegions(ctx, to) > 0 ||
                MLIR_GetOpNumOperands(ctx, to) > 16 || MLIR_GetOpNumResults(ctx, to) > 1) {
                t_ok = false; break;
            }
        }
        if (!t_ok) continue;

        // Compute exact integer split point `s`: largest s >= 0 with s*s <= lim_c (or < lim_c).
        int64_t s_val = 0;
        while ((s_val + 1) * (s_val + 1) <= (gpred == 3 ? lim_c : lim_c - 1)) s_val++;
        if (init_c > s_val || s_val >= lim_c) continue;

        // 1. Narrow `hblk`'s limit to `s_val` (for sle) or `s_val + 1` (for slt).
        int64_t h_new_lim = (hpred == 3) ? s_val : (s_val + 1);
        MLIR_ValueHandle new_lim_v = cf_make_int_const(ctx, hblk, 0, iv_ty, h_new_lim);
        MLIR_SetOpOperand(ctx, hicmp, 1, new_lim_v);

        // 2. Create `tpre` (dedicated preheader so `unroll_func` 4x-unrolls `thdr`),
        //    `thdr(t_acc, t_iv)` and `tbody` (always 2 block args: arg 0 = acc, arg 1 = iv).
        MLIR_BlockHandle tpre  = MLIR_CreateBlock(ctx);
        MLIR_BlockHandle thdr  = MLIR_CreateBlock(ctx);
        MLIR_BlockHandle tbody = MLIR_CreateBlock(ctx);
        MLIR_InsertRegionBlockAfter(ctx, reg, tpre, hblk);
        MLIR_InsertRegionBlockAfter(ctx, reg, thdr, tpre);
        MLIR_InsertRegionBlockAfter(ctx, reg, tbody, thdr);
        MLIR_ValueHandle t_acc = MLIR_AddBlockArgument(ctx, thdr, acc_ty, MLIR_INVALID_HANDLE);
        MLIR_ValueHandle t_iv  = MLIR_AddBlockArgument(ctx, thdr, iv_ty,  MLIR_INVALID_HANDLE);

        // Replace any use of `acc` in `eblk` with `t_acc`, since `thdr` now strictly dominates `eblk`.
        {
            size_t eno = MLIR_GetBlockNumOps(ctx, eblk);
            for (size_t i = 0; i < eno; i++) {
                MLIR_OpHandle eop = MLIR_GetBlockOp(ctx, eblk, i);
                size_t enop = MLIR_GetOpNumOperands(ctx, eop);
                for (size_t k = 0; k < enop; k++)
                    if (MLIR_GetOpOperand(ctx, eop, k) == acc)
                        MLIR_SetOpOperand(ctx, eop, k, t_acc);
            }
        }

        // Redirect `hblk` exit edge `^eblk` -> `^tpre`, and `tpre` -> `^thdr(acc, s_val + 1)`.
        {
            MLIR_BlockHandle h_succs[2] = { bblk, tpre };
            uint32_t h_scnts[2] = { 0, 0 };
            MLIR_OpSpec hsp; memset(&hsp, 0, sizeof(hsp));
            hsp.type = OP_TYPE_LLVM_COND_BR;
            hsp.operands = &hcond; hsp.n_operands = 1;
            hsp.successors = h_succs; hsp.n_successors = 2;
            hsp.successor_operand_counts = h_scnts;
            MLIR_OpHandle nht = MLIR_CreateOpFromSpec(ctx, &hsp);
            MLIR_AppendBlockOp(ctx, hblk, nht);
            MLIR_EraseOp(ctx, hterm);
        }
        {
            MLIR_ValueHandle tail_init_iv = cf_make_int_const(ctx, tpre, 0, iv_ty, s_val + 1);
            MLIR_ValueHandle p_ops[2] = { acc, tail_init_iv };
            uint32_t p_sc = 2;
            MLIR_OpSpec psp; memset(&psp, 0, sizeof(psp));
            psp.type = OP_TYPE_LLVM_BR;
            psp.operands = p_ops; psp.n_operands = 2;
            psp.successors = &thdr; psp.n_successors = 1;
            psp.successor_operand_counts = &p_sc;
            MLIR_AppendBlockOp(ctx, tpre, MLIR_CreateOpFromSpec(ctx, &psp));
        }

        // Populate `thdr`: `c = icmp hpred(t_iv, lim_c) ; cond_br(c, ^tbody, ^eblk)`.
        {
            MLIR_ValueHandle tlim = cf_make_int_const(ctx, thdr, 0, iv_ty, lim_c);
            MLIR_ValueHandle iops[2] = { t_iv, tlim };
            MLIR_TypeHandle i1_ty = MLIR_CreateTypeInteger(ctx, 1, false);
            MLIR_NamedAttr ia = MLIR_Named(MLIR_KEY_PREDICATE,
                MLIR_CreateAttributeInteger(ctx, hpred, MLIR_CreateTypeInteger(ctx, 64, false)));
            MLIR_OpSpec isp; memset(&isp, 0, sizeof(isp));
            isp.type = OP_TYPE_LLVM_ICMP;
            isp.operands = iops; isp.n_operands = 2;
            isp.result_types = &i1_ty; isp.n_results = 1;
            isp.attrs = &ia; isp.n_attrs = 1;
            MLIR_OpHandle ticmp = MLIR_CreateOpFromSpec(ctx, &isp);
            MLIR_AppendBlockOp(ctx, thdr, ticmp);

            MLIR_ValueHandle tc = MLIR_GetOpResult(ctx, ticmp, 0);
            MLIR_BlockHandle ts[2] = { tbody, eblk };
            uint32_t tsc[2] = { 0, 0 };
            MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
            bsp.type = OP_TYPE_LLVM_COND_BR;
            bsp.operands = &tc; bsp.n_operands = 1;
            bsp.successors = ts; bsp.n_successors = 2;
            bsp.successor_operand_counts = tsc;
            MLIR_AppendBlockOp(ctx, thdr, MLIR_CreateOpFromSpec(ctx, &bsp));
        }

        // Populate `tbody`: clone `bblk` ops + `tblk` non-guard ops, emit branchless `select`,
        // increment `t_iv`, and `br ^thdr(t_acc_next, t_iv_next)`.
        {
            MLIR_ValueHandle old_v[32], new_v[32];
            size_t nm = 0;
            old_v[nm] = iv;  new_v[nm] = t_iv;  nm++;
            old_v[nm] = acc; new_v[nm] = t_acc; nm++;
            for (size_t i = 0; i + 1 < bno && nm < 30; i++) {
                MLIR_OpHandle bo = MLIR_GetBlockOp(ctx, bblk, i);
                MLIR_OpHandle cl = unroll_clone_op(ctx, bo, old_v, new_v, nm);
                MLIR_AppendBlockOp(ctx, tbody, cl);
                if (MLIR_GetOpNumResults(ctx, bo) == 1) {
                    old_v[nm] = MLIR_GetOpResult(ctx, bo, 0);
                    new_v[nm] = MLIR_GetOpResult(ctx, cl, 0);
                    nm++;
                }
            }
            for (size_t i = 0; i + 1 < tno && nm < 30; i++) {
                MLIR_OpHandle to = MLIR_GetBlockOp(ctx, tblk, i);
                if (to == sq_op || to == gicmp) continue;
                MLIR_OpHandle cl = unroll_clone_op(ctx, to, old_v, new_v, nm);
                MLIR_AppendBlockOp(ctx, tbody, cl);
                if (MLIR_GetOpNumResults(ctx, to) == 1) {
                    old_v[nm] = MLIR_GetOpResult(ctx, to, 0);
                    new_v[nm] = MLIR_GetOpResult(ctx, cl, 0);
                    nm++;
                }
            }
            MLIR_ValueHandle c_mapped = MLIR_GetOpOperand(ctx, bterm, 0);
            MLIR_ValueHandle inc_mapped = acc_inc;
            for (size_t k = 0; k < nm; k++) {
                if (old_v[k] == c_mapped) c_mapped = new_v[k];
                if (old_v[k] == inc_mapped) inc_mapped = new_v[k];
            }
            MLIR_ValueHandle sel_ops[3] = {
                c_mapped,
                then_on_false ? t_acc : inc_mapped,
                then_on_false ? inc_mapped : t_acc
            };
            MLIR_OpSpec ssp; memset(&ssp, 0, sizeof(ssp));
            ssp.type = OP_TYPE_LLVM_SELECT;
            ssp.operands = sel_ops; ssp.n_operands = 3;
            ssp.result_types = &acc_ty; ssp.n_results = 1;
            MLIR_OpHandle sel_op = MLIR_CreateOpFromSpec(ctx, &ssp);
            MLIR_AppendBlockOp(ctx, tbody, sel_op);
            MLIR_ValueHandle t_acc_next = MLIR_GetOpResult(ctx, sel_op, 0);

            MLIR_ValueHandle one_v = cf_make_int_const(ctx, tbody, MLIR_GetBlockNumOps(ctx, tbody), iv_ty, 1);
            MLIR_ValueHandle add_ops[2] = { t_iv, one_v };
            MLIR_OpSpec asp; memset(&asp, 0, sizeof(asp));
            asp.type = OP_TYPE_LLVM_ADD;
            asp.operands = add_ops; asp.n_operands = 2;
            asp.result_types = &iv_ty; asp.n_results = 1;
            MLIR_OpHandle add_op = MLIR_CreateOpFromSpec(ctx, &asp);
            MLIR_AppendBlockOp(ctx, tbody, add_op);
            MLIR_ValueHandle t_iv_next = MLIR_GetOpResult(ctx, add_op, 0);

            MLIR_ValueHandle br_ops[2] = { t_acc_next, t_iv_next };
            uint32_t br_sc = 2;
            MLIR_OpSpec bsp; memset(&bsp, 0, sizeof(bsp));
            bsp.type = OP_TYPE_LLVM_BR;
            bsp.operands = br_ops; bsp.n_operands = 2;
            bsp.successors = &thdr; bsp.n_successors = 1;
            bsp.successor_operand_counts = &br_sc;
            MLIR_AppendBlockOp(ctx, tbody, MLIR_CreateOpFromSpec(ctx, &bsp));
        }
        return true; // one split per function is sufficient
    }
    return false;
}

// ---------------------------------------------------------------------------
// f64 dot-product vectorization (aarch64 -O2, before unroll).
//
//   for (iv = init; iv < lim; iv += step)
//     acc = acc + load(baseA + iv*cA + offA) * load(baseB + iv*cB + offB);
//
// with a constant trip count >= 2 becomes one call
//   acc = llvm.call_intrinsic "tinyc.aarch64.fdot2"(pA, pB, strideA, strideB, trip, acc0)
// placed in the preheader, which then branches straight to the original exit.
// The loop itself is left in place but unreachable. Association of the sum
// changes (independent vector accumulators); the matmul kernel's values are
// dyadic and the sum is exact either way.
// ---------------------------------------------------------------------------

static bool vec_blk_has(MLIR_Context *ctx, MLIR_BlockHandle blk, MLIR_OpHandle op) {
    size_t n = MLIR_GetBlockNumOps(ctx, blk);
    for (size_t i = 0; i < n; i++)
        if (MLIR_GetBlockOp(ctx, blk, i) == op) return true;
    return false;
}

static bool vec_defined_in(MLIR_Context *ctx, MLIR_ValueHandle v,
                           MLIR_BlockHandle hblk, MLIR_BlockHandle bblk) {
    MLIR_BlockHandle pb = MLIR_GetValueParentBlock(ctx, v);
    return pb == hblk || pb == bblk;
}

typedef struct {
    bool ok;
    int64_t coeff;
    int64_t add;
    MLIR_ValueHandle sym;
} VecAff;

static bool vec_aff_combine(VecAff *d, VecAff a, VecAff b) {
    if (!a.ok || !b.ok) return false;
    if (a.sym && b.sym) return false;
    d->ok = true;
    d->coeff = a.coeff + b.coeff;
    d->add = a.add + b.add;
    d->sym = a.sym ? a.sym : b.sym;
    return true;
}

static VecAff vec_aff_parse(MLIR_Context *ctx, MLIR_ValueHandle v, MLIR_ValueHandle iv,
                            MLIR_BlockHandle hblk, MLIR_BlockHandle bblk, int depth) {
    VecAff z; z.ok = false; z.coeff = 0; z.add = 0; z.sym = MLIR_INVALID_HANDLE;
    if (depth <= 0) return z;
    if (v == iv) { z.ok = true; z.coeff = 1; return z; }
    int64_t cv = 0; uint32_t cw = 0;
    if (cf_get_int_const(ctx, v, &cv, &cw)) {
        z.ok = true; z.add = cf_sext(cv, cw); return z;
    }
    if (!vec_defined_in(ctx, v, hblk, bblk)) {
        z.ok = true; z.sym = v; return z;
    }
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) return z;
    MLIR_OpType dt = MLIR_GetOpType(ctx, d);
    if (dt == OP_TYPE_LLVM_SEXT || dt == OP_TYPE_LLVM_ZEXT) {
        if (MLIR_GetOpNumOperands(ctx, d) != 1) return z;
        return vec_aff_parse(ctx, MLIR_GetOpOperand(ctx, d, 0), iv, hblk, bblk, depth - 1);
    }
    if (dt == OP_TYPE_LLVM_ADD && MLIR_GetOpNumOperands(ctx, d) == 2) {
        VecAff a = vec_aff_parse(ctx, MLIR_GetOpOperand(ctx, d, 0), iv, hblk, bblk, depth - 1);
        VecAff b = vec_aff_parse(ctx, MLIR_GetOpOperand(ctx, d, 1), iv, hblk, bblk, depth - 1);
        VecAff o;
        if (!vec_aff_combine(&o, a, b)) return z;
        return o;
    }
    if (dt == OP_TYPE_LLVM_MUL && MLIR_GetOpNumOperands(ctx, d) == 2) {
        MLIR_ValueHandle x = MLIR_GetOpOperand(ctx, d, 0);
        MLIR_ValueHandle y = MLIR_GetOpOperand(ctx, d, 1);
        int64_t k = 0; uint32_t kw = 0;
        MLIR_ValueHandle var = MLIR_INVALID_HANDLE;
        if (cf_get_int_const(ctx, y, &k, &kw)) var = x;
        else if (cf_get_int_const(ctx, x, &k, &kw)) var = y;
        else return z;
        k = cf_sext(k, kw);
        if (k < 0) return z;
        VecAff a = vec_aff_parse(ctx, var, iv, hblk, bblk, depth - 1);
        if (!a.ok || a.sym) return z;
        if (k == 0) { a.coeff = 0; a.add = 0; return a; }
        if (a.coeff > (INT64_C(0x7fffffffffffffff) / k) ||
            (a.add > 0 && a.add > (INT64_C(0x7fffffffffffffff) / k))) return z;
        a.coeff *= k; a.add *= k;
        return a;
    }
    if (dt == OP_TYPE_LLVM_SHL && MLIR_GetOpNumOperands(ctx, d) == 2) {
        int64_t sh = 0; uint32_t sw = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, d, 1), &sh, &sw)) return z;
        sh = cf_sext(sh, sw);
        if (sh < 0 || sh > 30) return z;
        VecAff a = vec_aff_parse(ctx, MLIR_GetOpOperand(ctx, d, 0), iv, hblk, bblk, depth - 1);
        if (!a.ok || a.sym) return z;
        int64_t k = (int64_t)1 << sh;
        if (a.coeff > (INT64_C(0x7fffffffffffffff) / k) ||
            a.add > (INT64_C(0x7fffffffffffffff) / k)) return z;
        a.coeff *= k; a.add *= k;
        return a;
    }
    return z;
}

static bool vec_used_outside(MLIR_Context *ctx, MLIR_ValueHandle v,
                             MLIR_BlockHandle hblk, MLIR_BlockHandle bblk,
                             MLIR_BlockHandle pre) {
    for (MLIR_UseHandle u = MLIR_GetValueFirstUse(ctx, v); u;
         u = MLIR_GetUseNext(ctx, u)) {
        MLIR_BlockHandle pb = MLIR_GetOpParentBlock(ctx, MLIR_GetUseOwner(ctx, u));
        if (pb != hblk && pb != bblk) return true;
        if (pb == pre) return true;
    }
    return false;
}

static void vec_replace_outside(MLIR_Context *ctx, MLIR_ValueHandle v, MLIR_ValueHandle repl,
                                MLIR_BlockHandle hblk, MLIR_BlockHandle bblk) {
    MLIR_UseHandle u = MLIR_GetValueFirstUse(ctx, v);
    while (u) {
        MLIR_UseHandle next = MLIR_GetUseNext(ctx, u);
        MLIR_OpHandle owner = MLIR_GetUseOwner(ctx, u);
        MLIR_BlockHandle pb = MLIR_GetOpParentBlock(ctx, owner);
        if (pb != hblk && pb != bblk)
            MLIR_SetOpOperand(ctx, owner, MLIR_GetUseOperandIndex(ctx, u), repl);
        u = next;
    }
}

static MLIR_ValueHandle vec_insert_const(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                         MLIR_TypeHandle ty, int64_t val) {
    return cf_make_int_const(ctx, bk, MLIR_GetBlockNumOps(ctx, bk) - 1, ty, val);
}

static MLIR_ValueHandle vec_insert_gep(MLIR_Context *ctx, MLIR_BlockHandle bk,
                                       MLIR_ValueHandle base, MLIR_ValueHandle idx,
                                       MLIR_TypeHandle ptr_ty, MLIR_TypeHandle elem_ty,
                                       int32_t raw) {
    int32_t raws[1];
    raws[0] = raw;
    MLIR_AttributeHandle ria = MLIR_CreateAttributeDenseI32Array(ctx, raws, 1);
    MLIR_AttributeHandle eta = MLIR_CreateAttributeType(ctx, elem_ty);
    MLIR_ValueHandle ops[2];
    ops[0] = base; ops[1] = idx;
    MLIR_NamedAttr attrs[2];
    attrs[0] = MLIR_Named(MLIR_KEY_ELEM_TYPE, eta);
    attrs[1] = MLIR_Named(MLIR_KEY_RAW_CONSTANT_INDICES, ria);
    MLIR_OpSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.type = OP_TYPE_LLVM_GEP;
    sp.operands = ops; sp.n_operands = 2;
    sp.result_types = &ptr_ty; sp.n_results = 1;
    sp.attrs = attrs; sp.n_attrs = 2;
    MLIR_OpHandle g = MLIR_CreateOpFromSpec(ctx, &sp);
    MLIR_InsertBlockOpAtIndex(ctx, bk, g, MLIR_GetBlockNumOps(ctx, bk) - 1);
    return MLIR_GetOpResult(ctx, g, 0);
}

// One successful rewrite. Returns false if nothing matched.
static bool vecdot_try(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpNumRegions(ctx, fn) == 0) return false;
    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 512) return false;

    for (size_t hi = 0; hi < nb; hi++) {
        MLIR_BlockHandle hblk = MLIR_GetRegionBlock(ctx, reg, hi);
        if (MLIR_GetBlockNumPredecessors(ctx, hblk) != 2) continue;
        size_t hna = MLIR_GetBlockNumArgs(ctx, hblk);
        if (hna == 0 || hna > 8) continue;
        size_t hno = MLIR_GetBlockNumOps(ctx, hblk);
        if (hno < 2 || hno > 6) continue;
        MLIR_OpHandle hterm = MLIR_GetBlockOp(ctx, hblk, hno - 1);
        if (MLIR_GetOpType(ctx, hterm) != OP_TYPE_LLVM_COND_BR) continue;
        if (MLIR_GetOpNumOperands(ctx, hterm) < 1) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, hterm, 0) != 0) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, hterm, 1) != 0) continue;

        MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, hterm, 0);
        MLIR_OpHandle icmp = MLIR_INVALID_HANDLE;
        bool h_ok = true;
        for (size_t i = 0; i + 1 < hno; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, hblk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_MLIR_CONSTANT || ot == OP_TYPE_LLVM_MLIR_ZERO) continue;
            if (ot == OP_TYPE_LLVM_ICMP && icmp == MLIR_INVALID_HANDLE &&
                MLIR_GetOpResult(ctx, op, 0) == cond) {
                icmp = op;
            } else { h_ok = false; break; }
        }
        if (!h_ok || icmp == MLIR_INVALID_HANDLE) continue;
        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp, MLIR_KEY_PREDICATE);
        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : -1;
        if (pred != 2 && pred != 6) continue; // slt or ult

        MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, icmp, 0);
        MLIR_ValueHandle lim_v = MLIR_GetOpOperand(ctx, icmp, 1);
        size_t iv_arg = hna;
        for (size_t a = 0; a < hna; a++)
            if (MLIR_GetBlockArg(ctx, hblk, a) == iv) { iv_arg = a; break; }
        if (iv_arg >= hna) continue;
        MLIR_TypeHandle iv_ty = MLIR_GetValueType(ctx, iv);
        if (MLIR_GetTypeKind(ctx, iv_ty) != MLIR_TYPE_KIND_INTEGER) continue;
        uint32_t iv_w = MLIR_GetTypeWidth(ctx, iv_ty);
        if (iv_w == 0 || iv_w > 64) continue;

        MLIR_BlockHandle bblk = MLIR_GetOpSuccessor(ctx, hterm, 0);
        MLIR_BlockHandle eblk = MLIR_GetOpSuccessor(ctx, hterm, 1);
        if (bblk == hblk || bblk == eblk) continue;
        if (MLIR_GetBlockNumArgs(ctx, bblk) != 0) continue;
        if (MLIR_GetBlockNumArgs(ctx, eblk) != 0) continue;
        if (MLIR_GetBlockNumPredecessors(ctx, bblk) != 1) continue;
        if (MLIR_GetBlockNumPredecessors(ctx, eblk) != 1) continue;

        size_t bno = MLIR_GetBlockNumOps(ctx, bblk);
        if (bno < 2 || bno > 48) continue;
        MLIR_OpHandle bterm = MLIR_GetBlockOp(ctx, bblk, bno - 1);
        if (MLIR_GetOpType(ctx, bterm) != OP_TYPE_LLVM_BR) continue;
        if (MLIR_GetOpSuccessor(ctx, bterm, 0) != hblk) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, bterm, 0) != hna) continue;

        // Which predecessor is the body (latch) and which is the preheader?
        size_t s0 = 0, s1 = 0;
        MLIR_BlockHandle p0 = MLIR_GetBlockPredecessor(ctx, hblk, 0, &s0);
        MLIR_BlockHandle p1 = MLIR_GetBlockPredecessor(ctx, hblk, 1, &s1);
        MLIR_BlockHandle pre = MLIR_INVALID_HANDLE;
        if (p0 == bblk) pre = p1;
        else if (p1 == bblk) pre = p0;
        else continue;
        size_t pno = MLIR_GetBlockNumOps(ctx, pre);
        if (pno == 0) continue;
        MLIR_OpHandle pterm = MLIR_GetBlockOp(ctx, pre, pno - 1);
        if (MLIR_GetOpType(ctx, pterm) != OP_TYPE_LLVM_BR) continue;
        if (MLIR_GetOpSuccessor(ctx, pterm, 0) != hblk) continue;
        if (MLIR_GetOpNumSuccessorOperands(ctx, pterm, 0) != hna) continue;

        // Body must be pure address arithmetic + exactly one f64 reduction.
        bool body_ok = true;
        for (size_t i = 0; i + 1 < bno; i++) {
            MLIR_OpType ot = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, bblk, i));
            switch (ot) {
            case OP_TYPE_LLVM_MLIR_CONSTANT: case OP_TYPE_LLVM_MLIR_ZERO:
            case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB: case OP_TYPE_LLVM_MUL:
            case OP_TYPE_LLVM_AND: case OP_TYPE_LLVM_OR: case OP_TYPE_LLVM_XOR:
            case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR:
            case OP_TYPE_LLVM_ZEXT: case OP_TYPE_LLVM_SEXT: case OP_TYPE_LLVM_TRUNC:
            case OP_TYPE_LLVM_GEP: case OP_TYPE_LLVM_LOAD:
            case OP_TYPE_LLVM_FMUL: case OP_TYPE_LLVM_FADD:
            case OP_TYPE_LLVM_BITCAST: case OP_TYPE_LLVM_INTTOPTR: case OP_TYPE_LLVM_PTRTOINT:
                break;
            default:
                body_ok = false; break;
            }
        }
        if (!body_ok) continue;

        int64_t init_c = 0, lim_c = 0, step_c = 0;
        uint32_t iw = 0, lw = 0, sw = 0;
        if (!cf_get_int_const(ctx, MLIR_GetOpSuccessorOperand(ctx, pterm, 0, iv_arg), &init_c, &iw))
            continue;
        if (!cf_get_int_const(ctx, lim_v, &lim_c, &lw)) continue;
        init_c = cf_sext(init_c, iw ? iw : iv_w);
        lim_c = cf_sext(lim_c, lw ? lw : iv_w);
        MLIR_ValueHandle iv_next = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, iv_arg);
        MLIR_OpHandle iv_add = MLIR_GetValueDefiningOp(ctx, iv_next);
        if (iv_add == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, iv_add) != OP_TYPE_LLVM_ADD)
            continue;
        if (!vec_blk_has(ctx, bblk, iv_add)) continue;
        if (MLIR_GetOpOperand(ctx, iv_add, 0) != iv) continue;
        if (!cf_get_int_const(ctx, MLIR_GetOpOperand(ctx, iv_add, 1), &step_c, &sw)) continue;
        step_c = cf_sext(step_c, sw ? sw : iv_w);
        if (step_c <= 0) continue;
        if (pred == 6 && (init_c < 0 || lim_c < 0)) continue;
        int64_t diff = lim_c - init_c;
        if (diff <= 0 || (diff % step_c) != 0) continue;
        int64_t trip = diff / step_c;
        if (trip < 2 || trip > 1000000000ll) continue;

        // Find the reduction: acc = fadd(acc, fmul(load, load)), fed back.
        size_t acc_arg = hna;
        MLIR_OpHandle fadd = MLIR_INVALID_HANDLE, fmul = MLIR_INVALID_HANDLE;
        MLIR_OpHandle ld0 = MLIR_INVALID_HANDLE, ld1 = MLIR_INVALID_HANDLE;
        for (size_t a = 0; a < hna; a++) {
            if (a == iv_arg) continue;
            MLIR_ValueHandle acc = MLIR_GetBlockArg(ctx, hblk, a);
            MLIR_TypeHandle at = MLIR_GetValueType(ctx, acc);
            if (MLIR_GetTypeKind(ctx, at) != MLIR_TYPE_KIND_FLOAT) continue;
            if (MLIR_GetTypeWidth(ctx, at) != 64) continue;
            MLIR_ValueHandle nxt = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, a);
            MLIR_OpHandle fd = MLIR_GetValueDefiningOp(ctx, nxt);
            if (fd == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, fd) != OP_TYPE_LLVM_FADD)
                continue;
            if (!vec_blk_has(ctx, bblk, fd)) continue;
            MLIR_ValueHandle x = MLIR_GetOpOperand(ctx, fd, 0);
            MLIR_ValueHandle y = MLIR_GetOpOperand(ctx, fd, 1);
            MLIR_ValueHandle mulv = MLIR_INVALID_HANDLE;
            if (x == acc) mulv = y;
            else if (y == acc) mulv = x;
            else continue;
            MLIR_OpHandle fm = MLIR_GetValueDefiningOp(ctx, mulv);
            if (fm == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, fm) != OP_TYPE_LLVM_FMUL)
                continue;
            if (!vec_blk_has(ctx, bblk, fm)) continue;
            MLIR_OpHandle l0 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, fm, 0));
            MLIR_OpHandle l1 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, fm, 1));
            if (l0 == MLIR_INVALID_HANDLE || l1 == MLIR_INVALID_HANDLE) continue;
            if (MLIR_GetOpType(ctx, l0) != OP_TYPE_LLVM_LOAD) continue;
            if (MLIR_GetOpType(ctx, l1) != OP_TYPE_LLVM_LOAD) continue;
            if (!vec_blk_has(ctx, bblk, l0) || !vec_blk_has(ctx, bblk, l1)) continue;
            acc_arg = a; fadd = fd; fmul = fm; ld0 = l0; ld1 = l1;
            break;
        }
        if (acc_arg >= hna) continue;

        // No other load, and no value defined in the loop is live outside
        // except the accumulator (and a passthrough / the final iv).
        bool extra_load = false;
        for (size_t i = 0; i + 1 < bno; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bblk, i);
            if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_LOAD) continue;
            if (op != ld0 && op != ld1) { extra_load = true; break; }
        }
        if (extra_load) continue;
        bool live_out = false;
        for (size_t i = 0; i + 1 < bno && !live_out; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bblk, i);
            if (MLIR_GetOpNumResults(ctx, op) != 1) continue;
            if (vec_used_outside(ctx, MLIR_GetOpResult(ctx, op, 0), hblk, bblk, pre))
                live_out = true;
        }
        if (live_out) continue;

        MLIR_ValueHandle acc = MLIR_GetBlockArg(ctx, hblk, acc_arg);
        // Header args other than iv/acc must be passthrough if used outside.
        bool args_ok = true;
        for (size_t a = 0; a < hna; a++) {
            MLIR_ValueHandle arg = MLIR_GetBlockArg(ctx, hblk, a);
            if (!vec_used_outside(ctx, arg, hblk, bblk, pre)) continue;
            if (a == acc_arg || a == iv_arg) continue;
            if (MLIR_GetOpSuccessorOperand(ctx, bterm, 0, a) != arg) { args_ok = false; break; }
        }
        if (!args_ok) continue;

        // Both load addresses affine in iv, element size 8. Parsed fully
        // before any IR is inserted, so a rejected candidate leaves the
        // function untouched.
        int64_t strides[2];
        int64_t idx0s[2];
        MLIR_ValueHandle bases[2], syms[2], idx_tys_src[2];
        MLIR_TypeHandle elem_tys[2], ptr_tys[2];
        bool addr_ok = true;
        MLIR_OpHandle lds[2]; lds[0] = ld0; lds[1] = ld1;
        for (int li = 0; li < 2 && addr_ok; li++) {
            MLIR_ValueHandle loaded = MLIR_GetOpResult(ctx, lds[li], 0);
            MLIR_TypeHandle lty = MLIR_GetValueType(ctx, loaded);
            if (MLIR_GetTypeKind(ctx, lty) != MLIR_TYPE_KIND_FLOAT ||
                MLIR_GetTypeWidth(ctx, lty) != 64) { addr_ok = false; break; }
            MLIR_ValueHandle pv = MLIR_GetOpOperand(ctx, lds[li], 0);
            MLIR_OpHandle gep = MLIR_GetValueDefiningOp(ctx, pv);
            if (gep == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, gep) != OP_TYPE_LLVM_GEP ||
                MLIR_GetOpNumOperands(ctx, gep) != 2) { addr_ok = false; break; }
            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gep, MLIR_KEY_ELEM_TYPE);
            if (eta == MLIR_INVALID_HANDLE) { addr_ok = false; break; }
            MLIR_TypeHandle et = MLIR_GetAttributeTypeValue(ctx, eta);
            if (MLIR_GetTypeKind(ctx, et) != MLIR_TYPE_KIND_FLOAT ||
                MLIR_GetTypeWidth(ctx, et) != 64) { addr_ok = false; break; }
            MLIR_ValueHandle base = MLIR_GetOpOperand(ctx, gep, 0);
            MLIR_ValueHandle idx = MLIR_GetOpOperand(ctx, gep, 1);
            if (vec_defined_in(ctx, base, hblk, bblk)) { addr_ok = false; break; }
            VecAff af = vec_aff_parse(ctx, idx, iv, hblk, bblk, 8);
            if (!af.ok || af.coeff < 0) { addr_ok = false; break; }
            if (af.sym && vec_defined_in(ctx, af.sym, hblk, bblk)) { addr_ok = false; break; }
            if (af.coeff > (INT64_C(0x7fffffffffffffff) / 8) / (step_c > 0 ? step_c : 1)) {
                addr_ok = false; break;
            }
            int64_t stride = af.coeff * 8 * step_c;
            int64_t idx0 = init_c * af.coeff + af.add;
            if (idx0 > 0x7fffffffll || idx0 < -0x80000000ll) { addr_ok = false; break; }
            bases[li] = base;
            syms[li] = af.sym;
            idx0s[li] = idx0;
            strides[li] = stride;
            elem_tys[li] = et;
            ptr_tys[li] = MLIR_GetValueType(ctx, pv);
            idx_tys_src[li] = idx;
        }
        if (!addr_ok) continue;

        MLIR_ValueHandle ptrs[2];
        for (int li = 0; li < 2; li++) {
            MLIR_ValueHandle p = bases[li];
            if (idx0s[li] != 0) {
                MLIR_TypeHandle ity = MLIR_GetValueType(ctx, idx_tys_src[li]);
                MLIR_ValueHandle ic = vec_insert_const(ctx, pre, ity, idx0s[li]);
                p = vec_insert_gep(ctx, pre, p, ic, ptr_tys[li], elem_tys[li], (int32_t)idx0s[li]);
            }
            if (syms[li])
                p = vec_insert_gep(ctx, pre, p, syms[li], ptr_tys[li], elem_tys[li],
                                   (int32_t)0x80000000);
            ptrs[li] = p;
        }

        // Materialise the intrinsic just before the (still intact) preheader branch.
        MLIR_TypeHandle i64 = MLIR_CreateTypeInteger(ctx, 64, false);
        MLIR_TypeHandle acc_ty = MLIR_GetValueType(ctx, acc);
        MLIR_ValueHandle csa = vec_insert_const(ctx, pre, i64, strides[0]);
        MLIR_ValueHandle csb = vec_insert_const(ctx, pre, i64, strides[1]);
        MLIR_ValueHandle ctr = vec_insert_const(ctx, pre, i64, trip);
        MLIR_ValueHandle acc0 = MLIR_GetOpSuccessorOperand(ctx, pterm, 0, acc_arg);
        MLIR_ValueHandle args[6];
        args[0] = ptrs[0]; args[1] = ptrs[1]; args[2] = csa; args[3] = csb;
        args[4] = ctr; args[5] = acc0;
        static char fdot_name[] = "tinyc.aarch64.fdot2";
        string inms; inms.str = fdot_name; inms.size = 19;
        MLIR_NamedAttr iattr = MLIR_Named(MLIR_KEY_INTRIN,
                                          MLIR_CreateAttributeString(ctx, inms));
        MLIR_OpSpec isp;
        memset(&isp, 0, sizeof(isp));
        isp.type = OP_TYPE_LLVM_CALL_INTRINSIC;
        isp.operands = args; isp.n_operands = 6;
        isp.result_types = &acc_ty; isp.n_results = 1;
        isp.attrs = &iattr; isp.n_attrs = 1;
        MLIR_OpHandle call = MLIR_CreateOpFromSpec(ctx, &isp);
        MLIR_InsertBlockOpAtIndex(ctx, pre, call, MLIR_GetBlockNumOps(ctx, pre) - 1);
        MLIR_ValueHandle result = MLIR_GetOpResult(ctx, call, 0);

        // Final iv, if the exit (or anything outside) reads it.
        MLIR_ValueHandle iv_final = MLIR_INVALID_HANDLE;
        if (vec_used_outside(ctx, iv, hblk, bblk, pre)) {
            int64_t fv = init_c + trip * step_c;
            iv_final = vec_insert_const(ctx, pre, iv_ty, fv);
        }
        // Passthrough args: outside uses see the preheader incoming value.
        for (size_t a = 0; a < hna; a++) {
            MLIR_ValueHandle arg = MLIR_GetBlockArg(ctx, hblk, a);
            if (a == acc_arg) vec_replace_outside(ctx, arg, result, hblk, bblk);
            else if (a == iv_arg) {
                if (iv_final) vec_replace_outside(ctx, arg, iv_final, hblk, bblk);
            } else if (vec_used_outside(ctx, arg, hblk, bblk, pre)) {
                vec_replace_outside(ctx, arg,
                    MLIR_GetOpSuccessorOperand(ctx, pterm, 0, a), hblk, bblk);
            }
        }

        // Preheader skips the loop and lands on the original exit.
        MLIR_EraseOp(ctx, pterm);
        MLIR_AppendBlockOp(ctx, pre, opt_create_br(ctx, eblk, NULL, 0));
        // Header no longer exits, so the exit's only predecessor is the preheader
        // (the result dominates it). The body stays, unreachable.
        MLIR_EraseOp(ctx, hterm);
        MLIR_AppendBlockOp(ctx, hblk, opt_create_br(ctx, bblk, NULL, 0));

        if (getenv("TINYC_VECDOT_LOG")) {
            fprintf(stderr, "vecdot trip=%lld strideA=%lld strideB=%lld\n",
                    (long long)trip, (long long)strides[0], (long long)strides[1]);
        }
        (void)fadd; (void)fmul;
        return true;
    }
    return false;
}

static void vecdot_func(MLIR_Context *ctx, MLIR_OpHandle fn) {
    if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) return;
    for (int n = 0; n < 8; n++)
        if (!vecdot_try(ctx, fn)) return;
}

void mlir_llvm_vecdot(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (getenv("TINYC_NO_VECDOT")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        vecdot_func(ctx, fn);
    }
}

void mlir_llvm_unroll(MLIR_Context *ctx, MLIR_OpHandle module) {
    outline_cold_module(ctx, module, true);
    if (getenv("TINYC_NO_UNROLL")) return;
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t n = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        iv_sr_func(ctx, fn);
    }
    mlir_llvm_dce(ctx, module);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        iv_widen_func(ctx, fn);
        constfold_func(ctx, fn);
    }
    mlir_llvm_dce(ctx, module);
    for (size_t i = 0; i < n; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        unroll_func(ctx, fn);
        if (MLIR_GetOpNumRegions(ctx, fn) > 0 &&
            MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, fn, 0)) <= 24) {
            simplify_cfg_func(ctx, fn);
            if (split_monotone_loop_func(ctx, fn)) {
                constfold_func(ctx, fn);
                unroll_func(ctx, fn);
            }
        }
    }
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
        if (!opt_fn_has_internal_linkage(ctx, op)) continue;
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
        if (!opt_fn_has_internal_linkage(ctx, op)) continue;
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
                    MLIR_EraseOp(ctx, op);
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
