// LLVM-dialect load CSE / value numbering (EarlyCSE-style). See header.
//
// IMPORTANT: this runs in the wasm->macho pipeline where the context has
// `no_def_use_tracking = true` (examples/tinyc/driver.c). In that mode
// MLIR_ReplaceAllUsesOfValue is a no-op and MLIR_GetValueNumUses is
// unreliable, so — like mlir_llvm_mem2reg.c — this pass rewrites operands
// itself (an explicit value->value replacement map + a final sweep) and
// computes its own use counts for the dead-code elimination of detached
// address chains.
#include "mlir_llvm_load_cse.h"
#include "mlir_passes.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// ===========================================================================
// uintptr -> int64 open-addressing map (replacement map, use counts).
// Key 0 is reserved as "empty".
// ===========================================================================
typedef struct { uintptr_t *keys; int64_t *vals; size_t cap, n; } PMap;

static void pmap_init(PMap *m, size_t hint) {
    size_t c = 16; while (c < hint * 2 + 16) c <<= 1;
    m->cap = c; m->n = 0;
    m->keys = (uintptr_t *)calloc(c, sizeof(uintptr_t));
    m->vals = (int64_t *)calloc(c, sizeof(int64_t));
}
static void pmap_free(PMap *m) { free(m->keys); free(m->vals); }
static size_t pmap_slot(uintptr_t *keys, size_t cap, uintptr_t k) {
    // Native handles are dense indices, upstream ones aligned pointers.
    size_t i = (size_t)(((k ^ (k >> 4)) * 11400714819323198485ull) >> 20) & (cap - 1);
    while (keys[i] && keys[i] != k) i = (i + 1) & (cap - 1);
    return i;
}
static void pmap_grow(PMap *m) {
    size_t nc = m->cap << 1;
    uintptr_t *nk = (uintptr_t *)calloc(nc, sizeof(uintptr_t));
    int64_t *nv = (int64_t *)calloc(nc, sizeof(int64_t));
    for (size_t i = 0; i < m->cap; i++) if (m->keys[i]) {
        size_t s = pmap_slot(nk, nc, m->keys[i]);
        nk[s] = m->keys[i]; nv[s] = m->vals[i];
    }
    free(m->keys); free(m->vals);
    m->keys = nk; m->vals = nv; m->cap = nc;
}
static void pmap_put(PMap *m, uintptr_t k, int64_t v) {
    if (!k) return;
    if (m->n * 2 >= m->cap) pmap_grow(m);
    size_t s = pmap_slot(m->keys, m->cap, k);
    if (!m->keys[s]) { m->keys[s] = k; m->n++; }
    m->vals[s] = v;
}
static bool pmap_get(PMap *m, uintptr_t k, int64_t *out) {
    if (!k || m->cap == 0) return false;
    size_t s = pmap_slot(m->keys, m->cap, k);
    if (!m->keys[s]) return false;
    if (out) *out = m->vals[s];
    return true;
}

// ===========================================================================
// Scoped value-number map (chained, push/pop on the dominator-tree walk).
// ===========================================================================
typedef struct {
    char            *key;
    size_t           keylen;
    MLIR_ValueHandle val;
    uint64_t         gen;
    size_t           store_idx;
    int              next;
} LcEnt;
typedef struct { LcEnt *ents; size_t n, cap; int *buckets; size_t nbuckets; } LcMap;

static uint64_t lcse_hash(const char *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)p[i]; h *= 1099511628211ull; }
    return h;
}
static void lcse_map_init(LcMap *m, size_t nops) {
    size_t nb = 16; while (nb < nops * 2 + 16) nb <<= 1;
    m->nbuckets = nb;
    m->buckets = (int *)malloc(nb * sizeof(int));
    for (size_t i = 0; i < nb; i++) m->buckets[i] = -1;
    m->cap = nops * 2 + 16;
    m->ents = (LcEnt *)malloc(m->cap * sizeof(LcEnt));
    m->n = 0;
}
static void lcse_map_free(LcMap *m) {
    for (size_t i = 0; i < m->n; i++) free(m->ents[i].key);
    free(m->ents); free(m->buckets);
}
static int lcse_lookup(LcMap *m, const char *key, size_t keylen) {
    uint64_t h = lcse_hash(key, keylen) & (m->nbuckets - 1);
    for (int e = m->buckets[h]; e != -1; e = m->ents[e].next)
        if (m->ents[e].keylen == keylen && memcmp(m->ents[e].key, key, keylen) == 0)
            return e;
    return -1;
}
static void lcse_insert(LcMap *m, const char *key, size_t keylen,
                        MLIR_ValueHandle val, uint64_t gen, size_t store_idx) {
    if (m->n == m->cap) { m->cap *= 2; m->ents = (LcEnt *)realloc(m->ents, m->cap * sizeof(LcEnt)); }
    uint64_t h = lcse_hash(key, keylen) & (m->nbuckets - 1);
    LcEnt *e = &m->ents[m->n];
    e->key = (char *)malloc(keylen ? keylen : 1);
    memcpy(e->key, key, keylen);
    e->keylen = keylen; e->val = val; e->gen = gen; e->store_idx = store_idx;
    e->next = m->buckets[h]; m->buckets[h] = (int)m->n; m->n++;
}
static void lcse_pop_to(LcMap *m, size_t scope) {
    while (m->n > scope) {
        m->n--;
        LcEnt *e = &m->ents[m->n];
        uint64_t h = lcse_hash(e->key, e->keylen) & (m->nbuckets - 1);
        m->buckets[h] = e->next;
        free(e->key);
    }
}

// ===========================================================================
// Key builder.
// ===========================================================================
typedef struct { char *p; size_t n, cap; } KB;
static void kb_init(KB *k) { k->cap = 256; k->p = (char *)malloc(k->cap); k->n = 0; }
static void kb_free(KB *k) { free(k->p); }
static void kb_reset(KB *k) { k->n = 0; }
static void kb_bytes(KB *k, const char *b, size_t n) {
    if (k->n + n > k->cap) { while (k->n + n > k->cap) k->cap *= 2; k->p = (char *)realloc(k->p, k->cap); }
    memcpy(k->p + k->n, b, n); k->n += n;
}
static void kb_u64(KB *k, uint64_t v) { kb_bytes(k, (char *)&v, sizeof(v)); }

// ===========================================================================
// Op classification.
// ===========================================================================
// Pure, deterministic value op recursed through when structurally keying a
// load address, and removable by DCE once its address chain is detached.
static bool lc_is_transparent(MLIR_Context *ctx, MLIR_OpHandle op) {
    switch (MLIR_GetOpType(ctx, op)) {
    case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB: case OP_TYPE_LLVM_MUL:
    case OP_TYPE_LLVM_AND: case OP_TYPE_LLVM_OR:  case OP_TYPE_LLVM_XOR:
    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR:
    case OP_TYPE_LLVM_ZEXT: case OP_TYPE_LLVM_SEXT: case OP_TYPE_LLVM_TRUNC:
    case OP_TYPE_LLVM_PTRTOINT: case OP_TYPE_LLVM_MLIR_CONSTANT:
    case OP_TYPE_LLVM_INTTOPTR: case OP_TYPE_LLVM_GEP:
    case OP_TYPE_LLVM_BITCAST:
        return true;
    default:
        return false;
    }
}
static bool lc_is_load(MLIR_Context *ctx, MLIR_OpHandle op) { return MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_LOAD; }
static bool lc_is_store(MLIR_Context *ctx, MLIR_OpHandle op) { return MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_STORE; }

// True iff `op` bumps the memory generation (clobbers all available values)
// when encountered during the walk. MUST match lc_process_block exactly: a
// store clobbers; a malformed load (!=1 result) clobbers; a call / unknown
// (non-pure) op clobbers; the block terminator and pure / normal-load ops do
// not. Shared by lc_process_block and the join-clobber precompute so the two
// can never disagree (a weaker precompute would forward stale values).
static bool lc_op_bumps_gen(MLIR_Context *ctx, MLIR_OpHandle op, MLIR_OpHandle term) {
    if (op == term) return false;
    if (lc_is_load(ctx, op)) return MLIR_GetOpNumResults(ctx, op) != 1;
    if (lc_is_store(ctx, op)) return true;
    return !MLIR_OpHasTrait(ctx, op, MLIR_T_PURE);
}

// Follow the replacement map to the canonical value (flat: replacement targets
// are leaders that are never themselves replaced, but loop defensively).
static MLIR_ValueHandle lc_canon(PMap *repl, MLIR_ValueHandle v) {
    int64_t r; int guard = 0;
    while (pmap_get(repl, (uintptr_t)v, &r) && (MLIR_ValueHandle)r != v && guard++ < 64)
        v = (MLIR_ValueHandle)r;
    return v;
}

static void lc_emit_op_ident(KB *k, MLIR_Context *ctx, MLIR_OpHandle op) {
    kb_u64(k, (uint64_t)MLIR_GetOpType(ctx, op));
    size_t na = MLIR_GetOpNumAttributes(ctx, op);
    kb_u64(k, na);
    for (size_t i = 0; i < na; i++) {
        MLIR_AttributeHandle a = MLIR_GetOpAttribute(ctx, op, i);
        kb_u64(k, MLIR_GetOpAttributeKey(ctx, op, i));
        // Attributes are uniqued: equal values are equal handles.
        kb_u64(k, (uint64_t)a);
    }
}

// Encode the structure of the expression producing `v` (canonicalised through
// `repl`). Recursion stops at non-transparent defs (block args, loads, calls),
// encoded as opaque SSA-handle leaves.
static void lc_emit_value(KB *k, MLIR_Context *ctx, PMap *repl, MLIR_ValueHandle v, int depth) {
    v = lc_canon(repl, v);
    MLIR_OpHandle d = (v == MLIR_INVALID_HANDLE) ? MLIR_INVALID_HANDLE : MLIR_GetValueDefiningOp(ctx, v);
    if (depth <= 0 || d == MLIR_INVALID_HANDLE || !lc_is_transparent(ctx, d)) {
        kb_bytes(k, "#", 1); kb_u64(k, (uint64_t)v); return;
    }
    kb_bytes(k, "(", 1);
    lc_emit_op_ident(k, ctx, d);
    kb_u64(k, (uint64_t)MLIR_GetOpResultType(ctx, d, 0));
    size_t no = MLIR_GetOpNumOperands(ctx, d);
    kb_u64(k, no);
    for (size_t i = 0; i < no; i++)
        lc_emit_value(k, ctx, repl, MLIR_GetOpOperand(ctx, d, i), depth - 1);
    kb_bytes(k, ")", 1);
}
static void lc_build_load_key(KB *k, MLIR_Context *ctx, PMap *repl, MLIR_OpHandle op) {
    kb_reset(k);
    kb_bytes(k, "L", 1);
    kb_u64(k, (uint64_t)MLIR_GetOpResultType(ctx, op, 0));
    size_t no = MLIR_GetOpNumOperands(ctx, op);
    kb_u64(k, no);
    for (size_t i = 0; i < no; i++)
        lc_emit_value(k, ctx, repl, MLIR_GetOpOperand(ctx, op, i), 24);
}

// Build the key a single-operand `llvm.load` from this store's address (operand
// 1), producing the stored value's type, WOULD have. A later load with the same
// structural address and type then forwards to the stored value (operand 0).
// Mirrors lc_build_load_key for a 1-operand load exactly so the keys collide.
static void lc_build_store_key(KB *k, MLIR_Context *ctx, PMap *repl, MLIR_OpHandle op) {
    kb_reset(k);
    kb_bytes(k, "L", 1);
    kb_u64(k, (uint64_t)MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 0)));
    kb_u64(k, 1);
    lc_emit_value(k, ctx, repl, MLIR_GetOpOperand(ctx, op, 1), 24);
}

// ===========================================================================
// Per-region CFG / dominator state.
// ===========================================================================
typedef struct {
    MLIR_Context     *ctx;
    size_t            nb;
    MLIR_BlockHandle *blocks;
    MLIR_OpHandle    *terms;
    size_t *succ_off, *succ, *pred_off, *pred;
    size_t *rpo; size_t nrpo;
    size_t *po_num, *idom, *dom_off, *dom_child;
    char *blk_write;   // [nb]: block contains a memory clobber (lc_op_bumps_gen)
    char *join_clob;   // [nb]: a >1-pred block whose idom..block region clobbers
} Cfg;

static size_t cfg_bidx(Cfg *c, MLIR_BlockHandle b) {
    for (size_t i = 0; i < c->nb; i++) if (c->blocks[i] == b) return i;
    return SIZE_MAX;
}
static void cfg_rpo(Cfg *c) {
    char *vis = (char *)calloc(c->nb, 1);
    size_t *stk = (size_t *)malloc(c->nb * sizeof(size_t));
    size_t *it = (size_t *)malloc(c->nb * sizeof(size_t));
    size_t *po = (size_t *)malloc(c->nb * sizeof(size_t));
    size_t npo = 0, sp = 0;
    if (c->nb > 0) { stk[sp] = 0; it[sp] = 0; vis[0] = 1; sp++; }
    while (sp > 0) {
        size_t b = stk[sp - 1];
        size_t e0 = c->succ_off[b], e1 = c->succ_off[b + 1];
        if (it[sp - 1] < e1 - e0) {
            size_t s = c->succ[e0 + it[sp - 1]]; it[sp - 1]++;
            if (!vis[s]) { vis[s] = 1; stk[sp] = s; it[sp] = 0; sp++; }
        } else { po[npo++] = b; sp--; }
    }
    for (size_t i = 0; i < c->nb; i++) c->po_num[i] = SIZE_MAX;
    for (size_t i = 0; i < npo; i++) c->po_num[po[i]] = i;
    c->nrpo = npo;
    for (size_t i = 0; i < npo; i++) c->rpo[i] = po[npo - 1 - i];
    free(vis); free(stk); free(it); free(po);
}
static size_t lcse_cfg_intersect(Cfg *c, size_t a, size_t b) {
    while (a != b) {
        while (c->po_num[a] < c->po_num[b]) a = c->idom[a];
        while (c->po_num[b] < c->po_num[a]) b = c->idom[b];
    }
    return a;
}
static void cfg_doms(Cfg *c) {
    for (size_t i = 0; i < c->nb; i++) c->idom[i] = SIZE_MAX;
    if (c->nrpo == 0) { c->dom_off = (size_t *)calloc(c->nb + 1, sizeof(size_t));
                        c->dom_child = (size_t *)malloc(sizeof(size_t)); return; }
    size_t entry = c->rpo[0];
    c->idom[entry] = entry;
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 0; i < c->nrpo; i++) {
            size_t b = c->rpo[i];
            if (b == entry) continue;
            size_t newidom = SIZE_MAX;
            for (size_t e = c->pred_off[b]; e < c->pred_off[b + 1]; e++) {
                size_t p = c->pred[e];
                if (c->po_num[p] == SIZE_MAX || c->idom[p] == SIZE_MAX) continue;
                newidom = (newidom == SIZE_MAX) ? p : lcse_cfg_intersect(c, p, newidom);
            }
            if (newidom != SIZE_MAX && c->idom[b] != newidom) { c->idom[b] = newidom; changed = true; }
        }
    }
    size_t *cnt = (size_t *)calloc(c->nb + 1, sizeof(size_t));
    for (size_t b = 0; b < c->nb; b++)
        if (c->idom[b] != SIZE_MAX && b != entry) cnt[c->idom[b]]++;
    c->dom_off = (size_t *)malloc((c->nb + 1) * sizeof(size_t));
    c->dom_off[0] = 0;
    for (size_t i = 0; i < c->nb; i++) c->dom_off[i + 1] = c->dom_off[i] + cnt[i];
    c->dom_child = (size_t *)malloc((c->dom_off[c->nb] ? c->dom_off[c->nb] : 1) * sizeof(size_t));
    size_t *fill = (size_t *)calloc(c->nb, sizeof(size_t));
    for (size_t b = 0; b < c->nb; b++) {
        if (c->idom[b] == SIZE_MAX || b == entry) continue;
        size_t d = c->idom[b];
        c->dom_child[c->dom_off[d] + fill[d]++] = b;
    }
    free(cnt); free(fill);
}

// Precompute, for every join (>1-predecessor) block b, whether the CFG region
// strictly between idom(b) and b contains a memory clobber. Without MemorySSA
// the walk must, at a join, drop any ancestor value that a store on a sibling
// path could have clobbered before the merge. The unconditional "clobber at
// every join" that this replaces is needlessly pessimistic: it also kills
// store-to-load forwarding across `a||b||c||d` short-circuit chains, whose
// merge blocks are joins but whose sibling paths contain no stores at all.
//
// The between-region is computed by reverse-BFS from b's predecessors, stopping
// before expanding d=idom(b). Because d dominates b, every path entry->b passes
// through d, so the BFS stays within blocks dominated by d and always
// terminates at d. CRUCIAL for loops: a join reached via a back-edge (a loop
// header) is itself re-reached by the reverse walk through the latch, so the
// loop body AND the header are scanned -- loop-carried stores correctly force a
// clobber. Any uncertainty (unknown idom, an unreachable block on the way) is
// resolved conservatively to "clobbers".
static void cfg_join_clob(Cfg *c) {
    c->blk_write = (char *)calloc(c->nb ? c->nb : 1, 1);
    c->join_clob = (char *)calloc(c->nb ? c->nb : 1, 1);
    for (size_t b = 0; b < c->nb; b++) {
        MLIR_OpHandle term = c->terms[b];
        size_t no = MLIR_GetBlockNumOps(c->ctx, c->blocks[b]);
        for (size_t i = 0; i < no; i++)
            if (lc_op_bumps_gen(c->ctx, MLIR_GetBlockOp(c->ctx, c->blocks[b], i), term)) {
                c->blk_write[b] = 1; break;
            }
    }
    char *vis = (char *)malloc(c->nb ? c->nb : 1);
    size_t *q = (size_t *)malloc((c->nb ? c->nb : 1) * sizeof(size_t));
    for (size_t b = 0; b < c->nb; b++) {
        if (c->pred_off[b + 1] - c->pred_off[b] <= 1) continue;   // not a join
        size_t d = c->idom[b];
        if (d == SIZE_MAX) { c->join_clob[b] = 1; continue; }
        memset(vis, 0, c->nb);
        size_t head = 0, tail = 0; bool clob = false;
        for (size_t e = c->pred_off[b]; e < c->pred_off[b + 1] && !clob; e++) {
            size_t p = c->pred[e];
            if (p == d) continue;                       // d's stores already in gen
            if (c->po_num[p] == SIZE_MAX) { clob = true; break; }  // unreachable
            if (!vis[p]) { vis[p] = 1; q[tail++] = p; }
        }
        while (tail > head && !clob) {
            size_t x = q[head++];
            if (c->blk_write[x]) { clob = true; break; }
            for (size_t e = c->pred_off[x]; e < c->pred_off[x + 1]; e++) {
                size_t p = c->pred[e];
                if (p == d) continue;                   // stop at idom
                if (c->po_num[p] == SIZE_MAX) { clob = true; break; }
                if (!vis[p]) { vis[p] = 1; q[tail++] = p; }
            }
        }
        c->join_clob[b] = clob ? 1 : 0;
    }
    free(vis); free(q);
}

// ===========================================================================
// Dominator-tree walk: collect load replacements (no IR mutation yet).
// ===========================================================================
typedef struct {
    string *names;
    size_t  n;
    size_t *ht;
    size_t  hmask;
} LcNoEscGlobals;

static bool lc_is_noesc_global(const LcNoEscGlobals *g, string name) {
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

static bool lc_get_global_name(MLIR_Context *ctx, MLIR_OpHandle op, string *out) {
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_NAME);
    if (!a) a = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
    if (!a) return false;
    string s = MLIR_GetAttributeString(ctx, a);
    if (s.size && s.str[0] == '@') { s.str++; s.size--; }
    if (!s.size) return false;
    *out = s;
    return true;
}

typedef struct {
    MLIR_ValueHandle base;
    MLIR_TypeHandle  struct_ty;
    int32_t          field_idx;
    int64_t          off;
    uint32_t         sz;
    bool             has_off;
    bool             is_local_alloca;
    bool             is_global;
    bool             is_noesc_global;
    string           gname;
} LcAddr;

static uint32_t lc_scalar_bytes(MLIR_Context *ctx, MLIR_TypeHandle ty) {
    MLIR_TypeKind k = MLIR_GetTypeKind(ctx, ty);
    if (k == MLIR_TYPE_KIND_INTEGER) {
        uint32_t w = MLIR_GetTypeWidth(ctx, ty);
        return w ? (w + 7u) / 8u : 0u;
    }
    if (k == MLIR_TYPE_KIND_FLOAT) {
        uint32_t w = MLIR_GetTypeWidth(ctx, ty);
        return w ? w / 8u : 0u;
    }
    if (k == MLIR_TYPE_KIND_LLVM_POINTER) return 8u;
    return 0u;
}

static void lc_decompose_addr(MLIR_Context *ctx, PMap *repl, PMap *local_allocas,
                              const LcNoEscGlobals *noesc,
                              MLIR_ValueHandle ptr, uint32_t acc_sz, LcAddr *out) {
    memset(out, 0, sizeof(*out));
    out->struct_ty = MLIR_INVALID_HANDLE;
    out->field_idx = -1;
    out->sz = acc_sz;
    ptr = lc_canon(repl, ptr);
    MLIR_ValueHandle cur = ptr;
    int64_t off = 0;
    bool has_off = true;
    for (int depth = 0; depth < 4; depth++) {
        MLIR_OpHandle def = (cur != MLIR_INVALID_HANDLE && MLIR_GetValueKind(ctx, cur) == MLIR_VALUE_OP_RESULT)
                            ? MLIR_GetValueDefiningOp(ctx, cur) : MLIR_INVALID_HANDLE;
        if (def == MLIR_INVALID_HANDLE || MLIR_GetOpType(ctx, def) != OP_TYPE_LLVM_GEP) break;
        MLIR_ValueHandle base = lc_canon(repl, MLIR_GetOpOperand(ctx, def, 0));
        if (MLIR_GetOpNumOperands(ctx, def) == 1) {
            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, def, MLIR_KEY_ELEM_TYPE);
            MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, def, MLIR_KEY_RAW_CONSTANT_INDICES);
            if (eta && ria) {
                MLIR_TypeHandle ety = MLIR_GetAttributeTypeValue(ctx, eta);
                int32_t cidx[4];
                size_t ni = MLIR_GetAttributeDenseI32(ctx, ria, cidx, 4);
                if (out->struct_ty == MLIR_INVALID_HANDLE && ni == 2 && cidx[0] == 0 && cidx[1] >= 0 &&
                    MLIR_GetTypeKind(ctx, ety) == MLIR_TYPE_KIND_LLVM_STRUCT &&
                    (size_t)cidx[1] < MLIR_GetTypeLLVMStructNumFields(ctx, ety) &&
                    (depth == 0 ||
                     MLIR_GetTypeKind(ctx, MLIR_GetTypeLLVMStructField(ctx, ety, (size_t)cidx[1])) == MLIR_TYPE_KIND_LLVM_ARRAY ||
                     MLIR_GetTypeKind(ctx, MLIR_GetTypeLLVMStructField(ctx, ety, (size_t)cidx[1])) == MLIR_TYPE_KIND_LLVM_STRUCT)) {
                    out->struct_ty = ety;
                    out->field_idx = cidx[1];
                    has_off = false;
                    cur = base;
                    break;
                }
                if (has_off && ni == 1 && cidx[0] != (int32_t)0x80000000) {
                    uint32_t esz = lc_scalar_bytes(ctx, ety);
                    if (esz > 0) { off += (int64_t)cidx[0] * (int64_t)esz; cur = base; continue; }
                }
            }
        } else if (out->struct_ty == MLIR_INVALID_HANDLE && MLIR_GetOpNumOperands(ctx, def) == 3) {
            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, def, MLIR_KEY_ELEM_TYPE);
            if (eta) {
                MLIR_TypeHandle ety = MLIR_GetAttributeTypeValue(ctx, eta);
                if (MLIR_GetTypeKind(ctx, ety) == MLIR_TYPE_KIND_LLVM_STRUCT) {
                    MLIR_ValueHandle i0v = lc_canon(repl, MLIR_GetOpOperand(ctx, def, 1));
                    MLIR_ValueHandle i1v = lc_canon(repl, MLIR_GetOpOperand(ctx, def, 2));
                    MLIR_OpHandle d0 = (MLIR_GetValueKind(ctx, i0v) == MLIR_VALUE_OP_RESULT) ? MLIR_GetValueDefiningOp(ctx, i0v) : MLIR_INVALID_HANDLE;
                    MLIR_OpHandle d1 = (MLIR_GetValueKind(ctx, i1v) == MLIR_VALUE_OP_RESULT) ? MLIR_GetValueDefiningOp(ctx, i1v) : MLIR_INVALID_HANDLE;
                    if (d0 != MLIR_INVALID_HANDLE && d1 != MLIR_INVALID_HANDLE &&
                        MLIR_GetOpType(ctx, d0) == OP_TYPE_LLVM_MLIR_CONSTANT &&
                        MLIR_GetOpType(ctx, d1) == OP_TYPE_LLVM_MLIR_CONSTANT) {
                        MLIR_AttributeHandle a0 = MLIR_GetOpAttr(ctx, d0, MLIR_KEY_VALUE);
                        MLIR_AttributeHandle a1 = MLIR_GetOpAttr(ctx, d1, MLIR_KEY_VALUE);
                        int64_t fld_v = a1 ? MLIR_GetAttributeInteger(ctx, a1) : -1;
                        if (a0 && a1 && MLIR_GetAttributeInteger(ctx, a0) == 0 && fld_v >= 0 &&
                            (size_t)fld_v < MLIR_GetTypeLLVMStructNumFields(ctx, ety) &&
                            (depth == 0 ||
                             MLIR_GetTypeKind(ctx, MLIR_GetTypeLLVMStructField(ctx, ety, (size_t)fld_v)) == MLIR_TYPE_KIND_LLVM_ARRAY ||
                             MLIR_GetTypeKind(ctx, MLIR_GetTypeLLVMStructField(ctx, ety, (size_t)fld_v)) == MLIR_TYPE_KIND_LLVM_STRUCT)) {
                            out->struct_ty = ety;
                            out->field_idx = (int32_t)fld_v;
                            has_off = false;
                            cur = base;
                            break;
                        }
                    }
                }
            }
        }
        has_off = false;
        cur = base;
    }
    out->base = cur;
    out->off = off;
    out->has_off = has_off;
    if (cur != MLIR_INVALID_HANDLE && MLIR_GetValueKind(ctx, cur) == MLIR_VALUE_OP_RESULT) {
        MLIR_OpHandle bdef = MLIR_GetValueDefiningOp(ctx, cur);
        if (bdef != MLIR_INVALID_HANDLE) {
            MLIR_OpType bt = MLIR_GetOpType(ctx, bdef);
            if (bt == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                out->is_global = true;
                if (lc_get_global_name(ctx, bdef, &out->gname) &&
                    lc_is_noesc_global(noesc, out->gname))
                    out->is_noesc_global = true;
            } else if (bt == OP_TYPE_LLVM_ALLOCA) {
                int64_t v = 0;
                if (pmap_get(local_allocas, (uintptr_t)cur, &v) && v == 1)
                    out->is_local_alloca = true;
            }
        }
    }
}

static bool lc_type_contains_struct(MLIR_Context *ctx, MLIR_TypeHandle ty, MLIR_TypeHandle target, int depth) {
    if (ty == target) return true;
    if (depth <= 0 || ty == MLIR_INVALID_HANDLE) return false;
    MLIR_TypeKind k = MLIR_GetTypeKind(ctx, ty);
    if (k == MLIR_TYPE_KIND_LLVM_ARRAY) {
        return lc_type_contains_struct(ctx, MLIR_GetTypeElement(ctx, ty), target, depth - 1);
    }
    if (k == MLIR_TYPE_KIND_LLVM_STRUCT) {
        size_t nf = MLIR_GetTypeLLVMStructNumFields(ctx, ty);
        for (size_t i = 0; i < nf; i++) {
            if (lc_type_contains_struct(ctx, MLIR_GetTypeLLVMStructField(ctx, ty, i), target, depth - 1))
                return true;
        }
    }
    return false;
}

static bool lc_structs_disjoint(MLIR_Context *ctx, MLIR_TypeHandle s1, int32_t f1,
                                MLIR_TypeHandle s2, int32_t f2) {
    if (s1 == s2 || s1 == MLIR_INVALID_HANDLE || s2 == MLIR_INVALID_HANDLE) return false;
    string n1 = MLIR_GetTypeLLVMStructName(ctx, s1);
    string n2 = MLIR_GetTypeLLVMStructName(ctx, s2);
    if (n1.size <= 7 || memcmp(n1.str, "struct.", 7) != 0) return false;
    if (n2.size <= 7 || memcmp(n2.str, "struct.", 7) != 0) return false;
    size_t nf1 = MLIR_GetTypeLLVMStructNumFields(ctx, s1);
    size_t nf2 = MLIR_GetTypeLLVMStructNumFields(ctx, s2);
    if (nf1 < 2 || nf2 < 2) return false;
    // Reject structs whose first field is a byte array (generic buffer) or nested containment.
    MLIR_TypeHandle t10 = MLIR_GetTypeLLVMStructField(ctx, s1, 0);
    MLIR_TypeHandle t20 = MLIR_GetTypeLLVMStructField(ctx, s2, 0);
    if (MLIR_GetTypeKind(ctx, t10) == MLIR_TYPE_KIND_LLVM_ARRAY ||
        MLIR_GetTypeKind(ctx, t20) == MLIR_TYPE_KIND_LLVM_ARRAY) return false;
    if (lc_type_contains_struct(ctx, s1, s2, 3) || lc_type_contains_struct(ctx, s2, s1, 3))
        return false;
    // Common-initial-sequence guard (protects C header-cast idioms like Lua GCObject/TValue).
    size_t min_nf = nf1 < nf2 ? nf1 : nf2;
    size_t diff_k = 0;
    while (diff_k < min_nf &&
           MLIR_GetTypeLLVMStructField(ctx, s1, diff_k) == MLIR_GetTypeLLVMStructField(ctx, s2, diff_k))
        diff_k++;
    if ((size_t)f1 < diff_k && (size_t)f2 < diff_k) return false;
    return true;
}

static bool lc_addrs_disjoint(MLIR_Context *ctx, const LcAddr *a, const LcAddr *b) {
    if (a->base == MLIR_INVALID_HANDLE || b->base == MLIR_INVALID_HANDLE) return false;
    if (a->base != b->base) {
        if (a->is_local_alloca || b->is_local_alloca) return true;
        if (a->is_global && b->is_global) {
            if (a->gname.size && b->gname.size &&
                (a->gname.size != b->gname.size || memcmp(a->gname.str, b->gname.str, a->gname.size) != 0))
                return true;
            return false;
        }
        if ((a->is_noesc_global && !b->is_global) || (b->is_noesc_global && !a->is_global))
            return true;
        if (a->struct_ty != MLIR_INVALID_HANDLE && b->struct_ty != MLIR_INVALID_HANDLE &&
            a->struct_ty != b->struct_ty && a->field_idx >= 0 && b->field_idx >= 0)
            return lc_structs_disjoint(ctx, a->struct_ty, a->field_idx, b->struct_ty, b->field_idx);
        return false;
    }
    if (a->struct_ty != MLIR_INVALID_HANDLE && a->struct_ty == b->struct_ty &&
        a->field_idx >= 0 && b->field_idx >= 0 && a->field_idx != b->field_idx)
        return true;
    if (a->has_off && b->has_off && a->sz > 0 && b->sz > 0) {
        if (a->off + (int64_t)a->sz <= b->off || b->off + (int64_t)b->sz <= a->off)
            return true;
    }
    return false;
}

typedef struct {
    Cfg   *c;
    LcMap  map;
    KB     kb;
    PMap   repl;                 // redundant load result -> leader load result
    PMap   local_allocas;        // non-escaping alloca value -> 1
    const LcNoEscGlobals *noesc; // module-level non-escaped internal globals
    MLIR_OpHandle *erase; size_t n_erase, cap_erase;   // redundant load ops
    uint64_t gen;
    LcAddr stores[32];
    size_t n_stores;
    bool store_fwd;
    bool join_refine;            // conditional join clobber (TINYC_NO_JOIN_REFINE off)
} Walk;

static void walk_mark_erase(Walk *w, MLIR_OpHandle op) {
    if (w->n_erase == w->cap_erase) {
        w->cap_erase = w->cap_erase ? w->cap_erase * 2 : 64;
        w->erase = (MLIR_OpHandle *)realloc(w->erase, w->cap_erase * sizeof(MLIR_OpHandle));
    }
    w->erase[w->n_erase++] = op;
}

static void lc_process_block(Walk *w, size_t bi) {
    Cfg *c = w->c;
    // Restrict load reuse across joins. Without MemorySSA a store on a sibling
    // CFG path that re-merges at a multi-predecessor block can clobber an
    // ancestor value, so a join must drop available values UNLESS the region
    // between idom(b) and b is provably store-free (cfg_join_clob). The
    // store-free case is exactly the `||` short-circuit merge we want to keep
    // forwarding through. Single-predecessor chains are never clobbered here.
    if (c->pred_off[bi + 1] - c->pred_off[bi] > 1 &&
        (!w->join_refine || c->join_clob[bi])) {
        w->gen++;
        w->n_stores = 0;
    }
    MLIR_BlockHandle blk = c->blocks[bi];
    size_t nops = MLIR_GetBlockNumOps(c->ctx, blk);
    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(c->ctx, blk, i);
        if (op == c->terms[bi]) continue;               // terminator: no value, no clobber
        if (lc_is_load(c->ctx, op)) {
            if (MLIR_GetOpNumResults(c->ctx, op) != 1) { w->gen++; w->n_stores = 0; continue; }
            MLIR_ValueHandle lres = MLIR_GetOpResult(c->ctx, op, 0);
            uint32_t lsz = lc_scalar_bytes(c->ctx, MLIR_GetValueType(c->ctx, lres));
            LcAddr laddr;
            lc_decompose_addr(c->ctx, &w->repl, &w->local_allocas, w->noesc, MLIR_GetOpOperand(c->ctx, op, 0), lsz, &laddr);
            lc_build_load_key(&w->kb, c->ctx, &w->repl, op);
            int e = lcse_lookup(&w->map, w->kb.p, w->kb.n);
            bool hit = false;
            if (e != -1 && w->map.ents[e].gen == w->gen) {
                hit = true;
                for (size_t si = w->map.ents[e].store_idx; si < w->n_stores; si++) {
                    if (!lc_addrs_disjoint(c->ctx, &laddr, &w->stores[si])) { hit = false; break; }
                }
            }
            if (hit) {
                pmap_put(&w->repl, (uintptr_t)lres, (int64_t)w->map.ents[e].val);
                walk_mark_erase(w, op);
            } else {
                lcse_insert(&w->map, w->kb.p, w->kb.n, lres, w->gen, w->n_stores);
            }
            continue;
        }
        if (lc_is_store(c->ctx, op)) {
            if (MLIR_GetOpNumOperands(c->ctx, op) == 2 && w->n_stores < 32) {
                MLIR_ValueHandle sv0 = lc_canon(&w->repl, MLIR_GetOpOperand(c->ctx, op, 0));
                uint32_t ssz = lc_scalar_bytes(c->ctx, MLIR_GetValueType(c->ctx, sv0));
                LcAddr saddr;
                lc_decompose_addr(c->ctx, &w->repl, &w->local_allocas, w->noesc, MLIR_GetOpOperand(c->ctx, op, 1), ssz, &saddr);
                // Redundant store elimination: if `addr` is already known to hold `sv0`
                // (from an earlier load or store with only disjoint intervening stores),
                // this store is a no-op -> erase it!
                if (w->store_fwd) {
                    lc_build_store_key(&w->kb, c->ctx, &w->repl, op);
                    int e = lcse_lookup(&w->map, w->kb.p, w->kb.n);
                    if (e != -1 && w->map.ents[e].gen == w->gen && w->map.ents[e].val == sv0) {
                        bool same_live = true;
                        for (size_t si = w->map.ents[e].store_idx; si < w->n_stores; si++) {
                            if (!lc_addrs_disjoint(c->ctx, &saddr, &w->stores[si])) { same_live = false; break; }
                        }
                        if (same_live) {
                            walk_mark_erase(w, op);
                            continue;
                        }
                    }
                }
                w->stores[w->n_stores++] = saddr;
            } else {
                w->gen++;
                w->n_stores = 0;
            }
            if (w->store_fwd && MLIR_GetOpNumOperands(c->ctx, op) == 2) {
                MLIR_ValueHandle sv = lc_canon(&w->repl, MLIR_GetOpOperand(c->ctx, op, 0));
                MLIR_TypeHandle st = MLIR_GetValueType(c->ctx, sv);
                MLIR_TypeKind sk = MLIR_GetTypeKind(c->ctx, st);
                bool ok_ptr = false;
                if (sk == MLIR_TYPE_KIND_LLVM_POINTER) {
                    MLIR_OpHandle sdef = (MLIR_GetValueKind(c->ctx, sv) == MLIR_VALUE_OP_RESULT)
                                         ? MLIR_GetValueDefiningOp(c->ctx, sv) : MLIR_INVALID_HANDLE;
                    ok_ptr = (sdef == MLIR_INVALID_HANDLE || MLIR_GetOpType(c->ctx, sdef) != OP_TYPE_LLVM_INTTOPTR);
                }
                if (sk == MLIR_TYPE_KIND_INTEGER || sk == MLIR_TYPE_KIND_FLOAT ||
                    sk == MLIR_TYPE_KIND_BF16 || ok_ptr) {
                    lc_build_store_key(&w->kb, c->ctx, &w->repl, op);
                    lcse_insert(&w->map, w->kb.p, w->kb.n, sv, w->gen, w->n_stores);
                }
            }
            continue;
        }
        if (!MLIR_OpHasTrait(c->ctx, op, MLIR_T_PURE)) { w->gen++; w->n_stores = 0; }
    }
}

typedef struct { size_t bi, scope; uint64_t saved_gen; size_t saved_nstores; bool exit; } Frame;
static void lc_walk(Walk *w, size_t root) {
    Cfg *c = w->c;
    size_t cap = 64, sp = 0;
    Frame *st = (Frame *)malloc(cap * sizeof(Frame));
    st[sp++] = (Frame){ root, 0, 0, 0, false };
    while (sp > 0) {
        Frame f = st[--sp];
        if (f.exit) { lcse_pop_to(&w->map, f.scope); w->gen = f.saved_gen; w->n_stores = f.saved_nstores; continue; }
        size_t scope = w->map.n; uint64_t saved_gen = w->gen; size_t saved_nstores = w->n_stores;
        lc_process_block(w, f.bi);
        size_t nchild = c->dom_off[f.bi + 1] - c->dom_off[f.bi];
        if (sp + nchild + 2 > cap) { while (sp + nchild + 2 > cap) cap *= 2;
                                     st = (Frame *)realloc(st, cap * sizeof(Frame)); }
        st[sp++] = (Frame){ f.bi, scope, saved_gen, saved_nstores, true };
        for (size_t e = c->dom_off[f.bi]; e < c->dom_off[f.bi + 1]; e++)
            st[sp++] = (Frame){ c->dom_child[e], 0, 0, 0, false };
    }
    free(st);
}

// ===========================================================================
// Apply: rewrite operands through `repl`, erase redundant loads, DCE the
// detached address chains. All manual because the context has no def-use
// tracking.
// ===========================================================================
static void lc_sweep_operands(Cfg *c, PMap *repl) {
    for (size_t b = 0; b < c->nb; b++) {
        MLIR_BlockHandle bk = c->blocks[b];
        size_t no = MLIR_GetBlockNumOps(c->ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(c->ctx, bk, i);
            size_t non = MLIR_GetOpNumOperands(c->ctx, op);
            for (size_t k = 0; k < non; k++) {
                MLIR_ValueHandle v = MLIR_GetOpOperand(c->ctx, op, k);
                MLIR_ValueHandle r = lc_canon(repl, v);
                if (r != v) MLIR_SetOpOperand(c->ctx, op, k, r);
            }
            size_t ns = MLIR_GetOpNumSuccessors(c->ctx, op);
            for (size_t s = 0; s < ns; s++) {
                size_t nso = MLIR_GetOpNumSuccessorOperands(c->ctx, op, s);
                bool any = false;
                for (size_t k = 0; k < nso; k++)
                    if (lc_canon(repl, MLIR_GetOpSuccessorOperand(c->ctx, op, s, k)) !=
                        MLIR_GetOpSuccessorOperand(c->ctx, op, s, k)) { any = true; break; }
                if (!any) continue;
                MLIR_ValueHandle *vals = (MLIR_ValueHandle *)malloc((nso ? nso : 1) * sizeof(MLIR_ValueHandle));
                for (size_t k = 0; k < nso; k++)
                    vals[k] = lc_canon(repl, MLIR_GetOpSuccessorOperand(c->ctx, op, s, k));
                MLIR_SetOpSuccessorOperands(c->ctx, op, s, vals, nso);
                free(vals);
            }
        }
    }
}

// Manual reference counts (op-result value -> number of operand / succ-operand
// uses across the region), then worklist DCE of unused transparent ops seeded
// at the detached address-chain roots. The `n_erased` ops in `erased` are
// already erased; their handles are dead (MLIR_EraseOp), so the worklist skips
// them, and the ops it erases itself.
static void lc_dce(Cfg *c, MLIR_OpHandle *seed_defs, size_t n_seed,
                   MLIR_OpHandle *erased, size_t n_erased) {
    PMap dead; pmap_init(&dead, n_erased + 64);
    for (size_t i = 0; i < n_erased; i++) pmap_put(&dead, (uintptr_t)erased[i], 1);
    PMap uses; pmap_init(&uses, 1024);
    for (size_t b = 0; b < c->nb; b++) {
        MLIR_BlockHandle bk = c->blocks[b];
        size_t no = MLIR_GetBlockNumOps(c->ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(c->ctx, bk, i);
            size_t non = MLIR_GetOpNumOperands(c->ctx, op);
            for (size_t k = 0; k < non; k++) {
                MLIR_ValueHandle v = MLIR_GetOpOperand(c->ctx, op, k);
                if (MLIR_GetValueKind(c->ctx, v) == MLIR_VALUE_OP_RESULT) {
                    int64_t c0 = 0; pmap_get(&uses, (uintptr_t)v, &c0);
                    pmap_put(&uses, (uintptr_t)v, c0 + 1);
                }
            }
            size_t ns = MLIR_GetOpNumSuccessors(c->ctx, op);
            for (size_t s = 0; s < ns; s++) {
                size_t nso = MLIR_GetOpNumSuccessorOperands(c->ctx, op, s);
                for (size_t k = 0; k < nso; k++) {
                    MLIR_ValueHandle v = MLIR_GetOpSuccessorOperand(c->ctx, op, s, k);
                    if (MLIR_GetValueKind(c->ctx, v) == MLIR_VALUE_OP_RESULT) {
                        int64_t c0 = 0; pmap_get(&uses, (uintptr_t)v, &c0);
                        pmap_put(&uses, (uintptr_t)v, c0 + 1);
                    }
                }
            }
        }
    }
    MLIR_OpHandle *wl = NULL; size_t nwl = 0, cwl = 0;
    for (size_t i = 0; i < n_seed; i++) {
        if (seed_defs[i] == MLIR_INVALID_HANDLE) continue;
        if (nwl == cwl) { cwl = cwl ? cwl * 2 : 64; wl = (MLIR_OpHandle *)realloc(wl, cwl * sizeof(MLIR_OpHandle)); }
        wl[nwl++] = seed_defs[i];
    }
    while (nwl > 0) {
        MLIR_OpHandle op = wl[--nwl];
        if (op == MLIR_INVALID_HANDLE) continue;
        if (pmap_get(&dead, (uintptr_t)op, NULL)) continue;   // already erased
        if (MLIR_GetOpNumResults(c->ctx, op) != 1 || !lc_is_transparent(c->ctx, op)) continue;
        int64_t cnt = 0; pmap_get(&uses, (uintptr_t)MLIR_GetOpResult(c->ctx, op, 0), &cnt);
        if (cnt != 0) continue;
        size_t non = MLIR_GetOpNumOperands(c->ctx, op);
        MLIR_OpHandle *defs = (MLIR_OpHandle *)malloc((non ? non : 1) * sizeof(MLIR_OpHandle));
        for (size_t k = 0; k < non; k++) {
            MLIR_ValueHandle v = MLIR_GetOpOperand(c->ctx, op, k);
            defs[k] = (MLIR_GetValueKind(c->ctx, v) == MLIR_VALUE_OP_RESULT) ? MLIR_GetValueDefiningOp(c->ctx, v) : MLIR_INVALID_HANDLE;
            if (MLIR_GetValueKind(c->ctx, v) == MLIR_VALUE_OP_RESULT) {
                int64_t c0 = 0; pmap_get(&uses, (uintptr_t)v, &c0);
                if (c0 > 0) pmap_put(&uses, (uintptr_t)v, c0 - 1);
            }
        }
        MLIR_EraseOp(c->ctx, op);
        pmap_put(&dead, (uintptr_t)op, 1);
        for (size_t k = 0; k < non; k++) if (defs[k] != MLIR_INVALID_HANDLE) {
            if (nwl == cwl) { cwl = cwl ? cwl * 2 : 64; wl = (MLIR_OpHandle *)realloc(wl, cwl * sizeof(MLIR_OpHandle)); }
            wl[nwl++] = defs[k];
        }
        free(defs);
    }
    free(wl); pmap_free(&uses); pmap_free(&dead);
}

static void lc_run_region(MLIR_Context *ctx, MLIR_RegionHandle region, const LcNoEscGlobals *noesc) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, region);
    if (nb == 0) return;

    Cfg c; memset(&c, 0, sizeof(c));
    c.ctx = ctx; c.nb = nb;
    c.blocks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    c.terms  = (MLIR_OpHandle *)malloc(nb * sizeof(MLIR_OpHandle));
    for (size_t i = 0; i < nb; i++) {
        c.blocks[i] = MLIR_GetRegionBlock(ctx, region, i);
        c.terms[i]  = MLIR_GetBlockTerminator(ctx, c.blocks[i]);
    }
    // Resolve successors -> indices.
    size_t total_ops = 0;
    size_t *rscnt = (size_t *)calloc(nb, sizeof(size_t));
    size_t **rsucc = (size_t **)malloc(nb * sizeof(size_t *));
    for (size_t i = 0; i < nb; i++) {
        total_ops += MLIR_GetBlockNumOps(ctx, c.blocks[i]);
        size_t ns = (c.terms[i] != MLIR_INVALID_HANDLE) ? MLIR_GetOpNumSuccessors(ctx, c.terms[i]) : 0;
        rsucc[i] = (size_t *)malloc((ns ? ns : 1) * sizeof(size_t));
        for (size_t s = 0; s < ns; s++) {
            size_t si = cfg_bidx(&c, MLIR_GetOpSuccessor(ctx, c.terms[i], s));
            if (si != SIZE_MAX) rsucc[i][rscnt[i]++] = si;
        }
    }
    c.succ_off = (size_t *)malloc((nb + 1) * sizeof(size_t));
    c.succ_off[0] = 0;
    for (size_t i = 0; i < nb; i++) c.succ_off[i + 1] = c.succ_off[i] + rscnt[i];
    c.succ = (size_t *)malloc((c.succ_off[nb] ? c.succ_off[nb] : 1) * sizeof(size_t));
    size_t *pcnt = (size_t *)calloc(nb + 1, sizeof(size_t));
    for (size_t i = 0; i < nb; i++)
        for (size_t s = 0; s < rscnt[i]; s++) { c.succ[c.succ_off[i] + s] = rsucc[i][s]; pcnt[rsucc[i][s]]++; }
    c.pred_off = (size_t *)malloc((nb + 1) * sizeof(size_t));
    c.pred_off[0] = 0;
    for (size_t i = 0; i < nb; i++) c.pred_off[i + 1] = c.pred_off[i] + pcnt[i];
    c.pred = (size_t *)malloc((c.pred_off[nb] ? c.pred_off[nb] : 1) * sizeof(size_t));
    size_t *pfill = (size_t *)calloc(nb, sizeof(size_t));
    for (size_t i = 0; i < nb; i++)
        for (size_t e = c.succ_off[i]; e < c.succ_off[i + 1]; e++) {
            size_t s = c.succ[e]; c.pred[c.pred_off[s] + pfill[s]++] = i;
        }
    for (size_t i = 0; i < nb; i++) free(rsucc[i]);
    free(rsucc); free(rscnt);

    c.rpo = (size_t *)malloc(nb * sizeof(size_t));
    c.po_num = (size_t *)malloc(nb * sizeof(size_t));
    c.idom = (size_t *)malloc(nb * sizeof(size_t));
    cfg_rpo(&c);
    cfg_doms(&c);
    cfg_join_clob(&c);

    Walk w; memset(&w, 0, sizeof(w));
    w.c = &c;
    w.noesc = noesc; w.gen = 0;
    w.store_fwd = (getenv("TINYC_NO_STORE_FWD") == NULL);
    w.join_refine = (getenv("TINYC_NO_JOIN_REFINE") == NULL);
    lcse_map_init(&w.map, total_ops);
    kb_init(&w.kb);
    pmap_init(&w.repl, total_ops);
    pmap_init(&w.local_allocas, 32);
    // Identify non-escaping allocas: an alloca whose result (and any GEPs derived
    // from it) is only used as a load/store address, never passed to a call, stored
    // as a value, ptrtoint'd, or passed as a block argument.
    {
        for (size_t b = 0; b < c.nb; b++) {
            size_t no = MLIR_GetBlockNumOps(ctx, c.blocks[b]);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, c.blocks[b], i);
                if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_ALLOCA && MLIR_GetOpNumResults(ctx, op) == 1)
                    pmap_put(&w.local_allocas, (uintptr_t)MLIR_GetOpResult(ctx, op, 0), 1);
            }
        }
        if (w.local_allocas.n > 0) {
            PMap derived; pmap_init(&derived, 64);
            for (size_t b = 0; b < c.nb; b++) {
                size_t no = MLIR_GetBlockNumOps(ctx, c.blocks[b]);
                for (size_t i = 0; i < no; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, c.blocks[b], i);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    if (ot == OP_TYPE_LLVM_GEP && MLIR_GetOpNumOperands(ctx, op) >= 1 &&
                        MLIR_GetOpNumResults(ctx, op) == 1) {
                        MLIR_ValueHandle bp = MLIR_GetOpOperand(ctx, op, 0);
                        int64_t root = 0;
                        if (pmap_get(&w.local_allocas, (uintptr_t)bp, &root) && root == 1)
                            pmap_put(&derived, (uintptr_t)MLIR_GetOpResult(ctx, op, 0), (int64_t)bp);
                        else if (pmap_get(&derived, (uintptr_t)bp, &root))
                            pmap_put(&derived, (uintptr_t)MLIR_GetOpResult(ctx, op, 0), root);
                        continue;
                    }
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    for (size_t k = 0; k < nop; k++) {
                        if (ot == OP_TYPE_LLVM_LOAD && k == 0) continue;
                        if (ot == OP_TYPE_LLVM_STORE && k == 1) continue;
                        MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, op, k);
                        int64_t root = 0;
                        if (pmap_get(&w.local_allocas, (uintptr_t)ov, &root) && root == 1)
                            pmap_put(&w.local_allocas, (uintptr_t)ov, 0);
                        else if (pmap_get(&derived, (uintptr_t)ov, &root))
                            pmap_put(&w.local_allocas, (uintptr_t)root, 0);
                    }
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t si = 0; si < ns; si++) {
                        size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                        for (size_t k = 0; k < nso; k++) {
                            MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                            int64_t root = 0;
                            if (pmap_get(&w.local_allocas, (uintptr_t)ov, &root) && root == 1)
                                pmap_put(&w.local_allocas, (uintptr_t)ov, 0);
                            else if (pmap_get(&derived, (uintptr_t)ov, &root))
                                pmap_put(&w.local_allocas, (uintptr_t)root, 0);
                        }
                    }
                }
            }
            pmap_free(&derived);
        }
    }
    if (c.nrpo > 0) lc_walk(&w, c.rpo[0]);

    if (w.n_erase > 0) {
        // Capture each redundant load's address-chain root before erasing it,
        // then rewrite all uses, erase the loads, and DCE the dead chains.
        MLIR_OpHandle *roots = (MLIR_OpHandle *)malloc(w.n_erase * sizeof(MLIR_OpHandle));
        for (size_t i = 0; i < w.n_erase; i++) {
            MLIR_ValueHandle p = MLIR_GetOpOperand(ctx, w.erase[i], 0);
            roots[i] = (MLIR_GetValueKind(ctx, p) == MLIR_VALUE_OP_RESULT) ? MLIR_GetValueDefiningOp(ctx, p) : MLIR_INVALID_HANDLE;
        }
        lc_sweep_operands(&c, &w.repl);
        for (size_t i = 0; i < w.n_erase; i++) MLIR_EraseOp(ctx, w.erase[i]);
        if (!getenv("TINYC_NO_LOAD_CSE_DCE")) lc_dce(&c, roots, w.n_erase, w.erase, w.n_erase);
        free(roots);
    }

    lcse_map_free(&w.map);
    kb_free(&w.kb);
    pmap_free(&w.repl);
    pmap_free(&w.local_allocas);
    free(w.erase);
    free(c.blocks); free(c.terms);
    free(pcnt); free(pfill);
    free(c.succ_off); free(c.succ);
    free(c.pred_off); free(c.pred);
    free(c.rpo); free(c.po_num); free(c.idom);
    free(c.dom_off); free(c.dom_child);
    free(c.blk_write); free(c.join_clob);
}

static bool lc_val_trace_global(MLIR_Context *ctx, MLIR_ValueHandle v, string *out) {
    for (int d = 0; d < 4; d++) {
        if (v == MLIR_INVALID_HANDLE || MLIR_GetValueKind(ctx, v) != MLIR_VALUE_OP_RESULT) return false;
        MLIR_OpHandle def = MLIR_GetValueDefiningOp(ctx, v);
        if (def == MLIR_INVALID_HANDLE) return false;
        MLIR_OpType t = MLIR_GetOpType(ctx, def);
        if (t == OP_TYPE_LLVM_MLIR_ADDRESSOF) return lc_get_global_name(ctx, def, out);
        if (t == OP_TYPE_LLVM_GEP && MLIR_GetOpNumOperands(ctx, def) >= 1) {
            v = MLIR_GetOpOperand(ctx, def, 0);
            continue;
        }
        return false;
    }
    return false;
}

void mlir_llvm_load_cse(MLIR_Context *ctx, MLIR_OpHandle module) {
    if (MLIR_GetOpNumRegions(ctx, module) == 0) return;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, module, 0);
    if (MLIR_GetRegionNumBlocks(ctx, mr) == 0) return;
    MLIR_BlockHandle mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t nops = MLIR_GetBlockNumOps(ctx, mb);

    // Collect internal-linkage globals whose address (including GEP derivations)
    // never escapes to anything other than direct load/store pointer operands.
    LcNoEscGlobals noesc = {0};
    string *gnames = (string *)malloc((nops ? nops : 1) * sizeof(string));
    uint8_t *gesc = (uint8_t *)calloc(nops ? nops : 1, 1);
    size_t ng = 0;
    for (size_t i = 0; i < nops; i++) {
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
        for (size_t fi = 0; fi < nops; fi++) {
            MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, fi);
            MLIR_OpType ft = MLIR_GetOpType(ctx, fn);
            if ((ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) || MLIR_GetOpNumRegions(ctx, fn) == 0) continue;
            MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, fn, 0);
            size_t nb_f = MLIR_GetRegionNumBlocks(ctx, rg);
            for (size_t b = 0; b < nb_f; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, rg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                for (size_t oi = 0; oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    for (size_t k = 0; k < nop; k++) {
                        if ((ot == OP_TYPE_LLVM_LOAD && k == 0) ||
                            (ot == OP_TYPE_LLVM_STORE && k == 1) ||
                            (ot == OP_TYPE_LLVM_GEP && k == 0))
                            continue;
                        string gn;
                        if (lc_val_trace_global(ctx, MLIR_GetOpOperand(ctx, op, k), &gn)) {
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
                                if (lc_val_trace_global(ctx, MLIR_GetOpSuccessorOperand(ctx, op, s, k), &gn)) {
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

    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        MLIR_OpType ft = MLIR_GetOpType(ctx, op);
        if (ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, op) == 0) continue;
        lc_run_region(ctx, MLIR_GetOpRegion(ctx, op, 0), noesc.n ? &noesc : NULL);
    }
    free(noesc.ht);
    free(gesc);
    free(gnames);
}

static bool mlir_pass_load_cse_run(MLIR_PassContext *pc, MLIR_OpHandle fn, void *state) {
    (void)state;
    MLIR_OpType ft = MLIR_GetOpType(pc->ctx, fn);
    if (ft != OP_TYPE_FUNC_FUNC && ft != OP_TYPE_LLVM_FUNC) return true;
    if (MLIR_GetOpNumRegions(pc->ctx, fn) == 0) return true;
    lc_run_region(pc->ctx, MLIR_GetOpRegion(pc->ctx, fn, 0), NULL);
    return true;
}

MLIR_Pass MLIR_PassLoadCSE(void) {
    MLIR_Pass p;
    p.name = str_lit("llvm-load-cse");
    p.anchor = MLIR_ANCHOR_FUNCTION;
    p.run = mlir_pass_load_cse_run;
    p.state = NULL;
    return p;
}
