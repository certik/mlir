// Op selection + function emission + module orchestration for the x86_64 ELF
// backend. Included at the end of mlir_llvm_to_x64.c (shares its statics).

// --- small attribute helpers ----------------------------------------------
static string attr_str(MLIR_Context *ctx, MLIR_OpHandle op, MLIR_AttrKey key) {
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, op, key);
    return a ? MLIR_GetAttributeString(ctx, a) : (string){0};
}
static bool str_eqz(string s, const char *c) {
    size_t l = strlen(c);
    return s.size == l && memcmp(s.str, c, l) == 0;
}

// width in bytes of an integer/pointer/float-typed value
static int type_bytes(MLIR_Context *ctx, MLIR_ValueHandle v) {
    int fb = fp_bytes(ctx, v);
    if (fb) return fb;                // f32 -> 4, f64 -> 8
    int b = int_bits(ctx, v);
    if (b == 0) return 8;           // pointer
    return (b + 7) / 8;
}

// --- LLVM-type layout (mlir_llvm_type_layout.h; LP64: pointers are 8 bytes) --
// Direct-mapped cache for composite (struct/array) size & alignment so GEP
// lowering doesn't re-walk nested struct fields on every instruction.
#define X64_TY_CACHE_SZ 512u
typedef struct {
    MLIR_Context *ctx;
    MLIR_TypeHandle ty;
    unsigned size;
    unsigned align;
} X64TyCacheEnt;
static X64TyCacheEnt g_x64_ty_cache[X64_TY_CACHE_SZ];

static unsigned x64_type_align(MLIR_Context *ctx, MLIR_TypeHandle ty);
static unsigned x64_type_size(MLIR_Context *ctx, MLIR_TypeHandle ty) {
    MLIR_TypeKind k = MLIR_GetTypeKind(ctx, ty);
    if (k == MLIR_TYPE_KIND_LLVM_POINTER) return 8;
    if (k == MLIR_TYPE_KIND_INTEGER) {
        uint32_t w = MLIR_GetTypeWidth(ctx, ty);
        if (w == 1 || w == 8) return 1;
        if (w == 16 || w == 32 || w == 64) return w / 8;
        return 0;
    }
    if (k == MLIR_TYPE_KIND_FLOAT) {
        uint32_t w = MLIR_GetTypeWidth(ctx, ty);
        return (w == 32 || w == 64) ? w / 8 : 0;
    }
    size_t slot = (((uintptr_t)ty * 2654435761u) >> 4) & (X64_TY_CACHE_SZ - 1);
    X64TyCacheEnt *e = &g_x64_ty_cache[slot];
    if (e->ctx == ctx && e->ty == ty) return e->size;
    unsigned sz = 0, al = 1;
    if (k == MLIR_TYPE_KIND_LLVM_ARRAY) {
        MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, ty);
        unsigned esz = x64_type_size(ctx, et);
        al = x64_type_align(ctx, et);
        sz = esz ? esz * (unsigned)MLIR_GetTypeNumElements(ctx, ty) : 0;
    } else if (k == MLIR_TYPE_KIND_LLVM_STRUCT) {
        size_t nf = MLIR_GetTypeLLVMStructNumFields(ctx, ty);
        unsigned off = 0, ma = 1;
        bool ok = true;
        for (size_t i = 0; i < nf; i++) {
            MLIR_TypeHandle ft = MLIR_GetTypeLLVMStructField(ctx, ty, i);
            unsigned fsz = x64_type_size(ctx, ft);
            unsigned fal = x64_type_align(ctx, ft);
            if ((fsz == 0 && !llvm_type_is_empty(ctx, ft, 8)) || fal == 0) {
                ok = false; break;
            }
            off = llvm_align_up(off, fal) + fsz;
            if (fal > ma) ma = fal;
        }
        al = ma;
        sz = ok ? llvm_align_up(off, ma) : 0;
    } else {
        sz = llvm_type_size(ctx, ty, 8);
        al = sz ? sz : 1;
    }
    e->ctx = ctx; e->ty = ty; e->size = sz; e->align = al;
    return sz;
}
static unsigned x64_type_align(MLIR_Context *ctx, MLIR_TypeHandle ty) {
    MLIR_TypeKind k = MLIR_GetTypeKind(ctx, ty);
    if (k == MLIR_TYPE_KIND_LLVM_POINTER) return 8;
    if (k == MLIR_TYPE_KIND_INTEGER) {
        uint32_t w = MLIR_GetTypeWidth(ctx, ty);
        if (w == 1 || w == 8) return 1;
        if (w == 16 || w == 32 || w == 64) return w / 8;
        return 1;
    }
    if (k == MLIR_TYPE_KIND_FLOAT) {
        uint32_t w = MLIR_GetTypeWidth(ctx, ty);
        return (w == 32 || w == 64) ? w / 8 : 1;
    }
    size_t slot = (((uintptr_t)ty * 2654435761u) >> 4) & (X64_TY_CACHE_SZ - 1);
    X64TyCacheEnt *e = &g_x64_ty_cache[slot];
    if (e->ctx == ctx && e->ty == ty) return e->align;
    (void)x64_type_size(ctx, ty);
    return e->align;
}
#define X64_FLD_CACHE_SZ 256
typedef struct {
    MLIR_Context *ctx;
    MLIR_TypeHandle sty;
    uint32_t fld;
    uint32_t off;
    MLIR_TypeHandle fty;
} X64FldCacheEnt;
static X64FldCacheEnt g_x64_fld_cache[X64_FLD_CACHE_SZ];

static unsigned x64_struct_field_info(MLIR_Context *ctx, MLIR_TypeHandle sty, size_t fld,
                                      MLIR_TypeHandle *out_fty) {
    size_t slot = ((((uintptr_t)sty * 2654435761u) ^ ((uintptr_t)fld * 40503u))) & (X64_FLD_CACHE_SZ - 1);
    X64FldCacheEnt *e = &g_x64_fld_cache[slot];
    if (e->ctx == ctx && e->sty == sty && e->fld == (uint32_t)fld) {
        if (out_fty) *out_fty = e->fty;
        return e->off;
    }
    unsigned off = 0;
    MLIR_TypeHandle ft = MLIR_INVALID_HANDLE;
    for (size_t i = 0; i <= fld; i++) {
        ft = MLIR_GetTypeLLVMStructField(ctx, sty, i);
        off = llvm_align_up(off, x64_type_align(ctx, ft));
        if (i == fld) break;
        off += x64_type_size(ctx, ft);
    }
    e->ctx = ctx; e->sty = sty; e->fld = (uint32_t)fld; e->off = off; e->fty = ft;
    if (out_fty) *out_fty = ft;
    return off;
}

// imul dst, src, imm32   (REX.W 69 /r id)
static void imul_ri(FnCtx *F, uint8_t dst, uint8_t src, int32_t imm, int w) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_IMUL_RI,
                  (int64_t)dst | ((int64_t)src << 4) | ((int64_t)w << 8) | ((int64_t)(uint32_t)imm << 32));
        return;
    }
    rex(F, w, dst, 0, src); eb(F, 0x69); modrm(F, 3, dst, src); e32(F, (uint32_t)imm);
}
// reg += off: folds into `add reg, imm32` when it fits, else materialises the
// 64-bit offset in rcx (a scratch reg) and adds that.
static void add_const_off(FnCtx *F, uint8_t reg, int64_t off) {
    if (off == 0) return;
    if (off >= INT32_MIN && off <= INT32_MAX) {
        x64_emit1(F, OP_TYPE_X64_ADD_RI,
                  (int64_t)reg | ((int64_t)(uint32_t)(int32_t)off << 32));
    } else {
        mov_ri(F, RCX, off, 1);
        alu_rr(F, 0x01, reg, RCX, 1);
    }
}

// llvm.icmp predicate -> setcc/jcc condition code
static int icmp_cc(int64_t pred) {
    switch (pred) {
        case 0: return CC_E;  case 1: return CC_NE;
        case 2: return CC_L;  case 3: return CC_LE; case 4: return CC_G; case 5: return CC_GE;
        case 6: return CC_B;  case 7: return CC_BE; case 8: return CC_A; case 9: return CC_AE;
    }
    return CC_E;
}

static BrFix *g_x64_fix = NULL;
static size_t g_x64_fix_cap = 0;

static void add_fix(FnCtx *F, int target_block, uint32_t field_off) {
    if (F->n_fix == F->c_fix) {
        size_t ncap = F->c_fix ? F->c_fix * 2 : 64;
        size_t actual = 0;
        BrFix *nb = (BrFix *)buddy_alloc(ncap * sizeof(BrFix), &actual);
        if (F->n_fix) memcpy(nb, F->fix, F->n_fix * sizeof(BrFix));
        if (g_x64_fix) buddy_free(g_x64_fix);
        g_x64_fix = nb;
        g_x64_fix_cap = actual / sizeof(BrFix);
        F->fix = g_x64_fix;
        F->c_fix = g_x64_fix_cap;
    }
    F->fix[F->n_fix].target_block = target_block;
    F->fix[F->n_fix].field_off = field_off;
    F->n_fix++;
}

// Patch a rel32 field emitted at `field_off` to branch to `target_off`.
static void patch_rel32_at(FnCtx *F, uint32_t field_off, uint32_t target_off) {
    int32_t rel = (int32_t)target_off - (int32_t)(field_off + 4);
    buf_patch_le32(&F->f->code, field_off, (uint32_t)rel);
}

// block index of a successor block within this function's single region (O(1))
static int block_index(MLIR_Context *ctx, MLIR_RegionHandle reg, MLIR_BlockHandle blk) {
    (void)reg;
    size_t idx = MLIR_GetBlockIndex(ctx, blk);
    return idx == (size_t)-1 ? -1 : (int)idx;
}

// emit setcc al ; movzx eax, al
static void setcc_al(FnCtx *F, int cc) {
    if (F->x64_blk) { x64_emit1(F, OP_TYPE_X64_SETCC_AL, cc); return; }
    eb(F, 0x0F); eb(F, (uint8_t)(0x90 + cc)); modrm(F, 3, 0, RAX);   // setcc al
    eb(F, 0x0F); eb(F, 0xB6); modrm(F, 3, RAX, RAX);                 // movzx eax, al
}

// cmovnz dst, src
static void cmovnz(FnCtx *F, uint8_t dst, uint8_t src, int w) {
    x64_emit1(F, OP_TYPE_X64_CMOVCC,
              (int64_t)dst | ((int64_t)src << 4) | ((int64_t)w << 8) | ((int64_t)CC_NE << 12));
}
static void cmovcc(FnCtx *F, uint8_t dst, uint8_t src, int cc, int w) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_CMOVCC,
                  (int64_t)dst | ((int64_t)src << 4) | ((int64_t)w << 8) | ((int64_t)cc << 12));
        return;
    }
    rex(F, w, dst, 0, src); eb(F, 0x0F); eb(F, (uint8_t)(0x40 + cc)); modrm(F, 3, dst, src);
}

// ---------------------------------------------------------------------------
// SSE2 scalar floating-point (real FP support, issue #212 Option A).
//
// Double/float SSA values flow through GP regs / 8-byte stack slots as opaque
// bits (the same path integers use). Each FP op transiently moves operand bits
// GP -> xmm with `movq`, computes with a real SSE2 scalar instruction, and moves
// the result xmm -> GP with `movq`. xmm0/xmm1 are pure scratch and never live
// across ops, so no xmm allocation / spill model is required.
// ---------------------------------------------------------------------------

// movq xmm, r/m64   (66 REX.W 0F 6E /r): GP -> xmm (low 64 bits)
static void movq_xmm_gpr(FnCtx *F, uint8_t xmm, uint8_t gpr) {
    if (F->x64_blk) { x64_emit1(F, OP_TYPE_X64_MOVQ_XMM_GPR, (int64_t)xmm | ((int64_t)gpr << 4)); return; }
    eb(F, 0x66); rex(F, 1, xmm, 0, gpr); eb(F, 0x0F); eb(F, 0x6E); modrm(F, 3, xmm, gpr);
}
// movq r/m64, xmm   (66 REX.W 0F 7E /r): xmm (low 64 bits) -> GP
static void movq_gpr_xmm(FnCtx *F, uint8_t gpr, uint8_t xmm) {
    if (F->x64_blk) { x64_emit1(F, OP_TYPE_X64_MOVQ_GPR_XMM, (int64_t)gpr | ((int64_t)xmm << 4)); return; }
    eb(F, 0x66); rex(F, 1, xmm, 0, gpr); eb(F, 0x0F); eb(F, 0x7E); modrm(F, 3, xmm, gpr);
}
// scalar double op: F2 0F <opc> /r   (xd = xd OP xs)
static void sse_sd(FnCtx *F, uint8_t opc, uint8_t xd, uint8_t xs) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_SSE_OP, (int64_t)xd | ((int64_t)xs << 4) | ((int64_t)opc << 12));
        return;
    }
    eb(F, 0xF2); rex(F, 0, xd, 0, xs); eb(F, 0x0F); eb(F, opc); modrm(F, 3, xd, xs);
}
// scalar single op: F3 0F <opc> /r
static void sse_ss(FnCtx *F, uint8_t opc, uint8_t xd, uint8_t xs) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_SSE_OP, (int64_t)xd | ((int64_t)xs << 4) | (1ll << 8) | ((int64_t)opc << 12));
        return;
    }
    eb(F, 0xF3); rex(F, 0, xd, 0, xs); eb(F, 0x0F); eb(F, opc); modrm(F, 3, xd, xs);
}
static void sse_mov_rr(FnCtx *F, uint8_t xd, uint8_t xs, int is_ss) {
    if (xd == xs) return;
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_SSE_MOV_RR, (int64_t)xd | ((int64_t)xs << 4) | ((int64_t)(is_ss ? 1 : 0) << 8));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xd, 0, xs); eb(F, 0x0F); eb(F, 0x10); modrm(F, 3, xd, xs);
}
static void sse_xorpd(FnCtx *F, uint8_t xd, uint8_t xs) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_SSE_XORPD, (int64_t)xd | ((int64_t)xs << 4));
        return;
    }
    eb(F, 0x66); rex(F, 0, xd, 0, xs); eb(F, 0x0F); eb(F, 0x57); modrm(F, 3, xd, xs);
}
static void load_rbp_xmm(FnCtx *F, uint8_t xd, int32_t off, int is_ss) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_LOAD_RBP_XMM,
                  (int64_t)xd | ((int64_t)(is_ss ? 1 : 0) << 4) | ((int64_t)(uint32_t)off << 32));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xd, 0, 0); eb(F, 0x0F); eb(F, 0x10); emit_frame_modrm(F, xd, off);
}
static void store_rbp_xmm(FnCtx *F, int32_t off, uint8_t xs, int is_ss) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_STORE_RBP_XMM,
                  (int64_t)xs | ((int64_t)(is_ss ? 1 : 0) << 4) | ((int64_t)(uint32_t)off << 32));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xs, 0, 0); eb(F, 0x0F); eb(F, 0x11); emit_frame_modrm(F, xs, off);
}
static void load_mem_xmm(FnCtx *F, uint8_t xd, uint8_t addr, int is_ss) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_LOAD_MEM_XMM,
                  (int64_t)xd | ((int64_t)addr << 4) | ((int64_t)(is_ss ? 1 : 0) << 8));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xd, 0, addr); eb(F, 0x0F); eb(F, 0x10); modrm_mem0(F, xd, addr);
}
static void store_mem_xmm(FnCtx *F, uint8_t addr, uint8_t xs, int is_ss) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_STORE_MEM_XMM,
                  (int64_t)addr | ((int64_t)xs << 4) | ((int64_t)(is_ss ? 1 : 0) << 8));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xs, 0, addr); eb(F, 0x0F); eb(F, 0x11); modrm_mem0(F, xs, addr);
}
static void load_mem_xmm_disp(FnCtx *F, uint8_t xd, uint8_t base, int is_ss, int32_t disp) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_LOAD_MEM_XMM_DISP,
                  (int64_t)xd | ((int64_t)base << 4) | ((int64_t)(is_ss ? 1 : 0) << 8) |
                  ((int64_t)(uint32_t)disp << 32));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xd, 0, base); eb(F, 0x0F); eb(F, 0x10); modrm_mem_disp(F, xd, base, disp);
}
static void store_mem_xmm_disp(FnCtx *F, uint8_t base, uint8_t xs, int is_ss, int32_t disp) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_STORE_MEM_XMM_DISP,
                  (int64_t)base | ((int64_t)xs << 4) | ((int64_t)(is_ss ? 1 : 0) << 8) |
                  ((int64_t)(uint32_t)disp << 32));
        return;
    }
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xs, 0, base); eb(F, 0x0F); eb(F, 0x11); modrm_mem_disp(F, xs, base, disp);
}
static void load_mem_xmm_sib(FnCtx *F, uint8_t xd, uint8_t base, uint8_t idx, int scale, int is_ss) {
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xd, idx, base); eb(F, 0x0F); eb(F, 0x10); modrm_mem_sib(F, xd, base, idx, scale);
}
static void store_mem_xmm_sib(FnCtx *F, uint8_t base, uint8_t idx, uint8_t xs, int scale, int is_ss) {
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xs, idx, base); eb(F, 0x0F); eb(F, 0x11); modrm_mem_sib(F, xs, base, idx, scale);
}
static void sse_op_mem_sib(FnCtx *F, uint8_t opc, uint8_t xd, uint8_t base, uint8_t idx, int scale, int is_ss) {
    eb(F, is_ss ? 0xF3 : 0xF2); rex(F, 0, xd, idx, base); eb(F, 0x0F); eb(F, opc); modrm_mem_sib(F, xd, base, idx, scale);
}
// Load an FP value directly into XMM register `xdst` (uses RAX as scratch only for non-zero constants).
static void load_xmm(FnCtx *F, MLIR_ValueHandle v, uint8_t xdst, int is_ss) {
    uint8_t xH;
    if (val_in_xmm(F, v, &xH)) { sse_mov_rr(F, xdst, xH, is_ss); return; }
    uint64_t fbits = 0;
    if (fp_const_val(F->ctx, v, &fbits)) {
        if (fbits == 0) { sse_xorpd(F, xdst, xdst); return; }
        mov_ri(F, RAX, (int64_t)fbits, 1);
        movq_xmm_gpr(F, xdst, RAX);
        return;
    }
    MLIR_OpHandle def = MLIR_GetValueDefiningOp(F->ctx, v);
    if (def != MLIR_INVALID_HANDLE) {
        MLIR_OpType dt = MLIR_GetOpType(F->ctx, def);
        if (dt == OP_TYPE_LLVM_MLIR_ZERO || dt == OP_TYPE_LLVM_MLIR_UNDEF) {
            sse_xorpd(F, xdst, xdst);
            return;
        }
    }
    uint8_t rH;
    if (val_in_reg(F, v, &rH)) { movq_xmm_gpr(F, xdst, rH); return; }
    int32_t slot;
    if (F->has_spill && sm_get_fast(&F->spill, v, &slot)) {
        load_rbp_xmm(F, xdst, (slot + 1) * 8, is_ss);
        return;
    }
    if (vmap_get(&F->slots, v, &slot)) {
        load_rbp_xmm(F, xdst, slot, is_ss);
        return;
    }
    load_val(F, v, RAX);
    movq_xmm_gpr(F, xdst, RAX);
}
static void store_xmm(FnCtx *F, MLIR_ValueHandle v, uint8_t xsrc, int is_ss) {
    uint8_t xH;
    if (val_in_xmm(F, v, &xH)) { sse_mov_rr(F, xH, xsrc, is_ss); return; }
    uint8_t rH;
    if (val_in_reg(F, v, &rH)) { movq_gpr_xmm(F, rH, xsrc); return; }
    int32_t slot;
    if (F->has_spill && sm_get_fast(&F->spill, v, &slot)) {
        store_rbp_xmm(F, (slot + 1) * 8, xsrc, is_ss);
        return;
    }
    if (vmap_get(&F->slots, v, &slot)) {
        store_rbp_xmm(F, slot, xsrc, is_ss);
        return;
    }
    movq_gpr_xmm(F, RAX, xsrc);
    store_val(F, v, RAX);
}
static inline uint8_t val_xmm_or_load(FnCtx *F, MLIR_ValueHandle v, uint8_t xscratch, int is_ss) {
    uint8_t xH;
    if (val_in_xmm(F, v, &xH)) return xH;
    load_xmm(F, v, xscratch, is_ss);
    return xscratch;
}
// cvtsi2sd/ss xmm, r/m (pfx [REX.W] 0F 2A /r): signed int (GP) -> float (xmm)
static void cvtsi2f(FnCtx *F, uint8_t pfx, uint8_t xmm, uint8_t gpr, int w) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_CVTSI2F,
                  (int64_t)xmm | ((int64_t)gpr << 4) | ((int64_t)w << 8) | ((int64_t)pfx << 12));
        return;
    }
    eb(F, pfx); rex(F, w, xmm, 0, gpr); eb(F, 0x0F); eb(F, 0x2A); modrm(F, 3, xmm, gpr);
}
// cvttsd2si/ss r, xmm (pfx [REX.W] 0F 2C /r): float (xmm) -> signed int (GP), trunc
static void cvtf2si(FnCtx *F, uint8_t pfx, uint8_t gpr, uint8_t xmm, int w) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_CVTF2SI,
                  (int64_t)gpr | ((int64_t)xmm << 4) | ((int64_t)w << 8) | ((int64_t)pfx << 12));
        return;
    }
    eb(F, pfx); rex(F, w, gpr, 0, xmm); eb(F, 0x0F); eb(F, 0x2C); modrm(F, 3, gpr, xmm);
}
// cvtss2sd / cvtsd2ss xmm, xmm (pfx 0F 5A /r): float-width convert
static void cvt_f2f(FnCtx *F, uint8_t pfx, uint8_t xd, uint8_t xs) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_CVT_F2F,
                  (int64_t)xd | ((int64_t)xs << 4) | ((int64_t)pfx << 12));
        return;
    }
    eb(F, pfx); rex(F, 0, xd, 0, xs); eb(F, 0x0F); eb(F, 0x5A); modrm(F, 3, xd, xs);
}
// ucomisd (66 0F 2E) / ucomiss (0F 2E): ordered compare, sets ZF/PF/CF
static void ucomis(FnCtx *F, int is_f32, uint8_t x1, uint8_t x2) {
    if (F->x64_blk) {
        x64_emit1(F, OP_TYPE_X64_UCOMIS,
                  (int64_t)x1 | ((int64_t)x2 << 4) | ((int64_t)(is_f32 ? 1 : 0) << 8));
        return;
    }
    if (!is_f32) eb(F, 0x66);
    rex(F, 0, x1, 0, x2); eb(F, 0x0F); eb(F, 0x2E); modrm(F, 3, x1, x2);
}
// setcc into the low byte of AL/CL (rm in {RAX,RCX})
static void setcc8(FnCtx *F, int cc, uint8_t rm) {
    if (F->x64_blk) { x64_emit1(F, OP_TYPE_X64_SETCC8, (int64_t)cc | ((int64_t)rm << 4)); return; }
    eb(F, 0x0F); eb(F, (uint8_t)(0x90 + cc)); modrm(F, 3, 0, rm);
}

// setcc opcode low-nibble values not in the shared CC enum
enum { CC_P = 0xA, CC_NP = 0xB };

// llvm.fcmp: operands' bit patterns are already in xmm0 (a0) and xmm1 (a1);
// leave a 0/1 i32 result in EAX. Handles all 16 LLVM FCmp predicates, mapping
// each to ucomisd/ucomiss (with operand swap where needed) plus a one- or
// two-setcc sequence so ordered/unordered (NaN) semantics are correct.
static void emit_fcmp_regs(FnCtx *F, int64_t pred, int is_f32, uint8_t x0, uint8_t x1) {
    if (pred == 0)  { mov_ri(F, RAX, 0, 0); return; }   // _false
    if (pred == 15) { mov_ri(F, RAX, 1, 0); return; }   // _true
    bool swap = false; int cc1, combine = 0, cc2 = 0;   // combine: 0 none, 1 and, 2 or
    switch (pred) {
        case 1:  cc1 = CC_E;  combine = 1; cc2 = CC_NP; break;  // oeq: sete & setnp
        case 2:  cc1 = CC_A;  break;                            // ogt
        case 3:  cc1 = CC_AE; break;                            // oge
        case 4:  swap = true; cc1 = CC_A;  break;               // olt
        case 5:  swap = true; cc1 = CC_AE; break;               // ole
        case 6:  cc1 = CC_NE; combine = 1; cc2 = CC_NP; break;  // one: setne & setnp
        case 7:  cc1 = CC_NP; break;                            // ord
        case 8:  cc1 = CC_E;  combine = 2; cc2 = CC_P;  break;  // ueq: sete | setp
        case 9:  swap = true; cc1 = CC_B;  break;               // ugt
        case 10: swap = true; cc1 = CC_BE; break;               // uge
        case 11: cc1 = CC_B;  break;                            // ult
        case 12: cc1 = CC_BE; break;                            // ule
        case 13: cc1 = CC_NE; combine = 2; cc2 = CC_P;  break;  // une: setne | setp
        case 14: cc1 = CC_P;  break;                            // uno
        default: cc1 = CC_E;  break;
    }
    ucomis(F, is_f32, swap ? x1 : x0, swap ? x0 : x1);
    setcc8(F, cc1, RAX);
    if (combine) {
        setcc8(F, cc2, RCX);
        x64_emit1(F, OP_TYPE_X64_ALU8_AL_CL, combine == 1 ? 0x20 : 0x08);
    }
    x64_emit0(F, OP_TYPE_X64_MOVZX_EAX_AL);
}

// Lower an FP op (arith / convert / compare). Returns false if `ty` is not an
// FP op handled here. Values allocated in F->xrm stay in xmm2..xmm15; xmm0/xmm1 scratch.
static bool lower_fp_op(FnCtx *F, MLIR_OpHandle op, MLIR_OpType ty) {
    MLIR_Context *ctx = F->ctx;
    switch (ty) {
    // arithmetic: dst = op0 OP op1
    case OP_TYPE_LLVM_FADD: case OP_TYPE_LLVM_FSUB:
    case OP_TYPE_LLVM_FMUL: case OP_TYPE_LLVM_FDIV: {
        uint8_t opc = ty == OP_TYPE_LLVM_FADD ? 0x58 : ty == OP_TYPE_LLVM_FSUB ? 0x5C :
                      ty == OP_TYPE_LLVM_FMUL ? 0x59 : 0x5E;
        bool comm = (ty == OP_TYPE_LLVM_FADD || ty == OP_TYPE_LLVM_FMUL);
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int is_ss = (fp_bytes(ctx, r) == 4);
        uint8_t xD = 0, x0 = 0, x1 = 0;
        bool has_xD = val_in_xmm(F, r, &xD);
        bool has_x0 = val_in_xmm(F, a0, &x0);
        bool has_x1 = val_in_xmm(F, a1, &x1);
        if (has_xD) {
            if (has_x0 && x0 == xD) {
                uint8_t rhs = val_xmm_or_load(F, a1, 1, is_ss);
                if (is_ss) sse_ss(F, opc, xD, rhs); else sse_sd(F, opc, xD, rhs);
            } else if (comm && has_x1 && x1 == xD) {
                uint8_t rhs = val_xmm_or_load(F, a0, 1, is_ss);
                if (is_ss) sse_ss(F, opc, xD, rhs); else sse_sd(F, opc, xD, rhs);
            } else if (!has_x1 || x1 != xD) {
                load_xmm(F, a0, xD, is_ss);
                uint8_t rhs = val_xmm_or_load(F, a1, 1, is_ss);
                if (is_ss) sse_ss(F, opc, xD, rhs); else sse_sd(F, opc, xD, rhs);
            } else {
                // Non-commutative and a1 lives in xD: compute in xmm0 then move to xD.
                load_xmm(F, a0, 0, is_ss);
                if (is_ss) sse_ss(F, opc, 0, xD); else sse_sd(F, opc, 0, xD);
                sse_mov_rr(F, xD, 0, is_ss);
            }
        } else {
            load_xmm(F, a0, 0, is_ss);
            uint8_t rhs = val_xmm_or_load(F, a1, 1, is_ss);
            if (is_ss) sse_ss(F, opc, 0, rhs); else sse_sd(F, opc, 0, rhs);
            store_xmm(F, r, 0, is_ss);
        }
        return true;
    }
    // fneg: flip the sign bit in the integer domain (exact, no xmm needed)
    case OP_TYPE_LLVM_FNEG: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        int fb = fp_bytes(ctx, r);
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RAX);
        mov_ri(F, RCX, (fb == 4) ? (int64_t)0x80000000ll : (int64_t)0x8000000000000000ll, 1);
        alu_rr(F, 0x31, RAX, RCX, 1);          // xor rax, rcx
        store_val(F, r, RAX);
        return true;
    }
    // float -> signed/unsigned int (truncating)
    case OP_TYPE_LLVM_FPTOSI: case OP_TYPE_LLVM_FPTOUI: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle s = MLIR_GetOpOperand(ctx, op, 0);
        int sfb = fp_bytes(ctx, s);
        uint8_t pfx = sfb == 4 ? 0xF3 : 0xF2;
        int conv_w = ty == OP_TYPE_LLVM_FPTOUI ? 1 : val_w(ctx, r);
        uint8_t xs = val_xmm_or_load(F, s, 0, sfb == 4);
        cvtf2si(F, pfx, RAX, xs, conv_w);
        if (ty == OP_TYPE_LLVM_FPTOUI && val_w(ctx, r)) {
            if (xs != 0) sse_mov_rr(F, 0, xs, sfb == 4);
            mov_ri(F, RCX, sfb == 4 ? 0x5F000000ll : 0x43E0000000000000ll, 1);
            movq_xmm_gpr(F, 1, RCX);
            if (sfb == 4) sse_ss(F, 0x5C, 0, 1); else sse_sd(F, 0x5C, 0, 1);  // x - 2^63
            cvtf2si(F, pfx, RCX, 0, 1);
            mov_rr(F, RDX, RAX, 1);
            x64_emit1(F, OP_TYPE_X64_SHIFT_IMM, (int64_t)RDX | (7ll << 4) | (1ll << 8) | (63ll << 12)); // sar rdx, 63
            alu_rr(F, 0x21, RCX, RDX, 1);                                       // and rcx, rdx
            alu_rr(F, 0x09, RAX, RCX, 1);                                       // or rax, rcx
        }
        store_val(F, r, RAX);
        return true;
    }
    // signed/unsigned int -> float
    case OP_TYPE_LLVM_SITOFP: case OP_TYPE_LLVM_UITOFP: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle s = MLIR_GetOpOperand(ctx, op, 0);
        int rfb = fp_bytes(ctx, r);
        int sb  = int_bits(ctx, s);
        int conv_w = (ty == OP_TYPE_LLVM_UITOFP || sb > 32) ? 1 : 0;
        uint8_t pfx = rfb == 4 ? 0xF3 : 0xF2;
        if (ty == OP_TYPE_LLVM_UITOFP && sb > 32) {
            load_val(F, s, RAX);
            mov_rr(F, RCX, RAX, 1);
            x64_emit1(F, OP_TYPE_X64_SHIFT_IMM, (int64_t)RCX | (5ll << 4) | (1ll << 8) | (1ll << 12)); // shr rcx, 1
            mov_ri(F, RDX, 1, 1);
            alu_rr(F, 0x21, RDX, RAX, 1);                          // and rdx, rax
            alu_rr(F, 0x09, RCX, RDX, 1);                          // or rcx, rdx
            alu_rr(F, 0x85, RAX, RAX, 1);                          // test rax, rax
            cmovcc(F, RCX, RAX, 0x9 /*ns*/, 1);
            cvtsi2f(F, pfx, 0, RCX, 1);
            movq_gpr_xmm(F, RDX, 0);
            if (rfb == 4) sse_ss(F, 0x58, 0, 0); else sse_sd(F, 0x58, 0, 0);  // f + f
            movq_gpr_xmm(F, RCX, 0);
            alu_rr(F, 0x85, RAX, RAX, 1);                          // test rax, rax
            cmovcc(F, RDX, RCX, 0x8 /*s*/, 1);
            store_val(F, r, RDX);
            return true;
        }
        uint8_t gs;
        if (ty == OP_TYPE_LLVM_UITOFP && sb <= 32) {
            load_val_w(F, s, RAX, 0);   // zero-extend u32 into 64-bit RAX
            gs = RAX;
        } else {
            gs = val_reg_or_load(F, s, RAX, conv_w);
        }
        uint8_t xD = 0;
        if (val_in_xmm(F, r, &xD)) {
            cvtsi2f(F, pfx, xD, gs, conv_w);
        } else {
            cvtsi2f(F, pfx, 0, gs, conv_w);
            store_xmm(F, r, 0, rfb == 4);
        }
        return true;
    }
    // f32 -> f64 (extend) / f64 -> f32 (truncate)
    case OP_TYPE_LLVM_FPEXT: case OP_TYPE_LLVM_FPTRUNC: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        int src_ss = (ty == OP_TYPE_LLVM_FPEXT);
        uint8_t xs = val_xmm_or_load(F, a0, 0, src_ss);
        uint8_t xD = 0;
        if (val_in_xmm(F, r, &xD)) {
            cvt_f2f(F, src_ss ? 0xF3 : 0xF2, xD, xs);
        } else {
            cvt_f2f(F, src_ss ? 0xF3 : 0xF2, 0, xs);
            store_xmm(F, r, 0, !src_ss);
        }
        return true;
    }
    // ordered/unordered float comparison -> 0/1
    case OP_TYPE_LLVM_FCMP: {
        MLIR_ValueHandle r  = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        int is_f32 = (fp_bytes(ctx, a0) == 4);
        int64_t pred = 0;
        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
        if (pa) pred = MLIR_GetAttributeInteger(ctx, pa);
        uint8_t x0 = val_xmm_or_load(F, a0, 0, is_f32);
        uint8_t x1 = val_xmm_or_load(F, MLIR_GetOpOperand(ctx, op, 1), 1, is_f32);
        emit_fcmp_regs(F, pred, is_f32, x0, x1);
        store_val(F, r, RAX);
        return true;
    }
    // llvm.intr.sqrt: hardware sqrt (mirrors llvm->aarch64 fsqrt lowering).
    case OP_TYPE_LLVM_INTR_SQRT: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        int fb = fp_bytes(ctx, r);
        if (fb != 4 && fb != 8) {
            fail(F, "sqrt on non-float result", MLIR_GetOpTypeName(ctx, ty));
            return true;
        }
        uint8_t xs = val_xmm_or_load(F, MLIR_GetOpOperand(ctx, op, 0), 0, fb == 4);
        uint8_t xD = 0;
        if (val_in_xmm(F, r, &xD)) {
            if (fb == 4) sse_ss(F, 0x51, xD, xs); else sse_sd(F, 0x51, xD, xs);
        } else {
            if (fb == 4) sse_ss(F, 0x51, 0, xs); else sse_sd(F, 0x51, 0, xs);
            store_xmm(F, r, 0, fb == 4);
        }
        return true;
    }
    default: break;
    }
    return false;
}

// Compute the constant byte offset of an `llvm.getelementptr` whose indices are
// all compile-time constants (either in `rawConstantIndices` or constant SSA
// operands like `ptr[2]`). Returns true iff the total offset fits in
// [-1073741824, 1073741823] (safe for both [base+disp] and [rbp-(aoff-disp)]).
static bool x64_gep_const_offset(MLIR_Context *ctx, MLIR_OpHandle op, int64_t *out_off) {
    if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_GEP) return false;
    MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
    MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, op, MLIR_KEY_RAW_CONSTANT_INDICES);
    if (!eta || !ria) return false;
    MLIR_TypeHandle elem_ty = MLIR_GetAttributeTypeValue(ctx, eta);
    int32_t cidx[64];
    size_t n_idx = MLIR_GetAttributeDenseI32(ctx, ria, cidx, 64);
    if (n_idx == 0 || n_idx > 64) return false;
    size_t nop = MLIR_GetOpNumOperands(ctx, op);
    size_t op_idx = 1;
    int64_t total = 0;
    MLIR_TypeHandle cur_ty = elem_ty;
    for (size_t i = 0; i < n_idx; i++) {
        int32_t ci = cidx[i];
        int64_t idx_val = (int64_t)ci;
        if (ci == (int32_t)0x80000000) {
            if (op_idx >= nop) return false;
            MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, op, op_idx++);
            int64_t cv = 0;
            if (!is_const(ctx, MLIR_GetValueDefiningOp(ctx, iv), &cv)) return false;
            int ib = int_bits(ctx, iv);
            if (ib > 0 && ib < 64) {
                uint64_t m = 1ull << (ib - 1);
                cv = (int64_t)(((uint64_t)cv & ((1ull << ib) - 1ull)) ^ m) - (int64_t)m;
            }
            idx_val = cv;
        }
        if (i == 0) {
            if (idx_val != 0) total += idx_val * (int64_t)x64_type_size(ctx, elem_ty);
        } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_STRUCT) {
            if (ci == (int32_t)0x80000000) return false;
            MLIR_TypeHandle next_ty = MLIR_INVALID_HANDLE;
            unsigned foff = x64_struct_field_info(ctx, cur_ty, (size_t)ci, &next_ty);
            cur_ty = next_ty;
            total += (int64_t)foff;
        } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_ARRAY) {
            MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, cur_ty);
            cur_ty = et;
            if (idx_val != 0) total += idx_val * (int64_t)x64_type_size(ctx, et);
        } else {
            return false;
        }
    }
    if (total < -1073741824ll || total > 1073741823ll) return false;
    *out_off = total;
    return true;
}

// Recover a value's home (physical reg or rbp-relative stack slot) for parallel-move
// resolution in emit_edge(). Rematerialized constants/addressof return reg=-1, slot=0.
static void x64_val_home(FnCtx *F, MLIR_ValueHandle v, bool is_src,
                         int *out_reg, int32_t *out_slot) {
    *out_reg = -1;
    *out_slot = 0;
    if (is_src) v = x64_unwrap_noop_cast(F, v);
    if (is_src && !F->fast_ra) {
        MLIR_OpHandle def = MLIR_GetValueDefiningOp(F->ctx, v);
        int64_t dummy;
        if (def != MLIR_INVALID_HANDLE) {
            MLIR_OpType dt = MLIR_GetOpType(F->ctx, def);
            if ((x64_is_remat_type(dt) && dt != OP_TYPE_LLVM_MLIR_ADDRESSOF) ||
                dt == OP_TYPE_LLVM_ALLOCA || is_const(F->ctx, def, &dummy))
                return;
            if (dt == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                uint8_t rH;
                if (val_in_reg(F, v, &rH)) { *out_reg = (int)rH; return; }
                return;
            }
        }
    }
    uint8_t xH;
    if (val_in_xmm(F, v, &xH)) { *out_reg = 16 + (int)xH; return; }
    uint8_t rH;
    if (val_in_reg(F, v, &rH)) { *out_reg = (int)rH; return; }
    int32_t slot;
    if (F->has_spill && sm_get_fast(&F->spill, v, &slot)) {
        *out_slot = (slot + 1) * 8;
        return;
    }
    if (vmap_get(&F->slots, v, &slot)) { *out_slot = slot; return; }
}

// Emit parallel-move-safe edge copies for the `si`-th successor of `term`.
// Resolves register-to-register and register/slot copies directly without
// spilling to [rbp - edge_tmp], dropping self-copies and breaking cycles via R11.
static void emit_edge(FnCtx *F, MLIR_OpHandle term, size_t si, MLIR_BlockHandle target) {
    size_t n = MLIR_GetOpNumSuccessorOperands(F->ctx, term, si);
    if (n == 0) return;
    if (n > 64) {
        // Fallback for unusually wide edges (> 64 block args).
        for (size_t i = 0; i < n; i++) {
            MLIR_ValueHandle src = MLIR_GetOpSuccessorOperand(F->ctx, term, si, i);
            load_val(F, src, RAX);
            store_rbp(F, (int32_t)(F->edge_tmp - i * 8), RAX, 1);
        }
        for (size_t i = 0; i < n; i++) {
            MLIR_ValueHandle darg = MLIR_GetBlockArg(F->ctx, target, i);
            load_rbp(F, RAX, (int32_t)(F->edge_tmp - i * 8), 1);
            store_val(F, darg, RAX);
        }
        return;
    }

    MLIR_ValueHandle src_v[64];
    int     src_r[64], dst_r[64];
    int32_t src_s[64], dst_s[64];
    int     mv_w[64];
    uint8_t done[64];
    size_t  rem = 0;

    for (size_t i = 0; i < n; i++) {
        MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(F->ctx, term, si, i);
        MLIR_ValueHandle dv = MLIR_GetBlockArg(F->ctx, target, i);
        src_v[i] = sv;
        x64_val_home(F, sv, true,  &src_r[i], &src_s[i]);
        x64_val_home(F, dv, false, &dst_r[i], &dst_s[i]);
        mv_w[i] = val_w(F->ctx, dv);
        if ((src_r[i] >= 0 && src_r[i] == dst_r[i]) ||
            (src_s[i] > 0  && src_s[i] == dst_s[i]) ||
            (!F->fast_ra && dst_r[i] < 0 && dst_s[i] == 0)) {
            done[i] = 1;
        } else {
            done[i] = 0;
            rem++;
        }
    }

    while (rem > 0) {
        bool progress = false;
        for (size_t i = 0; i < n; i++) {
            if (done[i]) continue;
            // Ready iff no other pending move reads our destination.
            bool blocked = false;
            for (size_t j = 0; j < n; j++) {
                if (done[j] || j == i) continue;
                if ((dst_r[i] >= 0 && src_r[j] == dst_r[i]) ||
                    (dst_s[i] > 0  && src_s[j] == dst_s[i])) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;

            int w = mv_w[i];
            int is_ss = (fp_bytes(F->ctx, MLIR_GetBlockArg(F->ctx, target, i)) == 4);
            if (src_r[i] >= 16) {
                uint8_t xs = (uint8_t)(src_r[i] - 16);
                if (dst_r[i] >= 16)      sse_mov_rr(F, (uint8_t)(dst_r[i] - 16), xs, is_ss);
                else if (dst_r[i] >= 0)  movq_gpr_xmm(F, (uint8_t)dst_r[i], xs);
                else                     store_rbp_xmm(F, dst_s[i], xs, is_ss);
            } else if (dst_r[i] >= 16) {
                uint8_t xd = (uint8_t)(dst_r[i] - 16);
                if (src_r[i] >= 0) movq_xmm_gpr(F, xd, (uint8_t)src_r[i]);
                else               load_xmm(F, src_v[i], xd, is_ss);
            } else if (src_r[i] >= 0) {
                if (dst_r[i] >= 0) mov_rr(F, (uint8_t)dst_r[i], (uint8_t)src_r[i], w);
                else               store_rbp(F, dst_s[i], (uint8_t)src_r[i], w);
            } else {
                if (dst_r[i] >= 0) {
                    load_val_w(F, src_v[i], (uint8_t)dst_r[i], w);
                } else {
                    load_val_w(F, src_v[i], RAX, w);
                    store_rbp(F, dst_s[i], RAX, w);
                }
            }
            done[i] = 1;
            rem--;
            progress = true;
        }
        if (!progress) {
            // Pure cycle: save one pending destination into R11 (GP) or xmm1 (XMM)
            // and redirect all pending reads of it.
            size_t k = 0;
            while (k < n && done[k]) k++;
            if (dst_r[k] >= 16) {
                int saved_r = dst_r[k];
                sse_mov_rr(F, 1, (uint8_t)(saved_r - 16), 0);
                for (size_t j = 0; j < n; j++) {
                    if (!done[j] && src_r[j] == saved_r) src_r[j] = 16 + 1;
                }
            } else if (dst_r[k] >= 0) {
                int saved_r = dst_r[k];
                mov_rr(F, R11, (uint8_t)saved_r, 1);
                for (size_t j = 0; j < n; j++) {
                    if (!done[j] && src_r[j] == saved_r) src_r[j] = R11;
                }
            } else {
                int32_t saved_s = dst_s[k];
                load_rbp(F, R11, saved_s, 1);
                for (size_t j = 0; j < n; j++) {
                    if (!done[j] && src_s[j] == saved_s) {
                        src_r[j] = R11;
                        src_s[j] = 0;
                    }
                }
            }
        }
    }
}

// Restore callee-saved registers, then `leave ; ret` (or `add rsp`/`pop ; ret` when omit_fp/use_rsp_frame).
static void emit_epilogue(FnCtx *F) {
    if (F->omit_fp) {
        if (F->fp_pad) x64_emit1(F, OP_TYPE_X64_ADD_RSP, 8);
        for (int j = F->n_cs - 1; j >= 0; j--)
            x64_emit1(F, OP_TYPE_X64_POP_R, F->cs_reg[j]);
        x64_emit0(F, OP_TYPE_X64_RET);
        return;
    }
    if (F->use_rsp_frame) {
        for (int j = F->n_cs - 1; j >= 0; j--)
            load_rbp(F, F->cs_reg[j], F->cs_base + 8 * (j + 1), 1);
        if (F->frame) x64_emit1(F, OP_TYPE_X64_ADD_RSP, (int64_t)F->frame);
        x64_emit0(F, OP_TYPE_X64_RET);
        return;
    }
    for (int j = F->n_cs - 1; j >= 0; j--)
        load_rbp(F, F->cs_reg[j], F->cs_base + 8 * (j + 1), 1);
    x64_emit0(F, OP_TYPE_X64_LEAVE);
    x64_emit0(F, OP_TYPE_X64_RET);
}

// Module-wide lowering state for one mlir_llvm_to_elf() call (set in that entry
// point, cleared at x64_done). emit_func snapshots mb/data_buf into FnCtx.
static GMap *g_x64_gmap = NULL;              // global name -> .data offset (+ size)
static bool  g_x64_wasm_lifted = false;      // module came from --from-wasm (caller-supplied)
static MLIR_BlockHandle g_x64_mb = MLIR_INVALID_HANDLE;  // module IR block (funcs/globals)
static Buf *g_x64_data_buf = NULL;           // -> stack Buf in mlir_llvm_to_elf (.data blob)
static bool  g_x64_ok = true;
// --time-stages sink (mlir_llvm_to_x64_set_stage_times); NULL = no timing.
static MLIR_X64StageTimes *g_x64_times = NULL;
static int g_x64_opt_level = 0;

void mlir_llvm_to_x64_set_stage_times(MLIR_X64StageTimes *t) { g_x64_times = t; }
void mlir_llvm_to_x64_set_opt_level(int level) { g_x64_opt_level = level; }

static uint64_t x64_clock(void) { return g_x64_times ? platform_clock_ns() : 0; }

// Return true if `v` (an operand of `from_op`) still holds its value at `to_op`
// in the same basic block: neither its physical register nor its spill slot was
// overwritten by any op in `[from_op, to_op)`.
static bool x64_val_unclobbered_since(FnCtx *F, MLIR_ValueHandle v,
                                      MLIR_OpHandle from_op, MLIR_OpHandle to_op) {
    MLIR_Context *ctx = F->ctx;
    v = x64_unwrap_noop_cast(F, v);
    uint8_t vr = 0;
    bool in_reg = val_in_reg(F, v, &vr);
    int32_t vspill = -1;
    bool in_spill = (!in_reg && F->has_spill && sm_get_fast(&F->spill, v, &vspill));
    if (!in_reg && !in_spill) {
        int32_t dmy = 0;
        if (vmap_get(&F->slots, v, &dmy)) return true;
        MLIR_OpHandle vd = MLIR_GetValueDefiningOp(ctx, v);
        if (vd != MLIR_INVALID_HANDLE && x64_is_remat_type(MLIR_GetOpType(ctx, vd))) return true;
        return false;
    }
    bool caller_saved = in_reg && !(vr == RBX || vr == R12 || vr == R13 || vr == R14 || vr == R15);
    MLIR_OpHandle cur = from_op;
    for (int steps = 0; steps < 16 && cur != MLIR_INVALID_HANDLE; steps++) {
        if (cur == to_op) return true;
        MLIR_OpType ct = MLIR_GetOpType(ctx, cur);
        if (caller_saved &&
            (ct == OP_TYPE_LLVM_CALL || ct == OP_TYPE_FUNC_CALL))
            return false;
        size_t nr = MLIR_GetOpNumResults(ctx, cur);
        for (size_t ri = 0; ri < nr; ri++) {
            MLIR_ValueHandle cr = MLIR_GetOpResult(ctx, cur, ri);
            if (in_reg) {
                uint8_t crr;
                if (val_in_reg(F, cr, &crr) && crr == vr) return false;
            } else if (in_spill) {
                int32_t csp;
                if (sm_get_fast(&F->spill, cr, &csp) && csp == vspill) return false;
            }
        }
        cur = MLIR_GetOpNext(ctx, cur);
    }
    return false;
}

// Parallel-move call operands op[arg_base .. arg_base + n_reg - 1] into
// ARG_REGS[0 .. n_reg - 1]. Uses RAX (not R11) as cycle-break temp so indirect
// call targets held in R11 remain intact.
static void emit_parallel_arg_moves(FnCtx *F, MLIR_OpHandle op, size_t arg_base, size_t n_reg) {
    if (n_reg == 0) return;
    MLIR_ValueHandle src_v[6];
    int     src_r[6], dst_r[6], mv_w[6];
    int32_t src_s[6];
    uint8_t done[6];
    size_t  rem = 0;
    for (size_t i = 0; i < n_reg; i++) {
        src_v[i] = MLIR_GetOpOperand(F->ctx, op, arg_base + i);
        x64_val_home(F, src_v[i], true, &src_r[i], &src_s[i]);
        dst_r[i] = (int)ARG_REGS[i];
        mv_w[i]  = val_w(F->ctx, src_v[i]);
        if (src_r[i] == dst_r[i]) {
            done[i] = 1;
        } else {
            done[i] = 0;
            rem++;
        }
    }
    while (rem > 0) {
        bool progress = false;
        for (size_t i = 0; i < n_reg; i++) {
            if (done[i]) continue;
            bool blocked = false;
            for (size_t j = 0; j < n_reg; j++) {
                if (!done[j] && j != i && src_r[j] == dst_r[i]) { blocked = true; break; }
            }
            if (blocked) continue;
            if (src_r[i] >= 16)     movq_gpr_xmm(F, (uint8_t)dst_r[i], (uint8_t)(src_r[i] - 16));
            else if (src_r[i] >= 0) mov_rr(F, (uint8_t)dst_r[i], (uint8_t)src_r[i], mv_w[i]);
            else                    load_val_w(F, src_v[i], (uint8_t)dst_r[i], mv_w[i]);
            done[i] = 1;
            rem--;
            progress = true;
        }
        if (!progress) {
            size_t k = 0;
            while (k < n_reg && done[k]) k++;
            int saved = dst_r[k];
            mov_rr(F, RAX, (uint8_t)saved, 1);
            for (size_t j = 0; j < n_reg; j++) {
                if (!done[j] && src_r[j] == saved) src_r[j] = RAX;
            }
        }
    }
}

// SysV AMD64 argument marshaling for llvm.call. `arg_base` skips the fn-pointer
// operand on indirect calls. Returns stack-arg count and alignment pad for cleanup.
static void emit_sysv_call_args(FnCtx *F, MLIR_OpHandle op, size_t arg_base,
                                size_t *nstack_out, size_t *pad_out) {
    size_t no = MLIR_GetOpNumOperands(F->ctx, op) - arg_base;
    size_t reg_cutoff = 6;
    bool is_vararg_call = false;
    MLIR_AttributeHandle vct = MLIR_GetOpAttr(F->ctx, op, MLIR_KEY_VAR_CALLEE_TYPE);
    if (vct != MLIR_INVALID_HANDLE) {
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(F->ctx, vct);
        if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(F->ctx, ft)) {
            size_t nf = MLIR_GetTypeFunctionNumInputs(F->ctx, ft);
            reg_cutoff = nf < 6 ? nf : 6;
            is_vararg_call = true;
        }
    }
    if (reg_cutoff > no) reg_cutoff = no;
    size_t nstack = no - reg_cutoff;
    size_t pad = nstack & 1;
    if (pad) {
        x64_emit1(F, OP_TYPE_X64_SUB_RSP, 8);
        F->rsp_delta += 8;
    }
    for (size_t i = no; i > reg_cutoff; i--) {
        load_val(F, MLIR_GetOpOperand(F->ctx, op, arg_base + i - 1), RAX);
        x64_emit1(F, OP_TYPE_X64_PUSH_R, RAX);
        F->rsp_delta += 8;
    }
    emit_parallel_arg_moves(F, op, arg_base, reg_cutoff);
    if (is_vararg_call) alu_rr(F, 0x31, RAX, RAX, 0);     // xor eax, eax (AL = # xmm regs)
    *nstack_out = nstack;
    *pad_out = pad;
}

// emit `call rel32` to a named symbol (direct-call fast path).
static void emit_direct_call(FnCtx *F, string callee, SymSet *refs) {
    x64_emit1s(F, OP_TYPE_X64_CALL_SYM, callee);
    if (refs) sym_add(refs, callee);
}

// ---------------------------------------------------------------------------
// Per-op selection (non-terminators).
// ---------------------------------------------------------------------------
static void lower_op(FnCtx *F, MLIR_OpHandle op, SymSet *refs) {
    MLIR_Context *ctx = F->ctx;
    // The op type is derived from the op name by MLIR_CreateOp, so one switch
    // replaces a string comparison per candidate op. Every arm returns; the
    // floating-point ops are selected by lower_fp_op below it.
    MLIR_OpType ty = MLIR_GetOpType(ctx, op);
    switch (ty) {
    // value-less / rematerialized-at-use ops
    case OP_TYPE_LLVM_MLIR_CONSTANT:
    case OP_TYPE_LLVM_MLIR_UNDEF: case OP_TYPE_LLVM_MLIR_ZERO:
    case OP_TYPE_LLVM_MLIR_NULL:
        return;
    case OP_TYPE_LLVM_MLIR_ADDRESSOF: {
        uint8_t rD;
        if (!F->fast_ra && val_in_reg(F, MLIR_GetOpResult(ctx, op, 0), &rD)) {
            MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_NAME);
            if (a == MLIR_INVALID_HANDLE) a = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
            string gn = strip_at(a ? MLIR_GetAttributeString(ctx, a) : (string){0});
            if (!gn.size) { fail(F, "addressof missing symbol", (string){0}); return; }
            uint32_t off;
            if (gmap_get(F->gm, gn, &off) || x64_ensure_global_in_gmap(F, gn, &off))
                lea_rip_data(F, rD, off);
            else if (F->wasm_lifted && x64_is_wasm_data_sym(gn))
                fail(F, "wasm global missing from data map", gn);
            else
                lea_rip_func(F, rD, gn);
        }
        return;
    }

    // integer binops: dst = op0 OP op1
    case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB: case OP_TYPE_LLVM_AND:
    case OP_TYPE_LLVM_OR: case OP_TYPE_LLVM_XOR: {
        uint8_t opc = ty == OP_TYPE_LLVM_ADD ? 0x01 : ty == OP_TYPE_LLVM_SUB ? 0x29 :
                      ty == OP_TYPE_LLVM_AND ? 0x21 : ty == OP_TYPE_LLVM_OR ? 0x09 : 0x31;
        uint8_t ext = ty == OP_TYPE_LLVM_ADD ? 0 : ty == OP_TYPE_LLVM_SUB ? 5 :
                      ty == OP_TYPE_LLVM_AND ? 4 : ty == OP_TYPE_LLVM_OR ? 1 : 6;
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int w = val_w(ctx, r);
        uint8_t rD;
        bool has_rD = val_in_reg(F, r, &rD);
        int64_t imm;
        if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm) &&
            (w == 0 || (imm >= INT32_MIN && imm <= INT32_MAX))) {
            if (w == 0) imm = (int64_t)(int32_t)imm;
            uint8_t dst = has_rD ? rD : RAX;
            if (ty == OP_TYPE_LLVM_AND && imm == 0) {
                mov_ri(F, dst, 0, w);
            } else {
                load_val_w(F, a0, dst, w);
                if (imm != 0 || ty == OP_TYPE_LLVM_AND)
                    alu_ri(F, ext, dst, (int32_t)imm, w);
            }
            if (!has_rD) store_val_w(F, r, dst, w);
            return;
        }
        uint8_t r1 = val_reg_or_load(F, a1, RCX, w);
        if (has_rD && rD == r1 && ty != OP_TYPE_LLVM_SUB) {
            uint8_t r0 = val_reg_or_load(F, a0, RAX, w);
            alu_rr(F, opc, rD, r0, w);
            return;
        }
        uint8_t dst = (has_rD && rD != r1) ? rD : RAX;
        load_val_w(F, a0, dst, w);
        alu_rr(F, opc, dst, r1, w);
        if (!has_rD || dst != rD) store_val_w(F, r, dst, w);
        return;
    }
    case OP_TYPE_LLVM_MUL: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int w = val_w(ctx, r);
        uint8_t rD;
        bool has_rD = val_in_reg(F, r, &rD);
        int64_t imm;
        if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm) &&
            (w == 0 || (imm >= INT32_MIN && imm <= INT32_MAX))) {
            if (w == 0) imm = (int64_t)(int32_t)imm;
            uint8_t dst = has_rD ? rD : RAX;
            if (imm == 0) {
                mov_ri(F, dst, 0, w);
            } else if (imm == 1) {
                load_val_w(F, a0, dst, w);
            } else if (imm > 1 && ((uint64_t)imm & ((uint64_t)imm - 1)) == 0) {
                int sh = 0;
                uint64_t u = (uint64_t)imm;
                while ((u >>= 1) != 0) sh++;
                load_val_w(F, a0, dst, w);
                x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                          (int64_t)dst | (4ll << 4) | ((int64_t)w << 8) | ((int64_t)sh << 12));
            } else {
                uint8_t s0 = val_reg_or_load(F, a0, RAX, w);
                imul_ri(F, dst, s0, (int32_t)imm, w);
            }
            if (!has_rD) store_val_w(F, r, dst, w);
            return;
        }
        uint8_t r1 = val_reg_or_load(F, a1, RCX, w);
        if (has_rD && rD == r1) {
            uint8_t r0 = val_reg_or_load(F, a0, RAX, w);
            imul_rr(F, rD, r0, w);
            return;
        }
        uint8_t dst = (has_rD && rD != r1) ? rD : RAX;
        load_val_w(F, a0, dst, w);
        imul_rr(F, dst, r1, w);
        if (!has_rD || dst != rD) store_val_w(F, r, dst, w);
        return;
    }
    // division / remainder
    case OP_TYPE_LLVM_SDIV: case OP_TYPE_LLVM_UDIV:
    case OP_TYPE_LLVM_SREM: case OP_TYPE_LLVM_UREM: {
        bool sdiv = ty == OP_TYPE_LLVM_SDIV, udiv = ty == OP_TYPE_LLVM_UDIV;
        bool srem = ty == OP_TYPE_LLVM_SREM;
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int w = val_w(ctx, r);
        int64_t imm = 0;
        if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm) && imm > 0 &&
            ((uint64_t)imm & ((uint64_t)imm - 1)) == 0) {
            int sh = 0;
            uint64_t u = (uint64_t)imm;
            while ((u >>= 1) != 0) sh++;
            uint8_t rD;
            bool has_rD = val_in_reg(F, r, &rD);
            uint8_t dst = has_rD ? rD : RAX;
            if (udiv) {
                load_val_w(F, a0, dst, w);
                if (sh > 0)
                    x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                              (int64_t)dst | (5ll << 4) | ((int64_t)w << 8) | ((int64_t)sh << 12));
                if (!has_rD) store_val_w(F, r, dst, w);
                return;
            }
            if ((sdiv || srem) && int_bits(ctx, r) >= 32 && sh >= 1 && sh <= 31 && (w == 1 || sh <= 30)) {
                // Signed div/rem by power of 2: bias negative dividend by (2^sh - 1), cmovns, sar.
                load_val_w(F, a0, RAX, w);
                mov_rr(F, RCX, RAX, w);
                alu_ri(F, 0 /*add*/, RCX, (int32_t)(imm - 1), w);
                alu_rr(F, 0x85 /*test*/, RAX, RAX, w);
                cmovcc(F, RCX, RAX, 9 /*CC_NS*/, w);
                x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                          (int64_t)RCX | (7ll /*sar*/ << 4) | ((int64_t)w << 8) | ((int64_t)sh << 12));
                if (sdiv) {
                    store_val_w(F, r, RCX, w);
                } else {
                    x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                              (int64_t)RCX | (4ll /*shl*/ << 4) | ((int64_t)w << 8) | ((int64_t)sh << 12));
                    alu_rr(F, 0x29 /*sub*/, RAX, RCX, w);
                    store_val_w(F, r, RAX, w);
                }
                return;
            }
            if (!sdiv && !srem && imm <= (int64_t)INT32_MAX + 1) { // urem by power of 2
                load_val_w(F, a0, dst, w);
                alu_ri(F, 4 /*and*/, dst, (int32_t)(imm - 1), w);
                if (!has_rD) store_val_w(F, r, dst, w);
                return;
            }
            if (sdiv && imm == 2) {
                load_val_w(F, a0, RAX, w);
                mov_rr(F, RCX, RAX, w);
                x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                          (int64_t)RCX | (5ll << 4) | ((int64_t)w << 8) | ((int64_t)(w ? 63 : 31) << 12));
                alu_rr(F, 0x01, RAX, RCX, w);
                x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                          (int64_t)RAX | (7ll << 4) | ((int64_t)w << 8) | (1ll << 12));
                store_val_w(F, r, RAX, w);
                return;
            }
        }
        // Magic-number strength reduction for 32-bit div/rem by non-power-of-2 constant d >= 3.
        if (w == 0 && is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm) &&
            imm >= 3 && imm <= INT32_MAX && ((uint64_t)imm & ((uint64_t)imm - 1)) != 0) {
            uint64_t d = (uint64_t)imm;
            int l = 0;
            while ((1ull << (l + 1)) <= d) l++;
            int sh = 32 + l;
            if (sh <= 62) {
                uint64_t two_s = 1ull << sh;
                uint64_t magic = (two_s + d - 1ull) / d;
                uint64_t err = magic * d - two_s;
                uint64_t max_x = (sdiv || srem) ? 0x80000000ull : 0xFFFFFFFFull;
                if (magic < 0x100000000ull && err <= two_s / max_x && max_x * err < two_s) {
                    if (sdiv || srem) {
                        uint8_t s0 = val_reg_or_load(F, a0, RAX, 0);
                        x64_emit1(F, OP_TYPE_X64_MOVSX, (int64_t)RAX | ((int64_t)s0 << 4) | (32ll << 8));
                        mov_ri(F, RCX, (int64_t)magic, 0); // zero-extends 32-bit magic to 64-bit RCX
                        imul_rr(F, RCX, RAX, 1);
                        x64_emit1(F, OP_TYPE_X64_SHIFT_IMM, (int64_t)RCX | (7ll << 4) | (1ll << 8) | ((int64_t)sh << 12)); // sar rcx, sh
                        mov_rr(F, R11, RAX, 0);
                        x64_emit1(F, OP_TYPE_X64_SHIFT_IMM, (int64_t)R11 | (5ll << 4) | (0ll << 8) | (31ll << 12)); // shr r11d, 31
                        alu_rr(F, 0x01, RCX, R11, 0); // ecx = q
                        if (srem) {
                            imul_ri(F, RCX, RCX, (int32_t)d, 0);
                            alu_rr(F, 0x29, RAX, RCX, 0); // eax = x - q * d
                            store_val_w(F, r, RAX, 0);
                        } else {
                            store_val_w(F, r, RCX, 0);
                        }
                    } else {
                        load_val_w(F, a0, RAX, 0); // zero-extends u32 to 64-bit RAX
                        mov_ri(F, RCX, (int64_t)magic, 0);
                        imul_rr(F, RCX, RAX, 1);
                        x64_emit1(F, OP_TYPE_X64_SHIFT_IMM, (int64_t)RCX | (5ll << 4) | (1ll << 8) | ((int64_t)sh << 12)); // shr rcx, sh
                        if (udiv) {
                            store_val_w(F, r, RCX, 0);
                        } else {
                            imul_ri(F, RCX, RCX, (int32_t)d, 0);
                            alu_rr(F, 0x29, RAX, RCX, 0); // eax = x - q * d
                            store_val_w(F, r, RAX, 0);
                        }
                    }
                    return;
                }
            }
        }
        // 64-bit magic-number strength reduction for hot constants (3, 5, 10, 24):
        // avoids 45-cycle 64-bit div/idiv in uint64_to_str, sqlite3_snprintf, luaO_tostringbuff, ltable.
        if (w == 1 && is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm)) {
            uint64_t m = 0; int sh = -1;
            if (sdiv || srem) {
                if      (imm == 3)  { m = 0x5555555555555556ULL; sh = 0; }
                else if (imm == 5)  { m = 0x6666666666666667ULL; sh = 1; }
                else if (imm == 10) { m = 0x6666666666666667ULL; sh = 2; }
                else if (imm == 24) { m = 0x2AAAAAAAAAAAAAABULL; sh = 2; }
            } else {
                if      (imm == 3)  { m = 0xAAAAAAAAAAAAAAABULL; sh = 1; }
                else if (imm == 5)  { m = 0xCCCCCCCCCCCCCCCDULL; sh = 2; }
                else if (imm == 10) { m = 0xCCCCCCCCCCCCCCCDULL; sh = 3; }
                else if (imm == 24) { m = 0xAAAAAAAAAAAAAAABULL; sh = 4; }
            }
            if (sh >= 0) {
                mov_rr(F, R11, RDX, 1);
                load_val(F, a0, RAX);
                mov_ri(F, RCX, (int64_t)m, 1);
                if (sdiv || srem) {
                    x64_emit1(F, OP_TYPE_X64_IDIV, (int64_t)RCX | (1ll << 8) | (1ll << 12)); // imul rcx
                    if (sh > 0)
                        x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                                  (int64_t)RDX | (7ll /*sar*/ << 4) | (1ll << 8) | ((int64_t)sh << 12));
                    mov_rr(F, RCX, RDX, 1);
                    mov_rr(F, RDX, R11, 1);
                    load_val(F, a0, RAX);
                    mov_rr(F, R11, RAX, 1);
                    x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                              (int64_t)R11 | (5ll /*shr*/ << 4) | (1ll << 8) | (63ll << 12));
                    alu_rr(F, 0x01 /*add*/, RCX, R11, 1);
                    if (sdiv) {
                        store_val(F, r, RCX);
                    } else {
                        imul_ri(F, RCX, RCX, (int32_t)imm, 1);
                        alu_rr(F, 0x29 /*sub*/, RAX, RCX, 1);
                        store_val(F, r, RAX);
                    }
                } else {
                    x64_emit1(F, OP_TYPE_X64_DIV, (int64_t)RCX | (1ll << 8) | (1ll << 12)); // mul rcx
                    if (sh > 0)
                        x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                                  (int64_t)RDX | (5ll /*shr*/ << 4) | (1ll << 8) | ((int64_t)sh << 12));
                    mov_rr(F, RCX, RDX, 1);
                    mov_rr(F, RDX, R11, 1);
                    if (udiv) {
                        store_val(F, r, RCX);
                    } else {
                        load_val(F, a0, RAX);
                        imul_ri(F, RCX, RCX, (int32_t)imm, 1);
                        alu_rr(F, 0x29 /*sub*/, RAX, RCX, 1);
                        store_val(F, r, RAX);
                    }
                }
                return;
            }
        }
        // Check if a paired div/rem on identical (a0, a1) appears later in the same block;
        // if so, emit a single x86 div/idiv and store both quotient (RAX) and remainder (RDX).
        MLIR_OpHandle pair_op = MLIR_INVALID_HANDLE;
        if (g_x64_opt_level >= 1 && F->cur_blk != MLIR_INVALID_HANDLE &&
            F->fused_div_skip == MLIR_INVALID_HANDLE) {
            MLIR_OpType want_ty = sdiv ? OP_TYPE_LLVM_SREM :
                                  srem ? OP_TYPE_LLVM_SDIV :
                                  udiv ? OP_TYPE_LLVM_UREM : OP_TYPE_LLVM_UDIV;
            MLIR_TypeHandle rty = MLIR_GetValueType(ctx, r);
            size_t lim = F->cur_op_idx + 17;
            if (lim > F->cur_blk_end) lim = F->cur_blk_end;
            for (size_t k = F->cur_op_idx + 1; k < lim; k++) {
                MLIR_OpHandle kop = MLIR_GetBlockOp(ctx, F->cur_blk, k);
                MLIR_OpType kt = MLIR_GetOpType(ctx, kop);
                if (kt == OP_TYPE_LLVM_CALL || kt == OP_TYPE_FUNC_CALL) break;
                if (kt == want_ty && MLIR_GetOpNumOperands(ctx, kop) == 2 &&
                    MLIR_GetOpNumResults(ctx, kop) == 1 &&
                    MLIR_GetOpOperand(ctx, kop, 0) == a0 &&
                    MLIR_GetOpOperand(ctx, kop, 1) == a1 &&
                    MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, kop, 0)) == rty) {
                    MLIR_ValueHandle r2 = MLIR_GetOpResult(ctx, kop, 0);
                    uint8_t r2_reg = 0;
                    bool safe = (r2 != r);
                    if (safe && val_in_reg(F, r2, &r2_reg)) {
                        // Ensure r2's register is not read or written by any op in [cur_op_idx .. k-1].
                        uint8_t r1_reg = 0;
                        if (val_in_reg(F, r, &r1_reg) && r1_reg == r2_reg) safe = false;
                        for (size_t j = F->cur_op_idx + 1; j < k && safe; j++) {
                            MLIR_OpHandle jop = MLIR_GetBlockOp(ctx, F->cur_blk, j);
                            size_t jnr = MLIR_GetOpNumResults(ctx, jop);
                            for (size_t ri = 0; ri < jnr && safe; ri++) {
                                uint8_t jr = 0;
                                if (val_in_reg(F, MLIR_GetOpResult(ctx, jop, ri), &jr) && jr == r2_reg)
                                    safe = false;
                            }
                            size_t jno = MLIR_GetOpNumOperands(ctx, jop);
                            for (size_t oi = 0; oi < jno && safe; oi++) {
                                uint8_t jr = 0;
                                if (val_in_reg(F, MLIR_GetOpOperand(ctx, jop, oi), &jr) && jr == r2_reg)
                                    safe = false;
                            }
                        }
                    }
                    if (safe) pair_op = kop;
                    break;
                }
            }
        }
        load_val(F, a0, RAX);
        load_val(F, a1, RCX);
        mov_rr(F, R11, RDX, 1);  // preserve allocatable RDX across cdq/idiv/div
        if (sdiv || srem) {
            x64_emit1(F, OP_TYPE_X64_IDIV, (int64_t)RCX | ((int64_t)w << 8));
        } else {
            x64_emit1(F, OP_TYPE_X64_DIV, (int64_t)RCX | ((int64_t)w << 8));
        }
        if (pair_op != MLIR_INVALID_HANDLE) {
            mov_rr(F, RCX, RDX, 1);  // save remainder before restoring RDX
            mov_rr(F, RDX, R11, 1);
            MLIR_ValueHandle r2 = MLIR_GetOpResult(ctx, pair_op, 0);
            if (sdiv || udiv) {
                store_val(F, r,  RAX);
                store_val(F, r2, RCX);
            } else {
                store_val(F, r,  RCX);
                store_val(F, r2, RAX);
            }
            F->fused_div_skip = pair_op;
        } else {
            if (srem || (!sdiv && !udiv)) mov_rr(F, RAX, RDX, 1);
            mov_rr(F, RDX, R11, 1);
            store_val(F, r, RAX);
        }
        return;
    }
    // shifts: dst = op0 SH op1(cl / imm)
    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int w = val_w(ctx, r);
        int ext = ty == OP_TYPE_LLVM_SHL ? 4 : (ty == OP_TYPE_LLVM_LSHR ? 5 : 7);
        int64_t imm;
        if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm) && imm >= 0 && imm < 64) {
            uint8_t rD;
            bool has_rD = val_in_reg(F, r, &rD);
            uint8_t dst = has_rD ? rD : RAX;
            load_val_w(F, a0, dst, w);
            if (imm != 0)
                x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                          (int64_t)dst | ((int64_t)ext << 4) | ((int64_t)w << 8) | ((int64_t)imm << 12));
            if (!has_rD) store_val_w(F, r, dst, w);
            return;
        }
        load_val(F, a0, RAX);
        load_val(F, a1, RCX);
        x64_emit1(F, OP_TYPE_X64_SHIFT_CL, (int64_t)RAX | ((int64_t)ext << 4) | ((int64_t)w << 8));
        store_val(F, r, RAX);
        return;
    }
    // icmp -> 0/1
    case OP_TYPE_LLVM_ICMP: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int w = val_w(ctx, a0);
        int64_t pred = 0;
        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
        if (pa) pred = MLIR_GetAttributeInteger(ctx, pa);
        int64_t imm = 0;
        bool a1_const = is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm);
        // Fast path: `icmp ne (0/1 val), 0` is already 0/1 (no test/setne/movzbl needed!).
        if (pred == 1 /*ne*/ && a1_const && imm == 0) {
            bool is_01 = (int_bits(ctx, a0) == 1);
            if (!is_01) {
                MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, a0);
                if (d0 != MLIR_INVALID_HANDLE) {
                    MLIR_OpType dt = MLIR_GetOpType(ctx, d0);
                    int64_t mc = 0;
                    if (dt == OP_TYPE_LLVM_AND &&
                        is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, d0, 1)), &mc) &&
                        mc == 1) {
                        is_01 = true;
                    } else if (dt == OP_TYPE_LLVM_XOR || dt == OP_TYPE_LLVM_OR) {
                        MLIR_OpHandle da = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, d0, 0));
                        MLIR_OpHandle db = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, d0, 1));
                        int64_t ma = 0, mb = 0;
                        if (da != MLIR_INVALID_HANDLE && db != MLIR_INVALID_HANDLE &&
                            MLIR_GetOpType(ctx, da) == OP_TYPE_LLVM_AND &&
                            MLIR_GetOpType(ctx, db) == OP_TYPE_LLVM_AND &&
                            is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, da, 1)), &ma) && ma == 1 &&
                            is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, db, 1)), &mb) && mb == 1)
                            is_01 = true;
                    } else if (dt == OP_TYPE_LLVM_ZEXT && int_bits(ctx, MLIR_GetOpOperand(ctx, d0, 0)) == 1) {
                        is_01 = true;
                    }
                }
            }
            if (is_01) {
                uint8_t rD;
                if (val_in_reg(F, r, &rD)) {
                    load_val_w(F, a0, rD, 0);
                } else {
                    uint8_t r0 = val_reg_or_load(F, a0, RAX, 0);
                    store_val_w(F, r, r0, 0);
                }
                return;
            }
        }
        uint8_t r0 = val_reg_or_load(F, a0, RAX, w);
        if (a1_const && (w == 0 || (imm >= INT32_MIN && imm <= INT32_MAX))) {
            if (w == 0) imm = (int64_t)(int32_t)imm;
            if (imm == 0) alu_rr(F, 0x85, r0, r0, w);
            else          alu_ri(F, 7, r0, (int32_t)imm, w);
        } else {
            uint8_t r1 = val_reg_or_load(F, a1, RCX, w);
            alu_rr(F, 0x39, r0, r1, w);
        }
        setcc_al(F, icmp_cc(pred));
        store_val_w(F, r, RAX, 0);
        return;
    }
    // select cond, t, f
    case OP_TYPE_LLVM_SELECT: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle vc = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle vt = MLIR_GetOpOperand(ctx, op, 1);
        MLIR_ValueHandle vf = MLIR_GetOpOperand(ctx, op, 2);
        int w = val_w(ctx, r);
        uint8_t rD;
        bool has_rD = val_in_reg(F, r, &rD);
        // Fast path: select(i1_cond, 1, 0) -> cond is already 0/1 in a 32-bit reg!
        int64_t ct = 0, cf = 0;
        if (int_bits(ctx, vc) == 1 &&
            is_const(ctx, MLIR_GetValueDefiningOp(ctx, vt), &ct) && ct == 1 &&
            is_const(ctx, MLIR_GetValueDefiningOp(ctx, vf), &cf) && cf == 0) {
            uint8_t dst = has_rD ? rD : RAX;
            load_val_w(F, vc, dst, 0);
            if (!has_rD) store_val_w(F, r, dst, w);
            return;
        }
        uint8_t rt = val_reg_or_load(F, vt, RCX, w);
        uint8_t rc = val_reg_or_load(F, vc, R11, 0);
        uint8_t dst = (has_rD && rD != rt && rD != rc) ? rD : RAX;
        load_val_w(F, vf, dst, w);
        alu_rr(F, 0x85, rc, rc, 0);                   // test rc, rc
        cmovnz(F, dst, rt, w);                        // cond!=0 -> true value
        if (!has_rD || dst != rD) store_val_w(F, r, dst, w);
        return;
    }
    // zext / trunc / sext / pointer casts
    case OP_TYPE_LLVM_ZEXT: {
        int64_t cv;
        if (!F->fast_ra && is_const(ctx, op, &cv)) return;
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RAX);   // 32-bit load zero-extends
        store_val(F, r, RAX);
        return;
    }
    case OP_TYPE_LLVM_TRUNC: {
        int64_t cv;
        if (!F->fast_ra && is_const(ctx, op, &cv)) return;
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        int rb = int_bits(ctx, r);
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RAX);
        if (rb && rb < 32) {                           // mask low rb bits
            uint32_t mask = (rb >= 32) ? 0xffffffffu : ((1u << rb) - 1u);
            x64_emit1(F, OP_TYPE_X64_AND_EAX_IMM, (int64_t)mask);
        }
        store_val(F, r, RAX);
        return;
    }
    case OP_TYPE_LLVM_SEXT: {
        int64_t cv;
        if (!F->fast_ra && is_const(ctx, op, &cv)) return;
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle s = MLIR_GetOpOperand(ctx, op, 0);
        int sb = int_bits(ctx, s);
        load_val(F, s, RAX);
        int bits = (sb == 32) ? 32 : (sb == 16) ? 16 : 8;
        x64_emit1(F, OP_TYPE_X64_MOVSX, (int64_t)RAX | ((int64_t)RAX << 4) | ((int64_t)bits << 8));
        store_val(F, r, RAX);
        return;
    }
    case OP_TYPE_LLVM_INTTOPTR: case OP_TYPE_LLVM_PTRTOINT: case OP_TYPE_LLVM_BITCAST: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        if (F->has_gep_skip) {
            int32_t dmy = 0;
            if (sm_get_fast(&F->gep_skip, r, &dmy)) return;
        }
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RAX);
        store_val(F, r, RAX);
        return;
    }
    // memory
    case OP_TYPE_LLVM_LOAD: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle addr = MLIR_GetOpOperand(ctx, op, 0);
        int nb = type_bytes(ctx, r);
        int32_t disp = 0;
        if (F->has_gep_skip) {
            int32_t dmy = 0;
            int64_t tot_disp = 0;
            for (int hop = 0; hop < 4 && sm_get(&F->gep_skip, addr, &dmy); hop++) {
                MLIR_OpHandle gdef = MLIR_GetValueDefiningOp(ctx, addr);
                int64_t goff = 0;
                if (gdef == MLIR_INVALID_HANDLE || !x64_gep_const_offset(ctx, gdef, &goff)) break;
                tot_disp += goff;
                addr = MLIR_GetOpOperand(ctx, gdef, 0);
            }
            disp = (int32_t)tot_disp;
        }
        uint8_t xD;
        if (fp_bytes(ctx, r) && val_in_xmm(F, r, &xD)) {
            int is_ss = (nb == 4);
            int32_t aoff;
            if (alloca_slot(F, addr, &aoff)) {
                load_rbp_xmm(F, xD, aoff - disp, is_ss);
            } else {
                uint8_t ra = val_reg_or_load(F, addr, RCX, 1);
                if (disp == 0) load_mem_xmm(F, xD, ra, is_ss);
                else           load_mem_xmm_disp(F, xD, ra, is_ss, disp);
            }
            return;
        }
        uint8_t rD;
        bool has_rD = val_in_reg(F, r, &rD);
        uint8_t dst = has_rD ? rD : RAX;
        int32_t aoff;
        if (alloca_slot(F, addr, &aoff)) {
            load_rbp_sized(F, dst, aoff - disp, nb);
        } else {
            uint8_t ra = val_reg_or_load(F, addr, RCX, 1);
            if (disp == 0) load_mem(F, dst, ra, nb, false);
            else           load_mem_disp(F, dst, ra, nb, false, disp);
        }
        if (!has_rD) store_val_w(F, r, dst, nb > 4 ? 1 : 0);
        return;
    }
    case OP_TYPE_LLVM_STORE: {
        MLIR_ValueHandle val = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle addr = MLIR_GetOpOperand(ctx, op, 1);
        int nb = type_bytes(ctx, val);
        int32_t disp = 0;
        if (F->has_gep_skip) {
            int32_t dmy = 0;
            int64_t tot_disp = 0;
            for (int hop = 0; hop < 4 && sm_get(&F->gep_skip, addr, &dmy); hop++) {
                MLIR_OpHandle gdef = MLIR_GetValueDefiningOp(ctx, addr);
                int64_t goff = 0;
                if (gdef == MLIR_INVALID_HANDLE || !x64_gep_const_offset(ctx, gdef, &goff)) break;
                tot_disp += goff;
                addr = MLIR_GetOpOperand(ctx, gdef, 0);
            }
            disp = (int32_t)tot_disp;
        }
        uint8_t xS;
        if (fp_bytes(ctx, val) && val_in_xmm(F, val, &xS)) {
            int is_ss = (nb == 4);
            int32_t aoff;
            if (alloca_slot(F, addr, &aoff)) {
                store_rbp_xmm(F, aoff - disp, xS, is_ss);
            } else {
                uint8_t ra = val_reg_or_load(F, addr, RCX, 1);
                if (disp == 0) store_mem_xmm(F, ra, xS, is_ss);
                else           store_mem_xmm_disp(F, ra, xS, is_ss, disp);
            }
            return;
        }
        int32_t aoff;
        if (alloca_slot(F, addr, &aoff)) {
            uint8_t rv = val_reg_or_load(F, val, R11, nb > 4 ? 1 : 0);
            store_rbp_sized(F, aoff - disp, rv, nb);
        } else {
            int64_t c_imm = 0;
            bool is_imm_ok = false;
            if (g_x64_opt_level >= 1 && (nb == 1 || nb == 2 || nb == 4 || nb == 8) &&
                is_const(ctx, MLIR_GetValueDefiningOp(ctx, val), &c_imm)) {
                if (nb == 1 && c_imm >= -128 && c_imm <= 255) is_imm_ok = true;
                else if (nb == 2 && c_imm >= -32768 && c_imm <= 65535) is_imm_ok = true;
                else if ((nb == 4 || nb == 8) && c_imm >= -32768 && c_imm <= 32767) is_imm_ok = true;
            }
            if (is_imm_ok) {
                uint8_t ra = val_reg_or_load(F, addr, RCX, 1);
                uint64_t v = (uint64_t)ra | ((uint64_t)nb << 4) |
                             ((uint64_t)(uint16_t)(int16_t)c_imm << 8) |
                             ((uint64_t)(uint32_t)disp << 32);
                x64_emit1(F, OP_TYPE_X64_STORE_MEM_DISP_IMM, (int64_t)v);
            } else {
                uint8_t rv = val_reg_or_load(F, val, R11, nb > 4 ? 1 : 0);
                uint8_t ra = val_reg_or_load(F, addr, RCX, 1);
                if (disp == 0) store_mem(F, ra, rv, nb);
                else           store_mem_disp(F, ra, rv, nb, disp);
            }
        }
        return;
    }
    case OP_TYPE_LLVM_GEP: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        if (F->has_gep_skip) {
            int32_t dmy = 0;
            if (sm_get(&F->gep_skip, r, &dmy)) return;
        }
        int64_t const_off = 0;
        if (x64_gep_const_offset(ctx, op, &const_off)) {
            MLIR_ValueHandle base = MLIR_GetOpOperand(ctx, op, 0);
            uint8_t rD;
            bool has_rD = val_in_reg(F, r, &rD);
            uint8_t dst = has_rD ? rD : RAX;
            int32_t aoff;
            if (alloca_slot(F, base, &aoff)) {
                lea_rbp(F, dst, aoff - (int32_t)const_off);
            } else {
                uint8_t rb = val_reg_or_load(F, base, RAX, 1);
                if (const_off == 0) {
                    if (dst != rb) mov_rr(F, dst, rb, 1);
                } else {
                    x64_emit1(F, OP_TYPE_X64_LEA_MEM_DISP,
                              (int64_t)dst | ((int64_t)rb << 4) | ((int64_t)(uint32_t)(int32_t)const_off << 32));
                }
            }
            if (!has_rD) store_val_w(F, r, dst, 1);
            return;
        }
        MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
        MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, op, MLIR_KEY_RAW_CONSTANT_INDICES);
        if (!eta || !ria) { fail(F, "getelementptr missing elem_type/indices", (string){0}); return; }
        MLIR_TypeHandle elem_ty = MLIR_GetAttributeTypeValue(ctx, eta);
        int32_t cidx[64];
        size_t n_idx = MLIR_GetAttributeDenseI32(ctx, ria, cidx, 64);
        if (n_idx > 64) n_idx = 64;
        if (n_idx == 0) { fail(F, "getelementptr with no indices", (string){0}); return; }
        MLIR_ValueHandle base = MLIR_GetOpOperand(ctx, op, 0);
        int32_t aoff;
        // Fast path: single dynamic index with any constant stride >= 1 (plus optional
        // constant struct-field / array offsets folded into 32-bit disp) and non-alloca base
        // -> 3-operand LEA_SIB (avoids `mov base, %rax; ...; add %rcx, %rax; add $disp, %rax; mov %rax, dst`
        // and enables `LEA_SIB + LOAD/STORE_MEM -> LOAD/STORE_MEM_SIB` fusion).
        {
            int dyn_pos = -1;
            unsigned dyn_stride = 0;
            int64_t const_disp = 0;
            bool simple_sib = !alloca_slot(F, base, &aoff);
            MLIR_TypeHandle ct = elem_ty;
            for (size_t i = 0; i < n_idx && simple_sib; i++) {
                int32_t ci = cidx[i];
                bool is_dyn = (ci == (int32_t)0x80000000);
                unsigned st = 0;
                if (i == 0) {
                    if (ci == 0) continue;
                    st = x64_type_size(ctx, elem_ty);
                    if (st == 0) { simple_sib = false; break; }
                    if (!is_dyn) { const_disp += (int64_t)ci * (int64_t)st; continue; }
                } else if (MLIR_GetTypeKind(ctx, ct) == MLIR_TYPE_KIND_LLVM_STRUCT) {
                    if (is_dyn) { simple_sib = false; break; }
                    MLIR_TypeHandle next_ty = MLIR_INVALID_HANDLE;
                    unsigned foff = x64_struct_field_info(ctx, ct, (size_t)ci, &next_ty);
                    ct = next_ty;
                    const_disp += (int64_t)foff;
                    continue;
                } else if (MLIR_GetTypeKind(ctx, ct) == MLIR_TYPE_KIND_LLVM_ARRAY) {
                    MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, ct);
                    ct = et;
                    if (ci == 0) continue;
                    st = x64_type_size(ctx, et);
                    if (st == 0) { simple_sib = false; break; }
                    if (!is_dyn) { const_disp += (int64_t)ci * (int64_t)st; continue; }
                } else {
                    simple_sib = false; break;
                }
                if (dyn_pos >= 0) { simple_sib = false; break; }
                dyn_pos = (int)i;
                dyn_stride = st;
            }
            if (simple_sib && dyn_pos >= 0 &&
                const_disp >= -2147483648ll && const_disp <= 2147483647ll &&
                MLIR_GetOpNumOperands(ctx, op) >= 2) {
                MLIR_ValueHandle idx_v = MLIR_GetOpOperand(ctx, op, 1);
                int ib = int_bits(ctx, idx_v);
                uint8_t rD;
                bool has_rD = val_in_reg(F, r, &rD);
                uint8_t dst = has_rD ? rD : RAX;
                uint8_t rb = val_reg_or_load(F, base, RAX, 1);
                uint64_t disp_hi = ((uint64_t)(uint32_t)(int32_t)const_disp) << 32;
                // Bitfield-scaled GEP index (e.g. Lua `base + GETARG_A(i)` with stride 16):
                // `and(lshr(x, s1), mask) * (1 << sh)` -> `(x >> (s1 - sh)) & (mask << sh)` + LEA_SIB.
                if (ib == 32 && dyn_stride > 1 && (dyn_stride & (dyn_stride - 1)) == 0) {
                    int sh = 0;
                    unsigned u = dyn_stride;
                    while ((u >>= 1) != 0) sh++;
                    MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, idx_v);
                    int64_t mask = 0, s1 = 0;
                    if (id != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, id) == OP_TYPE_LLVM_AND &&
                        is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 1)), &mask) &&
                        mask >= 0 && ((uint64_t)mask << sh) <= 0x7fffffffll) {
                        MLIR_ValueHandle lhs = MLIR_GetOpOperand(ctx, id, 0);
                        MLIR_OpHandle ld = MLIR_GetValueDefiningOp(ctx, lhs);
                        if (ld != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, ld) == OP_TYPE_LLVM_LSHR &&
                            is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, ld, 1)), &s1) &&
                            s1 >= sh && s1 < 32) {
                            MLIR_ValueHandle xv = MLIR_GetOpOperand(ctx, ld, 0);
                            if (x64_val_unclobbered_since(F, xv, ld, op)) {
                                load_val_w(F, xv, RCX, 0);
                                if (s1 > sh)
                                    x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                                              (int64_t)RCX | (5ll << 4) | (0ll << 8) | ((int64_t)(s1 - sh) << 12));
                                alu_ri(F, 4 /*and*/, RCX, (int32_t)((uint32_t)mask << sh), 0);
                                x64_emit1(F, OP_TYPE_X64_LEA_SIB,
                                          (int64_t)((uint64_t)dst | ((uint64_t)rb << 4) | ((uint64_t)RCX << 8) | disp_hi));
                                if (!has_rD) store_val_w(F, r, dst, 1);
                                return;
                            }
                        }
                    }
                }
                int sc = (dyn_stride == 1) ? 0 : (dyn_stride == 2) ? 1 :
                         (dyn_stride == 4) ? 2 : (dyn_stride == 8) ? 3 : -1;
                uint8_t ri = RCX;
                bool use_reg_idx = (sc >= 0) && (ib == 0 || ib > 32) &&
                                   val_in_reg(F, idx_v, &ri) && ri != RSP;
                if (!use_reg_idx) {
                    ri = RCX;
                    load_val_w(F, idx_v, RCX, (ib == 0 || ib > 32) ? 1 : 0);
                    if (ib == 32 || ib == 16 || (ib && ib < 16)) {
                        bool known_nonneg_i32 = false;
                        if (ib == 32) {
                            MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, idx_v);
                            if (id != MLIR_INVALID_HANDLE) {
                                MLIR_OpType idt = MLIR_GetOpType(ctx, id);
                                int64_t c = 0;
                                if (idt == OP_TYPE_LLVM_AND &&
                                    is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 1)), &c) &&
                                    c >= 0 && c <= 0x7fffffffll) {
                                    known_nonneg_i32 = true;
                                } else if (idt == OP_TYPE_LLVM_LSHR &&
                                           is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 1)), &c) &&
                                           c >= 1 && c < 32) {
                                    known_nonneg_i32 = true;
                                } else if (idt == OP_TYPE_LLVM_ZEXT &&
                                           int_bits(ctx, MLIR_GetOpOperand(ctx, id, 0)) < 32) {
                                    known_nonneg_i32 = true;
                                }
                            }
                        }
                        if (!known_nonneg_i32) {
                            int bits = (ib == 32) ? 32 : (ib == 16) ? 16 : 8;
                            x64_emit1(F, OP_TYPE_X64_MOVSX, (int64_t)RCX | ((int64_t)RCX << 4) | ((int64_t)bits << 8));
                        }
                    }
                    if (sc < 0) {
                        if (dyn_stride == 24) {
                            // rcx = rcx * 3; lea disp(rb, rcx, 8), dst (2-cycle LEA instead of 3-cycle imul)
                            x64_emit1(F, OP_TYPE_X64_LEA_SIB,
                                      (int64_t)RCX | ((int64_t)RCX << 4) | ((int64_t)RCX << 8) | (1ll << 12));
                            sc = 3;
                        } else if ((dyn_stride & (dyn_stride - 1)) == 0) {
                            int sh = 0;
                            unsigned u = dyn_stride;
                            while ((u >>= 1) != 0) sh++;
                            x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                                      (int64_t)RCX | (4ll << 4) | (1ll << 8) | ((int64_t)sh << 12));
                            sc = 0;
                        } else {
                            imul_ri(F, RCX, RCX, (int32_t)dyn_stride, 1);
                            sc = 0;
                        }
                    }
                }
                x64_emit1(F, OP_TYPE_X64_LEA_SIB,
                          (int64_t)((uint64_t)dst | ((uint64_t)rb << 4) | ((uint64_t)ri << 8) | ((uint64_t)sc << 12) | disp_hi));
                if (!has_rD) store_val_w(F, r, dst, 1);
                return;
            }
        }
        if (alloca_slot(F, base, &aoff)) lea_rbp(F, RAX, aoff);
        else                             load_val_w(F, base, RAX, 1);  // running address (ptr = 64-bit)
        size_t op_idx = 1;                                 // next dynamic operand
        MLIR_TypeHandle cur_ty = elem_ty;
        for (size_t i = 0; i < n_idx; i++) {
            int32_t ci = cidx[i];
            bool is_dyn = (ci == (int32_t)0x80000000);
            unsigned stride;
            if (i == 0) {                                  // index over `elem_type`
                if (ci == 0) continue;                     // 0 * stride == 0 (skip x64_type_size!)
                stride = x64_type_size(ctx, elem_ty);
            } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_STRUCT) {    // struct field: constant offset
                if (is_dyn) { fail(F, "dynamic struct index in gep", (string){0}); return; }
                MLIR_TypeHandle next_ty = MLIR_INVALID_HANDLE;
                unsigned foff = x64_struct_field_info(ctx, cur_ty, (size_t)ci, &next_ty);
                cur_ty = next_ty;
                add_const_off(F, RAX, (int64_t)foff);
                continue;
            } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_ARRAY) {     // array element stride
                MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, cur_ty);
                cur_ty = et;
                if (ci == 0) continue;
                stride = x64_type_size(ctx, et);
            } else {
                fail(F, "gep into non-aggregate type", (string){0}); return;
            }
            if (stride == 0) continue;
            if (is_dyn) {
                if (op_idx >= MLIR_GetOpNumOperands(ctx, op)) { fail(F, "gep dynamic index operand missing", (string){0}); return; }
                MLIR_ValueHandle idx_v = MLIR_GetOpOperand(ctx, op, op_idx++);
                int ib = int_bits(ctx, idx_v);
                // Fast path for bitfield-scaled GEP index (e.g. Lua `base + GETARG_A(i)`):
                // `and(lshr(x, s1), mask) * (1 << sh)` -> `(x >> (s1 - sh)) & (mask << sh)`.
                if (ib == 32 && stride > 1 && (stride & (stride - 1)) == 0) {
                    int sh = 0;
                    unsigned u = stride;
                    while ((u >>= 1) != 0) sh++;
                    MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, idx_v);
                    int64_t mask = 0, s1 = 0;
                    if (id != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, id) == OP_TYPE_LLVM_AND &&
                        is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 1)), &mask) &&
                        mask >= 0 && ((uint64_t)mask << sh) <= 0x7fffffffll) {
                        MLIR_ValueHandle lhs = MLIR_GetOpOperand(ctx, id, 0);
                        MLIR_OpHandle ld = MLIR_GetValueDefiningOp(ctx, lhs);
                        if (ld != MLIR_INVALID_HANDLE && MLIR_GetOpType(ctx, ld) == OP_TYPE_LLVM_LSHR &&
                            is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, ld, 1)), &s1) &&
                            s1 >= sh && s1 < 32) {
                            MLIR_ValueHandle xv = MLIR_GetOpOperand(ctx, ld, 0);
                            if (x64_val_unclobbered_since(F, xv, ld, op)) {
                                load_val_w(F, xv, RCX, 0);
                                if (s1 > sh)
                                    x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                                              (int64_t)RCX | (5ll << 4) | (0ll << 8) | ((int64_t)(s1 - sh) << 12));
                                alu_ri(F, 4 /*and*/, RCX, (int32_t)((uint32_t)mask << sh), 0);
                                alu_rr(F, 0x01, RAX, RCX, 1);
                                continue;
                            }
                        }
                    }
                }
                load_val_w(F, idx_v, RCX, (ib == 0 || ib > 32) ? 1 : 0);
                // GEP indices are signed and sign-extend to the pointer width.
                // load_val zero-extends a 32-bit index, so a negative index
                // (e.g. `p - 1`) would scale as 0xFFFFFFFF*stride; sign-extend
                // narrow indices first.
                if (ib == 32 || ib == 16 || (ib && ib < 16)) {
                    bool known_nonneg_i32 = false;
                    if (ib == 32) {
                        MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, idx_v);
                        if (id != MLIR_INVALID_HANDLE) {
                            MLIR_OpType idt = MLIR_GetOpType(ctx, id);
                            int64_t c = 0;
                            if (idt == OP_TYPE_LLVM_AND &&
                                is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 1)), &c) &&
                                c >= 0 && c <= 0x7fffffffll) {
                                known_nonneg_i32 = true;
                            } else if (idt == OP_TYPE_LLVM_LSHR &&
                                       is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, id, 1)), &c) &&
                                       c >= 1 && c < 32) {
                                known_nonneg_i32 = true;
                            } else if (idt == OP_TYPE_LLVM_ZEXT &&
                                       int_bits(ctx, MLIR_GetOpOperand(ctx, id, 0)) < 32) {
                                known_nonneg_i32 = true;
                            }
                        }
                    }
                    if (!known_nonneg_i32) {
                        int bits = (ib == 32) ? 32 : (ib == 16) ? 16 : 8;
                        x64_emit1(F, OP_TYPE_X64_MOVSX, (int64_t)RCX | ((int64_t)RCX << 4) | ((int64_t)bits << 8));
                    }
                }
                if (stride > 1 && (stride & (stride - 1)) == 0) {
                    int sh = 0;
                    unsigned u = stride;
                    while ((u >>= 1) != 0) sh++;
                    x64_emit1(F, OP_TYPE_X64_SHIFT_IMM,
                              (int64_t)RCX | (4ll << 4) | (1ll << 8) | ((int64_t)sh << 12));
                } else if (stride != 1) {
                    imul_ri(F, RCX, RCX, (int32_t)stride, 1);  // rcx *= stride
                }
                alu_rr(F, 0x01, RAX, RCX, 1);              // add rax, rcx
            } else if (ci != 0) {
                add_const_off(F, RAX, (int64_t)ci * (int64_t)stride);
            }
        }
        store_val_w(F, r, RAX, 1);
        return;
    }
    case OP_TYPE_LLVM_ALLOCA: {
        // Under global regalloc (!fast_ra), alloca is rematerialized on demand
        // via lea_rbp in load_val_w (and bypassed completely by alloca_slot).
        if (!F->fast_ra) return;
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        int32_t region;
        if (!vmap_get(&F->slots, x64_region_key(op), &region)) {
            fail(F, "alloca region missing", (string){0}); return;
        }
        lea_rbp(F, RAX, region);
        store_val_w(F, r, RAX, 1);
        return;
    }
    // calls
    case OP_TYPE_LLVM_CALL: case OP_TYPE_FUNC_CALL: {
        int32_t cs_mask = 0;
        if (F->has_call_save) sm_get(&F->call_save_mask, (MLIR_ValueHandle)op, &cs_mask);
        if (cs_mask) {
            for (int pk = 0; pk < F->call_save_ncaller; pk++)
                if (cs_mask & (1 << pk)) store_rbp(F, F->call_save_off[pk], F->call_save_reg[pk], 1);
        }
        #define X64_RESTORE_CALL_SAVES() do { \
            if (cs_mask) { \
                for (int _pk = 0; _pk < F->call_save_ncaller; _pk++) \
                    if (cs_mask & (1 << _pk)) load_rbp(F, F->call_save_reg[_pk], F->call_save_off[_pk], 1); \
            } \
        } while (0)
        string callee = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE));
        if (!callee.size) callee = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
        bool is_indirect = (callee.size == 0);
        if (!is_indirect) {
            size_t no = MLIR_GetOpNumOperands(ctx, op);
            // __builtin_syscall6(num, a1..a6) -> @__tinyc_syscall6 (7 args). The
            // SysV C ABI passes 6 args in registers and the 7th (a6) on the stack;
            // the synthesised thunk reads it from [rsp+8] and traps via `syscall`.
            bool is_sc6 = str_eqz(callee, "__tinyc_syscall6");
            if (is_sc6) {
                if (no != 7) { fail(F, "__tinyc_syscall6 expects 7 args", callee); return; }
                load_val(F, MLIR_GetOpOperand(ctx, op, 6), RAX);
                x64_emit1(F, OP_TYPE_X64_PUSH_R, RAX);       // push rax (a6)
                emit_parallel_arg_moves(F, op, 0, 6);
                emit_direct_call(F, callee, refs);
                x64_emit1(F, OP_TYPE_X64_ADD_RSP, 8);        // add rsp, 8
                X64_RESTORE_CALL_SAVES();
                if (MLIR_GetOpNumResults(ctx, op) == 1)
                    store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                return;
            }
            // Inline memcpy/base_memcpy and memset/base_memset at -O2.
            // Small constant sizes (<= 64 bytes) emit unrolled 8/4/2/1-byte moves
            // (avoiding the ~25-cycle `rep movsb`/`rep stosb` microcode startup);
            // larger or dynamic sizes use `rep movsb` / `rep stosb`.
            if (g_x64_opt_level >= 2 && !F->wasm_lifted && no == 3) {
                if (str_eqz(callee, "memcpy") || str_eqz(callee, "base_memcpy")) {
                    int64_t n_imm = -1;
                    if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 2)), &n_imm) &&
                        n_imm >= 0 && n_imm <= 64) {
                        emit_parallel_arg_moves(F, op, 0, 2);    // RDI=dst, RSI=src
                        int32_t off = 0;
                        int64_t rem = n_imm;
                        while (rem >= 8) {
                            load_mem_disp(F, R11, RSI, 8, false, off);
                            store_mem_disp(F, RDI, R11, 8, off);
                            off += 8; rem -= 8;
                        }
                        if (rem >= 4) {
                            load_mem_disp(F, R11, RSI, 4, false, off);
                            store_mem_disp(F, RDI, R11, 4, off);
                            off += 4; rem -= 4;
                        }
                        if (rem >= 2) {
                            load_mem_disp(F, R11, RSI, 2, false, off);
                            store_mem_disp(F, RDI, R11, 2, off);
                            off += 2; rem -= 2;
                        }
                        if (rem >= 1) {
                            load_mem_disp(F, R11, RSI, 1, false, off);
                            store_mem_disp(F, RDI, R11, 1, off);
                        }
                        if (MLIR_GetOpNumResults(ctx, op) == 1) mov_rr(F, RAX, RDI, 1);
                        X64_RESTORE_CALL_SAVES();
                        if (MLIR_GetOpNumResults(ctx, op) == 1)
                            store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                        return;
                    }
                    emit_parallel_arg_moves(F, op, 0, 3);    // RDI=dst, RSI=src, RDX=n
                    mov_rr(F, RAX, RDI, 1);                  // return original dst
                    mov_rr(F, RCX, RDX, 1);                  // count = n
                    int lbl_rep = F->x64_next_label++;
                    int lbl_lt8 = F->x64_next_label++;
                    int lbl_lt4 = F->x64_next_label++;
                    int lbl_dn  = F->x64_next_label++;
                    alu_ri(F, 7 /*cmp*/, RCX, 16, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_A | ((int64_t)lbl_rep << 32));
                    alu_ri(F, 7 /*cmp*/, RCX, 8, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)lbl_lt8 << 32));
                    // 8..16 bytes: two overlapping 8-byte loads+stores (avoids ~25-cycle rep movsb startup)
                    load_mem(F, R11, RSI, 8, false);
                    alu_rr(F, 0x01 /*add*/, RSI, RCX, 1);
                    load_mem_disp(F, RDX, RSI, 8, false, -8);
                    store_mem(F, RDI, R11, 8);
                    alu_rr(F, 0x01 /*add*/, RDI, RCX, 1);
                    store_mem_disp(F, RDI, RDX, 8, -8);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lt8);
                    alu_ri(F, 7 /*cmp*/, RCX, 4, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)lbl_lt4 << 32));
                    // 4..7 bytes: two overlapping 4-byte loads+stores
                    load_mem(F, R11, RSI, 4, false);
                    alu_rr(F, 0x01 /*add*/, RSI, RCX, 1);
                    load_mem_disp(F, RDX, RSI, 4, false, -4);
                    store_mem(F, RDI, R11, 4);
                    alu_rr(F, 0x01 /*add*/, RDI, RCX, 1);
                    store_mem_disp(F, RDI, RDX, 4, -4);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lt4);
                    alu_rr(F, 0x85 /*test*/, RCX, RCX, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_dn << 32));
                    // 1..3 bytes
                    load_mem(F, R11, RSI, 1, false);
                    store_mem(F, RDI, R11, 1);
                    alu_ri(F, 7 /*cmp*/, RCX, 1, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_dn << 32));
                    load_mem_disp(F, R11, RSI, 1, false, 1);
                    store_mem_disp(F, RDI, R11, 1, 1);
                    alu_ri(F, 7 /*cmp*/, RCX, 2, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_dn << 32));
                    load_mem_disp(F, R11, RSI, 1, false, 2);
                    store_mem_disp(F, RDI, R11, 1, 2);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_rep);
                    x64_emit0(F, OP_TYPE_X64_REP_MOVSB);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_dn);
                    X64_RESTORE_CALL_SAVES();
                    if (MLIR_GetOpNumResults(ctx, op) == 1)
                        store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                    return;
                }
                if (str_eqz(callee, "memmove") || str_eqz(callee, "base_memmove")) {
                    emit_parallel_arg_moves(F, op, 0, 3);    // RDI=dst, RSI=src, RDX=n
                    mov_rr(F, RAX, RDI, 1);                  // return original dst
                    mov_rr(F, RCX, RDX, 1);                  // count = n
                    int lbl_gt16   = F->x64_next_label++;
                    int lbl_lt8    = F->x64_next_label++;
                    int lbl_lt4    = F->x64_next_label++;
                    int lbl_lt2    = F->x64_next_label++;
                    int lbl_fwd    = F->x64_next_label++;
                    int lbl_bwd_lp = F->x64_next_label++;
                    int lbl_dn     = F->x64_next_label++;
                    alu_ri(F, 7 /*cmp*/, RCX, 16, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_A | ((int64_t)lbl_gt16 << 32));
                    alu_ri(F, 7 /*cmp*/, RCX, 8, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)lbl_lt8 << 32));
                    // 8..16 bytes: load both ends before storing (100% overlap-safe)
                    load_mem(F, R11, RSI, 8, false);
                    alu_rr(F, 0x01 /*add*/, RSI, RCX, 1);
                    load_mem_disp(F, RDX, RSI, 8, false, -8);
                    store_mem(F, RDI, R11, 8);
                    alu_rr(F, 0x01 /*add*/, RDI, RCX, 1);
                    store_mem_disp(F, RDI, RDX, 8, -8);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lt8);
                    alu_ri(F, 7 /*cmp*/, RCX, 4, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)lbl_lt4 << 32));
                    // 4..7 bytes: load both ends before storing
                    load_mem(F, R11, RSI, 4, false);
                    alu_rr(F, 0x01 /*add*/, RSI, RCX, 1);
                    load_mem_disp(F, RDX, RSI, 4, false, -4);
                    store_mem(F, RDI, R11, 4);
                    alu_rr(F, 0x01 /*add*/, RDI, RCX, 1);
                    store_mem_disp(F, RDI, RDX, 4, -4);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lt4);
                    alu_ri(F, 7 /*cmp*/, RCX, 2, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)lbl_lt2 << 32));
                    // 2..3 bytes: load both ends before storing
                    load_mem(F, R11, RSI, 2, false);
                    alu_rr(F, 0x01 /*add*/, RSI, RCX, 1);
                    load_mem_disp(F, RDX, RSI, 2, false, -2);
                    store_mem(F, RDI, R11, 2);
                    alu_rr(F, 0x01 /*add*/, RDI, RCX, 1);
                    store_mem_disp(F, RDI, RDX, 2, -2);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lt2);
                    alu_rr(F, 0x85 /*test*/, RCX, RCX, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_dn << 32));
                    load_mem(F, R11, RSI, 1, false);
                    store_mem(F, RDI, R11, 1);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    // > 16 bytes: if (uint64_t)(dst - src) >= n -> forward rep movsb; else 8B backward loop
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_gt16);
                    mov_rr(F, R11, RDI, 1);
                    alu_rr(F, 0x29 /*sub*/, R11, RSI, 1);
                    alu_rr(F, 0x39 /*cmp*/, R11, RCX, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_AE | ((int64_t)lbl_fwd << 32));
                    // Backward overlap (dst > src && dst - src < n): save src[0..7], copy 8B backwards, store src[0..7]
                    load_mem(F, RDX, RSI, 8, false);
                    alu_rr(F, 0x01 /*add*/, RSI, RCX, 1);
                    alu_rr(F, 0x01 /*add*/, RDI, RCX, 1);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_bwd_lp);
                    alu_ri(F, 5 /*sub*/, RSI, 8, 1);
                    alu_ri(F, 5 /*sub*/, RDI, 8, 1);
                    load_mem(F, R11, RSI, 8, false);
                    store_mem(F, RDI, R11, 8);
                    alu_ri(F, 5 /*sub*/, RCX, 8, 1);
                    alu_ri(F, 7 /*cmp*/, RCX, 8, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_A | ((int64_t)lbl_bwd_lp << 32));
                    store_mem(F, RAX, RDX, 8);
                    x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_dn);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_fwd);
                    x64_emit0(F, OP_TYPE_X64_REP_MOVSB);
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_dn);
                    X64_RESTORE_CALL_SAVES();
                    if (MLIR_GetOpNumResults(ctx, op) == 1)
                        store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                    return;
                }
                if (str_eqz(callee, "memset") || str_eqz(callee, "base_memset")) {
                    int64_t c_imm = -1, n_imm = -1;
                    if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 1)), &c_imm) &&
                        c_imm == 0 &&
                        is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 2)), &n_imm) &&
                        n_imm >= 0 && n_imm <= 64) {
                        emit_parallel_arg_moves(F, op, 0, 1);    // RDI=dst
                        if (n_imm > 0) mov_ri(F, R11, 0, 0);
                        int32_t off = 0;
                        int64_t rem = n_imm;
                        while (rem >= 8) { store_mem_disp(F, RDI, R11, 8, off); off += 8; rem -= 8; }
                        if (rem >= 4)    { store_mem_disp(F, RDI, R11, 4, off); off += 4; rem -= 4; }
                        if (rem >= 2)    { store_mem_disp(F, RDI, R11, 2, off); off += 2; rem -= 2; }
                        if (rem >= 1)    { store_mem_disp(F, RDI, R11, 1, off); }
                        if (MLIR_GetOpNumResults(ctx, op) == 1) mov_rr(F, RAX, RDI, 1);
                        X64_RESTORE_CALL_SAVES();
                        if (MLIR_GetOpNumResults(ctx, op) == 1)
                            store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                        return;
                    }
                    emit_parallel_arg_moves(F, op, 0, 3);    // RDI=dst, RSI=c, RDX=n
                    mov_rr(F, R11, RDI, 1);                  // save original dst
                    mov_rr(F, RAX, RSI, 0);                  // fill byte in AL
                    mov_rr(F, RCX, RDX, 1);                  // count = n
                    x64_emit0(F, OP_TYPE_X64_REP_STOSB);
                    mov_rr(F, RAX, R11, 1);                  // return original dst
                    X64_RESTORE_CALL_SAVES();
                    if (MLIR_GetOpNumResults(ctx, op) == 1)
                        store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                    return;
                }
                if (str_eqz(callee, "memcmp") || str_eqz(callee, "base_memcmp")) {
                    emit_parallel_arg_moves(F, op, 0, 3);    // RDI=a, RSI=b, RDX=n
                    mov_ri(F, RAX, 0, 0);
                    mov_rr(F, RCX, RDX, 1);
                    int lbl_qw   = F->x64_next_label++;
                    int lbl_byte = F->x64_next_label++;
                    int lbl_blp  = F->x64_next_label++;
                    int lbl_done = F->x64_next_label++;
                    alu_ri(F, 7 /*cmp*/, RCX, 8, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)lbl_byte << 32));
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_qw);
                    load_mem(F, R11, RDI, 8, false);
                    load_mem(F, RDX, RSI, 8, false);
                    alu_rr(F, 0x39 /*cmp*/, R11, RDX, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)lbl_blp << 32));
                    alu_ri(F, 0 /*add*/, RDI, 8, 1);
                    alu_ri(F, 0 /*add*/, RSI, 8, 1);
                    alu_ri(F, 5 /*sub*/, RCX, 8, 1);
                    alu_ri(F, 7 /*cmp*/, RCX, 8, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_AE | ((int64_t)lbl_qw << 32));
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_byte);
                    alu_rr(F, 0x85 /*test*/, RCX, RCX, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_done << 32));
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_blp);
                    load_mem(F, RAX, RDI, 1, false);
                    load_mem(F, R11, RSI, 1, false);
                    alu_rr(F, 0x29 /*sub*/, RAX, R11, 0);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)lbl_done << 32));
                    alu_ri(F, 0 /*add*/, RDI, 1, 1);
                    alu_ri(F, 0 /*add*/, RSI, 1, 1);
                    alu_ri(F, 5 /*sub*/, RCX, 1, 1);
                    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)lbl_blp << 32));
                    x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_done);
                    X64_RESTORE_CALL_SAVES();
                    if (MLIR_GetOpNumResults(ctx, op) == 1)
                        store_val_w(F, MLIR_GetOpResult(ctx, op, 0), RAX, 0);
                    return;
                }
            }
            if (g_x64_opt_level >= 2 && !F->wasm_lifted && no == 2 &&
                (str_eqz(callee, "strcmp") || str_eqz(callee, "base_strcmp"))) {
                emit_parallel_arg_moves(F, op, 0, 2);        // RDI=s1, RSI=s2
                int lbl_lp = F->x64_next_label++;
                int lbl_dn = F->x64_next_label++;
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lp);
                load_mem(F, RAX, RDI, 1, false);
                load_mem(F, RCX, RSI, 1, false);
                alu_rr(F, 0x39, RAX, RCX, 0);                // cmp eax, ecx
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)lbl_dn << 32));
                alu_rr(F, 0x85, RAX, RAX, 0);                // test eax, eax
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_dn << 32));
                alu_ri(F, 0, RDI, 1, 1);
                alu_ri(F, 0, RSI, 1, 1);
                x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_lp);
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_dn);
                alu_rr(F, 0x29, RAX, RCX, 0);                // sub eax, ecx
                X64_RESTORE_CALL_SAVES();
                if (MLIR_GetOpNumResults(ctx, op) == 1)
                    store_val_w(F, MLIR_GetOpResult(ctx, op, 0), RAX, 0);
                return;
            }
            if (g_x64_opt_level >= 2 && !F->wasm_lifted && no == 1 &&
                (str_eqz(callee, "strlen") || str_eqz(callee, "base_strlen"))) {
                emit_parallel_arg_moves(F, op, 0, 1);        // RDI=s
                mov_rr(F, RAX, RDI, 1);
                int lbl_lp = F->x64_next_label++;
                int lbl_d1 = F->x64_next_label++;
                int lbl_d2 = F->x64_next_label++;
                int lbl_d3 = F->x64_next_label++;
                int lbl_dn = F->x64_next_label++;
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_lp);
                x64_emit1(F, OP_TYPE_X64_CMP_MEM_DISP_IMM, (int64_t)RAX | (1ll << 4) | (0ll << 8));
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_dn << 32));
                x64_emit1(F, OP_TYPE_X64_CMP_MEM_DISP_IMM, (int64_t)RAX | (1ll << 4) | (0ll << 8) | (1ll << 32));
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_d1 << 32));
                x64_emit1(F, OP_TYPE_X64_CMP_MEM_DISP_IMM, (int64_t)RAX | (1ll << 4) | (0ll << 8) | (2ll << 32));
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_d2 << 32));
                x64_emit1(F, OP_TYPE_X64_CMP_MEM_DISP_IMM, (int64_t)RAX | (1ll << 4) | (0ll << 8) | (3ll << 32));
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)lbl_d3 << 32));
                alu_ri(F, 0 /*add*/, RAX, 4, 1);
                x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)lbl_lp);
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_d3);
                alu_ri(F, 0 /*add*/, RAX, 1, 1);
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_d2);
                alu_ri(F, 0 /*add*/, RAX, 1, 1);
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_d1);
                alu_ri(F, 0 /*add*/, RAX, 1, 1);
                x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)lbl_dn);
                alu_rr(F, 0x29 /*sub*/, RAX, RDI, 1);
                X64_RESTORE_CALL_SAVES();
                if (MLIR_GetOpNumResults(ctx, op) == 1)
                    store_val(F, MLIR_GetOpResult(ctx, op, 0), RAX);
                return;
            }
        }
        size_t arg_base = is_indirect ? 1 : 0;
        if (is_indirect)
            load_val(F, MLIR_GetOpOperand(ctx, op, 0), R11);
        size_t nstack = 0, pad = 0;
        emit_sysv_call_args(F, op, arg_base, &nstack, &pad);
        if (is_indirect) {
            x64_emit1(F, OP_TYPE_X64_CALL_REG, R11);         // call *r11
        } else {
            emit_direct_call(F, callee, refs);
        }
        if (nstack) {
            uint32_t cleanup = (uint32_t)((nstack + pad) * 8);   // pop stack args + pad
            x64_emit1(F, OP_TYPE_X64_ADD_RSP, (int64_t)cleanup);
            F->rsp_delta = 0;
        }
        X64_RESTORE_CALL_SAVES();
        #undef X64_RESTORE_CALL_SAVES
        if (MLIR_GetOpNumResults(ctx, op) == 1) {
            MLIR_ValueHandle cres = MLIR_GetOpResult(ctx, op, 0);
            int cr; int32_t cs;
            x64_val_home(F, cres, false, &cr, &cs);
            if (F->fast_ra || cr >= 0 || cs != 0)
                store_val(F, cres, RAX);
        }
        return;
    }
    // variadics: va_list is a single `char*` cursor over the on-stack variadic
    // args (matching the tinyc_va_arg_* runtime helpers). va_start writes the
    // address of the first variadic arg; va_arg is lowered to helper calls by
    // the front end, so nothing is needed here for it.
    case OP_TYPE_LLVM_INTR_VASTART: {
        // First variadic arg sits just past the saved rbp + return address and
        // any fixed params that spilled to the stack: [rbp + 16 + max(0,
        // n_fixed-6)*8]. Store that address into the va_list slot (operand 0).
        int32_t disp = 16 + (F->n_fixed > 6 ? (int32_t)(F->n_fixed - 6) * 8 : 0);
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RCX);              // va_list address
        lea_rbp(F, RAX, -disp);                                       // lea rax, [rbp + disp]
        store_mem(F, RCX, RAX, 8);                                    // *va_list = cursor
        return;
    }
    case OP_TYPE_LLVM_INTR_VAEND: return;                  // stack cursor: no teardown
    case OP_TYPE_LLVM_INTR_VACOPY: {
        load_val(F, MLIR_GetOpOperand(ctx, op, 1), RCX);              // src va_list address
        load_mem(F, RAX, RCX, 8, false);                        // rax = *src
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RCX);              // dst va_list address
        store_mem(F, RCX, RAX, 8);                               // *dst = *src
        return;
    }

    case OP_TYPE_LLVM_INTR_WASM_MEMORY_SIZE: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        uint32_t off;
        if (!gmap_get(F->gm, str_lit("__wasm_mem_pages"), &off)) {
            mov_ri(F, RAX, 0, 0);
            store_val(F, r, RAX);
            return;
        }
        lea_rip_data(F, RAX, off);
        load_mem(F, RAX, RAX, 4, false);
        store_val(F, r, RAX);
        return;
    }
    case OP_TYPE_LLVM_INTR_WASM_MEMORY_GROW: {
        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
        uint32_t off;
        if (!gmap_get(F->gm, str_lit("__wasm_mem_pages"), &off)) {
            mov_ri(F, RAX, 0, 0);
            store_val(F, r, RAX);
            return;
        }
        load_val(F, MLIR_GetOpOperand(ctx, op, 0), RCX);               // delta
        lea_rip_data(F, R11, off);
        load_mem(F, R11, R11, 4, false);                        // r11 = old
        mov_rr(F, RDX, R11, 0);                                  // rdx = old
        alu_rr(F, 0x01, RDX, RCX, 0);                            // rdx = old+delta
        mov_ri(F, RCX, 65536, 0);
        alu_rr(F, 0x39, RDX, RCX, 0);                            // cmp new, cap
        cmovcc(F, RDX, R11, CC_A, 0);                              // rdx = ok? new : old
        lea_rip_data(F, RAX, off);
        store_mem(F, RAX, RDX, 4);
        mov_ri(F, RAX, -1, 0);
        cmovcc(F, RAX, R11, CC_BE, 0);                           // rax = ok? old : -1
        store_val(F, r, RAX);
        return;
    }
    default: break;
    }

    // floating-point arithmetic / conversion / comparison (issue #212 Option A)
    if (lower_fp_op(F, op, ty)) return;

    fail(F, "unsupported op", MLIR_GetOpTypeName(F->ctx, ty));
}

// emit a terminator (also collects callee refs via lower_op for calls? no -
// terminators here are br/cond_br/return/unreachable only)
static bool x64_edge_needs_copy(FnCtx *F, MLIR_OpHandle op, size_t si, MLIR_BlockHandle tgt) {
    size_t n = MLIR_GetOpNumSuccessorOperands(F->ctx, op, si);
    if (n == 0) return false;
    for (size_t i = 0; i < n; i++) {
        MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(F->ctx, op, si, i);
        MLIR_ValueHandle dv = MLIR_GetBlockArg(F->ctx, tgt, i);
        if (sv == dv) continue;
        int sr, dr; int32_t ss, ds;
        x64_val_home(F, sv, true, &sr, &ss);
        x64_val_home(F, dv, false, &dr, &ds);
        if (!F->fast_ra && dr < 0 && ds == 0) continue;
        if (sr >= 0 && dr >= 0) { if (sr != dr) return true; }
        else if (sr < 0 && dr < 0 && ss != 0 && ds != 0) { if (ss != ds) return true; }
        else return true;
    }
    return false;
}

static int x64_defer_cold_pad(FnCtx *F, MLIR_OpHandle term, size_t si,
                              MLIR_BlockHandle tgt, int tgt_lbl) {
    if (F->n_cold_pads == F->c_cold_pads) {
        size_t ncap = F->c_cold_pads ? F->c_cold_pads * 2 : 16;
        F->cold_pads = (X64ColdPad *)realloc(F->cold_pads, ncap * sizeof(X64ColdPad));
        F->c_cold_pads = ncap;
    }
    int lbl = F->x64_next_label++;
    F->cold_pads[F->n_cold_pads].pad_lbl  = lbl;
    F->cold_pads[F->n_cold_pads].term_op  = term;
    F->cold_pads[F->n_cold_pads].succ_idx = si;
    F->cold_pads[F->n_cold_pads].tgt_blk  = tgt;
    F->cold_pads[F->n_cold_pads].tgt_lbl  = tgt_lbl;
    F->n_cold_pads++;
    return lbl;
}

static void lower_term(FnCtx *F, MLIR_RegionHandle reg, MLIR_OpHandle op,
                       MLIR_BlockHandle next_blk) {
    switch (MLIR_GetOpType(F->ctx, op)) {
    case OP_TYPE_LLVM_RETURN: case OP_TYPE_FUNC_RETURN: {
        if (MLIR_GetOpNumOperands(F->ctx, op) >= 1)
            load_val(F, MLIR_GetOpOperand(F->ctx, op, 0), RAX);
        emit_epilogue(F);
        return;
    }
    case OP_TYPE_LLVM_BR: {
        MLIR_BlockHandle t = MLIR_GetOpSuccessor(F->ctx, op, 0);
        emit_edge(F, op, 0, t);
        if (t != next_blk) {
            x64_emit1(F, OP_TYPE_X64_JMP, block_index(F->ctx, reg, t));
        }
        return;
    }
    case OP_TYPE_LLVM_COND_BR: {
        // Short-circuit edge copies for operand-carrying successors.
        // MLIR cond_br can pass values into a successor block as block arguments
        // (successor operands). emit_edge() performs those copies. They must run
        // only on the branch actually taken — otherwise && / || break.
        MLIR_BlockHandle tt = MLIR_GetOpSuccessor(F->ctx, op, 0);
        MLIR_BlockHandle ft = MLIR_GetOpSuccessor(F->ctx, op, 1);
        bool need_t = x64_edge_needs_copy(F, op, 0, tt);
        bool need_f = x64_edge_needs_copy(F, op, 1, ft);
        load_val(F, MLIR_GetOpOperand(F->ctx, op, 0), RAX);      // cond
        alu_rr(F, 0x85, RAX, RAX, 0);                            // test eax, eax
        int tti = block_index(F->ctx, reg, tt);
        int fti = block_index(F->ctx, reg, ft);
        if (!need_t && !need_f) {
            if (ft == next_blk) {
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)(uint32_t)tti << 32));
                return;
            }
            if (tt == next_blk) {
                x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)(uint32_t)fti << 32));
                return;
            }
        }
        if (need_t && !need_f && ft == next_blk) {
            int pad_t = x64_defer_cold_pad(F, op, 0, tt, tti);
            x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)(uint32_t)pad_t << 32));
            return;
        }
        if (!need_t && need_f && tt == next_blk) {
            int pad_f = x64_defer_cold_pad(F, op, 1, ft, fti);
            x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_E | ((int64_t)(uint32_t)pad_f << 32));
            return;
        }
        int pad_t = need_t ? F->x64_next_label++ : tti;
        int pad_f = need_f ? F->x64_next_label++ : fti;
        x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)(uint32_t)pad_t << 32));
        x64_emit1(F, OP_TYPE_X64_JMP, pad_f);
        if (need_t) {
            x64_emit1(F, OP_TYPE_X64_LABEL, pad_t);
            emit_edge(F, op, 0, tt);
            if (need_f || tt != next_blk) x64_emit1(F, OP_TYPE_X64_JMP, tti);
        }
        if (need_f) {
            x64_emit1(F, OP_TYPE_X64_LABEL, pad_f);
            emit_edge(F, op, 1, ft);
            if (ft != next_blk) x64_emit1(F, OP_TYPE_X64_JMP, fti);
        }
        return;
    }
    case OP_TYPE_LLVM_UNREACHABLE: x64_emit0(F, OP_TYPE_X64_UD2); return;  // ud2
    default: break;
    }
    fail(F, "unsupported terminator", MLIR_GetOpTypeName(F->ctx, MLIR_GetOpType(F->ctx, op)));
}

// ---------------------------------------------------------------------------
// Function emission: frame pre-pass, prologue, blocks, branch patch.
// ---------------------------------------------------------------------------
// Ops whose result load_val() rematerializes at every use (lower_op emits no
// code for them), so the result is never stored and needs no frame slot.
static bool x64_op_rematerialized(MLIR_Context *ctx, MLIR_OpHandle op) {
    switch (MLIR_GetOpType(ctx, op)) {
    case OP_TYPE_LLVM_MLIR_CONSTANT: case OP_TYPE_LLVM_MLIR_ADDRESSOF:
    case OP_TYPE_LLVM_MLIR_UNDEF: case OP_TYPE_LLVM_MLIR_ZERO:
    case OP_TYPE_LLVM_MLIR_NULL:
        return true;
    default:
        return false;
    }
}

// Frame slot of `v` for the pre-pass below: none when it lives in a register,
// its shared spill slot when the allocator spilled it, else a fresh slot.
static void x64_assign_slot(FnCtx *F, SlotMap *spill, MLIR_ValueHandle v, int32_t *cur) {
    int32_t idx;
    if (sm_get(&F->rm, v, &idx)) return;
    if (sm_get(spill, v, &idx)) { vmap_put(&F->slots, v, (idx + 1) * 8); return; }
    *cur += 8;
    vmap_put(&F->slots, v, *cur);
}

static unsigned alloca_bytes(MLIR_Context *ctx, MLIR_OpHandle op) {
    // element type size * count; default 8. Uses the shared LP64 layout
    // (x64_type_size), so nested arrays / structs / unions are sized correctly.
    MLIR_AttributeHandle et = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
    unsigned esz = 8;
    if (et) {
        MLIR_TypeHandle t = MLIR_GetAttributeTypeValue(ctx, et);
        if (t != MLIR_INVALID_HANDLE) {
            unsigned s = x64_type_size(ctx, t);
            if (s) esz = s;
        }
    }
    if (esz == 0) esz = 8;
    return (esz + 7) & ~7u;
}

// Overwrite (or insert) a physical-register assignment in F->rm (sm_put is insert-only).
static void x64_rm_set(SlotMap *m, MLIR_ValueHandle k, int32_t reg) {
    if (m->dense) {
        uintptr_t idx = (uintptr_t)k - m->dense_base;
        if (idx < m->dense_len) { m->dense[idx] = reg; return; }
    }
    if (m->cap > 0) {
        size_t mask = m->cap - 1;
        size_t i = (((uintptr_t)k) * 11400714819323198485ull >> 32) & mask;
        // Linear scan fallback if hash differs: check direct hash or scan.
        // Wait: match mlir_regalloc.c's exact sm_hash or update in-place via sm_get?
        // Actually sm_hash is (k * 0x9e3779b97f4a7c15ULL) >> 32; check all slots if needed.
        for (size_t probe = 0; probe < m->cap; probe++) {
            size_t j = (i + probe) & mask;
            if (m->t[j].key == (uintptr_t)k) { m->t[j].slot = reg; return; }
            if (m->t[j].key == 0) break;
        }
        // Fallback linear scan in case sm_hash differs
        for (size_t j = 0; j < m->cap; j++) {
            if (m->t[j].key == (uintptr_t)k) { m->t[j].slot = reg; return; }
        }
    }
    sm_put(m, k, reg);
}

static bool x64_val_dead_after_term(FnCtx *F, MLIR_ValueHandle v) {
    if (F->fast_ra) {
        uint8_t dummy;
        return val_in_reg(F, v, &dummy);
    }
    if (F->use_cnt) {
        uintptr_t idx = (uintptr_t)v - F->use_base;
        if (idx < F->use_len) return F->use_cnt[idx] <= 1;
        return false;
    }
    if (MLIR_HasContextDefUseTracking(F->ctx))
        return MLIR_ValueHasOneUse(F->ctx, v);
    return false;
}

static void emit_fused_cond_br(FnCtx *F, MLIR_RegionHandle reg, MLIR_OpHandle br_op,
                               MLIR_BlockHandle next_blk, MLIR_OpHandle icmp_op, bool invert) {
    MLIR_Context *ctx = F->ctx;
    MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, icmp_op, 0);
    MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, icmp_op, 1);
    int w = val_w(ctx, a0);
    int64_t pred = 0;
    MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp_op, MLIR_KEY_PREDICATE);
    if (pa) pred = MLIR_GetAttributeInteger(ctx, pa);
    int cc = icmp_cc(pred);
    if (invert) cc ^= 1;

    uint8_t r0 = val_reg_or_load(F, a0, RAX, w);
    int64_t imm;
    if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &imm) &&
        imm >= INT32_MIN && imm <= INT32_MAX) {
        if (imm == 0) alu_rr(F, 0x85, r0, r0, w);
        else          alu_ri(F, 7, r0, (int32_t)imm, w);
    } else {
        uint8_t r1 = val_reg_or_load(F, a1, RCX, w);
        alu_rr(F, 0x39, r0, r1, w);
    }

    MLIR_BlockHandle tt = MLIR_GetOpSuccessor(ctx, br_op, 0);
    MLIR_BlockHandle ft = MLIR_GetOpSuccessor(ctx, br_op, 1);
    bool need_t = x64_edge_needs_copy(F, br_op, 0, tt);
    bool need_f = x64_edge_needs_copy(F, br_op, 1, ft);
    int tti = block_index(ctx, reg, tt);
    int fti = block_index(ctx, reg, ft);
    if (!need_t && !need_f) {
        if (ft == next_blk) {
            x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)cc | ((int64_t)(uint32_t)tti << 32));
            return;
        }
        if (tt == next_blk) {
            x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)(cc ^ 1) | ((int64_t)(uint32_t)fti << 32));
            return;
        }
        x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)cc | ((int64_t)(uint32_t)tti << 32));
        x64_emit1(F, OP_TYPE_X64_JMP, fti);
        return;
    }
    if (need_t && !need_f) {
        if (ft == next_blk) {
            int pad_t = x64_defer_cold_pad(F, br_op, 0, tt, tti);
            x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)cc | ((int64_t)(uint32_t)pad_t << 32));
            return;
        }
        x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)(cc ^ 1) | ((int64_t)(uint32_t)fti << 32));
        emit_edge(F, br_op, 0, tt);
        if (tt != next_blk) x64_emit1(F, OP_TYPE_X64_JMP, tti);
        return;
    }
    if (!need_t && need_f) {
        if (tt == next_blk) {
            int pad_f = x64_defer_cold_pad(F, br_op, 1, ft, fti);
            x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)(cc ^ 1) | ((int64_t)(uint32_t)pad_f << 32));
            return;
        }
        x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)cc | ((int64_t)(uint32_t)tti << 32));
        emit_edge(F, br_op, 1, ft);
        if (ft != next_blk) x64_emit1(F, OP_TYPE_X64_JMP, fti);
        return;
    }
    int pad_t = F->x64_next_label++;
    int pad_f = F->x64_next_label++;
    x64_emit1(F, OP_TYPE_X64_JCC, (int64_t)cc | ((int64_t)(uint32_t)pad_t << 32));
    x64_emit1(F, OP_TYPE_X64_JMP, pad_f);
    x64_emit1(F, OP_TYPE_X64_LABEL, pad_t);
    emit_edge(F, br_op, 0, tt);
    x64_emit1(F, OP_TYPE_X64_JMP, tti);
    x64_emit1(F, OP_TYPE_X64_LABEL, pad_f);
    emit_edge(F, br_op, 1, ft);
    if (ft != next_blk) x64_emit1(F, OP_TYPE_X64_JMP, fti);
}

// ---------------------------------------------------------------------------
// x64.* MLIR dialect optimization pass (runs at -O1/-O2 between isel and
// x64_encode_block, and is visible in `--emit=x64-mlir -O2`).
//
// Operates in-place on the L1-hot x64.* block via MLIR_RewriteVoidInlineI64
// and OP_TYPE_X64_NOP (zero allocations, O(N) linear scan).
// ---------------------------------------------------------------------------
static bool x64_op_regs(MLIR_Context *ctx, MLIR_OpHandle op,
                        uint16_t *reads, uint16_t *writes) {
    *reads = 0; *writes = 0;
    MLIR_OpType ty = MLIR_GetOpType(ctx, op);
    switch (ty) {
    case OP_TYPE_X64_NOP: return true;
    case OP_TYPE_X64_LABEL: case OP_TYPE_X64_JMP: case OP_TYPE_X64_JCC:
    case OP_TYPE_X64_CALL_SYM: case OP_TYPE_X64_CALL_REG:
    case OP_TYPE_X64_LEAVE: case OP_TYPE_X64_RET: case OP_TYPE_X64_UD2:
    case OP_TYPE_X64_PUSH_R: case OP_TYPE_X64_SUB_RSP: case OP_TYPE_X64_ADD_RSP:
        return false;
    case OP_TYPE_X64_MOV_RR: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        *reads  = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_MOV_RI32: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_MOV_RI: {
        uint64_t v = (uint64_t)MLIR_GetAttributeInteger(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE));
        *writes = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_ALU_RR: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t d = (uint8_t)(v & 15), s = (uint8_t)((v >> 4) & 15);
        uint8_t opc = (uint8_t)((v >> 12) & 0xff);
        *reads = (uint16_t)((1u << d) | (1u << s));
        if (opc != 0x39 && opc != 0x85) *writes = (uint16_t)(1u << d);
        return true;
    }
    case OP_TYPE_X64_ALU_RI: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t d = (uint8_t)(v & 15), ext = (uint8_t)((v >> 4) & 7);
        *reads = (uint16_t)(1u << d);
        if (ext != 7) *writes = (uint16_t)(1u << d);
        return true;
    }
    case OP_TYPE_X64_TEST_RI:
    case OP_TYPE_X64_TEST_MEM_DISP_IMM8:
    case OP_TYPE_X64_ALU_MEM_DISP_IMM8: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_ADD_RI: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t r = (uint8_t)(v & 15);
        *reads = *writes = (uint16_t)(1u << r);
        return true;
    }
    case OP_TYPE_X64_AND_EAX_IMM:
        *reads = *writes = (uint16_t)(1u << RAX);
        return true;
    case OP_TYPE_X64_IMUL_RR: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t d = (uint8_t)(v & 15), s = (uint8_t)((v >> 4) & 15);
        *reads = (uint16_t)((1u << d) | (1u << s));
        *writes = (uint16_t)(1u << d);
        return true;
    }
    case OP_TYPE_X64_IMUL_RI: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        *reads  = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_IDIV: case OP_TYPE_X64_DIV: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads  = (uint16_t)((1u << RAX) | (1u << RDX) | (1u << (v & 15)));
        *writes = (uint16_t)((1u << RAX) | (1u << RDX));
        return true;
    }
    case OP_TYPE_X64_SHIFT_CL: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t r = (uint8_t)(v & 15);
        *reads  = (uint16_t)((1u << r) | (1u << RCX));
        *writes = (uint16_t)(1u << r);
        return true;
    }
    case OP_TYPE_X64_SHIFT_IMM: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t r = (uint8_t)(v & 15);
        *reads = *writes = (uint16_t)(1u << r);
        return true;
    }
    case OP_TYPE_X64_LOAD_RBP: case OP_TYPE_X64_LOAD_RBP_SIZED: case OP_TYPE_X64_LEA_RBP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads  = (uint16_t)(1u << RBP);
        *writes = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_STORE_RBP: case OP_TYPE_X64_STORE_RBP_SIZED: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << RBP) | (1u << (v & 15)));
        return true;
    }
    case OP_TYPE_X64_ALU_RM_RBP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t reg = (uint8_t)(v & 15);
        uint8_t opc = (uint8_t)((v >> 12) & 0xff);
        *reads = (uint16_t)((1u << RBP) | (1u << reg));
        if (opc != 0x39 && opc != 0x3B) *writes = (uint16_t)(1u << reg);
        return true;
    }
    case OP_TYPE_X64_ADD_RBP_IMM: {
        *reads = (uint16_t)(1u << RBP);
        return true;
    }
    case OP_TYPE_X64_LOAD_MEM: case OP_TYPE_X64_LOAD_MEM_DISP: case OP_TYPE_X64_LEA_MEM_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        *reads  = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_STORE_MEM: case OP_TYPE_X64_STORE_MEM_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        return true;
    }
    case OP_TYPE_X64_STORE_MEM_DISP_IMM: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_LOAD_MEM_SIB:
    case OP_TYPE_X64_LEA_SIB: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        *reads  = (uint16_t)((1u << ((v >> 4) & 15)) | (1u << ((v >> 8) & 15)));
        return true;
    }
    case OP_TYPE_X64_STORE_MEM_SIB:
    case OP_TYPE_X64_ALU_MR_SIB: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)) | (1u << ((v >> 8) & 15)));
        return true;
    }
    case OP_TYPE_X64_STORE_MEM_SIB_IMM8: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        return true;
    }
    case OP_TYPE_X64_LEA_RIP_DATA: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_LEA_RIP_FUNC: {
        uint8_t r = (uint8_t)MLIR_GetAttributeInteger(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE));
        *writes = (uint16_t)(1u << r);
        return true;
    }
    case OP_TYPE_X64_MOVSX: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        *reads  = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_SETCC_AL: case OP_TYPE_X64_MOVZX_EAX_AL:
        *writes = (uint16_t)(1u << RAX);
        return true;
    case OP_TYPE_X64_SETCC8: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_ALU8_AL_CL:
        *reads  = (uint16_t)((1u << RAX) | (1u << RCX));
        *writes = (uint16_t)(1u << RAX);
        return true;
    case OP_TYPE_X64_CMOVCC: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads  = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        *writes = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_MOVQ_XMM_GPR: case OP_TYPE_X64_CVTSI2F: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_MOVQ_GPR_XMM: case OP_TYPE_X64_CVTF2SI: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *writes = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_CMP_MEM_DISP_IMM: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_CMP_RM_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        return true;
    }
    case OP_TYPE_X64_ALU_RM_SIB: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t reg = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15), idx = (uint8_t)((v >> 8) & 15);
        uint8_t opc = (uint8_t)((v >> 20) & 0xff);
        *reads = (uint16_t)((1u << reg) | (1u << base) | (1u << idx));
        if (opc != 0x39 && opc != 0x3B) *writes = (uint16_t)(1u << reg);
        return true;
    }
    case OP_TYPE_X64_ALU_RM_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        uint8_t reg = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15);
        uint8_t opc = (uint8_t)((v >> 12) & 0xff);
        *reads = (uint16_t)((1u << reg) | (1u << base));
        if (opc != 0x39 && opc != 0x3B) *writes = (uint16_t)(1u << reg);
        return true;
    }
    case OP_TYPE_X64_CMP_MEM_SIB_IMM8: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        return true;
    }
    case OP_TYPE_X64_ADD_MEM_DISP_IMM: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_ADD_MR_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        return true;
    }
    case OP_TYPE_X64_SSE_OP: case OP_TYPE_X64_SSE_MOV_RR: case OP_TYPE_X64_SSE_XORPD:
    case OP_TYPE_X64_CVT_F2F: case OP_TYPE_X64_UCOMIS:
        return true;
    case OP_TYPE_X64_LOAD_RBP_XMM: case OP_TYPE_X64_STORE_RBP_XMM:
        *reads = (uint16_t)(1u << RBP);
        return true;
    case OP_TYPE_X64_LOAD_MEM_XMM: case OP_TYPE_X64_LOAD_MEM_XMM_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << ((v >> 4) & 15));
        return true;
    }
    case OP_TYPE_X64_STORE_MEM_XMM: case OP_TYPE_X64_STORE_MEM_XMM_DISP: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)(1u << (v & 15));
        return true;
    }
    case OP_TYPE_X64_LOAD_MEM_XMM_SIB: case OP_TYPE_X64_SSE_OP_MEM_SIB: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << ((v >> 4) & 15)) | (1u << ((v >> 8) & 15)));
        return true;
    }
    case OP_TYPE_X64_STORE_MEM_XMM_SIB: {
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        *reads = (uint16_t)((1u << (v & 15)) | (1u << ((v >> 4) & 15)));
        return true;
    }
    case OP_TYPE_X64_REP_STOSB:
    case OP_TYPE_X64_REPNE_SCASB:
        *reads = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << RDI));
        *writes = (uint16_t)((1u << RCX) | (1u << RDI));
        return true;
    case OP_TYPE_X64_REP_MOVSB:
    case OP_TYPE_X64_REPE_CMPSB:
        *reads = (uint16_t)((1u << RCX) | (1u << RSI) | (1u << RDI));
        *writes = (uint16_t)((1u << RCX) | (1u << RSI) | (1u << RDI));
        return true;
    case OP_TYPE_X64_SSE2_I16_ADD:
        *reads = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << R11));
        *writes = (uint16_t)((1u << RCX) | (1u << R11));
        return true;
    case OP_TYPE_X64_SSE2_I16_MUL:
    case OP_TYPE_X64_SSE2_I16_DOT:
        *reads = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << R11));
        *writes = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << R11));
        return true;
    default:
        return false;
    }
}

static const uint16_t *g_x64_lbl_live_in = NULL;
static size_t g_x64_n_lbl = 0;
static const uint16_t *g_x64_jtab_live_in = NULL;
static size_t g_x64_n_jtab = 0;

static bool x64_reg_dead_after(MLIR_Context *ctx, MLIR_BlockHandle blk,
                               size_t start, size_t n_ops, uint8_t reg) {
    uint16_t bit = (uint16_t)(1u << reg);
    int seen = 0;
    for (size_t k = start; k < n_ops && seen < 24; k++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, k);
        MLIR_OpType ty = MLIR_GetOpType(ctx, op);
        if (ty == OP_TYPE_X64_NOP) continue;
        seen++;
        if (ty == OP_TYPE_X64_JTAB_DISPATCH) {
            if (reg == RCX) return true;
            if (reg == RAX) return false;
            uint32_t jid = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
            if (g_x64_jtab_live_in && jid < g_x64_n_jtab)
                return (g_x64_jtab_live_in[jid] & bit) == 0;
            return false;
        }
        if (g_x64_lbl_live_in) {
            if (ty == OP_TYPE_X64_JMP) {
                uint32_t lbl = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
                return (lbl < g_x64_n_lbl) ? ((g_x64_lbl_live_in[lbl] & bit) == 0) : false;
            }
            if (ty == OP_TYPE_X64_JCC) {
                uint32_t lbl = (uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 32);
                if (lbl >= g_x64_n_lbl || (g_x64_lbl_live_in[lbl] & bit)) return false;
                continue; // dead on taken branch; keep scanning fallthrough
            }
            if (ty == OP_TYPE_X64_LABEL) {
                uint32_t lbl = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
                return (lbl < g_x64_n_lbl) ? ((g_x64_lbl_live_in[lbl] & bit) == 0) : false;
            }
            if (ty == OP_TYPE_X64_RET) {
                return reg != RAX && reg != RSP && reg != RBX && reg != RBP &&
                       reg != R12 && reg != R13 && reg != R14 && reg != R15;
            }
        }
        if (ty == OP_TYPE_X64_ADD_RSP || ty == OP_TYPE_X64_SUB_RSP) {
            if (reg == RSP) return false;
            continue;
        }
        if (ty == OP_TYPE_X64_POP_R) {
            uint8_t pr = (uint8_t)(MLIR_GetOpInlineI64(ctx, op) & 15);
            if (reg == RSP) return false;
            if (reg == pr) return true;
            continue;
        }
        if (ty == OP_TYPE_X64_LEAVE) {
            if (reg == RSP || reg == RBP) return false;
            continue;
        }
        uint16_t r = 0, w = 0;
        if (!x64_op_regs(ctx, op, &r, &w)) return false;
        if (r & bit) return false;
        if (w & bit) return true;
    }
    return false;
}

// Compute conservative 16-bit GPR liveness at every OP_TYPE_X64_LABEL in `blk`.
static void x64_compute_lbl_liveness(MLIR_Context *ctx, const FnCtx *F, MLIR_BlockHandle blk, size_t n_ops,
                                     uint16_t **out_lbl_in, size_t *out_n_lbl,
                                     uint16_t **out_jtab_in, size_t *out_n_jtab) {
    *out_lbl_in = NULL; *out_n_lbl = 0;
    *out_jtab_in = NULL; *out_n_jtab = 0;
    size_t n_lbl = 0;
    for (size_t i = 0; i < n_ops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
        if (MLIR_GetOpType(ctx, op) == OP_TYPE_X64_LABEL) {
            uint32_t l = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
            if ((size_t)l + 1 > n_lbl) n_lbl = (size_t)l + 1;
        }
    }
    if (n_lbl == 0 || n_lbl > 4096) return;

    // Partition ops into basic blocks: a new block starts at 0, at any LABEL,
    // or right after JMP/JCC/RET/JTAB_DISPATCH.
    size_t *b_start = (size_t *)malloc((n_ops + 1) * sizeof(size_t));
    size_t *b_end   = (size_t *)malloc((n_ops + 1) * sizeof(size_t));
    int32_t *lbl_to_b = (int32_t *)malloc(n_lbl * sizeof(int32_t));
    for (size_t l = 0; l < n_lbl; l++) lbl_to_b[l] = -1;
    size_t nb = 0;
    size_t cur_s = 0;
    for (size_t i = 0; i < n_ops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
        MLIR_OpType ty = MLIR_GetOpType(ctx, op);
        if (ty == OP_TYPE_X64_LABEL) {
            if (i > cur_s) { b_start[nb] = cur_s; b_end[nb] = i; nb++; cur_s = i; }
            uint32_t l = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
            lbl_to_b[l] = (int32_t)nb;
        } else if (ty == OP_TYPE_X64_JMP || ty == OP_TYPE_X64_JCC ||
                   ty == OP_TYPE_X64_RET || ty == OP_TYPE_X64_JTAB_DISPATCH) {
            b_start[nb] = cur_s; b_end[nb] = i + 1; nb++; cur_s = i + 1;
        }
    }
    if (cur_s < n_ops) { b_start[nb] = cur_s; b_end[nb] = n_ops; nb++; }
    if (nb == 0) { free(b_start); free(b_end); free(lbl_to_b); return; }

    uint16_t *use = (uint16_t *)calloc(nb, sizeof(uint16_t));
    uint16_t *def = (uint16_t *)calloc(nb, sizeof(uint16_t));
    int32_t *s0 = (int32_t *)malloc(nb * sizeof(int32_t));
    int32_t *s1 = (int32_t *)malloc(nb * sizeof(int32_t));
    int32_t *jtab_id = (int32_t *)malloc(nb * sizeof(int32_t));
    for (size_t b = 0; b < nb; b++) jtab_id[b] = -1;
    // RAX and RCX are unallocated scratch regs: emit_sysv_call_args always writes
    // them in the same basic block before CALL_SYM/CALL_REG when needed, so they
    // are never live-in across block boundaries into a call.
    const uint16_t call_reads = (uint16_t)((1u<<RDI)|(1u<<RSI)|(1u<<RDX)|(1u<<R8)|(1u<<R9));
    const uint16_t call_writes = (uint16_t)((1u<<RAX)|(1u<<RCX)|(1u<<RDX)|(1u<<RSI)|(1u<<RDI)|(1u<<R8)|(1u<<R9)|(1u<<R10)|(1u<<R11));

    for (size_t b = 0; b < nb; b++) {
        s0[b] = -1; s1[b] = -1;
        uint16_t u = 0, d = 0;
        for (size_t i = b_start[b]; i < b_end[b]; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, op);
            if (ty == OP_TYPE_X64_NOP || ty == OP_TYPE_X64_LABEL) continue;
            if (ty == OP_TYPE_X64_JMP) {
                uint32_t l = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
                if (l < n_lbl) s0[b] = lbl_to_b[l];
                break;
            }
            if (ty == OP_TYPE_X64_JCC) {
                uint32_t l = (uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 32);
                if (l < n_lbl) s0[b] = lbl_to_b[l];
                if (b + 1 < nb) s1[b] = (int32_t)(b + 1);
                break;
            }
            if (ty == OP_TYPE_X64_RET) {
                u |= (uint16_t)(((1u << RAX) | (1u << RBX) | (1u << RBP) |
                                 (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15)) & ~d);
                break;
            }
            if (ty == OP_TYPE_X64_JTAB_DISPATCH) {
                u |= (uint16_t)((1u << RAX) & ~d);
                jtab_id[b] = (int32_t)(uint32_t)MLIR_GetOpInlineI64(ctx, op);
                break;
            }
            if (ty == OP_TYPE_X64_CALL_SYM) {
                u |= (uint16_t)(call_reads & ~d);
                d |= call_writes;
                continue;
            }
            if (ty == OP_TYPE_X64_CALL_REG) {
                uint8_t cr = (uint8_t)(MLIR_GetOpInlineI64(ctx, op) & 15);
                u |= (uint16_t)((call_reads | (1u << cr)) & ~d);
                d |= call_writes;
                continue;
            }
            if (ty == OP_TYPE_X64_POP_R) {
                uint8_t pr = (uint8_t)(MLIR_GetOpInlineI64(ctx, op) & 15);
                u |= (uint16_t)((1u << RSP) & ~d);
                d |= (uint16_t)((1u << pr) | (1u << RSP));
                continue;
            }
            if (ty == OP_TYPE_X64_PUSH_R) {
                uint8_t pr = (uint8_t)(MLIR_GetOpInlineI64(ctx, op) & 15);
                u |= (uint16_t)(((1u << pr) | (1u << RSP)) & ~d);
                d |= (uint16_t)(1u << RSP);
                continue;
            }
            if (ty == OP_TYPE_X64_SUB_RSP || ty == OP_TYPE_X64_ADD_RSP) {
                u |= (uint16_t)((1u << RSP) & ~d);
                d |= (uint16_t)(1u << RSP);
                continue;
            }
            uint16_t r = 0, w = 0;
            if (x64_op_regs(ctx, op, &r, &w)) {
                u |= (uint16_t)(r & ~d);
                d |= w;
            } else {
                // Unknown op (e.g. syscall, rep stosb, pop): conservatively reads all undef'd regs.
                u |= (uint16_t)(~d);
            }
        }
        // Fallthrough if block did not end in a terminator.
        MLIR_OpType last_ty = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, b_end[b] - 1));
        if (last_ty != OP_TYPE_X64_JMP && last_ty != OP_TYPE_X64_JCC &&
            last_ty != OP_TYPE_X64_RET && last_ty != OP_TYPE_X64_JTAB_DISPATCH &&
            b + 1 < nb) {
            s0[b] = (int32_t)(b + 1);
        }
        use[b] = u; def[b] = d;
    }

    uint16_t *live_in = (uint16_t *)calloc(nb, sizeof(uint16_t));
    uint16_t *jtab_in = (F && F->n_jtabs > 0) ? (uint16_t *)calloc(F->n_jtabs, sizeof(uint16_t)) : NULL;
    bool chg = true;
    for (int iter = 0; iter < 64 && chg; iter++) {
        chg = false;
        uint16_t all_lbl_in = 0;
        for (size_t l = 0; l < n_lbl; l++)
            if (lbl_to_b[l] >= 0) all_lbl_in |= live_in[lbl_to_b[l]];
        if (jtab_in) {
            for (size_t j = 0; j < F->n_jtabs; j++) {
                const X64JTab *jt = &F->jtabs[j];
                uint16_t jin = 0;
                for (uint32_t k = 0; k < jt->span; k++) {
                    int tb = jt->targets[k];
                    if (tb >= 0 && (size_t)tb < n_lbl && lbl_to_b[tb] >= 0)
                        jin |= live_in[lbl_to_b[tb]];
                }
                jtab_in[j] = jin;
            }
        }
        for (size_t b = nb; b-- > 0; ) {
            uint16_t out = 0;
            if (jtab_id[b] >= 0) {
                if (jtab_in && (size_t)jtab_id[b] < F->n_jtabs) out = jtab_in[jtab_id[b]];
                else out = all_lbl_in;
            } else {
                if (s0[b] >= 0) out |= live_in[s0[b]];
                if (s1[b] >= 0) out |= live_in[s1[b]];
            }
            uint16_t in = (uint16_t)(use[b] | (out & ~def[b]));
            if (in != live_in[b]) { live_in[b] = in; chg = true; }
        }
    }

    uint16_t *lbl_in = (uint16_t *)malloc(n_lbl * sizeof(uint16_t));
    for (size_t l = 0; l < n_lbl; l++)
        lbl_in[l] = (lbl_to_b[l] >= 0) ? live_in[lbl_to_b[l]] : 0xFFFFu;

    free(live_in); free(jtab_id); free(s1); free(s0); free(def); free(use);
    free(lbl_to_b); free(b_end); free(b_start);
    *out_lbl_in = lbl_in; *out_n_lbl = n_lbl;
    *out_jtab_in = jtab_in; *out_n_jtab = (jtab_in && F) ? F->n_jtabs : 0;
}

static size_t x64_next_live(MLIR_Context *ctx, MLIR_BlockHandle blk, size_t start, size_t n_ops) {
    while (start < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, start)) == OP_TYPE_X64_NOP)
        start++;
    return start;
}

static bool x64_flags_dead_after(MLIR_Context *ctx, MLIR_BlockHandle blk, size_t start, size_t n_ops) {
    int seen = 0;
    for (size_t k = start; k < n_ops && seen < 12; k++) {
        MLIR_OpType ty = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k));
        if (ty == OP_TYPE_X64_NOP) continue;
        seen++;
        if (ty == OP_TYPE_X64_JCC || ty == OP_TYPE_X64_SETCC8 || ty == OP_TYPE_X64_CMOVCC ||
            ty == OP_TYPE_X64_LABEL)
            return false;
        if (ty == OP_TYPE_X64_ALU_RR || ty == OP_TYPE_X64_ALU_RI || ty == OP_TYPE_X64_TEST_RI ||
            ty == OP_TYPE_X64_TEST_MEM_DISP_IMM8 || ty == OP_TYPE_X64_ALU_RM_SIB ||
            ty == OP_TYPE_X64_ALU_MR_SIB || ty == OP_TYPE_X64_ALU_RM_RBP ||
            ty == OP_TYPE_X64_ADD_RBP_IMM ||
            ty == OP_TYPE_X64_CMP_MEM_SIB_IMM8 || ty == OP_TYPE_X64_ADD_MEM_DISP_IMM ||
            ty == OP_TYPE_X64_ALU_MEM_DISP_IMM8 ||
            ty == OP_TYPE_X64_UCOMIS || ty == OP_TYPE_X64_JMP || ty == OP_TYPE_X64_RET ||
            ty == OP_TYPE_X64_CALL_SYM || ty == OP_TYPE_X64_CALL_REG ||
            ty == OP_TYPE_X64_JTAB_DISPATCH)
            return true;
    }
    return false;
}

static int32_t g_x64_spill_end = 0;

static void x64_optimize_block(MLIR_Context *ctx, const FnCtx *F, MLIR_BlockHandle blk) {
    size_t n_ops = MLIR_GetBlockNumOps(ctx, blk);
    if (n_ops < 2) return;

    for (int pass = 0; pass < 6; pass++) {
        uint16_t *lbl_in = NULL;
        size_t n_lbl = 0;
        uint16_t *jtab_in = NULL;
        size_t n_jtab = 0;
        x64_compute_lbl_liveness(ctx, F, blk, n_ops, &lbl_in, &n_lbl, &jtab_in, &n_jtab);
        g_x64_lbl_live_in = lbl_in;
        g_x64_n_lbl = n_lbl;
        g_x64_jtab_live_in = jtab_in;
        g_x64_n_jtab = n_jtab;
        bool changed = false;
        for (size_t i = 0; i < n_ops; i++) {
            MLIR_OpHandle op0 = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType t0 = MLIR_GetOpType(ctx, op0);
            if (t0 == OP_TYPE_X64_NOP) continue;

            size_t j = x64_next_live(ctx, blk, i + 1, n_ops);
            if (j >= n_ops) break;
            MLIR_OpHandle op1 = MLIR_GetBlockOp(ctx, blk, j);
            MLIR_OpType t1 = MLIR_GetOpType(ctx, op1);

            // 0. Dead stack-slot store elimination (within same basic block):
            //    store_rbp [rbp-off], r1 ; ... (no read of [rbp-off] or barrier) ; store_rbp [rbp-off], r2
            if (t0 == OP_TYPE_X64_STORE_RBP) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                int32_t off0 = (int32_t)(uint32_t)(v0 >> 32);
                int w0 = (int)((v0 >> 8) & 1);
                bool dead_store = false;
                int seen = 0;
                for (size_t k = j; k < n_ops && seen < 16; k++) {
                    MLIR_OpHandle opk = MLIR_GetBlockOp(ctx, blk, k);
                    MLIR_OpType tk = MLIR_GetOpType(ctx, opk);
                    if (tk == OP_TYPE_X64_NOP) continue;
                    seen++;
                    if (tk == OP_TYPE_X64_LABEL || tk == OP_TYPE_X64_JMP || tk == OP_TYPE_X64_JCC ||
                        tk == OP_TYPE_X64_CALL_SYM || tk == OP_TYPE_X64_CALL_REG ||
                        tk == OP_TYPE_X64_LEAVE || tk == OP_TYPE_X64_RET ||
                        tk == OP_TYPE_X64_LEA_RBP || tk == OP_TYPE_X64_LOAD_RBP_SIZED)
                        break;
                    if (tk == OP_TYPE_X64_LOAD_RBP) {
                        int32_t offk = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opk) >> 32);
                        if (offk == off0) break;
                    }
                    if (tk == OP_TYPE_X64_STORE_RBP) {
                        uint64_t vk = (uint64_t)MLIR_GetOpInlineI64(ctx, opk);
                        int32_t offk = (int32_t)(uint32_t)(vk >> 32);
                        int wk = (int)((vk >> 8) & 1);
                        if (offk == off0 && wk >= w0) { dead_store = true; break; }
                    }
                }
                if (dead_store) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
            }

            // 0b. FP GP<->XMM round-trip elimination:
            //     movq_gpr_xmm t, xmm ; movq_xmm_gpr xmm, t (t dead) -> nop, nop
            if (t0 == OP_TYPE_X64_MOVQ_GPR_XMM && t1 == OP_TYPE_X64_MOVQ_XMM_GPR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t gpr0 = (uint8_t)(v0 & 15), xmm0 = (uint8_t)((v0 >> 4) & 15);
                uint8_t xmm1 = (uint8_t)(v1 & 15), gpr1 = (uint8_t)((v1 >> 4) & 15);
                if (gpr0 == gpr1 && xmm0 == xmm1 && x64_reg_dead_after(ctx, blk, j + 1, n_ops, gpr0)) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
            }

            // 0c. Narrow zero-extending load + movsx -> sign-extending load:
            //     load_mem*(dst, ..., nb=1/2, sgn=0) ; movsx(d2, dst, bits=nb*8) -> load_mem*(d2, ..., sgn=1)
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP || t0 == OP_TYPE_X64_LOAD_MEM_SIB) &&
                t1 == OP_TYPE_X64_MOVSX) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15);
                int nb  = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (int)((v0 >> 16) & 15) : (int)((v0 >> 8) & 15);
                int sgn = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (int)((v0 >> 20) & 1)  : (int)((v0 >> 12) & 1);
                uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                int bits = (int)((v1 >> 8) & 0xff);
                if (!sgn && s1 == d0 && ((nb == 1 && bits == 8) || (nb == 2 && bits == 16)) &&
                    (d1 == d0 || x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0))) {
                    uint64_t sgn_bit = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (1ull << 20) : (1ull << 12);
                    uint64_t nv0 = (v0 & ~(uint64_t)15u) | (uint64_t)d1 | sgn_bit;
                    MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
            }

            // 0d. Dead pure register-write elimination (cleans up dead bitfield-extract
            //     ops in luaV_execute, dead copies before ret, dead IV copies in qsort).
            if (t0 == OP_TYPE_X64_MOV_RR || t0 == OP_TYPE_X64_MOV_RI32 ||
                t0 == OP_TYPE_X64_LEA_MEM_DISP || t0 == OP_TYPE_X64_LEA_SIB ||
                t0 == OP_TYPE_X64_MOVSX || t0 == OP_TYPE_X64_SHIFT_IMM ||
                t0 == OP_TYPE_X64_ALU_RI) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15);
                bool is_cmp = (t0 == OP_TYPE_X64_ALU_RI && (int)((v0 >> 4) & 7) == 7);
                bool sets_flags = (t0 == OP_TYPE_X64_ALU_RI || t0 == OP_TYPE_X64_SHIFT_IMM);
                if (!is_cmp && d0 != RSP &&
                    x64_reg_dead_after(ctx, blk, i + 1, n_ops, d0) &&
                    (!sets_flags || x64_flags_dead_after(ctx, blk, i + 1, n_ops))) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
            }

            // 0g. Read-modify-write SIB fusion:
            //     load_mem_sib(r, base, idx, scale, 4/8, disp) ;
            //     alu_rr(r, src, w, add/sub/and/or/xor) ;
            //     store_mem_sib(base, idx, r, scale, 4/8, disp) -> alu_mr_sib([base+idx*scale+disp], src)
            if (t0 == OP_TYPE_X64_LOAD_MEM_SIB && t1 == OP_TYPE_X64_ALU_RR) {
                size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                if (k < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k)) == OP_TYPE_X64_STORE_MEM_SIB) {
                    MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                    uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                    uint8_t r0 = (uint8_t)(v0 & 15), b0 = (uint8_t)((v0 >> 4) & 15), x0 = (uint8_t)((v0 >> 8) & 15);
                    int sc0 = (int)((v0 >> 12) & 3), nb0 = (int)((v0 >> 16) & 15);
                    int32_t d0 = (int32_t)(uint32_t)(v0 >> 32);
                    uint8_t rm1 = (uint8_t)(v1 & 15), rr1 = (uint8_t)((v1 >> 4) & 15);
                    int w1 = (int)((v1 >> 8) & 1);
                    uint8_t opc1 = (uint8_t)((v1 >> 12) & 0xff);
                    uint8_t b2 = (uint8_t)(v2 & 15), x2 = (uint8_t)((v2 >> 4) & 15), s2 = (uint8_t)((v2 >> 8) & 15);
                    int sc2 = (int)((v2 >> 12) & 3), nb2 = (int)((v2 >> 16) & 15);
                    int32_t d2 = (int32_t)(uint32_t)(v2 >> 32);
                    bool ok_opc = (opc1 == 0x01 || opc1 == 0x29 || opc1 == 0x21 || opc1 == 0x09 || opc1 == 0x31);
                    if (ok_opc && (nb0 == 4 || nb0 == 8) && nb0 == nb2 && w1 == (nb0 == 8 ? 1 : 0) &&
                        b0 == b2 && x0 == x2 && sc0 == sc2 && d0 == d2 &&
                        rm1 == r0 && s2 == r0 && rr1 != r0 && r0 != b0 && r0 != x0 &&
                        x64_reg_dead_after(ctx, blk, k + 1, n_ops, r0) &&
                        x64_flags_dead_after(ctx, blk, k + 1, n_ops)) {
                        uint64_t nv = (uint64_t)b0 | ((uint64_t)x0 << 4) | ((uint64_t)rr1 << 8) |
                                      ((uint64_t)sc0 << 12) | ((uint64_t)w1 << 14) | ((uint64_t)opc1 << 16) |
                                      ((uint64_t)(uint32_t)d0 << 32);
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_ALU_MR_SIB, (int64_t)nv);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                }
            }

            // 0h. Intra-block spill-slot store-to-load & load-to-load forwarding:
            //     store_rbp/load_rbp r0, [off] ; ... (<=16 ops, r0 & off untouched) ; load_rbp rk, [off]
            //     -> mov rk, r0 (or nop if rk == r0 && w0 == 1 && wk == 1).
            //     Non-address-taken SSA spill slots (`off0 > 0 && off0 <= g_x64_spill_end`)
            //     cannot alias `STORE_MEM*` / `STORE_MEM_XMM*`, so we forward right across
            //     memory stores (eliminating duplicate spill reloads in luaV_execute,
            //     sqlite3VdbeExec, and core_bench_list!).
            if (t0 == OP_TYPE_X64_STORE_RBP || t0 == OP_TYPE_X64_LOAD_RBP) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t r0 = (uint8_t)(v0 & 15);
                int w0 = (int)((v0 >> 8) & 1);
                int32_t off0 = (int32_t)(uint32_t)(v0 >> 32);
                bool is_spill = (off0 > 0 && off0 <= g_x64_spill_end);
                int seen_ops = 0;
                for (size_t k = i + 1; k < n_ops && seen_ops < 16; k++) {
                    MLIR_OpHandle opk = MLIR_GetBlockOp(ctx, blk, k);
                    MLIR_OpType tk = MLIR_GetOpType(ctx, opk);
                    if (tk == OP_TYPE_X64_NOP) continue;
                    seen_ops++;
                    if (tk == OP_TYPE_X64_LABEL || tk == OP_TYPE_X64_JMP || tk == OP_TYPE_X64_JCC ||
                        tk == OP_TYPE_X64_RET || tk == OP_TYPE_X64_CALL_SYM || tk == OP_TYPE_X64_CALL_REG ||
                        tk == OP_TYPE_X64_JTAB_DISPATCH || tk == OP_TYPE_X64_LEA_RBP ||
                        tk == OP_TYPE_X64_PUSH_R || tk == OP_TYPE_X64_POP_R ||
                        tk == OP_TYPE_X64_SUB_RSP || tk == OP_TYPE_X64_ADD_RSP ||
                        tk == OP_TYPE_X64_REP_MOVSB || tk == OP_TYPE_X64_REP_STOSB ||
                        tk == OP_TYPE_X64_SSE2_I16_ADD || tk == OP_TYPE_X64_SSE2_I16_MUL ||
                        tk == OP_TYPE_X64_SSE2_I16_DOT)
                        break;
                    if (!is_spill &&
                        (tk == OP_TYPE_X64_STORE_MEM || tk == OP_TYPE_X64_STORE_MEM_DISP ||
                         tk == OP_TYPE_X64_STORE_MEM_DISP_IMM ||
                         tk == OP_TYPE_X64_STORE_MEM_SIB || tk == OP_TYPE_X64_STORE_MEM_SIB_IMM8 ||
                         tk == OP_TYPE_X64_ALU_MR_SIB || tk == OP_TYPE_X64_ALU_MEM_DISP_IMM8 ||
                         tk == OP_TYPE_X64_STORE_MEM_XMM || tk == OP_TYPE_X64_STORE_MEM_XMM_DISP ||
                         tk == OP_TYPE_X64_STORE_MEM_XMM_SIB))
                        break;
                    if (tk == OP_TYPE_X64_LOAD_RBP) {
                        uint64_t vk = (uint64_t)MLIR_GetOpInlineI64(ctx, opk);
                        uint8_t rk = (uint8_t)(vk & 15);
                        int wk = (int)((vk >> 8) & 1);
                        int32_t offk = (int32_t)(uint32_t)(vk >> 32);
                        if (offk == off0 && (wk == w0 || (w0 == 1 && wk == 0))) {
                            if (rk == r0 && ((wk == 1 && w0 == 1) || (t0 == OP_TYPE_X64_LOAD_RBP && wk == 0 && w0 == 0))) {
                                MLIR_RewriteVoidInlineI64(ctx, opk, OP_TYPE_X64_NOP, 0);
                            } else {
                                uint64_t nv = (uint64_t)rk | ((uint64_t)r0 << 4) | ((uint64_t)wk << 8);
                                MLIR_RewriteVoidInlineI64(ctx, opk, OP_TYPE_X64_MOV_RR, (int64_t)nv);
                            }
                            changed = true;
                            // If op0 is a single-use SSA spill store (bit 9) and no other
                            // read of off0 follows in this block (e.g. const urem reloads a0),
                            // op0 is now 100% dead -> NOP it!
                            if (t0 == OP_TYPE_X64_STORE_RBP && ((v0 >> 9) & 1)) {
                                bool has_other_read = false;
                                int s2 = 0;
                                for (size_t m = k + 1; m < n_ops && s2 < 16; m++) {
                                    MLIR_OpHandle opm = MLIR_GetBlockOp(ctx, blk, m);
                                    MLIR_OpType tm = MLIR_GetOpType(ctx, opm);
                                    if (tm == OP_TYPE_X64_NOP) continue;
                                    s2++;
                                    if (tm == OP_TYPE_X64_LABEL || tm == OP_TYPE_X64_JMP ||
                                        tm == OP_TYPE_X64_JCC || tm == OP_TYPE_X64_RET ||
                                        tm == OP_TYPE_X64_JTAB_DISPATCH) break;
                                    if (tm == OP_TYPE_X64_STORE_RBP || tm == OP_TYPE_X64_STORE_RBP_SIZED ||
                                        tm == OP_TYPE_X64_STORE_RBP_XMM) {
                                        int32_t offm = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opm) >> 32);
                                        if (offm == off0) break;
                                    }
                                    if (tm == OP_TYPE_X64_LOAD_RBP || tm == OP_TYPE_X64_LOAD_RBP_SIZED ||
                                        tm == OP_TYPE_X64_LOAD_RBP_XMM || tm == OP_TYPE_X64_ALU_RM_RBP ||
                                        tm == OP_TYPE_X64_ADD_RBP_IMM || tm == OP_TYPE_X64_LEA_RBP) {
                                        int32_t offm = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opm) >> 32);
                                        if (offm == off0) { has_other_read = true; break; }
                                    }
                                }
                                if (!has_other_read) {
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                    break;
                                }
                            }
                            if (rk == r0) break;
                            continue;
                        }
                    }
                    if (tk == OP_TYPE_X64_STORE_RBP || tk == OP_TYPE_X64_STORE_RBP_SIZED ||
                        tk == OP_TYPE_X64_STORE_RBP_XMM || tk == OP_TYPE_X64_ADD_RBP_IMM) {
                        int32_t offk = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opk) >> 32);
                        if (offk == off0 || (offk >= off0 - 8 && offk <= off0 + 8)) break;
                        continue;
                    }
                    uint16_t kr = 0, kw = 0;
                    if (!x64_op_regs(ctx, opk, &kr, &kw) || (kw & (uint16_t)(1u << r0)))
                        break;
                }
            }

            // 0o. Stack-slot ALU/CMP/ADD-IMM fusion:
            //     1) load_rbp(d0, off, w) ; alu_ri(ext=0, d0, imm16, w) ; store_rbp(off, d0, w)
            //        (d0 dead, flags dead) -> addl/addq $imm16, off(%rbp/%rsp)
            //     2) load_rbp(d0, off, w) ; alu_ri(ext=7, d0, imm16, w) (d0 dead)
            //        -> cmpl/cmpq $imm16, off(%rbp/%rsp)
            //     3) load_rbp(d0, off, w) ; alu_rr(opc, rm, rr, w) (d0 dead)
            //        -> alu reg, off(%rbp/%rsp) (add/sub/and/or/xor/cmp) or cmp $0, off(%rbp/%rsp)
            if (t0 == OP_TYPE_X64_LOAD_RBP && t1 == OP_TYPE_X64_ALU_RI) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint64_t off_hi = v0 & 0xFFFFFFFF00000000ull;
                uint8_t r1 = (uint8_t)(v1 & 15);
                int ext1 = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 1);
                int32_t imm1 = (int32_t)(uint32_t)(v1 >> 32);
                if (r1 == d0 && w0 == w1 && imm1 >= -32768 && imm1 <= 32767) {
                    if (ext1 == 0) {
                        size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                        if (k < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k)) == OP_TYPE_X64_STORE_RBP) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t r2 = (uint8_t)(v2 & 15);
                            int w2 = (int)((v2 >> 8) & 1);
                            if (r2 == d0 && w2 == w1 && (v2 & 0xFFFFFFFF00000000ull) == off_hi &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0) &&
                                x64_flags_dead_after(ctx, blk, k + 1, n_ops)) {
                                uint64_t nv = (uint64_t)w1 | ((uint64_t)(uint16_t)(int16_t)imm1 << 8) | off_hi;
                                MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_ADD_RBP_IMM, (int64_t)nv);
                                MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }
            if (t0 == OP_TYPE_X64_LOAD_RBP && t1 == OP_TYPE_X64_ALU_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint64_t off_hi = v0 & 0xFFFFFFFF00000000ull;
                uint8_t rm = (uint8_t)(v1 & 15), rr = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                uint8_t opc = (uint8_t)((v1 >> 12) & 0xff);
                if (w0 == w1 && x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                    uint8_t reg_op = 0, mem_opc = 0;
                    if (opc == 0x39 && rm == d0 && rr != d0)      { reg_op = rr; mem_opc = 0x39; }
                    else if (opc == 0x39 && rr == d0 && rm != d0) { reg_op = rm; mem_opc = 0x3B; }
                    else if ((opc == 0x01 || opc == 0x29 || opc == 0x21 || opc == 0x09 || opc == 0x31) &&
                             rr == d0 && rm != d0)                { reg_op = rm; mem_opc = (uint8_t)(opc + 2); }
                    if (mem_opc) {
                        uint64_t nv = (uint64_t)reg_op | ((uint64_t)w1 << 8) | ((uint64_t)mem_opc << 12) | off_hi;
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_ALU_RM_RBP, (int64_t)nv);
                        changed = true;
                        continue;
                    }
                }
            }

            // 0y. Big-endian 16-bit load fusion (SQLite get2byte):
            //     load_mem[_disp](rA, base, 1, 0, D) ; shift_imm(rA, shl=4, w, 8) ;
            //     load_mem_disp(rB, base, 1, 0, D+1) ; alu_rr(or=0x09, dst, src, w)
            //     (where {dst,src}=={rA,rB}, non-dst dead, flags dead)
            //     -> load_mem_disp(dst, base, 2, 0, D) ; shift_imm(dst, rol=0, w=2(16b), 8).
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP) &&
                t1 == OP_TYPE_X64_SHIFT_IMM) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t rA = (uint8_t)(v0 & 15), base = (uint8_t)((v0 >> 4) & 15);
                int nb0 = (int)((v0 >> 8) & 15), sgn0 = (int)((v0 >> 12) & 1);
                int32_t d0 = (t0 == OP_TYPE_X64_LOAD_MEM_DISP) ? (int32_t)(uint32_t)(v0 >> 32) : 0;
                uint8_t r1 = (uint8_t)(v1 & 15);
                int ext1 = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 3);
                uint8_t imm1 = (uint8_t)((v1 >> 12) & 0xff);
                if (nb0 == 1 && !sgn0 && rA != base && r1 == rA && ext1 == 4 && imm1 == 8 && (w1 == 0 || w1 == 1)) {
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    size_t m = (k < n_ops) ? x64_next_live(ctx, blk, k + 1, n_ops) : n_ops;
                    if (m < n_ops &&
                        MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k)) == OP_TYPE_X64_LOAD_MEM_DISP &&
                        MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, m)) == OP_TYPE_X64_ALU_RR) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                        MLIR_OpHandle op3 = MLIR_GetBlockOp(ctx, blk, m);
                        uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                        uint64_t v3 = (uint64_t)MLIR_GetOpInlineI64(ctx, op3);
                        uint8_t rB = (uint8_t)(v2 & 15), base2 = (uint8_t)((v2 >> 4) & 15);
                        int nb2 = (int)((v2 >> 8) & 15), sgn2 = (int)((v2 >> 12) & 1);
                        int32_t d2 = (int32_t)(uint32_t)(v2 >> 32);
                        uint8_t rm = (uint8_t)(v3 & 15), rr = (uint8_t)((v3 >> 4) & 15);
                        uint8_t opc3 = (uint8_t)((v3 >> 12) & 0xff);
                        if (base2 == base && nb2 == 1 && !sgn2 && d2 == d0 + 1 &&
                            opc3 == 0x09 && rA != rB &&
                            ((rm == rA && rr == rB) || (rm == rB && rr == rA)) &&
                            x64_reg_dead_after(ctx, blk, m + 1, n_ops, rr) &&
                            x64_flags_dead_after(ctx, blk, m + 1, n_ops)) {
                            if (d0 == 0) {
                                MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_LOAD_MEM,
                                    (int64_t)rm | ((int64_t)base << 4) | (2ll << 8));
                            } else {
                                MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_LOAD_MEM_DISP,
                                    (int64_t)rm | ((int64_t)base << 4) | (2ll << 8) | ((int64_t)(uint32_t)d0 << 32));
                            }
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_SHIFT_IMM,
                                (int64_t)rm | (0ll << 4) | (2ll << 8) | (8ll << 12));
                            MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op3, OP_TYPE_X64_NOP, 0);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 0x. Fold `mov_rr(d, s, w) ; [movsx(idx, r)] ; store_mem_sib(base, idx, d, nb, sc, disp)`
            //     -> `store_mem_sib(base, idx, s, nb, sc, disp)` when `d` is dead after the store (e.g. interp OP_LT).
            if (t0 == OP_TYPE_X64_MOV_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                if (d0 != s0) {
                    size_t ks = j;
                    MLIR_OpHandle op_st = op1;
                    MLIR_OpType ts = t1;
                    bool s_clob = false;
                    if (ts == OP_TYPE_X64_MOVSX) {
                        uint64_t vm = (uint64_t)MLIR_GetOpInlineI64(ctx, op_st);
                        uint8_t md = (uint8_t)(vm & 15), ms = (uint8_t)((vm >> 4) & 15);
                        if (md == s0 || ms == d0) s_clob = true;
                        ks = x64_next_live(ctx, blk, j + 1, n_ops);
                        if (ks < n_ops) { op_st = MLIR_GetBlockOp(ctx, blk, ks); ts = MLIR_GetOpType(ctx, op_st); }
                        else ts = OP_TYPE_X64_NOP;
                    }
                    if (!s_clob && ts == OP_TYPE_X64_STORE_MEM_SIB) {
                        uint64_t vs = (uint64_t)MLIR_GetOpInlineI64(ctx, op_st);
                        uint8_t sb = (uint8_t)(vs & 15), si = (uint8_t)((vs >> 4) & 15), sv = (uint8_t)((vs >> 8) & 15);
                        int snb = (int)((vs >> 14) & 15);
                        if (sv == d0 && sb != d0 && si != d0 && (w0 == 1 || snb <= 4) &&
                            x64_reg_dead_after(ctx, blk, ks + 1, n_ops, d0)) {
                            uint64_t nvs = (vs & ~(15ull << 8)) | ((uint64_t)s0 << 8);
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op_st, OP_TYPE_X64_STORE_MEM_SIB, (int64_t)nvs);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 0w. Fold `setcc8(cc, rax) ; movzx_eax_al ; [mov_rr(r1, rax)] ; test(cur, cur) ; jcc(e/ne, lbl)`
            //     -> `jcc(cc_new, lbl)` when `rax` (and `r1`) are dead after `jcc` (e.g. sort_comp, luaV_execute).
            if (t0 == OP_TYPE_X64_SETCC8 && t1 == OP_TYPE_X64_MOVZX_EAX_AL) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                int cc0 = (int)(v0 & 15);
                uint8_t r0 = (uint8_t)((v0 >> 4) & 15);
                if (r0 == RAX) {
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    MLIR_OpHandle op_mv = MLIR_INVALID_HANDLE;
                    uint8_t cur = RAX;
                    if (k < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k)) == OP_TYPE_X64_MOV_RR) {
                        MLIR_OpHandle om = MLIR_GetBlockOp(ctx, blk, k);
                        uint64_t vm = (uint64_t)MLIR_GetOpInlineI64(ctx, om);
                        if ((uint8_t)((vm >> 4) & 15) == RAX) {
                            op_mv = om;
                            cur = (uint8_t)(vm & 15);
                            k = x64_next_live(ctx, blk, k + 1, n_ops);
                        }
                    }
                    if (k < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k)) == OP_TYPE_X64_ALU_RR) {
                        MLIR_OpHandle op_tst = MLIR_GetBlockOp(ctx, blk, k);
                        uint64_t vt = (uint64_t)MLIR_GetOpInlineI64(ctx, op_tst);
                        uint8_t rm = (uint8_t)(vt & 15), rr = (uint8_t)((vt >> 4) & 15);
                        uint8_t opc = (uint8_t)((vt >> 12) & 0xff);
                        if (opc == 0x85 && rm == cur && rr == cur) {
                            size_t kj = x64_next_live(ctx, blk, k + 1, n_ops);
                            if (kj < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, kj)) == OP_TYPE_X64_JCC) {
                                MLIR_OpHandle op_jcc = MLIR_GetBlockOp(ctx, blk, kj);
                                uint64_t vj = (uint64_t)MLIR_GetOpInlineI64(ctx, op_jcc);
                                int jcc = (int)(vj & 15);
                                if ((jcc == CC_E || jcc == CC_NE) &&
                                    x64_reg_dead_after(ctx, blk, kj + 1, n_ops, RAX) &&
                                    (cur == RAX || x64_reg_dead_after(ctx, blk, kj + 1, n_ops, cur))) {
                                    int ncc = (jcc == CC_NE) ? cc0 : (cc0 ^ 1);
                                    uint64_t nvj = (vj & ~15ull) | (uint64_t)(ncc & 15);
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                    if (op_mv != MLIR_INVALID_HANDLE) MLIR_RewriteVoidInlineI64(ctx, op_mv, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op_tst, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op_jcc, OP_TYPE_X64_JCC, (int64_t)nvj);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 0u. 16-bit read-modify-write fusion on SIB address (e.g. CoreMark `matrix_add_const`):
            //     lea_sib(p, base, idx, sc, disp) ; load_mem(r, p, 2B) ; (alu_rr(add/sub, r, s) | lea_sib(r2, r, s, 0)) ;
            //     [mov r3, r2] ; [and $0xffff, r3] ; [mov r4, r3] ; store_mem(p, r_final, 2B)
            //     -> addw/subw %sw, disp(%base,%idx,sc) (4-7 insns -> 1 insn!)
            if (t0 == OP_TYPE_X64_LEA_SIB && t1 == OP_TYPE_X64_LOAD_MEM) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t p0 = (uint8_t)(v0 & 15), base0 = (uint8_t)((v0 >> 4) & 15), idx0 = (uint8_t)((v0 >> 8) & 15);
                int sc0 = (int)((v0 >> 12) & 3), is32_0 = (int)((v0 >> 14) & 1);
                int32_t disp0 = (int32_t)(uint32_t)(v0 >> 32);
                uint8_t d1 = (uint8_t)(v1 & 15), b1 = (uint8_t)((v1 >> 4) & 15);
                int nb1 = (int)((v1 >> 8) & 15);
                if (!is32_0 && b1 == p0 && nb1 == 2 && d1 != p0 && d1 != base0 && d1 != idx0) {
                    size_t k2 = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (k2 < n_ops) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k2);
                        MLIR_OpType t2 = MLIR_GetOpType(ctx, op2);
                        uint8_t res2 = 255, rr2 = 255, opc2 = 0;
                        if (t2 == OP_TYPE_X64_ALU_RR) {
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t rm2 = (uint8_t)(v2 & 15), s2 = (uint8_t)((v2 >> 4) & 15);
                            uint8_t o2 = (uint8_t)((v2 >> 12) & 0xff);
                            if ((o2 == 0x01 || o2 == 0x29) && rm2 == d1 && s2 != d1 && s2 != p0) {
                                res2 = d1; rr2 = s2; opc2 = o2;
                            }
                        } else if (t2 == OP_TYPE_X64_LEA_SIB) {
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t ld2 = (uint8_t)(v2 & 15), lb2 = (uint8_t)((v2 >> 4) & 15), li2 = (uint8_t)((v2 >> 8) & 15);
                            int lsc2 = (int)((v2 >> 12) & 3);
                            int32_t ldisp2 = (int32_t)(uint32_t)(v2 >> 32);
                            if (lsc2 == 0 && ldisp2 == 0 && ld2 != p0) {
                                if (lb2 == d1 && li2 != d1 && li2 != p0)      { res2 = ld2; rr2 = li2; opc2 = 0x01; }
                                else if (li2 == d1 && lb2 != d1 && lb2 != p0) { res2 = ld2; rr2 = lb2; opc2 = 0x01; }
                            }
                        }
                        if (opc2 != 0) {
                            size_t ks = x64_next_live(ctx, blk, k2 + 1, n_ops);
                            MLIR_OpHandle op_mv1 = MLIR_INVALID_HANDLE, op_and = MLIR_INVALID_HANDLE, op_mv2 = MLIR_INVALID_HANDLE;
                            uint8_t cur_reg = res2;
                            uint8_t dead_regs[4]; int n_dead = 0;
                            dead_regs[n_dead++] = p0;
                            dead_regs[n_dead++] = d1;
                            if (res2 != d1) dead_regs[n_dead++] = res2;
                            if (ks < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, ks)) == OP_TYPE_X64_MOV_RR) {
                                MLIR_OpHandle om = MLIR_GetBlockOp(ctx, blk, ks);
                                uint64_t vm = (uint64_t)MLIR_GetOpInlineI64(ctx, om);
                                if ((uint8_t)((vm >> 4) & 15) == cur_reg && (uint8_t)(vm & 15) != p0) {
                                    op_mv1 = om;
                                    cur_reg = (uint8_t)(vm & 15);
                                    if (n_dead < 4) dead_regs[n_dead++] = cur_reg;
                                    ks = x64_next_live(ctx, blk, ks + 1, n_ops);
                                }
                            }
                            if (ks < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, ks)) == OP_TYPE_X64_ALU_RI) {
                                MLIR_OpHandle oa = MLIR_GetBlockOp(ctx, blk, ks);
                                uint64_t va = (uint64_t)MLIR_GetOpInlineI64(ctx, oa);
                                if ((uint8_t)(va & 15) == cur_reg && ((va >> 4) & 7) == 4 &&
                                    (uint32_t)(va >> 32) == 0xffffu) {
                                    op_and = oa;
                                    ks = x64_next_live(ctx, blk, ks + 1, n_ops);
                                }
                            }
                            if (ks < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, ks)) == OP_TYPE_X64_MOV_RR) {
                                MLIR_OpHandle om = MLIR_GetBlockOp(ctx, blk, ks);
                                uint64_t vm = (uint64_t)MLIR_GetOpInlineI64(ctx, om);
                                if ((uint8_t)((vm >> 4) & 15) == cur_reg && (uint8_t)(vm & 15) != p0) {
                                    op_mv2 = om;
                                    cur_reg = (uint8_t)(vm & 15);
                                    if (n_dead < 4) dead_regs[n_dead++] = cur_reg;
                                    ks = x64_next_live(ctx, blk, ks + 1, n_ops);
                                }
                            }
                            if (ks < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, ks)) == OP_TYPE_X64_STORE_MEM) {
                                MLIR_OpHandle op_st = MLIR_GetBlockOp(ctx, blk, ks);
                                uint64_t vs = (uint64_t)MLIR_GetOpInlineI64(ctx, op_st);
                                if ((uint8_t)(vs & 15) == p0 && (uint8_t)((vs >> 4) & 15) == cur_reg &&
                                    (int)((vs >> 8) & 15) == 2 &&
                                    x64_flags_dead_after(ctx, blk, ks + 1, n_ops)) {
                                    bool all_dead = true;
                                    for (int di = 0; di < n_dead; di++) {
                                        if (!x64_reg_dead_after(ctx, blk, ks + 1, n_ops, dead_regs[di])) {
                                            all_dead = false; break;
                                        }
                                    }
                                    if (all_dead) {
                                        uint64_t nv = (uint64_t)base0 | ((uint64_t)idx0 << 4) | ((uint64_t)rr2 << 8) |
                                                      ((uint64_t)sc0 << 12) | (1ull << 15) | ((uint64_t)opc2 << 16) |
                                                      ((uint64_t)(uint32_t)disp0 << 32);
                                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_ALU_MR_SIB, (int64_t)nv);
                                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                        MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                                        if (op_mv1 != MLIR_INVALID_HANDLE) MLIR_RewriteVoidInlineI64(ctx, op_mv1, OP_TYPE_X64_NOP, 0);
                                        if (op_and != MLIR_INVALID_HANDLE) MLIR_RewriteVoidInlineI64(ctx, op_and, OP_TYPE_X64_NOP, 0);
                                        if (op_mv2 != MLIR_INVALID_HANDLE) MLIR_RewriteVoidInlineI64(ctx, op_mv2, OP_TYPE_X64_NOP, 0);
                                        MLIR_RewriteVoidInlineI64(ctx, op_st, OP_TYPE_X64_NOP, 0);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 0u2. Fold `lea_sib(p, base, idx, sc, disp0) ; load_mem[_disp](d, p, nb, sgn, disp1)`
            //      -> `load_mem_sib(d, base, idx, sc, nb, sgn, disp0+disp1)` (when `p == d` or `p` dead),
            //      and `lea_sib(p, base, idx, sc, disp0) ; store_mem[_disp](p, val, nb, disp1)`
            //      -> `store_mem_sib(base, idx, val, sc, nb, disp0+disp1)` (when `val != p` and `p` dead).
            if (t0 == OP_TYPE_X64_LEA_SIB &&
                (t1 == OP_TYPE_X64_LOAD_MEM || t1 == OP_TYPE_X64_LOAD_MEM_DISP ||
                 t1 == OP_TYPE_X64_STORE_MEM || t1 == OP_TYPE_X64_STORE_MEM_DISP)) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t p0 = (uint8_t)(v0 & 15), base0 = (uint8_t)((v0 >> 4) & 15), idx0 = (uint8_t)((v0 >> 8) & 15);
                int sc0 = (int)((v0 >> 12) & 3), is32_0 = (int)((v0 >> 14) & 1);
                int64_t disp0 = (int64_t)(int32_t)(uint32_t)(v0 >> 32);
                if (!is32_0 && idx0 != RSP) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    if (t1 == OP_TYPE_X64_LOAD_MEM || t1 == OP_TYPE_X64_LOAD_MEM_DISP) {
                        uint8_t d1 = (uint8_t)(v1 & 15), b1 = (uint8_t)((v1 >> 4) & 15);
                        int nb1 = (int)((v1 >> 8) & 15), sgn1 = (int)((v1 >> 12) & 1);
                        int64_t disp1 = (t1 == OP_TYPE_X64_LOAD_MEM_DISP) ? (int64_t)(int32_t)(uint32_t)(v1 >> 32) : 0;
                        int64_t sum = disp0 + disp1;
                        if (b1 == p0 && sum >= -2147483648ll && sum <= 2147483647ll &&
                            (p0 == d1 || x64_reg_dead_after(ctx, blk, j + 1, n_ops, p0))) {
                            uint64_t nv = (uint64_t)d1 | ((uint64_t)base0 << 4) | ((uint64_t)idx0 << 8) |
                                          ((uint64_t)sc0 << 12) | ((uint64_t)nb1 << 16) | ((uint64_t)sgn1 << 20) |
                                          ((uint64_t)(uint32_t)(int32_t)sum << 32);
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM_SIB, (int64_t)nv);
                            changed = true;
                            continue;
                        }
                    } else {
                        uint8_t b1 = (uint8_t)(v1 & 15), val1 = (uint8_t)((v1 >> 4) & 15);
                        int nb1 = (int)((v1 >> 8) & 15);
                        int64_t disp1 = (t1 == OP_TYPE_X64_STORE_MEM_DISP) ? (int64_t)(int32_t)(uint32_t)(v1 >> 32) : 0;
                        int64_t sum = disp0 + disp1;
                        if (b1 == p0 && val1 != p0 && sum >= -2147483648ll && sum <= 2147483647ll &&
                            x64_reg_dead_after(ctx, blk, j + 1, n_ops, p0)) {
                            uint64_t nv = (uint64_t)base0 | ((uint64_t)idx0 << 4) | ((uint64_t)val1 << 8) |
                                          ((uint64_t)sc0 << 12) | ((uint64_t)nb1 << 16) |
                                          ((uint64_t)(uint32_t)(int32_t)sum << 32);
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM_SIB, (int64_t)nv);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 0v. Fold `load_mem[_disp](d, base, nb=1/2, sx=0) ; shl $24/$16, d(32) ; sar $24/$16, d(32)`
            //     -> `load_mem[_disp](d, base, nb=1/2, sx=1)` (e.g. sqlite3VdbeSerialGet signed byte load!).
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP) &&
                t1 == OP_TYPE_X64_SHIFT_IMM) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15);
                int nb0 = (int)((v0 >> 8) & 15), sx0 = (int)((v0 >> 12) & 1);
                uint8_t r1 = (uint8_t)(v1 & 15);
                int ext1 = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 1);
                uint8_t sh1 = (uint8_t)((v1 >> 12) & 0xff);
                if (!sx0 && r1 == d0 && ext1 == 4 && w1 == 0 &&
                    ((nb0 == 1 && sh1 == 24) || (nb0 == 2 && sh1 == 16))) {
                    size_t k2 = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (k2 < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k2)) == OP_TYPE_X64_SHIFT_IMM) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k2);
                        uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                        if ((uint8_t)(v2 & 15) == d0 && ((v2 >> 4) & 7) == 7 &&
                            ((v2 >> 8) & 1) == 0 && (uint8_t)((v2 >> 12) & 0xff) == sh1 &&
                            x64_flags_dead_after(ctx, blk, k2 + 1, n_ops)) {
                            MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)(v0 | (1ull << 12)));
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 0t. Fold `mov_rr(d, s, w) ; add_rr(d, r2, w)` (flags dead, r2 != d)
            //     -> `lea_sib(d, base=s, idx=r2, scale=0, is_32=!w, disp=0)` (3-address add!).
            if (t0 == OP_TYPE_X64_MOV_RR && t1 == OP_TYPE_X64_ALU_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint8_t rm1 = (uint8_t)(v1 & 15), rr1 = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                uint8_t opc1 = (uint8_t)((v1 >> 12) & 0xff);
                if (opc1 == 0x01 && rm1 == d0 && rr1 != d0 && w0 == w1 &&
                    x64_flags_dead_after(ctx, blk, j + 1, n_ops)) {
                    uint8_t breg = s0, ireg = rr1;
                    // Avoid RSP as index (invalid SIB) and avoid RBP/R13 as base with disp=0
                    // (forces disp8=0 -> 3-component slow LEA on Intel).
                    if ((ireg == RSP || breg == RBP || breg == R13) &&
                        breg != RSP && ireg != RBP && ireg != R13) {
                        uint8_t t = breg; breg = ireg; ireg = t;
                    }
                    if (ireg != RSP && breg != RBP && breg != R13) {
                        uint64_t nv = (uint64_t)d0 | ((uint64_t)breg << 4) | ((uint64_t)ireg << 8) |
                                      ((uint64_t)(w0 == 0 ? 1 : 0) << 14);
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LEA_SIB, (int64_t)nv);
                        changed = true;
                        continue;
                    }
                }
            }

            // 0l. Fold `mov_rr(d, s, w) ; and(d, imm, w)` (when `d` is dead after `and`)
            //     -> `test_ri(s, imm, w)` (eliminates copy on non-destructive bit-tests!).
            if (t0 == OP_TYPE_X64_MOV_RR && t1 == OP_TYPE_X64_ALU_RI) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint8_t rm1 = (uint8_t)(v1 & 15);
                int ext1 = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 1);
                uint32_t imm1 = (uint32_t)(v1 >> 32);
                if (rm1 == d0 && ext1 == 4 && w0 == w1 &&
                    x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                    uint64_t nv = (uint64_t)s0 | ((uint64_t)w1 << 8) | ((uint64_t)imm1 << 32);
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_TEST_RI, (int64_t)nv);
                    changed = true;
                    continue;
                }
            }

            // 0p. Byte read-modify-write immediate fusion:
            //     load_mem[_disp](d0, base, nb=1, disp) ; alu_ri(ext=0/1/4/6, d0, imm) ;
            //     store_mem[_disp](base, d0, nb=1, disp) (d0 dead, flags dead)
            //     -> addb/orb/andb/xorb $imm8, disp(%base) (opcode 0x80 /ext)
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP) &&
                t1 == OP_TYPE_X64_ALU_RI) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15), base0 = (uint8_t)((v0 >> 4) & 15);
                int nb0 = (int)((v0 >> 8) & 15);
                int32_t disp0 = (t0 == OP_TYPE_X64_LOAD_MEM_DISP) ? (int32_t)(uint32_t)(v0 >> 32) : 0;
                uint8_t r1 = (uint8_t)(v1 & 15);
                int ext1 = (int)((v1 >> 4) & 7);
                uint8_t imm8 = (uint8_t)((v1 >> 32) & 0xffu);
                if (nb0 == 1 && r1 == d0 && d0 != base0 &&
                    (ext1 == 0 || ext1 == 1 || ext1 == 4 || ext1 == 6)) {
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (k < n_ops) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                        MLIR_OpType t2 = MLIR_GetOpType(ctx, op2);
                        if (t2 == OP_TYPE_X64_STORE_MEM || t2 == OP_TYPE_X64_STORE_MEM_DISP) {
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t base2 = (uint8_t)(v2 & 15), val2 = (uint8_t)((v2 >> 4) & 15);
                            int nb2 = (int)((v2 >> 8) & 15);
                            int32_t disp2 = (t2 == OP_TYPE_X64_STORE_MEM_DISP) ? (int32_t)(uint32_t)(v2 >> 32) : 0;
                            if (base2 == base0 && val2 == d0 && nb2 == 1 && disp2 == disp0 &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0) &&
                                x64_flags_dead_after(ctx, blk, k + 1, n_ops)) {
                                uint64_t nv = (uint64_t)base0 | ((uint64_t)ext1 << 4) |
                                              ((uint64_t)imm8 << 8) | ((uint64_t)(uint32_t)disp0 << 32);
                                MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_ALU_MEM_DISP_IMM8, (int64_t)nv);
                                MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }

            // 0n. Fold `load_mem[_disp](d, base, nb=1/2/4, disp) ; test_ri/and(d, imm8)`
            //     (when `d` is dead after test/and and `imm` fits in 0..255) -> `testb $imm8, disp(%base)`!
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP) &&
                (t1 == OP_TYPE_X64_TEST_RI || t1 == OP_TYPE_X64_ALU_RI)) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15), base0 = (uint8_t)((v0 >> 4) & 15);
                int nb0 = (int)((v0 >> 8) & 15);
                int32_t disp0 = (t0 == OP_TYPE_X64_LOAD_MEM_DISP) ? (int32_t)(uint32_t)(v0 >> 32) : 0;
                uint8_t r1 = (uint8_t)(v1 & 15);
                bool is_test_or_and = (t1 == OP_TYPE_X64_TEST_RI) || (((v1 >> 4) & 7) == 4);
                uint32_t imm1 = (uint32_t)(v1 >> 32);
                if (is_test_or_and && r1 == d0 &&
                    (nb0 == 1 || nb0 == 2 || nb0 == 4 || nb0 == 8) &&
                    imm1 <= 0x7fu &&
                    x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                    uint64_t nv = (uint64_t)base0 | ((uint64_t)imm1 << 8) | ((uint64_t)(uint32_t)disp0 << 32);
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_TEST_MEM_DISP_IMM8, (int64_t)nv);
                    changed = true;
                    continue;
                }
            }

            // 0m. Intra-block redundant `movsx d, s, bits` elimination (<=6 ops apart, d & s untouched).
            if (t0 == OP_TYPE_X64_MOVSX) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int seen_m = 0;
                for (size_t k = i + 1; k < n_ops && seen_m < 6; k++) {
                    MLIR_OpHandle opk = MLIR_GetBlockOp(ctx, blk, k);
                    MLIR_OpType tk = MLIR_GetOpType(ctx, opk);
                    if (tk == OP_TYPE_X64_NOP) continue;
                    seen_m++;
                    if (tk == OP_TYPE_X64_MOVSX && (uint64_t)MLIR_GetOpInlineI64(ctx, opk) == v0) {
                        MLIR_RewriteVoidInlineI64(ctx, opk, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                    uint16_t kr = 0, kw = 0;
                    if (!x64_op_regs(ctx, opk, &kr, &kw) ||
                        (kw & (uint16_t)((1u << d0) | (1u << s0))))
                        break;
                }
            }

            // 0k. Fold `shl $1/2/3, idx` (64-bit) into an immediately following scale==0
            //     SIB memory op (`LOAD_MEM_SIB`, `STORE_MEM_SIB`, `ALU_RM_SIB`, `LEA_SIB`)
            //     when `idx` is dead after the SIB op (e.g. qsort `a[j] > pivot`).
            if (t0 == OP_TYPE_X64_SHIFT_IMM &&
                (t1 == OP_TYPE_X64_LOAD_MEM_SIB || t1 == OP_TYPE_X64_STORE_MEM_SIB ||
                 t1 == OP_TYPE_X64_ALU_RM_SIB || t1 == OP_TYPE_X64_LEA_SIB)) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t sr = (uint8_t)(v0 & 15);
                int ext = (int)((v0 >> 4) & 7), sw = (int)((v0 >> 8) & 1);
                uint8_t sh = (uint8_t)((v0 >> 12) & 0xff);
                if (ext == 4 && sw == 1 && sh >= 1 && sh <= 3) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    bool base_in_hi = (t1 == OP_TYPE_X64_LOAD_MEM_SIB || t1 == OP_TYPE_X64_ALU_RM_SIB || t1 == OP_TYPE_X64_LEA_SIB);
                    uint8_t base1 = base_in_hi ? (uint8_t)((v1 >> 4) & 15) : (uint8_t)(v1 & 15);
                    uint8_t idx1  = base_in_hi ? (uint8_t)((v1 >> 8) & 15) : (uint8_t)((v1 >> 4) & 15);
                    int sc1 = (int)((v1 >> 12) & 3);
                    if (t1 == OP_TYPE_X64_LEA_SIB && ((v1 >> 14) & 1)) sc1 = -1;
                    uint8_t dst1 = base_in_hi ? (uint8_t)(v1 & 15) : (uint8_t)((v1 >> 8) & 15);
                    bool swap_bi = (sc1 == 0 && base1 == sr && idx1 != sr && sr != RSP);
                    if (swap_bi) { uint8_t tmp = base1; base1 = idx1; idx1 = tmp; }
                    bool idx_clobbered = (t1 == OP_TYPE_X64_LOAD_MEM_SIB || t1 == OP_TYPE_X64_LEA_SIB) && dst1 == sr;
                    if (sc1 == 0 && idx1 == sr && base1 != sr && sr != RSP &&
                        (t1 != OP_TYPE_X64_STORE_MEM_SIB || dst1 != sr) &&
                        (t1 != OP_TYPE_X64_ALU_RM_SIB || dst1 != sr) &&
                        (idx_clobbered || x64_reg_dead_after(ctx, blk, j + 1, n_ops, sr)) &&
                        (t1 == OP_TYPE_X64_ALU_RM_SIB || x64_flags_dead_after(ctx, blk, j + 1, n_ops))) {
                        uint64_t nv1 = v1;
                        if (swap_bi) {
                            if (base_in_hi)
                                nv1 = (nv1 & ~(0xffull << 4)) | ((uint64_t)base1 << 4) | ((uint64_t)idx1 << 8);
                            else
                                nv1 = (nv1 & ~0xffull) | (uint64_t)base1 | ((uint64_t)idx1 << 4);
                        }
                        nv1 = (nv1 & ~(3ull << 12)) | ((uint64_t)sh << 12);
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, t1, (int64_t)nv1);
                        changed = true;
                        continue;
                    }
                }
            }

            // 0j. Load/movsx-into-copy folding:
            //     load_mem*(d0, ...) ; mov_rr(d1, d0, w) (d0 dead after mov) -> load_mem*(d1, ...)
            //     movsx(d0, s0, bits) ; mov_rr(d1, d0, 1) (d0 dead after mov) -> movsx(d1, s0, bits)
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP ||
                 t0 == OP_TYPE_X64_LOAD_MEM_SIB || t0 == OP_TYPE_X64_MOVSX) &&
                t1 == OP_TYPE_X64_MOV_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15);
                uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                bool ext_ok;
                if (t0 == OP_TYPE_X64_MOVSX) {
                    ext_ok = (w1 == 1);
                } else {
                    int nb  = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (int)((v0 >> 16) & 15) : (int)((v0 >> 8) & 15);
                    int sgn = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (int)((v0 >> 20) & 1)  : (int)((v0 >> 12) & 1);
                    ext_ok = (w1 == 1) || (!sgn && nb <= 4);
                }
                if (s1 == d0 && ext_ok && (d1 == d0 || x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0))) {
                    uint64_t nv0 = (v0 & ~15ull) | (uint64_t)d1;
                    MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
            }

            // 0i. Redundant `and $0xff` / `and $0xffff` after 1B/2B load:
            //     load_mem*(d, ..., nb=1/2, sgn=0/1) ; and d, (0xff / 0xffff) (flags dead)
            //     -> clear sgn (if set, turning movsbq/movswq into movzbq/movzwq) & nop `and`.
            if ((t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP || t0 == OP_TYPE_X64_LOAD_MEM_SIB) &&
                (t1 == OP_TYPE_X64_ALU_RI || t1 == OP_TYPE_X64_AND_EAX_IMM)) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15);
                int nb  = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (int)((v0 >> 16) & 15) : (int)((v0 >> 8) & 15);
                int sgn_sh = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? 20 : 12;
                int sgn = (int)((v0 >> sgn_sh) & 1);
                uint8_t rm1; int ext1; int32_t imm1;
                if (t1 == OP_TYPE_X64_AND_EAX_IMM) {
                    rm1 = RAX; ext1 = 4; imm1 = (int32_t)MLIR_GetOpInlineI64(ctx, op1);
                } else {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    rm1 = (uint8_t)(v1 & 15);
                    ext1 = (int)((v1 >> 4) & 7);
                    imm1 = (int32_t)(uint32_t)(v1 >> 32);
                }
                if (rm1 == d0 && ext1 == 4 &&
                    ((nb == 1 && imm1 == 0xff) || (nb == 2 && imm1 == 0xffff)) &&
                    x64_flags_dead_after(ctx, blk, j + 1, n_ops)) {
                    if (sgn) {
                        v0 &= ~(1ull << sgn_sh);
                        MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)v0);
                    }
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
            }

            // 0e. Redundant `test d0, d0` after flag-setting `add/sub/and/or/xor d0, ...`:
            //     `and $mask, r ; test r, r ; je/jne` -> `and $mask, r ; je/jne`.
            if ((t0 == OP_TYPE_X64_ALU_RI || t0 == OP_TYPE_X64_ALU_RR) && t1 == OP_TYPE_X64_ALU_RR) {
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t rm1 = (uint8_t)(v1 & 15), rr1 = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                uint8_t opc1 = (uint8_t)((v1 >> 12) & 0xff);
                if (opc1 == 0x85 && rm1 == rr1) {
                    uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                    uint8_t d0 = (uint8_t)(v0 & 15);
                    int w0 = (int)((v0 >> 8) & 1);
                    bool ok_alu = false, is_logic = false;
                    if (t0 == OP_TYPE_X64_ALU_RI) {
                        int ext = (int)((v0 >> 4) & 7);
                        if (ext == 0 || ext == 5) ok_alu = true;
                        else if (ext == 1 || ext == 4 || ext == 6) { ok_alu = true; is_logic = true; }
                    } else {
                        uint8_t opc0 = (uint8_t)((v0 >> 12) & 0xff);
                        if (opc0 == 0x01 || opc0 == 0x29) ok_alu = true;
                        else if (opc0 == 0x09 || opc0 == 0x21 || opc0 == 0x31) { ok_alu = true; is_logic = true; }
                    }
                    if (ok_alu && d0 == rm1 && w0 == w1) {
                        size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                        if (k < n_ops) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                            MLIR_OpType t2 = MLIR_GetOpType(ctx, op2);
                            if (t2 == OP_TYPE_X64_JCC) {
                                uint8_t cc = (uint8_t)(MLIR_GetOpInlineI64(ctx, op2) & 0xff);
                                if (cc == CC_E || cc == CC_NE ||
                                    (is_logic && (cc == CC_L || cc == CC_GE || cc == CC_LE || cc == CC_G))) {
                                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 0p2. Dead sign-extension shifts before narrow zero-mask:
            //      shl $24/$16, r0(32) ; sar $24/$16, r0(32) ; [mov r1, r0 (r0 dead)] ; and $0xff/$0xffff, cur_r
            //      -> nop both shifts (upper sign bits are immediately masked off by `and`).
            if (t0 == OP_TYPE_X64_SHIFT_IMM && t1 == OP_TYPE_X64_SHIFT_IMM) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t r0 = (uint8_t)(v0 & 15), r1 = (uint8_t)(v1 & 15);
                int ext0 = (int)((v0 >> 4) & 7), ext1 = (int)((v1 >> 4) & 7);
                int w0 = (int)((v0 >> 8) & 1), w1 = (int)((v1 >> 8) & 1);
                int sh0 = (int)((v0 >> 12) & 0xff), sh1 = (int)((v1 >> 12) & 0xff);
                if (r0 == r1 && ext0 == 4 /*shl*/ && ext1 == 7 /*sar*/ &&
                    w0 == 0 && w1 == 0 && sh0 == sh1 && (sh0 == 24 || sh0 == 16)) {
                    int32_t want_mask = (sh0 == 24) ? 0xff : 0xffff;
                    uint8_t cur_r = r0;
                    size_t ak = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (ak < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, ak)) == OP_TYPE_X64_MOV_RR) {
                        uint64_t vm = (uint64_t)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, ak));
                        uint8_t dm = (uint8_t)(vm & 15), sm = (uint8_t)((vm >> 4) & 15);
                        if (sm == r0 && x64_reg_dead_after(ctx, blk, ak + 1, n_ops, r0)) {
                            cur_r = dm;
                            ak = x64_next_live(ctx, blk, ak + 1, n_ops);
                        }
                    }
                    if (ak < n_ops) {
                        MLIR_OpHandle opa = MLIR_GetBlockOp(ctx, blk, ak);
                        MLIR_OpType ta = MLIR_GetOpType(ctx, opa);
                        bool match_and = false;
                        if (ta == OP_TYPE_X64_AND_EAX_IMM && cur_r == RAX &&
                            (int32_t)MLIR_GetOpInlineI64(ctx, opa) == want_mask) {
                            match_and = true;
                        } else if (ta == OP_TYPE_X64_ALU_RI) {
                            uint64_t va = (uint64_t)MLIR_GetOpInlineI64(ctx, opa);
                            if ((uint8_t)(va & 15) == cur_r && ((va >> 4) & 7) == 4 &&
                                (int32_t)(uint32_t)(va >> 32) == want_mask)
                                match_and = true;
                        }
                        if (match_and) {
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 0q. Dead narrow-mask elimination before narrow store:
            //     and $0xff/$0xffff, r0 ; [mov r, r0 (dead r0)] ; store_mem*(base, r, nb=1/2)
            //     -> eliminate the redundant `and` (and dead `mov` if `r` is dead after store).
            if (t0 == OP_TYPE_X64_AND_EAX_IMM || t0 == OP_TYPE_X64_ALU_RI) {
                uint8_t src_r0 = RAX;
                int64_t mask = 0;
                bool is_and_imm = false;
                if (t0 == OP_TYPE_X64_AND_EAX_IMM) {
                    mask = MLIR_GetOpInlineI64(ctx, op0);
                    is_and_imm = true;
                } else {
                    uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                    if (((v0 >> 4) & 7) == 4 /*and*/) {
                        src_r0 = (uint8_t)(v0 & 15);
                        mask = (int64_t)(uint32_t)(v0 >> 32);
                        is_and_imm = true;
                    }
                }
                int req_nb = is_and_imm ? ((mask == 0xff) ? 1 : (mask == 0xffff) ? 2 : 0) : 0;
                if (req_nb != 0) {
                    uint8_t cur_r = src_r0;
                    size_t st_idx = j;
                    MLIR_OpHandle st_op = op1;
                    MLIR_OpType st_ty = t1;
                    bool has_mov = false;
                    if (t1 == OP_TYPE_X64_MOV_RR) {
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                        if (s1 == src_r0 && x64_reg_dead_after(ctx, blk, j + 1, n_ops, src_r0)) {
                            cur_r = d1;
                            has_mov = true;
                            st_idx = x64_next_live(ctx, blk, j + 1, n_ops);
                            if (st_idx < n_ops) {
                                st_op = MLIR_GetBlockOp(ctx, blk, st_idx);
                                st_ty = MLIR_GetOpType(ctx, st_op);
                            } else {
                                st_ty = OP_TYPE_X64_NOP;
                            }
                        }
                    }
                    if (st_ty == OP_TYPE_X64_STORE_MEM || st_ty == OP_TYPE_X64_STORE_MEM_DISP) {
                        uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, st_op);
                        uint8_t base = (uint8_t)(sv & 15), val = (uint8_t)((sv >> 4) & 15);
                        int snb = (int)((sv >> 8) & 15);
                        if (val == cur_r && base != cur_r && snb == req_nb &&
                            x64_reg_dead_after(ctx, blk, st_idx + 1, n_ops, cur_r)) {
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            if (has_mov && base != src_r0) {
                                MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                sv = (sv & ~0xf0ull) | ((uint64_t)src_r0 << 4);
                                MLIR_RewriteVoidInlineI64(ctx, st_op, st_ty, (int64_t)sv);
                            }
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // 0s. Redundant immediate load elimination:
            //     mov_ri32(r0, imm0, w0) ; ... (up to 16 ops not writing r0, no label/call/jmp/jcc) ;
            //     mov_ri32(r0, imm0, w0) -> nop the second mov_ri32!
            //     Eliminates hundreds of repeated `xor %r11d, %r11d` in struct zero-init sequences.
            if (t0 == OP_TYPE_X64_MOV_RI32) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t r0 = (uint8_t)(v0 & 15);
                int seen = 0;
                for (size_t k = j; k < n_ops && seen < 16; k++) {
                    MLIR_OpHandle opk = MLIR_GetBlockOp(ctx, blk, k);
                    MLIR_OpType tk = MLIR_GetOpType(ctx, opk);
                    if (tk == OP_TYPE_X64_NOP) continue;
                    seen++;
                    if (tk == OP_TYPE_X64_MOV_RI32) {
                        uint64_t vk = (uint64_t)MLIR_GetOpInlineI64(ctx, opk);
                        if (vk == v0) {
                            MLIR_RewriteVoidInlineI64(ctx, opk, OP_TYPE_X64_NOP, 0);
                            changed = true;
                            continue;
                        }
                    }
                    uint16_t kr = 0, kw = 0;
                    if (!x64_op_regs(ctx, opk, &kr, &kw) || (kw & (uint16_t)(1u << r0)))
                        break;
                }
            }

            // 1. Store-to-load forwarding on stack slots:
            //    store_rbp [rbp-off], r1 (w1) ; load_rbp r2, [rbp-off] (w2) -> mov r2, r1 (or nop)
            if (t0 == OP_TYPE_X64_STORE_RBP && t1 == OP_TYPE_X64_LOAD_RBP) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                int32_t off0 = (int32_t)(uint32_t)(v0 >> 32);
                int32_t off1 = (int32_t)(uint32_t)(v1 >> 32);
                int w0 = (int)((v0 >> 8) & 1), w1 = (int)((v1 >> 8) & 1);
                if (off0 == off1 && (w0 == w1 || (w0 == 1 && w1 == 0))) {
                    uint8_t r1 = (uint8_t)(v0 & 15), r2 = (uint8_t)(v1 & 15);
                    if (r1 == r2 && w0 == w1)
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                    else
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_MOV_RR,
                            (int64_t)r2 | ((int64_t)r1 << 4) | ((int64_t)w1 << 8));
                    if ((v0 >> 9) & 1) {
                        bool has_other_read = false;
                        int s2 = 0;
                        for (size_t m = j + 1; m < n_ops && s2 < 16; m++) {
                            MLIR_OpHandle opm = MLIR_GetBlockOp(ctx, blk, m);
                            MLIR_OpType tm = MLIR_GetOpType(ctx, opm);
                            if (tm == OP_TYPE_X64_NOP) continue;
                            s2++;
                            if (tm == OP_TYPE_X64_LABEL || tm == OP_TYPE_X64_JMP ||
                                tm == OP_TYPE_X64_JCC || tm == OP_TYPE_X64_RET ||
                                tm == OP_TYPE_X64_JTAB_DISPATCH) break;
                            if (tm == OP_TYPE_X64_STORE_RBP || tm == OP_TYPE_X64_STORE_RBP_SIZED ||
                                tm == OP_TYPE_X64_STORE_RBP_XMM) {
                                int32_t offm = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opm) >> 32);
                                if (offm == off0) break;
                            }
                            if (tm == OP_TYPE_X64_LOAD_RBP || tm == OP_TYPE_X64_LOAD_RBP_SIZED ||
                                tm == OP_TYPE_X64_LOAD_RBP_XMM || tm == OP_TYPE_X64_ALU_RM_RBP ||
                                tm == OP_TYPE_X64_ADD_RBP_IMM || tm == OP_TYPE_X64_LEA_RBP) {
                                int32_t offm = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opm) >> 32);
                                if (offm == off0) { has_other_read = true; break; }
                            }
                        }
                        if (!has_other_read)
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    }
                    changed = true;
                    continue;
                }
            }
            // 1b. Copy propagation into IMUL_RR:
            //     mov r1, r0 (w0) ; imul dst, r1 (w1, r1 != dst, r1 dead) -> imul dst, r0
            if (t0 == OP_TYPE_X64_MOV_RR && t1 == OP_TYPE_X64_IMUL_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                if (d0 == s1 && d0 != d1 && (w0 >= w1) &&
                    x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_IMUL_RR,
                        (int64_t)d1 | ((int64_t)s0 << 4) | ((int64_t)w1 << 8));
                    changed = true;
                    continue;
                }
            }
            // 1d. SETCC_AL -> CMOVCC / JCC fusion across flag-preserving ops:
            if (t0 == OP_TYPE_X64_SETCC_AL) {
                int cc0 = (int)(MLIR_GetOpInlineI64(ctx, op0) & 15);
                uint8_t cr = RAX;
                size_t mov_idx = (size_t)-1;
                size_t scan_start = j;
                if (t1 == OP_TYPE_X64_MOV_RR) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                    if (s1 == RAX && d1 != RAX && x64_reg_dead_after(ctx, blk, j + 1, n_ops, RAX)) {
                        cr = d1;
                        mov_idx = j;
                        scan_start = j + 1;
                    }
                }
                bool fused_sc = false;
                int seen_fp = 0;
                for (size_t k = scan_start; k < n_ops && seen_fp < 10; k++) {
                    MLIR_OpHandle opk = MLIR_GetBlockOp(ctx, blk, k);
                    MLIR_OpType tk = MLIR_GetOpType(ctx, opk);
                    if (tk == OP_TYPE_X64_NOP) continue;
                    seen_fp++;
                    if (tk == OP_TYPE_X64_ALU_RR) {
                        uint64_t vk = (uint64_t)MLIR_GetOpInlineI64(ctx, opk);
                        uint8_t rm = (uint8_t)(vk & 15), rr = (uint8_t)((vk >> 4) & 15);
                        uint8_t opc = (uint8_t)((vk >> 12) & 0xff);
                        if (opc == 0x85 /*test*/ && rm == cr && rr == cr) {
                            size_t m = k + 1;
                            while (m < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, m)) == OP_TYPE_X64_NOP) m++;
                            if (m < n_ops) {
                                MLIR_OpHandle opm = MLIR_GetBlockOp(ctx, blk, m);
                                MLIR_OpType tm = MLIR_GetOpType(ctx, opm);
                                if ((tm == OP_TYPE_X64_CMOVCC || tm == OP_TYPE_X64_JCC) &&
                                    x64_reg_dead_after(ctx, blk, k + 1, n_ops, cr)) {
                                    uint64_t vm = (uint64_t)MLIR_GetOpInlineI64(ctx, opm);
                                    int ccm = (tm == OP_TYPE_X64_CMOVCC) ? (int)((vm >> 12) & 15) : (int)(vm & 15);
                                    if (ccm == CC_NE || ccm == CC_E) {
                                        int new_cc = (ccm == CC_NE) ? cc0 : (cc0 ^ 1);
                                        if (tm == OP_TYPE_X64_CMOVCC) {
                                            vm = (vm & ~(0xfull << 12)) | ((uint64_t)new_cc << 12);
                                        } else {
                                            vm = (vm & ~0xfull) | (uint64_t)new_cc;
                                        }
                                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                        if (mov_idx != (size_t)-1)
                                            MLIR_RewriteVoidInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, mov_idx), OP_TYPE_X64_NOP, 0);
                                        MLIR_RewriteVoidInlineI64(ctx, opk, OP_TYPE_X64_NOP, 0);
                                        MLIR_RewriteVoidInlineI64(ctx, opm, tm, (int64_t)vm);
                                        changed = true;
                                        fused_sc = true;
                                    }
                                }
                            }
                        }
                        break;
                    }
                    bool preserves_flags = false;
                    if (tk == OP_TYPE_X64_MOV_RR ||
                        tk == OP_TYPE_X64_LEA_MEM_DISP || tk == OP_TYPE_X64_LEA_SIB ||
                        tk == OP_TYPE_X64_LEA_RBP || tk == OP_TYPE_X64_LEA_RIP_DATA ||
                        tk == OP_TYPE_X64_LOAD_MEM || tk == OP_TYPE_X64_LOAD_MEM_DISP ||
                        tk == OP_TYPE_X64_LOAD_MEM_SIB || tk == OP_TYPE_X64_LOAD_RBP ||
                        tk == OP_TYPE_X64_LOAD_RBP_SIZED || tk == OP_TYPE_X64_MOVSX ||
                        tk == OP_TYPE_X64_STORE_MEM || tk == OP_TYPE_X64_STORE_MEM_DISP ||
                        tk == OP_TYPE_X64_STORE_MEM_SIB || tk == OP_TYPE_X64_STORE_RBP ||
                        tk == OP_TYPE_X64_STORE_RBP_SIZED || tk == OP_TYPE_X64_SSE_MOV_RR) {
                        preserves_flags = true;
                    } else if (tk == OP_TYPE_X64_MOV_RI32) {
                        int32_t imm = (int32_t)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, opk) >> 32);
                        if (imm != 0) preserves_flags = true;
                    }
                    if (!preserves_flags) break;
                    uint16_t kr = 0, kw = 0;
                    if (!x64_op_regs(ctx, opk, &kr, &kw) || ((kr | kw) & (uint16_t)(1u << cr)))
                        break;
                }
                if (fused_sc) continue;
            }
            if (t0 == OP_TYPE_X64_STORE_RBP_SIZED && t1 == OP_TYPE_X64_LOAD_RBP_SIZED) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                int32_t off0 = (int32_t)(uint32_t)(v0 >> 32);
                int32_t off1 = (int32_t)(uint32_t)(v1 >> 32);
                int b0 = (int)((v0 >> 4) & 15), b1 = (int)((v1 >> 4) & 15);
                if (off0 == off1 && b0 == b1 && (b0 == 4 || b0 == 8)) {
                    uint8_t r1 = (uint8_t)(v0 & 15), r2 = (uint8_t)(v1 & 15);
                    int w = (b0 == 8) ? 1 : 0;
                    if (r1 == r2)
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                    else
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_MOV_RR,
                            (int64_t)r2 | ((int64_t)r1 << 4) | ((int64_t)w << 8));
                    changed = true;
                    continue;
                }
            }

            // 2. MOV_RR peepholes
            if (t0 == OP_TYPE_X64_MOV_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                if (d0 == s0 && w0 == 1) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    changed = true;
                    continue;
                }
                // mov a, b; mov b, a -> mov a, b
                if (t1 == OP_TYPE_X64_MOV_RR) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                    int w1 = (int)((v1 >> 8) & 1);
                    if (d1 == s0 && s1 == d0 && w0 == w1) {
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                    // mov t, s; mov d, t (t dead) -> mov d, s
                    if (s1 == d0 && (w0 == w1 || (w0 == 1 && w1 == 0)) && x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        if (d1 == s0 && w1 == 1)
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        else
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_MOV_RR,
                                (int64_t)d1 | ((int64_t)s0 << 4) | ((int64_t)w1 << 8));
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                }
                // mov d, s; movsx d, d, bits -> movsx d, s, bits
                if (t1 == OP_TYPE_X64_MOVSX) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                    int bits = (int)((v1 >> 8) & 0xff);
                    if (d1 == d0 && s1 == d0) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_MOVSX,
                            (int64_t)d1 | ((int64_t)s0 << 4) | ((int64_t)bits << 8));
                        changed = true;
                        continue;
                    }
                }
                // mov t, src (64b); load_mem dst, [t] (t==dst or t dead) -> load_mem dst, [src]
                if (w0 == 1 && t1 == OP_TYPE_X64_LOAD_MEM) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t dst = (uint8_t)(v1 & 15), addr = (uint8_t)((v1 >> 4) & 15);
                    if (addr == d0 && (dst == d0 || x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0))) {
                        uint64_t nv = (v1 & ~(uint64_t)(15u << 4)) | ((uint64_t)s0 << 4);
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM, (int64_t)nv);
                        changed = true;
                        continue;
                    }
                }
                // mov t, src (64b); load_mem_disp dst, [t+disp] -> load_mem_disp dst, [src+disp]
                if (w0 == 1 && t1 == OP_TYPE_X64_LOAD_MEM_DISP) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t dst = (uint8_t)(v1 & 15), base = (uint8_t)((v1 >> 4) & 15);
                    if (base == d0 && (dst == d0 || x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0))) {
                        uint64_t nv = (v1 & ~(uint64_t)(15u << 4)) | ((uint64_t)s0 << 4);
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM_DISP, (int64_t)nv);
                        changed = true;
                        continue;
                    }
                }
                // mov t, src (64b); store_mem [t], val (val != t, t dead) -> store_mem [src], val
                if (w0 == 1 && t1 == OP_TYPE_X64_STORE_MEM) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t addr = (uint8_t)(v1 & 15), val = (uint8_t)((v1 >> 4) & 15);
                    if (addr == d0 && val != d0 && x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        uint64_t nv = (v1 & ~(uint64_t)15u) | (uint64_t)s0;
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM, (int64_t)nv);
                        changed = true;
                        continue;
                    }
                }
                // mov t, RAX (64b); mov_ri32 RAX, imm; store_mem [t], RAX (t dead) ->
                // mov_ri32 R11, imm; store_mem [RAX], R11 (unlocks store_mem_sib!)
                if (w0 == 1 && s0 == RAX && d0 != RAX && d0 != R11 && t1 == OP_TYPE_X64_MOV_RI32) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t r1 = (uint8_t)(v1 & 15);
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (r1 == RAX && k < n_ops) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                        if (MLIR_GetOpType(ctx, op2) == OP_TYPE_X64_STORE_MEM) {
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t addr = (uint8_t)(v2 & 15), val = (uint8_t)((v2 >> 4) & 15);
                            if (addr == d0 && val == RAX &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0) &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, RAX) &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, R11)) {
                                MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_MOV_RI32,
                                    (int64_t)((v1 & ~(uint64_t)15u) | (uint64_t)R11));
                                MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_STORE_MEM,
                                    (int64_t)((v2 & ~(uint64_t)0xffu) | (uint64_t)RAX | ((uint64_t)R11 << 4)));
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                // mov dst, base (64b); add_ri dst, disp -> lea_mem_disp dst, [base + disp]
                if (w0 == 1 && t1 == OP_TYPE_X64_ADD_RI) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t r1 = (uint8_t)(v1 & 15);
                    int32_t disp = (int32_t)(uint32_t)(v1 >> 32);
                    if (r1 == d0) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LEA_MEM_DISP,
                            (int64_t)d0 | ((int64_t)s0 << 4) | ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                }
                // mov t, a; alu_rr opc, t, b; mov dst, t -> mov dst, a; alu_rr opc, dst, b
                if (t1 == OP_TYPE_X64_ALU_RR) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t ad = (uint8_t)(v1 & 15), as = (uint8_t)((v1 >> 4) & 15);
                    int aw = (int)((v1 >> 8) & 1);
                    uint8_t opc = (uint8_t)((v1 >> 12) & 0xff);
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (ad == d0 && aw == w0 && opc != 0x39 && opc != 0x85 && k < n_ops) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                        if (MLIR_GetOpType(ctx, op2) == OP_TYPE_X64_MOV_RR) {
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t d2 = (uint8_t)(v2 & 15), s2 = (uint8_t)((v2 >> 4) & 15);
                            int w2 = (int)((v2 >> 8) & 1);
                            if (s2 == d0 && w2 == w0 && d2 != as &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0)) {
                                if (d2 == s0 && w0 == 1)
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                else
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_MOV_RR,
                                        (int64_t)d2 | ((int64_t)s0 << 4) | ((int64_t)w0 << 8));
                                MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_ALU_RR,
                                    (int64_t)d2 | ((int64_t)as << 4) | ((int64_t)w0 << 8) | ((int64_t)opc << 12));
                                MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                // mov t, a; alu_ri ext, t, imm; mov dst, t -> mov dst, a; alu_ri ext, dst, imm
                if (t1 == OP_TYPE_X64_ALU_RI) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t ad = (uint8_t)(v1 & 15), ext = (uint8_t)((v1 >> 4) & 7);
                    int aw = (int)((v1 >> 8) & 1);
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    if (ad == d0 && aw == w0 && ext != 7 && k < n_ops) {
                        MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                        if (MLIR_GetOpType(ctx, op2) == OP_TYPE_X64_MOV_RR) {
                            uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                            uint8_t d2 = (uint8_t)(v2 & 15), s2 = (uint8_t)((v2 >> 4) & 15);
                            int w2 = (int)((v2 >> 8) & 1);
                            if (s2 == d0 && w2 == w0 &&
                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0)) {
                                if (d2 == s0 && w0 == 1)
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                else
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_MOV_RR,
                                        (int64_t)d2 | ((int64_t)s0 << 4) | ((int64_t)w0 << 8));
                                uint64_t nv1 = (v1 & ~(uint64_t)15u) | (uint64_t)d2;
                                MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_ALU_RI, (int64_t)nv1);
                                MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_NOP, 0);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }

            // 3. Displaced addressing fusion:
            //    add_ri t, disp ; load_mem dst, [t] -> load_mem_disp dst, [t + disp]
            //    lea_mem_disp t, [base+disp] ; load_mem dst, [t] -> load_mem_disp dst, [base + disp]
            if (t0 == OP_TYPE_X64_ADD_RI || t0 == OP_TYPE_X64_LEA_MEM_DISP) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t t = (uint8_t)(v0 & 15);
                uint8_t base = (t0 == OP_TYPE_X64_LEA_MEM_DISP) ? (uint8_t)((v0 >> 4) & 15) : t;
                int32_t disp = (int32_t)(uint32_t)(v0 >> 32);
                if (t1 == OP_TYPE_X64_LOAD_MEM) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t dst = (uint8_t)(v1 & 15), addr = (uint8_t)((v1 >> 4) & 15);
                    int nb = (int)((v1 >> 8) & 15), sgn = (int)((v1 >> 12) & 1);
                    if (addr == t && (dst == t || x64_reg_dead_after(ctx, blk, j + 1, n_ops, t))) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM_DISP,
                            (int64_t)dst | ((int64_t)base << 4) | ((int64_t)nb << 8) |
                            ((int64_t)sgn << 12) | ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                } else if (t1 == OP_TYPE_X64_STORE_MEM) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t addr = (uint8_t)(v1 & 15), val = (uint8_t)((v1 >> 4) & 15);
                    int nb = (int)((v1 >> 8) & 15);
                    if (addr == t && val != t && x64_reg_dead_after(ctx, blk, j + 1, n_ops, t)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM_DISP,
                            (int64_t)base | ((int64_t)val << 4) | ((int64_t)nb << 8) |
                            ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                } else if (t1 == OP_TYPE_X64_LOAD_MEM_XMM) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t xd = (uint8_t)(v1 & 15), addr = (uint8_t)((v1 >> 4) & 15);
                    int is_ss = (int)((v1 >> 8) & 1);
                    if (addr == t && x64_reg_dead_after(ctx, blk, j + 1, n_ops, t)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM_XMM_DISP,
                            (int64_t)xd | ((int64_t)base << 4) | ((int64_t)is_ss << 8) |
                            ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                } else if (t1 == OP_TYPE_X64_STORE_MEM_XMM) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t addr = (uint8_t)(v1 & 15), xs = (uint8_t)((v1 >> 4) & 15);
                    int is_ss = (int)((v1 >> 8) & 1);
                    if (addr == t && x64_reg_dead_after(ctx, blk, j + 1, n_ops, t)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM_XMM_DISP,
                            (int64_t)base | ((int64_t)xs << 4) | ((int64_t)is_ss << 8) |
                            ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                }
            }

            // 4. SIB array addressing fusion:
            //    [shift_imm idx, shl, 1..3] ; alu_rr add, base, idx ; load/store [base]
            if (t0 == OP_TYPE_X64_ALU_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t base = (uint8_t)(v0 & 15), idx = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint8_t opc = (uint8_t)((v0 >> 12) & 0xff);
                if (opc == 0x01 && w0 == 1 && idx != RSP && base != idx) {
                    if (t1 == OP_TYPE_X64_LOAD_MEM || t1 == OP_TYPE_X64_LOAD_MEM_DISP) {
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t dst = (uint8_t)(v1 & 15), addr = (uint8_t)((v1 >> 4) & 15);
                        int nb = (int)((v1 >> 8) & 15), sgn = (int)((v1 >> 12) & 1);
                        uint64_t disp_hi = (t1 == OP_TYPE_X64_LOAD_MEM_DISP) ? (v1 & 0xFFFFFFFF00000000ull) : 0ull;
                        if (addr == base && (dst == base || x64_reg_dead_after(ctx, blk, j + 1, n_ops, base))) {
                            int scale = 0;
                            // Check if preceding non-NOP op is shift_imm(idx, shl, 1..3).
                            size_t p = i;
                            while (p > 0) {
                                p--;
                                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p)) != OP_TYPE_X64_NOP) break;
                            }
                            if (p < i) {
                                MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                                if (MLIR_GetOpType(ctx, opp) == OP_TYPE_X64_SHIFT_IMM) {
                                    uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                                    uint8_t sr = (uint8_t)(vp & 15);
                                    int ext = (int)((vp >> 4) & 7), sw = (int)((vp >> 8) & 1);
                                    uint8_t sh = (uint8_t)((vp >> 12) & 0xff);
                                    if (sr == idx && ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                                        (dst == idx || x64_reg_dead_after(ctx, blk, j + 1, n_ops, idx))) {
                                        scale = (int)sh;
                                        MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                    }
                                }
                            }
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM_SIB,
                                (int64_t)((uint64_t)dst | ((uint64_t)base << 4) | ((uint64_t)idx << 8) |
                                ((uint64_t)scale << 12) | ((uint64_t)nb << 16) | ((uint64_t)sgn << 20) | disp_hi));
                            changed = true;
                            continue;
                        }
                    } else if (t1 == OP_TYPE_X64_STORE_MEM || t1 == OP_TYPE_X64_STORE_MEM_DISP) {
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t addr = (uint8_t)(v1 & 15), val = (uint8_t)((v1 >> 4) & 15);
                        int nb = (int)((v1 >> 8) & 15);
                        uint64_t disp_hi = (t1 == OP_TYPE_X64_STORE_MEM_DISP) ? (v1 & 0xFFFFFFFF00000000ull) : 0ull;
                        if (addr == base && val != base && x64_reg_dead_after(ctx, blk, j + 1, n_ops, base)) {
                            int scale = 0;
                            size_t p = i;
                            while (p > 0) {
                                p--;
                                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p)) != OP_TYPE_X64_NOP) break;
                            }
                            if (p < i) {
                                MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                                if (MLIR_GetOpType(ctx, opp) == OP_TYPE_X64_SHIFT_IMM) {
                                    uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                                    uint8_t sr = (uint8_t)(vp & 15);
                                    int ext = (int)((vp >> 4) & 7), sw = (int)((vp >> 8) & 1);
                                    uint8_t sh = (uint8_t)((vp >> 12) & 0xff);
                                    if (sr == idx && ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                                        val != idx && x64_reg_dead_after(ctx, blk, j + 1, n_ops, idx)) {
                                        scale = (int)sh;
                                        MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                    }
                                }
                            }
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM_SIB,
                                (int64_t)((uint64_t)base | ((uint64_t)idx << 4) | ((uint64_t)val << 8) |
                                ((uint64_t)scale << 12) | ((uint64_t)nb << 16) | disp_hi));
                            changed = true;
                            continue;
                        }
                    } else if (t1 == OP_TYPE_X64_LOAD_MEM_XMM) {
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t xd = (uint8_t)(v1 & 15), addr = (uint8_t)((v1 >> 4) & 15);
                        int is_ss = (int)((v1 >> 8) & 1);
                        if (addr == base && x64_reg_dead_after(ctx, blk, j + 1, n_ops, base)) {
                            int scale = 0;
                            size_t p = i;
                            while (p > 0) {
                                p--;
                                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p)) != OP_TYPE_X64_NOP) break;
                            }
                            if (p < i) {
                                MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                                if (MLIR_GetOpType(ctx, opp) == OP_TYPE_X64_SHIFT_IMM) {
                                    uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                                    uint8_t sr = (uint8_t)(vp & 15);
                                    int ext = (int)((vp >> 4) & 7), sw = (int)((vp >> 8) & 1);
                                    uint8_t sh = (uint8_t)((vp >> 12) & 0xff);
                                    if (sr == idx && ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, idx)) {
                                        scale = (int)sh;
                                        MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                    }
                                }
                            }
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LOAD_MEM_XMM_SIB,
                                (int64_t)xd | ((int64_t)base << 4) | ((int64_t)idx << 8) |
                                ((int64_t)scale << 12) | ((int64_t)is_ss << 16));
                            changed = true;
                            continue;
                        }
                    } else if (t1 == OP_TYPE_X64_STORE_MEM_XMM) {
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t addr = (uint8_t)(v1 & 15), xs = (uint8_t)((v1 >> 4) & 15);
                        int is_ss = (int)((v1 >> 8) & 1);
                        if (addr == base && x64_reg_dead_after(ctx, blk, j + 1, n_ops, base)) {
                            int scale = 0;
                            size_t p = i;
                            while (p > 0) {
                                p--;
                                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p)) != OP_TYPE_X64_NOP) break;
                            }
                            if (p < i) {
                                MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                                if (MLIR_GetOpType(ctx, opp) == OP_TYPE_X64_SHIFT_IMM) {
                                    uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                                    uint8_t sr = (uint8_t)(vp & 15);
                                    int ext = (int)((vp >> 4) & 7), sw = (int)((vp >> 8) & 1);
                                    uint8_t sh = (uint8_t)((vp >> 12) & 0xff);
                                    if (sr == idx && ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, idx)) {
                                        scale = (int)sh;
                                        MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                    }
                                }
                            }
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM_XMM_SIB,
                                (int64_t)base | ((int64_t)idx << 4) | ((int64_t)xs << 8) |
                                ((int64_t)scale << 12) | ((int64_t)is_ss << 16));
                            changed = true;
                            continue;
                        }
                    } else if (t1 == OP_TYPE_X64_STORE_MEM_DISP_IMM) {
                        // alu_rr add, base, idx ; store_mem_disp_imm [base + disp], nb=1, imm8
                        // -> store_mem_sib_imm8 [base + idx*scale + disp], imm8
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t addr = (uint8_t)(v1 & 15);
                        int nb = (int)((v1 >> 4) & 15);
                        uint8_t imm8 = (uint8_t)((v1 >> 8) & 0xffu);
                        uint64_t disp_hi = v1 & 0xFFFFFFFF00000000ull;
                        if (addr == base && nb == 1 &&
                            x64_reg_dead_after(ctx, blk, j + 1, n_ops, base)) {
                            int scale = 0;
                            size_t p = i;
                            while (p > 0) {
                                p--;
                                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p)) != OP_TYPE_X64_NOP) break;
                            }
                            if (p < i) {
                                MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                                if (MLIR_GetOpType(ctx, opp) == OP_TYPE_X64_SHIFT_IMM) {
                                    uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                                    uint8_t sr = (uint8_t)(vp & 15);
                                    int ext = (int)((vp >> 4) & 7), sw = (int)((vp >> 8) & 1);
                                    uint8_t sh = (uint8_t)((vp >> 12) & 0xff);
                                    if (sr == idx && ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, idx)) {
                                        scale = (int)sh;
                                        MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                    }
                                }
                            }
                            MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                            MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_STORE_MEM_SIB_IMM8,
                                (int64_t)((uint64_t)base | ((uint64_t)idx << 4) |
                                ((uint64_t)scale << 12) | ((uint64_t)imm8 << 16) | disp_hi));
                            changed = true;
                            continue;
                        }
                    } else if (t1 == OP_TYPE_X64_MOV_RI32) {
                        // alu_rr add, base, idx ; mov_ri32 val, imm ; store_mem [base], val
                        // -> store_mem_sib_imm8 [base + idx*scale], imm8 (for nb==1, val dead)
                        //    or mov_ri32 val, imm ; store_mem_sib [base + idx*scale], val
                        uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                        uint8_t vr = (uint8_t)(v1 & 15);
                        uint32_t imm32 = (uint32_t)(v1 >> 32);
                        size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                        if (vr != base && vr != idx && k < n_ops) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                            MLIR_OpType t2 = MLIR_GetOpType(ctx, op2);
                            if (t2 == OP_TYPE_X64_STORE_MEM || t2 == OP_TYPE_X64_STORE_MEM_DISP) {
                                uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                                uint8_t addr = (uint8_t)(v2 & 15), val = (uint8_t)((v2 >> 4) & 15);
                                int nb = (int)((v2 >> 8) & 15);
                                uint64_t disp_hi = (t2 == OP_TYPE_X64_STORE_MEM_DISP) ? (v2 & 0xFFFFFFFF00000000ull) : 0ull;
                                if (addr == base && val == vr &&
                                    x64_reg_dead_after(ctx, blk, k + 1, n_ops, base)) {
                                    int scale = 0;
                                    size_t p = i;
                                    while (p > 0) {
                                        p--;
                                        if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p)) != OP_TYPE_X64_NOP) break;
                                    }
                                    if (p < i) {
                                        MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                                        if (MLIR_GetOpType(ctx, opp) == OP_TYPE_X64_SHIFT_IMM) {
                                            uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                                            uint8_t sr = (uint8_t)(vp & 15);
                                            int ext = (int)((vp >> 4) & 7), sw = (int)((vp >> 8) & 1);
                                            uint8_t sh = (uint8_t)((vp >> 12) & 0xff);
                                            if (sr == idx && ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                                                x64_reg_dead_after(ctx, blk, k + 1, n_ops, idx)) {
                                                scale = (int)sh;
                                                MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                            }
                                        }
                                    }
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                    if (nb == 1 && x64_reg_dead_after(ctx, blk, k + 1, n_ops, vr)) {
                                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                        MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_STORE_MEM_SIB_IMM8,
                                            (int64_t)((uint64_t)base | ((uint64_t)idx << 4) |
                                            ((uint64_t)scale << 12) | ((uint64_t)(imm32 & 0xffu) << 16) | disp_hi));
                                    } else {
                                        MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_STORE_MEM_SIB,
                                            (int64_t)((uint64_t)base | ((uint64_t)idx << 4) | ((uint64_t)val << 8) |
                                            ((uint64_t)scale << 12) | ((uint64_t)nb << 16) | disp_hi));
                                    }
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 5. Forward base copy into SIB load/store/ALU across up to 4 intervening ops
            //    (e.g. mov rax, r10 ; movsxd rcx, r12d ; load_mem_sib r14, [rax + rcx*4])
            if (t0 == OP_TYPE_X64_LOAD_MEM_SIB || t0 == OP_TYPE_X64_STORE_MEM_SIB ||
                t0 == OP_TYPE_X64_STORE_MEM_SIB_IMM8 || t0 == OP_TYPE_X64_ALU_RM_SIB ||
                t0 == OP_TYPE_X64_LEA_SIB ||
                t0 == OP_TYPE_X64_LOAD_MEM_XMM_SIB || t0 == OP_TYPE_X64_STORE_MEM_XMM_SIB) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                bool base_in_hi = (t0 == OP_TYPE_X64_LOAD_MEM_SIB || t0 == OP_TYPE_X64_LOAD_MEM_XMM_SIB ||
                                   t0 == OP_TYPE_X64_ALU_RM_SIB || t0 == OP_TYPE_X64_LEA_SIB);
                bool is_xmm  = (t0 == OP_TYPE_X64_LOAD_MEM_XMM_SIB || t0 == OP_TYPE_X64_STORE_MEM_XMM_SIB);
                uint8_t base = base_in_hi ? (uint8_t)((v0 >> 4) & 15) : (uint8_t)(v0 & 15);
                uint8_t idx0 = base_in_hi ? (uint8_t)((v0 >> 8) & 15) : (uint8_t)((v0 >> 4) & 15);
                bool clobbers_base = ((t0 == OP_TYPE_X64_LOAD_MEM_SIB || t0 == OP_TYPE_X64_LEA_SIB) && (uint8_t)(v0 & 15) == base) ||
                                     (t0 == OP_TYPE_X64_ALU_RM_SIB && (uint8_t)(v0 & 15) == base &&
                                      (uint8_t)((v0 >> 20) & 0xff) != 0x39 && (uint8_t)((v0 >> 20) & 0xff) != 0x3B);
                bool base_is_val = (t0 == OP_TYPE_X64_STORE_MEM_SIB && (uint8_t)((v0 >> 8) & 15) == base) ||
                                   (t0 == OP_TYPE_X64_ALU_RM_SIB && (uint8_t)(v0 & 15) == base) ||
                                   (base == idx0);
                bool base_dead = clobbers_base || x64_reg_dead_after(ctx, blk, i + 1, n_ops, base);
                if (base_dead && !base_is_val) {
                    uint16_t clob = 0;
                    int steps = 0;
                    for (size_t p = i; p > 0 && steps < 4; ) {
                        p--;
                        MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                        MLIR_OpType tp = MLIR_GetOpType(ctx, opp);
                        if (tp == OP_TYPE_X64_NOP) continue;
                        steps++;
                        if (tp == OP_TYPE_X64_MOV_RR) {
                            uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                            uint8_t dp = (uint8_t)(vp & 15), sp = (uint8_t)((vp >> 4) & 15);
                            int wp = (int)((vp >> 8) & 1);
                            if (dp == base && wp == 1 && !(clob & (1u << sp))) {
                                MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                uint64_t nv = base_in_hi
                                    ? ((v0 & ~(uint64_t)(15u << 4)) | ((uint64_t)sp << 4))
                                    : ((v0 & ~(uint64_t)15u) | (uint64_t)sp);
                                MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv);
                                changed = true;
                                break;
                            }
                        }
                        uint16_t r = 0, w = 0;
                        if (!x64_op_regs(ctx, opp, &r, &w)) break;
                        if ((r | w) & (1u << base)) break;
                        clob |= w;
                    }
                }
                // 5b. Symmetric: forward index copy into SIB load/store/ALU
                //     (e.g. mov rcx, r12 ; movb $1, [r10 + rcx*1] -> movb $1, [r10 + r12*1])
                v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                base = base_in_hi ? (uint8_t)((v0 >> 4) & 15) : (uint8_t)(v0 & 15);
                uint8_t idx = base_in_hi ? (uint8_t)((v0 >> 8) & 15) : (uint8_t)((v0 >> 4) & 15);
                bool clobbers_idx = (t0 == OP_TYPE_X64_LOAD_MEM_SIB && (uint8_t)(v0 & 15) == idx) ||
                                    (t0 == OP_TYPE_X64_ALU_RM_SIB && (uint8_t)(v0 & 15) == idx &&
                                     (uint8_t)((v0 >> 20) & 0xff) != 0x39 && (uint8_t)((v0 >> 20) & 0xff) != 0x3B);
                bool idx_is_val = (t0 == OP_TYPE_X64_STORE_MEM_SIB && (uint8_t)((v0 >> 8) & 15) == idx) ||
                                  (t0 == OP_TYPE_X64_ALU_RM_SIB && (uint8_t)(v0 & 15) == idx);
                bool idx_dead = clobbers_idx || x64_reg_dead_after(ctx, blk, i + 1, n_ops, idx);
                if (idx_dead && !idx_is_val && idx != base) {
                    uint16_t clob = 0;
                    int steps = 0;
                    for (size_t p = i; p > 0 && steps < 4; ) {
                        p--;
                        MLIR_OpHandle opp = MLIR_GetBlockOp(ctx, blk, p);
                        MLIR_OpType tp = MLIR_GetOpType(ctx, opp);
                        if (tp == OP_TYPE_X64_NOP) continue;
                        steps++;
                        if (tp == OP_TYPE_X64_MOV_RR) {
                            uint64_t vp = (uint64_t)MLIR_GetOpInlineI64(ctx, opp);
                            uint8_t dp = (uint8_t)(vp & 15), sp = (uint8_t)((vp >> 4) & 15);
                            int wp = (int)((vp >> 8) & 1);
                            if (dp == idx && wp == 1 && sp != RSP && !(clob & (1u << sp))) {
                                MLIR_RewriteVoidInlineI64(ctx, opp, OP_TYPE_X64_NOP, 0);
                                uint64_t nv = base_in_hi
                                    ? ((v0 & ~(uint64_t)(15u << 8)) | ((uint64_t)sp << 8))
                                    : ((v0 & ~(uint64_t)(15u << 4)) | ((uint64_t)sp << 4));
                                MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv);
                                changed = true;
                                break;
                            }
                        }
                        uint16_t r = 0, w = 0;
                        if (!x64_op_regs(ctx, opp, &r, &w)) break;
                        if ((r | w) & (1u << idx)) break;
                        clob |= w;
                    }
                }
            }

            // 6. Scratch result forwarding into MOV_RR:
            //    load_rbp/mov_ri32/load_mem* t, ... ; mov dst, t (t dead) -> op dst, ...
            if (t1 == OP_TYPE_X64_MOV_RR) {
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                if (t0 == OP_TYPE_X64_LOAD_RBP || t0 == OP_TYPE_X64_MOV_RI32) {
                    uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                    uint8_t d0 = (uint8_t)(v0 & 15);
                    int w0 = (int)((v0 >> 8) & 1);
                    if (d0 == s1 && w0 == w1 && x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        uint64_t nv0 = (v0 & ~(uint64_t)15u) | (uint64_t)d1;
                        MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                } else if (t0 == OP_TYPE_X64_LEA_SIB && w1 == 1) {
                    uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                    uint8_t d0 = (uint8_t)(v0 & 15);
                    if (d0 == s1 && x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        uint64_t nv0 = (v0 & ~(uint64_t)15u) | (uint64_t)d1;
                        MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                } else if (t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP ||
                           t0 == OP_TYPE_X64_LOAD_MEM_SIB) {
                    uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                    uint8_t d0 = (uint8_t)(v0 & 15);
                    int nb = (t0 == OP_TYPE_X64_LOAD_MEM_SIB) ? (int)((v0 >> 16) & 15) : (int)((v0 >> 8) & 15);
                    if (d0 == s1 && ((nb <= 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        uint64_t nv0 = (v0 & ~(uint64_t)15u) | (uint64_t)d1;
                        MLIR_RewriteVoidInlineI64(ctx, op0, t0, (int64_t)nv0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                        changed = true;
                        continue;
                    }
                }
            }
            // 6b. Memory-operand CMP fusion:
            //     load_mem[_disp](t, [base+disp], nb, sgn=0) ; alu_ri(cmp, t, imm) (t dead) -> cmp_mem_disp_imm
            //     load_mem[_disp](t, [base+disp], nb, sgn=0) ; alu_rr(test, t, t) (t dead)  -> cmp_mem_disp_imm(0)
            //     load_mem[_disp](t, [base+disp], nb=4/8)    ; alu_rr(cmp, r, t) (t dead)   -> cmp_rm_disp(r, [base+disp])
            if (t0 == OP_TYPE_X64_LOAD_MEM || t0 == OP_TYPE_X64_LOAD_MEM_DISP) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), base = (uint8_t)((v0 >> 4) & 15);
                int nb = (int)((v0 >> 8) & 15), sgn = (int)((v0 >> 12) & 1);
                int32_t disp = (t0 == OP_TYPE_X64_LOAD_MEM_DISP) ? (int32_t)(uint32_t)(v0 >> 32) : 0;
                if (t1 == OP_TYPE_X64_ALU_RI && (nb == 1 || nb == 4 || nb == 8) && !sgn &&
                    disp >= -32768 && disp <= 32767) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t r1 = (uint8_t)(v1 & 15);
                    int ext = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 1);
                    int32_t imm = (int32_t)(uint32_t)(v1 >> 32);
                    bool width_ok = (nb == 1 && imm >= 0 && imm <= 127) ||
                                    (nb == 4 && w1 == 0 && imm >= -128 && imm <= 127) ||
                                    (nb == 8 && w1 == 1 && imm >= -128 && imm <= 127);
                    if (ext == 7 && r1 == d0 && width_ok &&
                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_CMP_MEM_DISP_IMM,
                            (int64_t)base | ((int64_t)nb << 4) |
                            ((int64_t)(uint8_t)(int8_t)imm << 8) |
                            ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                } else if (t1 == OP_TYPE_X64_ALU_RR && (nb == 1 || nb == 4 || nb == 8) &&
                           disp >= -32768 && disp <= 32767) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t rm = (uint8_t)(v1 & 15), rr = (uint8_t)((v1 >> 4) & 15);
                    int w1 = (int)((v1 >> 8) & 1);
                    uint8_t opc = (uint8_t)((v1 >> 12) & 0xff);
                    if (opc == 0x85 && rm == d0 && rr == d0 && !sgn &&
                        (nb == 1 || (nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_CMP_MEM_DISP_IMM,
                            (int64_t)base | ((int64_t)nb << 4) |
                            ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                    // cmp rm, d0 -> cmp rm, [base+disp] (opcode 0x3B: cmp r, r/m)
                    if (opc == 0x39 && rr == d0 && rm != d0 &&
                        ((nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_CMP_RM_DISP,
                            (int64_t)rm | ((int64_t)base << 4) | ((int64_t)w1 << 8) |
                            ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                    // cmp d0, rr -> cmp [base+disp], rr (opcode 0x39: cmp r/m, r)
                    if (opc == 0x39 && rm == d0 && rr != d0 &&
                        ((nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_ALU_RM_DISP,
                            (int64_t)rr | ((int64_t)base << 4) | ((int64_t)w1 << 8) |
                            ((int64_t)0x39 << 12) | ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                    // add/sub/and/or/xor rm, d0 -> op rm, [base+disp] (opcode opc+2)
                    if ((opc == 0x01 || opc == 0x29 || opc == 0x21 || opc == 0x09 || opc == 0x31) &&
                        rr == d0 && rm != d0 &&
                        ((nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                        x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_ALU_RM_DISP,
                            (int64_t)rm | ((int64_t)base << 4) | ((int64_t)w1 << 8) |
                            ((int64_t)(opc + 2) << 12) | ((int64_t)(uint32_t)disp << 32));
                        changed = true;
                        continue;
                    }
                    // load [base+disp] -> d0 ; add/sub d0, rr ; store [base+disp], d0 (d0 dead) -> add/sub [base+disp], rr
                    if ((opc == 0x01 || opc == 0x29) && rm == d0 && rr != d0 &&
                        ((nb == 4 && w1 == 0) || (nb == 8 && w1 == 1))) {
                        size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                        if (k < n_ops) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                            MLIR_OpType t2 = MLIR_GetOpType(ctx, op2);
                            if (t2 == OP_TYPE_X64_STORE_MEM || t2 == OP_TYPE_X64_STORE_MEM_DISP) {
                                uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                                uint8_t b2 = (uint8_t)(v2 & 15), s2 = (uint8_t)((v2 >> 4) & 15);
                                int nb2 = (int)((v2 >> 8) & 15);
                                int32_t disp2 = (t2 == OP_TYPE_X64_STORE_MEM_DISP) ? (int32_t)(uint32_t)(v2 >> 32) : 0;
                                if (b2 == base && s2 == d0 && nb2 == nb && disp2 == disp &&
                                    x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0)) {
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_ADD_MR_DISP,
                                        (int64_t)base | ((int64_t)rr << 4) | ((int64_t)w1 << 8) |
                                        ((int64_t)opc << 12) | ((int64_t)(uint32_t)disp << 32));
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
                // load [base+disp] -> d0 ; add/sub d0, imm8 ; store [base+disp], d0 (d0 dead) -> add/sub [base+disp], imm8
                if (t1 == OP_TYPE_X64_ALU_RI && (nb == 4 || nb == 8)) {
                    uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                    uint8_t r1 = (uint8_t)(v1 & 15);
                    int ext = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 1);
                    int32_t imm = (int32_t)(uint32_t)(v1 >> 32);
                    if ((ext == 0 || ext == 5) && r1 == d0 &&
                        ((nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                        imm >= -128 && imm <= 127) {
                        size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                        if (k < n_ops) {
                            MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, k);
                            MLIR_OpType t2 = MLIR_GetOpType(ctx, op2);
                            if (t2 == OP_TYPE_X64_STORE_MEM || t2 == OP_TYPE_X64_STORE_MEM_DISP) {
                                uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                                uint8_t b2 = (uint8_t)(v2 & 15), s2 = (uint8_t)((v2 >> 4) & 15);
                                int nb2 = (int)((v2 >> 8) & 15);
                                int32_t disp2 = (t2 == OP_TYPE_X64_STORE_MEM_DISP) ? (int32_t)(uint32_t)(v2 >> 32) : 0;
                                if (b2 == base && s2 == d0 && nb2 == nb && disp2 == disp &&
                                    x64_reg_dead_after(ctx, blk, k + 1, n_ops, d0)) {
                                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_NOP, 0);
                                    MLIR_RewriteVoidInlineI64(ctx, op2, OP_TYPE_X64_ADD_MEM_DISP_IMM,
                                        (int64_t)base | ((int64_t)ext << 4) | ((int64_t)w1 << 8) |
                                        ((int64_t)(uint8_t)(int8_t)imm << 12) | ((int64_t)(uint32_t)disp << 32));
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            // 6b2. Fuse load_mem_sib(d0, [base+idx*scale+disp], nb) ; cmp/test/alu_rr(..., d0) -> cmp_mem_sib_imm8 / alu_rm_sib
            if (t0 == OP_TYPE_X64_LOAD_MEM_SIB && t1 == OP_TYPE_X64_ALU_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), base = (uint8_t)((v0 >> 4) & 15), idx = (uint8_t)((v0 >> 8) & 15);
                int scale = (int)((v0 >> 12) & 3), nb = (int)((v0 >> 16) & 15);
                uint64_t disp_hi = v0 & 0xFFFFFFFF00000000ull;
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t rm = (uint8_t)(v1 & 15), rr = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                uint8_t opc = (uint8_t)((v1 >> 12) & 0xff);
                if (opc == 0x85 && rm == d0 && rr == d0 &&
                    (nb == 1 || (nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                    x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_CMP_MEM_SIB_IMM8,
                        (int64_t)((uint64_t)base | ((uint64_t)idx << 4) | ((uint64_t)scale << 8) | ((uint64_t)nb << 12) | disp_hi));
                    changed = true;
                    continue;
                }
                if (((nb == 4 && w1 == 0) || (nb == 8 && w1 == 1)) &&
                    x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0)) {
                    uint8_t reg_op = 0, mem_opc = 0;
                    if (opc == 0x39 && rm == d0 && rr != d0)      { reg_op = rr; mem_opc = 0x39; }
                    else if (opc == 0x39 && rr == d0 && rm != d0) { reg_op = rm; mem_opc = 0x3B; }
                    else if ((opc == 0x01 || opc == 0x29 || opc == 0x21 || opc == 0x09 || opc == 0x31) &&
                             rr == d0 && rm != d0)                { reg_op = rm; mem_opc = (uint8_t)(opc + 2); }
                    if (mem_opc) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_ALU_RM_SIB,
                            (int64_t)((uint64_t)reg_op | ((uint64_t)base << 4) | ((uint64_t)idx << 8) |
                            ((uint64_t)scale << 12) | ((uint64_t)w1 << 16) | ((uint64_t)mem_opc << 20) | disp_hi));
                        changed = true;
                        continue;
                    }
                }
            }
            // 6b4. Fuse shl idx, k (k=1..3) ; add base, idx -> lea base, [base + idx*(1<<k)]
            //      (only on pass >= 2 so LOAD_MEM_SIB/STORE_MEM_SIB always fuse first,
            //       when idx is dead after add and flags are unused).
            if (pass >= 2 && t0 == OP_TYPE_X64_SHIFT_IMM && t1 == OP_TYPE_X64_ALU_RR) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t idx = (uint8_t)(v0 & 15);
                int ext = (int)((v0 >> 4) & 7), sw = (int)((v0 >> 8) & 1);
                uint8_t sh = (uint8_t)((v0 >> 12) & 0xff);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t rm = (uint8_t)(v1 & 15), rr = (uint8_t)((v1 >> 4) & 15);
                int w1 = (int)((v1 >> 8) & 1);
                uint8_t opc = (uint8_t)((v1 >> 12) & 0xff);
                if (ext == 4 && sw == 1 && sh >= 1 && sh <= 3 &&
                    opc == 0x01 && w1 == 1 && rr == idx && rm != idx && idx != RSP &&
                    x64_reg_dead_after(ctx, blk, j + 1, n_ops, idx)) {
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    MLIR_OpType tk = (k < n_ops) ? MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k)) : OP_TYPE_X64_NOP;
                    if (tk != OP_TYPE_X64_JCC && tk != OP_TYPE_X64_SETCC8 && tk != OP_TYPE_X64_CMOVCC) {
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LEA_SIB,
                            (int64_t)((uint64_t)rm | ((uint64_t)rm << 4) | ((uint64_t)idx << 8) | ((uint64_t)sh << 12)));
                        changed = true;
                        continue;
                    }
                }
            }
            // 6b3. Fuse mov dst, src ; add/sub dst, imm -> lea dst, [src + delta] (when flags unused)
            if (t0 == OP_TYPE_X64_MOV_RR && t1 == OP_TYPE_X64_ALU_RI) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                int w0 = (int)((v0 >> 8) & 1);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t r1 = (uint8_t)(v1 & 15);
                int ext = (int)((v1 >> 4) & 7), w1 = (int)((v1 >> 8) & 1);
                int32_t imm = (int32_t)(uint32_t)(v1 >> 32);
                if (d0 == r1 && d0 != s0 && w0 == w1 && (ext == 0 || ext == 5) &&
                    !(ext == 5 && imm == (int32_t)0x80000000u)) {
                    size_t k = x64_next_live(ctx, blk, j + 1, n_ops);
                    bool flags_used = false;
                    if (k < n_ops) {
                        MLIR_OpType tk = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, k));
                        if (tk == OP_TYPE_X64_JCC || tk == OP_TYPE_X64_SETCC_AL ||
                            tk == OP_TYPE_X64_SETCC8 || tk == OP_TYPE_X64_CMOVCC)
                            flags_used = true;
                    }
                    if (!flags_used) {
                        int32_t delta = (ext == 0) ? imm : -imm;
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_LEA_MEM_DISP,
                            (int64_t)d0 | ((int64_t)s0 << 4) | ((int64_t)(w0 == 0 ? 1 : 0) << 8) |
                            ((int64_t)(uint32_t)delta << 32));
                        changed = true;
                        continue;
                    }
                }
            }
            // 6b4. Fuse mov_rr(d0, s0, w=0) ; movsx(d1, d0, 32) -> movsx(d1, s0, 32)
            if (t0 == OP_TYPE_X64_MOV_RR && t1 == OP_TYPE_X64_MOVSX) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint8_t d0 = (uint8_t)(v0 & 15), s0 = (uint8_t)((v0 >> 4) & 15);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t d1 = (uint8_t)(v1 & 15), s1 = (uint8_t)((v1 >> 4) & 15);
                int bits = (int)((v1 >> 8) & 0xff);
                if (s1 == d0 && bits == 32 &&
                    (d1 == d0 || x64_reg_dead_after(ctx, blk, j + 1, n_ops, d0))) {
                    MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                    MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_MOVSX,
                        (int64_t)d1 | ((int64_t)s0 << 4) | (32ll << 8));
                    changed = true;
                    continue;
                }
            }

            // 6c. Fuse load_mem_xmm_sib(xtmp, [base+idx*scale]) ; sse_op(opc, xd, xtmp)
            //     -> sse_op_mem_sib(opc, xd, [base+idx*scale]) when xtmp != xd and xtmp dead.
            if (t0 == OP_TYPE_X64_LOAD_MEM_XMM_SIB && t1 == OP_TYPE_X64_SSE_OP) {
                uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, op0);
                uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, op1);
                uint8_t xtmp = (uint8_t)(v0 & 15);
                int is_ss0 = (int)((v0 >> 16) & 1);
                uint8_t xd = (uint8_t)(v1 & 15), xs = (uint8_t)((v1 >> 4) & 15);
                int is_ss1 = (int)((v1 >> 8) & 1);
                uint8_t opc = (uint8_t)((v1 >> 12) & 0xff);
                if (xs == xtmp && xd != xtmp && is_ss0 == is_ss1 &&
                    (opc == 0x58 || opc == 0x59 || opc == 0x5C || opc == 0x5E)) {
                    // Check xtmp is not read before next write/call/label/ret.
                    bool xdead = false;
                    int seen = 0;
                    for (size_t k = j + 1; k < n_ops && seen < 16; k++) {
                        MLIR_OpHandle opk = MLIR_GetBlockOp(ctx, blk, k);
                        MLIR_OpType tk = MLIR_GetOpType(ctx, opk);
                        if (tk == OP_TYPE_X64_NOP) continue;
                        seen++;
                        if (tk == OP_TYPE_X64_CALL_SYM || tk == OP_TYPE_X64_CALL_REG || tk == OP_TYPE_X64_RET) {
                            xdead = true; break;
                        }
                        if (tk == OP_TYPE_X64_JMP || tk == OP_TYPE_X64_JCC || tk == OP_TYPE_X64_LABEL ||
                            tk == OP_TYPE_X64_JTAB_DISPATCH) {
                            if (xtmp < 2) xdead = true;
                            break;
                        }
                        if (tk == OP_TYPE_X64_LOAD_MEM_XMM || tk == OP_TYPE_X64_LOAD_MEM_XMM_DISP ||
                            tk == OP_TYPE_X64_LOAD_MEM_XMM_SIB || tk == OP_TYPE_X64_LOAD_RBP_XMM ||
                            tk == OP_TYPE_X64_MOVQ_XMM_GPR || tk == OP_TYPE_X64_CVTSI2F ||
                            tk == OP_TYPE_X64_SSE_XORPD) {
                            uint8_t dx = (uint8_t)(MLIR_GetOpInlineI64(ctx, opk) & 15);
                            if (tk == OP_TYPE_X64_SSE_XORPD) {
                                uint8_t sx = (uint8_t)((MLIR_GetOpInlineI64(ctx, opk) >> 4) & 15);
                                if (dx == xtmp && sx == xtmp) { xdead = true; break; }
                                if (sx == xtmp || dx == xtmp) break;
                            } else if (dx == xtmp) { xdead = true; break; }
                        } else if (tk == OP_TYPE_X64_SSE_OP || tk == OP_TYPE_X64_SSE_MOV_RR ||
                                   tk == OP_TYPE_X64_CVT_F2F || tk == OP_TYPE_X64_UCOMIS ||
                                   tk == OP_TYPE_X64_MOVQ_GPR_XMM || tk == OP_TYPE_X64_CVTF2SI ||
                                   tk == OP_TYPE_X64_STORE_RBP_XMM || tk == OP_TYPE_X64_STORE_MEM_XMM ||
                                   tk == OP_TYPE_X64_STORE_MEM_XMM_DISP || tk == OP_TYPE_X64_STORE_MEM_XMM_SIB ||
                                   tk == OP_TYPE_X64_SSE_OP_MEM_SIB) {
                            break;
                        }
                    }
                    if (xdead) {
                        uint8_t base = (uint8_t)((v0 >> 4) & 15), idx = (uint8_t)((v0 >> 8) & 15);
                        int scale = (int)((v0 >> 12) & 3);
                        MLIR_RewriteVoidInlineI64(ctx, op0, OP_TYPE_X64_NOP, 0);
                        MLIR_RewriteVoidInlineI64(ctx, op1, OP_TYPE_X64_SSE_OP_MEM_SIB,
                            (int64_t)xd | ((int64_t)base << 4) | ((int64_t)idx << 8) |
                            ((int64_t)scale << 12) | ((int64_t)is_ss0 << 16) | ((int64_t)opc << 20));
                        changed = true;
                        continue;
                    }
                }
            }
        }
        g_x64_lbl_live_in = NULL;
        g_x64_n_lbl = 0;
        g_x64_jtab_live_in = NULL;
        g_x64_n_jtab = 0;
        free(lbl_in);
        if (jtab_in) free(jtab_in);
        if (!changed) break;
    }
}

// Helper for x64_shrink_wrap: remap GP register fields of an x64.* op according to `rmap[16]`.
// Returns false if the op cannot be safely remapped (so the containing block is marked COLD).
static bool x64_remap_op(MLIR_Context *ctx, MLIR_OpHandle op, const uint8_t rmap[16], bool do_write) {
    MLIR_OpType ty = MLIR_GetOpType(ctx, op);
    uint64_t v = 0;
    switch (ty) {
    case OP_TYPE_X64_NOP:
    case OP_TYPE_X64_SSE_OP: case OP_TYPE_X64_SSE_MOV_RR: case OP_TYPE_X64_SSE_XORPD:
    case OP_TYPE_X64_CVT_F2F: case OP_TYPE_X64_UCOMIS:
    case OP_TYPE_X64_SETCC_AL: case OP_TYPE_X64_MOVZX_EAX_AL:
    case OP_TYPE_X64_AND_EAX_IMM: case OP_TYPE_X64_ALU8_AL_CL:
        return true;
    // 1 GP reg at bits 0..3:
    case OP_TYPE_X64_MOV_RI32:
    case OP_TYPE_X64_ALU_RI:
    case OP_TYPE_X64_TEST_RI:
    case OP_TYPE_X64_TEST_MEM_DISP_IMM8:
    case OP_TYPE_X64_ALU_MEM_DISP_IMM8:
    case OP_TYPE_X64_ADD_RI:
    case OP_TYPE_X64_IDIV: case OP_TYPE_X64_DIV:
    case OP_TYPE_X64_SHIFT_CL:
    case OP_TYPE_X64_SHIFT_IMM:
    case OP_TYPE_X64_STORE_MEM_DISP_IMM:
    case OP_TYPE_X64_LEA_RIP_DATA:
    case OP_TYPE_X64_MOVQ_GPR_XMM: case OP_TYPE_X64_CVTF2SI:
    case OP_TYPE_X64_CMP_MEM_DISP_IMM:
    case OP_TYPE_X64_ADD_MEM_DISP_IMM:
    case OP_TYPE_X64_STORE_MEM_XMM: case OP_TYPE_X64_STORE_MEM_XMM_DISP:
        if (do_write) {
            v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t r0 = rmap[v & 15];
            v = (v & ~0xfull) | (uint64_t)r0;
            MLIR_RewriteVoidInlineI64(ctx, op, ty, (int64_t)v);
        }
        return true;
    // 1 GP reg at bits 4..7:
    case OP_TYPE_X64_SETCC8:
    case OP_TYPE_X64_MOVQ_XMM_GPR: case OP_TYPE_X64_CVTSI2F:
    case OP_TYPE_X64_LOAD_MEM_XMM: case OP_TYPE_X64_LOAD_MEM_XMM_DISP:
        if (do_write) {
            v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t r1 = rmap[(v >> 4) & 15];
            v = (v & ~0xf0ull) | ((uint64_t)r1 << 4);
            MLIR_RewriteVoidInlineI64(ctx, op, ty, (int64_t)v);
        }
        return true;
    // 2 GP regs at bits 0..3 and 4..7:
    case OP_TYPE_X64_MOV_RR:
    case OP_TYPE_X64_ALU_RR:
    case OP_TYPE_X64_IMUL_RR:
    case OP_TYPE_X64_IMUL_RI:
    case OP_TYPE_X64_LOAD_MEM: case OP_TYPE_X64_LOAD_MEM_DISP: case OP_TYPE_X64_LEA_MEM_DISP:
    case OP_TYPE_X64_STORE_MEM: case OP_TYPE_X64_STORE_MEM_DISP:
    case OP_TYPE_X64_STORE_MEM_SIB_IMM8:
    case OP_TYPE_X64_MOVSX:
    case OP_TYPE_X64_CMOVCC:
    case OP_TYPE_X64_CMP_RM_DISP:
    case OP_TYPE_X64_ALU_RM_DISP:
    case OP_TYPE_X64_CMP_MEM_SIB_IMM8:
    case OP_TYPE_X64_ADD_MR_DISP:
    case OP_TYPE_X64_STORE_MEM_XMM_SIB:
        if (do_write) {
            v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t r0 = rmap[v & 15];
            uint8_t r1 = rmap[(v >> 4) & 15];
            v = (v & ~0xffull) | (uint64_t)r0 | ((uint64_t)r1 << 4);
            MLIR_RewriteVoidInlineI64(ctx, op, ty, (int64_t)v);
        }
        return true;
    // 2 GP regs at bits 4..7 and 8..11:
    case OP_TYPE_X64_LOAD_MEM_XMM_SIB: case OP_TYPE_X64_SSE_OP_MEM_SIB:
        if (do_write) {
            v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t r1 = rmap[(v >> 4) & 15];
            uint8_t r2 = rmap[(v >> 8) & 15];
            v = (v & ~0xff0ull) | ((uint64_t)r1 << 4) | ((uint64_t)r2 << 8);
            MLIR_RewriteVoidInlineI64(ctx, op, ty, (int64_t)v);
        }
        return true;
    // 3 GP regs at bits 0..3, 4..7, 8..11:
    case OP_TYPE_X64_LOAD_MEM_SIB:
    case OP_TYPE_X64_LEA_SIB:
    case OP_TYPE_X64_STORE_MEM_SIB:
    case OP_TYPE_X64_ALU_MR_SIB:
    case OP_TYPE_X64_ALU_RM_SIB:
        if (do_write) {
            v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t r0 = rmap[v & 15];
            uint8_t r1 = rmap[(v >> 4) & 15];
            uint8_t r2 = rmap[(v >> 8) & 15];
            v = (v & ~0xfffull) | (uint64_t)r0 | ((uint64_t)r1 << 4) | ((uint64_t)r2 << 8);
            MLIR_RewriteVoidInlineI64(ctx, op, ty, (int64_t)v);
        }
        return true;
    default:
        return false;
    }
}

// Call-free fast-path shrink-wrapping (-O2):
// If a function with a simple prologue (omit_fp or use_rsp_frame) has call-free,
// stack-free return paths from entry (e.g. Lua's `luaH_get` on LUA_VNUMINT/LUA_VSHRSTR,
// SQLite's `sqlite3PutVarint` on 1/2-byte varints), sink the prologue (`sub rsp` +
// callee-saved saves + entry-arg moves) onto FAST->COLD transition stubs and strip
// the epilogue from FAST returns! Zero RA change -> zero regression on COLD paths.
static void x64_shrink_wrap(MLIR_Context *ctx, FnCtx *F, MLIR_BlockHandle blk) {
    if (g_x64_opt_level < 2 || F->fast_ra || F->n_jtabs != 0) return;
    if (!F->omit_fp && !F->use_rsp_frame) return;
    if (F->n_cs > 6) return;
    if (F->omit_fp && F->n_cs == 0 && !F->fp_pad) return;
    if (F->use_rsp_frame && F->frame == 0) return;

    size_t n_ops = MLIR_GetBlockNumOps(ctx, blk);
    if (n_ops < 4 || n_ops > 2048) return;

    // 1. Match exact prologue at start of `blk`.
    size_t pro_idx[8];
    int pro_len = 0;
    size_t p = 0;
    if (F->omit_fp) {
        for (int j = 0; j < F->n_cs; j++) {
            p = x64_next_live(ctx, blk, p, n_ops);
            if (p >= n_ops) return;
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, p);
            if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_PUSH_R ||
                (uint8_t)MLIR_GetOpInlineI64(ctx, op) != F->cs_reg[j]) return;
            pro_idx[pro_len++] = p++;
        }
        if (F->fp_pad) {
            p = x64_next_live(ctx, blk, p, n_ops);
            if (p >= n_ops) return;
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, p);
            if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_SUB_RSP ||
                MLIR_GetOpInlineI64(ctx, op) != 8) return;
            pro_idx[pro_len++] = p++;
        }
    } else {
        // use_rsp_frame: sub rsp, frame ; store_rbp cs_reg[0..n_cs-1]
        p = x64_next_live(ctx, blk, p, n_ops);
        if (p >= n_ops) return;
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, p);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_SUB_RSP ||
            MLIR_GetOpInlineI64(ctx, op) != (int64_t)F->frame) return;
        pro_idx[pro_len++] = p++;
        for (int j = 0; j < F->n_cs; j++) {
            p = x64_next_live(ctx, blk, p, n_ops);
            if (p >= n_ops) return;
            MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, p);
            if (MLIR_GetOpType(ctx, sop) != OP_TYPE_X64_STORE_RBP) return;
            uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, sop);
            int32_t soff = (int32_t)(uint32_t)(sv >> 32);
            if ((uint8_t)(sv & 15) != F->cs_reg[j] || soff != F->cs_base + 8 * (j + 1)) return;
            pro_idx[pro_len++] = p++;
        }
    }
    size_t pro_end = p;

    // 2. Scan entry-arg copies (`mov cs_reg[k], ABI_arg_reg`) and spilled entry-arg
    //    stores (`store_rbp off, ABI_arg_reg`) right after prologue.
    int cs_arg_src[6];
    int cs_arg_w[6];
    size_t cs_arg_op[6];
    for (int k = 0; k < 6; k++) { cs_arg_src[k] = -1; cs_arg_w[k] = 1; cs_arg_op[k] = (size_t)-1; }
    int sp_arg_src[6];
    int sp_arg_w[6];
    int32_t sp_arg_off[6];
    size_t sp_arg_op[6];
    int n_sp_args = 0;
    uint16_t abi_arg_mask = (uint16_t)((1u << RDI) | (1u << RSI) | (1u << RDX) |
                                       (1u << RCX) | (1u << R8)  | (1u << R9));
    uint16_t cs_mask = 0;
    for (int k = 0; k < F->n_cs; k++) cs_mask |= (uint16_t)(1u << F->cs_reg[k]);
    uint16_t written_prefix = 0;
    for (size_t q = pro_end; q < n_ops; q++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, q);
        MLIR_OpType ty = MLIR_GetOpType(ctx, op);
        if (ty == OP_TYPE_X64_NOP) continue;
        if (ty == OP_TYPE_X64_MOV_RR) {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t d = (uint8_t)(v & 15), s = (uint8_t)((v >> 4) & 15);
            int w = (int)((v >> 8) & 1);
            if ((cs_mask & (1u << d)) != 0 && (abi_arg_mask & (1u << s)) != 0 &&
                (written_prefix & (1u << s)) == 0) {
                for (int k = 0; k < F->n_cs; k++) {
                    if (F->cs_reg[k] == d && cs_arg_src[k] < 0) {
                        cs_arg_src[k] = (int)s;
                        cs_arg_w[k] = w;
                        cs_arg_op[k] = q;
                        break;
                    }
                }
            }
            written_prefix |= (uint16_t)(1u << d);
        } else if (ty == OP_TYPE_X64_STORE_RBP && F->use_rsp_frame && n_sp_args < 6) {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t s = (uint8_t)(v & 15);
            int w = (int)((v >> 8) & 1);
            int32_t off = (int32_t)(uint32_t)(v >> 32);
            if ((abi_arg_mask & (1u << s)) != 0 && (written_prefix & (1u << s)) == 0 &&
                off > 0 && off <= g_x64_spill_end) {
                bool dup = false;
                for (int j = 0; j < n_sp_args; j++) if (sp_arg_off[j] == off) { dup = true; break; }
                if (!dup) {
                    sp_arg_src[n_sp_args] = (int)s;
                    sp_arg_w[n_sp_args]   = w;
                    sp_arg_off[n_sp_args] = off;
                    sp_arg_op[n_sp_args]  = q;
                    n_sp_args++;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }

    uint16_t cs_remap_mask = 0;
    for (int k = 0; k < F->n_cs; k++)
        if (cs_arg_src[k] >= 0) cs_remap_mask |= (uint16_t)(1u << F->cs_reg[k]);

    // 3. Partition `blk` into basic blocks.
    size_t max_lbl = (size_t)F->x64_next_label + 1;
    int *lbl_to_blk = (int *)malloc(max_lbl * sizeof(int));
    for (size_t l = 0; l < max_lbl; l++) lbl_to_blk[l] = -1;

    typedef struct {
        size_t start, end;
        int lbl;
        int succ[2];
        int n_succ;
        int falls_through;
        int is_ret;
        size_t epi_start;
        int is_pure_ret;
        size_t pure_ret_op; // (size_t)-1 if none
    } SWBlk;

    SWBlk *B = (SWBlk *)malloc((n_ops + 1) * sizeof(SWBlk));
    size_t nb = 0;
    {
        size_t i = 0;
        while (i < n_ops) {
            SWBlk *cb = &B[nb];
            memset(cb, 0, sizeof(*cb));
            cb->start = i;
            cb->lbl = -1;
            cb->pure_ret_op = (size_t)-1;
            if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i)) == OP_TYPE_X64_LABEL) {
                int lid = (int)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, i));
                cb->lbl = lid;
                if (lid >= 0 && (size_t)lid < max_lbl) lbl_to_blk[(size_t)lid] = (int)nb;
                i++;
            }
            while (i < n_ops) {
                MLIR_OpType ty = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i));
                if (ty == OP_TYPE_X64_LABEL) break;
                i++;
                if (ty == OP_TYPE_X64_JMP || ty == OP_TYPE_X64_RET || ty == OP_TYPE_X64_UD2)
                    break;
            }
            cb->end = i;
            nb++;
        }
    }
    if (nb < 2) { free(lbl_to_blk); free(B); return; }

    // Fill CFG edges & identify epilogues / pure return blocks.
    bool epilogue_ok = true;
    for (size_t b = 0; b < nb && epilogue_ok; b++) {
        SWBlk *cb = &B[b];
        int term_idx = -1;
        for (size_t i = cb->start; i < cb->end; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, op);
            if (ty == OP_TYPE_X64_JCC) {
                int tgt = (int)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 32);
                if (tgt >= 0 && (size_t)tgt < max_lbl && lbl_to_blk[(size_t)tgt] >= 0) {
                    if (cb->n_succ < 2) cb->succ[cb->n_succ++] = lbl_to_blk[(size_t)tgt];
                } else { epilogue_ok = false; break; }
            } else if (ty == OP_TYPE_X64_JMP) {
                int tgt = (int)MLIR_GetOpInlineI64(ctx, op);
                if (tgt >= 0 && (size_t)tgt < max_lbl && lbl_to_blk[(size_t)tgt] >= 0) {
                    if (cb->n_succ < 2) cb->succ[cb->n_succ++] = lbl_to_blk[(size_t)tgt];
                } else { epilogue_ok = false; break; }
                term_idx = (int)i;
            } else if (ty == OP_TYPE_X64_RET) {
                cb->is_ret = 1;
                term_idx = (int)i;
            } else if (ty == OP_TYPE_X64_UD2) {
                term_idx = (int)i;
            }
        }
        if (term_idx < 0 && b + 1 < nb) {
            cb->falls_through = 1;
            if (cb->n_succ < 2) cb->succ[cb->n_succ++] = (int)(b + 1);
            else { epilogue_ok = false; break; }
        }
        if (cb->is_ret) {
            // Walk backward from RET to match exact epilogue.
            int q = term_idx - 1;
            bool ok = true;
            if (F->omit_fp) {
                for (int j = 0; j < F->n_cs; j++) {
                    while (q >= (int)cb->start && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, (size_t)q)) == OP_TYPE_X64_NOP) q--;
                    if (q < (int)cb->start) { ok = false; break; }
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, (size_t)q);
                    if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_POP_R ||
                        (uint8_t)MLIR_GetOpInlineI64(ctx, op) != F->cs_reg[j]) { ok = false; break; }
                    q--;
                }
                if (ok && F->fp_pad) {
                    while (q >= (int)cb->start && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, (size_t)q)) == OP_TYPE_X64_NOP) q--;
                    if (q < (int)cb->start) { ok = false; }
                    else {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, (size_t)q);
                        if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_ADD_RSP ||
                            MLIR_GetOpInlineI64(ctx, op) != 8) ok = false;
                        else q--;
                    }
                }
            } else {
                // use_rsp_frame: load_rbp cs_reg[n_cs-1..0] ; add rsp, frame ; ret
                while (q >= (int)cb->start && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, (size_t)q)) == OP_TYPE_X64_NOP) q--;
                if (q < (int)cb->start) { ok = false; }
                else {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, (size_t)q);
                    if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_ADD_RSP ||
                        MLIR_GetOpInlineI64(ctx, op) != (int64_t)F->frame) ok = false;
                    else q--;
                }
                for (int j = 0; j < F->n_cs && ok; j++) {
                    while (q >= (int)cb->start && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, (size_t)q)) == OP_TYPE_X64_NOP) q--;
                    if (q < (int)cb->start) { ok = false; break; }
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, (size_t)q);
                    if (MLIR_GetOpType(ctx, op) != OP_TYPE_X64_LOAD_RBP) { ok = false; break; }
                    uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                    int32_t loff = (int32_t)(uint32_t)(lv >> 32);
                    if ((uint8_t)(lv & 15) != F->cs_reg[j] || loff != F->cs_base + 8 * (j + 1)) { ok = false; break; }
                    q--;
                }
            }
            if (!ok) { epilogue_ok = false; break; }
            cb->epi_start = (size_t)(q + 1);
            // Check if pure return block (at most 1 simple op before epilogue, after label).
            if (b > 0 && cb->lbl >= 0) {
                int n_body = 0;
                size_t body_op = (size_t)-1;
                bool pure = true;
                for (size_t i = cb->start; i < cb->epi_start; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
                    MLIR_OpType ty = MLIR_GetOpType(ctx, op);
                    if (ty == OP_TYPE_X64_NOP || ty == OP_TYPE_X64_LABEL) continue;
                    n_body++;
                    body_op = i;
                    if (n_body > 1 || (ty != OP_TYPE_X64_MOV_RR && ty != OP_TYPE_X64_MOV_RI32 &&
                                       ty != OP_TYPE_X64_LEA_RIP_DATA)) {
                        pure = false; break;
                    }
                    uint16_t rr = 0, ww = 0;
                    if (!x64_op_regs(ctx, op, &rr, &ww) || (ww & cs_mask) != 0 ||
                        (rr & (cs_mask & ~cs_remap_mask)) != 0) {
                        pure = false; break;
                    }
                }
                if (pure) { cb->is_pure_ret = 1; cb->pure_ret_op = body_op; }
            }
        }
    }
    if (!epilogue_ok) { free(lbl_to_blk); free(B); return; }

    // Mark which ops are cs entry-arg copies or spilled entry-arg stores.
    uint8_t *is_cs_copy = (uint8_t *)calloc(n_ops, 1);
    for (int k = 0; k < F->n_cs; k++)
        if (cs_arg_src[k] >= 0) is_cs_copy[cs_arg_op[k]] = 1;
    for (int j = 0; j < n_sp_args; j++)
        is_cs_copy[sp_arg_op[j]] = 1;

    // 4. Classify heavy (COLD-only) blocks.
    uint8_t *has_heavy = (uint8_t *)calloc(nb, 1);
    for (size_t b = 0; b < nb; b++) {
        SWBlk *cb = &B[b];
        for (size_t i = cb->start; i < cb->end; i++) {
            if (i < pro_end || is_cs_copy[i]) continue;
            if (cb->is_ret && i >= cb->epi_start) continue;
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, op);
            if (ty == OP_TYPE_X64_NOP || ty == OP_TYPE_X64_LABEL ||
                ty == OP_TYPE_X64_JMP || ty == OP_TYPE_X64_JCC) continue;
            // Allow `LOAD_RBP dst, sp_arg_off[j]` in FAST (will be rewritten to `MOV_RR dst, sp_remap[j]`)!
            if (ty == OP_TYPE_X64_LOAD_RBP && n_sp_args > 0) {
                uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                uint8_t ld = (uint8_t)(lv & 15);
                int32_t loff = (int32_t)(uint32_t)(lv >> 32);
                bool matched_sp = false;
                if ((cs_mask & (1u << ld)) == 0) {
                    for (int j = 0; j < n_sp_args; j++) {
                        if (sp_arg_off[j] == loff) { matched_sp = true; break; }
                    }
                }
                if (matched_sp) continue;
            }
            if (ty == OP_TYPE_X64_CALL_SYM || ty == OP_TYPE_X64_CALL_REG ||
                ty == OP_TYPE_X64_REP_MOVSB || ty == OP_TYPE_X64_REP_STOSB ||
                ty == OP_TYPE_X64_REPE_CMPSB || ty == OP_TYPE_X64_REPNE_SCASB ||
                ty == OP_TYPE_X64_SSE2_I16_ADD || ty == OP_TYPE_X64_SSE2_I16_MUL ||
                ty == OP_TYPE_X64_SSE2_I16_DOT ||
                ty == OP_TYPE_X64_PUSH_R || ty == OP_TYPE_X64_POP_R ||
                ty == OP_TYPE_X64_SUB_RSP || ty == OP_TYPE_X64_ADD_RSP ||
                ty == OP_TYPE_X64_LEAVE || ty == OP_TYPE_X64_UD2 ||
                ty == OP_TYPE_X64_LOAD_RBP || ty == OP_TYPE_X64_STORE_RBP ||
                ty == OP_TYPE_X64_LOAD_RBP_SIZED || ty == OP_TYPE_X64_STORE_RBP_SIZED ||
                ty == OP_TYPE_X64_LEA_RBP || ty == OP_TYPE_X64_ALU_RM_RBP ||
                ty == OP_TYPE_X64_ADD_RBP_IMM || ty == OP_TYPE_X64_LOAD_RBP_XMM ||
                ty == OP_TYPE_X64_STORE_RBP_XMM || ty == OP_TYPE_X64_JTAB_DISPATCH) {
                has_heavy[b] = 1; break;
            }
            uint16_t rr = 0, ww = 0;
            if (!x64_op_regs(ctx, op, &rr, &ww)) { has_heavy[b] = 1; break; }
            if ((ww & cs_mask) != 0) { has_heavy[b] = 1; break; }
            if ((rr & (cs_mask & ~cs_remap_mask)) != 0) { has_heavy[b] = 1; break; }
            if ((rr & cs_remap_mask) != 0 && !x64_remap_op(ctx, op, NULL, false)) {
                has_heavy[b] = 1; break;
            }
        }
    }

    // 5. Partition FAST vs COLD blocks.
    uint8_t *can_ret = (uint8_t *)calloc(nb, 1);
    uint8_t *fast    = (uint8_t *)calloc(nb, 1);
    uint8_t *cold_r  = (uint8_t *)calloc(nb, 1);

    for (size_t b = 0; b < nb; b++)
        if (!has_heavy[b] && B[b].is_ret) can_ret[b] = 1;
    bool chg = true;
    while (chg) {
        chg = false;
        for (size_t b = 0; b < nb; b++) {
            if (has_heavy[b] || can_ret[b]) continue;
            for (int s = 0; s < B[b].n_succ; s++) {
                if (can_ret[B[b].succ[s]]) { can_ret[b] = 1; chg = true; break; }
            }
        }
    }
    if (!can_ret[0]) {
        free(is_cs_copy); free(has_heavy); free(can_ret); free(fast); free(cold_r);
        free(lbl_to_blk); free(B); return;
    }

    // Initial FAST = blocks reachable from B[0] staying inside `can_ret`.
    fast[0] = 1;
    chg = true;
    while (chg) {
        chg = false;
        for (size_t b = 0; b < nb; b++) {
            if (!fast[b]) continue;
            for (int s = 0; s < B[b].n_succ; s++) {
                int t = B[b].succ[s];
                if (can_ret[t] && !fast[t]) { fast[t] = 1; chg = true; }
            }
        }
    }

    // Exclude any block reachable from a COLD block out of FAST (so COLD never enters FAST!).
    // Pure return blocks excluded from FAST are handled via lightweight `.fast_ret` stubs.
    chg = true;
    while (chg) {
        chg = false;
        memset(cold_r, 0, nb);
        for (size_t b = 0; b < nb; b++) if (!fast[b]) cold_r[b] = 1;
        bool c2 = true;
        while (c2) {
            c2 = false;
            for (size_t b = 0; b < nb; b++) {
                if (!cold_r[b]) continue;
                for (int s = 0; s < B[b].n_succ; s++) {
                    int t = B[b].succ[s];
                    if (!cold_r[t]) { cold_r[t] = 1; c2 = true; }
                }
            }
        }
        for (size_t b = 0; b < nb; b++) {
            if (fast[b] && cold_r[b]) { fast[b] = 0; chg = true; }
        }
    }

    // Check that entry is still FAST, at least one COLD block exists, and at least one
    // FAST block actually reaches a fast return (either own RET or a pure_ret target).
    bool has_cold = false, has_fast_ret = false;
    for (size_t b = 0; b < nb; b++) {
        if (!fast[b]) has_cold = true;
        else {
            if (B[b].is_ret) has_fast_ret = true;
            for (int s = 0; s < B[b].n_succ; s++)
                if (!fast[B[b].succ[s]] && B[B[b].succ[s]].is_pure_ret) has_fast_ret = true;
        }
    }
    if (!fast[0] || !has_cold || !has_fast_ret) {
        free(is_cs_copy); free(has_heavy); free(can_ret); free(fast); free(cold_r);
        free(lbl_to_blk); free(B); return;
    }

    // 6. Compute register usage in FAST and pick caller-saved remapping for cs_arg_src[].
    uint16_t fast_read = 0, fast_write = 0;
    for (size_t b = 0; b < nb; b++) {
        if (!fast[b]) continue;
        for (size_t i = B[b].start; i < B[b].end; i++) {
            if (i < pro_end || is_cs_copy[i]) continue;
            if (B[b].is_ret && i >= B[b].epi_start) continue;
            uint16_t rr = 0, ww = 0;
            if (x64_op_regs(ctx, MLIR_GetBlockOp(ctx, blk, i), &rr, &ww)) {
                fast_read |= rr;
                fast_write |= ww;
            }
        }
        for (int s = 0; s < B[b].n_succ; s++) {
            int t = B[b].succ[s];
            if (!fast[t] && B[t].is_pure_ret && B[t].pure_ret_op != (size_t)-1) {
                uint16_t rr = 0, ww = 0;
                if (x64_op_regs(ctx, MLIR_GetBlockOp(ctx, blk, B[t].pure_ret_op), &rr, &ww)) {
                    fast_read |= rr;
                    fast_write |= ww;
                }
            }
        }
    }

    uint8_t rmap[16];
    for (int r = 0; r < 16; r++) rmap[r] = (uint8_t)r;
    uint8_t sp_rmap[6];
    uint16_t arg_src_all = 0;
    for (int k = 0; k < F->n_cs; k++)
        if (cs_arg_src[k] >= 0) arg_src_all |= (uint16_t)(1u << cs_arg_src[k]);
    for (int j = 0; j < n_sp_args; j++)
        arg_src_all |= (uint16_t)(1u << sp_arg_src[j]);
    uint16_t picked = 0;
    bool remap_ok = true;
    static const uint8_t free_cands[8] = { R11, RDX, R10, R9, R8, RSI, RDI, RCX };
    for (int k = 0; k < F->n_cs; k++) {
        if (cs_arg_src[k] < 0) continue;
        uint8_t cs = F->cs_reg[k];
        uint8_t src = (uint8_t)cs_arg_src[k];
        if ((fast_write & (1u << src)) == 0 && (picked & (1u << src)) == 0) {
            rmap[cs] = src;
            picked |= (uint16_t)(1u << src);
        } else {
            uint16_t forbid = (uint16_t)(fast_read | fast_write | arg_src_all | picked);
            int found_u = -1;
            for (int c = 0; c < 8; c++) {
                if ((forbid & (1u << free_cands[c])) == 0) {
                    found_u = (int)free_cands[c];
                    break;
                }
            }
            if (found_u < 0) { remap_ok = false; break; }
            rmap[cs] = (uint8_t)found_u;
            picked |= (uint16_t)(1u << found_u);
        }
    }
    for (int j = 0; j < n_sp_args && remap_ok; j++) {
        uint8_t src = (uint8_t)sp_arg_src[j];
        if ((fast_write & (1u << src)) == 0 && (picked & (1u << src)) == 0) {
            sp_rmap[j] = src;
            picked |= (uint16_t)(1u << src);
        } else {
            uint16_t forbid = (uint16_t)(fast_read | fast_write | arg_src_all | picked);
            int found_u = -1;
            for (int c = 0; c < 8; c++) {
                if ((forbid & (1u << free_cands[c])) == 0) {
                    found_u = (int)free_cands[c];
                    break;
                }
            }
            if (found_u < 0) { remap_ok = false; break; }
            sp_rmap[j] = (uint8_t)found_u;
            picked |= (uint16_t)(1u << found_u);
        }
    }
    if (!remap_ok) {
        free(is_cs_copy); free(has_heavy); free(can_ret); free(fast); free(cold_r);
        free(lbl_to_blk); free(B); return;
    }

    // Guard: if any FAST block falls through to a COLD block (typically `if (rare_err) return; <hot_body>`),
    // abort BEFORE modifying `blk` so we never penalize the hot fallthrough path with a trampoline.
    for (size_t b = 0; b < nb; b++) {
        if (fast[b] && B[b].falls_through && b + 1 < nb && !fast[b + 1]) {
            free(is_cs_copy); free(has_heavy); free(can_ret); free(fast); free(cold_r);
            free(lbl_to_blk); free(B);
            return;
        }
    }

    // 7. Apply transformation!
    // 7a. NOP out prologue ops at entry.
    for (int j = 0; j < pro_len; j++)
        MLIR_RewriteVoidInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, pro_idx[j]), OP_TYPE_X64_NOP, 0);

    // 7b. Update or NOP out cs entry-arg copies & spilled entry-arg stores.
    for (int k = 0; k < F->n_cs; k++) {
        if (cs_arg_src[k] < 0) continue;
        uint8_t cs = F->cs_reg[k];
        uint8_t dst = rmap[cs];
        uint8_t src = (uint8_t)cs_arg_src[k];
        MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, blk, cs_arg_op[k]);
        if (dst == src) {
            MLIR_RewriteVoidInlineI64(ctx, cop, OP_TYPE_X64_NOP, 0);
        } else {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, cop);
            v = (v & ~0xfull) | (uint64_t)dst;
            MLIR_RewriteVoidInlineI64(ctx, cop, OP_TYPE_X64_MOV_RR, (int64_t)v);
        }
    }
    for (int j = 0; j < n_sp_args; j++) {
        uint8_t dst = sp_rmap[j];
        uint8_t src = (uint8_t)sp_arg_src[j];
        MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, sp_arg_op[j]);
        if (dst == src) {
            MLIR_RewriteVoidInlineI64(ctx, sop, OP_TYPE_X64_NOP, 0);
        } else {
            MLIR_RewriteVoidInlineI64(ctx, sop, OP_TYPE_X64_MOV_RR,
                (int64_t)dst | ((int64_t)src << 4) | ((int64_t)sp_arg_w[j] << 8));
        }
    }

    // Lazily allocate stub labels per COLD target block.
    int *stub_lbl = (int *)malloc(nb * sizeof(int));
    int *cold_entry_lbl = (int *)malloc(nb * sizeof(int));
    for (size_t b = 0; b < nb; b++) { stub_lbl[b] = -1; cold_entry_lbl[b] = B[b].lbl; }

    // Track fallthrough insertions (applied in reverse index order so indices stay valid).
    typedef struct { size_t idx; MLIR_OpType ty; int64_t val; } SWIns;
    SWIns *ins_list = (SWIns *)malloc((nb * 2 + 4) * sizeof(SWIns));
    size_t n_ins = 0;

    // 7c. Rewrite FAST blocks: remap cs regs, strip epilogues, redirect FAST->COLD edges.
    for (size_t b = 0; b < nb; b++) {
        if (!fast[b]) continue;
        SWBlk *cb = &B[b];
        for (size_t i = cb->start; i < cb->end; i++) {
            if (i < pro_end || is_cs_copy[i]) continue;
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, op);
            if (cb->is_ret && i >= cb->epi_start) {
                if (ty != OP_TYPE_X64_RET) MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_X64_NOP, 0);
                continue;
            }
            if (ty == OP_TYPE_X64_JMP) {
                int tgt_lbl = (int)MLIR_GetOpInlineI64(ctx, op);
                int tb = lbl_to_blk[(size_t)tgt_lbl];
                if (!fast[tb]) {
                    if (stub_lbl[tb] < 0) stub_lbl[tb] = F->x64_next_label++;
                    MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_X64_JMP, (int64_t)stub_lbl[tb]);
                }
            } else if (ty == OP_TYPE_X64_JCC) {
                uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                int cc = (int)(v & 15);
                int tgt_lbl = (int)(uint32_t)(v >> 32);
                int tb = lbl_to_blk[(size_t)tgt_lbl];
                if (!fast[tb]) {
                    if (stub_lbl[tb] < 0) stub_lbl[tb] = F->x64_next_label++;
                    MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_X64_JCC,
                        (int64_t)cc | ((int64_t)(uint32_t)stub_lbl[tb] << 32));
                }
            } else if (ty == OP_TYPE_X64_LOAD_RBP && n_sp_args > 0) {
                uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                uint8_t ld = (uint8_t)(lv & 15);
                int lw = (int)((lv >> 8) & 1);
                int32_t loff = (int32_t)(uint32_t)(lv >> 32);
                for (int j = 0; j < n_sp_args; j++) {
                    if (sp_arg_off[j] == loff) {
                        if (ld == sp_rmap[j] && lw == sp_arg_w[j])
                            MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_X64_NOP, 0);
                        else
                            MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_X64_MOV_RR,
                                (int64_t)ld | ((int64_t)sp_rmap[j] << 4) | ((int64_t)lw << 8));
                        break;
                    }
                }
            } else if (ty != OP_TYPE_X64_NOP && ty != OP_TYPE_X64_LABEL) {
                x64_remap_op(ctx, op, rmap, true);
            }
        }
        if (cb->falls_through && b + 1 < nb && !fast[b + 1]) {
            size_t tb = b + 1;
            if (stub_lbl[tb] < 0) stub_lbl[tb] = F->x64_next_label++;
            if (cold_entry_lbl[tb] < 0 && !B[tb].is_pure_ret) {
                cold_entry_lbl[tb] = F->x64_next_label++;
                ins_list[n_ins].idx = B[tb].start;
                ins_list[n_ins].ty  = OP_TYPE_X64_LABEL;
                ins_list[n_ins].val = (int64_t)cold_entry_lbl[tb];
                n_ins++;
            }
            ins_list[n_ins].idx = cb->end;
            ins_list[n_ins].ty  = OP_TYPE_X64_JMP;
            ins_list[n_ins].val = (int64_t)stub_lbl[tb];
            n_ins++;
        }
    }

    // 7d. Emit all lazily created stubs at the end of `blk`.
    for (size_t tb = 0; tb < nb; tb++) {
        if (stub_lbl[tb] < 0) continue;
        x64_emit1(F, OP_TYPE_X64_LABEL, (int64_t)stub_lbl[tb]);
        if (B[tb].is_pure_ret) {
            if (B[tb].pure_ret_op != (size_t)-1) {
                MLIR_OpHandle rop = MLIR_GetBlockOp(ctx, blk, B[tb].pure_ret_op);
                x64_emit1(F, MLIR_GetOpType(ctx, rop), MLIR_GetOpInlineI64(ctx, rop));
                MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blk, MLIR_GetBlockNumOps(ctx, blk) - 1);
                x64_remap_op(ctx, last, rmap, true);
            }
            x64_emit0(F, OP_TYPE_X64_RET);
        } else {
            // Deferred prologue!
            if (F->omit_fp) {
                for (int j = 0; j < F->n_cs; j++)
                    x64_emit1(F, OP_TYPE_X64_PUSH_R, F->cs_reg[j]);
                if (F->fp_pad) x64_emit1(F, OP_TYPE_X64_SUB_RSP, 8);
            } else {
                x64_emit1(F, OP_TYPE_X64_SUB_RSP, (int64_t)F->frame);
                for (int j = 0; j < F->n_cs; j++)
                    store_rbp(F, F->cs_base + 8 * (j + 1), F->cs_reg[j], 1);
            }
            // Restore remapped entry-arg copies & spilled entry-arg stores into their homes.
            for (int k = 0; k < F->n_cs; k++) {
                if (cs_arg_src[k] >= 0)
                    mov_rr(F, F->cs_reg[k], rmap[F->cs_reg[k]], cs_arg_w[k]);
            }
            for (int j = 0; j < n_sp_args; j++) {
                store_rbp(F, sp_arg_off[j], sp_rmap[j], sp_arg_w[j]);
            }
            x64_emit1(F, OP_TYPE_X64_JMP, (int64_t)cold_entry_lbl[tb]);
        }
    }

    // 7e. Apply fallthrough insertions in reverse index order (so earlier indices stay valid).
    for (size_t m = n_ins; m > 0; m--) {
        SWIns *in = &ins_list[m - 1];
        x64_emit1(F, in->ty, in->val);
        MLIR_OpHandle nop_h = MLIR_GetBlockOp(ctx, blk, MLIR_GetBlockNumOps(ctx, blk) - 1);
        MLIR_DetachOp(ctx, nop_h);
        MLIR_InsertBlockOpAtIndex(ctx, blk, nop_h, in->idx);
    }

    free(ins_list);
    free(stub_lbl);
    free(cold_entry_lbl);
    free(is_cs_copy);
    free(has_heavy);
    free(can_ret);
    free(fast);
    free(cold_r);
    free(lbl_to_blk);
    free(B);
}

// ---------------------------------------------------------------------------
// Pass 2 of the x64.* MLIR dialect backend: encode a block of `x64.*` ops
// into x86_64 machine bytes + relocations + intra-function branch fixups.
// ---------------------------------------------------------------------------
static void x64_encode_block(FnCtx *F, MLIR_BlockHandle blk, size_t n_labels) {
    MLIR_Context *ctx = F->ctx;
    static uint32_t *g_lbl_off = NULL;
    static uint8_t  *g_lbl_seen = NULL;
    static uint8_t  *g_lbl_loop = NULL;
    static size_t g_lbl_cap = 0;
    size_t need = n_labels ? n_labels : 1;
    if (need > g_lbl_cap) {
        if (g_lbl_off) buddy_free(g_lbl_off);
        if (g_lbl_seen) buddy_free(g_lbl_seen);
        if (g_lbl_loop) buddy_free(g_lbl_loop);
        size_t want = need < 64 ? 64 : need * 2;
        size_t actual_off = 0, actual_seen = 0, actual_loop = 0;
        g_lbl_off = (uint32_t *)buddy_alloc(want * sizeof(uint32_t), &actual_off);
        g_lbl_seen = (uint8_t *)buddy_alloc(want * sizeof(uint8_t), &actual_seen);
        g_lbl_loop = (uint8_t *)buddy_alloc(want * sizeof(uint8_t), &actual_loop);
        g_lbl_cap = actual_off / sizeof(uint32_t);
        if (actual_seen < g_lbl_cap) g_lbl_cap = actual_seen;
        if (actual_loop < g_lbl_cap) g_lbl_cap = actual_loop;
    }
    memset(g_lbl_seen, 0, need);
    memset(g_lbl_loop, 0, need);
    size_t n_ops = MLIR_GetBlockNumOps(ctx, blk);
    // At -O1/-O2, identify backward-branch target labels (loop headers) for 16-byte alignment,
    // and detect 1-op top-tested loop headers (`label H ; cmp/test ; jcc EXIT ; label BODY`)
    // for bottom-test loop rotation at backward `jmp H`.
    MLIR_OpHandle *rot_pre  = NULL;
    MLIR_OpHandle *rot_pre2 = NULL;
    MLIR_OpHandle *rot_cmp  = NULL;
    MLIR_OpHandle *rot_jcc  = NULL;
    int           *rot_cc   = NULL;
    int           *rot_exit = NULL;
    int           *rot_body = NULL;
    uint32_t      *rot_exit_off = NULL;
    if (g_x64_opt_level >= 1) {
        rot_pre      = (MLIR_OpHandle *)calloc(need, sizeof(MLIR_OpHandle));
        rot_pre2     = (MLIR_OpHandle *)calloc(need, sizeof(MLIR_OpHandle));
        rot_cmp      = (MLIR_OpHandle *)calloc(need, sizeof(MLIR_OpHandle));
        rot_jcc      = (MLIR_OpHandle *)calloc(need, sizeof(MLIR_OpHandle));
        rot_cc       = (int *)malloc(need * sizeof(int));
        rot_exit     = (int *)malloc(need * sizeof(int));
        rot_body     = (int *)malloc(need * sizeof(int));
        rot_exit_off = (uint32_t *)calloc(need, sizeof(uint32_t));
        for (size_t i = 0; i < n_ops; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, op);
            if (ty == OP_TYPE_X64_LABEL) {
                int64_t id = MLIR_GetOpInlineI64(ctx, op);
                if ((size_t)id < need) {
                    g_lbl_seen[(size_t)id] = 1;
                    if (rot_cmp) {
                        size_t i1 = x64_next_live(ctx, blk, i + 1, n_ops);
                        MLIR_OpHandle pre_op = MLIR_INVALID_HANDLE;
                        MLIR_OpHandle pre2_op = MLIR_INVALID_HANDLE;
                        MLIR_OpType pt0 = (i1 < n_ops) ? MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i1)) : OP_TYPE_X64_NOP;
                        if (i1 < n_ops && (pt0 == OP_TYPE_X64_MOVSX || pt0 == OP_TYPE_X64_LOAD_MEM || pt0 == OP_TYPE_X64_LOAD_MEM_DISP)) {
                            pre_op = MLIR_GetBlockOp(ctx, blk, i1);
                            i1 = x64_next_live(ctx, blk, i1 + 1, n_ops);
                            if (pt0 == OP_TYPE_X64_MOVSX && i1 < n_ops &&
                                MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i1)) == OP_TYPE_X64_LOAD_MEM_SIB) {
                                pre2_op = MLIR_GetBlockOp(ctx, blk, i1);
                                i1 = x64_next_live(ctx, blk, i1 + 1, n_ops);
                            }
                        }
                        if (i1 < n_ops) {
                            MLIR_OpHandle op1 = MLIR_GetBlockOp(ctx, blk, i1);
                            MLIR_OpType t1 = MLIR_GetOpType(ctx, op1);
                            bool is_cmp = false;
                            if (t1 == OP_TYPE_X64_ALU_RI) {
                                int ext = (int)(((uint64_t)MLIR_GetOpInlineI64(ctx, op1) >> 4) & 7);
                                if (ext == 7) is_cmp = true;
                            } else if (t1 == OP_TYPE_X64_ALU_RR) {
                                uint8_t opc = (uint8_t)(((uint64_t)MLIR_GetOpInlineI64(ctx, op1) >> 12) & 0xff);
                                if (opc == 0x39 || opc == 0x85) is_cmp = true;
                            } else if (t1 == OP_TYPE_X64_CMP_MEM_DISP_IMM || t1 == OP_TYPE_X64_CMP_RM_DISP) {
                                is_cmp = true;
                            } else if (t1 == OP_TYPE_X64_ALU_RM_SIB) {
                                uint8_t opc = (uint8_t)(((uint64_t)MLIR_GetOpInlineI64(ctx, op1) >> 20) & 0xff);
                                if (opc == 0x39 || opc == 0x3B) is_cmp = true;
                            } else if (t1 == OP_TYPE_X64_ALU_RM_DISP) {
                                uint8_t opc = (uint8_t)(((uint64_t)MLIR_GetOpInlineI64(ctx, op1) >> 12) & 0xff);
                                if (opc == 0x39 || opc == 0x3B) is_cmp = true;
                            }
                            if (is_cmp) {
                                size_t i2 = x64_next_live(ctx, blk, i1 + 1, n_ops);
                                if (i2 < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i2)) == OP_TYPE_X64_JCC) {
                                    MLIR_OpHandle op2 = MLIR_GetBlockOp(ctx, blk, i2);
                                    uint64_t v2 = (uint64_t)MLIR_GetOpInlineI64(ctx, op2);
                                    int jcc_cc = (int)(v2 & 15);
                                    int jcc_tgt = (int)(uint32_t)(v2 >> 32);
                                    size_t i3 = x64_next_live(ctx, blk, i2 + 1, n_ops);
                                    if (i3 < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i3)) == OP_TYPE_X64_LABEL) {
                                        // Case 1: `label H ; [movsx [; load_mem_sib]] ; cmp ; jcc EXIT ; label BODY`
                                        int b_id = (int)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, i3));
                                        if ((size_t)b_id < need) {
                                            rot_pre[(size_t)id]  = pre_op;
                                            rot_pre2[(size_t)id] = pre2_op;
                                            rot_cmp[(size_t)id]  = op1;
                                            rot_cc[(size_t)id]   = jcc_cc;
                                            rot_exit[(size_t)id] = jcc_tgt;
                                            rot_body[(size_t)id] = b_id;
                                        }
                                    } else if ((size_t)jcc_tgt < need) {
                                        // Case 2: `label H ; [movsx [; load_mem_sib]] ; cmp ; jcc BODY ; [0..4 exit ops] ; jmp EXIT ; label BODY`
                                        size_t p = i3;
                                        int steps = 0;
                                        while (p < n_ops && steps < 5) {
                                            MLIR_OpType tp = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, p));
                                            if (tp == OP_TYPE_X64_JMP) {
                                                size_t q = x64_next_live(ctx, blk, p + 1, n_ops);
                                                if (q < n_ops &&
                                                    MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) == OP_TYPE_X64_LABEL &&
                                                    (int)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q)) == jcc_tgt) {
                                                    rot_pre[(size_t)id]  = pre_op;
                                                    rot_pre2[(size_t)id] = pre2_op;
                                                    rot_cmp[(size_t)id]  = op1;
                                                    rot_jcc[(size_t)id]  = op2;
                                                    rot_cc[(size_t)id]   = jcc_cc ^ 1; // inverted: bcc = jcc_cc -> BODY!
                                                    rot_exit[(size_t)id] = -1;         // use rot_exit_off[id]!
                                                    rot_body[(size_t)id] = jcc_tgt;
                                                }
                                                break;
                                            }
                                            if (tp == OP_TYPE_X64_LABEL || tp == OP_TYPE_X64_JCC ||
                                                tp == OP_TYPE_X64_CALL_SYM || tp == OP_TYPE_X64_CALL_REG)
                                                break;
                                            p = x64_next_live(ctx, blk, p + 1, n_ops);
                                            steps++;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (ty == OP_TYPE_X64_JMP) {
                int lbl = (int)MLIR_GetOpInlineI64(ctx, op);
                if ((size_t)lbl < need && g_lbl_seen[(size_t)lbl]) {
                    if (rot_cmp && rot_cmp[(size_t)lbl] != MLIR_INVALID_HANDLE)
                        g_lbl_loop[(size_t)rot_body[(size_t)lbl]] = 1;
                    else {
                        // Only align backward JMP targets that aren't cold-path rejoins after a call.
                        // Check if the immediately preceding block ending at `i` had a call.
                        bool cold_rejoin = false;
                        for (size_t bk = i; bk > 0; ) {
                            bk--;
                            MLIR_OpType bkt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, bk));
                            if (bkt == OP_TYPE_X64_LABEL) break;
                            if (bkt == OP_TYPE_X64_CALL_SYM || bkt == OP_TYPE_X64_CALL_REG) {
                                cold_rejoin = true; break;
                            }
                        }
                        if (!cold_rejoin) g_lbl_loop[(size_t)lbl] = 1;
                    }
                }
            } else if (ty == OP_TYPE_X64_JCC) {
                uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                int lbl = (int)(uint32_t)(v >> 32);
                if ((size_t)lbl < need && g_lbl_seen[(size_t)lbl]) g_lbl_loop[(size_t)lbl] = 1;
            }
        }
        memset(g_lbl_seen, 0, need);
    }
    // Hoist `lea jtab(%rip), %jtab_reg` into prologue when the function has a
    // single jump table, no calls, and an unused GP register (caller-saved preferred,
    // or callee-saved in push-only stack-free functions like `interp`'s `run`).
    int jtab_reg = -1;
    bool jtab_push_cs = false;
    if (g_x64_opt_level >= 2 && F->n_jtabs == 1 && !F->fast_ra) {
        uint16_t fn_regs = 0;
        bool has_call = false;
        bool has_stack_ops = false;
        for (size_t i = 0; i < n_ops; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType ty = MLIR_GetOpType(ctx, op);
            if (ty == OP_TYPE_X64_CALL_SYM || ty == OP_TYPE_X64_CALL_REG ||
                ty == OP_TYPE_X64_REP_MOVSB || ty == OP_TYPE_X64_REP_STOSB ||
                ty == OP_TYPE_X64_REPE_CMPSB || ty == OP_TYPE_X64_REPNE_SCASB ||
                ty == OP_TYPE_X64_SSE2_I16_ADD || ty == OP_TYPE_X64_SSE2_I16_MUL ||
                ty == OP_TYPE_X64_SSE2_I16_DOT) {
                has_call = true; break;
            }
            if (ty == OP_TYPE_X64_SUB_RSP || ty == OP_TYPE_X64_ADD_RSP ||
                ty == OP_TYPE_X64_LOAD_RBP || ty == OP_TYPE_X64_STORE_RBP ||
                ty == OP_TYPE_X64_ALU_RM_RBP || ty == OP_TYPE_X64_ADD_RBP_IMM ||
                ty == OP_TYPE_X64_LOAD_RBP_SIZED || ty == OP_TYPE_X64_STORE_RBP_SIZED ||
                ty == OP_TYPE_X64_LEA_RBP || ty == OP_TYPE_X64_LEAVE ||
                ty == OP_TYPE_X64_LOAD_RBP_XMM || ty == OP_TYPE_X64_STORE_RBP_XMM) {
                has_stack_ops = true;
            }
            uint16_t rr = 0, ww = 0;
            if (x64_op_regs(ctx, op, &rr, &ww)) fn_regs |= (uint16_t)(rr | ww);
        }
        if (!has_call) {
            static const uint8_t cand_regs[6] = { R9, R8, R10, RSI, RDI, RDX };
            for (int c = 0; c < 6; c++) {
                if ((fn_regs & (1u << cand_regs[c])) == 0) { jtab_reg = (int)cand_regs[c]; break; }
            }
            if (jtab_reg < 0 && (!has_stack_ops || (F->use_rsp_frame && !F->has_vastart))) {
                bool has_loop_lbl = false;
                for (size_t li = 0; li < need; li++) if (g_lbl_loop[li]) { has_loop_lbl = true; break; }
                size_t n_jdisp = 0, n_rets = 0;
                for (size_t oi = 0; oi < n_ops; oi++) {
                    MLIR_OpType oty = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, oi));
                    if (oty == OP_TYPE_X64_JTAB_DISPATCH) {
                        n_jdisp++;
                        if (n_jdisp >= 2) has_loop_lbl = true;
                    } else if (oty == OP_TYPE_X64_RET) {
                        n_rets++;
                    }
                }
                if (has_loop_lbl && (!has_stack_ops || n_rets <= 2)) {
                    static const uint8_t cs_cands[5] = { R14, R15, R13, R12, RBX };
                    for (int c = 0; c < 5; c++) {
                        if ((fn_regs & (1u << cs_cands[c])) == 0) {
                            jtab_reg = (int)cs_cands[c];
                            jtab_push_cs = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    // Switch-dispatch tail duplication (inline threaded dispatch) for bytecode VMs:
    // find a hot dispatch header `disp_lbl` (>= 4 incoming JMPs) that flows straight
    // into `OP_TYPE_X64_JTAB_DISPATCH` in <= 24 ops, and replay it at `JMP disp_lbl`
    // sites so every opcode gets its own indirect branch predictor entry.
    int disp_lbl = -1;
    size_t disp_start = 0, disp_end = 0;
    size_t disp_dup_cnt = 0;
    if (g_x64_opt_level >= 2 && !F->fast_ra && F->n_jtabs > 0 && need > 0 && n_ops <= 2048) {
        uint32_t *jmp_cnt = (uint32_t *)calloc(need, sizeof(uint32_t));
        if (jmp_cnt) {
            for (size_t i = 0; i < n_ops; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
                if (MLIR_GetOpType(ctx, op) == OP_TYPE_X64_JMP) {
                    int l = (int)MLIR_GetOpInlineI64(ctx, op);
                    if (l >= 0 && (size_t)l < need) jmp_cnt[l]++;
                }
            }
            uint32_t best_cnt = 3; // require >= 4 incoming JMPs
            for (size_t di = 0; di < n_ops; di++) {
                if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, di)) != OP_TYPE_X64_JTAB_DISPATCH) continue;
                size_t steps = 0, inner_lbls = 0;
                int inner_lbl_id = -1;
                bool ok = true;
                for (size_t bi = di; bi-- > 0 && steps < 24; ) {
                    MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, blk, bi);
                    MLIR_OpType bty = MLIR_GetOpType(ctx, bop);
                    if (bty == OP_TYPE_X64_NOP) continue;
                    if (bty == OP_TYPE_X64_LABEL) {
                        int l = (int)MLIR_GetOpInlineI64(ctx, bop);
                        if (l > 0 && (size_t)l < need && jmp_cnt[l] > best_cnt &&
                            (!rot_cmp || rot_cmp[l] == MLIR_INVALID_HANDLE)) {
                            best_cnt = jmp_cnt[l];
                            disp_lbl = l;
                            disp_start = bi + 1;
                            disp_end = di;
                            break;
                        }
                        if (inner_lbls == 0) { inner_lbls++; inner_lbl_id = l; continue; }
                        ok = false; break;
                    }
                    if (bty == OP_TYPE_X64_CALL_SYM || bty == OP_TYPE_X64_CALL_REG ||
                        bty == OP_TYPE_X64_RET || bty == OP_TYPE_X64_UD2 ||
                        bty == OP_TYPE_X64_JMP || bty == OP_TYPE_X64_JTAB_DISPATCH ||
                        bty == OP_TYPE_X64_PUSH_R || bty == OP_TYPE_X64_POP_R ||
                        bty == OP_TYPE_X64_SUB_RSP || bty == OP_TYPE_X64_ADD_RSP ||
                        bty == OP_TYPE_X64_LEAVE ||
                        bty == OP_TYPE_X64_REP_MOVSB || bty == OP_TYPE_X64_REP_STOSB ||
                        bty == OP_TYPE_X64_REPE_CMPSB || bty == OP_TYPE_X64_REPNE_SCASB ||
                        bty == OP_TYPE_X64_SSE2_I16_ADD || bty == OP_TYPE_X64_SSE2_I16_MUL ||
                        bty == OP_TYPE_X64_SSE2_I16_DOT) {
                        ok = false; break;
                    }
                    if (bty == OP_TYPE_X64_JCC) {
                        int jl = (int)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, bop) >> 32);
                        if (jl == inner_lbl_id) { ok = false; break; }
                    }
                    steps++;
                }
                (void)ok;
            }
            free(jmp_cnt);
        }
    }
    uint32_t *jtf_jid = NULL, *jtf_fld = NULL;
    size_t n_jtf = 0, c_jtf = 0;

    F->x64_blk = MLIR_INVALID_HANDLE; // switch low-level helpers to direct byte emission
    F->n_fix = 0;
    if (jtab_push_cs) {
        uint8_t r = (uint8_t)jtab_reg;
        if (r >= 8) eb(F, 0x41);
        eb(F, (uint8_t)(0x50 + (r & 7)));
    }

    size_t replay_idx = 0, replay_end = 0, replay_ret = 0;
    bool in_replay = false;
    for (size_t i = 0; i < n_ops; ) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, in_replay ? replay_idx : i);
        MLIR_OpType ty = MLIR_GetOpType(ctx, op);
        if (in_replay && (ty == OP_TYPE_X64_LABEL || ty == OP_TYPE_X64_NOP)) {
            replay_idx++;
            if (replay_idx >= replay_end) { in_replay = false; i = replay_ret; }
            continue;
        }
        switch (ty) {
        case OP_TYPE_X64_NOP:
            break;
        case OP_TYPE_X64_LABEL: {
            int64_t id = MLIR_GetOpInlineI64(ctx, op);
            if (g_lbl_loop[(size_t)id]) {
                // Skip NOP padding on mid-loop latch labels that are fallen into from
                // a conditional branch/ALU op and immediately branch backward to an earlier header.
                bool is_fallthrough_latch = false;
                if (i > 0) {
                    size_t pi = i;
                    MLIR_OpType pty = OP_TYPE_X64_NOP;
                    while (pi > 0) {
                        pi--;
                        pty = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, pi));
                        if (pty != OP_TYPE_X64_NOP && pty != OP_TYPE_X64_LABEL) break;
                    }
                    if (pty != OP_TYPE_X64_JMP && pty != OP_TYPE_X64_RET) {
                        size_t q = x64_next_live(ctx, blk, i + 1, n_ops);
                        for (int st = 0; st < 6 && q < n_ops; st++) {
                            MLIR_OpHandle qop = MLIR_GetBlockOp(ctx, blk, q);
                            MLIR_OpType qty = MLIR_GetOpType(ctx, qop);
                            if (qty == OP_TYPE_X64_LABEL) break;
                            if (qty == OP_TYPE_X64_JCC) {
                                int ql = (int)(uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, qop) >> 32);
                                if ((size_t)ql < need && g_lbl_seen[(size_t)ql]) is_fallthrough_latch = true;
                                break;
                            }
                            if (qty == OP_TYPE_X64_JMP) {
                                int ql = (int)MLIR_GetOpInlineI64(ctx, qop);
                                if ((size_t)ql < need && g_lbl_seen[(size_t)ql]) is_fallthrough_latch = true;
                                break;
                            }
                            q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                    }
                }
                uint32_t rem = here(F) & 15u;
                if (rem != 0 && !is_fallthrough_latch) {
                    uint32_t pad = 16u - rem;
                    while (pad >= 4) { eb(F, 0x0F); eb(F, 0x1F); eb(F, 0x40); eb(F, 0x00); pad -= 4; }
                    if (pad == 3)      { eb(F, 0x0F); eb(F, 0x1F); eb(F, 0x00); }
                    else if (pad == 2) { eb(F, 0x66); eb(F, 0x90); }
                    else if (pad == 1) { eb(F, 0x90); }
                }
            }
            g_lbl_off[(size_t)id] = here(F);
            g_lbl_seen[(size_t)id] = 1;
            if (id == 0 && jtab_reg >= 0) {
                // lea jtab_reg, [rip + disp32]
                rex(F, 1, (uint8_t)jtab_reg, 0, 0);
                eb(F, 0x8D);
                eb(F, (uint8_t)(0x05 | (((uint8_t)jtab_reg & 7) << 3)));
                uint32_t fld = here(F); e32(F, 0);
                F->jtabs[0].lea_disp_off = fld;
            }
            break;
        }
        case OP_TYPE_X64_PUSH_R: {
            uint8_t r = (uint8_t)MLIR_GetOpInlineI64(ctx, op);
            if (r >= 8) eb(F, 0x41);
            eb(F, (uint8_t)(0x50 + (r & 7)));
            break;
        }
        case OP_TYPE_X64_POP_R: {
            uint8_t r = (uint8_t)MLIR_GetOpInlineI64(ctx, op);
            if (r >= 8) eb(F, 0x41);
            eb(F, (uint8_t)(0x58 + (r & 7)));
            break;
        }
        case OP_TYPE_X64_REP_STOSB: {
            eb(F, 0xF3); eb(F, 0xAA);
            break;
        }
        case OP_TYPE_X64_REP_MOVSB: {
            eb(F, 0xF3); eb(F, 0xA4);
            break;
        }
        case OP_TYPE_X64_REPNE_SCASB: {
            eb(F, 0xF2); eb(F, 0xAE);
            break;
        }
        case OP_TYPE_X64_REPE_CMPSB: {
            eb(F, 0xF3); eb(F, 0xA6);
            break;
        }
        case OP_TYPE_X64_SSE2_I16_ADD: {
            static const uint8_t v_add_bytes[67] = {
                0x66, 0x0F, 0x6E, 0xC8, 0xF2, 0x0F, 0x70, 0xC9, 0x00, 0x66, 0x0F, 0x70,
                0xC9, 0x00, 0x48, 0x83, 0xF9, 0x08, 0x72, 0x1C, 0xF3, 0x41, 0x0F, 0x6F,
                0x03, 0x66, 0x0F, 0xFD, 0xC1, 0xF3, 0x41, 0x0F, 0x7F, 0x03, 0x49, 0x83,
                0xC3, 0x10, 0x48, 0x83, 0xE9, 0x08, 0x48, 0x83, 0xF9, 0x08, 0x73, 0xE4,
                0x48, 0x85, 0xC9, 0x74, 0x0E, 0x66, 0x41, 0x01, 0x03, 0x49, 0x83, 0xC3,
                0x02, 0x48, 0x83, 0xE9, 0x01, 0x75, 0xF2,
            };
            for (size_t bi = 0; bi < sizeof(v_add_bytes); bi++) eb(F, v_add_bytes[bi]);
            break;
        }
        case OP_TYPE_X64_SSE2_I16_MUL: {
            static const uint8_t v_mul_bytes[118] = {
                0xF2, 0x0F, 0x70, 0xC9, 0x00, 0x66, 0x0F, 0x70, 0xC9, 0x00, 0x48, 0x83,
                0xF9, 0x08, 0x72, 0x39, 0xF3, 0x0F, 0x6F, 0x00, 0x66, 0x0F, 0x6F, 0xD0,
                0x66, 0x0F, 0xD5, 0xC1, 0x66, 0x0F, 0xE5, 0xD1, 0x66, 0x0F, 0x6F, 0xD8,
                0x66, 0x0F, 0x61, 0xC2, 0x66, 0x0F, 0x69, 0xDA, 0xF3, 0x41, 0x0F, 0x7F,
                0x03, 0xF3, 0x41, 0x0F, 0x7F, 0x5B, 0x10, 0x48, 0x83, 0xC0, 0x10, 0x49,
                0x83, 0xC3, 0x20, 0x48, 0x83, 0xE9, 0x08, 0x48, 0x83, 0xF9, 0x08, 0x73,
                0xC7, 0x48, 0x85, 0xC9, 0x74, 0x28, 0x66, 0x0F, 0xC4, 0x00, 0x00, 0x66,
                0x0F, 0x6F, 0xD0, 0x66, 0x0F, 0xD5, 0xC1, 0x66, 0x0F, 0xE5, 0xD1, 0x66,
                0x0F, 0x61, 0xC2, 0x66, 0x41, 0x0F, 0x7E, 0x03, 0x48, 0x83, 0xC0, 0x02,
                0x49, 0x83, 0xC3, 0x04, 0x48, 0x83, 0xE9, 0x01, 0x75, 0xD8,
            };
            for (size_t bi = 0; bi < sizeof(v_mul_bytes); bi++) eb(F, v_mul_bytes[bi]);
            break;
        }
        case OP_TYPE_X64_SSE2_I16_DOT: {
            static const uint8_t v_dot_bytes[113] = {
                0x66, 0x0F, 0xEF, 0xD2, 0x48, 0x83, 0xF9, 0x08, 0x72, 0x23, 0xF3, 0x41,
                0x0F, 0x6F, 0x03, 0xF3, 0x0F, 0x6F, 0x08, 0x66, 0x0F, 0xF5, 0xC1, 0x66,
                0x0F, 0xFE, 0xD0, 0x49, 0x83, 0xC3, 0x10, 0x48, 0x83, 0xC0, 0x10, 0x48,
                0x83, 0xE9, 0x08, 0x48, 0x83, 0xF9, 0x08, 0x73, 0xDD, 0x66, 0x0F, 0x70,
                0xC2, 0x4E, 0x66, 0x0F, 0xFE, 0xD0, 0x66, 0x0F, 0x70, 0xC2, 0xE5, 0x66,
                0x0F, 0xFE, 0xD0, 0x48, 0x85, 0xC9, 0x74, 0x29, 0x66, 0x0F, 0xEF, 0xC0,
                0x66, 0x0F, 0xEF, 0xC9, 0x66, 0x41, 0x0F, 0xC4, 0x03, 0x00, 0x66, 0x0F,
                0xC4, 0x08, 0x00, 0x66, 0x0F, 0xF5, 0xC1, 0x66, 0x0F, 0xFE, 0xD0, 0x49,
                0x83, 0xC3, 0x02, 0x48, 0x83, 0xC0, 0x02, 0x48, 0x83, 0xE9, 0x01, 0x75,
                0xDF, 0x66, 0x0F, 0x7E, 0xD0,
            };
            for (size_t bi = 0; bi < sizeof(v_dot_bytes); bi++) eb(F, v_dot_bytes[bi]);
            break;
        }
        case OP_TYPE_X64_SUB_RSP: {
            uint32_t imm = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
            if (imm <= 127) { eb(F, 0x48); eb(F, 0x83); modrm(F, 3, 5, RSP); eb(F, (uint8_t)imm); }
            else            { rex(F, 1, 0, 0, RSP); eb(F, 0x81); modrm(F, 3, 5, RSP); e32(F, imm); }
            break;
        }
        case OP_TYPE_X64_ADD_RSP: {
            uint32_t imm = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
            if (imm <= 127) { eb(F, 0x48); eb(F, 0x83); modrm(F, 3, 0, RSP); eb(F, (uint8_t)imm); }
            else            { rex(F, 1, 0, 0, RSP); eb(F, 0x81); modrm(F, 3, 0, RSP); e32(F, imm); }
            break;
        }
        case OP_TYPE_X64_LEAVE: eb(F, 0xC9); break;
        case OP_TYPE_X64_RET:
            if (jtab_push_cs) {
                uint8_t r = (uint8_t)jtab_reg;
                if (r >= 8) eb(F, 0x41);
                eb(F, (uint8_t)(0x58 + (r & 7)));
            }
            eb(F, 0xC3);
            break;
        case OP_TYPE_X64_UD2:   eb(F, 0x0F); eb(F, 0x0B); break;
        case OP_TYPE_X64_MOV_RR: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            mov_rr(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_MOV_RI: {
            uint64_t v = (uint64_t)MLIR_GetAttributeInteger(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE));
            int64_t imm = MLIR_GetAttributeInteger(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_IMM));
            mov_ri(F, (uint8_t)(v & 15), imm, (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_MOV_RI32: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t r = (uint8_t)(v & 15);
            int w = (int)((v >> 8) & 1);
            int64_t imm = w ? (int64_t)(int32_t)(uint32_t)(v >> 32) : (int64_t)(uint32_t)(v >> 32);
            mov_ri(F, r, imm, w);
            // Coalesce runs of >= 2 contiguous 8-byte stack zero stores into 16-byte `movups %xmm0`.
            if (g_x64_opt_level >= 2 && imm == 0 && !in_replay) {
                int32_t offs[256];
                size_t idxs[256];
                size_t cnt = 0;
                size_t q = i + 1;
                while (cnt < 256) {
                    q = x64_next_live(ctx, blk, q, n_ops);
                    if (q >= n_ops) break;
                    MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, q);
                    MLIR_OpType sty = MLIR_GetOpType(ctx, sop);
                    if (sty != OP_TYPE_X64_STORE_RBP && sty != OP_TYPE_X64_STORE_RBP_SIZED) break;
                    uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, sop);
                    uint8_t sr = (uint8_t)(sv & 15);
                    int is8 = (sty == OP_TYPE_X64_STORE_RBP) ? ((int)((sv >> 8) & 1) == 1)
                                                             : ((int)((sv >> 4) & 15) == 8);
                    int32_t soff = (int32_t)(uint32_t)(sv >> 32);
                    if (sr != r || !is8) break;
                    if (cnt > 0 && soff != offs[cnt - 1] - 8) break;
                    offs[cnt] = soff;
                    idxs[cnt] = q;
                    cnt++;
                    q++;
                }
                if (cnt >= 2) {
                    eb(F, 0x0F); eb(F, 0x57); eb(F, 0xC0); // xorps %xmm0, %xmm0
                    size_t k = 0;
                    for (; k + 1 < cnt; k += 2) {
                        eb(F, 0x0F); eb(F, 0x11); emit_frame_modrm(F, 0, offs[k]); // movups %xmm0, disp(%rsp/%rbp)
                    }
                    if (k < cnt) store_rbp(F, offs[k], r, 1);
                    i = idxs[cnt - 1];
                } else {
                    // Also coalesce runs of >= 2 contiguous 8-byte memory zero stores (`memset(p, 0, 16..64)`).
                    uint8_t mbase = 0;
                    cnt = 0;
                    q = i + 1;
                    while (cnt < 64) {
                        q = x64_next_live(ctx, blk, q, n_ops);
                        if (q >= n_ops) break;
                        MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, q);
                        MLIR_OpType sty = MLIR_GetOpType(ctx, sop);
                        if (sty != OP_TYPE_X64_STORE_MEM && sty != OP_TYPE_X64_STORE_MEM_DISP) break;
                        uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, sop);
                        uint8_t sb = (uint8_t)(sv & 15), sr = (uint8_t)((sv >> 4) & 15);
                        int snb = (int)((sv >> 8) & 15);
                        int32_t sdisp = (sty == OP_TYPE_X64_STORE_MEM_DISP) ? (int32_t)(uint32_t)(sv >> 32) : 0;
                        if (sr != r || snb != 8) break;
                        if (cnt == 0) mbase = sb;
                        else if (sb != mbase || sdisp != offs[cnt - 1] + 8) break;
                        offs[cnt] = sdisp;
                        idxs[cnt] = q;
                        cnt++;
                        q++;
                    }
                    if (cnt >= 2) {
                        eb(F, 0x0F); eb(F, 0x57); eb(F, 0xC0); // xorps %xmm0, %xmm0
                        size_t k = 0;
                        for (; k + 1 < cnt; k += 2) {
                            rex(F, 0, 0, 0, mbase); eb(F, 0x0F); eb(F, 0x11);
                            modrm_mem_disp(F, 0, mbase, offs[k]); // movups %xmm0, disp(%base)
                        }
                        if (k < cnt) store_mem_disp(F, mbase, r, 8, offs[k]);
                        i = idxs[cnt - 1];
                    }
                }
            }
            break;
        }
        case OP_TYPE_X64_ALU_RR: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            alu_rr(F, (uint8_t)((v >> 12) & 0xff), (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_ALU_RI: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            alu_ri(F, (uint8_t)((v >> 4) & 7), (uint8_t)(v & 15), (int32_t)(uint32_t)(v >> 32), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_TEST_RI: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15);
            int w = (int)((v >> 8) & 1);
            uint32_t imm = (uint32_t)(v >> 32);
            rex(F, w, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 0, reg); e32(F, imm);
            break;
        }
        case OP_TYPE_X64_TEST_MEM_DISP_IMM8: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15);
            uint8_t imm8 = (uint8_t)((v >> 8) & 0xffu);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, 0, 0, 0, base); eb(F, 0xF6); modrm_mem_disp(F, 0, base, disp); eb(F, imm8);
            break;
        }
        case OP_TYPE_X64_ALU_MEM_DISP_IMM8: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15);
            uint8_t ext = (uint8_t)((v >> 4) & 7);
            uint8_t imm8 = (uint8_t)((v >> 8) & 0xffu);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, 0, 0, 0, base); eb(F, 0x80); modrm_mem_disp(F, ext, base, disp); eb(F, imm8);
            break;
        }
        case OP_TYPE_X64_ADD_RI: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15);
            uint32_t imm = (uint32_t)(v >> 32);
            rex(F, 1, 0, 0, reg); eb(F, 0x81); modrm(F, 3, 0, reg); e32(F, imm);
            break;
        }
        case OP_TYPE_X64_AND_EAX_IMM: {
            uint32_t mask = (uint32_t)MLIR_GetOpInlineI64(ctx, op);
            eb(F, 0x25); e32(F, mask);
            break;
        }
        case OP_TYPE_X64_IMUL_RR: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            imul_rr(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_IMUL_RI: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            imul_ri(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int32_t)(uint32_t)(v >> 32), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_IDIV: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15); int w = (int)((v >> 8) & 1);
            if ((v >> 12) & 1) {
                rex(F, w, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 5, reg); // imul reg
            } else if (g_x64_opt_level >= 2 && w == 1 && reg != RAX && reg != RDX) {
                // BypassSlowDivision: when 0 <= dividend, divisor < 2^31, 32-bit
                // unsigned `divl` (~12 cyc) is exact and 3-5x faster than 64-bit `idivq`.
                mov_rr(F, RDX, RAX, 1);
                alu_rr(F, 0x09, RDX, reg, 1); // or reg, %rdx
                rex(F, 1, 0, 0, RDX); eb(F, 0xC1); modrm(F, 3, 5, RDX); eb(F, 31); // shr $31, %rdx
                eb(F, 0x75); eb(F, (uint8_t)((reg >= 8 ? 3 : 2) + 2)); // jne .slow
                rex(F, 0, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 6, reg); // divl reg32 (RDX==0)
                eb(F, 0xEB); eb(F, 5); // jmp .done (skips 2-byte cqo + 3-byte idivq)
                eb(F, 0x48); eb(F, 0x99); // cqo
                rex(F, 1, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 7, reg); // idivq reg64
            } else {
                if (w) eb(F, 0x48);
                eb(F, 0x99);
                rex(F, w, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 7, reg);
            }
            break;
        }
        case OP_TYPE_X64_DIV: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15); int w = (int)((v >> 8) & 1);
            if ((v >> 12) & 1) {
                rex(F, w, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 4, reg); // mul reg
            } else if (g_x64_opt_level >= 2 && w == 1 && reg != RAX && reg != RDX) {
                // BypassSlowDivision: when (dividend | divisor) < 2^32, 32-bit
                // `divl` (~12 cyc) is exact and 3-5x faster than 64-bit `divq`.
                mov_rr(F, RDX, RAX, 1);
                alu_rr(F, 0x09, RDX, reg, 1); // or reg, %rdx
                rex(F, 1, 0, 0, RDX); eb(F, 0xC1); modrm(F, 3, 5, RDX); eb(F, 32); // shr $32, %rdx
                eb(F, 0x75); eb(F, (uint8_t)((reg >= 8 ? 3 : 2) + 2)); // jne .slow
                rex(F, 0, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 6, reg); // divl reg32 (RDX==0)
                eb(F, 0xEB); eb(F, 5); // jmp .done (skips 2-byte xor edx,edx + 3-byte divq)
                alu_rr(F, 0x31, RDX, RDX, 0); // xor %edx, %edx
                rex(F, 1, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 6, reg); // divq reg64
            } else {
                alu_rr(F, 0x31, RDX, RDX, 0);
                rex(F, w, 0, 0, reg); eb(F, 0xF7); modrm(F, 3, 6, reg);
            }
            break;
        }
        case OP_TYPE_X64_SHIFT_CL: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15); int ext = (int)((v >> 4) & 7); int w = (int)((v >> 8) & 1);
            rex(F, w, 0, 0, reg); eb(F, 0xD3); modrm(F, 3, ext, reg);
            break;
        }
        case OP_TYPE_X64_SHIFT_IMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15); int ext = (int)((v >> 4) & 7);
            int w = (int)((v >> 8) & 3); uint8_t imm = (uint8_t)((v >> 12) & 0xff);
            if (w == 2) { eb(F, 0x66); w = 0; }
            if (imm == 1) { rex(F, w, 0, 0, reg); eb(F, 0xD1); modrm(F, 3, ext, reg); }
            else          { rex(F, w, 0, 0, reg); eb(F, 0xC1); modrm(F, 3, ext, reg); eb(F, imm); }
            break;
        }
        case OP_TYPE_X64_LOAD_RBP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_rbp(F, (uint8_t)(v & 15), (int32_t)(uint32_t)(v >> 32), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_STORE_RBP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_rbp(F, (int32_t)(uint32_t)(v >> 32), (uint8_t)(v & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_ALU_RM_RBP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15);
            int w = (int)((v >> 8) & 1);
            uint8_t opc = (uint8_t)((v >> 12) & 0xff);
            int32_t off = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, reg, 0, 0); eb(F, opc); emit_frame_modrm(F, reg, off);
            break;
        }
        case OP_TYPE_X64_ADD_RBP_IMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            int w = (int)(v & 1);
            int32_t imm = (int32_t)(int16_t)(uint16_t)((v >> 8) & 0xffffu);
            int32_t off = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, 0, 0, 0);
            if (imm >= -128 && imm <= 127) {
                eb(F, 0x83); emit_frame_modrm(F, 0, off); eb(F, (uint8_t)(int8_t)imm);
            } else {
                eb(F, 0x81); emit_frame_modrm(F, 0, off); e32(F, (uint32_t)imm);
            }
            break;
        }
        case OP_TYPE_X64_LOAD_RBP_SIZED: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_rbp_sized(F, (uint8_t)(v & 15), (int32_t)(uint32_t)(v >> 32), (int)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_STORE_RBP_SIZED: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_rbp_sized(F, (int32_t)(uint32_t)(v >> 32), (uint8_t)(v & 15), (int)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_LEA_RBP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            lea_rbp(F, (uint8_t)(v & 15), (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_LOAD_MEM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_mem(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 15), ((v >> 12) & 1) != 0);
            break;
        }
        case OP_TYPE_X64_STORE_MEM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 15));
            break;
        }
        case OP_TYPE_X64_LOAD_MEM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_mem_disp(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                          (int)((v >> 8) & 15), ((v >> 12) & 1) != 0,
                          (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem_disp(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                           (int)((v >> 8) & 15), (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_DISP_IMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15);
            int nb = (int)((v >> 4) & 15);
            int16_t imm16 = (int16_t)(uint16_t)((v >> 8) & 0xffffu);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            if (nb == 1) {
                rex(F, 0, 0, 0, base); eb(F, 0xC6); modrm_mem_disp(F, 0, base, disp);
                eb(F, (uint8_t)imm16);
            } else if (nb == 2) {
                eb(F, 0x66); rex(F, 0, 0, 0, base); eb(F, 0xC7); modrm_mem_disp(F, 0, base, disp);
                uint16_t u16 = (uint16_t)imm16;
                eb(F, (uint8_t)(u16 & 0xff)); eb(F, (uint8_t)(u16 >> 8));
            } else if (nb == 4) {
                rex(F, 0, 0, 0, base); eb(F, 0xC7); modrm_mem_disp(F, 0, base, disp);
                e32(F, (uint32_t)(int32_t)imm16);
            } else {
                rex(F, 1, 0, 0, base); eb(F, 0xC7); modrm_mem_disp(F, 0, base, disp);
                e32(F, (uint32_t)(int32_t)imm16);
            }
            break;
        }
        case OP_TYPE_X64_LOAD_MEM_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_mem_sib(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                         (uint8_t)((v >> 8) & 15), (int)((v >> 12) & 3),
                         (int)((v >> 16) & 15), ((v >> 20) & 1) != 0,
                         (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem_sib(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                          (uint8_t)((v >> 8) & 15), (int)((v >> 12) & 3),
                          (int)((v >> 16) & 15), (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_SIB_IMM8: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem_sib_imm8(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                               (int)((v >> 12) & 3), (uint8_t)((v >> 16) & 0xff),
                               (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_ALU_MR_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15), idx = (uint8_t)((v >> 4) & 15), src = (uint8_t)((v >> 8) & 15);
            int scale = (int)((v >> 12) & 3), w = (int)((v >> 14) & 1), is_16 = (int)((v >> 15) & 1);
            uint8_t opc = (uint8_t)((v >> 16) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            if (is_16) eb(F, 0x66);
            rex(F, is_16 ? 0 : w, src, idx, base);
            eb(F, opc);
            modrm_mem_sib_disp(F, src, base, idx, scale, disp);
            break;
        }
        case OP_TYPE_X64_LEA_MEM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t dst = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15);
            int is_32 = (int)((v >> 8) & 1);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, is_32 ? 0 : 1, dst, 0, base);
            eb(F, 0x8D);
            modrm_mem_disp(F, dst, base, disp);
            break;
        }
        case OP_TYPE_X64_LEA_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t dst = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15), idx = (uint8_t)((v >> 8) & 15);
            int scale = (int)((v >> 12) & 3), is_32 = (int)((v >> 14) & 1);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, is_32 ? 0 : 1, dst, idx, base);
            eb(F, 0x8D);
            modrm_mem_sib_disp(F, dst, base, idx, scale, disp);
            break;
        }
        case OP_TYPE_X64_LEA_RIP_DATA: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            lea_rip_data(F, (uint8_t)(v & 15), (int64_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_LEA_RIP_FUNC: {
            uint8_t reg = (uint8_t)MLIR_GetAttributeInteger(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE));
            string sym = MLIR_GetAttributeString(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME));
            lea_rip_func(F, reg, sym);
            break;
        }
        case OP_TYPE_X64_MOVSX: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t dst = (uint8_t)(v & 15), src = (uint8_t)((v >> 4) & 15);
            int bits = (int)((v >> 8) & 0xff);
            if (bits == 32)      { rex(F, 1, dst, 0, src); eb(F, 0x63); modrm(F, 3, dst, src); }
            else if (bits == 16) { rex(F, 1, dst, 0, src); eb(F, 0x0F); eb(F, 0xBF); modrm(F, 3, dst, src); }
            else                 { rex(F, 1, dst, 0, src); eb(F, 0x0F); eb(F, 0xBE); modrm(F, 3, dst, src); }
            break;
        }
        case OP_TYPE_X64_SETCC_AL: {
            setcc_al(F, (int)MLIR_GetOpInlineI64(ctx, op));
            break;
        }
        case OP_TYPE_X64_SETCC8: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            setcc8(F, (int)(v & 15), (uint8_t)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_MOVZX_EAX_AL: {
            eb(F, 0x0F); eb(F, 0xB6); modrm(F, 3, RAX, RAX);
            break;
        }
        case OP_TYPE_X64_ALU8_AL_CL: {
            eb(F, (uint8_t)MLIR_GetOpInlineI64(ctx, op)); modrm(F, 3, RCX, RAX);
            break;
        }
        case OP_TYPE_X64_CMOVCC: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            cmovcc(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 12) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_CMP_MEM_DISP_IMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15);
            int nb = (int)((v >> 4) & 15);
            int8_t imm8 = (int8_t)(uint8_t)((v >> 8) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            if (nb == 1) {
                rex(F, 0, 0, 0, base); eb(F, 0x80); modrm_mem_disp(F, 7, base, disp); eb(F, (uint8_t)imm8);
            } else {
                rex(F, nb == 8 ? 1 : 0, 0, 0, base); eb(F, 0x83); modrm_mem_disp(F, 7, base, disp); eb(F, (uint8_t)imm8);
            }
            break;
        }
        case OP_TYPE_X64_CMP_RM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15);
            int w = (int)((v >> 8) & 1);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, reg, 0, base); eb(F, 0x3B); modrm_mem_disp(F, reg, base, disp);
            break;
        }
        case OP_TYPE_X64_ALU_RM_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15), idx = (uint8_t)((v >> 8) & 15);
            int scale = (int)((v >> 12) & 3), w = (int)((v >> 16) & 1);
            uint8_t opc = (uint8_t)((v >> 20) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, reg, idx, base); eb(F, opc); modrm_mem_sib_disp(F, reg, base, idx, scale, disp);
            break;
        }
        case OP_TYPE_X64_ALU_RM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t reg = (uint8_t)(v & 15), base = (uint8_t)((v >> 4) & 15);
            int w = (int)((v >> 8) & 1);
            uint8_t opc = (uint8_t)((v >> 12) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, reg, 0, base); eb(F, opc); modrm_mem_disp(F, reg, base, disp);
            break;
        }
        case OP_TYPE_X64_CMP_MEM_SIB_IMM8: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15), idx = (uint8_t)((v >> 4) & 15);
            int scale = (int)((v >> 8) & 3), nb = (int)((v >> 12) & 15);
            int8_t imm8 = (int8_t)(uint8_t)((v >> 16) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            if (nb == 1) {
                rex(F, 0, 0, idx, base); eb(F, 0x80); modrm_mem_sib_disp(F, 7, base, idx, scale, disp); eb(F, (uint8_t)imm8);
            } else {
                rex(F, nb == 8 ? 1 : 0, 0, idx, base); eb(F, 0x83); modrm_mem_sib_disp(F, 7, base, idx, scale, disp); eb(F, (uint8_t)imm8);
            }
            break;
        }
        case OP_TYPE_X64_ADD_MEM_DISP_IMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15);
            int ext = (int)((v >> 4) & 7), w = (int)((v >> 8) & 1);
            int8_t imm8 = (int8_t)(uint8_t)((v >> 12) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, 0, 0, base); eb(F, 0x83); modrm_mem_disp(F, (uint8_t)ext, base, disp); eb(F, (uint8_t)imm8);
            break;
        }
        case OP_TYPE_X64_ADD_MR_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t base = (uint8_t)(v & 15), reg = (uint8_t)((v >> 4) & 15);
            int w = (int)((v >> 8) & 1);
            uint8_t opc = (uint8_t)((v >> 12) & 0xff);
            int32_t disp = (int32_t)(uint32_t)(v >> 32);
            rex(F, w, reg, 0, base); eb(F, opc); modrm_mem_disp(F, reg, base, disp);
            break;
        }
        case OP_TYPE_X64_JMP: {
            int lbl = (int)MLIR_GetOpInlineI64(ctx, op);
            if (!in_replay && disp_lbl >= 0 && lbl == disp_lbl && disp_dup_cnt < 128) {
                size_t nxt = x64_next_live(ctx, blk, i + 1, n_ops);
                bool fall_disp = (nxt < n_ops &&
                                  MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, nxt)) == OP_TYPE_X64_LABEL &&
                                  (int)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, nxt)) == disp_lbl);
                if (!fall_disp) {
                    in_replay = true;
                    replay_idx = disp_start;
                    replay_end = disp_end + 1;
                    replay_ret = i + 1;
                    disp_dup_cnt++;
                    continue;
                }
            }
            if (rot_cmp && (size_t)lbl < need && g_lbl_seen[lbl] &&
                rot_cmp[lbl] != MLIR_INVALID_HANDLE && g_lbl_seen[rot_body[lbl]]) {
                // Bottom-test loop rotation: emit `[movsx] ; cmp/test ; jcc^1 BODY ; [jmp EXIT]`
                if (rot_pre && rot_pre[lbl] != MLIR_INVALID_HANDLE) {
                    MLIR_OpType rpt = MLIR_GetOpType(ctx, rot_pre[lbl]);
                    uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, rot_pre[lbl]);
                    if (rpt == OP_TYPE_X64_MOVSX) {
                        uint8_t pd = (uint8_t)(pv & 15), ps = (uint8_t)((pv >> 4) & 15);
                        int pbits = (int)((pv >> 8) & 0xff);
                        if (pbits == 32)      { rex(F, 1, pd, 0, ps); eb(F, 0x63); modrm(F, 3, pd, ps); }
                        else if (pbits == 16) { rex(F, 1, pd, 0, ps); eb(F, 0x0F); eb(F, 0xBF); modrm(F, 3, pd, ps); }
                        else                  { rex(F, 1, pd, 0, ps); eb(F, 0x0F); eb(F, 0xBE); modrm(F, 3, pd, ps); }
                    } else if (rpt == OP_TYPE_X64_LOAD_MEM) {
                        load_mem(F, (uint8_t)(pv & 15), (uint8_t)((pv >> 4) & 15),
                                 (int)((pv >> 8) & 15), ((pv >> 12) & 1) != 0);
                    } else if (rpt == OP_TYPE_X64_LOAD_MEM_DISP) {
                        load_mem_disp(F, (uint8_t)(pv & 15), (uint8_t)((pv >> 4) & 15),
                                      (int)((pv >> 8) & 15), ((pv >> 12) & 1) != 0,
                                      (int32_t)(uint32_t)(pv >> 32));
                    }
                }
                if (rot_pre2 && rot_pre2[lbl] != MLIR_INVALID_HANDLE) {
                    uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, rot_pre2[lbl]);
                    load_mem_sib(F, (uint8_t)(pv & 15), (uint8_t)((pv >> 4) & 15),
                                 (uint8_t)((pv >> 8) & 15), (int)((pv >> 12) & 3),
                                 (int)((pv >> 16) & 15), ((pv >> 20) & 1) != 0,
                                 (int32_t)(uint32_t)(pv >> 32));
                }
                MLIR_OpHandle cop = rot_cmp[lbl];
                MLIR_OpType cty = MLIR_GetOpType(ctx, cop);
                uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, cop);
                if (cty == OP_TYPE_X64_ALU_RI) {
                    alu_ri(F, (int)((cv >> 4) & 7), (uint8_t)(cv & 15),
                           (int32_t)(uint32_t)(cv >> 32), (int)((cv >> 8) & 1));
                } else if (cty == OP_TYPE_X64_ALU_RR) {
                    alu_rr(F, (uint8_t)((cv >> 12) & 0xff), (uint8_t)(cv & 15),
                           (uint8_t)((cv >> 4) & 15), (int)((cv >> 8) & 1));
                } else if (cty == OP_TYPE_X64_CMP_MEM_DISP_IMM) {
                    uint8_t base = (uint8_t)(cv & 15);
                    int nb = (int)((cv >> 4) & 15);
                    int8_t imm8 = (int8_t)(uint8_t)((cv >> 8) & 0xff);
                    int32_t disp = (int32_t)(uint32_t)(cv >> 32);
                    if (nb == 1) { rex(F, 0, 0, 0, base); eb(F, 0x80); modrm_mem_disp(F, 7, base, disp); eb(F, (uint8_t)imm8); }
                    else         { rex(F, nb == 8 ? 1 : 0, 0, 0, base); eb(F, 0x83); modrm_mem_disp(F, 7, base, disp); eb(F, (uint8_t)imm8); }
                } else if (cty == OP_TYPE_X64_CMP_RM_DISP) {
                    uint8_t reg = (uint8_t)(cv & 15), base = (uint8_t)((cv >> 4) & 15);
                    int w = (int)((cv >> 8) & 1);
                    int32_t disp = (int32_t)(uint32_t)(cv >> 32);
                    rex(F, w, reg, 0, base); eb(F, 0x3B); modrm_mem_disp(F, reg, base, disp);
                } else if (cty == OP_TYPE_X64_ALU_RM_SIB) {
                    uint8_t reg = (uint8_t)(cv & 15), base = (uint8_t)((cv >> 4) & 15), idx = (uint8_t)((cv >> 8) & 15);
                    int scale = (int)((cv >> 12) & 3), w = (int)((cv >> 16) & 1);
                    uint8_t opc = (uint8_t)((cv >> 20) & 0xff);
                    int32_t disp = (int32_t)(uint32_t)(cv >> 32);
                    rex(F, w, reg, idx, base); eb(F, opc); modrm_mem_sib_disp(F, reg, base, idx, scale, disp);
                } else if (cty == OP_TYPE_X64_ALU_RM_DISP) {
                    uint8_t reg = (uint8_t)(cv & 15), base = (uint8_t)((cv >> 4) & 15);
                    int w = (int)((cv >> 8) & 1);
                    uint8_t opc = (uint8_t)((cv >> 12) & 0xff);
                    int32_t disp = (int32_t)(uint32_t)(cv >> 32);
                    rex(F, w, reg, 0, base); eb(F, opc); modrm_mem_disp(F, reg, base, disp);
                }
                int bcc = rot_cc[lbl] ^ 1;
                int blbl = rot_body[lbl];
                int32_t rel = (int32_t)g_lbl_off[blbl] - (int32_t)(here(F) + 2);
                if (rel >= -128 && rel <= 127) {
                    eb(F, (uint8_t)(0x70 + bcc)); eb(F, (uint8_t)(int8_t)rel);
                } else {
                    eb(F, 0x0F); eb(F, (uint8_t)(0x80 + bcc));
                    uint32_t fld = here(F); e32(F, 0);
                    add_fix(F, blbl, fld);
                }
                // Fall through if next live op is `label rot_exit[lbl]`!
                int elbl = rot_exit[lbl];
                if (elbl < 0) {
                    // Case 2: jump straight to the exit-edge code right after jcc in header!
                    int32_t erel = (int32_t)rot_exit_off[lbl] - (int32_t)(here(F) + 2);
                    if (erel >= -128 && erel <= 127) {
                        eb(F, 0xEB); eb(F, (uint8_t)(int8_t)erel);
                    } else {
                        eb(F, 0xE9);
                        e32(F, (uint32_t)((int32_t)rot_exit_off[lbl] - (int32_t)(here(F) + 4)));
                    }
                } else {
                    size_t nxt = x64_next_live(ctx, blk, i + 1, n_ops);
                    bool fall_exit = (nxt < n_ops &&
                                      MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, nxt)) == OP_TYPE_X64_LABEL &&
                                      (int)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, nxt)) == elbl);
                    if (!fall_exit) {
                        eb(F, 0xE9); uint32_t fld = here(F); e32(F, 0);
                        add_fix(F, elbl, fld);
                    }
                }
                break;
            }
            if (g_lbl_seen[lbl]) {
                int32_t rel = (int32_t)g_lbl_off[lbl] - (int32_t)(here(F) + 2);
                if (rel >= -128 && rel <= 127) {
                    eb(F, 0xEB); eb(F, (uint8_t)(int8_t)rel);
                    break;
                }
            }
            eb(F, 0xE9); uint32_t fld = here(F); e32(F, 0);
            add_fix(F, lbl, fld);
            break;
        }
        case OP_TYPE_X64_JCC: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            int cc = (int)(v & 15);
            int lbl = (int)(uint32_t)(v >> 32);
            if (g_lbl_seen[lbl]) {
                int32_t rel = (int32_t)g_lbl_off[lbl] - (int32_t)(here(F) + 2);
                if (rel >= -128 && rel <= 127) {
                    eb(F, (uint8_t)(0x70 + cc)); eb(F, (uint8_t)(int8_t)rel);
                    break;
                }
            }
            eb(F, 0x0F); eb(F, (uint8_t)(0x80 + cc));
            uint32_t fld = here(F); e32(F, 0);
            add_fix(F, lbl, fld);
            if (!in_replay && rot_jcc) {
                for (size_t r = 0; r < need; r++) {
                    if (rot_jcc[r] == op) { rot_exit_off[r] = here(F); break; }
                }
            }
            break;
        }
        case OP_TYPE_X64_JTAB_DISPATCH: {
            size_t jid = (size_t)MLIR_GetOpInlineI64(ctx, op);
            if (jid == 0 && jtab_reg >= 0) {
                uint8_t jr = (uint8_t)jtab_reg;
                if (g_x64_abs64_jtabs) {
                    // jmp QWORD PTR [jr + rax*8]
                    rex(F, 0, 0, RAX, jr);
                    eb(F, 0xFF);
                    modrm_mem_sib_disp(F, 4, jr, RAX, 3, 0);
                    break;
                }
                // movsxd rax, DWORD PTR [jr + rax*4]
                rex(F, 1, RAX, RAX, jr);
                eb(F, 0x63);
                modrm_mem_sib_disp(F, RAX, jr, RAX, 2, 0);
                // add rax, jr
                alu_rr(F, 0x01, RAX, jr, 1);
                // jmp rax
                eb(F, 0xFF); eb(F, 0xE0);
                break;
            }
            // lea rcx, [rip + disp32]
            eb(F, 0x48); eb(F, 0x8D); eb(F, 0x0D);
            uint32_t fld = here(F); e32(F, 0);
            if (jid < F->n_jtabs) {
                if (n_jtf == c_jtf) {
                    size_t nc = c_jtf ? c_jtf * 2 : 32;
                    jtf_jid = (uint32_t *)realloc(jtf_jid, nc * sizeof(uint32_t));
                    jtf_fld = (uint32_t *)realloc(jtf_fld, nc * sizeof(uint32_t));
                    c_jtf = nc;
                }
                jtf_jid[n_jtf] = (uint32_t)jid;
                jtf_fld[n_jtf] = fld;
                n_jtf++;
            }
            if (g_x64_abs64_jtabs) {
                // jmp QWORD PTR [rcx + rax*8]
                eb(F, 0xFF); eb(F, 0x24); eb(F, 0xC1);
                break;
            }
            // movsxd rax, DWORD PTR [rcx + rax*4]
            eb(F, 0x48); eb(F, 0x63); eb(F, 0x04); eb(F, 0x81);
            // add rcx, rax
            eb(F, 0x48); eb(F, 0x01); eb(F, 0xC1);
            // jmp rcx
            eb(F, 0xFF); eb(F, 0xE1);
            break;
        }
        case OP_TYPE_X64_CALL_SYM: {
            string sym = MLIR_GetAttributeString(ctx, MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME));
            // Sibling tail-call optimization (-O2):
            // `call @sym ; [dead mov r, eax] ; <exact epilogue> ; ret` -> `<exact epilogue> ; jmp @sym`
            // Safe when caller has no allocas/vastart, no jtab_push_cs, and no stack-passed args.
            if (g_x64_opt_level >= 2 && !F->fast_ra && !F->has_alloca && !F->has_vastart && !jtab_push_cs) {
                bool pushed_args = false;
                for (size_t pi = i; pi-- > 0 && i - pi <= 24; ) {
                    MLIR_OpType pt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, pi));
                    if (pt == OP_TYPE_X64_LABEL || pt == OP_TYPE_X64_JMP || pt == OP_TYPE_X64_JCC ||
                        pt == OP_TYPE_X64_CALL_SYM || pt == OP_TYPE_X64_CALL_REG || pt == OP_TYPE_X64_RET)
                        break;
                    if (pt == OP_TYPE_X64_PUSH_R || pt == OP_TYPE_X64_SUB_RSP) {
                        // Ignore prologue ops at very start of function (pi < 12).
                        if (pi >= 12) { pushed_args = true; break; }
                    }
                }
                if (!pushed_args) {
                    size_t q = x64_next_live(ctx, blk, i + 1, n_ops);
                    int moved_dst = -1;
                    // Allow a single `mov r, RAX` (call result stored into dead reg or return-block arg).
                    if (q < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) == OP_TYPE_X64_MOV_RR) {
                        uint64_t mv = (uint64_t)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q));
                        if (((mv >> 4) & 15) == RAX) {
                            moved_dst = (int)(mv & 15);
                            q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                    }
                    // Also follow a single `jmp .L_ret` to a shared return block!
                    size_t skip_to = q;
                    bool via_jmp = false;
                    if (q < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) == OP_TYPE_X64_JMP) {
                        int tgt = (int)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q));
                        for (size_t li = 0; li < n_ops; li++) {
                            MLIR_OpHandle lop = MLIR_GetBlockOp(ctx, blk, li);
                            if (MLIR_GetOpType(ctx, lop) == OP_TYPE_X64_LABEL &&
                                (int)MLIR_GetOpInlineI64(ctx, lop) == tgt) {
                                skip_to = q; // only skip up to the JMP (not the shared return block!)
                                via_jmp = true;
                                q = x64_next_live(ctx, blk, li + 1, n_ops);
                                if (moved_dst >= 0 && q < n_ops &&
                                    MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) == OP_TYPE_X64_MOV_RR) {
                                    uint64_t mv2 = (uint64_t)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q));
                                    if ((int)(mv2 & 15) == RAX && (int)((mv2 >> 4) & 15) == moved_dst)
                                        q = x64_next_live(ctx, blk, q + 1, n_ops);
                                }
                                break;
                            }
                        }
                    }
                    bool epi_ok = true;
                    if (F->omit_fp) {
                        if (F->fp_pad) {
                            if (q >= n_ops || MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) != OP_TYPE_X64_ADD_RSP ||
                                MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q)) != 8) epi_ok = false;
                            else q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                        for (int j = F->n_cs - 1; j >= 0 && epi_ok; j--) {
                            if (q >= n_ops || MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) != OP_TYPE_X64_POP_R ||
                                (uint8_t)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q)) != F->cs_reg[j]) epi_ok = false;
                            else q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                    } else if (F->use_rsp_frame) {
                        for (int j = F->n_cs - 1; j >= 0 && epi_ok; j--) {
                            if (q >= n_ops || MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) != OP_TYPE_X64_LOAD_RBP) {
                                epi_ok = false; break;
                            }
                            uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q));
                            if ((uint8_t)(lv & 15) != F->cs_reg[j] ||
                                (int32_t)(uint32_t)(lv >> 32) != F->cs_base + 8 * (j + 1)) epi_ok = false;
                            else q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                        if (epi_ok && F->frame) {
                            if (q >= n_ops || MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) != OP_TYPE_X64_ADD_RSP ||
                                MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q)) != (int64_t)F->frame) epi_ok = false;
                            else q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                    } else {
                        for (int j = F->n_cs - 1; j >= 0 && epi_ok; j--) {
                            if (q >= n_ops || MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) != OP_TYPE_X64_LOAD_RBP) {
                                epi_ok = false; break;
                            }
                            uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, MLIR_GetBlockOp(ctx, blk, q));
                            if ((uint8_t)(lv & 15) != F->cs_reg[j] ||
                                (int32_t)(uint32_t)(lv >> 32) != F->cs_base + 8 * (j + 1)) epi_ok = false;
                            else q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                        if (epi_ok) {
                            if (q >= n_ops || MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) != OP_TYPE_X64_LEAVE) epi_ok = false;
                            else q = x64_next_live(ctx, blk, q + 1, n_ops);
                        }
                    }
                    if (epi_ok && q < n_ops && MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, q)) == OP_TYPE_X64_RET) {
                        // Emit epilogue first, then tail `jmp @sym`!
                        if (F->omit_fp) {
                            if (F->fp_pad) { eb(F, 0x48); eb(F, 0x83); eb(F, 0xC4); eb(F, 8); }
                            for (int j = F->n_cs - 1; j >= 0; j--) {
                                uint8_t r = F->cs_reg[j];
                                if (r >= 8) eb(F, 0x41);
                                eb(F, (uint8_t)(0x58 + (r & 7)));
                            }
                        } else if (F->use_rsp_frame) {
                            for (int j = F->n_cs - 1; j >= 0; j--)
                                load_rbp(F, F->cs_reg[j], F->cs_base + 8 * (j + 1), 1);
                            if (F->frame) alu_ri(F, 0 /*add*/, RSP, (int32_t)F->frame, 1);
                        } else {
                            for (int j = F->n_cs - 1; j >= 0; j--)
                                load_rbp(F, F->cs_reg[j], F->cs_base + 8 * (j + 1), 1);
                            eb(F, 0xC9); // leave
                        }
                        eb(F, 0xE9); uint32_t fld = here(F); e32(F, 0);
                        add_text_reloc(F, fld, sym);
                        i = via_jmp ? skip_to : q; // skip up to jmp (or epilogue + ret)
                        break;
                    }
                }
            }
            eb(F, 0xE8); uint32_t fld = here(F); e32(F, 0);
            add_text_reloc(F, fld, sym);
            break;
        }
        case OP_TYPE_X64_CALL_REG: {
            uint8_t r = (uint8_t)MLIR_GetOpInlineI64(ctx, op);
            rex(F, 0, 0, 0, r); eb(F, 0xFF); modrm(F, 3, 2, r);
            break;
        }
        case OP_TYPE_X64_MOVQ_XMM_GPR: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            movq_xmm_gpr(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_MOVQ_GPR_XMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            movq_gpr_xmm(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_SSE_OP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            uint8_t xd = (uint8_t)(v & 15), xs = (uint8_t)((v >> 4) & 15);
            int is_ss = (int)((v >> 8) & 1); uint8_t opc = (uint8_t)((v >> 12) & 0xff);
            if (is_ss) sse_ss(F, opc, xd, xs); else sse_sd(F, opc, xd, xs);
            break;
        }
        case OP_TYPE_X64_SSE_MOV_RR: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            sse_mov_rr(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_SSE_XORPD: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            sse_xorpd(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_LOAD_RBP_XMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_rbp_xmm(F, (uint8_t)(v & 15), (int32_t)(uint32_t)(v >> 32), (int)((v >> 4) & 1));
            break;
        }
        case OP_TYPE_X64_STORE_RBP_XMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_rbp_xmm(F, (int32_t)(uint32_t)(v >> 32), (uint8_t)(v & 15), (int)((v >> 4) & 1));
            break;
        }
        case OP_TYPE_X64_LOAD_MEM_XMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_mem_xmm(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_XMM: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem_xmm(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_LOAD_MEM_XMM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_mem_xmm_disp(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                              (int)((v >> 8) & 1), (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_XMM_DISP: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem_xmm_disp(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                               (int)((v >> 8) & 1), (int32_t)(uint32_t)(v >> 32));
            break;
        }
        case OP_TYPE_X64_LOAD_MEM_XMM_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            load_mem_xmm_sib(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                             (uint8_t)((v >> 8) & 15), (int)((v >> 12) & 3), (int)((v >> 16) & 1));
            break;
        }
        case OP_TYPE_X64_STORE_MEM_XMM_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            store_mem_xmm_sib(F, (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15),
                              (uint8_t)((v >> 8) & 15), (int)((v >> 12) & 3), (int)((v >> 16) & 1));
            break;
        }
        case OP_TYPE_X64_SSE_OP_MEM_SIB: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            sse_op_mem_sib(F, (uint8_t)((v >> 20) & 0xff), (uint8_t)(v & 15),
                           (uint8_t)((v >> 4) & 15), (uint8_t)((v >> 8) & 15),
                           (int)((v >> 12) & 3), (int)((v >> 16) & 1));
            break;
        }
        case OP_TYPE_X64_CVTSI2F: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            cvtsi2f(F, (uint8_t)((v >> 12) & 0xff), (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_CVTF2SI: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            cvtf2si(F, (uint8_t)((v >> 12) & 0xff), (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15), (int)((v >> 8) & 1));
            break;
        }
        case OP_TYPE_X64_CVT_F2F: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            cvt_f2f(F, (uint8_t)((v >> 12) & 0xff), (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15));
            break;
        }
        case OP_TYPE_X64_UCOMIS: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            ucomis(F, (int)((v >> 8) & 1), (uint8_t)(v & 15), (uint8_t)((v >> 4) & 15));
            break;
        }
        default:
            fail(F, "unsupported x64 dialect op", MLIR_GetOpTypeName(ctx, ty));
            free(jtf_jid); free(jtf_fld);
            return;
        }
        if (in_replay) {
            replay_idx++;
            if (replay_idx >= replay_end) { in_replay = false; i = replay_ret; }
        } else {
            i++;
        }
    }

    free(rot_pre); free(rot_pre2); free(rot_cmp); free(rot_jcc); free(rot_cc); free(rot_exit); free(rot_body); free(rot_exit_off);
    for (size_t i = 0; i < F->n_fix; i++) {
        int tb = F->fix[i].target_block;
        uint32_t fld = F->fix[i].field_off;
        int32_t rel = (int32_t)g_lbl_off[tb] - (int32_t)(fld + 4);
        buf_patch_le32(&F->f->code, fld, (uint32_t)rel);
    }

    // Emit jump tables in .text after function code (8-byte absolute VAs for
    // static ET_EXEC ELF, or 4-byte PC-relative offsets for relocatable .o).
    for (size_t j = 0; j < F->n_jtabs; j++) {
        X64JTab *jt = &F->jtabs[j];
        size_t align_mask = g_x64_abs64_jtabs ? 7u : 3u;
        while (F->f->code.len & align_mask) eb(F, 0xCC);
        uint32_t jtab_off = here(F);
        if (j == 0 && jtab_reg >= 0) {
            int32_t disp = (int32_t)jtab_off - (int32_t)(jt->lea_disp_off + 4);
            buf_patch_le32(&F->f->code, jt->lea_disp_off, (uint32_t)disp);
        }
        for (size_t k = 0; k < n_jtf; k++) {
            if (jtf_jid[k] == (uint32_t)j) {
                int32_t disp = (int32_t)jtab_off - (int32_t)(jtf_fld[k] + 4);
                buf_patch_le32(&F->f->code, jtf_fld[k], (uint32_t)disp);
            }
        }
        if (g_x64_abs64_jtabs) {
            for (uint32_t k = 0; k < jt->span; k++) {
                int tb = jt->targets[k];
                uint32_t ent_off = here(F);
                e32(F, 0); e32(F, 0);
                obj_add_reloc_abs64(F->f, ent_off, (int64_t)g_lbl_off[tb]);
            }
        } else {
            for (uint32_t k = 0; k < jt->span; k++) {
                int tb = jt->targets[k];
                int32_t rel = (int32_t)g_lbl_off[tb] - (int32_t)jtab_off;
                e32(F, (uint32_t)rel);
            }
        }
    }
    free(jtf_jid); free(jtf_fld);
}

// Reusable per-function x64.* MLIR scratch block (L1-hot across functions;
// reset via MLIR_ResetBlockToCheckpoint after each function is encoded).
static MLIR_Context    *g_x64_cached_ctx = NULL;
static MLIR_TypeHandle  g_x64_cached_i64 = MLIR_INVALID_HANDLE;
static MLIR_BlockHandle g_x64_reusable_blk = MLIR_INVALID_HANDLE;

// Linear-scan FP register allocator for caller-saved XMM registers (xmm2..xmm15).
// Runs at -O1/-O2 after GP regalloc. Only allocates non-call-crossing FP values
// (xmm0/xmm1 remain pure scratch); values live across calls stay in GP/stack.
static void x64_alloc_xmm(FnCtx *F, MLIR_RegionHandle reg, size_t nb) {
    MLIR_Context *ctx = F->ctx;
    if (nb == 0 || nb > 16384) return;
    // Quick pass: check if any FP values exist at all.
    size_t n_fp = 0, n_calls = 0;
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        if (b > 0) {
            size_t na = MLIR_GetBlockNumArgs(ctx, bk);
            for (size_t a = 0; a < na; a++) {
                if (fp_bytes(ctx, MLIR_GetBlockArg(ctx, bk, a)) > 0) n_fp++;
            }
        }
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) n_calls++;
            if (MLIR_GetOpNumResults(ctx, op) == 1 && !x64_is_remat_type(ot)) {
                if (fp_bytes(ctx, MLIR_GetOpResult(ctx, op, 0)) > 0) n_fp++;
            }
        }
    }
    if (n_fp == 0 || n_fp > 4096) return;

    int32_t *blk_start = (int32_t *)malloc(nb * sizeof(int32_t));
    int32_t *blk_end   = (int32_t *)malloc(nb * sizeof(int32_t));
    int32_t *call_pos  = n_calls ? (int32_t *)malloc(n_calls * sizeof(int32_t)) : NULL;
    MLIR_ValueHandle *fp_val  = (MLIR_ValueHandle *)malloc(n_fp * sizeof(MLIR_ValueHandle));
    MLIR_ValueHandle *fp_hint = (MLIR_ValueHandle *)malloc(n_fp * sizeof(MLIR_ValueHandle));
    int32_t *fp_def  = (int32_t *)malloc(n_fp * sizeof(int32_t));
    int32_t *fp_lo   = (int32_t *)malloc(n_fp * sizeof(int32_t));
    int32_t *fp_end  = (int32_t *)malloc(n_fp * sizeof(int32_t));
    int32_t *fp_uend = (int32_t *)malloc(n_fp * sizeof(int32_t));
    uint8_t *fp_bad  = (uint8_t *)calloc(n_fp, 1);
    int8_t  *fp_reg  = (int8_t  *)malloc(n_fp * sizeof(int8_t));
    if (!blk_start || !blk_end || !fp_val || !fp_hint || !fp_def || !fp_lo || !fp_end || !fp_uend || !fp_bad || !fp_reg) {
        free(blk_start); free(blk_end); free(call_pos);
        free(fp_val); free(fp_hint); free(fp_def); free(fp_lo); free(fp_end); free(fp_uend); free(fp_bad); free(fp_reg);
        return;
    }

    // Map value -> index in fp_val via a small open-addressed hash table.
    size_t hcap = 16;
    while (hcap < n_fp * 2) hcap *= 2;
    uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
    int32_t   *hv = (int32_t   *)malloc(hcap * sizeof(int32_t));
    size_t hmask = hcap - 1;

    int32_t *fp_dblk = (int32_t *)malloc(n_fp * sizeof(int32_t));
    int32_t *fp_ublk = (int32_t *)malloc(n_fp * sizeof(int32_t));
    for (size_t k = 0; k < n_fp; k++) { fp_dblk[k] = -1; fp_ublk[k] = -1; }

    size_t fi = 0, ci = 0;
    int32_t pos = 1;
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        blk_start[b] = pos;
        if (b > 0) {
            size_t na = MLIR_GetBlockNumArgs(ctx, bk);
            for (size_t a = 0; a < na; a++) {
                MLIR_ValueHandle v = MLIR_GetBlockArg(ctx, bk, a);
                if (fp_bytes(ctx, v) > 0) {
                    fp_val[fi] = v; fp_hint[fi] = MLIR_INVALID_HANDLE;
                    fp_def[fi] = pos; fp_lo[fi] = pos; fp_end[fi] = pos; fp_uend[fi] = 0; fp_reg[fi] = -1;
                    fp_dblk[fi] = (int32_t)b;
                    uintptr_t k = (uintptr_t)v;
                    size_t s = (k * 1099511628211ull) & hmask;
                    while (hk[s]) s = (s + 1) & hmask;
                    hk[s] = k; hv[s] = (int32_t)fi;
                    fi++;
                }
            }
        }
        pos++;
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                if (call_pos && ci < n_calls) call_pos[ci++] = pos;
            }
            if (MLIR_GetOpNumResults(ctx, op) == 1 && !x64_is_remat_type(ot)) {
                MLIR_ValueHandle r = MLIR_GetOpResult(ctx, op, 0);
                if (fp_bytes(ctx, r) > 0) {
                    fp_val[fi] = r; fp_hint[fi] = MLIR_INVALID_HANDLE;
                    if (ot == OP_TYPE_LLVM_FADD || ot == OP_TYPE_LLVM_FSUB ||
                        ot == OP_TYPE_LLVM_FMUL || ot == OP_TYPE_LLVM_FDIV) {
                        fp_hint[fi] = MLIR_GetOpOperand(ctx, op, 0);
                    }
                    fp_def[fi] = pos; fp_lo[fi] = pos; fp_end[fi] = pos; fp_uend[fi] = 0; fp_reg[fi] = -1;
                    fp_dblk[fi] = (int32_t)b;
                    uintptr_t k = (uintptr_t)r;
                    size_t s = (k * 1099511628211ull) & hmask;
                    while (hk[s]) s = (s + 1) & hmask;
                    hk[s] = k; hv[s] = (int32_t)fi;
                    fi++;
                }
            }
            pos++;
        }
        blk_end[b] = pos;
        pos++;
    }

    // Record uses (op operands and terminator successor operands).
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        int32_t opos = blk_start[b] + 1;
        for (size_t i = 0; i < no; i++, opos++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                uintptr_t uv = (uintptr_t)MLIR_GetOpOperand(ctx, op, k);
                size_t s = (uv * 1099511628211ull) & hmask;
                while (hk[s]) {
                    if (hk[s] == uv) {
                        int32_t idx = hv[s];
                        if (fp_ublk[idx] == -1) fp_ublk[idx] = (int32_t)b;
                        else if (fp_ublk[idx] != (int32_t)b) fp_ublk[idx] = -2;
                        if (opos < fp_lo[idx]) fp_lo[idx] = opos;
                        if (opos > fp_end[idx]) fp_end[idx] = opos;
                        if (opos > fp_uend[idx]) fp_uend[idx] = opos;
                        break;
                    }
                    s = (s + 1) & hmask;
                }
            }
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                int32_t epos = blk_end[b];
                for (size_t si = 0; si < ns; si++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                    for (size_t k = 0; k < nso; k++) {
                        uintptr_t uv = (uintptr_t)MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                        size_t s = (uv * 1099511628211ull) & hmask;
                        while (hk[s]) {
                            if (hk[s] == uv) {
                                int32_t idx = hv[s];
                                if (fp_ublk[idx] == -1) fp_ublk[idx] = (int32_t)b;
                                else if (fp_ublk[idx] != (int32_t)b) fp_ublk[idx] = -2;
                                if (epos < fp_lo[idx]) fp_lo[idx] = epos;
                                if (epos > fp_end[idx]) fp_end[idx] = epos;
                                if (epos > fp_uend[idx]) fp_uend[idx] = epos;
                                break;
                            }
                            s = (s + 1) & hmask;
                        }
                    }
                }
            }
        }
    }

    // Build block handle -> index map for back-edge detection.
    size_t bhcap = 16;
    while (bhcap < nb * 2) bhcap *= 2;
    uintptr_t *bhk = (uintptr_t *)calloc(bhcap, sizeof(uintptr_t));
    int32_t   *bhv = (int32_t   *)malloc(bhcap * sizeof(int32_t));
    size_t bhmask = bhcap - 1;
    for (size_t b = 0; b < nb; b++) {
        uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
        size_t s = (k * 1099511628211ull) & bhmask;
        while (bhk[s]) s = (s + 1) & bhmask;
        bhk[s] = k; bhv[s] = (int32_t)b;
    }

    // Extend intervals across back-edges to fixed point (max 8 iterations).
    for (int iter = 0; iter < 8; iter++) {
        bool ext = false;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            if (no == 0) continue;
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
            for (size_t si = 0; si < ns; si++) {
                uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
                size_t s = (sk * 1099511628211ull) & bhmask;
                int32_t tb = -1;
                while (bhk[s]) { if (bhk[s] == sk) { tb = bhv[s]; break; } s = (s + 1) & bhmask; }
                if (tb >= 0 && (size_t)tb <= b) {
                    int32_t loop_s = blk_start[tb], loop_e = blk_end[b];
                    for (size_t k = 0; k < fi; k++) {
                        if (!fp_bad[k] && fp_lo[k] < loop_s && fp_end[k] >= loop_s && fp_end[k] < loop_e) {
                            fp_end[k] = loop_e;
                            ext = true;
                        }
                    }
                }
            }
        }
        if (!ext) break;
    }

    // Precompute per-block call flag & flat CSR predecessor lists for backward call-free XMM rescue.
    uint8_t  *blk_has_call = (uint8_t  *)calloc(nb, 1);
    uint32_t *x_pred_cnt   = (uint32_t *)calloc(nb, sizeof(uint32_t));
    for (size_t c = 0; c < ci; c++) {
        int32_t cp = call_pos[c];
        size_t lo = 0, hi = nb;
        while (lo + 1 < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (blk_start[mid] <= cp) lo = mid; else hi = mid;
        }
        if (lo < nb && cp >= blk_start[lo] && cp <= blk_end[lo]) blk_has_call[lo] = 1;
    }
    size_t total_edges = 0;
    for (size_t b = 0; b < nb; b++) {
        MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, MLIR_GetRegionBlock(ctx, reg, b));
        if (term == MLIR_INVALID_HANDLE) continue;
        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
        for (size_t si = 0; si < ns; si++) {
            uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
            size_t s = (sk * 1099511628211ull) & bhmask;
            while (bhk[s]) {
                if (bhk[s] == sk) { x_pred_cnt[bhv[s]]++; total_edges++; break; }
                s = (s + 1) & bhmask;
            }
        }
    }
    uint32_t *x_pred_off = (uint32_t *)malloc((nb + 1) * sizeof(uint32_t));
    int32_t  *x_pred_arr = total_edges ? (int32_t *)malloc(total_edges * sizeof(int32_t)) : NULL;
    if (x_pred_off) {
        uint32_t acc = 0;
        for (size_t b = 0; b < nb; b++) { x_pred_off[b] = acc; acc += x_pred_cnt[b]; x_pred_cnt[b] = 0; }
        x_pred_off[nb] = acc;
        if (x_pred_arr) {
            for (size_t b = 0; b < nb; b++) {
                MLIR_OpHandle term = MLIR_GetBlockTerminator(ctx, MLIR_GetRegionBlock(ctx, reg, b));
                if (term == MLIR_INVALID_HANDLE) continue;
                size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
                for (size_t si = 0; si < ns; si++) {
                    uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
                    size_t s = (sk * 1099511628211ull) & bhmask;
                    while (bhk[s]) {
                        if (bhk[s] == sk) {
                            int32_t tb = bhv[s];
                            x_pred_arr[x_pred_off[tb] + x_pred_cnt[tb]++] = (int32_t)b;
                            break;
                        }
                        s = (s + 1) & bhmask;
                    }
                }
            }
        }
    }

    // Exclude any FP value whose live interval spans a call, unless every CFG path
    // from def_blk to use_blk (via bounded 16-block backward BFS from ub) is 100% call-free!
    for (size_t k = 0; k < fi; k++) {
        if (fp_bad[k]) continue;
        bool lin_cross = (fp_lo[k] < fp_def[k]);
        for (size_t c = 0; c < ci && !lin_cross; c++) {
            if (fp_lo[k] < call_pos[c] && call_pos[c] < fp_end[k]) {
                lin_cross = true;
                break;
            }
        }
        if (!lin_cross) continue;
        // Backward call-free diamond rescue from `ub` back to `db`:
        // avoids expanding unrelated side exits (e.g. luaV_execute's 83-way dispatch).
        int32_t db = fp_dblk[k], ub = fp_ublk[k];
        bool safe_cf = false;
        if (x_pred_off && x_pred_arr && db >= 0 && ub >= 0 && db != ub && fp_uend[k] <= blk_end[ub]) {
            bool endpoints_ok = true;
            for (size_t c = 0; c < ci; c++) {
                int32_t cp = call_pos[c];
                if ((cp > fp_def[k] && cp <= blk_end[db]) ||
                    (cp >= blk_start[ub] && cp < fp_uend[k])) {
                    endpoints_ok = false; break;
                }
            }
            if (endpoints_ok) {
                int32_t bwd[16];
                int n_bwd = 0;
                bwd[n_bwd++] = ub;
                bool ok = true, hit_db = false;
                for (int qi = 0; qi < n_bwd && ok; qi++) {
                    int32_t cur = bwd[qi];
                    if (cur == 0) { ok = false; break; } // reached entry without hitting db
                    uint32_t ps = x_pred_off[cur], pe = x_pred_off[cur + 1];
                    if (ps == pe) { ok = false; break; }
                    for (uint32_t pi = ps; pi < pe; pi++) {
                        int32_t p = x_pred_arr[pi];
                        if (p == db) { hit_db = true; continue; }
                        if (blk_has_call[p]) { ok = false; break; }
                        bool seen = false;
                        for (int bi = 0; bi < n_bwd; bi++) if (bwd[bi] == p) { seen = true; break; }
                        if (!seen) {
                            if (n_bwd >= 16) { ok = false; break; }
                            bwd[n_bwd++] = p;
                        }
                    }
                }
                if (ok && hit_db) safe_cf = true;
            }
        }
        if (!safe_cf) fp_bad[k] = 1;
    }
    free(x_pred_off);
    free(x_pred_arr);
    free(blk_has_call);
    free(x_pred_cnt);

    // Sort intervals by fp_lo[k] so out-of-order block layouts (fp_lo < fp_def) scan soundly.
    size_t *order = (size_t *)malloc(fi * sizeof(size_t));
    if (order) {
        for (size_t i = 0; i < fi; i++) order[i] = i;
        for (size_t i = 1; i < fi; i++) {
            size_t key = order[i];
            int32_t klo = fp_lo[key];
            size_t j = i;
            while (j > 0 && fp_lo[order[j - 1]] > klo) { order[j] = order[j - 1]; j--; }
            order[j] = key;
        }
    }

    // Linear scan over xmm2..xmm15 (14 caller-saved registers).
    int32_t active_end[16];
    memset(active_end, 0, sizeof(active_end));
    F->xrm.arena = MLIR_GetArenaAllocator(ctx);
    for (size_t oi = 0; oi < fi; oi++) {
        size_t k = order ? order[oi] : oi;
        if (fp_bad[k]) continue;
        int32_t start = fp_lo[k];
        for (int r = 2; r < 16; r++) {
            if (active_end[r] && active_end[r] <= start) active_end[r] = 0;
        }
        int chosen = -1;
        // Prefer coalescing with operand 0 if it just expired (in-place accumulator!).
        if (fp_hint[k] != MLIR_INVALID_HANDLE) {
            uintptr_t uv = (uintptr_t)fp_hint[k];
            size_t s = (uv * 1099511628211ull) & hmask;
            while (hk[s]) {
                if (hk[s] == uv) {
                    int8_t hr = fp_reg[hv[s]];
                    if (hr >= 2 && active_end[hr] == 0) chosen = hr;
                    break;
                }
                s = (s + 1) & hmask;
            }
        }
        if (chosen < 0) {
            for (int r = 2; r < 16; r++) {
                if (active_end[r] == 0) { chosen = r; break; }
            }
        }
        if (chosen >= 2) {
            active_end[chosen] = fp_end[k];
            fp_reg[k] = (int8_t)chosen;
            sm_put(&F->xrm, fp_val[k], chosen);
            F->has_xrm = true;
        }
    }

    free(order);
    free(fp_dblk); free(fp_ublk);
    free(bhk); free(bhv);
    free(hk); free(hv);
    free(blk_start); free(blk_end); free(call_pos);
    free(fp_val); free(fp_hint); free(fp_def); free(fp_lo); free(fp_end); free(fp_uend); free(fp_bad); free(fp_reg);
}

// Build the per-function set of values whose defining ops emit ZERO code and
// need ZERO register/spill-slot in mlir_regalloc_global:
//  1) Constant-offset GEPs used ONLY as the address operand of LOAD / STORE.
//  2) Single-use ICMPs directly feeding COND_BR at block tail.
static void x64_build_remat_skip(MLIR_Context *ctx, MLIR_RegionHandle reg, size_t nb,
                                 SlotMap *out_skip, bool *out_has) {
    *out_has = false;
    size_t cap = 64;
    MLIR_ValueHandle *cand = NULL;
    uint8_t *kind = NULL; // 1 = gep, 2 = icmp
    uint8_t *bad  = NULL;
    size_t n_cand = 0;

    // Pass 1: collect candidate folded GEPs and fused ICMPs.
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        MLIR_OpHandle tail_icmp = MLIR_INVALID_HANDLE;
        if (no >= 2) {
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            if (MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_COND_BR) {
                MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, term, 0);
                MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, bk, no - 2);
                if (MLIR_GetOpType(ctx, prev) == OP_TYPE_LLVM_ICMP &&
                    MLIR_GetOpResult(ctx, prev, 0) == cond) {
                    tail_icmp = prev;
                }
            }
        }
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            int k = 0;
            if (op == tail_icmp) {
                k = 2;
            } else if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_GEP) {
                int64_t off = 0;
                if (x64_gep_const_offset(ctx, op, &off)) k = 1;
            } else if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_PTRTOINT) {
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                if (int_bits(ctx, res) == 64) k = 3;
            } else if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_INTTOPTR) {
                MLIR_ValueHandle src = MLIR_GetOpOperand(ctx, op, 0);
                if (int_bits(ctx, src) == 64) k = 3;
            }
            if (k != 0) {
                if (n_cand == 0) {
                    cand = (MLIR_ValueHandle *)malloc(cap * sizeof(MLIR_ValueHandle));
                    kind = (uint8_t *)malloc(cap);
                    bad  = (uint8_t *)calloc(cap, 1);
                } else if (n_cand == cap) {
                    cap *= 2;
                    cand = (MLIR_ValueHandle *)realloc(cand, cap * sizeof(MLIR_ValueHandle));
                    kind = (uint8_t *)realloc(kind, cap);
                    bad  = (uint8_t *)realloc(bad, cap);
                    memset(bad + n_cand, 0, cap - n_cand);
                }
                cand[n_cand] = MLIR_GetOpResult(ctx, op, 0);
                kind[n_cand] = (uint8_t)k;
                bad[n_cand]  = 0;
                n_cand++;
            }
        }
    }
    if (n_cand == 0) return;

    // Build open-addressed hash table: value -> index in cand[].
    size_t hcap = 16;
    while (hcap < n_cand * 2) hcap *= 2;
    uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
    uint32_t  *hv = (uint32_t  *)malloc(hcap * sizeof(uint32_t));
    uint8_t   *ic_uses = (uint8_t *)calloc(n_cand, 1);
    size_t hmask = hcap - 1;
    for (size_t i = 0; i < n_cand; i++) {
        uintptr_t key = (uintptr_t)cand[i];
        size_t s = (key * 1099511628211ull) & hmask;
        while (hk[s]) s = (s + 1) & hmask;
        hk[s] = key; hv[s] = (uint32_t)i;
    }

    // Pass 2: verify every use of each candidate.
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            size_t nop = MLIR_GetOpNumOperands(ctx, op);
            for (size_t k = 0; k < nop; k++) {
                uintptr_t uv = (uintptr_t)MLIR_GetOpOperand(ctx, op, k);
                size_t s = (uv * 1099511628211ull) & hmask;
                while (hk[s]) {
                    if (hk[s] == uv) {
                        uint32_t ci = hv[s];
                        if (kind[ci] == 1) {
                            // GEP: allowed as LOAD op0, STORE op1, or base (op0) of another const-offset GEP!
                            int64_t child_off = 0;
                            bool ok = (ot == OP_TYPE_LLVM_LOAD && k == 0) ||
                                      (ot == OP_TYPE_LLVM_STORE && k == 1) ||
                                      (ot == OP_TYPE_LLVM_GEP && k == 0 && x64_gep_const_offset(ctx, op, &child_off));
                            if (!ok) bad[ci] = 1;
                        } else if (kind[ci] == 2) {
                            // ICMP: allowed ONLY once, as COND_BR op0!
                            if (ot == OP_TYPE_LLVM_COND_BR && k == 0) {
                                ic_uses[ci]++;
                                if (ic_uses[ci] > 1) bad[ci] = 1;
                            } else {
                                bad[ci] = 1;
                            }
                        }
                        // kind[ci] == 3 (64-bit PTRTOINT/INTTOPTR): valid everywhere!
                        break;
                    }
                    s = (s + 1) & hmask;
                }
            }
            if (i + 1 == no) {
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t si = 0; si < ns; si++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, si);
                    for (size_t k = 0; k < nso; k++) {
                        uintptr_t uv = (uintptr_t)MLIR_GetOpSuccessorOperand(ctx, op, si, k);
                        size_t s = (uv * 1099511628211ull) & hmask;
                        while (hk[s]) {
                            if (hk[s] == uv) { if (kind[hv[s]] != 3) bad[hv[s]] = 1; break; }
                            s = (s + 1) & hmask;
                        }
                    }
                }
            }
        }
    }
    // Reject chains > 3 hops FIRST, then propagate `bad` from child GEPs to parent GEPs
    // (matching the 4-hop limit in LOAD/STORE and mlir_regalloc remat_skip).
    for (size_t i = 0; i < n_cand; i++) {
        if ((kind[i] != 1 && kind[i] != 3) || bad[i]) continue;
        MLIR_ValueHandle cur = cand[i];
        int hops = 0;
        while (hops < 5) {
            MLIR_OpHandle gop = MLIR_GetValueDefiningOp(ctx, cur);
            if (gop == MLIR_INVALID_HANDLE) break;
            uintptr_t pv = (uintptr_t)MLIR_GetOpOperand(ctx, gop, 0);
            size_t s = (pv * 1099511628211ull) & hmask;
            bool found = false;
            while (hk[s]) {
                if (hk[s] == pv && (kind[hv[s]] == 1 || kind[hv[s]] == 3) && !bad[hv[s]]) { found = true; cur = cand[hv[s]]; break; }
                s = (s + 1) & hmask;
            }
            if (!found) break;
            hops++;
        }
        if (hops >= 4) bad[i] = 1;
    }
    for (int prop = 0; prop < 8; prop++) {
        bool ch = false;
        for (size_t i = 0; i < n_cand; i++) {
            if (kind[i] != 1 || !bad[i]) continue;
            MLIR_OpHandle gop = MLIR_GetValueDefiningOp(ctx, cand[i]);
            if (gop == MLIR_INVALID_HANDLE) continue;
            uintptr_t pv = (uintptr_t)MLIR_GetOpOperand(ctx, gop, 0);
            size_t s = (pv * 1099511628211ull) & hmask;
            while (hk[s]) {
                if (hk[s] == pv) {
                    uint32_t pi = hv[s];
                    if (kind[pi] == 1 && !bad[pi]) { bad[pi] = 1; ch = true; }
                    break;
                }
                s = (s + 1) & hmask;
            }
        }
        if (!ch) break;
    }

    size_t n_good = 0;
    for (size_t i = 0; i < n_cand; i++) {
        if (!bad[i]) {
            sm_put(out_skip, cand[i], (int32_t)kind[i]);
            n_good++;
        }
    }
    if (n_good > 0) *out_has = true;

    free(hk); free(hv); free(ic_uses);
    free(cand); free(kind); free(bad);
}

static void emit_func_to_x64(MLIR_Context *ctx, MLIR_OpHandle fn, ObjFunc *f,
                             SymSet *refs, MLIR_BlockHandle retain_blk) {
    FnCtx F; memset(&F, 0, sizeof(F));
    F.ctx = ctx; F.f = f; F.ok = true;
    F.fix = g_x64_fix;
    F.c_fix = g_x64_fix_cap;
    F.gm = g_x64_gmap;
    F.module_mb = g_x64_mb;
    F.data_buf = g_x64_data_buf;
    F.wasm_lifted = g_x64_wasm_lifted;

    MLIR_RegionHandle reg = MLIR_GetOpRegion(ctx, fn, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);

    if (ctx != g_x64_cached_ctx) {
        g_x64_cached_ctx = ctx;
        g_x64_cached_i64 = MLIR_CreateTypeInteger(ctx, 64, false);
        g_x64_reusable_blk = MLIR_CreateBlock(ctx);
        MLIR_ReserveBlockOps(ctx, g_x64_reusable_blk, 8192);
    }
    MLIR_BlockHandle x64_blk = (retain_blk != MLIR_INVALID_HANDLE) ? retain_blk : g_x64_reusable_blk;
    uint32_t x64_op_cp = (retain_blk == MLIR_INVALID_HANDLE) ? MLIR_GetOpCheckpoint(ctx) : 0;
    F.x64_blk = x64_blk;
    F.x64_bd = MLIR_BuilderAtEnd(ctx, x64_blk);
    F.x64_i64 = g_x64_cached_i64;
    F.x64_next_label = (int)nb;

    // --- register allocation: shared linear-scan allocator -> F.rm
    //     (value -> physical register). Values it leaves out stay in frame
    //     slots. TINYC_X64_NOREGALLOC forces the pure slot model (A/B aid). ---
    F.rm.arena = MLIR_GetArenaAllocator(ctx);
    // The global allocator also packs the values it spills into `nslots`
    // shared frame slots (`sm_spill`: value -> slot index; values whose live
    // intervals don't overlap share a slot, by the same interval reasoning
    // that lets them share a register).
    SlotMap sm_spill; memset(&sm_spill, 0, sizeof(sm_spill));
    sm_spill.arena = MLIR_GetArenaAllocator(ctx);
    int32_t nslots = 0;
    bool used_global = false;
    static int x64_ra_mode = 0; // 1 = fast (-O0 default), 2 = global, 3 = noregalloc
    if (x64_ra_mode == 0) {
        if (getenv("TINYC_X64_NOREGALLOC"))      x64_ra_mode = 3;
        else if (getenv("TINYC_X64_GLOBAL_RA"))  x64_ra_mode = 2;
        else                                     x64_ra_mode = 1;
    }
    uint64_t t_ra = x64_clock();
    // Pre-scan function to see if RDX (6th caller-saved reg) and RBP (6th callee-saved
    // reg via RSP-relative frame addressing) can safely join the allocatable pool.
    bool fn_can_rsp_frame = (g_x64_opt_level >= 1 && !F.wasm_lifted);
    bool fn_can_rdx       = (g_x64_opt_level >= 1 && !F.wasm_lifted);
    bool fn_has_call      = false;
    bool fn_has_vastart   = false;
    if (fn_can_rsp_frame || fn_can_rdx) {
        if (nb > 0 && MLIR_GetBlockNumArgs(ctx, MLIR_GetRegionBlock(ctx, reg, 0)) > 6)
            fn_can_rsp_frame = false;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                if (ot == OP_TYPE_LLVM_INTR_VASTART) { fn_has_vastart = true; F.has_vastart = true; fn_can_rsp_frame = false; }
                else if (ot == OP_TYPE_LLVM_ALLOCA) { F.has_alloca = true; }
                else if (ot == OP_TYPE_LLVM_FPTOUI || ot == OP_TYPE_LLVM_UITOFP) {
                    fn_can_rdx = false;
                } else if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                    fn_has_call = true;
                    string cn = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE));
                    if (!cn.size) cn = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                    if (str_eqz(cn, "__tinyc_syscall6"))
                        fn_can_rsp_frame = false;
                }
            }
        }
    }
    if (x64_ra_mode != 3) {
        RegTarget T = x64_regtarget();
        bool use_fast = (x64_ra_mode == 1 && g_x64_opt_level == 0 && !F.wasm_lifted);
        if (use_fast) { fn_can_rsp_frame = false; fn_can_rdx = false; }
        if (!use_fast && (fn_can_rdx || fn_can_rsp_frame)) {
            // Rebuild pool: caller-saved [R10, R8, R9, RSI, RDI, (RDX)],
            // callee-saved [RBX, R12, R13, R14, R15, (RBP)].
            int nc = 0, np = 0;
            T.pool[np++] = R10; T.pool[np++] = R8; T.pool[np++] = R9;
            T.pool[np++] = RSI; T.pool[np++] = RDI;
            if (fn_can_rdx) T.pool[np++] = RDX;
            nc = np;
            T.pool[np++] = RBX; T.pool[np++] = R12; T.pool[np++] = R13;
            T.pool[np++] = R14; T.pool[np++] = R15;
            if (fn_can_rsp_frame) T.pool[np++] = RBP;
            T.ncaller = nc;
            T.npool = np;
        }
        if (!use_fast && g_x64_opt_level >= 1) {
            F.gep_skip.arena = MLIR_GetArenaAllocator(ctx);
            x64_build_remat_skip(ctx, reg, nb, &F.gep_skip, &F.has_gep_skip);
            if (F.has_gep_skip) T.remat_skip = &F.gep_skip;
        }
        uint32_t cs_used = 0;
        if (!use_fast && g_x64_opt_level >= 2) {
            F.call_save_mask.arena = MLIR_GetArenaAllocator(ctx);
            T.call_save_mask = &F.call_save_mask;
            T.call_save_used = &cs_used;
        }
        uint32_t um = use_fast
            ? mlir_regalloc_fast(ctx, reg, nb, &F.rm, &sm_spill, &nslots, &T)
            : mlir_regalloc_global(ctx, reg, nb, &F.rm, &sm_spill, &nslots, &T);
        if (um != RA_BAIL) F.fast_ra = use_fast;
        if (um == RA_BAIL) {
            F.has_gep_skip = false;
            cs_used = 0;
            memset(&F.rm, 0, sizeof(F.rm));
            F.rm.arena = MLIR_GetArenaAllocator(ctx);
            memset(&sm_spill, 0, sizeof(sm_spill));
            sm_spill.arena = MLIR_GetArenaAllocator(ctx);
            nslots = 0;
            um = mlir_regalloc_cfg(ctx, reg, nb, &F.rm, &T);
        } else {
            used_global = true;
            if (cs_used != 0) {
                F.has_call_save = true;
                F.call_save_ncaller = T.ncaller;
                for (int pk = 0; pk < T.ncaller; pk++) F.call_save_reg[pk] = T.pool[pk];
            }
        }
        F.used_mask = um;
        for (int k = 0; k < T.npool - T.ncaller; k++)
            if (um & (1u << k)) F.cs_reg[F.n_cs++] = T.pool[T.ncaller + k];
        if (g_x64_opt_level >= 1 && !F.fast_ra)
            x64_alloc_xmm(&F, reg, nb);
    }
    uint64_t t_isel = x64_clock();
    if (g_x64_times) g_x64_times->regalloc_ns += t_isel - t_ra;

    // Build O(N) exact clamped use counts when !fast_ra so icmp -> cond_br fusion,
    // in-place loop counters, and GEP-in-RAX work reliably at -O1/-O2 (even after
    // LLVM opt passes that mutate operands without def-use tracking).
    static uint8_t *g_x64_use_cnt = NULL;
    static size_t g_x64_use_cap = 0;
    if (!F.fast_ra) {
        uintptr_t min_v = ~(uintptr_t)0, max_v = 0;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                if (MLIR_GetOpNumResults(ctx, op) == 1) {
                    uintptr_t vh = (uintptr_t)MLIR_GetOpResult(ctx, op, 0);
                    if (vh < min_v) min_v = vh;
                    if (vh > max_v) max_v = vh;
                }
            }
        }
        if (max_v >= min_v && (max_v - min_v) < 2000000u) {
            size_t need = (size_t)(max_v - min_v) + 1;
            if (need > g_x64_use_cap) {
                if (g_x64_use_cnt) buddy_free(g_x64_use_cnt);
                size_t want = need < 256 ? 256 : need * 2;
                size_t actual = 0;
                g_x64_use_cnt = (uint8_t *)buddy_alloc(want, &actual);
                g_x64_use_cap = actual;
            }
            memset(g_x64_use_cnt, 0, need);
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                for (size_t i = 0; i < no; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                    size_t nop = MLIR_GetOpNumOperands(ctx, op);
                    for (size_t k = 0; k < nop; k++) {
                        uintptr_t idx = (uintptr_t)MLIR_GetOpOperand(ctx, op, k) - min_v;
                        if (idx < need && g_x64_use_cnt[idx] < 2) g_x64_use_cnt[idx]++;
                    }
                    if (i + 1 == no) {
                        size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                        for (size_t s = 0; s < ns; s++) {
                            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                            for (size_t k = 0; k < nso; k++) {
                                uintptr_t idx = (uintptr_t)MLIR_GetOpSuccessorOperand(ctx, op, s, k) - min_v;
                                if (idx < need && g_x64_use_cnt[idx] < 2) g_x64_use_cnt[idx]++;
                            }
                        }
                    }
                }
            }
            F.use_cnt = g_x64_use_cnt;
            F.use_base = min_v;
            F.use_len = need;
        }
    }

    // --- frame pre-pass: give a frame slot to every block arg + op result that
    //     has no register home; reserve alloca regions; size the parallel-move
    //     temp area. Spilled values use the allocator's shared slots
    //     (rbp-8 .. rbp-8*nslots); values the allocator did not place (all of
    //     them under TINYC_X64_NOREGALLOC or the block-local fallback) get a
    //     slot of their own after those; rematerialized constants get none.
    //     A slot per SSA value made the frame of a large function tens of KiB,
    //     which overflowed the 8 MiB stack in recursive code (the wasm lifter's
    //     lower_op <-> lower_region) of the self-hosted ELF compiler. ---
    int32_t cur = nslots * 8;
    if (F.has_call_save) {
        for (int pk = 0; pk < F.call_save_ncaller; pk++) {
            cur += 8;
            F.call_save_off[pk] = cur;
        }
    }
    uint32_t max_edge = 0;
    if (used_global) {
        F.spill = sm_spill;
        F.has_spill = (sm_spill.n > 0);
        // Only alloca regions (and unhomed entry args if TINYC_NO_PARAM_HOME) go in F.slots.
        vmap_init(&F.slots, 16);
        if (nb > 0) {
            MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
            size_t na = MLIR_GetBlockNumArgs(ctx, e0);
            for (size_t a = 0; a < na; a++) {
                MLIR_ValueHandle av = MLIR_GetBlockArg(ctx, e0, a);
                int32_t dummy;
                if (!sm_get_fast(&F.rm, av, &dummy) &&
                    (!F.has_spill || !sm_get_fast(&F.spill, av, &dummy))) {
                    cur += 8;
                    vmap_put(&F.slots, av, cur);
                }
            }
        }
        if (F.fast_ra) {
            size_t n_allocas = 0;
            const MLIR_OpHandle *allocas = mlir_regalloc_fast_allocas(&n_allocas);
            for (size_t ai = 0; ai < n_allocas; ai++) {
                MLIR_OpHandle op = allocas[ai];
                unsigned rb = alloca_bytes(ctx, op);
                cur += (int32_t)rb;
                vmap_put(&F.slots, x64_region_key(op), cur);
            }
            max_edge = mlir_regalloc_fast_max_edge();
        } else {
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                for (size_t i = 0; i < no; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                    if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_ALLOCA) {
                        unsigned rb = alloca_bytes(ctx, op);
                        cur += (int32_t)rb;
                        vmap_put(&F.slots, x64_region_key(op), cur);
                    }
                }
                if (nb > 1 && no > 0) {
                    MLIR_OpHandle t = MLIR_GetBlockOp(ctx, bk, no - 1);
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, t);
                    for (size_t s = 0; s < ns; s++) {
                        uint32_t c = (uint32_t)MLIR_GetOpNumSuccessorOperands(ctx, t, s);
                        if (c > max_edge) max_edge = c;
                    }
                }
            }
        }
    } else {
        size_t want = 0;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            want += MLIR_GetBlockNumArgs(ctx, bk) + MLIR_GetBlockNumOps(ctx, bk) + 4;
        }
        vmap_init(&F.slots, want ? want : 8);
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t na = MLIR_GetBlockNumArgs(ctx, bk);
            for (size_t a = 0; a < na; a++) x64_assign_slot(&F, &sm_spill, MLIR_GetBlockArg(ctx, bk, a), &cur);
            size_t no = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
                if (MLIR_GetOpNumRegions(ctx, op) > 0) { fail(&F, "nested region (expected flat cf)", MLIR_GetOpTypeName(ctx, MLIR_GetOpType(ctx, op))); }
                if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_ALLOCA) {
                    unsigned rb = alloca_bytes(ctx, op);
                    cur += (int32_t)rb;
                    vmap_put(&F.slots, x64_region_key(op), cur);  // region
                }
                if (MLIR_GetOpNumResults(ctx, op) == 1 && !x64_op_rematerialized(ctx, op))
                    x64_assign_slot(&F, &sm_spill, MLIR_GetOpResult(ctx, op, 0), &cur);
                if (i + 1 == no) {
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t s = 0; s < ns; s++) {
                        uint32_t c = (uint32_t)MLIR_GetOpNumSuccessorOperands(ctx, op, s);
                        if (c > max_edge) max_edge = c;
                    }
                }
            }
        }
    }
    if (max_edge > 64) {
        cur += (int32_t)(max_edge * 8);
        F.edge_tmp = (uint32_t)cur;          // temps occupy [rbp-cur .. ]
    }

    // Early-return shrink-wrapping (-O2): if entry (or entry -> loop header)
    // immediately compares entry args and branches to a pure early return, emit
    // `cmp; jcc .early_ret` BEFORE saving callee-saved registers / frame setup
    // (big win for recursive base cases like qsort's `if (lo >= hi) return;`).
    int early_ret_lbl = -1;
    bool early_ret_has_val = false;
    int early_ret_arg_reg = -1;
    int64_t early_ret_imm = 0;
    int early_ret_w = 0;
    if (g_x64_opt_level >= 2 && !F.fast_ra && nb >= 2 && F.n_cs >= 4 && !fn_has_vastart) {
        MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
        size_t e0_na = MLIR_GetBlockNumArgs(ctx, e0);
        size_t e0_no = MLIR_GetBlockNumOps(ctx, e0);
        if (e0_na >= 1 && e0_na <= 6 && e0_no >= 1) {
            MLIR_OpHandle e0_term = MLIR_GetBlockOp(ctx, e0, e0_no - 1);
            MLIR_BlockHandle chk_blk = MLIR_INVALID_HANDLE;
            MLIR_ValueHandle map_from[6], map_to[6];
            size_t n_map = 0;
            bool pure_e0 = true;
            for (size_t i = 0; i + 1 < e0_no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, e0, i);
                if (!x64_op_rematerialized(ctx, op) && MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_ICMP) {
                    pure_e0 = false; break;
                }
            }
            if (pure_e0 && MLIR_GetOpType(ctx, e0_term) == OP_TYPE_LLVM_COND_BR) {
                chk_blk = e0;
                for (size_t a = 0; a < e0_na; a++) {
                    map_from[n_map] = MLIR_GetBlockArg(ctx, e0, a);
                    map_to[n_map]   = map_from[n_map];
                    n_map++;
                }
            } else if (pure_e0 && MLIR_GetOpType(ctx, e0_term) == OP_TYPE_LLVM_BR) {
                MLIR_BlockHandle b1 = MLIR_GetOpSuccessor(ctx, e0_term, 0);
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, e0_term, 0);
                if (b1 != e0 && nso <= 6 && nso == MLIR_GetBlockNumArgs(ctx, b1)) {
                    chk_blk = b1;
                    for (size_t a = 0; a < nso; a++) {
                        map_from[n_map] = MLIR_GetBlockArg(ctx, b1, a);
                        map_to[n_map]   = MLIR_GetOpSuccessorOperand(ctx, e0_term, 0, a);
                        n_map++;
                    }
                }
            }
            if (chk_blk != MLIR_INVALID_HANDLE) {
                size_t cno = MLIR_GetBlockNumOps(ctx, chk_blk);
                if (cno >= 2) {
                    MLIR_OpHandle cterm = MLIR_GetBlockOp(ctx, chk_blk, cno - 1);
                    if (MLIR_GetOpType(ctx, cterm) == OP_TYPE_LLVM_COND_BR) {
                        bool pure_chk = true;
                        for (size_t i = 0; i + 1 < cno; i++) {
                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, chk_blk, i);
                            if (!x64_op_rematerialized(ctx, op) && MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_ICMP) {
                                pure_chk = false; break;
                            }
                        }
                        MLIR_OpHandle icmp = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, cterm, 0));
                        if (pure_chk && icmp != MLIR_INVALID_HANDLE &&
                            MLIR_GetOpType(ctx, icmp) == OP_TYPE_LLVM_ICMP) {
                            MLIR_ValueHandle lhs = MLIR_GetOpOperand(ctx, icmp, 0);
                            MLIR_ValueHandle rhs = MLIR_GetOpOperand(ctx, icmp, 1);
                            // Map lhs/rhs back to e0 entry args (or constant).
                            for (size_t m = 0; m < n_map; m++) {
                                if (lhs == map_from[m]) { lhs = map_to[m]; break; }
                            }
                            for (size_t m = 0; m < n_map; m++) {
                                if (rhs == map_from[m]) { rhs = map_to[m]; break; }
                            }
                            int lhs_arg = -1, rhs_arg = -1;
                            for (size_t a = 0; a < e0_na; a++) {
                                MLIR_ValueHandle ea = MLIR_GetBlockArg(ctx, e0, a);
                                if (lhs == ea) lhs_arg = (int)a;
                                if (rhs == ea) rhs_arg = (int)a;
                            }
                            int64_t rhs_imm = 0;
                            bool rhs_is_imm = (rhs_arg < 0) &&
                                is_const(ctx, MLIR_GetValueDefiningOp(ctx, rhs), &rhs_imm) &&
                                rhs_imm >= INT32_MIN && rhs_imm <= INT32_MAX;
                            if (lhs_arg >= 0 && (rhs_arg >= 0 || rhs_is_imm)) {
                                // Check if either successor of cterm is a pure return block.
                                for (int arm = 0; arm < 2; arm++) {
                                    MLIR_BlockHandle rblk = MLIR_GetOpSuccessor(ctx, cterm, (size_t)arm);
                                    size_t rno = MLIR_GetBlockNumOps(ctx, rblk);
                                    if (rno == 0 || MLIR_GetBlockNumArgs(ctx, rblk) != 0) continue;
                                    MLIR_OpHandle rterm = MLIR_GetBlockOp(ctx, rblk, rno - 1);
                                    MLIR_OpType rtt = MLIR_GetOpType(ctx, rterm);
                                    if (rtt != OP_TYPE_LLVM_RETURN && rtt != OP_TYPE_FUNC_RETURN) continue;
                                    bool pure_r = true;
                                    for (size_t ri = 0; ri + 1 < rno; ri++) {
                                        if (!x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, rblk, ri))) {
                                            pure_r = false; break;
                                        }
                                    }
                                    if (!pure_r) continue;
                                    bool ret_ok = false;
                                    size_t rnop = MLIR_GetOpNumOperands(ctx, rterm);
                                    if (rnop == 0) {
                                        early_ret_has_val = false;
                                        ret_ok = true;
                                    } else if (rnop == 1) {
                                        MLIR_ValueHandle rv = MLIR_GetOpOperand(ctx, rterm, 0);
                                        for (size_t m = 0; m < n_map; m++) {
                                            if (rv == map_from[m]) { rv = map_to[m]; break; }
                                        }
                                        int rv_arg = -1;
                                        for (size_t a = 0; a < e0_na; a++)
                                            if (rv == MLIR_GetBlockArg(ctx, e0, a)) { rv_arg = (int)a; break; }
                                        int64_t rimm = 0;
                                        if (rv_arg >= 0) {
                                            early_ret_has_val = true;
                                            early_ret_arg_reg = (int)ARG_REGS[rv_arg];
                                            early_ret_w = val_w(ctx, rv);
                                            ret_ok = true;
                                        } else if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, rv), &rimm) &&
                                                   rimm >= INT32_MIN && rimm <= INT32_MAX) {
                                            early_ret_has_val = true;
                                            early_ret_arg_reg = -1;
                                            early_ret_imm = rimm;
                                            early_ret_w = val_w(ctx, rv);
                                            ret_ok = true;
                                        }
                                    }
                                    if (ret_ok) {
                                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp, MLIR_KEY_PREDICATE);
                                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : 0;
                                        int cc = icmp_cc(pred);
                                        if (arm == 1) cc ^= 1;
                                        int cw = val_w(ctx, lhs);
                                        early_ret_lbl = F.x64_next_label++;
                                        if (rhs_arg >= 0) {
                                            alu_rr(&F, 0x39 /*cmp*/, ARG_REGS[lhs_arg], ARG_REGS[rhs_arg], cw);
                                        } else {
                                            alu_ri(&F, 7 /*cmp*/, ARG_REGS[lhs_arg], (int32_t)rhs_imm, cw);
                                        }
                                        x64_emit1(&F, OP_TYPE_X64_JCC, (int64_t)cc | ((int64_t)(uint32_t)early_ret_lbl << 32));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Check if we can omit the frame pointer (rbp):
    // 1. 0-slot frame (`cur == 0`, `na <= 6`, `!fn_has_vastart`): push/pop callee-saved regs directly.
    // 2. RSP-relative frame (`fn_can_rsp_frame`): `sub rsp, frame` (8 mod 16), freeing RBP as 6th callee-saved reg.
    bool can_omit_fp = (g_x64_opt_level >= 1 && cur == 0 && !fn_has_vastart &&
                        (nb == 0 || MLIR_GetBlockNumArgs(ctx, MLIR_GetRegionBlock(ctx, reg, 0)) <= 6));
    if (can_omit_fp) {
        F.omit_fp = true;
        F.fp_pad = fn_has_call && ((F.n_cs & 1) == 0);
        F.frame = 0;
        for (int j = 0; j < F.n_cs; j++)
            x64_emit1(&F, OP_TYPE_X64_PUSH_R, F.cs_reg[j]);
        if (F.fp_pad) x64_emit1(&F, OP_TYPE_X64_SUB_RSP, 8);
    } else if (fn_can_rsp_frame) {
        F.use_rsp_frame = true;
        F.cs_base = cur;
        cur += (int32_t)(F.n_cs * 8);
        // call pushed 8-byte return address; frame must be 8 mod 16 so rsp is 16-byte aligned.
        F.frame = cur > 0 ? (uint32_t)(((cur + 7) & ~15) + 8) : (fn_has_call ? 8u : 0u);
        if (F.frame) x64_emit1(&F, OP_TYPE_X64_SUB_RSP, (int64_t)F.frame);
        for (int j = 0; j < F.n_cs; j++)
            store_rbp(&F, F.cs_base + 8 * (j + 1), F.cs_reg[j], 1);
    } else {
        F.cs_base = cur;                     // callee-saved spill area follows
        cur += (int32_t)(F.n_cs * 8);
        F.frame = (uint32_t)((cur + 15) & ~15);

        // --- prologue: push rbp ; mov rbp,rsp ; sub rsp, frame ---
        x64_emit1(&F, OP_TYPE_X64_PUSH_R, RBP);
        mov_rr(&F, RBP, RSP, 1);
        if (F.frame) x64_emit1(&F, OP_TYPE_X64_SUB_RSP, (int64_t)F.frame);

        // save the callee-saved registers the allocator used
        for (int j = 0; j < F.n_cs; j++)
            store_rbp(&F, F.cs_base + 8 * (j + 1), F.cs_reg[j], 1);
    }

    // --- entry params: incoming arg regs -> entry block-arg homes (reg/slot).
    //     Uses parallel-move resolution (R11 cycle-break temp) because RDI/RSI/
    //     R8/R9 are in the allocatable caller-saved pool.
    //     Params 6.. arrive on the caller's stack at [rbp+16], [rbp+24], ... ---
    if (nb > 0) {
        MLIR_BlockHandle e0 = MLIR_GetRegionBlock(ctx, reg, 0);
        size_t na = MLIR_GetBlockNumArgs(ctx, e0);
        F.n_fixed = (uint32_t)na;
        size_t n_reg = na < 6 ? na : 6;
        if (n_reg > 0) {
            int     src_r[6], dst_r[6], mv_w[6];
            int32_t dst_s[6];
            uint8_t done[6];
            size_t  rem = 0;
            for (size_t a = 0; a < n_reg; a++) {
                MLIR_ValueHandle av = MLIR_GetBlockArg(ctx, e0, a);
                src_r[a] = (int)ARG_REGS[a];
                x64_val_home(&F, av, false, &dst_r[a], &dst_s[a]);
                mv_w[a] = val_w(ctx, av);
                if (dst_r[a] == src_r[a]) { done[a] = 1; }
                else { done[a] = 0; rem++; }
            }
            while (rem > 0) {
                bool progress = false;
                for (size_t a = 0; a < n_reg; a++) {
                    if (done[a]) continue;
                    bool blocked = false;
                    if (dst_r[a] >= 0) {
                        for (size_t j = 0; j < n_reg; j++) {
                            if (!done[j] && j != a && src_r[j] == dst_r[a]) { blocked = true; break; }
                        }
                    }
                    if (blocked) continue;
                    if (dst_r[a] >= 0) mov_rr(&F, (uint8_t)dst_r[a], (uint8_t)src_r[a], mv_w[a]);
                    else               store_rbp(&F, dst_s[a], (uint8_t)src_r[a], mv_w[a]);
                    done[a] = 1;
                    rem--;
                    progress = true;
                }
                if (!progress) {
                    size_t k = 0;
                    while (k < n_reg && done[k]) k++;
                    int saved = dst_r[k];
                    mov_rr(&F, R11, (uint8_t)saved, 1);
                    for (size_t j = 0; j < n_reg; j++) {
                        if (!done[j] && src_r[j] == saved) src_r[j] = R11;
                    }
                }
            }
        }
        for (size_t a = 6; a < na; a++) {
            int32_t disp = (int32_t)(16 + (a - 6) * 8);   // [rbp + disp]
            load_rbp(&F, RAX, -disp, 1);
            store_val(&F, MLIR_GetBlockArg(ctx, e0, a), RAX);
        }
    }

    // Precompute block predecessor counts & block-handle->index map for dense
    // switch jump-table detection at -O1/-O2.
    uint32_t *pred_cnt = NULL;
    uint8_t  *skip_blk = NULL;
    uintptr_t *jbh_k = NULL;
    int32_t   *jbh_v = NULL;
    size_t jbh_mask = 0;
    if (g_x64_opt_level >= 1 && !F.fast_ra && nb >= 3) {
        size_t jbh_cap = 16;
        while (jbh_cap < nb * 2) jbh_cap *= 2;
        jbh_k = (uintptr_t *)calloc(jbh_cap, sizeof(uintptr_t));
        jbh_v = (int32_t   *)malloc(jbh_cap * sizeof(int32_t));
        pred_cnt = (uint32_t *)calloc(nb, sizeof(uint32_t));
        skip_blk = (uint8_t  *)calloc(nb, 1);
        if (jbh_k && jbh_v && pred_cnt && skip_blk) {
            jbh_mask = jbh_cap - 1;
            for (size_t b = 0; b < nb; b++) {
                uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
                size_t s = (k * 1099511628211ull) & jbh_mask;
                while (jbh_k[s]) s = (s + 1) & jbh_mask;
                jbh_k[s] = k; jbh_v[s] = (int32_t)b;
            }
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                if (no == 0) continue;
                MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
                size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
                for (size_t si = 0; si < ns; si++) {
                    uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
                    size_t s = (sk * 1099511628211ull) & jbh_mask;
                    while (jbh_k[s]) {
                        if (jbh_k[s] == sk) { pred_cnt[jbh_v[s]]++; break; }
                        s = (s + 1) & jbh_mask;
                    }
                }
            }
        }
    }

    // Cold-block sinking at -O2: sink non-entry blocks that unconditionally lead
    // to a function call or unreachable to the end of the function so hot
    // call-free fast paths (e.g. CoreMark calc_func, Lua/SQLite dispatch ops)
    // fall through linearly without jumping over cold slow-path code.
    size_t *blk_order = NULL;
    if (g_x64_opt_level >= 2 && !F.fast_ra && nb >= 4 && jbh_k && jbh_v) {
        uint8_t *is_cold = (uint8_t *)calloc(nb, 1);
        blk_order = (size_t *)malloc(nb * sizeof(size_t));
        if (is_cold && blk_order) {
            bool any_cold = false;
            for (size_t b = 1; b < nb; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                for (size_t oi = 0; oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                    MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                    if (ot == OP_TYPE_LLVM_UNREACHABLE) { is_cold[b] = 1; any_cold = true; break; }
                    if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                        string cn = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE));
                        if (!cn.size) cn = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                        bool is_intr = (str_eqz(cn, "memcpy") || str_eqz(cn, "base_memcpy") ||
                                        str_eqz(cn, "memmove") || str_eqz(cn, "base_memmove") ||
                                        str_eqz(cn, "memset") || str_eqz(cn, "base_memset") ||
                                        str_eqz(cn, "memcmp") || str_eqz(cn, "base_memcmp") ||
                                        str_eqz(cn, "strcmp") || str_eqz(cn, "base_strcmp") ||
                                        str_eqz(cn, "strlen") || str_eqz(cn, "base_strlen"));
                        if (!is_intr) { is_cold[b] = 1; any_cold = true; break; }
                    }
                }
            }
            if (any_cold) {
                for (int pass = 0; pass < 4; pass++) {
                    bool ch = false;
                    for (size_t b = nb - 1; b >= 1; b--) {
                        if (is_cold[b]) continue;
                        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                        size_t no = MLIR_GetBlockNumOps(ctx, bk);
                        if (no == 0) continue;
                        MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
                        size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
                        if (ns == 0) continue;
                        bool all_fwd_cold = true;
                        for (size_t si = 0; si < ns; si++) {
                            uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
                            size_t s = (sk * 1099511628211ull) & jbh_mask;
                            int32_t ti = -1;
                            while (jbh_k[s]) {
                                if (jbh_k[s] == sk) { ti = jbh_v[s]; break; }
                                s = (s + 1) & jbh_mask;
                            }
                            if (ti <= (int32_t)b || !is_cold[ti]) { all_fwd_cold = false; break; }
                        }
                        if (all_fwd_cold) { is_cold[b] = 1; ch = true; }
                    }
                    // Forward propagation: if a non-entry block has >=1 predecessors
                    // and ALL its predecessors are cold, it is also cold (e.g. post-call
                    // epilogue blocks of an inlined cold slow path).
                    uint8_t *has_hot_pred = (uint8_t *)calloc(nb, 1);
                    if (has_hot_pred) {
                        for (size_t b = 0; b < nb; b++) {
                            if (is_cold[b]) continue;
                            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                            size_t no = MLIR_GetBlockNumOps(ctx, bk);
                            if (no == 0) continue;
                            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
                            size_t ns = MLIR_GetOpNumSuccessors(ctx, term);
                            for (size_t si = 0; si < ns; si++) {
                                uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, si);
                                size_t s = (sk * 1099511628211ull) & jbh_mask;
                                while (jbh_k[s]) {
                                    if (jbh_k[s] == sk) { has_hot_pred[jbh_v[s]] = 1; break; }
                                    s = (s + 1) & jbh_mask;
                                }
                            }
                        }
                        for (size_t b = 1; b < nb; b++) {
                            if (!is_cold[b] && pred_cnt[b] > 0 && !has_hot_pred[b]) {
                                is_cold[b] = 1; ch = true;
                            }
                        }
                        free(has_hot_pred);
                    }
                    if (!ch) break;
                }
                // Greedy single-predecessor forward fallthrough trace for non-cold blocks:
                // pulls single-pred forward targets (e.g. `if (tail) tail->next = e`,
                // diamond arms) immediately after their predecessor to eliminate `jmp`s.
                uint8_t *placed = (uint8_t *)calloc(nb, 1);
                size_t p = 0;
                if (placed) {
                    for (size_t seed = 0; seed < nb; seed++) {
                        if (is_cold[seed] || placed[seed]) continue;
                        size_t cur = seed;
                        while (cur < nb && !is_cold[cur] && !placed[cur]) {
                            placed[cur] = 1;
                            blk_order[p++] = cur;
                            MLIR_BlockHandle cbk = MLIR_GetRegionBlock(ctx, reg, cur);
                            size_t cno = MLIR_GetBlockNumOps(ctx, cbk);
                            if (cno == 0) break;
                            MLIR_OpHandle cterm = MLIR_GetBlockOp(ctx, cbk, cno - 1);
                            size_t cns = MLIR_GetOpNumSuccessors(ctx, cterm);
                            size_t nxt = nb;
                            for (size_t si = 0; si < cns; si++) {
                                uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, cterm, si);
                                size_t hs = (sk * 1099511628211ull) & jbh_mask;
                                int32_t ti = -1;
                                while (jbh_k[hs]) {
                                    if (jbh_k[hs] == sk) { ti = jbh_v[hs]; break; }
                                    hs = (hs + 1) & jbh_mask;
                                }
                                if (ti > (int32_t)cur && !is_cold[ti] && !placed[ti] && pred_cnt[ti] == 1) {
                                    nxt = (size_t)ti;
                                    break; // prefer true arm (si==0) when both are single-pred forward
                                }
                            }
                            cur = nxt;
                        }
                    }
                    free(placed);
                } else {
                    for (size_t b = 0; b < nb; b++) if (!is_cold[b]) blk_order[p++] = b;
                }
                for (size_t b = 0; b < nb; b++) if (is_cold[b])  blk_order[p++] = b;
            } else {
                free(blk_order); blk_order = NULL;
            }
        } else {
            free(blk_order); blk_order = NULL;
        }
        free(is_cold);
    }

    // --- emit blocks ---
    for (size_t ord = 0; ord < nb && F.ok; ord++) {
        size_t b = blk_order ? blk_order[ord] : ord;
        if (skip_blk && skip_blk[b]) continue;
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t next_b = (ord + 1 < nb) ? (blk_order ? blk_order[ord + 1] : (ord + 1)) : nb;
        MLIR_BlockHandle next_bk = (next_b < nb) ? MLIR_GetRegionBlock(ctx, reg, next_b) : MLIR_INVALID_HANDLE;
        x64_emit1(&F, OP_TYPE_X64_LABEL, (int64_t)b);
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        // Check for fusable `icmp [-> select(1,0) -> icmp ne/eq 0] -> cond_br` at block tail,
        // skipping any rematerialized constant ops in between (which emit no code).
        size_t emit_end = no > 0 ? no - 1 : 0;
        MLIR_OpHandle fused_icmp = MLIR_INVALID_HANDLE;
        bool fused_invert = false;
        if (no >= 2) {
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            if (MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_COND_BR) {
                MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, term, 0);
                size_t p1 = no - 1;
                while (p1 > 0 && x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, bk, p1 - 1))) p1--;
                if (p1 > 0) {
                    MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, bk, p1 - 1);
                    if (MLIR_GetOpType(ctx, prev) == OP_TYPE_LLVM_ICMP &&
                        MLIR_GetOpResult(ctx, prev, 0) == cond &&
                        x64_val_dead_after_term(&F, cond)) {
                        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, prev, MLIR_KEY_PREDICATE);
                        int64_t pred = pa ? MLIR_GetAttributeInteger(ctx, pa) : 0;
                        int64_t c0 = 0;
                        if ((pred == 0 || pred == 1) &&
                            is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, prev, 1)), &c0) &&
                            c0 == 0) {
                            MLIR_ValueHandle inner = MLIR_GetOpOperand(ctx, prev, 0);
                            size_t p2 = p1 - 1;
                            while (p2 > 0 && x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, bk, p2 - 1))) p2--;
                            if (p2 > 0) {
                                MLIR_OpHandle sel = MLIR_GetBlockOp(ctx, bk, p2 - 1);
                                int64_t vt = 0, vf = 0;
                                if (MLIR_GetOpType(ctx, sel) == OP_TYPE_LLVM_SELECT &&
                                    MLIR_GetOpResult(ctx, sel, 0) == inner &&
                                    x64_val_dead_after_term(&F, inner) &&
                                    is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, sel, 1)), &vt) &&
                                    is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, sel, 2)), &vf) &&
                                    ((vt == 1 && vf == 0) || (vt == 0 && vf == 1))) {
                                    size_t p3 = p2 - 1;
                                    while (p3 > 0 && x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, bk, p3 - 1))) p3--;
                                    if (p3 > 0) {
                                        MLIR_OpHandle ic0 = MLIR_GetBlockOp(ctx, bk, p3 - 1);
                                        if (MLIR_GetOpType(ctx, ic0) == OP_TYPE_LLVM_ICMP &&
                                            MLIR_GetOpResult(ctx, ic0, 0) == MLIR_GetOpOperand(ctx, sel, 0) &&
                                            x64_val_dead_after_term(&F, MLIR_GetOpResult(ctx, ic0, 0))) {
                                            fused_icmp = ic0;
                                            fused_invert = (pred == 0) ^ (vt == 0);
                                            emit_end = p3 - 1;
                                        }
                                    }
                                }
                            }
                            if (fused_icmp == MLIR_INVALID_HANDLE) {
                                fused_icmp = prev;
                                fused_invert = false;
                                emit_end = p1 - 1;
                            }
                        } else {
                            fused_icmp = prev;
                            fused_invert = false;
                            emit_end = p1 - 1;
                        }
                    }
                }
            }
        }
        // In-place loop-counter/accumulator coalescing at block tail:
        // If the last non-remat op before `llvm.br ^target(...)` is a binop
        // `r = a0 OP a1` whose ONLY use is as successor operand `si` of `br`,
        // and `darg[si]` has the SAME register home `rH` as `a0` (and no other
        // succ operand reads `rH`), map `r -> rH` in F.rm so the binop executes
        // in-place (`add rH, 1`) and emit_edge() drops the copy completely!
        if (!F.fast_ra && no >= 2) {
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            if (MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_BR) {
                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term, 0);
                size_t p = no - 1;
                while (p > 0 && x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, bk, p - 1))) p--;
                if (nso > 0 && p > 0) {
                    MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, bk, p - 1);
                    MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
                    if (pt == OP_TYPE_LLVM_ADD || pt == OP_TYPE_LLVM_SUB ||
                        pt == OP_TYPE_LLVM_AND || pt == OP_TYPE_LLVM_OR ||
                        pt == OP_TYPE_LLVM_XOR) {
                        MLIR_ValueHandle r = MLIR_GetOpResult(ctx, prev, 0);
                        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, prev, 0);
                        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, prev, 1);
                        uint8_t r0, r1;
                        bool a1_in_r0 = val_in_reg(&F, a1, &r1) && val_in_reg(&F, a0, &r0) && r1 == r0;
                        if (x64_val_dead_after_term(&F, r) && val_in_reg(&F, a0, &r0) && !a1_in_r0) {
                            MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, term, 0);
                            bool match = false, conflict = false;
                            for (size_t s = 0; s < nso; s++) {
                                MLIR_ValueHandle sv = MLIR_GetOpSuccessorOperand(ctx, term, 0, s);
                                if (sv == r) {
                                    uint8_t rd;
                                    if (val_in_reg(&F, MLIR_GetBlockArg(ctx, tgt, s), &rd) && rd == r0)
                                        match = true;
                                    else
                                        conflict = true;
                                } else {
                                    uint8_t rs;
                                    if (val_in_reg(&F, sv, &rs) && rs == r0)
                                        conflict = true;
                                }
                            }
                            if (match && !conflict) {
                                x64_rm_set(&F.rm, r, (int32_t)r0);
                            }
                        }
                    }
                }
            }
        }
        // Keep single-use GEP addresses directly in RAX when immediately consumed
        // by a load or store (avoids copying RAX -> pool reg and unlocks SIB fusion).
        if (!F.fast_ra && emit_end >= 2) {
            for (size_t i = 0; i + 1 < emit_end; i++) {
                MLIR_OpHandle gop = MLIR_GetBlockOp(ctx, bk, i);
                if (MLIR_GetOpType(ctx, gop) != OP_TYPE_LLVM_GEP) continue;
                MLIR_ValueHandle gr = MLIR_GetOpResult(ctx, gop, 0);
                if (!x64_val_dead_after_term(&F, gr)) continue;
                size_t k = i + 1;
                while (k < emit_end && x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, bk, k))) k++;
                if (k >= emit_end) continue;
                MLIR_OpHandle nop = MLIR_GetBlockOp(ctx, bk, k);
                MLIR_OpType nt = MLIR_GetOpType(ctx, nop);
                bool ok_fuse = (nt == OP_TYPE_LLVM_LOAD && MLIR_GetOpOperand(ctx, nop, 0) == gr) ||
                               (nt == OP_TYPE_LLVM_STORE && MLIR_GetOpOperand(ctx, nop, 1) == gr &&
                                MLIR_GetOpOperand(ctx, nop, 0) != gr);
                if (ok_fuse) {
                    x64_rm_set(&F.rm, gr, (int32_t)RAX);
                }
            }
        }
        F.cur_blk = bk;
        F.cur_blk_end = emit_end;
        F.fused_div_skip = MLIR_INVALID_HANDLE;
        for (size_t i = 0; i < emit_end && F.ok; i++) {
            MLIR_OpHandle op_i = MLIR_GetBlockOp(ctx, bk, i);
            if (op_i == F.fused_div_skip) { F.fused_div_skip = MLIR_INVALID_HANDLE; continue; }
            F.cur_op_idx = i;
            lower_op(&F, op_i, refs);
        }
        F.cur_blk = MLIR_INVALID_HANDLE;
        if (no > 0 && F.ok) {
            MLIR_OpHandle term = MLIR_GetBlockOp(ctx, bk, no - 1);
            bool emitted_jtab = false;
            // Byte-fill loop idiom (`rep stosb`):
            //   ^H(%iv): cond = icmp slt/sle(%iv, %lim) ; cond_br(cond) [^body, ^exit]
            //   ^body:   p = gep(%base, %iv) [elem_sz==1] ; store i8 const, p ; [br ^latch]
            //   ^latch:  %iv1 = add(%iv, 1) ; br(%iv1) [^H]
            bool header_pure_remat = true;
            for (size_t hi = 0; hi < emit_end; hi++) {
                if (!x64_op_rematerialized(ctx, MLIR_GetBlockOp(ctx, bk, hi))) { header_pure_remat = false; break; }
            }
            if (jbh_k && g_x64_opt_level >= 2 && header_pure_remat &&
                fused_icmp != MLIR_INVALID_HANDLE && !fused_invert &&
                MLIR_GetBlockNumArgs(ctx, bk) == 1 &&
                MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_COND_BR &&
                MLIR_GetOpNumSuccessorOperands(ctx, term, 0) == 0 &&
                MLIR_GetOpNumSuccessorOperands(ctx, term, 1) == 0) {
                MLIR_AttributeHandle pa0 = MLIR_GetOpAttr(ctx, fused_icmp, MLIR_KEY_PREDICATE);
                int64_t pred0 = pa0 ? MLIR_GetAttributeInteger(ctx, pa0) : -1;
                MLIR_ValueHandle iv = MLIR_GetBlockArg(ctx, bk, 0);
                int iv_ib = int_bits(ctx, iv);
                if ((pred0 == 2 || pred0 == 3) && (iv_ib == 32 || iv_ib == 64) &&
                    MLIR_GetOpOperand(ctx, fused_icmp, 0) == iv) {
                    MLIR_ValueHandle limit = MLIR_GetOpOperand(ctx, fused_icmp, 1);
                    int body_bi = -1, exit_bi = -1;
                    uintptr_t tk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, 0);
                    size_t s = (tk * 1099511628211ull) & jbh_mask;
                    while (jbh_k[s]) { if (jbh_k[s] == tk) { body_bi = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                    uintptr_t fk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, 1);
                    s = (fk * 1099511628211ull) & jbh_mask;
                    while (jbh_k[s]) { if (jbh_k[s] == fk) { exit_bi = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                    if (body_bi > (int)b && exit_bi >= 0 && pred_cnt[body_bi] == 1 && !skip_blk[body_bi]) {
                        MLIR_BlockHandle bbk = MLIR_GetRegionBlock(ctx, reg, (size_t)body_bi);
                        size_t bno = MLIR_GetBlockNumOps(ctx, bbk);
                        if (MLIR_GetBlockNumArgs(ctx, bbk) == 0 && bno >= 3) {
                            MLIR_OpHandle bterm = MLIR_GetBlockOp(ctx, bbk, bno - 1);
                            int latch_bi = -1;
                            MLIR_BlockHandle lbk = MLIR_INVALID_HANDLE;
                            MLIR_OpHandle lterm = bterm;
                            if (MLIR_GetOpType(ctx, bterm) == OP_TYPE_LLVM_BR) {
                                MLIR_BlockHandle bsucc = MLIR_GetOpSuccessor(ctx, bterm, 0);
                                if (bsucc != bk && MLIR_GetOpNumSuccessorOperands(ctx, bterm, 0) == 0) {
                                    uintptr_t lk = (uintptr_t)bsucc;
                                    size_t ls = (lk * 1099511628211ull) & jbh_mask;
                                    while (jbh_k[ls]) { if (jbh_k[ls] == lk) { latch_bi = jbh_v[ls]; break; } ls = (ls + 1) & jbh_mask; }
                                    if (latch_bi > (int)b && latch_bi != body_bi && pred_cnt[latch_bi] == 1 && !skip_blk[latch_bi]) {
                                        lbk = bsucc;
                                        size_t lno = MLIR_GetBlockNumOps(ctx, lbk);
                                        if (MLIR_GetBlockNumArgs(ctx, lbk) == 0 && lno >= 2)
                                            lterm = MLIR_GetBlockOp(ctx, lbk, lno - 1);
                                        else
                                            lbk = MLIR_INVALID_HANDLE;
                                    }
                                }
                                if (MLIR_GetOpType(ctx, lterm) == OP_TYPE_LLVM_BR &&
                                    MLIR_GetOpSuccessor(ctx, lterm, 0) == bk &&
                                    MLIR_GetOpNumSuccessorOperands(ctx, lterm, 0) == 1) {
                                    MLIR_ValueHandle iv_next = MLIR_GetOpSuccessorOperand(ctx, lterm, 0, 0);
                                    MLIR_OpHandle gep_op = MLIR_INVALID_HANDLE;
                                    MLIR_OpHandle st_op  = MLIR_INVALID_HANDLE;
                                    MLIR_OpHandle add_op = MLIR_INVALID_HANDLE;
                                    bool ok_fill = true;
                                    MLIR_BlockHandle scan_blks[2] = { bbk, lbk };
                                    for (int bi = 0; bi < 2 && ok_fill; bi++) {
                                        if (scan_blks[bi] == MLIR_INVALID_HANDLE) continue;
                                        size_t sno = MLIR_GetBlockNumOps(ctx, scan_blks[bi]);
                                        for (size_t oi = 0; oi + 1 < sno; oi++) {
                                            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, scan_blks[bi], oi);
                                            if (x64_op_rematerialized(ctx, op)) continue;
                                            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                                            if (ot == OP_TYPE_LLVM_GEP && gep_op == MLIR_INVALID_HANDLE)
                                                gep_op = op;
                                            else if (ot == OP_TYPE_LLVM_STORE && st_op == MLIR_INVALID_HANDLE)
                                                st_op = op;
                                            else if (ot == OP_TYPE_LLVM_ADD && add_op == MLIR_INVALID_HANDLE)
                                                add_op = op;
                                            else { ok_fill = false; break; }
                                        }
                                    }
                                    if (ok_fill && gep_op != MLIR_INVALID_HANDLE &&
                                        st_op != MLIR_INVALID_HANDLE && add_op != MLIR_INVALID_HANDLE &&
                                        MLIR_GetOpResult(ctx, add_op, 0) == iv_next) {
                                        // Verify add_op is `iv + 1`
                                        int64_t step_c = 0;
                                        bool ok_step = (MLIR_GetOpOperand(ctx, add_op, 0) == iv &&
                                                        is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, add_op, 1)), &step_c) &&
                                                        step_c == 1);
                                        // Verify store is 1-byte constant to gep_op result
                                        int64_t fill_c = 0;
                                        MLIR_ValueHandle st_v = MLIR_GetOpOperand(ctx, st_op, 0);
                                        bool ok_st = (MLIR_GetOpOperand(ctx, st_op, 1) == MLIR_GetOpResult(ctx, gep_op, 0) &&
                                                      type_bytes(ctx, st_v) == 1 &&
                                                      is_const(ctx, MLIR_GetValueDefiningOp(ctx, st_v), &fill_c));
                                        // Verify gep is 1-byte stride indexed by iv
                                        bool ok_gep = false;
                                        MLIR_ValueHandle base_v = MLIR_GetOpOperand(ctx, gep_op, 0);
                                        if (ok_step && ok_st && MLIR_GetOpNumOperands(ctx, gep_op) == 2 &&
                                            MLIR_GetOpOperand(ctx, gep_op, 1) == iv) {
                                            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gep_op, MLIR_KEY_ELEM_TYPE);
                                            MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, gep_op, MLIR_KEY_RAW_CONSTANT_INDICES);
                                            if (eta && ria) {
                                                MLIR_TypeHandle ety = MLIR_GetAttributeTypeValue(ctx, eta);
                                                int32_t cidx[8];
                                                size_t n_idx = MLIR_GetAttributeDenseI32(ctx, ria, cidx, 8);
                                                if (n_idx == 1 && cidx[0] == (int32_t)0x80000000 && x64_type_size(ctx, ety) == 1)
                                                    ok_gep = true;
                                                else if (n_idx == 2 && cidx[0] == 0 && cidx[1] == (int32_t)0x80000000 &&
                                                         MLIR_GetTypeKind(ctx, ety) == MLIR_TYPE_KIND_LLVM_ARRAY &&
                                                         x64_type_size(ctx, MLIR_GetTypeElement(ctx, ety)) == 1)
                                                    ok_gep = true;
                                            }
                                        }
                                        // Verify iv is not used outside {b, body_bi, latch_bi} and base_v is loop-invariant.
                                        if (ok_gep) {
                                            bool iv_escapes = false;
                                            for (size_t ob = 0; ob < nb && !iv_escapes; ob++) {
                                                if (ob == b || (int)ob == body_bi || (int)ob == latch_bi) continue;
                                                MLIR_BlockHandle obk = MLIR_GetRegionBlock(ctx, reg, ob);
                                                size_t ono = MLIR_GetBlockNumOps(ctx, obk);
                                                for (size_t oi = 0; oi < ono && !iv_escapes; oi++) {
                                                    MLIR_OpHandle oop = MLIR_GetBlockOp(ctx, obk, oi);
                                                    size_t onop = MLIR_GetOpNumOperands(ctx, oop);
                                                    for (size_t k = 0; k < onop; k++)
                                                        if (MLIR_GetOpOperand(ctx, oop, k) == iv) { iv_escapes = true; break; }
                                                    if (oi + 1 == ono && !iv_escapes) {
                                                        size_t ons = MLIR_GetOpNumSuccessors(ctx, oop);
                                                        for (size_t si = 0; si < ons && !iv_escapes; si++) {
                                                            size_t onso = MLIR_GetOpNumSuccessorOperands(ctx, oop, si);
                                                            for (size_t k = 0; k < onso; k++)
                                                                if (MLIR_GetOpSuccessorOperand(ctx, oop, si, k) == iv) { iv_escapes = true; break; }
                                                        }
                                                    }
                                                }
                                            }
                                            if (!iv_escapes) {
                                                skip_blk[body_bi] = 1;
                                                if (latch_bi >= 0) skip_blk[latch_bi] = 1;
                                                int w = (iv_ib > 32) ? 1 : 0;
                                                load_val_w(&F, limit, RCX, w);
                                                load_val_w(&F, iv, RAX, w);
                                                alu_rr(&F, 0x29 /*sub*/, RCX, RAX, w);
                                                if (pred0 == 3 /*sle*/) alu_ri(&F, 0 /*add*/, RCX, 1, w);
                                                alu_ri(&F, 7 /*cmp*/, RCX, 0, w);
                                                x64_emit1(&F, OP_TYPE_X64_JCC, (int64_t)CC_LE | ((int64_t)exit_bi << 32));
                                                if (w == 0)
                                                    x64_emit1(&F, OP_TYPE_X64_MOVSX, (int64_t)RAX | ((int64_t)RAX << 4) | (32ll << 8));
                                                int32_t baoff;
                                                if (alloca_slot(&F, base_v, &baoff)) lea_rbp(&F, R11, baoff);
                                                else                                 load_val_w(&F, base_v, R11, 1);
                                                alu_rr(&F, 0x01 /*add*/, R11, RAX, 1);
                                                x64_emit1(&F, OP_TYPE_X64_PUSH_R, RDI);
                                                mov_rr(&F, RDI, R11, 1);
                                                mov_ri(&F, RAX, (int64_t)(uint8_t)fill_c, 0);
                                                x64_emit0(&F, OP_TYPE_X64_REP_STOSB);
                                                x64_emit1(&F, OP_TYPE_X64_POP_R, RDI);
                                                x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)exit_bi);
                                                emitted_jtab = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // SSE2 8x i16 loop-idiom vectorization (add_const, mul_const, dot_product):
            // Recognizes simple 1-block contiguous i16 loops at -O2 in non-FP functions.
            if (!emitted_jtab && jbh_k && g_x64_opt_level >= 2 && !F.has_xrm && header_pure_remat &&
                fused_icmp != MLIR_INVALID_HANDLE && !fused_invert &&
                MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_COND_BR &&
                MLIR_GetOpNumSuccessorOperands(ctx, term, 0) == 0 &&
                MLIR_GetOpNumSuccessorOperands(ctx, term, 1) == 0) {
                MLIR_AttributeHandle pa0 = MLIR_GetOpAttr(ctx, fused_icmp, MLIR_KEY_PREDICATE);
                int64_t pred0 = pa0 ? MLIR_GetAttributeInteger(ctx, pa0) : -1;
                size_t hna = MLIR_GetBlockNumArgs(ctx, bk);
                if ((pred0 == 2 /*slt*/ || pred0 == 6 /*ult*/) && hna >= 1 && hna <= 4) {
                    MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, fused_icmp, 0);
                    MLIR_ValueHandle limit = MLIR_GetOpOperand(ctx, fused_icmp, 1);
                    int iv_ai = -1;
                    for (size_t ai = 0; ai < hna; ai++)
                        if (MLIR_GetBlockArg(ctx, bk, ai) == iv) { iv_ai = (int)ai; break; }
                    int iv_ib = (iv_ai >= 0) ? int_bits(ctx, iv) : 0;
                    int body_bi = -1, exit_bi = -1;
                    uintptr_t tk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, 0);
                    size_t s = (tk * 1099511628211ull) & jbh_mask;
                    while (jbh_k[s]) { if (jbh_k[s] == tk) { body_bi = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                    uintptr_t fk = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, 1);
                    s = (fk * 1099511628211ull) & jbh_mask;
                    while (jbh_k[s]) { if (jbh_k[s] == fk) { exit_bi = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                    if ((iv_ib == 32 || iv_ib == 64) && body_bi >= 0 && exit_bi >= 0 &&
                        (size_t)body_bi != b && (size_t)exit_bi != b && body_bi != exit_bi &&
                        pred_cnt[body_bi] == 1 && !skip_blk[body_bi]) {
                        MLIR_BlockHandle body_blk = MLIR_GetRegionBlock(ctx, reg, (size_t)body_bi);
                        size_t bno = MLIR_GetBlockNumOps(ctx, body_blk);
                        MLIR_OpHandle bterm = (bno >= 2) ? MLIR_GetBlockOp(ctx, body_blk, bno - 1) : MLIR_INVALID_HANDLE;
                        if (MLIR_GetBlockNumArgs(ctx, body_blk) == 0 &&
                            bno >= 7 && bno <= 16 &&
                            bterm != MLIR_INVALID_HANDLE &&
                            MLIR_GetOpType(ctx, bterm) == OP_TYPE_LLVM_BR &&
                            MLIR_GetOpSuccessor(ctx, bterm, 0) == bk &&
                            MLIR_GetOpNumSuccessorOperands(ctx, bterm, 0) == hna) {
                            MLIR_ValueHandle next_iv = MLIR_GetOpSuccessorOperand(ctx, bterm, 0, (size_t)iv_ai);
                            MLIR_OpHandle inc_op = MLIR_GetValueDefiningOp(ctx, next_iv);
                            int64_t step_c = 0;
                            bool ok_step = (inc_op != MLIR_INVALID_HANDLE &&
                                            MLIR_GetOpParentBlock(ctx, inc_op) == body_blk &&
                                            MLIR_GetOpType(ctx, inc_op) == OP_TYPE_LLVM_ADD &&
                                            MLIR_GetOpOperand(ctx, inc_op, 0) == iv &&
                                            is_const(ctx, MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, inc_op, 1)), &step_c) &&
                                            step_c == 1);
                            // Check limit is loop-invariant.
                            bool ok_lim = ok_step;
                            if (ok_lim) {
                                MLIR_OpHandle ld = MLIR_GetValueDefiningOp(ctx, limit);
                                if (ld != MLIR_INVALID_HANDLE) {
                                    MLIR_BlockHandle lpb = MLIR_GetOpParentBlock(ctx, ld);
                                    if (lpb == bk || lpb == body_blk) ok_lim = false;
                                } else {
                                    for (size_t ai = 0; ai < hna; ai++)
                                        if (MLIR_GetBlockArg(ctx, bk, ai) == limit) { ok_lim = false; break; }
                                }
                            }
                            if (ok_lim) {
                                {
                                    // Classify body ops.
                                    MLIR_OpHandle geps[2] = {MLIR_INVALID_HANDLE, MLIR_INVALID_HANDLE};
                                    MLIR_OpHandle lds[2]  = {MLIR_INVALID_HANDLE, MLIR_INVALID_HANDLE};
                                    MLIR_OpHandle sxs[2]  = {MLIR_INVALID_HANDLE, MLIR_INVALID_HANDLE};
                                    MLIR_OpHandle op_add = MLIR_INVALID_HANDLE, op_mul = MLIR_INVALID_HANDLE;
                                    MLIR_OpHandle op_tr = MLIR_INVALID_HANDLE, op_st = MLIR_INVALID_HANDLE;
                                    int n_gep = 0, n_ld = 0, n_sx = 0, n_add = 0, n_mul = 0, n_tr = 0, n_st = 0, n_unk = 0;
                                    for (size_t bi = 0; bi + 1 < bno; bi++) {
                                        MLIR_OpHandle bo = MLIR_GetBlockOp(ctx, body_blk, bi);
                                        if (bo == inc_op || x64_op_rematerialized(ctx, bo)) continue;
                                        MLIR_OpType bt = MLIR_GetOpType(ctx, bo);
                                        if (bt == OP_TYPE_LLVM_GEP && n_gep < 2) geps[n_gep++] = bo;
                                        else if (bt == OP_TYPE_LLVM_LOAD && n_ld < 2) lds[n_ld++] = bo;
                                        else if (bt == OP_TYPE_LLVM_SEXT && n_sx < 2) sxs[n_sx++] = bo;
                                        else if (bt == OP_TYPE_LLVM_ADD && n_add == 0) { op_add = bo; n_add++; }
                                        else if (bt == OP_TYPE_LLVM_MUL && n_mul == 0) { op_mul = bo; n_mul++; }
                                        else if (bt == OP_TYPE_LLVM_TRUNC && n_tr == 0) { op_tr = bo; n_tr++; }
                                        else if (bt == OP_TYPE_LLVM_STORE && n_st == 0) { op_st = bo; n_st++; }
                                        else n_unk++;
                                    }
                                    // Pattern 1: SSE2_I16_ADD, Pattern 2: SSE2_I16_MUL, Pattern 3: SSE2_I16_DOT
                                    int pat = 0;
                                    MLIR_ValueHandle baseA = MLIR_INVALID_HANDLE, baseB = MLIR_INVALID_HANDLE;
                                    MLIR_ValueHandle baseC = MLIR_INVALID_HANDLE, valV = MLIR_INVALID_HANDLE;
                                    MLIR_ValueHandle accV = MLIR_INVALID_HANDLE;
                                    int acc_ai = -1;
                                    // Verify a GEP has contiguous element size `esz` indexed by `iv` with invariant base.
                                    #define CHECK_SSE2_GEP(gop, esz, out_base) do { \
                                        (out_base) = MLIR_INVALID_HANDLE; \
                                        if (MLIR_GetOpNumOperands(ctx, (gop)) == 2 && \
                                            MLIR_GetOpOperand(ctx, (gop), 1) == iv) { \
                                            MLIR_AttributeHandle _eta = MLIR_GetOpAttr(ctx, (gop), MLIR_KEY_ELEM_TYPE); \
                                            MLIR_AttributeHandle _ria = MLIR_GetOpAttr(ctx, (gop), MLIR_KEY_RAW_CONSTANT_INDICES); \
                                            if (_eta && _ria) { \
                                                MLIR_TypeHandle _ety = MLIR_GetAttributeTypeValue(ctx, _eta); \
                                                int32_t _cidx[8]; \
                                                size_t _ni = MLIR_GetAttributeDenseI32(ctx, _ria, _cidx, 8); \
                                                bool _ok_sz = false; \
                                                if (_ni == 1 && _cidx[0] == (int32_t)0x80000000 && x64_type_size(ctx, _ety) == (esz)) _ok_sz = true; \
                                                else if (_ni == 2 && _cidx[0] == 0 && _cidx[1] == (int32_t)0x80000000 && \
                                                         MLIR_GetTypeKind(ctx, _ety) == MLIR_TYPE_KIND_LLVM_ARRAY && \
                                                         x64_type_size(ctx, MLIR_GetTypeElement(ctx, _ety)) == (esz)) _ok_sz = true; \
                                                if (_ok_sz) { \
                                                    MLIR_ValueHandle _bv = MLIR_GetOpOperand(ctx, (gop), 0); \
                                                    MLIR_OpHandle _bd = MLIR_GetValueDefiningOp(ctx, _bv); \
                                                    bool _inv = true; \
                                                    if (_bd != MLIR_INVALID_HANDLE) { \
                                                        MLIR_BlockHandle _bpb = MLIR_GetOpParentBlock(ctx, _bd); \
                                                        if (_bpb == bk || _bpb == body_blk) _inv = false; \
                                                    } else { \
                                                        for (size_t _ai = 0; _ai < hna; _ai++) \
                                                            if (MLIR_GetBlockArg(ctx, bk, _ai) == _bv) { _inv = false; break; } \
                                                    } \
                                                    if (_inv) (out_base) = _bv; \
                                                } \
                                            } \
                                        } \
                                    } while (0)
                                    #define CHECK_SSE2_INV(v, ok_flag) do { \
                                        (ok_flag) = true; \
                                        MLIR_OpHandle _vd = MLIR_GetValueDefiningOp(ctx, (v)); \
                                        if (_vd != MLIR_INVALID_HANDLE) { \
                                            MLIR_BlockHandle _vpb = MLIR_GetOpParentBlock(ctx, _vd); \
                                            if (_vpb == bk || _vpb == body_blk) (ok_flag) = false; \
                                        } else { \
                                            for (size_t _ai = 0; _ai < hna; _ai++) \
                                                if (MLIR_GetBlockArg(ctx, bk, _ai) == (v)) { (ok_flag) = false; break; } \
                                        } \
                                    } while (0)

                                    if (n_unk == 0 && n_gep == 1 && n_ld == 1 && n_sx == 1 &&
                                        n_add == 1 && n_tr == 1 && n_st == 1 && n_mul == 0) {
                                        // Pattern 1: A[iv] = (i16)((i32)A[iv] + val)
                                        CHECK_SSE2_GEP(geps[0], 2, baseA);
                                        MLIR_ValueHandle gp = MLIR_GetOpResult(ctx, geps[0], 0);
                                        MLIR_ValueHandle lv = MLIR_GetOpResult(ctx, lds[0], 0);
                                        MLIR_ValueHandle sv = MLIR_GetOpResult(ctx, sxs[0], 0);
                                        MLIR_ValueHandle av = MLIR_GetOpResult(ctx, op_add, 0);
                                        MLIR_ValueHandle tv = MLIR_GetOpResult(ctx, op_tr, 0);
                                        if (baseA != MLIR_INVALID_HANDLE &&
                                            MLIR_GetOpOperand(ctx, lds[0], 0) == gp && int_bits(ctx, lv) == 16 &&
                                            MLIR_GetOpOperand(ctx, sxs[0], 0) == lv && int_bits(ctx, sv) == 32 &&
                                            MLIR_GetOpOperand(ctx, op_tr, 0) == av && int_bits(ctx, tv) == 16 &&
                                            MLIR_GetOpOperand(ctx, op_st, 0) == tv && MLIR_GetOpOperand(ctx, op_st, 1) == gp) {
                                            MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op_add, 0);
                                            MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op_add, 1);
                                            MLIR_ValueHandle cand = (a0 == sv) ? a1 : (a1 == sv ? a0 : MLIR_INVALID_HANDLE);
                                            if (cand != MLIR_INVALID_HANDLE) {
                                                bool vinv = false;
                                                CHECK_SSE2_INV(cand, vinv);
                                                if (vinv) { valV = cand; pat = 1; }
                                            }
                                        }
                                    } else if (n_unk == 0 && n_gep == 2 && n_ld == 1 && n_sx == 1 &&
                                               n_mul == 1 && n_st == 1 && n_add == 0 && n_tr == 0) {
                                        // Pattern 2: C[iv] = (i32)A[iv] * val
                                        MLIR_ValueHandle gp0 = MLIR_GetOpResult(ctx, geps[0], 0);
                                        MLIR_ValueHandle gp1 = MLIR_GetOpResult(ctx, geps[1], 0);
                                        MLIR_OpHandle gepA = MLIR_INVALID_HANDLE, gepC = MLIR_INVALID_HANDLE;
                                        if (MLIR_GetOpOperand(ctx, lds[0], 0) == gp0 && MLIR_GetOpOperand(ctx, op_st, 1) == gp1) {
                                            gepA = geps[0]; gepC = geps[1];
                                        } else if (MLIR_GetOpOperand(ctx, lds[0], 0) == gp1 && MLIR_GetOpOperand(ctx, op_st, 1) == gp0) {
                                            gepA = geps[1]; gepC = geps[0];
                                        }
                                        if (gepA != MLIR_INVALID_HANDLE) {
                                            CHECK_SSE2_GEP(gepA, 2, baseA);
                                            CHECK_SSE2_GEP(gepC, 4, baseC);
                                            MLIR_ValueHandle lv = MLIR_GetOpResult(ctx, lds[0], 0);
                                            MLIR_ValueHandle sv = MLIR_GetOpResult(ctx, sxs[0], 0);
                                            MLIR_ValueHandle mv = MLIR_GetOpResult(ctx, op_mul, 0);
                                            if (baseA != MLIR_INVALID_HANDLE && baseC != MLIR_INVALID_HANDLE &&
                                                int_bits(ctx, lv) == 16 &&
                                                MLIR_GetOpOperand(ctx, sxs[0], 0) == lv && int_bits(ctx, sv) == 32 &&
                                                MLIR_GetOpOperand(ctx, op_st, 0) == mv && int_bits(ctx, mv) == 32) {
                                                MLIR_ValueHandle m0 = MLIR_GetOpOperand(ctx, op_mul, 0);
                                                MLIR_ValueHandle m1 = MLIR_GetOpOperand(ctx, op_mul, 1);
                                                MLIR_ValueHandle cand = (m0 == sv) ? m1 : (m1 == sv ? m0 : MLIR_INVALID_HANDLE);
                                                if (cand != MLIR_INVALID_HANDLE) {
                                                    bool vinv = false;
                                                    CHECK_SSE2_INV(cand, vinv);
                                                    if (vinv) { valV = cand; pat = 2; }
                                                }
                                            }
                                        }
                                    } else if (n_unk == 0 && n_gep == 2 && n_ld == 2 && n_sx == 2 &&
                                               n_mul == 1 && n_add == 1 && n_st == 0 && n_tr == 0) {
                                        // Pattern 3: acc += (i32)A[iv] * (i32)B[iv]
                                        CHECK_SSE2_GEP(geps[0], 2, baseA);
                                        CHECK_SSE2_GEP(geps[1], 2, baseB);
                                        MLIR_ValueHandle gp0 = MLIR_GetOpResult(ctx, geps[0], 0);
                                        MLIR_ValueHandle gp1 = MLIR_GetOpResult(ctx, geps[1], 0);
                                        MLIR_ValueHandle lv0 = MLIR_GetOpResult(ctx, lds[0], 0);
                                        MLIR_ValueHandle lv1 = MLIR_GetOpResult(ctx, lds[1], 0);
                                        MLIR_ValueHandle sv0 = MLIR_GetOpResult(ctx, sxs[0], 0);
                                        MLIR_ValueHandle sv1 = MLIR_GetOpResult(ctx, sxs[1], 0);
                                        MLIR_ValueHandle mv  = MLIR_GetOpResult(ctx, op_mul, 0);
                                        MLIR_ValueHandle av  = MLIR_GetOpResult(ctx, op_add, 0);
                                        bool ld_match = ((MLIR_GetOpOperand(ctx, lds[0], 0) == gp0 && MLIR_GetOpOperand(ctx, lds[1], 0) == gp1) ||
                                                         (MLIR_GetOpOperand(ctx, lds[0], 0) == gp1 && MLIR_GetOpOperand(ctx, lds[1], 0) == gp0));
                                        bool sx_match = ((MLIR_GetOpOperand(ctx, sxs[0], 0) == lv0 && MLIR_GetOpOperand(ctx, sxs[1], 0) == lv1) ||
                                                         (MLIR_GetOpOperand(ctx, sxs[0], 0) == lv1 && MLIR_GetOpOperand(ctx, sxs[1], 0) == lv0));
                                        bool mul_match = ((MLIR_GetOpOperand(ctx, op_mul, 0) == sv0 && MLIR_GetOpOperand(ctx, op_mul, 1) == sv1) ||
                                                          (MLIR_GetOpOperand(ctx, op_mul, 0) == sv1 && MLIR_GetOpOperand(ctx, op_mul, 1) == sv0));
                                        if (baseA != MLIR_INVALID_HANDLE && baseB != MLIR_INVALID_HANDLE &&
                                            ld_match && sx_match && mul_match &&
                                            int_bits(ctx, lv0) == 16 && int_bits(ctx, lv1) == 16 &&
                                            int_bits(ctx, sv0) == 32 && int_bits(ctx, sv1) == 32 &&
                                            int_bits(ctx, mv) == 32 && int_bits(ctx, av) == 32) {
                                            MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op_add, 0);
                                            MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op_add, 1);
                                            MLIR_ValueHandle cand = (a0 == mv) ? a1 : (a1 == mv ? a0 : MLIR_INVALID_HANDLE);
                                            if (cand != MLIR_INVALID_HANDLE) {
                                                for (size_t ai = 0; ai < hna; ai++) {
                                                    if ((int)ai != iv_ai &&
                                                        MLIR_GetBlockArg(ctx, bk, ai) == cand &&
                                                        MLIR_GetOpSuccessorOperand(ctx, bterm, 0, ai) == av) {
                                                        accV = cand; acc_ai = (int)ai; pat = 3; break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    #undef CHECK_SSE2_GEP
                                    #undef CHECK_SSE2_INV

                                    if (pat > 0) {
                                        // Verify no header block arg (other than accV for pat==3) or body-defined value
                                        // escapes outside {b, body_bi}.
                                        bool escapes = false;
                                        for (size_t ob = 0; ob < nb && !escapes; ob++) {
                                            if (ob == b || (int)ob == body_bi) continue;
                                            MLIR_BlockHandle obk = MLIR_GetRegionBlock(ctx, reg, ob);
                                            size_t ono = MLIR_GetBlockNumOps(ctx, obk);
                                            for (size_t oi = 0; oi < ono && !escapes; oi++) {
                                                MLIR_OpHandle oop = MLIR_GetBlockOp(ctx, obk, oi);
                                                size_t onop = MLIR_GetOpNumOperands(ctx, oop);
                                                for (size_t k = 0; k < onop && !escapes; k++) {
                                                    MLIR_ValueHandle ov = MLIR_GetOpOperand(ctx, oop, k);
                                                    for (size_t ai = 0; ai < hna; ai++) {
                                                        if ((int)ai == acc_ai) continue;
                                                        if (MLIR_GetBlockArg(ctx, bk, ai) == ov) { escapes = true; break; }
                                                    }
                                                    if (!escapes) {
                                                        MLIR_OpHandle od = MLIR_GetValueDefiningOp(ctx, ov);
                                                        if (od != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, od) == body_blk)
                                                            escapes = true;
                                                    }
                                                }
                                                if (oi + 1 == ono && !escapes) {
                                                    size_t ons = MLIR_GetOpNumSuccessors(ctx, oop);
                                                    for (size_t si = 0; si < ons && !escapes; si++) {
                                                        size_t onso = MLIR_GetOpNumSuccessorOperands(ctx, oop, si);
                                                        for (size_t k = 0; k < onso && !escapes; k++) {
                                                            MLIR_ValueHandle ov = MLIR_GetOpSuccessorOperand(ctx, oop, si, k);
                                                            for (size_t ai = 0; ai < hna; ai++) {
                                                                if ((int)ai == acc_ai) continue;
                                                                if (MLIR_GetBlockArg(ctx, bk, ai) == ov) { escapes = true; break; }
                                                            }
                                                            if (!escapes) {
                                                                MLIR_OpHandle od = MLIR_GetValueDefiningOp(ctx, ov);
                                                                if (od != MLIR_INVALID_HANDLE && MLIR_GetOpParentBlock(ctx, od) == body_blk)
                                                                    escapes = true;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (!escapes) {
                                            // Compute RCX = N_rem (64-bit), RAX = iv (64-bit); if empty -> exit_bi.
                                            int w = (iv_ib > 32) ? 1 : 0;
                                            load_val_w(&F, limit, RCX, w);
                                            load_val_w(&F, iv, RAX, w);
                                            if (w == 0 && pred0 == 2 /*slt*/) {
                                                x64_emit1(&F, OP_TYPE_X64_MOVSX, (int64_t)RCX | ((int64_t)RCX << 4) | (32ll << 8));
                                                x64_emit1(&F, OP_TYPE_X64_MOVSX, (int64_t)RAX | ((int64_t)RAX << 4) | (32ll << 8));
                                            }
                                            alu_rr(&F, 0x39 /*cmp*/, RCX, RAX, 1);
                                            x64_emit1(&F, OP_TYPE_X64_JCC,
                                                      (int64_t)((pred0 == 6) ? CC_BE : CC_LE) | ((int64_t)exit_bi << 32));
                                            alu_rr(&F, 0x29 /*sub*/, RCX, RAX, 1);
                                            if (pat == 1) {
                                                // SSE2_I16_ADD: R11 = baseA + 2*iv, RCX = N_rem, EAX = valV
                                                int32_t baoff;
                                                if (alloca_slot(&F, baseA, &baoff)) lea_rbp(&F, R11, baoff);
                                                else                                load_val_w(&F, baseA, R11, 1);
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)R11 | ((int64_t)R11 << 4) | ((int64_t)RAX << 8) | (1ll << 12));
                                                load_val_w(&F, valV, RAX, 0);
                                                x64_emit0(&F, OP_TYPE_X64_SSE2_I16_ADD);
                                                x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)exit_bi);
                                                skip_blk[body_bi] = 1;
                                                emitted_jtab = true;
                                            } else if (pat == 2) {
                                                // SSE2_I16_MUL: guard val == (int16_t)val and non-overlap of [C, C+4N) & [A, A+2N).
                                                // If guard fails, fall back to original scalar body_bi (not skipped!).
                                                load_val_w(&F, valV, R11, 0);
                                                if (int_bits(ctx, valV) > 16) {
                                                    x64_emit1(&F, OP_TYPE_X64_MOVSX, (int64_t)RAX | ((int64_t)R11 << 4) | (16ll << 8));
                                                    alu_rr(&F, 0x39 /*cmp*/, RAX, R11, 0);
                                                    x64_emit1(&F, OP_TYPE_X64_JCC, (int64_t)CC_NE | ((int64_t)body_bi << 32));
                                                }
                                                movq_xmm_gpr(&F, 1, R11);
                                                // Reload iv into RAX (64-bit) to compute ptrs.
                                                load_val_w(&F, iv, RAX, w);
                                                if (w == 0 && pred0 == 2)
                                                    x64_emit1(&F, OP_TYPE_X64_MOVSX, (int64_t)RAX | ((int64_t)RAX << 4) | (32ll << 8));
                                                int32_t bcoff, baoff;
                                                if (alloca_slot(&F, baseC, &bcoff)) lea_rbp(&F, R11, bcoff);
                                                else                                load_val_w(&F, baseC, R11, 1);
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)R11 | ((int64_t)R11 << 4) | ((int64_t)RAX << 8) | (2ll << 12));
                                                // Save C ptr in XMM0, compute A ptr in RAX.
                                                movq_xmm_gpr(&F, 0, R11);
                                                if (alloca_slot(&F, baseA, &baoff)) lea_rbp(&F, R11, baoff);
                                                else                                load_val_w(&F, baseA, R11, 1);
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)RAX | ((int64_t)R11 << 4) | ((int64_t)RAX << 8) | (1ll << 12));
                                                movq_gpr_xmm(&F, R11, 0);
                                                // Overlap check: (uint64_t)(C - A + 4*N - 1) < 6*N - 1 => body_bi.
                                                // Save A in XMM2 before clobbering RAX.
                                                movq_xmm_gpr(&F, 2, RAX);
                                                alu_rr(&F, 0x29 /*sub*/, R11, RAX, 1);
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)((uint64_t)R11 | ((uint64_t)R11 << 4) | ((uint64_t)RCX << 8) | (2ull << 12) | ((uint64_t)(uint32_t)(-1) << 32)));
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)RAX | ((int64_t)RCX << 4) | ((int64_t)RCX << 8) | (1ll << 12));
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)((uint64_t)RAX | ((uint64_t)RAX << 4) | ((uint64_t)RAX << 8) | ((uint64_t)(uint32_t)(-1) << 32)));
                                                alu_rr(&F, 0x39 /*cmp*/, R11, RAX, 1);
                                                x64_emit1(&F, OP_TYPE_X64_JCC, (int64_t)CC_B | ((int64_t)body_bi << 32));
                                                movq_gpr_xmm(&F, R11, 0);
                                                movq_gpr_xmm(&F, RAX, 2);
                                                x64_emit0(&F, OP_TYPE_X64_SSE2_I16_MUL);
                                                x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)exit_bi);
                                                emitted_jtab = true;
                                            } else if (pat == 3) {
                                                // SSE2_I16_DOT: R11 = baseA + 2*iv, RAX = baseB + 2*iv, RCX = N_rem
                                                int32_t baoff, bboff;
                                                if (alloca_slot(&F, baseA, &baoff)) lea_rbp(&F, R11, baoff);
                                                else                                load_val_w(&F, baseA, R11, 1);
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)R11 | ((int64_t)R11 << 4) | ((int64_t)RAX << 8) | (1ll << 12));
                                                movq_xmm_gpr(&F, 0, R11);
                                                if (alloca_slot(&F, baseB, &bboff)) lea_rbp(&F, R11, bboff);
                                                else                                load_val_w(&F, baseB, R11, 1);
                                                x64_emit1(&F, OP_TYPE_X64_LEA_SIB,
                                                          (int64_t)RAX | ((int64_t)R11 << 4) | ((int64_t)RAX << 8) | (1ll << 12));
                                                movq_gpr_xmm(&F, R11, 0);
                                                x64_emit0(&F, OP_TYPE_X64_SSE2_I16_DOT);
                                                load_val_w(&F, accV, R11, 0);
                                                alu_rr(&F, 0x01 /*add*/, RAX, R11, 0);
                                                store_val_w(&F, accV, RAX, 0);
                                                x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)exit_bi);
                                                skip_blk[body_bi] = 1;
                                                emitted_jtab = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Dense switch jump-table detection:
            // Recognize a chain of single-predecessor `icmp eq(sw_val, c_i) -> cond_br`
            // blocks with 0 successor operands and >= 5 dense cases (span <= 512, density >= 50%).
            if (jbh_k && fused_icmp != MLIR_INVALID_HANDLE && !fused_invert &&
                MLIR_GetOpType(ctx, term) == OP_TYPE_LLVM_COND_BR &&
                MLIR_GetOpNumSuccessorOperands(ctx, term, 1) == 0) {
                MLIR_AttributeHandle pa0 = MLIR_GetOpAttr(ctx, fused_icmp, MLIR_KEY_PREDICATE);
                int64_t pred0 = pa0 ? MLIR_GetAttributeInteger(ctx, pa0) : -1;
                if (pred0 == 0) { // eq
                    MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, fused_icmp, 0);
                    MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, fused_icmp, 1);
                    MLIR_ValueHandle sw_val = MLIR_INVALID_HANDLE;
                    int64_t c0 = 0;
                    if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a1), &c0)) sw_val = a0;
                    else if (is_const(ctx, MLIR_GetValueDefiningOp(ctx, a0), &c0)) sw_val = a1;
                    int sw_ib = (sw_val != MLIR_INVALID_HANDLE) ? int_bits(ctx, sw_val) : 0;
                    if (sw_ib == 32 || sw_ib == 64) {
                        int64_t       case_vals[512];
                        int           case_tgts[512];
                        MLIR_OpHandle case_edge_op[512];
                        int           chain_blks[512];
                        size_t  n_cases = 0, n_chain = 0;
                        // Lookup true/false succ indices of head block
                        int t0 = -1, f0 = -1;
                        uintptr_t tk0 = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, 0);
                        size_t s = (tk0 * 1099511628211ull) & jbh_mask;
                        while (jbh_k[s]) { if (jbh_k[s] == tk0) { t0 = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                        uintptr_t fk0 = (uintptr_t)MLIR_GetOpSuccessor(ctx, term, 1);
                        s = (fk0 * 1099511628211ull) & jbh_mask;
                        while (jbh_k[s]) { if (jbh_k[s] == fk0) { f0 = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                        if (t0 >= 0 && f0 >= 0) {
                            case_vals[0] = c0; case_tgts[0] = t0;
                            case_edge_op[0] = (MLIR_GetOpNumSuccessorOperands(ctx, term, 0) > 0) ? term : MLIR_INVALID_HANDLE;
                            n_cases = 1;
                            int cur_bi = f0;
                            MLIR_OpHandle default_edge_op = MLIR_INVALID_HANDLE;
                            while (cur_bi >= 0 && (size_t)cur_bi != b && n_cases < 512 &&
                                   pred_cnt[cur_bi] == 1 && !skip_blk[cur_bi]) {
                                // Prevent cycles in chain
                                bool seen_c = false;
                                for (size_t q = 0; q < n_chain; q++) if (chain_blks[q] == cur_bi) { seen_c = true; break; }
                                if (seen_c) break;
                                MLIR_BlockHandle cbk = MLIR_GetRegionBlock(ctx, reg, (size_t)cur_bi);
                                if (MLIR_GetBlockNumArgs(ctx, cbk) != 0) break;
                                size_t cno = MLIR_GetBlockNumOps(ctx, cbk);
                                if (cno < 2) break;
                                MLIR_OpHandle cterm = MLIR_GetBlockOp(ctx, cbk, cno - 1);
                                if (MLIR_GetOpType(ctx, cterm) != OP_TYPE_LLVM_COND_BR) break;
                                bool has_false_edge = MLIR_GetOpNumSuccessorOperands(ctx, cterm, 1) > 0;
                                MLIR_ValueHandle ccond = MLIR_GetOpOperand(ctx, cterm, 0);
                                MLIR_OpHandle cicmp = MLIR_INVALID_HANDLE;
                                bool ok_blk = true;
                                for (size_t oi = 0; oi + 1 < cno; oi++) {
                                    MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, cbk, oi);
                                    if (x64_op_rematerialized(ctx, cop)) continue;
                                    if (cicmp == MLIR_INVALID_HANDLE &&
                                        MLIR_GetOpType(ctx, cop) == OP_TYPE_LLVM_ICMP &&
                                        MLIR_GetOpResult(ctx, cop, 0) == ccond &&
                                        x64_val_dead_after_term(&F, ccond)) {
                                        cicmp = cop;
                                    } else {
                                        ok_blk = false;
                                        break;
                                    }
                                }
                                if (!ok_blk || cicmp == MLIR_INVALID_HANDLE) break;
                                MLIR_AttributeHandle cpa = MLIR_GetOpAttr(ctx, cicmp, MLIR_KEY_PREDICATE);
                                if (!cpa || MLIR_GetAttributeInteger(ctx, cpa) != 0) break;
                                MLIR_ValueHandle ca0 = MLIR_GetOpOperand(ctx, cicmp, 0);
                                MLIR_ValueHandle ca1 = MLIR_GetOpOperand(ctx, cicmp, 1);
                                int64_t cv = 0;
                                if (ca0 == sw_val && is_const(ctx, MLIR_GetValueDefiningOp(ctx, ca1), &cv)) {}
                                else if (ca1 == sw_val && is_const(ctx, MLIR_GetValueDefiningOp(ctx, ca0), &cv)) {}
                                else break;
                                int ct = -1, cf = -1;
                                uintptr_t ctk = (uintptr_t)MLIR_GetOpSuccessor(ctx, cterm, 0);
                                s = (ctk * 1099511628211ull) & jbh_mask;
                                while (jbh_k[s]) { if (jbh_k[s] == ctk) { ct = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                                uintptr_t cfk = (uintptr_t)MLIR_GetOpSuccessor(ctx, cterm, 1);
                                s = (cfk * 1099511628211ull) & jbh_mask;
                                while (jbh_k[s]) { if (jbh_k[s] == cfk) { cf = jbh_v[s]; break; } s = (s + 1) & jbh_mask; }
                                if (ct < 0 || cf < 0) break;
                                chain_blks[n_chain++] = cur_bi;
                                case_vals[n_cases] = cv;
                                case_tgts[n_cases] = ct;
                                case_edge_op[n_cases] = (MLIR_GetOpNumSuccessorOperands(ctx, cterm, 0) > 0) ? cterm : MLIR_INVALID_HANDLE;
                                n_cases++;
                                cur_bi = cf;
                                if (has_false_edge) { default_edge_op = cterm; break; }
                            }
                            if (n_cases >= 5 && cur_bi >= 0) {
                                int64_t min_c = case_vals[0], max_c = case_vals[0];
                                for (size_t ci = 1; ci < n_cases; ci++) {
                                    if (case_vals[ci] < min_c) min_c = case_vals[ci];
                                    if (case_vals[ci] > max_c) max_c = case_vals[ci];
                                }
                                uint64_t span64 = (uint64_t)max_c - (uint64_t)min_c + 1u;
                                if (span64 >= 5 && span64 <= 512 &&
                                    ((uint64_t)n_cases * 2u >= span64 ||
                                     (span64 <= 32 && n_cases >= 8 && (uint64_t)n_cases * 3u >= span64))) {
                                    // Ensure all chain blocks are > b (not already emitted!).
                                    bool all_after = true;
                                    for (size_t q = 0; q < n_chain; q++)
                                        if ((size_t)chain_blks[q] <= b) { all_after = false; break; }
                                    if (all_after) {
                                        for (size_t q = 0; q < n_chain; q++)
                                            skip_blk[chain_blks[q]] = 1;
                                        if (F.n_jtabs == F.c_jtabs) {
                                            size_t nc = F.c_jtabs ? F.c_jtabs * 2 : 4;
                                            F.jtabs = (X64JTab *)realloc(F.jtabs, nc * sizeof(X64JTab));
                                            F.c_jtabs = nc;
                                        }
                                        size_t jid = F.n_jtabs++;
                                        X64JTab *jt = &F.jtabs[jid];
                                        jt->lea_disp_off = 0;
                                        jt->span = (uint32_t)span64;
                                        jt->targets = (int *)malloc(span64 * sizeof(int));
                                        uint8_t *filled = (uint8_t *)calloc(span64, 1);
                                        int case_tramp[512];
                                        int def_tramp = (default_edge_op != MLIR_INVALID_HANDLE) ? F.x64_next_label++ : cur_bi;
                                        for (uint32_t k = 0; k < jt->span; k++) jt->targets[k] = def_tramp;
                                        for (size_t ci = 0; ci < n_cases; ci++) {
                                            case_tramp[ci] = -1;
                                            uint32_t idx = (uint32_t)((uint64_t)case_vals[ci] - (uint64_t)min_c);
                                            if (!filled[idx]) {
                                                if (case_edge_op[ci] != MLIR_INVALID_HANDLE) {
                                                    int tr = F.x64_next_label++;
                                                    case_tramp[ci] = tr;
                                                    jt->targets[idx] = tr;
                                                } else {
                                                    jt->targets[idx] = case_tgts[ci];
                                                }
                                                filled[idx] = 1;
                                            }
                                        }
                                        free(filled);
                                        int w = (sw_ib > 32) ? 1 : 0;
                                        load_val_w(&F, sw_val, RAX, w);
                                        if (min_c != 0) {
                                            if (w == 0) {
                                                alu_ri(&F, 5 /*sub*/, RAX, (int32_t)min_c, 0);
                                            } else if (min_c >= INT32_MIN && min_c <= INT32_MAX) {
                                                alu_ri(&F, 5 /*sub*/, RAX, (int32_t)min_c, 1);
                                            } else {
                                                mov_ri(&F, RCX, min_c, 1);
                                                alu_rr(&F, 0x29 /*sub*/, RAX, RCX, 1);
                                            }
                                        }
                                        alu_ri(&F, 7 /*cmp*/, RAX, (int32_t)(jt->span - 1), w);
                                        x64_emit1(&F, OP_TYPE_X64_JCC, (int64_t)CC_A | ((int64_t)def_tramp << 32));
                                        x64_emit1(&F, OP_TYPE_X64_JTAB_DISPATCH, (int64_t)jid);
                                        if (default_edge_op != MLIR_INVALID_HANDLE) {
                                            x64_emit1(&F, OP_TYPE_X64_LABEL, (int64_t)def_tramp);
                                            emit_edge(&F, default_edge_op, 1, MLIR_GetOpSuccessor(ctx, default_edge_op, 1));
                                            x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)cur_bi);
                                        }
                                        for (size_t ci = 0; ci < n_cases; ci++) {
                                            if (case_tramp[ci] >= 0) {
                                                x64_emit1(&F, OP_TYPE_X64_LABEL, (int64_t)case_tramp[ci]);
                                                emit_edge(&F, case_edge_op[ci], 0, MLIR_GetOpSuccessor(ctx, case_edge_op[ci], 0));
                                                x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)case_tgts[ci]);
                                            }
                                        }
                                        emitted_jtab = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!emitted_jtab) {
                if (fused_icmp != MLIR_INVALID_HANDLE)
                    emit_fused_cond_br(&F, reg, term, next_bk, fused_icmp, fused_invert);
                else
                    lower_term(&F, reg, term, next_bk);
            }
        }
    }
    free(jbh_k); free(jbh_v); free(pred_cnt); free(skip_blk); free(blk_order);

    if (early_ret_lbl >= 0) {
        x64_emit1(&F, OP_TYPE_X64_LABEL, (int64_t)early_ret_lbl);
        if (early_ret_has_val) {
            if (early_ret_arg_reg >= 0) mov_rr(&F, RAX, (uint8_t)early_ret_arg_reg, early_ret_w);
            else                        mov_ri(&F, RAX, early_ret_imm, early_ret_w);
        }
        x64_emit0(&F, OP_TYPE_X64_RET);
    }

    for (size_t cp = 0; cp < F.n_cold_pads; cp++) {
        x64_emit1(&F, OP_TYPE_X64_LABEL, (int64_t)F.cold_pads[cp].pad_lbl);
        emit_edge(&F, F.cold_pads[cp].term_op, F.cold_pads[cp].succ_idx, F.cold_pads[cp].tgt_blk);
        x64_emit1(&F, OP_TYPE_X64_JMP, (int64_t)F.cold_pads[cp].tgt_lbl);
    }

    // --- x64.* MLIR dialect peephole optimization pass (-O1/-O2) ---
    if (F.ok && g_x64_opt_level >= 1) {
        g_x64_spill_end = used_global ? (nslots * 8) : 0;
        x64_optimize_block(ctx, &F, x64_blk);
        x64_shrink_wrap(ctx, &F, x64_blk);
        // Zero-frame leaf cleanup: strip unused `sub/add rsp` in 0-call, 0-cs leaves.
        if ((F.use_rsp_frame || F.omit_fp) && F.n_cs == 0 && (F.frame > 0 || F.fp_pad)) {
            size_t n_ops = MLIR_GetBlockNumOps(ctx, x64_blk);
            bool uses_frame = false;
            for (size_t i = 0; i < n_ops; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, x64_blk, i);
                MLIR_OpType t = MLIR_GetOpType(ctx, op);
                if (t == OP_TYPE_X64_NOP || t == OP_TYPE_X64_SUB_RSP || t == OP_TYPE_X64_ADD_RSP)
                    continue;
                if (t == OP_TYPE_X64_CALL_SYM || t == OP_TYPE_X64_CALL_REG ||
                    t == OP_TYPE_X64_LOAD_RBP || t == OP_TYPE_X64_STORE_RBP ||
                    t == OP_TYPE_X64_LOAD_RBP_SIZED || t == OP_TYPE_X64_STORE_RBP_SIZED ||
                    t == OP_TYPE_X64_LOAD_RBP_XMM || t == OP_TYPE_X64_STORE_RBP_XMM ||
                    t == OP_TYPE_X64_ALU_RM_RBP || t == OP_TYPE_X64_ADD_RBP_IMM ||
                    t == OP_TYPE_X64_LEA_RBP || t == OP_TYPE_X64_PUSH_R ||
                    t == OP_TYPE_X64_POP_R || t == OP_TYPE_X64_LEAVE ||
                    t == OP_TYPE_X64_REP_MOVSB || t == OP_TYPE_X64_REP_STOSB ||
                    t == OP_TYPE_X64_REPE_CMPSB || t == OP_TYPE_X64_REPNE_SCASB) {
                    uses_frame = true; break;
                }
                uint16_t rr = 0, ww = 0;
                if (x64_op_regs(ctx, op, &rr, &ww) && ((rr | ww) & (1u << RSP))) {
                    uses_frame = true; break;
                }
            }
            if (!uses_frame) {
                for (size_t i = 0; i < n_ops; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, x64_blk, i);
                    MLIR_OpType t = MLIR_GetOpType(ctx, op);
                    if (t == OP_TYPE_X64_SUB_RSP || t == OP_TYPE_X64_ADD_RSP)
                        MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_X64_NOP, 0);
                }
                F.frame = 0;
                F.fp_pad = false;
            }
        }
    }

    // --- encode x64.* MLIR block to x86_64 machine bytes (unless retaining IR) ---
    if (retain_blk == MLIR_INVALID_HANDLE) {
        if (F.ok) x64_encode_block(&F, x64_blk, (size_t)F.x64_next_label);
        MLIR_ResetBlockToCheckpoint(ctx, x64_blk, x64_op_cp);
    }

    if (!F.ok) g_x64_ok = false;
    g_x64_ok = g_x64_ok && F.ok;

    for (size_t j = 0; j < F.n_jtabs; j++) free(F.jtabs[j].targets);
    free(F.jtabs);
    free(F.cold_pads);
    vmap_free(&F.slots);
    if (g_x64_times) g_x64_times->isel_encode_ns += x64_clock() - t_isel;
}

static void emit_func_into(MLIR_Context *ctx, MLIR_OpHandle fn, ObjFunc *f, SymSet *refs) {
    emit_func_to_x64(ctx, fn, f, refs, MLIR_INVALID_HANDLE);
}

static void emit_func(MLIR_Context *ctx, MLIR_OpHandle fn, ObjModule *m, SymSet *refs) {
    string name = attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
    char *nm = (char *)malloc(name.size + 1);
    memcpy(nm, name.str, name.size); nm[name.size] = 0;
    bool exported = str_eqz(name, "main");
    ObjFunc *f = obj_add_func(m, nm, exported);
    emit_func_into(ctx, fn, f, refs);
}

// ---------------------------------------------------------------------------
// Globals, synth start + syscall thunks, reachability, entry point.
// ---------------------------------------------------------------------------

// Wasm global names — must match mlir_wasmssa_to_llvm.c / aarch64 synth_start.
#define X64_WASM_LINMEM_BASE  "__wasm_linmem_base"
#define X64_WASM_LINMEM       "__wasm_linmem"
#define X64_WASM_ARGC         "__wasm_argc"
#define X64_WASM_ARGV         "__wasm_argv"

typedef struct { uint32_t slot_off; uint32_t target_off; string fn_target; } X64PtrReloc;
typedef struct { uint32_t slot_off; string target; int64_t addend; } PendingPtrReloc;

static bool serialize_global_value_attr(MLIR_Context *ctx, MLIR_AttributeHandle va, string name,
                                        Buf *data, uint32_t off, size_t sz) {
    MLIR_AttrKind vk = MLIR_GetAttributeKind(ctx, va);
    if (vk == MLIR_ATTR_KIND_STRING) {
        string s = MLIR_GetAttributeString(ctx, va);
        if (s.size > sz) s.size = sz;
        memcpy(data->data + off, s.str, s.size);
    } else if (vk == MLIR_ATTR_KIND_INTEGER || vk == MLIR_ATTR_KIND_BOOL) {
        uint64_t v = (uint64_t)MLIR_GetAttributeInteger(ctx, va);
        for (size_t b = 0; b < sz; b++)
            data->data[off + b] = (uint8_t)(b < 8 ? (v >> (8 * b)) : 0);
    } else if (vk == MLIR_ATTR_KIND_FLOAT) {
        double d = MLIR_GetAttributeFloat(ctx, va);
        uint64_t bits = 0;
        if (sz == 4) { float f = (float)d; uint32_t b32; memcpy(&b32, &f, 4); bits = b32; }
        else         { memcpy(&bits, &d, 8); }
        for (size_t b = 0; b < sz; b++)
            data->data[off + b] = (uint8_t)(bits >> (8 * b));
    } else {
        fprintf(stderr, "x64: unsupported global initializer kind for '%.*s'\n",
                (int)name.size, name.str);
        g_x64_ok = false;
        return false;
    }
    return true;
}

static bool parse_trivial_ptr_global_init(MLIR_Context *ctx, MLIR_OpHandle op, string name, uint32_t off,
                                          size_t sz, PendingPtrReloc **pend,
                                          size_t *pend_cap, size_t *n_pend) {
    if (MLIR_GetOpNumRegions(ctx, op) == 0 ||
        MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, op, 0)) == 0)
        return true;

    MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, MLIR_GetOpRegion(ctx, op, 0), 0);
    size_t nb = MLIR_GetBlockNumOps(ctx, blk);
    string target = (string){0};
    int64_t addend = 0;
    bool only_trivial = true;

    for (size_t bi = 0; bi < nb; bi++) {
        MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, blk, bi);
        MLIR_OpType bty = MLIR_GetOpType(ctx, bop);
        if (bty == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
            MLIR_AttributeHandle ga =
                MLIR_GetOpAttr(ctx, bop, MLIR_KEY_GLOBAL_NAME);
            if (ga == MLIR_INVALID_HANDLE)
                ga = MLIR_GetOpAttr(ctx, bop, MLIR_KEY_VALUE);
            if (ga == MLIR_INVALID_HANDLE) {
                fprintf(stderr, "x64: addressof global missing name in '%.*s'\n",
                        (int)name.size, name.str);
                g_x64_ok = false;
                return false;
            }
            target = strip_at(MLIR_GetAttributeString(ctx, ga));
        } else if (bty == OP_TYPE_LLVM_GEP) {
            MLIR_AttributeHandle ia = MLIR_GetOpAttr(ctx, bop, MLIR_KEY_RAW_CONSTANT_INDICES);
            if (ia != MLIR_INVALID_HANDLE) {
                int64_t idx[4];
                size_t ni = llvm_position_indices(ctx, ia, idx, 4);
                if (ni == 1) addend += idx[0];
                else only_trivial = false;
            } else {
                only_trivial = false;
            }
        } else if (bty != OP_TYPE_LLVM_MLIR_ZERO &&
                   bty != OP_TYPE_LLVM_MLIR_UNDEF &&
                   bty != OP_TYPE_LLVM_RETURN) {
            only_trivial = false;
        }
    }

    if (!target.size) {
        if (!only_trivial) {
            fprintf(stderr, "x64: unsupported global initializer for '%.*s'\n",
                    (int)name.size, name.str);
            g_x64_ok = false;
            return false;
        }
        return true;
    }
    if (sz < 8) {
        fprintf(stderr, "x64: pointer global '%.*s' is too small\n",
                (int)name.size, name.str);
        g_x64_ok = false;
        return false;
    }
    if (*n_pend == *pend_cap) {
        *pend_cap = *pend_cap ? *pend_cap * 2 : 4;
        *pend = (PendingPtrReloc *)realloc(*pend, *pend_cap * sizeof(**pend));
    }
    (*pend)[*n_pend].slot_off = off;
    (*pend)[*n_pend].target = target;
    (*pend)[*n_pend].addend = addend;
    (*n_pend)++;
    return true;
}

static bool x64_module_has_func_str(MLIR_Context *ctx, MLIR_BlockHandle mb, string name);

static void resolve_pending_ptr_globals(MLIR_Context *ctx, MLIR_BlockHandle mb,
                                        GMap *gm, PendingPtrReloc *pend, size_t n_pend,
                                        X64PtrReloc **relocs_out, size_t *n_relocs_out) {
    *relocs_out = NULL;
    *n_relocs_out = 0;
    if (!n_pend || !g_x64_ok) return;

    X64PtrReloc *relocs = (X64PtrReloc *)calloc(n_pend, sizeof(X64PtrReloc));
    for (size_t k = 0; k < n_pend; k++) {
        uint32_t base_off = 0;
        if (gmap_get(gm, pend[k].target, &base_off)) {
            relocs[k].target_off = (uint32_t)((int64_t)base_off + pend[k].addend);
            relocs[k].slot_off = pend[k].slot_off;
        } else if (pend[k].addend == 0 && x64_module_has_func_str(ctx, mb, pend[k].target)) {
            relocs[k].fn_target = pend[k].target;
            relocs[k].slot_off = pend[k].slot_off;
        } else {
            fprintf(stderr, "x64: pointer global target '%.*s' not found\n",
                    (int)pend[k].target.size, pend[k].target.str);
            g_x64_ok = false;
            break;
        }
    }
    if (g_x64_ok) {
        *relocs_out = relocs;
        *n_relocs_out = n_pend;
    } else {
        free(relocs);
    }
}

// True if `op` is llvm.mlir.global (in-tree or upstream GlobalOp form).
static bool x64_is_global_op(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_MLIR_GLOBAL) return true;
    return MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_MLIR_GLOBAL;
}

// Bare global name from sym_name (upstream stores `@foo`; strip the `@`).
static string x64_global_sym_name(MLIR_Context *ctx, MLIR_OpHandle op) {
    return strip_at(attr_str(ctx, op, MLIR_KEY_SYM_NAME));
}

// True if `op` is llvm.func (in-tree or upstream FuncOp form).
static bool x64_is_func_op(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_FUNC) return true;
    return MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_FUNC;
}

// True if the module has a function named `name` (defined when require_body).
static bool x64_module_has_func_str(MLIR_Context *ctx, MLIR_BlockHandle mb, string name) {
    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (!x64_is_func_op(ctx, op)) continue;
        if (str_eq(strip_at(attr_str(ctx, op, MLIR_KEY_SYM_NAME)), name)) return true;
    }
    return false;
}

static bool x64_module_has_func(MLIR_Context *ctx, MLIR_BlockHandle mb, const char *name, bool require_body) {
    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (!x64_is_func_op(ctx, op)) continue;
        if (!str_eqz(attr_str(ctx, op, MLIR_KEY_SYM_NAME), name)) continue;
        if (!require_body) return true;
        if (MLIR_GetOpNumRegions(ctx, op) == 0) return false;
        return MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, op, 0)) > 0;
    }
    return false;
}

// True if the module declares a global named `gn`.
static bool x64_module_has_global_sym(MLIR_Context *ctx, MLIR_BlockHandle mb, string gn) {
    if (!gn.size) return false;
    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (!x64_is_global_op(ctx, op)) continue;
        if (str_eq(x64_global_sym_name(ctx, op), gn)) return true;
    }
    return false;
}

typedef struct {
    uint32_t base_off;
    PendingPtrReloc **pend;
    size_t *pend_cap;
    size_t *n_pend;
} X64RelocCtx;

static void x64_on_global_reloc(void *ud, unsigned rel_off, string target) {
    X64RelocCtx *rc = (X64RelocCtx *)ud;
    if (*rc->n_pend == *rc->pend_cap) {
        *rc->pend_cap = *rc->pend_cap ? *rc->pend_cap * 2 : 4;
        *rc->pend = (PendingPtrReloc *)realloc(*rc->pend, *rc->pend_cap * sizeof(**rc->pend));
    }
    (*rc->pend)[*rc->n_pend].slot_off = rc->base_off + rel_off;
    (*rc->pend)[*rc->n_pend].target = target;
    (*rc->pend)[*rc->n_pend].addend = 0;
    (*rc->n_pend)++;
}

// Allocate one global in .data, serialize its initializer, and register it in gm.
static void x64_register_global_op(MLIR_Context *ctx, MLIR_OpHandle op, GMap *gm, Buf *data,
                                   PendingPtrReloc **pend, size_t *pend_cap, size_t *n_pend) {
    string name = x64_global_sym_name(ctx, op);
    if (!name.size) {
        fprintf(stderr, "x64: llvm.mlir.global missing sym_name\n");
        g_x64_ok = false;
        return;
    }
    uint32_t dummy;
    if (gmap_get(gm, name, &dummy)) return;

    MLIR_AttributeHandle gt = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_TYPE);
    MLIR_TypeHandle t = gt ? MLIR_GetAttributeTypeValue(ctx, gt) : MLIR_INVALID_HANDLE;
    size_t sz = t != MLIR_INVALID_HANDLE ? x64_type_size(ctx, t) : 0;
    // An empty struct (GNU C) still gets one byte, as an object of its own.
    if (sz == 0 && t != MLIR_INVALID_HANDLE && llvm_type_is_empty(ctx, t, 8)) sz = 1;
    uint32_t off = x64_data_begin_global(data, sz);

    MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
    if (va) serialize_global_value_attr(ctx, va, name, data, off, sz);
    else {
        size_t save_pend = *n_pend;
        X64RelocCtx rc = { off, pend, pend_cap, n_pend };
        if (t == MLIR_INVALID_HANDLE ||
            !llvm_global_init_bytes_relocs(ctx, op, t, 8, data->data + off, (unsigned)sz,
                                           x64_on_global_reloc, &rc)) {
            *n_pend = save_pend;
            parse_trivial_ptr_global_init(ctx, op, name, off, sz, pend, pend_cap, n_pend);
        }
    }

    x64_data_finish_global(gm, data, name, off, sz);
}

// Reserve a zero-filled wasm scalar slot in .data if not already in gm.
static void x64_ensure_wasm_scalar(GMap *gm, Buf *data, const char *name, size_t sz) {
    uint32_t dummy;
    if (gmap_get_cstr(gm, name, &dummy, NULL)) return;
    x64_data_alloc_global(gm, data, str_from_cstr_view((char *)name), sz);
}

// Ensure __wasm_linmem_base / __wasm_argc / __wasm_argv slots exist in .data.
static void x64_ensure_wasm_scalars(GMap *gm, Buf *data) {
    x64_ensure_wasm_scalar(gm, data, X64_WASM_LINMEM_BASE, 8);
    x64_ensure_wasm_scalar(gm, data, X64_WASM_ARGC, 4);
    x64_ensure_wasm_scalar(gm, data, X64_WASM_ARGV, 8);
}

// True if an `llvm.mlir.global` is purely zero-initialized (no `value` attr,
// and either no initializer region or a trivial `{ llvm.mlir.zero; llvm.return }`
// region), so it can live in `.bss` (p_memsz > p_filesz).
static bool x64_global_is_zero_bss(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE) != MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpNumRegions(ctx, op) == 0) return true;
    MLIR_RegionHandle r = MLIR_GetOpRegion(ctx, op, 0);
    size_t nb = MLIR_GetRegionNumBlocks(ctx, r);
    if (nb == 0) return true;
    if (nb != 1) return false;
    MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, r, 0);
    size_t no = MLIR_GetBlockNumOps(ctx, bk);
    if (no == 0) return true;
    if (no == 2 &&
        MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, bk, 0)) == OP_TYPE_LLVM_MLIR_ZERO &&
        MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, bk, 1)) == OP_TYPE_LLVM_RETURN)
        return true;
    return false;
}

// Lay out .data (+ optional .bss tail when `bss_len_out != NULL`):
// initialized globals first in `data`, then zero-initialized globals in `.bss`
// without allocating/zeroing/writing their bytes.
static void x64_init_data_section(MLIR_Context *ctx, MLIR_BlockHandle mb, GMap *gm,
                                  Buf *data, size_t *bss_len_out, bool wasm_lifted,
                                  X64PtrReloc **relocs_out, size_t *n_relocs_out) {
    *relocs_out = NULL;
    *n_relocs_out = 0;
    if (bss_len_out) *bss_len_out = 0;
    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    size_t pend_cap = 0, n_pend = 0;
    PendingPtrReloc *pend = NULL;

    MLIR_OpHandle bss_stk[128];
    MLIR_OpHandle *bss_ops = bss_stk;
    size_t n_bss = 0, c_bss = 128;

    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (!x64_is_global_op(ctx, op)) continue;
        if (bss_len_out && !wasm_lifted && x64_global_is_zero_bss(ctx, op)) {
            if (n_bss == c_bss) {
                size_t nc = c_bss * 2;
                MLIR_OpHandle *nb = (MLIR_OpHandle *)malloc(nc * sizeof(MLIR_OpHandle));
                memcpy(nb, bss_ops, n_bss * sizeof(MLIR_OpHandle));
                if (bss_ops != bss_stk) free(bss_ops);
                bss_ops = nb;
                c_bss = nc;
            }
            bss_ops[n_bss++] = op;
            continue;
        }
        x64_register_global_op(ctx, op, gm, data, &pend, &pend_cap, &n_pend);
    }
    if (wasm_lifted)
        x64_ensure_wasm_scalars(gm, data);

    if (bss_len_out && n_bss > 0) {
        size_t base = data->len;
        size_t cur = base;
        for (size_t i = 0; i < n_bss; i++) {
            MLIR_OpHandle op = bss_ops[i];
            string name = x64_global_sym_name(ctx, op);
            if (!name.size) continue;
            uint32_t dummy;
            if (gmap_get(gm, name, &dummy)) continue;
            MLIR_AttributeHandle gt = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_TYPE);
            MLIR_TypeHandle t = gt ? MLIR_GetAttributeTypeValue(ctx, gt) : MLIR_INVALID_HANDLE;
            size_t sz = t != MLIR_INVALID_HANDLE ? x64_type_size(ctx, t) : 0;
            if (sz == 0 && t != MLIR_INVALID_HANDLE && llvm_type_is_empty(ctx, t, 8)) sz = 1;
            cur = (cur + 7u) & ~(size_t)7u;
            gmap_put(gm, name, (uint32_t)cur, (uint32_t)sz);
            cur += sz;
        }
        *bss_len_out = cur - base;
    }
    if (bss_ops != bss_stk) free(bss_ops);

    resolve_pending_ptr_globals(ctx, mb, gm, pend, n_pend, relocs_out, n_relocs_out);
    free(pend);
}

// Zero-fill a wasm data global when DCE dropped the IR op but addressof remains.
static bool x64_synth_wasm_global(FnCtx *F, string gn, uint32_t *out_off) {
    if (!F->wasm_lifted || !x64_is_wasm_data_sym(gn) || !F->data_buf) return false;
    size_t sz = 4;
    if (gn.size == 18 && memcmp(gn.str, "__wasm_linmem_base", 18) == 0) sz = 8;
    else if (gn.size == 11 && memcmp(gn.str, "__wasm_argv", 11) == 0) sz = 8;
    *out_off = x64_data_alloc_global(F->gm, F->data_buf, gn, sz);
    return true;
}

// Late-register a module global into the data blob (used when collect missed it).
static bool x64_ensure_global_in_gmap(FnCtx *F, string gn, uint32_t *out_off) {
    if (gmap_get(F->gm, gn, out_off)) return true;
    if (F->module_mb == MLIR_INVALID_HANDLE || !F->data_buf) return false;
    size_t no = MLIR_GetBlockNumOps(F->ctx, F->module_mb);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(F->ctx, F->module_mb, i);
        if (!x64_is_global_op(F->ctx, op)) continue;
        if (!str_eq(x64_global_sym_name(F->ctx, op), gn)) continue;
        size_t pend_cap = 0, n_pend = 0;
        PendingPtrReloc *pend = NULL;
        x64_register_global_op(F->ctx, op, F->gm, F->data_buf,
                               &pend, &pend_cap, &n_pend);
        if (n_pend > 0) {
            fprintf(stderr,
                    "x64: late global '%.*s' needs runtime init (re-run x64_init_data_section)\n",
                    (int)gn.size, gn.str);
            g_x64_ok = false;
        }
        free(pend);
        return gmap_get(F->gm, gn, out_off);
    }
    return x64_synth_wasm_global(F, gn, out_off);
}

// Pick the ELF user entry symbol. A native module always enters at `main`
// (the C entry point; any other function, including one that happens to be
// called app_main, is ordinary user code). Only a module lifted from wasm uses
// the corec entry points: app_main (skipping the wasm crt0, whose job the
// synthesised _start does natively), else the lifted wasm entry.
static bool x64_resolve_entry(MLIR_Context *ctx, MLIR_BlockHandle mb, bool wasm_lifted, char **out_cstr) {
    static const char *lifted_order[] = { "app_main", "main", "wasi_start" };
    static const char *native_order[] = { "main" };
    const char **order = wasm_lifted ? lifted_order : native_order;
    size_t n = wasm_lifted ? sizeof(lifted_order)/sizeof(lifted_order[0])
                           : sizeof(native_order)/sizeof(native_order[0]);
    for (size_t i = 0; i < n; i++) {
        if (x64_module_has_func(ctx, mb, order[i], false)) {
            *out_cstr = heapdup_cstr(order[i]);
            return true;
        }
    }
    return false;
}

// Synthesize _start: wasm linmem/argc setup, ptr inits, init+main, exit syscall.
static void synth_start(ObjModule *m, GMap *gm, Buf *data,
                        X64PtrReloc *relocs, size_t n_relocs,
                        bool wasm_lifted, const char *entry_sym) {
    ObjFunc *f = obj_add_func(m, heapdup_cstr("_start"), true);
    FnCtx F; memset(&F,0,sizeof(F)); F.f = f; F.ok = true;

    uint32_t argc_off = 0, argv_off = 0, linmem_base_off = 0;
    uint32_t template_off = 0, template_size = 0;
    // The __wasm_* slots are lifter-owned only in a lifted module; a native
    // program may use those names for its own globals.
    bool has_argc = wasm_lifted &&
                    gmap_get_cstr(gm, X64_WASM_ARGC, &argc_off, NULL) &&
                    gmap_get_cstr(gm, X64_WASM_ARGV, &argv_off, NULL);
    bool has_linmem_base = wasm_lifted &&
        gmap_get_cstr(gm, X64_WASM_LINMEM_BASE, &linmem_base_off, NULL);
    bool has_template = wasm_lifted &&
        gmap_get_cstr(gm, X64_WASM_LINMEM, &template_off, &template_size);

    if (has_argc) {
        rex(&F, 0, RAX, 0, RSP); eb(&F, 0x8B); modrm(&F, 0, RAX, RSP); eb(&F, 0x24);
        lea_rip_data(&F, RCX, argc_off);
        store_mem(&F, RCX, RAX, 4);
        rex(&F, 1, RSI, 0, RSP); eb(&F, 0x8D); modrm(&F, 1, RSI, RSP);
        eb(&F, 0x24); eb(&F, 0x08);
        lea_rip_data(&F, RCX, argv_off);
        store_mem(&F, RCX, RSI, 8);
    }

    if (has_linmem_base) {
        // Diagnostic for a failed reservation, kept in .data. The name cannot
        // collide with a C identifier.
        const char *oom_msg =
            "tinyc runtime: cannot reserve 4 GiB of address space for the wasm "
            "linear memory (mmap failed; check `ulimit -v` / overcommit limits)\n";
        size_t oom_len = strlen(oom_msg);
        uint32_t oom_off = x64_data_begin_global(data, oom_len);
        memcpy(data->data + oom_off, oom_msg, oom_len);
        x64_data_finish_global(gm, data, str_from_cstr_view((char *)".x64.linmem_oom_msg"),
                               oom_off, oom_len);

        // rax = mmap(NULL, 4 GiB, PROT_READ|PROT_WRITE,
        //            MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE, -1, 0)
        // MAP_NORESERVE: this is an address-space reservation; pages are only
        // committed when the program touches them.
        mov_ri(&F, RDI, 0, 1);
        mov_ri(&F, RSI, (int64_t)X64_WASM_LINMEM_RESERVE, 1);
        mov_ri(&F, RDX, X64_PROT_READ_WRITE, 1);
        mov_ri(&F, R10, X64_MAP_LINMEM_FLAGS, 1);
        mov_ri(&F, R8, -1, 1);
        mov_ri(&F, R9, 0, 1);
        mov_ri(&F, RAX, NR_MMAP, 0);
        eb(&F, 0x0F); eb(&F, 0x05);                                 // syscall
        // A raw syscall reports failure as -errno, i.e. an unsigned value in
        // (-4096, -1]. Without this check the template copy below would
        // `rep movsb` into that bogus address and die with a bare SIGSEGV.
        eb(&F, 0x48); eb(&F, 0x3D); e32(&F, 0xFFFFF000u);           // cmp rax, -4096
        eb(&F, 0x76); uint32_t ok_rel8 = here(&F); eb(&F, 0);       // jbe .mapped
        mov_ri(&F, RDI, 2, 0);                                      //   write(2, msg, len)
        lea_rip_data(&F, RSI, oom_off);
        mov_ri(&F, RDX, (int64_t)oom_len, 0);
        mov_ri(&F, RAX, NR_WRITE, 0);
        eb(&F, 0x0F); eb(&F, 0x05);
        mov_ri(&F, RDI, 1, 0);                                      //   exit(1)
        mov_ri(&F, RAX, NR_EXIT, 0);
        eb(&F, 0x0F); eb(&F, 0x05);
        f->code.data[ok_rel8] = (uint8_t)(here(&F) - (ok_rel8 + 1)); // .mapped:
        mov_rr(&F, RBX, RAX, 1);
        lea_rip_data(&F, RCX, linmem_base_off);
        store_mem(&F, RCX, RBX, 8);
        if (has_template && template_size > 0) {
            mov_rr(&F, RDI, RBX, 1);
            lea_rip_data(&F, RSI, template_off);
            mov_ri(&F, RCX, (int64_t)template_size, 1);
            eb(&F, 0xFC);
            eb(&F, 0xF3); eb(&F, 0xA4);
        }
    }

    // One-time startup: fill pointer globals (addressof @sym; return initializers).
    for (size_t k = 0; k < n_relocs; k++) {
        if (relocs[k].fn_target.size > 0)
            lea_rip_func(&F, R10, relocs[k].fn_target);
        else
            lea_rip_data(&F, R10, relocs[k].target_off);
        lea_rip_data(&F, R11, relocs[k].slot_off);
        store_mem(&F, R11, R10, 8);
    }

    if (wasm_lifted) {
        mov_ri(&F, RDI, 0, 1);
        mov_ri(&F, RSI, 0, 1);
        mov_ri(&F, RDX, 0, 1);
        eb(&F, 0xE8); uint32_t fld_init = here(&F); e32(&F, 0);
        obj_add_reloc(f, fld_init, fld_init+4, false, heapdup_cstr("__host_platform_init"), 0);
        eb(&F, 0xE8); uint32_t fld_main = here(&F); e32(&F, 0);
        obj_add_reloc(f, fld_main, fld_main+4, false, heapdup_cstr(entry_sym), 0);
    } else {
        rex(&F, 1, 0, 0, RBP); eb(&F, 0x31); modrm(&F, 3, RBP, RBP);
        rex(&F, 1, RDI, 0, RSP); eb(&F, 0x8B); modrm(&F, 0, RDI, RSP); eb(&F, 0x24);
        rex(&F, 1, RSI, 0, RSP); eb(&F, 0x8D); modrm(&F, 1, RSI, RSP);
        eb(&F, 0x24); eb(&F, 0x08);
        rex(&F, 1, RDX, RDI, RSI); eb(&F, 0x8D); modrm(&F, 1, RDX, 4);
        eb(&F, (uint8_t)((3 << 6) | ((RDI & 7) << 3) | (RSI & 7))); eb(&F, 0x08);
        rex(&F, 1, 0, 0, RSP); eb(&F, 0x83); modrm(&F, 3, 4, RSP); eb(&F, 0xF0);
        // Preserve argc/argv/envp in callee-saved registers across platform_init.
        mov_rr(&F, RBX, RDI, 1);
        mov_rr(&F, R12, RSI, 1);
        mov_rr(&F, R13, RDX, 1);
        eb(&F, 0xE8); uint32_t fld_init = here(&F); e32(&F, 0);
        obj_add_reloc(f, fld_init, fld_init+4, false, heapdup_cstr("platform_init"), 0);
        mov_rr(&F, RDI, RBX, 1);
        mov_rr(&F, RSI, R12, 1);
        mov_rr(&F, RDX, R13, 1);
        eb(&F, 0xE8); uint32_t fld_main = here(&F); e32(&F, 0);
        obj_add_reloc(f, fld_main, fld_main+4, false, heapdup_cstr(entry_sym), 0);
    }
    mov_rr(&F, RDI, RAX, 0);
    mov_ri(&F, RAX, NR_EXIT, 0);
    eb(&F, 0x0F); eb(&F, 0x05);
}

// Synthesize compiler-builtin thunks (__tinyc_setjmp, __tinyc_longjmp,
// __tinyc_syscall6 / syscall). All corec/WASI forwarding stubs (platform_init,
// __assert_fail) live in corec/wasm/wasi_adapter.c so the x86_64 backend stays
// agnostic to corec symbol names.
static bool synth_thunk(ObjModule *m, string name) {
    if (str_eqz(name, "__tinyc_setjmp")) {
        char *fn = heapdup_cstr("__tinyc_setjmp");
        ObjFunc *f = obj_add_func(m, fn, false);
        FnCtx F; memset(&F, 0, sizeof(F)); F.f = f;
        // SysV x86_64: rdi = jmp_buf (8 x i64): rbx, rbp, r12..r15, rsp, rip.
        static const uint8_t code[] = {
            0x48, 0x89, 0x1F,             // mov [rdi+0],  rbx
            0x48, 0x89, 0x6F, 0x08,       // mov [rdi+8],  rbp
            0x4C, 0x89, 0x67, 0x10,       // mov [rdi+16], r12
            0x4C, 0x89, 0x6F, 0x18,       // mov [rdi+24], r13
            0x4C, 0x89, 0x77, 0x20,       // mov [rdi+32], r14
            0x4C, 0x89, 0x7F, 0x28,       // mov [rdi+40], r15
            0x48, 0x8D, 0x44, 0x24, 0x08, // lea rax, [rsp+8]
            0x48, 0x89, 0x47, 0x30,       // mov [rdi+48], rax
            0x48, 0x8B, 0x04, 0x24,       // mov rax, [rsp]
            0x48, 0x89, 0x47, 0x38,       // mov [rdi+56], rax
            0x31, 0xC0,                   // xor eax, eax
            0xC3,                         // ret
        };
        for (size_t i = 0; i < sizeof(code); i++) eb(&F, code[i]);
        return true;
    }
    if (str_eqz(name, "__tinyc_longjmp")) {
        char *fn = heapdup_cstr("__tinyc_longjmp");
        ObjFunc *f = obj_add_func(m, fn, false);
        FnCtx F; memset(&F, 0, sizeof(F)); F.f = f;
        // SysV x86_64: rdi = jmp_buf, esi = val (0 -> 1 per C11 7.13.2.1).
        static const uint8_t code[] = {
            0x89, 0xF0,                   // mov eax, esi
            0x85, 0xC0,                   // test eax, eax
            0x75, 0x02,                   // jnz +2
            0xFF, 0xC0,                   // inc eax
            0x48, 0x8B, 0x1F,             // mov rbx, [rdi+0]
            0x48, 0x8B, 0x6F, 0x08,       // mov rbp, [rdi+8]
            0x4C, 0x8B, 0x67, 0x10,       // mov r12, [rdi+16]
            0x4C, 0x8B, 0x6F, 0x18,       // mov r13, [rdi+24]
            0x4C, 0x8B, 0x77, 0x20,       // mov r14, [rdi+32]
            0x4C, 0x8B, 0x7F, 0x28,       // mov r15, [rdi+40]
            0x48, 0x8B, 0x67, 0x30,       // mov rsp, [rdi+48]
            0xFF, 0x67, 0x38,             // jmp qword ptr [rdi+56]
        };
        for (size_t i = 0; i < sizeof(code); i++) eb(&F, code[i]);
        return true;
    }
    // __tinyc_syscall6(num, a1..a6): the runtime syscall number is the first C
    // argument, so we cannot bake an NR_* constant — instead reshuffle the SysV
    // argument registers into the Linux x86_64 kernel convention (number in
    // rax; args in rdi/rsi/rdx/r10/r8/r9) and trap. a6 arrives on the stack.
    // Lifted wasm may also reference the helper as `syscall` (platform_linux.c).
    if (!str_eqz(name, "__tinyc_syscall6") && !str_eqz(name, "syscall")) return false;
    {
        char *fn = (char *)malloc(name.size + 1);
        memcpy(fn, name.str, name.size);
        fn[name.size] = '\0';
        ObjFunc *f = obj_add_func(m, fn, false);
        FnCtx F; memset(&F,0,sizeof(F)); F.f = f;
        mov_rr(&F, RAX, RDI, 1);   // rax = num
        mov_rr(&F, RDI, RSI, 1);   // arg1
        mov_rr(&F, RSI, RDX, 1);   // arg2
        mov_rr(&F, RDX, RCX, 1);   // arg3
        mov_rr(&F, R10, R8, 1);    // arg4 (kernel uses r10, not rcx)
        mov_rr(&F, R8, R9, 1);     // arg5
        // arg6: mov r9, [rsp+8]  (just above the call return address)
        rex(&F, 1, R9, 0, RSP); eb(&F, 0x8B); modrm(&F, 1, R9, RSP);
        eb(&F, 0x24); eb(&F, 0x08);
        eb(&F, 0x0F); eb(&F, 0x05);                                        // syscall
        eb(&F, 0xC3);                                                      // ret
        return true;
    }
}

// True if the emitted ObjModule already defines a text symbol `name`.
static bool x64_obj_has_func(ObjModule *m, const char *name) {
    for (size_t j = 0; j < m->n_funcs; j++)
        if (strcmp(m->funcs[j].name, name) == 0) return true;
    return false;
}

// True if some emitted reloc references `name` as a text-section callee.
static bool x64_obj_needs_func(ObjModule *m, const char *name) {
    for (size_t i = 0; i < m->n_funcs; i++) {
        ObjFunc *f = &m->funcs[i];
        for (size_t r = 0; r < f->n_relocs; r++) {
            ObjReloc *rl = &f->relocs[r];
            if (!rl->to_data && rl->sym && strcmp(rl->sym, name) == 0)
                return true;
        }
    }
    return false;
}

bool mlir_llvm_to_elf(MLIR_Context *ctx, MLIR_OpHandle llvm_module,
                      bool wasm_lifted,
                      uint8_t **out_data, size_t *out_size) {
    *out_data = NULL; *out_size = 0;
    g_x64_ok = true;
    g_x64_wasm_lifted = wasm_lifted;

    MLIR_RegionHandle mreg = MLIR_GetOpRegion(ctx, llvm_module, 0);
    MLIR_BlockHandle  mb   = MLIR_GetRegionBlock(ctx, mreg, 0);
    g_x64_mb = mb;

    // globals — keep g_x64_gmap live through emission, thunks, and ELF link.
    GMap gm; memset(&gm, 0, sizeof(gm));
    Buf data = {0};
    g_x64_data_buf = &data;
    X64PtrReloc *ptr_relocs = NULL;
    size_t n_ptr_relocs = 0;
    char *entry_cstr = NULL;
    ObjModule m; memset(&m, 0, sizeof(m));
    SymSet refs; memset(&refs, 0, sizeof(refs));
    bool ok = false;

    uint64_t t_setup = x64_clock();
    size_t bss_len = 0;
    x64_init_data_section(ctx, mb, &gm, &data, &bss_len, wasm_lifted,
                          &ptr_relocs, &n_ptr_relocs);
    g_x64_gmap = &gm;

    if (!x64_resolve_entry(ctx, mb, wasm_lifted, &entry_cstr)) {
        fprintf(stderr, wasm_lifted
                ? "x64: no defined entry (app_main/main/wasi_start)\n"
                : "x64: no defined main\n");
        g_x64_ok = false;
        goto x64_done;
    }

    // index defined functions by name for O(N + E) BFS reachability + O(1) thunk check.
    size_t no = MLIR_GetBlockNumOps(ctx, mb);

    synth_start(&m, &gm, &data, ptr_relocs, n_ptr_relocs, wasm_lifted, entry_cstr);
    m.start_idx = 0;

    typedef struct { MLIR_OpHandle fn; string name; bool visited; } DefFn;
    DefFn *defs = (DefFn *)malloc((no ? no : 1) * sizeof(DefFn));
    size_t n_defs = 0;
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, fn) == 0 ||
            MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, fn, 0)) == 0) continue;
        defs[n_defs].fn = fn;
        defs[n_defs].name = attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
        defs[n_defs].visited = false;
        n_defs++;
    }
    size_t def_hcap = 32;
    while (def_hcap < n_defs * 2u + 1u) def_hcap <<= 1;
    size_t *def_ht = (size_t *)calloc(def_hcap, sizeof(size_t));
    size_t def_hmask = def_hcap - 1;
    for (size_t i = 0; i < n_defs; i++) {
        size_t k = x64_str_hash(defs[i].name.str, defs[i].name.size) & def_hmask;
        while (def_ht[k]) k = (k + 1) & def_hmask;
        def_ht[k] = i + 1;
    }

    size_t *workq = (size_t *)malloc((n_defs ? n_defs : 1) * sizeof(size_t));
    size_t qh = 0, qt = 0;
    {
        string roots[2];
        roots[0] = str_from_cstr_view(wasm_lifted ? (char *)"__host_platform_init"
                                                  : (char *)"platform_init");
        roots[1] = str_from_cstr_view(entry_cstr);
        for (int ri = 0; ri < 2; ri++) {
            size_t k = x64_str_hash(roots[ri].str, roots[ri].size) & def_hmask;
            while (def_ht[k]) {
                size_t idx = def_ht[k] - 1;
                if (str_eq(defs[idx].name, roots[ri])) {
                    if (!defs[idx].visited) {
                        defs[idx].visited = true;
                        workq[qt++] = idx;
                    }
                    break;
                }
                k = (k + 1) & def_hmask;
            }
        }
        for (size_t ri = 0; ri < n_ptr_relocs; ri++) {
            if (!ptr_relocs[ri].fn_target.size) continue;
            string fn_t = ptr_relocs[ri].fn_target;
            size_t k = x64_str_hash(fn_t.str, fn_t.size) & def_hmask;
            while (def_ht[k]) {
                size_t idx = def_ht[k] - 1;
                if (str_eq(defs[idx].name, fn_t)) {
                    if (!defs[idx].visited) {
                        defs[idx].visited = true;
                        workq[qt++] = idx;
                    }
                    break;
                }
                k = (k + 1) & def_hmask;
            }
        }
    }
    while (qh < qt) {
        MLIR_OpHandle fn = defs[workq[qh++]].fn;
        MLIR_RegionHandle r = MLIR_GetOpRegion(ctx, fn, 0);
        size_t nbk = MLIR_GetRegionNumBlocks(ctx, r);
        for (size_t b = 0; b < nbk; b++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, r, b);
            size_t nop = MLIR_GetBlockNumOps(ctx, bk);
            for (size_t o = 0; o < nop; o++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, o);
                MLIR_OpType ot = MLIR_GetOpType(ctx, op);
                string target = {0};
                if (ot == OP_TYPE_LLVM_CALL || ot == OP_TYPE_FUNC_CALL) {
                    target = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE));
                    if (!target.size) target = strip_at(attr_str(ctx, op, MLIR_KEY_CALLEE_NAME));
                    if (!target.size) continue;
                    if (wasm_lifted && x64_is_wasm_data_sym(target)) continue;
                } else if (ot == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                    MLIR_AttributeHandle ga = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_NAME);
                    if (ga == MLIR_INVALID_HANDLE) ga = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
                    target = strip_at(ga ? MLIR_GetAttributeString(ctx, ga) : (string){0});
                    if (!target.size) continue;
                    uint32_t dummy;
                    if (wasm_lifted && x64_is_wasm_data_sym(target)) continue;
                    if (gmap_get(&gm, target, &dummy)) continue;
                } else {
                    continue;
                }
                size_t k = x64_str_hash(target.str, target.size) & def_hmask;
                while (def_ht[k]) {
                    size_t idx = def_ht[k] - 1;
                    if (str_eq(defs[idx].name, target)) {
                        if (!defs[idx].visited) {
                            defs[idx].visited = true;
                            workq[qt++] = idx;
                        }
                        break;
                    }
                    k = (k + 1) & def_hmask;
                }
            }
        }
    }

    if (g_x64_times) g_x64_times->setup_ns += x64_clock() - t_setup;

    // emit reachable defined functions in module order
    g_x64_abs64_jtabs = true;
    bool saw_entry = false;
    for (size_t i = 0; i < n_defs; i++) {
        if (!defs[i].visited) continue;
        if (str_eqz(defs[i].name, entry_cstr)) saw_entry = true;
        emit_func(ctx, defs[i].fn, &m, &refs);
    }

    if (!saw_entry) {
        fprintf(stderr, "x64: no defined entry '%s'\n", entry_cstr);
        g_x64_ok = false;
    }
    uint64_t t_link = x64_clock();

    // synth thunks for referenced-but-undefined symbols
    for (size_t i = 0; i < refs.c && g_x64_ok; i++) {
        bool defined = false;
        size_t k = x64_str_hash(refs.n[i].str, refs.n[i].size) & def_hmask;
        while (def_ht[k]) {
            size_t idx = def_ht[k] - 1;
            if (defs[idx].visited && str_eq(defs[idx].name, refs.n[i])) {
                defined = true; break;
            }
            k = (k + 1) & def_hmask;
        }
        if (defined) continue;
        if (!synth_thunk(&m, refs.n[i])) {
            fprintf(stderr, "x64: unresolved symbol '%.*s'\n",
                    (int)refs.n[i].size, refs.n[i].str);
            g_x64_ok = false;
        }
    }
    free(workq);
    free(def_ht);
    free(defs);

    ok = g_x64_ok;
    if (ok) {
        m.data = data.data; m.data_len = data.len; m.bss_len = bss_len;
        ok = mlir_obj_to_elf(&m, out_data, out_size);
        m.data = NULL;  // owned by `data`
    }
    if (g_x64_times) g_x64_times->link_ns += x64_clock() - t_link;

    // Free module state only after ELF link (relocs may still reference gm/data).
x64_done:
    obj_module_free(&m);
    free(data.data);
    free(entry_cstr);
    gmap_free(&gm);
    sym_free(&refs);
    free(ptr_relocs);
    g_x64_gmap = NULL;
    g_x64_mb = MLIR_INVALID_HANDLE;
    g_x64_data_buf = NULL;
    g_x64_wasm_lifted = false;
    g_x64_abs64_jtabs = false;
    return ok;
}

bool mlir_llvm_to_x64_code(MLIR_Context *ctx, MLIR_OpHandle llvm_module,
                           uint8_t **out_data, size_t *out_size) {
    *out_data = NULL; *out_size = 0;
    g_x64_ok = true;
    g_x64_wasm_lifted = false;

    MLIR_RegionHandle mreg = MLIR_GetOpRegion(ctx, llvm_module, 0);
    MLIR_BlockHandle  mb   = MLIR_GetRegionBlock(ctx, mreg, 0);
    g_x64_mb = mb;

    GMap gm; memset(&gm, 0, sizeof(gm));
    Buf data = {0};
    g_x64_data_buf = &data;
    X64PtrReloc *ptr_relocs = NULL;
    size_t n_ptr_relocs = 0;
    ObjFunc flat_f; memset(&flat_f, 0, sizeof(flat_f));

    uint64_t t_setup = x64_clock();
    x64_init_data_section(ctx, mb, &gm, &data, NULL, false, &ptr_relocs, &n_ptr_relocs);
    g_x64_gmap = &gm;
    if (g_x64_times) g_x64_times->setup_ns += x64_clock() - t_setup;

    // Every defined function: a translation unit has no entry to trim from.
    // Emit all functions directly into a single flat code buffer and wrap
    // into an ELF64 relocatable object (.o, ET_REL) with .text/.data/.rela.text/.symtab.
    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    ObjFuncSym *fsyms = (ObjFuncSym *)malloc((no ? no : 1) * sizeof(ObjFuncSym));
    size_t n_fsyms = 0;
    buf_grow(&flat_f.code, 16384);
    g_x64_borrow_reloc_syms = true;
    for (size_t i = 0; i < no && g_x64_ok; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, fn) == 0 ||
            MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, fn, 0)) == 0) continue;
        string fname = attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
        uint32_t foff = (uint32_t)flat_f.code.len;
        emit_func_into(ctx, fn, &flat_f, NULL);
        fsyms[n_fsyms].name = fname.str;
        fsyms[n_fsyms].name_len = fname.size;
        fsyms[n_fsyms].off = foff;
        fsyms[n_fsyms].size = (uint32_t)flat_f.code.len - foff;
        n_fsyms++;
    }
    g_x64_borrow_reloc_syms = false;

    bool ok = g_x64_ok;
    if (ok) {
        uint64_t t_elf = x64_clock();
        ok = mlir_obj_to_elf_reloc(flat_f.code.data, flat_f.code.len,
                                   data.data, data.len,
                                   fsyms, n_fsyms,
                                   flat_f.relocs, flat_f.n_relocs,
                                   out_data, out_size);
        if (g_x64_times) g_x64_times->link_ns += x64_clock() - t_elf;
    }
    free(fsyms);
    free(flat_f.code.data);
    free(flat_f.relocs);
    free(data.data);
    gmap_free(&gm);
    free(ptr_relocs);
    g_x64_gmap = NULL;
    g_x64_mb = MLIR_INVALID_HANDLE;
    g_x64_data_buf = NULL;
    return ok;
}

MLIR_OpHandle mlir_llvm_to_x64_mlir(MLIR_Context *ctx, MLIR_OpHandle llvm_module) {
    g_x64_ok = true;
    g_x64_wasm_lifted = false;

    MLIR_RegionHandle mreg = MLIR_GetOpRegion(ctx, llvm_module, 0);
    MLIR_BlockHandle  mb   = MLIR_GetRegionBlock(ctx, mreg, 0);
    g_x64_mb = mb;

    GMap gm; memset(&gm, 0, sizeof(gm));
    Buf data = {0};
    g_x64_data_buf = &data;
    X64PtrReloc *ptr_relocs = NULL;
    size_t n_ptr_relocs = 0;
    x64_init_data_section(ctx, mb, &gm, &data, NULL, false, &ptr_relocs, &n_ptr_relocs);
    g_x64_gmap = &gm;

    MLIR_RegionHandle x64_mreg = MLIR_CreateRegion(ctx);
    MLIR_BlockHandle x64_mb = MLIR_CreateBlock(ctx);
    MLIR_AppendRegionBlock(ctx, x64_mreg, x64_mb);
    MLIR_OpSpec mspec = {0};
    mspec.type = OP_TYPE_MODULE;
    mspec.regions = &x64_mreg;
    mspec.n_regions = 1;
    MLIR_OpHandle x64_mod = MLIR_CreateOpFromSpec(ctx, &mspec);
    MLIR_ReserveOps(ctx, (size_t)MLIR_GetOpCheckpoint(ctx) * 3 + 256);

    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < no && g_x64_ok; i++) {
        MLIR_OpHandle fn = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, fn) != OP_TYPE_LLVM_FUNC) continue;
        if (MLIR_GetOpNumRegions(ctx, fn) == 0 ||
            MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, fn, 0)) == 0) continue;
        string fname = attr_str(ctx, fn, MLIR_KEY_SYM_NAME);
        MLIR_RegionHandle fn_reg = MLIR_CreateRegion(ctx);
        MLIR_BlockHandle fn_blk = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, fn_reg, fn_blk);
        MLIR_NamedAttr attrs[1] = {
            MLIR_Named(MLIR_KEY_SYM_NAME, MLIR_CreateAttributeString(ctx, fname))
        };
        MLIR_OpSpec fspec = {0};
        fspec.type = OP_TYPE_X64_FUNC;
        fspec.attrs = attrs;
        fspec.n_attrs = 1;
        fspec.regions = &fn_reg;
        fspec.n_regions = 1;
        MLIR_OpHandle xfn = MLIR_CreateOpFromSpec(ctx, &fspec);
        MLIR_AppendBlockOp(ctx, x64_mb, xfn);
        emit_func_to_x64(ctx, fn, NULL, NULL, fn_blk);
    }

    bool ok = g_x64_ok;
    free(data.data);
    gmap_free(&gm);
    free(ptr_relocs);
    g_x64_gmap = NULL;
    g_x64_mb = MLIR_INVALID_HANDLE;
    g_x64_data_buf = NULL;
    return ok ? x64_mod : MLIR_INVALID_HANDLE;
}
