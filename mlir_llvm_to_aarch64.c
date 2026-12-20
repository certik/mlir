// llvm dialect -> aarch64 lowering. See mlir_llvm_to_aarch64.h.
//
// Lowers an llvm-dialect function to physical-register `aarch64.*` ops and
// leaves encoding to mlir_aarch64_to_macho. The input must be LLVM dialect
// only: no cf.* / scf.* / arith.* / func.* op is accepted.
//
// Integer ops with no symbol and no successor use the same inline int64
// payload as x64.* (OPF_INLINE_I64, see a64_pack). Symbol ops (bl,
// adrp_data, add_data_lo, fp kind) and branches (they carry block
// successors) stay as ordinary attributes. The bit layout is unpacked by
// attr_i / attr_b in mlir_aarch64_asm.c.
//
// CFG functions use mlir_regalloc_global (callee-saved x19..x26) and fall
// back to the block-local allocator when that bails. Single-block functions
// still assign one stack slot per SSA value.
//
// Machine fusions and the peephole run at -O1 and above
// (mlir_llvm_to_aarch64_set_opt_level). -O0 skips them. TINYC_NO_FUSE and
// TINYC_NO_PEEPHOLE still force them off.
//
// Reached via `--macho-backend=llvm` and `--emit=aarch64`. The default
// `--emit=macho` path is still the wasm backend.

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

#include "mlir_llvm_to_aarch64.h"
#include "mlir_llvm_type_layout.h"
#include "mlir_llvm_opt.h"
#include "mlir_regalloc.h"

// ---------------------------------------------------------------------------
// Small attribute / op builders (mirrors of the former wmir backend's helpers).
// ---------------------------------------------------------------------------
static MLIR_NamedAttr attr_i32(MLIR_Context *ctx, MLIR_AttrKey key,
                                     int64_t v) {
    return MLIR_Named(key, MLIR_CreateAttributeInteger(ctx, v,
                                       MLIR_CreateTypeInteger(ctx, 32, true)));
}
static MLIR_NamedAttr attr_s(MLIR_Context *ctx, MLIR_AttrKey key,
                                   const char *v, size_t vlen) {
    string sv = { (char *)v, vlen };
    return MLIR_Named(key, MLIR_CreateAttributeString(ctx, sv));
}
static MLIR_NamedAttr attr_b(MLIR_Context *ctx, MLIR_AttrKey key, bool v) {
    return MLIR_Named(key, MLIR_CreateAttributeBool(ctx, v));
}

// Inline payload for integer aarch64.* ops. attr_i / attr_b in
// mlir_aarch64_asm.c unpack the same positions.
//   [0:6)   r0   rd or rt
//   [6:12)  r1   rn
//   [12:18) r2   rm
//   [18:24) r3   ra
//   [24:30) aux  hw, cond, shift, lsl, or w
//   [30]    sf
//   [31]    flag dir_to_v
//   [32:64) imm  imm16, imm12, off_bytes, frame_size, or fwidth
static int g_a64_opt_level = 0;

void mlir_llvm_to_aarch64_set_opt_level(int level) { g_a64_opt_level = level; }

static uint64_t a64_pack(unsigned r0, unsigned r1, unsigned r2, unsigned r3,
                         unsigned aux, bool sf, bool flag, uint32_t imm) {
    return (uint64_t)(r0 & 63u)
         | ((uint64_t)(r1 & 63u) << 6)
         | ((uint64_t)(r2 & 63u) << 12)
         | ((uint64_t)(r3 & 63u) << 18)
         | ((uint64_t)(aux & 63u) << 24)
         | ((uint64_t)(sf ? 1u : 0u) << 30)
         | ((uint64_t)(flag ? 1u : 0u) << 31)
         | ((uint64_t)imm << 32);
}

static void emit_i64(MLIR_Context *ctx, MLIR_BlockHandle blk,
                     MLIR_OpType t, uint64_t payload) {
    MLIR_Builder b = MLIR_BuilderAtEnd(ctx, blk);
    MLIR_BuildVoidInlineI64(&b, t, (int64_t)payload);
}

static MLIR_OpHandle build_op(MLIR_Context *ctx, MLIR_OpType t,
                              MLIR_NamedAttr *attrs, size_t na) {
    MLIR_OpSpec spec = {0};
    spec.type = t;
    spec.attrs = attrs;
    spec.n_attrs = (uint32_t)na;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}

static void emit_movz(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint16_t imm16, uint8_t hw, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_MOVZ,
             a64_pack(rd, 0, 0, 0, hw, sf, false, imm16));
}
static void emit_movk(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint16_t imm16, uint8_t hw, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_MOVK,
             a64_pack(rd, 0, 0, 0, hw, sf, false, imm16));
}
static void emit_bl(MLIR_Context *ctx, MLIR_BlockHandle blk, string callee) {
    MLIR_NamedAttr a[1];
    a[0] = attr_s(ctx, MLIR_KEY_CALLEE, callee.str, callee.size);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_BL, a, 1));
}
static void emit_tail_b(MLIR_Context *ctx, MLIR_BlockHandle blk, string callee, int32_t nargs) {
    MLIR_NamedAttr a[3];
    a[0] = attr_s(ctx, MLIR_KEY_CALLEE, callee.str, callee.size);
    a[1] = attr_b(ctx, MLIR_KEY_SF, true);
    a[2] = attr_i32(ctx, MLIR_KEY_IMM12, nargs);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_BL, a, 3));
}
static void emit_ret(MLIR_Context *ctx, MLIR_BlockHandle blk) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_RET, 0);
}
// blr Xn — indirect branch-and-link via register (for indirect calls).
static void emit_blr(MLIR_Context *ctx, MLIR_BlockHandle blk, uint8_t rn) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_BLR, a64_pack(0, rn, 0, 0, 0, false, false, 0));
}
// br Xn — indirect tail branch via register (MLIR_KEY_SF=true, imm=nargs).
static void emit_tail_br(MLIR_Context *ctx, MLIR_BlockHandle blk, uint8_t rn, int32_t nargs) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_BLR, a64_pack(0, rn, 0, 0, 0, true, false, (uint32_t)nargs));
}
// ADRP rd, <section page>  /  ADD rd, rn, #<section lo12 + addend>. The
// encoder resolves `target` (a section kind or, for native globals, the
// "linmem_template" data section) and adds `addend` to the base address.
static void emit_adrp_data(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rd, string target, uint32_t addend) {
    MLIR_NamedAttr a[3];
    a[0] = attr_i32(ctx, MLIR_KEY_RD, rd);
    a[1] = attr_s(ctx, MLIR_KEY_TARGET, target.str, target.size);
    a[2] = attr_i32(ctx, MLIR_KEY_ADDEND, (int32_t)addend);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_ADRP_DATA, a, 3));
}
static void emit_add_data_lo(MLIR_Context *ctx, MLIR_BlockHandle blk,
                             uint8_t rd, uint8_t rn, string target,
                             uint32_t addend) {
    MLIR_NamedAttr a[4];
    a[0] = attr_i32(ctx, MLIR_KEY_RD, rd);
    a[1] = attr_i32(ctx, MLIR_KEY_RN, rn);
    a[2] = attr_s(ctx, MLIR_KEY_TARGET, target.str, target.size);
    a[3] = attr_i32(ctx, MLIR_KEY_ADDEND, (int32_t)addend);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_ADD_DATA_LO, a, 4));
}

// ---- Floating-point op builders (mirror the former wmir->aarch64 backend) --------
// FMOV between a GP and a V register. dir_to_v=true: GP->V; false: V->GP.
// sf=true picks X<->D (moves all 64 bits); sf=false picks W<->S.
static void emit_fmov_gp_v(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           bool dir_to_v, bool sf, uint8_t rd, uint8_t rn) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_FMOV_GP_V,
             a64_pack(rd, rn, 0, 0, 0, sf, dir_to_v, 0));
}
// FADD/FSUB/FMUL/FDIV on V registers. kind = "fadd"|"fsub"|"fmul"|"fdiv".
static void emit_fp_binop(MLIR_Context *ctx, MLIR_BlockHandle blk,
                          const char *kind, int fwidth,
                          uint8_t rd, uint8_t rn, uint8_t rm) {
    MLIR_NamedAttr a[5];
    a[0] = attr_s  (ctx, MLIR_KEY_KIND,   kind, strlen(kind));
    a[1] = attr_i32(ctx, MLIR_KEY_FWIDTH, fwidth);
    a[2] = attr_i32(ctx, MLIR_KEY_RD,     rd);
    a[3] = attr_i32(ctx, MLIR_KEY_RN,     rn);
    a[4] = attr_i32(ctx, MLIR_KEY_RM,     rm);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_FP_BINOP, a, 5));
}
// FNEG/FABS/FSQRT on V registers.
static void emit_fp_unop(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         const char *kind, int fwidth,
                         uint8_t rd, uint8_t rn) {
    MLIR_NamedAttr a[4];
    a[0] = attr_s  (ctx, MLIR_KEY_KIND,   kind, strlen(kind));
    a[1] = attr_i32(ctx, MLIR_KEY_FWIDTH, fwidth);
    a[2] = attr_i32(ctx, MLIR_KEY_RD,     rd);
    a[3] = attr_i32(ctx, MLIR_KEY_RN,     rn);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_FP_UNOP, a, 4));
}
// FCMP Sn/Dn, Sm/Dm (sets NZCV, no result reg).
static void emit_fcmp(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      int fwidth, uint8_t rn, uint8_t rm) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_FCMP,
             a64_pack(0, rn, rm, 0, 0, false, false, (uint32_t)fwidth));
}
// FP conversion. kind ∈ {"f2f","f2i","i2f"}; sign matters for f2i/i2f only.
static void emit_fp_cvt(MLIR_Context *ctx, MLIR_BlockHandle blk,
                        const char *kind, int src_w, int dst_w,
                        bool sign, uint8_t rd, uint8_t rn) {
    MLIR_NamedAttr a[6];
    a[0] = attr_s  (ctx, MLIR_KEY_KIND,  kind, strlen(kind));
    a[1] = attr_i32(ctx, MLIR_KEY_SRC_W, src_w);
    a[2] = attr_i32(ctx, MLIR_KEY_DST_W, dst_w);
    a[3] = attr_b  (ctx, MLIR_KEY_SIGN,  sign);
    a[4] = attr_i32(ctx, MLIR_KEY_RD,    rd);
    a[5] = attr_i32(ctx, MLIR_KEY_RN,    rn);
    MLIR_AppendBlockOp(ctx, blk, build_op(ctx, OP_TYPE_AARCH64_FP_CVT, a, 6));
}

// Materialise a 64-bit immediate into `rd` with a movz + movk chain,
// emitting only the non-zero 16-bit lanes (movz seeds the lowest lane so
// a zero value still produces `movz rd, #0`).
static void emit_load_imm(MLIR_Context *ctx, MLIR_BlockHandle blk,
                          uint8_t rd, uint64_t v, bool sf) {
    int lanes = sf ? 4 : 2;
    if (g_a64_opt_level >= 1) {
        int n_zero = 0, n_ones = 0;
        for (int hw = 0; hw < lanes; hw++) {
            uint16_t chunk = (uint16_t)((v >> (16 * hw)) & 0xffffu);
            if (chunk == 0) n_zero++;
            else if (chunk == 0xffffu) n_ones++;
        }
        if (n_ones > n_zero) {
            int first = -1;
            for (int hw = 0; hw < lanes; hw++) {
                uint16_t chunk = (uint16_t)((v >> (16 * hw)) & 0xffffu);
                if (chunk != 0xffffu) { first = hw; break; }
            }
            if (first < 0) first = 0;
            uint16_t fchunk = (uint16_t)((v >> (16 * first)) & 0xffffu);
            emit_i64(ctx, blk, OP_TYPE_AARCH64_MOVZ,
                     a64_pack(rd, 0, 0, 0, (uint8_t)first, sf, /*movn=*/true, (uint16_t)(~fchunk)));
            for (int hw = first + 1; hw < lanes; hw++) {
                uint16_t chunk = (uint16_t)((v >> (16 * hw)) & 0xffffu);
                if (chunk != 0xffffu) emit_movk(ctx, blk, rd, chunk, (uint8_t)hw, sf);
            }
            return;
        }
        int first = -1;
        for (int hw = 0; hw < lanes; hw++) {
            uint16_t chunk = (uint16_t)((v >> (16 * hw)) & 0xffffu);
            if (chunk != 0) { first = hw; break; }
        }
        if (first < 0) first = 0;
        emit_movz(ctx, blk, rd, (uint16_t)((v >> (16 * first)) & 0xffffu), (uint8_t)first, sf);
        for (int hw = first + 1; hw < lanes; hw++) {
            uint16_t chunk = (uint16_t)((v >> (16 * hw)) & 0xffffu);
            if (chunk != 0) emit_movk(ctx, blk, rd, chunk, (uint8_t)hw, sf);
        }
        return;
    }
    emit_movz(ctx, blk, rd, (uint16_t)(v & 0xffffu), 0, sf);
    for (int hw = 1; hw < lanes; hw++) {
        uint16_t chunk = (uint16_t)((v >> (16 * hw)) & 0xffffu);
        if (chunk != 0) emit_movk(ctx, blk, rd, chunk, (uint8_t)hw, sf);
    }
}

static void emit_mov_x(MLIR_Context *ctx, MLIR_BlockHandle blk,
                       uint8_t rd, uint8_t rn) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_MOV_X,
             a64_pack(rd, rn, 0, 0, 0, false, false, 0));
}
static void emit_3reg(MLIR_Context *ctx, MLIR_BlockHandle blk, MLIR_OpType t,
                      uint8_t rd, uint8_t rn, uint8_t rm, bool sf) {
    emit_i64(ctx, blk, t, a64_pack(rd, rn, rm, 0, 0, sf, false, 0));
}
// Immediate shift (lsl/lsr/asr #shift), used for mul-by-2^k strength reduction
// and constant-amount shifts.
static void emit_shift_imm(MLIR_Context *ctx, MLIR_BlockHandle blk, MLIR_OpType t,
                           uint8_t rd, uint8_t rn, uint8_t shift, bool sf) {
    emit_i64(ctx, blk, t, a64_pack(rd, rn, 0, 0, shift, sf, false, 0));
}
// add rd, rn, rm, LSL #lsl  (the encoder reads the optional "lsl" attribute,
// defaulting to 0 for every other ADD_REG emission). Used to fold a power-of-2
// gep stride or a single-use shift-by-constant addend into one shifted-add
// instead of a mov+mul+add / lsl+add sequence. `sf` picks Xd (true) / Wd.
static void emit_add_reg_lsl(MLIR_Context *ctx, MLIR_BlockHandle blk,
                             uint8_t rd, uint8_t rn, uint8_t rm, uint8_t lsl,
                             bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_ADD_REG,
             a64_pack(rd, rn, rm, 0, lsl, sf, false, 0));
}
static void emit_msub(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_MSUB,
             a64_pack(rd, rn, rm, ra, 0, sf, false, 0));
}
static void emit_ldst_x(MLIR_Context *ctx, MLIR_BlockHandle blk, MLIR_OpType t,
                        uint8_t rt, uint8_t rn, uint32_t off_bytes) {
    emit_i64(ctx, blk, t, a64_pack(rt, rn, 0, 0, 0, false, false, off_bytes));
}
static void emit_ldr_x(MLIR_Context *ctx, MLIR_BlockHandle blk,
                       uint8_t rt, uint8_t rn, uint32_t off) {
    emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDR_X, rt, rn, off);
}
static void emit_str_x(MLIR_Context *ctx, MLIR_BlockHandle blk,
                       uint8_t rt, uint8_t rn, uint32_t off) {
    emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_X, rt, rn, off);
}
// Register-offset 64-bit load/store: ldr/str Xt, [Xn, Xm, LSL #0].
static void emit_ldst_x_reg(MLIR_Context *ctx, MLIR_BlockHandle blk,
                            MLIR_OpType t, uint8_t rt, uint8_t rn, uint8_t rm) {
    emit_i64(ctx, blk, t, a64_pack(rt, rn, rm, 0, 0, false, false, 0));
}
// Materialise an unsigned byte offset into register `rd`.
static void emit_mov_imm32(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rd, uint32_t v) {
    emit_movz(ctx, blk, rd, (uint16_t)(v & 0xffffu), 0, true);
    if (v >> 16)
        emit_movk(ctx, blk, rd, (uint16_t)((v >> 16) & 0xffffu), 1, true);
}
// 64-bit load from [base + byte_off] into rt, handling offsets beyond the
// 12-bit scaled immediate range via a materialised register offset (x17).
static void emit_ldr_x_off(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rt, uint8_t base, uint32_t byte_off) {
    if (byte_off <= 32760u && (byte_off & 7u) == 0u) {
        emit_ldr_x(ctx, blk, rt, base, byte_off);
    } else {
        emit_mov_imm32(ctx, blk, 17, byte_off);
        emit_ldst_x_reg(ctx, blk, OP_TYPE_AARCH64_LDR_X_REG, rt, base, 17);
    }
}
// 64-bit store of rt into [base + byte_off], large-offset safe (scratch x17).
static void emit_str_x_off(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rt, uint8_t base, uint32_t byte_off) {
    if (byte_off <= 32760u && (byte_off & 7u) == 0u) {
        emit_str_x(ctx, blk, rt, base, byte_off);
    } else {
        emit_mov_imm32(ctx, blk, 17, byte_off);
        emit_ldst_x_reg(ctx, blk, OP_TYPE_AARCH64_STR_X_REG, rt, base, 17);
    }
}
// Paired callee-save. off is a multiple of 8 in [-512, 504].
static void emit_stp_x(MLIR_Context *ctx, MLIR_BlockHandle blk,
                       uint8_t rt, uint8_t rt2, uint8_t rn, uint32_t off) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_STP_X,
             a64_pack(rt, rn, rt2, 0, 0, false, false, off));
}
static void emit_ldp_x(MLIR_Context *ctx, MLIR_BlockHandle blk,
                       uint8_t rt, uint8_t rt2, uint8_t rn, uint32_t off) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_LDP_X,
             a64_pack(rt, rn, rt2, 0, 0, false, false, off));
}
// Writeback pair. `pre` selects stp [rn, #off]! versus ldp [rn], #off.
// `off` is a signed byte offset, a multiple of 8, in [-512, 504].
static void emit_pair_wb(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         uint8_t rt, uint8_t rt2, uint8_t rn, int32_t off, bool pre) {
    emit_i64(ctx, blk, pre ? OP_TYPE_AARCH64_STP_X : OP_TYPE_AARCH64_LDP_X,
             a64_pack(rt, rn, rt2, 0, 0, false, true, (uint32_t)off));
}
static void emit_str_x_pre(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rt, uint8_t rn, int32_t off) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_STR_X_PRE,
             a64_pack(rt, rn, 0, 0, 0, false, false, (uint32_t)off));
}
static void emit_ldr_x_post(MLIR_Context *ctx, MLIR_BlockHandle blk,
                            uint8_t rt, uint8_t rn, int32_t off) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_LDR_X_POST,
             a64_pack(rt, rn, 0, 0, 0, false, false, (uint32_t)off));
}
// ldr/str Rt, [Xn, Rm, LSL|SXTW #shift]. size is 1, 2, 4, or 8.
static void emit_ldst_regoff(MLIR_Context *ctx, MLIR_BlockHandle blk,
                             uint8_t rt, uint8_t rn, uint8_t rm,
                             unsigned size, unsigned shift, bool sxtw, bool store) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_LDST_REGOFF,
             a64_pack(rt, rn, rm, sxtw ? 1u : 0u, shift, false, store, (uint32_t)size));
}
static void emit_add_imm(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         uint8_t rd, uint8_t rn, uint16_t imm12, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_ADD_IMM,
             a64_pack(rd, rn, 0, 0, 0, sf, false, imm12));
}
static void emit_sub_imm(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         uint8_t rd, uint8_t rn, uint16_t imm12, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_SUB_IMM,
             a64_pack(rd, rn, 0, 0, 0, sf, false, imm12));
}
// Mask the low `w` bits: `and rd, rn, #((1<<w)-1)` in a SINGLE instruction
// (the aarch64 logical bitmask immediate covers every contiguous-low-ones
// mask), replacing the 2-instr `mov scratch,#mask; and rd,rn,scratch`. Caller
// must ensure 1 <= w <= (sf?63:31); w==0/>=64 has no single-AND form.
static void emit_and_imm_lowbits(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                 uint8_t rd, uint8_t rn, uint8_t w, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_AND_IMM,
             a64_pack(rd, rn, 0, 0, w, sf, false, 0));
}

// AArch64 logical immediate (AND/ORR/EOR). Returns N, immr, imms for `imm`
// used at `sf` width (64-bit if true, else the low 32 bits).
static bool a64_logic_imm(uint64_t imm, bool sf, unsigned *N, unsigned *immr,
                          unsigned *imms) {
    unsigned regsize = sf ? 64u : 32u;
    if (!sf) {
        if (imm > 0xffffffffull) return false;
        if (imm == 0xffffffffull) return false;
    } else if (imm == ~0ull) {
        return false;
    }
    if (imm == 0) return false;
    unsigned size = regsize;
    for (;;) {
        size /= 2u;
        uint64_t mask = (1ull << size) - 1ull;
        if ((imm & mask) != ((imm >> size) & mask)) {
            size *= 2u;
            break;
        }
        if (size <= 2u) break;
    }
    uint64_t full = (size == 64u) ? ~0ull : ((1ull << size) - 1ull);
    imm &= full;
    unsigned I, Cto;
    uint64_t lob = imm & (~imm + 1ull);
    int shifted = imm != 0 && ((imm + lob) & imm) == 0;
    if (shifted) {
        I = 0;
        uint64_t t = imm;
        while ((t & 1ull) == 0) { I++; t >>= 1; }
        Cto = 0;
        while (t & 1ull) { Cto++; t >>= 1; }
    } else {
        uint64_t ext = imm | (~full);
        uint64_t inv = ~ext;
        uint64_t ilob = inv & (~inv + 1ull);
        if (inv == 0 || ((inv + ilob) & inv) != 0) return false;
        unsigned clo = 0;
        uint64_t s = ext;
        while (s & 0x8000000000000000ull) { clo++; s <<= 1; }
        I = 64u - clo;
        unsigned cto_ext = 0;
        uint64_t u = ext;
        while (u & 1ull) { cto_ext++; u >>= 1; }
        Cto = clo + cto_ext - (64u - size);
    }
    if (Cto == 0 || Cto > size) return false;
    unsigned nimms = (((~(size - 1u)) << 1) & 0x3fu) | (Cto - 1u);
    unsigned nimmr = (size - I) & (size - 1u);
    *N = (size == 64u) ? 1u : 0u;
    *immr = nimmr & 63u;
    *imms = nimms & 63u;
    return true;
}
static void emit_logic_imm(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           unsigned kind, uint8_t rd, uint8_t rn,
                           unsigned N, unsigned immr, unsigned imms, bool sf) {
    uint32_t packed = (immr & 63u) | ((imms & 63u) << 6);
    emit_i64(ctx, blk, OP_TYPE_AARCH64_LOGIC_IMM,
             a64_pack(rd, rn, kind, 0, N, sf, false, packed));
}
// Add a signed constant byte offset to the running gep address in x9, using a
// single add/sub immediate when it fits 12 bits, else materialising it.
static void emit_gep_const_off(MLIR_Context *ctx, MLIR_BlockHandle blk,
                               int64_t off) {
    if (off == 0) return;
    if (off > 0 && off <= 0xFFF) {
        emit_add_imm(ctx, blk, 9, 9, (uint16_t)off, true);
    } else if (off < 0 && -off <= 0xFFF) {
        emit_sub_imm(ctx, blk, 9, 9, (uint16_t)(-off), true);
    } else {
        emit_load_imm(ctx, blk, 10, (uint64_t)off, true);
        emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 9, 9, 10, true);
    }
}
static bool emit_mem_load(MLIR_Context *ctx, MLIR_BlockHandle blk,
                          uint8_t rt, uint8_t base, unsigned sz) {
    MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_LDRB_IMM
                  : sz == 2 ? OP_TYPE_AARCH64_LDRH_IMM
                  : sz == 4 ? OP_TYPE_AARCH64_LDR_W
                  : sz == 8 ? OP_TYPE_AARCH64_LDR_X
                            : OP_TYPE_AARCH64_LDR_X;
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return false;
    emit_ldst_x(ctx, blk, t, rt, base, 0);
    return true;
}
static bool emit_mem_store(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rt, uint8_t base, unsigned sz) {
    MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_STRB_IMM
                  : sz == 2 ? OP_TYPE_AARCH64_STRH_IMM
                  : sz == 4 ? OP_TYPE_AARCH64_STR_W
                  : sz == 8 ? OP_TYPE_AARCH64_STR_X
                            : OP_TYPE_AARCH64_STR_X;
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return false;
    emit_ldst_x(ctx, blk, t, rt, base, 0);
    return true;
}
static void emit_cmp_reg(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         uint8_t rn, uint8_t rm, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_CMP_REG,
             a64_pack(0, rn, rm, 0, 0, sf, false, 0));
}
static void emit_cmp_imm(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         uint8_t rn, uint16_t imm12, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_CMP_IMM,
             a64_pack(0, rn, 0, 0, 0, sf, false, imm12));
}
static void emit_cset(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t cond, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_CSET,
             a64_pack(rd, 0, 0, 0, cond, sf, false, 0));
}
static void emit_csel(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t rn, uint8_t rm, uint8_t cond, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_CSEL,
             a64_pack(rd, rn, rm, 0, cond, sf, false, 0));
}
static void emit_prologue(MLIR_Context *ctx, MLIR_BlockHandle blk, uint32_t fs) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_PROLOGUE,
             a64_pack(0, 0, 0, 0, 0, false, false, fs));
}
static void emit_epilogue(MLIR_Context *ctx, MLIR_BlockHandle blk, uint32_t fs) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_EPILOGUE,
             a64_pack(0, 0, 0, 0, 0, false, false, fs));
}
static MLIR_OpHandle build_branch_op(MLIR_Context *ctx, MLIR_OpType t,
                                     MLIR_NamedAttr *attrs, size_t na,
                                     MLIR_BlockHandle target) {
    MLIR_OpSpec spec = {0};
    spec.type = t;
    spec.attrs = attrs;
    spec.n_attrs = (uint32_t)na;
    spec.successors = &target;
    spec.n_successors = 1;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}
static void emit_b(MLIR_Context *ctx, MLIR_BlockHandle blk,
                   MLIR_BlockHandle target) {
    MLIR_AppendBlockOp(ctx, blk,
        build_branch_op(ctx, OP_TYPE_AARCH64_B, NULL, 0, target));
}
static void emit_bcond(MLIR_Context *ctx, MLIR_BlockHandle blk,
                       uint8_t cond, MLIR_BlockHandle target) {
    MLIR_NamedAttr a[1];
    a[0] = attr_i32(ctx, MLIR_KEY_COND, cond);
    MLIR_AppendBlockOp(ctx, blk,
        build_branch_op(ctx, OP_TYPE_AARCH64_B_COND, a, 1, target));
}
static void emit_cbnz(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rt, bool sf, MLIR_BlockHandle target) {
    MLIR_NamedAttr a[2];
    a[0] = attr_i32(ctx, MLIR_KEY_RT, rt);
    a[1] = attr_b(ctx, MLIR_KEY_SF, sf);
    MLIR_AppendBlockOp(ctx, blk,
        build_branch_op(ctx, OP_TYPE_AARCH64_CBNZ, a, 2, target));
}
static void emit_cbz(MLIR_Context *ctx, MLIR_BlockHandle blk,
                     uint8_t rt, bool sf, MLIR_BlockHandle target) {
    MLIR_NamedAttr a[2];
    a[0] = attr_i32(ctx, MLIR_KEY_RT, rt);
    a[1] = attr_b(ctx, MLIR_KEY_SF, sf);
    MLIR_AppendBlockOp(ctx, blk,
        build_branch_op(ctx, OP_TYPE_AARCH64_CBZ, a, 2, target));
}
static void emit_tbz(MLIR_Context *ctx, MLIR_BlockHandle blk,
                     uint8_t rt, uint8_t bit, MLIR_BlockHandle target) {
    MLIR_NamedAttr a[2];
    a[0] = attr_i32(ctx, MLIR_KEY_RT, rt);
    a[1] = attr_i32(ctx, MLIR_KEY_IMM, bit);
    MLIR_AppendBlockOp(ctx, blk,
        build_branch_op(ctx, OP_TYPE_AARCH64_TBZ, a, 2, target));
}
static void emit_tbnz(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rt, uint8_t bit, MLIR_BlockHandle target) {
    MLIR_NamedAttr a[2];
    a[0] = attr_i32(ctx, MLIR_KEY_RT, rt);
    a[1] = attr_i32(ctx, MLIR_KEY_IMM, bit);
    MLIR_AppendBlockOp(ctx, blk,
        build_branch_op(ctx, OP_TYPE_AARCH64_TBNZ, a, 2, target));
}

// ---------------------------------------------------------------------------
// Helpers over the input `llvm` dialect module.
// ---------------------------------------------------------------------------
static bool name_eq(string s, const char *cstr) {
    size_t n = strlen(cstr);
    return s.size == n && memcmp(s.str, cstr, n) == 0;
}

static unsigned a64_type_size(MLIR_Context *ctx, MLIR_TypeHandle ty);

// True when a value occupies a full 64-bit general-purpose register, i.e. it
// is an i64 OR a pointer (!llvm.ptr / ptr) — both must use 64-bit (sf=1)
// AArch64 ops. Deciding this from the literal "i64" string alone is WRONG: a
// pointer-typed value would then be lowered with sf=0, and ops like CSEL/CMP/
// ADD would zero the upper 32 bits, truncating the pointer to its low half.
static bool type_is_gp64(MLIR_Context *ctx, MLIR_ValueHandle v) {
    return a64_type_size(ctx, MLIR_GetValueType(ctx, v)) == 8;
}

// Bit width of an integer-typed value ("i1"/"i8"/"i16"/"i32"/"i64"). 0 if not
// a recognised integer type.
static int int_type_bits(MLIR_Context *ctx, MLIR_ValueHandle v) {
    MLIR_TypeHandle t = MLIR_GetValueType(ctx, v);
    return MLIR_GetTypeKind(ctx, t) == MLIR_TYPE_KIND_INTEGER ? (int)MLIR_GetTypeWidth(ctx, t) : 0;
}

// Forward decl: extract an integer llvm.mlir.constant's value (defined below).
bool const_int_val(MLIR_Context *ctx, MLIR_OpHandle op,
                          int64_t *val, uint8_t *is64);

// Helper: is `addop` an `llvm.add(base, zext(idx_i32))` (zext on either side)?
// On success fills *base (i64), *idx (i32) and *zop (the zext op).
static bool match_base_zext(MLIR_Context *ctx, MLIR_OpHandle addop,
                            MLIR_ValueHandle *base, MLIR_ValueHandle *idx,
                            MLIR_OpHandle *zop) {
    if (addop == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, addop) != OP_TYPE_LLVM_ADD) return false;
    if (MLIR_GetOpNumOperands(ctx, addop) != 2) return false;
    MLIR_ValueHandle a[2] = { MLIR_GetOpOperand(ctx, addop, 0),
                              MLIR_GetOpOperand(ctx, addop, 1) };
    for (int k = 0; k < 2; k++) {
        MLIR_OpHandle zdef = MLIR_GetValueDefiningOp(ctx, a[k]);
        if (zdef == MLIR_INVALID_HANDLE) continue;
        if (MLIR_GetOpType(ctx, zdef) != OP_TYPE_LLVM_ZEXT) continue;
        if (MLIR_GetOpNumOperands(ctx, zdef) != 1) continue;
        MLIR_ValueHandle src = MLIR_GetOpOperand(ctx, zdef, 0);
        if (int_type_bits(ctx, src) != 32) continue;   // UXTW reads 32 bits
        *base = a[1 - k];
        *idx  = src;
        *zop  = zdef;
        return true;
    }
    return false;
}

// Match the linmem-pointer spine feeding `P`. Two shapes are recognised
// (the second is the struct-field / static-offset case, where the lifter emits
// an extra `add ea, const`; see linmem_ptr in mlir_wasmssa_to_llvm.c):
//   off==0:  p = inttoptr( add(base, zext(idx)) )
//   off!=0:  p = inttoptr( add( add(base, zext(idx)), const ) )
// On success fills *base/*idx/*zop (the inner add's zext), *eop (the inner
// `base+zext` add), *pop (the inttoptr), *coff (the constant byte offset, 0 if
// none), and *oadd (the outer `+const` add to skip, INVALID if none). The whole
// spine collapses to `add Wtmp,Widx,#off ; Rt,[base,Wtmp,UXTW]` (off!=0) or a
// single `Rt,[base,Widx,UXTW]` (off==0). Folding the offset into the 32-bit
// index is sound: a valid wasm access has idx+off < memsize <= 2^32, so the
// 32-bit add never wraps, and UXTW(idx+off) == zext(idx)+off. coff/oadd may be
// NULL when the caller only needs base/idx.
static bool memfuse_match(MLIR_Context *ctx, MLIR_ValueHandle P,
                          MLIR_ValueHandle *base, MLIR_ValueHandle *idx,
                          MLIR_OpHandle *zop, MLIR_OpHandle *eop,
                          MLIR_OpHandle *pop, int64_t *coff,
                          MLIR_OpHandle *oadd) {
    if (coff) *coff = 0;
    if (oadd) *oadd = MLIR_INVALID_HANDLE;
    MLIR_OpHandle pdef = MLIR_GetValueDefiningOp(ctx, P);
    if (pdef == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, pdef) != OP_TYPE_LLVM_INTTOPTR) return false;
    if (MLIR_GetOpNumOperands(ctx, pdef) != 1) return false;
    MLIR_ValueHandle E = MLIR_GetOpOperand(ctx, pdef, 0);
    MLIR_OpHandle edef = MLIR_GetValueDefiningOp(ctx, E);
    if (edef == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, edef) != OP_TYPE_LLVM_ADD) return false;
    if (MLIR_GetOpNumOperands(ctx, edef) != 2) return false;
    // Shape 1: inttoptr(add(base, zext(idx))).
    if (match_base_zext(ctx, edef, base, idx, zop)) {
        *eop = edef;
        *pop = pdef;
        return true;
    }
    // Shape 2: inttoptr(add(add(base, zext(idx)), const)).
    MLIR_ValueHandle o[2] = { MLIR_GetOpOperand(ctx, edef, 0),
                              MLIR_GetOpOperand(ctx, edef, 1) };
    for (int k = 0; k < 2; k++) {
        MLIR_OpHandle cdef = MLIR_GetValueDefiningOp(ctx, o[k]);
        int64_t cv; uint8_t c64;
        if (cdef == MLIR_INVALID_HANDLE) continue;
        if (!const_int_val(ctx, cdef, &cv, &c64)) continue;
        MLIR_OpHandle xdef = MLIR_GetValueDefiningOp(ctx, o[1 - k]);
        if (!match_base_zext(ctx, xdef, base, idx, zop)) continue;
        *eop = xdef;        // inner base+zext add (skipped spine)
        *pop = pdef;
        if (coff) *coff = cv;
        if (oadd) *oadd = edef;   // outer +const add (skipped spine)
        return true;
    }
    return false;
}

// True if `op` materialises the address of the `__wasm_linmem_base` global
// (the i64 linear-memory base slot written by synth_start). Used to recognise
// the per-function base load so it can be pinned to the reserved x28 register
// instead of being reloaded from memory on every linmem access.
static bool is_linmem_base_addressof(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (op == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_MLIR_ADDRESSOF) return false;
    MLIR_AttributeHandle ga = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_NAME);
    if (ga == MLIR_INVALID_HANDLE) return false;
    string g = MLIR_GetAttributeAsString(ctx, ga);
    if (g.size > 0 && g.str[0] == '@') { g.str++; g.size--; }
    const char *target = "__wasm_linmem_base";
    size_t tlen = 18; // strlen("__wasm_linmem_base")
    return g.size == tlen && memcmp(g.str, target, tlen) == 0;
}

// True if `op` is `llvm.load` of `addressof @__wasm_linmem_base` (the linmem
// base load). On success *aof receives the addressof op (which can then also be
// skipped from emission, being single-use feeding only this load).
static bool is_linmem_base_load(MLIR_Context *ctx, MLIR_OpHandle op,
                                MLIR_OpHandle *aof) {
    if (op == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_LOAD) return false;
    if (MLIR_GetOpNumOperands(ctx, op) != 1) return false;
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
    if (!is_linmem_base_addressof(ctx, d)) return false;
    if (aof) *aof = d;
    return true;
}

// FP width of an f32/f64-typed value: 32, 64, or 0 if not a float type.
static int fp_width(MLIR_Context *ctx, MLIR_ValueHandle v) {
    MLIR_TypeHandle t = MLIR_GetValueType(ctx, v);
    if (MLIR_GetTypeKind(ctx, t) != MLIR_TYPE_KIND_FLOAT) return 0;
    uint32_t w = MLIR_GetTypeWidth(ctx, t);
    return (w == 32 || w == 64) ? (int)w : 0;
}

// LLVM FCmpPredicate (oeq=1,ogt=2,oge=3,olt=4,ole=5,one=6) -> ARM cond code
// after FCMP. Ordered predicates only (matches the wasm backend). -1 if
// unsupported.
static int fcmp_pred_to_cond(int64_t pred) {
    switch (pred) {
    case 1: return 0;   // oeq -> EQ
    case 2: return 12;  // ogt -> GT
    case 3: return 10;  // oge -> GE
    case 4: return 4;   // olt -> MI
    case 5: return 9;   // ole -> LS
    case 6: return 1;   // one -> NE
    default: return -1;
    }
}

// Type layout (mlir_llvm_type_layout.h) on aarch64: pointers are 8 bytes.
static unsigned a64_type_size(MLIR_Context *ctx, MLIR_TypeHandle ty) {
    return llvm_type_size(ctx, ty, 8);
}
static unsigned a64_type_align(MLIR_Context *ctx, MLIR_TypeHandle ty) {
    return llvm_type_align(ctx, ty, 8);
}
static unsigned a64_struct_field_offset(MLIR_Context *ctx, MLIR_TypeHandle sty,
                                        size_t fld) {
    return llvm_struct_field_offset(ctx, sty, fld, 8);
}

static bool func_has_body(MLIR_Context *ctx, MLIR_OpHandle fn) {
    return MLIR_GetOpNumRegions(ctx, fn) > 0 &&
           MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, fn, 0)) > 0;
}
// Map an LLVM-dialect icmp predicate (eq=0, ne=1, slt=2, sle=3, sgt=4,
// sge=5, ult=6, ule=7, ugt=8, uge=9) to an AArch64 condition code. -1 if
// out of range.
static int icmp_pred_to_cond(int64_t p) {
    switch (p) {
        case 0: return 0;   // eq  -> EQ
        case 1: return 1;   // ne  -> NE
        case 2: return 11;  // slt -> LT
        case 3: return 13;  // sle -> LE
        case 4: return 12;  // sgt -> GT
        case 5: return 10;  // sge -> GE
        case 6: return 3;   // ult -> CC/LO
        case 7: return 9;   // ule -> LS
        case 8: return 8;   // ugt -> HI
        case 9: return 2;   // uge -> CS/HS
        default: return -1;
    }
}

// ---------------------------------------------------------------------------
// Value -> stack-slot map (open addressing keyed by the SSA value handle).
// Step 2 uses a trivial "spill everything" allocator: each SSA value lives
// in its own 8-byte frame slot; operands are reloaded into scratch
// registers (x9/x10/x11) for each instruction and the result is stored
// back immediately. This is always correct regardless of value count and
// survives calls (no value is kept live in a register across an op). The
// real linear-scan allocator + materialised a64ssa vreg tier arrive in
// Step 3, where keeping values in registers actually pays off.
// ---------------------------------------------------------------------------

static size_t sm_hash(uintptr_t k) {
    k *= 0x9E3779B97F4A7C15ull;
    return (size_t)(k >> 32);
}

// Reload an operand value from its frame slot into register `rd`.
static bool load_value(MLIR_Context *ctx, MLIR_BlockHandle blk, SlotMap *sm,
                       MLIR_ValueHandle v, uint8_t rd) {
    int32_t slot;
    if (!sm_get(sm, v, &slot)) return false;
    emit_ldr_x_off(ctx, blk, rd, 31, (uint32_t)slot * 8u);
    return true;
}
// Store register `rd` into the frame slot for result value `v`.
static bool store_value(MLIR_Context *ctx, MLIR_BlockHandle blk, SlotMap *sm,
                        MLIR_ValueHandle v, uint8_t rd) {
    int32_t slot;
    if (!sm_get(sm, v, &slot)) return false;
    emit_str_x_off(ctx, blk, rd, 31, (uint32_t)slot * 8u);
    return true;
}

// ---------------------------------------------------------------------------
// Constant rematerialization (the wmir HOME_CONST analogue). An integer
// `llvm.mlir.constant` never occupies a frame slot or register: instead a
// `mov`-immediate is re-emitted at every use site. Identical constants cost no
// spill/reload and add no register pressure. Float constants are excluded (they
// keep a frame slot). A remat is byte-identical to the value the constant's own
// lowering would have produced, so it is purely a code-placement change.
// ---------------------------------------------------------------------------
typedef struct { uintptr_t key; int64_t val; uint8_t is64; } ConstEnt;
typedef struct { ConstEnt *t; size_t cap; size_t n; Arena *arena; } ConstMap;

static void cm_grow(ConstMap *m) {
    size_t ncap = m->cap ? m->cap * 2 : 64;
    ConstEnt *nt = (ConstEnt *)arena_alloc(m->arena, ncap * sizeof(ConstEnt));
    memset(nt, 0, ncap * sizeof(ConstEnt));
    for (size_t i = 0; i < m->cap; i++) {
        if (m->t[i].key == 0) continue;
        size_t j = sm_hash(m->t[i].key) & (ncap - 1);
        while (nt[j].key != 0) j = (j + 1) & (ncap - 1);
        nt[j] = m->t[i];
    }
    m->t = nt;
    m->cap = ncap;
}
static void cm_put(ConstMap *m, MLIR_ValueHandle k, int64_t val, uint8_t is64) {
    if ((m->n + 1) * 4 >= m->cap * 3) cm_grow(m);
    size_t mask = m->cap - 1;
    size_t i = sm_hash((uintptr_t)k) & mask;
    while (m->t[i].key != 0) {
        if (m->t[i].key == (uintptr_t)k) return;
        i = (i + 1) & mask;
    }
    m->t[i].key = (uintptr_t)k;
    m->t[i].val = val;
    m->t[i].is64 = is64;
    m->n++;
}
static bool cm_get(ConstMap *m, MLIR_ValueHandle k, int64_t *val, uint8_t *is64) {
    if (m->cap == 0) return false;
    size_t mask = m->cap - 1;
    size_t i = sm_hash((uintptr_t)k) & mask;
    while (m->t[i].key != 0) {
        if (m->t[i].key == (uintptr_t)k) {
            *val = m->t[i].val; *is64 = m->t[i].is64; return true;
        }
        i = (i + 1) & mask;
    }
    return false;
}

// True if `op` is an integer llvm.mlir.constant eligible for remat. Mirrors the
// integer branch of the llvm.mlir.constant lowering so the re-emitted immediate
// is byte-identical to the value that branch would have produced.
bool const_int_val(MLIR_Context *ctx, MLIR_OpHandle op,
                          int64_t *val, uint8_t *is64) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    if (MLIR_GetOpNumResults(ctx, op) != 1) return false;
    MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
    if (t == OP_TYPE_LLVM_MLIR_ZERO) {
        MLIR_TypeHandle rt = MLIR_GetValueType(ctx, res);
        MLIR_TypeKind k = MLIR_GetTypeKind(ctx, rt);
        if (k != MLIR_TYPE_KIND_INTEGER && k != MLIR_TYPE_KIND_LLVM_POINTER)
            return false;
        if (k == MLIR_TYPE_KIND_INTEGER && MLIR_GetTypeWidth(ctx, rt) > 64)
            return false;
        *val = 0;
        *is64 = type_is_gp64(ctx, res) ? 1 : 0;
        return true;
    }
    if (t != OP_TYPE_LLVM_MLIR_CONSTANT) return false;
    if (fp_width(ctx, res) != 0) return false;
    MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
    if (va == MLIR_INVALID_HANDLE) return false;
    *val = MLIR_GetAttributeInteger(ctx, va);
    *is64 = type_is_gp64(ctx, res) ? 1 : 0;
    return true;
}

// Recursively record every remat-eligible integer constant in `cm`.
static void build_const_map(MLIR_Context *ctx, ConstMap *cm,
                            MLIR_BlockHandle block) {
    size_t no = MLIR_GetBlockNumOps(ctx, block);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, block, i);
        int64_t v; uint8_t is64;
        if (const_int_val(ctx, op, &v, &is64))
            cm_put(cm, MLIR_GetOpResult(ctx, op, 0), v, is64);
        size_t ng = MLIR_GetOpNumRegions(ctx, op);
        for (size_t g = 0; g < ng; g++) {
            MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, op, g);
            size_t nbk = MLIR_GetRegionNumBlocks(ctx, rg);
            for (size_t b = 0; b < nbk; b++)
                build_const_map(ctx, cm, MLIR_GetRegionBlock(ctx, rg, b));
        }
    }
}

#define A64_FAIL(...) do { fprintf(stderr, __VA_ARGS__); return MLIR_INVALID_HANDLE; } while (0)

// ---------------------------------------------------------------------------
// Lowering context. The selector walks the `llvm` body and emits a flat CFG
// of `aarch64` blocks into `out_region`. `cur` is the block currently being
// appended to. `ok` is cleared (with a stderr diagnostic) on the first
// failure.
// ---------------------------------------------------------------------------
typedef struct { string name; uint32_t off; uint32_t size; } GlobalEnt;
typedef struct { GlobalEnt *e; size_t n; } GlobalMap;

static bool gmap_get(GlobalMap *g, string nm, uint32_t *out) {
    for (size_t i = 0; i < g->n; i++)
        if (g->e[i].name.size == nm.size &&
            memcmp(g->e[i].name.str, nm.str, nm.size) == 0) {
            *out = g->e[i].off; return true;
        }
    return false;
}

// Look up a global by its NUL-terminated name, returning its byte offset in
// the data blob and its size. Used by `synth_start` to locate the wasm
// linear-memory template / argc / argv slots.
static bool gmap_get_cstr(GlobalMap *g, const char *nm,
                          uint32_t *off, uint32_t *size) {
    size_t len = strlen(nm);
    for (size_t i = 0; i < g->n; i++)
        if (g->e[i].name.size == len &&
            memcmp(g->e[i].name.str, nm, len) == 0) {
            if (off)  *off  = g->e[i].off;
            if (size) *size = g->e[i].size;
            return true;
        }
    return false;
}

// x27 anchor offset: the byte offset within __data that x27 points at. The
// scalar wasm globals (__wasm_linmem_base, __wasm_argc/argv, __wasm_g0 the hot
// shadow-stack pointer, __wasm_mem_pages) are clustered at the very end of the
// data blob (the big linmem template precedes them), at offsets ~4.39 MB which
// do NOT fit a scaled imm12 from offset 0. We anchor x27 at the first such
// global (__wasm_linmem_base) so the rest sit at tiny positive deltas that fit.
static uint32_t gfuse_anchor(GlobalMap *gm) {
    uint32_t a = 0;
    if (gm && gmap_get_cstr(gm, "__wasm_linmem_base", &a, NULL)) return a;
    return 0;
}

// If `ptr` is the result of a single-use `llvm.mlir.addressof @G` where G is a
// data global whose byte offset, relative to the x27 anchor, fits the unsigned
// scaled imm12 range for access size `sz` (1/4/8), return true and set *off to
// that relative offset. Such a load/store folds to a single `ldr/str [x27,
// #off]`: x27 is the reserved globals-cluster base set once in synth_start
// (mirrors x28 = linmem base), so the wasm-global access drops from adrp+add+ldr
// (3 insns) to one. `uc` is the value use-count map; only single-use addressofs
// fold (else a sibling use would still need it). `__wasm_linmem_base` itself is
// excluded — its loads are owned by the x28 base-pin (a64_is_linmem_base_load).
static bool gfuse_match(MLIR_Context *ctx, GlobalMap *gm, SlotMap *uc,
                        MLIR_ValueHandle ptr, unsigned sz, uint32_t anchor,
                        uint32_t *off) {
    if (gm == NULL) return false;
    if (sz != 1 && sz != 4 && sz != 8) return false;
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, ptr);
    if (d == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, d) != OP_TYPE_LLVM_MLIR_ADDRESSOF) return false;
    MLIR_AttributeHandle ga = MLIR_GetOpAttr(ctx, d, MLIR_KEY_GLOBAL_NAME);
    if (ga == MLIR_INVALID_HANDLE) return false;
    string gnm = MLIR_GetAttributeAsString(ctx, ga);
    if (gnm.size > 0 && gnm.str[0] == '@') { gnm.str++; gnm.size--; }
    if (gnm.size == 18 && memcmp(gnm.str, "__wasm_linmem_base", 18) == 0)
        return false;       // owned by the x28 base-pin
    uint32_t o = 0;
    if (!gmap_get(gm, gnm, &o)) return false;       // must be a data global
    if (o < anchor) return false;                   // below the x27 anchor
    uint32_t rel = o - anchor;
    if ((rel & (sz - 1u)) != 0) return false;       // natural alignment
    if (rel / sz > 4095u) return false;             // scaled imm12 range
    int32_t c;
    if (!sm_get(uc, ptr, &c) || c != 1) return false;  // addressof single-use
    *off = rel;
    return true;
}

typedef struct {
    MLIR_Context     *ctx;
    SlotMap          *sm;
    MLIR_RegionHandle out_region;
    MLIR_BlockHandle  cur;
    string            sym;
    uint32_t          frame_size;
    SlotMap          *am;          // alloca result value -> byte offset in frame
    uint32_t          slot_bytes;  // size of the slot region (allocas sit above)
    GlobalMap        *gm;          // global symbol name -> byte offset in __data
    size_t            n_fixed;     // number of fixed (named) params of this func
    SlotMap          *rm;          // value -> home physical reg (x19..x28); NULL = none
    ConstMap         *cm;          // value -> remat integer constant; NULL = none
    SlotMap          *skip;        // op-result values whose ops are not lowered
                                   // (folded into a fused branch); NULL = none
    MLIR_OpHandle     fuse_root;   // icmp op lowered "cmp-only" (flags feed the
                                   // terminator's b.cond); INVALID = none
    SlotMap          *memfuse;     // inttoptr result value (a linmem host ptr
                                   // = base + zext(i32 idx)) whose zext/add/
                                   // inttoptr spine is folded into a register-
                                   // offset load/store [base, Widx, UXTW]; the
                                   // spine ops are in `skip`. NULL = none.
    SlotMap          *shiftfuse;   // llvm.add result value whose single-use
                                   // shl/mul-by-2^k operand is folded into a
                                   // shifted-register `add Rd,Ra,Rx,lsl #amt`;
                                   // the shl/mul op is in `skip`. NULL = none.
                                   // Map value = (amt<<1)|shift_operand_index.
    SlotMap          *gfuse;       // scalar-global addressof result value -> byte
                                   // offset (relative to the x27 anchor); the
                                   // load/store folds to a single `ldr/str [x27,
                                   // #off]` (x27 = reserved globals-cluster base).
                                   // The addressof is in skip/memspine. NULL=none.
    SlotMap          *addrfuse;    // load/store pointer that is a single-use
                                   // llvm.gep folded into an immediate or
                                   // scaled-register addressing mode. The gep
                                   // result is in skip/memspine. NULL = none.
    SlotMap          *selfuse;     // select result -> ARM cond when its single-use
                                   // icmp is lowered cmp-only directly into csel/cset.
    SlotMap          *sel_icmp;    // icmp result -> 1 when lowered cmp-only for select.
    bool              ok;
    // Byte offset of a 32-byte scratch area used by the fdot2 lowering to
    // park pointer/accumulator operands before clobbering x9/x10/x11.
    // `has_fdot` distinguishes a legitimate offset of 0 from "no intrinsic".
    uint32_t          dot_scratch;
    bool              has_fdot;
    SlotMap          *call_save_mask;
    int               call_save_ncaller;
    uint8_t           call_save_reg[16];
    uint32_t          call_save_off[16];
    bool              has_split_blocks;
    MLIR_ValueHandle  fp_d0_val;   // single-use f64 binop result held live in d0 for next store
} LowerCtx;

// mov xd, xn  (orr xd, xzr, xn). 64-bit; safe for our full-register slot model.
static void emit_mov_reg(MLIR_Context *ctx, MLIR_BlockHandle blk,
                         uint8_t rd, uint8_t rn) {
    if (rd == rn) return;
    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ORR_REG, rd, 31, rn, true);
}
// Single-instruction width extensions (replace movz+and / movz+lsl+asr triples).
// UXTW/SXTW are 2-register (rd,rn); SXTB/SXTH take sf to pick Wd/Xd.
static void emit_uxtw(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t rn) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_UXTW, a64_pack(rd, rn, 0, 0, 0, false, false, 0));
}
static void emit_sxtw(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t rn) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_SXTW, a64_pack(rd, rn, 0, 0, 0, false, false, 0));
}
static void emit_sxtb(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t rn, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_SXTB, a64_pack(rd, rn, 0, 0, 0, sf, false, 0));
}
static void emit_sxth(MLIR_Context *ctx, MLIR_BlockHandle blk,
                      uint8_t rd, uint8_t rn, bool sf) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_SXTH, a64_pack(rd, rn, 0, 0, 0, sf, false, 0));
}

// Allocation-aware operand read: returns the register holding `v`. If `v` has a
// home register, it is returned with no code emitted; otherwise `v` is loaded
// from its frame slot into `scratch`. With L->rm == NULL this is exactly the
// old `load_value(v, scratch)` path (byte-identical).
// Bool-returning remat-aware load of `v` into `dst` (home-reg mov, constant
// immediate, or frame-slot ldr). Returns false only when `v` has no home, no
// remat constant, and no frame slot (a genuine internal error). Used at sites
// that keep their own diagnostic.
static void emit_alloca_addr(LowerCtx *L, uint8_t rd, uint32_t addr, uint8_t sb) {
    if (addr <= 4095u) {
        emit_add_imm(L->ctx, L->cur, rd, sb, (uint16_t)addr, true);
    } else {
        emit_add_imm(L->ctx, L->cur, rd, sb, 0, true);
        emit_load_imm(L->ctx, L->cur, 17, (uint64_t)addr, true);
        emit_3reg(L->ctx, L->cur, OP_TYPE_AARCH64_ADD_REG, rd, rd, 17, true);
    }
}
static bool mat_into(LowerCtx *L, MLIR_ValueHandle v, uint8_t dst) {
    int32_t reg;
    if (L->rm && sm_get(L->rm, v, &reg)) {
        emit_mov_reg(L->ctx, L->cur, dst, (uint8_t)reg);
        return true;
    }
    int64_t cv; uint8_t c64;
    if (L->cm && cm_get(L->cm, v, &cv, &c64)) {
        emit_load_imm(L->ctx, L->cur, dst, (uint64_t)cv, c64 != 0);
        return true;
    }
    int32_t aoff;
    if (L->am && sm_get(L->am, v, &aoff)) {
        emit_alloca_addr(L, dst, L->slot_bytes + (uint32_t)aoff, 31);
        return true;
    }
    return load_value(L->ctx, L->cur, L->sm, v, dst);
}
static uint8_t use_val(LowerCtx *L, MLIR_ValueHandle v, uint8_t scratch) {
    int32_t reg;
    if (L->rm && sm_get(L->rm, v, &reg)) return (uint8_t)reg;
    int64_t cv; uint8_t c64;
    if (L->cm && cm_get(L->cm, v, &cv, &c64)) {
        emit_load_imm(L->ctx, L->cur, scratch, (uint64_t)cv, c64 != 0);
        return scratch;
    }
    int32_t aoff;
    if (L->am && sm_get(L->am, v, &aoff)) {
        emit_alloca_addr(L, scratch, L->slot_bytes + (uint32_t)aoff, 31);
        return scratch;
    }
    if (!load_value(L->ctx, L->cur, L->sm, v, scratch)) {
        fprintf(stderr, "llvm->aarch64: undefined operand in '%.*s'\n",
                (int)L->sym.size, L->sym.str);
        L->ok = false;
    }
    return scratch;
}
// Ensure value `v` is materialised in register `dst` (mov from its home reg,
// constant immediate, or ldr from its frame slot).
static void load_into(LowerCtx *L, MLIR_ValueHandle v, uint8_t dst) {
    if (!mat_into(L, v, dst)) {
        fprintf(stderr, "llvm->aarch64: undefined operand in '%.*s'\n",
                (int)L->sym.size, L->sym.str);
        L->ok = false;
    }
}
// Allocation-aware result target: the register the caller should write `v`'s
// result into (its home register if allocated, else `scratch`).
static uint8_t def_val(LowerCtx *L, MLIR_ValueHandle v, uint8_t scratch) {
    int32_t reg;
    if (L->rm && sm_get(L->rm, v, &reg)) return (uint8_t)reg;
    return scratch;
}
// Finalise `v`'s result, produced in register `produced`: allocated -> move
// into the home register if needed; spilled -> store to the frame slot. With
// L->rm == NULL this is exactly the old `store_value(v, produced)`.
static bool val_has_loc(LowerCtx *L, MLIR_ValueHandle v) {
    int32_t d;
    return (L->rm && sm_get(L->rm, v, &d)) || sm_get(L->sm, v, &d);
}
static void fin_val(LowerCtx *L, MLIR_ValueHandle v, uint8_t produced) {
    int32_t reg;
    if (L->rm && sm_get(L->rm, v, &reg)) {
        if ((uint8_t)reg != produced)
            emit_mov_reg(L->ctx, L->cur, (uint8_t)reg, produced);
        return;
    }
    if (!store_value(L->ctx, L->cur, L->sm, v, produced)) L->ok = false;
}

#define LFAIL(...) do { fprintf(stderr, __VA_ARGS__); L->ok = false; return; } while (0)

// True if `v` is a rematerialized integer constant that fits an AArch64 12-bit
// unsigned immediate (0..4095), so add/sub/cmp can fold it into their immediate
// form instead of materialising it into a scratch register. Negative or large
// constants fall back to the register form.
static bool operand_const_u12(LowerCtx *L, MLIR_ValueHandle v, uint16_t *imm) {
    int64_t cv; uint8_t c64;
    if (!L->cm || !cm_get(L->cm, v, &cv, &c64)) return false;
    uint64_t u = c64 ? (uint64_t)cv : (uint64_t)(uint32_t)cv;
    if (u > 0xFFFu) return false;
    *imm = (uint16_t)u;
    return true;
}

static bool operand_const_neg_u12(LowerCtx *L, MLIR_ValueHandle v, bool sf, uint16_t *imm) {
    int64_t cv; uint8_t c64;
    if (!L->cm || !cm_get(L->cm, v, &cv, &c64)) return false;
    int64_t sv = sf ? cv : (int64_t)(int32_t)cv;
    if (sv >= 0 || sv < -4095) return false;
    *imm = (uint16_t)(-sv);
    return true;
}

// Read the full integer value of a remat-constant operand (any magnitude).
static bool operand_const_any(LowerCtx *L, MLIR_ValueHandle v,
                              int64_t *cv, uint8_t *c64) {
    if (!L->cm) return false;
    return cm_get(L->cm, v, cv, c64);
}

// True if `v` is a rematerialized integer constant equal to zero. In that case
// the AArch64 zero register (wzr/xzr, encoding 31) can stand in for `v` as a
// DATA-SOURCE operand with no materialising `mov #0`. Only valid where register
// 31 denotes ZR -- i.e. a store transfer register (Rt) or an ALU/mov source --
// NOT where it denotes SP (an address base or add/sub Rn). Float constants are
// never in the ConstMap, so this only fires for integer zero.
static bool operand_is_zero(LowerCtx *L, MLIR_ValueHandle v) {
    int64_t cv; uint8_t c64;
    if (!L->cm || !cm_get(L->cm, v, &cv, &c64)) return false;
    return cv == 0;
}

// Operand read for a position where register 31 means ZR (store Rt / mov src):
// a zero remat-constant returns wzr/xzr (31) with no code; everything else is
// the ordinary `use_val`.
static uint8_t use_val_zr(LowerCtx *L, MLIR_ValueHandle v, uint8_t scratch) {
    if (operand_is_zero(L, v)) return 31;
    return use_val(L, v, scratch);
}

static MLIR_BlockHandle new_block(LowerCtx *L) {
    L->has_split_blocks = true;
    MLIR_BlockHandle b = MLIR_CreateBlock(L->ctx);
    MLIR_AppendRegionBlock(L->ctx, L->out_region, b);
    return b;
}

// True if `v`'s producing op already leaves the upper 32 bits of its 64-bit
// home/slot zero (all i32 results are produced in W-form data-processing
// instructions, W-form load/csel/cset, or the zero-extending casts, and spills
// are full 8-byte str/ldr). For such a source a `zext i32 -> i64` is a no-op, so
// it can be lowered as a plain copy (which copy-coalescing then elides) instead
// of an explicit UXTW. Conservative: an unrecognised or absent producer
// (function params, block args, sign-extends, index casts) keeps the UXTW.
static bool i32_src_zero_extended(MLIR_Context *ctx, MLIR_ValueHandle v) {
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) return false;
    switch (MLIR_GetOpType(ctx, d)) {
    case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB: case OP_TYPE_LLVM_MUL:
    case OP_TYPE_LLVM_SDIV: case OP_TYPE_LLVM_UDIV:
    case OP_TYPE_LLVM_SREM: case OP_TYPE_LLVM_UREM:
    case OP_TYPE_LLVM_AND: case OP_TYPE_LLVM_OR: case OP_TYPE_LLVM_XOR:
    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR:
    case OP_TYPE_LLVM_ICMP: case OP_TYPE_LLVM_ZEXT: case OP_TYPE_LLVM_TRUNC:
    case OP_TYPE_LLVM_SELECT: case OP_TYPE_LLVM_LOAD:
    case OP_TYPE_LLVM_INTTOPTR: case OP_TYPE_LLVM_PTRTOINT:
        return true;
    default:
        return false;
    }
}

// True when a `zext`/sub-width mask to `w` low bits is REDUNDANT because the
// source value already has every bit at/above position w clear. A byte/half/
// word `llvm.load` zero-extends to its declared width in hardware (ldrb/ldrh/
// ldr-w) and our slots keep that result zero-extended, so an i<=w load has bits
// >= w clear. Restricted to loads (unlike i32 W-form ops, generic i8/i16
// arithmetic does NOT clear the high bits, so masking those IS required).
static bool src_low_bits_clear(MLIR_Context *ctx, MLIR_ValueHandle v, int w) {
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, d) != OP_TYPE_LLVM_LOAD) return false;
    int lw = int_type_bits(ctx, v);
    return lw > 0 && lw <= w;
}

// Slot-to-slot copy (block-arg / phi resolution and yield forwarding).
static void copy_slot(LowerCtx *L, MLIR_ValueHandle src, MLIR_ValueHandle dst) {
    int64_t cv; uint8_t c64;
    if (L->cm && cm_get(L->cm, src, &cv, &c64)) {
        uint8_t r = 9;
        if (cv == 0) r = 31;                         // str xzr: no `mov #0`
        else emit_load_imm(L->ctx, L->cur, 9, (uint64_t)cv, c64 != 0);
        if (!store_value(L->ctx, L->cur, L->sm, dst, r))
            LFAIL("llvm->aarch64: undefined value in copy (%.*s)\n",
                  (int)L->sym.size, L->sym.str);
        return;
    }
    int32_t aoff;
    if (L->am && sm_get(L->am, src, &aoff)) {
        emit_alloca_addr(L, 9, L->slot_bytes + (uint32_t)aoff, 31);
        if (!store_value(L->ctx, L->cur, L->sm, dst, 9))
            LFAIL("llvm->aarch64: undefined value in copy (%.*s)\n",
                  (int)L->sym.size, L->sym.str);
        return;
    }
    if (!load_value(L->ctx, L->cur, L->sm, src, 9) ||
        !store_value(L->ctx, L->cur, L->sm, dst, 9))
        LFAIL("llvm->aarch64: undefined value in copy (%.*s)\n",
              (int)L->sym.size, L->sym.str);
}

// Emit the phi edge copies for successor `s` of branch `term` into L->cur:
// each successor operand is copied into the matching block-argument slot of
// the destination block. Under the spill-everything model every value (incl.
// block args) owns a stable frame slot, and a destination block-arg slot is
// always disjoint from any source-value slot, so these sequential memory
// copies need no parallel-copy / swap handling.
//
// With block-argument register homing (alloc_regs_cfg), some destination block
// args live in a reserved callee-saved register and some sources may live in a
// register too, so the edge becomes a genuine parallel copy over abstract
// locations (homed reg / remat constant / frame slot). Register destinations
// can form cycles (a homed arg whose source is another homed arg); these are
// broken with scratch x9. Frame-slot destinations are never the source of
// another copy (block-arg slots are disjoint from every source value's slot),
// so only register destinations ever participate in a cycle.
typedef enum { LK_REG, LK_SLOT, LK_CONST, LK_ALLOCA, LK_NONE } LocKind;
typedef struct { LocKind k; uint8_t reg; int32_t slot; int64_t cval; uint8_t c64; } Loc;

static Loc edge_src_loc(LowerCtx *L, MLIR_ValueHandle v) {
    Loc loc; int32_t r; int64_t cv; uint8_t c64; int32_t slot;
    if (L->rm && sm_get(L->rm, v, &r)) { loc.k = LK_REG; loc.reg = (uint8_t)r; return loc; }
    if (L->cm && cm_get(L->cm, v, &cv, &c64)) {
        loc.k = LK_CONST; loc.cval = cv; loc.c64 = c64; return loc;
    }
    if (L->am && sm_get(L->am, v, &slot)) { loc.k = LK_ALLOCA; loc.slot = slot; return loc; }
    if (sm_get(L->sm, v, &slot)) { loc.k = LK_SLOT; loc.slot = slot; return loc; }
    loc.k = LK_NONE; return loc;
}
static Loc edge_dst_loc(LowerCtx *L, MLIR_ValueHandle v) {
    Loc loc; int32_t r, slot;
    if (L->rm && sm_get(L->rm, v, &r)) { loc.k = LK_REG; loc.reg = (uint8_t)r; return loc; }
    if (sm_get(L->sm, v, &slot)) { loc.k = LK_SLOT; loc.slot = slot; return loc; }
    loc.k = LK_NONE; return loc;
}
static bool loc_eq(Loc a, Loc b) {
    if (a.k != b.k) return false;
    if (a.k == LK_REG) return a.reg == b.reg;
    if (a.k == LK_SLOT) return a.slot == b.slot;
    return false;                                 // constants are leaf sources
}
// Materialise source `s` into destination `d` (no aliasing assumptions). Frame
// slots are addressed relative to `sb` (normally sp/x31, but the >8-arg call
// path passes the saved original sp after lowering sp for the stack-arg area).
static void emit_loc_move(LowerCtx *L, Loc s, Loc d, uint8_t sb) {
    if (loc_eq(s, d)) return;
    if (d.k == LK_REG) {
        if (s.k == LK_REG) emit_mov_reg(L->ctx, L->cur, d.reg, s.reg);
        else if (s.k == LK_CONST) emit_load_imm(L->ctx, L->cur, d.reg, (uint64_t)s.cval, s.c64 != 0);
        else if (s.k == LK_ALLOCA) emit_alloca_addr(L, d.reg, L->slot_bytes + (uint32_t)s.slot, sb);
        else emit_ldr_x_off(L->ctx, L->cur, d.reg, sb, (uint32_t)s.slot * 8u);
    } else {                                       // d.k == LK_SLOT
        uint8_t r;
        if (s.k == LK_REG) r = s.reg;
        else if (s.k == LK_CONST) {
            if (s.cval == 0) r = 31;                  // str xzr: no `mov #0`
            else { emit_load_imm(L->ctx, L->cur, 9, (uint64_t)s.cval, s.c64 != 0); r = 9; }
        }
        else if (s.k == LK_ALLOCA) { emit_alloca_addr(L, 9, L->slot_bytes + (uint32_t)s.slot, sb); r = 9; }
        else { emit_ldr_x_off(L->ctx, L->cur, 9, sb, (uint32_t)s.slot * 8u); r = 9; }
        emit_str_x_off(L->ctx, L->cur, r, sb, (uint32_t)d.slot * 8u);
    }
}
// Resolve a parallel move: simultaneously move each src[k] into ds[k]. Register
// destinations can form cycles (broken with scratch x10); slot/const sources use
// x9 as transfer scratch (emit_loc_move). Slot locations are addressed relative
// to `sb`. `done[k]` may be pre-marked for identity moves. Used by the block-arg
// edge resolver, entry-param homing, and call-argument setup.
static void resolve_parallel(LowerCtx *L, Loc *src, Loc *ds, uint8_t *done,
                             size_t n, uint8_t sb) {
    size_t remaining = 0;
    for (size_t k = 0; k < n; k++)
        if (!done[k]) remaining++;
    while (remaining) {
        int progress = 0;
        for (size_t k = 0; k < n; k++) {
            if (done[k]) continue;
            int blocked = 0;                       // dst still read by a pending src?
            for (size_t j = 0; j < n; j++)
                if (!done[j] && j != k && loc_eq(src[j], ds[k])) { blocked = 1; break; }
            if (blocked) continue;
            emit_loc_move(L, src[k], ds[k], sb);
            done[k] = 1; remaining--; progress = 1;
        }
        if (progress) continue;
        // No progress => a cycle remains. Break one edge by saving its
        // destination into x10 (NOT x9 — emit_loc_move uses x9 as slot/const
        // scratch). Destinations may be registers OR frame slots, so load
        // whichever into x10 and redirect every pending reader of that
        // destination to x10. The broken cycle fully drains before the next
        // break, so a single x10 suffices even with multiple cycles.
        for (size_t k = 0; k < n; k++) {
            if (done[k]) continue;
            if (ds[k].k == LK_REG) emit_mov_reg(L->ctx, L->cur, 10, ds[k].reg);
            else emit_ldr_x_off(L->ctx, L->cur, 10, sb, (uint32_t)ds[k].slot * 8u);
            for (size_t j = 0; j < n; j++)
                if (!done[j] && loc_eq(src[j], ds[k])) {
                    src[j].k = LK_REG; src[j].reg = 10;
                }
            break;                                 // re-drain before next break
        }
    }
}
static void emit_edge_copies(LowerCtx *L, MLIR_OpHandle term, size_t s) {
    MLIR_BlockHandle dst = MLIR_GetOpSuccessor(L->ctx, term, s);
    size_t n = MLIR_GetOpNumSuccessorOperands(L->ctx, term, s);
    if (n == 0) return;
    // Fast path: no homing in this function -> all dsts are slots, no cycles,
    // byte-identical to the original sequential copy_slot loop.
    if (L->rm == NULL) {
        for (size_t k = 0; k < n; k++) {
            copy_slot(L, MLIR_GetOpSuccessorOperand(L->ctx, term, s, k),
                      MLIR_GetBlockArg(L->ctx, dst, k));
            if (!L->ok) return;
        }
        return;
    }
    Arena *ar = MLIR_GetArenaAllocator(L->ctx);
    Loc *src = (Loc *)arena_alloc(ar, n * sizeof(Loc));
    Loc *ds  = (Loc *)arena_alloc(ar, n * sizeof(Loc));
    uint8_t *done = (uint8_t *)arena_alloc(ar, n * sizeof(uint8_t));
    for (size_t k = 0; k < n; k++) {
        src[k] = edge_src_loc(L, MLIR_GetOpSuccessorOperand(L->ctx, term, s, k));
        ds[k]  = edge_dst_loc(L, MLIR_GetBlockArg(L->ctx, dst, k));
        if (src[k].k == LK_NONE || ds[k].k == LK_NONE)
            LFAIL("llvm->aarch64: undefined value in edge copy (%.*s)\n",
                  (int)L->sym.size, L->sym.str);
        done[k] = loc_eq(src[k], ds[k]) ? 1 : 0;   // identity copies are no-ops
    }
    resolve_parallel(L, src, ds, done, n, /*sb=*/31);
}

static void lower_op(LowerCtx *L, MLIR_OpHandle op);
static bool shiftfuse_decode(MLIR_Context *ctx, MLIR_OpHandle addop, SlotMap *sfm,
                             MLIR_ValueHandle *xv, MLIR_ValueHandle *av,
                             unsigned *amt);

// Lower every non-terminator op of `block` into the current CFG and return
// the block's terminator op (the caller interprets it).
static MLIR_OpHandle lower_block_ops(LowerCtx *L, MLIR_BlockHandle block) {
    size_t n = MLIR_GetBlockNumOps(L->ctx, block);
    if (n == 0) { L->ok = false; return MLIR_INVALID_HANDLE; }
    for (size_t i = 0; i + 1 < n; i++) {
        lower_op(L, MLIR_GetBlockOp(L->ctx, block, i));
        if (!L->ok) return MLIR_INVALID_HANDLE;
    }
    return MLIR_GetBlockOp(L->ctx, block, n - 1);
}

// The elements of a dense i32 array into `out` (capacity `cap`); returns count.
static size_t parse_i32_array(MLIR_Context *ctx, MLIR_AttributeHandle a, int32_t *out, size_t cap) {
    size_t n = MLIR_GetAttributeDenseSize(ctx, a);
    if (n > cap) n = cap;
    for (size_t i = 0; i < n; i++) out[i] = (int32_t)MLIR_GetAttributeDenseElement(ctx, a, i);
    return n;
}

// Load / store the wasmssa->llvm `__wasm_mem_pages` counter (when present).
static bool emit_load_wasm_mem_pages(LowerCtx *L, MLIR_BlockHandle blk, uint8_t rd) {
    uint32_t pages_off = 0;
    if (!L->gm || !gmap_get_cstr(L->gm, "__wasm_mem_pages", &pages_off, NULL))
        return false;
    MLIR_Context *ctx = L->ctx;
    uint32_t anchor = gfuse_anchor(L->gm);
    if (pages_off >= anchor) {
        uint32_t rel = pages_off - anchor;
        if ((rel & 3u) == 0 && rel / 4u <= 4095u) {
            emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDR_W, rd, 27, rel);
            return true;
        }
    }
    string tgt = str_from_cstr_view("linmem_template");
    emit_adrp_data(ctx, blk, rd, tgt, pages_off);
    emit_add_data_lo(ctx, blk, rd, rd, tgt, pages_off);
    emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDR_W, rd, rd, 0);
    return true;
}
static bool emit_store_wasm_mem_pages(LowerCtx *L, MLIR_BlockHandle blk, uint8_t val_rd) {
    uint32_t pages_off = 0;
    if (!L->gm || !gmap_get_cstr(L->gm, "__wasm_mem_pages", &pages_off, NULL))
        return false;
    MLIR_Context *ctx = L->ctx;
    uint32_t anchor = gfuse_anchor(L->gm);
    if (pages_off >= anchor) {
        uint32_t rel = pages_off - anchor;
        if ((rel & 3u) == 0 && rel / 4u <= 4095u) {
            emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_W, val_rd, 27, rel);
            return true;
        }
    }
    uint8_t base = 10;
    string tgt = str_from_cstr_view("linmem_template");
    emit_adrp_data(ctx, blk, base, tgt, pages_off);
    emit_add_data_lo(ctx, blk, base, base, tgt, pages_off);
    emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_W, val_rd, base, 0);
    return true;
}

// aarch64.vop kinds. Must match the encoder in mlir_aarch64_asm.c.
#define VOP_FMADD 0u
#define VOP_LDR_D 1u
#define VOP_LDR_Q 3u
#define VOP_FMLA  4u
#define VOP_INS   5u
#define VOP_FADDP 6u
#define VOP_MOVI  7u
#define VOP_DUP   9u
#define VOP_ADD12 10u  // add Xd, Xn, #imm12, lsl #12
#define VOP_LDR_D_POST 11u  // ldr Dt, [Xn], #simm9

static void emit_vop(MLIR_Context *ctx, MLIR_BlockHandle blk, unsigned kind,
                     uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra, uint32_t imm) {
    emit_i64(ctx, blk, OP_TYPE_AARCH64_VOP,
             a64_pack(rd, rn, rm, ra, kind, false, false, imm));
}

// Add `n` bytes to Xd. n == 0 is a no-op. Uses x11 only when n is not an
// imm12 or a shifted-imm12.
static void emit_add_bytes(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint8_t rd, int64_t n) {
    if (n <= 0) return;
    if (n <= 4095) {
        emit_add_imm(ctx, blk, rd, rd, (uint16_t)n, true);
        return;
    }
    if ((n & 4095) == 0 && (n >> 12) <= 4095) {
        emit_vop(ctx, blk, VOP_ADD12, rd, rd, 0, 0, (uint32_t)(n >> 12));
        return;
    }
    emit_load_imm(ctx, blk, 11, (uint64_t)n, true);
    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, rd, rd, 11, true);
}

// One fmla of the next two f64 elements. x9 = ptrA, x10 = ptrB.
// sa/sb are byte strides. acc is the destination V register (v.2d), and
// must not be v4/v5/v16 (those are temps). d6 is reserved for the init acc.
static void emit_fdot_pair(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           int64_t sa, int64_t sb, uint8_t acc) {
    if (sa == 8) {
        emit_vop(ctx, blk, VOP_LDR_Q, 4, 9, 0, 0, 0);
        emit_add_imm(ctx, blk, 9, 9, 16, true);
    } else if (sa == 0) {
        emit_vop(ctx, blk, VOP_LDR_D, 4, 9, 0, 0, 0);
        emit_vop(ctx, blk, VOP_DUP, 4, 4, 0, 0, 0);
    } else {
        emit_vop(ctx, blk, VOP_LDR_D, 4, 9, 0, 0, 0);
        emit_add_bytes(ctx, blk, 9, sa);
        emit_vop(ctx, blk, VOP_LDR_D, 16, 9, 0, 0, 0);
        emit_add_bytes(ctx, blk, 9, sa);
        emit_vop(ctx, blk, VOP_INS, 4, 16, 0, 0, 0);
    }
    if (sb == 0) {
        emit_vop(ctx, blk, VOP_LDR_D, 5, 10, 0, 0, 0);
        emit_vop(ctx, blk, VOP_DUP, 5, 5, 0, 0, 0);
    } else if ((sb & 7) == 0 && sb <= 32760) {
        emit_vop(ctx, blk, VOP_LDR_D, 5, 10, 0, 0, 0);
        emit_vop(ctx, blk, VOP_LDR_D, 16, 10, 0, 0, (uint32_t)sb);
        emit_vop(ctx, blk, VOP_INS, 5, 16, 0, 0, 0);
        emit_add_bytes(ctx, blk, 10, sb * 2);
    } else {
        emit_vop(ctx, blk, VOP_LDR_D, 5, 10, 0, 0, 0);
        emit_add_bytes(ctx, blk, 10, sb);
        emit_vop(ctx, blk, VOP_LDR_D, 16, 10, 0, 0, 0);
        emit_add_bytes(ctx, blk, 10, sb);
        emit_vop(ctx, blk, VOP_INS, 5, 16, 0, 0, 0);
    }
    emit_vop(ctx, blk, VOP_FMLA, acc, 4, 5, 0, 0);
}

// One scalar f64 step. x9/x10 are the pointers. td/ts are temp D regs,
// acc is the scalar accumulator (fmadd Dd, Dtd, Dts, Dacc).
static void emit_fdot_scalar_into(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                  int64_t sa, int64_t sb,
                                  uint8_t td, uint8_t ts, uint8_t acc) {
    if (sa == 8) emit_vop(ctx, blk, VOP_LDR_D_POST, td, 9, 0, 0, 8);
    else {
        emit_vop(ctx, blk, VOP_LDR_D, td, 9, 0, 0, 0);
        emit_add_bytes(ctx, blk, 9, sa);
    }
    emit_vop(ctx, blk, VOP_LDR_D, ts, 10, 0, 0, 0);
    emit_add_bytes(ctx, blk, 10, sb);
    emit_vop(ctx, blk, VOP_FMADD, acc, td, ts, acc, 0);
}

static void emit_fdot_scalar(MLIR_Context *ctx, MLIR_BlockHandle blk,
                             int64_t sa, int64_t sb) {
    // Vector-path tail: temps d4/d5, accumulator d7 (v0-v3 stay intact).
    emit_fdot_scalar_into(ctx, blk, sa, sb, 4, 5, 7);
}

// Strided dot product (A contiguous, B stride >= 16). Four independent
// scalar FMADD chains so the accumulator latency is hidden; each B stream
// lives in its own pointer so the strided loads don't serialize. x12-x15
// are borrowed from the allocatable pool and restored. x9=ptrA, x10=ptrB
// and d6=init are already set up by the caller.
static void emit_fdot_strided(LowerCtx *L, MLIR_ValueHandle res,
                              int64_t sb, int64_t trip) {
    MLIR_Context *ctx = L->ctx;
    uint32_t scr = L->dot_scratch;
    emit_str_x_off(ctx, L->cur, 12, 31, scr);
    emit_str_x_off(ctx, L->cur, 13, 31, scr + 8);
    emit_str_x_off(ctx, L->cur, 14, 31, scr + 16);
    emit_str_x_off(ctx, L->cur, 15, 31, scr + 24);
    emit_mov_reg(ctx, L->cur, 12, 10);
    emit_add_bytes(ctx, L->cur, 12, sb);
    emit_mov_reg(ctx, L->cur, 13, 10);
    emit_add_bytes(ctx, L->cur, 13, sb * 2);
    emit_mov_reg(ctx, L->cur, 14, 10);
    emit_add_bytes(ctx, L->cur, 14, sb * 3);
    emit_fmov_gp_v(ctx, L->cur, true, true, 2, 31);
    emit_fmov_gp_v(ctx, L->cur, true, true, 3, 31);
    emit_fmov_gp_v(ctx, L->cur, true, true, 4, 31);
    emit_fmov_gp_v(ctx, L->cur, true, true, 5, 31);
    emit_fmov_gp_v(ctx, L->cur, true, true, 7, 31);

    int64_t n4 = trip / 4;
    int rem = (int)(trip - n4 * 4);
    int64_t step = sb * 4;
    MLIR_BlockHandle done = new_block(L);
    MLIR_BlockHandle tailb = rem ? new_block(L) : done;
    if (n4 > 0) {
        MLIR_BlockHandle loopb = new_block(L);
        uint8_t ptrs[4];
        uint8_t accs[4];
        int i;
        ptrs[0] = 10; ptrs[1] = 12; ptrs[2] = 13; ptrs[3] = 14;
        accs[0] = 2;  accs[1] = 3;  accs[2] = 4;  accs[3] = 5;
        emit_load_imm(ctx, L->cur, 17, (uint64_t)n4, true);
        emit_b(ctx, L->cur, loopb);
        for (i = 0; i < 4; i++) {
            emit_vop(ctx, loopb, VOP_LDR_D_POST, 0, 9, 0, 0, 8);
            emit_vop(ctx, loopb, VOP_LDR_D, 1, ptrs[i], 0, 0, 0);
            emit_add_bytes(ctx, loopb, ptrs[i], step);
            emit_vop(ctx, loopb, VOP_FMADD, accs[i], 0, 1, accs[i], 0);
        }
        emit_sub_imm(ctx, loopb, 17, 17, 1, true);
        emit_cbnz(ctx, loopb, 17, true, loopb);
        emit_b(ctx, loopb, tailb);
    } else {
        emit_b(ctx, L->cur, tailb);
    }
    if (rem) {
        int i;
        for (i = 0; i < rem; i++)
            emit_fdot_scalar_into(ctx, tailb, 8, sb, 0, 1, 7);
        emit_b(ctx, tailb, done);
    }
    L->cur = done;
    emit_fp_binop(ctx, done, "fadd", 64, 2, 2, 3);
    emit_fp_binop(ctx, done, "fadd", 64, 2, 2, 4);
    emit_fp_binop(ctx, done, "fadd", 64, 2, 2, 5);
    emit_fp_binop(ctx, done, "fadd", 64, 2, 2, 7);
    emit_fp_binop(ctx, done, "fadd", 64, 2, 2, 6);
    emit_ldr_x_off(ctx, done, 12, 31, scr);
    emit_ldr_x_off(ctx, done, 13, 31, scr + 8);
    emit_ldr_x_off(ctx, done, 14, 31, scr + 16);
    emit_ldr_x_off(ctx, done, 15, 31, scr + 24);
    {
        uint8_t rd = def_val(L, res, 9);
        emit_fmov_gp_v(ctx, done, false, true, rd, 2);
        fin_val(L, res, rd);
    }
}

// Lower tinyc.aarch64.fdot2(ptrA, ptrB, strideA, strideB, trip, acc) -> f64.
// Strides and trip are constants. The loop uses only the reserved scratches
// x9/x10/x11/x17 and caller-saved V registers v0-v7, so it does not clobber
// a value the linear scan homed in the allocatable GP pool.
static void emit_fdot2(LowerCtx *L, MLIR_OpHandle op) {
    MLIR_Context *ctx = L->ctx;
    if (MLIR_GetOpNumOperands(ctx, op) != 6 || MLIR_GetOpNumResults(ctx, op) != 1) {
        LFAIL("llvm->aarch64: fdot2 arity\n");
    }
    if (!L->has_fdot) {
        LFAIL("llvm->aarch64: fdot2 without scratch frame\n");
    }
    int64_t sa = 0, sb = 0, trip = 0;
    uint8_t a64 = 0, b64 = 0, t64 = 0;
    if (!L->cm || !cm_get(L->cm, MLIR_GetOpOperand(ctx, op, 2), &sa, &a64) ||
        !cm_get(L->cm, MLIR_GetOpOperand(ctx, op, 3), &sb, &b64) ||
        !cm_get(L->cm, MLIR_GetOpOperand(ctx, op, 4), &trip, &t64)) {
        LFAIL("llvm->aarch64: fdot2 stride/trip are not constants\n");
    }
    if (sa < 0 || sb < 0 || trip < 0 || (sa & 7) || (sb & 7) || trip > 1000000000ll) {
        LFAIL("llvm->aarch64: fdot2 bad stride/trip\n");
    }
    MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
    uint32_t scr = L->dot_scratch;
    // Park the three runtime operands, then reload into fixed scratches.
    // use_val may itself write x9, so nothing live sits there yet.
    {
        uint8_t r = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        emit_str_x_off(ctx, L->cur, r, 31, scr);
        r = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 9);
        if (!L->ok) return;
        emit_str_x_off(ctx, L->cur, r, 31, scr + 8);
        r = use_val(L, MLIR_GetOpOperand(ctx, op, 5), 9);
        if (!L->ok) return;
        emit_str_x_off(ctx, L->cur, r, 31, scr + 16);
    }
    emit_ldr_x_off(ctx, L->cur, 9, 31, scr);
    emit_ldr_x_off(ctx, L->cur, 10, 31, scr + 8);
    emit_ldr_x_off(ctx, L->cur, 11, 31, scr + 16);
    emit_fmov_gp_v(ctx, L->cur, true, true, 6, 11);          // d6 = acc init
    // Strided B (matmul): four scalar FMADD streams beat a 2-wide fmla that
    // still has to gather B. Contiguous B stays on the fmla path below.
    if (sa == 8 && sb >= 16 && (sb % 8) == 0 &&
        sb <= (INT64_C(0x7fffffffffffffff) / 4)) {
        emit_fdot_strided(L, res, sb, trip);
        return;
    }
    emit_vop(ctx, L->cur, VOP_MOVI, 0, 0, 0, 0, 0);
    emit_vop(ctx, L->cur, VOP_MOVI, 1, 0, 0, 0, 0);
    emit_vop(ctx, L->cur, VOP_MOVI, 2, 0, 0, 0, 0);
    emit_vop(ctx, L->cur, VOP_MOVI, 3, 0, 0, 0, 0);
    emit_fmov_gp_v(ctx, L->cur, true, true, 7, 31);          // d7 = 0 (scalar tail)

    // 8-wide chunks (four independent v.2d accumulators) hide FMUL latency.
    // The leftover 0..7 elements are a few scalar/pair steps into v0/d7.
    int64_t n8 = trip / 8;
    int rem = (int)(trip - n8 * 8);

    MLIR_BlockHandle done = new_block(L);
    MLIR_BlockHandle tailb = rem ? new_block(L) : done;

    if (n8 > 0) {
        MLIR_BlockHandle loopb = new_block(L);
        emit_load_imm(ctx, L->cur, 17, (uint64_t)n8, true);
        emit_b(ctx, L->cur, loopb);
        emit_fdot_pair(ctx, loopb, sa, sb, 0);
        emit_fdot_pair(ctx, loopb, sa, sb, 1);
        emit_fdot_pair(ctx, loopb, sa, sb, 2);
        emit_fdot_pair(ctx, loopb, sa, sb, 3);
        emit_sub_imm(ctx, loopb, 17, 17, 1, true);
        emit_cbnz(ctx, loopb, 17, true, loopb);
        emit_b(ctx, loopb, tailb);
    } else {
        emit_b(ctx, L->cur, tailb);
    }
    if (rem) {
        int pairs = rem / 2;
        int sc = rem & 1;
        int p;
        for (p = 0; p < pairs; p++)
            emit_fdot_pair(ctx, tailb, sa, sb, 0);
        for (p = 0; p < sc; p++)
            emit_fdot_scalar(ctx, tailb, sa, sb);
        emit_b(ctx, tailb, done);
    }
    L->cur = done;
    emit_vop(ctx, done, VOP_FADDP, 0, 0, 0, 0, 0);
    emit_vop(ctx, done, VOP_FADDP, 1, 1, 0, 0, 0);
    emit_vop(ctx, done, VOP_FADDP, 2, 2, 0, 0, 0);
    emit_vop(ctx, done, VOP_FADDP, 3, 3, 0, 0, 0);
    emit_fp_binop(ctx, done, "fadd", 64, 0, 0, 1);
    emit_fp_binop(ctx, done, "fadd", 64, 0, 0, 2);
    emit_fp_binop(ctx, done, "fadd", 64, 0, 0, 3);
    emit_fp_binop(ctx, done, "fadd", 64, 0, 0, 7);
    emit_fp_binop(ctx, done, "fadd", 64, 0, 0, 6);
    uint8_t rd = def_val(L, res, 9);
    emit_fmov_gp_v(ctx, done, false, true, rd, 0);
    fin_val(L, res, rd);
}

static bool is_fdot2(MLIR_Context *ctx, MLIR_OpHandle op) {
    if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_CALL_INTRINSIC) return false;
    string nm = MLIR_GetCallee(ctx, op);
    return nm.size == 19 && memcmp(nm.str, "tinyc.aarch64.fdot2", 19) == 0;
}

static bool region_has_fdot(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t n = MLIR_GetBlockNumOps(ctx, blk);
        for (size_t i = 0; i < n; i++)
            if (is_fdot2(ctx, MLIR_GetBlockOp(ctx, blk, i))) return true;
    }
    return false;
}

// Fold a single-use llvm.gep used as a load/store pointer into one addressing
// mode. On success *idx is MLIR_INVALID_HANDLE for an immediate displacement
// (*imm bytes, aligned, scaled imm12) and a real value for
// `base + idx * stride [+ imm]`. *sxtw is true when the index is 32-bit
// (the addressing mode sign-extends it). *shift is 0 or log2(stride), and is
// only non-zero when it equals log2(sz). A non-zero *imm next to a dynamic
// index is applied with one add/sub-immediate into a scratch before the
// scaled access. Returns false when the gep does not fit; the caller then
// emits the address arithmetically.
// Extract byte offset of a pure constant-offset llvm.gep (no dynamic indices).
static bool gep_pure_const_off(MLIR_Context *ctx, MLIR_ValueHandle ptr,
                               MLIR_ValueHandle *outer_base, int64_t *off_out) {
    MLIR_OpHandle gop = MLIR_GetValueDefiningOp(ctx, ptr);
    if (!gop || MLIR_GetOpType(ctx, gop) != OP_TYPE_LLVM_GEP) return false;
    if (MLIR_GetOpNumOperands(ctx, gop) < 1 || MLIR_GetOpNumResults(ctx, gop) != 1)
        return false;
    MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_ELEM_TYPE);
    MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_RAW_CONSTANT_INDICES);
    if (eta == MLIR_INVALID_HANDLE || ria == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetAttributeDenseSize(ctx, ria) > 64) return false;
    MLIR_TypeHandle elem_ty = MLIR_GetAttributeTypeValue(ctx, eta);
    int32_t cidx[64];
    size_t n_idx = parse_i32_array(ctx, ria, cidx, 64);
    if (n_idx == 0) return false;
    int64_t off = 0;
    size_t op_idx = 1;
    MLIR_TypeHandle cur_ty = elem_ty;
    for (size_t i = 0; i < n_idx; i++) {
        bool is_dyn = (cidx[i] == (int32_t)0x80000000);
        unsigned stride;
        if (i == 0) {
            stride = a64_type_size(ctx, elem_ty);
        } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_STRUCT) {
            if (is_dyn || cidx[i] < 0) return false;
            unsigned foff = a64_struct_field_offset(ctx, cur_ty, (size_t)cidx[i]);
            cur_ty = MLIR_GetTypeLLVMStructField(ctx, cur_ty, (size_t)cidx[i]);
            off += (int64_t)foff;
            continue;
        } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_ARRAY) {
            MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, cur_ty);
            stride = a64_type_size(ctx, et);
            cur_ty = et;
        } else {
            return false;
        }
        if (stride == 0) { if (is_dyn) op_idx++; continue; }
        if (is_dyn) {
            if (op_idx >= MLIR_GetOpNumOperands(ctx, gop)) return false;
            MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, gop, op_idx++);
            MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, iv);
            int64_t cv; uint8_t c64;
            if (id == MLIR_INVALID_HANDLE || !const_int_val(ctx, id, &cv, &c64))
                return false;
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, iv)) == 4)
                cv = (int64_t)(int32_t)cv;
            if (cv > 4095 || cv < -4095) return false;
            off += cv * (int64_t)stride;
        } else if (cidx[i] != 0) {
            int64_t cst = cidx[i];
            if (cst > 4095 || cst < -4095) return false;
            off += cst * (int64_t)stride;
        }
    }
    *outer_base = MLIR_GetOpOperand(ctx, gop, 0);
    *off_out = off;
    return true;
}

static bool addrfuse_match(MLIR_Context *ctx, MLIR_ValueHandle ptr, unsigned sz,
                           SlotMap *chain_uc, SlotMap *chain_af,
                           MLIR_ValueHandle *base, MLIR_ValueHandle *idx,
                           int64_t *imm, unsigned *shift, bool *sxtw,
                           MLIR_ValueHandle *chained_out, int *n_chained_out) {
    *idx = MLIR_INVALID_HANDLE;
    *imm = 0;
    *shift = 0;
    *sxtw = false;
    if (n_chained_out) *n_chained_out = 0;
    if (sz != 1 && sz != 2 && sz != 4 && sz != 8) return false;
    MLIR_OpHandle gop = MLIR_GetValueDefiningOp(ctx, ptr);
    if (!gop || MLIR_GetOpType(ctx, gop) != OP_TYPE_LLVM_GEP) return false;
    if (MLIR_GetOpNumOperands(ctx, gop) < 1 || MLIR_GetOpNumResults(ctx, gop) != 1)
        return false;
    MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_ELEM_TYPE);
    MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, gop, MLIR_KEY_RAW_CONSTANT_INDICES);
    if (eta == MLIR_INVALID_HANDLE || ria == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetAttributeDenseSize(ctx, ria) > 64) return false;
    MLIR_TypeHandle elem_ty = MLIR_GetAttributeTypeValue(ctx, eta);
    int32_t cidx[64];
    size_t n_idx = parse_i32_array(ctx, ria, cidx, 64);
    if (n_idx == 0) return false;
    *base = MLIR_GetOpOperand(ctx, gop, 0);
    int64_t byte_const = 0;
    unsigned n_dyn = 0;
    unsigned dyn_stride = 0;
    size_t op_idx = 1;
    MLIR_TypeHandle cur_ty = elem_ty;
    for (size_t i = 0; i < n_idx; i++) {
        bool is_dyn = (cidx[i] == (int32_t)0x80000000);
        unsigned stride;
        if (i == 0) {
            stride = a64_type_size(ctx, elem_ty);
        } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_STRUCT) {
            if (is_dyn || cidx[i] < 0) return false;
            unsigned foff = a64_struct_field_offset(ctx, cur_ty, (size_t)cidx[i]);
            cur_ty = MLIR_GetTypeLLVMStructField(ctx, cur_ty, (size_t)cidx[i]);
            byte_const += (int64_t)foff;
            continue;
        } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_ARRAY) {
            MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, cur_ty);
            stride = a64_type_size(ctx, et);
            cur_ty = et;
        } else {
            return false;
        }
        if (stride == 0) continue;
        if (is_dyn) {
            if (op_idx >= MLIR_GetOpNumOperands(ctx, gop)) return false;
            MLIR_ValueHandle iv = MLIR_GetOpOperand(ctx, gop, op_idx++);
            MLIR_OpHandle id = MLIR_GetValueDefiningOp(ctx, iv);
            int64_t cv; uint8_t c64;
            if (id != MLIR_INVALID_HANDLE && const_int_val(ctx, id, &cv, &c64)) {
                if (a64_type_size(ctx, MLIR_GetValueType(ctx, iv)) == 4)
                    cv = (int64_t)(int32_t)cv;
                if (cv > 4095 || cv < -4095) return false;
                byte_const += cv * (int64_t)stride;
                continue;
            }
            if (n_dyn >= 1) return false;
            *idx = iv;
            dyn_stride = stride;
            n_dyn++;
        } else if (cidx[i] != 0) {
            int64_t cst = cidx[i];
            if (cst > 4095 || cst < -4095) return false;
            byte_const += cst * (int64_t)stride;
        }
    }
    // Walk through pure-constant base GEPs (e.g. `&ci->u.l.trap`, `&ra[2].tt_`,
    // or a same-block multi-use struct payload GEP `p1 + 16`) when the combined
    // offset still fits the addressing mode.
    if (n_dyn == 0 && (chain_uc != NULL || chain_af != NULL)) {
        int nch = 0;
        MLIR_BlockHandle gop_blk = MLIR_GetOpParentBlock(ctx, gop);
        while (nch < 4) {
            MLIR_ValueHandle ob = MLIR_INVALID_HANDLE;
            int64_t ooff = 0;
            bool stop_after = false;
            if (chain_uc) {
                int32_t uc1 = 0;
                if (!sm_get(chain_uc, *base, &uc1) || uc1 < 1) break;
                if (!gep_pure_const_off(ctx, *base, &ob, &ooff)) break;
                if (uc1 > 1) {
                    MLIR_OpHandle bop = MLIR_GetValueDefiningOp(ctx, *base);
                    if (!bop || MLIR_GetOpParentBlock(ctx, bop) != gop_blk) break;
                    if (ooff < 0 || (ooff % 8) != 0 || (uint64_t)ooff / 8u > 4095u) break;
                    stop_after = true;
                }
            } else {
                int32_t tg = 0;
                if (!sm_get(chain_af, *base, &tg) || (tg != 2 && tg != 3 && tg != 4)) break;
                if (tg == 3 || tg == 4) {
                    MLIR_OpHandle bop = MLIR_GetValueDefiningOp(ctx, *base);
                    if (!bop || MLIR_GetOpParentBlock(ctx, bop) != gop_blk) break;
                    stop_after = true;
                }
                if (!gep_pure_const_off(ctx, *base, &ob, &ooff)) break;
            }
            int64_t comb = byte_const + ooff;
            if (comb < 0 || (comb % (int64_t)sz) != 0 || (uint64_t)comb / sz > 4095u)
                break;
            if (chained_out) chained_out[nch] = *base;
            nch++;
            *base = ob;
            byte_const = comb;
            if (stop_after) break;
        }
        if (n_chained_out) *n_chained_out = nch;
    }
    if (n_dyn == 0) {
        if (byte_const < 0) return false;
        if ((byte_const % (int64_t)sz) != 0) return false;
        if ((uint64_t)byte_const / sz > 4095u) return false;
        *imm = byte_const;
        return true;
    }
    if (dyn_stride == 0 || (dyn_stride & (dyn_stride - 1u)) != 0) return false;
    unsigned sh = 0;
    while (sh < 32 && (1u << sh) != dyn_stride) sh++;
    if (sh >= 32) return false;
    unsigned lsh = sz == 8 ? 3u : sz == 4 ? 2u : sz == 2 ? 1u : 0u;
    if (sh != 0 && sh != lsh) return false;
    unsigned iw = a64_type_size(ctx, MLIR_GetValueType(ctx, *idx));
    if (iw != 4 && iw != 8) return false;
    if (byte_const > 4095 || byte_const < -4095) return false;
    *shift = sh;
    *sxtw = (iw == 4);
    *imm = byte_const;
    return true;
}

// Materialise `v` into its home register, or into a scratch that is not one of
// the registers already holding a sibling operand. A spilled reload must not
// land on a register that still has to be read by this same instruction.
static uint8_t use_avoiding(LowerCtx *L, MLIR_ValueHandle v,
                            const uint8_t *taken, int ntaken, bool zr) {
    int32_t reg;
    if (L->rm && sm_get(L->rm, v, &reg)) return (uint8_t)reg;
    if (zr && operand_is_zero(L, v)) return 31;
    uint8_t cands[4];
    cands[0] = 9; cands[1] = 10; cands[2] = 11; cands[3] = 16;
    for (int i = 0; i < 4; i++) {
        bool bad = false;
        for (int j = 0; j < ntaken; j++) if (cands[i] == taken[j]) bad = true;
        if (!bad) return use_val(L, v, cands[i]);
    }
    return use_val(L, v, 17);
}

// Emit the folded load or store. Returns true when `ptr` is in the addrfuse
// map (the access is emitted, or lowering has failed). `val` is the stored
// value; `res` is the load result. One of them is unused.
static bool emit_addrfuse_access(LowerCtx *L, MLIR_BlockHandle blk,
                                 MLIR_ValueHandle ptr, MLIR_ValueHandle val,
                                 MLIR_ValueHandle res, unsigned sz, bool store) {
    if (!L->addrfuse) return false;
    int32_t tag;
    if (!sm_get(L->addrfuse, ptr, &tag) || (tag != 1 && tag != 3)) return false;
    MLIR_Context *ctx = L->ctx;
    MLIR_ValueHandle base, idx;
    int64_t imm;
    unsigned shift;
    bool sxtw;
    if (!addrfuse_match(ctx, ptr, sz, NULL, tag == 3 ? NULL : L->addrfuse, &base, &idx, &imm, &shift, &sxtw, NULL, NULL)) {
        fprintf(stderr, "llvm->aarch64: addrfuse decode failed in '%.*s'\n",
                (int)L->sym.size, L->sym.str);
        L->ok = false;
        return true;
    }
    if (idx == MLIR_INVALID_HANDLE && L->am) {
        int32_t aoff;
        if (sm_get(L->am, base, &aoff)) {
            uint32_t sp_off = L->slot_bytes + (uint32_t)aoff + (uint32_t)imm;
            if ((sp_off % sz) == 0 && (sp_off / sz) <= 4095u) {
                uint8_t data = 0;
                if (store) {
                    data = use_val(L, val, 9);
                    if (!L->ok) return true;
                } else {
                    data = def_val(L, res, 9);
                }
                MLIR_OpType t = sz == 1 ? (store ? OP_TYPE_AARCH64_STRB_IMM : OP_TYPE_AARCH64_LDRB_IMM)
                              : sz == 2 ? (store ? OP_TYPE_AARCH64_STRH_IMM : OP_TYPE_AARCH64_LDRH_IMM)
                              : sz == 4 ? (store ? OP_TYPE_AARCH64_STR_W    : OP_TYPE_AARCH64_LDR_W)
                                        : (store ? OP_TYPE_AARCH64_STR_X    : OP_TYPE_AARCH64_LDR_X);
                emit_ldst_x(ctx, blk, t, data, 31, sp_off);
                if (!store) fin_val(L, res, data);
                return true;
            }
        }
    }
    uint8_t taken[3];
    int nt = 0;
    uint8_t data = 0;
    if (store) {
        data = use_avoiding(L, val, taken, nt, true);
        taken[nt++] = data;
    }
    uint8_t rn = use_avoiding(L, base, taken, nt, false);
    taken[nt++] = rn;
    uint8_t rm = 0;
    if (idx != MLIR_INVALID_HANDLE) {
        rm = use_avoiding(L, idx, taken, nt, false);
        taken[nt++] = rm;
    }
    if (!L->ok) return true;
    if (!store) data = def_val(L, res, 9);
    if (idx == MLIR_INVALID_HANDLE) {
        MLIR_OpType t = sz == 1 ? (store ? OP_TYPE_AARCH64_STRB_IMM : OP_TYPE_AARCH64_LDRB_IMM)
                      : sz == 2 ? (store ? OP_TYPE_AARCH64_STRH_IMM : OP_TYPE_AARCH64_LDRH_IMM)
                      : sz == 4 ? (store ? OP_TYPE_AARCH64_STR_W    : OP_TYPE_AARCH64_LDR_W)
                                : (store ? OP_TYPE_AARCH64_STR_X    : OP_TYPE_AARCH64_LDR_X);
        emit_ldst_x(ctx, blk, t, data, rn, (uint32_t)imm);
    } else {
        if (imm != 0) {
            // x17 is reserved scratch and is not used to materialise operands.
            if (imm > 0) emit_add_imm(ctx, blk, 17, rn, (uint16_t)imm, true);
            else         emit_sub_imm(ctx, blk, 17, rn, (uint16_t)(-imm), true);
            rn = 17;
        }
        emit_ldst_regoff(ctx, blk, data, rn, rm, sz, shift, sxtw, store);
    }
    if (!store) fin_val(L, res, data);
    (void)nt;
    return true;
}

// Lower a single non-terminator op into the current block / CFG.
// Classify direct non-variadic calls lowered inline at -O2 without clobbering
// caller-saved pool registers (uses only scratch x9..x11, x16, x17):
//   1 = memcpy/base_memcpy (const 0 <= n <= 64)
//   2 = memset/base_memset (const c == 0, const 0 <= n <= 64)
//   3 = memcmp/base_memcmp (8-byte word loop + byte tail)
//   4 = strcmp/base_strcmp
//   5 = strlen/base_strlen
//   6 = dynamic memcpy/base_memcpy
//   7 = memmove/base_memmove (16-byte load-before-store ldp/stp, exact for all overlaps)
//   8 = dynamic-size or non-zero memset/base_memset (16-byte stp loop + overlapping tails)
static int a64_inline_mem_kind(MLIR_Context *ctx, MLIR_OpHandle op,
                               ConstMap *cm, int64_t *n_out) {
    if (g_a64_opt_level < 2 || getenv("TINYC_NO_INLINE_MEM")) return 0;
    if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_CALL) return 0;
    MLIR_AttributeHandle callee = MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE);
    if (callee == MLIR_INVALID_HANDLE) return 0;
    MLIR_AttributeHandle vct = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VAR_CALLEE_TYPE);
    if (vct != MLIR_INVALID_HANDLE) {
        MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, vct);
        if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, ft))
            return 0;
    }
    string nm = MLIR_GetAttributeAsString(ctx, callee);
    if (nm.size > 0 && nm.str[0] == '@') { nm.str++; nm.size--; }
    size_t no = MLIR_GetOpNumOperands(ctx, op);
    if (no == 3) {
        bool is_mc = (nm.size == 6 && memcmp(nm.str, "memcpy", 6) == 0) ||
                     (nm.size == 11 && memcmp(nm.str, "base_memcpy", 11) == 0);
        bool is_ms = (nm.size == 6 && memcmp(nm.str, "memset", 6) == 0) ||
                     (nm.size == 11 && memcmp(nm.str, "base_memset", 11) == 0);
        bool is_cmp = (nm.size == 6 && memcmp(nm.str, "memcmp", 6) == 0) ||
                      (nm.size == 11 && memcmp(nm.str, "base_memcmp", 11) == 0);
        bool is_mv = (nm.size == 7 && memcmp(nm.str, "memmove", 7) == 0) ||
                     (nm.size == 12 && memcmp(nm.str, "base_memmove", 12) == 0);
        if (is_mc || is_ms) {
            int64_t n_imm = -1; uint8_t n64 = 0;
            if (cm && cm_get(cm, MLIR_GetOpOperand(ctx, op, 2), &n_imm, &n64) &&
                n_imm >= 0 && n_imm <= 64) {
                if (is_ms) {
                    int64_t c_imm = -1; uint8_t c64 = 0;
                    if (cm_get(cm, MLIR_GetOpOperand(ctx, op, 1), &c_imm, &c64) &&
                        (c_imm & 0xff) == 0) {
                        if (n_out) *n_out = n_imm;
                        return 2;
                    }
                } else {
                    if (n_out) *n_out = n_imm;
                    return 1;
                }
            }
            unsigned nsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2)));
            if (nsz == 8 || nsz == 4) return is_mc ? 6 : 8;
            return 0;
        }
        if (is_mv) {
            unsigned nsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2)));
            if (nsz == 8 || nsz == 4) return 7;
            return 0;
        }
        if (is_cmp) {
            unsigned nsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2)));
            if (nsz == 8 || nsz == 4) return 3;
        }
    } else if (no == 2) {
        if ((nm.size == 6 && memcmp(nm.str, "strcmp", 6) == 0) ||
            (nm.size == 11 && memcmp(nm.str, "base_strcmp", 11) == 0))
            return 4;
    } else if (no == 1) {
        if ((nm.size == 6 && memcmp(nm.str, "strlen", 6) == 0) ||
            (nm.size == 11 && memcmp(nm.str, "base_strlen", 11) == 0))
            return 5;
    }
    return 0;
}

typedef struct { uint64_t m; int s; bool add; } A64MagicU;
typedef struct { int64_t m; int s; bool add; } A64MagicS;

static A64MagicU a64_magicu64(uint64_t d) {
    uint64_t nc = (~0ULL) - ((~0ULL - d) % d);
    int p = 63;
    uint64_t q1 = (1ULL << 63) / nc, r1 = (1ULL << 63) - q1 * nc;
    uint64_t q2 = ((1ULL << 63) - 1) / d, r2 = ((1ULL << 63) - 1) - q2 * d;
    bool add = false;
    uint64_t delta;
    do {
        p++;
        if (r1 >= nc - r1) { q1 = 2 * q1 + 1; r1 = 2 * r1 - nc; }
        else               { q1 = 2 * q1;     r1 = 2 * r1; }
        if (r2 + 1 >= d - r2) {
            if (q2 >= (1ULL << 63) - 1) add = true;
            q2 = 2 * q2 + 1; r2 = 2 * r2 + 1 - d;
        } else {
            if (q2 >= (1ULL << 63)) add = true;
            q2 = 2 * q2; r2 = 2 * r2 + 1;
        }
        delta = d - 1 - r2;
    } while (p < 128 && (q1 < delta || (q1 == delta && r1 == 0)));
    A64MagicU res = { q2 + 1, p - 64, add };
    return res;
}

static A64MagicU a64_magicu32(uint32_t d) {
    uint32_t nc = (~0U) - ((~0U - d) % d);
    int p = 31;
    uint32_t q1 = (1U << 31) / nc, r1 = (1U << 31) - q1 * nc;
    uint32_t q2 = ((1U << 31) - 1) / d, r2 = ((1U << 31) - 1) - q2 * d;
    bool add = false;
    uint32_t delta;
    do {
        p++;
        if (r1 >= nc - r1) { q1 = 2 * q1 + 1; r1 = 2 * r1 - nc; }
        else               { q1 = 2 * q1;     r1 = 2 * r1; }
        if (r2 + 1 >= d - r2) {
            if (q2 >= (1U << 31) - 1) add = true;
            q2 = 2 * q2 + 1; r2 = 2 * r2 + 1 - d;
        } else {
            if (q2 >= (1U << 31)) add = true;
            q2 = 2 * q2; r2 = 2 * r2 + 1;
        }
        delta = d - 1 - r2;
    } while (p < 64 && (q1 < delta || (q1 == delta && r1 == 0)));
    A64MagicU res = { (uint32_t)(q2 + 1), p - 32, add };
    return res;
}

static A64MagicS a64_magics64(int64_t d) {
    uint64_t ad = (uint64_t)d;
    uint64_t t = (1ULL << 63);
    uint64_t anc = t - 1 - (t % ad);
    int p = 63;
    uint64_t q1 = (1ULL << 63) / anc, r1 = (1ULL << 63) - q1 * anc;
    uint64_t q2 = (1ULL << 63) / ad,  r2 = (1ULL << 63) - q2 * ad;
    uint64_t delta;
    do {
        p++;
        q1 = 2 * q1; r1 = 2 * r1;
        if (r1 >= anc) { q1++; r1 -= anc; }
        q2 = 2 * q2; r2 = 2 * r2;
        if (r2 >= ad)  { q2++; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0));
    uint64_t m = q2 + 1;
    A64MagicS res = { (int64_t)m, p - 64, (int64_t)m < 0 };
    return res;
}

static A64MagicS a64_magics32(int32_t d) {
    uint32_t ad = (uint32_t)d;
    uint32_t t = (1U << 31);
    uint32_t anc = t - 1 - (t % ad);
    int p = 31;
    uint32_t q1 = (1U << 31) / anc, r1 = (1U << 31) - q1 * anc;
    uint32_t q2 = (1U << 31) / ad,  r2 = (1U << 31) - q2 * ad;
    uint32_t delta;
    do {
        p++;
        q1 = 2 * q1; r1 = 2 * r1;
        if (r1 >= anc) { q1++; r1 -= anc; }
        q2 = 2 * q2; r2 = 2 * r2;
        if (r2 >= ad)  { q2++; r2 -= ad; }
        delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0));
    uint32_t m = q2 + 1;
    A64MagicS res = { (int32_t)m, p - 32, (int32_t)m < 0 };
    return res;
}

// Emit constant-divisor quotient into `qreg` (`qreg` may alias `rd`; uses x10/x11
// as scratch and leaves `r0` intact when `qreg != r0`). Returns true if emitted.
static bool emit_const_div_quot(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                bool is_signed, bool sf, uint8_t qreg,
                                uint8_t r0, int64_t d) {
    unsigned bits = sf ? 64u : 32u;
    if (is_signed) {
        int64_t sd = sf ? d : (int64_t)(int32_t)d;
        if (sd <= 1) return false;
        if (((uint64_t)sd & ((uint64_t)sd - 1u)) == 0) {
            unsigned k = 0;
            while ((1ull << k) < (uint64_t)sd) k++;
            if (k >= 1 && k < bits - 1) {
                if (k == 1) {
                    emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 10, r0, (uint8_t)(bits - 1), sf);
                } else {
                    emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_ASR_IMM, 10, r0, (uint8_t)(bits - 1), sf);
                    emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 10, 10, (uint8_t)(bits - k), sf);
                }
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 10, r0, 10, sf);
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_ASR_IMM, qreg, 10, (uint8_t)k, sf);
                return true;
            }
            return false;
        }
        if (sf) {
            A64MagicS ms = a64_magics64(sd);
            if (ms.s < 0 || ms.s >= 63) return false;
            emit_load_imm(ctx, blk, 11, (uint64_t)ms.m, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_SMULH, 10, r0, 11, true);
            if (ms.add) emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 10, 10, r0, true);
            if (ms.s > 0) emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_ASR_IMM, 10, 10, (uint8_t)ms.s, true);
            emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 11, 10, 63, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, qreg, 10, 11, true);
            return true;
        } else {
            A64MagicS ms = a64_magics32((int32_t)sd);
            if (ms.s < 0 || ms.s >= 31) return false;
            emit_sxtw(ctx, blk, 10, r0);
            emit_load_imm(ctx, blk, 11, (uint64_t)(int64_t)(int32_t)ms.m, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_MUL, 10, 10, 11, true);
            if (!ms.add) {
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_ASR_IMM, 10, 10, (uint8_t)(32 + ms.s), true);
            } else {
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_ASR_IMM, 10, 10, 32, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 10, 10, r0, false);
                if (ms.s > 0) emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_ASR_IMM, 10, 10, (uint8_t)ms.s, false);
            }
            emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 11, 10, 31, false);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, qreg, 10, 11, false);
            return true;
        }
    } else {
        uint64_t ud = sf ? (uint64_t)d : (uint64_t)(uint32_t)d;
        if (ud <= 1) return false;
        if ((ud & (ud - 1u)) == 0) {
            unsigned k = 0;
            while ((1ull << k) < ud) k++;
            if (k >= 1 && k < bits) {
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, qreg, r0, (uint8_t)k, sf);
                return true;
            }
            return false;
        }
        if (sf) {
            A64MagicU mu = a64_magicu64(ud);
            if (mu.s < 0 || mu.s >= 64 || (mu.add && mu.s < 1)) return false;
            emit_load_imm(ctx, blk, 11, mu.m, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_UMULH, 10, r0, 11, true);
            if (mu.add) {
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_SUB_REG, 11, r0, 10, true);
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 11, 11, 1, true);
                if (mu.s > 1) {
                    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 10, 10, 11, true);
                    emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, qreg, 10, (uint8_t)(mu.s - 1), true);
                } else {
                    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, qreg, 10, 11, true);
                }
            } else if (mu.s > 0) {
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, qreg, 10, (uint8_t)mu.s, true);
            } else {
                emit_mov_reg(ctx, blk, qreg, 10);
            }
            return true;
        } else {
            A64MagicU mu = a64_magicu32((uint32_t)ud);
            if (mu.s < 0 || mu.s >= 32 || (mu.add && mu.s < 1)) return false;
            emit_uxtw(ctx, blk, 10, r0);
            emit_load_imm(ctx, blk, 11, (uint64_t)(uint32_t)mu.m, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_MUL, 10, 10, 11, true);
            if (!mu.add) {
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, qreg, 10, (uint8_t)(32 + mu.s), true);
            } else {
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 10, 10, 32, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_SUB_REG, 11, r0, 10, false);
                emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, 11, 11, 1, false);
                if (mu.s > 1) {
                    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 10, 10, 11, false);
                    emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSR_IMM, qreg, 10, (uint8_t)(mu.s - 1), false);
                } else {
                    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, qreg, 10, 11, false);
                }
            }
            return true;
        }
    }
}

static bool ssa_is_nonneg32(LowerCtx *L, MLIR_ValueHandle v) {
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(L->ctx, v);
    if (d == MLIR_INVALID_HANDLE) return false;
    MLIR_OpType st = MLIR_GetOpType(L->ctx, d);
    if (st == OP_TYPE_LLVM_ZEXT) {
        int sw = int_type_bits(L->ctx, MLIR_GetOpOperand(L->ctx, d, 0));
        return sw > 0 && sw <= 31;
    }
    if (st == OP_TYPE_LLVM_AND && L->cm) {
        int64_t cv = 0; uint8_t c64 = 0;
        if ((cm_get(L->cm, MLIR_GetOpOperand(L->ctx, d, 1), &cv, &c64) ||
             cm_get(L->cm, MLIR_GetOpOperand(L->ctx, d, 0), &cv, &c64)) &&
            ((uint64_t)cv & 0xffffffffull) <= 0x7fffffffull)
            return true;
    }
    if (st == OP_TYPE_LLVM_LSHR && L->cm) {
        int64_t cv = 0; uint8_t c64 = 0;
        if (cm_get(L->cm, MLIR_GetOpOperand(L->ctx, d, 1), &cv, &c64) && cv >= 1 && cv < 32)
            return true;
    }
    return false;
}

static void lower_op(LowerCtx *L, MLIR_OpHandle op) {
    MLIR_Context     *ctx = L->ctx;
    MLIR_BlockHandle  blk = L->cur;
    SlotMap          *sm  = L->sm;
    MLIR_OpType       ty  = MLIR_GetOpType(ctx, op);
    // The op's name, for diagnostics.
    #define ON_ARGS (int)MLIR_GetOpTypeName(ctx, ty).size, MLIR_GetOpTypeName(ctx, ty).str

    switch (ty) {
    case OP_TYPE_LLVM_MLIR_CONSTANT: {
        MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
        if (va == MLIR_INVALID_HANDLE || MLIR_GetOpNumResults(ctx, op) != 1)
            LFAIL("llvm->aarch64: malformed llvm.mlir.constant\n");
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int fw = fp_width(ctx, res);
        // Integer constants are rematerialized at each use (no slot/reg/def);
        // see ConstMap. Only float constants still need a def here.
        if (!fw) return;
        uint8_t rd = def_val(L, res, 9);
        // Float constant: materialise the IEEE bit pattern into a GP slot.
        double d = MLIR_GetAttributeFloat(ctx, va);
        uint64_t bits = 0;
        if (fw == 32) { float f = (float)d; uint32_t b32;
                        memcpy(&b32, &f, 4); bits = b32; }
        else          { memcpy(&bits, &d, 8); }
        emit_load_imm(ctx, blk, rd, bits, /*sf=*/true);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_ADD: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sf = type_is_gp64(ctx, res);
        MLIR_ValueHandle xv, av; unsigned amt;
        if (shiftfuse_decode(ctx, op, L->shiftfuse, &xv, &av, &amt)) {
            // add Rd, Ra, Rx, lsl #amt  (the shl/mul op is skipped).
            uint8_t ra = use_val(L, av, 9);
            uint8_t rx = use_val(L, xv, 10);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_add_reg_lsl(ctx, blk, rd, ra, rx, (uint8_t)amt, sf);
            fin_val(L, res, rd);
            return;
        }
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        uint16_t imm;
        if (operand_const_u12(L, a1, &imm) || operand_const_u12(L, a0, &imm)) {
            // add is commutative: fold whichever operand is a small constant,
            // keeping the other in a register.
            MLIR_ValueHandle rv = operand_const_u12(L, a1, &imm) ? a0 : a1;
            uint8_t r = use_val(L, rv, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_add_imm(ctx, blk, rd, r, imm, sf);
            fin_val(L, res, rd);
        } else if (operand_const_neg_u12(L, a1, sf, &imm) || operand_const_neg_u12(L, a0, sf, &imm)) {
            MLIR_ValueHandle rv = operand_const_neg_u12(L, a1, sf, &imm) ? a0 : a1;
            uint8_t r = use_val(L, rv, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_sub_imm(ctx, blk, rd, r, imm, sf);
            fin_val(L, res, rd);
        } else {
            uint8_t r0 = use_val(L, a0, 9);
            uint8_t r1 = use_val(L, a1, 10);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, rd, r0, r1, sf);
            fin_val(L, res, rd);
        }
        break;
    }

    case OP_TYPE_LLVM_SUB: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sf = type_is_gp64(ctx, res);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        uint16_t imm;
        if (operand_const_u12(L, a1, &imm)) {   // sub is not commutative
            uint8_t r0 = use_val(L, a0, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_sub_imm(ctx, blk, rd, r0, imm, sf);
            fin_val(L, res, rd);
        } else if (operand_const_neg_u12(L, a1, sf, &imm)) {
            uint8_t r0 = use_val(L, a0, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_add_imm(ctx, blk, rd, r0, imm, sf);
            fin_val(L, res, rd);
        } else {
            uint8_t r0 = use_val_zr(L, a0, 9);
            uint8_t r1 = use_val(L, a1, 10);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_SUB_REG, rd, r0, r1, sf);
            fin_val(L, res, rd);
        }
        break;
    }

    case OP_TYPE_LLVM_MUL: {
        // Strength-reduce mul by a constant: x*0 -> 0, x*1 -> copy,
        // x*2^k -> lsl #k. Other constants / non-constant keep register mul.
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sf = type_is_gp64(ctx, res);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        int64_t cv; uint8_t c64;
        MLIR_ValueHandle rv = MLIR_INVALID_HANDLE;   // non-constant operand
        bool have_c = false;
        if (!getenv("TINYC_NO_MUL_STRENGTH")) {
            if (operand_const_any(L, a1, &cv, &c64))      { rv = a0; have_c = true; }
            else if (operand_const_any(L, a0, &cv, &c64)) { rv = a1; have_c = true; }
        }
        uint64_t uc = have_c ? (sf ? (uint64_t)cv : (uint64_t)(uint32_t)cv) : 0;
        if (have_c && uc == 0) {
            uint8_t rd = def_val(L, res, 9);
            emit_load_imm(ctx, blk, rd, 0, sf);
            fin_val(L, res, rd);
        } else if (have_c && uc == 1) {
            uint8_t r = use_val(L, rv, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            // i32 result must keep the upper 32 bits zero (the W-form mul did);
            // a 64-bit mov would not, breaking downstream zext elision.
            if (sf) emit_mov_reg(ctx, blk, rd, r);
            else    emit_uxtw(ctx, blk, rd, r);
            fin_val(L, res, rd);
        } else if (have_c && uc >= 2 && (uc & (uc - 1)) == 0) {
            uint8_t k = 0; while ((uc >> k) != 1u) k++;
            uint8_t r = use_val(L, rv, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_shift_imm(ctx, blk, OP_TYPE_AARCH64_LSL_IMM, rd, r, k, sf);
            fin_val(L, res, rd);
        } else if (have_c && g_a64_opt_level >= 1 &&
                   uc == (sf ? ~0ull : 0xffffffffull)) {
            uint8_t r = use_val(L, rv, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_SUB_REG, rd, 31, r, sf);
            fin_val(L, res, rd);
        } else {
            uint8_t r0 = use_val(L, a0, 9);
            uint8_t r1 = use_val(L, a1, 10);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_MUL, rd, r0, r1, sf);
            fin_val(L, res, rd);
        }
        break;
    }

    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR: case OP_TYPE_LLVM_ASHR: {
        // Constant-amount shift -> immediate shift (no scratch mov of the count).
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sf = type_is_gp64(ctx, res);
        MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, op, 1);
        uint8_t ds = sf ? 64 : 32;
        int64_t cv; uint8_t c64;
        bool have_c = !getenv("TINYC_NO_MUL_STRENGTH") &&
                      operand_const_any(L, a1, &cv, &c64);
        uint64_t sh = have_c ? (uint64_t)cv : 0;
        if (have_c && sh != 0 && sh < ds) {
            uint8_t r = use_val(L, a0, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            MLIR_OpType it = ty == OP_TYPE_LLVM_SHL ? OP_TYPE_AARCH64_LSL_IMM
                           : ty == OP_TYPE_LLVM_LSHR ? OP_TYPE_AARCH64_LSR_IMM
                                                    : OP_TYPE_AARCH64_ASR_IMM;
            emit_shift_imm(ctx, blk, it, rd, r, (uint8_t)sh, sf);
            fin_val(L, res, rd);
        } else if (have_c && sh == 0) {
            uint8_t r = use_val(L, a0, 9);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            if (sf) emit_mov_reg(ctx, blk, rd, r);
            else    emit_uxtw(ctx, blk, rd, r);
            fin_val(L, res, rd);
        } else {
            uint8_t r0 = use_val(L, a0, 9);
            uint8_t r1 = use_val(L, a1, 10);
            if (!L->ok) return;
            uint8_t rd = def_val(L, res, 9);
            MLIR_OpType rt = ty == OP_TYPE_LLVM_SHL ? OP_TYPE_AARCH64_LSL_REG
                           : ty == OP_TYPE_LLVM_LSHR ? OP_TYPE_AARCH64_LSR_REG
                                                    : OP_TYPE_AARCH64_ASR_REG;
            emit_3reg(ctx, blk, rt, rd, r0, r1, sf);
            fin_val(L, res, rd);
        }
        break;
    }

    case OP_TYPE_LLVM_SDIV: case OP_TYPE_LLVM_UDIV:
    case OP_TYPE_LLVM_AND: case OP_TYPE_LLVM_OR: case OP_TYPE_LLVM_XOR: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sf = type_is_gp64(ctx, res);
        if ((ty == OP_TYPE_LLVM_SDIV || ty == OP_TYPE_LLVM_UDIV) && g_a64_opt_level >= 1) {
            int64_t d = 0; uint8_t dc64 = 0;
            if (operand_const_any(L, MLIR_GetOpOperand(ctx, op, 1), &d, &dc64)) {
                uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
                if (!L->ok) return;
                uint8_t rd = def_val(L, res, 9);
                if (emit_const_div_quot(ctx, blk, ty == OP_TYPE_LLVM_SDIV, sf, rd, r0, d)) {
                    fin_val(L, res, rd);
                    break;
                }
            }
        }
        if (ty == OP_TYPE_LLVM_AND || ty == OP_TYPE_LLVM_OR || ty == OP_TYPE_LLVM_XOR) {
            MLIR_ValueHandle lhs = MLIR_GetOpOperand(ctx, op, 0);
            MLIR_ValueHandle rhs = MLIR_GetOpOperand(ctx, op, 1);
            int64_t cv; uint8_t c64;
            MLIR_ValueHandle other = MLIR_INVALID_HANDLE;
            int got = 0;
            if (operand_const_any(L, rhs, &cv, &c64)) { got = 1; other = lhs; }
            else if (operand_const_any(L, lhs, &cv, &c64)) { got = 1; other = rhs; }
            unsigned N = 0, immr = 0, imms = 0;
            uint64_t uimm = sf ? (uint64_t)cv : (uint64_t)(uint32_t)cv;
            if (got && !getenv("TINYC_NO_LOGIMM") &&
                a64_logic_imm(uimm, sf, &N, &immr, &imms)) {
                uint8_t rn = use_val(L, other, 9);
                if (!L->ok) return;
                uint8_t rd = def_val(L, res, 9);
                unsigned kind = ty == OP_TYPE_LLVM_OR ? 1u
                              : ty == OP_TYPE_LLVM_XOR ? 2u : 0u;
                emit_logic_imm(ctx, blk, kind, rd, rn, N, immr, imms, sf);
                fin_val(L, res, rd);
                break;
            }
        }
        MLIR_OpType bt = ty == OP_TYPE_LLVM_SDIV ? OP_TYPE_AARCH64_SDIV
                       : ty == OP_TYPE_LLVM_UDIV ? OP_TYPE_AARCH64_UDIV
                       : ty == OP_TYPE_LLVM_AND  ? OP_TYPE_AARCH64_AND_REG
                       : ty == OP_TYPE_LLVM_OR   ? OP_TYPE_AARCH64_ORR_REG
                                                 : OP_TYPE_AARCH64_EOR_REG;
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        uint8_t r1 = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 10);
        if (!L->ok) return;
        uint8_t rd = def_val(L, res, 9);
        emit_3reg(ctx, blk, bt, rd, r0, r1, sf);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_SREM: case OP_TYPE_LLVM_UREM: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sf = type_is_gp64(ctx, res);
        if (g_a64_opt_level >= 1) {
            int64_t d = 0; uint8_t dc64 = 0;
            if (operand_const_any(L, MLIR_GetOpOperand(ctx, op, 1), &d, &dc64)) {
                uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
                if (!L->ok) return;
                uint8_t rd = def_val(L, res, 9);
                if (emit_const_div_quot(ctx, blk, ty == OP_TYPE_LLVM_SREM, sf, 10, r0, d)) {
                    uint64_t ud = sf ? (uint64_t)d : (uint64_t)(uint32_t)d;
                    emit_load_imm(ctx, blk, 11, ud, sf);
                    emit_msub(ctx, blk, rd, 10, 11, r0, sf);
                    fin_val(L, res, rd);
                    break;
                }
            }
        }
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        uint8_t r1 = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 10);
        if (!L->ok) return;
        MLIR_OpType dt = ty == OP_TYPE_LLVM_SREM ? OP_TYPE_AARCH64_SDIV
                                               : OP_TYPE_AARCH64_UDIV;
        uint8_t rd = def_val(L, res, 9);
        emit_3reg(ctx, blk, dt, 11, r0, r1, sf);
        emit_msub(ctx, blk, rd, 11, r1, r0, sf);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_ICMP: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
        if (pa == MLIR_INVALID_HANDLE)
            LFAIL("llvm->aarch64: llvm.icmp without predicate\n");
        int cond = icmp_pred_to_cond(MLIR_GetAttributeInteger(ctx, pa));
        if (cond < 0)
            LFAIL("llvm->aarch64: unsupported icmp predicate %lld\n",
                  (long long)MLIR_GetAttributeInteger(ctx, pa));
        bool sf = type_is_gp64(ctx, MLIR_GetOpOperand(ctx, op, 0));
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        int32_t _sdummy = 0;
        if (op == L->fuse_root || (L->sel_icmp && sm_get(L->sel_icmp, res, &_sdummy))) {
            // Fused branch/select: emit only the comparison; the NZCV flags are
            // consumed by the terminator's b.cond or a following csel/cset.
            uint16_t imm;
            if (operand_const_u12(L, MLIR_GetOpOperand(ctx, op, 1), &imm)) {
                emit_cmp_imm(ctx, blk, r0, imm, sf);
            } else {
                uint8_t r1 = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 10);
                if (!L->ok) return;
                emit_cmp_reg(ctx, blk, r0, r1, sf);
            }
            return;
        }
        uint8_t rd = def_val(L, res, 9);
        uint16_t imm;
        if (operand_const_u12(L, MLIR_GetOpOperand(ctx, op, 1), &imm)) {
            emit_cmp_imm(ctx, blk, r0, imm, sf);
        } else {
            uint8_t r1 = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 10);
            if (!L->ok) return;
            emit_cmp_reg(ctx, blk, r0, r1, sf);
        }
        emit_cset(ctx, blk, rd, (uint8_t)cond, false);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_SELECT: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle op0 = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle op1 = MLIR_GetOpOperand(ctx, op, 1);
        MLIR_ValueHandle op2 = MLIR_GetOpOperand(ctx, op, 2);
        bool sf = type_is_gp64(ctx, res);
        int32_t fcond = -1;
        if (L->selfuse && sm_get(L->selfuse, res, &fcond)) {
            uint8_t rd = def_val(L, res, 9);
            int64_t c1 = 0, c2 = 0; uint8_t b1 = 0, b2 = 0;
            bool k1 = L->cm && cm_get(L->cm, op1, &c1, &b1);
            bool k2 = L->cm && cm_get(L->cm, op2, &c2, &b2);
            if (k1 && k2 && c1 == 1 && c2 == 0) {
                emit_cset(ctx, blk, rd, (uint8_t)fcond, false);
            } else if (k1 && k2 && c1 == 0 && c2 == 1) {
                emit_cset(ctx, blk, rd, (uint8_t)(fcond ^ 1), false);
            } else {
                uint8_t r1 = use_val_zr(L, op1, 10);
                uint8_t r2 = use_val_zr(L, op2, 11);
                if (!L->ok) return;
                emit_csel(ctx, blk, rd, r1, r2, (uint8_t)fcond, sf);
            }
            fin_val(L, res, rd);
            break;
        }
        uint8_t r0 = use_val(L, op0, 9);
        uint8_t r1 = use_val_zr(L, op1, 10);
        uint8_t r2 = use_val_zr(L, op2, 11);
        if (!L->ok) return;
        uint8_t rd = def_val(L, res, 9);
        emit_cmp_imm(ctx, blk, r0, 0, false);
        emit_csel(ctx, blk, rd, r1, r2, /*NE*/1, sf);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_CALL: {
        MLIR_AttributeHandle callee = MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE);
        bool is_indirect = (callee == MLIR_INVALID_HANDLE);
        MLIR_AttributeHandle vct = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VAR_CALLEE_TYPE);
        bool is_variadic = false;
        size_t n_fixed = 0;
        if (vct != MLIR_INVALID_HANDLE) {
            MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, vct);
            if (MLIR_GetTypeFunctionIsVarArg(ctx, ft)) {
                is_variadic = true;
                n_fixed = MLIR_GetTypeFunctionNumInputs(ctx, ft);
            }
        }
        size_t arg_base = is_indirect ? 1 : 0;
        size_t no = MLIR_GetOpNumOperands(ctx, op) - arg_base;
        if (no > 64)
            LFAIL("llvm->aarch64: call with %zu args (>64 not supported)\n", no);
        string nm = (string){0};
        if (!is_indirect) {
            nm = MLIR_GetAttributeAsString(ctx, callee);
            if (nm.size > 0 && nm.str[0] == '@') { nm.str++; nm.size--; }
        }
        // Inline memcpy/memset (const <= 64 B), memcmp, strcmp, and strlen at -O2
        // using only scratch regs x9..x11, x16, x17 (no call, no call-saves).
        int64_t im_n = 0;
        int im_kind = a64_inline_mem_kind(ctx, op, L->cm, &im_n);
        if (im_kind == 1) {
            uint8_t taken[2]; int nt = 0;
            uint8_t rdst = use_avoiding(L, MLIR_GetOpOperand(ctx, op, 0), taken, nt, false);
            taken[nt++] = rdst;
            uint8_t rsrc = use_avoiding(L, MLIR_GetOpOperand(ctx, op, 1), taken, nt, false);
            if (!L->ok) return;
            uint32_t off = 0; int64_t rem = im_n;
            while (rem >= 16) {
                emit_ldp_x(ctx, blk, 11, 16, rsrc, off);
                emit_stp_x(ctx, blk, 11, 16, rdst, off);
                off += 16; rem -= 16;
            }
            if (rem >= 8) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDR_X, 11, rsrc, off);
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_X, 11, rdst, off);
                off += 8; rem -= 8;
            }
            if (rem >= 4) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDR_W, 11, rsrc, off);
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_W, 11, rdst, off);
                off += 4; rem -= 4;
            }
            if (rem >= 2) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDRH_IMM, 11, rsrc, off);
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STRH_IMM, 11, rdst, off);
                off += 2; rem -= 2;
            }
            if (rem >= 1) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_LDRB_IMM, 11, rsrc, off);
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STRB_IMM, 11, rdst, off);
            }
            if (MLIR_GetOpNumResults(ctx, op) == 1) {
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                if (val_has_loc(L, res)) {
                    uint8_t rr = def_val(L, res, 9);
                    if (rr != rdst) emit_mov_reg(ctx, blk, rr, rdst);
                    fin_val(L, res, rr);
                }
            }
            break;
        } else if (im_kind == 2) {
            uint8_t rdst = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
            if (!L->ok) return;
            uint32_t off = 0; int64_t rem = im_n;
            while (rem >= 16) {
                emit_stp_x(ctx, blk, 31, 31, rdst, off);
                off += 16; rem -= 16;
            }
            if (rem >= 8) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_X, 31, rdst, off);
                off += 8; rem -= 8;
            }
            if (rem >= 4) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_W, 31, rdst, off);
                off += 4; rem -= 4;
            }
            if (rem >= 2) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STRH_IMM, 31, rdst, off);
                off += 2; rem -= 2;
            }
            if (rem >= 1) {
                emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STRB_IMM, 31, rdst, off);
            }
            if (MLIR_GetOpNumResults(ctx, op) == 1) {
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                if (val_has_loc(L, res)) {
                    uint8_t rr = def_val(L, res, 9);
                    if (rr != rdst) emit_mov_reg(ctx, blk, rr, rdst);
                    fin_val(L, res, rr);
                }
            }
            break;
        } else if (im_kind == 3) {
            // Inline 8-byte + 4-byte word memcmp(a=x16, b=x10, n=x17) -> w9.
            // Mismatched 8-byte/4-byte words resolve branchlessly via `rev` + `cmp` + `csel`.
            if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 1), 10) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 2), 17))
                LFAIL("llvm->aarch64: undefined memcmp arg in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2))) == 4)
                emit_uxtw(ctx, blk, 17, 17);
            MLIR_BlockHandle qw_lp   = new_block(L);
            MLIR_BlockHandle dw_ck   = new_block(L);
            MLIR_BlockHandle byte_ck = new_block(L);
            MLIR_BlockHandle byte_lp = new_block(L);
            MLIR_BlockHandle diff_qw = new_block(L);
            MLIR_BlockHandle diff_dw = new_block(L);
            MLIR_BlockHandle done    = new_block(L);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, qw_lp, blk);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, dw_ck, qw_lp);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, byte_ck, dw_ck);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, byte_lp, byte_ck);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, diff_qw, byte_lp);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, diff_dw, diff_qw);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, done, diff_dw);
            emit_cmp_imm(ctx, blk, 17, 8, true);
            emit_bcond(ctx, blk, 3 /* LO (< 8) */, dw_ck);
            emit_b(ctx, blk, qw_lp);

            emit_i64(ctx, qw_lp, OP_TYPE_AARCH64_LDR_X, a64_pack(9, 16, 0, 0, 0, false, true, 8));
            emit_i64(ctx, qw_lp, OP_TYPE_AARCH64_LDR_X, a64_pack(11, 10, 0, 0, 0, false, true, 8));
            emit_cmp_reg(ctx, qw_lp, 9, 11, true);
            emit_bcond(ctx, qw_lp, 1 /* NE */, diff_qw);
            emit_sub_imm(ctx, qw_lp, 17, 17, 8, true);
            emit_cmp_imm(ctx, qw_lp, 17, 8, true);
            emit_bcond(ctx, qw_lp, 2 /* HS (>= 8) */, qw_lp);
            emit_b(ctx, qw_lp, dw_ck);

            // 4-byte word check for 4..7 byte tails / short keys.
            emit_cmp_imm(ctx, dw_ck, 17, 4, true);
            emit_bcond(ctx, dw_ck, 3 /* LO (< 4) */, byte_ck);
            emit_i64(ctx, dw_ck, OP_TYPE_AARCH64_LDR_W, a64_pack(9, 16, 0, 0, 0, false, true, 4));
            emit_i64(ctx, dw_ck, OP_TYPE_AARCH64_LDR_W, a64_pack(11, 10, 0, 0, 0, false, true, 4));
            emit_cmp_reg(ctx, dw_ck, 9, 11, false);
            emit_bcond(ctx, dw_ck, 1 /* NE */, diff_dw);
            emit_sub_imm(ctx, dw_ck, 17, 17, 4, true);
            emit_b(ctx, dw_ck, byte_ck);

            emit_load_imm(ctx, byte_ck, 9, 0, false);
            emit_cbz(ctx, byte_ck, 17, true, done);
            emit_b(ctx, byte_ck, byte_lp);

            emit_i64(ctx, byte_lp, OP_TYPE_AARCH64_LDRB_IMM, a64_pack(9, 16, 0, 0, 0, true, false, 1));
            emit_i64(ctx, byte_lp, OP_TYPE_AARCH64_LDRB_IMM, a64_pack(11, 10, 0, 0, 0, true, false, 1));
            emit_3reg(ctx, byte_lp, OP_TYPE_AARCH64_SUB_REG, 9, 9, 11, false);
            emit_cbnz(ctx, byte_lp, 9, false, done);
            emit_sub_imm(ctx, byte_lp, 17, 17, 1, true);
            emit_cbnz(ctx, byte_lp, 17, true, byte_lp);
            emit_b(ctx, byte_lp, done);

            // Branchless big-endian compare of differing 8-byte words x9 vs x11.
            emit_i64(ctx, diff_qw, OP_TYPE_AARCH64_UXTW, a64_pack(9, 9, 0, 0, 0, true, false, 0));
            emit_i64(ctx, diff_qw, OP_TYPE_AARCH64_UXTW, a64_pack(11, 11, 0, 0, 0, true, false, 0));
            emit_cmp_reg(ctx, diff_qw, 9, 11, true);
            emit_load_imm(ctx, diff_qw, 9, 1, false);
            emit_load_imm(ctx, diff_qw, 11, (uint64_t)-1, false);
            emit_csel(ctx, diff_qw, 9, 9, 11, 8 /* HI */, false);
            emit_b(ctx, diff_qw, done);

            // Branchless big-endian compare of differing 4-byte words w9 vs w11.
            emit_i64(ctx, diff_dw, OP_TYPE_AARCH64_UXTW, a64_pack(9, 9, 0, 0, 0, false, true, 0));
            emit_i64(ctx, diff_dw, OP_TYPE_AARCH64_UXTW, a64_pack(11, 11, 0, 0, 0, false, true, 0));
            emit_cmp_reg(ctx, diff_dw, 9, 11, false);
            emit_load_imm(ctx, diff_dw, 9, 1, false);
            emit_load_imm(ctx, diff_dw, 11, (uint64_t)-1, false);
            emit_csel(ctx, diff_dw, 9, 9, 11, 8 /* HI */, false);
            emit_b(ctx, diff_dw, done);

            L->cur = done;
            if (MLIR_GetOpNumResults(ctx, op) == 1 && val_has_loc(L, MLIR_GetOpResult(ctx, op, 0)))
                fin_val(L, MLIR_GetOpResult(ctx, op, 0), 9);
            break;
        } else if (im_kind == 4) {
            // Inline strcmp(a=x16, b=x17) -> w9.
            if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 1), 17))
                LFAIL("llvm->aarch64: undefined strcmp arg in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            MLIR_BlockHandle lp   = new_block(L);
            MLIR_BlockHandle done = new_block(L);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, lp, blk);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, done, lp);
            emit_b(ctx, blk, lp);

            emit_i64(ctx, lp, OP_TYPE_AARCH64_LDRB_IMM, a64_pack(9, 16, 0, 0, 0, true, false, 1));
            emit_i64(ctx, lp, OP_TYPE_AARCH64_LDRB_IMM, a64_pack(11, 17, 0, 0, 0, true, false, 1));
            emit_cmp_reg(ctx, lp, 9, 11, false);
            emit_bcond(ctx, lp, 1 /* NE */, done);
            emit_cbnz(ctx, lp, 9, false, lp);
            emit_b(ctx, lp, done);

            emit_3reg(ctx, done, OP_TYPE_AARCH64_SUB_REG, 9, 9, 11, false);
            L->cur = done;
            if (MLIR_GetOpNumResults(ctx, op) == 1 && val_has_loc(L, MLIR_GetOpResult(ctx, op, 0)))
                fin_val(L, MLIR_GetOpResult(ctx, op, 0), 9);
            break;
        } else if (im_kind == 5) {
            // Inline strlen(s=x16, start=x17) -> x9.
            if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16))
                LFAIL("llvm->aarch64: undefined strlen arg in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            MLIR_BlockHandle lp   = new_block(L);
            MLIR_BlockHandle done = new_block(L);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, lp, blk);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, done, lp);
            emit_mov_reg(ctx, blk, 17, 16);
            emit_b(ctx, blk, lp);

            emit_ldst_x(ctx, lp, OP_TYPE_AARCH64_LDRB_IMM, 9, 16, 0);
            emit_cbz(ctx, lp, 9, false, done);
            emit_add_imm(ctx, lp, 16, 16, 1, true);
            emit_b(ctx, lp, lp);

            emit_3reg(ctx, done, OP_TYPE_AARCH64_SUB_REG, 9, 16, 17, true);
            L->cur = done;
            if (MLIR_GetOpNumResults(ctx, op) == 1 && val_has_loc(L, MLIR_GetOpResult(ctx, op, 0)))
                fin_val(L, MLIR_GetOpResult(ctx, op, 0), 9);
            break;
        } else if (im_kind == 6) {
            // Inline dynamic-size memcpy(d=x16, s=x10, n=x17) using 16-byte ldp/stp loop +
            // overlapping-endpoint 16/8/4-byte tails (zero byte loop for n >= 4).
            if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 1), 10) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 2), 17))
                LFAIL("llvm->aarch64: undefined memcpy arg in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2))) == 4)
                emit_uxtw(ctx, blk, 17, 17);
            MLIR_BlockHandle q16_lp = new_block(L);
            MLIR_BlockHandle tail16 = new_block(L);
            MLIR_BlockHandle small8 = new_block(L);
            MLIR_BlockHandle small4 = new_block(L);
            MLIR_BlockHandle lt4    = new_block(L);
            MLIR_BlockHandle done   = new_block(L);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, q16_lp, blk);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, tail16, q16_lp);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, small8, tail16);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, small4, small8);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, lt4, small4);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, done, lt4);

            emit_cmp_imm(ctx, blk, 17, 16, true);
            emit_bcond(ctx, blk, 3 /* LO (< 16) */, small8);
            emit_b(ctx, blk, q16_lp);

            emit_ldp_x(ctx, q16_lp, 9, 11, 10, 0);
            emit_stp_x(ctx, q16_lp, 9, 11, 16, 0);
            emit_add_imm(ctx, q16_lp, 10, 10, 16, true);
            emit_add_imm(ctx, q16_lp, 16, 16, 16, true);
            emit_sub_imm(ctx, q16_lp, 17, 17, 16, true);
            emit_cmp_imm(ctx, q16_lp, 17, 16, true);
            emit_bcond(ctx, q16_lp, 2 /* HS (>= 16) */, q16_lp);
            emit_b(ctx, q16_lp, tail16);

            emit_cbz(ctx, tail16, 17, true, done);
            emit_sub_imm(ctx, tail16, 10, 10, 16, true);
            emit_3reg(ctx, tail16, OP_TYPE_AARCH64_ADD_REG, 10, 10, 17, true);
            emit_ldp_x(ctx, tail16, 9, 11, 10, 0);
            emit_sub_imm(ctx, tail16, 16, 16, 16, true);
            emit_3reg(ctx, tail16, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_stp_x(ctx, tail16, 9, 11, 16, 0);
            emit_b(ctx, tail16, done);

            emit_cmp_imm(ctx, small8, 17, 8, true);
            emit_bcond(ctx, small8, 3 /* LO (< 8) */, small4);
            emit_ldst_x(ctx, small8, OP_TYPE_AARCH64_LDR_X, 9, 10, 0);
            emit_sub_imm(ctx, small8, 10, 10, 8, true);
            emit_3reg(ctx, small8, OP_TYPE_AARCH64_ADD_REG, 10, 10, 17, true);
            emit_ldst_x(ctx, small8, OP_TYPE_AARCH64_LDR_X, 11, 10, 0);
            emit_ldst_x(ctx, small8, OP_TYPE_AARCH64_STR_X, 9, 16, 0);
            emit_sub_imm(ctx, small8, 16, 16, 8, true);
            emit_3reg(ctx, small8, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_ldst_x(ctx, small8, OP_TYPE_AARCH64_STR_X, 11, 16, 0);
            emit_b(ctx, small8, done);

            emit_cmp_imm(ctx, small4, 17, 4, true);
            emit_bcond(ctx, small4, 3 /* LO (< 4) */, lt4);
            emit_ldst_x(ctx, small4, OP_TYPE_AARCH64_LDR_W, 9, 10, 0);
            emit_sub_imm(ctx, small4, 10, 10, 4, true);
            emit_3reg(ctx, small4, OP_TYPE_AARCH64_ADD_REG, 10, 10, 17, true);
            emit_ldst_x(ctx, small4, OP_TYPE_AARCH64_LDR_W, 11, 10, 0);
            emit_ldst_x(ctx, small4, OP_TYPE_AARCH64_STR_W, 9, 16, 0);
            emit_sub_imm(ctx, small4, 16, 16, 4, true);
            emit_3reg(ctx, small4, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_ldst_x(ctx, small4, OP_TYPE_AARCH64_STR_W, 11, 16, 0);
            emit_b(ctx, small4, done);

            emit_cbz(ctx, lt4, 17, true, done);
            emit_ldst_x(ctx, lt4, OP_TYPE_AARCH64_LDRB_IMM, 9, 10, 0);
            emit_ldst_x(ctx, lt4, OP_TYPE_AARCH64_STRB_IMM, 9, 16, 0);
            emit_tbz(ctx, lt4, 17, 1, done);
            emit_sub_imm(ctx, lt4, 17, 17, 2, true);
            emit_3reg(ctx, lt4, OP_TYPE_AARCH64_ADD_REG, 10, 10, 17, true);
            emit_ldst_x(ctx, lt4, OP_TYPE_AARCH64_LDRH_IMM, 9, 10, 0);
            emit_3reg(ctx, lt4, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_ldst_x(ctx, lt4, OP_TYPE_AARCH64_STRH_IMM, 9, 16, 0);
            emit_b(ctx, lt4, done);

            L->cur = done;
            if (MLIR_GetOpNumResults(ctx, op) == 1) {
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                if (val_has_loc(L, res)) {
                    uint8_t rr = def_val(L, res, 9);
                    if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), rr))
                        LFAIL("llvm->aarch64: undefined memcpy dst in '%.*s'\n",
                              (int)L->sym.size, L->sym.str);
                    fin_val(L, res, rr);
                }
            }
            break;
        } else if (im_kind == 7) {
            // Inline memmove(d=x16, s=x10, n=x17) using 16-byte load-before-store ldp/stp
            // loops (exact for ALL overlap distances |d - s| >= 1, including 2-byte shifts).
            if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 1), 10) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 2), 17))
                LFAIL("llvm->aarch64: undefined memmove arg in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2))) == 4)
                emit_uxtw(ctx, blk, 17, 17);
            MLIR_BlockHandle fwd_ck = new_block(L);
            MLIR_BlockHandle fwd16  = new_block(L);
            MLIR_BlockHandle fwd8   = new_block(L);
            MLIR_BlockHandle fwd4   = new_block(L);
            MLIR_BlockHandle fwd1   = new_block(L);
            MLIR_BlockHandle bwd_ck = new_block(L);
            MLIR_BlockHandle bwd16  = new_block(L);
            MLIR_BlockHandle bwd8   = new_block(L);
            MLIR_BlockHandle bwd4   = new_block(L);
            MLIR_BlockHandle bwd1   = new_block(L);
            MLIR_BlockHandle done   = new_block(L);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, fwd_ck, blk);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, fwd16, fwd_ck);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, fwd8, fwd16);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, fwd4, fwd8);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, fwd1, fwd4);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, bwd_ck, fwd1);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, bwd16, bwd_ck);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, bwd8, bwd16);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, bwd4, bwd8);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, bwd1, bwd4);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, done, bwd1);

            emit_cbz(ctx, blk, 17, true, done);
            emit_cmp_reg(ctx, blk, 16, 10, true);
            emit_bcond(ctx, blk, 0 /* EQ */, done);
            emit_bcond(ctx, blk, 8 /* HI (d > s) */, bwd_ck);
            emit_b(ctx, blk, fwd_ck);

            // Forward (d < s): load-before-store 16 -> 8 -> 4 -> 1.
            emit_cmp_imm(ctx, fwd_ck, 17, 16, true);
            emit_bcond(ctx, fwd_ck, 3 /* LO */, fwd8);
            emit_b(ctx, fwd_ck, fwd16);

            emit_ldp_x(ctx, fwd16, 9, 11, 10, 0);
            emit_stp_x(ctx, fwd16, 9, 11, 16, 0);
            emit_add_imm(ctx, fwd16, 10, 10, 16, true);
            emit_add_imm(ctx, fwd16, 16, 16, 16, true);
            emit_sub_imm(ctx, fwd16, 17, 17, 16, true);
            emit_cmp_imm(ctx, fwd16, 17, 16, true);
            emit_bcond(ctx, fwd16, 2 /* HS */, fwd16);
            emit_b(ctx, fwd16, fwd8);

            emit_cmp_imm(ctx, fwd8, 17, 8, true);
            emit_bcond(ctx, fwd8, 3 /* LO */, fwd4);
            emit_i64(ctx, fwd8, OP_TYPE_AARCH64_LDR_X, a64_pack(9, 10, 0, 0, 0, false, true, 8));
            emit_i64(ctx, fwd8, OP_TYPE_AARCH64_STR_X, a64_pack(9, 16, 0, 0, 0, false, true, 8));
            emit_sub_imm(ctx, fwd8, 17, 17, 8, true);
            emit_b(ctx, fwd8, fwd4);

            emit_cmp_imm(ctx, fwd4, 17, 4, true);
            emit_bcond(ctx, fwd4, 3 /* LO */, fwd1);
            emit_i64(ctx, fwd4, OP_TYPE_AARCH64_LDR_W, a64_pack(9, 10, 0, 0, 0, false, true, 4));
            emit_ldst_x(ctx, fwd4, OP_TYPE_AARCH64_STR_W, 9, 16, 0);
            emit_add_imm(ctx, fwd4, 16, 16, 4, true);
            emit_sub_imm(ctx, fwd4, 17, 17, 4, true);
            emit_b(ctx, fwd4, fwd1);

            emit_cbz(ctx, fwd1, 17, true, done);
            emit_i64(ctx, fwd1, OP_TYPE_AARCH64_LDRB_IMM, a64_pack(9, 10, 0, 0, 0, true, false, 1));
            emit_i64(ctx, fwd1, OP_TYPE_AARCH64_STRB_IMM, a64_pack(9, 16, 0, 0, 0, false, true, 1));
            emit_sub_imm(ctx, fwd1, 17, 17, 1, true);
            emit_cbnz(ctx, fwd1, 17, true, fwd1);
            emit_b(ctx, fwd1, done);

            // Backward (d > s): start from s+n / d+n, load-before-store 16 -> 8 -> 4 -> 1.
            emit_3reg(ctx, bwd_ck, OP_TYPE_AARCH64_ADD_REG, 10, 10, 17, true);
            emit_3reg(ctx, bwd_ck, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_cmp_imm(ctx, bwd_ck, 17, 16, true);
            emit_bcond(ctx, bwd_ck, 3 /* LO */, bwd8);
            emit_b(ctx, bwd_ck, bwd16);

            emit_sub_imm(ctx, bwd16, 10, 10, 16, true);
            emit_sub_imm(ctx, bwd16, 16, 16, 16, true);
            emit_ldp_x(ctx, bwd16, 9, 11, 10, 0);
            emit_stp_x(ctx, bwd16, 9, 11, 16, 0);
            emit_sub_imm(ctx, bwd16, 17, 17, 16, true);
            emit_cmp_imm(ctx, bwd16, 17, 16, true);
            emit_bcond(ctx, bwd16, 2 /* HS */, bwd16);
            emit_b(ctx, bwd16, bwd8);

            emit_cmp_imm(ctx, bwd8, 17, 8, true);
            emit_bcond(ctx, bwd8, 3 /* LO */, bwd4);
            emit_sub_imm(ctx, bwd8, 10, 10, 8, true);
            emit_sub_imm(ctx, bwd8, 16, 16, 8, true);
            emit_ldst_x(ctx, bwd8, OP_TYPE_AARCH64_LDR_X, 9, 10, 0);
            emit_ldst_x(ctx, bwd8, OP_TYPE_AARCH64_STR_X, 9, 16, 0);
            emit_sub_imm(ctx, bwd8, 17, 17, 8, true);
            emit_b(ctx, bwd8, bwd4);

            emit_cmp_imm(ctx, bwd4, 17, 4, true);
            emit_bcond(ctx, bwd4, 3 /* LO */, bwd1);
            emit_sub_imm(ctx, bwd4, 10, 10, 4, true);
            emit_sub_imm(ctx, bwd4, 16, 16, 4, true);
            emit_ldst_x(ctx, bwd4, OP_TYPE_AARCH64_LDR_W, 9, 10, 0);
            emit_ldst_x(ctx, bwd4, OP_TYPE_AARCH64_STR_W, 9, 16, 0);
            emit_sub_imm(ctx, bwd4, 17, 17, 4, true);
            emit_b(ctx, bwd4, bwd1);

            emit_cbz(ctx, bwd1, 17, true, done);
            emit_sub_imm(ctx, bwd1, 10, 10, 1, true);
            emit_sub_imm(ctx, bwd1, 16, 16, 1, true);
            emit_ldst_x(ctx, bwd1, OP_TYPE_AARCH64_LDRB_IMM, 9, 10, 0);
            emit_ldst_x(ctx, bwd1, OP_TYPE_AARCH64_STRB_IMM, 9, 16, 0);
            emit_sub_imm(ctx, bwd1, 17, 17, 1, true);
            emit_cbnz(ctx, bwd1, 17, true, bwd1);
            emit_b(ctx, bwd1, done);

            L->cur = done;
            if (MLIR_GetOpNumResults(ctx, op) == 1) {
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                if (val_has_loc(L, res)) {
                    uint8_t rr = def_val(L, res, 9);
                    if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), rr))
                        LFAIL("llvm->aarch64: undefined memmove dst in '%.*s'\n",
                              (int)L->sym.size, L->sym.str);
                    fin_val(L, res, rr);
                }
            }
            break;
        } else if (im_kind == 8) {
            // Inline dynamic-size or non-zero memset(d=x16, c=x10/xzr, n=x17) using
            // 16-byte stp loop + overlapping-endpoint 16/8/4-byte tails.
            int64_t c_imm = -1; uint8_t c64 = 0;
            bool is_zero = (L->cm && cm_get(L->cm, MLIR_GetOpOperand(ctx, op, 1), &c_imm, &c64) &&
                            (c_imm & 0xff) == 0);
            if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16) ||
                (!is_zero && !mat_into(L, MLIR_GetOpOperand(ctx, op, 1), 10)) ||
                !mat_into(L, MLIR_GetOpOperand(ctx, op, 2), 17))
                LFAIL("llvm->aarch64: undefined memset arg in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 2))) == 4)
                emit_uxtw(ctx, blk, 17, 17);
            uint8_t rval = 31;
            if (!is_zero) {
                emit_i64(ctx, blk, OP_TYPE_AARCH64_AND_IMM, a64_pack(10, 10, 0, 0, 8, true, false, 0));
                emit_load_imm(ctx, blk, 11, 0x0101010101010101ull, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_MUL, 10, 10, 11, true);
                rval = 10;
            }
            MLIR_BlockHandle q16_lp = new_block(L);
            MLIR_BlockHandle tail16 = new_block(L);
            MLIR_BlockHandle small8 = new_block(L);
            MLIR_BlockHandle small4 = new_block(L);
            MLIR_BlockHandle lt4    = new_block(L);
            MLIR_BlockHandle done   = new_block(L);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, q16_lp, blk);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, tail16, q16_lp);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, small8, tail16);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, small4, small8);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, lt4, small4);
            MLIR_InsertRegionBlockAfter(ctx, L->out_region, done, lt4);

            emit_cmp_imm(ctx, blk, 17, 16, true);
            emit_bcond(ctx, blk, 3 /* LO (< 16) */, small8);
            emit_b(ctx, blk, q16_lp);

            emit_stp_x(ctx, q16_lp, rval, rval, 16, 0);
            emit_add_imm(ctx, q16_lp, 16, 16, 16, true);
            emit_sub_imm(ctx, q16_lp, 17, 17, 16, true);
            emit_cmp_imm(ctx, q16_lp, 17, 16, true);
            emit_bcond(ctx, q16_lp, 2 /* HS (>= 16) */, q16_lp);
            emit_b(ctx, q16_lp, tail16);

            emit_cbz(ctx, tail16, 17, true, done);
            emit_sub_imm(ctx, tail16, 16, 16, 16, true);
            emit_3reg(ctx, tail16, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_stp_x(ctx, tail16, rval, rval, 16, 0);
            emit_b(ctx, tail16, done);

            emit_cmp_imm(ctx, small8, 17, 8, true);
            emit_bcond(ctx, small8, 3 /* LO (< 8) */, small4);
            emit_ldst_x(ctx, small8, OP_TYPE_AARCH64_STR_X, rval, 16, 0);
            emit_sub_imm(ctx, small8, 16, 16, 8, true);
            emit_3reg(ctx, small8, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_ldst_x(ctx, small8, OP_TYPE_AARCH64_STR_X, rval, 16, 0);
            emit_b(ctx, small8, done);

            emit_cmp_imm(ctx, small4, 17, 4, true);
            emit_bcond(ctx, small4, 3 /* LO (< 4) */, lt4);
            emit_ldst_x(ctx, small4, OP_TYPE_AARCH64_STR_W, rval, 16, 0);
            emit_sub_imm(ctx, small4, 16, 16, 4, true);
            emit_3reg(ctx, small4, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            emit_ldst_x(ctx, small4, OP_TYPE_AARCH64_STR_W, rval, 16, 0);
            emit_b(ctx, small4, done);

            emit_cbz(ctx, lt4, 17, true, done);
            emit_i64(ctx, lt4, OP_TYPE_AARCH64_STRB_IMM, a64_pack(rval, 16, 0, 0, 0, false, true, 1));
            emit_sub_imm(ctx, lt4, 17, 17, 1, true);
            emit_cbnz(ctx, lt4, 17, true, lt4);
            emit_b(ctx, lt4, done);

            L->cur = done;
            if (MLIR_GetOpNumResults(ctx, op) == 1) {
                MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
                if (val_has_loc(L, res)) {
                    uint8_t rr = def_val(L, res, 9);
                    if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), rr))
                        LFAIL("llvm->aarch64: undefined memset dst in '%.*s'\n",
                              (int)L->sym.size, L->sym.str);
                    fin_val(L, res, rr);
                }
            }
            break;
        }
        // Save live caller-saved pool registers across this call (before arg moves
        // and any stack-arg sp adjustment).
        int32_t cs_mask = 0;
        if (L->call_save_mask) sm_get(L->call_save_mask, (MLIR_ValueHandle)op, &cs_mask);
        if (cs_mask) {
            for (int pk = 0; pk < L->call_save_ncaller; pk++)
                if (cs_mask & (1 << pk))
                    emit_str_x_off(ctx, blk, L->call_save_reg[pk], 31, L->call_save_off[pk]);
        }
        // For an indirect call operand 0 is the function-pointer value; the
        // actual arguments start at operand 1. Materialise the target into
        // x16 (an intra-procedure scratch reg not used for arguments) BEFORE
        // any stack adjustment, since the slot is sp-relative.
        uint8_t ind_reg = 16;
        if (is_indirect) {
            int32_t hr = -1;
            if (L->rm && sm_get(L->rm, MLIR_GetOpOperand(ctx, op, 0), &hr) &&
                hr >= 8 && hr != 16 && hr != 17 && hr < 31 &&
                (!is_variadic && no <= 8)) {
                ind_reg = (uint8_t)hr;
            } else if (!mat_into(L, MLIR_GetOpOperand(ctx, op, 0), 16)) {
                LFAIL("llvm->aarch64: undefined indirect callee in '%.*s'\n",
                      (int)L->sym.size, L->sym.str);
            }
        }
        // n_reg = args passed in x0..x7. Darwin arm64 passes ALL variadic args
        // on the stack, so only the fixed params (capped at 8) go in registers.
        size_t n_reg = no;
        if (is_variadic)   n_reg = n_fixed < 8 ? n_fixed : 8;
        else if (no > 8)   n_reg = 8;
        if (n_reg > no)    n_reg = no;
        if (no == n_reg) {
            if (no) {
                Arena *ar = MLIR_GetArenaAllocator(ctx);
                Loc *src = (Loc *)arena_alloc(ar, no * sizeof(Loc));
                Loc *ds  = (Loc *)arena_alloc(ar, no * sizeof(Loc));
                uint8_t *done = (uint8_t *)arena_alloc(ar, no * sizeof(uint8_t));
                for (size_t k = 0; k < no; k++) {
                    src[k] = edge_src_loc(L, MLIR_GetOpOperand(ctx, op, arg_base + k));
                    if (src[k].k == LK_NONE)
                        LFAIL("llvm->aarch64: undefined call arg in '%.*s'\n",
                              (int)L->sym.size, L->sym.str);
                    ds[k].k = LK_REG; ds[k].reg = (uint8_t)k;
                    done[k] = loc_eq(src[k], ds[k]) ? 1 : 0;
                }
                resolve_parallel(L, src, ds, done, no, /*sb=*/31);
            }
            if (is_indirect) emit_blr(ctx, blk, ind_reg);
            else             emit_bl(ctx, blk, nm);
        } else {
            // AAPCS64: first n_reg args in x0..x{n_reg-1}, the rest on the stack
            // at the call sp. Reserve a 16-aligned arg area below sp; address
            // frame-slot sources via a stable copy of the original sp in x11.
            // (x12 is now an allocator pool register that may hold a live arg,
            // and x17 is the large-offset scratch used by emit_*_x_off, so a big
            // stack-slot source read would clobber it -- x11 is free here: the
            // resolver uses x9/x10, emit_*_x_off uses x17, blr uses x16.)
            // Store the stack args FIRST (while x0..x7 still hold their incoming
            // values), then do the register args as a parallel move into
            // x0..x{n_reg-1} (sources may alias destination arg registers now
            // that x0..x8 are allocatable).
            size_t n_stack = no - n_reg;
            uint32_t area = (uint32_t)((n_stack * 8u + 15u) & ~15u);
            emit_sub_imm(ctx, blk, 31, 31, (uint16_t)area, true);
            emit_add_imm(ctx, blk, 11, 31, (uint16_t)area, true); // x11 = orig sp
            for (size_t k = n_reg; k < no; k++) {
                Loc s = edge_src_loc(L, MLIR_GetOpOperand(ctx, op, arg_base + k));
                if (s.k == LK_NONE)
                    LFAIL("llvm->aarch64: undefined call arg in '%.*s'\n",
                          (int)L->sym.size, L->sym.str);
                uint8_t r;
                if (s.k == LK_REG) r = s.reg;
                else if (s.k == LK_CONST) {
                    if (s.cval == 0) r = 31;          // str xzr: no `mov #0`
                    else { emit_load_imm(ctx, blk, 9, (uint64_t)s.cval, s.c64 != 0); r = 9; }
                } else if (s.k == LK_ALLOCA) {
                    emit_alloca_addr(L, 9, L->slot_bytes + (uint32_t)s.slot, 11); r = 9;
                } else {
                    emit_ldr_x_off(ctx, blk, 9, 11, (uint32_t)s.slot * 8u); r = 9;
                }
                emit_str_x_off(ctx, blk, r, 31, (uint32_t)(k - n_reg) * 8u);
            }
            if (n_reg) {
                Arena *ar = MLIR_GetArenaAllocator(ctx);
                Loc *src = (Loc *)arena_alloc(ar, n_reg * sizeof(Loc));
                Loc *ds  = (Loc *)arena_alloc(ar, n_reg * sizeof(Loc));
                uint8_t *done = (uint8_t *)arena_alloc(ar, n_reg * sizeof(uint8_t));
                for (size_t k = 0; k < n_reg; k++) {
                    src[k] = edge_src_loc(L, MLIR_GetOpOperand(ctx, op, arg_base + k));
                    if (src[k].k == LK_NONE)
                        LFAIL("llvm->aarch64: undefined call arg in '%.*s'\n",
                              (int)L->sym.size, L->sym.str);
                    ds[k].k = LK_REG; ds[k].reg = (uint8_t)k;
                    done[k] = loc_eq(src[k], ds[k]) ? 1 : 0;
                }
                resolve_parallel(L, src, ds, done, n_reg, /*sb=*/11);
            }
            if (is_indirect) emit_blr(ctx, blk, ind_reg);
            else             emit_bl(ctx, blk, nm);
            emit_add_imm(ctx, blk, 31, 31, (uint16_t)area, true); // restore sp
        }
        if (cs_mask) {
            bool has_res = (MLIR_GetOpNumResults(ctx, op) == 1 &&
                            val_has_loc(L, MLIR_GetOpResult(ctx, op, 0)));
            if (has_res) emit_mov_reg(ctx, blk, 9, 0);
            for (int pk = 0; pk < L->call_save_ncaller; pk++)
                if (cs_mask & (1 << pk))
                    emit_ldr_x_off(ctx, blk, L->call_save_reg[pk], 31, L->call_save_off[pk]);
            if (has_res) fin_val(L, MLIR_GetOpResult(ctx, op, 0), 9);
        } else if (MLIR_GetOpNumResults(ctx, op) == 1 &&
                   val_has_loc(L, MLIR_GetOpResult(ctx, op, 0))) {
            fin_val(L, MLIR_GetOpResult(ctx, op, 0), 0);
        }
        break;
    }

    case OP_TYPE_LLVM_INTR_VASTART: {
        // Darwin arm64: all variadic args are passed on the stack and va_list is
        // just a pointer to the first one. Incoming stack args of this function
        // sit at [x29, #16 + max(0, n_fixed-8)*8] (after the saved {fp,lr} pair
        // and any fixed stack args). Store that address into the va_list buffer.
        uint32_t base_off = 16u +
            (L->n_fixed > 8 ? (uint32_t)(L->n_fixed - 8) * 8u : 0u);
        uint8_t rp = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 10);
        if (!L->ok) return;
        emit_add_imm(ctx, blk, 9, 29, (uint16_t)base_off, true);
        emit_str_x(ctx, blk, 9, rp, 0);
        break;
    }

    case OP_TYPE_LLVM_INTR_VAEND: {
        // No teardown needed for the stack-based va_list.
        break;
    }

    case OP_TYPE_LLVM_MLIR_UNDEF: case OP_TYPE_LLVM_MLIR_ZERO: {
        // mlir.zero materialises a typed zero (null pointer / zeroed
        // aggregate scalar); mlir.undef is don't-care — 0 is fine for both.
        if (MLIR_GetOpNumResults(ctx, op) == 1) {
            int64_t cv; uint8_t c64;
            if (L->cm && const_int_val(ctx, op, &cv, &c64)) break;
            MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
            uint8_t rd = def_val(L, res, 9);
            emit_load_imm(ctx, blk, rd, 0, false);
            fin_val(L, res, rd);
        }
        break;
    }

    case OP_TYPE_LLVM_ALLOCA: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int32_t off;
        if (!sm_get(L->am, res, &off))
            LFAIL("llvm->aarch64: alloca without a frame offset\n");
        // If not homed in a register, rematerialize `sp + addr` at each use site
        // instead of emitting entry-block stores for cold allocas.
        int32_t hreg;
        if (L->rm && sm_get(L->rm, res, &hreg)) {
            emit_alloca_addr(L, (uint8_t)hreg, L->slot_bytes + (uint32_t)off, 31);
        }
        break;
    }

    case OP_TYPE_LLVM_GEP: {
        MLIR_ValueHandle res  = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle base = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
        MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, op, MLIR_KEY_RAW_CONSTANT_INDICES);
        if (eta == MLIR_INVALID_HANDLE || ria == MLIR_INVALID_HANDLE)
            LFAIL("llvm->aarch64: getelementptr missing elem_type/indices\n");
        MLIR_TypeHandle elem_ty = MLIR_GetAttributeTypeValue(ctx, eta);
        int32_t cidx[64];
        size_t n_idx = parse_i32_array(ctx, ria, cidx, 64);
        if (n_idx == 0)
            LFAIL("llvm->aarch64: getelementptr with no indices\n");
        int64_t total_const = 0;
        MLIR_ValueHandle dyn_v[64];
        unsigned dyn_stride[64];
        size_t n_dyn = 0;
        size_t op_idx = 1;
        MLIR_TypeHandle cur_ty = elem_ty;
        for (size_t i = 0; i < n_idx; i++) {
            bool is_dyn = (cidx[i] == (int32_t)0x80000000);
            unsigned stride;
            if (i == 0) {
                stride = a64_type_size(ctx, elem_ty);
            } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_STRUCT) {
                if (is_dyn)
                    LFAIL("llvm->aarch64: dynamic struct index in gep\n");
                unsigned foff = a64_struct_field_offset(ctx, cur_ty, (size_t)cidx[i]);
                cur_ty = MLIR_GetTypeLLVMStructField(ctx, cur_ty, (size_t)cidx[i]);
                total_const += (int64_t)foff;
                continue;
            } else if (MLIR_GetTypeKind(ctx, cur_ty) == MLIR_TYPE_KIND_LLVM_ARRAY) {
                MLIR_TypeHandle et = MLIR_GetTypeElement(ctx, cur_ty);
                stride = a64_type_size(ctx, et);
                cur_ty = et;
            } else {
                LFAIL("llvm->aarch64: gep into non-aggregate type\n");
            }
            if (stride == 0) {
                if (is_dyn) op_idx++;
                continue;
            }
            if (is_dyn) {
                if (op_idx >= MLIR_GetOpNumOperands(ctx, op))
                    LFAIL("llvm->aarch64: gep dynamic index operand missing\n");
                MLIR_ValueHandle idx_v = MLIR_GetOpOperand(ctx, op, op_idx++);
                int64_t cv; uint8_t c64;
                if (L->cm && cm_get(L->cm, idx_v, &cv, &c64)) {
                    if (a64_type_size(ctx, MLIR_GetValueType(ctx, idx_v)) == 4)
                        cv = (int64_t)(int32_t)cv;
                    total_const += cv * (int64_t)stride;
                } else {
                    dyn_v[n_dyn] = idx_v;
                    dyn_stride[n_dyn] = stride;
                    n_dyn++;
                }
            } else if (cidx[i] != 0) {
                total_const += (int64_t)cidx[i] * (int64_t)stride;
            }
        }
        uint8_t rd = def_val(L, res, 9);
        if (n_dyn == 0) {
            uint8_t rb = use_val(L, base, 9);
            if (!L->ok) return;
            if (total_const == 0) {
                if (rd != rb)
                    emit_3reg(ctx, blk, OP_TYPE_AARCH64_ORR_REG, rd, 31, rb, true);
            } else if (total_const > 0 && total_const <= 0xFFF) {
                emit_add_imm(ctx, blk, rd, rb, (uint16_t)total_const, true);
            } else if (total_const < 0 && -total_const <= 0xFFF) {
                emit_sub_imm(ctx, blk, rd, rb, (uint16_t)(-total_const), true);
            } else {
                emit_load_imm(ctx, blk, 10, (uint64_t)total_const, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, rd, rb, 10, true);
            }
            fin_val(L, res, rd);
            break;
        }
        if (n_dyn == 1 && total_const == 0 &&
            (dyn_stride[0] & (dyn_stride[0] - 1u)) == 0) {
            MLIR_ValueHandle xv, av; unsigned amt;
            if (shiftfuse_decode(ctx, op, L->shiftfuse, &xv, &av, &amt)) {
                uint8_t rb = use_val(L, av, 9);
                uint8_t rx = use_val(L, xv, 10);
                if (!L->ok) return;
                emit_i64(ctx, blk, OP_TYPE_AARCH64_SUB_REG,
                         a64_pack(rd, rb, rx, 0, (uint8_t)amt, true, false, 0));
                fin_val(L, res, rd);
                break;
            }
            uint8_t rb = use_val(L, base, 9);
            uint8_t ri = use_val(L, dyn_v[0], 10);
            if (!L->ok) return;
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, dyn_v[0])) == 4 &&
                !ssa_is_nonneg32(L, dyn_v[0])) {
                emit_sxtw(ctx, blk, 10, ri);
                ri = 10;
            }
            unsigned sh = 0; while ((1u << sh) != dyn_stride[0]) sh++;
            emit_add_reg_lsl(ctx, blk, rd, rb, ri, (uint8_t)sh, true);
            fin_val(L, res, rd);
            break;
        }
        load_into(L, base, 9);   // running address in x9
        if (!L->ok) return;
        emit_gep_const_off(ctx, blk, total_const);
        for (size_t i = 0; i < n_dyn; i++) {
            uint8_t ri = use_val(L, dyn_v[i], 10);
            if (!L->ok) return;
            if (a64_type_size(ctx, MLIR_GetValueType(ctx, dyn_v[i])) == 4 &&
                !ssa_is_nonneg32(L, dyn_v[i])) {
                emit_sxtw(ctx, blk, 10, ri);
                ri = 10;
            }
            unsigned stride = dyn_stride[i];
            if ((stride & (stride - 1u)) == 0) {
                unsigned sh = 0; while ((1u << sh) != stride) sh++;
                emit_add_reg_lsl(ctx, blk, 9, 9, ri, (uint8_t)sh, true);
            } else {
                emit_load_imm(ctx, blk, 11, (uint64_t)stride, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_MUL, 10, ri, 11, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 9, 9, 10, true);
            }
        }
        fin_val(L, res, 9);
        break;
    }

    case OP_TYPE_LLVM_STORE: {
        MLIR_ValueHandle val = MLIR_GetOpOperand(ctx, op, 0);
        MLIR_ValueHandle ptr = MLIR_GetOpOperand(ctx, op, 1);
        unsigned sz = a64_type_size(ctx, MLIR_GetValueType(ctx, val));
        if (sz != 1 && sz != 2 && sz != 4 && sz != 8)
            LFAIL("llvm->aarch64: unsupported store size %u\n", sz);
        int32_t mtag;
        if (L->memfuse && sm_get(L->memfuse, ptr, &mtag)) {
            // ptr = inttoptr(base + zext(idx_i32) [+ mtag]): one register-offset
            // store str Rt, [base, Widx, UXTW]. With a static offset (mtag>0) the
            // offset folds into the 32-bit index: add Wtmp,Widx,#mtag first. The
            // zext/add(/+const)/inttoptr spine is skipped.
            MLIR_ValueHandle mbase, midx; MLIR_OpHandle z, e, p;
            if (!memfuse_match(ctx, ptr, &mbase, &midx, &z, &e, &p, NULL, NULL))
                LFAIL("llvm->aarch64: memfuse store spine mismatch\n");
            uint8_t rv = use_val_zr(L, val, 9);
            uint8_t rn = use_val(L, mbase, 10);
            uint8_t rm = use_val(L, midx, 11);
            if (!L->ok) return;
            if (mtag != 0) {                         // fold static offset into idx
                emit_add_imm(ctx, blk, 11, rm, (uint16_t)mtag, false);
                rm = 11;
            }
            MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_STRB_REG
                          : sz == 4 ? OP_TYPE_AARCH64_STR_W_REG
                                    : OP_TYPE_AARCH64_STR_X_REG;
            emit_ldst_x_reg(ctx, blk, t, rv, rn, rm);
            return;
        }
        int32_t goff;
        if (L->gfuse && sm_get(L->gfuse, ptr, &goff)) {
            // ptr = addressof @global: one [x27,#off] store (x27 = globals base).
            uint8_t rv = use_val_zr(L, val, 9);
            if (!L->ok) return;
            MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_STRB_IMM
                          : sz == 4 ? OP_TYPE_AARCH64_STR_W
                                    : OP_TYPE_AARCH64_STR_X;
            emit_ldst_x(ctx, blk, t, rv, 27, (uint32_t)goff);
            return;
        }
        if (L->fp_d0_val != MLIR_INVALID_HANDLE && val == L->fp_d0_val && sz == 8) {
            L->fp_d0_val = MLIR_INVALID_HANDLE;
            int32_t aoff;
            if (L->am && sm_get(L->am, ptr, &aoff)) {
                uint32_t sp_off = L->slot_bytes + (uint32_t)aoff;
                if ((sp_off & 7u) == 0 && (sp_off >> 3) <= 4095u) {
                    emit_vop(ctx, blk, 2u /*VOP_STR_D*/, 0, 31, 0, 0, sp_off);
                    break;
                }
            }
            uint8_t rp = use_val(L, ptr, 10);
            if (!L->ok) return;
            emit_vop(ctx, blk, 2u /*VOP_STR_D*/, 0, rp, 0, 0, 0);
            break;
        }
        if (emit_addrfuse_access(L, blk, ptr, val, MLIR_INVALID_HANDLE, sz, true))
            return;
        {
            int32_t aoff;
            if (L->am && sm_get(L->am, ptr, &aoff)) {
                uint32_t sp_off = L->slot_bytes + (uint32_t)aoff;
                if ((sp_off % sz) == 0 && (sp_off / sz) <= 4095u) {
                    uint8_t rv = use_val_zr(L, val, 9);
                    if (!L->ok) return;
                    MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_STRB_IMM
                                  : sz == 2 ? OP_TYPE_AARCH64_STRH_IMM
                                  : sz == 4 ? OP_TYPE_AARCH64_STR_W
                                            : OP_TYPE_AARCH64_STR_X;
                    emit_ldst_x(ctx, blk, t, rv, 31, sp_off);
                    break;
                }
            }
        }
        uint8_t rv = use_val_zr(L, val, 9);
        uint8_t rp = use_val(L, ptr, 10);
        if (!L->ok) return;
        emit_mem_store(ctx, blk, rv, rp, sz);
        break;
    }

    case OP_TYPE_LLVM_LOAD: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        MLIR_ValueHandle ptr = MLIR_GetOpOperand(ctx, op, 0);
        unsigned sz = a64_type_size(ctx, MLIR_GetValueType(ctx, res));
        if (sz != 1 && sz != 2 && sz != 4 && sz != 8)
            LFAIL("llvm->aarch64: unsupported load size %u\n", sz);
        int32_t mtag;
        if (L->memfuse && sm_get(L->memfuse, ptr, &mtag)) {
            MLIR_ValueHandle mbase, midx; MLIR_OpHandle z, e, p;
            if (!memfuse_match(ctx, ptr, &mbase, &midx, &z, &e, &p, NULL, NULL))
                LFAIL("llvm->aarch64: memfuse load spine mismatch\n");
            uint8_t rn = use_val(L, mbase, 10);
            uint8_t rm = use_val(L, midx, 11);
            if (!L->ok) return;
            if (mtag != 0) {                         // fold static offset into idx
                emit_add_imm(ctx, blk, 11, rm, (uint16_t)mtag, false);
                rm = 11;
            }
            uint8_t rd = def_val(L, res, 9);
            MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_LDRB_REG
                          : sz == 4 ? OP_TYPE_AARCH64_LDR_W_REG
                                    : OP_TYPE_AARCH64_LDR_X_REG;
            emit_ldst_x_reg(ctx, blk, t, rd, rn, rm);
            fin_val(L, res, rd);
            return;
        }
        int32_t goff;
        if (L->gfuse && sm_get(L->gfuse, ptr, &goff)) {
            // ptr = addressof @global: one [x27,#off] load (x27 = globals base).
            uint8_t rd = def_val(L, res, 9);
            MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_LDRB_IMM
                          : sz == 4 ? OP_TYPE_AARCH64_LDR_W
                                    : OP_TYPE_AARCH64_LDR_X;
            emit_ldst_x(ctx, blk, t, rd, 27, (uint32_t)goff);
            fin_val(L, res, rd);
            return;
        }
        if (emit_addrfuse_access(L, blk, ptr, MLIR_INVALID_HANDLE, res, sz, false))
            return;
        {
            int32_t aoff;
            if (L->am && sm_get(L->am, ptr, &aoff)) {
                uint32_t sp_off = L->slot_bytes + (uint32_t)aoff;
                if ((sp_off % sz) == 0 && (sp_off / sz) <= 4095u) {
                    uint8_t rd = def_val(L, res, 9);
                    MLIR_OpType t = sz == 1 ? OP_TYPE_AARCH64_LDRB_IMM
                                  : sz == 2 ? OP_TYPE_AARCH64_LDRH_IMM
                                  : sz == 4 ? OP_TYPE_AARCH64_LDR_W
                                            : OP_TYPE_AARCH64_LDR_X;
                    emit_ldst_x(ctx, blk, t, rd, 31, sp_off);
                    fin_val(L, res, rd);
                    break;
                }
            }
        }
        uint8_t rp = use_val(L, ptr, 10);
        if (!L->ok) return;
        uint8_t rd = def_val(L, res, 9);
        emit_mem_load(ctx, blk, rd, rp, sz);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_PTRTOINT: case OP_TYPE_LLVM_INTTOPTR: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        int w = int_type_bits(ctx, res);   // 0 for ptr (64-bit, no mask)
        uint8_t rd = def_val(L, res, 9);
        if (w == 32) {
            emit_uxtw(ctx, blk, rd, r0);
        } else if (w > 0 && w < 64) {
            emit_and_imm_lowbits(ctx, blk, rd, r0, (uint8_t)w, true);
        } else {
            emit_mov_reg(ctx, blk, rd, r0);
        }
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_TRUNC: case OP_TYPE_LLVM_ZEXT: {
        // Both keep the low N bits (our values are stored zero-extended); a
        // mask to the destination (trunc) / source (zext) width suffices.
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int w = ty == OP_TYPE_LLVM_TRUNC ? int_type_bits(ctx, res)
                                       : int_type_bits(ctx, MLIR_GetOpOperand(ctx, op, 0));
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        uint8_t rd = def_val(L, res, 9);
        if (w == 32) {
            // zext i32->i64: UXTW (mov wd,wn) hardware-zeroes the top half. When
            // the source is already zero-extended (its producer wrote a W-form
            // result), the extension is a no-op: emit a plain copy so copy-
            // coalescing can elide it entirely.
            if (ty == OP_TYPE_LLVM_ZEXT &&
                i32_src_zero_extended(ctx, MLIR_GetOpOperand(ctx, op, 0)))
                emit_mov_reg(ctx, blk, rd, r0);
            else
                emit_uxtw(ctx, blk, rd, r0);        // mov wd,wn -> hardware zero-ext
        } else if (w > 0 && w < 64) {
            // A `zext` whose source already has bits >= w clear (a narrow load)
            // needs no mask at all: emit a plain copy for copy-coalescing to
            // elide. Otherwise mask the low w bits in ONE `and rd,r0,#(1<<w)-1`.
            if (ty == OP_TYPE_LLVM_ZEXT &&
                src_low_bits_clear(ctx, MLIR_GetOpOperand(ctx, op, 0), w))
                emit_mov_reg(ctx, blk, rd, r0);
            else
                emit_and_imm_lowbits(ctx, blk, rd, r0, (uint8_t)w, true);
        } else {
            emit_mov_reg(ctx, blk, rd, r0);
        }
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_SEXT: {
        // Sign-extend from the source width via a left-then-arithmetic-right
        // shift pair in 64-bit registers.
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int w = int_type_bits(ctx, MLIR_GetOpOperand(ctx, op, 0));
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        uint8_t rd = def_val(L, res, 9);
        if (w == 8) {
            emit_sxtb(ctx, blk, rd, r0, true);
        } else if (w == 16) {
            emit_sxth(ctx, blk, rd, r0, true);
        } else if (w == 32) {
            if (ssa_is_nonneg32(L, MLIR_GetOpOperand(ctx, op, 0))) {
                if (rd != r0) emit_mov_reg(ctx, blk, rd, r0);
            } else {
                emit_sxtw(ctx, blk, rd, r0);
            }
        } else if (w > 0 && w < 64) {
            emit_load_imm(ctx, blk, 10, (uint64_t)(64 - w), true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_LSL_REG, rd, r0, 10, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_ASR_REG, rd, rd, 10, true);
        } else {
            emit_mov_reg(ctx, blk, rd, r0);
        }
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_MLIR_ADDRESSOF: {
        // Materialise the address of a module-level global: ADRP+ADD against
        // the native data section, offset by the global's slot.
        MLIR_AttributeHandle ga = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_NAME);
        if (ga == MLIR_INVALID_HANDLE)
            LFAIL("llvm->aarch64: addressof missing global_name\n");
        string gnm = MLIR_GetAttributeAsString(ctx, ga);
        if (gnm.size > 0 && gnm.str[0] == '@') { gnm.str++; gnm.size--; }
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        uint8_t rd = def_val(L, res, 9);
        uint32_t off = 0;
        if (L->gm && gmap_get(L->gm, gnm, &off)) {
            string tgt = str_from_cstr_view("linmem_template");
            emit_adrp_data(ctx, blk, rd, tgt, off);
            emit_add_data_lo(ctx, blk, rd, rd, tgt, off);
        } else {
            // Not a data global — materialise the address of a function
            // symbol (ADRP+ADD resolved against the function's text address
            // by the Mach-O encoder).
            emit_adrp_data(ctx, blk, rd, gnm, 0);
            emit_add_data_lo(ctx, blk, rd, rd, gnm, 0);
        }
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_FADD: case OP_TYPE_LLVM_FSUB:
    case OP_TYPE_LLVM_FMUL: case OP_TYPE_LLVM_FDIV: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int fw = fp_width(ctx, res);
        const char *kind = ty == OP_TYPE_LLVM_FADD ? "fadd"
                         : ty == OP_TYPE_LLVM_FSUB ? "fsub"
                         : ty == OP_TYPE_LLVM_FMUL ? "fmul" : "fdiv";
        if (fw == 0) LFAIL("llvm->aarch64: %.*s non-float result\n",
                           ON_ARGS);
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        uint8_t r1 = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 10);
        if (!L->ok) return;
        emit_fmov_gp_v(ctx, blk, /*to_v=*/true, true, 0, r0);
        emit_fmov_gp_v(ctx, blk, /*to_v=*/true, true, 1, r1);
        emit_fp_binop(ctx, blk, kind, fw, 0, 0, 1);
        if (L->fp_d0_val == res) break;
        uint8_t rd = def_val(L, res, 9);
        emit_fmov_gp_v(ctx, blk, /*to_v=*/false, true, rd, 0);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_FNEG: case OP_TYPE_LLVM_INTR_SQRT: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int fw = fp_width(ctx, res);
        const char *kind = ty == OP_TYPE_LLVM_FNEG ? "fneg" : "fsqrt";
        if (fw == 0) LFAIL("llvm->aarch64: %.*s non-float result\n",
                           ON_ARGS);
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        emit_fmov_gp_v(ctx, blk, true, true, 0, r0);
        emit_fp_unop(ctx, blk, kind, fw, 0, 0);
        uint8_t rd = def_val(L, res, 9);
        emit_fmov_gp_v(ctx, blk, false, true, rd, 0);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_FCMP: {
        MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_PREDICATE);
        if (pa == MLIR_INVALID_HANDLE)
            LFAIL("llvm->aarch64: fcmp missing predicate\n");
        int cond = fcmp_pred_to_cond(MLIR_GetAttributeInteger(ctx, pa));
        if (cond < 0)
            LFAIL("llvm->aarch64: unsupported fcmp predicate\n");
        int fw = fp_width(ctx, MLIR_GetOpOperand(ctx, op, 0));
        if (fw == 0) LFAIL("llvm->aarch64: fcmp non-float operand\n");
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        uint8_t r1 = use_val(L, MLIR_GetOpOperand(ctx, op, 1), 10);
        if (!L->ok) return;
        emit_fmov_gp_v(ctx, blk, true, true, 0, r0);
        emit_fmov_gp_v(ctx, blk, true, true, 1, r1);
        emit_fcmp(ctx, blk, fw, 0, 1);
        if (op == L->fuse_root) break;
        uint8_t rd = def_val(L, res, 9);
        emit_cset(ctx, blk, rd, (uint8_t)cond, false);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_FPTOSI: case OP_TYPE_LLVM_FPTOUI: {
        // FP -> int. Result lands in a GP reg; narrow results must be masked
        // back to the slot's zero-extended invariant.
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sign = ty == OP_TYPE_LLVM_FPTOSI;
        int src_w = fp_width(ctx, MLIR_GetOpOperand(ctx, op, 0));
        if (src_w == 0)
            LFAIL("llvm->aarch64: fptosi/fptoui non-float source\n");
        int rw = int_type_bits(ctx, res);
        int dst_w = rw > 32 ? 64 : 32;
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        emit_fmov_gp_v(ctx, blk, true, true, 0, r0);
        uint8_t rd = def_val(L, res, 9);
        emit_fp_cvt(ctx, blk, "f2i", src_w, dst_w, sign, /*rd GP*/rd, /*rn V*/0);
        if (rw > 0 && rw < 32) {
            emit_and_imm_lowbits(ctx, blk, rd, rd, (uint8_t)rw, true);
        }
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_SITOFP: case OP_TYPE_LLVM_UITOFP: {
        // int -> FP. Slots hold zero-extended ints: uitofp can read the full
        // 64-bit slot directly; sitofp must first sign-extend the source width.
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        bool sign = ty == OP_TYPE_LLVM_SITOFP;
        int sw = int_type_bits(ctx, MLIR_GetOpOperand(ctx, op, 0));
        int dst_w = fp_width(ctx, res);
        if (dst_w == 0)
            LFAIL("llvm->aarch64: sitofp/uitofp non-float result\n");
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        if (sign && sw == 32) {
            emit_sxtw(ctx, blk, 9, r0);
            r0 = 9;
        } else if (sign && sw > 0 && sw < 64) {
            emit_load_imm(ctx, blk, 10, (uint64_t)(64 - sw), true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_LSL_REG, 9, r0, 10, true);
            emit_3reg(ctx, blk, OP_TYPE_AARCH64_ASR_REG, 9, 9, 10, true);
            r0 = 9;
        }
        emit_fp_cvt(ctx, blk, "i2f", /*src_w=*/64, dst_w, sign, /*rd V*/0, /*rn GP*/r0);
        uint8_t rd = def_val(L, res, 9);
        emit_fmov_gp_v(ctx, blk, false, true, rd, 0);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_FPEXT: case OP_TYPE_LLVM_FPTRUNC: {
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        int src_w = fp_width(ctx, MLIR_GetOpOperand(ctx, op, 0));
        int dst_w = fp_width(ctx, res);
        if (src_w == 0 || dst_w == 0)
            LFAIL("llvm->aarch64: fpext/fptrunc non-float type\n");
        uint8_t r0 = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 9);
        if (!L->ok) return;
        emit_fmov_gp_v(ctx, blk, true, true, 0, r0);
        emit_fp_cvt(ctx, blk, "f2f", src_w, dst_w, false, 0, 0);
        uint8_t rd = def_val(L, res, 9);
        emit_fmov_gp_v(ctx, blk, false, true, rd, 0);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_INTR_WASM_MEMORY_SIZE: {
        // `__builtin_wasm_memory_size(0)` from tinyc. When the module
        // carries a `__wasm_mem_pages` scalar (wasmssa->llvm path), read
        // it via the x27 globals-cluster pin; otherwise the current memory
        // size is 0 (direct-source probes with no runtime setup).
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        uint8_t rd = def_val(L, res, 9);
        if (emit_load_wasm_mem_pages(L, blk, rd)) {
            fin_val(L, res, rd);
            return;
        }
        emit_load_imm(ctx, blk, rd, 0, false);
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_INTR_WASM_MEMORY_GROW: {
        // `__builtin_wasm_memory_grow(0, delta)`: bump `__wasm_mem_pages` by
        // `delta`, capped at 65536 pages; return the old count or -1 on failure.
        // Mirrors mlir_wasmssa_to_llvm.c OP_TYPE_WASMSSA_MEMORY_GROW.
        MLIR_ValueHandle res = MLIR_GetOpResult(ctx, op, 0);
        uint8_t rd = def_val(L, res, 9);
        if (!emit_load_wasm_mem_pages(L, blk, 9)) {
            // Direct-source probe: grow(0,0) returns 0 pages.
            emit_load_imm(ctx, blk, rd, 0, false);
            fin_val(L, res, rd);
            return;
        }
        // Only x9/x10/x11 are lowering scratch; x12..x15 belong to the
        // register allocator's pool and may hold live values. `delta` may
        // live in its home register rather than in the scratch we offered.
        uint8_t delta = use_val(L, MLIR_GetOpOperand(ctx, op, 0), 10);
        if (!L->ok) return;
        emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 11, 9, delta, false); // w11 = old+delta
        emit_load_imm(ctx, blk, 10, 65536, false);                     // w10 = cap
        emit_cmp_reg(ctx, blk, 11, 10, false);                         // ule via LS
        emit_csel(ctx, blk, 11, 11, 9, 9, false);                      // stored = ok? new : old
        // The store may use x10 as its address scratch; it leaves the flags
        // (and x9 = old) intact for the result select below.
        if (!emit_store_wasm_mem_pages(L, blk, 11)) {
            L->ok = false;
            return;
        }
        emit_load_imm(ctx, blk, 10, 0xffffffffu, false);               // w10 = -1
        emit_csel(ctx, blk, rd, 9, 10, 9, false);                      // old or -1
        fin_val(L, res, rd);
        break;
    }

    case OP_TYPE_LLVM_CALL_INTRINSIC: {
        if (is_fdot2(ctx, op)) { emit_fdot2(L, op); break; }
        LFAIL("llvm->aarch64: unsupported intrinsic '%.*s' in '%.*s'\n",
              (int)MLIR_GetCallee(ctx, op).size, MLIR_GetCallee(ctx, op).str,
              (int)L->sym.size, L->sym.str);
    }

    default:
        LFAIL("llvm->aarch64: unsupported op '%.*s' in '%.*s'\n",
              ON_ARGS, (int)L->sym.size, L->sym.str);
    }
    #undef ON_ARGS
}

// Recursively assign an 8-byte frame slot to every block arg and op result
// reachable in `block` (including any nested regions).
static void assign_slots_block(MLIR_Context *ctx, SlotMap *sm,
                               MLIR_BlockHandle block, int32_t *nslots) {
    size_t na = MLIR_GetBlockNumArgs(ctx, block);
    for (size_t i = 0; i < na; i++)
        sm_put(sm, MLIR_GetBlockArg(ctx, block, i), (*nslots)++);
    size_t no = MLIR_GetBlockNumOps(ctx, block);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, block, i);
        if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_ALLOCA) continue;
        int64_t cv; uint8_t c64;
        // Integer constants are rematerialized at each use (no frame slot).
        if (const_int_val(ctx, op, &cv, &c64)) continue;
        size_t nr = MLIR_GetOpNumResults(ctx, op);
        for (size_t r = 0; r < nr; r++)
            sm_put(sm, MLIR_GetOpResult(ctx, op, r), (*nslots)++);
        size_t ng = MLIR_GetOpNumRegions(ctx, op);
        for (size_t g = 0; g < ng; g++) {
            MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, op, g);
            size_t nbk = MLIR_GetRegionNumBlocks(ctx, rg);
            for (size_t b = 0; b < nbk; b++)
                assign_slots_block(ctx, sm, MLIR_GetRegionBlock(ctx, rg, b), nslots);
        }
    }
}

// Post-pass for the global allocator path (alloc_regs_global already filled
// `sm` with reused slots for spilled values and `rm` with register homes). Walk
// every value and give a UNIQUE slot ONLY to those the allocator did not place:
//   * already in `sm` (spilled, reused slot) or in `rm` (register-homed): skip;
//   * integer constants: rematerialized, no slot;
//   * anything else: a fresh unique slot. This covers (a) entry params when
//     TINYC_NO_PARAM_HOME disables param homing (the allocator never numbers
//     them) and (b) memfuse-spine / base-pin values in the `skip` set, which
//     emit no code but, per b7ba0fb, must occupy isolated storage that never
//     ALIASES a live spilled slot (sharing a single scratch slot among them
//     re-triggers a latent miscompile -> infinite recursion in self-host).
static void assign_post_slots(MLIR_Context *ctx, SlotMap *sm, SlotMap *rm,
                              SlotMap *skip, SlotMap *memspine, SlotMap *uc,
                              bool is_entry, MLIR_BlockHandle block, int32_t *nslots) {
    int32_t dummy;
    size_t na = MLIR_GetBlockNumArgs(ctx, block);
    for (size_t i = 0; i < na; i++) {
        MLIR_ValueHandle a = MLIR_GetBlockArg(ctx, block, i);
        if (sm_get(sm, a, &dummy) || (rm && sm_get(rm, a, &dummy))) continue;
        if (skip && sm_get(skip, a, &dummy)) continue;
        if (memspine && sm_get(memspine, a, &dummy)) continue;
        if (is_entry && uc) {
            int32_t u = 0;
            if (!sm_get(uc, a, &u) || u == 0) continue;
        }
        sm_put(sm, a, (*nslots)++);
    }
    size_t no = MLIR_GetBlockNumOps(ctx, block);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, block, i);
        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
        if (ot == OP_TYPE_LLVM_ALLOCA) continue;
        int64_t cv; uint8_t c64;
        if (const_int_val(ctx, op, &cv, &c64)) continue;
        size_t nr = MLIR_GetOpNumResults(ctx, op);
        for (size_t r = 0; r < nr; r++) {
            MLIR_ValueHandle rv = MLIR_GetOpResult(ctx, op, r);
            if (sm_get(sm, rv, &dummy) || (rm && sm_get(rm, rv, &dummy))) continue;
            if (skip && sm_get(skip, rv, &dummy)) continue;
            if (memspine && sm_get(memspine, rv, &dummy)) continue;
            if (uc && ot == OP_TYPE_LLVM_CALL) {
                int32_t u = 0;
                if (!sm_get(uc, rv, &u) || u == 0) continue;
            }
            sm_put(sm, rv, (*nslots)++);
        }
    }
}

// Recursive prepass: assign each llvm.alloca result a byte offset within the
// alloca region (placed above the slot region). Returns total alloca bytes.
static bool collect_allocas(MLIR_Context *ctx, SlotMap *am,
                            MLIR_BlockHandle block, uint32_t *bytes) {
    size_t no = MLIR_GetBlockNumOps(ctx, block);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, block, i);
        if (MLIR_GetOpType(ctx, op) == OP_TYPE_LLVM_ALLOCA &&
            MLIR_GetOpNumResults(ctx, op) == 1) {
            MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, op, MLIR_KEY_ELEM_TYPE);
            if (eta == MLIR_INVALID_HANDLE) return false;
            MLIR_TypeHandle et = MLIR_GetAttributeTypeValue(ctx, eta);
            unsigned esz = a64_type_size(ctx, et);
            if (esz == 0) return false;
            int64_t cnt = 1;
            if (MLIR_GetOpNumOperands(ctx, op) >= 1) {
                MLIR_OpHandle cd = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, op, 0));
                if (cd == MLIR_INVALID_HANDLE ||
                    MLIR_GetOpType(ctx, cd) != OP_TYPE_LLVM_MLIR_CONSTANT)
                    return false;
                cnt = MLIR_GetAttributeInteger(ctx, 
                          MLIR_GetOpAttr(ctx, cd, MLIR_KEY_VALUE));
            }
            unsigned al = a64_type_align(ctx, et);
            if (al < 8) al = 8;
            *bytes = llvm_align_up(*bytes, al);
            sm_put(am, MLIR_GetOpResult(ctx, op, 0), (int32_t)*bytes);
            *bytes += (uint32_t)(esz * cnt);
        }
        size_t ng = MLIR_GetOpNumRegions(ctx, op);
        for (size_t g = 0; g < ng; g++) {
            MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, op, g);
            size_t nbk = MLIR_GetRegionNumBlocks(ctx, rg);
            for (size_t b = 0; b < nbk; b++)
                if (!collect_allocas(ctx, am, MLIR_GetRegionBlock(ctx, rg, b), bytes))
                    return false;
        }
    }
    return true;
}

// fn_target.size > 0: the slot holds that function's address plus target_off
// (a byte addend). Otherwise target_off is an offset in the data blob.
typedef struct {
    uint32_t slot_off;
    uint32_t target_off;
    string fn_target;
} PtrReloc;

// ---------------------------------------------------------------------------
// Pre-scan the module for `llvm.mlir.global` ops. Each global gets an
// 8-aligned byte offset in a single native data blob (emitted as one
// `aarch64.data_init` record into the __linmem_template data section). The
// name->offset map drives `llvm.mlir.addressof` lowering. Scalar globals
// store their integer/float `value`; aggregate globals (e.g. string
// literals) store the raw bytes of a string `value`; pointer globals
// initialised with the address of another global (region: addressof +
// return) become an internal data->data pointer reloc (emitted as an
// `aarch64.data_ptr`). Absent values are zero-filled. Returns false on an
// unsupported global.
typedef struct {
    uint32_t slot_off;
    string target;
    string owner;
    int64_t addend;
} A64PendingReloc;
typedef struct {
    uint32_t base_off;
    A64PendingReloc **pend;
    size_t *pend_cap;
    size_t *n_pend;
    string owner;
    int64_t addend;
} A64RelocCtx;

static int a64_global_fail_reports;

static void a64_report_global(string name, const char *why) {
    if (a64_global_fail_reports == 80) {
        fprintf(stderr, "llvm->aarch64: further unsupported module-level globals omitted\n");
    }
    if (a64_global_fail_reports >= 80) {
        a64_global_fail_reports++;
        return;
    }
    a64_global_fail_reports++;
    fprintf(stderr, "llvm->aarch64: unsupported module-level global '%.*s': %s\n",
            name.str ? (int)name.size : 0, name.str ? name.str : "",
            why ? why : "unknown");
}

static const char *a64_attr_kind_name(MLIR_AttrKind k) {
    switch (k) {
    case MLIR_ATTR_KIND_INTEGER: return "integer";
    case MLIR_ATTR_KIND_FLOAT:   return "float";
    case MLIR_ATTR_KIND_STRING:  return "string";
    case MLIR_ATTR_KIND_BOOL:    return "bool";
    case MLIR_ATTR_KIND_ARRAY:   return "array";
    case MLIR_ATTR_KIND_DICT:    return "dictionary";
    case MLIR_ATTR_KIND_TYPE:    return "type";
    default:                     return "other";
    }
}

// First few ops of a global's initializer region, for the diagnostic.
static void a64_region_ops(MLIR_Context *ctx, MLIR_OpHandle op, char *buf, size_t cap) {
    if (cap == 0) return;
    buf[0] = 0;
    if (MLIR_GetOpNumRegions(ctx, op) == 0 ||
        MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, op, 0)) == 0) {
        snprintf(buf, cap, "no region");
        return;
    }
    MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, MLIR_GetOpRegion(ctx, op, 0), 0);
    size_t nb = MLIR_GetBlockNumOps(ctx, blk);
    size_t lim = nb < 6 ? nb : 6;
    size_t used = 0;
    for (size_t i = 0; i < lim; i++) {
        string n = MLIR_GetOpTypeName(ctx, MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, i)));
        int wr = snprintf(buf + used, cap - used, "%s%.*s",
                          i ? " " : "", (int)n.size, n.str ? n.str : "");
        if (wr < 0 || (size_t)wr >= cap - used) { buf[cap - 1] = 0; return; }
        used += (size_t)wr;
    }
    if (nb > lim) snprintf(buf + used, cap - used, " ...(%zu ops)", nb);
}

static void a64_on_global_reloc(void *ud, unsigned rel_off, string target) {
    A64RelocCtx *rc = (A64RelocCtx *)ud;
    if (*rc->n_pend == *rc->pend_cap) {
        *rc->pend_cap = *rc->pend_cap ? *rc->pend_cap * 2 : 8;
        *rc->pend = (A64PendingReloc *)realloc(*rc->pend, *rc->pend_cap * sizeof(**rc->pend));
    }
    (*rc->pend)[*rc->n_pend].slot_off = rc->base_off + rel_off;
    (*rc->pend)[*rc->n_pend].target = target;
    (*rc->pend)[*rc->n_pend].owner = rc->owner;
    (*rc->pend)[*rc->n_pend].addend = rc->addend;
    (*rc->n_pend)++;
}

// True when `name` is a function this module will emit (a body, or a
// setjmp/longjmp declaration replaced by a synthesized function).
static bool a64_sym_eq(string a, string b) {
    if (a.size && a.str && a.str[0] == '@') { a.str++; a.size--; }
    if (b.size && b.str && b.str[0] == '@') { b.str++; b.size--; }
    return a.size == b.size && (a.size == 0 || memcmp(a.str, b.str, a.size) == 0);
}

static bool a64_module_defines_func(MLIR_Context *ctx, MLIR_BlockHandle mb, string name) {
    size_t no = MLIR_GetBlockNumOps(ctx, mb);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_FUNC) continue;
        MLIR_AttributeHandle sa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME);
        if (sa == MLIR_INVALID_HANDLE) continue;
        string sym = MLIR_GetAttributeString(ctx, sa);
        if (sym.size && sym.str && sym.str[0] == '@') { sym.str++; sym.size--; }
        if (!a64_sym_eq(sym, name)) continue;
        if (func_has_body(ctx, op)) return true;
        // Declared, then synthesized below when the declaration is seen.
        if (sym.size == 14 && memcmp(sym.str, "__tinyc_setjmp", 14) == 0) return true;
        if (sym.size == 15 && memcmp(sym.str, "__tinyc_longjmp", 15) == 0) return true;
    }
    return false;
}

static bool collect_globals(MLIR_Context *ctx, MLIR_BlockHandle mb,
                            GlobalMap *gm, uint8_t **blob_out,
                            uint32_t *blob_len_out,
                            PtrReloc **relocs_out, size_t *n_relocs_out) {
    size_t nops = MLIR_GetBlockNumOps(ctx, mb);
    size_t cap = 0;
    for (size_t i = 0; i < nops; i++)
        if (MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, mb, i)) == OP_TYPE_LLVM_MLIR_GLOBAL)
            cap++;
    gm->e = cap ? (GlobalEnt *)calloc(cap, sizeof(GlobalEnt)) : NULL;
    gm->n = 0;

    // Pending pointer relocs hold the target global NAME (it may be a
    // forward reference), resolved to an offset after all globals are placed.
    size_t pend_cap = cap ? cap : 8;
    A64PendingReloc *pend = (A64PendingReloc *)calloc(pend_cap, sizeof(A64PendingReloc));
    size_t n_pend = 0;

    uint8_t *blob = NULL;
    uint32_t blen = 0, bcap = 0;
    bool failed = false;
    a64_global_fail_reports = 0;

    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_MLIR_GLOBAL) continue;

        MLIR_AttributeHandle na = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME);
        MLIR_AttributeHandle ta = MLIR_GetOpAttr(ctx, op, MLIR_KEY_GLOBAL_TYPE);
        string name = (string){0};
        if (na != MLIR_INVALID_HANDLE) name = MLIR_GetAttributeString(ctx, na);
        if (na == MLIR_INVALID_HANDLE || ta == MLIR_INVALID_HANDLE) {
            a64_report_global(name, na == MLIR_INVALID_HANDLE
                              ? "missing sym_name" : "missing global_type");
            failed = true;
            continue;
        }
        MLIR_TypeHandle gty = MLIR_GetAttributeTypeValue(ctx, ta);
        unsigned sz = a64_type_size(ctx, gty);
        // An empty struct (GNU C) still gets one byte, as an object of its own.
        if (sz == 0 && llvm_type_is_empty(ctx, gty, 8)) sz = 1;
        if (sz == 0) {
            string ts = MLIR_GetTypeString(ctx, gty);
            int tn = ts.size > 96 ? 96 : (int)ts.size;
            char why[160];
            snprintf(why, sizeof why, "zero-size type '%.*s'", tn, ts.str ? ts.str : "");
            a64_report_global(name, why);
            failed = true;
            continue;
        }

        uint32_t off = (blen + 7u) & ~7u;
        uint32_t need = off + sz;
        if (need > bcap) {
            uint32_t ncap = bcap ? bcap * 2 : 64;
            while (ncap < need) ncap *= 2;
            blob = (uint8_t *)realloc(blob, ncap);
            memset(blob + bcap, 0, ncap - bcap);
            bcap = ncap;
        }
        memset(blob + blen, 0, off - blen);   // alignment padding
        memset(blob + off, 0, sz);

        bool skip = false;
        MLIR_AttributeHandle va = MLIR_GetOpAttr(ctx, op, MLIR_KEY_VALUE);
        if (va != MLIR_INVALID_HANDLE) {
            MLIR_AttrKind vk = MLIR_GetAttributeKind(ctx, va);
            if (vk == MLIR_ATTR_KIND_STRING) {
                string s = MLIR_GetAttributeAsString(ctx, va);
                size_t n = s.size < sz ? s.size : sz;
                memcpy(blob + off, s.str, n);
            } else if (vk == MLIR_ATTR_KIND_INTEGER ||
                       vk == MLIR_ATTR_KIND_BOOL) {
                uint64_t v = (uint64_t)MLIR_GetAttributeInteger(ctx, va);
                for (unsigned b = 0; b < sz && b < 8; b++)
                    blob[off + b] = (uint8_t)(v >> (8 * b));
            } else if (vk == MLIR_ATTR_KIND_FLOAT) {
                double d = MLIR_GetAttributeFloat(ctx, va);
                uint64_t bits = 0;
                if (sz == 4) { float f = (float)d; uint32_t b32;
                               memcpy(&b32, &f, 4); bits = b32; }
                else if (sz == 8) { memcpy(&bits, &d, 8); }
                else {
                    char why[64];
                    snprintf(why, sizeof why, "float value for a %u-byte global", sz);
                    a64_report_global(name, why);
                    skip = true;
                }
                if (!skip) {
                    for (unsigned b = 0; b < sz && b < 8; b++)
                        blob[off + b] = (uint8_t)(bits >> (8 * b));
                }
            } else {
                string as = MLIR_GetAttributeAsString(ctx, va);
                int an = as.size > 48 ? 48 : (int)as.size;
                char why[128];
                if (an > 0)
                    snprintf(why, sizeof why, "unsupported value attribute kind %s '%.*s'",
                             a64_attr_kind_name(vk), an, as.str);
                else
                    snprintf(why, sizeof why, "unsupported value attribute kind %s",
                             a64_attr_kind_name(vk));
                a64_report_global(name, why);
                skip = true;
            }
        } else {
            size_t save_pend = n_pend;
            A64RelocCtx rc = { off, &pend, &pend_cap, &n_pend, name };
            if (llvm_global_init_bytes_relocs(ctx, op, gty, 8,
                                              blob + off, sz, a64_on_global_reloc, &rc)) {
                // Constant aggregate initializer (llvm.insertvalue chain, with optional ptr relocs).
            } else {
                n_pend = save_pend;
                if (MLIR_GetOpNumRegions(ctx, op) > 0 &&
                    MLIR_GetRegionNumBlocks(ctx, MLIR_GetOpRegion(ctx, op, 0)) > 0) {
                    // Region-init pointer global: scan for addressof @target + return.
                    MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, MLIR_GetOpRegion(ctx, op, 0), 0);
                    size_t nb = MLIR_GetBlockNumOps(ctx, blk);
                    string target = (string){0};
                    int64_t addend = 0;
                    bool only_trivial = true;
                    bool addr_ok = true;
                    for (size_t bi = 0; bi < nb; bi++) {
                        MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, blk, bi);
                        MLIR_OpType opn_ty = MLIR_GetOpType(ctx, bop);
                        if (opn_ty == OP_TYPE_LLVM_MLIR_ADDRESSOF) {
                            MLIR_AttributeHandle ga =
                                MLIR_GetOpAttr(ctx, bop, MLIR_KEY_GLOBAL_NAME);
                            if (ga == MLIR_INVALID_HANDLE)
                                ga = MLIR_GetOpAttr(ctx, bop, MLIR_KEY_VALUE);
                            if (ga == MLIR_INVALID_HANDLE) {
                                a64_report_global(name, "addressof missing global name");
                                addr_ok = false;
                                break;
                            }
                            string ts = MLIR_GetAttributeAsString(ctx, ga);
                            if (ts.size && ts.str[0] == '@') { ts.str++; ts.size--; }
                            target = ts;
                        } else if (opn_ty == OP_TYPE_LLVM_GEP) {
                            // `T *p = &arr[i]` / `arr + i`: one constant index,
                            // scaled by the GEP element size (i8 => byte offset).
                            MLIR_AttributeHandle ia =
                                MLIR_GetOpAttr(ctx, bop, MLIR_KEY_RAW_CONSTANT_INDICES);
                            int64_t idx[4];
                            size_t ni = ia != MLIR_INVALID_HANDLE
                                ? llvm_position_indices(ctx, ia, idx, 4) : 0;
                            unsigned esz = 1;
                            MLIR_AttributeHandle eta =
                                MLIR_GetOpAttr(ctx, bop, MLIR_KEY_ELEM_TYPE);
                            if (eta != MLIR_INVALID_HANDLE) {
                                unsigned s = a64_type_size(ctx, MLIR_GetAttributeTypeValue(ctx, eta));
                                if (s) esz = s;
                            }
                            if (ni == 1 && MLIR_GetOpNumOperands(ctx, bop) == 1)
                                addend += idx[0] * (int64_t)esz;
                            else
                                only_trivial = false;
                        } else if (opn_ty != OP_TYPE_LLVM_MLIR_ZERO &&
                                   opn_ty != OP_TYPE_LLVM_MLIR_UNDEF &&
                                   opn_ty != OP_TYPE_LLVM_MLIR_POISON &&
                                   opn_ty != OP_TYPE_LLVM_RETURN) {
                            only_trivial = false;
                        }
                    }
                    if (!addr_ok) {
                        skip = true;
                    } else if (target.str && !only_trivial) {
                        char ops[160];
                        a64_region_ops(ctx, op, ops, sizeof ops);
                        char why[240];
                        snprintf(why, sizeof why,
                                 "non-trivial pointer initializer (ops: %s)", ops);
                        a64_report_global(name, why);
                        skip = true;
                    } else if (target.str) {
                        if (sz < 8) {
                            a64_report_global(name, "pointer global is smaller than 8 bytes");
                            skip = true;
                        } else {
                            rc.addend = addend;
                            a64_on_global_reloc(&rc, 0, target);
                        }
                    } else if (!only_trivial) {
                        char ops[160];
                        a64_region_ops(ctx, op, ops, sizeof ops);
                        const char *hr = llvm_global_init_fail_reason();
                        char why[420];
                        snprintf(why, sizeof why, "non-trivial initializer region (%s; ops: %s)",
                                 hr ? hr : "unrecognized", ops);
                        a64_report_global(name, why);
                        skip = true;
                    }
                    // else: zero / undef / poison only, or no region at all.
                }
            }
        }
        if (skip) { failed = true; continue; }
        blen = need;

        gm->e[gm->n].name = name;
        gm->e[gm->n].off  = off;
        gm->e[gm->n].size = sz;
        gm->n++;
    }

    // Resolve pending pointer relocs now that every global has an offset.
    // Group unresolved targets by the global that owns them so one table of
    // function pointers is one diagnostic, not one line per slot.
    PtrReloc *relocs = n_pend ? (PtrReloc *)calloc(n_pend, sizeof(PtrReloc))
                              : NULL;
    string bad_owner = (string){0};
    string bad_first = (string){0};
    int bad_n = 0;
    size_t n_ok = 0;
    for (size_t k = 0; k < n_pend; k++) {
        uint32_t toff = 0;
        bool is_data = gmap_get(gm, pend[k].target, &toff);
        bool is_func = !is_data && a64_module_defines_func(ctx, mb, pend[k].target);
        if (!is_data && !is_func) {
            bool same = bad_n > 0 && bad_owner.size == pend[k].owner.size &&
                        (bad_owner.size == 0 ||
                         memcmp(bad_owner.str, pend[k].owner.str, bad_owner.size) == 0);
            if (!same) {
                if (bad_n > 0) {
                    char why[256];
                    if (bad_n == 1)
                        snprintf(why, sizeof why, "unresolved reloc target '%.*s'",
                                 (int)bad_first.size, bad_first.str ? bad_first.str : "");
                    else
                        snprintf(why, sizeof why,
                                 "unresolved reloc target '%.*s' and %d more",
                                 (int)bad_first.size, bad_first.str ? bad_first.str : "",
                                 bad_n - 1);
                    a64_report_global(bad_owner, why);
                    failed = true;
                }
                bad_owner = pend[k].owner;
                bad_first = pend[k].target;
                bad_n = 1;
            } else {
                bad_n++;
            }
            continue;
        }
        if (is_data) {
            int64_t abs_off = (int64_t)toff + pend[k].addend;
            if (abs_off < 0) {
                char why[192];
                snprintf(why, sizeof why, "reloc addend for '%.*s' is before the target",
                         (int)pend[k].target.size, pend[k].target.str ? pend[k].target.str : "");
                a64_report_global(pend[k].owner, why);
                failed = true;
                continue;
            }
            relocs[n_ok].target_off = (uint32_t)abs_off;
            relocs[n_ok].fn_target = (string){0};
        } else {
            if (pend[k].addend < 0) {
                char why[192];
                snprintf(why, sizeof why, "negative reloc addend for function '%.*s'",
                         (int)pend[k].target.size, pend[k].target.str ? pend[k].target.str : "");
                a64_report_global(pend[k].owner, why);
                failed = true;
                continue;
            }
            relocs[n_ok].fn_target = pend[k].target;
            relocs[n_ok].target_off = (uint32_t)pend[k].addend;
        }
        relocs[n_ok].slot_off = pend[k].slot_off;
        n_ok++;
    }
    if (bad_n > 0) {
        char why[256];
        if (bad_n == 1)
            snprintf(why, sizeof why, "unresolved reloc target '%.*s'",
                     (int)bad_first.size, bad_first.str ? bad_first.str : "");
        else
            snprintf(why, sizeof why, "unresolved reloc target '%.*s' and %d more",
                     (int)bad_first.size, bad_first.str ? bad_first.str : "",
                     bad_n - 1);
        a64_report_global(bad_owner, why);
        failed = true;
    }
    free(pend);
    if (failed) {
        free(blob); free(relocs);
        return false;
    }

    *blob_out = blob;
    *blob_len_out = blen;
    *relocs_out = relocs;
    *n_relocs_out = n_ok;
    return true;
}


// ---------------------------------------------------------------------------
// Multi-block CFG lowering. Used for every function whose body is an explicit
// `llvm.br` / `llvm.cond_br` control-flow graph: the `--from-wasm` lifter
// output (mlir_wasmssa_to_llvm.c) and native C lowered by
// MLIR_LowerToLLVMDialect. Blocks may carry block arguments (mem2reg
// introduces them); each branch edge resolves them with a parallel move
// (emit_edge_copies). Each source block maps 1:1 to an output `aarch64`
// block; non-terminator ops reuse `lower_op`.
// ---------------------------------------------------------------------------
static MLIR_BlockHandle map_block(MLIR_BlockHandle *src, MLIR_BlockHandle *dst,
                                  size_t n, MLIR_BlockHandle s) {
    for (size_t i = 0; i < n; i++)
        if (src[i] == s) return dst[i];
    return MLIR_INVALID_HANDLE;
}

// Callee-saved register pool for the linear-scan allocator: x19..x26. x27 and
// x28 are RESERVED (x28 = linear-memory base, x27 = data/globals base), each
// set once in synth_start, then preserved for the lifetime of the program —
// every function treats them as callee-saved and never clobbers them because
// they are outside the pool, so the base values flow through the whole call
// tree with no per-function reload). Linmem loads/stores read base from x28
// directly (see base-pinning in select_func_cfg); wasm-global loads/stores read
// the data base from x27 (see global-pinning in select_func_cfg). Mirrors the
// deleted WMIR backend, which dedicated x28 to linmem and x27 to wasm globals.
#define A64_NSAVED 8
#define A64_SAVE_BASE 19

// Register-allocation pool. Caller-saved registers come FIRST so non-call-
// crossing values prefer them (they need no prologue save/restore); callee-
// saved come LAST so they are reached only under pressure, kept available for
// call-crossing values that can live nowhere else.
//   pool index 0..8   -> x0..x8    (caller-saved: AAPCS arg/result regs)
//   pool index 9..12  -> x12..x15  (caller-saved: temporaries)
//   pool index 13..20 -> x19..x26  (callee-saved: x27=data base, x28=linmem
//                                   base both reserved out of the pool)
// x0..x8 are clobbered by every `bl`, so a call-crossing value may not live
// there, but the vast majority of values are short-lived and call-free, so
// adding them roughly doubles the usable pool and cuts spill traffic. The
// call-arg / entry-param / call-result paths route through a general parallel-
// move resolver (resolve_parallel), so an operand homed in an arg register
// never clobbers another live arg. x9/x10/x11 stay reserved as lowering scratch
// (and x16/x17 for the indirect-call target and >8-arg stack-pointer save), so
// they are NOT in the pool. Mirrors the deleted WMIR backend's 21-register pool.
// a64_pool_reg() maps pool index -> phys reg by arithmetic (no brace-init array,
// which the self-hosting tinyC front end does not lower).
#define A64_NPOOL  21
#define A64_NCALLER 13
// Number of block-arg home registers reserved from the top of the callee-saved
// range (pool 20 -> x26, 19 -> x25, ... down). Tuned empirically (frozen bench):
// 6 homes the hottest loop-carried args. The edge parallel-move resolver
// (emit_edge_copies) handles arbitrary cycles, so any count is correct.
#define A64_NHOME  6
static inline uint8_t a64_pool_reg(int pk) {
    if (pk < 9)  return (uint8_t)pk;                  // x0..x8
    if (pk < 13) return (uint8_t)(12 + (pk - 9));     // x12..x15
    return (uint8_t)(A64_SAVE_BASE + (pk - A64_NCALLER)); // x19..x26
}

// Save (or, with restore=true, reload) the callee-saved registers selected by
// `mask` (bit k = save_regs[k]) to/from the per-frame save area at byte offset
// `base` and up. Emitted just after the prologue and just before each epilogue.
static void emit_callee_saves(MLIR_Context *ctx, MLIR_BlockHandle blk,
                              uint32_t mask, const uint8_t *save_regs, int nsaved,
                              uint32_t base, bool restore) {
    bool pair_ok = getenv("TINYC_NO_STP") == NULL;
    uint8_t breg = 31;
    uint32_t off = base;
    if (pair_ok && base > 504u) {
        int cnt = 0;
        for (int j = 0; j < nsaved; j++) if (mask & (1u << j)) cnt++;
        if (cnt >= 4) {
            if (base <= 4095u) {
                emit_add_imm(ctx, blk, 16, 31, (uint16_t)base, true);
            } else {
                emit_add_imm(ctx, blk, 16, 31, 0, true);
                emit_load_imm(ctx, blk, 17, (uint64_t)base, true);
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_ADD_REG, 16, 16, 17, true);
            }
            breg = 16;
            off = 0;
        }
    }
    int k = 0;
    while (k < nsaved) {
        if (!(mask & (1u << k))) { k++; continue; }
        int k2 = k + 1;
        while (k2 < nsaved && !(mask & (1u << k2))) k2++;
        uint8_t r1 = save_regs[k];
        // STP/LDP encodes a signed imm7 scaled by 8 (byte offset -512..504).
        // Saved regs are packed at consecutive 8-byte slots, so one pair
        // covers the same bytes as two str/ldr.
        if (pair_ok && k2 < nsaved && (off & 7u) == 0 && off <= 504u) {
            uint8_t r2 = save_regs[k2];
            if (restore) emit_ldp_x(ctx, blk, r1, r2, breg, off);
            else         emit_stp_x(ctx, blk, r1, r2, breg, off);
            off += 16;
            k = k2 + 1;
        } else {
            if (restore) emit_ldr_x_off(ctx, blk, r1, breg, off);
            else         emit_str_x_off(ctx, blk, r1, breg, off);
            off += 8;
            k++;
        }
    }
}

// True when the frame is nothing but the callee-save area. The saves then
// share one allocation with fp/lr:
//   stp x19, x20, [sp, #-(frame+16)]!
//   stp fp, lr, [sp, #frame]
//   add fp, sp, #frame
// instead of stp fp/lr; mov fp,sp; sub sp; stp saves.
static bool compact_frame_ok(uint32_t mask, uint32_t save_base, uint32_t frame) {
    if (getenv("TINYC_NO_COMPACT_FRAME") != NULL) return false;
    if (mask == 0 || save_base != 0) return false;
    if (frame < 16 || (frame & 15u) != 0) return false;
    if (frame + 16u > 512u) return false;
    return true;
}

// `restore` emits the matching epilogue. The first saved register (or the
// first pair) is the writeback that moves sp; the rest, then fp/lr, use
// offsets from the final sp. Memory layout matches emit_callee_saves: saved
// regs packed from [sp,#0].
static void emit_compact_frame(MLIR_Context *ctx, MLIR_BlockHandle blk,
                               uint32_t mask, const uint8_t *save_regs, int nsaved,
                               uint32_t frame, bool restore) {
    int regs[12];
    int n = 0;
    int k;
    for (k = 0; k < nsaved; k++)
        if (mask & (1u << k)) regs[n++] = save_regs[k];
    int32_t total = (int32_t)(frame + 16u);
    if (!restore) {
        if (n >= 2) {
            emit_pair_wb(ctx, blk, (uint8_t)regs[0], (uint8_t)regs[1], 31, -total, true);
            k = 2;
        } else {
            emit_str_x_pre(ctx, blk, (uint8_t)regs[0], 31, -total);
            k = 1;
        }
        uint32_t off = (uint32_t)k * 8u;
        while (k < n) {
            if (k + 1 < n) {
                emit_stp_x(ctx, blk, (uint8_t)regs[k], (uint8_t)regs[k + 1], 31, off);
                off += 16;
                k += 2;
            } else {
                emit_str_x(ctx, blk, (uint8_t)regs[k], 31, off);
                off += 8;
                k++;
            }
        }
        emit_stp_x(ctx, blk, 29, 30, 31, frame);
        emit_add_imm(ctx, blk, 29, 31, (uint16_t)frame, true);
    } else {
        emit_ldp_x(ctx, blk, 29, 30, 31, frame);
        k = n >= 2 ? 2 : 1;
        uint32_t off = (uint32_t)k * 8u;
        while (k < n) {
            if (k + 1 < n) {
                emit_ldp_x(ctx, blk, (uint8_t)regs[k], (uint8_t)regs[k + 1], 31, off);
                off += 16;
                k += 2;
            } else {
                emit_ldr_x(ctx, blk, (uint8_t)regs[k], 31, off);
                off += 8;
                k++;
            }
        }
        if (n >= 2)
            emit_pair_wb(ctx, blk, (uint8_t)regs[0], (uint8_t)regs[1], 31, total, false);
        else
            emit_ldr_x_post(ctx, blk, (uint8_t)regs[0], 31, total);
    }
}

// Returns true and sets *src to operand 0 if `op` is a single-source cast that
// lowers to instructions reading only operand 0 and writing the result (so the
// result may safely share operand 0's home register: every branch in these
// handlers is correct when rd == r0, and the pure-move cases collapse to a
// `mov rd,rd` that emit_mov_reg drops entirely). Drives copy coalescing.
bool cast_src(MLIR_Context *ctx, MLIR_OpHandle op, MLIR_ValueHandle *src) {
    switch (MLIR_GetOpType(ctx, op)) {
    case OP_TYPE_LLVM_INTTOPTR: case OP_TYPE_LLVM_PTRTOINT:
    case OP_TYPE_LLVM_TRUNC: case OP_TYPE_LLVM_ZEXT:
    case OP_TYPE_LLVM_SEXT: case OP_TYPE_LLVM_BITCAST:
        if (MLIR_GetOpNumOperands(ctx, op) != 1) return false;
        *src = MLIR_GetOpOperand(ctx, op, 0);
        return true;
    default:
        return false;
    }
}


// True if `op` is a folded linmem spine op (single result in memspine): it
// emits no code, so its operand uses must NOT extend liveness (base+idx are
// re-injected at the fused load/store instead).
bool a64_is_spine(MLIR_Context *ctx, MLIR_OpHandle op, SlotMap *memspine) {
    if (!memspine || MLIR_GetOpNumResults(ctx, op) != 1) return false;
    int32_t mt;
    return sm_get(memspine, MLIR_GetOpResult(ctx, op, 0), &mt);
}
// If `op` is a memfuse'd load/store, output its base+idx register operands.
bool a64_memfuse_uses(MLIR_Context *ctx, MLIR_OpHandle op, SlotMap *memfuse,
                             MLIR_ValueHandle *base, MLIR_ValueHandle *idx) {
    if (!memfuse) return false;
    MLIR_OpType opn_ty = MLIR_GetOpType(ctx, op);
    size_t nop = MLIR_GetOpNumOperands(ctx, op);
    MLIR_ValueHandle P = MLIR_INVALID_HANDLE;
    if (opn_ty == OP_TYPE_LLVM_LOAD && nop >= 1)        P = MLIR_GetOpOperand(ctx, op, 0);
    else if (opn_ty == OP_TYPE_LLVM_STORE && nop >= 2)  P = MLIR_GetOpOperand(ctx, op, 1);
    if (P == MLIR_INVALID_HANDLE) return false;
    int32_t mt;
    if (!sm_get(memfuse, P, &mt)) return false;
    MLIR_OpHandle z, e, p;
    return memfuse_match(ctx, P, base, idx, &z, &e, &p, NULL, NULL);
}

// Shift-fusion: does the `llvm.add` `addop` have an operand defined by a
// single-use shift-by-constant (`llvm.shl(x, C)` or `llvm.mul(x, 2^C)`) that can
// fold into one `add Rd, Ra, Rx, lsl #amt`? On success sets *sidx (the add
// operand index holding the shift, 0 or 1) and *amt (the shift amount). The
// shift source x must be non-constant, the amount in [1, 31]/[1, 63], and the
// shift result single-use (uc==1) so its op can be skipped without losing a
// reader.
static bool shiftfuse_match(MLIR_Context *ctx, MLIR_OpHandle addop, SlotMap *uc,
                            int *sidx, unsigned *amt) {
    if (MLIR_GetOpNumResults(ctx, addop) != 1 || MLIR_GetOpNumOperands(ctx, addop) < 2)
        return false;
    unsigned maxsh = type_is_gp64(ctx, MLIR_GetOpResult(ctx, addop, 0)) ? 63u : 31u;
    for (int k = 1; k >= 0; k--) {        // prefer operand 1 (matches add bias)
        MLIR_OpHandle sop = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, addop, k));
        if (!sop || MLIR_GetOpNumOperands(ctx, sop) < 2) continue;
        MLIR_OpType opn_ty = MLIR_GetOpType(ctx, sop);
        MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, sop, 0));
        MLIR_OpHandle d1 = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, sop, 1));
        int64_t c0, c1; uint8_t b0, b1;
        bool c0k = d0 && const_int_val(ctx, d0, &c0, &b0);
        bool c1k = d1 && const_int_val(ctx, d1, &c1, &b1);
        unsigned a;
        if (opn_ty == OP_TYPE_LLVM_SHL) {
            if (!c1k || c0k) continue;            // shl(x, C), x non-constant
            if (c1 < 1 || (uint64_t)c1 > maxsh) continue;
            a = (unsigned)c1;
        } else if (opn_ty == OP_TYPE_LLVM_MUL) {
            int64_t cc;                           // mul(x, 2^a) or mul(2^a, x)
            if (c1k && !c0k)      cc = c1;
            else if (c0k && !c1k) cc = c0;
            else continue;
            if (cc < 2 || (cc & (cc - 1)) != 0) continue;   // power of 2, >= 2
            a = 0; while (((int64_t)1 << a) != cc) a++;
            if (a > maxsh) continue;
        } else continue;
        int32_t u;
        if (!sm_get(uc, MLIR_GetOpResult(ctx, sop, 0), &u) || u != 1) continue;
        *sidx = k; *amt = a;
        return true;
    }
    return false;
}

// Decode a recorded shift-fused add (sfm value = (amt<<1)|sidx). Outputs the
// shift source x, the other addend a, and the shift amount. x is the
// NON-constant operand of the shift/mul op (the constant may be on either side
// for `mul`). Used by both the emitter and the register allocators.
static bool shiftfuse_decode(MLIR_Context *ctx, MLIR_OpHandle addop, SlotMap *sfm,
                             MLIR_ValueHandle *xv, MLIR_ValueHandle *av,
                             unsigned *amt) {
    if (!sfm || MLIR_GetOpNumResults(ctx, addop) != 1) return false;
    int32_t v;
    if (!sm_get(sfm, MLIR_GetOpResult(ctx, addop, 0), &v)) return false;
    int sidx = v & 1;
    if (amt) *amt = (unsigned)(v >> 1);
    if (av)  *av  = MLIR_GetOpOperand(ctx, addop, 1 - sidx);
    MLIR_OpHandle sop = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, addop, sidx));
    if (!sop || MLIR_GetOpNumOperands(ctx, sop) < 2) return false;
    MLIR_ValueHandle o0 = MLIR_GetOpOperand(ctx, sop, 0);
    int64_t cv; uint8_t c64;
    MLIR_OpHandle d0 = MLIR_GetValueDefiningOp(ctx, o0);
    if (d0 && const_int_val(ctx, d0, &cv, &c64))
        *xv = MLIR_GetOpOperand(ctx, sop, 1);   // const is operand 0 (mul(C,x))
    else
        *xv = o0;                          // shl(x,C) / mul(x,C): x is operand 0
    return true;
}

// If `op` is a shift-fused add, output the shift-source operand x so the
// allocator re-injects it as a live use at the add (the skipped shl/mul op no
// longer carries x's liveness). Mirrors a64_memfuse_uses.
bool a64_shiftfuse_uses(MLIR_Context *ctx, MLIR_OpHandle op,
                               SlotMap *shiftfuse, MLIR_ValueHandle *xv) {
    return shiftfuse_decode(ctx, op, shiftfuse, xv, NULL, NULL);
}

bool a64_addrfuse_uses(MLIR_Context *ctx, MLIR_OpHandle op, SlotMap *addrfuse,
                       MLIR_ValueHandle *base, MLIR_ValueHandle *idx) {
    if (!addrfuse) return false;
    MLIR_OpType opn_ty = MLIR_GetOpType(ctx, op);
    size_t nop = MLIR_GetOpNumOperands(ctx, op);
    MLIR_ValueHandle P = MLIR_INVALID_HANDLE;
    unsigned sz = 0;
    if (opn_ty == OP_TYPE_LLVM_LOAD && nop >= 1) {
        P = MLIR_GetOpOperand(ctx, op, 0);
        sz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, op, 0)));
    } else if (opn_ty == OP_TYPE_LLVM_STORE && nop >= 2) {
        P = MLIR_GetOpOperand(ctx, op, 1);
        sz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, op, 0)));
    }
    if (P == MLIR_INVALID_HANDLE) return false;
    int32_t tag;
    if (!sm_get(addrfuse, P, &tag) || (tag != 1 && tag != 3)) return false;
    int64_t imm;
    unsigned shift;
    bool sxtw;
    return addrfuse_match(ctx, P, sz, NULL, tag == 3 ? NULL : addrfuse, base, idx, &imm, &shift, &sxtw, NULL, NULL);
}


// Build the aarch64 RegTarget for one function (pool from a64_pool_reg; pass
// NULL maps to disable a class of fusion).
static RegTarget a64_regtarget(SlotMap *memfuse, SlotMap *memspine, SlotMap *shiftfuse,
                               SlotMap *addrfuse, bool free_x27, bool free_x28) {
    RegTarget T;
    memset(&T, 0, sizeof(T));
    T.npool = A64_NPOOL; T.ncaller = A64_NCALLER; T.nhome = A64_NHOME;
    for (int pk = 0; pk < A64_NPOOL; pk++) T.pool[pk] = a64_pool_reg(pk);
    if (free_x27) {
        T.pool[T.npool++] = 27;
        T.nhome++;
    }
    if (free_x28) {
        T.pool[T.npool++] = 28;
        T.nhome++;
    }
    T.memfuse = memfuse; T.memspine = memspine; T.shiftfuse = shiftfuse;
    T.addrfuse = addrfuse;
    return T;
}


// ---------------------------------------------------------------------------
// Within-block redundant-load elimination (a64 peephole).
//
// After isel+regalloc the emitted block stream contains many `str Xr,[sp,#off];
// ... ; ldr Xr,[sp,#off]` pairs (terminator-condition spills, block-arg edge
// copies) where the loaded slot is still resident in the very register the load
// targets. We track, per sp-relative frame slot, which physical register
// currently equals that slot's in-memory value, and erase a load that would
// reload a slot into the register that already holds it.
//
// Safety: the cache only ever records sp-relative (base x31) immediate-offset
// slots, which are compiler-private spill slots whose address is never taken,
// so no pointer store can alias them. Any op we do not explicitly model
// invalidates the whole cache, and any uncertain attribute read falls back to a
// full invalidation -- the pass is conservative by construction, so the only
// way it could miscompile is by FAILING to invalidate, which is audited per
// op-type below. The pass is purely structural/deterministic, so it preserves
// the bit-identical self-host fixed point.
// ---------------------------------------------------------------------------
#define A64_SLOTCACHE_CAP 32
typedef struct { int32_t off; uint8_t reg; uint8_t width; } A64SlotReg;

static int a64_attr_i(MLIR_Context *ctx, MLIR_OpHandle op, MLIR_AttrKey key, int32_t *out) {
    if (MLIR_OpHasInlineI64(ctx, op)) {
        // `w` shares the aux field with `lsl`. Only and_imm stores a mask width
        // there; reading it off an add would delete a shifted add.
        if (key == MLIR_KEY_W &&
            MLIR_GetOpType(ctx, op) != OP_TYPE_AARCH64_AND_IMM)
            return 0;
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        switch (key) {
        case MLIR_KEY_RD:
        case MLIR_KEY_RT: *out = (int32_t)(v & 63u); return 1;
        case MLIR_KEY_RN: *out = (int32_t)((v >> 6) & 63u); return 1;
        case MLIR_KEY_RM: *out = (int32_t)((v >> 12) & 63u); return 1;
        case MLIR_KEY_RA: *out = (int32_t)((v >> 18) & 63u); return 1;
        case MLIR_KEY_HW:
        case MLIR_KEY_COND:
        case MLIR_KEY_SHIFT:
        case MLIR_KEY_LSL:
        case MLIR_KEY_W: *out = (int32_t)((v >> 24) & 63u); return 1;
        case MLIR_KEY_IMM16:
        case MLIR_KEY_IMM12:
        case MLIR_KEY_OFF_BYTES:
        case MLIR_KEY_FRAME_SIZE:
        case MLIR_KEY_FWIDTH: *out = (int32_t)(uint32_t)(v >> 32); return 1;
        default: return 0;
        }
    }
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, op, key);
    if (a == MLIR_INVALID_HANDLE) return 0;
    *out = (int32_t)MLIR_GetAttributeInteger(ctx, a);
    return 1;
}

static int a64sc_find(A64SlotReg *c, size_t n, int32_t off) {
    for (size_t i = 0; i < n; i++) if (c[i].off == off) return (int)i;
    return -1;
}
static void a64sc_drop(A64SlotReg *c, size_t *n, int idx) {
    c[idx] = c[*n - 1]; (*n)--;
}
// Record that slot `off` (of byte width `w`) now equals register `reg`.
static void a64sc_set(A64SlotReg *c, size_t *n, int32_t off, uint8_t reg,
                      uint8_t w) {
    int i = a64sc_find(c, *n, off);
    if (i >= 0) { c[i].reg = reg; c[i].width = w; return; }
    if (*n >= A64_SLOTCACHE_CAP) a64sc_drop(c, n, 0); // FIFO-ish evict
    c[*n].off = off; c[*n].reg = reg; c[*n].width = w; (*n)++;
}
// A register was redefined: any slot believed to live in it is now stale.
static void a64sc_kill_reg(A64SlotReg *c, size_t *n, uint8_t reg) {
    for (size_t i = 0; i < *n; ) {
        if (c[i].reg == reg) a64sc_drop(c, n, (int)i); else i++;
    }
}
// A call clobbers all caller-saved GP registers (x0..x18).
static void a64sc_kill_caller(A64SlotReg *c, size_t *n) {
    for (size_t i = 0; i < *n; ) {
        if (c[i].reg <= 18) a64sc_drop(c, n, (int)i); else i++;
    }
}

static inline bool a64_is_post_ldr(MLIR_OpType t, uint64_t v) {
    bool sf = ((v >> 30) & 1u) != 0;
    bool fl = ((v >> 31) & 1u) != 0;
    if (t == OP_TYPE_AARCH64_LDR_W || t == OP_TYPE_AARCH64_LDR_X ||
        t == OP_TYPE_AARCH64_STR_X || t == OP_TYPE_AARCH64_STRB_IMM)
        return fl;
    if (t == OP_TYPE_AARCH64_LDRB_IMM) return sf && !fl;
    return false;
}

static uint8_t a64_ldst_width(MLIR_OpType t) {
    switch (t) {
        case OP_TYPE_AARCH64_LDR_X: case OP_TYPE_AARCH64_STR_X:   return 8;
        case OP_TYPE_AARCH64_LDR_W: case OP_TYPE_AARCH64_STR_W:   return 4;
        case OP_TYPE_AARCH64_LDRB_IMM: case OP_TYPE_AARCH64_STRB_IMM: return 1;
        default: return 0;
    }
}

// Cross-register spill-slot forwarding: `str X,[sp,#k]; ...; ldr Y,[sp,#k]`
// (Y != X, the slot value still resident in X per the cache) becomes
// `mov Y, X`, deleting a real load on the hot spill path. SOUND ONLY for
// spill slots (off < slot_bytes): those are the allocator's private storage
// and never have their address taken, so no escaped host pointer or callee
// can write them behind the cache's back -- the only way the value changes is
// an explicit `str ...,[sp,#k]` (which updates the cache) or the holder
// register being redefined / clobbered by a call (a64sc_kill_reg /
// a64sc_kill_caller drop the mapping). Alloca slots (off >= slot_bytes) CAN be
// aliased via an escaped pointer, so they are deliberately excluded (this was
// the soundness hole that crashed an earlier unconstrained version). The
// replacement `mov` is rename-eliminated (zero latency) on Apple Silicon, so
// this is a strict win: one fewer load issued, no extra cost.
typedef struct { MLIR_OpHandle op; uint8_t src, dst, sf; } A64Fwd;

static void peephole_block(MLIR_Context *ctx, MLIR_BlockHandle blk,
                           uint32_t slot_bytes) {
    bool no_fwd = getenv("TINYC_NO_SLOTFWD") != NULL;
    A64SlotReg cache[A64_SLOTCACHE_CAP];
    size_t nc = 0;
    size_t nops = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *erase = (MLIR_OpHandle *)malloc(nops * sizeof(MLIR_OpHandle));
    size_t nerase = 0;
    A64Fwd *fwd = (A64Fwd *)malloc((nops ? nops : 1) * sizeof(A64Fwd));
    size_t nfwd = 0;
    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
        MLIR_OpType t = MLIR_GetOpType(ctx, op);
        switch (t) {
        case OP_TYPE_AARCH64_LDR_X:
        case OP_TYPE_AARCH64_LDR_W:
        case OP_TYPE_AARCH64_LDRB_IMM: {
            int32_t rn, rt, off;
            uint8_t w = a64_ldst_width(t);
            bool is_sext = (t == OP_TYPE_AARCH64_LDRB_IMM && MLIR_OpHasInlineI64(ctx, op) &&
                            ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 31) & 1u) != 0));
            if (!is_sext && a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn == 31 &&
                a64_attr_i(ctx, op, MLIR_KEY_RT, &rt) && a64_attr_i(ctx, op, MLIR_KEY_OFF_BYTES, &off)) {
                int idx = a64sc_find(cache, nc, off);
                if (idx >= 0 && cache[idx].width == w &&
                    cache[idx].reg == (uint8_t)rt) {
                    erase[nerase++] = op;        // reloads a still-resident slot
                    break;                       // rt unchanged, cache intact
                }
                // Spill-slot cross-register forwarding (sound: off < slot_bytes).
                if (!no_fwd && idx >= 0 && cache[idx].width == w &&
                    (w == 4 || w == 8) && off >= 0 &&
                    off < (int32_t)slot_bytes && cache[idx].reg != (uint8_t)rt) {
                    fwd[nfwd].op = op; fwd[nfwd].src = cache[idx].reg;
                    fwd[nfwd].dst = (uint8_t)rt; fwd[nfwd].sf = (uint8_t)(w == 8);
                    nfwd++;
                    a64sc_kill_reg(cache, &nc, (uint8_t)rt);
                    a64sc_set(cache, &nc, off, (uint8_t)rt, w);
                    break;                       // load becomes a mov in rebuild
                }
                a64sc_kill_reg(cache, &nc, (uint8_t)rt);
                a64sc_set(cache, &nc, off, (uint8_t)rt, w);
            } else if (a64_attr_i(ctx, op, MLIR_KEY_RT, &rt)) {
                a64sc_kill_reg(cache, &nc, (uint8_t)rt);
                if (MLIR_OpHasInlineI64(ctx, op) &&
                    a64_is_post_ldr(t, (uint64_t)MLIR_GetOpInlineI64(ctx, op)) &&
                    a64_attr_i(ctx, op, MLIR_KEY_RN, &rn))
                    a64sc_kill_reg(cache, &nc, (uint8_t)rn);
            } else {
                nc = 0;
            }
            break;
        }
        case OP_TYPE_AARCH64_STR_X:
        case OP_TYPE_AARCH64_STR_W:
        case OP_TYPE_AARCH64_STRB_IMM:
        case OP_TYPE_AARCH64_STRH_IMM: {
            int32_t rn, rt, off;
            uint8_t w = a64_ldst_width(t);
            bool is_post = MLIR_OpHasInlineI64(ctx, op) &&
                           a64_is_post_ldr(t, (uint64_t)MLIR_GetOpInlineI64(ctx, op));
            if (is_post) {
                if (a64_attr_i(ctx, op, MLIR_KEY_RN, &rn))
                    a64sc_kill_reg(cache, &nc, (uint8_t)rn);
                break;
            }
            if (w && a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn == 31 &&
                a64_attr_i(ctx, op, MLIR_KEY_RT, &rt) && a64_attr_i(ctx, op, MLIR_KEY_OFF_BYTES, &off)) {
                int idx = a64sc_find(cache, nc, off);
                if (idx >= 0 && cache[idx].width == w &&
                    cache[idx].reg == (uint8_t)rt &&
                    off >= 0 && off < (int32_t)slot_bytes) {
                    erase[nerase++] = op;        // slot already holds rt
                    break;
                }
                a64sc_set(cache, &nc, off, (uint8_t)rt, w);
            }
            // non-sp store (pointer store) cannot alias spill slots; no def.
            break;
        }
        case OP_TYPE_AARCH64_LDRH_IMM: {
            int32_t rt;
            if (a64_attr_i(ctx, op, MLIR_KEY_RT, &rt))
                a64sc_kill_reg(cache, &nc, (uint8_t)rt);
            else nc = 0;
            break;
        }
        case OP_TYPE_AARCH64_LDR_X_REG:
        case OP_TYPE_AARCH64_LDR_W_REG:
        case OP_TYPE_AARCH64_LDRB_REG: {
            int32_t rt;                          // register-offset load: defs rt,
            if (a64_attr_i(ctx, op, MLIR_KEY_RT, &rt))       // unknown slot => just kill rt
                a64sc_kill_reg(cache, &nc, (uint8_t)rt);
            else nc = 0;
            break;
        }
        case OP_TYPE_AARCH64_LDST_REGOFF: {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            bool store = ((v >> 31) & 1u) != 0;
            uint8_t rt = (uint8_t)(v & 31u);
            uint8_t rn = (uint8_t)((v >> 6) & 31u);
            if (store) {
                if (rn == 31) nc = 0;            // could alias a spill slot
            } else {
                a64sc_kill_reg(cache, &nc, rt);
            }
            break;
        }
        case OP_TYPE_AARCH64_ADD_IMM: case OP_TYPE_AARCH64_SUB_IMM:
        case OP_TYPE_AARCH64_ADD_REG: case OP_TYPE_AARCH64_SUB_REG:
        case OP_TYPE_AARCH64_AND_IMM: {
            // Redundant low-bits mask: `and Rd,Rd,#((1<<w)-1)` (w>=8) right
            // after a `ldrb Rd,[...]` is a no-op -- ldrb already zero-extends
            // bits 8..63, so masking the low byte (or more) changes nothing.
            // This `and` sits on the hot lexer load->compare dependency chain.
            int32_t rd, rn, w;
            if (!getenv("TINYC_NO_MASK_ELIDE") && i > 0 &&
                a64_attr_i(ctx, op, MLIR_KEY_RD, &rd) && a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) &&
                rd == rn && a64_attr_i(ctx, op, MLIR_KEY_W, &w) && w >= 8) {
                MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, blk, i - 1);
                MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
                int32_t prt;
                bool prev_ldrb = (pt == OP_TYPE_AARCH64_LDRB_REG);
                if (!prev_ldrb && pt == OP_TYPE_AARCH64_LDRB_IMM) {
                    prev_ldrb = !MLIR_OpHasInlineI64(ctx, prev) ||
                                ((((uint64_t)MLIR_GetOpInlineI64(ctx, prev) >> 31) & 1u) == 0);
                }
                if (!prev_ldrb && pt == OP_TYPE_AARCH64_LDST_REGOFF) {
                    uint64_t pvld = (uint64_t)MLIR_GetOpInlineI64(ctx, prev);
                    prev_ldrb = ((pvld >> 31) & 1u) == 0 && (unsigned)(pvld >> 32) == 1u &&
                                (((pvld >> 18) & 2u) == 0);
                }
                if (prev_ldrb &&
                    a64_attr_i(ctx, prev, MLIR_KEY_RT, &prt) && prt == rd) {
                    erase[nerase++] = op;   // value already byte-zero-extended
                    break;                  // Rd unchanged; cache stays valid
                }
            }
            int32_t krd;
            if (a64_attr_i(ctx, op, MLIR_KEY_RD, &krd)) {
                // Writing sp (rd==31) moves the [sp,#off] frame base: every
                // sp-relative cache entry is invalidated (e.g. the >8-arg call
                // path does `sub sp,#area; str r,[sp,#k]; bl; add sp,#area`,
                // whose outgoing-arg stores must NOT be forwarded to a later
                // real spill load at the restored sp). kill_reg(31) is a no-op
                // (no value lives in reg 31), so a full reset is required.
                if (krd == 31) nc = 0;
                else a64sc_kill_reg(cache, &nc, (uint8_t)krd);
            } else nc = 0;
            break;
        }
        case OP_TYPE_AARCH64_LOGIC_IMM:
        case OP_TYPE_AARCH64_AND_REG: case OP_TYPE_AARCH64_ORR_REG:
        case OP_TYPE_AARCH64_EOR_REG: case OP_TYPE_AARCH64_ASR_REG:
        case OP_TYPE_AARCH64_LSL_REG: case OP_TYPE_AARCH64_LSR_REG:
        case OP_TYPE_AARCH64_MUL: case OP_TYPE_AARCH64_MSUB:
        case OP_TYPE_AARCH64_SMULH: case OP_TYPE_AARCH64_UMULH:
        case OP_TYPE_AARCH64_SDIV: case OP_TYPE_AARCH64_UDIV:
        case OP_TYPE_AARCH64_LSL_IMM: case OP_TYPE_AARCH64_LSR_IMM:
        case OP_TYPE_AARCH64_ASR_IMM:
        case OP_TYPE_AARCH64_CSEL: case OP_TYPE_AARCH64_CSET:
        case OP_TYPE_AARCH64_MOV_X: case OP_TYPE_AARCH64_MOVZ:
        case OP_TYPE_AARCH64_MOVK: case OP_TYPE_AARCH64_ADRP_DATA:
        case OP_TYPE_AARCH64_ADD_DATA_LO:
        case OP_TYPE_AARCH64_SXTB: case OP_TYPE_AARCH64_SXTH:
        case OP_TYPE_AARCH64_SXTW: case OP_TYPE_AARCH64_UXTW: {
            int32_t rd;
            if (a64_attr_i(ctx, op, MLIR_KEY_RD, &rd)) a64sc_kill_reg(cache, &nc, (uint8_t)rd);
            else nc = 0;
            break;
        }
        case OP_TYPE_AARCH64_BL:
        case OP_TYPE_AARCH64_BLR:
            a64sc_kill_caller(cache, &nc);
            break;
        // flags-only / control-flow ops: no GP def, no slot write.
        case OP_TYPE_AARCH64_CMP_IMM: case OP_TYPE_AARCH64_CMP_REG:
        case OP_TYPE_AARCH64_FCMP:
        case OP_TYPE_AARCH64_B: case OP_TYPE_AARCH64_B_COND:
        case OP_TYPE_AARCH64_CBNZ: case OP_TYPE_AARCH64_CBZ:
        case OP_TYPE_AARCH64_TBNZ: case OP_TYPE_AARCH64_TBZ:
        case OP_TYPE_AARCH64_RET: case OP_TYPE_AARCH64_LABEL:
            break;
        default:                                 // unmodeled => safe full reset
            nc = 0;
            break;
        }
    }
    if (nfwd == 0) {
        for (size_t i = 0; i < nerase; i++) MLIR_EraseOp(ctx, erase[i]);
    } else {
        // Rebuild the block in original order, substituting a `mov dst,src` for
        // each forwarded load and dropping erased ops. Snapshot the op handles
        // first (the block is mutated below). Every KEPT op is moved to the
        // block end in original order, so the final order matches the original
        // with forwarded loads replaced and erased ops removed; the block
        // identity (branch-target) and its arguments are preserved.
        MLIR_OpHandle *snap = (MLIR_OpHandle *)malloc((nops ? nops : 1) *
                                                      sizeof(MLIR_OpHandle));
        for (size_t i = 0; i < nops; i++) snap[i] = MLIR_GetBlockOp(ctx, blk, i);
        for (size_t i = 0; i < nops; i++) {
            MLIR_OpHandle op = snap[i];
            int fi = -1;
            for (size_t f = 0; f < nfwd; f++)
                if (fwd[f].op == op) { fi = (int)f; break; }
            if (fi >= 0) {
                emit_3reg(ctx, blk, OP_TYPE_AARCH64_ORR_REG, fwd[fi].dst, 31,
                          fwd[fi].src, fwd[fi].sf != 0);  // mov dst,src -> end
                continue;                                  // op erased below
            }
            bool er = false;
            for (size_t e = 0; e < nerase; e++)
                if (erase[e] == op) { er = true; break; }
            if (er) continue;                              // erased below
            MLIR_MoveOpToBlockEnd(ctx, op, blk);
        }
        for (size_t f = 0; f < nfwd; f++)   MLIR_EraseOp(ctx, fwd[f].op);
        for (size_t i = 0; i < nerase; i++) MLIR_EraseOp(ctx, erase[i]);
        free(snap);
    }
    free(erase);
    free(fwd);
}

// True if `op` neither reads nor writes `rd` and does not set NZCV.
// Used to see that a later `cmp cset,#0; csel` still observes the flags
// the cset consumed.
static int a64_logic_gap_ok(MLIR_Context *ctx, MLIR_OpHandle op, int rd) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    int32_t a = -1, b = -1, c = -1;
    int n = 0;
    switch (t) {
    case OP_TYPE_AARCH64_ASR_IMM: case OP_TYPE_AARCH64_LSR_IMM:
    case OP_TYPE_AARCH64_LSL_IMM: case OP_TYPE_AARCH64_ADD_IMM:
    case OP_TYPE_AARCH64_SUB_IMM: case OP_TYPE_AARCH64_MOV_X:
    case OP_TYPE_AARCH64_UXTW: case OP_TYPE_AARCH64_SXTW:
    case OP_TYPE_AARCH64_SXTB: case OP_TYPE_AARCH64_SXTH:
        if (!a64_attr_i(ctx, op, MLIR_KEY_RD, &a)) return 0;
        if (!a64_attr_i(ctx, op, MLIR_KEY_RN, &b)) return 0;
        n = 2;
        break;
    case OP_TYPE_AARCH64_MOVZ: case OP_TYPE_AARCH64_MOVK:
        if (!a64_attr_i(ctx, op, MLIR_KEY_RD, &a)) return 0;
        n = 1;
        break;
    case OP_TYPE_AARCH64_LOGIC_IMM: {
        // r2 is the and/orr/eor kind, not a register. Flag-setting ANDS/TST
        // clobbers NZCV and cannot sit in a flag-preserving gap.
        uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        if (((lv >> 31) & 1u) != 0) return 0;
        if (!a64_attr_i(ctx, op, MLIR_KEY_RD, &a)) return 0;
        if (!a64_attr_i(ctx, op, MLIR_KEY_RN, &b)) return 0;
        n = 2;
        break;
    }
    case OP_TYPE_AARCH64_ADD_REG: case OP_TYPE_AARCH64_SUB_REG:
    case OP_TYPE_AARCH64_AND_REG: case OP_TYPE_AARCH64_ORR_REG:
    case OP_TYPE_AARCH64_EOR_REG:
        if ((t == OP_TYPE_AARCH64_SUB_REG || t == OP_TYPE_AARCH64_AND_REG) &&
            MLIR_OpHasInlineI64(ctx, op) &&
            ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 31) & 1u) != 0))
            return 0;
        if (!a64_attr_i(ctx, op, MLIR_KEY_RD, &a)) return 0;
        if (!a64_attr_i(ctx, op, MLIR_KEY_RN, &b)) return 0;
        if (!a64_attr_i(ctx, op, MLIR_KEY_RM, &c)) return 0;
        n = 3;
        break;
    default:
        return 0;
    }
    if (a == rd || b == rd || (n == 3 && c == rd)) return 0;
    return 1;
}

// x9..x11 are lowering scratch registers and never live across block boundaries
// or calls (see a64_pool_reg).
static inline int a64_is_scratch_reg(int reg) {
    return reg == 9 || reg == 10 || reg == 11;
}

// Classify how `op` interacts with GP register `reg` and NZCV. Returns 1 if
// `op` is modeled, 0 otherwise (callers treat unmodeled ops conservatively).
static int a64_op_reg_flags(MLIR_Context *ctx, MLIR_OpHandle op, int reg,
                            int *reads, int *writes,
                            int *reads_flags, int *writes_flags,
                            int32_t *cond_out) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    int32_t lr = -1, ln = -1, lm = -1;
    *reads = 0; *writes = 0; *reads_flags = 0; *writes_flags = 0;
    if (cond_out) *cond_out = -1;
    switch (t) {
    case OP_TYPE_AARCH64_MOVZ:
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_MOVK:
        // movk preserves the other 48 bits of rd, so it both reads and writes rd.
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) {
            *reads = 1; *writes = 1;
        }
        return 1;
    case OP_TYPE_AARCH64_CSET:
        *reads_flags = 1;
        if (cond_out) a64_attr_i(ctx, op, MLIR_KEY_COND, cond_out);
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_CSEL:
        *reads_flags = 1;
        if (cond_out) a64_attr_i(ctx, op, MLIR_KEY_COND, cond_out);
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RM, &lm) && lm == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_B_COND:
        *reads_flags = 1;
        if (cond_out) a64_attr_i(ctx, op, MLIR_KEY_COND, cond_out);
        return 1;
    case OP_TYPE_AARCH64_CBZ:
    case OP_TYPE_AARCH64_CBNZ:
    case OP_TYPE_AARCH64_TBZ:
    case OP_TYPE_AARCH64_TBNZ:
        if (a64_attr_i(ctx, op, MLIR_KEY_RT, &lr) && lr == reg) *reads = 1;
        return 1;
    case OP_TYPE_AARCH64_JTAB:
        *writes_flags = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_is_scratch_reg(reg)) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_B:
    case OP_TYPE_AARCH64_EPILOGUE:
    case OP_TYPE_AARCH64_RET:
        *writes_flags = 1;
        if (a64_is_scratch_reg(reg)) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_BL:
    case OP_TYPE_AARCH64_BLR:
        *writes_flags = 1;
        if (t == OP_TYPE_AARCH64_BLR &&
            a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_is_scratch_reg(reg)) *writes = 1;
        else *reads = 1;
        return 1;
    case OP_TYPE_AARCH64_ASR_IMM: case OP_TYPE_AARCH64_LSR_IMM:
    case OP_TYPE_AARCH64_LSL_IMM: case OP_TYPE_AARCH64_ADD_IMM:
    case OP_TYPE_AARCH64_SUB_IMM: case OP_TYPE_AARCH64_MOV_X:
    case OP_TYPE_AARCH64_UXTW: case OP_TYPE_AARCH64_SXTW:
    case OP_TYPE_AARCH64_SXTB: case OP_TYPE_AARCH64_SXTH:
    case OP_TYPE_AARCH64_AND_IMM:
        if ((t == OP_TYPE_AARCH64_SUB_IMM || t == OP_TYPE_AARCH64_ADD_IMM) &&
            MLIR_OpHasInlineI64(ctx, op) &&
            ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 31) & 1u) != 0))
            *writes_flags = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_ADD_REG: case OP_TYPE_AARCH64_SUB_REG:
    case OP_TYPE_AARCH64_AND_REG: case OP_TYPE_AARCH64_ORR_REG:
    case OP_TYPE_AARCH64_EOR_REG: case OP_TYPE_AARCH64_MUL:
    case OP_TYPE_AARCH64_SMULH: case OP_TYPE_AARCH64_UMULH:
    case OP_TYPE_AARCH64_SDIV: case OP_TYPE_AARCH64_UDIV:
    case OP_TYPE_AARCH64_LSL_REG: case OP_TYPE_AARCH64_LSR_REG:
    case OP_TYPE_AARCH64_ASR_REG:
        if ((t == OP_TYPE_AARCH64_SUB_REG || t == OP_TYPE_AARCH64_AND_REG) &&
            MLIR_OpHasInlineI64(ctx, op) &&
            ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 31) & 1u) != 0))
            *writes_flags = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RM, &lm) && lm == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_MSUB: {
        int32_t la = -1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RM, &lm) && lm == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RA, &la) && la == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    }
    case OP_TYPE_AARCH64_LDR_W: case OP_TYPE_AARCH64_LDR_X:
    case OP_TYPE_AARCH64_LDRB_IMM: case OP_TYPE_AARCH64_LDRH_IMM:
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) {
            *reads = 1;
            if (MLIR_OpHasInlineI64(ctx, op) &&
                a64_is_post_ldr(t, (uint64_t)MLIR_GetOpInlineI64(ctx, op)))
                *writes = 1;
        }
        if (a64_attr_i(ctx, op, MLIR_KEY_RT, &lr) && lr == reg) *writes = 1;
        return 1;
    case OP_TYPE_AARCH64_STR_W: case OP_TYPE_AARCH64_STR_X:
    case OP_TYPE_AARCH64_STRB_IMM: case OP_TYPE_AARCH64_STRH_IMM:
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) {
            *reads = 1;
            if (MLIR_OpHasInlineI64(ctx, op) &&
                a64_is_post_ldr(t, (uint64_t)MLIR_GetOpInlineI64(ctx, op)))
                *writes = 1;
        }
        if (a64_attr_i(ctx, op, MLIR_KEY_RT, &lr) && lr == reg) *reads = 1;
        return 1;
    case OP_TYPE_AARCH64_LDST_REGOFF: {
        uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        bool store = ((lv >> 31) & 1u) != 0;
        int rt = (int)(lv & 63u);
        int rn = (int)((lv >> 6) & 63u);
        int rm = (int)((lv >> 12) & 63u);
        if (rn == reg || rm == reg) *reads = 1;
        if (store) { if (rt == reg) *reads = 1; }
        else       { if (rt == reg) *writes = 1; }
        return 1;
    }
    case OP_TYPE_AARCH64_LOGIC_IMM: {
        uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        if (((lv >> 31) & 1u) != 0) *writes_flags = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &lr) && lr == reg) *writes = 1;
        return 1;
    }
    case OP_TYPE_AARCH64_CMP_IMM:
        *writes_flags = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        return 1;
    case OP_TYPE_AARCH64_CMP_REG:
        *writes_flags = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &ln) && ln == reg) *reads = 1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RM, &lm) && lm == reg) *reads = 1;
        return 1;
    case OP_TYPE_AARCH64_FCMP:
        *writes_flags = 1;
        return 1;
    default:
        return 0;
    }
}

// Drop a repeated `movz rd, #imm` when rd already holds that immediate, and
// fold `cmp; cset Rd; ...; cmp Rd,#0; csel` back onto the original flags.
// The CRC byte loop is eight copies of that shape.
static void peephole_logic(MLIR_Context *ctx, MLIR_BlockHandle blk) {
    if (getenv("TINYC_NO_LOGIMM") != NULL) return;
    size_t n = MLIR_GetBlockNumOps(ctx, blk);
    int known[32];
    int i;
    for (i = 0; i < 32; i++) known[i] = -1;
    MLIR_OpHandle *kill = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nk = 0;
    for (size_t oi = 0; oi < n; oi++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpType t = MLIR_GetOpType(ctx, op);
        if (t == OP_TYPE_AARCH64_MOVZ) {
            int32_t rd, imm, hw;
            bool is_movn = MLIR_OpHasInlineI64(ctx, op) &&
                ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 31) & 1u) != 0);
            if (a64_attr_i(ctx, op, MLIR_KEY_RD, &rd) &&
                a64_attr_i(ctx, op, MLIR_KEY_IMM16, &imm) &&
                a64_attr_i(ctx, op, MLIR_KEY_HW, &hw) &&
                rd >= 0 && rd < 32) {
                if (is_movn) {
                    known[rd] = -1;
                    continue;
                }
                if (hw == 0 && known[rd] == imm) {
                    kill[nk++] = op;
                    continue;
                }
                known[rd] = (hw == 0) ? imm : -1;
                continue;
            }
        }
        int32_t rd = -1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &rd) && rd >= 0 && rd < 32)
            known[rd] = -1;
        else if (a64_attr_i(ctx, op, MLIR_KEY_RT, &rd) && rd >= 0 && rd < 32)
            known[rd] = -1;
        if (t == OP_TYPE_AARCH64_BL || t == OP_TYPE_AARCH64_BLR) {
            for (i = 0; i < 19; i++) known[i] = -1;
        }
    }
    for (size_t k = 0; k < nk; k++) MLIR_EraseOp(ctx, kill[k]);
    free(kill);

    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nd = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle cmp = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpHandle cs = MLIR_GetBlockOp(ctx, blk, oi + 1);
        if (MLIR_GetOpType(ctx, cmp) != OP_TYPE_AARCH64_CMP_IMM &&
            MLIR_GetOpType(ctx, cmp) != OP_TYPE_AARCH64_CMP_REG) continue;
        if (MLIR_GetOpType(ctx, cs) != OP_TYPE_AARCH64_CSET) continue;
        int32_t rd, cond;
        if (!a64_attr_i(ctx, cs, MLIR_KEY_RD, &rd) ||
            !a64_attr_i(ctx, cs, MLIR_KEY_COND, &cond)) continue;
        size_t j = oi + 2;
        int ok = 1;
        for (; j + 1 < n && j < oi + 14; j++) {
            MLIR_OpHandle mid = MLIR_GetBlockOp(ctx, blk, j);
            if (MLIR_GetOpType(ctx, mid) == OP_TYPE_AARCH64_CMP_IMM) break;
            if (!a64_logic_gap_ok(ctx, mid, rd)) { ok = 0; break; }
        }
        if (!ok || j + 1 >= n) continue;
        MLIR_OpHandle cmp2 = MLIR_GetBlockOp(ctx, blk, j);
        MLIR_OpHandle sel = MLIR_GetBlockOp(ctx, blk, j + 1);
        if (MLIR_GetOpType(ctx, cmp2) != OP_TYPE_AARCH64_CMP_IMM) continue;
        if (MLIR_GetOpType(ctx, sel) != OP_TYPE_AARCH64_CSEL) continue;
        int32_t crn, cimm, sc, srd, srn, srm;
        if (!a64_attr_i(ctx, cmp2, MLIR_KEY_RN, &crn) || crn != rd) continue;
        if (!a64_attr_i(ctx, cmp2, MLIR_KEY_IMM12, &cimm) || cimm != 0) continue;
        if (!a64_attr_i(ctx, sel, MLIR_KEY_COND, &sc)) continue;
        if (!a64_attr_i(ctx, sel, MLIR_KEY_RD, &srd) ||
            !a64_attr_i(ctx, sel, MLIR_KEY_RN, &srn) ||
            !a64_attr_i(ctx, sel, MLIR_KEY_RM, &srm)) continue;
        if (srn == rd || srm == rd) continue;
        if (sc != 0 && sc != 1) continue;
        // The 0/1 cset result must be overwritten before any read or block exit,
        // and no later instruction may read cmp2's NZCV flags (which reflect
        // "cset != 0", not the original compare).
        int rd_killed = (srd == rd);
        int flags_dead = 0;
        int ok_after = 1;
        for (size_t u = j + 2; u < n && (!rd_killed || !flags_dead); u++) {
            MLIR_OpHandle later = MLIR_GetBlockOp(ctx, blk, u);
            int reads = 0, writes = 0, rflags = 0, wflags = 0;
            if (!a64_op_reg_flags(ctx, later, rd, &reads, &writes,
                                  &rflags, &wflags, NULL)) {
                ok_after = 0;
                break;
            }
            if (!flags_dead && rflags) { ok_after = 0; break; }
            if (!rd_killed && reads) { ok_after = 0; break; }
            if (writes) rd_killed = 1;
            if (wflags) flags_dead = 1;
        }
        if (ok_after && rd_killed) {
            int newc = (sc == 1) ? cond : (cond ^ 1);
            uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, sel);
            sv = (sv & ~((uint64_t)63u << 24)) | ((uint64_t)(newc & 63) << 24);
            MLIR_RewriteVoidInlineI64(ctx, sel, OP_TYPE_AARCH64_CSEL, (int64_t)sv);
            drop[nd++] = cs;
            drop[nd++] = cmp2;
            oi = j;
        }
    }
    for (size_t k = 0; k < nd; k++) MLIR_EraseOp(ctx, drop[k]);
    free(drop);

    // `cset rd, cond; cmp rd, #0; cset rd2, ne/eq` -> `cset rd2, cond / (cond^1)`
    // (when rd2 == rd). Eliminates redundant bool-to-bool double-cset sequences
    // (e.g. Lua `match_class` `islower(cl) ? res : !res`).
    n = MLIR_GetBlockNumOps(ctx, blk);
    if (n >= 3) {
        MLIR_OpHandle *drop2 = (MLIR_OpHandle *)malloc(n * sizeof(MLIR_OpHandle));
        size_t nd2 = 0;
        for (size_t oi = 0; oi + 2 < n; oi++) {
            MLIR_OpHandle c1 = MLIR_GetBlockOp(ctx, blk, oi);
            MLIR_OpHandle cm = MLIR_GetBlockOp(ctx, blk, oi + 1);
            MLIR_OpHandle c2 = MLIR_GetBlockOp(ctx, blk, oi + 2);
            if (MLIR_GetOpType(ctx, c1) != OP_TYPE_AARCH64_CSET ||
                MLIR_GetOpType(ctx, cm) != OP_TYPE_AARCH64_CMP_IMM ||
                MLIR_GetOpType(ctx, c2) != OP_TYPE_AARCH64_CSET)
                continue;
            int32_t rd1, cond1, crn, cimm, rd2, cond2;
            if (!a64_attr_i(ctx, c1, MLIR_KEY_RD, &rd1) ||
                !a64_attr_i(ctx, c1, MLIR_KEY_COND, &cond1) ||
                !a64_attr_i(ctx, cm, MLIR_KEY_RN, &crn) || crn != rd1 ||
                !a64_attr_i(ctx, cm, MLIR_KEY_IMM12, &cimm) || cimm != 0 ||
                !a64_attr_i(ctx, c2, MLIR_KEY_RD, &rd2) ||
                !a64_attr_i(ctx, c2, MLIR_KEY_COND, &cond2) ||
                (cond2 != 0 && cond2 != 1))
                continue;
            if (rd2 != rd1) continue;
            bool flags_ok = true;
            for (size_t u = oi + 3; u < n; u++) {
                int r = 0, w = 0, rf = 0, wf = 0;
                if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, blk, u), rd1, &r, &w, &rf, &wf, NULL)) {
                    flags_ok = false; break;
                }
                if (rf) { flags_ok = false; break; }
                if (wf) break;
            }
            if (!flags_ok) continue;
            int newc = (cond2 == 1) ? cond1 : (cond1 ^ 1);
            uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, c1);
            cv = (cv & ~((uint64_t)63u << 24)) | ((uint64_t)(newc & 63) << 24);
            MLIR_RewriteVoidInlineI64(ctx, c1, OP_TYPE_AARCH64_CSET, (int64_t)cv);
            drop2[nd2++] = cm;
            drop2[nd2++] = c2;
            oi += 2;
        }
        for (size_t k = 0; k < nd2; k++) MLIR_EraseOp(ctx, drop2[k]);
        free(drop2);
    }

    // `and rd, rn, #m; ...; cmp rd, #0` -> erase `and`, rewrite `cmp` to
    // `tst rn, #m` when rd dies at the compare and every flag user reads only
    // EQ/NE (ANDS clears C, while CMP rn,#0 sets C). Rewriting `cmp` in-place
    // keeps NZCV defined at the exact program point of the original compare.
    if (getenv("TINYC_NO_TST") != NULL) return;
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *toss = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nt = 0;
    for (size_t oi = 0; oi < n; oi++) {
        MLIR_OpHandle andop = MLIR_GetBlockOp(ctx, blk, oi);
        if (MLIR_GetOpType(ctx, andop) != OP_TYPE_AARCH64_LOGIC_IMM) continue;
        uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, andop);
        if (((av >> 12) & 63u) != 0) continue;          // and, not orr/eor
        if (((av >> 31) & 1u) != 0) continue;            // already flag-setting
        int rd = (int)(av & 63u);
        int rn = (int)((av >> 6) & 63u);
        if (rd >= 31 || rn >= 31) continue;
        int and_sf = (int)((av >> 30) & 1u);
        size_t j = oi + 1;
        int gap_ok = 1;
        for (; j < n && j < oi + 12; j++) {
            MLIR_OpHandle mid = MLIR_GetBlockOp(ctx, blk, j);
            if (MLIR_GetOpType(ctx, mid) == OP_TYPE_AARCH64_CMP_IMM) break;
            if (!a64_logic_gap_ok(ctx, mid, rd)) { gap_ok = 0; break; }
            if (rn != rd && !a64_logic_gap_ok(ctx, mid, rn)) { gap_ok = 0; break; }
        }
        if (!gap_ok || j >= n) continue;
        MLIR_OpHandle cmp = MLIR_GetBlockOp(ctx, blk, j);
        if (MLIR_GetOpType(ctx, cmp) != OP_TYPE_AARCH64_CMP_IMM ||
            !MLIR_OpHasInlineI64(ctx, cmp)) continue;
        int32_t crn, cimm;
        if (!a64_attr_i(ctx, cmp, MLIR_KEY_RN, &crn) || crn != rd) continue;
        if (!a64_attr_i(ctx, cmp, MLIR_KEY_IMM12, &cimm) || cimm != 0) continue;
        int cmp_sf = (int)(((uint64_t)MLIR_GetOpInlineI64(ctx, cmp) >> 30) & 1u);
        if (and_sf != cmp_sf) continue;
        // Every flag user of `cmp` must check only EQ/NE, and `rd` must be
        // overwritten before any read or block exit.
        int n_flag_users = 0;
        int flags_dead = 0;
        int rd_killed = 0;
        int ok_after = 1;
        for (size_t u = j + 1; u < n && (!rd_killed || !flags_dead); u++) {
            MLIR_OpHandle later = MLIR_GetBlockOp(ctx, blk, u);
            int reads = 0, writes = 0, rflags = 0, wflags = 0;
            int32_t ucond = -1;
            if (!a64_op_reg_flags(ctx, later, rd, &reads, &writes,
                                  &rflags, &wflags, &ucond)) {
                ok_after = 0;
                break;
            }
            if (!flags_dead && rflags) {
                if (ucond != 0 && ucond != 1) { ok_after = 0; break; }
                n_flag_users++;
            }
            if (!rd_killed && reads) { ok_after = 0; break; }
            if (writes) rd_killed = 1;
            if (wflags) flags_dead = 1;
        }
        if (!ok_after || n_flag_users == 0 || !rd_killed) continue;
        // Rewrite `cmp` at j into `tst rn, #m` (ANDS wzr/xzr, rn, #m) and drop
        // the `and` at oi. Because no op in (oi, j) touches rd or rn, rn still
        // holds the pre-and value at j even when rd == rn.
        uint64_t tv = (av & ~63ull) | 31ull;             // rd = wzr/xzr
        tv = (tv & ~(63ull << 6)) | ((uint64_t)(rn & 63) << 6);
        tv |= 1ull << 31;                                // set flags (ANDS)
        MLIR_RewriteVoidInlineI64(ctx, cmp, OP_TYPE_AARCH64_LOGIC_IMM, (int64_t)tv);
        toss[nt++] = andop;
    }
    for (size_t k = 0; k < nt; k++) MLIR_EraseOp(ctx, toss[k]);
    free(toss);

    // `lsr/asr rd, rn, #sh; and rd2, rd, #((1<<w)-1)` -> `ubfx rd2, rn, #sh, #w`
    // when sh >= 1, sh + w <= ds, and rd is overwritten or dead after `and`.
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *ubfx_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nubfx = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle shop = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpType st = MLIR_GetOpType(ctx, shop);
        if (st != OP_TYPE_AARCH64_LSR_IMM && st != OP_TYPE_AARCH64_ASR_IMM) continue;
        if (!MLIR_OpHasInlineI64(ctx, shop)) continue;
        uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, shop);
        if (st == OP_TYPE_AARCH64_LSR_IMM && (sv >> 32) != 0) continue; // already ubfx
        unsigned srd = (unsigned)(sv & 63u);
        unsigned srn = (unsigned)((sv >> 6) & 63u);
        unsigned sh  = (unsigned)((sv >> 24) & 63u);
        bool     ssf = ((sv >> 30) & 1u) != 0;
        unsigned ds  = ssf ? 64u : 32u;
        if (sh == 0 || sh >= ds || srd >= 31 || srn >= 31) continue;

        MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, blk, oi + 1);
        MLIR_OpType at = MLIR_GetOpType(ctx, aop);
        if (!MLIR_OpHasInlineI64(ctx, aop)) continue;
        uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, aop);
        unsigned ard = (unsigned)(av & 63u);
        unsigned arn = (unsigned)((av >> 6) & 63u);
        bool     asf = ((av >> 30) & 1u) != 0;
        if (asf != ssf || arn != srd || ard >= 31) continue;
        unsigned w = 0;
        if (at == OP_TYPE_AARCH64_LOGIC_IMM) {
            unsigned kind = (unsigned)((av >> 12) & 63u);
            bool sets = ((av >> 31) & 1u) != 0;
            unsigned N = (unsigned)((av >> 24) & 1u);
            unsigned packed = (unsigned)(av >> 32);
            unsigned immr = packed & 63u;
            unsigned imms = (packed >> 6) & 63u;
            if (kind != 0 || sets || N != (ssf ? 1u : 0u) || immr != 0 || imms >= ds - 1u)
                continue;
            w = imms + 1u;
        } else if (at == OP_TYPE_AARCH64_AND_IMM) {
            w = (unsigned)((av >> 24) & 63u);
        } else {
            continue;
        }
        if (w == 0 || sh + w > ds) continue;
        int dead = (ard == srd);
        if (!dead) {
            for (size_t u = oi + 2; u < n && !dead; u++) {
                int r = 0, wr = 0, rf = 0, wf = 0;
                if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, blk, u), (int)srd,
                                      &r, &wr, &rf, &wf, NULL)) break;
                if (r) break;
                if (wr) dead = 1;
            }
        }
        if (!dead) continue;
        MLIR_RewriteVoidInlineI64(ctx, aop, OP_TYPE_AARCH64_LSR_IMM,
            (int64_t)a64_pack(ard, srn, 0, 0, sh, ssf, false, w));
        ubfx_drop[nubfx++] = shop;
        oi++;
    }
    for (size_t k = 0; k < nubfx; k++) MLIR_EraseOp(ctx, ubfx_drop[k]);
    free(ubfx_drop);

    // `mul rtmp, rn, rm; add rd, ra, rtmp` -> `madd rd, rn, rm, ra`
    // when lsl == 0, same sf, and rtmp is overwritten or dead after `add`.
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *madd_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nmadd = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle mop = MLIR_GetBlockOp(ctx, blk, oi);
        if (MLIR_GetOpType(ctx, mop) != OP_TYPE_AARCH64_MUL ||
            !MLIR_OpHasInlineI64(ctx, mop)) continue;
        MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, blk, oi + 1);
        if (MLIR_GetOpType(ctx, aop) != OP_TYPE_AARCH64_ADD_REG ||
            !MLIR_OpHasInlineI64(ctx, aop)) continue;
        uint64_t mv = (uint64_t)MLIR_GetOpInlineI64(ctx, mop);
        uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, aop);
        unsigned mrd = (unsigned)(mv & 63u);
        unsigned mrn = (unsigned)((mv >> 6) & 63u);
        unsigned mrm = (unsigned)((mv >> 12) & 63u);
        bool     msf = ((mv >> 30) & 1u) != 0;
        unsigned ard = (unsigned)(av & 63u);
        unsigned arn = (unsigned)((av >> 6) & 63u);
        unsigned arm = (unsigned)((av >> 12) & 63u);
        unsigned alsl = (unsigned)((av >> 24) & 63u);
        bool     asf = ((av >> 30) & 1u) != 0;
        if (alsl != 0 || asf != msf) continue;
        unsigned ra = 31;
        if (arn == mrd && arm != mrd) ra = arm;
        else if (arm == mrd && arn != mrd) ra = arn;
        else continue;
        if (mrd >= 31 || mrn >= 31 || mrm >= 31 || ard >= 31 || ra >= 31) continue;
        int dead = (ard == mrd);
        if (!dead) {
            for (size_t u = oi + 2; u < n && !dead; u++) {
                int r = 0, wr = 0, rf = 0, wf = 0;
                if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, blk, u), (int)mrd,
                                      &r, &wr, &rf, &wf, NULL)) break;
                if (r) break;
                if (wr) dead = 1;
            }
        }
        if (!dead) continue;
        MLIR_RewriteVoidInlineI64(ctx, aop, OP_TYPE_AARCH64_MSUB,
            (int64_t)a64_pack(ard, mrn, mrm, ra, 0, msf, /*madd=*/true, 0));
        madd_drop[nmadd++] = mop;
        oi++;
    }
    for (size_t k = 0; k < nmadd; k++) MLIR_EraseOp(ctx, madd_drop[k]);
    free(madd_drop);

    // `ldrb/ldrh rt, [...]; sxtb/sxth rd, rt` -> `ldrsb/ldrsh rd, [...]`
    // (both immediate-offset and register-offset loads) when rt is overwritten
    // or dead after sxtb/sxth.
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *sxt_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nsxt = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle lop = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpType lt = MLIR_GetOpType(ctx, lop);
        if (!MLIR_OpHasInlineI64(ctx, lop)) continue;
        MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, oi + 1);
        MLIR_OpType st = MLIR_GetOpType(ctx, sop);
        if (st != OP_TYPE_AARCH64_SXTB && st != OP_TYPE_AARCH64_SXTH) continue;
        if (!MLIR_OpHasInlineI64(ctx, sop)) continue;
        uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, lop);
        uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, sop);
        unsigned lrt = (unsigned)(lv & 63u);
        unsigned srd = (unsigned)(sv & 63u);
        unsigned srn = (unsigned)((sv >> 6) & 63u);
        bool     ssf = ((sv >> 30) & 1u) != 0;
        if (srn != lrt || lrt >= 31 || srd >= 31) continue;
        bool match_imm = false, match_reg = false;
        if ((lt == OP_TYPE_AARCH64_LDRB_IMM && st == OP_TYPE_AARCH64_SXTB) ||
            (lt == OP_TYPE_AARCH64_LDRH_IMM && st == OP_TYPE_AARCH64_SXTH)) {
            if (((lv >> 31) & 1u) == 0) match_imm = true;
        } else if (lt == OP_TYPE_AARCH64_LDST_REGOFF) {
            bool store = ((lv >> 31) & 1u) != 0;
            unsigned sz = (unsigned)(lv >> 32);
            bool already_sext = (((lv >> 18) & 2u) != 0);
            if (!store && !already_sext &&
                ((sz == 1 && st == OP_TYPE_AARCH64_SXTB) ||
                 (sz == 2 && st == OP_TYPE_AARCH64_SXTH)))
                match_reg = true;
        }
        if (!match_imm && !match_reg) continue;
        int dead = (srd == lrt);
        if (!dead) {
            for (size_t u = oi + 2; u < n && !dead; u++) {
                int r = 0, wr = 0, rf = 0, wf = 0;
                if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, blk, u), (int)lrt,
                                      &r, &wr, &rf, &wf, NULL)) break;
                if (r) break;
                if (wr) dead = 1;
            }
        }
        if (!dead) continue;
        uint64_t nv = (lv & ~63ull) | (uint64_t)srd;
        if (ssf) nv |= (1ull << 30);
        else     nv &= ~(1ull << 30);
        if (match_imm) nv |= (1ull << 31);
        else           nv |= (2ull << 18);
        MLIR_RewriteVoidInlineI64(ctx, lop, lt, (int64_t)nv);
        sxt_drop[nsxt++] = sop;
        oi++;
    }
    for (size_t k = 0; k < nsxt; k++) MLIR_EraseOp(ctx, sxt_drop[k]);
    free(sxt_drop);
}

// True if `t` is an inline-i64 op whose sole GP destination register sits in
// bits [0:6) (r0) and is NOT also read as an input by bits [0:6) (unlike MOVK).
static bool a64_can_retarget_r0(MLIR_OpType t, uint64_t v) {
    switch (t) {
    case OP_TYPE_AARCH64_ADD_IMM: case OP_TYPE_AARCH64_SUB_IMM:
    case OP_TYPE_AARCH64_ADD_REG: case OP_TYPE_AARCH64_SUB_REG:
    case OP_TYPE_AARCH64_AND_REG: case OP_TYPE_AARCH64_ORR_REG:
    case OP_TYPE_AARCH64_EOR_REG: case OP_TYPE_AARCH64_LSL_REG:
    case OP_TYPE_AARCH64_LSR_REG: case OP_TYPE_AARCH64_ASR_REG:
    case OP_TYPE_AARCH64_LSL_IMM: case OP_TYPE_AARCH64_LSR_IMM:
    case OP_TYPE_AARCH64_ASR_IMM: case OP_TYPE_AARCH64_MUL:
    case OP_TYPE_AARCH64_SMULH: case OP_TYPE_AARCH64_UMULH:
    case OP_TYPE_AARCH64_MSUB: case OP_TYPE_AARCH64_SDIV:
    case OP_TYPE_AARCH64_UDIV: case OP_TYPE_AARCH64_SXTB:
    case OP_TYPE_AARCH64_SXTH: case OP_TYPE_AARCH64_SXTW:
    case OP_TYPE_AARCH64_UXTW: case OP_TYPE_AARCH64_MOVZ:
    case OP_TYPE_AARCH64_AND_IMM: case OP_TYPE_AARCH64_CSET:
    case OP_TYPE_AARCH64_CSEL:
    case OP_TYPE_AARCH64_LDR_W: case OP_TYPE_AARCH64_LDR_X:
    case OP_TYPE_AARCH64_LDRB_IMM:
        return !a64_is_post_ldr(t, v);
    case OP_TYPE_AARCH64_LDRH_IMM:
    case OP_TYPE_AARCH64_LDR_W_REG: case OP_TYPE_AARCH64_LDR_X_REG:
    case OP_TYPE_AARCH64_LDRB_REG:
        return true;
    case OP_TYPE_AARCH64_LOGIC_IMM:
        return (((v >> 31) & 1u) == 0);
    case OP_TYPE_AARCH64_LDST_REGOFF:
        return (((v >> 31) & 1u) == 0);
    default:
        return false;
    }
}

static void a64_op_rw_masks(MLIR_Context *ctx, MLIR_OpHandle op,
                            uint32_t *rmask, uint32_t *wmask);

static bool a64_reg_dead_after(MLIR_Context *ctx, MLIR_BlockHandle blk,
                               size_t start_u, size_t n, int reg,
                               bool has_split, uint32_t live_out_mask) {
    (void)has_split;
    if (reg < 0 || reg >= 31) return false;
    uint32_t bit = 1u << (unsigned)reg;
    for (size_t u = start_u; u < n; u++) {
        MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, u);
        MLIR_OpType ut = MLIR_GetOpType(ctx, uop);
        uint32_t rm = 0, wm = 0;
        a64_op_rw_masks(ctx, uop, &rm, &wm);
        if (rm & bit) return false;
        if (ut == OP_TYPE_AARCH64_B_COND || ut == OP_TYPE_AARCH64_CBZ ||
            ut == OP_TYPE_AARCH64_CBNZ || ut == OP_TYPE_AARCH64_TBZ ||
            ut == OP_TYPE_AARCH64_TBNZ) {
            if (live_out_mask & bit) return false;
            continue;
        }
        if (ut == OP_TYPE_AARCH64_B || ut == OP_TYPE_AARCH64_JTAB ||
            ut == OP_TYPE_AARCH64_RET) {
            break;
        }
        if (wm & bit) return true;
    }
    return (live_out_mask & bit) == 0;
}

// Eliminate redundant 64-bit `mov` (orr rd, xzr, rm) instructions:
//  1) self-copy `mov xd, xd`
//  2) `op xtmp, ...; mov xd, xtmp` (xtmp dead after mov) -> `op xd, ...`
//  3) `mov xtmp, xsrc; cmp/alu/cbz [w|x]tmp, ...` (xtmp dead after) -> use xsrc directly
static void peephole_movs(MLIR_Context *ctx, MLIR_BlockHandle blk,
                          bool has_split, uint32_t live_out_mask) {
    size_t n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nd = 0;
    for (size_t oi = 0; oi < n; oi++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_AARCH64_ORR_REG ||
            !MLIR_OpHasInlineI64(ctx, op)) continue;
        uint64_t mv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        unsigned mrd = (unsigned)(mv & 63u);
        unsigned mrn = (unsigned)((mv >> 6) & 63u);
        unsigned mrm = (unsigned)((mv >> 12) & 63u);
        bool     msf = ((mv >> 30) & 1u) != 0;
        if (mrn != 31) continue;
        // Redundant 32-bit self-trunc `mov wR, wR` directly before a 32-bit op that writes wR.
        if (!msf) {
            if (mrd == mrm && mrd < 31 && oi + 1 < n) {
                MLIR_OpHandle nxt = MLIR_GetBlockOp(ctx, blk, oi + 1);
                MLIR_OpType nt = MLIR_GetOpType(ctx, nxt);
                if (MLIR_OpHasInlineI64(ctx, nxt) &&
                    (nt == OP_TYPE_AARCH64_ADD_IMM || nt == OP_TYPE_AARCH64_SUB_IMM ||
                     nt == OP_TYPE_AARCH64_ADD_REG || nt == OP_TYPE_AARCH64_SUB_REG ||
                     nt == OP_TYPE_AARCH64_AND_REG || nt == OP_TYPE_AARCH64_ORR_REG ||
                     nt == OP_TYPE_AARCH64_EOR_REG || nt == OP_TYPE_AARCH64_MUL ||
                     nt == OP_TYPE_AARCH64_LSL_IMM || nt == OP_TYPE_AARCH64_LSR_IMM ||
                     nt == OP_TYPE_AARCH64_ASR_IMM)) {
                    uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
                    if (((nv >> 30) & 1u) == 0 && (unsigned)(nv & 63u) == mrd) {
                        drop[nd++] = op;
                    }
                }
            }
            continue;
        }
        if (mrd == mrm) {
            drop[nd++] = op;
            continue;
        }
        // Pattern 2: `prev -> mrm; mov mrd, mrm` with mrm dead after mov
        // (skip when mrd is also a scratch reg, since scratch-to-scratch copies keep both live).
        if (oi > 0 && mrm < 31 && mrd < 31 && !a64_is_scratch_reg((int)mrd)) {
            MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, blk, oi - 1);
            bool prev_dropped = (nd > 0 && drop[nd - 1] == prev);
            if (!prev_dropped && MLIR_OpHasInlineI64(ctx, prev)) {
                MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
                uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, prev);
                if (a64_can_retarget_r0(pt, pv) && (pv & 63u) == mrm) {
                    bool dead = (mrd == mrm) ||
                        a64_reg_dead_after(ctx, blk, oi + 1, n, (int)mrm, has_split, live_out_mask);
                    if (dead) {
                        uint64_t nv = (pv & ~63ull) | (uint64_t)mrd;
                        MLIR_RewriteVoidInlineI64(ctx, prev, pt, (int64_t)nv);
                        drop[nd++] = op;
                        continue;
                    }
                }
            }
        }
        // Pattern 3: `mov mrd, mrm; ... <op> ..., mrd` with mrd dead after <op>.
        if (oi + 1 < n && mrd < 31 && mrm < 31) {
            MLIR_OpHandle nxt = MLIR_GetBlockOp(ctx, blk, oi + 1);
            MLIR_OpType nt = MLIR_GetOpType(ctx, nxt);
            if (nt == OP_TYPE_AARCH64_JTAB) {
                int32_t jrn = -1;
                if (a64_attr_i(ctx, nxt, MLIR_KEY_RN, &jrn) && jrn == (int32_t)mrd &&
                    a64_reg_dead_after(ctx, blk, oi + 2, n, (int)mrd, has_split, live_out_mask)) {
                    MLIR_SetOpAttr(ctx, nxt, MLIR_KEY_RN,
                                   MLIR_CreateAttributeInteger(ctx, (int64_t)mrm, MLIR_CreateTypeInteger(ctx, 32, false)));
                    drop[nd++] = op;
                    continue;
                }
            }
            // Scan up to 4 ops ahead for a single consumer of `mrd` (e.g. `mov x5, x7; ldrb; cmp; cneg w0, w5`).
            for (size_t ui = oi + 1; ui < n && ui <= oi + 4; ui++) {
                MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, ui);
                MLIR_OpType ut = MLIR_GetOpType(ctx, uop);
                uint32_t urm = 0, uwm = 0;
                a64_op_rw_masks(ctx, uop, &urm, &uwm);
                if ((urm & (1u << mrd)) != 0) {
                    bool is_cmp = (ut == OP_TYPE_AARCH64_CMP_IMM || ut == OP_TYPE_AARCH64_CMP_REG);
                    bool is_3r  = (ut == OP_TYPE_AARCH64_ADD_REG || ut == OP_TYPE_AARCH64_SUB_REG ||
                                   ut == OP_TYPE_AARCH64_AND_REG || ut == OP_TYPE_AARCH64_ORR_REG ||
                                   ut == OP_TYPE_AARCH64_EOR_REG || ut == OP_TYPE_AARCH64_MUL ||
                                   ut == OP_TYPE_AARCH64_CSEL);
                    bool is_2r  = (ut == OP_TYPE_AARCH64_ADD_IMM || ut == OP_TYPE_AARCH64_SUB_IMM);
                    if ((is_cmp || is_3r || is_2r) && MLIR_OpHasInlineI64(ctx, uop)) {
                        uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, uop);
                        unsigned crd = (unsigned)(cv & 63u);
                        unsigned crn = (unsigned)((cv >> 6) & 63u);
                        unsigned crm = (unsigned)((cv >> 12) & 63u);
                        bool has_rm = (ut == OP_TYPE_AARCH64_CMP_REG || is_3r);
                        if (crn == mrd || (has_rm && crm == mrd)) {
                            bool dead = (!is_cmp && crd == mrd) ||
                                a64_reg_dead_after(ctx, blk, ui + 1, n, (int)mrd, has_split, live_out_mask);
                            if (dead) {
                                uint64_t nv = cv;
                                if (crn == mrd) nv = (nv & ~(63ull << 6)) | ((uint64_t)mrm << 6);
                                if (has_rm && crm == mrd)
                                    nv = (nv & ~(63ull << 12)) | ((uint64_t)mrm << 12);
                                MLIR_RewriteVoidInlineI64(ctx, uop, ut, (int64_t)nv);
                                drop[nd++] = op;
                                break;
                            }
                        }
                    }
                    break;
                }
                if ((uwm & ((1u << mrd) | (1u << mrm))) != 0) break;
                if (ut == OP_TYPE_AARCH64_B || ut == OP_TYPE_AARCH64_B_COND ||
                    ut == OP_TYPE_AARCH64_CBZ || ut == OP_TYPE_AARCH64_CBNZ ||
                    ut == OP_TYPE_AARCH64_TBZ || ut == OP_TYPE_AARCH64_TBNZ ||
                    ut == OP_TYPE_AARCH64_JTAB || ut == OP_TYPE_AARCH64_RET)
                    break;
            }
        }
    }
    for (size_t k = 0; k < nd; k++) MLIR_EraseOp(ctx, drop[k]);
    free(drop);

    // Track registers known to hold a 32-bit non-negative zero-extended value
    // (0 <= x < 2^31, upper 32 bits zero) and elide redundant `sxtw` on them
    // (e.g. Lua's `ubfx w1, w21, #16, #8; sxtw x10, w1; add x3, x25, x10, lsl #4`).
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *sx_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nsx = 0;
    uint32_t nonneg32 = 0;
    uint32_t bool01 = 0;
    for (size_t oi = 0; oi < n; oi++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpType t = MLIR_GetOpType(ctx, op);
        // Fold `neg wd, wm; sxtw xtmp, wd; add xdst, xrn, xtmp, lsl #sh` ->
        //      `sub xdst, xrn, xrm, lsl #sh` when `wm` is known non-negative 32-bit
        // (0 <= wm < 2^31, upper 32 bits zero) and both `wd` and `xtmp` are dead afterward
        // (e.g. Lua OP_FORLOOP `pc -= GETARG_Bx(i)`).
        if (t == OP_TYPE_AARCH64_SUB_REG && oi + 2 < n && MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned nrd = (unsigned)(nv & 63u);
            unsigned nrn = (unsigned)((nv >> 6) & 63u);
            unsigned nrm = (unsigned)((nv >> 12) & 63u);
            unsigned nlsl = (unsigned)((nv >> 24) & 63u);
            bool     nsf = ((nv >> 30) & 1u) != 0;
            if (!nsf && nrn == 31 && nlsl == 0 && nrm < 31 && nrd < 31 &&
                ((nonneg32 >> nrm) & 1u)) {
                MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, oi + 1);
                MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, blk, oi + 2);
                if (MLIR_GetOpType(ctx, sop) == OP_TYPE_AARCH64_SXTW &&
                    MLIR_OpHasInlineI64(ctx, sop) &&
                    MLIR_GetOpType(ctx, aop) == OP_TYPE_AARCH64_ADD_REG &&
                    MLIR_OpHasInlineI64(ctx, aop)) {
                    uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, sop);
                    unsigned srd = (unsigned)(sv & 63u);
                    unsigned srn = (unsigned)((sv >> 6) & 63u);
                    uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, aop);
                    unsigned ard = (unsigned)(av & 63u);
                    unsigned arn = (unsigned)((av >> 6) & 63u);
                    unsigned arm = (unsigned)((av >> 12) & 63u);
                    bool     asf = ((av >> 30) & 1u) != 0;
                    if (srn == nrd && a64_is_scratch_reg((int)srd) &&
                        asf && arm == srd && arn != srd && ard != 31) {
                        int tmp_dead = (ard == srd);
                        for (size_t u = oi + 3; u < n && !tmp_dead; u++) {
                            MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, u);
                            if (has_split && MLIR_GetOpType(ctx, uop) == OP_TYPE_AARCH64_B) break;
                            int r = 0, wr = 0, rf = 0, wf = 0;
                            if (!a64_op_reg_flags(ctx, uop, (int)srd,
                                                  &r, &wr, &rf, &wf, NULL)) break;
                            if (r) break;
                            if (wr) tmp_dead = 1;
                        }
                        int neg_dead = (ard == nrd);
                        for (size_t u = oi + 3; u < n && !neg_dead; u++) {
                            MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, u);
                            if (has_split && MLIR_GetOpType(ctx, uop) == OP_TYPE_AARCH64_B) break;
                            int r = 0, wr = 0, rf = 0, wf = 0;
                            if (!a64_op_reg_flags(ctx, uop, (int)nrd,
                                                  &r, &wr, &rf, &wf, NULL)) break;
                            if (r) break;
                            if (wr) neg_dead = 1;
                        }
                        if (tmp_dead && neg_dead) {
                            uint64_t sub_v = (av & ~(63ull << 12)) | ((uint64_t)nrm << 12);
                            MLIR_RewriteVoidInlineI64(ctx, aop, OP_TYPE_AARCH64_SUB_REG, (int64_t)sub_v);
                            sx_drop[nsx++] = op;
                            sx_drop[nsx++] = sop;
                            oi += 2;
                            if (ard < 31) {
                                nonneg32 &= ~(1u << ard);
                                bool01 &= ~(1u << ard);
                            }
                            continue;
                        }
                    }
                }
            }
        }
        if (t == OP_TYPE_AARCH64_SXTW && MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned srd = (unsigned)(sv & 63u);
            unsigned srn = (unsigned)((sv >> 6) & 63u);
            if (srn < 31 && srd < 31 && ((nonneg32 >> srn) & 1u)) {
                if (srd == srn) {
                    sx_drop[nsx++] = op;
                    continue;
                }
                if (oi + 1 < n && a64_is_scratch_reg((int)srd)) {
                    MLIR_OpHandle nxt = MLIR_GetBlockOp(ctx, blk, oi + 1);
                    MLIR_OpType nt = MLIR_GetOpType(ctx, nxt);
                    if ((nt == OP_TYPE_AARCH64_ADD_REG || nt == OP_TYPE_AARCH64_SUB_REG) &&
                        MLIR_OpHasInlineI64(ctx, nxt)) {
                        uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
                        unsigned arm = (unsigned)((av >> 12) & 63u);
                        if (arm == srd) {
                            int dead = ((av & 63u) == srd);
                            for (size_t u = oi + 2; u < n && !dead; u++) {
                                int r = 0, wr = 0, rf = 0, wf = 0;
                                if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, blk, u), (int)srd,
                                                      &r, &wr, &rf, &wf, NULL)) break;
                                if (r) break;
                                if (wr) dead = 1;
                            }
                            if (dead) {
                                uint64_t nv = (av & ~(63ull << 12)) | ((uint64_t)srn << 12);
                                MLIR_RewriteVoidInlineI64(ctx, nxt, nt, (int64_t)nv);
                                sx_drop[nsx++] = op;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // Erase redundant `and rd, rd, #1` when `rd` is already known 0/1 (e.g. after `cset`).
        if ((t == OP_TYPE_AARCH64_AND_IMM || t == OP_TYPE_AARCH64_LOGIC_IMM) &&
            MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned ard = (unsigned)(av & 63u);
            unsigned arn = (unsigned)((av >> 6) & 63u);
            bool asf = ((av >> 30) & 1u) != 0;
            bool afl = ((av >> 31) & 1u) != 0;
            bool is_mask1 = false;
            if (t == OP_TYPE_AARCH64_AND_IMM) {
                unsigned aw = (unsigned)((av >> 24) & 63u);
                if (!afl && aw == 1u) is_mask1 = true;
            } else {
                unsigned akind = (unsigned)((av >> 12) & 63u);
                unsigned aN = (unsigned)((av >> 24) & 1u);
                unsigned ap = (unsigned)(av >> 32);
                unsigned aimmr = ap & 63u;
                unsigned aimms = (ap >> 6) & 63u;
                if (!afl && akind == 0u && aimmr == 0u && aimms == 0u &&
                    aN == (asf ? 1u : 0u))
                    is_mask1 = true;
            }
            if (is_mask1 && ard < 31 && arn < 31 && ((bool01 >> arn) & 1u)) {
                if (ard == arn) {
                    sx_drop[nsx++] = op;
                    continue;
                }
                if (oi > 0) {
                    MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, blk, oi - 1);
                    if (MLIR_GetOpType(ctx, prev) == OP_TYPE_AARCH64_CSET &&
                        MLIR_OpHasInlineI64(ctx, prev)) {
                        uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, prev);
                        if ((unsigned)(pv & 63u) == arn) {
                            int dead = 0;
                            for (size_t u = oi + 1; u < n && !dead; u++) {
                                MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, u);
                                if (has_split && MLIR_GetOpType(ctx, uop) == OP_TYPE_AARCH64_B) break;
                                int r = 0, wr = 0, rf = 0, wf = 0;
                                if (!a64_op_reg_flags(ctx, uop, (int)arn,
                                                      &r, &wr, &rf, &wf, NULL)) break;
                                if (r) break;
                                if (wr) dead = 1;
                            }
                            if (dead) {
                                uint64_t npv = (pv & ~63ull) | (uint64_t)ard;
                                MLIR_RewriteVoidInlineI64(ctx, prev, OP_TYPE_AARCH64_CSET, (int64_t)npv);
                                sx_drop[nsx++] = op;
                                nonneg32 &= ~(1u << arn);
                                bool01   &= ~(1u << arn);
                                nonneg32 |=  (1u << ard);
                                bool01   |=  (1u << ard);
                                continue;
                            }
                        }
                    }
                }
                // Even if `arn` isn't dead or prev isn't cset, `and ard, arn, #1`
                // on a known 0/1 value is just `mov ard, arn` (which Pattern 2/3 can fold).
                MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_AARCH64_ORR_REG,
                                          (int64_t)a64_pack((uint8_t)ard, 31, (uint8_t)arn, 0, 0, true, false, 0));
                nonneg32 |= (1u << ard);
                bool01   |= (1u << ard);
                continue;
            }
        }
        // Update `nonneg32` and `bool01` bitmasks.
        if (t == OP_TYPE_AARCH64_BL || t == OP_TYPE_AARCH64_BLR) {
            nonneg32 &= ~0x0007FFFFu; // clear x0..x18
            bool01 &= ~0x0007FFFFu;
            continue;
        }
        int32_t wr_reg = -1;
        bool sets_nonneg = false;
        bool sets_bool01 = false;
        if (MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned r0 = (unsigned)(v & 63u);
            bool sf = ((v >> 30) & 1u) != 0;
            bool fl = ((v >> 31) & 1u) != 0;
            switch (t) {
            case OP_TYPE_AARCH64_LSR_IMM: {
                unsigned sh = (unsigned)((v >> 24) & 63u);
                unsigned w = (unsigned)(v >> 32);
                wr_reg = (int32_t)r0;
                if (!sf && ((w > 0 && w <= 31) || (w == 0 && sh >= 1))) sets_nonneg = true;
                if (!sf && (w == 1 || (w == 0 && sh == 31))) sets_bool01 = true;
                break;
            }
            case OP_TYPE_AARCH64_AND_IMM: {
                unsigned w = (unsigned)((v >> 24) & 63u);
                wr_reg = (int32_t)r0;
                if (!sf && w >= 1 && w <= 31) sets_nonneg = true;
                if (w == 1) { sets_nonneg = true; sets_bool01 = true; }
                break;
            }
            case OP_TYPE_AARCH64_LOGIC_IMM: {
                unsigned kind = (unsigned)((v >> 12) & 63u);
                unsigned N = (unsigned)((v >> 24) & 1u);
                unsigned packed = (unsigned)(v >> 32);
                unsigned immr = packed & 63u;
                unsigned imms = (packed >> 6) & 63u;
                wr_reg = (int32_t)r0;
                if (!sf && kind == 0 && !fl && N == 0 && immr == 0 && imms < 31)
                    sets_nonneg = true;
                if (kind == 0 && !fl && immr == 0 && imms == 0 && N == (sf ? 1u : 0u)) {
                    sets_nonneg = true;
                    sets_bool01 = true;
                }
                break;
            }
            case OP_TYPE_AARCH64_LDRB_IMM:
            case OP_TYPE_AARCH64_LDRH_IMM:
                wr_reg = (int32_t)r0;
                if (!fl) sets_nonneg = true;
                if (a64_is_post_ldr(t, v)) {
                    unsigned rn = (unsigned)((v >> 6) & 63u);
                    if (rn < 31) { nonneg32 &= ~(1u << rn); bool01 &= ~(1u << rn); }
                }
                break;
            case OP_TYPE_AARCH64_LDR_W:
            case OP_TYPE_AARCH64_LDR_X:
                wr_reg = (int32_t)r0;
                if (a64_is_post_ldr(t, v)) {
                    unsigned rn = (unsigned)((v >> 6) & 63u);
                    if (rn < 31) { nonneg32 &= ~(1u << rn); bool01 &= ~(1u << rn); }
                }
                break;
            case OP_TYPE_AARCH64_LDRB_REG:
                wr_reg = (int32_t)r0;
                sets_nonneg = true;
                break;
            case OP_TYPE_AARCH64_LDST_REGOFF:
                if (!fl) {
                    wr_reg = (int32_t)r0;
                    unsigned sz = (unsigned)(v >> 32);
                    if (sz <= 2 && (((v >> 18) & 2u) == 0)) sets_nonneg = true;
                }
                break;
            case OP_TYPE_AARCH64_MOVZ: {
                unsigned hw = (unsigned)((v >> 24) & 63u);
                unsigned imm16 = (unsigned)(v >> 32);
                wr_reg = (int32_t)r0;
                if (!fl && hw == 0) {
                    sets_nonneg = true;
                    if (imm16 <= 1u) sets_bool01 = true;
                }
                break;
            }
            case OP_TYPE_AARCH64_CSET:
                wr_reg = (int32_t)r0;
                sets_nonneg = true;
                sets_bool01 = true;
                break;
            case OP_TYPE_AARCH64_ORR_REG: {
                unsigned rn = (unsigned)((v >> 6) & 63u);
                unsigned rm = (unsigned)((v >> 12) & 63u);
                wr_reg = (int32_t)r0;
                if (sf && rn == 31 && rm < 31 && ((nonneg32 >> rm) & 1u))
                    sets_nonneg = true;
                if (rn == 31 && rm < 31 && ((bool01 >> rm) & 1u)) {
                    sets_nonneg = true;
                    sets_bool01 = true;
                }
                break;
            }
            case OP_TYPE_AARCH64_STR_X: case OP_TYPE_AARCH64_STRB_IMM:
                if (a64_is_post_ldr(t, v)) {
                    unsigned rn = (unsigned)((v >> 6) & 63u);
                    if (rn < 31) { nonneg32 &= ~(1u << rn); bool01 &= ~(1u << rn); }
                }
                break;
            case OP_TYPE_AARCH64_CMP_IMM: case OP_TYPE_AARCH64_CMP_REG:
            case OP_TYPE_AARCH64_STR_W:
            case OP_TYPE_AARCH64_STRH_IMM:
            case OP_TYPE_AARCH64_STR_W_REG: case OP_TYPE_AARCH64_STR_X_REG:
            case OP_TYPE_AARCH64_STRB_REG: case OP_TYPE_AARCH64_STP_X:
            case OP_TYPE_AARCH64_STR_X_PRE:
            case OP_TYPE_AARCH64_FCMP: case OP_TYPE_AARCH64_FP_BINOP:
            case OP_TYPE_AARCH64_FP_UNOP: case OP_TYPE_AARCH64_RET:
                break;
            case OP_TYPE_AARCH64_LDP_X: {
                unsigned rt2 = (unsigned)((v >> 12) & 63u);
                if (r0 < 31) { nonneg32 &= ~(1u << r0); bool01 &= ~(1u << r0); }
                if (rt2 < 31) { nonneg32 &= ~(1u << rt2); bool01 &= ~(1u << rt2); }
                break;
            }
            default:
                if (r0 < 31) wr_reg = (int32_t)r0;
                else { nonneg32 = 0; bool01 = 0; }
                break;
            }
        } else {
            if (t == OP_TYPE_AARCH64_ADRP_DATA || t == OP_TYPE_AARCH64_ADD_DATA_LO) {
                int32_t r0 = -1;
                if (a64_attr_i(ctx, op, MLIR_KEY_RD, &r0) && r0 >= 0 && r0 < 31)
                    wr_reg = r0;
            } else if (t != OP_TYPE_AARCH64_B && t != OP_TYPE_AARCH64_B_COND &&
                       t != OP_TYPE_AARCH64_CBZ && t != OP_TYPE_AARCH64_CBNZ &&
                       t != OP_TYPE_AARCH64_TBZ && t != OP_TYPE_AARCH64_TBNZ &&
                       t != OP_TYPE_AARCH64_JTAB && t != OP_TYPE_AARCH64_LABEL) {
                nonneg32 = 0;
                bool01 = 0;
            }
        }
        if (wr_reg >= 0 && wr_reg < 31) {
            if (sets_nonneg) nonneg32 |= (1u << (unsigned)wr_reg);
            else             nonneg32 &= ~(1u << (unsigned)wr_reg);
            if (sets_bool01) bool01 |= (1u << (unsigned)wr_reg);
            else             bool01 &= ~(1u << (unsigned)wr_reg);
        }
    }
    for (size_t k = 0; k < nsx; k++) MLIR_EraseOp(ctx, sx_drop[k]);
    free(sx_drop);

    // Fold `add rd, rn, #imm1` into 1..4 following immediate-offset `ldr/str rt, [rd, #imm2]`
    // uses whenever `rd` is overwritten or dead before `rn` is modified.
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *ad_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t nad = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, blk, oi);
        if (MLIR_GetOpType(ctx, aop) != OP_TYPE_AARCH64_ADD_IMM ||
            !MLIR_OpHasInlineI64(ctx, aop)) continue;
        uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, aop);
        unsigned ard = (unsigned)(av & 63u);
        unsigned arn = (unsigned)((av >> 6) & 63u);
        bool     asf = ((av >> 30) & 1u) != 0;
        uint32_t imm1 = (uint32_t)(av >> 32);
        if (!asf || ard >= 31 || arn > 31 || ard == arn) continue;

        MLIR_OpHandle uses[4];
        MLIR_OpType   utys[4];
        uint64_t      unvs[4];
        int nuses = 0;
        int dead = 0;
        bool bad = false;
        for (size_t u = oi + 1; u < n && !dead && !bad; u++) {
            MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, u);
            if (has_split && MLIR_GetOpType(ctx, uop) == OP_TYPE_AARCH64_B) { bad = true; break; }
            MLIR_OpType lt = MLIR_GetOpType(ctx, uop);
            unsigned sz = 0; bool is_store = false;
            switch (lt) {
            case OP_TYPE_AARCH64_LDRB_IMM: sz = 1; break;
            case OP_TYPE_AARCH64_STRB_IMM: sz = 1; is_store = true; break;
            case OP_TYPE_AARCH64_LDRH_IMM: sz = 2; break;
            case OP_TYPE_AARCH64_STRH_IMM: sz = 2; is_store = true; break;
            case OP_TYPE_AARCH64_LDR_W:    sz = 4; break;
            case OP_TYPE_AARCH64_STR_W:    sz = 4; is_store = true; break;
            case OP_TYPE_AARCH64_LDR_X:    sz = 8; break;
            case OP_TYPE_AARCH64_STR_X:    sz = 8; is_store = true; break;
            default: break;
            }
            if (sz && MLIR_OpHasInlineI64(ctx, uop)) {
                uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, uop);
                unsigned lrt = (unsigned)(lv & 63u);
                unsigned lrn = (unsigned)((lv >> 6) & 63u);
                uint32_t imm2 = (uint32_t)(lv >> 32);
                if (!a64_is_post_ldr(lt, lv) && lrn == ard) {
                    if (is_store && lrt == ard) { bad = true; break; }
                    uint64_t comb = (uint64_t)imm1 + (uint64_t)imm2;
                    if (nuses >= 4 || (comb % sz) != 0 || (comb / sz) > 4095u) { bad = true; break; }
                    uses[nuses] = uop;
                    utys[nuses] = lt;
                    unvs[nuses] = (lv & ~(63ull << 6) & 0xFFFFFFFFull) | ((uint64_t)arn << 6) | (comb << 32);
                    nuses++;
                    if (!is_store && lrt == ard) { dead = 1; break; }
                    if (!is_store && lrt == arn) {
                        // rn was overwritten; ard must be dead afterward with no more folded uses.
                        for (size_t v = u + 1; v < n && !dead; v++) {
                            MLIR_OpHandle vop = MLIR_GetBlockOp(ctx, blk, v);
                            if (has_split && MLIR_GetOpType(ctx, vop) == OP_TYPE_AARCH64_B) break;
                            int r = 0, wr = 0, rf = 0, wf = 0;
                            if (!a64_op_reg_flags(ctx, vop, (int)ard, &r, &wr, &rf, &wf, NULL)) break;
                            if (r) break;
                            if (wr) dead = 1;
                        }
                        if (!dead) bad = true;
                        break;
                    }
                    continue;
                }
            }
            int r = 0, wr = 0, rf = 0, wf = 0;
            if (!a64_op_reg_flags(ctx, uop, (int)ard, &r, &wr, &rf, &wf, NULL)) { bad = true; break; }
            if (r) { bad = true; break; }
            if (wr) { dead = 1; break; }
            bool sp_mod = false;
            if (arn == 31) {
                if (lt == OP_TYPE_AARCH64_PROLOGUE || lt == OP_TYPE_AARCH64_EPILOGUE ||
                    lt == OP_TYPE_AARCH64_BL || lt == OP_TYPE_AARCH64_BLR ||
                    lt == OP_TYPE_AARCH64_STR_X_PRE || lt == OP_TYPE_AARCH64_LDR_X_POST) {
                    sp_mod = true;
                } else if (MLIR_OpHasInlineI64(ctx, uop)) {
                    uint64_t uv = (uint64_t)MLIR_GetOpInlineI64(ctx, uop);
                    if ((lt == OP_TYPE_AARCH64_ADD_IMM || lt == OP_TYPE_AARCH64_SUB_IMM) &&
                        ((unsigned)(uv & 63u) == 31u))
                        sp_mod = true;
                    else if ((lt == OP_TYPE_AARCH64_STP_X || lt == OP_TYPE_AARCH64_LDP_X) &&
                             (((uv >> 31) & 1u) != 0) && (((uv >> 6) & 63u) == 31u))
                        sp_mod = true;
                }
            } else {
                int rn_r = 0, rn_wr = 0, rn_rf = 0, rn_wf = 0;
                if (!a64_op_reg_flags(ctx, uop, (int)arn, &rn_r, &rn_wr, &rn_rf, &rn_wf, NULL)) { bad = true; break; }
                sp_mod = (rn_wr != 0);
            }
            if (sp_mod) {
                for (size_t v = u + 1; v < n && !dead; v++) {
                    MLIR_OpHandle vop = MLIR_GetBlockOp(ctx, blk, v);
                    if (has_split && MLIR_GetOpType(ctx, vop) == OP_TYPE_AARCH64_B) break;
                    int r2 = 0, wr2 = 0, rf2 = 0, wf2 = 0;
                    if (!a64_op_reg_flags(ctx, vop, (int)ard, &r2, &wr2, &rf2, &wf2, NULL)) break;
                    if (r2) break;
                    if (wr2) dead = 1;
                }
                if (!dead) bad = true;
                break;
            }
        }
        if (bad || !dead || nuses == 0) continue;
        for (int k = 0; k < nuses; k++)
            MLIR_RewriteVoidInlineI64(ctx, uses[k], utys[k], (int64_t)unvs[k]);
        ad_drop[nad++] = aop;
    }
    for (size_t k = 0; k < nad; k++) MLIR_EraseOp(ctx, ad_drop[k]);
    free(ad_drop);

    // Fuse `ldr[b] rt, [rn, #0]; add rn, rn, #imm` -> post-index `ldr[b] rt, [rn], #imm`
    // (1 <= imm <= 255, rt != rn, rn < 29). Saves 1 insn on every Lua bytecode fetch.
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *pi_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t npi = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle lop = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpHandle aop = MLIR_GetBlockOp(ctx, blk, oi + 1);
        if (!MLIR_OpHasInlineI64(ctx, lop) || !MLIR_OpHasInlineI64(ctx, aop)) continue;
        if (MLIR_GetOpType(ctx, aop) != OP_TYPE_AARCH64_ADD_IMM) continue;
        MLIR_OpType lt = MLIR_GetOpType(ctx, lop);
        if (lt != OP_TYPE_AARCH64_LDR_W && lt != OP_TYPE_AARCH64_LDR_X &&
            lt != OP_TYPE_AARCH64_LDRB_IMM) continue;
        uint64_t lv = (uint64_t)MLIR_GetOpInlineI64(ctx, lop);
        if (a64_is_post_ldr(lt, lv)) continue;
        if (lt == OP_TYPE_AARCH64_LDRB_IMM && (((lv >> 31) & 1u) != 0)) continue;
        unsigned lrt = (unsigned)(lv & 63u);
        unsigned lrn = (unsigned)((lv >> 6) & 63u);
        uint32_t loff = (uint32_t)(lv >> 32);
        if (loff != 0 || lrn >= 29 || lrt == lrn) continue;
        uint64_t av = (uint64_t)MLIR_GetOpInlineI64(ctx, aop);
        unsigned ard = (unsigned)(av & 63u);
        unsigned arn = (unsigned)((av >> 6) & 63u);
        bool     asf = ((av >> 30) & 1u) != 0;
        uint32_t aimm = (uint32_t)(av >> 32);
        if (!asf || ard != lrn || arn != lrn || aimm == 0 || aimm > 255u) continue;
        uint64_t nv;
        if (lt == OP_TYPE_AARCH64_LDRB_IMM)
            nv = a64_pack((uint8_t)lrt, (uint8_t)lrn, 0, 0, 0, true, false, aimm);
        else
            nv = a64_pack((uint8_t)lrt, (uint8_t)lrn, 0, 0, 0, false, true, aimm);
        MLIR_RewriteVoidInlineI64(ctx, lop, lt, (int64_t)nv);
        pi_drop[npi++] = aop;
        oi++;
    }
    for (size_t k = 0; k < npi; k++) MLIR_EraseOp(ctx, pi_drop[k]);
    free(pi_drop);

    // Fold constant-register `cbz`/`cbnz` (e.g. `mov w2, #1; cbnz w2, tgt` -> `b tgt` +
    // erase dead trailing ops, or `mov w2, #0; cbnz w2, tgt` -> erase `cbnz`) and erase
    // dead `cmp` immediately overwritten by `cmp` or `jtab`.
    n = MLIR_GetBlockNumOps(ctx, blk);
    MLIR_OpHandle *cb_drop = (MLIR_OpHandle *)malloc((n ? n : 1) * sizeof(MLIR_OpHandle));
    size_t ncb = 0;
    uint32_t known_c = 0;
    uint64_t known_v[31];
    MLIR_OpType last_cmp_t = 0;
    uint64_t last_cmp_v = 0;
    uint32_t last_cmp_rmask = 0;
    MLIR_BlockHandle force_b = MLIR_INVALID_HANDLE;
    size_t force_at = n;
    for (size_t oi = 0; oi < n; oi++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpType t = MLIR_GetOpType(ctx, op);
        if ((t == OP_TYPE_AARCH64_CMP_IMM || t == OP_TYPE_AARCH64_CMP_REG) &&
            MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            if (last_cmp_t == t && last_cmp_v == cv) {
                cb_drop[ncb++] = op;
                continue;
            }
            if (oi + 1 < n) {
                MLIR_OpType nt = MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, blk, oi + 1));
                if (nt == OP_TYPE_AARCH64_CMP_IMM || nt == OP_TYPE_AARCH64_CMP_REG ||
                    nt == OP_TYPE_AARCH64_JTAB || nt == OP_TYPE_AARCH64_B ||
                    nt == OP_TYPE_AARCH64_RET) {
                    cb_drop[ncb++] = op;
                    continue;
                }
            }
            unsigned crn = (unsigned)((cv >> 6) & 63u);
            unsigned crm = (t == OP_TYPE_AARCH64_CMP_REG) ? (unsigned)((cv >> 12) & 63u) : 63u;
            last_cmp_t = t;
            last_cmp_v = cv;
            last_cmp_rmask = (crn < 31u ? (1u << crn) : 0u) | (crm < 31u ? (1u << crm) : 0u);
            continue;
        }
        if (last_cmp_t != 0) {
            bool clob_f = false;
            if (t == OP_TYPE_AARCH64_BL || t == OP_TYPE_AARCH64_BLR ||
                t == OP_TYPE_AARCH64_FCMP || t == OP_TYPE_AARCH64_SVC ||
                t == OP_TYPE_AARCH64_PROLOGUE || t == OP_TYPE_AARCH64_EPILOGUE ||
                t == OP_TYPE_AARCH64_JTAB) {
                clob_f = true;
            } else if ((t == OP_TYPE_AARCH64_ADD_IMM || t == OP_TYPE_AARCH64_SUB_IMM ||
                        t == OP_TYPE_AARCH64_ADD_REG || t == OP_TYPE_AARCH64_SUB_REG ||
                        t == OP_TYPE_AARCH64_LOGIC_IMM || t == OP_TYPE_AARCH64_AND_IMM ||
                        t == OP_TYPE_AARCH64_AND_REG) && MLIR_OpHasInlineI64(ctx, op) &&
                       ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 31) & 1u) != 0)) {
                clob_f = true;
            }
            if (!clob_f) {
                uint32_t rm_c = 0, wm_c = 0;
                a64_op_rw_masks(ctx, op, &rm_c, &wm_c);
                if (wm_c & last_cmp_rmask) clob_f = true;
            }
            if (clob_f) last_cmp_t = 0;
        }
        if ((t == OP_TYPE_AARCH64_CBZ || t == OP_TYPE_AARCH64_CBNZ ||
             t == OP_TYPE_AARCH64_TBZ || t == OP_TYPE_AARCH64_TBNZ) &&
            MLIR_GetOpNumSuccessors(ctx, op) == 1) {
            int32_t rt = -1;
            if (a64_attr_i(ctx, op, MLIR_KEY_RT, &rt) && rt >= 0 && rt < 31 &&
                ((known_c >> (unsigned)rt) & 1u)) {
                bool taken = false;
                bool ok_eval = true;
                if (t == OP_TYPE_AARCH64_CBZ || t == OP_TYPE_AARCH64_CBNZ) {
                    MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SF);
                    bool sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                    uint64_t val = sf ? known_v[rt] : (uint32_t)known_v[rt];
                    taken = (t == OP_TYPE_AARCH64_CBNZ) ? (val != 0) : (val == 0);
                } else {
                    int32_t bit = -1;
                    if (!a64_attr_i(ctx, op, MLIR_KEY_IMM, &bit) || bit < 0 || bit > 63) {
                        ok_eval = false;
                    } else {
                        bool bset = ((known_v[rt] >> (unsigned)bit) & 1ull) != 0;
                        taken = (t == OP_TYPE_AARCH64_TBNZ) ? bset : !bset;
                    }
                }
                if (ok_eval) {
                    if (!taken) {
                        cb_drop[ncb++] = op;
                        continue;
                    } else {
                        // Do not drop an owner jump-table op (jspan >= 2) referenced by shared clones.
                        bool has_owner = false;
                        for (size_t u = oi + 1; u < n; u++) {
                            MLIR_OpHandle uop = MLIR_GetBlockOp(ctx, blk, u);
                            int32_t jsp = 0;
                            if (MLIR_GetOpType(ctx, uop) == OP_TYPE_AARCH64_JTAB &&
                                a64_attr_i(ctx, uop, MLIR_KEY_IMM12, &jsp) && jsp >= 2) {
                                has_owner = true; break;
                            }
                        }
                        if (!has_owner) {
                            force_b = MLIR_GetOpSuccessor(ctx, op, 0);
                            force_at = oi;
                            break;
                        }
                    }
                }
            }
        }
        if (t == OP_TYPE_AARCH64_MOVZ && MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned rd = (unsigned)(v & 63u);
            unsigned hw = (unsigned)((v >> 24) & 63u);
            bool sf = ((v >> 30) & 1u) != 0;
            bool fl = ((v >> 31) & 1u) != 0;
            uint64_t im16 = (uint64_t)(uint32_t)(v >> 32) & 0xffffu;
            if (rd < 31 && hw <= 3) {
                uint64_t val = im16 << (hw * 16u);
                if (fl) val = ~val;
                if (!sf) val &= 0xffffffffull;
                known_c |= (1u << rd);
                known_v[rd] = val;
            }
            continue;
        }
        if (t == OP_TYPE_AARCH64_BL || t == OP_TYPE_AARCH64_BLR) {
            known_c &= ~0x0007FFFFu;
            continue;
        }
        int32_t r0 = -1;
        if (MLIR_OpHasInlineI64(ctx, op)) {
            uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            if (a64_is_post_ldr(t, v)) {
                unsigned rn = (unsigned)((v >> 6) & 63u);
                if (rn < 31) known_c &= ~(1u << rn);
            }
            switch (t) {
            case OP_TYPE_AARCH64_STR_W: case OP_TYPE_AARCH64_STR_X:
            case OP_TYPE_AARCH64_STRB_IMM: case OP_TYPE_AARCH64_STRH_IMM:
            case OP_TYPE_AARCH64_STR_W_REG: case OP_TYPE_AARCH64_STR_X_REG:
            case OP_TYPE_AARCH64_STRB_REG: case OP_TYPE_AARCH64_STP_X:
            case OP_TYPE_AARCH64_STR_X_PRE: case OP_TYPE_AARCH64_CMP_IMM:
            case OP_TYPE_AARCH64_CMP_REG: case OP_TYPE_AARCH64_FCMP:
            case OP_TYPE_AARCH64_FP_BINOP: case OP_TYPE_AARCH64_FP_UNOP:
            case OP_TYPE_AARCH64_RET:
                break;
            case OP_TYPE_AARCH64_LDST_REGOFF:
                if (((v >> 31) & 1u) == 0) {
                    unsigned rt = (unsigned)(v & 63u);
                    if (rt < 31) known_c &= ~(1u << rt);
                }
                break;
            case OP_TYPE_AARCH64_LDP_X: {
                unsigned rt1 = (unsigned)(v & 63u);
                unsigned rt2 = (unsigned)((v >> 12) & 63u);
                if (rt1 < 31) known_c &= ~(1u << rt1);
                if (rt2 < 31) known_c &= ~(1u << rt2);
                break;
            }
            default:
                r0 = (int32_t)(v & 63u);
                if (r0 < 31) known_c &= ~(1u << (unsigned)r0);
                else known_c = 0;
                break;
            }
        } else if (t != OP_TYPE_AARCH64_B && t != OP_TYPE_AARCH64_B_COND &&
                   t != OP_TYPE_AARCH64_CBZ && t != OP_TYPE_AARCH64_CBNZ &&
                   t != OP_TYPE_AARCH64_TBZ && t != OP_TYPE_AARCH64_TBNZ &&
                   t != OP_TYPE_AARCH64_JTAB && t != OP_TYPE_AARCH64_LABEL) {
            known_c = 0;
        }
    }
    if (force_b != MLIR_INVALID_HANDLE) {
        for (size_t oi = force_at; oi < n; oi++)
            cb_drop[ncb++] = MLIR_GetBlockOp(ctx, blk, oi);
    }
    for (size_t k = 0; k < ncb; k++) MLIR_EraseOp(ctx, cb_drop[k]);
    free(cb_drop);
    if (force_b != MLIR_INVALID_HANDLE)
        emit_b(ctx, blk, force_b);
}

static void peephole_madd_fp(MLIR_Context *ctx, MLIR_BlockHandle blk,
                             bool has_split, uint32_t live_out_mask) {
    size_t n = MLIR_GetBlockNumOps(ctx, blk);
    if (n < 2) return;
    MLIR_OpHandle *drop = (MLIR_OpHandle *)malloc(n * sizeof(MLIR_OpHandle));
    size_t nd = 0;
    for (size_t oi = 0; oi + 1 < n; oi++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
        MLIR_OpType t = MLIR_GetOpType(ctx, op);
        MLIR_OpHandle nxt = MLIR_GetBlockOp(ctx, blk, oi + 1);
        MLIR_OpType nt = MLIR_GetOpType(ctx, nxt);

        // 0) `cset wR, cond; cbz/cbnz wR, tgt` (wR dead after) -> `b.{cond/cond^1} tgt`
        if (t == OP_TYPE_AARCH64_CSET &&
            (nt == OP_TYPE_AARCH64_CBZ || nt == OP_TYPE_AARCH64_CBNZ) &&
            MLIR_OpHasInlineI64(ctx, op) && MLIR_GetOpNumSuccessors(ctx, nxt) == 1) {
            int32_t crd = -1, ccond = -1, brt = -1;
            if (a64_attr_i(ctx, op, MLIR_KEY_RD, &crd) &&
                a64_attr_i(ctx, op, MLIR_KEY_COND, &ccond) && ccond >= 0 && ccond <= 13 &&
                a64_attr_i(ctx, nxt, MLIR_KEY_RT, &brt) && brt == crd &&
                a64_reg_dead_after(ctx, blk, oi + 2, n, crd, has_split, live_out_mask)) {
                int bcond = (nt == OP_TYPE_AARCH64_CBNZ) ? ccond : (ccond ^ 1);
                MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, nxt, 0);
                MLIR_NamedAttr a = attr_i32(ctx, MLIR_KEY_COND, bcond);
                MLIR_OpSpec sp = {0};
                sp.type = OP_TYPE_AARCH64_B_COND;
                sp.attrs = &a; sp.n_attrs = 1;
                sp.successors = &tgt; sp.n_successors = 1;
                MLIR_InsertBlockOpAtIndex(ctx, blk, MLIR_CreateOpFromSpec(ctx, &sp), oi + 1);
                n = MLIR_GetBlockNumOps(ctx, blk);
                drop[nd++] = op;
                drop[nd++] = nxt;
                oi += 2;
                continue;
            }
        }

        // 0b) `mov rD, rS; tbz/tbnz rD, #bit, tgt` (rD dead after) -> `tbz/tbnz rS, #bit, tgt`
        if ((t == OP_TYPE_AARCH64_MOV_X || t == OP_TYPE_AARCH64_ORR_REG) &&
            (nt == OP_TYPE_AARCH64_TBZ || nt == OP_TYPE_AARCH64_TBNZ) &&
            MLIR_OpHasInlineI64(ctx, op) && MLIR_GetOpNumSuccessors(ctx, nxt) == 1) {
            uint64_t mv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned mrd = (unsigned)(mv & 63u);
            unsigned mrn = (unsigned)((mv >> 6) & 63u);
            unsigned mrm = (unsigned)((mv >> 12) & 63u);
            bool msf = ((mv >> 30) & 1u) != 0;
            bool is_mov = (t == OP_TYPE_AARCH64_MOV_X) || (mrn == 31u && mrm < 31u);
            unsigned msrc = (t == OP_TYPE_AARCH64_MOV_X) ? mrn : mrm;
            int32_t brt = -1, bit = -1;
            if (is_mov && mrd < 31u && msrc < 31u &&
                a64_attr_i(ctx, nxt, MLIR_KEY_RT, &brt) && brt == (int32_t)mrd &&
                a64_attr_i(ctx, nxt, MLIR_KEY_IMM, &bit) && bit >= 0 &&
                (msf || bit < 32) &&
                a64_reg_dead_after(ctx, blk, oi + 2, n, (int)mrd, has_split, live_out_mask)) {
                MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, nxt, 0);
                MLIR_NamedAttr a[2];
                a[0] = attr_i32(ctx, MLIR_KEY_RT, (int32_t)msrc);
                a[1] = attr_i32(ctx, MLIR_KEY_IMM, bit);
                MLIR_OpSpec sp = {0};
                sp.type = nt;
                sp.attrs = a; sp.n_attrs = 2;
                sp.successors = &tgt; sp.n_successors = 1;
                MLIR_InsertBlockOpAtIndex(ctx, blk, MLIR_CreateOpFromSpec(ctx, &sp), oi + 1);
                n = MLIR_GetBlockNumOps(ctx, blk);
                drop[nd++] = op;
                drop[nd++] = nxt;
                oi += 2;
                continue;
            }
        }

        if (!MLIR_OpHasInlineI64(ctx, op)) continue;
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);

        // 1) `mul rd, rn, rm; add ad, an, rd` (or `rd, an`) -> `madd ad, rn, rm, ra`
        //    `mul rd, rn, rm; sub ad, an, rd` -> `msub ad, rn, rm, an`
        if (t == OP_TYPE_AARCH64_MUL &&
            (nt == OP_TYPE_AARCH64_ADD_REG || nt == OP_TYPE_AARCH64_SUB_REG) &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            unsigned mrd = (unsigned)(v & 63u);
            unsigned mrn = (unsigned)((v >> 6) & 63u);
            unsigned mrm = (unsigned)((v >> 12) & 63u);
            bool     msf = ((v >> 30) & 1u) != 0;
            unsigned ard = (unsigned)(nv & 63u);
            unsigned arn = (unsigned)((nv >> 6) & 63u);
            unsigned arm = (unsigned)((nv >> 12) & 63u);
            unsigned ash = (unsigned)((nv >> 24) & 63u);
            bool     asf = ((nv >> 30) & 1u) != 0;
            bool     afl = ((nv >> 31) & 1u) != 0;
            if (msf == asf && ash == 0 && !afl && mrd < 31 && mrn < 31 && mrm < 31) {
                unsigned ra = 63u;
                bool is_madd = (nt == OP_TYPE_AARCH64_ADD_REG);
                if (is_madd) {
                    if (arn == mrd && arm != mrd) ra = arm;
                    else if (arm == mrd && arn != mrd) ra = arn;
                } else {
                    if (arm == mrd && arn != mrd) ra = arn;
                }
                if (ra < 31) {
                    bool dead = (ard == mrd) ||
                        a64_reg_dead_after(ctx, blk, oi + 2, n, (int)mrd, has_split, live_out_mask);
                    if (dead) {
                        uint64_t mv = a64_pack((uint8_t)ard, (uint8_t)mrn, (uint8_t)mrm,
                                               (uint8_t)ra, 0, msf, is_madd, 0);
                        MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_MSUB, (int64_t)mv);
                        drop[nd++] = op;
                        oi++;
                        continue;
                    }
                }
            }
        }

        // 2) `fmov xR, dS; fmov dD, xR` (xR dead after) -> `fmov dD, dS` (or drop both if dD == dS)
        //    `fmov xR, dS; str xR, [xBase, #off]` (xR dead after) -> `str dS, [xBase, #off]`
        if (t == OP_TYPE_AARCH64_FMOV_GP_V && ((v >> 30) & 1u) != 0 && ((v >> 31) & 1u) == 0) {
            unsigned xr = (unsigned)(v & 63u);
            unsigned ds = (unsigned)((v >> 6) & 63u);
            if (xr < 31 && MLIR_OpHasInlineI64(ctx, nxt)) {
                uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
                if (nt == OP_TYPE_AARCH64_FMOV_GP_V &&
                    ((nv >> 30) & 1u) != 0 && ((nv >> 31) & 1u) != 0 &&
                    (unsigned)((nv >> 6) & 63u) == xr) {
                    unsigned dd = (unsigned)(nv & 63u);
                    bool dead = a64_reg_dead_after(ctx, blk, oi + 2, n, (int)xr, has_split, live_out_mask);
                    if (dead) {
                        drop[nd++] = op;
                        if (dd == ds) drop[nd++] = nxt;
                        else MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_VOP,
                                (int64_t)a64_pack((uint8_t)dd, (uint8_t)ds, 0, 0, 8u, false, false, 0));
                        oi++;
                        continue;
                    }
                } else if (nt == OP_TYPE_AARCH64_STR_X) {
                    unsigned srt = (unsigned)(nv & 63u);
                    unsigned srn = (unsigned)((nv >> 6) & 63u);
                    uint32_t off = (uint32_t)(nv >> 32);
                    if (srt == xr && srn != xr && (off & 7u) == 0 && (off >> 3) <= 4095u) {
                        bool dead = a64_reg_dead_after(ctx, blk, oi + 2, n, (int)xr, has_split, live_out_mask);
                        if (dead) {
                            MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_VOP,
                                (int64_t)a64_pack((uint8_t)ds, (uint8_t)srn, 0, 0, 2u, false, false, off));
                            drop[nd++] = op;
                            oi++;
                            continue;
                        }
                    }
                }
            }
        }

        // 3) `ldr xR, [xBase, #off]; fmov dD, xR` (xR dead after) -> `ldr dD, [xBase, #off]`
        if (t == OP_TYPE_AARCH64_LDR_X && nt == OP_TYPE_AARCH64_FMOV_GP_V &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            unsigned lrt = (unsigned)(v & 63u);
            unsigned lrn = (unsigned)((v >> 6) & 63u);
            uint32_t off = (uint32_t)(v >> 32);
            bool post_idx = ((v >> 30) & 1u) != 0 || ((v >> 31) & 1u) != 0;
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            if (!post_idx && ((nv >> 30) & 1u) != 0 && ((nv >> 31) & 1u) != 0 &&
                (unsigned)((nv >> 6) & 63u) == lrt && lrt < 31 &&
                (off & 7u) == 0 && (off >> 3) <= 4095u) {
                unsigned dd = (unsigned)(nv & 63u);
                bool dead = a64_reg_dead_after(ctx, blk, oi + 2, n, (int)lrt, has_split, live_out_mask);
                if (dead) {
                    MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_VOP,
                        (int64_t)a64_pack((uint8_t)dd, (uint8_t)lrn, 0, 0, 1u, false, false, off));
                    drop[nd++] = op;
                    oi++;
                    continue;
                }
            }
        }
        // 4) Redundant masking / truncation chain (`and #0xff/#0xffff`, `uxtw`)
        //    directly feeding `strb/strh wD, [xB, #off]` (or `strb wD, [xB, xI]` / regoff store)
        //    when the intermediate register is dead after the store.
        if ((nt == OP_TYPE_AARCH64_STRB_IMM || nt == OP_TYPE_AARCH64_STRH_IMM ||
             nt == OP_TYPE_AARCH64_STRB_REG ||
             (nt == OP_TYPE_AARCH64_LDST_REGOFF && MLIR_OpHasInlineI64(ctx, nxt) &&
              ((((uint64_t)MLIR_GetOpInlineI64(ctx, nxt) >> 31) & 1u) != 0) &&
              ((((uint64_t)MLIR_GetOpInlineI64(ctx, nxt) >> 24) & 3u) <= 1u))) &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            unsigned srt = (unsigned)(nv & 63u);
            unsigned srn = (unsigned)((nv >> 6) & 63u);
            unsigned srm = (nt == OP_TYPE_AARCH64_STRB_REG || nt == OP_TYPE_AARCH64_LDST_REGOFF)
                           ? (unsigned)((nv >> 12) & 63u) : 63u;
            bool post_idx = (nt != OP_TYPE_AARCH64_STRB_REG && nt != OP_TYPE_AARCH64_LDST_REGOFF) &&
                            (((nv >> 30) & 1u) != 0 || ((nv >> 31) & 1u) != 0);
            unsigned need_w = (nt == OP_TYPE_AARCH64_STRH_IMM ||
                               (nt == OP_TYPE_AARCH64_LDST_REGOFF && (((nv >> 24) & 3u) == 1u))) ? 16u : 8u;
            if (srt < 31 && !post_idx && srn != srt && srm != srt &&
                a64_reg_dead_after(ctx, blk, oi + 2, n, (int)srt, has_split, live_out_mask)) {
                unsigned cur_r = srt;
                size_t k = oi;
                bool any_dropped = false;
                for (int step = 0; step < 4; step++) {
                    MLIR_OpHandle pop = MLIR_GetBlockOp(ctx, blk, k);
                    if (!MLIR_OpHasInlineI64(ctx, pop)) break;
                    MLIR_OpType pt = MLIR_GetOpType(ctx, pop);
                    uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, pop);
                    unsigned prd = (unsigned)(pv & 63u);
                    unsigned prn = (unsigned)((pv >> 6) & 63u);
                    bool ok_strip = false;
                    if (pt == OP_TYPE_AARCH64_AND_IMM && ((pv >> 31) & 1u) == 0 && (pv >> 32) == 0) {
                        unsigned aw = (unsigned)((pv >> 24) & 63u);
                        if (aw >= need_w && prd == cur_r && prn < 31) ok_strip = true;
                    } else if (pt == OP_TYPE_AARCH64_LOGIC_IMM && ((pv >> 31) & 1u) == 0) {
                        unsigned kind = (unsigned)((pv >> 12) & 63u);
                        unsigned sf = (unsigned)((pv >> 30) & 1u);
                        unsigned N  = (unsigned)((pv >> 24) & 1u);
                        unsigned packed = (unsigned)(pv >> 32);
                        unsigned immr = packed & 63u;
                        unsigned imms = (packed >> 6) & 63u;
                        if (kind == 0 && N == sf && immr == 0 && imms + 1u >= need_w &&
                            imms < (sf ? 63u : 31u) && prd == cur_r && prn < 31)
                            ok_strip = true;
                    } else if (pt == OP_TYPE_AARCH64_UXTW && ((pv >> 30) & 3u) == 0) {
                        if (prd == cur_r && prn < 31) ok_strip = true;
                    }
                    if (!ok_strip) break;
                    bool already_dropped = false;
                    for (size_t di = 0; di < nd; di++)
                        if (drop[di] == pop) { already_dropped = true; break; }
                    if (already_dropped) break;
                    if (cur_r != srt &&
                        !a64_reg_dead_after(ctx, blk, oi + 2, n, (int)cur_r, has_split, live_out_mask))
                        break;
                    if (cur_r != srt && (cur_r == srn || cur_r == srm)) break;
                    drop[nd++] = pop;
                    cur_r = prn;
                    any_dropped = true;
                    if (k == 0) break;
                    k--;
                }
                if (any_dropped) {
                    uint64_t new_nv = (nv & ~63ull) | (uint64_t)cur_r;
                    MLIR_RewriteVoidInlineI64(ctx, nxt, nt, (int64_t)new_nv);
                    oi++;
                    continue;
                }
            }
        }
        // 5) `movz rD, #0; str/strb/strh rD, [rB, #off]` (rD dead after) -> `str xzr/wzr, [rB, #off]`
        if (t == OP_TYPE_AARCH64_MOVZ && ((v >> 31) & 1u) == 0 && (v >> 32) == 0 &&
            (nt == OP_TYPE_AARCH64_STR_X || nt == OP_TYPE_AARCH64_STR_W ||
             nt == OP_TYPE_AARCH64_STRH_IMM || nt == OP_TYPE_AARCH64_STRB_IMM) &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            unsigned zrd = (unsigned)(v & 63u);
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            unsigned srt = (unsigned)(nv & 63u);
            unsigned srn = (unsigned)((nv >> 6) & 63u);
            bool post_idx = ((nv >> 30) & 1u) != 0 || ((nv >> 31) & 1u) != 0;
            if (zrd < 31 && srt == zrd && srn != zrd && !post_idx &&
                a64_reg_dead_after(ctx, blk, oi + 2, n, (int)zrd, has_split, live_out_mask)) {
                uint64_t new_nv = (nv & ~63ull) | 31ull;
                MLIR_RewriteVoidInlineI64(ctx, nxt, nt, (int64_t)new_nv);
                drop[nd++] = op;
                oi++;
                continue;
            }
        }
        // 6) `add xD, xB, #imm; ldr/str [xD, #off2]` (xD dead after) -> `[xB, #(imm+off2)]`
        if (t == OP_TYPE_AARCH64_ADD_IMM && ((v >> 30) & 1u) != 0 && ((v >> 31) & 1u) == 0 &&
            (nt == OP_TYPE_AARCH64_LDR_X || nt == OP_TYPE_AARCH64_STR_X ||
             nt == OP_TYPE_AARCH64_LDR_W || nt == OP_TYPE_AARCH64_STR_W ||
             nt == OP_TYPE_AARCH64_LDRH_IMM || nt == OP_TYPE_AARCH64_STRH_IMM ||
             nt == OP_TYPE_AARCH64_LDRB_IMM || nt == OP_TYPE_AARCH64_STRB_IMM) &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            unsigned ard = (unsigned)(v & 63u);
            unsigned arn = (unsigned)((v >> 6) & 63u);
            uint32_t aimm = (uint32_t)(v >> 32);
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            unsigned mrt = (unsigned)(nv & 63u);
            unsigned mrn = (unsigned)((nv >> 6) & 63u);
            uint32_t moff = (uint32_t)(nv >> 32);
            bool is_store = (nt == OP_TYPE_AARCH64_STR_X || nt == OP_TYPE_AARCH64_STR_W ||
                             nt == OP_TYPE_AARCH64_STRH_IMM || nt == OP_TYPE_AARCH64_STRB_IMM);
            bool bad_flags = is_store
                ? (((nv >> 30) & 1u) != 0 || ((nv >> 31) & 1u) != 0)
                : (((nv >> 30) & 1u) != 0); // bit 30 is post_idx on LDR_X/LDR_W; on LDRB_IMM bit 30 is post_idx
            if (nt == OP_TYPE_AARCH64_LDR_X || nt == OP_TYPE_AARCH64_LDR_W)
                bad_flags = ((nv >> 31) & 1u) != 0; // post_idx on LDR_X/W is bit 31
            uint32_t sz = (nt == OP_TYPE_AARCH64_LDR_X || nt == OP_TYPE_AARCH64_STR_X) ? 8u
                        : (nt == OP_TYPE_AARCH64_LDR_W || nt == OP_TYPE_AARCH64_STR_W) ? 4u
                        : (nt == OP_TYPE_AARCH64_LDRH_IMM || nt == OP_TYPE_AARCH64_STRH_IMM) ? 2u : 1u;
            uint32_t tot_off = aimm + moff;
            if (ard < 31 && arn <= 31 && mrn == ard && !bad_flags &&
                (!is_store || mrt != ard) &&
                (tot_off % sz) == 0 && tot_off < 4096u * sz &&
                ((!is_store && mrt == ard) ||
                 a64_reg_dead_after(ctx, blk, oi + 2, n, (int)ard, has_split, live_out_mask))) {
                uint64_t new_nv = (nv & ~(63ull << 6) & 0xFFFFFFFFull) |
                                  ((uint64_t)arn << 6) | ((uint64_t)tot_off << 32);
                MLIR_RewriteVoidInlineI64(ctx, nxt, nt, (int64_t)new_nv);
                drop[nd++] = op;
                oi++;
                continue;
            }
        }
        // 7) Redundant zero-extension / mask directly after unsigned load:
        //    `ldrb wD, ...; and xD/wD, xD/wD, #0xff` (or `ldrh` + `#0xffff`, or `ldrb/ldrh/ldr w` + `uxtw`).
        if ((t == OP_TYPE_AARCH64_LDRB_IMM || t == OP_TYPE_AARCH64_LDRH_IMM ||
             t == OP_TYPE_AARCH64_LDR_W || t == OP_TYPE_AARCH64_LDST_REGOFF) &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            unsigned lrt = (unsigned)(v & 63u);
            unsigned lbits = 0;
            if (t == OP_TYPE_AARCH64_LDST_REGOFF) {
                bool is_st = ((v >> 31) & 1u) != 0;
                uint32_t sz = (uint32_t)(v >> 32);
                if (!is_st && (sz == 1u || sz == 2u || sz == 4u)) lbits = sz * 8u;
            } else {
                bool lsext = (t == OP_TYPE_AARCH64_LDR_W) ? (((v >> 30) & 1u) != 0) : (((v >> 31) & 1u) != 0);
                bool lpost = (t == OP_TYPE_AARCH64_LDR_W) ? (((v >> 31) & 1u) != 0) : (((v >> 30) & 1u) != 0);
                if (!lsext && !lpost)
                    lbits = (t == OP_TYPE_AARCH64_LDRB_IMM) ? 8u :
                            (t == OP_TYPE_AARCH64_LDRH_IMM) ? 16u : 32u;
            }
            if (lbits != 0 && lrt < 31) {
                uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
                unsigned nrd = (unsigned)(nv & 63u);
                unsigned nrn = (unsigned)((nv >> 6) & 63u);
                bool drop_nxt = false;
                if (nrd == lrt && nrn == lrt) {
                    if (nt == OP_TYPE_AARCH64_UXTW && ((nv >> 30) & 3u) == 0) {
                        drop_nxt = true;
                    } else if (lbits <= 16u) {
                        if (nt == OP_TYPE_AARCH64_AND_IMM && ((nv >> 31) & 1u) == 0 && (nv >> 32) == 0) {
                            unsigned aw = (unsigned)((nv >> 24) & 63u);
                            if (aw >= lbits) drop_nxt = true;
                        } else if (nt == OP_TYPE_AARCH64_LOGIC_IMM && ((nv >> 31) & 1u) == 0) {
                            unsigned kind = (unsigned)((nv >> 12) & 63u);
                            unsigned sf = (unsigned)((nv >> 30) & 1u);
                            unsigned N  = (unsigned)((nv >> 24) & 1u);
                            unsigned packed = (unsigned)(nv >> 32);
                            unsigned immr = packed & 63u;
                            unsigned imms = (packed >> 6) & 63u;
                            if (kind == 0 && N == sf && immr == 0 && imms + 1u >= lbits &&
                                imms < (sf ? 63u : 31u))
                                drop_nxt = true;
                        }
                    }
                }
                if (drop_nxt) {
                    drop[nd++] = nxt;
                    oi++;
                    continue;
                }
            }
        }
        // 8) Big-endian 4-byte load fusion (`(p[0]<<24)|(p[1]<<16)|(p[2]<<8)|p[3]`)
        //    -> `ldr wA, [xB, #off]; rev wA, wA` (or `add x10, xB, #off; ldr wA, [x10]; rev wA, wA`).
        if (t == OP_TYPE_AARCH64_LDRB_IMM && oi + 9 < n &&
            (((v >> 30) & 3u) == 0)) {
            unsigned rA = (unsigned)(v & 63u);
            unsigned rB = (unsigned)((v >> 6) & 63u);
            uint32_t off = (uint32_t)(v >> 32);
            if (rA < 31 && rB <= 31 && rA != rB && off <= 4092u) {
                MLIR_OpHandle ops[10];
                bool all_i64 = true;
                for (int k = 0; k < 10; k++) {
                    ops[k] = MLIR_GetBlockOp(ctx, blk, oi + (size_t)k);
                    if (!MLIR_OpHasInlineI64(ctx, ops[k])) { all_i64 = false; break; }
                }
                if (all_i64) {
                    uint64_t vs[10];
                    for (int k = 0; k < 10; k++) vs[k] = (uint64_t)MLIR_GetOpInlineI64(ctx, ops[k]);
                    bool m =
                        MLIR_GetOpType(ctx, ops[1]) == OP_TYPE_AARCH64_LSL_IMM &&
                        (vs[1] & 63u) == rA && ((vs[1] >> 6) & 63u) == rA &&
                        ((vs[1] >> 24) & 63u) == 24u && ((vs[1] >> 30) & 1u) == 0 &&
                        MLIR_GetOpType(ctx, ops[2]) == OP_TYPE_AARCH64_LDRB_IMM &&
                        ((vs[2] >> 30) & 3u) == 0 && ((vs[2] >> 6) & 63u) == rB && (uint32_t)(vs[2] >> 32) == off + 1u &&
                        MLIR_GetOpType(ctx, ops[3]) == OP_TYPE_AARCH64_LSL_IMM &&
                        ((vs[3] >> 24) & 63u) == 16u && ((vs[3] >> 30) & 1u) == 0 &&
                        MLIR_GetOpType(ctx, ops[4]) == OP_TYPE_AARCH64_ORR_REG &&
                        (vs[4] & 63u) == rA && ((vs[4] >> 30) & 1u) == 0 &&
                        MLIR_GetOpType(ctx, ops[5]) == OP_TYPE_AARCH64_LDRB_IMM &&
                        ((vs[5] >> 30) & 3u) == 0 && ((vs[5] >> 6) & 63u) == rB && (uint32_t)(vs[5] >> 32) == off + 2u &&
                        MLIR_GetOpType(ctx, ops[6]) == OP_TYPE_AARCH64_LSL_IMM &&
                        ((vs[6] >> 24) & 63u) == 8u && ((vs[6] >> 30) & 1u) == 0 &&
                        MLIR_GetOpType(ctx, ops[7]) == OP_TYPE_AARCH64_ORR_REG &&
                        (vs[7] & 63u) == rA && ((vs[7] >> 30) & 1u) == 0 &&
                        MLIR_GetOpType(ctx, ops[8]) == OP_TYPE_AARCH64_LDRB_IMM &&
                        ((vs[8] >> 30) & 3u) == 0 && ((vs[8] >> 6) & 63u) == rB && (uint32_t)(vs[8] >> 32) == off + 3u &&
                        MLIR_GetOpType(ctx, ops[9]) == OP_TYPE_AARCH64_ORR_REG &&
                        (vs[9] & 63u) == rA && ((vs[9] >> 30) & 1u) == 0;
                    if (m) {
                        unsigned t1 = (unsigned)(vs[2] & 63u);
                        unsigned t2 = (unsigned)(vs[5] & 63u);
                        unsigned t3 = (unsigned)(vs[8] & 63u);
                        bool tok =
                            t1 < 31 && t1 != rA && t1 != rB &&
                            (vs[3] & 63u) == t1 && ((vs[3] >> 6) & 63u) == t1 &&
                            ((((vs[4] >> 6) & 63u) == rA && ((vs[4] >> 12) & 63u) == t1) ||
                             (((vs[4] >> 6) & 63u) == t1 && ((vs[4] >> 12) & 63u) == rA)) &&
                            t2 < 31 && t2 != rA && t2 != rB &&
                            (vs[6] & 63u) == t2 && ((vs[6] >> 6) & 63u) == t2 &&
                            ((((vs[7] >> 6) & 63u) == rA && ((vs[7] >> 12) & 63u) == t2) ||
                             (((vs[7] >> 6) & 63u) == t2 && ((vs[7] >> 12) & 63u) == rA)) &&
                            t3 < 31 && t3 != rA && t3 != rB &&
                            ((((vs[9] >> 6) & 63u) == rA && ((vs[9] >> 12) & 63u) == t3) ||
                             (((vs[9] >> 6) & 63u) == t3 && ((vs[9] >> 12) & 63u) == rA)) &&
                            a64_reg_dead_after(ctx, blk, oi + 10, n, (int)t1, has_split, live_out_mask) &&
                            a64_reg_dead_after(ctx, blk, oi + 10, n, (int)t2, has_split, live_out_mask) &&
                            a64_reg_dead_after(ctx, blk, oi + 10, n, (int)t3, has_split, live_out_mask);
                        if (tok) {
                            if ((off & 3u) == 0) {
                                MLIR_RewriteVoidInlineI64(ctx, ops[0], OP_TYPE_AARCH64_LDR_W,
                                    a64_pack((uint8_t)rA, (uint8_t)rB, 0, 0, 0, false, false, off));
                                MLIR_RewriteVoidInlineI64(ctx, ops[1], OP_TYPE_AARCH64_UXTW,
                                    a64_pack((uint8_t)rA, (uint8_t)rA, 0, 0, 0, false, true, 0));
                                for (int k = 2; k < 10; k++) drop[nd++] = ops[k];
                                oi += 9;
                                continue;
                            } else if (rB != 10 && rA != 10) {
                                MLIR_RewriteVoidInlineI64(ctx, ops[0], OP_TYPE_AARCH64_ADD_IMM,
                                    a64_pack(10, (uint8_t)rB, 0, 0, 0, true, false, off));
                                MLIR_RewriteVoidInlineI64(ctx, ops[1], OP_TYPE_AARCH64_LDR_W,
                                    a64_pack((uint8_t)rA, 10, 0, 0, 0, false, false, 0));
                                MLIR_RewriteVoidInlineI64(ctx, ops[2], OP_TYPE_AARCH64_UXTW,
                                    a64_pack((uint8_t)rA, (uint8_t)rA, 0, 0, 0, false, true, 0));
                                for (int k = 3; k < 10; k++) drop[nd++] = ops[k];
                                oi += 9;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // 10) Big-endian 2-byte load fusion (`(p[0]<<8)|p[1]`):
        //     `ldrb wA, [xB, #off]; lsl wA, wA, #8; ldrb wT, [xB, #(off+1)]; orr wA, wA, wT`
        //     -> `ldrh wA, [xB, #off]; rev16 wA, wA` (or via x10 for odd offsets).
        if (t == OP_TYPE_AARCH64_LDRB_IMM && oi + 3 < n &&
            (((v >> 30) & 3u) == 0)) {
            unsigned rA = (unsigned)(v & 63u);
            unsigned rB = (unsigned)((v >> 6) & 63u);
            uint32_t off = (uint32_t)(v >> 32);
            if (rA < 31 && rB <= 31 && rA != rB && off <= 4094u) {
                MLIR_OpHandle ops[4];
                bool all_i64 = true;
                for (int k = 0; k < 4; k++) {
                    ops[k] = MLIR_GetBlockOp(ctx, blk, oi + (size_t)k);
                    if (!MLIR_OpHasInlineI64(ctx, ops[k])) { all_i64 = false; break; }
                }
                if (all_i64) {
                    uint64_t vs[4];
                    for (int k = 0; k < 4; k++) vs[k] = (uint64_t)MLIR_GetOpInlineI64(ctx, ops[k]);
                    bool m =
                        MLIR_GetOpType(ctx, ops[1]) == OP_TYPE_AARCH64_LSL_IMM &&
                        (vs[1] & 63u) == rA && ((vs[1] >> 6) & 63u) == rA &&
                        ((vs[1] >> 24) & 63u) == 8u && ((vs[1] >> 30) & 1u) == 0 &&
                        MLIR_GetOpType(ctx, ops[2]) == OP_TYPE_AARCH64_LDRB_IMM &&
                        ((vs[2] >> 30) & 3u) == 0 && ((vs[2] >> 6) & 63u) == rB &&
                        (uint32_t)(vs[2] >> 32) == off + 1u &&
                        MLIR_GetOpType(ctx, ops[3]) == OP_TYPE_AARCH64_ORR_REG &&
                        (vs[3] & 63u) == rA && ((vs[3] >> 30) & 1u) == 0;
                    if (m) {
                        unsigned t1 = (unsigned)(vs[2] & 63u);
                        bool tok =
                            t1 < 31 && t1 != rA && t1 != rB &&
                            ((((vs[3] >> 6) & 63u) == rA && ((vs[3] >> 12) & 63u) == t1) ||
                             (((vs[3] >> 6) & 63u) == t1 && ((vs[3] >> 12) & 63u) == rA)) &&
                            a64_reg_dead_after(ctx, blk, oi + 4, n, (int)t1, has_split, live_out_mask);
                        if (tok) {
                            if ((off & 1u) == 0) {
                                MLIR_RewriteVoidInlineI64(ctx, ops[0], OP_TYPE_AARCH64_LDRH_IMM,
                                    a64_pack((uint8_t)rA, (uint8_t)rB, 0, 0, 0, false, false, off));
                                MLIR_RewriteVoidInlineI64(ctx, ops[1], OP_TYPE_AARCH64_UXTW,
                                    a64_pack((uint8_t)rA, (uint8_t)rA, 0, 0, 0, false, true, 1));
                                drop[nd++] = ops[2];
                                drop[nd++] = ops[3];
                                oi += 3;
                                continue;
                            } else if (rB != 10 && rA != 10) {
                                MLIR_RewriteVoidInlineI64(ctx, ops[0], OP_TYPE_AARCH64_ADD_IMM,
                                    a64_pack(10, (uint8_t)rB, 0, 0, 0, true, false, off));
                                MLIR_RewriteVoidInlineI64(ctx, ops[1], OP_TYPE_AARCH64_LDRH_IMM,
                                    a64_pack((uint8_t)rA, 10, 0, 0, 0, false, false, 0));
                                MLIR_RewriteVoidInlineI64(ctx, ops[2], OP_TYPE_AARCH64_UXTW,
                                    a64_pack((uint8_t)rA, (uint8_t)rA, 0, 0, 0, false, true, 1));
                                drop[nd++] = ops[3];
                                oi += 3;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // 11) Immediate store-to-load forwarding:
        //     `str/strw rV, [rB, #off]; ldr/ldrw rD, [rB, #off]`
        //     -> delete `ldr` if `rD == rV`, else `mov rD, rV`.
        if (((t == OP_TYPE_AARCH64_STR_X && nt == OP_TYPE_AARCH64_LDR_X) ||
             (t == OP_TYPE_AARCH64_STR_W && nt == OP_TYPE_AARCH64_LDR_W)) &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            // Require identical base, offset, and no pre/post-index flag.
            if (((v >> 30) & 3u) == 0 && ((nv >> 30) & 3u) == 0 &&
                ((v >> 6) & 63u) == ((nv >> 6) & 63u) &&
                (uint32_t)(v >> 32) == (uint32_t)(nv >> 32)) {
                unsigned rV = (unsigned)(v & 63u);
                unsigned rD = (unsigned)(nv & 63u);
                bool sf = (t == OP_TYPE_AARCH64_STR_X);
                if (rD < 31 && rV <= 31) {
                    if (sf) {
                        if (rD == rV) {
                            drop[nd++] = nxt;
                            oi++;
                            continue;
                        } else if (rV == 31) {
                            MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_MOVZ,
                                a64_pack((uint8_t)rD, 0, 0, 0, 0, true, false, 0));
                            oi++;
                            continue;
                        } else {
                            MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_MOV_X,
                                a64_pack((uint8_t)rD, (uint8_t)rV, 0, 0, 0, true, false, 0));
                            oi++;
                            continue;
                        }
                    } else {
                        if (rV == 31) {
                            MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_MOVZ,
                                a64_pack((uint8_t)rD, 0, 0, 0, 0, false, false, 0));
                            oi++;
                            continue;
                        } else {
                            MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_UXTW,
                                a64_pack((uint8_t)rD, (uint8_t)rV, 0, 0, 0, false, false, 0));
                            oi++;
                            continue;
                        }
                    }
                }
            }
        }
        // 9) `lsl wD, wS, #16/#24; asr wR, wD, #16/#24` -> `sxth/sxtb wR, wS`
        if (t == OP_TYPE_AARCH64_LSL_IMM && nt == OP_TYPE_AARCH64_ASR_IMM &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            unsigned lrd = (unsigned)(v & 63u);
            unsigned lrn = (unsigned)((v >> 6) & 63u);
            unsigned lsh = (unsigned)((v >> 24) & 63u);
            bool lsf = ((v >> 30) & 1u) != 0;
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            unsigned ard = (unsigned)(nv & 63u);
            unsigned arn = (unsigned)((nv >> 6) & 63u);
            unsigned ash = (unsigned)((nv >> 24) & 63u);
            bool asf = ((nv >> 30) & 1u) != 0;
            if (!lsf && !asf && (lsh == 16u || lsh == 24u) && ash == lsh &&
                lrd < 31 && lrn < 31 && ard < 31 && arn == lrd &&
                (ard == lrd || a64_reg_dead_after(ctx, blk, oi + 2, n, (int)lrd, has_split, live_out_mask))) {
                MLIR_OpType st = (lsh == 16u) ? OP_TYPE_AARCH64_SXTH : OP_TYPE_AARCH64_SXTB;
                MLIR_RewriteVoidInlineI64(ctx, nxt, st,
                    a64_pack((uint8_t)ard, (uint8_t)lrn, 0, 0, 0, false, false, 0));
                drop[nd++] = op;
                oi++;
                continue;
            }
        }
        // 12) `neg rT, rS; csel rD, rT, rS, cond` (or swapped) -> `csneg rD, rS, rS, cond^1 / cond`
        if (t == OP_TYPE_AARCH64_SUB_REG && nt == OP_TYPE_AARCH64_CSEL &&
            MLIR_OpHasInlineI64(ctx, nxt)) {
            unsigned nrd = (unsigned)(v & 63u);
            unsigned nrn = (unsigned)((v >> 6) & 63u);
            unsigned nrm = (unsigned)((v >> 12) & 63u);
            unsigned nlsl = (unsigned)((v >> 24) & 63u);
            bool nsf = ((v >> 30) & 1u) != 0;
            bool nfl = ((v >> 31) & 1u) != 0;
            uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, nxt);
            unsigned crd = (unsigned)(nv & 63u);
            unsigned crn = (unsigned)((nv >> 6) & 63u);
            unsigned crm = (unsigned)((nv >> 12) & 63u);
            unsigned cond = (unsigned)((nv >> 24) & 15u);
            bool csf = ((nv >> 30) & 1u) != 0;
            bool cfl = ((nv >> 31) & 1u) != 0;
            if (nrn == 31u && nlsl == 0u && !nfl && !cfl && nsf == csf &&
                nrd < 31u && nrm < 31u && crd < 31u && nrd != nrm &&
                ((crn == nrd && crm == nrm) || (crn == nrm && crm == nrd)) &&
                (crd == nrd || a64_reg_dead_after(ctx, blk, oi + 2, n, (int)nrd, has_split, live_out_mask))) {
                unsigned new_cond = (crn == nrd) ? (cond ^ 1u) : cond;
                MLIR_RewriteVoidInlineI64(ctx, nxt, OP_TYPE_AARCH64_CSEL,
                    a64_pack((uint8_t)crd, (uint8_t)nrm, (uint8_t)nrm, 0,
                             (uint8_t)new_cond, csf, true, 0));
                drop[nd++] = op;
                oi++;
                continue;
            }
        }
        // 13) Strip redundant narrowing mask/uxtw feeding a narrow store:
        //     `uxtw/and #0xff/#0xffff r, r; [<=2 unrelated ops]; strb/strh r, [...]`
        //     when `r` is dead after the store.
        if ((t == OP_TYPE_AARCH64_UXTW || t == OP_TYPE_AARCH64_AND_IMM ||
             t == OP_TYPE_AARCH64_LOGIC_IMM)) {
            unsigned mrd = (unsigned)(v & 63u);
            unsigned mrn = (unsigned)((v >> 6) & 63u);
            unsigned keep_bits = 0;
            if (t == OP_TYPE_AARCH64_UXTW && ((v >> 30) & 3u) == 0) {
                keep_bits = 32u;
            } else if (t == OP_TYPE_AARCH64_AND_IMM && ((v >> 31) & 1u) == 0 && (v >> 32) == 0) {
                keep_bits = (unsigned)((v >> 24) & 63u);
            } else if (t == OP_TYPE_AARCH64_LOGIC_IMM && ((v >> 31) & 1u) == 0) {
                unsigned kind = (unsigned)((v >> 12) & 63u);
                unsigned sf = (unsigned)((v >> 30) & 1u);
                unsigned N  = (unsigned)((v >> 24) & 1u);
                unsigned packed = (unsigned)(v >> 32);
                unsigned immr = packed & 63u;
                unsigned imms = (packed >> 6) & 63u;
                if (kind == 0 && N == sf && immr == 0 && imms < (sf ? 63u : 31u))
                    keep_bits = imms + 1u;
            }
            if (keep_bits >= 8u && mrd == mrn && mrd < 31u) {
                bool drop_mask = false;
                for (size_t sk = oi + 1; sk < n && sk <= oi + 4; sk++) {
                    MLIR_OpHandle sop = MLIR_GetBlockOp(ctx, blk, sk);
                    MLIR_OpType snt = MLIR_GetOpType(ctx, sop);
                    if (MLIR_OpHasInlineI64(ctx, sop)) {
                        uint64_t nv = (uint64_t)MLIR_GetOpInlineI64(ctx, sop);
                        unsigned st_bits = 0;
                        if (snt == OP_TYPE_AARCH64_STRB_IMM || snt == OP_TYPE_AARCH64_STRB_REG) st_bits = 8u;
                        else if (snt == OP_TYPE_AARCH64_STRH_IMM) st_bits = 16u;
                        else if (snt == OP_TYPE_AARCH64_STR_W || snt == OP_TYPE_AARCH64_STR_W_REG) st_bits = 32u;
                        else if (snt == OP_TYPE_AARCH64_LDST_REGOFF && (((nv >> 31) & 1u) != 0)) {
                            uint32_t sz = (uint32_t)(nv >> 32);
                            if (sz == 1u || sz == 2u || sz == 4u) st_bits = sz * 8u;
                        }
                        if (st_bits != 0) {
                            unsigned srt = (unsigned)(nv & 63u);
                            unsigned srn = (unsigned)((nv >> 6) & 63u);
                            unsigned srm = (unsigned)((nv >> 12) & 63u);
                            bool idx_uses = (srn == mrd) ||
                                ((snt == OP_TYPE_AARCH64_STRB_REG || snt == OP_TYPE_AARCH64_STR_W_REG ||
                                  snt == OP_TYPE_AARCH64_LDST_REGOFF) && srm == mrd);
                            if (keep_bits >= st_bits && srt == mrd && !idx_uses &&
                                a64_reg_dead_after(ctx, blk, sk + 1, n, (int)mrd, has_split, live_out_mask)) {
                                drop_mask = true;
                                break;
                            }
                            if (srt == mrd || idx_uses) break;
                            continue;
                        }
                        // Allow chaining through another redundant mask on the same reg.
                        if ((snt == OP_TYPE_AARCH64_UXTW || snt == OP_TYPE_AARCH64_AND_IMM ||
                             snt == OP_TYPE_AARCH64_LOGIC_IMM) &&
                            (unsigned)(nv & 63u) == mrd && (unsigned)((nv >> 6) & 63u) == mrd) {
                            unsigned sk_bits = 0;
                            if (snt == OP_TYPE_AARCH64_UXTW && ((nv >> 30) & 3u) == 0) sk_bits = 32u;
                            else if (snt == OP_TYPE_AARCH64_AND_IMM && ((nv >> 31) & 1u) == 0 && (nv >> 32) == 0)
                                sk_bits = (unsigned)((nv >> 24) & 63u);
                            else if (snt == OP_TYPE_AARCH64_LOGIC_IMM && ((nv >> 31) & 1u) == 0 &&
                                     ((nv >> 12) & 63u) == 0 && (((nv >> 24) & 1u) == ((nv >> 30) & 1u)) &&
                                     (((uint32_t)(nv >> 32)) & 63u) == 0)
                                sk_bits = ((((uint32_t)(nv >> 32)) >> 6) & 63u) + 1u;
                            if (sk_bits >= 8u && keep_bits >= sk_bits) {
                                drop_mask = true;
                                break;
                            }
                        }
                    }
                    uint32_t srm = 0, swm = 0;
                    a64_op_rw_masks(ctx, sop, &srm, &swm);
                    if ((srm | swm) & (1u << mrd)) break;
                }
                if (drop_mask) {
                    drop[nd++] = op;
                    continue;
                }
            }
        }
    }
    for (size_t k = 0; k < nd; k++) MLIR_EraseOp(ctx, drop[k]);
    free(drop);
    // Intra-block `fmov d, x` redundancy & `fmov x, d; ...; fmov d2, x` round-trip folding.
    n = MLIR_GetBlockNumOps(ctx, blk);
    if (n >= 2) {
        int8_t d_x[32]; // d_x[d] = GP reg whose 64-bit value currently sits in Dd (-1 = none)
        memset(d_x, -1, sizeof(d_x));
        MLIR_OpHandle fdrop[64];
        size_t nfd = 0;
        for (size_t oi = 0; oi < n; oi++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
            MLIR_OpType t = MLIR_GetOpType(ctx, op);
            if (t == OP_TYPE_AARCH64_FMOV_GP_V && MLIR_OpHasInlineI64(ctx, op)) {
                uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                bool is64 = ((v >> 30) & 1u) != 0;
                bool g2v  = ((v >> 31) & 1u) != 0;
                unsigned r0 = (unsigned)(v & 63u);
                unsigned r1 = (unsigned)((v >> 6) & 63u);
                if (is64 && g2v && r0 < 32u && r1 < 31u) {
                    if (d_x[r0] == (int8_t)r1 && nfd < 64) {
                        fdrop[nfd++] = op;
                        continue;
                    }
                    int src_d = -1;
                    for (int d = 0; d < 32; d++) if (d_x[d] == (int8_t)r1) { src_d = d; break; }
                    if (src_d >= 0) {
                        MLIR_RewriteVoidInlineI64(ctx, op, OP_TYPE_AARCH64_VOP,
                            (int64_t)a64_pack((uint8_t)r0, (uint8_t)src_d, 0, 0, 8u, false, false, 0));
                    }
                    d_x[r0] = (int8_t)r1;
                    continue;
                } else if (is64 && !g2v && r0 < 31u && r1 < 32u) {
                    for (int d = 0; d < 32; d++) if (d_x[d] == (int8_t)r0) d_x[d] = -1;
                    d_x[r1] = (int8_t)r0;
                    continue;
                } else {
                    memset(d_x, -1, sizeof(d_x));
                    continue;
                }
            }
            if (t == OP_TYPE_AARCH64_BL || t == OP_TYPE_AARCH64_BLR ||
                t == OP_TYPE_AARCH64_FP_BINOP || t == OP_TYPE_AARCH64_FP_UNOP ||
                t == OP_TYPE_AARCH64_FP_CVT || t == OP_TYPE_AARCH64_VOP) {
                if (t == OP_TYPE_AARCH64_BL || t == OP_TYPE_AARCH64_BLR) {
                    memset(d_x, -1, sizeof(d_x));
                } else {
                    int32_t vrd = -1;
                    if (a64_attr_i(ctx, op, MLIR_KEY_RD, &vrd) && vrd >= 0 && vrd < 32) {
                        if (t == OP_TYPE_AARCH64_FP_CVT) {
                            // f2i writes GP rd; i2f/f2f writes V rd: conservatively clear both.
                            for (int d = 0; d < 32; d++) if (d_x[d] == (int8_t)vrd) d_x[d] = -1;
                            d_x[vrd] = -1;
                        } else {
                            d_x[vrd] = -1;
                        }
                    } else {
                        memset(d_x, -1, sizeof(d_x));
                    }
                }
                continue;
            }
            uint32_t rm = 0, wm = 0;
            a64_op_rw_masks(ctx, op, &rm, &wm);
            if (wm) {
                for (int d = 0; d < 32; d++)
                    if (d_x[d] >= 0 && (wm & (1u << (unsigned)d_x[d]))) d_x[d] = -1;
            }
        }
        for (size_t k = 0; k < nfd; k++) MLIR_EraseOp(ctx, fdrop[k]);
    }
}

static void a64_op_rw_masks(MLIR_Context *ctx, MLIR_OpHandle op,
                            uint32_t *rmask, uint32_t *wmask) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    *rmask = 0; *wmask = 0;
    if (t == OP_TYPE_AARCH64_B || t == OP_TYPE_AARCH64_B_COND || t == OP_TYPE_AARCH64_LABEL ||
        t == OP_TYPE_AARCH64_FP_BINOP || t == OP_TYPE_AARCH64_FP_UNOP || t == OP_TYPE_AARCH64_FCMP)
        return;
    if (t == OP_TYPE_AARCH64_RET) {
        *rmask = (1u << 0) | (1u << 29) | (1u << 30);
        return;
    }
    if (t == OP_TYPE_AARCH64_CBZ || t == OP_TYPE_AARCH64_CBNZ ||
        t == OP_TYPE_AARCH64_TBZ || t == OP_TYPE_AARCH64_TBNZ) {
        int32_t rt = -1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RT, &rt) && rt >= 0 && rt < 31) *rmask = 1u << (unsigned)rt;
        return;
    }
    if (t == OP_TYPE_AARCH64_JTAB) {
        int32_t rn = -1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn >= 0 && rn < 31) *rmask = 1u << (unsigned)rn;
        *wmask = (1u << 16) | (1u << 17);
        return;
    }
    if (t == OP_TYPE_AARCH64_BL) {
        MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SF);
        if (sfa && MLIR_GetAttributeBool(ctx, sfa)) {
            int32_t na = -1;
            if (a64_attr_i(ctx, op, MLIR_KEY_IMM12, &na) && na >= 0 && na <= 8) {
                *rmask = ((na == 0) ? 0u : ((1u << (unsigned)na) - 1u)) | (1u << 29) | (1u << 30);
            } else {
                *rmask = 0x1ffu | (1u << 29) | (1u << 30);
            }
            return;
        }
        *rmask = 0x1ffu;
        *wmask = 0x3ffffu;
        return;
    }
    if (t == OP_TYPE_AARCH64_BLR) {
        int32_t rn = -1;
        bool is_tail = MLIR_OpHasInlineI64(ctx, op) &&
                       ((((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 30) & 1u) != 0);
        if (is_tail) {
            uint32_t na = (uint32_t)((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 32);
            *rmask = (na <= 8u ? (na == 0u ? 0u : ((1u << na) - 1u)) : 0x1ffu) |
                     (1u << 29) | (1u << 30);
            if (a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn >= 0 && rn < 31) *rmask |= 1u << (unsigned)rn;
            return;
        }
        *rmask = 0x1ffu;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn >= 0 && rn < 31) *rmask |= 1u << (unsigned)rn;
        *wmask = 0x3ffffu;
        return;
    }
    if (t == OP_TYPE_AARCH64_ADRP_DATA) {
        int32_t rd = -1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &rd) && rd >= 0 && rd < 31) *wmask = 1u << (unsigned)rd;
        return;
    }
    if (t == OP_TYPE_AARCH64_ADD_DATA_LO) {
        int32_t rd = -1, rn = -1;
        if (a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn >= 0 && rn < 31) *rmask = 1u << (unsigned)rn;
        if (a64_attr_i(ctx, op, MLIR_KEY_RD, &rd) && rd >= 0 && rd < 31) *wmask = 1u << (unsigned)rd;
        return;
    }
    if (t == OP_TYPE_AARCH64_FP_CVT) {
        MLIR_AttributeHandle ka = MLIR_GetOpAttr(ctx, op, MLIR_KEY_KIND);
        if (ka) {
            string ks = MLIR_GetAttributeString(ctx, ka);
            if (ks.size == 3 && memcmp(ks.str, "i2f", 3) == 0) {
                int32_t rn = -1;
                if (a64_attr_i(ctx, op, MLIR_KEY_RN, &rn) && rn >= 0 && rn < 31) *rmask = 1u << (unsigned)rn;
            } else if (ks.size == 3 && memcmp(ks.str, "f2i", 3) == 0) {
                int32_t rd = -1;
                if (a64_attr_i(ctx, op, MLIR_KEY_RD, &rd) && rd >= 0 && rd < 31) *wmask = 1u << (unsigned)rd;
            }
        }
        return;
    }
    if (t == OP_TYPE_AARCH64_PROLOGUE || t == OP_TYPE_AARCH64_EPILOGUE) {
        return;
    }
    if (!MLIR_OpHasInlineI64(ctx, op)) {
        *rmask = 0x7fffffffu;
        return;
    }
    uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
    unsigned r0 = (unsigned)(v & 63u);
    unsigned r1 = (unsigned)((v >> 6) & 63u);
    unsigned r2 = (unsigned)((v >> 12) & 63u);
    unsigned r3 = (unsigned)((v >> 18) & 63u);
    switch (t) {
    case OP_TYPE_AARCH64_MOVZ: case OP_TYPE_AARCH64_ADRP_DATA: case OP_TYPE_AARCH64_CSET:
        if (r0 < 31) *wmask = 1u << r0;
        break;
    case OP_TYPE_AARCH64_MOVK:
        if (r0 < 31) { *rmask = 1u << r0; *wmask = 1u << r0; }
        break;
    case OP_TYPE_AARCH64_ADD_IMM: case OP_TYPE_AARCH64_SUB_IMM:
    case OP_TYPE_AARCH64_AND_IMM: case OP_TYPE_AARCH64_LOGIC_IMM:
    case OP_TYPE_AARCH64_LSL_IMM: case OP_TYPE_AARCH64_LSR_IMM: case OP_TYPE_AARCH64_ASR_IMM:
    case OP_TYPE_AARCH64_SXTW: case OP_TYPE_AARCH64_SXTB: case OP_TYPE_AARCH64_SXTH:
    case OP_TYPE_AARCH64_UXTW: case OP_TYPE_AARCH64_ADD_DATA_LO: case OP_TYPE_AARCH64_MOV_X:
        if (r1 < 31) *rmask = 1u << r1;
        if (r0 < 31) *wmask = 1u << r0;
        break;
    case OP_TYPE_AARCH64_CMP_IMM:
        if (r1 < 31) *rmask = 1u << r1;
        break;
    case OP_TYPE_AARCH64_CMP_REG:
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        break;
    case OP_TYPE_AARCH64_ADD_REG: case OP_TYPE_AARCH64_SUB_REG:
    case OP_TYPE_AARCH64_MUL: case OP_TYPE_AARCH64_SMULH: case OP_TYPE_AARCH64_UMULH:
    case OP_TYPE_AARCH64_SDIV: case OP_TYPE_AARCH64_UDIV:
    case OP_TYPE_AARCH64_AND_REG: case OP_TYPE_AARCH64_ORR_REG: case OP_TYPE_AARCH64_EOR_REG:
    case OP_TYPE_AARCH64_LSL_REG: case OP_TYPE_AARCH64_LSR_REG: case OP_TYPE_AARCH64_ASR_REG:
    case OP_TYPE_AARCH64_CSEL:
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        if (r0 < 31) *wmask = 1u << r0;
        break;
    case OP_TYPE_AARCH64_MSUB:
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        if (r3 < 31) *rmask |= 1u << r3;
        if (r0 < 31) *wmask = 1u << r0;
        break;
    case OP_TYPE_AARCH64_LDR_W: case OP_TYPE_AARCH64_LDR_X:
    case OP_TYPE_AARCH64_LDRB_IMM: case OP_TYPE_AARCH64_LDRH_IMM:
        if (r1 < 31) *rmask = 1u << r1;
        if (r0 < 31) *wmask = 1u << r0;
        break;
    case OP_TYPE_AARCH64_LDR_W_REG: case OP_TYPE_AARCH64_LDR_X_REG: case OP_TYPE_AARCH64_LDRB_REG:
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        if (r0 < 31) *wmask = 1u << r0;
        break;
    case OP_TYPE_AARCH64_LDP_X:
        if (r1 < 31) *rmask = 1u << r1;
        if (r0 < 31) *wmask |= 1u << r0;
        if (r2 < 31) *wmask |= 1u << r2;
        break;
    case OP_TYPE_AARCH64_STR_W: case OP_TYPE_AARCH64_STR_X:
    case OP_TYPE_AARCH64_STRB_IMM: case OP_TYPE_AARCH64_STRH_IMM:
        if (r0 < 31) *rmask |= 1u << r0;
        if (r1 < 31) *rmask |= 1u << r1;
        break;
    case OP_TYPE_AARCH64_STR_W_REG: case OP_TYPE_AARCH64_STR_X_REG: case OP_TYPE_AARCH64_STRB_REG:
        if (r0 < 31) *rmask |= 1u << r0;
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        break;
    case OP_TYPE_AARCH64_STP_X:
        if (r0 < 31) *rmask |= 1u << r0;
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        break;
    case OP_TYPE_AARCH64_LDST_REGOFF:
        if (r1 < 31) *rmask |= 1u << r1;
        if (r2 < 31) *rmask |= 1u << r2;
        if ((v >> 31) & 1u) { if (r0 < 31) *rmask |= 1u << r0; }
        else                { if (r0 < 31) *wmask = 1u << r0; }
        break;
    case OP_TYPE_AARCH64_FMOV_GP_V: case OP_TYPE_AARCH64_FP_CVT:
        if ((v >> 31) & 1u) { if (r1 < 31) *rmask = 1u << r1; }
        else                { if (r0 < 31) *wmask = 1u << r0; }
        break;
    case OP_TYPE_AARCH64_STR_X_PRE:
        if (r0 < 31) *rmask |= 1u << r0;
        if (r1 < 31) { *rmask |= 1u << r1; *wmask |= 1u << r1; }
        break;
    case OP_TYPE_AARCH64_LDR_X_POST:
        if (r1 < 31) { *rmask |= 1u << r1; *wmask |= 1u << r1; }
        if (r0 < 31) *wmask |= 1u << r0;
        break;
    case OP_TYPE_AARCH64_VOP: {
        unsigned kind = (unsigned)((v >> 24) & 63u);
        if (kind == 1u || kind == 2u || kind == 3u || kind == 11u) {
            if (r1 < 31) *rmask = 1u << r1;
        } else if (kind == 10u) {
            if (r1 < 31) *rmask = 1u << r1;
            if (r0 < 31) *wmask = 1u << r0;
        }
        break;
    }
    default:
        *rmask = 0x7fffffffu;
        break;
    }
}

static int a64_local_zero_state(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                size_t end_idx, unsigned reg, bool sf,
                                int *live_in_reg, int depth) {
    *live_in_reg = -1;
    unsigned cur_r = reg;
    for (size_t i = end_idx; i > 0; ) {
        i--;
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
        MLIR_OpType ot_pre = MLIR_GetOpType(ctx, op);
        if (ot_pre == OP_TYPE_AARCH64_CBZ || ot_pre == OP_TYPE_AARCH64_CBNZ) {
            int32_t prt = -1;
            if (a64_attr_i(ctx, op, MLIR_KEY_RT, &prt) && prt == (int32_t)cur_r) {
                MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SF);
                bool psf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                if (ot_pre == OP_TYPE_AARCH64_CBNZ && (psf || !sf)) return 1; // cbnz not taken => cur_r == 0
                if (ot_pre == OP_TYPE_AARCH64_CBZ && (!psf || sf)) return 2;  // cbz not taken => cur_r != 0
            }
            continue;
        }
        if (ot_pre == OP_TYPE_AARCH64_CMP_IMM && MLIR_OpHasInlineI64(ctx, op) && i + 1 < end_idx) {
            uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
            unsigned crn = (unsigned)((cv >> 6) & 63u);
            uint32_t cimm = (uint32_t)(cv >> 32);
            if (cimm == 0u && crn == cur_r) {
                MLIR_OpHandle nx = MLIR_GetBlockOp(ctx, blk, i + 1);
                int32_t cond = -1;
                if (MLIR_GetOpType(ctx, nx) == OP_TYPE_AARCH64_B_COND &&
                    a64_attr_i(ctx, nx, MLIR_KEY_COND, &cond)) {
                    bool psf = ((cv >> 30) & 1u) != 0;
                    if (cond == 1 && (psf || !sf)) return 1; // b.ne not taken => cur_r == 0
                    if (cond == 0 && (!psf || sf)) return 2; // b.eq not taken => cur_r != 0
                }
            }
            continue;
        }
        uint32_t rm = 0, wm = 0;
        a64_op_rw_masks(ctx, op, &rm, &wm);
        if ((wm & (1u << cur_r)) == 0) continue;
        if (!MLIR_OpHasInlineI64(ctx, op)) return 0;
        MLIR_OpType ot = MLIR_GetOpType(ctx, op);
        uint64_t v = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
        unsigned rd = (unsigned)(v & 63u);
        if (rd != cur_r) return 0;
        if (ot == OP_TYPE_AARCH64_ORR_REG && ((v >> 6) & 63u) == 31u && ((v >> 30) & 1u) != 0) {
            unsigned src = (unsigned)((v >> 12) & 63u);
            if (src == 31u) return 1;
            if (src < 31u) { cur_r = src; continue; }
            return 0;
        }
        if (ot == OP_TYPE_AARCH64_MOV_X) {
            unsigned src = (unsigned)((v >> 6) & 63u);
            if (src == 31u) return 1;
            if (src < 31u) { cur_r = src; continue; }
            return 0;
        }
        if (ot == OP_TYPE_AARCH64_UXTW && ((v >> 30) & 3u) == 0 && !sf) {
            unsigned src = (unsigned)((v >> 6) & 63u);
            if (src == 31u) return 1;
            if (src < 31u) { cur_r = src; continue; }
            return 0;
        }
        if (ot == OP_TYPE_AARCH64_MOVZ) {
            bool fl = ((v >> 31) & 1u) != 0;
            uint32_t imm16 = (uint32_t)(v >> 32) & 0xffffu;
            unsigned hw = (unsigned)((v >> 24) & 3u);
            if (fl) return 2;
            if (imm16 == 0) return 1;
            if (!sf && hw >= 2) return 1;
            return 2;
        }
        if (ot == OP_TYPE_AARCH64_CSEL && ((v >> 31) & 1u) == 0 && depth < 1) {
            unsigned rn = (unsigned)((v >> 6) & 63u);
            unsigned rm_r = (unsigned)((v >> 12) & 63u);
            bool csf = ((v >> 30) & 1u) != 0;
            if (csf == sf && rn < 31u && rm_r < 31u) {
                int d1 = -1, d2 = -1;
                int s1 = a64_local_zero_state(ctx, blk, i, rn, sf, &d1, depth + 1);
                int s2 = a64_local_zero_state(ctx, blk, i, rm_r, sf, &d2, depth + 1);
                if (s1 != 0 && s1 == s2) return s1;
            }
            return 0;
        }
        // If `subs/adds cur_r, ...` is immediately followed by `b.ne`/`b.eq` inside the
        // block, falling past that branch to `end_idx` proves `cur_r == 0` (or `!= 0`).
        if ((ot == OP_TYPE_AARCH64_SUB_REG || ot == OP_TYPE_AARCH64_SUB_IMM ||
             ot == OP_TYPE_AARCH64_ADD_IMM || ot == OP_TYPE_AARCH64_AND_REG) &&
            (((v >> 31) & 1u) != 0) && i + 1 < end_idx) {
            MLIR_OpHandle nx = MLIR_GetBlockOp(ctx, blk, i + 1);
            if (MLIR_GetOpType(ctx, nx) == OP_TYPE_AARCH64_B_COND) {
                int32_t cond = -1;
                bool psf = (((v >> 30) & 1u) != 0);
                if (a64_attr_i(ctx, nx, MLIR_KEY_COND, &cond)) {
                    if (cond == 1 && (psf || !sf)) return 1; // b.ne not taken => cur_r == 0
                    if (cond == 0 && (!psf || sf)) return 2; // b.eq not taken => cur_r != 0
                }
            }
        }
        return 0;
    }
    *live_in_reg = (int)cur_r;
    return 0;
}

static bool a64_block_falls_through(MLIR_Context *ctx, MLIR_BlockHandle blk) {
    size_t no = MLIR_GetBlockNumOps(ctx, blk);
    if (no == 0) return true;
    MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blk, no - 1);
    MLIR_OpType lt = MLIR_GetOpType(ctx, last);
    if (lt == OP_TYPE_AARCH64_B || lt == OP_TYPE_AARCH64_RET ||
        lt == OP_TYPE_AARCH64_JTAB || lt == OP_TYPE_AARCH64_BRK)
        return false;
    if (lt == OP_TYPE_AARCH64_BL) {
        MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, last, MLIR_KEY_SF);
        if (sfa && MLIR_GetAttributeBool(ctx, sfa)) return false;
    }
    if (lt == OP_TYPE_AARCH64_BLR && MLIR_OpHasInlineI64(ctx, last) &&
        ((((uint64_t)MLIR_GetOpInlineI64(ctx, last) >> 30) & 1u) != 0))
        return false;
    return true;
}

static int a64_edge_zero_state(MLIR_Context *ctx, MLIR_RegionHandle reg,
                               size_t p_idx, MLIR_BlockHandle tgt_blk,
                               unsigned r, bool sf,
                               const uint32_t *pc, const size_t *preds, int hops) {
    MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, reg, p_idx);
    size_t pno = MLIR_GetBlockNumOps(ctx, pbk);
    size_t nb_reg = MLIR_GetRegionNumBlocks(ctx, reg);
    bool implicit_ft = (p_idx + 1 < nb_reg &&
                        MLIR_GetRegionBlock(ctx, reg, p_idx + 1) == tgt_blk &&
                        a64_block_falls_through(ctx, pbk));
    if (pno >= 2 || (implicit_ft && pno >= 1)) {
        MLIR_OpHandle p_last = MLIR_GetBlockOp(ctx, pbk, pno - 1);
        bool explicit_b = (pno >= 2 && MLIR_GetOpType(ctx, p_last) == OP_TYPE_AARCH64_B &&
                           MLIR_GetOpNumSuccessors(ctx, p_last) == 1);
        MLIR_OpHandle p_cond = explicit_b ? MLIR_GetBlockOp(ctx, pbk, pno - 2) : p_last;
        size_t p_cond_idx = explicit_b ? (pno - 2) : (pno - 1);
        MLIR_BlockHandle fb = explicit_b ? MLIR_GetOpSuccessor(ctx, p_last, 0)
                                         : (implicit_ft ? tgt_blk : MLIR_INVALID_HANDLE);
        MLIR_OpType pct = MLIR_GetOpType(ctx, p_cond);
        if (fb != MLIR_INVALID_HANDLE &&
            (pct == OP_TYPE_AARCH64_CBZ || pct == OP_TYPE_AARCH64_CBNZ) &&
            MLIR_GetOpNumSuccessors(ctx, p_cond) == 1) {
            MLIR_BlockHandle tb = MLIR_GetOpSuccessor(ctx, p_cond, 0);
            int32_t prt = -1;
            if (tb != fb && a64_attr_i(ctx, p_cond, MLIR_KEY_RT, &prt) &&
                prt == (int32_t)r) {
                MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, p_cond, MLIR_KEY_SF);
                bool psf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                if (pct == OP_TYPE_AARCH64_CBZ) {
                    if (tb == tgt_blk && (psf || !sf)) return 1;
                    if (fb == tgt_blk && (!psf || sf)) return 2;
                } else {
                    if (tb == tgt_blk && (!psf || sf)) return 2;
                    if (fb == tgt_blk && (psf || !sf)) return 1;
                }
            }
        } else if (fb != MLIR_INVALID_HANDLE &&
                   pct == OP_TYPE_AARCH64_B_COND &&
                   MLIR_GetOpNumSuccessors(ctx, p_cond) == 1 &&
                   p_cond_idx >= 1) {
            int32_t cond = -1;
            if (a64_attr_i(ctx, p_cond, MLIR_KEY_COND, &cond) && (cond == 0 || cond == 1)) {
                MLIR_BlockHandle tb = MLIR_GetOpSuccessor(ctx, p_cond, 0);
                MLIR_OpHandle p_flag = MLIR_GetBlockOp(ctx, pbk, p_cond_idx - 1);
                MLIR_OpType pft = MLIR_GetOpType(ctx, p_flag);
                if (tb != fb && MLIR_OpHasInlineI64(ctx, p_flag)) {
                    uint64_t fv = (uint64_t)MLIR_GetOpInlineI64(ctx, p_flag);
                    int32_t prd = -1;
                    bool psf = ((fv >> 30) & 1u) != 0;
                    if (pft == OP_TYPE_AARCH64_CMP_IMM && (uint32_t)(fv >> 32) == 0u) {
                        prd = (int32_t)((fv >> 6) & 63u);
                    } else if ((pft == OP_TYPE_AARCH64_SUB_REG || pft == OP_TYPE_AARCH64_SUB_IMM ||
                                pft == OP_TYPE_AARCH64_ADD_IMM || pft == OP_TYPE_AARCH64_AND_REG) &&
                               (((fv >> 31) & 1u) != 0)) {
                        prd = (int32_t)(fv & 63u);
                    }
                    if (prd == (int32_t)r) {
                        bool eq_to_tgt = (cond == 0 && tb == tgt_blk) || (cond == 1 && fb == tgt_blk);
                        bool ne_to_tgt = (cond == 1 && tb == tgt_blk) || (cond == 0 && fb == tgt_blk);
                        if (eq_to_tgt && (psf || !sf)) return 1;
                        if (ne_to_tgt && (!psf || sf)) return 2;
                    }
                }
            }
        }
    }
    // Also check mid-block early-exit branches `cbnz/cbz r, tgt_blk` or
    // `subs r, ...; b.ne/b.eq tgt_blk` (e.g. a rotated inner loop exiting directly).
    size_t first_to_tgt = pno;
    if (pno >= 2) {
        size_t n_to_tgt = 0;
        int mid_st = 0;
        for (size_t k = 0; k < pno; k++) {
            MLIR_OpHandle kop = MLIR_GetBlockOp(ctx, pbk, k);
            if (MLIR_GetOpNumSuccessors(ctx, kop) == 1 &&
                MLIR_GetOpSuccessor(ctx, kop, 0) == tgt_blk) {
                if (first_to_tgt == pno) first_to_tgt = k;
                n_to_tgt++;
                int cst = 0;
                MLIR_OpType kt = MLIR_GetOpType(ctx, kop);
                if (kt == OP_TYPE_AARCH64_CBZ || kt == OP_TYPE_AARCH64_CBNZ) {
                    int32_t prt = -1;
                    if (a64_attr_i(ctx, kop, MLIR_KEY_RT, &prt) && prt == (int32_t)r) {
                        MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, kop, MLIR_KEY_SF);
                        bool psf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                        if (kt == OP_TYPE_AARCH64_CBZ && (psf || !sf)) cst = 1;
                        if (kt == OP_TYPE_AARCH64_CBNZ && (!psf || sf)) cst = 2;
                    }
                } else if (k > 0 && kt == OP_TYPE_AARCH64_B_COND) {
                    int32_t cond = -1;
                    MLIR_OpHandle p_flag = MLIR_GetBlockOp(ctx, pbk, k - 1);
                    MLIR_OpType pft = MLIR_GetOpType(ctx, p_flag);
                    if (a64_attr_i(ctx, kop, MLIR_KEY_COND, &cond) && (cond == 0 || cond == 1) &&
                        MLIR_OpHasInlineI64(ctx, p_flag)) {
                        uint64_t fv = (uint64_t)MLIR_GetOpInlineI64(ctx, p_flag);
                        int32_t prd = -1;
                        bool psf = ((fv >> 30) & 1u) != 0;
                        if (pft == OP_TYPE_AARCH64_CMP_IMM && (uint32_t)(fv >> 32) == 0u) {
                            prd = (int32_t)((fv >> 6) & 63u);
                        } else if ((pft == OP_TYPE_AARCH64_SUB_REG || pft == OP_TYPE_AARCH64_SUB_IMM ||
                                    pft == OP_TYPE_AARCH64_ADD_IMM) &&
                                   (((fv >> 31) & 1u) != 0)) {
                            prd = (int32_t)(fv & 63u);
                        }
                        if (prd == (int32_t)r) {
                            if (cond == 0 && (psf || !sf)) cst = 1;
                            if (cond == 1 && (!psf || sf)) cst = 2;
                        }
                    }
                }
                if (cst == 0) { mid_st = 0; break; }
                if (mid_st == 0) mid_st = cst;
                else if (mid_st != cst) { mid_st = 0; break; }
            }
        }
        if (n_to_tgt > 0 && mid_st != 0) return mid_st;
    }
    int li_r = -1;
    int st = a64_local_zero_state(ctx, pbk, first_to_tgt, r, sf, &li_r, 0);
    if (st != 0) return st;
    if (li_r >= 0 && hops < 3 && pc[p_idx] >= 1 && pc[p_idx] <= 4) {
        int all_st = 0;
        for (uint32_t pi = 0; pi < pc[p_idx]; pi++) {
            size_t pp = preds[p_idx * 4 + pi];
            if (pp == p_idx) { all_st = 0; break; }
            int pst = a64_edge_zero_state(ctx, reg, pp, pbk,
                                          (unsigned)li_r, sf, pc, preds, hops + 1);
            if (pst == 0) { all_st = 0; break; }
            if (all_st == 0) all_st = pst;
            else if (all_st != pst) { all_st = 0; break; }
        }
        if (all_st != 0) return all_st;
    }
    return 0;
}

static void peephole_region(MLIR_Context *ctx, MLIR_RegionHandle reg,
                            uint32_t slot_bytes, bool has_split) {
    if (g_a64_opt_level < 1 || getenv("TINYC_NO_PEEPHOLE")) return;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    // 0) Bypass 1-op unconditional `b X` trampoline blocks across all branches and
    //    jump tables (eliminates double-branch hops in large VMs like luaV_execute
    //    and sqlite3VdbeExec and enables cross-block peepholes to see direct preds),
    //    then erase now-unreachable 1-op trampoline blocks so layout stays dense.
    if (nb >= 2 && nb <= 512) {
        bool any_bypassed = false;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, blk);
            for (size_t oi = 0; oi < no; oi++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t si = 0; si < ns; si++) {
                    MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, op, si);
                    MLIR_BlockHandle cur = tgt;
                    for (int hop = 0; hop < 8; hop++) {
                        if (MLIR_GetBlockNumOps(ctx, cur) != 1) break;
                        MLIR_OpHandle to = MLIR_GetBlockOp(ctx, cur, 0);
                        if (MLIR_GetOpType(ctx, to) != OP_TYPE_AARCH64_B ||
                            MLIR_GetOpNumSuccessors(ctx, to) != 1) break;
                        MLIR_BlockHandle nxt = MLIR_GetOpSuccessor(ctx, to, 0);
                        if (nxt == cur || nxt == tgt) break;
                        cur = nxt;
                    }
                    if (cur != tgt) {
                        MLIR_SetOpSuccessor(ctx, op, si, cur);
                        any_bypassed = true;
                    }
                }
            }
        }
        // 0b) Replace unconditional `b R` where `R` is a 1-op `ret` block with `ret` directly.
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, blk);
            if (no == 0) continue;
            MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blk, no - 1);
            if (MLIR_GetOpType(ctx, last) == OP_TYPE_AARCH64_B &&
                MLIR_GetOpNumSuccessors(ctx, last) == 1) {
                MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, last, 0);
                if (tgt != blk && MLIR_GetBlockNumOps(ctx, tgt) == 1 &&
                    MLIR_GetOpType(ctx, MLIR_GetBlockOp(ctx, tgt, 0)) == OP_TYPE_AARCH64_RET) {
                    MLIR_EraseOp(ctx, last);
                    emit_ret(ctx, blk);
                    any_bypassed = true;
                }
            }
        }
        // 0c) Erase unreachable blocks via BFS from entry block 0 (preserving any block
        //     that owns a jump table `jspan >= 2` referenced by shared clones).
        {
            size_t hcap = 16;
            while (hcap < nb * 2u) hcap *= 2u;
            size_t hmask = hcap - 1u;
            uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
            size_t    *hv = (size_t    *)malloc(hcap * sizeof(size_t));
            uint8_t   *reach = (uint8_t *)calloc(nb, 1);
            size_t    *q = (size_t *)malloc(nb * sizeof(size_t));
            if (hk && hv && reach && q) {
                for (size_t b = 0; b < nb; b++) {
                    uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
                    size_t s = (k * 1099511628211ull) & hmask;
                    while (hk[s]) s = (s + 1u) & hmask;
                    hk[s] = k; hv[s] = b;
                }
                size_t qh = 0, qt = 0;
                reach[0] = 1; q[qt++] = 0;
                while (qh < qt) {
                    size_t b = q[qh++];
                    MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
                    size_t no = MLIR_GetBlockNumOps(ctx, blk);
                    for (size_t oi = 0; oi < no; oi++) {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
                        size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                        for (size_t si = 0; si < ns; si++) {
                            uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, si);
                            size_t s = (sk * 1099511628211ull) & hmask;
                            while (hk[s]) {
                                if (hk[s] == sk) {
                                    if (!reach[hv[s]]) { reach[hv[s]] = 1; q[qt++] = hv[s]; }
                                    break;
                                }
                                s = (s + 1u) & hmask;
                            }
                        }
                    }
                    if (b + 1 < nb && a64_block_falls_through(ctx, blk) && !reach[b + 1]) {
                        reach[b + 1] = 1; q[qt++] = b + 1;
                    }
                }
                for (size_t b = 1; b < nb; b++) {
                    if (reach[b]) continue;
                    MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
                    bool has_jtab_owner = false;
                    size_t no = MLIR_GetBlockNumOps(ctx, blk);
                    for (size_t oi = 0; oi < no; oi++) {
                        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, oi);
                        int32_t jsp = 0;
                        if (MLIR_GetOpType(ctx, op) == OP_TYPE_AARCH64_JTAB &&
                            a64_attr_i(ctx, op, MLIR_KEY_IMM12, &jsp) && jsp >= 2) {
                            has_jtab_owner = true; break;
                        }
                    }
                    if (!has_jtab_owner) {
                        for (size_t oi = no; oi > 0; ) {
                            oi--;
                            MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blk, oi));
                        }
                    } else {
                        reach[b] = 1;
                    }
                }
                for (size_t b = nb; b > 1; ) {
                    b--;
                    if (!reach[b]) MLIR_EraseBlock(ctx, MLIR_GetRegionBlock(ctx, reg, b));
                }
                nb = MLIR_GetRegionNumBlocks(ctx, reg);
            }
            free(q); free(reach); free(hv); free(hk);
        }
        (void)any_bypassed;
    }
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        peephole_logic(ctx, blk);
        peephole_block(ctx, blk, slot_bytes);
    }
    // Compute exact 32-bit GP register live_out[b] for cross-block dead-reg peepholes.
    uint32_t *live_out = (uint32_t *)malloc((nb ? nb : 1) * sizeof(uint32_t));
    if (nb > 0 && nb <= 8192) {
        uint32_t *use_b = (uint32_t *)calloc(nb, sizeof(uint32_t));
        uint32_t *def_b = (uint32_t *)calloc(nb, sizeof(uint32_t));
        uint32_t *live_in = (uint32_t *)calloc(nb, sizeof(uint32_t));
        memset(live_out, 0, nb * sizeof(uint32_t));
        size_t hcap = 16;
        while (hcap < nb * 2u) hcap *= 2u;
        size_t hmask = hcap - 1u;
        uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
        int32_t *hv = (int32_t *)malloc(hcap * sizeof(int32_t));
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
            uintptr_t k = (uintptr_t)blk;
            size_t s = (k * 1099511628211ull) & hmask;
            while (hk[s]) s = (s + 1u) & hmask;
            hk[s] = k; hv[s] = (int32_t)b;
            size_t no = MLIR_GetBlockNumOps(ctx, blk);
            uint32_t u = 0, d = 0;
            for (size_t i = 0; i < no; i++) {
                uint32_t rm = 0, wm = 0;
                a64_op_rw_masks(ctx, MLIR_GetBlockOp(ctx, blk, i), &rm, &wm);
                u |= rm & ~d;
                d |= wm;
            }
            use_b[b] = u;
            def_b[b] = d;
            live_in[b] = u;
        }
        bool changed = true;
        for (int iter = 0; iter < 256 && changed; iter++) {
            changed = false;
            for (size_t b = nb; b > 0; ) {
                b--;
                MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, blk);
                uint32_t lo = 0;
                for (size_t i = 0; i < no; i++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    bool shared_jtab = (ns == 1 && MLIR_GetOpType(ctx, op) == OP_TYPE_AARCH64_JTAB);
                    for (size_t si = 0; si < ns; si++) {
                        uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, si);
                        size_t hs = (sk * 1099511628211ull) & hmask;
                        while (hk[hs]) {
                            if (hk[hs] == sk) {
                                lo |= shared_jtab ? live_out[hv[hs]] : live_in[hv[hs]];
                                break;
                            }
                            hs = (hs + 1u) & hmask;
                        }
                    }
                }
                if (b + 1 < nb && a64_block_falls_through(ctx, blk))
                    lo |= live_in[b + 1];
                uint32_t li = use_b[b] | (lo & ~def_b[b]);
                if (lo != live_out[b] || li != live_in[b]) {
                    live_out[b] = lo;
                    live_in[b] = li;
                    changed = true;
                }
            }
        }
        if (changed) {
            for (size_t b = 0; b < nb; b++) live_out[b] = 0x7fffffffu;
        } else {
            // 1) Hoist single-mov loop-backedge trampoline:
            //      B:    ...; cbz/cbnz rT, exit; [b nbk]
            //      nbk:  mov rD, rS; b hdr
            //    When rD != rT and rD is dead on entry to `exit`, rewrite B to:
            //      B:    ...; mov rD, rS; cbnz/cbz rT, hdr; b exit
            // 2) Fold `mov rA, #c1; mov rB, #c2; csel rD, rA, rB, cc; tbnz/tbz rD, #bit, t1; [b t2]`
            //    into `b.cc / b.!cc t1; [b t2]` when rD is dead on both successors and bit(c1) != bit(c2).
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t bno = MLIR_GetBlockNumOps(ctx, bk);
                if (bno == 0) continue;
                MLIR_OpHandle last_op = MLIR_GetBlockOp(ctx, bk, bno - 1);
                MLIR_OpType last_t = MLIR_GetOpType(ctx, last_op);
                bool has_trail_b = (last_t == OP_TYPE_AARCH64_B && MLIR_GetOpNumSuccessors(ctx, last_op) == 1);
                size_t br_idx = has_trail_b ? (bno >= 2 ? bno - 2 : bno) : (bno - 1);
                if (br_idx >= bno) continue;
                MLIR_OpHandle br = MLIR_GetBlockOp(ctx, bk, br_idx);
                MLIR_OpType brt = MLIR_GetOpType(ctx, br);

                // Pattern 1: cbz/cbnz + single-mov trampoline
                if ((brt == OP_TYPE_AARCH64_CBZ || brt == OP_TYPE_AARCH64_CBNZ) &&
                    MLIR_GetOpNumSuccessors(ctx, br) == 1) {
                    MLIR_BlockHandle nbk = has_trail_b ? MLIR_GetOpSuccessor(ctx, last_op, 0)
                                                       : ((b + 1 < nb) ? MLIR_GetRegionBlock(ctx, reg, b + 1) : MLIR_INVALID_HANDLE);
                    if (nbk != MLIR_INVALID_HANDLE && nbk != bk && MLIR_GetBlockNumOps(ctx, nbk) == 2) {
                        MLIR_OpHandle mv = MLIR_GetBlockOp(ctx, nbk, 0);
                        MLIR_OpHandle nb_b = MLIR_GetBlockOp(ctx, nbk, 1);
                        if (MLIR_GetOpType(ctx, mv) == OP_TYPE_AARCH64_ORR_REG &&
                            MLIR_OpHasInlineI64(ctx, mv) &&
                            MLIR_GetOpType(ctx, nb_b) == OP_TYPE_AARCH64_B &&
                            MLIR_GetOpNumSuccessors(ctx, nb_b) == 1) {
                            uint64_t mv_v = (uint64_t)MLIR_GetOpInlineI64(ctx, mv);
                            unsigned mv_rd = (unsigned)(mv_v & 63u);
                            unsigned mv_rn = (unsigned)((mv_v >> 6) & 63u);
                            unsigned mv_rm = (unsigned)((mv_v >> 12) & 63u);
                            int32_t br_rt = -1;
                            if (mv_rn == 31u && mv_rd < 31u && mv_rm < 31u &&
                                a64_attr_i(ctx, br, MLIR_KEY_RT, &br_rt) &&
                                br_rt >= 0 && br_rt < 31 && (int32_t)mv_rd != br_rt) {
                                MLIR_BlockHandle exit_blk = MLIR_GetOpSuccessor(ctx, br, 0);
                                MLIR_BlockHandle hdr_blk = MLIR_GetOpSuccessor(ctx, nb_b, 0);
                                if (hdr_blk != nbk && hdr_blk != exit_blk) {
                                    uintptr_t ek = (uintptr_t)exit_blk;
                                    size_t es = (ek * 1099511628211ull) & hmask;
                                    size_t exit_i = nb;
                                    while (hk[es]) { if (hk[es] == ek) { exit_i = hv[es]; break; } es = (es + 1) & hmask; }
                                    if (exit_i < nb && ((live_in[exit_i] >> mv_rd) & 1u) == 0) {
                                        uintptr_t hk_hdr = (uintptr_t)hdr_blk;
                                        size_t hs2 = (hk_hdr * 1099511628211ull) & hmask;
                                        size_t hdr_i = nb;
                                        while (hk[hs2]) { if (hk[hs2] == hk_hdr) { hdr_i = hv[hs2]; break; } hs2 = (hs2 + 1) & hmask; }
                                        MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, br, MLIR_KEY_SF);
                                        bool br_sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                                        if (has_trail_b) MLIR_EraseOp(ctx, last_op);
                                        MLIR_EraseOp(ctx, br);
                                        emit_i64(ctx, bk, OP_TYPE_AARCH64_ORR_REG, mv_v);
                                        if (brt == OP_TYPE_AARCH64_CBZ) emit_cbnz(ctx, bk, (uint8_t)br_rt, br_sf, hdr_blk);
                                        else                            emit_cbz(ctx, bk, (uint8_t)br_rt, br_sf, hdr_blk);
                                        emit_b(ctx, bk, exit_blk);
                                        if (hdr_i < nb) live_out[b] |= live_in[hdr_i] | live_in[exit_i];
                                        else            live_out[b] = 0x7fffffffu;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }

                // Pattern 2: mov rA, #c1; mov rB, #c2; csel rD, rA, rB, cc; tbz/tbnz rD, #bit, t1
                if ((brt == OP_TYPE_AARCH64_TBZ || brt == OP_TYPE_AARCH64_TBNZ) &&
                    br_idx >= 3 && MLIR_GetOpNumSuccessors(ctx, br) == 1) {
                    MLIR_OpHandle cs = MLIR_GetBlockOp(ctx, bk, br_idx - 1);
                    MLIR_OpHandle m1 = MLIR_GetBlockOp(ctx, bk, br_idx - 2);
                    MLIR_OpHandle m0 = MLIR_GetBlockOp(ctx, bk, br_idx - 3);
                    if (MLIR_GetOpType(ctx, cs) == OP_TYPE_AARCH64_CSEL && MLIR_OpHasInlineI64(ctx, cs) &&
                        MLIR_GetOpType(ctx, m1) == OP_TYPE_AARCH64_MOVZ && MLIR_OpHasInlineI64(ctx, m1) &&
                        MLIR_GetOpType(ctx, m0) == OP_TYPE_AARCH64_MOVZ && MLIR_OpHasInlineI64(ctx, m0)) {
                        uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, cs);
                        unsigned c_rd = (unsigned)(cv & 63u);
                        unsigned c_rn = (unsigned)((cv >> 6) & 63u);
                        unsigned c_rm = (unsigned)((cv >> 12) & 63u);
                        unsigned c_cc = (unsigned)((cv >> 24) & 15u);
                        int32_t br_rt = -1, br_bit = -1;
                        if (c_rd < 31u && a64_attr_i(ctx, br, MLIR_KEY_RT, &br_rt) &&
                            a64_attr_i(ctx, br, MLIR_KEY_IMM, &br_bit) &&
                            br_rt == (int32_t)c_rd && br_bit >= 0 && br_bit < 64) {
                            uint64_t v0 = (uint64_t)MLIR_GetOpInlineI64(ctx, m0);
                            uint64_t v1 = (uint64_t)MLIR_GetOpInlineI64(ctx, m1);
                            unsigned r0 = (unsigned)(v0 & 63u), r1 = (unsigned)(v1 & 63u);
                            unsigned hw0 = (unsigned)((v0 >> 24) & 63u), hw1 = (unsigned)((v1 >> 24) & 63u);
                            if (hw0 == 0 && hw1 == 0 && r0 != r1 &&
                                ((r0 == c_rn && r1 == c_rm) || (r0 == c_rm && r1 == c_rn))) {
                                uint64_t i0 = (uint64_t)(uint32_t)(v0 >> 32);
                                uint64_t i1 = (uint64_t)(uint32_t)(v1 >> 32);
                                if ((v0 >> 31) & 1u) i0 = ((v0 >> 30) & 1u) ? ~i0 : (uint64_t)(uint32_t)(~i0);
                                if ((v1 >> 31) & 1u) i1 = ((v1 >> 30) & 1u) ? ~i1 : (uint64_t)(uint32_t)(~i1);
                                uint64_t c_true  = (r0 == c_rn) ? i0 : i1;
                                uint64_t c_false = (r0 == c_rn) ? i1 : i0;
                                unsigned bt = (unsigned)((c_true >> (unsigned)br_bit) & 1u);
                                unsigned bf = (unsigned)((c_false >> (unsigned)br_bit) & 1u);
                                if (bt != bf && ((live_out[b] >> c_rd) & 1u) == 0) {
                                    MLIR_BlockHandle t1 = MLIR_GetOpSuccessor(ctx, br, 0);
                                    MLIR_BlockHandle t2 = has_trail_b ? MLIR_GetOpSuccessor(ctx, last_op, 0) : MLIR_INVALID_HANDLE;
                                    uint8_t new_cc = (uint8_t)((brt == OP_TYPE_AARCH64_TBNZ) ? (bt ? c_cc : (c_cc ^ 1u))
                                                                                             : (!bt ? c_cc : (c_cc ^ 1u)));
                                    if (has_trail_b) MLIR_EraseOp(ctx, last_op);
                                    MLIR_EraseOp(ctx, br);
                                    MLIR_EraseOp(ctx, cs);
                                    emit_bcond(ctx, bk, new_cc, t1);
                                    if (has_trail_b) emit_b(ctx, bk, t2);
                                }
                            }
                        }
                    }
                }
            }
        }
        free(hv); free(hk); free(live_in); free(def_b); free(use_b);
    } else {
        for (size_t b = 0; b < nb; b++) live_out[b] = 0x7fffffffu;
    }
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        peephole_movs(ctx, blk, has_split, live_out[b]);
        peephole_madd_fp(ctx, blk, has_split, live_out[b]);
    }
    // 12) Redundant fallthrough `cmp` elimination &
    // 13) Dead `cbz`/`cbnz` folding + jump-threading into `cbz`/`cbnz`-only blocks.
    if (nb >= 2 && nb <= 8192) {
        size_t hcap = 16;
        while (hcap < nb * 2) hcap *= 2;
        uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
        size_t    *hv = (size_t    *)malloc(hcap * sizeof(size_t));
        uint32_t  *pc = (uint32_t  *)calloc(nb, sizeof(uint32_t));
        size_t    *preds = (size_t *)malloc(nb * 4 * sizeof(size_t));
        if (hk && hv && pc && preds) {
            size_t hmask = hcap - 1;
            for (size_t b = 0; b < nb; b++) {
                uintptr_t k = (uintptr_t)MLIR_GetRegionBlock(ctx, reg, b);
                size_t s = (k * 1099511628211ull) & hmask;
                while (hk[s]) s = (s + 1) & hmask;
                hk[s] = k; hv[s] = b;
            }
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t no = MLIR_GetBlockNumOps(ctx, bk);
                for (size_t oi = 0; oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, oi);
                    bool is_jtab = (MLIR_GetOpType(ctx, op) == OP_TYPE_AARCH64_JTAB);
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t si = 0; si < ns; si++) {
                        uintptr_t sk = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, si);
                        size_t s = (sk * 1099511628211ull) & hmask;
                        while (hk[s]) {
                            if (hk[s] == sk) {
                                size_t ti = hv[s];
                                if (is_jtab) {
                                    pc[ti] = 999;
                                } else {
                                    if (pc[ti] < 4) preds[ti * 4 + pc[ti]] = b;
                                    if (pc[ti] < 999) pc[ti]++;
                                }
                                break;
                            }
                            s = (s + 1) & hmask;
                        }
                    }
                }
                if (b + 1 < nb && a64_block_falls_through(ctx, bk)) {
                    size_t ti = b + 1;
                    if (pc[ti] < 4) preds[ti * 4 + pc[ti]] = b;
                    if (pc[ti] < 999) pc[ti]++;
                }
            }
            for (size_t b = 1; b < nb; b++) {
                if (pc[b] != 1) continue;
                MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t bno = MLIR_GetBlockNumOps(ctx, blk);
                if (bno == 0) continue;
                MLIR_OpHandle b0 = MLIR_GetBlockOp(ctx, blk, 0);
                MLIR_OpType bt = MLIR_GetOpType(ctx, b0);
                if ((bt != OP_TYPE_AARCH64_CMP_REG && bt != OP_TYPE_AARCH64_CMP_IMM) ||
                    !MLIR_OpHasInlineI64(ctx, b0)) continue;
                MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, reg, preds[b * 4]);
                size_t pno = MLIR_GetBlockNumOps(ctx, pbk);
                if (pno < 3) continue;
                MLIR_OpHandle p_last = MLIR_GetBlockOp(ctx, pbk, pno - 1);
                MLIR_OpHandle p_cond = MLIR_GetBlockOp(ctx, pbk, pno - 2);
                MLIR_OpHandle p_cmp  = MLIR_GetBlockOp(ctx, pbk, pno - 3);
                if (MLIR_GetOpType(ctx, p_last) == OP_TYPE_AARCH64_B &&
                    MLIR_GetOpNumSuccessors(ctx, p_last) == 1 &&
                    MLIR_GetOpSuccessor(ctx, p_last, 0) == blk &&
                    MLIR_GetOpType(ctx, p_cond) == OP_TYPE_AARCH64_B_COND &&
                    MLIR_GetOpType(ctx, p_cmp) == bt &&
                    MLIR_OpHasInlineI64(ctx, p_cmp) &&
                    MLIR_GetOpInlineI64(ctx, p_cmp) == MLIR_GetOpInlineI64(ctx, b0)) {
                    MLIR_EraseOp(ctx, b0);
                }
            }
            // 13a) Dead `cbz`/`cbnz` elimination (both mid-block and terminator) and
            //      `cmp r, #0; b.hi/b.ls` -> `cbnz/cbz` / known-zero/non-zero folding.
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t bno = MLIR_GetBlockNumOps(ctx, blk);
                // First simplify mid-block `cbz`/`cbnz` (e.g. introduced by tail duplication).
                for (size_t oi = 0; oi + 2 < bno; ) {
                    MLIR_OpHandle mop = MLIR_GetBlockOp(ctx, blk, oi);
                    MLIR_OpType mt = MLIR_GetOpType(ctx, mop);
                    if ((mt != OP_TYPE_AARCH64_CBZ && mt != OP_TYPE_AARCH64_CBNZ) ||
                        MLIR_GetOpNumSuccessors(ctx, mop) != 1) {
                        oi++;
                        continue;
                    }
                    int32_t rt = -1;
                    if (!a64_attr_i(ctx, mop, MLIR_KEY_RT, &rt) || rt < 0 || rt >= 31) {
                        oi++;
                        continue;
                    }
                    MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, mop, MLIR_KEY_SF);
                    bool sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                    int li_r = -1;
                    int st = a64_local_zero_state(ctx, blk, oi, (unsigned)rt, sf, &li_r, 0);
                    if (st == 0 && li_r >= 0 && b > 0 && pc[b] >= 1 && pc[b] <= 4) {
                        int all_st = 0;
                        bool ok = true;
                        for (uint32_t pi = 0; pi < pc[b]; pi++) {
                            int pst = a64_edge_zero_state(ctx, reg, preds[b * 4 + pi], blk,
                                                          (unsigned)li_r, sf, pc, preds, 0);
                            if (pst == 0 || (all_st != 0 && pst != all_st)) { ok = false; break; }
                            all_st = pst;
                        }
                        if (ok) st = all_st;
                    }
                    if (st != 0) {
                        bool take_cond = (mt == OP_TYPE_AARCH64_CBZ) ? (st == 1) : (st == 2);
                        if (take_cond) {
                            MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, mop, 0);
                            for (size_t k = bno; k > oi; ) {
                                k--;
                                MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, blk, k));
                            }
                            emit_b(ctx, blk, tgt);
                            bno = MLIR_GetBlockNumOps(ctx, blk);
                            break;
                        } else {
                            MLIR_EraseOp(ctx, mop);
                            bno--;
                            continue;
                        }
                    }
                    oi++;
                }
                if (bno < 2) continue;
                MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blk, bno - 1);
                MLIR_OpHandle cond = MLIR_GetBlockOp(ctx, blk, bno - 2);
                MLIR_OpType ct = MLIR_GetOpType(ctx, cond);
                if (MLIR_GetOpType(ctx, last) != OP_TYPE_AARCH64_B ||
                    MLIR_GetOpNumSuccessors(ctx, last) != 1 ||
                    MLIR_GetOpNumSuccessors(ctx, cond) != 1)
                    continue;
                if (ct == OP_TYPE_AARCH64_B_COND && bno >= 3) {
                    MLIR_OpHandle cmpop = MLIR_GetBlockOp(ctx, blk, bno - 3);
                    int32_t cc = -1;
                    if (MLIR_GetOpType(ctx, cmpop) == OP_TYPE_AARCH64_CMP_IMM &&
                        MLIR_OpHasInlineI64(ctx, cmpop) &&
                        a64_attr_i(ctx, cond, MLIR_KEY_COND, &cc) && cc >= 0 && cc <= 13 &&
                        cc != 6 && cc != 7) {
                        uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, cmpop);
                        unsigned crn = (unsigned)((cv >> 6) & 63u);
                        bool csf = ((cv >> 30) & 1u) != 0;
                        uint32_t cimm = (uint32_t)(cv >> 32);
                        if (cimm == 0u && crn < 31u) {
                            int li_r = -1;
                            int st = a64_local_zero_state(ctx, blk, bno - 3, crn, csf, &li_r, 0);
                            if (st == 0 && li_r >= 0 && b > 0 && pc[b] >= 1 && pc[b] <= 4) {
                                int all_st = 0;
                                bool ok = true;
                                for (uint32_t pi = 0; pi < pc[b]; pi++) {
                                    int pst = a64_edge_zero_state(ctx, reg, preds[b * 4 + pi], blk,
                                                                  (unsigned)li_r, csf, pc, preds, 0);
                                    if (pst == 0 || (all_st != 0 && pst != all_st)) { ok = false; break; }
                                    all_st = pst;
                                }
                                if (ok) st = all_st;
                            }
                            if (st == 1) { // provably 0: evaluate (0 cc 0)
                                bool take_cond = (cc == 0 || cc == 2 || cc == 5 ||
                                                  cc == 9 || cc == 10 || cc == 13);
                                if (take_cond) {
                                    MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, cond, 0);
                                    MLIR_EraseOp(ctx, last);
                                    MLIR_EraseOp(ctx, cond);
                                    MLIR_EraseOp(ctx, cmpop);
                                    emit_b(ctx, blk, tgt);
                                } else {
                                    MLIR_EraseOp(ctx, cond);
                                    MLIR_EraseOp(ctx, cmpop);
                                }
                            } else if (st == 2) { // provably non-zero
                                if (cc == 1 || cc == 8) { // ne / hi: always taken
                                    MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, cond, 0);
                                    MLIR_EraseOp(ctx, last);
                                    MLIR_EraseOp(ctx, cond);
                                    MLIR_EraseOp(ctx, cmpop);
                                    emit_b(ctx, blk, tgt);
                                } else if (cc == 0 || cc == 9) { // eq / ls: never taken
                                    MLIR_EraseOp(ctx, cond);
                                    MLIR_EraseOp(ctx, cmpop);
                                } else if (cc == 13 || cc == 12) { // le/gt on non-zero == sign bit test!
                                    MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, cond, 0);
                                    MLIR_BlockHandle fall = MLIR_GetOpSuccessor(ctx, last, 0);
                                    uint8_t sbit = csf ? 63u : 31u;
                                    MLIR_EraseOp(ctx, last);
                                    MLIR_EraseOp(ctx, cond);
                                    MLIR_EraseOp(ctx, cmpop);
                                    if (cc == 13) emit_tbnz(ctx, blk, (uint8_t)crn, sbit, tgt);
                                    else          emit_tbz(ctx, blk, (uint8_t)crn, sbit, tgt);
                                    emit_b(ctx, blk, fall);
                                }
                            } else if (cc == 8 || cc == 9) { // unsigned > 0 / <= 0 == cbnz / cbz!
                                MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, cond, 0);
                                MLIR_BlockHandle fall = MLIR_GetOpSuccessor(ctx, last, 0);
                                MLIR_EraseOp(ctx, last);
                                MLIR_EraseOp(ctx, cond);
                                MLIR_EraseOp(ctx, cmpop);
                                if (cc == 8) emit_cbnz(ctx, blk, (uint8_t)crn, csf, tgt);
                                else         emit_cbz(ctx, blk, (uint8_t)crn, csf, tgt);
                                emit_b(ctx, blk, fall);
                            }
                        }
                    }
                    continue;
                }
                if (ct != OP_TYPE_AARCH64_CBZ && ct != OP_TYPE_AARCH64_CBNZ)
                    continue;
                int32_t rt = -1;
                if (!a64_attr_i(ctx, cond, MLIR_KEY_RT, &rt) || rt < 0 || rt >= 31) continue;
                MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, cond, MLIR_KEY_SF);
                bool sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                int li_r = -1;
                int st = a64_local_zero_state(ctx, blk, bno - 2, (unsigned)rt, sf, &li_r, 0);
                if (st == 0 && li_r >= 0 && b > 0 && pc[b] >= 1 && pc[b] <= 4) {
                    int all_st = 0;
                    bool ok = true;
                    for (uint32_t pi = 0; pi < pc[b]; pi++) {
                        int pst = a64_edge_zero_state(ctx, reg, preds[b * 4 + pi], blk,
                                                      (unsigned)li_r, sf, pc, preds, 0);
                        if (pst == 0 || (all_st != 0 && pst != all_st)) { ok = false; break; }
                        all_st = pst;
                    }
                    if (ok) st = all_st;
                }
                if (st != 0) {
                    bool take_cond = (ct == OP_TYPE_AARCH64_CBZ) ? (st == 1) : (st == 2);
                    if (take_cond) {
                        MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, cond, 0);
                        MLIR_EraseOp(ctx, last);
                        MLIR_EraseOp(ctx, cond);
                        emit_b(ctx, blk, tgt);
                    } else {
                        MLIR_EraseOp(ctx, cond);
                    }
                }
            }
            // 13b) Jump-thread unconditional `b B` where `B` is solely `cbz/cbnz r, T; b F`
            //      or `cmp r, #0; b.cc T; b F` and the predecessor proves `r` is 0 or non-0.
            for (size_t b = 0; b < nb; b++) {
                MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, reg, b);
                size_t pno = MLIR_GetBlockNumOps(ctx, pbk);
                if (pno == 0) continue;
                MLIR_OpHandle plast = MLIR_GetBlockOp(ctx, pbk, pno - 1);
                if (MLIR_GetOpType(ctx, plast) != OP_TYPE_AARCH64_B ||
                    MLIR_GetOpNumSuccessors(ctx, plast) != 1)
                    continue;
                MLIR_BlockHandle dst = MLIR_GetOpSuccessor(ctx, plast, 0);
                if (dst == pbk) continue;
                size_t dno = MLIR_GetBlockNumOps(ctx, dst);
                if (dno == 2) {
                    MLIR_OpHandle dc = MLIR_GetBlockOp(ctx, dst, 0);
                    MLIR_OpHandle db = MLIR_GetBlockOp(ctx, dst, 1);
                    MLIR_OpType dct = MLIR_GetOpType(ctx, dc);
                    if ((dct != OP_TYPE_AARCH64_CBZ && dct != OP_TYPE_AARCH64_CBNZ) ||
                        MLIR_GetOpType(ctx, db) != OP_TYPE_AARCH64_B ||
                        MLIR_GetOpNumSuccessors(ctx, dc) != 1 ||
                        MLIR_GetOpNumSuccessors(ctx, db) != 1)
                        continue;
                    int32_t drt = -1;
                    if (!a64_attr_i(ctx, dc, MLIR_KEY_RT, &drt) || drt < 0 || drt >= 31) continue;
                    MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, dc, MLIR_KEY_SF);
                    bool dsf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                    int st = a64_edge_zero_state(ctx, reg, b, dst, (unsigned)drt, dsf, pc, preds, 0);
                    if (st != 0) {
                        bool take_cond = (dct == OP_TYPE_AARCH64_CBZ) ? (st == 1) : (st == 2);
                        MLIR_BlockHandle new_tgt = MLIR_GetOpSuccessor(ctx, take_cond ? dc : db, 0);
                        MLIR_EraseOp(ctx, plast);
                        emit_b(ctx, pbk, new_tgt);
                    }
                } else if (dno == 3) {
                    MLIR_OpHandle dcmp = MLIR_GetBlockOp(ctx, dst, 0);
                    MLIR_OpHandle dc   = MLIR_GetBlockOp(ctx, dst, 1);
                    MLIR_OpHandle db   = MLIR_GetBlockOp(ctx, dst, 2);
                    int32_t cc = -1;
                    if (MLIR_GetOpType(ctx, dcmp) != OP_TYPE_AARCH64_CMP_IMM ||
                        !MLIR_OpHasInlineI64(ctx, dcmp) ||
                        MLIR_GetOpType(ctx, dc) != OP_TYPE_AARCH64_B_COND ||
                        MLIR_GetOpType(ctx, db) != OP_TYPE_AARCH64_B ||
                        MLIR_GetOpNumSuccessors(ctx, dc) != 1 ||
                        MLIR_GetOpNumSuccessors(ctx, db) != 1 ||
                        !a64_attr_i(ctx, dc, MLIR_KEY_COND, &cc) ||
                        cc < 0 || cc > 13 || cc == 6 || cc == 7)
                        continue;
                    uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, dcmp);
                    unsigned crn = (unsigned)((cv >> 6) & 63u);
                    bool csf = ((cv >> 30) & 1u) != 0;
                    uint32_t cimm = (uint32_t)(cv >> 32);
                    if (cimm != 0u || crn >= 31u) continue;
                    int st = a64_edge_zero_state(ctx, reg, b, dst, crn, csf, pc, preds, 0);
                    int take = -1;
                    if (st == 1)
                        take = (cc == 0 || cc == 2 || cc == 5 || cc == 9 || cc == 10 || cc == 13) ? 1 : 0;
                    else if (st == 2) {
                        if (cc == 1 || cc == 8) take = 1;
                        else if (cc == 0 || cc == 9) take = 0;
                    }
                    if (take >= 0) {
                        MLIR_BlockHandle new_tgt = MLIR_GetOpSuccessor(ctx, take ? dc : db, 0);
                        MLIR_EraseOp(ctx, plast);
                        emit_b(ctx, pbk, new_tgt);
                    }
                }
            }
        }
        free(preds); free(pc); free(hv); free(hk);
    }
    // 14) Fuse `sub rD, rA, rB/#imm; cbnz/cbz rD, tgt; b fall` -> `subs rD, ...; b.ne/b.eq tgt; b fall`
    //     and `sub rD, rA, rB/#imm; cmp rD, #0; b.eq/b.ne tgt; b fall` -> `subs rD, ...; b.eq/b.ne tgt; b fall`.
    //     On Apple Silicon, `subs + b.cc` macro-fuses into 1 uop (and eliminates `cmp #0`).
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t bno = MLIR_GetBlockNumOps(ctx, blk);
        if (bno < 3) continue;
        MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blk, bno - 1);
        MLIR_OpHandle cond = MLIR_GetBlockOp(ctx, blk, bno - 2);
        if (MLIR_GetOpType(ctx, last) != OP_TYPE_AARCH64_B ||
            MLIR_GetOpNumSuccessors(ctx, last) != 1 ||
            MLIR_GetOpNumSuccessors(ctx, cond) != 1)
            continue;
        MLIR_OpType ct = MLIR_GetOpType(ctx, cond);
        if (ct == OP_TYPE_AARCH64_CBZ || ct == OP_TYPE_AARCH64_CBNZ) {
            MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, blk, bno - 3);
            MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
            if ((pt == OP_TYPE_AARCH64_SUB_REG || pt == OP_TYPE_AARCH64_SUB_IMM ||
                 pt == OP_TYPE_AARCH64_ADD_IMM || pt == OP_TYPE_AARCH64_AND_REG) &&
                MLIR_OpHasInlineI64(ctx, prev)) {
                uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, prev);
                unsigned prd = (unsigned)(pv & 63u);
                unsigned prn = (unsigned)((pv >> 6) & 63u);
                bool psf = ((pv >> 30) & 1u) != 0;
                int32_t rt = -1;
                MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, cond, MLIR_KEY_SF);
                bool csf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                if (a64_attr_i(ctx, cond, MLIR_KEY_RT, &rt) && rt == (int32_t)prd &&
                    prd < 31u && (pt == OP_TYPE_AARCH64_SUB_REG || pt == OP_TYPE_AARCH64_AND_REG || prn < 31u) && psf == csf) {
                    MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, cond, 0);
                    MLIR_BlockHandle fall = MLIR_GetOpSuccessor(ctx, last, 0);
                    MLIR_RewriteVoidInlineI64(ctx, prev, pt, (int64_t)(pv | (1ull << 31)));
                    MLIR_EraseOp(ctx, last);
                    MLIR_EraseOp(ctx, cond);
                    emit_bcond(ctx, blk, (ct == OP_TYPE_AARCH64_CBZ) ? 0u : 1u, tgt);
                    emit_b(ctx, blk, fall);
                }
            }
        } else if (ct == OP_TYPE_AARCH64_B_COND && bno >= 4) {
            int32_t cc = -1;
            if (a64_attr_i(ctx, cond, MLIR_KEY_COND, &cc) && (cc == 0 || cc == 1)) {
                MLIR_OpHandle cmpop = MLIR_GetBlockOp(ctx, blk, bno - 3);
                MLIR_OpHandle subop = MLIR_GetBlockOp(ctx, blk, bno - 4);
                MLIR_OpType st = MLIR_GetOpType(ctx, subop);
                if (MLIR_GetOpType(ctx, cmpop) == OP_TYPE_AARCH64_CMP_IMM &&
                    MLIR_OpHasInlineI64(ctx, cmpop) &&
                    (st == OP_TYPE_AARCH64_SUB_REG || st == OP_TYPE_AARCH64_SUB_IMM ||
                     st == OP_TYPE_AARCH64_ADD_IMM || st == OP_TYPE_AARCH64_AND_REG) &&
                    MLIR_OpHasInlineI64(ctx, subop)) {
                    uint64_t cv = (uint64_t)MLIR_GetOpInlineI64(ctx, cmpop);
                    uint64_t sv = (uint64_t)MLIR_GetOpInlineI64(ctx, subop);
                    unsigned crn = (unsigned)((cv >> 6) & 63u);
                    bool csf = ((cv >> 30) & 1u) != 0;
                    uint32_t cimm = (uint32_t)(cv >> 32);
                    unsigned srd = (unsigned)(sv & 63u);
                    unsigned srn = (unsigned)((sv >> 6) & 63u);
                    bool ssf = ((sv >> 30) & 1u) != 0;
                    if (cimm == 0u && crn == srd && srd < 31u &&
                        (st == OP_TYPE_AARCH64_SUB_REG || st == OP_TYPE_AARCH64_AND_REG || srn < 31u) && csf == ssf) {
                        MLIR_RewriteVoidInlineI64(ctx, subop, st, (int64_t)(sv | (1ull << 31)));
                        MLIR_EraseOp(ctx, cmpop);
                    }
                }
            }
        }
    }
    free(live_out);
}

// Clone a single clonable AArch64 op from a dispatch block into `dst`.
static bool a64_can_clone_dispatch_op(MLIR_Context *ctx, MLIR_OpHandle op) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    if (t == OP_TYPE_AARCH64_B_COND || t == OP_TYPE_AARCH64_CBZ ||
        t == OP_TYPE_AARCH64_CBNZ || t == OP_TYPE_AARCH64_TBZ ||
        t == OP_TYPE_AARCH64_TBNZ)
        return MLIR_GetOpNumSuccessors(ctx, op) == 1;
    if (!MLIR_OpHasInlineI64(ctx, op)) return false;
    switch (t) {
    case OP_TYPE_AARCH64_PROLOGUE: case OP_TYPE_AARCH64_EPILOGUE:
    case OP_TYPE_AARCH64_BL: case OP_TYPE_AARCH64_BLR:
    case OP_TYPE_AARCH64_SVC: case OP_TYPE_AARCH64_BRK:
    case OP_TYPE_AARCH64_RET: case OP_TYPE_AARCH64_B:
    case OP_TYPE_AARCH64_JTAB:
        return false;
    default:
        return true;
    }
}

static void a64_clone_dispatch_op(MLIR_Context *ctx, MLIR_BlockHandle dst,
                                  MLIR_OpHandle op, bool invert_cond) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    if (t == OP_TYPE_AARCH64_B_COND) {
        int32_t cond = 0;
        a64_attr_i(ctx, op, MLIR_KEY_COND, &cond);
        if (invert_cond) cond ^= 1;
        emit_bcond(ctx, dst, (uint8_t)cond, MLIR_GetOpSuccessor(ctx, op, 0));
    } else if (t == OP_TYPE_AARCH64_CBZ || t == OP_TYPE_AARCH64_CBNZ) {
        int32_t rt = 0;
        a64_attr_i(ctx, op, MLIR_KEY_RT, &rt);
        MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SF);
        bool sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
        bool is_cbnz = (t == OP_TYPE_AARCH64_CBNZ) ^ invert_cond;
        if (is_cbnz)
            emit_cbnz(ctx, dst, (uint8_t)rt, sf, MLIR_GetOpSuccessor(ctx, op, 0));
        else
            emit_cbz(ctx, dst, (uint8_t)rt, sf, MLIR_GetOpSuccessor(ctx, op, 0));
    } else if (t == OP_TYPE_AARCH64_TBZ || t == OP_TYPE_AARCH64_TBNZ) {
        int32_t rt = 0, bit = 0;
        a64_attr_i(ctx, op, MLIR_KEY_RT, &rt);
        a64_attr_i(ctx, op, MLIR_KEY_IMM, &bit);
        bool is_tbnz = (t == OP_TYPE_AARCH64_TBNZ) ^ invert_cond;
        if (is_tbnz)
            emit_tbnz(ctx, dst, (uint8_t)rt, (uint8_t)bit, MLIR_GetOpSuccessor(ctx, op, 0));
        else
            emit_tbz(ctx, dst, (uint8_t)rt, (uint8_t)bit, MLIR_GetOpSuccessor(ctx, op, 0));
    } else {
        emit_i64(ctx, dst, t, (uint64_t)MLIR_GetOpInlineI64(ctx, op));
    }
}

static void a64_clone_guard_block(MLIR_Context *ctx, MLIR_BlockHandle dst,
                                  MLIR_BlockHandle G, bool inverted) {
    size_t gn = MLIR_GetBlockNumOps(ctx, G);
    if (!inverted) {
        for (size_t k = 0; k + 1 < gn; k++)
            a64_clone_dispatch_op(ctx, dst, MLIR_GetBlockOp(ctx, G, k), false);
    } else {
        // G ends in `cond_br next; b exit`: emit prefix ops, then inverted cond_br to exit.
        for (size_t k = 0; k + 2 < gn; k++)
            a64_clone_dispatch_op(ctx, dst, MLIR_GetBlockOp(ctx, G, k), false);
        MLIR_OpHandle cb = MLIR_GetBlockOp(ctx, G, gn - 2);
        MLIR_BlockHandle exit_blk = MLIR_GetOpSuccessor(ctx, MLIR_GetBlockOp(ctx, G, gn - 1), 0);
        MLIR_OpType t = MLIR_GetOpType(ctx, cb);
        if (t == OP_TYPE_AARCH64_B_COND) {
            int32_t cond = 0;
            a64_attr_i(ctx, cb, MLIR_KEY_COND, &cond);
            emit_bcond(ctx, dst, (uint8_t)(cond ^ 1), exit_blk);
        } else if (t == OP_TYPE_AARCH64_TBZ || t == OP_TYPE_AARCH64_TBNZ) {
            int32_t rt = 0, bit = 0;
            a64_attr_i(ctx, cb, MLIR_KEY_RT, &rt);
            a64_attr_i(ctx, cb, MLIR_KEY_IMM, &bit);
            if (t == OP_TYPE_AARCH64_TBNZ) emit_tbz(ctx, dst, (uint8_t)rt, (uint8_t)bit, exit_blk);
            else                           emit_tbnz(ctx, dst, (uint8_t)rt, (uint8_t)bit, exit_blk);
        } else {
            int32_t rt = 0;
            a64_attr_i(ctx, cb, MLIR_KEY_RT, &rt);
            MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, cb, MLIR_KEY_SF);
            bool sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
            if (t == OP_TYPE_AARCH64_CBNZ) emit_cbz(ctx, dst, (uint8_t)rt, sf, exit_blk);
            else                           emit_cbnz(ctx, dst, (uint8_t)rt, sf, exit_blk);
        }
    }
}

static bool a64_find_jtab_chain(MLIR_Context *ctx, MLIR_BlockHandle blk,
                                MLIR_BlockHandle D, MLIR_BlockHandle P,
                                MLIR_BlockHandle chain[4], bool inv[4],
                                int depth, int *out_len) {
    if (blk == D) { *out_len = depth; return true; }
    if (depth >= 4 || blk == P) return false;
    for (int i = 0; i < depth; i++) if (chain[i] == blk) return false;
    size_t cn = MLIR_GetBlockNumOps(ctx, blk);
    if (cn < 1 || cn > 6) return false;
    MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blk, cn - 1);
    if (MLIR_GetOpType(ctx, last) != OP_TYPE_AARCH64_B ||
        MLIR_GetOpNumSuccessors(ctx, last) != 1)
        return false;
    for (size_t k = 0; k + 1 < cn; k++)
        if (!a64_can_clone_dispatch_op(ctx, MLIR_GetBlockOp(ctx, blk, k)))
            return false;
    // Option 1: fallthrough `b next`.
    chain[depth] = blk;
    inv[depth] = false;
    if (a64_find_jtab_chain(ctx, MLIR_GetOpSuccessor(ctx, last, 0), D, P,
                            chain, inv, depth + 1, out_len))
        return true;
    // Option 2: taken-continuation `cbz/cbnz/b.cond next; b exit` (inverted on clone).
    if (cn >= 2) {
        MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, blk, cn - 2);
        MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
        bool can_inv = false;
        if (pt == OP_TYPE_AARCH64_CBZ || pt == OP_TYPE_AARCH64_CBNZ ||
            pt == OP_TYPE_AARCH64_TBZ || pt == OP_TYPE_AARCH64_TBNZ) {
            can_inv = (MLIR_GetOpNumSuccessors(ctx, prev) == 1);
        } else if (pt == OP_TYPE_AARCH64_B_COND && MLIR_GetOpNumSuccessors(ctx, prev) == 1) {
            int32_t cond = -1;
            if (a64_attr_i(ctx, prev, MLIR_KEY_COND, &cond) && cond >= 0 && cond <= 13)
                can_inv = true;
        }
        if (can_inv) {
            inv[depth] = true;
            if (a64_find_jtab_chain(ctx, MLIR_GetOpSuccessor(ctx, prev, 0), D, P,
                                    chain, inv, depth + 1, out_len))
                return true;
        }
    }
    return false;
}

typedef struct {
    MLIR_BlockHandle P;
    MLIR_BlockHandle chain[4];
    bool             inv[4];
    int              len;
    size_t           add_cost;
} A64ThreadPred;

// Threaded switch dispatch: duplicate a small interpreter/DFA dispatch block `D`
// (ending in OP_TYPE_AARCH64_JTAB, plus an optional chain of up to 3 tiny guard/
// header blocks like Lua's `cbnz trap, cold; b D` or CoreMark's state-machine
// `add ptr, #1; ldrb; cbz exit; cmp ','; b.eq exit; b D`) into every predecessor
// ending in `b D` or `b chain[0]`. All clones share `D`'s single jump table via
// a 4-instruction PC-relative ADR JTAB reference, giving each handler its own
// indirect branch site for the CPU's BTB predictor.
static bool thread_jtab_dispatch(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    if (g_a64_opt_level < 2 || getenv("TINYC_NO_THREAD_JTAB") != NULL) return false;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    size_t total_ops = 0;
    for (size_t b = 0; b < nb; b++)
        total_ops += MLIR_GetBlockNumOps(ctx, MLIR_GetRegionBlock(ctx, reg, b));
    if (total_ops > 40000) return false;

    bool did_any = false;
    size_t budget = 5000;
    A64ThreadPred *preds = (A64ThreadPred *)malloc((nb ? nb : 1) * sizeof(A64ThreadPred));
    for (size_t di = 0; di < nb && budget > 0; di++) {
        MLIR_BlockHandle D = MLIR_GetRegionBlock(ctx, reg, di);
        size_t dn = MLIR_GetBlockNumOps(ctx, D);
        if (dn < 2 || dn > 16) continue;
        MLIR_OpHandle jop = MLIR_GetBlockOp(ctx, D, dn - 1);
        if (MLIR_GetOpType(ctx, jop) != OP_TYPE_AARCH64_JTAB) continue;
        int32_t jrn = 9, jspan = 0;
        if (!a64_attr_i(ctx, jop, MLIR_KEY_RN, &jrn) ||
            !a64_attr_i(ctx, jop, MLIR_KEY_IMM12, &jspan))
            continue;
        if (jspan < 2) continue;
        MLIR_BlockHandle owner = D;
        bool d_ok = true;
        for (size_t k = 0; k + 1 < dn; k++)
            if (!a64_can_clone_dispatch_op(ctx, MLIR_GetBlockOp(ctx, D, k))) { d_ok = false; break; }
        if (!d_ok) continue;

        // Collect all `b tgt` predecessors that reach D through 0..4 tiny guard blocks.
        size_t np = 0;
        for (size_t pi = 0; pi < nb; pi++) {
            MLIR_BlockHandle P = MLIR_GetRegionBlock(ctx, reg, pi);
            if (P == D) continue;
            size_t pn = MLIR_GetBlockNumOps(ctx, P);
            if (pn == 0) continue;
            MLIR_OpHandle pt = MLIR_GetBlockOp(ctx, P, pn - 1);
            if (MLIR_GetOpType(ctx, pt) != OP_TYPE_AARCH64_B ||
                MLIR_GetOpNumSuccessors(ctx, pt) != 1)
                continue;
            MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, pt, 0);
            MLIR_BlockHandle ch[4];
            bool iv[4];
            int len = 0;
            if (!a64_find_jtab_chain(ctx, tgt, D, P, ch, iv, 0, &len)) continue;
            size_t cost = dn;
            for (int c = 0; c < len; c++)
                cost += MLIR_GetBlockNumOps(ctx, ch[c]) - 1;
            if (cost > 24) continue;
            preds[np].P = P;
            for (int c = 0; c < len; c++) { preds[np].chain[c] = ch[c]; preds[np].inv[c] = iv[c]; }
            preds[np].len = len;
            preds[np].add_cost = cost;
            np++;
        }
        if (np < 6) continue;

        // Constant-state self-loop folding for DFA switch loops (e.g. CoreMark
        // `core_state_transition`): if case block `C = T[k]` is uniquely entered
        // from `D` with `jrn == k` (no other preds, appears once in `D`), and a
        // conditional branch inside `C` (or its 1-pred fallthrough chain where `jrn`
        // is untouched) jumps to a chain leading back to `D` without writing `jrn`,
        // redirect that conditional branch to a cloned direct backedge `...; b C`.
        if (jrn >= 0 && jrn < 31 && jspan > 0 && jspan <= 64 &&
            MLIR_GetOpNumSuccessors(ctx, jop) == (size_t)jspan) {
            size_t d_end = dn - 1;
            if (d_end >= 2) {
                MLIR_OpHandle cmp_op = MLIR_GetBlockOp(ctx, D, d_end - 2);
                MLIR_OpHandle br_op  = MLIR_GetBlockOp(ctx, D, d_end - 1);
                int32_t crn = -1, cimm = -1, bcond = -1;
                if (MLIR_GetOpType(ctx, cmp_op) == OP_TYPE_AARCH64_CMP_IMM &&
                    MLIR_GetOpType(ctx, br_op) == OP_TYPE_AARCH64_B_COND &&
                    a64_attr_i(ctx, cmp_op, MLIR_KEY_RN, &crn) && crn == jrn &&
                    a64_attr_i(ctx, cmp_op, MLIR_KEY_IMM12, &cimm) && cimm == jspan - 1 &&
                    a64_attr_i(ctx, br_op, MLIR_KEY_COND, &bcond) && bcond == 8) {
                    d_end -= 2;
                }
            }
            bool d_preserves_jrn = true;
            for (size_t k = 0; k < d_end; k++) {
                int r = 0, wr = 0, rf = 0, wf = 0;
                if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, D, k), jrn, &r, &wr, &rf, &wf, NULL) || wr) {
                    d_preserves_jrn = false; break;
                }
            }
            if (d_preserves_jrn) {
                for (int32_t ck = 0; ck < jspan && budget > 12; ck++) {
                    MLIR_BlockHandle C = MLIR_GetOpSuccessor(ctx, jop, (size_t)ck);
                    if (C == D) continue;
                    // Verify C appears exactly once in D's JTAB and has 0 other predecessors in reg.
                    int j_occ = 0;
                    for (int32_t ck2 = 0; ck2 < jspan; ck2++)
                        if (MLIR_GetOpSuccessor(ctx, jop, (size_t)ck2) == C) j_occ++;
                    if (j_occ != 1) continue;
                    bool has_other_pred = false;
                    size_t cur_nb = MLIR_GetRegionNumBlocks(ctx, reg);
                    for (size_t bi = 0; bi < cur_nb && !has_other_pred; bi++) {
                        MLIR_BlockHandle ob = MLIR_GetRegionBlock(ctx, reg, bi);
                        if (ob == D) continue;
                        size_t ono = MLIR_GetBlockNumOps(ctx, ob);
                        for (size_t oi = 0; oi < ono; oi++) {
                            MLIR_OpHandle oop = MLIR_GetBlockOp(ctx, ob, oi);
                            size_t ons = MLIR_GetOpNumSuccessors(ctx, oop);
                            for (size_t os = 0; os < ons; os++) {
                                if (MLIR_GetOpSuccessor(ctx, oop, os) == C) {
                                    has_other_pred = true; break;
                                }
                            }
                            if (has_other_pred) break;
                        }
                    }
                    if (has_other_pred) continue;
                    // Walk up to 4 single-pred blocks starting at C while jrn is untouched.
                    MLIR_BlockHandle cur = C;
                    for (int step = 0; step < 4 && cur != MLIR_INVALID_HANDLE && budget > 12; step++) {
                        size_t cno = MLIR_GetBlockNumOps(ctx, cur);
                        if (cno < 2) break;
                        bool jrn_ok = true;
                        for (size_t oi = 0; oi < cno; oi++) {
                            MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, cur, oi);
                            int r = 0, wr = 0, rf = 0, wf = 0;
                            if (!a64_op_reg_flags(ctx, cop, jrn, &r, &wr, &rf, &wf, NULL) || wr) {
                                jrn_ok = false; break;
                            }
                        }
                        if (!jrn_ok) break;
                        MLIR_OpHandle last = MLIR_GetBlockOp(ctx, cur, cno - 1);
                        MLIR_OpHandle prev = MLIR_GetBlockOp(ctx, cur, cno - 2);
                        if (MLIR_GetOpType(ctx, last) != OP_TYPE_AARCH64_B ||
                            MLIR_GetOpNumSuccessors(ctx, last) != 1)
                            break;
                        MLIR_OpType pt = MLIR_GetOpType(ctx, prev);
                        if ((pt == OP_TYPE_AARCH64_B_COND || pt == OP_TYPE_AARCH64_CBZ ||
                             pt == OP_TYPE_AARCH64_CBNZ || pt == OP_TYPE_AARCH64_TBZ ||
                             pt == OP_TYPE_AARCH64_TBNZ) &&
                            MLIR_GetOpNumSuccessors(ctx, prev) == 1) {
                            MLIR_BlockHandle ctgt = MLIR_GetOpSuccessor(ctx, prev, 0);
                            MLIR_BlockHandle ch[4]; bool iv[4]; int clen = 0;
                            if (a64_find_jtab_chain(ctx, ctgt, D, cur, ch, iv, 0, &clen)) {
                                bool ch_ok = true;
                                size_t ccost = d_end + 1;
                                for (int c = 0; c < clen && ch_ok; c++) {
                                    size_t gno = MLIR_GetBlockNumOps(ctx, ch[c]);
                                    ccost += gno;
                                    for (size_t gi = 0; gi + 1 < gno; gi++) {
                                        int r = 0, wr = 0, rf = 0, wf = 0;
                                        if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, ch[c], gi), jrn, &r, &wr, &rf, &wf, NULL) || wr) {
                                            ch_ok = false; break;
                                        }
                                    }
                                }
                                if (ch_ok && ccost <= 16 && ccost <= budget) {
                                    budget -= ccost;
                                    MLIR_BlockHandle sb_new = MLIR_CreateBlock(ctx);
                                    MLIR_InsertRegionBlockAfter(ctx, reg, sb_new, cur);
                                    for (int c = 0; c < clen; c++)
                                        a64_clone_guard_block(ctx, sb_new, ch[c], iv[c]);
                                    for (size_t dk = 0; dk < d_end; dk++)
                                        a64_clone_dispatch_op(ctx, sb_new, MLIR_GetBlockOp(ctx, D, dk), false);
                                    emit_b(ctx, sb_new, C);
                                    // Redirect `prev` from `ctgt` to `sb_new`.
                                    MLIR_BlockHandle fall_tgt = MLIR_GetOpSuccessor(ctx, last, 0);
                                    MLIR_OpHandle new_cb = MLIR_INVALID_HANDLE;
                                    if (pt == OP_TYPE_AARCH64_B_COND) {
                                        int32_t cond = 0; a64_attr_i(ctx, prev, MLIR_KEY_COND, &cond);
                                        MLIR_EraseOp(ctx, last); MLIR_EraseOp(ctx, prev);
                                        emit_bcond(ctx, cur, (uint8_t)cond, sb_new);
                                        emit_b(ctx, cur, fall_tgt);
                                        new_cb = MLIR_GetBlockOp(ctx, cur, MLIR_GetBlockNumOps(ctx, cur) - 2);
                                    } else if (pt == OP_TYPE_AARCH64_CBZ || pt == OP_TYPE_AARCH64_CBNZ) {
                                        int32_t rt = 0; a64_attr_i(ctx, prev, MLIR_KEY_RT, &rt);
                                        MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, prev, MLIR_KEY_SF);
                                        bool sf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
                                        MLIR_EraseOp(ctx, last); MLIR_EraseOp(ctx, prev);
                                        if (pt == OP_TYPE_AARCH64_CBZ) emit_cbz(ctx, cur, (uint8_t)rt, sf, sb_new);
                                        else                           emit_cbnz(ctx, cur, (uint8_t)rt, sf, sb_new);
                                        emit_b(ctx, cur, fall_tgt);
                                        new_cb = MLIR_GetBlockOp(ctx, cur, MLIR_GetBlockNumOps(ctx, cur) - 2);
                                    } else {
                                        int32_t rt = 0, bit = 0;
                                        a64_attr_i(ctx, prev, MLIR_KEY_RT, &rt);
                                        a64_attr_i(ctx, prev, MLIR_KEY_IMM, &bit);
                                        MLIR_EraseOp(ctx, last); MLIR_EraseOp(ctx, prev);
                                        if (pt == OP_TYPE_AARCH64_TBZ) emit_tbz(ctx, cur, (uint8_t)rt, (uint8_t)bit, sb_new);
                                        else                           emit_tbnz(ctx, cur, (uint8_t)rt, (uint8_t)bit, sb_new);
                                        emit_b(ctx, cur, fall_tgt);
                                        new_cb = MLIR_GetBlockOp(ctx, cur, MLIR_GetBlockNumOps(ctx, cur) - 2);
                                    }
                                    (void)new_cb;
                                    did_any = true;
                                    break;
                                }
                            }
                        }
                        // Advance to unique fallthrough successor if it has only `cur` as pred.
                        MLIR_BlockHandle nxt_b = MLIR_GetOpSuccessor(ctx, last, 0);
                        if (nxt_b == C || nxt_b == D || nxt_b == cur) break;
                        int np_nxt = 0;
                        cur_nb = MLIR_GetRegionNumBlocks(ctx, reg);
                        for (size_t bi = 0; bi < cur_nb && np_nxt <= 1; bi++) {
                            MLIR_BlockHandle ob = MLIR_GetRegionBlock(ctx, reg, bi);
                            size_t ono = MLIR_GetBlockNumOps(ctx, ob);
                            for (size_t oi = 0; oi < ono; oi++) {
                                MLIR_OpHandle oop = MLIR_GetBlockOp(ctx, ob, oi);
                                size_t ons = MLIR_GetOpNumSuccessors(ctx, oop);
                                for (size_t os = 0; os < ons; os++)
                                    if (MLIR_GetOpSuccessor(ctx, oop, os) == nxt_b) np_nxt++;
                            }
                        }
                        if (np_nxt != 1) break;
                        cur = nxt_b;
                    }
                }
            }
        }

        // Emit in strictly descending chain length (4 -> 3 -> 2 -> 1 -> 0) so every block
        // in any longer chain is read BEFORE it is itself rewritten.
        for (int want_len = 4; want_len >= 0 && budget > 0; want_len--) {
            for (size_t i = 0; i < np; i++) {
                if (preds[i].len != want_len) continue;
                if (preds[i].add_cost > budget) break;
                budget -= preds[i].add_cost;
                MLIR_BlockHandle P = preds[i].P;
                size_t pn = MLIR_GetBlockNumOps(ctx, P);
                MLIR_EraseOp(ctx, MLIR_GetBlockOp(ctx, P, pn - 1));
                for (int c = 0; c < preds[i].len; c++)
                    a64_clone_guard_block(ctx, P, preds[i].chain[c], preds[i].inv[c]);

                // Constant-index DFA/switch folding: if `jrn` is set to a constant
                // `0 <= K < jspan` in `P` (and not clobbered before `JTAB`), fold
                // `[cmp jrn, #(jspan-1); b.hi def;] JTAB` directly into `b T[K]`!
                int32_t const_k = -1;
                if (jrn >= 0 && jrn < 31 && jspan > 0 &&
                    MLIR_GetOpNumSuccessors(ctx, jop) == (size_t)jspan) {
                    size_t pcur = MLIR_GetBlockNumOps(ctx, P);
                    for (size_t pi2 = pcur; pi2 > 0; ) {
                        pi2--;
                        MLIR_OpHandle pop = MLIR_GetBlockOp(ctx, P, pi2);
                        MLIR_OpType pt = MLIR_GetOpType(ctx, pop);
                        if (pt == OP_TYPE_AARCH64_MOVZ && MLIR_OpHasInlineI64(ctx, pop)) {
                            uint64_t mv = (uint64_t)MLIR_GetOpInlineI64(ctx, pop);
                            unsigned mrd = (unsigned)(mv & 63u);
                            unsigned mhw = (unsigned)((mv >> 24) & 63u);
                            bool is_movn = ((mv >> 31) & 1u) != 0;
                            uint32_t imm = (uint32_t)(mv >> 32);
                            if ((int32_t)mrd == jrn) {
                                if (!is_movn && mhw == 0 && (int64_t)imm < (int64_t)jspan)
                                    const_k = (int32_t)imm;
                                break;
                            }
                            continue;
                        }
                        int r = 0, wr = 0, rf = 0, wf = 0;
                        if (!a64_op_reg_flags(ctx, pop, jrn, &r, &wr, &rf, &wf, NULL) || wr)
                            break;
                    }
                    // Verify D's prefix ops (before optional `cmp jrn, #(jspan-1); b.hi`) don't clobber `jrn`.
                    if (const_k >= 0) {
                        size_t d_end = dn - 1;
                        if (d_end >= 2) {
                            MLIR_OpHandle cmp_op = MLIR_GetBlockOp(ctx, D, d_end - 2);
                            MLIR_OpHandle br_op  = MLIR_GetBlockOp(ctx, D, d_end - 1);
                            int32_t crn = -1, cimm = -1, bcond = -1;
                            if (MLIR_GetOpType(ctx, cmp_op) == OP_TYPE_AARCH64_CMP_IMM &&
                                MLIR_GetOpType(ctx, br_op) == OP_TYPE_AARCH64_B_COND &&
                                a64_attr_i(ctx, cmp_op, MLIR_KEY_RN, &crn) && crn == jrn &&
                                a64_attr_i(ctx, cmp_op, MLIR_KEY_IMM12, &cimm) && cimm == jspan - 1 &&
                                a64_attr_i(ctx, br_op, MLIR_KEY_COND, &bcond) && bcond == 8 /* HI */) {
                                d_end -= 2;
                            }
                        }
                        for (size_t k = 0; k < d_end; k++) {
                            int r = 0, wr = 0, rf = 0, wf = 0;
                            if (!a64_op_reg_flags(ctx, MLIR_GetBlockOp(ctx, D, k), jrn, &r, &wr, &rf, &wf, NULL) || wr) {
                                const_k = -1; break;
                            }
                        }
                        if (const_k >= 0) {
                            for (size_t k = 0; k < d_end; k++)
                                a64_clone_dispatch_op(ctx, P, MLIR_GetBlockOp(ctx, D, k), false);
                            emit_b(ctx, P, MLIR_GetOpSuccessor(ctx, jop, (size_t)const_k));
                            did_any = true;
                            continue;
                        }
                    }
                }

                for (size_t k = 0; k + 1 < dn; k++)
                    a64_clone_dispatch_op(ctx, P, MLIR_GetBlockOp(ctx, D, k), false);

                // Shared JTAB reference (imm12 = 0, single successor = owner).
                MLIR_NamedAttr attrs[2];
                attrs[0] = attr_i32(ctx, MLIR_KEY_RN, jrn);
                attrs[1] = attr_i32(ctx, MLIR_KEY_IMM12, 0);
                MLIR_OpSpec spec = {0};
                spec.type = OP_TYPE_AARCH64_JTAB;
                spec.attrs = attrs;
                spec.n_attrs = 2;
                spec.successors = &owner;
                spec.n_successors = 1;
                MLIR_AppendBlockOp(ctx, P, MLIR_CreateOpFromSpec(ctx, &spec));
                did_any = true;
            }
        }
    }
    free(preds);
    return did_any;
}

// Erase PROLOGUE and EPILOGUE in leaf functions that never touch sp, x29, x30,
// or perform a call; for stack-only leaf functions (touching sp but not x29/x30,
// with no calls/tail-calls), elide the fp/lr frame record (`stp/ldp x29, x30`).
static void elide_leaf_frame(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    if (g_a64_opt_level < 1 || getenv("TINYC_NO_LEAF_FRAME")) return;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    bool uses_sp = false;
    bool has_tail = false;
    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t no = MLIR_GetBlockNumOps(ctx, blk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
            MLIR_OpType t = MLIR_GetOpType(ctx, op);
            int32_t r0 = -1, r1 = -1, r2 = -1, r3 = -1;
            switch (t) {
            case OP_TYPE_AARCH64_PROLOGUE:
            case OP_TYPE_AARCH64_EPILOGUE:
            case OP_TYPE_AARCH64_RET:
            case OP_TYPE_AARCH64_B:
            case OP_TYPE_AARCH64_B_COND:
            case OP_TYPE_AARCH64_LABEL:
                break;
            case OP_TYPE_AARCH64_VOP:
                if (MLIR_OpHasInlineI64(ctx, op)) {
                    uint64_t vv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                    unsigned kind = (unsigned)((vv >> 24) & 63u);
                    unsigned vrn = (unsigned)((vv >> 6) & 63u);
                    if (kind == 1u || kind == 2u || kind == 3u || kind == 11u) {
                        if (vrn == 29u || vrn == 30u) return;
                        if (vrn == 31u) uses_sp = true;
                    }
                    if (kind == 10u) {
                        unsigned vrd = (unsigned)(vv & 63u);
                        if (vrd == 29u || vrd == 30u || vrn == 29u || vrn == 30u) return;
                        if (vrd == 31u || vrn == 31u) uses_sp = true;
                    }
                } else return;
                break;
            case OP_TYPE_AARCH64_FP_BINOP:
            case OP_TYPE_AARCH64_FP_UNOP:
            case OP_TYPE_AARCH64_FCMP:
                break;
            case OP_TYPE_AARCH64_BL: {
                // Tail call (`b callee`, MLIR_KEY_SF=true) leaves x30/sp untouched.
                MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SF);
                if (!sfa || !MLIR_GetAttributeBool(ctx, sfa)) return;
                has_tail = true;
                break;
            }
            case OP_TYPE_AARCH64_BLR: {
                // Indirect tail call (`br Xn`, SF=1) leaves x30/sp untouched.
                if (!MLIR_OpHasInlineI64(ctx, op)) return;
                uint64_t vv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                if (!((vv >> 30) & 1u)) return;
                unsigned brn = (unsigned)((vv >> 6) & 63u);
                if (brn == 29u || brn == 30u || brn == 31u) return;
                has_tail = true;
                break;
            }
            case OP_TYPE_AARCH64_CBZ:
            case OP_TYPE_AARCH64_CBNZ:
            case OP_TYPE_AARCH64_TBZ:
            case OP_TYPE_AARCH64_TBNZ:
                if (a64_attr_i(ctx, op, MLIR_KEY_RT, &r0) && (r0 == 29 || r0 == 30 || r0 == 31))
                    return;
                break;
            case OP_TYPE_AARCH64_JTAB:
                if (a64_attr_i(ctx, op, MLIR_KEY_RN, &r1) && (r1 == 29 || r1 == 30 || r1 == 31))
                    return;
                break;
            case OP_TYPE_AARCH64_ADD_IMM:
            case OP_TYPE_AARCH64_SUB_IMM:
                if (a64_attr_i(ctx, op, MLIR_KEY_RD, &r0)) {
                    if (r0 == 29 || r0 == 30) return;
                    if (r0 == 31) uses_sp = true;
                }
                if (a64_attr_i(ctx, op, MLIR_KEY_RN, &r1)) {
                    if (r1 == 29 || r1 == 30) return;
                    if (r1 == 31) uses_sp = true;
                }
                break;
            case OP_TYPE_AARCH64_LDR_W: case OP_TYPE_AARCH64_STR_W:
            case OP_TYPE_AARCH64_LDR_X: case OP_TYPE_AARCH64_STR_X:
            case OP_TYPE_AARCH64_LDRB_IMM: case OP_TYPE_AARCH64_STRB_IMM:
            case OP_TYPE_AARCH64_LDRH_IMM: case OP_TYPE_AARCH64_STRH_IMM:
            case OP_TYPE_AARCH64_LDR_W_REG: case OP_TYPE_AARCH64_STR_W_REG:
            case OP_TYPE_AARCH64_LDR_X_REG: case OP_TYPE_AARCH64_STR_X_REG:
            case OP_TYPE_AARCH64_LDRB_REG: case OP_TYPE_AARCH64_STRB_REG:
            case OP_TYPE_AARCH64_LDST_REGOFF:
            case OP_TYPE_AARCH64_LDP_X: case OP_TYPE_AARCH64_STP_X:
                if (a64_attr_i(ctx, op, MLIR_KEY_RN, &r1)) {
                    if (r1 == 29 || r1 == 30) return;
                    if (r1 == 31) uses_sp = true;
                }
                if (a64_attr_i(ctx, op, MLIR_KEY_RT, &r0) && (r0 == 29 || r0 == 30))
                    return;
                if (a64_attr_i(ctx, op, MLIR_KEY_RM, &r2) && (r2 == 29 || r2 == 30))
                    return;
                break;
            case OP_TYPE_AARCH64_MOVZ: case OP_TYPE_AARCH64_MOVK:
            case OP_TYPE_AARCH64_MOV_X: case OP_TYPE_AARCH64_ADRP_DATA:
            case OP_TYPE_AARCH64_ADD_DATA_LO:
            case OP_TYPE_AARCH64_ADD_REG: case OP_TYPE_AARCH64_SUB_REG:
            case OP_TYPE_AARCH64_MUL: case OP_TYPE_AARCH64_MSUB:
            case OP_TYPE_AARCH64_SMULH: case OP_TYPE_AARCH64_UMULH:
            case OP_TYPE_AARCH64_SDIV: case OP_TYPE_AARCH64_UDIV:
            case OP_TYPE_AARCH64_AND_REG: case OP_TYPE_AARCH64_ORR_REG:
            case OP_TYPE_AARCH64_EOR_REG: case OP_TYPE_AARCH64_LOGIC_IMM:
            case OP_TYPE_AARCH64_AND_IMM:
            case OP_TYPE_AARCH64_LSL_REG: case OP_TYPE_AARCH64_LSR_REG:
            case OP_TYPE_AARCH64_ASR_REG:
            case OP_TYPE_AARCH64_LSL_IMM: case OP_TYPE_AARCH64_LSR_IMM:
            case OP_TYPE_AARCH64_ASR_IMM:
            case OP_TYPE_AARCH64_SXTW: case OP_TYPE_AARCH64_SXTB:
            case OP_TYPE_AARCH64_SXTH: case OP_TYPE_AARCH64_UXTW:
            case OP_TYPE_AARCH64_CMP_REG: case OP_TYPE_AARCH64_CMP_IMM:
            case OP_TYPE_AARCH64_CSET: case OP_TYPE_AARCH64_CSEL:
            case OP_TYPE_AARCH64_FMOV_GP_V: case OP_TYPE_AARCH64_FP_CVT:
                if (a64_attr_i(ctx, op, MLIR_KEY_RD, &r0) && (r0 == 29 || r0 == 30)) return;
                if (a64_attr_i(ctx, op, MLIR_KEY_RN, &r1) && (r1 == 29 || r1 == 30)) return;
                if (t != OP_TYPE_AARCH64_LOGIC_IMM &&
                    a64_attr_i(ctx, op, MLIR_KEY_RM, &r2) && (r2 == 29 || r2 == 30)) return;
                if (t == OP_TYPE_AARCH64_MSUB &&
                    a64_attr_i(ctx, op, MLIR_KEY_RA, &r3) && (r3 == 29 || r3 == 30)) return;
                break;
            default:
                return; // SVC, BRK, STR_X_PRE, LDR_X_POST, etc.
            }
        }
    }
    if (!uses_sp) {
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
            for (size_t i = 0; i < MLIR_GetBlockNumOps(ctx, blk); ) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
                MLIR_OpType t = MLIR_GetOpType(ctx, op);
                if (t == OP_TYPE_AARCH64_PROLOGUE || t == OP_TYPE_AARCH64_EPILOGUE) {
                    MLIR_EraseOp(ctx, op);
                    continue;
                }
                i++;
            }
        }
    } else if (!has_tail) {
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t no = MLIR_GetBlockNumOps(ctx, blk);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blk, i);
                MLIR_OpType t = MLIR_GetOpType(ctx, op);
                if ((t == OP_TYPE_AARCH64_PROLOGUE || t == OP_TYPE_AARCH64_EPILOGUE) &&
                    MLIR_OpHasInlineI64(ctx, op)) {
                    uint64_t pv = (uint64_t)MLIR_GetOpInlineI64(ctx, op);
                    MLIR_RewriteVoidInlineI64(ctx, op, t, (int64_t)(pv | (1ull << 30)));
                }
            }
        }
    }
}

// True if value `v` is an integer constant equal to `want`.
static bool operand_is_const_val(LowerCtx *L, MLIR_ValueHandle v, int64_t want) {
    int64_t cv; uint8_t c64;
    return L->cm && cm_get(L->cm, v, &cv, &c64) && cv == want;
}

// Branch-condition fusion plan for an llvm.cond_br terminator. tinyC lowers a
// comparison condition as `icmp <pred>` -> `select(.,1,0)` -> `icmp ne(.,0)`
// -> cond_br, ~10 instructions where `cmp; b.<cond>` suffices. We walk the
// condition backward through the redundant boolean ops (each used exactly once
// and defined in this block) to a genuine comparison "root" icmp, accumulating
// a branch-sense inversion, then emit the root as a bare `cmp` and let the
// terminator branch directly on the resulting NZCV flags.
typedef struct {
    bool          fuse;   // valid plan?
    MLIR_OpHandle root;   // icmp lowered cmp-only
    uint8_t       cond;   // ARM cond code for the b.cond (inversion applied)
    // Zero-test fast path: the root is a `icmp eq/ne(x,0)` whose `x` is not
    // further fusible. Instead of `cmp x,#0; b.cond` emit a single `cbz`/`cbnz`
    // on `x` (no flags needed). `root` still names the icmp (skipped, emits
    // nothing); the terminator materialises `zt_val` and branches.
    bool             zt;
    MLIR_ValueHandle zt_val;  // the value `x` tested against zero
    bool             zt_sf;   // 64-bit form (x is i64/ptr) ?
    bool             zt_nz;   // true -> cbnz/tbnz (branch if non-zero); false -> cbz/tbz
    int              tb_bit;  // >= 0 -> emit tbz/tbnz testing bit `tb_bit` of `zt_val`
} FusePlan;

static FusePlan analyze_cond_fusion(LowerCtx *L, MLIR_OpHandle term,
                                    MLIR_BlockHandle sblk, SlotMap *uc,
                                    SlotMap *skipset_out) {
    FusePlan p = { false, MLIR_INVALID_HANDLE, 0,
                   false, MLIR_INVALID_HANDLE, false, false, -1 };
    MLIR_ValueHandle cur = MLIR_GetOpOperand(L->ctx, term, 0);
    int inv = 0;
    MLIR_ValueHandle tmpskip[8];
    int n_skip = 0;
    MLIR_OpHandle root = MLIR_INVALID_HANDLE;
    uint8_t root_cond = 0;
    for (int step = 0; step < 8; step++) {
        int32_t c;
        if (!sm_get(uc, cur, &c) || c != 1) break;   // used only by the chain
        MLIR_OpHandle D = MLIR_GetValueDefiningOp(L->ctx, cur);
        if (D == MLIR_INVALID_HANDLE) break;          // block arg / cross-block
        MLIR_OpType dn_ty = MLIR_GetOpType(L->ctx, D);
        if (dn_ty == OP_TYPE_LLVM_ICMP) {
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(L->ctx, D, MLIR_KEY_PREDICATE);
            if (pa == MLIR_INVALID_HANDLE) break;
            int64_t pred = MLIR_GetAttributeInteger(L->ctx, pa);
            bool z1 = operand_is_const_val(L, MLIR_GetOpOperand(L->ctx, D, 1), 0);
            bool z0 = operand_is_const_val(L, MLIR_GetOpOperand(L->ctx, D, 0), 0);
            if ((pred == 0 || pred == 1) && (z0 || z1)) {
                // Redundant zero-test icmp eq/ne (x,0). Forward to x (eq == !x)
                // only when x continues a fusible chain (select/icmp used once
                // in this block). Otherwise emit a single `cbz`/`cbnz` on x
                // (one instruction, no cmp), with the operand width taken from
                // x's type.
                MLIR_ValueHandle x = z1 ? MLIR_GetOpOperand(L->ctx, D, 0)
                                        : MLIR_GetOpOperand(L->ctx, D, 1);
                MLIR_OpHandle XD = MLIR_GetValueDefiningOp(L->ctx, x);
                int32_t xc;
                bool x_is_zext_i1 = false;
                if (XD != MLIR_INVALID_HANDLE && MLIR_GetOpType(L->ctx, XD) == OP_TYPE_LLVM_ZEXT) {
                    MLIR_TypeHandle zt = MLIR_GetValueType(L->ctx, MLIR_GetOpOperand(L->ctx, XD, 0));
                    x_is_zext_i1 = (MLIR_GetTypeKind(L->ctx, zt) == MLIR_TYPE_KIND_INTEGER &&
                                    MLIR_GetTypeWidth(L->ctx, zt) == 1);
                }
                bool x_fusible = XD != MLIR_INVALID_HANDLE &&
                    sm_get(uc, x, &xc) && xc == 1 &&
                    (MLIR_GetOpType(L->ctx, XD) == OP_TYPE_LLVM_SELECT ||
                     MLIR_GetOpType(L->ctx, XD) == OP_TYPE_LLVM_ICMP ||
                     MLIR_GetOpType(L->ctx, XD) == OP_TYPE_LLVM_FCMP ||
                     x_is_zext_i1);
                if (x_fusible) {
                    if (pred == 0) inv ^= 1;
                    if (n_skip >= 8) break;
                    tmpskip[n_skip++] = cur;
                    cur = x;
                    continue;
                }
                int cc0 = icmp_pred_to_cond(pred);  // eq->EQ(0), ne->NE(1)
                if (cc0 < 0) break;
                root = D;
                root_cond = (uint8_t)(inv ? (cc0 ^ 1) : cc0);
                if (!getenv("TINYC_NO_ZEROTEST_CBZ")) {
                    p.zt     = true;
                    p.zt_val = x;
                    p.zt_sf  = type_is_gp64(L->ctx, x);
                    p.zt_nz  = (root_cond == 1);  // NE -> cbnz ; EQ -> cbz
                    p.tb_bit = -1;
                    // Single-bit test `(base & (1 << bit)) ==/!= 0` -> `tbz`/`tbnz`.
                    if (XD != MLIR_INVALID_HANDLE &&
                        MLIR_GetOpType(L->ctx, XD) == OP_TYPE_LLVM_AND &&
                        MLIR_GetOpParentBlock(L->ctx, XD) == sblk &&
                        sm_get(uc, x, &xc) && xc == 1 && n_skip < 8 && L->cm) {
                        MLIR_ValueHandle a0 = MLIR_GetOpOperand(L->ctx, XD, 0);
                        MLIR_ValueHandle a1 = MLIR_GetOpOperand(L->ctx, XD, 1);
                        int64_t mask = 0; uint8_t m64 = 0;
                        MLIR_ValueHandle base_v = MLIR_INVALID_HANDLE;
                        if (cm_get(L->cm, a1, &mask, &m64)) base_v = a0;
                        else if (cm_get(L->cm, a0, &mask, &m64)) base_v = a1;
                        uint64_t um = (uint64_t)mask;
                        if (!p.zt_sf) um &= 0xffffffffull;
                        if (base_v != MLIR_INVALID_HANDLE && um != 0 && (um & (um - 1)) == 0) {
                            int bit = 0;
                            while (((um >> bit) & 1ull) == 0) bit++;
                            if (bit < (p.zt_sf ? 64 : 32)) {
                                // Ensure no non-constant op lies between XD and root so base_v's
                                // register cannot be clobbered before the branch.
                                size_t bno = MLIR_GetBlockNumOps(L->ctx, sblk);
                                bool adj = false;
                                size_t ri = bno;
                                for (size_t k = 0; k < bno; k++)
                                    if (MLIR_GetBlockOp(L->ctx, sblk, k) == D) { ri = k; break; }
                                if (ri < bno) {
                                    for (size_t k = ri; k-- > 0; ) {
                                        MLIR_OpHandle ko = MLIR_GetBlockOp(L->ctx, sblk, k);
                                        if (ko == XD) { adj = true; break; }
                                        int64_t _cv; uint8_t _c64;
                                        if (MLIR_GetOpType(L->ctx, ko) != OP_TYPE_LLVM_MLIR_CONSTANT &&
                                            !const_int_val(L->ctx, ko, &_cv, &_c64))
                                            break;
                                    }
                                }
                                if (adj) {
                                    p.zt_val = base_v;
                                    p.tb_bit = bit;
                                    tmpskip[n_skip++] = x;
                                }
                            }
                        }
                    }
                }
                break;
            }
            int cc = icmp_pred_to_cond(pred);
            if (cc < 0) break;
            root = D;
            root_cond = (uint8_t)(inv ? (cc ^ 1) : cc);
            break;
        } else if (dn_ty == OP_TYPE_LLVM_FCMP) {
            MLIR_AttributeHandle pa = MLIR_GetOpAttr(L->ctx, D, MLIR_KEY_PREDICATE);
            if (pa == MLIR_INVALID_HANDLE) break;
            int cc = fcmp_pred_to_cond(MLIR_GetAttributeInteger(L->ctx, pa));
            if (cc < 0) break;
            root = D;
            root_cond = (uint8_t)(inv ? (cc ^ 1) : cc);
            break;
        } else if (dn_ty == OP_TYPE_LLVM_ZEXT) {
            MLIR_ValueHandle z0 = MLIR_GetOpOperand(L->ctx, D, 0);
            MLIR_TypeHandle zt = MLIR_GetValueType(L->ctx, z0);
            if (MLIR_GetTypeKind(L->ctx, zt) != MLIR_TYPE_KIND_INTEGER ||
                MLIR_GetTypeWidth(L->ctx, zt) != 1)
                break;
            if (n_skip >= 8) break;
            tmpskip[n_skip++] = cur;
            cur = z0;
            continue;
        } else if (dn_ty == OP_TYPE_LLVM_SELECT) {
            int64_t tv, fv; uint8_t t64, f64;
            if (!(L->cm && cm_get(L->cm, MLIR_GetOpOperand(L->ctx, D, 1), &tv, &t64)
                       && cm_get(L->cm, MLIR_GetOpOperand(L->ctx, D, 2), &fv, &f64)))
                break;
            if (tv == 1 && fv == 0) { /* sense unchanged */ }
            else if (tv == 0 && fv == 1) { inv ^= 1; }
            else break;
            if (n_skip >= 8) break;
            tmpskip[n_skip++] = cur;
            cur = MLIR_GetOpOperand(L->ctx, D, 0);
            continue;
        }
        break;
    }
    if (root == MLIR_INVALID_HANDLE) return p;
    // Positional check: between `root` and the terminator every op must be a
    // skipped chain op or an llvm.mlir.constant (both emit nothing), so the
    // root cmp's NZCV flags reach the branch. Also confirms root is in sblk.
    size_t no = MLIR_GetBlockNumOps(L->ctx, sblk);
    bool reached = false;
    for (size_t i = no - 1; i > 0; ) {
        i--;
        MLIR_OpHandle o = MLIR_GetBlockOp(L->ctx, sblk, i);
        if (o == root) { reached = true; break; }
        if (MLIR_GetOpType(L->ctx, o) == OP_TYPE_LLVM_MLIR_CONSTANT) continue;
        {
            int64_t _cv; uint8_t _c64;
            if (const_int_val(L->ctx, o, &_cv, &_c64)) continue;
        }
        bool is_skip = false;
        if (MLIR_GetOpNumResults(L->ctx, o) == 1) {
            MLIR_ValueHandle rv = MLIR_GetOpResult(L->ctx, o, 0);
            for (int k = 0; k < n_skip; k++)
                if (tmpskip[k] == rv) { is_skip = true; break; }
        }
        if (!is_skip) return p;   // a flag-clobbering op intervenes
    }
    if (!reached) return p;
    for (int k = 0; k < n_skip; k++) sm_put(skipset_out, tmpskip[k], 1);
    // Zero-test: the root icmp itself emits nothing (the terminator does the
    // cbz/cbnz on x), so skip it entirely rather than lowering it cmp-only.
    if (p.zt) sm_put(skipset_out, MLIR_GetOpResult(L->ctx, root, 0), 1);
    p.fuse = true;
    p.root = root;
    p.cond = root_cond;
    return p;
}

static bool a64_int_const(MLIR_Context *ctx, MLIR_ValueHandle v, int64_t *out) {
    MLIR_OpHandle d = MLIR_GetValueDefiningOp(ctx, v);
    if (d == MLIR_INVALID_HANDLE) return false;
    if (MLIR_GetOpType(ctx, d) == OP_TYPE_LLVM_MLIR_ZERO) {
        MLIR_TypeKind k = MLIR_GetTypeKind(ctx, MLIR_GetValueType(ctx, v));
        if (k == MLIR_TYPE_KIND_INTEGER || k == MLIR_TYPE_KIND_LLVM_POINTER) {
            *out = 0;
            return true;
        }
        return false;
    }
    if (MLIR_GetOpType(ctx, d) != OP_TYPE_LLVM_MLIR_CONSTANT)
        return false;
    MLIR_AttributeHandle a = MLIR_GetOpAttr(ctx, d, MLIR_KEY_VALUE);
    if (a == MLIR_INVALID_HANDLE) return false;
    MLIR_AttrKind k = MLIR_GetAttributeKind(ctx, a);
    if (k != MLIR_ATTR_KIND_INTEGER && k != MLIR_ATTR_KIND_BOOL) return false;
    *out = MLIR_GetAttributeInteger(ctx, a);
    return true;
}

static int a64_src_index(MLIR_BlockHandle *src, size_t n, MLIR_BlockHandle h) {
    for (size_t i = 0; i < n; i++) if (src[i] == h) return (int)i;
    return -1;
}

// Dense switch: a chain of `icmp eq (v, C) -> cond_br` blocks. Emit one
// compare, a b.hi to the default, and an indirect jump through a table.
// Compare-only blocks are marked in skip_blk. Returns false without
// emitting anything when the block is not such a chain.
static bool try_emit_jtab(LowerCtx *L, MLIR_BlockHandle sb,
                          MLIR_BlockHandle *src_blks, MLIR_BlockHandle *out_blks,
                          size_t n_blocks, uint8_t *skip_blk, size_t self_i) {
    if (g_a64_opt_level < 2 || getenv("TINYC_NO_JTAB")) return false;
    MLIR_Context *ctx = L->ctx;
    size_t no = MLIR_GetBlockNumOps(ctx, sb);
    if (no < 2) return false;
    MLIR_OpHandle term = MLIR_GetBlockOp(ctx, sb, no - 1);
    if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_COND_BR) return false;
    if (MLIR_GetOpNumOperands(ctx, term) < 1) return false;
    if (MLIR_GetOpNumSuccessorOperands(ctx, term, 1) != 0) return false;

    MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, term, 0);
    MLIR_OpHandle icmp = MLIR_GetValueDefiningOp(ctx, cond);
    if (icmp == MLIR_INVALID_HANDLE ||
        MLIR_GetOpType(ctx, icmp) != OP_TYPE_LLVM_ICMP) return false;
    MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, icmp, MLIR_KEY_PREDICATE);
    if (!pa || MLIR_GetAttributeInteger(ctx, pa) != 0) return false;
    MLIR_ValueHandle a0 = MLIR_GetOpOperand(ctx, icmp, 0);
    MLIR_ValueHandle a1 = MLIR_GetOpOperand(ctx, icmp, 1);
    MLIR_ValueHandle sw = MLIR_INVALID_HANDLE;
    int64_t c0 = 0;
    if (a64_int_const(ctx, a1, &c0)) sw = a0;
    else if (a64_int_const(ctx, a0, &c0)) sw = a1;
    else return false;

    int t0 = a64_src_index(src_blks, n_blocks, MLIR_GetOpSuccessor(ctx, term, 0));
    int f0 = a64_src_index(src_blks, n_blocks, MLIR_GetOpSuccessor(ctx, term, 1));
    if (t0 < 0 || f0 < 0) return false;

    int64_t vals[512];
    int tgts[512];
    MLIR_OpHandle cterms[512];
    int chain[512];
    size_t n_cases = 1, n_chain = 0;
    vals[0] = c0;
    tgts[0] = t0;
    cterms[0] = term;
    MLIR_OpHandle def_term = term;
    int cur = f0;
    while (cur >= 0 && (size_t)cur != self_i && n_cases < 512) {
        bool seen = false;
        for (size_t q = 0; q < n_chain; q++) if (chain[q] == cur) { seen = true; break; }
        if (seen) break;
        if ((size_t)cur <= self_i) break;
        MLIR_BlockHandle cb = src_blks[cur];
        if (MLIR_GetBlockNumPredecessors(ctx, cb) != 1) break;
        if (MLIR_GetBlockNumArgs(ctx, cb) != 0) break;
        size_t cno = MLIR_GetBlockNumOps(ctx, cb);
        if (cno < 2) break;
        MLIR_OpHandle cterm = MLIR_GetBlockOp(ctx, cb, cno - 1);
        if (MLIR_GetOpType(ctx, cterm) != OP_TYPE_LLVM_COND_BR) break;
        MLIR_ValueHandle ccond = MLIR_GetOpOperand(ctx, cterm, 0);
        // Ensure no successor operand references the local compare result.
        bool ref_ccond = false;
        for (size_t si = 0; si < 2 && !ref_ccond; si++) {
            size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, cterm, si);
            for (size_t oi = 0; oi < nso; oi++)
                if (MLIR_GetOpSuccessorOperand(ctx, cterm, si, oi) == ccond) { ref_ccond = true; break; }
        }
        if (ref_ccond) break;
        bool okb = true;
        int n_icmp = 0;
        for (size_t oi = 0; oi + 1 < cno; oi++) {
            MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, cb, oi);
            MLIR_OpType ot = MLIR_GetOpType(ctx, cop);
            if (ot == OP_TYPE_LLVM_MLIR_CONSTANT || ot == OP_TYPE_LLVM_MLIR_ZERO)
                continue;
            if (ot == OP_TYPE_LLVM_ICMP && MLIR_GetOpNumResults(ctx, cop) == 1 &&
                MLIR_GetOpResult(ctx, cop, 0) == ccond) {
                n_icmp++;
                continue;
            }
            okb = false;
            break;
        }
        if (!okb || n_icmp != 1) break;
        MLIR_OpHandle cicmp = MLIR_GetValueDefiningOp(ctx, ccond);
        if (cicmp == MLIR_INVALID_HANDLE ||
            MLIR_GetOpType(ctx, cicmp) != OP_TYPE_LLVM_ICMP) break;
        MLIR_AttributeHandle cpa = MLIR_GetOpAttr(ctx, cicmp, MLIR_KEY_PREDICATE);
        if (!cpa || MLIR_GetAttributeInteger(ctx, cpa) != 0) break;
        MLIR_ValueHandle ca0 = MLIR_GetOpOperand(ctx, cicmp, 0);
        MLIR_ValueHandle ca1 = MLIR_GetOpOperand(ctx, cicmp, 1);
        int64_t cv = 0;
        MLIR_ValueHandle csw = MLIR_INVALID_HANDLE;
        if (a64_int_const(ctx, ca1, &cv)) csw = ca0;
        else if (a64_int_const(ctx, ca0, &cv)) csw = ca1;
        else break;
        if (csw != sw) break;
        int ct = a64_src_index(src_blks, n_blocks, MLIR_GetOpSuccessor(ctx, cterm, 0));
        int cf = a64_src_index(src_blks, n_blocks, MLIR_GetOpSuccessor(ctx, cterm, 1));
        if (ct < 0 || cf < 0) break;
        chain[n_chain++] = cur;
        vals[n_cases] = cv;
        tgts[n_cases] = ct;
        cterms[n_cases] = cterm;
        n_cases++;
        def_term = cterm;
        cur = cf;
        if (MLIR_GetOpNumSuccessorOperands(ctx, cterm, 1) != 0) break;
    }
    if (n_cases < 6 || cur < 0) return false;
    int64_t min_c = vals[0], max_c = vals[0];
    for (size_t i = 1; i < n_cases; i++) {
        if (vals[i] < min_c) min_c = vals[i];
        if (vals[i] > max_c) max_c = vals[i];
    }
    if (max_c < min_c) return false;
    uint64_t span64 = (uint64_t)max_c - (uint64_t)min_c + 1u;
    if (span64 < 6 || span64 > 512) return false;
    // Small switches in non-loop functions (e.g. serial-type dispatch in
    // `vdbeRecordCompareInt`, char-class dispatch in Lua `match_class`) are
    // faster as direct conditional branches than a jump table (avoids `.text`
    // data load + indirect `br x16` latency/mispredicts).
    if (span64 <= 12) {
        bool fn_has_loop = false;
        for (size_t bi = 0; bi < n_blocks && !fn_has_loop; bi++) {
            MLIR_BlockHandle bb = src_blks[bi];
            size_t bno = MLIR_GetBlockNumOps(ctx, bb);
            if (bno == 0) continue;
            MLIR_OpHandle bt = MLIR_GetBlockOp(ctx, bb, bno - 1);
            size_t bns = MLIR_GetOpNumSuccessors(ctx, bt);
            for (size_t si = 0; si < bns; si++) {
                int ti = a64_src_index(src_blks, n_blocks, MLIR_GetOpSuccessor(ctx, bt, si));
                if (ti >= 0 && (size_t)ti <= bi) { fn_has_loop = true; break; }
            }
        }
        if (!fn_has_loop) return false;
    }
    if ((uint64_t)n_cases * 2u < span64) return false;
    if (min_c > 4095 || min_c < -4095) return false;
    for (size_t i = 0; i < n_cases; i++) {
        for (size_t q = 0; q < n_chain; q++)
            if (tgts[i] == chain[q]) return false;
    }

    MLIR_TypeHandle sty = MLIR_GetValueType(ctx, sw);
    bool sf = MLIR_GetTypeKind(ctx, sty) == MLIR_TYPE_KIND_INTEGER &&
              MLIR_GetTypeWidth(ctx, sty) > 32;
    // If `sw` is provably bounded to [0, bound-1] (e.g. `inst & 0x7f` -> 0..127),
    // pad the jump table to `bound` with `def` and elide `cmp + b.hi` on every dispatch!
    bool elide_bounds = false;
    if (min_c == 0 && !sf) {
        uint64_t bound = 0;
        MLIR_OpHandle sdef = MLIR_GetValueDefiningOp(ctx, sw);
        if (sdef != MLIR_INVALID_HANDLE) {
            MLIR_OpType sot = MLIR_GetOpType(ctx, sdef);
            if (sot == OP_TYPE_LLVM_AND && MLIR_GetOpNumOperands(ctx, sdef) == 2) {
                int64_t mc = 0;
                if (a64_int_const(ctx, MLIR_GetOpOperand(ctx, sdef, 1), &mc) && mc > 0 && mc <= 255)
                    bound = (uint64_t)mc + 1u;
                else if (a64_int_const(ctx, MLIR_GetOpOperand(ctx, sdef, 0), &mc) && mc > 0 && mc <= 255)
                    bound = (uint64_t)mc + 1u;
            } else if (sot == OP_TYPE_LLVM_LSHR && MLIR_GetOpNumOperands(ctx, sdef) == 2) {
                int64_t sh = 0;
                uint32_t w = MLIR_GetTypeWidth(ctx, sty);
                if (w <= 32 && a64_int_const(ctx, MLIR_GetOpOperand(ctx, sdef, 1), &sh) &&
                    sh >= (int64_t)w - 8 && sh < (int64_t)w)
                    bound = 1ull << ((uint32_t)w - (uint32_t)sh);
            } else if (sot == OP_TYPE_LLVM_ZEXT && MLIR_GetOpNumOperands(ctx, sdef) == 1) {
                MLIR_TypeHandle it = MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, sdef, 0));
                if (MLIR_GetTypeKind(ctx, it) == MLIR_TYPE_KIND_INTEGER &&
                    MLIR_GetTypeWidth(ctx, it) <= 8)
                    bound = 1ull << MLIR_GetTypeWidth(ctx, it);
            } else if (sot == OP_TYPE_LLVM_LOAD && MLIR_GetTypeKind(ctx, sty) == MLIR_TYPE_KIND_INTEGER &&
                       MLIR_GetTypeWidth(ctx, sty) <= 8) {
                bound = 1ull << MLIR_GetTypeWidth(ctx, sty);
            }
        }
        if (bound >= span64 && bound <= 256 && (bound - span64) <= 128) {
            span64 = bound;
            elide_bounds = true;
        }
    }
    MLIR_BlockHandle head_blk = L->cur;
    MLIR_BlockHandle def = out_blks[cur];
    if (MLIR_GetOpNumSuccessorOperands(ctx, def_term, 1) != 0) {
        MLIR_BlockHandle dtr = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, L->out_region, dtr);
        L->cur = dtr;
        emit_edge_copies(L, def_term, 1);
        L->cur = head_blk;
        if (!L->ok) return false;
        emit_b(ctx, dtr, def);
        def = dtr;
    }

    MLIR_BlockHandle *suc = (MLIR_BlockHandle *)malloc(span64 * sizeof(MLIR_BlockHandle));
    for (uint32_t k = 0; k < span64; k++) suc[k] = def;
    for (size_t i = 0; i < n_cases; i++) {
        uint32_t idx = (uint32_t)(vals[i] - min_c);
        if (suc[idx] != def) continue; // preserve earlier case if duplicate
        MLIR_BlockHandle dst = out_blks[tgts[i]];
        if (MLIR_GetOpNumSuccessorOperands(ctx, cterms[i], 0) != 0) {
            MLIR_BlockHandle tr = MLIR_CreateBlock(ctx);
            MLIR_AppendRegionBlock(ctx, L->out_region, tr);
            L->cur = tr;
            emit_edge_copies(L, cterms[i], 0);
            L->cur = head_blk;
            if (!L->ok) { free(suc); return false; }
            emit_b(ctx, tr, dst);
            dst = tr;
        }
        suc[idx] = dst;
    }

    uint8_t rs = 9;
    if (min_c == 0) {
        rs = use_val(L, sw, 9);
        if (!L->ok) { free(suc); return false; }
    } else {
        if (!mat_into(L, sw, 9)) { free(suc); return false; }
        if (min_c > 0)
            emit_sub_imm(ctx, L->cur, 9, 9, (uint16_t)min_c, sf);
        else
            emit_add_imm(ctx, L->cur, 9, 9, (uint16_t)(-min_c), sf);
    }
    if (!elide_bounds) {
        emit_cmp_imm(ctx, L->cur, rs, (uint16_t)(span64 - 1u), sf);
        emit_bcond(ctx, L->cur, 8 /* HI */, def);
    }
    MLIR_NamedAttr attrs[2];
    attrs[0] = attr_i32(ctx, MLIR_KEY_RN, rs);
    attrs[1] = attr_i32(ctx, MLIR_KEY_IMM12, (int64_t)span64);
    MLIR_OpSpec spec = {0};
    spec.type = OP_TYPE_AARCH64_JTAB;
    spec.attrs = attrs;
    spec.n_attrs = 2;
    spec.successors = suc;
    spec.n_successors = (uint32_t)span64;
    MLIR_AppendBlockOp(ctx, L->cur, MLIR_CreateOpFromSpec(ctx, &spec));
    free(suc);
    for (size_t q = 0; q < n_chain; q++) skip_blk[chain[q]] = 1;
    return true;
}

// A header that is purely `cmp; b.cond T; b F` or `cbz/cbnz T; b F`, targeted
// by a loop backedge `b Header`, executes two branches per iteration. Copy the
// header test onto the backedge latch so the loop closes with one branch.
// The header itself stays intact for the first entry.
static void rotate_simple_latch(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    if (getenv("TINYC_NO_ROTATE") != NULL) return;
    size_t n = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t i = 0; i < n; i++) {
        MLIR_BlockHandle hdr = MLIR_GetRegionBlock(ctx, reg, i);
        size_t hn = MLIR_GetBlockNumOps(ctx, hdr);
        bool is_cb = false;
        MLIR_OpHandle cmp = MLIR_INVALID_HANDLE, bc = MLIR_INVALID_HANDLE, jmp = MLIR_INVALID_HANDLE;
        MLIR_OpType cty = (MLIR_OpType)0, bty = (MLIR_OpType)0;
        int32_t cond = 0, cbrt = 0;
        bool cbsf = false;
        if (hn == 3) {
            cmp = MLIR_GetBlockOp(ctx, hdr, 0);
            bc  = MLIR_GetBlockOp(ctx, hdr, 1);
            jmp = MLIR_GetBlockOp(ctx, hdr, 2);
            cty = MLIR_GetOpType(ctx, cmp);
            if (cty != OP_TYPE_AARCH64_CMP_IMM && cty != OP_TYPE_AARCH64_CMP_REG) continue;
            if (MLIR_GetOpType(ctx, bc) != OP_TYPE_AARCH64_B_COND) continue;
            if (MLIR_GetOpType(ctx, jmp) != OP_TYPE_AARCH64_B) continue;
            if (!MLIR_OpHasInlineI64(ctx, cmp)) continue;
            if (!a64_attr_i(ctx, bc, MLIR_KEY_COND, &cond)) continue;
        } else if (hn == 2) {
            bc  = MLIR_GetBlockOp(ctx, hdr, 0);
            jmp = MLIR_GetBlockOp(ctx, hdr, 1);
            bty = MLIR_GetOpType(ctx, bc);
            if (bty != OP_TYPE_AARCH64_CBZ && bty != OP_TYPE_AARCH64_CBNZ) continue;
            if (MLIR_GetOpType(ctx, jmp) != OP_TYPE_AARCH64_B) continue;
            if (!a64_attr_i(ctx, bc, MLIR_KEY_RT, &cbrt)) continue;
            MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, bc, MLIR_KEY_SF);
            cbsf = sfa ? MLIR_GetAttributeBool(ctx, sfa) : false;
            is_cb = true;
        } else {
            continue;
        }
        if (MLIR_GetOpNumSuccessors(ctx, bc) != 1) continue;
        if (MLIR_GetOpNumSuccessors(ctx, jmp) != 1) continue;
        MLIR_BlockHandle t_blk = MLIR_GetOpSuccessor(ctx, bc, 0);
        MLIR_BlockHandle f_blk = MLIR_GetOpSuccessor(ctx, jmp, 0);
        if (t_blk == hdr || f_blk == hdr || t_blk == f_blk) continue;

        // Rotate up to 4 backedge latches (block index > i) that end in `b hdr`.
        int rotated = 0;
        for (size_t j = i + 1; j < n && rotated < 4; j++) {
            MLIR_BlockHandle latch = MLIR_GetRegionBlock(ctx, reg, j);
            size_t bn = MLIR_GetBlockNumOps(ctx, latch);
            if (bn < 1) continue;
            MLIR_OpHandle back = MLIR_GetBlockOp(ctx, latch, bn - 1);
            if (MLIR_GetOpType(ctx, back) != OP_TYPE_AARCH64_B) continue;
            if (MLIR_GetOpNumSuccessors(ctx, back) != 1) continue;
            if (MLIR_GetOpSuccessor(ctx, back, 0) != hdr) continue;
            bool flip = (latch == f_blk);
            MLIR_EraseOp(ctx, back);
            if (!is_cb) {
                emit_i64(ctx, latch, cty, (uint64_t)MLIR_GetOpInlineI64(ctx, cmp));
                if (flip) {
                    emit_bcond(ctx, latch, (uint8_t)(cond ^ 1), f_blk);
                    emit_b(ctx, latch, t_blk);
                } else {
                    emit_bcond(ctx, latch, (uint8_t)cond, t_blk);
                    emit_b(ctx, latch, f_blk);
                }
            } else {
                bool want_nz = (bty == OP_TYPE_AARCH64_CBNZ) ^ flip;
                MLIR_BlockHandle dst_c = flip ? f_blk : t_blk;
                MLIR_BlockHandle dst_f = flip ? t_blk : f_blk;
                if (want_nz) emit_cbnz(ctx, latch, (uint8_t)cbrt, cbsf, dst_c);
                else         emit_cbz(ctx, latch, (uint8_t)cbrt, cbsf, dst_c);
                emit_b(ctx, latch, dst_f);
            }
            rotated++;
        }
    }
}

// Place the untaken edge of a conditional immediately after the branch so the
// unconditional `b` is deleted as a fallthrough. The taken edge stays a
// `b.cond`. Both edges were explicit branches before this, so the untaken
// path loses one jump and the taken path is unchanged.
static void prefer_false_fallthrough(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    if (getenv("TINYC_NO_FALSEFALL") != NULL) return;
    size_t n = MLIR_GetRegionNumBlocks(ctx, reg);
    if (n < 3) return;
    MLIR_BlockHandle *snap = (MLIR_BlockHandle *)malloc(n * sizeof(MLIR_BlockHandle));
    if (!snap) return;
    for (size_t i = 0; i < n; i++) snap[i] = MLIR_GetRegionBlock(ctx, reg, i);
    MLIR_BlockHandle entry = snap[0];
    for (size_t i = 0; i < n; i++) {
        MLIR_BlockHandle blk = snap[i];
        size_t no = MLIR_GetBlockNumOps(ctx, blk);
        if (no < 2) continue;
        MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, blk, no - 1);
        MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, blk, no - 2);
        if (MLIR_GetOpType(ctx, bop) != OP_TYPE_AARCH64_B) continue;
        MLIR_OpType ct = MLIR_GetOpType(ctx, cop);
        if (ct != OP_TYPE_AARCH64_B_COND && ct != OP_TYPE_AARCH64_CBZ &&
            ct != OP_TYPE_AARCH64_CBNZ && ct != OP_TYPE_AARCH64_TBZ &&
            ct != OP_TYPE_AARCH64_TBNZ) continue;
        if (MLIR_GetOpNumSuccessors(ctx, bop) != 1) continue;
        MLIR_BlockHandle ft = MLIR_GetOpSuccessor(ctx, bop, 0);
        if (ft == entry || ft == blk) continue;
        size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
        size_t bi = (size_t)-1, fi = (size_t)-1;
        for (size_t k = 0; k < nb; k++) {
            MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, k);
            if (bk == blk) bi = k;
            else if (bk == ft) fi = k;
        }
        if (fi == (size_t)-1 || bi == (size_t)-1 || fi == bi + 1) continue;
        MLIR_InsertRegionBlockAfter(ctx, reg, ft, blk);
    }
    free(snap);
}

// Invert `b.cond next_blk; b other_blk` (and `cbz/cbnz next_blk; b other_blk`)
// into a single `b.!cond other_blk` (fallthrough to `next_blk`), eliminating
// redundant branch-over-branch pairs left after block layout & JTAB threading.
static bool a64_can_invert_cond(MLIR_Context *ctx, MLIR_OpHandle op) {
    MLIR_OpType t = MLIR_GetOpType(ctx, op);
    if (MLIR_GetOpNumSuccessors(ctx, op) != 1) return false;
    if (t == OP_TYPE_AARCH64_CBZ || t == OP_TYPE_AARCH64_CBNZ ||
        t == OP_TYPE_AARCH64_TBZ || t == OP_TYPE_AARCH64_TBNZ)
        return true;
    if (t == OP_TYPE_AARCH64_B_COND) {
        int32_t cond = -1;
        return a64_attr_i(ctx, op, MLIR_KEY_COND, &cond) && cond >= 0 && cond <= 13;
    }
    return false;
}

// Hot-first greedy trace block layout + cold call-block sinking.
// Keeps entry block 0 first, chains hot (call-free) fallthrough traces so hot
// paths like Lua OP_CALL / SQLite fast paths execute straight-line without
// jumping over cold error/grow/realloc `bl` blocks, and packs cold call blocks
// at the end of the function out of hot L1 I-cache lines. Followed by
// `invert_fallthrough_branches` to flip `cond_br next; b cold` into fallthrough.
static void layout_a64_blocks(MLIR_Context *ctx, MLIR_RegionHandle reg, string fn_sym) {
    if (g_a64_opt_level < 2 || getenv("TINYC_NO_LAYOUT") != NULL) return;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3) return;

    MLIR_BlockHandle *blks = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    uint8_t *has_bl = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *has_blr = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *cold = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *has_hot_pred = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *has_cold_guard = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *is_self_loop = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *leads_to_loop = (uint8_t *)calloc(nb, sizeof(uint8_t));
    uint8_t *placed = (uint8_t *)calloc(nb, sizeof(uint8_t));
    MLIR_BlockHandle *order = (MLIR_BlockHandle *)malloc(nb * sizeof(MLIR_BlockHandle));
    size_t hcap = 16;
    while (hcap < nb * 2u) hcap *= 2u;
    size_t hmask = hcap - 1u;
    uintptr_t *hk = (uintptr_t *)calloc(hcap, sizeof(uintptr_t));
    int32_t *hv = (int32_t *)malloc(hcap * sizeof(int32_t));

    for (size_t b = 0; b < nb; b++) {
        MLIR_BlockHandle bk = MLIR_GetRegionBlock(ctx, reg, b);
        blks[b] = bk;
        uintptr_t k = (uintptr_t)bk;
        size_t s = (k * 1099511628211ull) & hmask;
        while (hk[s]) s = (s + 1u) & hmask;
        hk[s] = k;
        hv[s] = (int32_t)b;
        if (b == 0) continue;
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        for (size_t i = 0; i < no; i++) {
            MLIR_OpHandle op = MLIR_GetBlockOp(ctx, bk, i);
            MLIR_OpType ot = MLIR_GetOpType(ctx, op);
            if (ot == OP_TYPE_AARCH64_BLR) {
                if (MLIR_OpHasInlineI64(ctx, op) &&
                    (((uint64_t)MLIR_GetOpInlineI64(ctx, op) >> 30) & 1u))
                    continue; // indirect tail call
                has_blr[b] = 1;
            }
            if (ot == OP_TYPE_AARCH64_BL) {
                MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SF);
                if (sfa && MLIR_GetAttributeBool(ctx, sfa)) continue; // tail call
                // Do not mark self-recursive calls (e.g. Lua `match`) as cold.
                MLIR_AttributeHandle ca = MLIR_GetOpAttr(ctx, op, MLIR_KEY_CALLEE);
                if (ca != MLIR_INVALID_HANDLE && fn_sym.size > 0) {
                    string cn = MLIR_GetAttributeString(ctx, ca);
                    if (cn.size > 0 && cn.str[0] == '@') { cn.str++; cn.size--; }
                    if (cn.size == fn_sym.size && memcmp(cn.str, fn_sym.str, fn_sym.size) == 0)
                        continue;
                }
                has_bl[b] = 1;
                break;
            }
        }
    }

    // Propagate `has_bl` backwards to blocks whose every successor inevitably calls `bl`
    // (e.g. cold tail-call setup blocks that branch to two call arms).
    for (int pass = 0; pass < 4; pass++) {
        bool ch = false;
        for (size_t b = 1; b < nb; b++) {
            if (has_bl[b]) continue;
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            if (no == 0) continue;
            bool any_s = false, all_bl = true;
            for (size_t oi = 0; oi < no; oi++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                for (size_t si = 0; si < ns; si++) {
                    any_s = true;
                    uintptr_t ks = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, si);
                    size_t hs = (ks * 1099511628211ull) & hmask;
                    int32_t ti = -1;
                    while (hk[hs]) { if (hk[hs] == ks) { ti = hv[hs]; break; } hs = (hs + 1u) & hmask; }
                    if (ti <= 0 || !has_bl[ti]) { all_bl = false; break; }
                }
                if (!all_bl) break;
            }
            if (any_s && all_bl) { has_bl[b] = 1; ch = true; }
        }
        if (!ch) break;
    }

    // Wu-Larus guarded-call coldness: a non-recursive BL block `c` is cold ONLY
    // when it is guarded by a conditional branch whose sibling arm is call-free
    // (e.g. `if (unlikely) { bl grow/error/enlarge(); }`), and is NOT entered
    // unconditionally along the main hot path (like `core_bench_list` / `auxsort`).
    for (size_t b = 0; b < nb; b++) {
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        if (MLIR_GetOpType(ctx, last) != OP_TYPE_AARCH64_B ||
            MLIR_GetOpNumSuccessors(ctx, last) != 1)
            continue;
        uintptr_t kf = (uintptr_t)MLIR_GetOpSuccessor(ctx, last, 0);
        size_t sf = (kf * 1099511628211ull) & hmask;
        int32_t fi = -1;
        while (hk[sf]) { if (hk[sf] == kf) { fi = hv[sf]; break; } sf = (sf + 1u) & hmask; }
        int32_t ti = -1;
        bool is_eqne = false;
        if (no >= 2 && a64_can_invert_cond(ctx, MLIR_GetBlockOp(ctx, blks[b], no - 2))) {
            MLIR_OpHandle cb = MLIR_GetBlockOp(ctx, blks[b], no - 2);
            if (MLIR_GetOpType(ctx, cb) == OP_TYPE_AARCH64_B_COND) {
                int32_t cc = -1;
                if (a64_attr_i(ctx, cb, MLIR_KEY_COND, &cc) && (cc == 0 || cc == 1))
                    is_eqne = true;
            }
            uintptr_t kt = (uintptr_t)MLIR_GetOpSuccessor(ctx, cb, 0);
            size_t st = (kt * 1099511628211ull) & hmask;
            while (hk[st]) { if (hk[st] == kt) { ti = hv[st]; break; } st = (st + 1u) & hmask; }
        }
        if (ti > 0 && fi > 0 && ti != fi) {
            // Mark true 1-block or 2-block inner loop headers (`h -> h` or `h -> b -> h`).
            // Do NOT mark arbitrary backward edges from if/else diamonds as loops.
            for (int w = 0; w < 2; w++) {
                int32_t h = (w == 0) ? ti : fi;
                if ((size_t)h == b) {
                    is_self_loop[h] = 1;
                } else if ((size_t)h < b) {
                    size_t hno = MLIR_GetBlockNumOps(ctx, blks[h]);
                    for (size_t hi = (hno >= 2 ? hno - 2 : 0); hi < hno; hi++) {
                        MLIR_OpHandle hop = MLIR_GetBlockOp(ctx, blks[h], hi);
                        if (MLIR_GetOpNumSuccessors(ctx, hop) == 1 &&
                            MLIR_GetOpSuccessor(ctx, hop, 0) == blks[b]) {
                            is_self_loop[h] = 1;
                            break;
                        }
                    }
                }
            }
            bool ct_i = has_bl[ti] || (is_eqne && has_blr[ti]);
            bool cf_i = has_bl[fi] || (is_eqne && has_blr[fi]);
            if (ct_i && !cf_i)      has_cold_guard[ti] = 1;
            else if (cf_i && !ct_i) has_cold_guard[fi] = 1;
            else {
                if (has_bl[ti] || has_blr[ti]) has_hot_pred[ti] = 1;
                if (has_bl[fi] || has_blr[fi]) has_hot_pred[fi] = 1;
            }
        } else if (fi > 0) {
            if ((size_t)fi == b) {
                is_self_loop[fi] = 1;
            } else if ((size_t)fi < b) {
                size_t hno = MLIR_GetBlockNumOps(ctx, blks[fi]);
                for (size_t hi = (hno >= 2 ? hno - 2 : 0); hi < hno; hi++) {
                    MLIR_OpHandle hop = MLIR_GetBlockOp(ctx, blks[fi], hi);
                    if (MLIR_GetOpNumSuccessors(ctx, hop) == 1 &&
                        MLIR_GetOpSuccessor(ctx, hop, 0) == blks[b]) {
                        is_self_loop[fi] = 1;
                        break;
                    }
                }
            }
            if (has_bl[fi] || has_blr[fi]) has_hot_pred[fi] = 1;
        }
    }
    for (size_t b = 1; b < nb; b++) {
        if ((has_bl[b] || has_blr[b]) && has_cold_guard[b] && !has_hot_pred[b]) cold[b] = 2;
    }
    // Forward cold dominance: any block reachable from entry ONLY via cold blocks
    // (e.g. cold fallback loops after a cold call) is also cold.
    {
        uint8_t *hot_reach = (uint8_t *)calloc(nb, sizeof(uint8_t));
        size_t *q = (size_t *)malloc(nb * sizeof(size_t));
        if (hot_reach && q) {
            size_t qh = 0, qt = 0;
            hot_reach[0] = 1;
            q[qt++] = 0;
            while (qh < qt) {
                size_t u = q[qh++];
                size_t no = MLIR_GetBlockNumOps(ctx, blks[u]);
                for (size_t oi = 0; oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[u], oi);
                    size_t ns = MLIR_GetOpNumSuccessors(ctx, op);
                    for (size_t si = 0; si < ns; si++) {
                        uintptr_t ks = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, si);
                        size_t hs = (ks * 1099511628211ull) & hmask;
                        while (hk[hs]) {
                            if (hk[hs] == ks) {
                                int32_t vi = hv[hs];
                                if (vi > 0 && !cold[vi] && !hot_reach[vi]) {
                                    hot_reach[vi] = 1;
                                    q[qt++] = (size_t)vi;
                                }
                                break;
                            }
                            hs = (hs + 1u) & hmask;
                        }
                    }
                }
            }
            for (size_t b = 1; b < nb; b++) {
                if (!cold[b] && !hot_reach[b]) cold[b] = 2;
            }
        }
        free(q); free(hot_reach);
    }
    // Multi-hop (up to 5) preheader detection for small functions: blocks entering a short
    // inner loop (including peeled iteration-0 check/body/do-while preheaders), preferring
    // shorter distance to the loop so fast paths fall straight through into the loop.
    if (nb <= 256) {
        for (size_t b = 1; b < nb; b++) {
            if (cold[b] || is_self_loop[b]) continue;
            size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
            if (no == 0) continue;
            for (size_t oi = (no >= 2 ? no - 2 : 0); oi < no; oi++) {
                MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                if (MLIR_GetOpNumSuccessors(ctx, op) != 1) continue;
                uintptr_t ks = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, 0);
                size_t hs = (ks * 1099511628211ull) & hmask;
                while (hk[hs]) {
                    if (hk[hs] == ks) {
                        int32_t si = hv[hs];
                        if (si > 0 && si != (int32_t)b && !cold[si] && is_self_loop[si])
                            leads_to_loop[b] = 1;
                        break;
                    }
                    hs = (hs + 1u) & hmask;
                }
            }
        }
        for (uint8_t dist = 2; dist <= 5; dist++) {
            for (size_t b = 1; b < nb; b++) {
                if (cold[b] || is_self_loop[b] || leads_to_loop[b]) continue;
                size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
                if (no == 0) continue;
                for (size_t oi = (no >= 2 ? no - 2 : 0); oi < no; oi++) {
                    MLIR_OpHandle op = MLIR_GetBlockOp(ctx, blks[b], oi);
                    if (MLIR_GetOpNumSuccessors(ctx, op) != 1) continue;
                    uintptr_t ks = (uintptr_t)MLIR_GetOpSuccessor(ctx, op, 0);
                    size_t hs = (ks * 1099511628211ull) & hmask;
                    while (hk[hs]) {
                        if (hk[hs] == ks) {
                            int32_t si = hv[hs];
                            if (si > 0 && si != (int32_t)b && !cold[si] && leads_to_loop[si] == dist - 1)
                                leads_to_loop[b] = dist;
                            break;
                        }
                        hs = (hs + 1u) & hmask;
                    }
                }
            }
        }
    }

    // 1-hop propagation: blocks unconditionally jumping straight to a cold block
    // (e.g. arg-setup trampolines) are also cold.
    for (size_t b = 1; b < nb; b++) {
        if (cold[b]) continue;
        size_t no = MLIR_GetBlockNumOps(ctx, blks[b]);
        if (no == 0) continue;
        MLIR_OpHandle last = MLIR_GetBlockOp(ctx, blks[b], no - 1);
        if (MLIR_GetOpType(ctx, last) != OP_TYPE_AARCH64_B ||
            MLIR_GetOpNumSuccessors(ctx, last) != 1)
            continue;
        if (no >= 2 && a64_can_invert_cond(ctx, MLIR_GetBlockOp(ctx, blks[b], no - 2)))
            continue;
        uintptr_t k = (uintptr_t)MLIR_GetOpSuccessor(ctx, last, 0);
        size_t s = (k * 1099511628211ull) & hmask;
        int32_t ti = -1;
        while (hk[s]) { if (hk[s] == k) { ti = hv[s]; break; } s = (s + 1u) & hmask; }
        if (ti > 0 && cold[ti] == 2) cold[b] = 1;
    }

    size_t n_ord = 0;
    size_t scan_hot = 1, scan_cold = 1;
    int32_t cur = 0;
    int32_t pending_fall = -1;
    placed[0] = 1;
    order[n_ord++] = blks[0];

    while (n_ord < nb) {
        int32_t nxt = -1;
        MLIR_BlockHandle bk = blks[cur];
        size_t no = MLIR_GetBlockNumOps(ctx, bk);
        if (no >= 1) {
            MLIR_OpHandle last = MLIR_GetBlockOp(ctx, bk, no - 1);
            if (MLIR_GetOpType(ctx, last) == OP_TYPE_AARCH64_B &&
                MLIR_GetOpNumSuccessors(ctx, last) == 1) {
                uintptr_t kf = (uintptr_t)MLIR_GetOpSuccessor(ctx, last, 0);
                size_t sf = (kf * 1099511628211ull) & hmask;
                int32_t fi = -1;
                while (hk[sf]) { if (hk[sf] == kf) { fi = hv[sf]; break; } sf = (sf + 1u) & hmask; }
                int32_t ti = -1;
                if (no >= 2 && a64_can_invert_cond(ctx, MLIR_GetBlockOp(ctx, bk, no - 2))) {
                    uintptr_t kt = (uintptr_t)MLIR_GetOpSuccessor(ctx, MLIR_GetBlockOp(ctx, bk, no - 2), 0);
                    size_t st = (kt * 1099511628211ull) & hmask;
                    while (hk[st]) { if (hk[st] == kt) { ti = hv[st]; break; } st = (st + 1u) & hmask; }
                }
                bool ok_f = (fi > 0 && !placed[fi] && (cold[fi] == 0 || cold[cur] > 0));
                bool ok_t = (ti > 0 && !placed[ti] && (cold[ti] == 0 || cold[cur] > 0));
                if (ok_f && ok_t) {
                    // Check if `ti` is a tiny unconditional back-edge trampoline (e.g. a
                    // regalloc phi-copy split block `mov; b cur`) looping straight back to `cur`.
                    // Placing `ti` right after `cur` (and `fi` immediately after `ti`) turns a
                    // distant 2-branch loop backedge into a fallthrough + short backward `b`.
                    bool ti_back_tramp = false;
                    if (cold[ti] == 0) {
                        size_t tno = MLIR_GetBlockNumOps(ctx, blks[ti]);
                        if (tno >= 1 && tno <= 5) {
                            MLIR_OpHandle tlast = MLIR_GetBlockOp(ctx, blks[ti], tno - 1);
                            if (MLIR_GetOpType(ctx, tlast) == OP_TYPE_AARCH64_B &&
                                MLIR_GetOpNumSuccessors(ctx, tlast) == 1 &&
                                !(tno >= 2 && a64_can_invert_cond(ctx, MLIR_GetBlockOp(ctx, blks[ti], tno - 2))) &&
                                MLIR_GetOpSuccessor(ctx, tlast, 0) == bk)
                                ti_back_tramp = true;
                        }
                    }
                    if (ti_back_tramp) {
                        nxt = ti;
                        pending_fall = fi;
                    } else if (cold[ti] != cold[fi])
                        nxt = (cold[ti] < cold[fi]) ? ti : fi;
                    else if (nb <= 256 && is_self_loop[ti] && !is_self_loop[fi])
                        nxt = ti;
                    else if (nb <= 256 && is_self_loop[fi] && !is_self_loop[ti])
                        nxt = fi;
                    else if (nb <= 256 && leads_to_loop[ti] && (!leads_to_loop[fi] || leads_to_loop[ti] < leads_to_loop[fi]))
                        nxt = ti;
                    else if (nb <= 256 && leads_to_loop[fi] && (!leads_to_loop[ti] || leads_to_loop[fi] < leads_to_loop[ti]))
                        nxt = fi;
                    else
                        nxt = fi;
                } else if (ok_f) {
                    nxt = fi;
                } else if (ok_t) {
                    nxt = ti;
                }
            }
        }
        if (nxt < 0 && pending_fall > 0 && !placed[pending_fall]) {
            nxt = pending_fall;
            pending_fall = -1;
        }
        if (nxt < 0) {
            pending_fall = -1;
            while (scan_hot < nb && (placed[scan_hot] || cold[scan_hot] != 0)) scan_hot++;
            if (scan_hot < nb) {
                nxt = (int32_t)scan_hot++;
            } else {
                while (scan_cold < nb && placed[scan_cold]) scan_cold++;
                if (scan_cold < nb) nxt = (int32_t)scan_cold++;
            }
        }
        if (nxt < 0) break;
        placed[nxt] = 1;
        order[n_ord++] = blks[nxt];
        cur = nxt;
    }

    if (n_ord == nb) {
        bool changed = false;
        for (size_t i = 0; i < nb; i++) if (order[i] != blks[i]) { changed = true; break; }
        if (changed) MLIR_MoveBlocksToRegionEnd(ctx, order, nb, reg);
    }

    free(hv); free(hk); free(order); free(placed); free(leads_to_loop); free(is_self_loop); free(has_cold_guard); free(has_hot_pred); free(cold); free(has_blr); free(has_bl); free(blks);
}

static bool tail_dup_a64_blocks(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    if (g_a64_opt_level < 2 || getenv("TINYC_NO_TAILDUP")) return false;
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    if (nb < 3 || nb > 256) return false;
    bool any_changed = false;
    for (int pass = 0; pass < 2; pass++) {
        bool changed = false;
        for (size_t b = 0; b < nb; b++) {
            MLIR_BlockHandle pbk = MLIR_GetRegionBlock(ctx, reg, b);
            size_t pno = MLIR_GetBlockNumOps(ctx, pbk);
            if (pno == 0) continue;
            MLIR_OpHandle plast = MLIR_GetBlockOp(ctx, pbk, pno - 1);
            if (MLIR_GetOpType(ctx, plast) != OP_TYPE_AARCH64_B ||
                MLIR_GetOpNumSuccessors(ctx, plast) != 1)
                continue;
            // Skip blocks that end in a conditional branch + `b` (let invert_fallthrough handle them).
            if (pno >= 2 && a64_can_invert_cond(ctx, MLIR_GetBlockOp(ctx, pbk, pno - 2)))
                continue;
            MLIR_BlockHandle tgt = MLIR_GetOpSuccessor(ctx, plast, 0);
            if (tgt == pbk) continue;
            // Skip if `tgt` is already the fallthrough block immediately after `pbk`.
            size_t ni = b + 1;
            while (ni < nb && MLIR_GetBlockNumOps(ctx, MLIR_GetRegionBlock(ctx, reg, ni)) == 0) ni++;
            if (ni < nb && MLIR_GetRegionBlock(ctx, reg, ni) == tgt) continue;
            size_t tno = MLIR_GetBlockNumOps(ctx, tgt);
            if (tno < 2 || tno > 7) continue;
            MLIR_OpHandle tlast = MLIR_GetBlockOp(ctx, tgt, tno - 1);
            if (MLIR_GetOpType(ctx, tlast) != OP_TYPE_AARCH64_B ||
                MLIR_GetOpNumSuccessors(ctx, tlast) != 1)
                continue;
            MLIR_BlockHandle tfall = MLIR_GetOpSuccessor(ctx, tlast, 0);
            if (tfall == tgt || tfall == pbk) continue;
            bool ok = true;
            for (size_t i = 0; i + 1 < tno; i++) {
                MLIR_OpHandle top = MLIR_GetBlockOp(ctx, tgt, i);
                if (!a64_can_clone_dispatch_op(ctx, top)) { ok = false; break; }
                if (MLIR_GetOpNumSuccessors(ctx, top) == 1) {
                    MLIR_BlockHandle ts = MLIR_GetOpSuccessor(ctx, top, 0);
                    if (ts == tgt || ts == pbk) { ok = false; break; }
                }
            }
            if (!ok) continue;
            MLIR_OpHandle snap[7];
            for (size_t i = 0; i + 1 < tno; i++) snap[i] = MLIR_GetBlockOp(ctx, tgt, i);
            MLIR_EraseOp(ctx, plast);
            for (size_t i = 0; i + 1 < tno; i++)
                a64_clone_dispatch_op(ctx, pbk, snap[i], false);
            emit_b(ctx, pbk, tfall);
            changed = true;
            any_changed = true;
        }
        if (!changed) break;
    }
    return any_changed;
}

static void invert_fallthrough_branches(MLIR_Context *ctx, MLIR_RegionHandle reg) {
    size_t nb = MLIR_GetRegionNumBlocks(ctx, reg);
    for (size_t b = 0; b + 1 < nb; b++) {
        MLIR_BlockHandle blk = MLIR_GetRegionBlock(ctx, reg, b);
        size_t ni = b + 1;
        while (ni < nb && MLIR_GetBlockNumOps(ctx, MLIR_GetRegionBlock(ctx, reg, ni)) == 0) ni++;
        if (ni >= nb) continue;
        MLIR_BlockHandle nxt = MLIR_GetRegionBlock(ctx, reg, ni);
        size_t no = MLIR_GetBlockNumOps(ctx, blk);
        if (no < 2) continue;
        MLIR_OpHandle bop = MLIR_GetBlockOp(ctx, blk, no - 1);
        MLIR_OpHandle cop = MLIR_GetBlockOp(ctx, blk, no - 2);
        if (MLIR_GetOpType(ctx, bop) != OP_TYPE_AARCH64_B ||
            MLIR_GetOpNumSuccessors(ctx, bop) != 1) continue;
        MLIR_OpType ct = MLIR_GetOpType(ctx, cop);
        if (MLIR_GetOpNumSuccessors(ctx, cop) != 1) continue;
        if (MLIR_GetOpSuccessor(ctx, cop, 0) != nxt) continue;
        MLIR_BlockHandle other = MLIR_GetOpSuccessor(ctx, bop, 0);
        if (other == nxt) continue;
        if (ct == OP_TYPE_AARCH64_B_COND) {
            int32_t cond = -1;
            if (!a64_attr_i(ctx, cop, MLIR_KEY_COND, &cond) || cond < 0 || cond > 13) continue;
            MLIR_EraseOp(ctx, bop);
            MLIR_EraseOp(ctx, cop);
            emit_bcond(ctx, blk, (uint8_t)(cond ^ 1), other);
        } else if (ct == OP_TYPE_AARCH64_CBZ || ct == OP_TYPE_AARCH64_CBNZ) {
            int32_t rt = -1;
            bool sf = false;
            if (!a64_attr_i(ctx, cop, MLIR_KEY_RT, &rt) || rt < 0 || rt > 31) continue;
            MLIR_AttributeHandle sfa = MLIR_GetOpAttr(ctx, cop, MLIR_KEY_SF);
            if (sfa != MLIR_INVALID_HANDLE) sf = MLIR_GetAttributeBool(ctx, sfa);
            MLIR_EraseOp(ctx, bop);
            MLIR_EraseOp(ctx, cop);
            if (ct == OP_TYPE_AARCH64_CBZ) emit_cbnz(ctx, blk, (uint8_t)rt, sf, other);
            else                           emit_cbz(ctx, blk, (uint8_t)rt, sf, other);
        } else if (ct == OP_TYPE_AARCH64_TBZ || ct == OP_TYPE_AARCH64_TBNZ) {
            int32_t rt = -1, bit = -1;
            if (!a64_attr_i(ctx, cop, MLIR_KEY_RT, &rt) || rt < 0 || rt > 31) continue;
            if (!a64_attr_i(ctx, cop, MLIR_KEY_IMM, &bit) || bit < 0 || bit > 63) continue;
            MLIR_EraseOp(ctx, bop);
            MLIR_EraseOp(ctx, cop);
            if (ct == OP_TYPE_AARCH64_TBZ) emit_tbnz(ctx, blk, (uint8_t)rt, (uint8_t)bit, other);
            else                           emit_tbz(ctx, blk, (uint8_t)rt, (uint8_t)bit, other);
        }
    }
}

static MLIR_OpHandle select_func_cfg(MLIR_Context *ctx, MLIR_OpHandle fn,
                                     string sym, GlobalMap *gm) {
    MLIR_RegionHandle src_region = MLIR_GetOpRegion(ctx, fn, 0);
    size_t n_blocks = MLIR_GetRegionNumBlocks(ctx, src_region);
    MLIR_BlockHandle entry_src = MLIR_GetRegionBlock(ctx, src_region, 0);
    size_t nargs = MLIR_GetBlockNumArgs(ctx, entry_src);
    if (nargs > 64)
        A64_FAIL("llvm->aarch64: function '%.*s' has %zu parameters "
                 "(>64 not supported)\n", (int)sym.size, sym.str, nargs);

    SlotMap sm = {0};
    sm.arena = MLIR_GetArenaAllocator(ctx);
    int32_t nslots = 0;       // frame slots assigned AFTER register allocation

    SlotMap am = {0};
    am.arena = MLIR_GetArenaAllocator(ctx);
    uint32_t alloca_bytes = 0;
    for (size_t b = 0; b < n_blocks; b++)
        if (!collect_allocas(ctx, &am, MLIR_GetRegionBlock(ctx, src_region, b),
                             &alloca_bytes))
            A64_FAIL("llvm->aarch64: function '%.*s' has an unsupported "
                     "alloca\n", (int)sym.size, sym.str);

    // Branch-condition fusion + linmem addressing-mode fusion both need a
    // function-wide use-count map (operands plus successor block-arg operands).
    // Build it BEFORE register allocation so the allocator can model the
    // post-fusion liveness of memfuse'd loads/stores.
    bool do_fuse = g_a64_opt_level >= 1 && !getenv("TINYC_NO_FUSE");
    bool do_memfuse = do_fuse && !getenv("TINYC_NO_MEMFUSE");
    SlotMap uc = {0};   uc.arena = MLIR_GetArenaAllocator(ctx);
    SlotMap skip = {0}; skip.arena = MLIR_GetArenaAllocator(ctx);
    if (do_fuse) {
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                size_t non = MLIR_GetOpNumOperands(ctx, o);
                for (size_t k = 0; k < non; k++)
                    uc_inc(&uc, MLIR_GetOpOperand(ctx, o, k));
                size_t nsucc = MLIR_GetOpNumSuccessors(ctx, o);
                for (size_t s = 0; s < nsucc; s++) {
                    size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, o, s);
                    for (size_t k = 0; k < nso; k++)
                        uc_inc(&uc, MLIR_GetOpSuccessorOperand(ctx, o, s, k));
                }
            }
        }
    }

    // memfuse pre-pass: find linmem loads/stores whose host pointer is the
    // single-use inttoptr(base + zext(i32 idx)) spine. Record the inttoptr
    // result in `memfuse`, the three spine results in `memspine` (no home, no
    // emitted code), and add the spine results to the lowering `skip` set.
    SlotMap memfuse = {0};  memfuse.arena = MLIR_GetArenaAllocator(ctx);
    SlotMap memspine = {0}; memspine.arena = MLIR_GetArenaAllocator(ctx);
    if (do_memfuse) {
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                MLIR_OpType opn_ty = MLIR_GetOpType(ctx, o);
                MLIR_ValueHandle P = MLIR_INVALID_HANDLE; unsigned vsz = 0;
                if (opn_ty == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumOperands(ctx, o) >= 1) {
                    P = MLIR_GetOpOperand(ctx, o, 0);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, o, 0)));
                } else if (opn_ty == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, o) >= 2) {
                    P = MLIR_GetOpOperand(ctx, o, 1);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, o, 0)));
                }
                if (P == MLIR_INVALID_HANDLE) continue;
                if (vsz != 1 && vsz != 4 && vsz != 8) continue; // no LDRH_REG
                MLIR_ValueHandle mb, mi; MLIR_OpHandle z, e, p;
                int64_t coff; MLIR_OpHandle oadd;
                if (!memfuse_match(ctx, P, &mb, &mi, &z, &e, &p, &coff, &oadd))
                    continue;
                // The static offset folds into the 32-bit index via one extra
                // `add Wtmp,Widx,#coff`, so it must fit the add-immediate range.
                if (coff < 0 || coff > 4095) continue;
                // Only fold when the spine is single-use (no other reader of the
                // inttoptr / +const add / base+zext add / zext results); else the
                // spine ops still emit (e.g. base+zext shared across two fields).
                int32_t c;
                if (!sm_get(&uc, P, &c) || c != 1) continue;
                if (oadd != MLIR_INVALID_HANDLE &&
                    (!sm_get(&uc, MLIR_GetOpResult(ctx, oadd, 0), &c) || c != 1))
                    continue;
                if (!sm_get(&uc, MLIR_GetOpResult(ctx, e, 0), &c) || c != 1) continue;
                if (!sm_get(&uc, MLIR_GetOpResult(ctx, z, 0), &c) || c != 1) continue;
                sm_put(&memfuse, P, (int32_t)coff);
                sm_put(&memspine, P, 1);
                sm_put(&memspine, MLIR_GetOpResult(ctx, e, 0), 1);
                sm_put(&memspine, MLIR_GetOpResult(ctx, z, 0), 1);
                sm_put(&skip, P, 1);
                sm_put(&skip, MLIR_GetOpResult(ctx, e, 0), 1);
                sm_put(&skip, MLIR_GetOpResult(ctx, z, 0), 1);
                if (oadd != MLIR_INVALID_HANDLE) {
                    sm_put(&memspine, MLIR_GetOpResult(ctx, oadd, 0), 1);
                    sm_put(&skip, MLIR_GetOpResult(ctx, oadd, 0), 1);
                }
            }
        }
    }

    // shift-fusion pre-pass: fold a single-use `shl(x,C)` / `mul(x,2^C)` addend
    // of an `llvm.add` into one `add Rd, Ra, Rx, lsl #amt`. Record the add
    // result in `shiftfuse` ((amt<<1)|operand_index) and add the shl/mul result
    // to `skip` (no code) + `memspine` (no home, operand reads suppressed; x is
    // re-injected as a live use at the add via a64_shiftfuse_uses).
    SlotMap shiftfuse = {0}; shiftfuse.arena = MLIR_GetArenaAllocator(ctx);
    bool do_shiftfuse = do_fuse && !getenv("TINYC_NO_SHIFTFUSE");
    if (do_shiftfuse) {
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                MLIR_OpType oty = MLIR_GetOpType(ctx, o);
                if (oty == OP_TYPE_LLVM_GEP && MLIR_GetOpNumResults(ctx, o) == 1 &&
                    MLIR_GetOpNumOperands(ctx, o) == 2) {
                    MLIR_ValueHandle gres = MLIR_GetOpResult(ctx, o, 0);
                    int32_t st;
                    if (sm_get(&skip, gres, &st)) continue;
                    MLIR_AttributeHandle eta = MLIR_GetOpAttr(ctx, o, MLIR_KEY_ELEM_TYPE);
                    MLIR_AttributeHandle ria = MLIR_GetOpAttr(ctx, o, MLIR_KEY_RAW_CONSTANT_INDICES);
                    if (!eta || !ria) continue;
                    int32_t cidx[4];
                    if (parse_i32_array(ctx, ria, cidx, 4) != 1 || cidx[0] != (int32_t)0x80000000) continue;
                    unsigned stride = a64_type_size(ctx, MLIR_GetAttributeTypeValue(ctx, eta));
                    if (stride == 0 || (stride & (stride - 1u)) != 0 || stride > 64u) continue;
                    MLIR_ValueHandle idx_v = MLIR_GetOpOperand(ctx, o, 1);
                    if (a64_type_size(ctx, MLIR_GetValueType(ctx, idx_v)) != 4) continue;
                    int32_t ucnt = 0;
                    if (!sm_get(&uc, idx_v, &ucnt) || ucnt != 1) continue;
                    MLIR_OpHandle subop = MLIR_GetValueDefiningOp(ctx, idx_v);
                    if (!subop || MLIR_GetOpType(ctx, subop) != OP_TYPE_LLVM_SUB ||
                        MLIR_GetOpNumOperands(ctx, subop) != 2) continue;
                    int64_t zc = 0; uint8_t z64 = 0;
                    MLIR_OpHandle zd = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, subop, 0));
                    if (!zd || !const_int_val(ctx, zd, &zc, &z64) || zc != 0) continue;
                    MLIR_ValueHandle xv = MLIR_GetOpOperand(ctx, subop, 1);
                    MLIR_OpHandle xd = MLIR_GetValueDefiningOp(ctx, xv);
                    if (!xd) continue;
                    bool nonneg = false;
                    MLIR_OpType xt = MLIR_GetOpType(ctx, xd);
                    if (xt == OP_TYPE_LLVM_LSHR) {
                        int64_t shc = 0; uint8_t sh64 = 0;
                        MLIR_OpHandle shd = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, xd, 1));
                        if (shd && const_int_val(ctx, shd, &shc, &sh64) && shc >= 1 && shc < 32) nonneg = true;
                    } else if (xt == OP_TYPE_LLVM_AND) {
                        int64_t mc = 0; uint8_t m64 = 0;
                        MLIR_OpHandle md = MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, xd, 1));
                        if (md && const_int_val(ctx, md, &mc, &m64) && mc >= 0 && mc <= 0x7fffffffll) nonneg = true;
                    } else if (xt == OP_TYPE_LLVM_ZEXT) {
                        int sw = int_type_bits(ctx, MLIR_GetOpOperand(ctx, xd, 0));
                        if (sw > 0 && sw <= 31) nonneg = true;
                    }
                    if (!nonneg) continue;
                    if (sm_get(&memspine, idx_v, &st)) continue;
                    unsigned sh = 0; while ((1u << sh) != stride) sh++;
                    sm_put(&shiftfuse, gres, (int32_t)((sh << 1) | 1u));
                    sm_put(&skip, idx_v, 1);
                    sm_put(&memspine, idx_v, 1);
                    continue;
                }
                if (oty != OP_TYPE_LLVM_ADD) continue;
                if (MLIR_GetOpNumResults(ctx, o) != 1) continue;
                MLIR_ValueHandle ares = MLIR_GetOpResult(ctx, o, 0);
                int32_t st;
                if (sm_get(&skip, ares, &st)) continue;  // already a fused spine add
                int sidx; unsigned amt;
                if (!shiftfuse_match(ctx, o, &uc, &sidx, &amt)) continue;
                MLIR_OpHandle sop =
                    MLIR_GetValueDefiningOp(ctx, MLIR_GetOpOperand(ctx, o, sidx));
                MLIR_ValueHandle sres = MLIR_GetOpResult(ctx, sop, 0);
                if (sm_get(&memspine, sres, &st)) continue;  // shift already folded
                sm_put(&shiftfuse, ares, (int32_t)((amt << 1) | (unsigned)sidx));
                sm_put(&skip, sres, 1);
                sm_put(&memspine, sres, 1);
            }
        }
    }

    // global-pinning pre-pass: fold a load/store whose pointer is a single-use
    // `addressof @G` of a small-offset data global into one `ldr/str [x27,#off]`
    // (x27 = reserved data base, set in synth_start). Drops the per-access
    // adrp+add (3 insns -> 1). The addressof result goes in skip (no emission)
    // and memspine (no allocation); the offset is recorded in `gfuse`. Mirrors
    // the deleted WMIR backend's x27 globals base. Gated on a data section
    // existing so x27 is always validly set up.
    SlotMap gfuse = {0}; gfuse.arena = MLIR_GetArenaAllocator(ctx);
    bool has_linmem = gmap_get_cstr(gm, "linmem_template", NULL, NULL);
    bool has_wasm_pages = gmap_get_cstr(gm, "__wasm_mem_pages", NULL, NULL);
    // For native C binaries (no Wasm linmem / wasm_mem_pages) at -O1/-O2, give
    // x27 to the register allocator module-wide as a 10th callee-saved register
    // instead of reserving it as a fixed globals-cluster base.
    bool free_x27 = (g_a64_opt_level >= 1) && !has_linmem && !has_wasm_pages;
    bool do_globalpin = do_fuse && !getenv("TINYC_NO_GLOBALPIN") &&
                        gm && gm->n > 0 && !free_x27;
    uint32_t gp_anchor = gfuse_anchor(gm);
    if (do_globalpin) {
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                MLIR_OpType opn_ty = MLIR_GetOpType(ctx, o);
                MLIR_ValueHandle P = MLIR_INVALID_HANDLE; unsigned vsz = 0;
                if (opn_ty == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumOperands(ctx, o) >= 1) {
                    P = MLIR_GetOpOperand(ctx, o, 0);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, o, 0)));
                } else if (opn_ty == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, o) >= 2) {
                    P = MLIR_GetOpOperand(ctx, o, 1);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, o, 0)));
                }
                if (P == MLIR_INVALID_HANDLE) continue;
                uint32_t goff;
                if (!gfuse_match(ctx, gm, &uc, P, vsz, gp_anchor, &goff))
                    continue;
                sm_put(&gfuse, P, (int32_t)goff);
                sm_put(&memspine, P, 1);   // addressof result: no home register
                sm_put(&skip, P, 1);       // addressof op: not emitted
            }
        }
    }

    // Linear-scan register allocation over callee-saved x19..x26 (CFG path).
    SlotMap rm = {0};
    rm.arena = MLIR_GetArenaAllocator(ctx);

    // Base-register pinning: the wasm->llvm lifter loads the linear-memory base
    // (`llvm.load` of `addressof @__wasm_linmem_base`) once per function and
    // every linmem access adds an index to it. synth_start sets x28 = base and,
    // because x28 is reserved out of the allocation pool (above), no generated
    // function ever clobbers it — so the base value persists program-wide. Pin
    // every base load's result to x28 (rm) and drop the load + its addressof
    // from emission (skip) and from allocation (memspine), eliminating a
    // per-function base load plus a per-access reload in functions that spill.
    // Gated on do_fuse so the allocator (memspine) and the lowering skip-check
    // stay consistent (the skip-check is do_fuse-gated below).
    if (do_fuse && !getenv("TINYC_NO_BASEPIN")) {
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                MLIR_OpHandle aof = MLIR_INVALID_HANDLE;
                if (!is_linmem_base_load(ctx, o, &aof)) continue;
                MLIR_ValueHandle lr = MLIR_GetOpResult(ctx, o, 0);
                sm_put(&rm, lr, 28);
                sm_put(&memspine, lr, 1);
                sm_put(&skip, lr, 1);
                // Drop the addressof too when it feeds only this load.
                int32_t c;
                MLIR_ValueHandle ar = MLIR_GetOpResult(ctx, aof, 0);
                if (sm_get(&uc, ar, &c) && c == 1) {
                    sm_put(&memspine, ar, 1);
                    sm_put(&skip, ar, 1);
                }
            }
        }
    }

    // Address-mode fusion: a load/store whose pointer is a single-use llvm.gep
    // of `base + scaled index [+ const]` becomes one ldr/str. The gep result
    // is not emitted and not allocated; base and index are re-injected as uses
    // of the load/store. A spine value with no home register (memspine and not
    // pinned in rm) cannot be the base or the index: nothing writes its slot.
    SlotMap addrfuse = {0}; addrfuse.arena = MLIR_GetArenaAllocator(ctx);
    bool do_addrfuse = do_fuse && !getenv("TINYC_NO_ADDRFUSE");
    if (do_addrfuse) {
        int nfold = 0;
        // Multi-use pure-constant-offset GEP fusion (runs before single-use chaining so
        // `tag = 3` is recorded prior to `tag = 4` since `sm_put` is insert-only):
        // - If ALL uses are compatible loads/stores (`okc == c`), fold into every
        //   access and drop the GEP (`tag = 1, skip = 1`).
        // - If SOME uses are same-block loads/stores (`0 < okc < c`) and the GEP is
        //   an 8-byte-aligned positive offset (`ooff % 8 == 0`), keep the GEP for its
        //   non-memory uses (`skip = 0`) while still folding `[%base, #ooff]` into
        //   its same-block loads/stores (`tag = 3`), cutting pointer-chase latency!
        SlotMap af_ok_cnt = {0}; af_ok_cnt.arena = MLIR_GetArenaAllocator(ctx);
        SlotMap af_borrow_bad = {0}; af_borrow_bad.arena = MLIR_GetArenaAllocator(ctx);
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                MLIR_OpType opn_ty = MLIR_GetOpType(ctx, o);
                MLIR_ValueHandle P = MLIR_INVALID_HANDLE; unsigned vsz = 0;
                if (opn_ty == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumOperands(ctx, o) >= 1) {
                    P = MLIR_GetOpOperand(ctx, o, 0);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, o, 0)));
                } else if (opn_ty == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, o) >= 2) {
                    P = MLIR_GetOpOperand(ctx, o, 1);
                    if (MLIR_GetOpOperand(ctx, o, 0) == P) { sm_put(&af_borrow_bad, P, 1); continue; }
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, o, 0)));
                }
                if (P == MLIR_INVALID_HANDLE) continue;
                int32_t st = 0;
                if (sm_get(&memfuse, P, &st) || sm_get(&gfuse, P, &st) ||
                    sm_get(&skip, P, &st) || sm_get(&addrfuse, P, &st))
                    continue;
                int32_t c;
                if (!sm_get(&uc, P, &c) || c < 2) continue;
                MLIR_OpHandle pop = MLIR_GetValueDefiningOp(ctx, P);
                if (!pop || MLIR_GetOpParentBlock(ctx, pop) != sb) sm_put(&af_borrow_bad, P, 1);
                MLIR_ValueHandle base, idx; int64_t imm; unsigned shift; bool sxtw;
                if (!addrfuse_match(ctx, P, vsz, NULL, NULL, &base, &idx, &imm, &shift, &sxtw, NULL, NULL)) {
                    sm_put(&af_borrow_bad, P, 1);
                    continue;
                }
                if (idx != MLIR_INVALID_HANDLE) { sm_put(&af_borrow_bad, P, 1); continue; }
                int32_t hr;
                if (sm_get(&memspine, base, &st) && !sm_get(&rm, base, &hr)) {
                    sm_put(&af_borrow_bad, P, 1);
                    continue;
                }
                uc_inc(&af_ok_cnt, P);
            }
        }
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                if (MLIR_GetOpType(ctx, o) != OP_TYPE_LLVM_GEP || MLIR_GetOpNumResults(ctx, o) != 1)
                    continue;
                MLIR_ValueHandle P = MLIR_GetOpResult(ctx, o, 0);
                int32_t c = 0, okc = 0, dmy = 0;
                if (!sm_get(&af_ok_cnt, P, &okc) || !sm_get(&uc, P, &c) || c < 2) continue;
                if (okc == c) {
                    sm_put(&addrfuse, P, 1);
                    sm_put(&memspine, P, 1);
                    sm_put(&skip, P, 1);
                    nfold++;
                } else if (okc > 0 && !sm_get(&af_borrow_bad, P, &dmy)) {
                    MLIR_ValueHandle ob = MLIR_INVALID_HANDLE;
                    int64_t ooff = 0;
                    if (gep_pure_const_off(ctx, P, &ob, &ooff) &&
                        ooff >= 0 && (ooff % 8) == 0 && (uint64_t)ooff / 8u <= 4095u) {
                        int32_t hr = 0, st2 = 0;
                        if (!(sm_get(&memspine, ob, &st2) && !sm_get(&rm, ob, &hr))) {
                            sm_put(&addrfuse, P, 3);
                            nfold++;
                        }
                    }
                }
            }
        }
        // Single-use GEP fusion (with optional chaining through single-use or same-block
        // multi-use pure-constant base GEPs).
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                MLIR_OpType opn_ty = MLIR_GetOpType(ctx, o);
                MLIR_ValueHandle P = MLIR_INVALID_HANDLE; unsigned vsz = 0;
                if (opn_ty == OP_TYPE_LLVM_LOAD && MLIR_GetOpNumOperands(ctx, o) >= 1) {
                    P = MLIR_GetOpOperand(ctx, o, 0);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpResult(ctx, o, 0)));
                } else if (opn_ty == OP_TYPE_LLVM_STORE && MLIR_GetOpNumOperands(ctx, o) >= 2) {
                    P = MLIR_GetOpOperand(ctx, o, 1);
                    vsz = a64_type_size(ctx, MLIR_GetValueType(ctx, MLIR_GetOpOperand(ctx, o, 0)));
                }
                if (P == MLIR_INVALID_HANDLE) continue;
                int32_t st;
                if (sm_get(&memfuse, P, &st) || sm_get(&gfuse, P, &st) ||
                    sm_get(&skip, P, &st) || sm_get(&addrfuse, P, &st))
                    continue;
                int32_t c;
                if (!sm_get(&uc, P, &c) || c != 1) continue;
                MLIR_ValueHandle base, idx; int64_t imm; unsigned shift; bool sxtw;
                MLIR_ValueHandle chained[4]; int nch = 0;
                if (!addrfuse_match(ctx, P, vsz, &uc, NULL, &base, &idx, &imm, &shift, &sxtw, chained, &nch))
                    continue;
                bool chain_conflict = false;
                for (int ci = 0; ci < nch; ci++) {
                    if (sm_get(&memfuse, chained[ci], &st) || sm_get(&gfuse, chained[ci], &st) ||
                        sm_get(&skip, chained[ci], &st)) {
                        chain_conflict = true;
                        break;
                    }
                }
                if (chain_conflict) continue;
                int32_t hr;
                if (sm_get(&memspine, base, &st) && !sm_get(&rm, base, &hr)) continue;
                if (idx != MLIR_INVALID_HANDLE &&
                    sm_get(&memspine, idx, &st) && !sm_get(&rm, idx, &hr)) continue;
                sm_put(&addrfuse, P, 1);
                sm_put(&memspine, P, 1);
                sm_put(&skip, P, 1);
                for (int ci = 0; ci < nch; ci++) {
                    int32_t cuc = 0;
                    if (sm_get(&uc, chained[ci], &cuc) && cuc == 1) {
                        sm_put(&addrfuse, chained[ci], 2);
                        sm_put(&memspine, chained[ci], 1);
                        sm_put(&skip, chained[ci], 1);
                    } else {
                        int32_t prev_tg = 0;
                        if (!sm_get(&addrfuse, chained[ci], &prev_tg))
                            sm_put(&addrfuse, chained[ci], 4);
                    }
                }
                nfold++;
            }
        }
        if (nfold && getenv("TINYC_ADDRFUSE_LOG"))
            fprintf(stderr, "addrfuse %.*s n=%d\n", (int)sym.size, sym.str, nfold);
    }

    // Build the constant-rematerialisation map before regalloc so inlineable
    // mem/str calls can be excluded from call-crossing analysis.
    ConstMap cm = {0};
    cm.arena = MLIR_GetArenaAllocator(ctx);
    for (size_t b = 0; b < n_blocks; b++)
        build_const_map(ctx, &cm, MLIR_GetRegionBlock(ctx, src_region, b));

    SlotMap inline_calls = {0};
    if (g_a64_opt_level >= 2 && !getenv("TINYC_NO_INLINE_MEM")) {
        inline_calls.arena = MLIR_GetArenaAllocator(ctx);
        for (size_t b = 0; b < n_blocks; b++) {
            MLIR_BlockHandle sb = MLIR_GetRegionBlock(ctx, src_region, b);
            size_t no = MLIR_GetBlockNumOps(ctx, sb);
            for (size_t i = 0; i < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                if (a64_inline_mem_kind(ctx, o, &cm, NULL) != 0)
                    sm_put(&inline_calls, (MLIR_ValueHandle)o, 1);
            }
        }
    }

    bool free_x28 = (g_a64_opt_level >= 1) && !has_linmem;
    RegTarget rt = a64_regtarget(do_memfuse ? &memfuse : NULL, &memspine,
                                 do_shiftfuse ? &shiftfuse : NULL,
                                 do_addrfuse ? &addrfuse : NULL, free_x27, free_x28);
    if (g_a64_opt_level >= 1) rt.remat_alloca_only = true;
    if (g_a64_opt_level >= 2) rt.abi_hints = true;
    if (inline_calls.n > 0) rt.inline_calls = &inline_calls;
    SlotMap call_save_mask = {0};
    uint32_t cs_used = 0;
    if (g_a64_opt_level >= 2 && !getenv("TINYC_NO_CALLSAVE")) {
        call_save_mask.arena = MLIR_GetArenaAllocator(ctx);
        rt.call_save_mask = &call_save_mask;
        rt.call_save_used = &cs_used;
    }
    const uint8_t *save_regs = &rt.pool[rt.ncaller];
    int nsaved = rt.npool - rt.ncaller;
    uint32_t saved_mask = 0;
    bool global_ok = false;
    if (!getenv("TINYC_NO_REGALLOC")) {
        // Global (whole-function) linear scan by default; it keeps cross-block
        // and loop-carried values resident across their live range. Very large
        // functions bail (A64_GLOBAL_BAIL) and fall back to the block-local
        // allocator, as does TINYC_BLOCK_REGALLOC=1 (A/B debugging aid).
        saved_mask = RA_BAIL;
        if (!getenv("TINYC_BLOCK_REGALLOC"))
            saved_mask = mlir_regalloc_global(ctx, src_region, n_blocks, &rm,
                                           &sm, &nslots, &rt);
        global_ok = (saved_mask != RA_BAIL);
        if (!global_ok) {
            cs_used = 0;
            saved_mask = mlir_regalloc_cfg(ctx, src_region, n_blocks, &rm, &rt);
        }
    }

    // Assign frame slots. On the global path alloc_regs_global already filled
    // `sm` with REUSED slots for spilled values and set `nslots`; the post-pass
    // only places allocator-missed values (params under no-homing, and the
    // emit-no-code skip/memspine values) into isolated unique slots. On every
    // other path (block-local, global bail, or regalloc disabled) fall back to
    // the simple unique-slot-per-value assignment (no reuse) which the
    // block-local path and giant bailed functions still use.
    if (global_ok) {
        for (size_t b = 0; b < n_blocks; b++)
            assign_post_slots(ctx, &sm, &rm, do_fuse ? &skip : NULL, &memspine,
                              do_fuse ? &uc : NULL, b == 0,
                              MLIR_GetRegionBlock(ctx, src_region, b), &nslots);
    } else {
        for (size_t b = 0; b < n_blocks; b++)
            assign_slots_block(ctx, &sm, MLIR_GetRegionBlock(ctx, src_region, b),
                               &nslots);
    }
    uint32_t cs_off[16];
    memset(cs_off, 0, sizeof(cs_off));
    if (cs_used) {
        for (int pk = 0; pk < rt.ncaller && pk < 16; pk++)
            if (cs_used & (1u << pk)) cs_off[pk] = (uint32_t)(nslots++) * 8u;
    }
    if (getenv("TINYC_SLOT_STATS"))
        fprintf(stderr, "SLOTSTAT %.*s nslots=%d blocks=%zu global=%d\n",
                (int)sym.size, sym.str, nslots, n_blocks, global_ok);
    if (nslots > (1 << 20))
        A64_FAIL("llvm->aarch64: function '%.*s' needs %d slots "
                 "(frame too large for the trivial allocator)\n",
                 (int)sym.size, sym.str, nslots);
    uint32_t slot_bytes = (uint32_t)nslots * 8u;
    uint32_t base_bytes = slot_bytes + alloca_bytes;

    uint32_t num_saved = 0;
    for (uint32_t mtmp = saved_mask; mtmp; mtmp &= mtmp - 1) num_saved++;
    uint32_t save_base = (base_bytes + 7u) & ~7u;
    uint32_t frame_size = (save_base + num_saved * 8u + 15u) & ~15u;
    uint32_t dot_scratch = 0;
    bool has_fdot = region_has_fdot(ctx, src_region);
    if (has_fdot) {
        // 32 bytes: ptrA, ptrB, acc bits. frame_size is already 16-aligned,
        // so appending 32 keeps the 16-byte alignment. Offset 0 is legal
        // when the function otherwise needs no frame.
        dot_scratch = frame_size;
        frame_size += 32;
    }
    if (frame_size > 0xff0000u)
        A64_FAIL("llvm->aarch64: function '%.*s' frame %u too large\n",
                 (int)sym.size, sym.str, frame_size);

    MLIR_RegionHandle out_reg = MLIR_CreateRegion(ctx);
    MLIR_BlockHandle *src_blks = (MLIR_BlockHandle *)malloc(
        n_blocks * sizeof(MLIR_BlockHandle));
    MLIR_BlockHandle *out_blks = (MLIR_BlockHandle *)malloc(
        n_blocks * sizeof(MLIR_BlockHandle));
    for (size_t b = 0; b < n_blocks; b++) {
        src_blks[b] = MLIR_GetRegionBlock(ctx, src_region, b);
        out_blks[b] = MLIR_CreateBlock(ctx);
        MLIR_AppendRegionBlock(ctx, out_reg, out_blks[b]);
    }

    SlotMap selfuse = {0}; selfuse.arena = MLIR_GetArenaAllocator(ctx);
    SlotMap sel_icmp = {0}; sel_icmp.arena = MLIR_GetArenaAllocator(ctx);
    LowerCtx L = { ctx, &sm, out_reg, out_blks[0], sym, frame_size,
                   &am, slot_bytes, gm, nargs, &rm, &cm,
                   do_fuse ? &skip : NULL, MLIR_INVALID_HANDLE,
                   do_memfuse ? &memfuse : NULL,
                   do_shiftfuse ? &shiftfuse : NULL,
                   do_globalpin ? &gfuse : NULL,
                   do_addrfuse ? &addrfuse : NULL,
                   do_fuse ? &selfuse : NULL,
                   do_fuse ? &sel_icmp : NULL, true };
    L.dot_scratch = dot_scratch;
    L.has_fdot = has_fdot;
    L.call_save_mask = cs_used ? &call_save_mask : NULL;
    L.call_save_ncaller = cs_used ? rt.ncaller : 0;
    for (int pk = 0; pk < rt.ncaller && pk < 16; pk++) {
        L.call_save_reg[pk] = rt.pool[pk];
        L.call_save_off[pk] = cs_off[pk];
    }

    // Prologue + incoming-param placement in the entry block. Now that the
    // allocator pool includes the argument registers x0..x8, a param may be
    // homed in an argument register that ALSO carries another incoming param,
    // so the reg-param placement is a general parallel move (sources x0..x7,
    // destinations homed reg or frame slot) resolved through resolve_parallel.
    // Stack params (i>=8) arrive in memory at [x29,#16+...], so their loads
    // never alias an arg register and stay sequential. emit_callee_saves ran
    // first, so a param homed in a callee-saved register overwrites an
    // already-saved value.
    if (compact_frame_ok(saved_mask, save_base, frame_size))
        emit_compact_frame(ctx, out_blks[0], saved_mask, save_regs, nsaved, frame_size, false);
    else {
        emit_prologue(ctx, out_blks[0], frame_size);
        emit_callee_saves(ctx, out_blks[0], saved_mask, save_regs, nsaved, save_base, false);
    }
    L.cur = out_blks[0];
    {
        size_t nreg = nargs < 8 ? nargs : 8;
        if (nreg) {
            Arena *par = MLIR_GetArenaAllocator(ctx);
            Loc *psrc = (Loc *)arena_alloc(par, nreg * sizeof(Loc));
            Loc *pds  = (Loc *)arena_alloc(par, nreg * sizeof(Loc));
            uint8_t *pdone = (uint8_t *)arena_alloc(par, nreg * sizeof(uint8_t));
            for (size_t i = 0; i < nreg; i++) {
                MLIR_ValueHandle pv = MLIR_GetBlockArg(ctx, entry_src, i);
                psrc[i].k = LK_REG; psrc[i].reg = (uint8_t)i;
                pds[i] = edge_dst_loc(&L, pv);
                if (pds[i].k == LK_NONE) {
                    int32_t u = 0;
                    if (do_fuse && (!sm_get(&uc, pv, &u) || u == 0)) {
                        pdone[i] = 1;
                        continue;
                    }
                    A64_FAIL("llvm->aarch64: undefined param in '%.*s'\n",
                             (int)sym.size, sym.str);
                }
                pdone[i] = loc_eq(psrc[i], pds[i]) ? 1 : 0;
            }
            resolve_parallel(&L, psrc, pds, pdone, nreg, /*sb=*/31);
        }
    }
    for (size_t i = 8; i < nargs; i++) {
        MLIR_ValueHandle pv = MLIR_GetBlockArg(ctx, entry_src, i);
        int32_t hr, u = 0;
        if (sm_get(&rm, pv, &hr)) {
            emit_ldr_x_off(ctx, out_blks[0], (uint8_t)hr, 29,
                           (uint32_t)(16u + (i - 8) * 8u));
        } else if (sm_get(&sm, pv, &hr)) {
            emit_ldr_x_off(ctx, out_blks[0], 9, 29, (uint32_t)(16u + (i - 8) * 8u));
            store_value(ctx, out_blks[0], &sm, pv, 9);
        } else if (!(do_fuse && (!sm_get(&uc, pv, &u) || u == 0))) {
            A64_FAIL("llvm->aarch64: undefined stack param in '%.*s'\n",
                     (int)sym.size, sym.str);
        }
    }

    uint8_t *jskip = (uint8_t *)calloc(n_blocks ? n_blocks : 1, 1);
    for (size_t b = 0; b < n_blocks; b++) {
        if (jskip[b]) continue;
        L.cur = out_blks[b];
        MLIR_BlockHandle sb = src_blks[b];
        size_t no = MLIR_GetBlockNumOps(ctx, sb);
        if (no == 0) {
            fprintf(stderr, "llvm->aarch64: empty block in '%.*s'\n",
                    (int)sym.size, sym.str);
            free(src_blks); free(out_blks); free(jskip);
            return MLIR_INVALID_HANDLE;
        }
        // Compute the branch-fusion plan for this block's terminator before
        // lowering its ops (so folded chain ops are skipped and the root icmp
        // is lowered cmp-only).
        FusePlan plan = { false, MLIR_INVALID_HANDLE, 0 };
        MLIR_OpHandle term0 = MLIR_GetBlockOp(ctx, sb, no - 1);
        if (do_fuse && MLIR_GetOpType(ctx, term0) == OP_TYPE_LLVM_COND_BR &&
            MLIR_GetOpNumOperands(ctx, term0) >= 1) {
            plan = analyze_cond_fusion(&L, term0, sb, &uc, &skip);
        }
        L.fuse_root = plan.fuse ? plan.root : MLIR_INVALID_HANDLE;
        // Fuse single-use `llvm.icmp` directly into a same-block `llvm.select`
        // when no flag-clobbering op sits between them (avoids cset+cmp).
        if (do_fuse && g_a64_opt_level >= 1) {
            for (size_t i = 0; i + 1 < no; i++) {
                MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
                if (MLIR_GetOpType(ctx, o) != OP_TYPE_LLVM_SELECT) continue;
                MLIR_ValueHandle sres = MLIR_GetOpResult(ctx, o, 0);
                int32_t dummy;
                if (sm_get(&skip, sres, &dummy)) continue;
                MLIR_ValueHandle cond = MLIR_GetOpOperand(ctx, o, 0);
                int32_t c_cnt = 0;
                if (!sm_get(&uc, cond, &c_cnt) || c_cnt != 1) continue;
                MLIR_OpHandle dop = MLIR_GetValueDefiningOp(ctx, cond);
                if (dop == MLIR_INVALID_HANDLE || dop == L.fuse_root ||
                    MLIR_GetOpType(ctx, dop) != OP_TYPE_LLVM_ICMP) continue;
                if (sm_get(&skip, cond, &dummy)) continue;
                MLIR_AttributeHandle pa = MLIR_GetOpAttr(ctx, dop, MLIR_KEY_PREDICATE);
                if (pa == MLIR_INVALID_HANDLE) continue;
                int fcond = icmp_pred_to_cond(MLIR_GetAttributeInteger(ctx, pa));
                if (fcond < 0) continue;
                bool found = false, clean = true;
                for (size_t k = i; k > 0; ) {
                    k--;
                    MLIR_OpHandle m = MLIR_GetBlockOp(ctx, sb, k);
                    if (m == dop) { found = true; break; }
                    if (MLIR_GetOpNumResults(ctx, m) == 1 &&
                        sm_get(&skip, MLIR_GetOpResult(ctx, m, 0), &dummy))
                        continue;
                    MLIR_OpType mt = MLIR_GetOpType(ctx, m);
                    switch (mt) {
                    case OP_TYPE_LLVM_MLIR_CONSTANT: case OP_TYPE_LLVM_MLIR_ZERO:
                    case OP_TYPE_LLVM_ADD: case OP_TYPE_LLVM_SUB:
                    case OP_TYPE_LLVM_MUL: case OP_TYPE_LLVM_AND:
                    case OP_TYPE_LLVM_OR: case OP_TYPE_LLVM_XOR:
                    case OP_TYPE_LLVM_SHL: case OP_TYPE_LLVM_LSHR:
                    case OP_TYPE_LLVM_ASHR: case OP_TYPE_LLVM_SEXT:
                    case OP_TYPE_LLVM_ZEXT: case OP_TYPE_LLVM_TRUNC:
                    case OP_TYPE_LLVM_GEP: case OP_TYPE_LLVM_LOAD:
                    case OP_TYPE_LLVM_STORE: case OP_TYPE_LLVM_BITCAST:
                    case OP_TYPE_LLVM_PTRTOINT: case OP_TYPE_LLVM_INTTOPTR:
                        break;
                    default:
                        clean = false;
                        break;
                    }
                    if (!clean) break;
                }
                if (found && clean) {
                    sm_put(&sel_icmp, cond, 1);
                    sm_put(&selfuse, sres, fcond);
                }
            }
        }
        // Detect sibling tail call (`call; return` or `call; br ^retblk(%r)`
        // where `^retblk` is a 1-op return block) when no local allocas exist.
        MLIR_OpHandle tail_call = MLIR_INVALID_HANDLE;
        if (g_a64_opt_level >= 1 && !getenv("TINYC_NO_TAILCALL") &&
            alloca_bytes == 0 && !has_fdot && nargs <= 8 && no >= 2) {
            MLIR_OpHandle cand = MLIR_GetBlockOp(ctx, sb, no - 2);
            int32_t ic_dummy = 0;
            if (MLIR_GetOpType(ctx, cand) == OP_TYPE_LLVM_CALL &&
                !(inline_calls.n > 0 && sm_get(&inline_calls, (MLIR_ValueHandle)cand, &ic_dummy))) {
                MLIR_AttributeHandle c_cal = MLIR_GetOpAttr(ctx, cand, MLIR_KEY_CALLEE);
                MLIR_AttributeHandle c_vct = MLIR_GetOpAttr(ctx, cand, MLIR_KEY_VAR_CALLEE_TYPE);
                bool c_va = false;
                if (c_vct != MLIR_INVALID_HANDLE) {
                    MLIR_TypeHandle ft = MLIR_GetAttributeTypeValue(ctx, c_vct);
                    if (ft != MLIR_INVALID_HANDLE && MLIR_GetTypeFunctionIsVarArg(ctx, ft))
                        c_va = true;
                }
                size_t c_nop = MLIR_GetOpNumOperands(ctx, cand);
                bool c_direct_ok = (c_cal != MLIR_INVALID_HANDLE && c_nop <= 8);
                bool c_ind_ok = (c_cal == MLIR_INVALID_HANDLE && c_nop >= 1 && c_nop <= 9);
                if ((c_direct_ok || c_ind_ok) && !c_va) {
                    size_t c_nres = MLIR_GetOpNumResults(ctx, cand);
                    MLIR_ValueHandle c_res = c_nres == 1 ? MLIR_GetOpResult(ctx, cand, 0) : MLIR_INVALID_HANDLE;
                    MLIR_OpType t0 = MLIR_GetOpType(ctx, term0);
                    bool match_ret = false;
                    if (t0 == OP_TYPE_LLVM_RETURN) {
                        size_t nr = MLIR_GetOpNumOperands(ctx, term0);
                        if (nr == 0) match_ret = true;
                        else if (nr == 1 && c_nres == 1 && MLIR_GetOpOperand(ctx, term0, 0) == c_res)
                            match_ret = true;
                    } else if (t0 == OP_TYPE_LLVM_BR) {
                        MLIR_BlockHandle rb = MLIR_GetOpSuccessor(ctx, term0, 0);
                        if (MLIR_GetBlockNumOps(ctx, rb) == 1) {
                            MLIR_OpHandle rop = MLIR_GetBlockOp(ctx, rb, 0);
                            if (MLIR_GetOpType(ctx, rop) == OP_TYPE_LLVM_RETURN) {
                                size_t nr = MLIR_GetOpNumOperands(ctx, rop);
                                size_t nso = MLIR_GetOpNumSuccessorOperands(ctx, term0, 0);
                                if (nr == 0 && nso == 0) match_ret = true;
                                else if (nr == 1 && nso == 1 && c_nres == 1 &&
                                         MLIR_GetBlockNumArgs(ctx, rb) == 1 &&
                                         MLIR_GetOpOperand(ctx, rop, 0) == MLIR_GetBlockArg(ctx, rb, 0) &&
                                         MLIR_GetOpSuccessorOperand(ctx, term0, 0, 0) == c_res)
                                    match_ret = true;
                            }
                        }
                    }
                    if (match_ret) tail_call = cand;
                }
            }
        }
        size_t body_end = (tail_call != MLIR_INVALID_HANDLE) ? (no - 2) : (no - 1);
        L.fp_d0_val = MLIR_INVALID_HANDLE;
        for (size_t i = 0; i < body_end; i++) {
            MLIR_OpHandle o = MLIR_GetBlockOp(ctx, sb, i);
            if (do_fuse && MLIR_GetOpNumResults(ctx, o) == 1) {
                int32_t dummy;
                if (sm_get(&skip, MLIR_GetOpResult(ctx, o, 0), &dummy)) continue;
            }
            if (MLIR_GetOpType(ctx, o) != OP_TYPE_LLVM_STORE)
                L.fp_d0_val = MLIR_INVALID_HANDLE;
            if (do_fuse && g_a64_opt_level >= 1 && i + 1 < body_end) {
                MLIR_OpType ot = MLIR_GetOpType(ctx, o);
                if (ot == OP_TYPE_LLVM_FADD || ot == OP_TYPE_LLVM_FSUB ||
                    ot == OP_TYPE_LLVM_FMUL || ot == OP_TYPE_LLVM_FDIV) {
                    MLIR_ValueHandle r = MLIR_GetOpResult(ctx, o, 0);
                    int32_t cnt = 0;
                    MLIR_OpHandle nx = MLIR_GetBlockOp(ctx, sb, i + 1);
                    if (fp_width(ctx, r) == 64 && sm_get(&uc, r, &cnt) && cnt == 1 &&
                        MLIR_GetOpType(ctx, nx) == OP_TYPE_LLVM_STORE &&
                        MLIR_GetOpOperand(ctx, nx, 0) == r) {
                        MLIR_ValueHandle sp = MLIR_GetOpOperand(ctx, nx, 1);
                        int32_t dmy = 0;
                        if (!(L.memfuse && sm_get(L.memfuse, sp, &dmy)) &&
                            !(L.gfuse && sm_get(L.gfuse, sp, &dmy)) &&
                            !(L.addrfuse && sm_get(L.addrfuse, sp, &dmy)))
                            L.fp_d0_val = r;
                    }
                }
            }
            lower_op(&L, o);
            if (!L.ok) { free(src_blks); free(out_blks); free(jskip); return MLIR_INVALID_HANDLE; }
        }
        L.fp_d0_val = MLIR_INVALID_HANDLE;
        if (tail_call != MLIR_INVALID_HANDLE) {
            MLIR_AttributeHandle tc_cal = MLIR_GetOpAttr(ctx, tail_call, MLIR_KEY_CALLEE);
            bool tc_is_ind = (tc_cal == MLIR_INVALID_HANDLE);
            size_t tno = MLIR_GetOpNumOperands(ctx, tail_call);
            if (tno) {
                Arena *ar = MLIR_GetArenaAllocator(ctx);
                Loc *tsrc = (Loc *)arena_alloc(ar, tno * sizeof(Loc));
                Loc *tds  = (Loc *)arena_alloc(ar, tno * sizeof(Loc));
                uint8_t *tdone = (uint8_t *)arena_alloc(ar, tno * sizeof(uint8_t));
                for (size_t k = 0; k < tno; k++) {
                    tsrc[k] = edge_src_loc(&L, MLIR_GetOpOperand(ctx, tail_call, k));
                    if (tsrc[k].k == LK_NONE) {
                        free(src_blks); free(out_blks); free(jskip);
                        A64_FAIL("llvm->aarch64: undefined tail-call arg in '%.*s'\n",
                                 (int)sym.size, sym.str);
                    }
                    tds[k].k = LK_REG;
                    tds[k].reg = tc_is_ind ? (k == 0 ? 8u : (uint8_t)(k - 1)) : (uint8_t)k;
                    tdone[k] = loc_eq(tsrc[k], tds[k]) ? 1 : 0;
                }
                resolve_parallel(&L, tsrc, tds, tdone, tno, /*sb=*/31);
            }
            if (compact_frame_ok(saved_mask, save_base, frame_size))
                emit_compact_frame(ctx, L.cur, saved_mask, save_regs, nsaved, frame_size, true);
            else {
                emit_callee_saves(ctx, L.cur, saved_mask, save_regs, nsaved, save_base, true);
                emit_epilogue(ctx, L.cur, frame_size);
            }
            if (tc_is_ind) {
                emit_tail_br(ctx, L.cur, 8, (int32_t)(tno - 1));
            } else {
                string tnm = MLIR_GetAttributeAsString(ctx, tc_cal);
                if (tnm.size > 0 && tnm.str[0] == '@') { tnm.str++; tnm.size--; }
                emit_tail_b(ctx, L.cur, tnm, (int32_t)tno);
            }
            continue;
        }
        MLIR_OpHandle term = term0;
        MLIR_OpType tn_ty = MLIR_GetOpType(ctx, term);
        if (tn_ty == OP_TYPE_LLVM_RETURN) {
            size_t nr = MLIR_GetOpNumOperands(ctx, term);
            if (nr == 1) {
                if (!mat_into(&L, MLIR_GetOpOperand(ctx, term, 0), 0)) {
                    fprintf(stderr, "llvm->aarch64: undefined return value "
                            "in '%.*s'\n", (int)sym.size, sym.str);
                    free(src_blks); free(out_blks); free(jskip);
                    return MLIR_INVALID_HANDLE;
                }
            } else if (nr > 1) {
                fprintf(stderr, "llvm->aarch64: multi-value return\n");
                free(src_blks); free(out_blks); free(jskip);
                return MLIR_INVALID_HANDLE;
            }
            if (compact_frame_ok(saved_mask, save_base, frame_size))
                emit_compact_frame(ctx, L.cur, saved_mask, save_regs, nsaved, frame_size, true);
            else {
                emit_callee_saves(ctx, L.cur, saved_mask, save_regs, nsaved, save_base, true);
                emit_epilogue(ctx, L.cur, frame_size);
            }
            emit_ret(ctx, L.cur);
        } else if (tn_ty == OP_TYPE_LLVM_BR) {
            emit_edge_copies(&L, term, 0);
            if (!L.ok) { free(src_blks); free(out_blks); free(jskip); return MLIR_INVALID_HANDLE; }
            MLIR_BlockHandle d = map_block(src_blks, out_blks, n_blocks,
                                           MLIR_GetOpSuccessor(ctx, term, 0));
            emit_b(ctx, L.cur, d);
        } else if (tn_ty == OP_TYPE_LLVM_COND_BR &&
                   try_emit_jtab(&L, sb, src_blks, out_blks, n_blocks, jskip, b)) {
            // Dense switch lowered to a jump table.
        } else if (tn_ty == OP_TYPE_LLVM_COND_BR) {
            if (MLIR_GetOpNumOperands(ctx, term) < 1) {
                fprintf(stderr, "llvm->aarch64: llvm.cond_br missing condition "
                        "in '%.*s'\n", (int)sym.size, sym.str);
                free(src_blks); free(out_blks); free(jskip);
                return MLIR_INVALID_HANDLE;
            }
            // When the condition was fused, the root cmp has already been
            // emitted (cmp-only) into this block and NZCV is live; branch on
            // the flags. Otherwise materialise the condition and test for !=0.
            if (!plan.fuse) {
                if (!mat_into(&L, MLIR_GetOpOperand(ctx, term, 0), 9)) {
                    fprintf(stderr, "llvm->aarch64: undefined cond_br condition "
                            "in '%.*s'\n", (int)sym.size, sym.str);
                    free(src_blks); free(out_blks); free(jskip);
                    return MLIR_INVALID_HANDLE;
                }
            }
            MLIR_BlockHandle real_t = map_block(src_blks, out_blks, n_blocks,
                                                MLIR_GetOpSuccessor(ctx, term, 0));
            MLIR_BlockHandle real_f = map_block(src_blks, out_blks, n_blocks,
                                                MLIR_GetOpSuccessor(ctx, term, 1));
            size_t nso_t = MLIR_GetOpNumSuccessorOperands(ctx, term, 0);
            size_t nso_f = MLIR_GetOpNumSuccessorOperands(ctx, term, 1);
            // Edges that carry block-arg operands get a landing block that
            // performs the copies before jumping to the real successor; this
            // splits exactly the operand-carrying edges (no critical-edge
            // hazard). Operand-free edges branch straight to the successor.
            MLIR_BlockHandle br_t = real_t, br_f = real_f;
            MLIR_BlockHandle cur = L.cur;
            if (nso_t) {
                br_t = MLIR_CreateBlock(ctx);
                MLIR_AppendRegionBlock(ctx, out_reg, br_t);
            }
            if (nso_f) {
                br_f = MLIR_CreateBlock(ctx);
                MLIR_AppendRegionBlock(ctx, out_reg, br_f);
            }
            if (plan.fuse) {
                if (plan.zt) {
                    uint8_t r = use_val(&L, plan.zt_val, 9);
                    if (!L.ok) { free(src_blks); free(out_blks); free(jskip); return MLIR_INVALID_HANDLE; }
                    if (plan.tb_bit >= 0) {
                        if (plan.zt_nz) emit_tbnz(ctx, cur, r, (uint8_t)plan.tb_bit, br_t);
                        else            emit_tbz(ctx, cur, r, (uint8_t)plan.tb_bit, br_t);
                    } else {
                        if (plan.zt_nz) emit_cbnz(ctx, cur, r, plan.zt_sf, br_t);
                        else            emit_cbz(ctx, cur, r, plan.zt_sf, br_t);
                    }
                } else {
                    emit_bcond(ctx, cur, plan.cond, br_t);
                }
            } else {
                emit_cbnz(ctx, cur, 9, false, br_t);
            }
            emit_b(ctx, cur, br_f);
            if (nso_t) {
                L.cur = br_t;
                emit_edge_copies(&L, term, 0);
                if (!L.ok) { free(src_blks); free(out_blks); free(jskip); return MLIR_INVALID_HANDLE; }
                if (MLIR_GetBlockNumOps(ctx, br_t) == 0) {
                    size_t cno = MLIR_GetBlockNumOps(ctx, cur);
                    if (cno >= 2) MLIR_SetOpSuccessor(ctx, MLIR_GetBlockOp(ctx, cur, cno - 2), 0, real_t);
                } else {
                    emit_b(ctx, br_t, real_t);
                }
            }
            if (nso_f) {
                L.cur = br_f;
                emit_edge_copies(&L, term, 1);
                if (!L.ok) { free(src_blks); free(out_blks); free(jskip); return MLIR_INVALID_HANDLE; }
                if (MLIR_GetBlockNumOps(ctx, br_f) == 0) {
                    size_t cno = MLIR_GetBlockNumOps(ctx, cur);
                    if (cno >= 1) MLIR_SetOpSuccessor(ctx, MLIR_GetBlockOp(ctx, cur, cno - 1), 0, real_f);
                } else {
                    emit_b(ctx, br_f, real_f);
                }
            }
        } else {
            string tn = MLIR_GetOpTypeName(ctx, tn_ty);
            fprintf(stderr, "llvm->aarch64: block in '%.*s' ends in "
                    "unsupported terminator '%.*s'\n",
                    (int)sym.size, sym.str, (int)tn.size, tn.str);
            free(src_blks); free(out_blks); free(jskip);
            return MLIR_INVALID_HANDLE;
        }
    }
    free(src_blks);
    free(out_blks);
    free(jskip);

    rotate_simple_latch(ctx, out_reg);
    prefer_false_fallthrough(ctx, out_reg);
    peephole_region(ctx, out_reg, slot_bytes, L.has_split_blocks);
    if (thread_jtab_dispatch(ctx, out_reg))
        peephole_region(ctx, out_reg, slot_bytes, L.has_split_blocks);
    layout_a64_blocks(ctx, out_reg, sym);
    if (tail_dup_a64_blocks(ctx, out_reg))
        peephole_region(ctx, out_reg, slot_bytes, L.has_split_blocks);
    invert_fallthrough_branches(ctx, out_reg);
    if (saved_mask == 0) elide_leaf_frame(ctx, out_reg);

    MLIR_NamedAttr attrs[1];
    attrs[0] = attr_s(ctx, MLIR_KEY_SYM_NAME, sym.str, sym.size);
    MLIR_RegionHandle regs[1] = { out_reg };
    MLIR_OpSpec spec = {0};
    spec.type = OP_TYPE_AARCH64_FUNC;
    spec.attrs = attrs;
    spec.n_attrs = 1;
    spec.regions = regs;
    spec.n_regions = 1;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}

// line code in a single block (no control flow). Uses the trivial
// spill-everything allocator: every SSA value lives in a frame slot.
// Functions with control flow have more than one block and are handled by
// select_func_cfg.
// ---------------------------------------------------------------------------
static MLIR_OpHandle select_func(MLIR_Context *ctx, MLIR_OpHandle fn,
                                 string sym, GlobalMap *gm) {
    MLIR_RegionHandle src_region = MLIR_GetOpRegion(ctx, fn, 0);
    // One block or many: the CFG path register-allocates and folds addressing
    // modes. The spill-everything body below is only the empty-region error.
    if (MLIR_GetRegionNumBlocks(ctx, src_region) >= 1)
        return select_func_cfg(ctx, fn, sym, gm);
    if (MLIR_GetRegionNumBlocks(ctx, src_region) != 1) {
        A64_FAIL("llvm->aarch64: function '%.*s' has an empty body "
                 "(expected at least one block)\n",
                 (int)sym.size, sym.str);
    }
    MLIR_BlockHandle src_blk = MLIR_GetRegionBlock(ctx, src_region, 0);
    size_t nargs = MLIR_GetBlockNumArgs(ctx, src_blk);
    if (nargs > 64) {
        A64_FAIL("llvm->aarch64: function '%.*s' has %zu parameters "
                 "(>64 not supported)\n",
                 (int)sym.size, sym.str, nargs);
    }

    MLIR_BlockHandle  out_blk = MLIR_CreateBlock(ctx);
    MLIR_RegionHandle out_reg = MLIR_CreateRegion(ctx);
    MLIR_AppendRegionBlock(ctx, out_reg, out_blk);

    SlotMap sm = {0};
    sm.arena = MLIR_GetArenaAllocator(ctx);
    int32_t nslots = 0;
    assign_slots_block(ctx, &sm, src_blk, &nslots);
    if (nslots > (1 << 20)) {
        A64_FAIL("llvm->aarch64: function '%.*s' needs %d slots "
                 "(frame too large for the trivial allocator)\n",
                 (int)sym.size, sym.str, nslots);
    }
    uint32_t slot_bytes = (uint32_t)nslots * 8u;

    SlotMap am = {0};
    am.arena = MLIR_GetArenaAllocator(ctx);
    uint32_t alloca_bytes = 0;
    if (!collect_allocas(ctx, &am, src_blk, &alloca_bytes)) {
        A64_FAIL("llvm->aarch64: function '%.*s' has an unsupported alloca\n",
                 (int)sym.size, sym.str);
    }
    uint32_t frame_size = (slot_bytes + alloca_bytes + 15u) & ~15u;
    if (frame_size > 0xff0000u)
        A64_FAIL("llvm->aarch64: function '%.*s' frame %u too large\n",
                 (int)sym.size, sym.str, frame_size);

    emit_prologue(ctx, out_blk, frame_size);
    for (size_t i = 0; i < nargs && i < 8; i++)
        store_value(ctx, out_blk, &sm, MLIR_GetBlockArg(ctx, src_blk, i), (uint8_t)i);
    // Args 8.. arrive on the caller's stack. After the prologue x29 (fp) points
    // at the saved {fp,lr} pair, so the first stack arg is at [x29, #16].
    for (size_t i = 8; i < nargs; i++) {
        emit_ldr_x_off(ctx, out_blk, 9, 29, (uint32_t)(16u + (i - 8) * 8u));
        store_value(ctx, out_blk, &sm, MLIR_GetBlockArg(ctx, src_blk, i), 9);
    }

    ConstMap cm = {0};
    cm.arena = MLIR_GetArenaAllocator(ctx);
    build_const_map(ctx, &cm, src_blk);

    LowerCtx L = { ctx, &sm, out_reg, out_blk, sym, frame_size,
                   &am, slot_bytes, gm, nargs, NULL, &cm,
                   NULL, MLIR_INVALID_HANDLE, NULL, NULL, NULL, NULL, NULL, NULL, true };
    MLIR_OpHandle term = lower_block_ops(&L, src_blk);
    if (!L.ok) return MLIR_INVALID_HANDLE;

    // Function terminator: llvm.return.
    if (MLIR_GetOpType(ctx, term) != OP_TYPE_LLVM_RETURN)
        A64_FAIL("llvm->aarch64: function '%.*s' does not end in llvm.return\n",
                 (int)sym.size, sym.str);
    size_t no = MLIR_GetOpNumOperands(ctx, term);
    if (no == 1) {
        if (!mat_into(&L, MLIR_GetOpOperand(ctx, term, 0), 0))
            A64_FAIL("llvm->aarch64: undefined return value in '%.*s'\n",
                     (int)sym.size, sym.str);
    } else if (no > 1) {
        A64_FAIL("llvm->aarch64: multi-value return\n");
    }
    emit_epilogue(ctx, L.cur, frame_size);
    emit_ret(ctx, L.cur);

    peephole_region(ctx, out_reg, slot_bytes, L.has_split_blocks);

    MLIR_NamedAttr attrs[1];
    attrs[0] = attr_s(ctx, MLIR_KEY_SYM_NAME, sym.str, sym.size);
    MLIR_RegionHandle regs[1] = { out_reg };
    MLIR_OpSpec spec = {0};
    spec.type = OP_TYPE_AARCH64_FUNC;
    spec.attrs = attrs;
    spec.n_attrs = 1;
    spec.regions = regs;
    spec.n_regions = 1;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}

// Synthesise `_start`: initialise pointer globals (PC-relative, so they work
// under ASLR), then `bl main; bl _exit`. Exported and emitted first so the
// Mach-O encoder lands LC_MAIN.entryoff on it.
//
// For the `--from-wasm` path the lifter emits a `__wasm_linmem_base` i64
// global; when present we additionally:
//   * mmap a 4 GiB lazily-backed anonymous region (the wasm32 linear memory),
//     store its base into `__wasm_linmem_base`, and memcpy the initialised
//     data image (the `__wasm_linmem` template) into its front;
//   * stash the process argc/argv into `__wasm_argc` / `__wasm_argv` so the
//     WASI args_get / args_sizes_get shims can recover them.
// The 4 GiB reservation means `memory.grow` never needs real allocation
// (pages fault in on first touch), mirroring a conventional crt0.
static MLIR_OpHandle synth_start(MLIR_Context *ctx, string main_name,
                                 bool has_platform_init,
                                 PtrReloc *relocs, size_t n_relocs,
                                 GlobalMap *gm) {
    MLIR_BlockHandle  blk = MLIR_CreateBlock(ctx);
    MLIR_RegionHandle reg = MLIR_CreateRegion(ctx);
    MLIR_AppendRegionBlock(ctx, reg, blk);

    string tgt = str_from_cstr_view("linmem_template");

    // wasm linear-memory setup (from-wasm path only).
    uint32_t base_off = 0, base_sz = 0;
    bool has_linmem = gm && gmap_get_cstr(gm, "__wasm_linmem_base",
                                          &base_off, &base_sz);
    uint32_t tmpl_off = 0, tmpl_sz = 0;
    bool has_tmpl = gm && gmap_get_cstr(gm, "__wasm_linmem",
                                        &tmpl_off, &tmpl_sz);
    uint32_t argc_off = 0, argv_off = 0;
    bool has_argc = gm && gmap_get_cstr(gm, "__wasm_argc", &argc_off, NULL) &&
                    gmap_get_cstr(gm, "__wasm_argv", &argv_off, NULL);

    if (has_linmem) {
        // Save dyld-supplied argc (x0) / argv (x1) across the mmap/memcpy
        // calls (which clobber x0..x18). 16-byte frame: [sp,#0]=argc, [sp,#8]=argv.
        emit_prologue(ctx, blk, 16);
        emit_str_x(ctx, blk, 0, 31, 0);
        emit_str_x(ctx, blk, 1, 31, 8);

        // mmap(NULL, 4 GiB, PROT_READ|WRITE, MAP_ANON|MAP_PRIVATE, -1, 0).
        emit_movz(ctx, blk, 0, 0, 0, true);        // x0 = NULL
        emit_movz(ctx, blk, 1, 1, 2, true);        // x1 = 1<<32 = 4 GiB
        emit_movz(ctx, blk, 2, 3, 0, false);       // w2 = PROT_READ|PROT_WRITE
        emit_movz(ctx, blk, 3, 0x1002, 0, false);  // w3 = MAP_ANON|MAP_PRIVATE
        emit_movz(ctx, blk, 4, 0xffff, 0, false);  // w4 = -1 (fd)
        emit_movk(ctx, blk, 4, 0xffff, 1, false);
        emit_movz(ctx, blk, 5, 0, 0, true);        // x5 = 0 (offset)
        emit_bl(ctx, blk, str_lit("_mmap"));
        emit_mov_x(ctx, blk, 28, 0);               // x28 = base (callee-saved)

        // __wasm_linmem_base = base.
        emit_adrp_data(ctx, blk, 10, tgt, base_off);
        emit_add_data_lo(ctx, blk, 10, 10, tgt, base_off);
        emit_str_x(ctx, blk, 28, 10, 0);

        // memcpy(base, __wasm_linmem_template, init_size).
        if (has_tmpl && tmpl_sz > 0) {
            emit_mov_x(ctx, blk, 0, 28);
            emit_adrp_data(ctx, blk, 1, tgt, tmpl_off);
            emit_add_data_lo(ctx, blk, 1, 1, tgt, tmpl_off);
            emit_movz(ctx, blk, 2, (uint16_t)(tmpl_sz & 0xffff), 0, true);
            if (tmpl_sz >> 16)
                emit_movk(ctx, blk, 2, (uint16_t)((tmpl_sz >> 16) & 0xffff), 1, true);
            emit_bl(ctx, blk, str_lit("_memcpy"));
        }

        // Reload argc/argv and stash into their globals.
        if (has_argc) {
            emit_ldr_x(ctx, blk, 0, 31, 0);
            emit_ldr_x(ctx, blk, 1, 31, 8);
            emit_adrp_data(ctx, blk, 10, tgt, argc_off);
            emit_add_data_lo(ctx, blk, 10, 10, tgt, argc_off);
            emit_ldst_x(ctx, blk, OP_TYPE_AARCH64_STR_W, 0, 10, 0);
            emit_adrp_data(ctx, blk, 10, tgt, argv_off);
            emit_add_data_lo(ctx, blk, 10, 10, tgt, argv_off);
            emit_str_x(ctx, blk, 1, 10, 0);
        }
        emit_epilogue(ctx, blk, 16);
    }

    // For each pointer slot, compute the target address (PC-relative) and the
    // slot address, then store the target. A function target is that symbol
    // plus target_off bytes (the Mach-O encoder resolves the symbol). A data
    // target is linmem_template plus target_off, with any getelementptr
    // addend already folded in.
    for (size_t k = 0; k < n_relocs; k++) {
        if (relocs[k].fn_target.size > 0) {
            emit_adrp_data(ctx, blk, 9, relocs[k].fn_target, relocs[k].target_off);
            emit_add_data_lo(ctx, blk, 9, 9, relocs[k].fn_target, relocs[k].target_off);
        } else {
            emit_adrp_data(ctx, blk, 9, tgt, relocs[k].target_off);
            emit_add_data_lo(ctx, blk, 9, 9, tgt, relocs[k].target_off);
        }
        emit_adrp_data(ctx, blk, 10, tgt, relocs[k].slot_off);
        emit_add_data_lo(ctx, blk, 10, 10, tgt, relocs[k].slot_off);
        emit_str_x(ctx, blk, 9, 10, 0);
    }

    // Pin x27 = the wasm-globals cluster base (mirrors x28 = linmem base). x27 is
    // reserved out of the allocation pool and callee-saved, so this single setup
    // flows program-wide; every scalar wasm-global access then folds to one
    // ldr/str [x27,#off] (see global-pinning in select_func_cfg). The cluster
    // sits at a ~4.39 MB offset (past the linmem template), so x27 is anchored at
    // that offset (gfuse_anchor), not at the data-section start. Emitted last,
    // after all external startup calls (mmap/memcpy preserve x27 anyway), before
    // `bl main`. Only when a data section exists, so the relocation resolves.
    if (gm && gm->n > 0) {
        uint32_t anchor = gfuse_anchor(gm);
        emit_adrp_data(ctx, blk, 27, tgt, anchor);
        emit_add_data_lo(ctx, blk, 27, 27, tgt, anchor);
    }

    if (has_platform_init) {
        // Preserve dyld-supplied argc (x0), argv (x1), envp (x2) across
        // platform_init(argc, argv, envp) in callee-saved registers x19..x21.
        emit_mov_x(ctx, blk, 19, 0);
        emit_mov_x(ctx, blk, 20, 1);
        emit_mov_x(ctx, blk, 21, 2);
        emit_bl(ctx, blk, str_lit("platform_init"));
        emit_mov_x(ctx, blk, 0, 19);
        emit_mov_x(ctx, blk, 1, 20);
        emit_mov_x(ctx, blk, 2, 21);
    }

    emit_bl(ctx, blk, main_name);
    emit_bl(ctx, blk, str_lit("_exit"));

    MLIR_NamedAttr attrs[2];
    attrs[0] = attr_s(ctx, MLIR_KEY_SYM_NAME, "_start", 6);
    attrs[1] = attr_b(ctx, MLIR_KEY_EXPORTED, true);
    MLIR_RegionHandle regs[1] = { reg };
    MLIR_OpSpec spec = {0};
    spec.type = OP_TYPE_AARCH64_FUNC;
    spec.attrs = attrs;
    spec.n_attrs = 2;
    spec.regions = regs;
    spec.n_regions = 1;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}

// Synthesize `@__tinyc_setjmp(ptr buf) -> i32` and `@__tinyc_longjmp(ptr buf, i32 val)`.
// Layout in `buf` (21 * 8 = 168 bytes; jmp_buf[22] = 176 bytes):
//   [0..11]  x19..x30  (offsets 0..88)
//   [12]     sp        (offset 96)
//   [13..20] d8..d15   (offsets 104..160)
static MLIR_OpHandle synth_setjmp(MLIR_Context *ctx) {
    MLIR_BlockHandle blk = MLIR_CreateBlock(ctx);
    MLIR_RegionHandle reg = MLIR_CreateRegion(ctx);
    MLIR_AppendRegionBlock(ctx, reg, blk);

    for (uint8_t r = 19; r <= 30; r++)
        emit_str_x(ctx, blk, r, 0, (int32_t)((r - 19) * 8));
    // x9 = sp; [x0 + 96] = x9
    emit_add_imm(ctx, blk, 9, 31, 0, true);
    emit_str_x(ctx, blk, 9, 0, 96);
    for (uint8_t d = 8; d <= 15; d++) {
        emit_fmov_gp_v(ctx, blk, false, true, 9, d);
        emit_str_x(ctx, blk, 9, 0, (int32_t)(104 + (d - 8) * 8));
    }
    emit_movz(ctx, blk, 0, 0, 0, false);
    emit_ret(ctx, blk);

    MLIR_NamedAttr attrs[2];
    attrs[0] = attr_s(ctx, MLIR_KEY_SYM_NAME, "__tinyc_setjmp", 14);
    attrs[1] = attr_b(ctx, MLIR_KEY_EXPORTED, false);
    MLIR_RegionHandle regs[1] = { reg };
    MLIR_OpSpec spec = {0};
    spec.type = OP_TYPE_AARCH64_FUNC;
    spec.attrs = attrs;
    spec.n_attrs = 2;
    spec.regions = regs;
    spec.n_regions = 1;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}

static MLIR_OpHandle synth_longjmp(MLIR_Context *ctx) {
    MLIR_BlockHandle blk = MLIR_CreateBlock(ctx);
    MLIR_RegionHandle reg = MLIR_CreateRegion(ctx);
    MLIR_AppendRegionBlock(ctx, reg, blk);

    for (uint8_t r = 19; r <= 30; r++)
        emit_ldr_x(ctx, blk, r, 0, (int32_t)((r - 19) * 8));
    emit_ldr_x(ctx, blk, 9, 0, 96);
    emit_add_imm(ctx, blk, 31, 9, 0, true);
    for (uint8_t d = 8; d <= 15; d++) {
        emit_ldr_x(ctx, blk, 9, 0, (int32_t)(104 + (d - 8) * 8));
        emit_fmov_gp_v(ctx, blk, true, true, d, 9);
    }
    // w0 = (w1 == 0) ? 1 : w1  (cond 0 = EQ)
    emit_cmp_imm(ctx, blk, 1, 0, false);
    emit_movz(ctx, blk, 2, 1, 0, false);
    emit_csel(ctx, blk, 0, 2, 1, 0, false);
    emit_ret(ctx, blk);

    MLIR_NamedAttr attrs[2];
    attrs[0] = attr_s(ctx, MLIR_KEY_SYM_NAME, "__tinyc_longjmp", 15);
    attrs[1] = attr_b(ctx, MLIR_KEY_EXPORTED, false);
    MLIR_RegionHandle regs[1] = { reg };
    MLIR_OpSpec spec = {0};
    spec.type = OP_TYPE_AARCH64_FUNC;
    spec.attrs = attrs;
    spec.n_attrs = 2;
    spec.regions = regs;
    spec.n_regions = 1;
    return MLIR_CreateOpFromSpec(ctx, &spec);
}

// ---------------------------------------------------------------------------
// Input guard. The aarch64 backend takes LLVM-dialect input only (see the file
// header). Reject, naming the offending op, anything that is not an `llvm.*`
// op -- at module level or anywhere inside a function / global-initializer
// body -- instead of letting some later code path quietly cope with a
// higher-level dialect (cf.*, scf.*, arith.*, func.*, ...). This is what
// keeps a pre-backend lowering regression from going unnoticed.
// ---------------------------------------------------------------------------
// True if the guard accepts an op of type `t`: an op of the LLVM dialect of
// mlir_ops.def, or an op of a dynamic type named `llvm.*`. The latter are
// module-level ops the module walk skips (llvm.module_flags, llvm.comdat,
// llvm.mlir.global_ctors, ...); inside a function the lowering reports them
// as unsupported, naming the op. Only dynamic types reach the name compare.
static bool op_type_is_llvm(MLIR_Context *ctx, MLIR_OpType t) {
    if (MLIR_OP_TYPE_IN_DIALECT(t, LLVM)) return true;
    if ((unsigned)t < (unsigned)OP_TYPE_COUNT) return false;
    string n = MLIR_GetOpTypeName(ctx, t);
    return n.size > 5 && memcmp(n.str, "llvm.", 5) == 0;
}

// `owner` is the enclosing module-level op (for the diagnostic), or
// MLIR_INVALID_HANDLE while walking the module body itself.
static bool check_llvm_only_block(MLIR_Context *ctx, MLIR_BlockHandle block,
                                  MLIR_OpHandle owner) {
    size_t no = MLIR_GetBlockNumOps(ctx, block);
    for (size_t i = 0; i < no; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, block, i);
        MLIR_OpType t = MLIR_GetOpType(ctx, op);
        if (!op_type_is_llvm(ctx, t)) {
            string n = MLIR_GetOpTypeName(ctx, t);
            string where = str_lit("<module>");
            if (owner != MLIR_INVALID_HANDLE) {
                MLIR_AttributeHandle sa =
                    MLIR_GetOpAttr(ctx, owner, MLIR_KEY_SYM_NAME);
                if (sa != MLIR_INVALID_HANDLE)
                    where = MLIR_GetAttributeString(ctx, sa);
            }
            fprintf(stderr,
                    "llvm->aarch64: op '%.*s' in '%.*s' is not in the LLVM "
                    "dialect; the aarch64 backend takes LLVM-dialect input only "
                    "(lower the module with MLIR_LowerToLLVMDialect first)\n",
                    (int)n.size, n.str, (int)where.size, where.str);
            return false;
        }
        MLIR_OpHandle inner_owner = owner != MLIR_INVALID_HANDLE ? owner : op;
        size_t nr = MLIR_GetOpNumRegions(ctx, op);
        for (size_t r = 0; r < nr; r++) {
            MLIR_RegionHandle rg = MLIR_GetOpRegion(ctx, op, r);
            size_t nb = MLIR_GetRegionNumBlocks(ctx, rg);
            for (size_t b = 0; b < nb; b++) {
                if (!check_llvm_only_block(ctx, MLIR_GetRegionBlock(ctx, rg, b),
                                           inner_owner))
                    return false;
            }
        }
    }
    return true;
}

MLIR_OpHandle mlir_llvm_to_aarch64(MLIR_Context *ctx,
                                   MLIR_OpHandle llvm_module) {
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, llvm_module, 0);
    MLIR_BlockHandle  mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t nops = MLIR_GetBlockNumOps(ctx, mb);
    if (!check_llvm_only_block(ctx, mb, MLIR_INVALID_HANDLE))
        return MLIR_INVALID_HANDLE;

    MLIR_BlockHandle  out_body = MLIR_CreateBlock(ctx);
    MLIR_RegionHandle out_region = MLIR_CreateRegion(ctx);
    MLIR_AppendRegionBlock(ctx, out_region, out_body);

    // Pre-scan module-level globals into a single native data blob.
    GlobalMap gm = {0};
    uint8_t  *gblob = NULL;
    uint32_t  gblob_len = 0;
    PtrReloc *grelocs = NULL;
    size_t    n_grelocs = 0;
    if (!collect_globals(ctx, mb, &gm, &gblob, &gblob_len,
                         &grelocs, &n_grelocs)) {
        free(gm.e); free(gblob); free(grelocs);
        return MLIR_INVALID_HANDLE;
    }

    // Pre-scan defined functions for entry point (`main`, or `app_main` for
    // corec apps) and optional `platform_init` so `_start` can be emitted first.
    bool saw_main = false;
    bool saw_app_main = false;
    bool has_platform_init = false;
    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_FUNC) continue;
        if (!func_has_body(ctx, op)) continue;
        MLIR_AttributeHandle sa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME);
        if (sa == MLIR_INVALID_HANDLE) continue;
        string sym = MLIR_GetAttributeString(ctx, sa);
        if (sym.size == 4 && memcmp(sym.str, "main", 4) == 0) saw_main = true;
        else if (sym.size == 8 && memcmp(sym.str, "app_main", 8) == 0) saw_app_main = true;
        else if (sym.size == 13 && memcmp(sym.str, "platform_init", 13) == 0) has_platform_init = true;
    }
    if (!saw_main && !saw_app_main) {
        free(gm.e); free(gblob); free(grelocs);
        fprintf(stderr, "llvm->aarch64: no defined 'main' function\n");
        return MLIR_INVALID_HANDLE;
    }
    string entry_name = saw_main ? str_lit("main") : str_lit("app_main");

    // `_start` first (entry point); it initialises pointer globals, calls
    // platform_init if defined, then calls main/app_main.
    MLIR_AppendBlockOp(ctx, out_body,
        synth_start(ctx, entry_name, has_platform_init, grelocs, n_grelocs, &gm));

    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_FUNC) continue;
        MLIR_AttributeHandle sa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME);
        string sym = (sa != MLIR_INVALID_HANDLE)
            ? MLIR_GetAttributeString(ctx, sa) : (string){0};
        if (!func_has_body(ctx, op)) {
            // Most declarations (malloc/free, libSystem imports) are skipped —
            // they resolve to imports. macOS has no stable raw-syscall ABI:
            // every OS interaction must go through libSystem, so the
            // __builtin_syscall6 intrinsic (lowered to @__tinyc_syscall6) is
            // rejected here. Raw syscalls belong to the Linux/ELF backend
            // (mlir_llvm_to_x64.c), which lowers the same symbol to `syscall`.
            if (sym.size == 16 && memcmp(sym.str, "__tinyc_syscall6", 16) == 0) {
                fprintf(stderr,
                    "llvm->aarch64: __builtin_syscall6 is not supported on "
                    "macOS (no stable raw-syscall ABI); use libSystem calls "
                    "instead\n");
                free(gm.e); free(gblob); free(grelocs);
                return MLIR_INVALID_HANDLE;
            }
            if (sym.size == 14 && memcmp(sym.str, "__tinyc_setjmp", 14) == 0) {
                MLIR_AppendBlockOp(ctx, out_body, synth_setjmp(ctx));
            } else if (sym.size == 15 && memcmp(sym.str, "__tinyc_longjmp", 15) == 0) {
                MLIR_AppendBlockOp(ctx, out_body, synth_longjmp(ctx));
            }
            continue;
        }
        if (sa == MLIR_INVALID_HANDLE) {
            fprintf(stderr, "llvm->aarch64: llvm.func without sym_name\n");
            free(gm.e); free(gblob); free(grelocs);
            return MLIR_INVALID_HANDLE;
        }
        MLIR_OpHandle fn = select_func(ctx, op, sym, &gm);
        if (fn == MLIR_INVALID_HANDLE) { free(gm.e); free(gblob); free(grelocs); return MLIR_INVALID_HANDLE; }
        MLIR_AppendBlockOp(ctx, out_body, fn);
    }

    // Emit the global data blob as one data_init record (the encoder copies
    // these bytes into the __linmem_template data section).
    if (gblob_len > 0) {
        MLIR_NamedAttr a[2];
        a[0] = attr_i32(ctx, MLIR_KEY_OFFSET, 0);
        a[1] = attr_s(ctx, MLIR_KEY_INIT_DATA, (const char *)gblob, gblob_len);
        MLIR_AppendBlockOp(ctx, out_body,
            build_op(ctx, OP_TYPE_AARCH64_DATA_INIT, a, 2));
    }
    free(gm.e); free(gblob); free(grelocs);

    MLIR_RegionHandle regs[1] = { out_region };
    MLIR_OpSpec mod_spec = {0};
    mod_spec.type = OP_TYPE_MODULE;
    mod_spec.regions = regs;
    mod_spec.n_regions = 1;
    return MLIR_CreateOpFromSpec(ctx, &mod_spec);
}

// ===========================================================================
// Streaming selection API (see mlir_llvm_to_aarch64.h). Reuses the static
// collect_globals / select_func / synth_start helpers above; the only new
// state is the precomputed global blob/relocs and the list of defined funcs.
// ===========================================================================
struct LlvmSelState {
    MLIR_BlockHandle mb;
    GlobalMap        gm;
    uint8_t         *gblob;
    uint32_t         gblob_len;
    PtrReloc        *grelocs;
    size_t           n_grelocs;
    MLIR_OpHandle   *funcs;   // defined functions, in source order
    string          *syms;    // their sym_name strings (point into llvm IR)
    size_t           n_funcs;
    bool             saw_main;
    bool             saw_app_main;
    bool             has_platform_init;
};

LlvmSelState *mlir_llvm_sel_begin(MLIR_Context *ctx, MLIR_OpHandle llvm_module,
                                  uint8_t **out_gblob, uint32_t *out_gblob_len) {
    if (out_gblob) *out_gblob = NULL;
    if (out_gblob_len) *out_gblob_len = 0;
    MLIR_RegionHandle mr = MLIR_GetOpRegion(ctx, llvm_module, 0);
    MLIR_BlockHandle  mb = MLIR_GetRegionBlock(ctx, mr, 0);
    size_t nops = MLIR_GetBlockNumOps(ctx, mb);
    if (!check_llvm_only_block(ctx, mb, MLIR_INVALID_HANDLE)) return NULL;

    LlvmSelState *st = (LlvmSelState *)calloc(1, sizeof(LlvmSelState));
    if (!st) return NULL;
    st->mb = mb;

    if (!collect_globals(ctx, mb, &st->gm, &st->gblob, &st->gblob_len,
                         &st->grelocs, &st->n_grelocs)) {
        free(st->gm.e); free(st->gblob); free(st->grelocs); free(st);
        return NULL;
    }

    st->funcs = (MLIR_OpHandle *)calloc(nops ? nops : 1, sizeof(MLIR_OpHandle));
    st->syms  = (string *)calloc(nops ? nops : 1, sizeof(string));
    if (!st->funcs || !st->syms) {
        free(st->funcs); free(st->syms);
        free(st->gm.e); free(st->gblob); free(st->grelocs); free(st);
        return NULL;
    }
    for (size_t i = 0; i < nops; i++) {
        MLIR_OpHandle op = MLIR_GetBlockOp(ctx, mb, i);
        if (MLIR_GetOpType(ctx, op) != OP_TYPE_LLVM_FUNC) continue;
        if (!func_has_body(ctx, op)) continue;  // skip declarations (malloc/free).
        MLIR_AttributeHandle sa = MLIR_GetOpAttr(ctx, op, MLIR_KEY_SYM_NAME);
        if (sa == MLIR_INVALID_HANDLE) {
            fprintf(stderr, "llvm->aarch64: llvm.func without sym_name\n");
            free(st->funcs); free(st->syms);
            free(st->gm.e); free(st->gblob); free(st->grelocs); free(st);
            return NULL;
        }
        string sym = MLIR_GetAttributeString(ctx, sa);
        if (sym.size == 4 && memcmp(sym.str, "main", 4) == 0) st->saw_main = true;
        else if (sym.size == 8 && memcmp(sym.str, "app_main", 8) == 0) st->saw_app_main = true;
        else if (sym.size == 13 && memcmp(sym.str, "platform_init", 13) == 0) st->has_platform_init = true;
        st->funcs[st->n_funcs] = op;
        st->syms[st->n_funcs]  = sym;
        st->n_funcs++;
    }

    if (out_gblob) *out_gblob = st->gblob;
    if (out_gblob_len) *out_gblob_len = st->gblob_len;
    return st;
}

size_t mlir_llvm_sel_num_funcs(LlvmSelState *st) {
    return st ? st->n_funcs : 0;
}

bool mlir_llvm_sel_saw_main(LlvmSelState *st) {
    return st ? (st->saw_main || st->saw_app_main) : false;
}

MLIR_OpHandle mlir_llvm_sel_synth_start(MLIR_Context *ctx, LlvmSelState *st) {
    string entry = st->saw_main ? str_lit("main") : str_lit("app_main");
    return synth_start(ctx, entry, st->has_platform_init, st->grelocs,
                       st->n_grelocs, &st->gm);
}

MLIR_OpHandle mlir_llvm_sel_func(MLIR_Context *ctx, LlvmSelState *st,
                                 size_t idx) {
    if (idx >= st->n_funcs) return MLIR_INVALID_HANDLE;
    return select_func(ctx, st->funcs[idx], st->syms[idx], &st->gm);
}

void mlir_llvm_sel_end(LlvmSelState *st) {
    if (!st) return;
    // Note: st->gblob ownership was handed to the caller via out_gblob; the
    // caller frees it. Everything else is owned here.
    free(st->gm.e);
    free(st->grelocs);
    free(st->funcs);
    free(st->syms);
    free(st);
}
