// ------------------------------------------------------------ arm64 backend
//
// Implements the ir_* instructions (see cc1_gen.c) for aarch64, and links
// the program into a flat image for seed0.
//
// Register use: x0 the register a, x1/x2 operands, x16/x17 scratch, x28 the
// address of the global data, x29 the frame pointer. Values are pushed on
// the stack 16 bytes at a time (sp must stay 16 byte aligned).
//
// The image starts with a branch over a header, then the start up code:
//   0  b start
//   8  header: data size, init data offset, init data size, reloc offset,
//      reloc count (8 bytes each)
// seed0 enters it with x0 = argc, x1 = argv, x2 = the host function table
// (a table of branches: host function n is at x2 + 4 * n). The start up
// code allocates the data and a stack, keeps the table address in the first
// data word, and calls main(argc, argv, 0).

struct Buf *g_code;
long *g_label_pos;        // label id -> code offset
long g_label_cap;
struct Fixup *g_fixups;   // symbol references, resolved at link time
long *g_bfix_at;          // branch fixups of the current function
long *g_bfix_label;
long *g_bfix_kind;
long g_nbfix;
long g_header_off;

void e32(long w) { buf_put4(g_code, w); }
long here() { return g_code->len; }

void ir_label(long id) {
    if (id >= g_label_cap) fatal("too many labels");
    g_label_pos[id] = here();
}

// kind 0: b/bl (imm26), 1: b.cond/cbz/cbnz (imm19)
void emit_branch(long w, long label, long kind) {
    g_bfix_at[g_nbfix] = here();
    g_bfix_label[g_nbfix] = label;
    g_bfix_kind[g_nbfix] = kind;
    g_nbfix++;
    if (g_nbfix >= 4194304) fatal("too many branches in a function");
    e32(w);
}

void resolve_branches() {
    long i;
    long at;
    long d;
    long w;
    i = 0;
    while (i < g_nbfix) {
        at = g_bfix_at[i];
        d = (g_label_pos[g_bfix_label[i]] - at) >> 2;
        w = get4(g_code->data + at);
        if (g_bfix_kind[i] == 0) w = w | (d & 67108863);
        else {
            if (d >= 262144 || d < -262144) fatal("conditional branch out of range");
            w = w | ((d & 524287) << 5);
        }
        set4(g_code->data + at, w);
        i++;
    }
    g_nbfix = 0;
}

void add_fixup(long kind, struct Sym *sym, long addend) {
    struct Fixup *f;
    f = (struct Fixup *)rt_alloc(sizeof(struct Fixup));
    f->at = here();
    f->kind = kind;
    f->sym = sym;
    f->addend = addend;
    f->next = g_fixups;
    g_fixups = f;
}

// x[r] = v
void mov_imm(long r, long v) {
    long k;
    long c;
    if (v >= 0 && v < 65536) { e32(0xd2800000 | (v << 5) | r); return; }
    if (v < 0 && v >= -65536) { e32(0x92800000 | ((-v - 1) << 5) | r); return; }
    if (v >= 0 && v < 4294967296) {
        e32(0xd2800000 | ((v & 65535) << 5) | r);
        e32(0xf2800000 | (1 << 21) | (((v >> 16) & 65535) << 5) | r);
        return;
    }
    e32(0xd2800000 | ((v & 65535) << 5) | r);
    k = 1;
    while (k < 4) {
        c = (v >> (16 * k)) & 65535;
        if (c) e32(0xf2800000 | (k << 21) | (c << 5) | r);
        k++;
    }
}

// rd = rn + imm (imm may be negative or large); rd and rn may be sp (31)
void add_imm(long rd, long rn, long imm) {
    if (imm >= 0 && imm < 4096) { e32(0x91000000 | (imm << 10) | (rn << 5) | rd); return; }
    if (imm < 0 && imm > -4096) { e32(0xd1000000 | ((-imm) << 10) | (rn << 5) | rd); return; }
    if (imm >= 0) {
        mov_imm(16, imm);
        e32(0x8b206000 | (16 << 16) | (rn << 5) | rd);     // add rd, rn, x16, uxtx
    } else {
        mov_imm(16, -imm);
        e32(0xcb206000 | (16 << 16) | (rn << 5) | rd);     // sub rd, rn, x16, uxtx
    }
}

void pop(long r) { e32(0xf84107e0 | r); }          // ldr xr, [sp], #16
void mov_reg(long rd, long rm) { e32(0xaa0003e0 | (rm << 16) | rd); }
void cset(long cond) { e32(0x9a9f07e0 | ((cond ^ 1) << 12)); }

// copy n bytes from [x0] to [x1]; leaves x0 = x1 (the destination)
void copy_bytes(long n) {
    long i;
    if (n <= 128) {
        i = 0;
        while (i + 8 <= n) {
            e32(0xf9400000 | ((i / 8) << 10) | (0 << 5) | 2);     // ldr x2, [x0, #i]
            e32(0xf9000000 | ((i / 8) << 10) | (1 << 5) | 2);     // str x2, [x1, #i]
            i = i + 8;
        }
        while (i < n) {
            e32(0x39400000 | (i << 10) | (0 << 5) | 2);           // ldrb w2, [x0, #i]
            e32(0x39000000 | (i << 10) | (1 << 5) | 2);           // strb w2, [x1, #i]
            i++;
        }
        mov_reg(0, 1);
        return;
    }
    mov_imm(17, n);
    e32(0xd2800010);                       // mov x16, #0
    e32(0x38706802);                       // ldrb w2, [x0, x16]
    e32(0x38306822);                       // strb w2, [x1, x16]
    e32(0x91000610);                       // add x16, x16, #1
    e32(0xeb11021f);                       // cmp x16, x17
    e32(0x54ffff8b);                       // b.lt -16
    mov_reg(0, 1);
}

// flags = a compared with 0
void cmp_zero(long fs) {
    if (fs == 4) { e32(0x1e270000); e32(0x1e202008); return; }   // fmov s0, w0; fcmp s0, #0
    if (fs == 8) { e32(0x9e670000); e32(0x1e602008); return; }   // fmov d0, x0; fcmp d0, #0
    e32(0xf100001f);                                             // cmp x0, #0
}

// ---------------------------------------------- the IR

void ir_imm(long v) { mov_imm(0, v); }
void ir_lea(long off) { add_imm(0, 29, off); }

void ir_data_addr(struct Sym *s) {
    add_fixup(FX_DATA_ADDR, s, 0);
    e32(0xd2800000);               // movz x0, #lo
    e32(0xf2a00000);               // movk x0, #hi, lsl #16
    e32(0x8b000380);               // add x0, x28, x0
}

void ir_code_addr(struct Sym *s) {
    add_fixup(FX_ADRP_ADD_CODE, s, 0);
    e32(0x90000000);               // adrp x0, sym
    e32(0x91000000);               // add x0, x0, :lo12:sym
}

void ir_push() { e32(0xf81f0fe0); }    // str x0, [sp, #-16]!

void ir_load(long size, long sgn) {
    if (size == 1) { if (sgn) e32(0x39800000); else e32(0x39400000); return; }   // ldrsb / ldrb
    if (size == 2) { if (sgn) e32(0x79800000); else e32(0x79400000); return; }
    if (size == 4) { if (sgn) e32(0xb9800000); else e32(0xb9400000); return; }
    e32(0xf9400000);
}

void ir_store(long size) {
    pop(1);
    if (size == 1) e32(0x39000020);        // strb w0, [x1]
    else if (size == 2) e32(0x79000020);
    else if (size == 4) e32(0xb9000020);
    else e32(0xf9000020);
}

void ir_copy(long size) {
    pop(1);
    copy_bytes(size);
}

// x0 = x1 OP x0: x1 is the popped left operand
void ir_binop(long op, long fs) {
    pop(1);
    if (op >= IR_FADD) {
        if (fs == 4) {
            e32(0x1e270020);       // fmov s0, w1
            e32(0x1e270001);       // fmov s1, w0
        } else {
            e32(0x9e670020);       // fmov d0, x1
            e32(0x9e670001);       // fmov d1, x0
        }
        if (op >= IR_FEQ) {
            if (fs == 4) e32(0x1e212000); else e32(0x1e612000);   // fcmp s0, s1 / d0, d1
            if (op == IR_FEQ) cset(0);
            else if (op == IR_FNE) cset(1);
            else if (op == IR_FLT) cset(4);    // mi
            else cset(9);                      // ls
            return;
        }
        if (op == IR_FADD) op = 0x1e202800;
        else if (op == IR_FSUB) op = 0x1e203800;
        else if (op == IR_FMUL) op = 0x1e200800;
        else op = 0x1e201800;
        if (fs == 4) {
            e32(op | (1 << 16));               // op s0, s0, s1
            e32(0x1e260000);                   // fmov w0, s0
        } else {
            e32(op | (1 << 22) | (1 << 16));
            e32(0x9e660000);                   // fmov x0, d0
        }
        return;
    }
    if (op == IR_ADD) e32(0x8b000020);         // add x0, x1, x0
    else if (op == IR_SUB) e32(0xcb000020);
    else if (op == IR_MUL) e32(0x9b007c20);
    else if (op == IR_DIV) e32(0x9ac00c20);    // sdiv x0, x1, x0
    else if (op == IR_DIVU) e32(0x9ac00820);   // udiv
    else if (op == IR_MOD || op == IR_MODU) {
        if (op == IR_MOD) e32(0x9ac00c22); else e32(0x9ac00822);   // x2 = x1 / x0
        e32(0x9b008440);                       // msub x0, x2, x0, x1
    }
    else if (op == IR_AND) e32(0x8a000020);
    else if (op == IR_OR) e32(0xaa000020);
    else if (op == IR_XOR) e32(0xca000020);
    else if (op == IR_SHL) e32(0x9ac02020);    // lslv x0, x1, x0
    else if (op == IR_SHRU) e32(0x9ac02420);   // lsrv
    else if (op == IR_SHR) e32(0x9ac02820);    // asrv
    else {
        e32(0xeb00003f);                       // cmp x1, x0
        if (op == IR_EQ) cset(0);
        else if (op == IR_NE) cset(1);
        else if (op == IR_LT) cset(11);        // lt
        else if (op == IR_LTU) cset(3);        // lo
        else if (op == IR_LE) cset(13);        // le
        else cset(9);                          // ls
    }
}

void ir_neg(long fs) {
    if (fs == 4) { e32(0x1e270000); e32(0x1e214000); e32(0x1e260000); return; }   // fneg s0
    if (fs == 8) { e32(0x9e670000); e32(0x1e614000); e32(0x9e660000); return; }   // fneg d0
    e32(0xcb0003e0);               // neg x0, x0
}

void ir_not() { cmp_zero(0); cset(0); }
void ir_bitnot() { e32(0xaa2003e0); }      // mvn x0, x0

void ir_ext(long size, long uns) {
    if (size == 1) { if (uns) e32(0x12001c00); else e32(0x93401c00); return; }   // and #0xff / sxtb
    if (size == 2) { if (uns) e32(0x12003c00); else e32(0x93403c00); return; }
    if (size == 4) { if (uns) e32(0x2a0003e0); else e32(0x93407c00); return; }   // mov w0, w0 / sxtw
}

void ir_tobool(long fs) { cmp_zero(fs); cset(1); }

void ir_i2f(long fs, long uns) {
    if (uns) { if (fs == 4) e32(0x9e230000); else e32(0x9e630000); }   // ucvtf
    else { if (fs == 4) e32(0x9e220000); else e32(0x9e620000); }       // scvtf
    if (fs == 4) e32(0x1e260000); else e32(0x9e660000);                // fmov w0, s0 / x0, d0
}

void ir_f2i(long fs, long uns) {
    if (fs == 4) e32(0x1e270000); else e32(0x9e670000);                // fmov s0, w0 / d0, x0
    if (uns) { if (fs == 4) e32(0x9e390000); else e32(0x9e790000); }   // fcvtzu x0
    else { if (fs == 4) e32(0x9e380000); else e32(0x9e780000); }       // fcvtzs x0
}

void ir_f2f(long from, long to) {
    if (from == 8) {
        e32(0x9e670000);           // fmov d0, x0
        e32(0x1e624000);           // fcvt s0, d0
        e32(0x1e260000);           // fmov w0, s0
    } else {
        e32(0x1e270000);           // fmov s0, w0
        e32(0x1e22c000);           // fcvt d0, s0
        e32(0x9e660000);           // fmov x0, d0
    }
}

void ir_jmp(long l) { emit_branch(0x14000000, l, 0); }
void ir_bz(long l) { emit_branch(0xb4000000, l, 1); }     // cbz x0
void ir_bnz(long l) { emit_branch(0xb5000000, l, 1); }    // cbnz x0

void ir_case(long v, long l) {
    mov_imm(1, v);
    e32(0xeb01001f);                       // cmp x0, x1
    emit_branch(0x54000000, l, 1);         // b.eq
}

void ir_case_range(long lo, long hi, long l, long uns) {
    long l1;
    l1 = new_label_id();
    mov_imm(1, lo);
    e32(0xeb01001f);
    if (uns) emit_branch(0x54000003, l1, 1); else emit_branch(0x5400000b, l1, 1);   // b.lo / b.lt
    mov_imm(1, hi);
    e32(0xeb01001f);
    if (uns) emit_branch(0x54000009, l, 1); else emit_branch(0x5400000d, l, 1);     // b.ls / b.le
    ir_label(l1);
}

void ir_call(struct Sym *s) {
    add_fixup(FX_BL, s, 0);
    e32(0x94000000);               // bl sym
}

void ir_calli() {
    mov_reg(16, 0);
    e32(0xd63f0200);               // blr x16
}

void ir_adj(long n) { add_imm(31, 31, n); }

void ir_push_struct(long size) {
    add_imm(31, 31, -round16(size));       // sub sp, sp, #size
    e32(0x910003e1);                       // mov x1, sp
    copy_bytes(size);
}

void ir_ret_struct(long size) {
    e32(0xf9400ba1);                       // ldr x1, [x29, #16]: the hidden pointer
    copy_bytes(size);
}

void ir_zero(long off, long size) {
    long i;
    add_imm(1, 29, off);
    if (size <= 256) {
        i = 0;
        while (i + 8 <= size) { e32(0xf900003f | ((i / 8) << 10)); i = i + 8; }   // str xzr, [x1, #i]
        while (i < size) { e32(0x3900003f | (i << 10)); i++; }                   // strb wzr, [x1, #i]
        return;
    }
    mov_imm(17, size);
    e32(0xd2800010);               // mov x16, #0
    e32(0x3830683f);               // strb wzr, [x1, x16]
    e32(0x91000610);               // add x16, x16, #1
    e32(0xeb11021f);               // cmp x16, x17
    e32(0x54ffffab);               // b.lt -12
}

// Host functions take x0..x2, return x0, and clobber only x0..x5, x16, flags.
void ir_host(long n) {
    pop(2);
    pop(1);
    pop(0);
    e32(0xf9400390);                       // ldr x16, [x28]: the table
    add_imm(16, 16, 4 * n);
    e32(0xd63f0200);                       // blr x16
}

void ir_builtin(long id) {
    if (id == BI_TRAP) { e32(0xd4200020); return; }                          // brk #1
    if (id == BI_SQRT) { e32(0x9e670000); e32(0x1e61c000); e32(0x9e660000); return; }
    if (id == BI_SQRTF) { e32(0x1e270000); e32(0x1e21c000); e32(0x1e260000); return; }
    if (id == BI_FABS) { e32(0x9e670000); e32(0x1e60c000); e32(0x9e660000); return; }
    if (id == BI_CTZLL) { e32(0xdac00000); e32(0xdac01000); return; }        // rbit, clz
    if (id == BI_CLZLL) { e32(0xdac01000); return; }
    if (id == BI_POPCOUNTLL) {
        // x1 = 0; while (x0) { x1 += x0 & 1; x0 >>= 1 }
        e32(0xd2800001);           // mov x1, #0
        e32(0xb40000a0);           // cbz x0, +20
        e32(0x92400002);           // and x2, x0, #1
        e32(0x8b020021);           // add x1, x1, x2
        e32(0xd341fc00);           // lsr x0, x0, #1
        e32(0x17fffffc);           // b -16
        mov_reg(0, 1);
        return;
    }
    fatal("unsupported builtin");
}

void ir_enter(struct Sym *s, long frame) {
    while (here() % 16) e32(0xd503201f);   // nop
    s->offset = here();
    e32(0xa9bf7bfd);                       // stp x29, x30, [sp, #-16]!
    e32(0x910003fd);                       // mov x29, sp
    e32(0xd2800010 | ((frame & 65535) << 5));          // movz x16, #lo
    e32(0xf2a00010 | (((frame >> 16) & 65535) << 5));  // movk x16, #hi, lsl #16
    e32(0xcb3063ff);                       // sub sp, sp, x16
}

void ir_leave() {
    e32(0x910003bf);                       // mov sp, x29
    e32(0xa8c17bfd);                       // ldp x29, x30, [sp], #16
    e32(0xd65f03c0);                       // ret
    resolve_branches();
}

// ---------------------------------------------- start up code and linking

// x0 = host function n (x0) (the table is in x22)
void startup_host(long n) {
    add_imm(16, 22, 4 * n);
    e32(0xd63f0200);                       // blr x16
}

void arch_startup(struct Sym *main_sym) {
    long l_fail;
    long l_main;
    l_fail = new_label_id();
    l_main = new_label_id();
    e32(0x14000000 | 12);                  // b +48 (offset 48)
    e32(0);
    g_header_off = here();
    while (here() < 48) e32(0);
    // x19 = argc, x20 = argv, x22 = host table, x21 = image base
    e32(0xaa0003f3);                       // mov x19, x0
    e32(0xaa0103f4);                       // mov x20, x1
    e32(0xaa0203f6);                       // mov x22, x2
    e32(0x10000015 | (((-here()) >> 2 & 524287) << 5) | ((-here() & 3) << 29));   // adr x21, #0
    // x28 = alloc(data size)
    e32(0xf94006a0);                       // ldr x0, [x21, #8]
    startup_host(5);
    emit_branch(0xb4000000, l_fail, 1);    // cbz x0, fail
    mov_reg(28, 0);
    // copy the initial data
    e32(0xf9400aa9);                       // ldr x9, [x21, #16]
    e32(0x8b0902a9);                       // add x9, x21, x9
    e32(0xf9400eaa);                       // ldr x10, [x21, #24]
    e32(0xaa1c03eb);                       // mov x11, x28
    e32(0xb40000aa);                       // cbz x10, +20
    e32(0x3840152c);                       // ldrb w12, [x9], #1
    e32(0x3800156c);                       // strb w12, [x11], #1
    e32(0xd100054a);                       // sub x10, x10, #1
    e32(0x17fffffc);                       // b -16
    // apply the relocations: entry = offset * 2 + (1 if code)
    e32(0xf94012a9);                       // ldr x9, [x21, #32]
    e32(0x8b0902a9);                       // add x9, x21, x9
    e32(0xf94016aa);                       // ldr x10, [x21, #40]
    e32(0xb400014a);                       // cbz x10, +40
    e32(0xf840852c);                       // ldr x12, [x9], #8
    e32(0xd341fd8d);                       // lsr x13, x12, #1
    e32(0xf240019f);                       // tst x12, #1
    e32(0x9a9c12b0);                       // csel x16, x21, x28, ne
    e32(0xf86d6b8f);                       // ldr x15, [x28, x13]
    e32(0x8b1001ef);                       // add x15, x15, x16
    e32(0xf82d6b8f);                       // str x15, [x28, x13]
    e32(0xd100054a);                       // sub x10, x10, #1
    e32(0x17fffff7);                       // b -36
    e32(0xf9000396);                       // str x22, [x28]: the host table
    // a 1 GiB stack
    mov_imm(0, 1073741824);
    startup_host(5);
    emit_branch(0xb4000000, l_fail, 1);    // cbz x0, fail
    mov_imm(1, 1073741824);
    e32(0x8b010000);                       // add x0, x0, x1
    e32(0x9100001f);                       // mov sp, x0
    ir_jmp(l_main);
    ir_label(l_fail);                      // exit(111)
    mov_imm(0, 111);
    startup_host(0);
    e32(0xd4200020);                       // brk #1
    ir_label(l_main);                      // main(argc, argv, 0)
    mov_imm(0, 0);
    ir_push();
    mov_reg(0, 20);
    ir_push();
    mov_reg(0, 19);
    ir_push();
    ir_call(main_sym);
    startup_host(0);                       // exit(x0)
    resolve_branches();
}

void link_and_write(char *out) {
    struct Fixup *f;
    struct Sym *s;
    long target;
    long w;
    long d;
    long fd;
    long reloc_off;
    long nrel;
    struct Reloc *r;
    long init_off;
    long pc;
    long ok;
    ok = 1;
    f = g_fixups;
    while (f) {
        s = f->sym;
        if (!s->defined) {
            eputs("cc1: undefined symbol: ");
            if (s->name) eputs(s->name->s);
            eputs("\n");
            ok = 0;
            f = f->next;
            continue;
        }
        target = s->offset + f->addend;
        if (f->kind == FX_BL) {
            if (!s->is_func) { eputs("cc1: call of a non-function: "); eputs(s->name->s); eputs("\n"); ok = 0; }
            d = (target - f->at) >> 2;
            w = get4(g_code->data + f->at) | (d & 67108863);
            set4(g_code->data + f->at, w);
        } else if (f->kind == FX_ADRP_ADD_CODE) {
            pc = f->at;
            d = (target >> 12) - (pc >> 12);
            w = 0x90000000 | ((d & 3) << 29) | (((d >> 2) & 524287) << 5);
            set4(g_code->data + pc, w);
            set4(g_code->data + pc + 4, 0x91000000 | ((target & 4095) << 10));
        } else {
            set4(g_code->data + f->at, get4(g_code->data + f->at) | ((target & 65535) << 5));
            set4(g_code->data + f->at + 4, get4(g_code->data + f->at + 4) | (((target >> 16) & 65535) << 5));
            if (target >= 4294967296) fatal("data too large");
        }
        f = f->next;
    }
    if (!ok) host_exit(1);
    // relocation table
    while (here() % 16) e32(0);
    reloc_off = here();
    nrel = 0;
    r = g_data_relocs;
    while (r) {
        s = r->sym;
        if (!s->defined) {
            eputs("cc1: undefined symbol in initializer: ");
            if (s->name) eputs(s->name->s);
            eputs("\n");
            host_exit(1);
        }
        set8(g_data->data + r->offset, s->offset + r->addend);
        buf_put8(g_code, r->offset * 2 + (s->is_func != 0));
        nrel++;
        r = r->next;
    }
    while (here() % 16) e32(0);
    init_off = here();
    buf_reserve(g_code, g_data->len + 16);
    memcpy0(g_code->data + g_code->len, g_data->data, g_data->len);
    g_code->len = g_code->len + g_data->len;
    set8(g_code->data + g_header_off, g_data->len + 16);
    set8(g_code->data + g_header_off + 8, init_off);
    set8(g_code->data + g_header_off + 16, g_data->len);
    set8(g_code->data + g_header_off + 24, reloc_off);
    set8(g_code->data + g_header_off + 32, nrel);
    fd = host_open(out, 1);
    if (fd < 0) fatal("cannot open the output file");
    d = 0;
    while (d < g_code->len) {
        w = host_write(fd, g_code->data + d, g_code->len - d);
        if (w <= 0) fatal("write error");
        d = d + w;
    }
    host_close(fd);
}

void arch_init() {
    g_code = buf_new(16777216);
    g_label_cap = 16777216;
    g_label_pos = (long *)rt_alloc(8 * g_label_cap);
    g_bfix_at = (long *)rt_alloc(8 * 4194304);
    g_bfix_label = (long *)rt_alloc(8 * 4194304);
    g_bfix_kind = (long *)rt_alloc(8 * 4194304);
}
