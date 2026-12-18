// ------------------------------------------------------------ code generator
//
// Register use: x0 the value of the current expression (floating point
// values as raw bits), x1/x2 operands, x16/x17 scratch, x28 address of the
// global data, x29 frame pointer. Intermediate values are pushed on the
// stack 16 bytes at a time.

struct Buf *g_code;
struct Buf *g_data;
long *g_label_pos;        // label id -> code offset
long g_label_cap;
struct Fixup *g_fixups;   // symbol references, resolved at link time
long *g_bfix_at;          // branch fixups of the current function
long *g_bfix_label;
long *g_bfix_kind;
long g_nbfix;
struct Sym *g_all_syms;
struct Reloc *g_data_relocs;
struct Obj *g_gen_fn;
long g_ret_label;
long g_header_off;

struct Sym *new_sym(struct Name *name) {
    struct Sym *s;
    s = (struct Sym *)rt_alloc(sizeof(struct Sym));
    s->name = name;
    s->offset = -1;
    s->all_next = g_all_syms;
    g_all_syms = s;
    return s;
}

struct Sym *global_sym(struct Name *name) {
    if (!name->gsym) name->gsym = new_sym(name);
    return name->gsym;
}

void e32(long w) { buf_put4(g_code, w); }
long here() { return g_code->len; }

void bind_label(long id) {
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

// rd = rn + imm (imm may be negative or large); rn may be sp (31) only for small imm
void add_imm(long rd, long rn, long imm) {
    if (imm >= 0 && imm < 4096) { e32(0x91000000 | (imm << 10) | (rn << 5) | rd); return; }
    if (imm < 0 && imm > -4096) { e32(0xd1000000 | ((-imm) << 10) | (rn << 5) | rd); return; }
    mov_imm(16, imm);
    e32(0x8b000000 | (16 << 16) | (rn << 5) | rd);
}

void push() { e32(0xf81f0fe0); }
void pop(long r) { e32(0xf84107e0 | r); }
void mov_reg(long rd, long rm) { e32(0xaa0003e0 | (rm << 16) | rd); }

// ---------------------------------------------- loads, stores, conversions

long size_code(struct Type *t) { return t->size; }

// x0 = *(t *)x0
void load(struct Type *t) {
    long k;
    k = t->kind;
    if (k == TY_ARRAY || k == TY_STRUCT || k == TY_UNION || k == TY_FUNC) return;
    if (k == TY_FLOAT) { e32(0xb9400000); return; }
    if (k == TY_DOUBLE) { e32(0xf9400000); return; }
    if (t->size == 1) { if (t->is_unsigned || k == TY_BOOL) e32(0x39400000); else e32(0x39800000); return; }
    if (t->size == 2) { if (t->is_unsigned) e32(0x79400000); else e32(0x79800000); return; }
    if (t->size == 4) { if (t->is_unsigned) e32(0xb9400000); else e32(0xb9800000); return; }
    e32(0xf9400000);
}

// copy n bytes from [x0] to [x1]; leaves x0 = x1 (destination)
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
    // loop: x17 = n; x16 = 0
    mov_imm(17, n);
    e32(0xd2800010);                       // mov x16, #0
    e32(0x38706802);                       // ldrb w2, [x0, x16]
    e32(0x38306822);                       // strb w2, [x1, x16]
    e32(0x91000610);                       // add x16, x16, #1
    e32(0xeb11021f);                       // cmp x16, x17
    e32(0x54ffff8b);                       // b.lt -16
    mov_reg(0, 1);
}

// *(t *)x1 = x0
void store(struct Type *t) {
    long k;
    k = t->kind;
    if (k == TY_STRUCT || k == TY_UNION || k == TY_ARRAY) { copy_bytes(t->size); return; }
    if (k == TY_FLOAT) { e32(0xb9000020); return; }
    if (k == TY_DOUBLE) { e32(0xf9000020); return; }
    if (t->size == 1) { e32(0x39000020); return; }
    if (t->size == 2) { e32(0x79000020); return; }
    if (t->size == 4) { e32(0xb9000020); return; }
    e32(0xf9000020);
}

// Bring x0 into the canonical form of integer type t (sign or zero extended).
void normalize(struct Type *t) {
    if (t->kind == TY_BOOL) return;
    if (t->kind == TY_PTR || !is_integer(t)) return;
    if (t->size == 1) { if (t->is_unsigned) e32(0x12001c00); else e32(0x93401c00); return; }
    if (t->size == 2) { if (t->is_unsigned) e32(0x12003c00); else e32(0x93403c00); return; }
    if (t->size == 4) { if (t->is_unsigned) e32(0x2a0003e0); else e32(0x93407c00); return; }
}

void cmp_zero(struct Type *t) {
    if (t->kind == TY_FLOAT) { e32(0x1e270000); e32(0x1e202008); return; }   // fmov s0, w0; fcmp s0, #0
    if (t->kind == TY_DOUBLE) { e32(0x9e670000); e32(0x1e602008); return; }  // fmov d0, x0; fcmp d0, #0
    e32(0xf100001f);                                                         // cmp x0, #0
}

void gen_cast(struct Type *from, struct Type *to) {
    long fk;
    long tk;
    fk = from->kind;
    tk = to->kind;
    if (tk == TY_VOID) return;
    if (tk == TY_BOOL) {
        cmp_zero(from);
        e32(0x9a9f07e0);            // cset x0, ne
        return;
    }
    if (fk == TY_FLOAT || fk == TY_DOUBLE) {
        if (fk == TY_FLOAT) e32(0x1e270000); else e32(0x9e670000);     // to s0/d0
        if (tk == TY_FLOAT) {
            if (fk == TY_DOUBLE) e32(0x1e624000);                       // fcvt s0, d0
            e32(0x1e260000);                                            // fmov w0, s0
            return;
        }
        if (tk == TY_DOUBLE) {
            if (fk == TY_FLOAT) e32(0x1e22c000);                        // fcvt d0, s0
            e32(0x9e660000);                                            // fmov x0, d0
            return;
        }
        // to an integer
        if (to->is_unsigned && to->size == 8) {
            if (fk == TY_FLOAT) e32(0x9e390000); else e32(0x9e790000);  // fcvtzu x0
        } else {
            if (fk == TY_FLOAT) e32(0x9e380000); else e32(0x9e780000);  // fcvtzs x0
        }
        normalize(to);
        return;
    }
    if (tk == TY_FLOAT || tk == TY_DOUBLE) {
        if (from->is_unsigned && from->size == 8 && fk != TY_PTR) {
            if (tk == TY_FLOAT) e32(0x9e230000); else e32(0x9e630000);  // ucvtf
        } else {
            if (tk == TY_FLOAT) e32(0x9e220000); else e32(0x9e620000);  // scvtf
        }
        if (tk == TY_FLOAT) e32(0x1e260000); else e32(0x9e660000);
        return;
    }
    if (is_integer(to)) normalize(to);
}

// ---------------------------------------------- expressions

void gen_expr(struct Node *n);
void gen_stmt(struct Node *n);

// x0 = x29 + off
void local_addr(long off) { add_imm(0, 29, off); }

// x0 = address of global symbol (data or function)
void sym_addr(struct Sym *s, long is_func) {
    if (is_func) {
        add_fixup(FX_ADRP_ADD_CODE, s, 0);
        e32(0x90000000);           // adrp x0, sym
        e32(0x91000000);           // add x0, x0, :lo12:sym
        return;
    }
    add_fixup(FX_DATA_ADDR, s, 0);
    e32(0xd2800000);               // movz x0, #lo
    e32(0xf2a00000);               // movk x0, #hi, lsl #16
    e32(0x8b000380);               // add x0, x28, x0
}

void gen_addr(struct Node *n) {
    long k;
    k = n->kind;
    if (k == ND_VAR) {
        if (n->var->is_local) { local_addr(n->var->offset); return; }
        if (!n->var->sym) error_at_tok(n->tok, "internal error: no symbol");
        sym_addr(n->var->sym, n->var->ty->kind == TY_FUNC);
        return;
    }
    if (k == ND_DEREF) { gen_expr(n->lhs); return; }
    if (k == ND_COMMA) { gen_expr(n->lhs); gen_addr(n->rhs); return; }
    if (k == ND_MEMBER) {
        gen_addr(n->lhs);
        if (n->member->offset) add_imm(0, 0, n->member->offset);
        return;
    }
    if (k == ND_FUNCALL || k == ND_ASSIGN || k == ND_COND || k == ND_STMT_EXPR || k == ND_VA_ARG) {
        if (n->ty->kind == TY_STRUCT || n->ty->kind == TY_UNION || k == ND_VA_ARG) { gen_expr(n); return; }
    }
    if (k == ND_CAST && (n->ty->kind == TY_STRUCT || n->ty->kind == TY_UNION)) { gen_addr(n->lhs); return; }
    error_at_tok(n->tok, "not an lvalue");
}

long round16(long n) { return (n + 15) / 16 * 16; }

void gen_funcall(struct Node *n) {
    struct Node *args[256];
    struct Node *a;
    long na;
    long i;
    long total;
    long sz;
    na = 0;
    a = n->args;
    while (a) {
        if (na == 256) error_at_tok(n->tok, "too many arguments");
        args[na] = a;
        na++;
        a = a->next;
    }
    total = 0;
    i = na - 1;
    while (i >= 0) {
        a = args[i];
        gen_expr(a);
        if (a->ty->kind == TY_STRUCT || a->ty->kind == TY_UNION) {
            sz = round16(a->ty->size);
            add_imm(31, 31, -sz);          // sub sp, sp, #sz
            e32(0x910003e1);               // mov x1, sp
            copy_bytes(a->ty->size);
            total = total + sz;
        } else {
            push();
            total = total + 16;
        }
        i--;
    }
    if (n->ret_buf) {
        local_addr(n->ret_buf->offset);
        push();
        total = total + 16;
    }
    if (n->lhs->kind == ND_VAR && n->lhs->var->ty->kind == TY_FUNC) {
        add_fixup(FX_BL, n->lhs->var->sym, 0);
        e32(0x94000000);
    } else {
        gen_expr(n->lhs);
        mov_reg(16, 0);
        e32(0xd63f0200);                   // blr x16
    }
    if (total) add_imm(31, 31, total);
    if (is_integer(n->ty) && n->ty->size < 8) normalize(n->ty);
}

// x0 = x0 op x1 for floating point type t
void float_op(struct Type *t, long base) {
    if (t->kind == TY_FLOAT) {
        e32(0x1e270000);           // fmov s0, w0
        e32(0x1e270021);           // fmov s1, w1
        e32(base | (1 << 16));     // op s0, s0, s1
        e32(0x1e260000);           // fmov w0, s0
    } else {
        e32(0x9e670000);           // fmov d0, x0
        e32(0x9e670021);           // fmov d1, x1
        e32(base | (1 << 22) | (1 << 16));
        e32(0x9e660000);           // fmov x0, d0
    }
}

void float_cmp(struct Type *t) {
    if (t->kind == TY_FLOAT) {
        e32(0x1e270000);
        e32(0x1e270021);
        e32(0x1e212000);           // fcmp s0, s1
    } else {
        e32(0x9e670000);
        e32(0x9e670021);
        e32(0x1e612000);           // fcmp d0, d1
    }
}

void cset(long cond) { e32(0x9a9f07e0 | ((cond ^ 1) << 12)); }

void gen_builtin(struct Node *n) {
    long id;
    struct Node *a;
    struct Node *args[8];
    long na;
    long i;
    id = n->val;
    if (id == BI_SYSCALL6) {
        na = 0;
        a = n->args;
        while (a) { args[na] = a; na++; a = a->next; }
        i = na - 1;
        while (i >= 0) { gen_expr(args[i]); push(); i--; }
        pop(16);
        i = 0;
        while (i < 6) { pop(i); i++; }
        e32(0xd4001001);           // svc #0x80
        e32(0x54000043);           // b.cc .+8
        e32(0xcb0003e0);           // neg x0, x0
        return;
    }
    if (id == BI_UNREACHABLE || id == BI_TRAP) { e32(0xd4200020); return; }   // brk #1
    gen_expr(n->args);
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
    error_at_tok(n->tok, "unsupported builtin");
}

void gen_expr(struct Node *n) {
    long k;
    long l1;
    long l2;
    struct Type *t;
    struct Node *s;
    k = n->kind;
    if (k == ND_NULL_EXPR) return;
    if (k == ND_NUM) {
        if (n->ty->kind == TY_FLOAT || n->ty->kind == TY_DOUBLE) mov_imm(0, n->fbits);
        else mov_imm(0, n->val);
        return;
    }
    if (k == ND_NEG) {
        gen_expr(n->lhs);
        t = n->ty;
        if (t->kind == TY_FLOAT) { e32(0x1e270000); e32(0x1e214000); e32(0x1e260000); return; }
        if (t->kind == TY_DOUBLE) { e32(0x9e670000); e32(0x1e614000); e32(0x9e660000); return; }
        e32(0xcb0003e0);           // neg x0, x0
        normalize(t);
        return;
    }
    if (k == ND_VAR || k == ND_MEMBER || k == ND_DEREF) {
        gen_addr(n);
        load(n->ty);
        return;
    }
    if (k == ND_ADDR) { gen_addr(n->lhs); return; }
    if (k == ND_ASSIGN) {
        gen_addr(n->lhs);
        push();
        gen_expr(n->rhs);
        pop(1);
        store(n->ty);
        return;
    }
    if (k == ND_STMT_EXPR) {
        s = n->body;
        while (s) { gen_stmt(s); s = s->next; }
        return;
    }
    if (k == ND_COMMA) { gen_expr(n->lhs); gen_expr(n->rhs); return; }
    if (k == ND_CAST) {
        gen_expr(n->lhs);
        gen_cast(n->lhs->ty, n->ty);
        return;
    }
    if (k == ND_MEMZERO) {
        local_addr(n->var->offset);
        mov_reg(1, 0);
        l1 = n->var->ty->size;
        if (l1 <= 256) {
            l2 = 0;
            while (l2 + 8 <= l1) { e32(0xf900003f | ((l2 / 8) << 10)); l2 = l2 + 8; }   // str xzr, [x1, #l2]
            while (l2 < l1) { e32(0x3900003f | (l2 << 10)); l2++; }                   // strb wzr, [x1, #l2]
        } else {
            mov_imm(17, l1);
            e32(0xd2800010);       // mov x16, #0
            e32(0x3830683f);       // strb wzr, [x1, x16]
            e32(0x91000610);       // add x16, x16, #1
            e32(0xeb11021f);       // cmp x16, x17
            e32(0x54ffffab);       // b.lt -12
        }
        return;
    }
    if (k == ND_COND) {
        l1 = new_label_id();
        l2 = new_label_id();
        gen_expr(n->cond);
        cmp_zero(n->cond->ty);
        emit_branch(0x54000000, l1, 1);     // b.eq else
        gen_expr(n->then);
        emit_branch(0x14000000, l2, 0);
        bind_label(l1);
        gen_expr(n->els);
        bind_label(l2);
        return;
    }
    if (k == ND_NOT) {
        gen_expr(n->lhs);
        cmp_zero(n->lhs->ty);
        cset(0);                   // eq
        return;
    }
    if (k == ND_BITNOT) {
        gen_expr(n->lhs);
        e32(0xaa2003e0);           // mvn x0, x0
        normalize(n->ty);
        return;
    }
    if (k == ND_LOGAND || k == ND_LOGOR) {
        l1 = new_label_id();
        l2 = new_label_id();
        gen_expr(n->lhs);
        cmp_zero(n->lhs->ty);
        if (k == ND_LOGAND) emit_branch(0x54000000, l1, 1);   // b.eq false
        else emit_branch(0x54000001, l1, 1);                  // b.ne true
        gen_expr(n->rhs);
        cmp_zero(n->rhs->ty);
        if (k == ND_LOGAND) emit_branch(0x54000000, l1, 1);
        else emit_branch(0x54000001, l1, 1);
        if (k == ND_LOGAND) mov_imm(0, 1); else mov_imm(0, 0);
        emit_branch(0x14000000, l2, 0);
        bind_label(l1);
        if (k == ND_LOGAND) mov_imm(0, 0); else mov_imm(0, 1);
        bind_label(l2);
        return;
    }
    if (k == ND_FUNCALL) { gen_funcall(n); return; }
    if (k == ND_BUILTIN) { gen_builtin(n); return; }
    if (k == ND_VA_START) {
        gen_addr(n->lhs);
        add_imm(1, 29, 16 + g_gen_fn->nparam_bytes);
        e32(0xf9000001);           // str x1, [x0]
        return;
    }
    if (k == ND_VA_ARG) {
        gen_addr(n->lhs);
        e32(0xf9400001);           // ldr x1, [x0]
        add_imm(2, 1, round16(n->ty->base->size));
        e32(0xf9000002);           // str x2, [x0]
        mov_reg(0, 1);
        return;
    }
    // binary operators: x0 = lhs, x1 = rhs
    gen_expr(n->rhs);
    push();
    gen_expr(n->lhs);
    pop(1);
    t = n->lhs->ty;
    if (is_flonum(t)) {
        if (k == ND_ADD) { float_op(t, 0x1e202800); return; }
        if (k == ND_SUB) { float_op(t, 0x1e203800); return; }
        if (k == ND_MUL) { float_op(t, 0x1e200800); return; }
        if (k == ND_DIV) { float_op(t, 0x1e201800); return; }
        float_cmp(t);
        if (k == ND_EQ) cset(0);
        else if (k == ND_NE) cset(1);
        else if (k == ND_LT) cset(4);          // mi
        else if (k == ND_LE) cset(9);          // ls
        else error_at_tok(n->tok, "invalid floating point operation");
        return;
    }
    if (k == ND_ADD) e32(0x8b010000);
    else if (k == ND_SUB) e32(0xcb010000);
    else if (k == ND_MUL) e32(0x9b017c00);
    else if (k == ND_DIV) { if (n->ty->is_unsigned) e32(0x9ac10800); else e32(0x9ac10c00); }
    else if (k == ND_MOD) {
        if (n->ty->is_unsigned) e32(0x9ac10802); else e32(0x9ac10c02);   // x2 = x0 / x1
        e32(0x9b018040);           // msub x0, x2, x1, x0
    }
    else if (k == ND_BITAND) e32(0x8a010000);
    else if (k == ND_BITOR) e32(0xaa010000);
    else if (k == ND_BITXOR) e32(0xca010000);
    else if (k == ND_SHL) e32(0x9ac12000);
    else if (k == ND_SHR) { if (t->is_unsigned) e32(0x9ac12400); else e32(0x9ac12800); }
    else {
        e32(0xeb01001f);           // cmp x0, x1
        if (k == ND_EQ) cset(0);
        else if (k == ND_NE) cset(1);
        else if (k == ND_LT) { if (t->is_unsigned) cset(3); else cset(11); }   // lo / lt
        else if (k == ND_LE) { if (t->is_unsigned) cset(9); else cset(13); }   // ls / le
        else error_at_tok(n->tok, "invalid expression");
        return;
    }
    normalize(n->ty);
}

// ---------------------------------------------- statements

void gen_stmt(struct Node *n) {
    long k;
    long l1;
    long l2;
    struct Node *s;
    struct Node *c;
    k = n->kind;
    if (k == ND_IF) {
        l1 = new_label_id();
        l2 = new_label_id();
        gen_expr(n->cond);
        cmp_zero(n->cond->ty);
        emit_branch(0x54000000, l1, 1);
        gen_stmt(n->then);
        emit_branch(0x14000000, l2, 0);
        bind_label(l1);
        if (n->els) gen_stmt(n->els);
        bind_label(l2);
        return;
    }
    if (k == ND_FOR) {
        l1 = new_label_id();
        if (n->init) gen_stmt(n->init);
        bind_label(l1);
        if (n->cond) {
            gen_expr(n->cond);
            cmp_zero(n->cond->ty);
            emit_branch(0x54000000, n->brk_id, 1);
        }
        gen_stmt(n->then);
        bind_label(n->cont_id);
        if (n->inc) gen_expr(n->inc);
        emit_branch(0x14000000, l1, 0);
        bind_label(n->brk_id);
        return;
    }
    if (k == ND_DO) {
        l1 = new_label_id();
        bind_label(l1);
        gen_stmt(n->then);
        bind_label(n->cont_id);
        gen_expr(n->cond);
        cmp_zero(n->cond->ty);
        emit_branch(0x54000001, l1, 1);
        bind_label(n->brk_id);
        return;
    }
    if (k == ND_SWITCH) {
        gen_expr(n->cond);
        c = n->case_next;
        while (c) {
            if (c->case_begin == c->case_end) {
                mov_imm(1, c->case_begin);
                e32(0xeb01001f);                   // cmp x0, x1
                emit_branch(0x54000000, c->label_id, 1);
            } else {
                l1 = new_label_id();
                mov_imm(1, c->case_begin);
                e32(0xeb01001f);
                if (n->cond->ty->is_unsigned) emit_branch(0x54000003, l1, 1);   // b.lo next
                else emit_branch(0x5400000b, l1, 1);                           // b.lt next
                mov_imm(1, c->case_end);
                e32(0xeb01001f);
                if (n->cond->ty->is_unsigned) emit_branch(0x54000009, c->label_id, 1);  // b.ls
                else emit_branch(0x5400000d, c->label_id, 1);                          // b.le
                bind_label(l1);
            }
            c = c->case_next;
        }
        if (n->default_case) emit_branch(0x14000000, n->default_case->label_id, 0);
        else emit_branch(0x14000000, n->brk_id, 0);
        gen_stmt(n->then);
        bind_label(n->brk_id);
        return;
    }
    if (k == ND_CASE) {
        bind_label(n->label_id);
        gen_stmt(n->lhs);
        return;
    }
    if (k == ND_BLOCK) {
        s = n->body;
        while (s) { gen_stmt(s); s = s->next; }
        return;
    }
    if (k == ND_GOTO || k == ND_BREAK || k == ND_CONTINUE) {
        emit_branch(0x14000000, n->label_id, 0);
        return;
    }
    if (k == ND_LABEL) {
        bind_label(n->label_id);
        gen_stmt(n->lhs);
        return;
    }
    if (k == ND_RETURN) {
        if (n->lhs) {
            gen_expr(n->lhs);
            if (n->lhs->ty->kind == TY_STRUCT || n->lhs->ty->kind == TY_UNION) {
                e32(0xf9400ba1);                   // ldr x1, [x29, #16]: the hidden pointer
                copy_bytes(n->lhs->ty->size);
            }
        }
        emit_branch(0x14000000, g_ret_label, 0);
        return;
    }
    if (k == ND_EXPR_STMT) { gen_expr(n->lhs); return; }
    error_at_tok(n->tok, "invalid statement");
}

// ---------------------------------------------- functions

void gen_function(struct Obj *fn) {
    struct Obj *p;
    struct Obj *v;
    long off;
    long frame_at;
    long sz;
    long al;
    struct Sym *s;
    s = fn->sym;
    if (s->defined && !s->weak && !fn->is_inline) {
        eputs("cc1: duplicate definition of ");
        eputs(fn->name->s);
        eputs("\n");
        rt_exit(1);
    }
    if (s->defined && (fn->is_inline || s->weak)) return;    // keep the first copy
    if (s->defined) return;
    // assign argument slots
    off = 16;
    if (fn->ty->return_ty->kind == TY_STRUCT || fn->ty->return_ty->kind == TY_UNION) off = 32;
    p = fn->params;
    while (p) {
        p->offset = off;
        off = off + round16(p->ty->size);
        p = p->next;
    }
    fn->nparam_bytes = off - 16;
    // assign local offsets (below x29)
    off = 0;
    v = fn->locals;
    while (v) {
        sz = v->ty->size;
        al = v->ty->align;
        if (al < 8) al = 8;
        off = align_to(off + sz, al);
        v->offset = -off;
        v = v->next;
    }
    fn->stack_size = align_to(off, 16);
    // code
    while (here() % 16) e32(0xd503201f);   // nop
    s->offset = here();
    s->defined = 1;
    s->is_func = 1;
    g_gen_fn = fn;
    g_ret_label = new_label_id();
    e32(0xa9bf7bfd);                       // stp x29, x30, [sp, #-16]!
    e32(0x910003fd);                       // mov x29, sp
    frame_at = here();
    e32(0xd2800010 | ((fn->stack_size & 65535) << 5));                  // movz x16, #lo
    e32(0xf2a00010 | (((fn->stack_size >> 16) & 65535) << 5));          // movk x16, #hi, lsl #16
    e32(0xcb3063ff);                       // sub sp, sp, x16
    gen_stmt(fn->body);
    mov_imm(0, 0);                         // falling off main returns 0
    bind_label(g_ret_label);
    e32(0x910003bf);                       // mov sp, x29
    e32(0xa8c17bfd);                       // ldp x29, x30, [sp], #16
    e32(0xd65f03c0);                       // ret
    resolve_branches();
}

// ---------------------------------------------- global data

void emit_globals() {
    struct Obj *v;
    struct Sym *s;
    struct Reloc *r;
    struct Reloc *nr;
    long al;
    long i;
    v = g_globals;
    // the list is in reverse order of declaration: reverse it
    {
        struct Obj *prev;
        struct Obj *nx;
        prev = 0;
        while (v) { nx = v->next; v->next = prev; prev = v; v = nx; }
        v = prev;
        g_globals = prev;
    }
    while (v) {
        if (v->is_function || !v->is_definition) { v = v->next; continue; }
        s = v->sym;
        if (s->defined) {
            if (v->is_tentative || s->weak) { v = v->next; continue; }
            if (!s->size_is_tentative) {
                eputs("cc1: duplicate definition of ");
                eputs(v->name->s);
                eputs("\n");
                rt_exit(1);
            }
            // a real definition replacing a tentative one: reuse the space
        } else {
            al = v->ty->align;
            if (al < 8) al = 8;
            while (g_data->len % al) buf_put1(g_data, 0);
            s->offset = g_data->len;
            s->size = v->ty->size;
            buf_reserve(g_data, v->ty->size + 8);
            i = 0;
            while (i < v->ty->size) { g_data->data[g_data->len + i] = 0; i++; }
            g_data->len = g_data->len + v->ty->size;
            s->defined = 1;
            s->size_is_tentative = v->is_tentative;
        }
        if (v->init_data) {
            if (v->ty->size > s->size) fatal("initialized data larger than its tentative definition");
            memcpy0(g_data->data + s->offset, v->init_data, v->ty->size);
            s->size_is_tentative = 0;
            r = v->rel;
            while (r) {
                nr = (struct Reloc *)rt_alloc(sizeof(struct Reloc));
                nr->offset = s->offset + r->offset;
                nr->sym = r->sym;
                nr->addend = r->addend;
                nr->next = g_data_relocs;
                g_data_relocs = nr;
                r = r->next;
            }
        }
        v = v->next;
    }
}

// ---------------------------------------------- start up code and linking

// The image starts with a branch over a header, then the start up code:
//   0  b start
//   8  header: data size, init data offset, init data size, reloc offset,
//      reloc count (8 bytes each)
void gen_startup(struct Sym *main_sym) {
    long loop1;
    long done1;
    long loop2;
    long done2;
    e32(0x14000000 | 12);                  // b +48 (offset 48)
    e32(0);
    g_header_off = here();
    while (here() < 48) e32(0);
    // x19 = argc, x20 = argv, x21 = image base
    e32(0xaa0003f3);                       // mov x19, x0
    e32(0xaa0103f4);                       // mov x20, x1
    e32(0x10000015 | (((-here()) >> 2 & 524287) << 5) | ((-here() & 3) << 29));   // adr x21, #-48
    // x28 = mmap(0, data size, RW, ANON|PRIVATE, -1, 0)
    e32(0xf94006a1);                       // ldr x1, [x21, #8]
    e32(0x91004021);                       // add x1, x1, #16
    mov_imm(0, 0); mov_imm(2, 3); mov_imm(3, 4098); mov_imm(4, -1); mov_imm(5, 0); mov_imm(16, 197);
    e32(0xd4001001);                       // svc #0x80
    mov_reg(28, 0);
    // copy the initial data
    e32(0xf9400aa9);                       // ldr x9, [x21, #16]
    e32(0x8b0902a9);                       // add x9, x21, x9
    e32(0xf9400eaa);                       // ldr x10, [x21, #24]
    e32(0xaa1c03eb);                       // mov x11, x28
    loop1 = here();
    e32(0xb40000aa);                       // cbz x10, +20
    e32(0x3840152c);                       // ldrb w12, [x9], #1
    e32(0x3800156c);                       // strb w12, [x11], #1
    e32(0xd100054a);                       // sub x10, x10, #1
    e32(0x17fffffc);                       // b loop1
    // apply the relocations: entry = offset * 2 + (1 if code)
    e32(0xf94012a9);                       // ldr x9, [x21, #32]
    e32(0x8b0902a9);                       // add x9, x21, x9
    e32(0xf94016aa);                       // ldr x10, [x21, #40]
    loop2 = here();
    e32(0xb400014a);                       // cbz x10, +40
    e32(0xf840852c);                       // ldr x12, [x9], #8
    e32(0xd341fd8d);                       // lsr x13, x12, #1
    e32(0xf240019f);                       // tst x12, #1
    e32(0x9a9c12b0);                       // csel x16, x21, x28, ne
    e32(0xf86d6b8f);                       // ldr x15, [x28, x13]
    e32(0x8b1001ef);                       // add x15, x15, x16
    e32(0xf82d6b8f);                       // str x15, [x28, x13]
    e32(0xd100054a);                       // sub x10, x10, #1
    e32(0x17fffff7);                       // b loop2
    // a 1 GiB stack
    mov_imm(0, 0); mov_imm(1, 1073741824); mov_imm(2, 3); mov_imm(3, 4098); mov_imm(4, -1); mov_imm(5, 0);
    mov_imm(16, 197);
    e32(0xd4001001);
    mov_imm(1, 1073741824);
    e32(0x8b010000);                       // add x0, x0, x1
    e32(0x9100001f);                       // mov sp, x0
    // main(argc, argv, envp): envp = argv + argc + 1
    e32(0x8b130e80);                       // add x0, x20, x19, lsl #3
    e32(0x91002000);                       // add x0, x0, #8
    push();
    mov_reg(0, 20);
    push();
    mov_reg(0, 19);
    push();
    add_fixup(FX_BL, main_sym, 0);
    e32(0x94000000);                       // bl main
    mov_imm(16, 1);
    e32(0xd4001001);                       // exit(x0)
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
    if (!ok) rt_exit(1);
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
            rt_exit(1);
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
    fd = rt_open(out, 1537, 420);          // O_WRONLY|O_CREAT|O_TRUNC, 0644
    if (fd < 0) fatal("cannot open the output file");
    d = 0;
    while (d < g_code->len) {
        w = rt_write(fd, g_code->data + d, g_code->len - d);
        if (w <= 0) fatal("write error");
        d = d + w;
    }
    rt_close(fd);
}

void gen_init() {
    g_code = buf_new(16777216);
    g_data = buf_new(4194304);
    g_label_cap = 16777216;
    g_label_pos = (long *)rt_alloc(8 * g_label_cap);
    g_bfix_at = (long *)rt_alloc(8 * 4194304);
    g_bfix_label = (long *)rt_alloc(8 * 4194304);
    g_bfix_kind = (long *)rt_alloc(8 * 4194304);
}
