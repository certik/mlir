// ------------------------------------------------------------ code generator
//
// gen_* walk the typed AST and emit code for a stack machine with one
// register, a: every expression leaves its value (or, for gen_addr, its
// address) in a. The instructions are the ir_* functions, which a backend
// (cc1_arm64.c) turns into machine code. Their core is the op set of the
// bootstrap VM (see stage1/VM.md); the rest add what full C needs: sizes,
// unsigned and floating point operations, struct copies, calls.
//
//   ir_imm(v)             a = v
//   ir_lea(off)           a = frame pointer + off
//   ir_data_addr(s)       a = address of data symbol s
//   ir_code_addr(s)       a = address of function s
//   ir_push()             push a
//   ir_load(size, sgn)    a = *a (1, 2, 4 or 8 bytes, sign or zero extended)
//   ir_store(size)        *pop = a
//   ir_copy(size)         copy size bytes from a to pop; a = the destination
//   ir_binop(op, fsize)   a = pop OP a (IR_*; fsize 4 or 8 for floating point)
//   ir_neg(fsize)         a = -a
//   ir_not()              a = !a
//   ir_bitnot()           a = ~a
//   ir_ext(size, uns)     sign or zero extend the low size bytes of a
//   ir_tobool(fsize)      a = a != 0
//   ir_i2f(fsize, uns)    integer -> floating point
//   ir_f2i(fsize, uns)    floating point -> integer
//   ir_f2f(from, to)      float <-> double
//   ir_label(l)           define label l
//   ir_jmp(l), ir_bz(l), ir_bnz(l)
//   ir_case(v, l)         goto l if a == v (a is kept)
//   ir_case_range(lo, hi, l, uns)
//   ir_call(s), ir_calli()  call function s, or the function at a
//   ir_adj(n)             drop n bytes of arguments
//   ir_push_struct(size)  push a copy of the struct at a
//   ir_ret_struct(size)   copy the struct at a to the caller's buffer
//   ir_zero(off, size)    zero size bytes at frame pointer + off
//   ir_host(n)            a = host function n of the 3 pushed arguments
//   ir_builtin(id)        a = BI_*(a)
//   ir_enter(s, frame), ir_leave()   start and end function s
//
// Floating point values are kept in a as raw bits. The calling convention is
// cc1's own (see cc1_defs.c): every argument takes a 16 byte slot and the
// caller pushes the last argument first.

struct Buf *g_data;
struct Sym *g_all_syms;
struct Reloc *g_data_relocs;
struct Obj *g_gen_fn;
long g_ret_label;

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

long round16(long n) { return (n + 15) / 16 * 16; }

// 0, or 4 / 8 for float / double
long fsize(struct Type *t) {
    if (t->kind == TY_FLOAT) return 4;
    if (t->kind == TY_DOUBLE) return 8;
    return 0;
}

// a = *(t *)a
void load(struct Type *t) {
    long k;
    k = t->kind;
    if (k == TY_ARRAY || k == TY_STRUCT || k == TY_UNION || k == TY_FUNC) return;
    if (k == TY_FLOAT) { ir_load(4, 0); return; }
    ir_load(t->size, !t->is_unsigned && k != TY_BOOL);
}

// *(t *)pop = a
void store(struct Type *t) {
    long k;
    k = t->kind;
    if (k == TY_STRUCT || k == TY_UNION || k == TY_ARRAY) ir_copy(t->size);
    else ir_store(t->size);
}

// Bring a into the canonical form of integer type t (sign or zero extended).
void normalize(struct Type *t) {
    if (t->kind == TY_BOOL) return;
    if (t->kind == TY_PTR || !is_integer(t)) return;
    if (t->size < 8) ir_ext(t->size, t->is_unsigned);
}

void gen_cast(struct Type *from, struct Type *to) {
    long fk;
    long tk;
    fk = from->kind;
    tk = to->kind;
    if (tk == TY_VOID) return;
    if (tk == TY_BOOL) { ir_tobool(fsize(from)); return; }
    if (fsize(from)) {
        if (fsize(to)) {
            if (fk != tk) ir_f2f(fsize(from), fsize(to));
            return;
        }
        ir_f2i(fsize(from), to->is_unsigned && to->size == 8);
        normalize(to);
        return;
    }
    if (fsize(to)) {
        ir_i2f(fsize(to), from->is_unsigned && from->size == 8 && fk != TY_PTR);
        return;
    }
    if (is_integer(to)) normalize(to);
}

// ---------------------------------------------- expressions

void gen_expr(struct Node *n);
void gen_stmt(struct Node *n);

// Evaluate n and branch to label l if it is zero (when_zero) or nonzero.
void gen_branch(struct Node *n, long l, long when_zero) {
    gen_expr(n);
    if (fsize(n->ty)) ir_tobool(fsize(n->ty));
    if (when_zero) ir_bz(l);
    else ir_bnz(l);
}

void gen_addr(struct Node *n) {
    long k;
    k = n->kind;
    if (k == ND_VAR) {
        if (n->var->is_local) { ir_lea(n->var->offset); return; }
        if (!n->var->sym) error_at_tok(n->tok, "internal error: no symbol");
        if (n->var->ty->kind == TY_FUNC) ir_code_addr(n->var->sym);
        else ir_data_addr(n->var->sym);
        return;
    }
    if (k == ND_DEREF) { gen_expr(n->lhs); return; }
    if (k == ND_COMMA) { gen_expr(n->lhs); gen_addr(n->rhs); return; }
    if (k == ND_MEMBER) {
        gen_addr(n->lhs);
        if (n->member->offset) {
            ir_push();
            ir_imm(n->member->offset);
            ir_binop(IR_ADD, 0);
        }
        return;
    }
    if (k == ND_FUNCALL || k == ND_ASSIGN || k == ND_COND || k == ND_STMT_EXPR || k == ND_VA_ARG) {
        if (n->ty->kind == TY_STRUCT || n->ty->kind == TY_UNION || k == ND_VA_ARG) { gen_expr(n); return; }
    }
    if (k == ND_CAST && (n->ty->kind == TY_STRUCT || n->ty->kind == TY_UNION)) { gen_addr(n->lhs); return; }
    error_at_tok(n->tok, "not an lvalue");
}

void gen_funcall(struct Node *n) {
    struct Node *args[256];
    struct Node *a;
    long na;
    long i;
    long total;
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
            ir_push_struct(a->ty->size);
            total = total + round16(a->ty->size);
        } else {
            ir_push();
            total = total + 16;
        }
        i--;
    }
    if (n->ret_buf) {
        ir_lea(n->ret_buf->offset);
        ir_push();
        total = total + 16;
    }
    if (n->lhs->kind == ND_VAR && n->lhs->var->ty->kind == TY_FUNC) {
        ir_call(n->lhs->var->sym);
    } else {
        gen_expr(n->lhs);
        ir_calli();
    }
    if (total) ir_adj(total);
    if (is_integer(n->ty) && n->ty->size < 8) normalize(n->ty);
}

void gen_builtin(struct Node *n) {
    long id;
    long na;
    struct Node *a;
    id = n->val;
    if (id >= BI_HOST) {
        // a host function: its arguments padded to 3, pushed in order
        na = 0;
        a = n->args;
        while (a) { gen_expr(a); ir_push(); na++; a = a->next; }
        while (na < 3) { ir_imm(0); ir_push(); na++; }
        ir_host(id - BI_HOST);
        return;
    }
    if (id == BI_UNREACHABLE || id == BI_TRAP) { ir_builtin(BI_TRAP); return; }
    gen_expr(n->args);
    ir_builtin(id);
}

// The IR_* operator of a binary node.
long binop_of(struct Node *n) {
    long k;
    long u;
    k = n->kind;
    u = n->lhs->ty->is_unsigned;
    if (fsize(n->lhs->ty)) {
        if (k == ND_ADD) return IR_FADD;
        if (k == ND_SUB) return IR_FSUB;
        if (k == ND_MUL) return IR_FMUL;
        if (k == ND_DIV) return IR_FDIV;
        if (k == ND_EQ) return IR_FEQ;
        if (k == ND_NE) return IR_FNE;
        if (k == ND_LT) return IR_FLT;
        if (k == ND_LE) return IR_FLE;
        error_at_tok(n->tok, "invalid floating point operation");
    }
    if (k == ND_ADD) return IR_ADD;
    if (k == ND_SUB) return IR_SUB;
    if (k == ND_MUL) return IR_MUL;
    if (k == ND_DIV) { if (n->ty->is_unsigned) return IR_DIVU; return IR_DIV; }
    if (k == ND_MOD) { if (n->ty->is_unsigned) return IR_MODU; return IR_MOD; }
    if (k == ND_BITAND) return IR_AND;
    if (k == ND_BITOR) return IR_OR;
    if (k == ND_BITXOR) return IR_XOR;
    if (k == ND_SHL) return IR_SHL;
    if (k == ND_SHR) { if (u) return IR_SHRU; return IR_SHR; }
    if (k == ND_EQ) return IR_EQ;
    if (k == ND_NE) return IR_NE;
    if (k == ND_LT) { if (u) return IR_LTU; return IR_LT; }
    if (k == ND_LE) { if (u) return IR_LEU; return IR_LE; }
    error_at_tok(n->tok, "invalid expression");
    return 0;
}

void gen_expr(struct Node *n) {
    long k;
    long l1;
    long l2;
    long op;
    struct Node *s;
    k = n->kind;
    if (k == ND_NULL_EXPR) return;
    if (k == ND_NUM) {
        if (fsize(n->ty)) ir_imm(n->fbits);
        else ir_imm(n->val);
        return;
    }
    if (k == ND_NEG) {
        gen_expr(n->lhs);
        ir_neg(fsize(n->ty));
        normalize(n->ty);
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
        ir_push();
        gen_expr(n->rhs);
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
    if (k == ND_MEMZERO) { ir_zero(n->var->offset, n->var->ty->size); return; }
    if (k == ND_COND) {
        l1 = new_label_id();
        l2 = new_label_id();
        gen_branch(n->cond, l1, 1);
        gen_expr(n->then);
        ir_jmp(l2);
        ir_label(l1);
        gen_expr(n->els);
        ir_label(l2);
        return;
    }
    if (k == ND_NOT) {
        gen_expr(n->lhs);
        if (fsize(n->lhs->ty)) ir_tobool(fsize(n->lhs->ty));
        ir_not();
        return;
    }
    if (k == ND_BITNOT) {
        gen_expr(n->lhs);
        ir_bitnot();
        normalize(n->ty);
        return;
    }
    if (k == ND_LOGAND || k == ND_LOGOR) {
        // &&: if either side is 0 goto l1 (result 0); ||: if either is not 0 goto l1 (result 1)
        l1 = new_label_id();
        l2 = new_label_id();
        gen_branch(n->lhs, l1, k == ND_LOGAND);
        gen_branch(n->rhs, l1, k == ND_LOGAND);
        ir_imm(k == ND_LOGAND);
        ir_jmp(l2);
        ir_label(l1);
        ir_imm(k != ND_LOGAND);
        ir_label(l2);
        return;
    }
    if (k == ND_FUNCALL) { gen_funcall(n); return; }
    if (k == ND_BUILTIN) { gen_builtin(n); return; }
    if (k == ND_VA_START) {
        gen_addr(n->lhs);
        ir_push();
        ir_lea(16 + g_gen_fn->nparam_bytes);
        ir_store(8);
        return;
    }
    if (k == ND_VA_ARG) {
        // the address of the next argument: a = *ap; *ap = a + slot size
        l1 = round16(n->ty->base->size);
        gen_addr(n->lhs);
        ir_push();
        ir_load(8, 1);
        ir_push();
        ir_imm(l1);
        ir_binop(IR_ADD, 0);
        ir_store(8);
        ir_push();
        ir_imm(l1);
        ir_binop(IR_SUB, 0);
        return;
    }
    // binary operators: a = lhs OP rhs
    op = binop_of(n);
    gen_expr(n->lhs);
    ir_push();
    gen_expr(n->rhs);
    ir_binop(op, fsize(n->lhs->ty));
    if (op < IR_FADD) normalize(n->ty);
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
        gen_branch(n->cond, l1, 1);
        gen_stmt(n->then);
        ir_jmp(l2);
        ir_label(l1);
        if (n->els) gen_stmt(n->els);
        ir_label(l2);
        return;
    }
    if (k == ND_FOR) {
        l1 = new_label_id();
        if (n->init) gen_stmt(n->init);
        ir_label(l1);
        if (n->cond) gen_branch(n->cond, n->brk_id, 1);
        gen_stmt(n->then);
        ir_label(n->cont_id);
        if (n->inc) gen_expr(n->inc);
        ir_jmp(l1);
        ir_label(n->brk_id);
        return;
    }
    if (k == ND_DO) {
        l1 = new_label_id();
        ir_label(l1);
        gen_stmt(n->then);
        ir_label(n->cont_id);
        gen_branch(n->cond, l1, 0);
        ir_label(n->brk_id);
        return;
    }
    if (k == ND_SWITCH) {
        gen_expr(n->cond);
        c = n->case_next;
        while (c) {
            if (c->case_begin == c->case_end) ir_case(c->case_begin, c->label_id);
            else ir_case_range(c->case_begin, c->case_end, c->label_id, n->cond->ty->is_unsigned);
            c = c->case_next;
        }
        if (n->default_case) ir_jmp(n->default_case->label_id);
        else ir_jmp(n->brk_id);
        gen_stmt(n->then);
        ir_label(n->brk_id);
        return;
    }
    if (k == ND_CASE) {
        ir_label(n->label_id);
        gen_stmt(n->lhs);
        return;
    }
    if (k == ND_BLOCK) {
        s = n->body;
        while (s) { gen_stmt(s); s = s->next; }
        return;
    }
    if (k == ND_GOTO || k == ND_BREAK || k == ND_CONTINUE) {
        ir_jmp(n->label_id);
        return;
    }
    if (k == ND_LABEL) {
        ir_label(n->label_id);
        gen_stmt(n->lhs);
        return;
    }
    if (k == ND_RETURN) {
        if (n->lhs) {
            gen_expr(n->lhs);
            if (n->lhs->ty->kind == TY_STRUCT || n->lhs->ty->kind == TY_UNION) ir_ret_struct(n->lhs->ty->size);
        }
        ir_jmp(g_ret_label);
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
    long sz;
    long al;
    struct Sym *s;
    s = fn->sym;
    if (s->defined) {
        if (!s->weak && !fn->is_weak) {
            eputs("cc1: duplicate definition of ");
            eputs(fn->name->s);
            eputs("\n");
            host_exit(1);
        }
        if (fn->is_weak) return;            // already defined: ignore weak/inline copy
    }
    s->weak = fn->is_weak;
    // argument slots
    off = 16;
    if (fn->ty->return_ty->kind == TY_STRUCT || fn->ty->return_ty->kind == TY_UNION) off = 32;
    p = fn->params;
    while (p) {
        p->offset = off;
        off = off + round16(p->ty->size);
        p = p->next;
    }
    fn->nparam_bytes = off - 16;
    // locals, below the frame pointer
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
    s->defined = 1;
    s->is_func = 1;
    g_gen_fn = fn;
    g_ret_label = new_label_id();
    ir_enter(s, fn->stack_size);
    gen_stmt(fn->body);
    ir_imm(0);                              // falling off main returns 0
    ir_label(g_ret_label);
    ir_leave();
}

// ---------------------------------------------- global data

void emit_globals() {
    struct Obj *v;
    struct Obj *prev;
    struct Obj *nx;
    struct Sym *s;
    struct Reloc *r;
    struct Reloc *nr;
    long al;
    long i;
    // the list is in reverse order of declaration: reverse it
    v = g_globals;
    prev = 0;
    while (v) { nx = v->next; v->next = prev; prev = v; v = nx; }
    g_globals = prev;
    v = prev;
    while (v) {
        if (v->is_function || !v->is_definition) { v = v->next; continue; }
        s = v->sym;
        if (s->defined) {
            if (v->is_tentative || s->weak) { v = v->next; continue; }
            if (!s->size_is_tentative) {
                eputs("cc1: duplicate definition of ");
                eputs(v->name->s);
                eputs("\n");
                host_exit(1);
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

// ---------------------------------------------- shared backend state & linker

struct Buf *g_code;
long *g_label_pos;        // label id -> code offset
long g_label_cap;
struct Fixup *g_fixups;   // symbol references, resolved at link time
long *g_bfix_at;          // branch fixups of the current function
long *g_bfix_label;
long g_nbfix;
long g_header_off;

long here() { return g_code->len; }

void ir_label(long id) {
    if (id >= g_label_cap) fatal("too many labels");
    g_label_pos[id] = here();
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

void link_and_write(char *out) {
    struct Fixup *f;
    struct Sym *s;
    long target;
    long d;
    long fd;
    long reloc_off;
    long nrel;
    struct Reloc *r;
    long init_off;
    long ok;
    long w;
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
        if (f->kind == FX_BL && !s->is_func) {
            eputs("cc1: call of a non-function: ");
            eputs(s->name->s);
            eputs("\n");
            ok = 0;
        }
        arch_patch_fixup(f, target);
        f = f->next;
    }
    if (!ok) host_exit(1);
    // relocation table
    while (here() % 16) buf_put1(g_code, 0);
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
    while (here() % 16) buf_put1(g_code, 0);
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

void gen_init() {
    g_data = buf_new(4194304);
    // the first data word is reserved for the backend's start up code
    buf_put8(g_data, 0);
    buf_put8(g_data, 0);
    g_code = buf_new(16777216);
    g_label_cap = 16777216;
    g_label_pos = (long *)rt_alloc(8 * g_label_cap);
    g_bfix_at = (long *)rt_alloc(8 * 4194304);
    g_bfix_label = (long *)rt_alloc(8 * 4194304);
    arch_init();
}
