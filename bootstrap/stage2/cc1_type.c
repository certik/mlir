// ------------------------------------------------------------ types

struct Type *new_type(long kind, long size, long align) {
    struct Type *t;
    t = (struct Type *)rt_alloc(sizeof(struct Type));
    t->kind = kind;
    t->size = size;
    t->align = align;
    t->is_complete = 1;
    return t;
}

void types_init() {
    ty_void = new_type(TY_VOID, 1, 1);
    ty_bool = new_type(TY_BOOL, 1, 1);
    ty_char = new_type(TY_CHAR, 1, 1);
    ty_short = new_type(TY_SHORT, 2, 2);
    ty_int = new_type(TY_INT, 4, 4);
    ty_long = new_type(TY_LONG, 8, 8);
    ty_uchar = new_type(TY_CHAR, 1, 1);
    ty_uchar->is_unsigned = 1;
    ty_ushort = new_type(TY_SHORT, 2, 2);
    ty_ushort->is_unsigned = 1;
    ty_uint = new_type(TY_INT, 4, 4);
    ty_uint->is_unsigned = 1;
    ty_ulong = new_type(TY_LONG, 8, 8);
    ty_ulong->is_unsigned = 1;
    ty_float = new_type(TY_FLOAT, 4, 4);
    ty_double = new_type(TY_DOUBLE, 8, 8);
}

long is_integer(struct Type *t) {
    long k;
    k = t->kind;
    return k == TY_BOOL || k == TY_CHAR || k == TY_SHORT || k == TY_INT || k == TY_LONG || k == TY_ENUM;
}

long is_flonum(struct Type *t) { return t->kind == TY_FLOAT || t->kind == TY_DOUBLE; }
long is_numeric(struct Type *t) { return is_integer(t) || is_flonum(t); }
long is_scalar(struct Type *t) { return is_numeric(t) || t->kind == TY_PTR; }
long is_aggregate(struct Type *t) { return t->kind == TY_STRUCT || t->kind == TY_UNION || t->kind == TY_ARRAY; }

struct Type *copy_type(struct Type *t) {
    struct Type *c;
    c = (struct Type *)rt_alloc(sizeof(struct Type));
    memcpy0((char *)c, (char *)t, sizeof(struct Type));
    c->origin = t;
    return c;
}

struct Type *pointer_to(struct Type *base) {
    struct Type *t;
    t = new_type(TY_PTR, 8, 8);
    t->base = base;
    t->is_unsigned = 1;
    return t;
}

struct Type *func_type(struct Type *ret) {
    struct Type *t;
    t = new_type(TY_FUNC, 1, 1);
    t->return_ty = ret;
    return t;
}

struct Type *array_of(struct Type *base, long len) {
    struct Type *t;
    t = new_type(TY_ARRAY, base->size * len, base->align);
    t->base = base;
    t->array_len = len;
    if (len < 0) { t->size = 0; t->is_complete = 0; }
    return t;
}

struct Type *enum_type() {
    struct Type *t;
    t = new_type(TY_ENUM, 4, 4);
    return t;
}

struct Type *struct_type() {
    struct Type *t;
    t = new_type(TY_STRUCT, 0, 1);
    t->is_complete = 0;
    return t;
}

// The type that both operands are converted to (C11 6.3.1.8).
struct Type *get_common_type(struct Type *a, struct Type *b) {
    if (a->base) return pointer_to(a->base);
    if (a->kind == TY_FUNC) return pointer_to(a);
    if (b->kind == TY_FUNC) return pointer_to(b);
    if (a->kind == TY_DOUBLE || b->kind == TY_DOUBLE) return ty_double;
    if (a->kind == TY_FLOAT || b->kind == TY_FLOAT) return ty_float;
    if (a->size < 4) a = ty_int;
    if (b->size < 4) b = ty_int;
    if (a->size != b->size) {
        if (a->size < b->size) return b;
        return a;
    }
    if (b->is_unsigned) return b;
    if (a->kind == TY_ENUM) return ty_int;
    return a;
}

struct Node *new_cast(struct Node *expr, struct Type *ty);

void usual_arith_conv(struct Node **lhs, struct Node **rhs) {
    struct Type *t;
    t = get_common_type((*lhs)->ty, (*rhs)->ty);
    *lhs = new_cast(*lhs, t);
    *rhs = new_cast(*rhs, t);
}

void add_type(struct Node *n) {
    struct Node *a;
    struct Type *t;
    if (!n || n->ty) return;
    add_type(n->lhs);
    add_type(n->rhs);
    add_type(n->cond);
    add_type(n->then);
    add_type(n->els);
    add_type(n->init);
    add_type(n->inc);
    a = n->body;
    while (a) { add_type(a); a = a->next; }
    a = n->args;
    while (a) { add_type(a); a = a->next; }
    if (n->kind == ND_NUM) { n->ty = ty_int; return; }
    if (n->kind == ND_ADD || n->kind == ND_SUB || n->kind == ND_MUL || n->kind == ND_DIV ||
        n->kind == ND_MOD || n->kind == ND_BITAND || n->kind == ND_BITOR || n->kind == ND_BITXOR) {
        usual_arith_conv(&n->lhs, &n->rhs);
        n->ty = n->lhs->ty;
        return;
    }
    if (n->kind == ND_NEG) {
        t = get_common_type(ty_int, n->lhs->ty);
        n->lhs = new_cast(n->lhs, t);
        n->ty = t;
        return;
    }
    if (n->kind == ND_ASSIGN) {
        long ls;
        long rs;
        if (n->lhs->ty->kind == TY_ARRAY) error_at_tok(n->lhs->tok, "not an lvalue");
        ls = n->lhs->ty->kind == TY_STRUCT || n->lhs->ty->kind == TY_UNION;
        rs = n->rhs->ty->kind == TY_STRUCT || n->rhs->ty->kind == TY_UNION;
        if (ls != rs) error_at_tok(n->tok, "incompatible types in assignment");
        if (!ls) n->rhs = new_cast(n->rhs, n->lhs->ty);
        n->ty = n->lhs->ty;
        return;
    }
    if (n->kind == ND_EQ || n->kind == ND_NE || n->kind == ND_LT || n->kind == ND_LE) {
        usual_arith_conv(&n->lhs, &n->rhs);
        n->ty = ty_int;
        return;
    }
    if (n->kind == ND_FUNCALL) {
        if (!n->ty) n->ty = n->func_ty->return_ty;
        return;
    }
    if (n->kind == ND_NOT || n->kind == ND_LOGOR || n->kind == ND_LOGAND) { n->ty = ty_int; return; }
    if (n->kind == ND_BITNOT || n->kind == ND_SHL || n->kind == ND_SHR) {
        t = get_common_type(ty_int, n->lhs->ty);
        if (t->kind == TY_PTR) t = ty_long;
        n->lhs = new_cast(n->lhs, t);
        n->ty = t;
        return;
    }
    if (n->kind == ND_VAR) { n->ty = n->var->ty; return; }
    if (n->kind == ND_COND) {
        if (n->then->ty->kind == TY_VOID || n->els->ty->kind == TY_VOID) {
            n->ty = ty_void;
        } else if (is_numeric(n->then->ty) && is_numeric(n->els->ty)) {
            usual_arith_conv(&n->then, &n->els);
            n->ty = n->then->ty;
        } else if (n->then->ty->kind == TY_PTR || n->then->ty->kind == TY_ARRAY) {
            if (n->then->ty->base->kind == TY_VOID && n->els->ty->base) n->ty = pointer_to(n->els->ty->base);
            else n->ty = pointer_to(n->then->ty->base);
        } else if (n->els->ty->kind == TY_PTR || n->els->ty->kind == TY_ARRAY) {
            n->ty = pointer_to(n->els->ty->base);
        } else {
            n->ty = n->then->ty;
        }
        return;
    }
    if (n->kind == ND_COMMA) { n->ty = n->rhs->ty; return; }
    if (n->kind == ND_MEMBER) { n->ty = n->member->ty; return; }
    if (n->kind == ND_ADDR) {
        t = n->lhs->ty;
        if (t->kind == TY_ARRAY) n->ty = pointer_to(t->base);
        else n->ty = pointer_to(t);
        return;
    }
    if (n->kind == ND_DEREF) {
        if (!n->lhs->ty->base) error_at_tok(n->tok, "invalid pointer dereference");
        if (n->lhs->ty->base->kind == TY_VOID) error_at_tok(n->tok, "dereferencing a void pointer");
        n->ty = n->lhs->ty->base;
        return;
    }
    if (n->kind == ND_STMT_EXPR) {
        if (n->body) {
            a = n->body;
            while (a->next) a = a->next;
            if (a->kind == ND_EXPR_STMT) { n->ty = a->lhs->ty; return; }
        }
        n->ty = ty_void;
        return;
    }
    if (n->kind == ND_VA_START || n->kind == ND_MEMZERO) { n->ty = ty_void; return; }
}

// Compatibility for _Generic (C11 6.2.7, simplified).
long is_compatible(struct Type *a, struct Type *b) {
    struct Type *p;
    struct Type *q;
    if (a == b) return 1;
    if (a->origin) return is_compatible(a->origin, b);
    if (b->origin) return is_compatible(a, b->origin);
    if (a->kind != b->kind) return 0;
    if (a->kind == TY_CHAR || a->kind == TY_SHORT || a->kind == TY_INT || a->kind == TY_LONG)
        return a->is_unsigned == b->is_unsigned;
    if (a->kind == TY_FLOAT || a->kind == TY_DOUBLE || a->kind == TY_BOOL || a->kind == TY_VOID) return 1;
    if (a->kind == TY_PTR) return is_compatible(a->base, b->base);
    if (a->kind == TY_FUNC) {
        if (!is_compatible(a->return_ty, b->return_ty)) return 0;
        if (a->is_variadic != b->is_variadic) return 0;
        p = a->params;
        q = b->params;
        while (p && q) {
            if (!is_compatible(p, q)) return 0;
            p = p->next;
            q = q->next;
        }
        return p == 0 && q == 0;
    }
    if (a->kind == TY_ARRAY) {
        if (!is_compatible(a->base, b->base)) return 0;
        return a->array_len < 0 || b->array_len < 0 || a->array_len == b->array_len;
    }
    return 0;
}
