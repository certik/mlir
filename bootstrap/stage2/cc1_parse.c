// ------------------------------------------------------------ parser

long g_depth;                 // 0: file scope
struct Name **g_bind_name;    // undo stack for scopes
long *g_bind_tag;
long g_nbind;

struct Obj *g_locals;         // locals of the current function
struct Obj *g_globals;        // globals of the current translation unit
struct Obj *g_cur_fn;
struct Node *g_gotos;
struct Node *g_labels;
long g_brk_id;
long g_cont_id;
struct Node *g_cur_switch;
long g_label_count;
long g_tu_index;
long g_anon_count;

// set up by main
struct Sym *new_sym(struct Name *name);
struct Sym *global_sym(struct Name *name);
void gen_function(struct Obj *fn);

long new_label_id() {
    g_label_count++;
    return g_label_count;
}

// ---------------------------------------------- scopes

struct VarScope *push_var_scope(struct Name *n) {
    struct VarScope *vs;
    vs = (struct VarScope *)rt_alloc(sizeof(struct VarScope));
    vs->next = n->vs;
    vs->depth = g_depth;
    n->vs = vs;
    if (g_nbind >= 1048576) fatal("too many scope bindings");
    g_bind_name[g_nbind] = n;
    g_bind_tag[g_nbind] = 0;
    g_nbind++;
    return vs;
}

void push_tag_scope(struct Name *n, struct Type *ty) {
    struct TagScope *ts;
    ts = (struct TagScope *)rt_alloc(sizeof(struct TagScope));
    ts->next = n->ts;
    ts->depth = g_depth;
    ts->ty = ty;
    n->ts = ts;
    if (g_nbind >= 1048576) fatal("too many scope bindings");
    g_bind_name[g_nbind] = n;
    g_bind_tag[g_nbind] = 1;
    g_nbind++;
}

long enter_scope() {
    g_depth++;
    return g_nbind;
}

void leave_scope(long mark) {
    struct Name *n;
    while (g_nbind > mark) {
        g_nbind--;
        n = g_bind_name[g_nbind];
        if (g_bind_tag[g_nbind]) n->ts = n->ts->next;
        else n->vs = n->vs->next;
    }
    g_depth--;
}

struct VarScope *find_var(struct Token *t) {
    if (t->kind != TK_IDENT) return 0;
    return t->name->vs;
}

struct Type *find_typedef(struct Token *t) {
    struct VarScope *vs;
    if (t->kind != TK_IDENT) return 0;
    vs = t->name->vs;
    if (vs) return vs->type_def;
    return 0;
}

// ---------------------------------------------- nodes

struct Node *new_node(long kind, struct Token *tok) {
    struct Node *n;
    n = (struct Node *)rt_alloc(sizeof(struct Node));
    n->kind = kind;
    n->tok = tok;
    return n;
}

struct Node *new_binary(long kind, struct Node *l, struct Node *r, struct Token *tok) {
    struct Node *n;
    n = new_node(kind, tok);
    n->lhs = l;
    n->rhs = r;
    return n;
}

struct Node *new_unary(long kind, struct Node *e, struct Token *tok) {
    struct Node *n;
    n = new_node(kind, tok);
    n->lhs = e;
    return n;
}

struct Node *new_num(long v, struct Token *tok) {
    struct Node *n;
    n = new_node(ND_NUM, tok);
    n->val = v;
    return n;
}

struct Node *new_long(long v, struct Token *tok) {
    struct Node *n;
    n = new_num(v, tok);
    n->ty = ty_long;
    return n;
}

struct Node *new_ulong(long v, struct Token *tok) {
    struct Node *n;
    n = new_num(v, tok);
    n->ty = ty_ulong;
    return n;
}

struct Node *new_var_node(struct Obj *v, struct Token *tok) {
    struct Node *n;
    n = new_node(ND_VAR, tok);
    n->var = v;
    return n;
}

struct Node *new_cast(struct Node *expr, struct Type *ty) {
    struct Node *n;
    add_type(expr);
    if (ty->kind != TY_VOID) {
        long ds;
        long ss;
        ds = ty->kind == TY_STRUCT || ty->kind == TY_UNION;
        ss = expr->ty->kind == TY_STRUCT || expr->ty->kind == TY_UNION;
        if (ds != ss) error_at_tok(expr->tok, "invalid conversion between struct/union and scalar");
    }
    n = new_node(ND_CAST, expr->tok);
    n->lhs = expr;
    n->ty = copy_type(ty);
    return n;
}

// ---------------------------------------------- objects

struct Obj *new_var(struct Name *name, struct Type *ty) {
    struct Obj *v;
    v = (struct Obj *)rt_alloc(sizeof(struct Obj));
    v->name = name;
    v->ty = ty;
    if (name) push_var_scope(name)->var = v;
    return v;
}

struct Obj *new_lvar(struct Name *name, struct Type *ty) {
    struct Obj *v;
    v = new_var(name, ty);
    v->is_local = 1;
    v->next = g_locals;
    g_locals = v;
    return v;
}

struct Obj *new_gvar(struct Name *name, struct Type *ty) {
    struct Obj *v;
    v = new_var(name, ty);
    v->next = g_globals;
    v->is_static = 0;
    v->is_definition = 1;
    g_globals = v;
    return v;
}

struct Obj *new_anon_gvar(struct Type *ty) {
    struct Obj *v;
    v = new_gvar(0, ty);
    v->is_static = 1;
    v->sym = new_sym(0);
    return v;
}

struct Obj *new_string_literal(char *p, long len, struct Type *ty) {
    struct Obj *v;
    v = new_anon_gvar(ty);
    v->init_data = p;
    return v;
}

// ---------------------------------------------- declarations

struct Type *declspec(struct Token **rest, struct Token *t, struct VarAttr *attr);
struct Type *declarator(struct Token **rest, struct Token *t, struct Type *ty);
struct Type *abstract_declarator(struct Token **rest, struct Token *t, struct Type *ty);
struct Node *assign(struct Token **rest, struct Token *t);
struct Node *expr(struct Token **rest, struct Token *t);
struct Node *conditional(struct Token **rest, struct Token *t);
struct Node *compound_stmt(struct Token **rest, struct Token *t);
struct Node *stmt(struct Token **rest, struct Token *t);
struct Node *cast(struct Token **rest, struct Token *t);
struct Node *unary(struct Token **rest, struct Token *t);
struct Node *postfix(struct Token **rest, struct Token *t);
long const_expr(struct Token **rest, struct Token *t);
long eval(struct Node *n);
long eval2(struct Node *n, struct Sym **sym);
long eval_fbits(struct Node *n, long to_float);

// Skip __attribute__((...)) and __asm__("...") and similar.
struct Token *skip_attributes(struct Token *t, struct VarAttr *attr) {
    long level;
    while (is_kw(t, KW_ATTRIBUTE) || is_kw(t, KW_ASM)) {
        t = t->next;
        if (!equal(t, '(')) error_at_tok(t, "expected (");
        level = 0;
        while (1) {
            if (equal(t, '(')) level++;
            if (equal(t, ')')) level--;
            if (attr && t->kind == TK_IDENT && (is_name(t, "weak") || is_name(t, "__weak__"))) attr->is_weak = 1;
            t = t->next;
            if (level == 0) break;
            if (t->kind == TK_EOF) error_at_tok(t, "unterminated attribute");
        }
    }
    return t;
}

long is_typename(struct Token *t) {
    long kw;
    if (t->kind != TK_IDENT) return 0;
    kw = t->name->kw;
    if (kw == KW_VOID || kw == KW_BOOL || kw == KW_CHAR || kw == KW_SHORT || kw == KW_INT ||
        kw == KW_LONG || kw == KW_FLOAT || kw == KW_DOUBLE || kw == KW_SIGNED ||
        kw == KW_UNSIGNED || kw == KW_STRUCT || kw == KW_UNION || kw == KW_ENUM ||
        kw == KW_TYPEDEF || kw == KW_STATIC || kw == KW_EXTERN || kw == KW_INLINE ||
        kw == KW_CONST || kw == KW_VOLATILE || kw == KW_RESTRICT || kw == KW_REGISTER ||
        kw == KW_AUTO || kw == KW_NORETURN || kw == KW_ALIGNAS || kw == KW_THREAD_LOCAL ||
        kw == KW_ATTRIBUTE || kw == KW_TYPEOF || kw == KW_EXTENSION)
        return 1;
    if (kw) return 0;
    return find_typedef(t) != 0;
}

struct Type *struct_union_decl(struct Token **rest, struct Token *t, long is_union);
struct Type *enum_specifier(struct Token **rest, struct Token *t);
struct Type *typename(struct Token **rest, struct Token *t);

struct Type *declspec(struct Token **rest, struct Token *t, struct VarAttr *attr) {
    long counter;
    struct Type *ty;
    struct Type *ty2;
    long kw;
    long VOID;
    long BOOL;
    long CHAR;
    long SHORT;
    long INT;
    long LONG;
    long FLOAT;
    long DOUBLE;
    long OTHER;
    long SIGNED;
    long UNSIGNED;
    VOID = 1; BOOL = 4; CHAR = 16; SHORT = 64; INT = 256; LONG = 1024;
    FLOAT = 4096; DOUBLE = 16384; OTHER = 65536; SIGNED = 131072; UNSIGNED = 262144;
    ty = ty_int;
    counter = 0;
    while (is_typename(t)) {
        kw = t->name->kw;
        if (kw == KW_ATTRIBUTE) { t = skip_attributes(t, attr); continue; }
        if (kw == KW_TYPEDEF || kw == KW_STATIC || kw == KW_EXTERN || kw == KW_INLINE || kw == KW_THREAD_LOCAL) {
            if (!attr) error_at_tok(t, "storage class specifier is not allowed in this context");
            if (kw == KW_TYPEDEF) attr->is_typedef = 1;
            else if (kw == KW_STATIC) attr->is_static = 1;
            else if (kw == KW_EXTERN) attr->is_extern = 1;
            else if (kw == KW_INLINE) attr->is_inline = 1;
            t = t->next;
            continue;
        }
        if (kw == KW_CONST || kw == KW_VOLATILE || kw == KW_RESTRICT || kw == KW_REGISTER ||
            kw == KW_AUTO || kw == KW_NORETURN || kw == KW_EXTENSION) {
            t = t->next;
            continue;
        }
        if (kw == KW_ALIGNAS) {
            t = skip(t->next, '(');
            if (is_typename(t)) attr->align = typename(&t, t)->align;
            else attr->align = const_expr(&t, t);
            t = skip(t, ')');
            continue;
        }
        ty2 = find_typedef(t);
        if (kw == KW_STRUCT || kw == KW_UNION || kw == KW_ENUM || kw == KW_TYPEOF || ty2) {
            if (counter) break;
            if (kw == KW_STRUCT) ty = struct_union_decl(&t, t->next, 0);
            else if (kw == KW_UNION) ty = struct_union_decl(&t, t->next, 1);
            else if (kw == KW_ENUM) ty = enum_specifier(&t, t->next);
            else if (kw == KW_TYPEOF) {
                struct Node *e;
                t = skip(t->next, '(');
                if (is_typename(t)) ty = typename(&t, t);
                else { e = expr(&t, t); add_type(e); ty = e->ty; }
                t = skip(t, ')');
            } else {
                ty = ty2;
                t = t->next;
            }
            counter = counter + OTHER;
            continue;
        }
        if (kw == KW_VOID) counter = counter + VOID;
        else if (kw == KW_BOOL) counter = counter + BOOL;
        else if (kw == KW_CHAR) counter = counter + CHAR;
        else if (kw == KW_SHORT) counter = counter + SHORT;
        else if (kw == KW_INT) counter = counter + INT;
        else if (kw == KW_LONG) counter = counter + LONG;
        else if (kw == KW_FLOAT) counter = counter + FLOAT;
        else if (kw == KW_DOUBLE) counter = counter + DOUBLE;
        else if (kw == KW_SIGNED) counter = counter | SIGNED;
        else if (kw == KW_UNSIGNED) counter = counter | UNSIGNED;
        if (counter == VOID) ty = ty_void;
        else if (counter == BOOL) ty = ty_bool;
        else if (counter == CHAR || counter == SIGNED + CHAR) ty = ty_char;
        else if (counter == UNSIGNED + CHAR) ty = ty_uchar;
        else if (counter == SHORT || counter == SHORT + INT || counter == SIGNED + SHORT || counter == SIGNED + SHORT + INT) ty = ty_short;
        else if (counter == UNSIGNED + SHORT || counter == UNSIGNED + SHORT + INT) ty = ty_ushort;
        else if (counter == INT || counter == SIGNED || counter == SIGNED + INT) ty = ty_int;
        else if (counter == UNSIGNED || counter == UNSIGNED + INT) ty = ty_uint;
        else if (counter == LONG || counter == LONG + INT || counter == LONG + LONG || counter == LONG + LONG + INT ||
                 counter == SIGNED + LONG || counter == SIGNED + LONG + INT || counter == SIGNED + LONG + LONG ||
                 counter == SIGNED + LONG + LONG + INT) ty = ty_long;
        else if (counter == UNSIGNED + LONG || counter == UNSIGNED + LONG + INT || counter == UNSIGNED + LONG + LONG ||
                 counter == UNSIGNED + LONG + LONG + INT) ty = ty_ulong;
        else if (counter == FLOAT) ty = ty_float;
        else if (counter == DOUBLE || counter == LONG + DOUBLE) ty = ty_double;
        else error_at_tok(t, "invalid type");
        t = t->next;
    }
    *rest = t;
    return ty;
}

struct Type *func_params(struct Token **rest, struct Token *t, struct Type *ty) {
    struct Type head;
    struct Type *cur;
    struct Type *ty2;
    struct Type *fty;
    struct Token *name;
    long is_variadic;
    if (is_kw(t, KW_VOID) && equal(t->next, ')')) {
        *rest = t->next->next;
        fty = func_type(ty);
        fty->has_proto = 1;
        return fty;
    }
    head.next = 0;
    cur = &head;
    is_variadic = 0;
    while (!equal(t, ')')) {
        if (cur != &head) t = skip(t, ',');
        if (equal(t, P_ELLIPSIS)) {
            is_variadic = 1;
            t = t->next;
            break;
        }
        ty2 = declspec(&t, t, 0);
        ty2 = declarator(&t, t, ty2);
        name = ty2->name;
        if (ty2->kind == TY_ARRAY) {
            ty2 = pointer_to(ty2->base);
            ty2->name = name;
        } else if (ty2->kind == TY_FUNC) {
            ty2 = pointer_to(ty2);
            ty2->name = name;
        }
        cur->next = copy_type(ty2);
        cur = cur->next;
    }
    *rest = skip(t, ')');
    fty = func_type(ty);
    fty->params = head.next;
    fty->is_variadic = is_variadic;
    fty->has_proto = head.next != 0 || is_variadic;
    return fty;
}

struct Type *array_dimensions(struct Token **rest, struct Token *t, struct Type *ty);

struct Type *type_suffix(struct Token **rest, struct Token *t, struct Type *ty) {
    if (equal(t, '(')) return func_params(rest, t->next, ty);
    if (equal(t, '[')) return array_dimensions(rest, t->next, ty);
    *rest = t;
    return ty;
}

struct Type *array_dimensions(struct Token **rest, struct Token *t, struct Type *ty) {
    long sz;
    while (is_kw(t, KW_STATIC) || is_kw(t, KW_RESTRICT) || is_kw(t, KW_CONST)) t = t->next;
    if (equal(t, ']')) {
        ty = type_suffix(rest, t->next, ty);
        return array_of(ty, -1);
    }
    sz = const_expr(&t, t);
    t = skip(t, ']');
    ty = type_suffix(rest, t, ty);
    return array_of(ty, sz);
}

struct Type *pointers(struct Token **rest, struct Token *t, struct Type *ty) {
    while (equal(t, '*')) {
        ty = pointer_to(ty);
        t = t->next;
        while (is_kw(t, KW_CONST) || is_kw(t, KW_VOLATILE) || is_kw(t, KW_RESTRICT) || is_kw(t, KW_ATTRIBUTE)) {
            if (is_kw(t, KW_ATTRIBUTE)) t = skip_attributes(t, 0); else t = t->next;
        }
    }
    *rest = t;
    return ty;
}

struct Type *declarator(struct Token **rest, struct Token *t, struct Type *ty) {
    struct Token *start;
    struct Type dummy;
    struct Token *name;
    ty = pointers(&t, t, ty);
    t = skip_attributes(t, 0);
    if (equal(t, '(') && !is_typename(t->next) && !equal(t->next, ')')) {
        start = t;
        declarator(&t, start->next, &dummy);
        t = skip(t, ')');
        ty = type_suffix(rest, t, ty);
        return declarator(&t, start->next, ty);
    }
    name = 0;
    if (t->kind == TK_IDENT) { name = t; t = t->next; }
    ty = type_suffix(&t, t, ty);
    t = skip_attributes(t, 0);
    *rest = t;
    // Struct and union types are shared, not copied, so that completing a
    // struct later also completes it for earlier typedefs.
    if (ty->kind != TY_STRUCT && ty->kind != TY_UNION) ty = copy_type(ty);
    ty->name = name;
    return ty;
}

struct Type *abstract_declarator(struct Token **rest, struct Token *t, struct Type *ty) {
    struct Token *start;
    struct Type dummy;
    ty = pointers(&t, t, ty);
    if (equal(t, '(') && !is_typename(t->next) && !equal(t->next, ')')) {
        start = t;
        abstract_declarator(&t, start->next, &dummy);
        t = skip(t, ')');
        ty = type_suffix(rest, t, ty);
        return abstract_declarator(&t, start->next, ty);
    }
    return type_suffix(rest, t, ty);
}

struct Type *typename(struct Token **rest, struct Token *t) {
    struct Type *ty;
    ty = declspec(&t, t, 0);
    return abstract_declarator(rest, t, ty);
}

long align_to(long n, long a) { return (n + a - 1) / a * a; }

struct Member *get_struct_member(struct Type *ty, struct Name *name);

struct Type *struct_union_decl(struct Token **rest, struct Token *t, long is_union) {
    struct Token *tag;
    struct Type *ty;
    struct TagScope *ts;
    struct Member head;
    struct Member *cur;
    struct Member *m;
    struct Type *basety;
    struct VarAttr attr;
    long idx;
    long first;
    long off;
    t = skip_attributes(t, 0);
    tag = 0;
    if (t->kind == TK_IDENT) { tag = t; t = t->next; }
    if (tag && !equal(t, '{')) {
        *rest = t;
        ts = tag->name->ts;
        if (ts) return ts->ty;
        ty = struct_type();
        if (is_union) ty->kind = TY_UNION;
        push_tag_scope(tag->name, ty);
        return ty;
    }
    t = skip(t, '{');
    ty = 0;
    if (tag) {
        ts = tag->name->ts;
        if (ts && ts->depth == g_depth && !ts->ty->is_complete) ty = ts->ty;
    }
    if (!ty) {
        ty = struct_type();
        if (is_union) ty->kind = TY_UNION;
        if (tag) push_tag_scope(tag->name, ty);
    }
    // members
    head.next = 0;
    cur = &head;
    idx = 0;
    while (!equal(t, '}')) {
        if (is_kw(t, KW_STATIC_ASSERT)) { t = skip(skip_to_semicolon(t), ';'); continue; }
        attr.align = 0;
        attr.is_typedef = 0;
        basety = declspec(&t, t, &attr);
        first = 1;
        // anonymous struct/union member
        if ((basety->kind == TY_STRUCT || basety->kind == TY_UNION) && equal(t, ';')) {
            m = (struct Member *)rt_alloc(sizeof(struct Member));
            m->ty = basety;
            m->idx = idx;
            idx++;
            m->align = basety->align;
            if (attr.align) m->align = attr.align;
            cur->next = m;
            cur = m;
            t = t->next;
            continue;
        }
        while (!equal(t, ';')) {
            if (!first) t = skip(t, ',');
            first = 0;
            m = (struct Member *)rt_alloc(sizeof(struct Member));
            m->ty = declarator(&t, t, basety);
            if (m->ty->name) m->name = m->ty->name->name;
            m->tok = m->ty->name;
            m->idx = idx;
            idx++;
            m->align = m->ty->align;
            if (attr.align) m->align = attr.align;
            if (equal(t, ':')) error_at_tok(t, "bit-fields are not supported");
            cur->next = m;
            cur = m;
        }
        t = t->next;
    }
    t = t->next;
    t = skip_attributes(t, 0);
    *rest = t;
    // flexible array member
    if (cur != &head && cur->ty->kind == TY_ARRAY && cur->ty->array_len < 0) {
        cur->ty = array_of(cur->ty->base, 0);
        ty->is_flexible = 1;
    }
    ty->members = head.next;
    ty->align = 1;
    off = 0;
    m = ty->members;
    while (m) {
        if (is_union) {
            if (off < m->ty->size) off = m->ty->size;
            m->offset = 0;
        } else {
            off = align_to(off, m->align);
            m->offset = off;
            off = off + m->ty->size;
        }
        if (ty->align < m->align) ty->align = m->align;
        m = m->next;
    }
    ty->size = align_to(off, ty->align);
    ty->is_complete = 1;
    return ty;
}

struct Token *skip_to_semicolon(struct Token *t) {
    while (!equal(t, ';')) t = t->next;
    return t;
}

struct Member *get_struct_member(struct Type *ty, struct Name *name) {
    struct Member *m;
    m = ty->members;
    while (m) {
        if (!m->name && (m->ty->kind == TY_STRUCT || m->ty->kind == TY_UNION)) {
            if (get_struct_member(m->ty, name)) return m;
        } else if (m->name == name) {
            return m;
        }
        m = m->next;
    }
    return 0;
}

// a.b where b may be inside an anonymous member
struct Node *struct_ref(struct Node *n, struct Token *t) {
    struct Type *ty;
    struct Member *m;
    struct Node *r;
    add_type(n);
    ty = n->ty;
    if (ty->kind != TY_STRUCT && ty->kind != TY_UNION) error_at_tok(n->tok, "not a struct nor a union");
    if (!ty->is_complete) error_at_tok(t, "incomplete struct type");
    while (1) {
        m = get_struct_member(ty, t->name);
        if (!m) error_at_tok(t, "no such member");
        r = new_unary(ND_MEMBER, n, t);
        r->member = m;
        if (m->name) break;
        n = r;
        ty = m->ty;
    }
    return r;
}

struct Type *enum_specifier(struct Token **rest, struct Token *t) {
    struct Type *ty;
    struct Token *tag;
    struct TagScope *ts;
    struct VarScope *vs;
    long val;
    long first;
    struct Token *name;
    ty = enum_type();
    t = skip_attributes(t, 0);
    tag = 0;
    if (t->kind == TK_IDENT) { tag = t; t = t->next; }
    if (equal(t, ':')) {   // enum E : type
        t = t->next;
        typename(&t, t);
    }
    if (tag && !equal(t, '{')) {
        ts = tag->name->ts;
        *rest = t;
        if (ts) return ts->ty;
        push_tag_scope(tag->name, ty);
        return ty;
    }
    t = skip(t, '{');
    val = 0;
    first = 1;
    while (!equal(t, '}')) {
        if (!first) {
            t = skip(t, ',');
            if (equal(t, '}')) break;
        }
        first = 0;
        name = t;
        if (t->kind != TK_IDENT) error_at_tok(t, "expected an enumerator");
        t = t->next;
        t = skip_attributes(t, 0);
        if (equal(t, '=')) val = const_expr(&t, t->next);
        vs = push_var_scope(name->name);
        vs->enum_ty = ty;
        vs->enum_val = val;
        val++;
    }
    *rest = skip_attributes(t->next, 0);
    if (tag) push_tag_scope(tag->name, ty);
    return ty;
}

// ---------------------------------------------- initializers

struct Initializer *new_initializer(struct Type *ty, long is_flexible) {
    struct Initializer *init;
    struct Member *m;
    long i;
    long n;
    init = (struct Initializer *)rt_alloc(sizeof(struct Initializer));
    init->ty = ty;
    if (ty->kind == TY_ARRAY) {
        if (is_flexible && ty->size == 0 && ty->array_len <= 0) {
            init->is_flexible = 1;
            return init;
        }
        init->children = (struct Initializer **)rt_alloc(8 * (ty->array_len + 1));
        i = 0;
        while (i < ty->array_len) {
            init->children[i] = new_initializer(ty->base, 0);
            i++;
        }
        return init;
    }
    if (ty->kind == TY_STRUCT || ty->kind == TY_UNION) {
        n = 0;
        m = ty->members;
        while (m) { n++; m = m->next; }
        init->children = (struct Initializer **)rt_alloc(8 * (n + 1));
        m = ty->members;
        while (m) {
            if (is_flexible && ty->is_flexible && !m->next) {
                struct Initializer *c;
                c = (struct Initializer *)rt_alloc(sizeof(struct Initializer));
                c->ty = m->ty;
                c->is_flexible = 1;
                init->children[m->idx] = c;
            } else {
                init->children[m->idx] = new_initializer(m->ty, 0);
            }
            m = m->next;
        }
        return init;
    }
    return init;
}

void initializer2(struct Token **rest, struct Token *t, struct Initializer *init);

struct Token *skip_excess_element(struct Token *t) {
    struct Node *n;
    if (equal(t, '{')) {
        t = skip_excess_element(t->next);
        return skip(t, '}');
    }
    n = assign(&t, t);
    return t;
}

long count_array_init_elements(struct Token *t, struct Type *ty) {
    struct Initializer *dummy;
    long i;
    long max;
    long first;
    dummy = new_initializer(ty->base, 1);
    i = 0;
    max = 0;
    first = 1;
    t = t->next;   // skip '{'
    while (!equal(t, '}')) {
        if (!first) {
            t = skip(t, ',');
            if (equal(t, '}')) break;
        }
        first = 0;
        if (equal(t, '[')) {
            i = const_expr(&t, t->next);
            t = skip(t, ']');
            if (equal(t, '=')) t = t->next;
            while (equal(t, '[') || equal(t, '.')) {
                // nested designator: skip it
                if (equal(t, '[')) { const_expr(&t, t->next); t = skip(t, ']'); }
                else t = t->next->next;
            }
            if (equal(t, '=')) t = t->next;
        }
        initializer2(&t, t, new_initializer(ty->base, 1));
        i++;
        if (max < i) max = i;
    }
    return max;
}

void designation(struct Token **rest, struct Token *t, struct Initializer *init);

void array_initializer1(struct Token **rest, struct Token *t, struct Initializer *init) {
    long i;
    long first;
    long len;
    struct Type *ty;
    t = skip(t, '{');
    i = 0;
    first = 1;
    while (!equal(t, '}')) {
        if (!first) {
            t = skip(t, ',');
            if (equal(t, '}')) break;
        }
        first = 0;
        if (equal(t, '[')) {
            i = const_expr(&t, t->next);
            if (i >= init->ty->array_len) error_at_tok(t, "array designator index exceeds array bounds");
            t = skip(t, ']');
            designation(&t, t, init->children[i]);
            i++;
            continue;
        }
        if (i < init->ty->array_len) initializer2(&t, t, init->children[i]);
        else t = skip_excess_element(t);
        i++;
    }
    *rest = skip(t, '}');
}


void array_initializer2(struct Token **rest, struct Token *t, struct Initializer *init) {
    long i;
    long len;
    struct Type *ty;
    struct Token *start;
    if (init->is_flexible) {
        // count the elements first
        start = t;
        len = 0;
        while (!equal(t, '}') && t->kind != TK_EOF) {
            if (len > 0) {
                if (!equal(t, ',')) break;
                if (equal(t->next, '}')) break;
                t = t->next;
            }
            initializer2(&t, t, new_initializer(init->ty->base, 1));
            len++;
        }
        t = start;
        ty = array_of(init->ty->base, len);
        memcpy0((char *)init, (char *)new_initializer(ty, 0), sizeof(struct Initializer));
    }
    i = 0;
    while (i < init->ty->array_len && !equal(t, '}')) {
        if (i > 0) {
            if (!equal(t, ',')) break;
            if (equal(t->next, '}')) break;
            t = t->next;
        }
        if (equal(t, '[') || equal(t, '.')) break;
        initializer2(&t, t, init->children[i]);
        i++;
    }
    *rest = t;
}

void string_initializer(struct Token **rest, struct Token *t, struct Initializer *init) {
    long len;
    long i;
    struct Type *ty;
    if (init->is_flexible) {
        ty = array_of(init->ty->base, t->strlen);
        memcpy0((char *)init, (char *)new_initializer(ty, 0), sizeof(struct Initializer));
    }
    len = init->ty->array_len;
    if (t->strlen < len) len = t->strlen;
    i = 0;
    while (i < len) {
        init->children[i]->expr = new_num(t->str[i], t);
        i++;
    }
    *rest = t->next;
}

struct Member *struct_designator(struct Token **rest, struct Token *t, struct Type *ty) {
    struct Token *start;
    struct Member *m;
    start = t;
    t = skip(t, '.');
    if (t->kind != TK_IDENT) error_at_tok(t, "expected a field designator");
    m = ty->members;
    while (m) {
        if (!m->name && (m->ty->kind == TY_STRUCT || m->ty->kind == TY_UNION)) {
            if (get_struct_member(m->ty, t->name)) {
                *rest = start;      // descend into the anonymous member, keep ".name"
                return m;
            }
        } else if (m->name == t->name) {
            *rest = t->next;
            return m;
        }
        m = m->next;
    }
    error_at_tok(t, "struct has no such member");
    return 0;
}

void struct_initializer1(struct Token **rest, struct Token *t, struct Initializer *init);
void union_initializer(struct Token **rest, struct Token *t, struct Initializer *init);

void designation(struct Token **rest, struct Token *t, struct Initializer *init) {
    long i;
    struct Member *m;
    if (equal(t, '[')) {
        if (init->ty->kind != TY_ARRAY) error_at_tok(t, "array index in non-array initializer");
        i = const_expr(&t, t->next);
        if (i >= init->ty->array_len) error_at_tok(t, "array designator index exceeds array bounds");
        t = skip(t, ']');
        designation(rest, t, init->children[i]);
        return;
    }
    if (equal(t, '.') && init->ty->kind == TY_STRUCT) {
        m = struct_designator(&t, t, init->ty);
        designation(rest, t, init->children[m->idx]);
        init->expr = 0;
        return;
    }
    if (equal(t, '.') && init->ty->kind == TY_UNION) {
        m = struct_designator(&t, t, init->ty);
        init->union_mem = m;
        designation(rest, t, init->children[m->idx]);
        return;
    }
    if (equal(t, '=')) t = t->next;
    initializer2(rest, t, init);
}

void struct_initializer1(struct Token **rest, struct Token *t, struct Initializer *init) {
    struct Member *m;
    long first;
    t = skip(t, '{');
    m = init->ty->members;
    first = 1;
    while (!equal(t, '}')) {
        if (!first) {
            t = skip(t, ',');
            if (equal(t, '}')) break;
        }
        first = 0;
        if (equal(t, '.')) {
            m = struct_designator(&t, t, init->ty);
            designation(&t, t, init->children[m->idx]);
            m = m->next;
            continue;
        }
        if (m) {
            initializer2(&t, t, init->children[m->idx]);
            m = m->next;
        } else {
            t = skip_excess_element(t);
        }
    }
    *rest = skip(t, '}');
}

void struct_initializer2(struct Token **rest, struct Token *t, struct Initializer *init, struct Member *m) {
    long first;
    first = 1;
    while (m && !equal(t, '}')) {
        if (!first) {
            if (!equal(t, ',')) break;
            if (equal(t->next, '}')) break;
            t = t->next;
        }
        first = 0;
        if (equal(t, '[') || equal(t, '.')) break;
        initializer2(&t, t, init->children[m->idx]);
        m = m->next;
    }
    *rest = t;
}

void union_initializer(struct Token **rest, struct Token *t, struct Initializer *init) {
    struct Member *m;
    if (equal(t, '{') && equal(t->next, '.')) {
        m = struct_designator(&t, t->next, init->ty);
        init->union_mem = m;
        designation(&t, t, init->children[m->idx]);
        if (equal(t, ',')) t = t->next;
        *rest = skip(t, '}');
        return;
    }
    init->union_mem = init->ty->members;
    if (!init->union_mem) { *rest = skip(skip(t, '{'), '}'); return; }
    if (equal(t, '{')) {
        initializer2(&t, t->next, init->children[0]);
        if (equal(t, ',')) t = t->next;
        *rest = skip(t, '}');
    } else {
        initializer2(rest, t, init->children[0]);
    }
}

void initializer2(struct Token **rest, struct Token *t, struct Initializer *init) {
    struct Node *e;
    if (init->ty->kind == TY_ARRAY && t->kind == TK_STR) {
        string_initializer(rest, t, init);
        return;
    }
    if (init->ty->kind == TY_ARRAY) {
        if (equal(t, '{')) {
            if (init->is_flexible) {
                // count elements
                long len;
                struct Type *ty;
                len = count_array_init_elements(t, init->ty);
                ty = array_of(init->ty->base, len);
                memcpy0((char *)init, (char *)new_initializer(ty, 0), sizeof(struct Initializer));
            }
            array_initializer1(rest, t, init);
        } else {
            array_initializer2(rest, t, init);
        }
        return;
    }
    if (init->ty->kind == TY_STRUCT) {
        if (equal(t, '{')) { struct_initializer1(rest, t, init); return; }
        // initialization with an expression of struct type?
        {
            struct Token *t2;
            e = assign(&t2, t);
            add_type(e);
            if (e->ty->kind == TY_STRUCT) {
                init->expr = e;
                *rest = t2;
                return;
            }
        }
        // brace elision
        struct_initializer2(rest, t, init, init->ty->members);
        return;
    }
    if (init->ty->kind == TY_UNION) {
        union_initializer(rest, t, init);
        return;
    }
    if (equal(t, '{')) {
        // scalar in braces
        initializer2(&t, t->next, init);
        if (equal(t, ',')) t = t->next;
        *rest = skip(t, '}');
        return;
    }
    init->expr = assign(rest, t);
}

struct Type *copy_struct_type(struct Type *ty) {
    struct Type *c;
    struct Member head;
    struct Member *cur;
    struct Member *m;
    struct Member *n;
    c = copy_type(ty);
    head.next = 0;
    cur = &head;
    m = ty->members;
    while (m) {
        n = (struct Member *)rt_alloc(sizeof(struct Member));
        memcpy0((char *)n, (char *)m, sizeof(struct Member));
        n->next = 0;
        cur->next = n;
        cur = n;
        m = m->next;
    }
    c->members = head.next;
    return c;
}

struct Initializer *initializer(struct Token **rest, struct Token *t, struct Type *ty, struct Type **new_ty) {
    struct Initializer *init;
    struct Member *m;
    long fsz;
    init = new_initializer(ty, 1);
    initializer2(rest, t, init);
    if ((ty->kind == TY_STRUCT || ty->kind == TY_UNION) && ty->is_flexible) {
        ty = copy_struct_type(ty);
        m = ty->members;
        while (m->next) m = m->next;
        m->ty = init->children[m->idx]->ty;
        fsz = m->offset + m->ty->size;
        if (fsz > ty->size) ty->size = align_to(fsz, ty->align);
        *new_ty = ty;
        return init;
    }
    *new_ty = init->ty;
    return init;
}

struct Node *init_desg_expr(struct InitDesg *d, struct Token *t) {
    struct Node *lhs;
    struct Node *rhs;
    struct Node *n;
    if (d->var) return new_var_node(d->var, t);
    if (d->member) {
        n = new_unary(ND_MEMBER, init_desg_expr(d->next, t), t);
        n->member = d->member;
        return n;
    }
    lhs = init_desg_expr(d->next, t);
    rhs = new_num(d->idx, t);
    return new_unary(ND_DEREF, new_add(lhs, rhs, t), t);
}

struct Node *create_lvar_init(struct Initializer *init, struct Type *ty, struct InitDesg *desg, struct Token *t) {
    struct Node *n;
    struct Node *lhs;
    struct Node *rhs;
    struct InitDesg d2;
    struct Member *m;
    long i;
    if (ty->kind == TY_ARRAY) {
        n = new_node(ND_NULL_EXPR, t);
        i = 0;
        while (i < ty->array_len) {
            d2.next = desg;
            d2.idx = i;
            d2.member = 0;
            d2.var = 0;
            rhs = create_lvar_init(init->children[i], ty->base, &d2, t);
            n = new_binary(ND_COMMA, n, rhs, t);
            i++;
        }
        return n;
    }
    if (ty->kind == TY_STRUCT && !init->expr) {
        n = new_node(ND_NULL_EXPR, t);
        m = ty->members;
        while (m) {
            d2.next = desg;
            d2.idx = 0;
            d2.member = m;
            d2.var = 0;
            rhs = create_lvar_init(init->children[m->idx], m->ty, &d2, t);
            n = new_binary(ND_COMMA, n, rhs, t);
            m = m->next;
        }
        return n;
    }
    if (ty->kind == TY_UNION) {
        m = init->union_mem;
        if (!m) return new_node(ND_NULL_EXPR, t);
        d2.next = desg;
        d2.idx = 0;
        d2.member = m;
        d2.var = 0;
        return create_lvar_init(init->children[m->idx], m->ty, &d2, t);
    }
    if (!init->expr) return new_node(ND_NULL_EXPR, t);
    lhs = init_desg_expr(desg, t);
    return new_binary(ND_ASSIGN, lhs, init->expr, t);
}

struct Node *lvar_initializer(struct Token **rest, struct Token *t, struct Obj *var) {
    struct Initializer *init;
    struct InitDesg desg;
    struct Node *lhs;
    struct Node *rhs;
    struct Type *nt;
    init = initializer(rest, t, var->ty, &nt);
    var->ty = nt;
    desg.next = 0;
    desg.idx = 0;
    desg.member = 0;
    desg.var = var;
    lhs = new_node(ND_MEMZERO, t);
    lhs->var = var;
    rhs = create_lvar_init(init, var->ty, &desg, t);
    return new_binary(ND_COMMA, lhs, rhs, t);
}

void write_buf(char *buf, long val, long sz) {
    long i;
    i = 0;
    while (i < sz) { buf[i] = val >> (8 * i); i++; }
}

struct Reloc *write_gvar_data(struct Reloc *cur, struct Initializer *init, struct Type *ty, char *buf, long off) {
    long i;
    struct Member *m;
    struct Sym *sym;
    long val;
    struct Reloc *r;
    struct Type *et;
    if (ty->kind == TY_ARRAY) {
        i = 0;
        while (i < ty->array_len) {
            cur = write_gvar_data(cur, init->children[i], ty->base, buf, off + ty->base->size * i);
            i++;
        }
        return cur;
    }
    if (ty->kind == TY_STRUCT) {
        if (init->expr) error_at_tok(init->expr->tok, "struct initializer is not constant");
        m = ty->members;
        while (m) {
            cur = write_gvar_data(cur, init->children[m->idx], m->ty, buf, off + m->offset);
            m = m->next;
        }
        return cur;
    }
    if (ty->kind == TY_UNION) {
        if (!init->union_mem) return cur;
        return write_gvar_data(cur, init->children[init->union_mem->idx], init->union_mem->ty, buf, off);
    }
    if (!init->expr) return cur;
    if (ty->kind == TY_FLOAT) { write_buf(buf + off, eval_fbits(init->expr, 1), 4); return cur; }
    if (ty->kind == TY_DOUBLE) { write_buf(buf + off, eval_fbits(init->expr, 0), 8); return cur; }
    sym = 0;
    val = eval2(new_cast(init->expr, ty), &sym);
    if (!sym) {
        write_buf(buf + off, val, ty->size);
        return cur;
    }
    r = (struct Reloc *)rt_alloc(sizeof(struct Reloc));
    r->offset = off;
    r->sym = sym;
    r->addend = val;
    cur->next = r;
    return r;
}

void gvar_initializer(struct Token **rest, struct Token *t, struct Obj *var) {
    struct Initializer *init;
    struct Reloc head;
    struct Type *nt;
    init = initializer(rest, t, var->ty, &nt);
    var->ty = nt;
    head.next = 0;
    var->init_data = rt_alloc(var->ty->size + 1);
    write_gvar_data(&head, init, var->ty, var->init_data, 0);
    var->rel = head.next;
}

// ---------------------------------------------- declarations in blocks

struct Node *declaration(struct Token **rest, struct Token *t, struct Type *basety, struct VarAttr *attr) {
    struct Node head;
    struct Node *cur;
    long i;
    struct Type *ty;
    struct Obj *v;
    struct Node *e;
    head.next = 0;
    cur = &head;
    i = 0;
    while (!equal(t, ';')) {
        if (i > 0) t = skip(t, ',');
        i++;
        ty = declarator(&t, t, basety);
        if (ty->kind == TY_VOID) error_at_tok(t, "variable declared void");
        if (!ty->name) error_at_tok(t, "variable name omitted");
        if (attr && attr->is_static) {
            // static local variable
            v = new_anon_gvar(ty);
            push_var_scope(ty->name->name)->var = v;
            if (equal(t, '=')) gvar_initializer(&t, t->next, v);
            continue;
        }
        if (attr && attr->is_extern) {
            v = new_var(ty->name->name, ty);
            v->sym = global_sym(ty->name->name);
            v->is_definition = 0;
            if (ty->kind == TY_FUNC) v->is_function = 1;
            continue;
        }
        if (ty->kind == TY_FUNC) {
            // a function declaration inside a block
            v = new_var(ty->name->name, ty);
            v->is_function = 1;
            v->sym = global_sym(ty->name->name);
            continue;
        }
        v = new_lvar(ty->name->name, ty);
        if (attr && attr->align) v->ty = copy_type(v->ty);
        if (attr && attr->align) v->ty->align = attr->align;
        if (equal(t, '=')) {
            e = lvar_initializer(&t, t->next, v);
            cur->next = new_unary(ND_EXPR_STMT, e, t);
            cur = cur->next;
        }
        if (v->ty->size < 0) error_at_tok(ty->name, "variable has incomplete type");
        if (v->ty->kind == TY_VOID) error_at_tok(ty->name, "variable declared void");
    }
    e = new_node(ND_BLOCK, t);
    e->body = head.next;
    *rest = t->next;
    return e;
}

void parse_typedef(struct Token **rest, struct Token *t, struct Type *basety) {
    long first;
    struct Type *ty;
    first = 1;
    while (!equal(t, ';')) {
        if (!first) t = skip(t, ',');
        first = 0;
        ty = declarator(&t, t, basety);
        if (!ty->name) error_at_tok(t, "typedef name omitted");
        push_var_scope(ty->name->name)->type_def = ty;
    }
    *rest = t->next;
}

// ---------------------------------------------- statements

struct Node *stmt(struct Token **rest, struct Token *t) {
    struct Node *n;
    struct Node *sw;
    long brk;
    long cont;
    long mark;
    struct Token *start;
    if (is_kw(t, KW_RETURN)) {
        n = new_node(ND_RETURN, t);
        if (equal(t->next, ';')) { *rest = t->next->next; return n; }
        n->lhs = expr(&t, t->next);
        *rest = skip(t, ';');
        add_type(n->lhs);
        if (g_cur_fn->ty->return_ty->kind != TY_STRUCT && g_cur_fn->ty->return_ty->kind != TY_UNION &&
            g_cur_fn->ty->return_ty->kind != TY_VOID)
            n->lhs = new_cast(n->lhs, g_cur_fn->ty->return_ty);
        return n;
    }
    if (is_kw(t, KW_IF)) {
        n = new_node(ND_IF, t);
        t = skip(t->next, '(');
        n->cond = expr(&t, t);
        t = skip(t, ')');
        n->then = stmt(&t, t);
        if (is_kw(t, KW_ELSE)) n->els = stmt(&t, t->next);
        *rest = t;
        return n;
    }
    if (is_kw(t, KW_SWITCH)) {
        n = new_node(ND_SWITCH, t);
        t = skip(t->next, '(');
        n->cond = expr(&t, t);
        add_type(n->cond);
        if (is_integer(n->cond->ty) && n->cond->ty->size < 4) {
            n->cond = new_cast(n->cond, ty_int);
            add_type(n->cond);
        }
        t = skip(t, ')');
        sw = g_cur_switch;
        g_cur_switch = n;
        brk = g_brk_id;
        n->brk_id = new_label_id();
        g_brk_id = n->brk_id;
        n->then = stmt(rest, t);
        g_cur_switch = sw;
        g_brk_id = brk;
        return n;
    }
    if (is_kw(t, KW_CASE)) {
        long b;
        long e;
        if (!g_cur_switch) error_at_tok(t, "stray case");
        n = new_node(ND_CASE, t);
        b = trunc_to(const_expr(&t, t->next), g_cur_switch->cond->ty);
        e = b;
        if (equal(t, P_ELLIPSIS)) e = trunc_to(const_expr(&t, t->next), g_cur_switch->cond->ty);
        t = skip(t, ':');
        n->label_id = new_label_id();
        n->lhs = stmt(rest, t);
        n->case_begin = b;
        n->case_end = e;
        n->case_next = g_cur_switch->case_next;
        g_cur_switch->case_next = n;
        return n;
    }
    if (is_kw(t, KW_DEFAULT)) {
        if (!g_cur_switch) error_at_tok(t, "stray default");
        n = new_node(ND_CASE, t);
        t = skip(t->next, ':');
        n->label_id = new_label_id();
        n->lhs = stmt(rest, t);
        g_cur_switch->default_case = n;
        return n;
    }
    if (is_kw(t, KW_FOR)) {
        n = new_node(ND_FOR, t);
        t = skip(t->next, '(');
        mark = enter_scope();
        brk = g_brk_id;
        cont = g_cont_id;
        n->brk_id = new_label_id();
        n->cont_id = new_label_id();
        g_brk_id = n->brk_id;
        g_cont_id = n->cont_id;
        if (is_typename(t)) {
            struct VarAttr attr;
            struct Type *bt;
            attr.is_typedef = 0; attr.is_static = 0; attr.is_extern = 0; attr.is_inline = 0; attr.align = 0;
            bt = declspec(&t, t, &attr);
            n->init = declaration(&t, t, bt, &attr);
        } else if (equal(t, ';')) {
            t = t->next;
        } else {
            n->init = new_unary(ND_EXPR_STMT, expr(&t, t), t);
            t = skip(t, ';');
        }
        if (!equal(t, ';')) n->cond = expr(&t, t);
        t = skip(t, ';');
        if (!equal(t, ')')) n->inc = expr(&t, t);
        t = skip(t, ')');
        n->then = stmt(rest, t);
        leave_scope(mark);
        g_brk_id = brk;
        g_cont_id = cont;
        return n;
    }
    if (is_kw(t, KW_WHILE)) {
        n = new_node(ND_FOR, t);
        t = skip(t->next, '(');
        n->cond = expr(&t, t);
        t = skip(t, ')');
        brk = g_brk_id;
        cont = g_cont_id;
        n->brk_id = new_label_id();
        n->cont_id = new_label_id();
        g_brk_id = n->brk_id;
        g_cont_id = n->cont_id;
        n->then = stmt(rest, t);
        g_brk_id = brk;
        g_cont_id = cont;
        return n;
    }
    if (is_kw(t, KW_DO)) {
        n = new_node(ND_DO, t);
        brk = g_brk_id;
        cont = g_cont_id;
        n->brk_id = new_label_id();
        n->cont_id = new_label_id();
        g_brk_id = n->brk_id;
        g_cont_id = n->cont_id;
        n->then = stmt(&t, t->next);
        g_brk_id = brk;
        g_cont_id = cont;
        if (!is_kw(t, KW_WHILE)) error_at_tok(t, "expected while");
        t = skip(t->next, '(');
        n->cond = expr(&t, t);
        t = skip(t, ')');
        *rest = skip(t, ';');
        return n;
    }
    if (is_kw(t, KW_ASM)) {
        // asm statements are ignored
        t = skip_attributes(t, 0);
        *rest = skip(t, ';');
        return new_node(ND_BLOCK, t);
    }
    if (is_kw(t, KW_GOTO)) {
        n = new_node(ND_GOTO, t);
        n->label = t->next->name;
        n->els = g_gotos;     // chain of gotos
        g_gotos = n;
        *rest = skip(t->next->next, ';');
        return n;
    }
    if (is_kw(t, KW_BREAK)) {
        if (!g_brk_id) error_at_tok(t, "stray break");
        n = new_node(ND_BREAK, t);
        n->label_id = g_brk_id;
        *rest = skip(t->next, ';');
        return n;
    }
    if (is_kw(t, KW_CONTINUE)) {
        if (!g_cont_id) error_at_tok(t, "stray continue");
        n = new_node(ND_CONTINUE, t);
        n->label_id = g_cont_id;
        *rest = skip(t->next, ';');
        return n;
    }
    if (t->kind == TK_IDENT && equal(t->next, ':') && !t->name->kw) {
        n = new_node(ND_LABEL, t);
        n->label = t->name;
        n->label_id = new_label_id();
        n->lhs = stmt(rest, t->next->next);
        n->els = g_labels;
        g_labels = n;
        return n;
    }
    if (equal(t, '{')) return compound_stmt(rest, t->next);
    if (equal(t, ';')) { *rest = t->next; return new_node(ND_BLOCK, t); }
    start = t;
    n = new_unary(ND_EXPR_STMT, expr(&t, t), start);
    *rest = skip(t, ';');
    return n;
}

struct Node *compound_stmt(struct Token **rest, struct Token *t) {
    struct Node *n;
    struct Node head;
    struct Node *cur;
    long mark;
    struct VarAttr attr;
    struct Type *bt;
    struct Node *s;
    n = new_node(ND_BLOCK, t);
    head.next = 0;
    cur = &head;
    mark = enter_scope();
    while (!equal(t, '}')) {
        if (t->kind == TK_EOF) error_at_tok(t, "unexpected end of file, '}' expected");
        if (is_kw(t, KW_STATIC_ASSERT)) { t = skip(skip_to_semicolon(t), ';'); continue; }
        if (is_typename(t) && !equal(t->next, ':')) {
            attr.is_typedef = 0; attr.is_static = 0; attr.is_extern = 0; attr.is_inline = 0; attr.align = 0; attr.is_weak = 0;
            bt = declspec(&t, t, &attr);
            if (attr.is_typedef) { parse_typedef(&t, t, bt); continue; }
            if (equal(t, ';')) { t = t->next; continue; }   // struct declaration
            s = declaration(&t, t, bt, &attr);
        } else {
            s = stmt(&t, t);
        }
        cur->next = s;
        cur = s;
        add_type(s);
    }
    leave_scope(mark);
    n->body = head.next;
    *rest = t->next;
    return n;
}

// ---------------------------------------------- expressions

struct Node *expr(struct Token **rest, struct Token *t) {
    struct Node *n;
    n = assign(&t, t);
    if (equal(t, ',')) return new_binary(ND_COMMA, n, expr(rest, t->next), t);
    *rest = t;
    return n;
}

// Evaluate an integer constant expression (C11 6.6).
long eval(struct Node *n) {
    struct Sym *s;
    long v;
    s = 0;
    v = eval2(n, &s);
    if (s) error_at_tok(n->tok, "not a compile-time constant");
    return v;
}

long eval_addr(struct Node *n, struct Sym **sym);

// Truncate v to the size and signedness of type t.
long trunc_to(long v, struct Type *t) {
    if (t->kind == TY_BOOL) return v != 0;
    if (t->size == 1) { if (t->is_unsigned) return v & 255; return (v << 56) >> 56; }
    if (t->size == 2) { if (t->is_unsigned) return v & 65535; return (v << 48) >> 48; }
    if (t->size == 4) { if (t->is_unsigned) return v & 4294967295; return (v << 32) >> 32; }
    return v;
}

long eval2(struct Node *n, struct Sym **sym) {
    long a;
    long b;
    long u;
    add_type(n);
    if (is_flonum(n->ty)) error_at_tok(n->tok, "floating constant used as an integer");
    u = n->ty->is_unsigned;
    if (n->kind == ND_ADD) {
        a = eval2(n->lhs, sym);
        b = a + eval(n->rhs);
        if (*sym) return b;
        return trunc_to(b, n->ty);
    }
    if (n->kind == ND_SUB) {
        a = eval2(n->lhs, sym);
        b = a - eval(n->rhs);
        if (*sym) return b;
        return trunc_to(b, n->ty);
    }
    if (n->kind == ND_MUL) return trunc_to(eval(n->lhs) * eval(n->rhs), n->ty);
    if (n->kind == ND_DIV) {
        b = eval(n->rhs);
        if (b == 0) error_at_tok(n->tok, "division by zero");
        if (u) return trunc_to(udiv(eval(n->lhs), b), n->ty);
        return trunc_to(eval(n->lhs) / b, n->ty);
    }
    if (n->kind == ND_MOD) {
        b = eval(n->rhs);
        if (b == 0) error_at_tok(n->tok, "division by zero");
        if (u) return trunc_to(umod(eval(n->lhs), b), n->ty);
        return trunc_to(eval(n->lhs) % b, n->ty);
    }
    if (n->kind == ND_NEG) return trunc_to(-eval(n->lhs), n->ty);
    if (n->kind == ND_BITAND) return trunc_to(eval(n->lhs) & eval(n->rhs), n->ty);
    if (n->kind == ND_BITOR) return trunc_to(eval(n->lhs) | eval(n->rhs), n->ty);
    if (n->kind == ND_BITXOR) return trunc_to(eval(n->lhs) ^ eval(n->rhs), n->ty);
    if (n->kind == ND_SHL) return trunc_to(eval(n->lhs) << eval(n->rhs), n->ty);
    if (n->kind == ND_SHR) {
        if (u) return trunc_to(lsr(eval(n->lhs), eval(n->rhs)), n->ty);
        return trunc_to(eval(n->lhs) >> eval(n->rhs), n->ty);
    }
    if (n->kind == ND_EQ) return eval(n->lhs) == eval(n->rhs);
    if (n->kind == ND_NE) return eval(n->lhs) != eval(n->rhs);
    if (n->kind == ND_LT) {
        if (n->lhs->ty->is_unsigned) return ult(eval(n->lhs), eval(n->rhs));
        return eval(n->lhs) < eval(n->rhs);
    }
    if (n->kind == ND_LE) {
        if (n->lhs->ty->is_unsigned) return ule(eval(n->lhs), eval(n->rhs));
        return eval(n->lhs) <= eval(n->rhs);
    }
    if (n->kind == ND_COND) {
        if (eval(n->cond)) return eval2(n->then, sym);
        return eval2(n->els, sym);
    }
    if (n->kind == ND_COMMA) return eval2(n->rhs, sym);
    if (n->kind == ND_NOT) return !eval(n->lhs);
    if (n->kind == ND_BITNOT) return trunc_to(~eval(n->lhs), n->ty);
    if (n->kind == ND_LOGAND) return eval(n->lhs) && eval(n->rhs);
    if (n->kind == ND_LOGOR) return eval(n->lhs) || eval(n->rhs);
    if (n->kind == ND_CAST) {
        add_type(n->lhs);
        if (is_flonum(n->lhs->ty)) {
            a = eval_fbits(n->lhs, n->lhs->ty->kind == TY_FLOAT);
            if (n->ty->kind == TY_BOOL) {
                if (n->lhs->ty->kind == TY_FLOAT) return (a & 2147483647) != 0;
                return (a << 1) != 0;
            }
            return trunc_to(fbits_to_int(a, n->lhs->ty->kind == TY_FLOAT), n->ty);
        }
        a = eval2(n->lhs, sym);
        if (!*sym && is_integer(n->ty)) return trunc_to(a, n->ty);
        return a;
    }
    if (n->kind == ND_ADDR) return eval_addr(n->lhs, sym);
    if (n->kind == ND_MEMBER) {
        if (n->ty->kind != TY_ARRAY) error_at_tok(n->tok, "invalid initializer");
        return eval_addr(n, sym);
    }
    if (n->kind == ND_VAR) {
        if (n->var->ty->kind != TY_ARRAY && n->var->ty->kind != TY_FUNC) error_at_tok(n->tok, "invalid initializer");
        if (n->var->is_local) error_at_tok(n->tok, "not a constant");
        *sym = n->var->sym;
        return 0;
    }
    if (n->kind == ND_NUM) return n->val;
    if (n->kind == ND_DEREF) {
        // *&x and &*p forms
        if (n->ty->kind == TY_ARRAY || n->ty->kind == TY_FUNC) return eval2(n->lhs, sym);
    }
    error_at_tok(n->tok, "not a compile-time constant");
    return 0;
}

long eval_addr(struct Node *n, struct Sym **sym) {
    if (n->kind == ND_VAR) {
        if (n->var->is_local) error_at_tok(n->tok, "not a compile-time constant");
        *sym = n->var->sym;
        return 0;
    }
    if (n->kind == ND_DEREF) return eval2(n->lhs, sym);
    if (n->kind == ND_MEMBER) return eval_addr(n->lhs, sym) + n->member->offset;
    error_at_tok(n->tok, "invalid initializer");
    return 0;
}

// A floating point constant expression, as float or double bits.
long eval_fbits(struct Node *n, long to_float) {
    long b;
    add_type(n);
    if (is_integer(n->ty)) return int_to_fbits(eval(n), n->ty->is_unsigned && n->ty->size == 8, to_float);
    if (n->kind == ND_NUM) return fbits_convert(n->fbits, n->ty->kind == TY_FLOAT, to_float);
    if (n->kind == ND_CAST) return fbits_convert(eval_fbits(n->lhs, n->lhs->ty->kind == TY_FLOAT), n->lhs->ty->kind == TY_FLOAT, to_float);
    if (n->kind == ND_NEG) {
        b = eval_fbits(n->lhs, to_float);
        if (to_float) return b ^ ((long)1 << 31);
        return b ^ g_minlong;
    }
    if (n->kind == ND_COND) {
        if (eval(n->cond)) return eval_fbits(n->then, to_float);
        return eval_fbits(n->els, to_float);
    }
    error_at_tok(n->tok, "unsupported floating constant expression");
    return 0;
}

long const_expr(struct Token **rest, struct Token *t) {
    struct Node *n;
    n = conditional(rest, t);
    return eval(n);
}

// A op= B  becomes  tmp = &A, *tmp = *tmp op B
struct Node *to_assign(struct Node *binary) {
    struct Token *t;
    struct Obj *v;
    struct Node *e1;
    struct Node *e2;
    add_type(binary->lhs);
    add_type(binary->rhs);
    t = binary->tok;
    if (binary->lhs->kind == ND_VAR) {
        return new_binary(ND_ASSIGN, binary->lhs, new_binary(binary->kind, binary->lhs, binary->rhs, t), t);
    }
    v = new_lvar(0, pointer_to(binary->lhs->ty));
    e1 = new_binary(ND_ASSIGN, new_var_node(v, t), new_unary(ND_ADDR, binary->lhs, t), t);
    e2 = new_binary(ND_ASSIGN, new_unary(ND_DEREF, new_var_node(v, t), t),
                    new_binary(binary->kind, new_unary(ND_DEREF, new_var_node(v, t), t), binary->rhs, t), t);
    return new_binary(ND_COMMA, e1, e2, t);
}

struct Node *new_add(struct Node *lhs, struct Node *rhs, struct Token *t);
struct Node *new_sub(struct Node *lhs, struct Node *rhs, struct Token *t);
struct Node *logor(struct Token **rest, struct Token *t);

struct Node *assign(struct Token **rest, struct Token *t) {
    struct Node *n;
    long k;
    n = conditional(&t, t);
    if (equal(t, '=')) return new_binary(ND_ASSIGN, n, assign(rest, t->next), t);
    k = -1;
    if (equal(t, P_ADDA)) return to_assign(new_add(n, assign(rest, t->next), t));
    if (equal(t, P_SUBA)) return to_assign(new_sub(n, assign(rest, t->next), t));
    if (equal(t, P_MULA)) k = ND_MUL;
    else if (equal(t, P_DIVA)) k = ND_DIV;
    else if (equal(t, P_MODA)) k = ND_MOD;
    else if (equal(t, P_ANDA)) k = ND_BITAND;
    else if (equal(t, P_ORA)) k = ND_BITOR;
    else if (equal(t, P_XORA)) k = ND_BITXOR;
    else if (equal(t, P_SHLA)) k = ND_SHL;
    else if (equal(t, P_SHRA)) k = ND_SHR;
    if (k >= 0) return to_assign(new_binary(k, n, assign(rest, t->next), t));
    *rest = t;
    return n;
}

struct Node *conditional(struct Token **rest, struct Token *t) {
    struct Node *c;
    struct Node *n;
    c = logor(&t, t);
    if (!equal(t, '?')) { *rest = t; return c; }
    if (equal(t->next, ':')) {
        // a ?: b
        struct Obj *v;
        struct Node *lhs;
        add_type(c);
        v = new_lvar(0, c->ty);
        lhs = new_binary(ND_ASSIGN, new_var_node(v, t), c, t);
        n = new_node(ND_COND, t);
        n->cond = new_var_node(v, t);
        n->then = new_var_node(v, t);
        n->els = conditional(rest, t->next->next);
        return new_binary(ND_COMMA, lhs, n, t);
    }
    n = new_node(ND_COND, t);
    n->cond = c;
    n->then = expr(&t, t->next);
    t = skip(t, ':');
    n->els = conditional(rest, t);
    return n;
}

long binop_prec(struct Token *t, long *kind) {
    long v;
    if (t->kind != TK_PUNCT) return 0;
    v = t->val;
    if (v == P_OROR) { *kind = ND_LOGOR; return 1; }
    if (v == P_ANDAND) { *kind = ND_LOGAND; return 2; }
    if (v == '|') { *kind = ND_BITOR; return 3; }
    if (v == '^') { *kind = ND_BITXOR; return 4; }
    if (v == '&') { *kind = ND_BITAND; return 5; }
    if (v == P_EQ) { *kind = ND_EQ; return 6; }
    if (v == P_NE) { *kind = ND_NE; return 6; }
    if (v == '<') { *kind = ND_LT; return 7; }
    if (v == P_LE) { *kind = ND_LE; return 7; }
    if (v == '>') { *kind = -ND_LT; return 7; }
    if (v == P_GE) { *kind = -ND_LE; return 7; }
    if (v == P_SHL) { *kind = ND_SHL; return 8; }
    if (v == P_SHR) { *kind = ND_SHR; return 8; }
    if (v == '+') { *kind = ND_ADD; return 9; }
    if (v == '-') { *kind = ND_SUB; return 9; }
    if (v == '*') { *kind = ND_MUL; return 10; }
    if (v == '/') { *kind = ND_DIV; return 10; }
    if (v == '%') { *kind = ND_MOD; return 10; }
    return 0;
}

struct Node *binary(struct Token **rest, struct Token *t, long minp) {
    struct Node *n;
    struct Node *r;
    long kind;
    long p;
    struct Token *op;
    n = cast(&t, t);
    while (1) {
        p = binop_prec(t, &kind);
        if (p == 0 || p < minp) break;
        op = t;
        r = binary(&t, t->next, p + 1);
        if (kind == ND_ADD) n = new_add(n, r, op);
        else if (kind == ND_SUB) n = new_sub(n, r, op);
        else if (kind < 0) n = new_binary(-kind, r, n, op);   // a > b is b < a
        else n = new_binary(kind, n, r, op);
    }
    *rest = t;
    return n;
}

struct Node *logor(struct Token **rest, struct Token *t) { return binary(rest, t, 1); }

struct Node *new_add(struct Node *lhs, struct Node *rhs, struct Token *t) {
    struct Node *tmp;
    add_type(lhs);
    add_type(rhs);
    if (is_numeric(lhs->ty) && is_numeric(rhs->ty)) return new_binary(ND_ADD, lhs, rhs, t);
    if (lhs->ty->base && rhs->ty->base) error_at_tok(t, "invalid operands");
    if (!lhs->ty->base && rhs->ty->base) { tmp = lhs; lhs = rhs; rhs = tmp; }
    if (lhs->ty->kind == TY_FUNC) error_at_tok(t, "invalid operands");
    rhs = new_binary(ND_MUL, new_cast(rhs, ty_long), new_long(lhs->ty->base->size, t), t);
    return new_binary(ND_ADD, lhs, rhs, t);
}

struct Node *new_sub(struct Node *lhs, struct Node *rhs, struct Token *t) {
    struct Node *n;
    add_type(lhs);
    add_type(rhs);
    if (is_numeric(lhs->ty) && is_numeric(rhs->ty)) return new_binary(ND_SUB, lhs, rhs, t);
    if (lhs->ty->base && is_integer(rhs->ty)) {
        rhs = new_binary(ND_MUL, new_cast(rhs, ty_long), new_long(lhs->ty->base->size, t), t);
        add_type(rhs);
        n = new_binary(ND_SUB, lhs, rhs, t);
        n->ty = lhs->ty;
        if (lhs->ty->kind == TY_ARRAY) n->ty = pointer_to(lhs->ty->base);
        return n;
    }
    if (lhs->ty->base && rhs->ty->base) {
        n = new_binary(ND_SUB, new_cast(lhs, ty_long), new_cast(rhs, ty_long), t);
        n->ty = ty_long;
        return new_binary(ND_DIV, n, new_long(lhs->ty->base->size, t), t);
    }
    error_at_tok(t, "invalid operands");
    return 0;
}

struct Node *cast(struct Token **rest, struct Token *t) {
    struct Token *start;
    struct Type *ty;
    struct Node *n;
    if (equal(t, '(') && is_typename(t->next)) {
        start = t;
        ty = typename(&t, t->next);
        t = skip(t, ')');
        if (equal(t, '{')) return unary(rest, start);    // compound literal
        n = new_cast(cast(rest, t), ty);
        n->tok = start;
        return n;
    }
    return unary(rest, t);
}

// x++ becomes (typeof x)((x += 1) - 1), except for _Bool where (x += 1) saturates
struct Node *new_inc_dec(struct Node *n, struct Token *t, long addend) {
    struct Obj *pv;
    struct Obj *ov;
    struct Node *e1;
    struct Node *e2;
    struct Node *e3;
    struct Node *e4;
    add_type(n);
    if (n->ty->kind == TY_BOOL) {
        pv = new_lvar(0, pointer_to(n->ty));
        ov = new_lvar(0, n->ty);
        e1 = new_binary(ND_ASSIGN, new_var_node(pv, t), new_unary(ND_ADDR, n, t), t);
        e2 = new_binary(ND_ASSIGN, new_var_node(ov, t), new_unary(ND_DEREF, new_var_node(pv, t), t), t);
        e3 = new_binary(ND_ASSIGN, new_unary(ND_DEREF, new_var_node(pv, t), t),
                        new_add(new_var_node(ov, t), new_num(addend, t), t), t);
        e4 = new_var_node(ov, t);
        return new_binary(ND_COMMA, e1, new_binary(ND_COMMA, e2, new_binary(ND_COMMA, e3, e4, t), t), t);
    }
    return new_cast(new_add(to_assign(new_add(n, new_num(addend, t), t)), new_num(-addend, t), t), n->ty);
}

struct Node *unary(struct Token **rest, struct Token *t) {
    struct Node *n;
    if (equal(t, '+')) return cast(rest, t->next);
    if (equal(t, '-')) return new_unary(ND_NEG, cast(rest, t->next), t);
    if (equal(t, '&')) {
        n = cast(rest, t->next);
        add_type(n);
        return new_unary(ND_ADDR, n, t);
    }
    if (equal(t, '*')) {
        n = cast(rest, t->next);
        add_type(n);
        if (n->ty->kind == TY_FUNC) return n;
        return new_unary(ND_DEREF, n, t);
    }
    if (equal(t, '!')) return new_unary(ND_NOT, cast(rest, t->next), t);
    if (equal(t, '~')) return new_unary(ND_BITNOT, cast(rest, t->next), t);
    if (equal(t, P_INC)) return to_assign(new_add(unary(rest, t->next), new_num(1, t), t));
    if (equal(t, P_DEC)) return to_assign(new_sub(unary(rest, t->next), new_num(1, t), t));
    if (is_kw(t, KW_EXTENSION)) return cast(rest, t->next);
    return postfix(rest, t);
}

struct Node *funcall(struct Token **rest, struct Token *t, struct Node *fn);
struct Node *primary(struct Token **rest, struct Token *t);

struct Node *postfix(struct Token **rest, struct Token *t) {
    struct Node *n;
    struct Token *start;
    struct Type *ty;
    struct Obj *v;
    struct Node *idx;
    if (equal(t, '(') && is_typename(t->next)) {
        // compound literal
        start = t;
        ty = typename(&t, t->next);
        t = skip(t, ')');
        if (g_depth == 0 || !g_cur_fn) {
            v = new_anon_gvar(ty);
            gvar_initializer(&t, t, v);
            n = new_var_node(v, start);
        } else {
            v = new_lvar(0, ty);
            n = new_binary(ND_COMMA, lvar_initializer(&t, t, v), new_var_node(v, t), start);
        }
    } else {
        n = primary(&t, t);
    }
    while (1) {
        if (equal(t, '(')) { n = funcall(&t, t->next, n); continue; }
        if (equal(t, '[')) {
            start = t;
            idx = expr(&t, t->next);
            t = skip(t, ']');
            n = new_unary(ND_DEREF, new_add(n, idx, start), start);
            continue;
        }
        if (equal(t, '.')) {
            n = struct_ref(n, t->next);
            t = t->next->next;
            continue;
        }
        if (equal(t, P_ARROW)) {
            n = new_unary(ND_DEREF, n, t);
            n = struct_ref(n, t->next);
            t = t->next->next;
            continue;
        }
        if (equal(t, P_INC)) { n = new_inc_dec(n, t, 1); t = t->next; continue; }
        if (equal(t, P_DEC)) { n = new_inc_dec(n, t, -1); t = t->next; continue; }
        break;
    }
    *rest = t;
    return n;
}

struct Node *funcall(struct Token **rest, struct Token *t, struct Node *fn) {
    struct Type *ty;
    struct Type *pty;
    struct Node head;
    struct Node *cur;
    struct Node *arg;
    struct Node *n;
    long nargs;
    add_type(fn);
    ty = fn->ty;
    if (ty->kind == TY_PTR && ty->base->kind == TY_FUNC) ty = ty->base;
    if (ty->kind != TY_FUNC) error_at_tok(fn->tok, "not a function");
    pty = ty->params;
    head.next = 0;
    cur = &head;
    nargs = 0;
    while (!equal(t, ')')) {
        if (cur != &head) t = skip(t, ',');
        arg = assign(&t, t);
        add_type(arg);
        if (!pty && !ty->is_variadic && ty->has_proto) error_at_tok(t, "too many arguments");
        if (pty) {
            long ps;
            long as;
            ps = pty->kind == TY_STRUCT || pty->kind == TY_UNION;
            as = arg->ty->kind == TY_STRUCT || arg->ty->kind == TY_UNION;
            if (ps != as) error_at_tok(arg->tok, "incompatible argument type");
            if (!ps) arg = new_cast(arg, pty);
            pty = pty->next;
        } else if (arg->ty->kind == TY_FLOAT) {
            arg = new_cast(arg, ty_double);     // default argument promotion
        } else if (arg->ty->kind == TY_ARRAY) {
            arg = new_cast(arg, pointer_to(arg->ty->base));
        } else if (arg->ty->kind == TY_FUNC) {
            arg = new_cast(arg, pointer_to(arg->ty));
        }
        add_type(arg);
        cur->next = arg;
        cur = arg;
        nargs++;
    }
    if (pty) error_at_tok(t, "too few arguments");
    *rest = skip(t, ')');
    n = new_unary(ND_FUNCALL, fn, t);
    n->func_ty = ty;
    n->ty = ty->return_ty;
    n->args = head.next;
    n->nargs = nargs;
    if (n->ty->kind == TY_STRUCT || n->ty->kind == TY_UNION) n->ret_buf = new_lvar(0, n->ty);
    return n;
}

struct Node *generic_selection(struct Token **rest, struct Token *t) {
    struct Token *start;
    struct Node *ctrl;
    struct Type *t1;
    struct Type *t2;
    struct Node *ret;
    struct Node *n;
    start = t;
    t = skip(t, '(');
    ctrl = assign(&t, t);
    add_type(ctrl);
    t1 = ctrl->ty;
    if (t1->kind == TY_FUNC) t1 = pointer_to(t1);
    else if (t1->kind == TY_ARRAY) t1 = pointer_to(t1->base);
    ret = 0;
    while (!equal(t, ')')) {
        t = skip(t, ',');
        if (is_kw(t, KW_DEFAULT)) {
            t = skip(t->next, ':');
            n = assign(&t, t);
            if (!ret) ret = n;
            continue;
        }
        t2 = typename(&t, t);
        t = skip(t, ':');
        n = assign(&t, t);
        if (is_compatible(t1, t2)) ret = n;
    }
    if (!ret) error_at_tok(start, "controlling expression type not compatible with any generic association type");
    *rest = t->next;
    return ret;
}

struct Node *builtin_call(struct Token **rest, struct Token *t, long id, long nargs) {
    struct Node *n;
    struct Node head;
    struct Node *cur;
    struct Node *a;
    long i;
    n = new_node(ND_BUILTIN, t);
    n->val = id;
    t = skip(t->next, '(');
    head.next = 0;
    cur = &head;
    i = 0;
    while (!equal(t, ')')) {
        if (i > 0) t = skip(t, ',');
        a = assign(&t, t);
        add_type(a);
        cur->next = a;
        cur = a;
        i++;
    }
    if (nargs >= 0 && i != nargs) error_at_tok(t, "wrong number of arguments to builtin");
    n->args = head.next;
    n->nargs = i;
    *rest = t->next;
    return n;
}

struct Node *primary(struct Token **rest, struct Token *t) {
    struct Token *start;
    struct Node *n;
    struct Type *ty;
    struct VarScope *vs;
    struct Obj *v;
    start = t;
    if (equal(t, '(') && equal(t->next, '{')) {
        // statement expression
        n = new_node(ND_STMT_EXPR, t);
        n->body = compound_stmt(&t, t->next->next)->body;
        *rest = skip(t, ')');
        return n;
    }
    if (equal(t, '(')) {
        n = expr(&t, t->next);
        *rest = skip(t, ')');
        return n;
    }
    if (is_kw(t, KW_SIZEOF) && equal(t->next, '(') && is_typename(t->next->next)) {
        ty = typename(&t, t->next->next);
        *rest = skip(t, ')');
        return new_ulong(ty->size, start);
    }
    if (is_kw(t, KW_SIZEOF)) {
        n = unary(rest, t->next);
        add_type(n);
        return new_ulong(n->ty->size, t);
    }
    if (is_kw(t, KW_ALIGNOF) && equal(t->next, '(') && is_typename(t->next->next)) {
        ty = typename(&t, t->next->next);
        *rest = skip(t, ')');
        return new_ulong(ty->align, t);
    }
    if (is_kw(t, KW_ALIGNOF)) {
        n = unary(rest, t->next);
        add_type(n);
        return new_ulong(n->ty->align, t);
    }
    if (is_kw(t, KW_GENERIC)) return generic_selection(rest, t->next);
    if (t->kind == TK_IDENT && t->name->kw == 0 &&
        ((t->loc[0] == '_' && t->loc[1] == '_') || (t->loc[0] == 'h' && equal(t->next, '(')))) {
        n = builtin_primary(rest, t);
        if (n) return n;
    }
    if (t->kind == TK_IDENT && t->name->kw == 0) {
        vs = find_var(t);
        *rest = t->next;
        if (vs) {
            if (vs->var) return new_var_node(vs->var, t);
            if (vs->enum_ty) return new_num(vs->enum_val, t);
        }
        if (equal(t->next, '(')) error_at_tok(t, "implicit declaration of function");
        if (is_name(t, "__func__") || is_name(t, "__FUNCTION__")) {
            char *nm;
            nm = g_cur_fn->name->s;
            ty = array_of(ty_char, g_cur_fn->name->len + 1);
            return new_var_node(new_string_literal(nm, g_cur_fn->name->len + 1, ty), t);
        }
        error_at_tok(t, "undefined variable");
    }
    if (t->kind == TK_STR) {
        ty = array_of(ty_char, t->strlen);
        v = new_string_literal(t->str, t->strlen, ty);
        *rest = t->next;
        return new_var_node(v, t);
    }
    if (t->kind == TK_NUM) {
        n = new_num(t->val, t);
        n->fbits = t->fbits;
        n->ty = t->ty;
        *rest = t->next;
        return n;
    }
    error_at_tok(t, "expected an expression");
    return 0;
}

// The __builtin_* and host_* functions, or 0.
struct Node *builtin_primary(struct Token **rest, struct Token *t) {
    struct Token *start;
    struct Node *n;
    struct Type *ty;
    start = t;
    {
        if (is_name(t, "__builtin_va_start")) {
            n = new_node(ND_VA_START, t);
            t = skip(t->next, '(');
            n->lhs = assign(&t, t);
            if (equal(t, ',')) assign(&t, t->next);
            *rest = skip(t, ')');
            return n;
        }
        if (is_name(t, "__builtin_va_end")) {
            t = skip(t->next, '(');
            n = assign(&t, t);
            *rest = skip(t, ')');
            return new_cast(n, ty_void);
        }
        if (is_name(t, "__builtin_va_copy")) {
            struct Node *d;
            t = skip(t->next, '(');
            d = assign(&t, t);
            t = skip(t, ',');
            n = assign(&t, t);
            *rest = skip(t, ')');
            return new_binary(ND_ASSIGN, d, n, start);
        }
        if (is_name(t, "__builtin_va_arg")) {
            t = skip(t->next, '(');
            n = new_node(ND_VA_ARG, start);
            n->lhs = assign(&t, t);
            t = skip(t, ',');
            ty = typename(&t, t);
            *rest = skip(t, ')');
            n->ty = pointer_to(ty);
            return new_unary(ND_DEREF, n, start);
        }
        if (is_name(t, "__builtin_offsetof")) {
            struct Member *m;
            long off;
            t = skip(t->next, '(');
            ty = typename(&t, t);
            t = skip(t, ',');
            off = 0;
            while (1) {
                m = get_struct_member(ty, t->name);
                if (!m) error_at_tok(t, "no such member");
                off = off + m->offset;
                ty = m->ty;
                if (m->name) {
                    t = t->next;
                    if (equal(t, '.')) { t = t->next; continue; }
                    if (equal(t, '[')) {
                        long ix;
                        ix = const_expr(&t, t->next);
                        t = skip(t, ']');
                        off = off + ix * ty->base->size;
                        ty = ty->base;
                        if (equal(t, '.')) { t = t->next; continue; }
                    }
                    break;
                }
            }
            *rest = skip(t, ')');
            return new_ulong(off, start);
        }
        if (is_name(t, "__builtin_expect")) {
            t = skip(t->next, '(');
            n = assign(&t, t);
            t = skip(t, ',');
            assign(&t, t);
            *rest = skip(t, ')');
            return n;
        }
        if (is_name(t, "__builtin_sqrt")) { n = builtin_call(rest, t, BI_SQRT, 1); n->ty = ty_double; n->args = new_cast(n->args, ty_double); return n; }
        if (is_name(t, "__builtin_sqrtf")) { n = builtin_call(rest, t, BI_SQRTF, 1); n->ty = ty_float; n->args = new_cast(n->args, ty_float); return n; }
        if (is_name(t, "__builtin_fabs")) { n = builtin_call(rest, t, BI_FABS, 1); n->ty = ty_double; n->args = new_cast(n->args, ty_double); return n; }
        if (is_name(t, "__builtin_ctzll") || is_name(t, "__builtin_ctzl")) { n = builtin_call(rest, t, BI_CTZLL, 1); n->ty = ty_int; n->args = new_cast(n->args, ty_ulong); return n; }
        if (is_name(t, "__builtin_clzll") || is_name(t, "__builtin_clzl")) { n = builtin_call(rest, t, BI_CLZLL, 1); n->ty = ty_int; n->args = new_cast(n->args, ty_ulong); return n; }
        if (is_name(t, "__builtin_popcountll")) { n = builtin_call(rest, t, BI_POPCOUNTLL, 1); n->ty = ty_int; n->args = new_cast(n->args, ty_ulong); return n; }
        if (is_name(t, "__builtin_unreachable")) { n = builtin_call(rest, t, BI_UNREACHABLE, 0); n->ty = ty_void; return n; }
        if (is_name(t, "__builtin_trap")) { n = builtin_call(rest, t, BI_TRAP, 0); n->ty = ty_void; return n; }
        // host_exit(code) .. host_alloc(n): see cc1_defs.c
        {
            char *hn[6];
            long hi;
            hn[0] = "host_exit"; hn[1] = "host_read"; hn[2] = "host_write";
            hn[3] = "host_open"; hn[4] = "host_close"; hn[5] = "host_alloc";
            hi = 0;
            while (hi < 6) {
                if (is_name(t, hn[hi])) {
                    struct Node *a;
                    n = builtin_call(rest, t, BI_HOST + hi, -1);
                    if (n->nargs > 3) error_at_tok(t, "too many arguments to a host function");
                    a = n->args;
                    while (a) {
                        if (!is_integer(a->ty) && a->ty->kind != TY_PTR && a->ty->kind != TY_ARRAY)
                            error_at_tok(t, "host function arguments must be integers or pointers");
                        a = a->next;
                    }
                    n->ty = ty_long;
                    if (hi == 5) n->ty = pointer_to(ty_char);
                    return n;
                }
                hi++;
            }
        }
    }
    return 0;
}

// ---------------------------------------------- top level

void resolve_goto_labels() {
    struct Node *g;
    struct Node *l;
    g = g_gotos;
    while (g) {
        l = g_labels;
        while (l) {
            if (l->label == g->label) { g->label_id = l->label_id; break; }
            l = l->els;
        }
        if (!g->label_id) error_at_tok(g->tok, "use of undeclared label");
        g = g->els;
    }
    g_gotos = 0;
    g_labels = 0;
}

struct Obj *find_func(struct Name *name) {
    struct VarScope *vs;
    vs = name->vs;
    while (vs && vs->depth > 0) vs = vs->next;
    if (vs && vs->var && vs->var->is_function) return vs->var;
    return 0;
}

struct Token *function(struct Token *t, struct Type *basety, struct VarAttr *attr) {
    struct Type *ty;
    struct Obj *fn;
    struct Type *pt;
    struct Obj *p;
    struct Obj head;
    struct Obj *cur;
    long mark;
    ty = declarator(&t, t, basety);
    if (!ty->name) error_at_tok(t, "function name omitted");
    fn = find_func(ty->name->name);
    if (fn) {
        if (!fn->is_function) error_at_tok(t, "redeclared as a different kind of symbol");
        if (fn->is_definition && equal(t, '{')) {
            if (!fn->is_weak || attr->is_weak) error_at_tok(t, "redefinition of a function");
            fn->is_weak = 0;
        }
        if (attr->is_static) fn->is_static = 1;
        if (equal(t, '{') || !fn->ty->has_proto) fn->ty = ty;
    } else {
        fn = new_gvar(ty->name->name, ty);
        fn->is_function = 1;
        fn->is_definition = 0;
        fn->is_static = attr->is_static;
        fn->is_inline = attr->is_inline;
    }
    if (!fn->sym) {
        if (fn->is_static) fn->sym = new_sym(fn->name);
        else fn->sym = global_sym(fn->name);
        fn->sym->is_func = 1;
    }
    if (attr->is_weak) fn->is_weak = 1;
    if (equal(t, ';')) return t->next;
    fn->is_definition = 1;
    fn->is_inline = attr->is_inline;
    if (attr->is_weak || (fn->is_inline && !fn->is_static && !attr->is_extern)) fn->is_weak = 1;
    g_cur_fn = fn;
    g_locals = 0;
    mark = enter_scope();
    // parameters
    head.next = 0;
    cur = &head;
    pt = ty->params;
    while (pt) {
        if (!pt->name) error_at_tok(t, "parameter name omitted");
        p = new_lvar(pt->name->name, pt);
        g_locals = p->next;     // keep parameters out of the locals list
        p->next = 0;
        cur->next = p;
        cur = p;
        pt = pt->next;
    }
    fn->params = head.next;
    t = skip(t, '{');
    // __func__ is handled in primary
    fn->body = compound_stmt(&t, t);
    fn->locals = g_locals;
    leave_scope(mark);
    resolve_goto_labels();
    gen_function(fn);
    g_cur_fn = 0;
    return t;
}

long is_function_decl(struct Token *t) {
    struct Type dummy;
    struct Type *ty;
    if (equal(t, ';')) return 0;
    dummy.kind = TY_INT;
    ty = declarator(&t, t, &dummy);
    return ty->kind == TY_FUNC;
}

struct Token *global_variable(struct Token *t, struct Type *basety, struct VarAttr *attr) {
    long first;
    struct Type *ty;
    struct Obj *v;
    struct VarScope *vs;
    first = 1;
    while (!equal(t, ';')) {
        if (!first) t = skip(t, ',');
        first = 0;
        ty = declarator(&t, t, basety);
        if (!ty->name) error_at_tok(t, "variable name omitted");
        if (ty->kind == TY_FUNC) {
            // a function declaration in a list: int f(), g();
            v = find_func(ty->name->name);
            if (!v) {
                v = new_gvar(ty->name->name, ty);
                v->is_function = 1;
                v->is_definition = 0;
                v->is_static = attr->is_static;
                if (v->is_static) v->sym = new_sym(v->name); else v->sym = global_sym(v->name);
                v->sym->is_func = 1;
            }
            continue;
        }
        // an earlier declaration of the same variable at file scope?
        v = 0;
        vs = ty->name->name->vs;
        while (vs && vs->depth > 0) vs = vs->next;
        if (vs && vs->var && !vs->var->is_function && !vs->var->is_local) v = vs->var;
        if (v) {
            if (attr->is_static) v->is_static = 1;
            if (ty->kind == TY_ARRAY && ty->array_len >= 0) v->ty = ty;
        } else {
            v = new_gvar(ty->name->name, ty);
            v->is_static = attr->is_static;
            v->is_definition = !attr->is_extern;
            if (v->is_static) v->sym = new_sym(v->name); else v->sym = global_sym(v->name);
        }
        if (attr->align) v->ty = copy_type(v->ty);
        if (attr->align) v->ty->align = attr->align;
        if (equal(t, '=')) {
            gvar_initializer(&t, t->next, v);
            v->is_definition = 1;
            v->is_tentative = 0;
        } else if (!attr->is_extern) {
            v->is_definition = 1;
            if (!v->init_data) v->is_tentative = 1;
        }
    }
    return t->next;
}

void emit_globals();

// Parse (and compile) one preprocessed translation unit.
void parse_tu(struct Token *t) {
    struct VarAttr attr;
    struct Type *bt;
    long mark;
    g_globals = 0;
    g_depth = 0;
    mark = g_nbind;
    while (t->kind != TK_EOF) {
        if (equal(t, ';')) { t = t->next; continue; }
        if (is_kw(t, KW_STATIC_ASSERT)) { t = skip(skip_to_semicolon(t), ';'); continue; }
        if (is_kw(t, KW_ASM)) { t = skip(skip_attributes(t, 0), ';'); continue; }
        attr.is_typedef = 0; attr.is_static = 0; attr.is_extern = 0; attr.is_inline = 0; attr.align = 0; attr.is_weak = 0;
        bt = declspec(&t, t, &attr);
        if (attr.is_typedef) { parse_typedef(&t, t, bt); continue; }
        if (is_function_decl(t)) { t = function(t, bt, &attr); continue; }
        t = global_variable(t, bt, &attr);
    }
    emit_globals();
    // forget all file scope bindings
    while (g_nbind > mark) {
        g_nbind--;
        if (g_bind_tag[g_nbind]) g_bind_name[g_nbind]->ts = g_bind_name[g_nbind]->ts->next;
        else g_bind_name[g_nbind]->vs = g_bind_name[g_nbind]->vs->next;
    }
}

void parse_init() {
    g_bind_name = (struct Name **)rt_alloc(8 * 1048576);
    g_bind_tag = (long *)rt_alloc(8 * 1048576);
    intern0("void")->kw = KW_VOID;
    intern0("_Bool")->kw = KW_BOOL;
    intern0("bool")->kw = KW_BOOL;
    intern0("char")->kw = KW_CHAR;
    intern0("short")->kw = KW_SHORT;
    intern0("int")->kw = KW_INT;
    intern0("long")->kw = KW_LONG;
    intern0("float")->kw = KW_FLOAT;
    intern0("double")->kw = KW_DOUBLE;
    intern0("signed")->kw = KW_SIGNED;
    intern0("__signed__")->kw = KW_SIGNED;
    intern0("unsigned")->kw = KW_UNSIGNED;
    intern0("struct")->kw = KW_STRUCT;
    intern0("union")->kw = KW_UNION;
    intern0("enum")->kw = KW_ENUM;
    intern0("typedef")->kw = KW_TYPEDEF;
    intern0("static")->kw = KW_STATIC;
    intern0("extern")->kw = KW_EXTERN;
    intern0("inline")->kw = KW_INLINE;
    intern0("__inline")->kw = KW_INLINE;
    intern0("__inline__")->kw = KW_INLINE;
    intern0("const")->kw = KW_CONST;
    intern0("__const")->kw = KW_CONST;
    intern0("__const__")->kw = KW_CONST;
    intern0("volatile")->kw = KW_VOLATILE;
    intern0("__volatile")->kw = KW_VOLATILE;
    intern0("__volatile__")->kw = KW_VOLATILE;
    intern0("restrict")->kw = KW_RESTRICT;
    intern0("__restrict")->kw = KW_RESTRICT;
    intern0("__restrict__")->kw = KW_RESTRICT;
    intern0("register")->kw = KW_REGISTER;
    intern0("auto")->kw = KW_AUTO;
    intern0("_Noreturn")->kw = KW_NORETURN;
    intern0("_Alignas")->kw = KW_ALIGNAS;
    intern0("_Alignof")->kw = KW_ALIGNOF;
    intern0("__alignof__")->kw = KW_ALIGNOF;
    intern0("sizeof")->kw = KW_SIZEOF;
    intern0("if")->kw = KW_IF;
    intern0("else")->kw = KW_ELSE;
    intern0("while")->kw = KW_WHILE;
    intern0("do")->kw = KW_DO;
    intern0("for")->kw = KW_FOR;
    intern0("return")->kw = KW_RETURN;
    intern0("break")->kw = KW_BREAK;
    intern0("continue")->kw = KW_CONTINUE;
    intern0("switch")->kw = KW_SWITCH;
    intern0("case")->kw = KW_CASE;
    intern0("default")->kw = KW_DEFAULT;
    intern0("goto")->kw = KW_GOTO;
    intern0("__attribute__")->kw = KW_ATTRIBUTE;
    intern0("__attribute")->kw = KW_ATTRIBUTE;
    intern0("__declspec")->kw = KW_ATTRIBUTE;
    intern0("_Generic")->kw = KW_GENERIC;
    intern0("_Static_assert")->kw = KW_STATIC_ASSERT;
    intern0("static_assert")->kw = KW_STATIC_ASSERT;
    intern0("_Thread_local")->kw = KW_THREAD_LOCAL;
    intern0("__thread")->kw = KW_THREAD_LOCAL;
    intern0("__extension__")->kw = KW_EXTENSION;
    intern0("asm")->kw = KW_ASM;
    intern0("__asm__")->kw = KW_ASM;
    intern0("__asm")->kw = KW_ASM;
    intern0("typeof")->kw = KW_TYPEOF;
    intern0("__typeof__")->kw = KW_TYPEOF;
    intern0("__typeof")->kw = KW_TYPEOF;
    push_var_scope(intern0("__builtin_va_list"))->type_def = pointer_to(ty_char);
}
