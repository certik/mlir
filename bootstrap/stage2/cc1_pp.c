// ------------------------------------------------------------ preprocessor

struct Name *pp_include;
struct Name *pp_include_next;
struct Name *pp_define;
struct Name *pp_undef;
struct Name *pp_if;
struct Name *pp_ifdef;
struct Name *pp_ifndef;
struct Name *pp_elif;
struct Name *pp_else;
struct Name *pp_endif;
struct Name *pp_line;
struct Name *pp_pragma;
struct Name *pp_error;
struct Name *pp_warning;
struct Name *pp_defined;
struct Name *pp_once;
struct Name *pp_va_args;
struct Name *pp_va_opt;
struct Name *pp_has_include;
struct Name *pp_has_attribute;
struct Name *pp_has_builtin;

struct Macro *g_tu_macros;     // macros defined in this translation unit
char **g_once_files;           // #pragma once files of this translation unit
long g_nonce;
long g_counter;

struct CondIncl {
    struct CondIncl *next;
    long ctx;                  // 0 then, 1 elif, 2 else
    struct Token *tok;
    long included;
};
struct CondIncl *g_cond;

struct Token *copy_token(struct Token *t) {
    struct Token *c;
    c = (struct Token *)rt_alloc(sizeof(struct Token));
    memcpy0((char *)c, (char *)t, sizeof(struct Token));
    c->next = 0;
    return c;
}

struct Token *new_eof(struct Token *t) {
    struct Token *c;
    c = copy_token(t);
    c->kind = TK_EOF;
    c->len = 0;
    return c;
}

struct Hideset *new_hideset(struct Name *n) {
    struct Hideset *h;
    h = (struct Hideset *)rt_alloc(sizeof(struct Hideset));
    h->name = n;
    return h;
}

struct Hideset *hideset_union(struct Hideset *a, struct Hideset *b) {
    struct Hideset head;
    struct Hideset *cur;
    cur = &head;
    head.next = 0;
    while (a) {
        cur->next = new_hideset(a->name);
        cur = cur->next;
        a = a->next;
    }
    cur->next = b;
    return head.next;
}

long hideset_contains(struct Hideset *h, struct Name *n) {
    while (h) {
        if (h->name == n) return 1;
        h = h->next;
    }
    return 0;
}

struct Hideset *hideset_intersection(struct Hideset *a, struct Hideset *b) {
    struct Hideset head;
    struct Hideset *cur;
    cur = &head;
    head.next = 0;
    while (a) {
        if (hideset_contains(b, a->name)) {
            cur->next = new_hideset(a->name);
            cur = cur->next;
        }
        a = a->next;
    }
    return head.next;
}

struct Token *add_hideset(struct Token *t, struct Hideset *hs) {
    struct Token head;
    struct Token *cur;
    cur = &head;
    head.next = 0;
    while (t) {
        cur->next = copy_token(t);
        cur = cur->next;
        cur->hs = hideset_union(cur->hs, hs);
        t = t->next;
    }
    return head.next;
}

// Copy all tokens of a until EOF, then b.
struct Token *append(struct Token *a, struct Token *b) {
    struct Token head;
    struct Token *cur;
    if (a->kind == TK_EOF) return b;
    cur = &head;
    head.next = 0;
    while (a->kind != TK_EOF) {
        cur->next = copy_token(a);
        cur = cur->next;
        a = a->next;
    }
    cur->next = b;
    return head.next;
}

struct Token *skip_line(struct Token *t) {
    while (!t->at_bol) t = t->next;
    return t;
}

// The tokens up to the end of the line, terminated by an EOF token.
struct Token *copy_line(struct Token **rest, struct Token *t) {
    struct Token head;
    struct Token *cur;
    cur = &head;
    head.next = 0;
    while (!t->at_bol) {
        cur->next = copy_token(t);
        cur = cur->next;
        t = t->next;
    }
    cur->next = new_eof(t);
    *rest = t;
    return head.next;
}

struct Token *new_num_token(long val, struct Token *tmpl) {
    struct Token *t;
    char *buf;
    long n;
    long i;
    long v;
    char tmp[24];
    t = copy_token(tmpl);
    t->kind = TK_PPNUM;
    v = val;
    n = 0;
    if (v == 0) { tmp[0] = '0'; n = 1; }
    while (v > 0) { tmp[n] = '0' + v % 10; v = v / 10; n++; }
    buf = rt_alloc(n + 1);
    i = 0;
    while (i < n) { buf[i] = tmp[n - 1 - i]; i++; }
    t->loc = buf;
    t->len = n;
    return t;
}

// The source text of tokens [t, end) with single spaces where there were spaces.
char *join_tokens(struct Token *t, struct Token *end) {
    struct Token *s;
    long n;
    char *buf;
    long pos;
    n = 1;
    s = t;
    while (s != end && s->kind != TK_EOF) {
        if (s != t && s->has_space) n++;
        n = n + s->len;
        s = s->next;
    }
    buf = rt_alloc(n);
    pos = 0;
    s = t;
    while (s != end && s->kind != TK_EOF) {
        if (s != t && s->has_space) { buf[pos] = ' '; pos++; }
        memcpy0(buf + pos, s->loc, s->len);
        pos = pos + s->len;
        s = s->next;
    }
    buf[pos] = 0;
    return buf;
}

struct Token *new_str_token(char *s, struct Token *tmpl) {
    // build the literal "s" with escapes and tokenize it
    long n;
    long i;
    long j;
    char *buf;
    struct File *f;
    n = cstrlen(s);
    buf = rt_alloc(2 * n + 4);
    j = 0;
    buf[j] = '"'; j++;
    i = 0;
    while (i < n) {
        if (s[i] == '\\' || s[i] == '"') { buf[j] = '\\'; j++; }
        buf[j] = s[i];
        j++;
        i++;
    }
    buf[j] = '"'; j++;
    buf[j] = 0;
    f = new_file(tmpl->file->name, buf, j);
    return tokenize(f);
}

struct Token *stringize(struct Token *hash, struct Token *arg) {
    struct Token *t;
    t = new_str_token(join_tokens(arg, 0), hash);
    t->file = hash->file;
    t->line = hash->line;
    return t;
}

struct Macro *find_macro(struct Token *t) {
    struct Macro *m;
    if (t->kind != TK_IDENT) return 0;
    m = t->name->macro;
    return m;
}

struct Macro *add_macro(struct Name *name, long objlike, struct Token *body) {
    struct Macro *m;
    m = (struct Macro *)rt_alloc(sizeof(struct Macro));
    m->name = name;
    m->objlike = objlike;
    m->body = body;
    name->macro = m;
    m->tu_next = g_tu_macros;
    g_tu_macros = m;
    return m;
}

void read_macro_definition(struct Token **rest, struct Token *t) {
    struct Name *name;
    struct MacroParam head;
    struct MacroParam *cur;
    struct MacroParam *mp;
    struct Name *va_name;
    struct Macro *m;
    if (t->kind != TK_IDENT) error_at_tok(t, "macro name must be an identifier");
    name = t->name;
    t = t->next;
    if (!t->has_space && equal(t, '(')) {
        // function-like
        head.next = 0;
        cur = &head;
        va_name = 0;
        t = t->next;
        while (!equal(t, ')')) {
            if (cur != &head) t = skip(t, ',');
            if (equal(t, P_ELLIPSIS)) {
                va_name = pp_va_args;
                t = t->next;
                break;
            }
            if (t->kind != TK_IDENT) error_at_tok(t, "expected a parameter name");
            if (equal(t->next, P_ELLIPSIS)) {
                va_name = t->name;
                t = t->next->next;
                break;
            }
            mp = (struct MacroParam *)rt_alloc(sizeof(struct MacroParam));
            mp->name = t->name;
            cur->next = mp;
            cur = mp;
            t = t->next;
        }
        t = skip(t, ')');
        m = add_macro(name, 0, copy_line(rest, t));
        m->params = head.next;
        m->va_name = va_name;
    } else {
        add_macro(name, 1, copy_line(rest, t));
    }
}

struct MacroArg *read_macro_arg_one(struct Token **rest, struct Token *t, long read_rest) {
    struct Token head;
    struct Token *cur;
    long level;
    struct MacroArg *arg;
    head.next = 0;
    cur = &head;
    level = 0;
    while (1) {
        if (level == 0 && equal(t, ')')) break;
        if (level == 0 && !read_rest && equal(t, ',')) break;
        if (t->kind == TK_EOF) error_at_tok(t, "premature end of input in macro arguments");
        if (equal(t, '(')) level++;
        else if (equal(t, ')')) level--;
        cur->next = copy_token(t);
        cur = cur->next;
        t = t->next;
    }
    cur->next = new_eof(t);
    arg = (struct MacroArg *)rt_alloc(sizeof(struct MacroArg));
    arg->tok = head.next;
    *rest = t;
    return arg;
}

struct MacroArg *read_macro_args(struct Token **rest, struct Token *t, struct MacroParam *params, struct Name *va_name) {
    struct Token *start;
    struct MacroArg head;
    struct MacroArg *cur;
    struct MacroParam *pp;
    struct MacroArg *arg;
    start = t;
    t = t->next->next;     // skip the name and '('
    head.next = 0;
    cur = &head;
    pp = params;
    while (pp) {
        if (cur != &head) t = skip(t, ',');
        cur->next = read_macro_arg_one(&t, t, 0);
        cur = cur->next;
        cur->name = pp->name;
        pp = pp->next;
    }
    if (va_name) {
        if (equal(t, ')')) {
            arg = (struct MacroArg *)rt_alloc(sizeof(struct MacroArg));
            arg->tok = new_eof(t);
        } else {
            if (pp != params) t = skip(t, ',');
            arg = read_macro_arg_one(&t, t, 1);
        }
        arg->name = va_name;
        arg->is_va = 1;
        cur->next = arg;
        cur = arg;
    } else if (pp) {
        error_at_tok(start, "too few macro arguments");
    }
    if (!equal(t, ')')) error_at_tok(t, "too many macro arguments");
    *rest = t;
    return head.next;
}

struct MacroArg *find_arg(struct MacroArg *args, struct Token *t) {
    if (t->kind != TK_IDENT) return 0;
    while (args) {
        if (args->name == t->name) return args;
        args = args->next;
    }
    return 0;
}

struct Token *paste(struct Token *a, struct Token *b) {
    char *buf;
    struct Token *t;
    buf = rt_alloc(a->len + b->len + 1);
    memcpy0(buf, a->loc, a->len);
    memcpy0(buf + a->len, b->loc, b->len);
    buf[a->len + b->len] = 0;
    t = tokenize(new_file(a->file->name, buf, a->len + b->len));
    if (t->next->kind != TK_EOF) error_at_tok(a, "pasting does not give a valid token");
    t->file = a->file;
    t->line = a->line;
    t->has_space = a->has_space;
    return t;
}

struct Token *preprocess2(struct Token *t);

long has_varargs(struct MacroArg *args) {
    while (args) {
        if (args->is_va) return args->tok->kind != TK_EOF;
        args = args->next;
    }
    return 0;
}

// Replace the macro parameters in body by their arguments.
struct Token *subst(struct Token *t, struct MacroArg *args) {
    struct Token head;
    struct Token *cur;
    struct MacroArg *arg;
    struct Token *start;
    struct Token *body;
    long level;
    struct Token *e;
    head.next = 0;
    cur = &head;
    while (t->kind != TK_EOF) {
        // GNU ", ## __VA_ARGS__": drop the comma when there are no varargs
        if (equal(t, ',') && equal(t->next, P_HASHHASH)) {
            arg = find_arg(args, t->next->next);
            if (arg && arg->is_va) {
                if (arg->tok->kind != TK_EOF) {
                    cur->next = copy_token(t);
                    cur = cur->next;
                    e = arg->tok;
                    while (e->kind != TK_EOF) { cur->next = copy_token(e); cur = cur->next; e = e->next; }
                }
                t = t->next->next->next;
                continue;
            }
        }
        // "#" followed by a parameter
        if (equal(t, '#')) {
            arg = find_arg(args, t->next);
            if (!arg) error_at_tok(t->next, "'#' is not followed by a macro parameter");
            cur->next = stringize(t, arg->tok);
            cur = cur->next;
            t = t->next->next;
            continue;
        }
        // __VA_OPT__(x)
        if (t->kind == TK_IDENT && t->name == pp_va_opt) {
            start = t;
            t = skip(t->next, '(');
            level = 0;
            body = t;
            while (!(level == 0 && equal(t, ')'))) {
                if (t->kind == TK_EOF) error_at_tok(start, "unterminated __VA_OPT__");
                if (equal(t, '(')) level++;
                if (equal(t, ')')) level--;
                t = t->next;
            }
            if (has_varargs(args)) {
                // substitute the contents (a copy terminated by EOF)
                struct Token h2;
                struct Token *c2;
                struct Token *s;
                h2.next = 0;
                c2 = &h2;
                s = body;
                while (s != t) { c2->next = copy_token(s); c2 = c2->next; s = s->next; }
                c2->next = new_eof(t);
                e = subst(h2.next, args);
                while (e->kind != TK_EOF) { cur->next = e; cur = e; e = e->next; }
            }
            t = t->next;
            continue;
        }
        // x ## y
        if (equal(t, P_HASHHASH)) {
            if (cur == &head) error_at_tok(t, "'##' cannot appear at either end of macro expansion");
            if (t->next->kind == TK_EOF) error_at_tok(t, "'##' cannot appear at either end of macro expansion");
            arg = find_arg(args, t->next);
            if (arg) {
                if (arg->tok->kind != TK_EOF) {
                    memcpy0((char *)cur, (char *)paste(cur, arg->tok), sizeof(struct Token));
                    e = arg->tok->next;
                    while (e->kind != TK_EOF) { cur->next = copy_token(e); cur = cur->next; e = e->next; }
                }
                t = t->next->next;
                continue;
            }
            memcpy0((char *)cur, (char *)paste(cur, t->next), sizeof(struct Token));
            t = t->next->next;
            continue;
        }
        arg = find_arg(args, t);
        if (arg && equal(t->next, P_HASHHASH)) {
            struct Token *rhs;
            rhs = t->next->next;
            if (arg->tok->kind == TK_EOF) {
                struct MacroArg *arg2;
                arg2 = find_arg(args, rhs);
                if (arg2) {
                    e = arg2->tok;
                    while (e->kind != TK_EOF) { cur->next = copy_token(e); cur = cur->next; e = e->next; }
                } else {
                    cur->next = copy_token(rhs);
                    cur = cur->next;
                }
                t = rhs->next;
                continue;
            }
            e = arg->tok;
            while (e->kind != TK_EOF) { cur->next = copy_token(e); cur = cur->next; e = e->next; }
            t = t->next;
            continue;
        }
        if (arg) {
            // a fully macro-expanded argument
            e = preprocess2(append(arg->tok, new_eof(arg->tok)));
            if (e->kind != TK_EOF) e->has_space = t->has_space;
            while (e->kind != TK_EOF) { cur->next = copy_token(e); cur = cur->next; e = e->next; }
            t = t->next;
            continue;
        }
        cur->next = copy_token(t);
        cur = cur->next;
        t = t->next;
    }
    cur->next = t;
    return head.next;
}

long expand_macro(struct Token **rest, struct Token *t) {
    struct Macro *m;
    struct Hideset *hs;
    struct Token *body;
    struct Token *s;
    struct Token *macro_tok;
    struct MacroArg *args;
    struct Token *rparen;
    struct Token *r;
    if (hideset_contains(t->hs, t->name)) return 0;
    m = find_macro(t);
    if (!m) return 0;
    if (m->special) {
        struct Token *o;
        o = t;
        while (o->origin) o = o->origin;
        if (m->special == 1) {
            r = new_str_token(o->file->name, t);
        } else if (m->special == 2) {
            r = new_num_token(o->line, t);
        } else {
            r = new_num_token(g_counter, t);
            g_counter++;
        }
        r->next = t->next;
        r->at_bol = t->at_bol;
        r->has_space = t->has_space;
        r->file = t->file;
        r->line = t->line;
        *rest = r;
        return 1;
    }
    if (m->objlike) {
        hs = hideset_union(t->hs, new_hideset(m->name));
        body = add_hideset(m->body, hs);
        s = body;
        while (s->kind != TK_EOF) { s->origin = t; s = s->next; }
        *rest = append(body, t->next);
        (*rest)->at_bol = t->at_bol;
        (*rest)->has_space = t->has_space;
        return 1;
    }
    if (!equal(t->next, '(')) return 0;
    macro_tok = t;
    args = read_macro_args(&t, t, m->params, m->va_name);
    rparen = t;
    hs = hideset_intersection(macro_tok->hs, rparen->hs);
    hs = hideset_union(hs, new_hideset(m->name));
    body = subst(m->body, args);
    body = add_hideset(body, hs);
    s = body;
    while (s->kind != TK_EOF) { s->origin = macro_tok; s = s->next; }
    *rest = append(body, t->next);
    (*rest)->at_bol = macro_tok->at_bol;
    (*rest)->has_space = macro_tok->has_space;
    return 1;
}

// ------------------------------------------------ #if expressions

struct Token *g_ce;      // cursor
long g_ce_uns;           // unsigned flag of the last result
long g_ce_skip;          // nonzero when parsing an unevaluated short-circuit branch

long ce_cond();

long ce_primary(long *uns) {
    struct Token *t;
    long v;
    t = g_ce;
    *uns = 0;
    if (equal(t, '(')) {
        g_ce = t->next;
        v = ce_cond();
        *uns = g_ce_uns;
        g_ce = skip(g_ce, ')');
        return v;
    }
    if (t->kind == TK_PPNUM) {
        convert_ppnum(t);
        if (t->ty == ty_double || t->ty == ty_float) error_at_tok(t, "floating constant in #if");
        g_ce = t->next;
        *uns = t->ty->is_unsigned;
        return t->val;
    }
    if (t->kind == TK_CHAR || t->kind == TK_NUM) { g_ce = t->next; return t->val; }
    if (t->kind == TK_IDENT) { g_ce = t->next; return 0; }
    error_at_tok(t, "invalid #if expression");
    return 0;
}

long ce_unary(long *uns) {
    struct Token *t;
    long v;
    t = g_ce;
    if (equal(t, '+')) { g_ce = t->next; return ce_unary(uns); }
    if (equal(t, '-')) { g_ce = t->next; v = ce_unary(uns); return -v; }
    if (equal(t, '~')) { g_ce = t->next; v = ce_unary(uns); return ~v; }
    if (equal(t, '!')) { g_ce = t->next; v = ce_unary(uns); *uns = 0; return !v; }
    return ce_primary(uns);
}

long ce_prec(struct Token *t) {
    if (t->kind != TK_PUNCT) return 0;
    if (t->val == P_OROR) return 1;
    if (t->val == P_ANDAND) return 2;
    if (t->val == '|') return 3;
    if (t->val == '^') return 4;
    if (t->val == '&') return 5;
    if (t->val == P_EQ || t->val == P_NE) return 6;
    if (t->val == '<' || t->val == '>' || t->val == P_LE || t->val == P_GE) return 7;
    if (t->val == P_SHL || t->val == P_SHR) return 8;
    if (t->val == '+' || t->val == '-') return 9;
    if (t->val == '*' || t->val == '/' || t->val == '%') return 10;
    return 0;
}

long ce_binary(long minp, long *uns) {
    long a;
    long b;
    long au;
    long bu;
    long op;
    long u;
    a = ce_unary(&au);
    while (ce_prec(g_ce) >= minp && ce_prec(g_ce) > 0) {
        op = g_ce->val;
        g_ce = g_ce->next;
        if (op == P_OROR) {
            if (a) { g_ce_skip++; ce_binary(ce_prec_of(op) + 1, &bu); g_ce_skip--; a = 1; }
            else { b = ce_binary(ce_prec_of(op) + 1, &bu); a = b != 0; }
            au = 0;
            continue;
        }
        if (op == P_ANDAND) {
            if (!a) { g_ce_skip++; ce_binary(ce_prec_of(op) + 1, &bu); g_ce_skip--; a = 0; }
            else { b = ce_binary(ce_prec_of(op) + 1, &bu); a = b != 0; }
            au = 0;
            continue;
        }
        b = ce_binary(ce_prec_of(op) + 1, &bu);
        u = au || bu;
        if (op == '|') a = a | b;
        else if (op == '^') a = a ^ b;
        else if (op == '&') a = a & b;
        else if (op == P_EQ) { a = a == b; u = 0; }
        else if (op == P_NE) { a = a != b; u = 0; }
        else if (op == '<') { if (u) a = ult(a, b); else a = a < b; u = 0; }
        else if (op == '>') { if (u) a = ult(b, a); else a = a > b; u = 0; }
        else if (op == P_LE) { if (u) a = ule(a, b); else a = a <= b; u = 0; }
        else if (op == P_GE) { if (u) a = ule(b, a); else a = a >= b; u = 0; }
        else if (op == P_SHL) { a = a << b; u = au; }
        else if (op == P_SHR) { if (au) a = lsr(a, b); else a = a >> b; u = au; }
        else if (op == '+') a = a + b;
        else if (op == '-') a = a - b;
        else if (op == '*') a = a * b;
        else if (op == '/') {
            if (g_ce_skip) a = 0;
            else { if (b == 0) error_at_tok(g_ce, "division by zero in #if"); if (u) a = udiv(a, b); else a = a / b; }
        } else if (op == '%') {
            if (g_ce_skip) a = 0;
            else { if (b == 0) error_at_tok(g_ce, "division by zero in #if"); if (u) a = umod(a, b); else a = a % b; }
        }
        au = u;
    }
    *uns = au;
    return a;
}

long ce_prec_of(long op) {
    if (op == P_OROR) return 1;
    if (op == P_ANDAND) return 2;
    if (op == '|') return 3;
    if (op == '^') return 4;
    if (op == '&') return 5;
    if (op == P_EQ || op == P_NE) return 6;
    if (op == '<' || op == '>' || op == P_LE || op == P_GE) return 7;
    if (op == P_SHL || op == P_SHR) return 8;
    if (op == '+' || op == '-') return 9;
    return 10;
}

long ce_cond() {
    long c;
    long a;
    long b;
    long u;
    long ua;
    long ub;
    c = ce_binary(1, &u);
    if (!equal(g_ce, '?')) { g_ce_uns = u; return c; }
    g_ce = g_ce->next;
    if (!c) g_ce_skip++;
    a = ce_cond();
    ua = g_ce_uns;
    if (!c) g_ce_skip--;
    g_ce = skip(g_ce, ':');
    if (c) g_ce_skip++;
    b = ce_cond();
    ub = g_ce_uns;
    if (c) g_ce_skip--;
    g_ce_uns = ua || ub;
    if (c) return a;
    return b;
}

// Read and evaluate the constant expression of a #if or #elif line.
long eval_if_line(struct Token **rest, struct Token *t) {
    struct Token *start;
    struct Token *line;
    struct Token head;
    struct Token *cur;
    struct Token *s;
    long v;
    long paren;
    start = t;
    line = copy_line(rest, t);
    // defined(X) and defined X; __has_include etc. are false
    head.next = 0;
    cur = &head;
    s = line;
    while (s->kind != TK_EOF) {
        if (s->kind == TK_IDENT && s->name == pp_defined) {
            struct Token *start2;
            start2 = s;
            s = s->next;
            paren = 0;
            if (equal(s, '(')) { paren = 1; s = s->next; }
            if (s->kind != TK_IDENT) error_at_tok(start2, "macro name must be an identifier");
            v = find_macro(s) != 0;
            s = s->next;
            if (paren) s = skip(s, ')');
            cur->next = new_num_token(v, start2);
            cur = cur->next;
            continue;
        }
        if (s->kind == TK_IDENT && (s->name == pp_has_include || s->name == pp_has_attribute || s->name == pp_has_builtin) && equal(s->next, '(')) {
            struct Token *start3;
            start3 = s;
            s = s->next->next;
            paren = 1;
            while (paren > 0 && s->kind != TK_EOF) {
                if (equal(s, '(')) paren++;
                if (equal(s, ')')) paren--;
                s = s->next;
            }
            cur->next = new_num_token(0, start3);
            cur = cur->next;
            continue;
        }
        cur->next = s;
        cur = s;
        s = s->next;
    }
    cur->next = s;
    line = preprocess2(head.next);
    g_ce = line;
    v = ce_cond();
    if (g_ce->kind != TK_EOF) error_at_tok(g_ce, "extra token in #if");
    return v;
}

struct CondIncl *push_cond(struct Token *t, long included) {
    struct CondIncl *ci;
    ci = (struct CondIncl *)rt_alloc(sizeof(struct CondIncl));
    ci->next = g_cond;
    ci->tok = t;
    ci->included = included;
    g_cond = ci;
    return ci;
}

long is_hash(struct Token *t) { return t->at_bol && equal(t, '#'); }

long dir_is(struct Token *t, struct Name *n) { return t->kind == TK_IDENT && t->name == n; }

// Skip a group until the #elif, #else or #endif that ends it.
struct Token *skip_cond_incl2(struct Token *t) {
    while (t->kind != TK_EOF) {
        if (is_hash(t) && (dir_is(t->next, pp_if) || dir_is(t->next, pp_ifdef) || dir_is(t->next, pp_ifndef))) {
            t = skip_cond_incl2(t->next->next);
            continue;
        }
        if (is_hash(t) && dir_is(t->next, pp_endif)) return t->next->next;
        t = t->next;
    }
    return t;
}

struct Token *skip_cond_incl(struct Token *t) {
    while (t->kind != TK_EOF) {
        if (is_hash(t) && (dir_is(t->next, pp_if) || dir_is(t->next, pp_ifdef) || dir_is(t->next, pp_ifndef))) {
            t = skip_cond_incl2(t->next->next);
            continue;
        }
        if (is_hash(t) && (dir_is(t->next, pp_elif) || dir_is(t->next, pp_else) || dir_is(t->next, pp_endif))) break;
        t = t->next;
    }
    return t;
}

long file_exists(char *path) {
    long fd;
    fd = host_open(path, 0);
    if (fd < 0) return 0;
    host_close(fd);
    return 1;
}

char *join_path(char *dir, char *name) {
    return strcat0(strcat0(dir, "/"), name);
}

char *search_include(char *name, char *curdir, long quoted) {
    long i;
    char *p;
    if (name[0] == '/') return name;
    if (quoted) {
        p = join_path(curdir, name);
        if (file_exists(p)) return p;
    }
    i = 0;
    while (i < g_nincdirs) {
        p = join_path(g_incdirs[i], name);
        if (file_exists(p)) return p;
        i++;
    }
    return 0;
}

long is_once(char *path) {
    long i;
    i = 0;
    while (i < g_nonce) {
        if (streq0(g_once_files[i], path)) return 1;
        i++;
    }
    return 0;
}

struct Token *include_file(struct Token *rest, char *path, struct Token *filename_tok) {
    struct Token *t;
    if (is_once(path)) return rest;
    t = tokenize_file(path);
    if (!t) error_at_tok(filename_tok, "cannot open include file");
    return append(t, rest);
}

// Read the file name of #include (after macro expansion if needed).
char *read_include_filename(struct Token **rest, struct Token *t, long *quoted) {
    struct Token *start;
    struct Token *line;
    if (t->kind == TK_STR) {
        *quoted = 1;
        *rest = skip_line(t->next);
        return strndup0(t->loc + 1, t->len - 2);
    }
    if (equal(t, '<')) {
        start = t;
        while (!equal(t, '>')) {
            if (t->at_bol || t->kind == TK_EOF) error_at_tok(t, "expected '>'");
            t = t->next;
        }
        *quoted = 0;
        *rest = skip_line(t->next);
        return join_tokens(start->next, t);
    }
    if (t->kind == TK_IDENT) {
        line = preprocess2(copy_line(rest, t));
        return read_include_filename(&line, line, quoted);
    }
    error_at_tok(t, "expected a file name");
    return 0;
}

struct Token *preprocess2(struct Token *t) {
    struct Token head;
    struct Token *cur;
    struct Token *start;
    struct Name *d;
    long quoted;
    char *name;
    char *path;
    long v;
    head.next = 0;
    cur = &head;
    while (t->kind != TK_EOF) {
        if (t->kind == TK_IDENT && expand_macro(&t, t)) continue;
        if (!is_hash(t)) {
            cur->next = t;
            cur = t;
            t = t->next;
            continue;
        }
        start = t;
        t = t->next;
        if (t->at_bol) continue;                       // null directive
        if (t->kind == TK_PPNUM) { t = skip_line(t); continue; }   // # 123 "file"
        if (t->kind != TK_IDENT) error_at_tok(t, "invalid preprocessor directive");
        d = t->name;
        if (d == pp_include || d == pp_include_next) {
            name = read_include_filename(&t, t->next, &quoted);
            path = search_include(name, start->file->dir, quoted);
            if (!path) { eputs("cc1: cannot find include file "); eputs(name); eputs("\n"); error_at_tok(start, "#include failed"); }
            t = include_file(t, path, start);
            continue;
        }
        if (d == pp_define) { read_macro_definition(&t, t->next); continue; }
        if (d == pp_undef) {
            t = t->next;
            if (t->kind != TK_IDENT) error_at_tok(t, "macro name must be an identifier");
            if (t->name->macro) t->name->macro = 0;
            t = skip_line(t->next);
            continue;
        }
        if (d == pp_if) {
            v = eval_if_line(&t, t->next);
            push_cond(start, v);
            if (!v) t = skip_cond_incl(t);
            continue;
        }
        if (d == pp_ifdef || d == pp_ifndef) {
            t = t->next;
            if (t->kind != TK_IDENT) error_at_tok(t, "macro name must be an identifier");
            v = find_macro(t) != 0;
            if (d == pp_ifndef) v = !v;
            push_cond(start, v);
            t = skip_line(t->next);
            if (!v) t = skip_cond_incl(t);
            continue;
        }
        if (d == pp_elif) {
            if (!g_cond || g_cond->ctx == 2) error_at_tok(start, "stray #elif");
            g_cond->ctx = 1;
            if (!g_cond->included) {
                v = eval_if_line(&t, t->next);
                if (v) g_cond->included = 1;
                else t = skip_cond_incl(t);
            } else {
                t = skip_cond_incl(t);
            }
            continue;
        }
        if (d == pp_else) {
            if (!g_cond || g_cond->ctx == 2) error_at_tok(start, "stray #else");
            g_cond->ctx = 2;
            t = skip_line(t->next);
            if (g_cond->included) t = skip_cond_incl(t);
            continue;
        }
        if (d == pp_endif) {
            if (!g_cond) error_at_tok(start, "stray #endif");
            g_cond = g_cond->next;
            t = skip_line(t->next);
            continue;
        }
        if (d == pp_line) { t = skip_line(t->next); continue; }
        if (d == pp_pragma) {
            t = t->next;
            if (t->kind == TK_IDENT && t->name == pp_once) {
                if (g_nonce >= 65536) fatal("too many #pragma once files");
                g_once_files[g_nonce] = start->file->name;
                g_nonce++;
            }
            t = skip_line(t);
            continue;
        }
        if (d == pp_error) error_at_tok(t, "#error");
        if (d == pp_warning) { t = skip_line(t->next); continue; }
        error_at_tok(t, "invalid preprocessor directive");
    }
    cur->next = t;
    return head.next;
}

void define_macro(char *name, char *body) {
    struct Token *t;
    t = tokenize(new_file("<built-in>", body, cstrlen(body)));
    add_macro(intern0(name), 1, t);
}

void pp_init() {
    pp_include = intern0("include");
    pp_include_next = intern0("include_next");
    pp_define = intern0("define");
    pp_undef = intern0("undef");
    pp_if = intern0("if");
    pp_ifdef = intern0("ifdef");
    pp_ifndef = intern0("ifndef");
    pp_elif = intern0("elif");
    pp_else = intern0("else");
    pp_endif = intern0("endif");
    pp_line = intern0("line");
    pp_pragma = intern0("pragma");
    pp_error = intern0("error");
    pp_warning = intern0("warning");
    pp_defined = intern0("defined");
    pp_once = intern0("once");
    pp_va_args = intern0("__VA_ARGS__");
    pp_va_opt = intern0("__VA_OPT__");
    pp_has_include = intern0("__has_include");
    pp_has_attribute = intern0("__has_attribute");
    pp_has_builtin = intern0("__has_builtin");
    g_once_files = (char **)rt_alloc(8 * 65536);
}

// Start a new translation unit: forget all macros and #pragma once files.
void pp_reset(char **defs, long ndefs) {
    struct Macro *m;
    long i;
    long j;
    char *d;
    m = g_tu_macros;
    while (m) { m->name->macro = 0; m = m->tu_next; }
    g_tu_macros = 0;
    g_nonce = 0;
    g_cond = 0;
    add_macro(intern0("__FILE__"), 1, 0)->special = 1;
    add_macro(intern0("__LINE__"), 1, 0)->special = 2;
    add_macro(intern0("__COUNTER__"), 1, 0)->special = 3;
    define_macro("__TINYC__", "1");
    define_macro("__STDC__", "1");
    define_macro("__STDC_VERSION__", "201112L");
    define_macro("__STDC_HOSTED__", "1");
    define_macro("__CHAR_BIT__", "8");
    define_macro("__SIZEOF_SHORT__", "2");
    define_macro("__SIZEOF_INT__", "4");
    define_macro("__SIZEOF_LONG_LONG__", "8");
    define_macro("__SIZEOF_FLOAT__", "4");
    define_macro("__SIZEOF_DOUBLE__", "8");
    define_macro("__BYTE_ORDER__", "1234");
    define_macro("__ORDER_LITTLE_ENDIAN__", "1234");
    define_macro("__ORDER_BIG_ENDIAN__", "4321");
    define_macro("__CC1_BOOTSTRAP__", "1");
    i = 0;
    while (i < ndefs) {
        d = defs[i];
        j = 0;
        while (d[j] && d[j] != '=') j++;
        if (d[j] == '=') {
            add_macro(intern(d, j), 1, tokenize(new_file("<command-line>", d + j + 1, cstrlen(d + j + 1))));
        } else {
            add_macro(intern(d, j), 1, tokenize(new_file("<command-line>", "1", 1)));
        }
        i++;
    }
}

// Preprocess a translation unit and prepare the tokens for the parser.
struct Token *preprocess(struct Token *t) {
    struct Token *s;
    struct Token *n;
    char *buf;
    long len;
    t = preprocess2(t);
    if (g_cond) error_at_tok(g_cond->tok, "unterminated conditional directive");
    s = t;
    while (s->kind != TK_EOF) {
        if (s->kind == TK_PPNUM) convert_ppnum(s);
        else if (s->kind == TK_CHAR) { s->kind = TK_NUM; s->ty = ty_int; }
        s = s->next;
    }
    // concatenate adjacent string literals
    s = t;
    while (s->kind != TK_EOF) {
        if (s->kind == TK_STR && s->next->kind == TK_STR) {
            len = s->strlen - 1;
            n = s->next;
            while (n->kind == TK_STR) { len = len + n->strlen - 1; n = n->next; }
            buf = rt_alloc(len + 1);
            len = 0;
            n = s;
            while (n->kind == TK_STR) {
                memcpy0(buf + len, n->str, n->strlen - 1);
                len = len + n->strlen - 1;
                n = n->next;
            }
            buf[len] = 0;
            s->str = buf;
            s->strlen = len + 1;
            s->next = n;
        }
        s = s->next;
    }
    return t;
}
