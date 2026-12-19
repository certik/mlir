// ------------------------------------------------------------ tokenizer

long g_file_count;

char *read_file(char *path, long *size) {
    long fd;
    long cap;
    long n;
    long r;
    char *buf;
    char *nb;
    fd = host_open(path, 0);
    if (fd < 0) return 0;
    cap = 65536;
    buf = rt_alloc(cap + 1);
    n = 0;
    while (1) {
        if (n == cap) {
            nb = rt_alloc(cap * 2 + 1);
            memcpy0(nb, buf, n);
            buf = nb;
            cap = cap * 2;
        }
        r = host_read(fd, buf + n, cap - n);
        if (r < 0) fatal("read error");
        if (r == 0) break;
        n = n + r;
    }
    host_close(fd);
    buf[n] = 0;
    *size = n;
    return buf;
}

struct File *new_file(char *name, char *contents, long size) {
    struct File *f;
    long i;
    long slash;
    f = (struct File *)rt_alloc(sizeof(struct File));
    f->name = name;
    f->contents = contents;
    f->size = size;
    g_file_count++;
    f->id = g_file_count;
    slash = -1;
    i = 0;
    while (name[i]) { if (name[i] == '/') slash = i; i++; }
    if (slash < 0) f->dir = ".";
    else f->dir = strndup0(name, slash);
    return f;
}

struct Token *new_token(long kind, char *loc, long len) {
    struct Token *t;
    t = (struct Token *)rt_alloc(sizeof(struct Token));
    t->kind = kind;
    t->loc = loc;
    t->len = len;
    return t;
}

long is_ident1(long c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$'; }
long is_ident2(long c) { return is_ident1(c) || (c >= '0' && c <= '9'); }
long is_digit(long c) { return c >= '0' && c <= '9'; }
long hexval(long c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Length of the punctuator at p (0 if none); *code receives its code.
long read_punct(char *p, long *code) {
    long c;
    long d;
    long e;
    c = p[0];
    d = p[1];
    e = p[2];
    if (c == '.' && d == '.' && e == '.') { *code = P_ELLIPSIS; return 3; }
    if (c == '<' && d == '<' && e == '=') { *code = P_SHLA; return 3; }
    if (c == '>' && d == '>' && e == '=') { *code = P_SHRA; return 3; }
    if (c == '-' && d == '>') { *code = P_ARROW; return 2; }
    if (c == '+' && d == '+') { *code = P_INC; return 2; }
    if (c == '-' && d == '-') { *code = P_DEC; return 2; }
    if (c == '<' && d == '<') { *code = P_SHL; return 2; }
    if (c == '>' && d == '>') { *code = P_SHR; return 2; }
    if (c == '<' && d == '=') { *code = P_LE; return 2; }
    if (c == '>' && d == '=') { *code = P_GE; return 2; }
    if (c == '=' && d == '=') { *code = P_EQ; return 2; }
    if (c == '!' && d == '=') { *code = P_NE; return 2; }
    if (c == '&' && d == '&') { *code = P_ANDAND; return 2; }
    if (c == '|' && d == '|') { *code = P_OROR; return 2; }
    if (c == '+' && d == '=') { *code = P_ADDA; return 2; }
    if (c == '-' && d == '=') { *code = P_SUBA; return 2; }
    if (c == '*' && d == '=') { *code = P_MULA; return 2; }
    if (c == '/' && d == '=') { *code = P_DIVA; return 2; }
    if (c == '%' && d == '=') { *code = P_MODA; return 2; }
    if (c == '&' && d == '=') { *code = P_ANDA; return 2; }
    if (c == '|' && d == '=') { *code = P_ORA; return 2; }
    if (c == '^' && d == '=') { *code = P_XORA; return 2; }
    if (c == '#' && d == '#') { *code = P_HASHHASH; return 2; }
    if (c == '!' || c == '"' || c == '#' || c == '%' || c == '&' || c == '\'' ||
        c == '(' || c == ')' || c == '*' || c == '+' || c == ',' || c == '-' ||
        c == '.' || c == '/' || c == ':' || c == ';' || c == '<' || c == '=' ||
        c == '>' || c == '?' || c == '@' || c == '[' || c == '\\' || c == ']' ||
        c == '^' || c == '`' || c == '{' || c == '|' || c == '}' || c == '~') {
        *code = c;
        return 1;
    }
    return 0;
}

// Decode one (possibly escaped) character of a literal at *pp.
long read_escaped(char **pp) {
    char *p;
    long c;
    long v;
    long n;
    p = *pp;
    c = *p;
    if (c != '\\') { *pp = p + 1; return c & 255; }
    p++;
    c = *p;
    if (c >= '0' && c <= '7') {
        v = 0;
        n = 0;
        while (n < 3 && *p >= '0' && *p <= '7') { v = v * 8 + *p - '0'; p++; n++; }
        *pp = p;
        return v & 255;
    }
    if (c == 'x') {
        p++;
        v = 0;
        while (hexval(*p) >= 0) { v = v * 16 + hexval(*p); p++; }
        *pp = p;
        return v & 255;
    }
    *pp = p + 1;
    if (c == 'n') return 10;
    if (c == 't') return 9;
    if (c == 'r') return 13;
    if (c == 'a') return 7;
    if (c == 'b') return 8;
    if (c == 'f') return 12;
    if (c == 'v') return 11;
    if (c == 'e') return 27;
    return c & 255;
}

struct Token *tokenize(struct File *f) {
    struct Token head;
    struct Token *cur;
    struct Token *t;
    char *p;
    char *q;
    char *s;
    long line;
    long at_bol;
    long has_space;
    long n;
    long code;
    long c;
    cur = &head;
    head.next = 0;
    p = f->contents;
    line = 1;
    at_bol = 1;
    has_space = 0;
    while (*p) {
        c = *p;
        if (c == '\n') { p++; line++; at_bol = 1; has_space = 0; continue; }
        if (c == ' ' || c == '\t' || c == '\r' || c == 12 || c == 11) { p++; has_space = 1; continue; }
        if (c == '\\' && (p[1] == '\n' || (p[1] == '\r' && p[2] == '\n'))) {
            if (p[1] == '\r') p++;
            p = p + 2;
            line++;
            has_space = 1;
            continue;
        }
        if (c == '/' && p[1] == '/') {
            while (*p && *p != '\n') p++;
            has_space = 1;
            continue;
        }
        if (c == '/' && p[1] == '*') {
            p = p + 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) { if (*p == '\n') line++; p++; }
            if (!*p) fatal("unterminated comment");
            p = p + 2;
            has_space = 1;
            continue;
        }
        q = p;
        if (is_digit(c) || (c == '.' && is_digit(p[1]))) {
            // a preprocessing number
            p++;
            while (1) {
                if ((p[0] == 'e' || p[0] == 'E' || p[0] == 'p' || p[0] == 'P') && (p[1] == '+' || p[1] == '-')) p = p + 2;
                else if (is_ident2(*p) || *p == '.') p++;
                else break;
            }
            t = new_token(TK_PPNUM, q, p - q);
        } else if (c == '"' || (c == 'u' && p[1] == '8' && p[2] == '"')) {
            while (*p != '"') p++;
            p++;
            // decode into a buffer
            n = 0;
            s = p;
            while (*s != '"') {
                if (*s == 0 || *s == '\n') fatal("unterminated string literal");
                if (*s == '\\') s = s + 2; else s++;
                n++;
            }
            t = new_token(TK_STR, q, 0);
            t->str = rt_alloc(n + 1);
            n = 0;
            while (*p != '"') { t->str[n] = read_escaped(&p); n++; }
            t->str[n] = 0;
            t->strlen = n + 1;
            p++;
            t->len = p - q;
        } else if ((c == 'u' || c == 'U' || c == 'L') && p[1] == '"') {
            fatal("wide and UTF-16/32 string literals are not supported");
        } else if (c == '\'' || ((c == 'u' || c == 'U' || c == 'L') && p[1] == '\'')) {
            while (*p != '\'') p++;
            p++;
            c = read_escaped(&p);
            if (c >= 128 && q[0] == '\'') c = c - 256;     // char is signed
            while (*p && *p != '\'') p++;
            if (*p != '\'') fatal("unterminated character literal");
            p++;
            t = new_token(TK_CHAR, q, p - q);
            t->val = c;
        } else if (is_ident1(c)) {
            p++;
            while (is_ident2(*p)) p++;
            t = new_token(TK_IDENT, q, p - q);
            t->name = intern(q, p - q);
        } else {
            n = read_punct(p, &code);
            if (n == 0) { eputs(f->name); eputs(":"); eputn(line); eputs(": "); fatal("invalid character"); }
            p = p + n;
            t = new_token(TK_PUNCT, q, n);
            t->val = code;
        }
        t->file = f;
        t->line = line;
        t->at_bol = at_bol;
        t->has_space = has_space;
        at_bol = 0;
        has_space = 0;
        cur->next = t;
        cur = t;
    }
    t = new_token(TK_EOF, p, 0);
    t->file = f;
    t->line = line;
    t->at_bol = 1;
    cur->next = t;
    return head.next;
}

struct Token *tokenize_file(char *path) {
    char *c;
    long size;
    c = read_file(path, &size);
    if (!c) return 0;
    return tokenize(new_file(path, c, size));
}

long equal(struct Token *t, long code) { return t->kind == TK_PUNCT && t->val == code; }
long is_kw(struct Token *t, long kw) { return t->kind == TK_IDENT && t->name->kw == kw; }
long is_name(struct Token *t, char *s) {
    long n;
    if (t->kind != TK_IDENT) return 0;
    n = cstrlen(s);
    return t->len == n && memeq(t->loc, s, n);
}

struct Token *skip(struct Token *t, long code) {
    if (!equal(t, code)) {
        if (code < 256) {
            char m[16];
            m[0] = '\'';
            m[1] = code;
            m[2] = '\'';
            m[3] = ' ';
            m[4] = 'e'; m[5] = 'x'; m[6] = 'p'; m[7] = 'e'; m[8] = 'c'; m[9] = 't'; m[10] = 'e'; m[11] = 'd';
            m[12] = 0;
            error_at_tok(t, m);
        }
        error_at_tok(t, "unexpected token");
    }
    return t->next;
}

// Convert a preprocessing number into a TK_NUM with a value and a type.
void convert_ppnum(struct Token *t) {
    char *p;
    char *end;
    long base;
    long v;
    long d;
    long l;
    long u;
    long isfloat;
    long i;
    p = t->loc;
    end = p + t->len;
    // floating?
    isfloat = 0;
    if (t->len > 2 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        i = 2;
        while (i < t->len) { if (p[i] == '.' || p[i] == 'p' || p[i] == 'P') isfloat = 1; i++; }
    } else {
        i = 0;
        while (i < t->len) { if (p[i] == '.' || p[i] == 'e' || p[i] == 'E') isfloat = 1; i++; }
    }
    if (isfloat) {
        t->kind = TK_NUM;
        if (end[-1] == 'f' || end[-1] == 'F') {
            t->ty = ty_float;
            t->fbits = parse_fbits(p, t->len - 1, 1);
        } else {
            t->ty = ty_double;
            if (end[-1] == 'l' || end[-1] == 'L') t->fbits = parse_fbits(p, t->len - 1, 0);
            else t->fbits = parse_fbits(p, t->len, 0);
        }
        return;
    }
    base = 10;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) { base = 16; p = p + 2; }
    else if (p[0] == '0' && (p[1] == 'b' || p[1] == 'B')) { base = 2; p = p + 2; }
    else if (p[0] == '0') base = 8;
    v = 0;
    while (p < end) {
        d = hexval(*p);
        if (d < 0 || d >= base) break;
        v = v * base + d;
        p++;
    }
    l = 0;
    u = 0;
    while (p < end) {
        if (*p == 'l' || *p == 'L') l++;
        else if (*p == 'u' || *p == 'U') u = 1;
        else error_at_tok(t, "invalid numeric constant");
        p++;
    }
    t->kind = TK_NUM;
    t->val = v;
    // the type, as in C11 6.4.4.1
    if (base == 10) {
        if (l) {
            if (v < 0 || u) t->ty = ty_ulong;
            else t->ty = ty_long;
        } else if (u) {
            if (v < 0 || v > 4294967295) t->ty = ty_ulong;
            else t->ty = ty_uint;
        } else {
            if (v < 0) t->ty = ty_ulong;
            else if (v > 2147483647) t->ty = ty_long;
            else t->ty = ty_int;
        }
    } else {
        if (l || v < 0 || v > 4294967295) {
            if (v < 0 || u) t->ty = ty_ulong; else t->ty = ty_long;
        } else if (v > 2147483647) {
            if (u) t->ty = ty_uint; else t->ty = ty_uint;
        } else if (u) t->ty = ty_uint;
        else t->ty = ty_int;
    }
}
