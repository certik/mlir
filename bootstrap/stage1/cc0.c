// cc0.c -- compiles C0 to VM text (see VM.md). Written in T (see T.md):
//
//     seed0 stage1/t_cc.c stage1/cc0.c < PROGRAM.c > PROGRAM.vm
//
#include "t.h"

// Helpers for T (no !=, <=, >=, >, !, %, or scaled long[] indexing).
long not(long x) { return x == 0; }
long ne(long a, long b) { return (a == b) == 0; }
long gt(long a, long b) { return b < a; }
long le(long a, long b) { return (b < a) == 0; }
long ge(long a, long b) { return (a < b) == 0; }
long mod(long a, long b) { return a - ((a / b) * b); }
long ldg(long a, long idx) { return ld(a + (8 * idx)); }
void stg(long a, long idx, long v) { st(a + (8 * idx), v); }

long TY_VOID;
long TY_CHAR;
long TY_INT;
long TY_LONG;
long TY_STRUCT0;
long PTR;
long T_EOF;
long T_NUM;
long T_STR;
long T_ID;
long T_EQ;
long T_NE;
long T_LE;
long T_GE;
long T_SHL;
long T_SHR;
long T_ANDAND;
long T_OROR;
long T_INC;
long T_DEC;
long T_ARROW;
long T_ADDA;
long T_SUBA;
long T_MULA;
long T_DIVA;
long T_MODA;
long T_ANDA;
long T_ORA;
long T_XORA;
long T_SHLA;
long T_SHRA;
long T_CHAR;
long T_INT;
long T_LONG;
long T_VOID;
long T_STRUCT;
long T_ENUM;
long T_IF;
long T_ELSE;
long T_WHILE;
long T_DO;
long T_FOR;
long T_RETURN;
long T_BREAK;
long T_CONTINUE;
long T_SIZEOF;
long T_STATIC;
long T_CONST;
long I_NAME;
long I_LEN;
long I_NEXT;
long I_TOK;
long I_KIND;
long I_TYPE;
long I_VAL;
long I_ARR;
long I_DEF;
long I_TAG;
long I_SIZE;
long K_NONE;
long K_ENUM;
long K_GLOBAL;
long K_LOCAL;
long K_FUNC;
long K_HOST;
long S_SIZE;
long S_ALIGN;
long S_MEM;
long S_NFIELDS;
long M_ID;
long M_TYPE;
long M_OFF;
long M_ARR;
long M_NEXT;
long M_NFIELDS;

long src;
long p;
long line;
long tk;
long tkval;
long tkstr;
long tkid;
long htab;
long structs;
long nstructs;
long sc_id;
long sc_kind;
long sc_type;
long sc_val;
long sc_arr;
long nsc;
long params;
long ptypes;
long nlabel;
long frame;
long ret_type;
long brk_label;
long cont_label;
long ety;
long lv;
long obuf;
long olen;
long bol;
long heap;
long heap_left;

long is_enum_tk() { if (tk == T_ID) { return ldg(tkid, I_KIND) == K_ENUM; } return 0; }

void init_enums() {
    TY_VOID = 0;
    TY_CHAR = 1;
    TY_INT = 2;
    TY_LONG = 3;
    TY_STRUCT0 = 4;
    PTR = 256;
    T_EOF = 0;
    T_NUM = 128;
    T_STR = 129;
    T_ID = 130;
    T_EQ = 131;
    T_NE = 132;
    T_LE = 133;
    T_GE = 134;
    T_SHL = 135;
    T_SHR = 136;
    T_ANDAND = 137;
    T_OROR = 138;
    T_INC = 139;
    T_DEC = 140;
    T_ARROW = 141;
    T_ADDA = 142;
    T_SUBA = 143;
    T_MULA = 144;
    T_DIVA = 145;
    T_MODA = 146;
    T_ANDA = 147;
    T_ORA = 148;
    T_XORA = 149;
    T_SHLA = 150;
    T_SHRA = 151;
    T_CHAR = 152;
    T_INT = 153;
    T_LONG = 154;
    T_VOID = 155;
    T_STRUCT = 156;
    T_ENUM = 157;
    T_IF = 158;
    T_ELSE = 159;
    T_WHILE = 160;
    T_DO = 161;
    T_FOR = 162;
    T_RETURN = 163;
    T_BREAK = 164;
    T_CONTINUE = 165;
    T_SIZEOF = 166;
    T_STATIC = 167;
    T_CONST = 168;
    I_NAME = 0;
    I_LEN = 1;
    I_NEXT = 2;
    I_TOK = 3;
    I_KIND = 4;
    I_TYPE = 5;
    I_VAL = 6;
    I_ARR = 7;
    I_DEF = 8;
    I_TAG = 9;
    I_SIZE = 10;
    K_NONE = 0;
    K_ENUM = 1;
    K_GLOBAL = 2;
    K_LOCAL = 3;
    K_FUNC = 4;
    K_HOST = 5;
    S_SIZE = 0;
    S_ALIGN = 1;
    S_MEM = 2;
    S_NFIELDS = 3;
    M_ID = 0;
    M_TYPE = 1;
    M_OFF = 2;
    M_ARR = 3;
    M_NEXT = 4;
    M_NFIELDS = 5;
}

void flush() {
    long n;
    long w;
    n = 0;
    while (n < olen) {
        w = sys(2, 1, obuf + n, olen - n);
        if (le(w, 0)) {
            sys(0, 2, 0, 0);
        }
        n = n + w;
    }
    olen = 0;
}

void out(long c) {
    stb(obuf + olen, c);
    olen = olen + 1;
    bol = c == 10;
    if (olen == 65536) {
        flush();
    }
}

void outs(long s) {
    while (ldb(s)) {
        out(ldb(s));
        s = s + 1;
    }
}

void outn(long n) {
    if (n < 0) {
        out('-');
        n = 0 - n;
    }
    if (ge(n, 10)) {
        outn(n / 10);
    }
    out('0' + mod(n, 10));
}

void error(long msg) {
    flush();
    outs(S("cc0: line "));
    outn(line);
    outs(S(": "));
    outs(msg);
    out(10);
    sys(2, 2, obuf, olen);
    sys(0, 1, 0, 0);
}

long alloc(long n) {
    long m;
    n = ((n + 7) / 8) * 8;
    if (gt(n, heap_left)) {
        heap_left = 67108864;
        if (gt(n, heap_left)) {
            heap_left = n;
        }
        heap = sys(5, heap_left, 0, 0);
        if (not(heap)) {
            error(S("out of memory"));
        }
    }
    m = heap;
    heap = heap + n;
    heap_left = heap_left - n;
    return m;
}

void op(long s) {
    outs(s);
    out(' ');
}

void opn(long s, long n) {
    outs(s);
    out(' ');
    outn(n);
    out(' ');
}

void opl(long s, long l) {
    outs(s);
    outs(S(" @"));
    outn(l);
    out(' ');
}

void label(long l) {
    out(':');
    outn(l);
    out(' ');
}

long newlabel() {
    nlabel = nlabel + 1;
    return nlabel;
}

long memeq(long a, long b, long n) {
    long i;
    i = 0;
    while (i < n) {
        if (ne(ldb(a + i), ldb(b + i))) {
            return 0;
        }
        i = i + 1;
    }
    return 1;
}

long intern(long s, long n) {
    long h;
    long i;
    long id;
    h = 0;
    i = 0;
    while (i < n) {
        h = ((h * 31) + ldb(s + i)) & 8191;
        i = i + 1;
    }
    id = ldg(htab, h);
    while (id) {
        if (ldg(id, I_LEN) == n) {
            if (memeq(ldg(id, I_NAME), s, n)) {
                return id;
            }
        }
        id = ldg(id, I_NEXT);
    }
    id = alloc(8 * I_SIZE);
    stg(id, I_NAME, s);
    stg(id, I_LEN, n);
    stg(id, I_TOK, T_ID);
    stg(id, I_NEXT, ldg(htab, h));
    stg(htab, h, id);
    return id;
}

long strlen0(long s) {
    long n;
    n = 0;
    while (ldb(s + n)) {
        n = n + 1;
    }
    return n;
}

void keyword(long s, long t) {
    stg(intern(s, strlen0(s)), I_TOK, t);
}

void echo(long q) {
    long r;
    r = q;
    while (ldb(r) == ' ') {
        r = r + 1;
    }
    if ((ldb(r) == 10) | (ldb(r) == 0)) {
        return;
    }
    if (not(bol)) {
        out(10);
    }
    outs(S("# "));
    while (ne(ldb(q), 10) & ne(ldb(q), 0)) {
        out(ldb(q));
        q = q + 1;
    }
    out(10);
}

long isdigit0(long c) {
    return ge(c, '0') & le(c, '9');
}

long isletter0(long c) {
    return ((ge(c, 'a') & le(c, 'z')) | (ge(c, 'A') & le(c, 'Z'))) | (c == '_');
}

long litchar() {
    long c;
    c = ldb(p);
    p = p + 1;
    if (ne(c, 92)) {
        return c;
    }
    c = ldb(p);
    p = p + 1;
    if (c == 'n') {
        return 10;
    }
    if (c == 't') {
        return 9;
    }
    if (c == 'r') {
        return 13;
    }
    if (c == '0') {
        return 0;
    }
    return c;
}

void skipspace() {
    long c;
    long more;
    long q;
    more = 1;
    while (more) {
        c = ldb(p);
        if (c == 10) {
            line = line + 1;
            p = p + 1;
            echo(p);
            q = p;
            while ((ldb(q) == ' ') | (ldb(q) == 9)) {
                q = q + 1;
            }
            if (ldb(q) == '#') {
                while (ne(ldb(q), 0) & ne(ldb(q), 10)) {
                    q = q + 1;
                }
                p = q;
            }
        } else if (((c == ' ') | (c == 9)) | (c == 13)) {
            p = p + 1;
        } else if ((c == '/') & (ldb(p + 1) == '/')) {
            while (ne(ldb(p), 0) & ne(ldb(p), 10)) {
                p = p + 1;
            }
        } else if ((c == '/') & (ldb(p + 1) == '*')) {
            p = p + 2;
            while (ne(ldb(p), 0) & not((ldb(p) == '*') & (ldb(p + 1) == '/'))) {
                if (ldb(p) == 10) {
                    line = line + 1;
                }
                p = p + 1;
            }
            if (ldb(p)) {
                p = p + 2;
            }
        } else {
            more = 0;
        }
    }
}

long hexdigit(long c) {
    if (isdigit0(c)) {
        return c - '0';
    }
    if (ge(c, 'a')) {
        if (le(c, 'f')) {
            return (c - 'a') + 10;
        }
    }
    if (ge(c, 'A')) {
        if (le(c, 'F')) {
            return (c - 'A') + 10;
        }
    }
    return 0 - 1;
}

void next() {
    long c;
    long n;
    long q;
    skipspace();
    c = ldb(p);
    if (c == 0) {
        tk = T_EOF;
        return;
    }
    if (isletter0(c)) {
        q = p;
        while (isletter0(ldb(p)) | isdigit0(ldb(p))) {
            p = p + 1;
        }
        tkid = intern(q, p - q);
        tk = ldg(tkid, I_TOK);
        return;
    }
    if (isdigit0(c)) {
        tkval = 0;
        if ((c == '0') & ((ldb(p + 1) == 'x') | (ldb(p + 1) == 'X'))) {
            p = p + 2;
            while (ge(hexdigit(ldb(p)), 0)) {
                tkval = (tkval * 16) + hexdigit(ldb(p));
                p = p + 1;
            }
        } else {
            while (isdigit0(ldb(p))) {
                tkval = ((tkval * 10) + ldb(p)) - '0';
                p = p + 1;
            }
        }
        while ((((ldb(p) == 'L') | (ldb(p) == 'l')) | (ldb(p) == 'U')) | (ldb(p) == 'u')) {
            p = p + 1;
        }
        tk = T_NUM;
        return;
    }
    if (c == 39) {
        p = p + 1;
        tkval = litchar();
        if (ne(ldb(p), 39)) {
            error(S("bad character literal"));
        }
        p = p + 1;
        tk = T_NUM;
        return;
    }
    if (c == '"') {
        n = 0;
        while (ldb(p) == '"') {
            p = p + 1;
            while (ne(ldb(p), '"')) {
                if ((ldb(p) == 0) | (ldb(p) == 10)) {
                    error(S("unterminated string"));
                }
                if (ge(n, 4095)) {
                    error(S("string too long"));
                }
                stb(tkstr + n, litchar());
                n = n + 1;
            }
            p = p + 1;
            skipspace();
        }
        tkval = n;
        tk = T_STR;
        return;
    }
    p = p + 1;
    tk = c;
    n = ldb(p);
    if ((c == '=') & (n == '=')) {
        tk = T_EQ;
    } else if ((c == '!') & (n == '=')) {
        tk = T_NE;
    } else if ((c == '<') & (n == '=')) {
        tk = T_LE;
    } else if ((c == '>') & (n == '=')) {
        tk = T_GE;
    } else if ((c == '<') & (n == '<')) {
        tk = T_SHL;
    } else if ((c == '>') & (n == '>')) {
        tk = T_SHR;
    } else if ((c == '&') & (n == '&')) {
        tk = T_ANDAND;
    } else if ((c == '|') & (n == '|')) {
        tk = T_OROR;
    } else if ((c == '+') & (n == '+')) {
        tk = T_INC;
    } else if ((c == '-') & (n == '-')) {
        tk = T_DEC;
    } else if ((c == '-') & (n == '>')) {
        tk = T_ARROW;
    } else if (n == '=') {
        if (c == '+') {
            tk = T_ADDA;
        } else if (c == '-') {
            tk = T_SUBA;
        } else if (c == '*') {
            tk = T_MULA;
        } else if (c == '/') {
            tk = T_DIVA;
        } else if (c == '%') {
            tk = T_MODA;
        } else if (c == '&') {
            tk = T_ANDA;
        } else if (c == '|') {
            tk = T_ORA;
        } else if (c == '^') {
            tk = T_XORA;
        }
    }
    if (ne(tk, c)) {
        p = p + 1;
    }
    if ((tk == T_SHL) | (tk == T_SHR)) {
        if (ldb(p) == '=') {
            p = p + 1;
            if (tk == T_SHL) {
                tk = T_SHLA;
            } else {
                tk = T_SHRA;
            }
        }
    }
}

void expect(long t, long msg) {
    if (ne(tk, t)) {
        error(msg);
    }
    next();
}

long structdef(long t) {
    return ldg(structs, t - TY_STRUCT0);
}

long tsize(long t) {
    if (ge(t, PTR)) {
        return 8;
    }
    if ((t == TY_CHAR) | (t == TY_VOID)) {
        return 1;
    }
    if ((t == TY_INT) | (t == TY_LONG)) {
        return 8;
    }
    return ldg(structdef(t), S_SIZE);
}

long talign(long t) {
    if (ge(t, PTR) | (t < TY_STRUCT0)) {
        return tsize(t);
    }
    return ldg(structdef(t), S_ALIGN);
}

long roundup(long n, long a) {
    return (((n + a) - 1) / a) * a;
}

long istype() {
    return ((((((tk == T_CHAR) | (tk == T_INT)) | (tk == T_LONG)) | (tk == T_VOID)) | (tk == T_STRUCT)) | (tk == T_STATIC)) | (tk == T_CONST);
}

long constexpr();
long parse_struct();
long basetype() {
    long t;
    while ((tk == T_STATIC) | (tk == T_CONST)) {
        next();
    }
    if (tk == T_STRUCT) {
        return parse_struct();
    }
    if (tk == T_CHAR) {
        t = TY_CHAR;
    } else if ((tk == T_INT) | (tk == T_LONG)) {
        t = TY_LONG;
    } else if (tk == T_VOID) {
        t = TY_VOID;
    } else {
        error(S("type expected"));
    }
    next();
    while (((tk == T_CONST) | (tk == T_INT)) | (tk == T_LONG)) {
        next();
    }
    return t;
}

long ptrs(long t) {
    while (tk == '*') {
        t = t + PTR;
        next();
        while (tk == T_CONST) {
            next();
        }
    }
    return t;
}

long arraylen() {
    long n;
    n = 0;
    if (tk == '[') {
        next();
        n = constexpr();
        expect(']', S("] expected"));
    }
    return n;
}

void members(long s) {
    long t;
    long mt;
    long m;
    long last;
    long sz;
    last = 0;
    while (ne(tk, '}')) {
        t = basetype();
        mt = ptrs(t);
        while (ne(tk, ';')) {
            if (ne(tk, T_ID)) {
                error(S("member name expected"));
            }
            m = alloc(8 * M_NFIELDS);
            stg(m, M_ID, tkid);
            stg(m, M_TYPE, mt);
            next();
            stg(m, M_ARR, arraylen());
            stg(s, S_SIZE, roundup(ldg(s, S_SIZE), talign(mt)));
            stg(m, M_OFF, ldg(s, S_SIZE));
            sz = tsize(mt);
            if (ldg(m, M_ARR)) {
                sz = sz * ldg(m, M_ARR);
            }
            stg(s, S_SIZE, ldg(s, S_SIZE) + sz);
            if (gt(talign(mt), ldg(s, S_ALIGN))) {
                stg(s, S_ALIGN, talign(mt));
            }
            if (last) {
                stg(last, M_NEXT, m);
            } else {
                stg(s, S_MEM, m);
            }
            last = m;
            if (tk == ',') {
                next();
                mt = ptrs(t);
            }
        }
        next();
    }
    next();
    stg(s, S_SIZE, roundup(ldg(s, S_SIZE), ldg(s, S_ALIGN)));
}

long parse_struct() {
    long id;
    long s;
    next();
    if (ne(tk, T_ID)) {
        error(S("struct name expected"));
    }
    id = tkid;
    next();
    if (not(ldg(id, I_TAG))) {
        s = alloc(8 * S_NFIELDS);
        stg(s, S_ALIGN, 1);
        stg(structs, nstructs, s);
        nstructs = nstructs + 1;
        stg(id, I_TAG, nstructs);
    }
    if (tk == '{') {
        next();
        members(ldg(structs, ldg(id, I_TAG) - 1));
    }
    return (TY_STRUCT0 + ldg(id, I_TAG)) - 1;
}

void expr();
void assign();
void rvalue() {
    if (lv) {
        lv = 0;
        if (ge(ety, TY_STRUCT0)) {
            if (ety < PTR) {
                error(S("struct used as a value"));
            }
        }
        if (ety == TY_CHAR) {
            op(S("LC"));
        } else {
            op(S("LI"));
        }
    }
}

void load(long t) {
    if (t == TY_CHAR) {
        op(S("LC"));
    } else {
        op(S("LI"));
    }
}

void store(long t) {
    if (ge(t, TY_STRUCT0)) {
        if (t < PTR) {
            error(S("struct assignment is not supported"));
        }
    }
    if (t == TY_CHAR) {
        op(S("SC"));
    } else {
        op(S("SI"));
    }
}

void scale(long t) {
    if (gt(tsize(t - PTR), 1)) {
        op(S("PSH"));
        opn(S("IMM"), tsize(t - PTR));
        op(S("MUL"));
    }
}

long stepsize(long t) {
    if (ge(t, PTR)) {
        return tsize(t - PTR);
    }
    return 1;
}

void binop(long o, long t, long rt) {
    ety = TY_LONG;
    if ((o == '+') | (o == '-')) {
        if (ge(t, PTR) & ge(rt, PTR)) {
            if (o == '-') {
                op(S("SUB"));
                if (gt(tsize(t - PTR), 1)) {
                    op(S("PSH"));
                    opn(S("IMM"), tsize(t - PTR));
                    op(S("DIV"));
                }
                return;
            }
        }
        if (ge(t, PTR)) {
            scale(t);
            ety = t;
        } else if (ge(rt, PTR)) {
            error(S("integer + pointer is not supported"));
        }
        if (o == '+') {
            op(S("ADD"));
        } else {
            op(S("SUB"));
        }
    } else if (o == '*') {
        op(S("MUL"));
    } else if (o == '/') {
        op(S("DIV"));
    } else if (o == '%') {
        op(S("MOD"));
    } else if (o == '&') {
        op(S("AND"));
    } else if (o == '|') {
        op(S("OR"));
    } else if (o == '^') {
        op(S("XOR"));
    } else if (o == T_SHL) {
        op(S("SHL"));
    } else if (o == T_SHR) {
        op(S("SHR"));
    } else if (o == T_EQ) {
        op(S("EQ"));
    } else if (o == T_NE) {
        op(S("NE"));
    } else if (o == '<') {
        op(S("LT"));
    } else if (o == '>') {
        op(S("GT"));
    } else if (o == T_LE) {
        op(S("LE"));
    } else if (o == T_GE) {
        op(S("GE"));
    } else {
        error(S("bad operator"));
    }
}

void varaddr(long id) {
    if (ldg(id, I_KIND) == K_LOCAL) {
        opn(S("LEA"), ldg(id, I_VAL));
    } else {
        opl(S("IMM"), ldg(id, I_VAL));
    }
    if (ldg(id, I_ARR)) {
        lv = 0;
        ety = ldg(id, I_TYPE) + PTR;
    } else {
        lv = 1;
        ety = ldg(id, I_TYPE);
    }
}

void call(long id) {
    long n;
    n = 0;
    next();
    while (ne(tk, ')')) {
        assign();
        rvalue();
        op(S("PSH"));
        n = n + 1;
        if (tk == ',') {
            next();
        }
    }
    next();
    if (ldg(id, I_KIND) == K_HOST) {
        while (n < 3) {
            op(S("IMM 0 PSH"));
            n = n + 1;
        }
        opn(S("SYS"), ldg(id, I_VAL));
    } else {
        if (ldg(id, I_KIND) == K_NONE) {
            stg(id, I_KIND, K_FUNC);
            stg(id, I_TYPE, TY_LONG);
            stg(id, I_VAL, newlabel());
        }
        if (ne(ldg(id, I_KIND), K_FUNC)) {
            error(S("not a function"));
        }
        opl(S("JSR"), ldg(id, I_VAL));
        if (n) {
            opn(S("ADJ"), 8 * n);
        }
    }
    ety = ldg(id, I_TYPE);
    lv = 0;
}

void string() {
    long l1;
    long l2;
    long i;
    long q;
    l1 = newlabel();
    l2 = newlabel();
    opl(S("JMP"), l2);
    label(l1);
    i = 0;
    q = 0;
    while (i < tkval) {
        if ((ge(ldb(tkstr + i), ' ') & le(ldb(tkstr + i), '~')) & ne(ldb(tkstr + i), '"')) {
            if (not(q)) {
                out('"');
            }
            q = 1;
            out(ldb(tkstr + i));
        } else {
            if (q) {
                out(34);
                out(32);
            }
            q = 0;
            out(39);
            outn(ldb(tkstr + i) & 255);
            out(' ');
        }
        i = i + 1;
    }
    if (q) {
        out(34);
        out(32);
    }
    while (ne(mod(i, 8), 7)) {
        op(S("'0"));
        i = i + 1;
    }
    op(S("'0"));
    label(l2);
    opl(S("IMM"), l1);
    ety = TY_CHAR + PTR;
    lv = 0;
}

void primary() {
    long id;
    if (tk == T_NUM) {
        opn(S("IMM"), tkval);
        ety = TY_LONG;
        lv = 0;
        next();
    } else if (tk == T_STR) {
        string();
        next();
    } else if (tk == T_ID) {
        id = tkid;
        next();
        if (tk == '(') {
            call(id);
        } else if (ldg(id, I_KIND) == K_ENUM) {
            opn(S("IMM"), ldg(id, I_VAL));
            ety = TY_LONG;
            lv = 0;
        } else if ((ldg(id, I_KIND) == K_LOCAL) | (ldg(id, I_KIND) == K_GLOBAL)) {
            varaddr(id);
        } else {
            error(S("undeclared identifier"));
        }
    } else {
        error(S("expression expected"));
    }
}

void member(long t) {
    long m;
    if ((t < TY_STRUCT0) | ge(t, PTR)) {
        error(S("member of a non-struct"));
    }
    next();
    if (ne(tk, T_ID)) {
        error(S("member name expected"));
    }
    m = ldg(structdef(t), S_MEM);
    while (ne(m, 0) & ne(ldg(m, M_ID), tkid)) {
        m = ldg(m, M_NEXT);
    }
    if (not(m)) {
        error(S("no such member"));
    }
    next();
    if (ldg(m, M_OFF)) {
        op(S("PSH"));
        opn(S("IMM"), ldg(m, M_OFF));
        op(S("ADD"));
    }
    if (ldg(m, M_ARR)) {
        ety = ldg(m, M_TYPE) + PTR;
        lv = 0;
    } else {
        ety = ldg(m, M_TYPE);
        lv = 1;
    }
}

void postincdec(long o) {
    long step;
    long t;
    if (not(lv)) {
        error(S("lvalue expected"));
    }
    t = ety;
    step = stepsize(t);
    op(S("PSH"));
    load(t);
    op(S("PSH"));
    opn(S("IMM"), step);
    if (o == T_INC) {
        op(S("ADD"));
    } else {
        op(S("SUB"));
    }
    store(t);
    op(S("PSH"));
    opn(S("IMM"), step);
    if (o == T_INC) {
        op(S("SUB"));
    } else {
        op(S("ADD"));
    }
    if (t == TY_CHAR) {
        op(S("PSH IMM 56 SHL PSH IMM 56 SHR"));
    }
    ety = t;
    lv = 0;
}

void postfix_rest() {
    long t;
    long more;
    more = 1;
    while (more) {
        if (tk == '[') {
            next();
            rvalue();
            t = ety;
            if (t < PTR) {
                error(S("subscript of a non-pointer"));
            }
            op(S("PSH"));
            expr();
            rvalue();
            scale(t);
            op(S("ADD"));
            expect(']', S("] expected"));
            ety = t - PTR;
            lv = 1;
        } else if (tk == '.') {
            if (not(lv)) {
                error(S(". of a non-lvalue"));
            }
            member(ety);
        } else if (tk == T_ARROW) {
            rvalue();
            if (ety < PTR) {
                error(S("-> of a non-pointer"));
            }
            member(ety - PTR);
        } else if ((tk == T_INC) | (tk == T_DEC)) {
            postincdec(tk);
            next();
        } else {
            more = 0;
        }
    }
}

void unary() {
    long t;
    long o;
    if (tk == '-') {
        next();
        op(S("IMM 0 PSH"));
        unary();
        rvalue();
        op(S("SUB"));
        ety = TY_LONG;
    } else if (tk == '!') {
        next();
        unary();
        rvalue();
        op(S("PSH IMM 0 EQ"));
        ety = TY_LONG;
    } else if (tk == '~') {
        next();
        unary();
        rvalue();
        op(S("PSH IMM -1 XOR"));
        ety = TY_LONG;
    } else if (tk == '+') {
        next();
        unary();
        rvalue();
    } else if (tk == '*') {
        next();
        unary();
        rvalue();
        if (ety < PTR) {
            error(S("* of a non-pointer"));
        }
        ety = ety - PTR;
        lv = 1;
    } else if (tk == '&') {
        next();
        unary();
        if (not(lv)) {
            error(S("& of a non-lvalue"));
        }
        lv = 0;
        ety = ety + PTR;
    } else if ((tk == T_INC) | (tk == T_DEC)) {
        o = tk;
        next();
        unary();
        if (not(lv)) {
            error(S("lvalue expected"));
        }
        t = ety;
        op(S("PSH"));
        load(t);
        op(S("PSH"));
        opn(S("IMM"), stepsize(t));
        if (o == T_INC) {
            op(S("ADD"));
        } else {
            op(S("SUB"));
        }
        store(t);
        ety = t;
        lv = 0;
    } else if (tk == T_SIZEOF) {
        next();
        expect('(', S("( expected"));
        t = ptrs(basetype());
        expect(')', S(") expected"));
        opn(S("IMM"), tsize(t));
        ety = TY_LONG;
        lv = 0;
    } else if (tk == '(') {
        next();
        if (istype()) {
            t = ptrs(basetype());
            expect(')', S(") expected"));
            unary();
            rvalue();
            if (t == TY_CHAR) {
                op(S("PSH IMM 56 SHL PSH IMM 56 SHR"));
            }
            ety = t;
        } else {
            expr();
            expect(')', S(") expected"));
            postfix_rest();
        }
    } else {
        primary();
        postfix_rest();
    }
}

long prec(long t) {
    if (t == T_OROR) {
        return 1;
    }
    if (t == T_ANDAND) {
        return 2;
    }
    if (t == '|') {
        return 3;
    }
    if (t == '^') {
        return 4;
    }
    if (t == '&') {
        return 5;
    }
    if ((t == T_EQ) | (t == T_NE)) {
        return 6;
    }
    if ((((t == '<') | (t == '>')) | (t == T_LE)) | (t == T_GE)) {
        return 7;
    }
    if ((t == T_SHL) | (t == T_SHR)) {
        return 8;
    }
    if ((t == '+') | (t == '-')) {
        return 9;
    }
    if (((t == '*') | (t == '/')) | (t == '%')) {
        return 10;
    }
    return 0;
}

void binary(long minprec) {
    long o;
    long t;
    long l;
    unary();
    while (ge(prec(tk), minprec) & ne(prec(tk), 0)) {
        o = tk;
        next();
        rvalue();
        if ((o == T_ANDAND) | (o == T_OROR)) {
            l = newlabel();
            if (o == T_ANDAND) {
                opl(S("BZ"), l);
            } else {
                opl(S("BNZ"), l);
            }
            binary(prec(o) + 1);
            rvalue();
            label(l);
            op(S("PSH IMM 0 NE"));
            ety = TY_LONG;
        } else {
            t = ety;
            op(S("PSH"));
            binary(prec(o) + 1);
            rvalue();
            binop(o, t, ety);
        }
    }
}

void cond() {
    long l1;
    long l2;
    binary(1);
    if (tk == '?') {
        next();
        rvalue();
        l1 = newlabel();
        l2 = newlabel();
        opl(S("BZ"), l1);
        expr();
        rvalue();
        expect(':', S(": expected"));
        opl(S("JMP"), l2);
        label(l1);
        cond();
        rvalue();
        label(l2);
    }
}

long compound(long t) {
    if (t == T_ADDA) {
        return '+';
    }
    if (t == T_SUBA) {
        return '-';
    }
    if (t == T_MULA) {
        return '*';
    }
    if (t == T_DIVA) {
        return '/';
    }
    if (t == T_MODA) {
        return '%';
    }
    if (t == T_ANDA) {
        return '&';
    }
    if (t == T_ORA) {
        return '|';
    }
    if (t == T_XORA) {
        return '^';
    }
    if (t == T_SHLA) {
        return T_SHL;
    }
    if (t == T_SHRA) {
        return T_SHR;
    }
    return 0;
}

void assign() {
    long o;
    long t;
    cond();
    if (tk == '=') {
        if (not(lv)) {
            error(S("lvalue expected"));
        }
        t = ety;
        next();
        op(S("PSH"));
        assign();
        rvalue();
        store(t);
        ety = t;
        lv = 0;
    } else if (compound(tk)) {
        if (not(lv)) {
            error(S("lvalue expected"));
        }
        o = compound(tk);
        t = ety;
        next();
        op(S("PSH"));
        load(t);
        op(S("PSH"));
        assign();
        rvalue();
        binop(o, t, ety);
        store(t);
        ety = t;
        lv = 0;
    }
}

void expr() {
    assign();
}

void stmt();
void shadow(long id) {
    stg(sc_id, nsc, id);
    stg(sc_kind, nsc, ldg(id, I_KIND));
    stg(sc_type, nsc, ldg(id, I_TYPE));
    stg(sc_val, nsc, ldg(id, I_VAL));
    stg(sc_arr, nsc, ldg(id, I_ARR));
    nsc = nsc + 1;
}

void unscope(long n) {
    long id;
    while (gt(nsc, n)) {
        nsc = nsc - 1;
        id = ldg(sc_id, nsc);
        stg(id, I_KIND, ldg(sc_kind, nsc));
        stg(id, I_TYPE, ldg(sc_type, nsc));
        stg(id, I_VAL, ldg(sc_val, nsc));
        stg(id, I_ARR, ldg(sc_arr, nsc));
    }
}

void localdecl() {
    long bt;
    long t;
    long arr;
    long sz;
    long id;
    bt = basetype();
    while (ne(tk, ';')) {
        t = ptrs(bt);
        if (ne(tk, T_ID)) {
            error(S("variable name expected"));
        }
        id = tkid;
        next();
        arr = arraylen();
        shadow(id);
        sz = tsize(t);
        if (arr) {
            sz = sz * arr;
        }
        frame = roundup(frame + sz, 8);
        stg(id, I_KIND, K_LOCAL);
        stg(id, I_TYPE, t);
        stg(id, I_VAL, 0 - frame);
        stg(id, I_ARR, arr);
        if (tk == '=') {
            next();
            varaddr(id);
            op(S("PSH"));
            assign();
            rvalue();
            store(t);
            lv = 0;
        }
        if (tk == ',') {
            next();
        }
    }
    next();
}

void block() {
    long n;
    n = nsc;
    next();
    while (ne(tk, '}')) {
        if (tk == T_EOF) {
            error(S("} expected"));
        }
        if (istype()) {
            localdecl();
        } else {
            stmt();
        }
    }
    next();
    unscope(n);
}

void condition(long l) {
    expect('(', S("( expected"));
    expr();
    rvalue();
    expect(')', S(") expected"));
    opl(S("BZ"), l);
}

void stmt() {
    long l1;
    long l2;
    long l3;
    long l4;
    long sb;
    long sc;
    sb = brk_label;
    sc = cont_label;
    if (tk == '{') {
        block();
    } else if (tk == T_IF) {
        next();
        l1 = newlabel();
        condition(l1);
        stmt();
        if (tk == T_ELSE) {
            l2 = newlabel();
            opl(S("JMP"), l2);
            label(l1);
            next();
            stmt();
            label(l2);
        } else {
            label(l1);
        }
    } else if (tk == T_WHILE) {
        next();
        cont_label = newlabel();
        brk_label = newlabel();
        label(cont_label);
        condition(brk_label);
        stmt();
        opl(S("JMP"), cont_label);
        label(brk_label);
    } else if (tk == T_DO) {
        next();
        l1 = newlabel();
        cont_label = newlabel();
        brk_label = newlabel();
        label(l1);
        stmt();
        label(cont_label);
        expect(T_WHILE, S("while expected"));
        expect('(', S("( expected"));
        expr();
        rvalue();
        expect(')', S(") expected"));
        opl(S("BNZ"), l1);
        expect(';', S("; expected"));
        label(brk_label);
    } else if (tk == T_FOR) {
        next();
        expect('(', S("( expected"));
        if (ne(tk, ';')) {
            expr();
            rvalue();
        }
        expect(';', S("; expected"));
        l1 = newlabel();
        l2 = newlabel();
        l3 = newlabel();
        l4 = newlabel();
        label(l1);
        if (ne(tk, ';')) {
            expr();
            rvalue();
            opl(S("BZ"), l2);
        }
        expect(';', S("; expected"));
        opl(S("JMP"), l4);
        label(l3);
        if (ne(tk, ')')) {
            expr();
            rvalue();
        }
        expect(')', S(") expected"));
        opl(S("JMP"), l1);
        label(l4);
        brk_label = l2;
        cont_label = l3;
        stmt();
        opl(S("JMP"), l3);
        label(l2);
    } else if (tk == T_RETURN) {
        next();
        if (ne(tk, ';')) {
            expr();
            rvalue();
            if (ret_type == TY_CHAR) {
                op(S("PSH IMM 56 SHL PSH IMM 56 SHR"));
            }
        }
        expect(';', S("; expected"));
        op(S("LEV"));
    } else if (tk == T_BREAK) {
        next();
        if (not(brk_label)) {
            error(S("break outside a loop"));
        }
        opl(S("JMP"), brk_label);
        expect(';', S("; expected"));
    } else if (tk == T_CONTINUE) {
        next();
        if (not(cont_label)) {
            error(S("continue outside a loop"));
        }
        opl(S("JMP"), cont_label);
        expect(';', S("; expected"));
    } else if (tk == ';') {
        next();
    } else {
        expr();
        lv = 0;
        expect(';', S("; expected"));
    }
    brk_label = sb;
    cont_label = sc;
}

long constexpr() {
    long neg;
    long v;
    neg = 0;
    if (tk == '-') {
        neg = 1;
        next();
    }
    v = 0;
    if (tk == T_NUM) {
        v = tkval;
    } else if (is_enum_tk()) {
        v = ldg(tkid, I_VAL);
    } else {
        error(S("constant expected"));
    }
    next();
    if (neg) {
        return 0 - v;
    }
    return v;
}

void enumdecl() {
    long v;
    long id;
    next();
    if (tk == T_ID) {
        next();
    }
    expect('{', S("{ expected"));
    v = 0;
    while (ne(tk, '}')) {
        if (ne(tk, T_ID)) {
            error(S("enum constant expected"));
        }
        id = tkid;
        next();
        if (tk == '=') {
            next();
            v = constexpr();
        }
        stg(id, I_KIND, K_ENUM);
        stg(id, I_VAL, v);
        v = v + 1;
        if (tk == ',') {
            next();
        }
    }
    expect('}', S("} expected"));
    expect(';', S("; expected"));
}

void function(long id, long t) {
    long n;
    long i;
    long q;
    long lb;
    long lf;
    if (ldg(id, I_KIND) == K_NONE) {
        stg(id, I_KIND, K_FUNC);
        stg(id, I_VAL, newlabel());
    }
    if (ne(ldg(id, I_KIND), K_FUNC)) {
        if (ne(ldg(id, I_KIND), K_HOST)) {
            error(S("not a function"));
        }
    }
    stg(id, I_TYPE, t);
    next();
    n = 0;
    while (ne(tk, ')')) {
        if ((tk == T_VOID) & (ldb(p) == ')')) {
            next();
        } else {
            t = ptrs(basetype());
            if (ne(tk, T_ID)) {
                error(S("parameter name expected"));
            }
            if (n == 16) {
                error(S("too many parameters"));
            }
            stg(params, n, tkid);
            stg(ptypes, n, t);
            n = n + 1;
            next();
            if (tk == ',') {
                next();
            }
        }
    }
    next();
    if (tk == ';') {
        next();
        return;
    }
    if (ne(tk, '{')) {
        error(S("{ expected"));
    }
    if ((ldg(id, I_KIND) == K_HOST) | ne(ldg(id, I_DEF), 0)) {
        error(S("function defined twice"));
    }
    stg(id, I_DEF, 1);
    ret_type = ldg(id, I_TYPE);
    frame = 0;
    i = 0;
    while (i < n) {
        q = ldg(params, i);
        shadow(q);
        stg(q, I_KIND, K_LOCAL);
        stg(q, I_TYPE, ldg(ptypes, i));
        stg(q, I_VAL, 16 + (8 * ((n - 1) - i)));
        stg(q, I_ARR, 0);
        i = i + 1;
    }
    lb = newlabel();
    lf = newlabel();
    label(ldg(id, I_VAL));
    opl(S("JMP"), lf);
    label(lb);
    block();
    op(S("LEV"));
    label(lf);
    opn(S("ENT"), frame);
    opl(S("JMP"), lb);
    unscope(0);
}

void global(long id, long t) {
    long sz;
    long arr;
    arr = arraylen();
    if (ldg(id, I_KIND) == K_GLOBAL) {
        return;
    }
    if (ne(ldg(id, I_KIND), K_NONE)) {
        error(S("redefinition"));
    }
    stg(id, I_KIND, K_GLOBAL);
    stg(id, I_TYPE, t);
    stg(id, I_VAL, newlabel());
    stg(id, I_ARR, arr);
    sz = tsize(t);
    if (arr) {
        sz = sz * arr;
    }
    label(ldg(id, I_VAL));
    sz = roundup(sz, 8);
    while (gt(sz, 0)) {
        op(S("0"));
        sz = sz - 8;
    }
}

void toplevel() {
    long bt;
    long t;
    long id;
    long more;
    while (ne(tk, T_EOF)) {
        if (tk == T_ENUM) {
            enumdecl();
        } else {
            bt = basetype();
            more = ne(tk, ';');
            if (not(more)) {
                next();
            }
            while (more) {
                t = ptrs(bt);
                if (ne(tk, T_ID)) {
                    error(S("name expected"));
                }
                id = tkid;
                next();
                if (tk == '(') {
                    function(id, t);
                    more = 0;
                } else {
                    global(id, t);
                    if (tk == ',') {
                        next();
                    } else {
                        expect(';', S("; expected"));
                        more = 0;
                    }
                }
            }
        }
    }
}

void host(long s, long n) {
    long id;
    id = intern(s, strlen0(s));
    stg(id, I_KIND, K_HOST);
    stg(id, I_TYPE, TY_LONG);
    stg(id, I_VAL, n);
}

long start() {
    long n;
    long r;
    long id;
    long i;
    init_enums();
    obuf = alloc(65536 + 8);
    htab = alloc(8192 * 8);
    structs = alloc(4096 * 8);
    sc_id = alloc(65536 * 8);
    sc_kind = alloc(65536 * 8);
    sc_type = alloc(65536 * 8);
    sc_val = alloc(65536 * 8);
    sc_arr = alloc(65536 * 8);
    params = alloc(16 * 8);
    tkstr = alloc(4096 + 8);
    ptypes = alloc(16 * 8);
    src = alloc(16777216 + 8);
    stb(src, 10);
    n = 1;
    r = 1;
    while (gt(r, 0)) {
        r = sys(1, 0, src + n, (16777216 - 1) - n);
        if (r < 0) {
            error(S("read error"));
        }
        n = n + r;
    }
    keyword(S("char"), T_CHAR);
    keyword(S("int"), T_INT);
    keyword(S("long"), T_LONG);
    keyword(S("void"), T_VOID);
    keyword(S("struct"), T_STRUCT);
    keyword(S("enum"), T_ENUM);
    keyword(S("if"), T_IF);
    keyword(S("else"), T_ELSE);
    keyword(S("while"), T_WHILE);
    keyword(S("do"), T_DO);
    keyword(S("for"), T_FOR);
    keyword(S("return"), T_RETURN);
    keyword(S("break"), T_BREAK);
    keyword(S("continue"), T_CONTINUE);
    keyword(S("sizeof"), T_SIZEOF);
    keyword(S("static"), T_STATIC);
    keyword(S("const"), T_CONST);
    host(S("host_exit"), 0);
    host(S("host_read"), 1);
    host(S("host_write"), 2);
    host(S("host_open"), 3);
    host(S("host_close"), 4);
    host(S("host_alloc"), 5);
    id = intern(S("main"), 4);
    stg(id, I_KIND, K_FUNC);
    stg(id, I_VAL, 1);
    nlabel = 1;
    outs(S("# generated by cc0; translate it with vm2arm or vm2x64"));
    out(10);
    op(S("JSR @1 PSH IMM 0 PSH PSH SYS 0"));
    p = src;
    line = 0;
    next();
    toplevel();
    i = 0;
    while (i < 8192) {
        id = ldg(htab, i);
        while (id) {
            if (ldg(id, I_KIND) == K_FUNC) {
                if (not(ldg(id, I_DEF))) {
                    flush();
                    sys(2, 2, S("cc0: undefined function "), 24);
                    sys(2, 2, ldg(id, I_NAME), ldg(id, I_LEN));
                    stb(obuf, 10);
                    sys(2, 2, obuf, 1);
                    sys(0, 1, 0, 0);
                }
            }
            id = ldg(id, I_NEXT);
        }
        i = i + 1;
    }
    out(10);
    flush();
    return 0;
}

