// cc0.c -- a compiler for C0, a small subset of C, written in C0.
//
//     cat rt0.c PROGRAM.c | seed0 cc0 > PROGRAM.hex1
//     seed0 hex1 < PROGRAM.hex1 > PROGRAM            (a flat image for seed0)
//
// C0 is the C subset this file is written in (so cc0 compiles itself):
//   * types: void, char (signed, 1 byte), int (4), long (8), struct S,
//     pointers to any of these, one-dimensional arrays of them;
//   * top level: struct definitions, enum constants, global variables (zero
//     initialized, no initializers), function prototypes and definitions;
//   * statements: { }, local declarations (optionally `= expr`), if/else,
//     while, do/while, for, break, continue, return, expression statements;
//   * expressions: all the C operators except the comma operator, plus casts,
//     sizeof(type), string and character literals;
//   * lines starting with '#' are ignored, `static` and `const` are ignored;
//   * arithmetic is done in 64 bits; there are no unsigned types, no floats,
//     no unions, no function pointers, no struct copies;
//   * the builtin __syscall(n, a, b, c, d, e, f) makes a macOS system call.
// A C0 program has the same meaning when compiled by any C compiler.
//
// The output is hex1 source: one line per machine instruction (hex bytes
// followed by the instruction in assembly as a comment), with the C0 source
// lines interleaved as comments, so the output can be read side by side with
// the input. The generated code is deliberately naive and uniform:
//   x0      the value of the current (sub)expression, or its address
//   x1, x2  scratch registers
//   x29     frame pointer: [x29] = saved x29, x30;  arguments are above,
//           locals below
//   x28     address of the global variables (allocated at start up)
//   stack   intermediate values are pushed 16 bytes at a time
// Calls push all arguments (16 bytes each, left to right), `bl` the function
// and pop the arguments again; the result is returned in x0. A C0 program is
// self contained, so this does not need to follow the platform ABI.

long rt_read(long fd, char *buf, long n);
long rt_write(long fd, char *buf, long n);
long rt_open(char *path, long flags, long mode);
long rt_close(long fd);
void rt_exit(long code);
char *rt_alloc(long n);

enum {
    TY_VOID, TY_CHAR, TY_INT, TY_LONG, TY_STRUCT0, PTR = 256
};

// Tokens: characters stand for themselves, everything else is >= 128.
enum {
    T_EOF = 0, T_NUM = 128, T_STR, T_ID,
    T_EQ, T_NE, T_LE, T_GE, T_SHL, T_SHR, T_ANDAND, T_OROR, T_INC, T_DEC,
    T_ARROW, T_ADDA, T_SUBA, T_MULA, T_DIVA, T_MODA, T_ANDA, T_ORA, T_XORA,
    T_SHLA, T_SHRA,
    T_CHAR, T_INT, T_LONG, T_VOID, T_STRUCT, T_ENUM, T_IF, T_ELSE, T_WHILE,
    T_DO, T_FOR, T_RETURN, T_BREAK, T_CONTINUE, T_SIZEOF, T_STATIC, T_CONST,
    T_SYSCALL
};

// What an identifier currently names.
enum { K_NONE, K_ENUM, K_GLOBAL, K_LOCAL, K_FUNC };

struct Ident {
    char *name;
    long len;
    struct Ident *next;   // hash chain
    long tok;             // T_ID or the keyword token
    long kind;            // K_*
    long type;
    long val;             // enum value, global/local offset, function label
    long arr;             // array length, or 0
    long defined;         // functions: has a body
    long tag;             // struct S: index + 1 of its definition
};

struct Member {
    struct Ident *id;
    long type;
    long off;
    long arr;
    struct Member *next;
};

struct Struct {
    struct Ident *id;
    long size;
    long align;
    struct Member *mem;
};

char *src;              // the whole input, 0 terminated
char *p;                // lexer position
long line;
long tk;                // current token
long tkval;             // T_NUM: its value; T_STR: its length
char *tkstr;            // T_STR: the decoded bytes
struct Ident *tkid;     // T_ID: the identifier

struct Ident **htab;    // identifier hash table, 8192 chains
struct Struct **structs;
long nstructs;

// Block scoping: declarations that shadow something are undone at '}'.
struct Ident **sc_id;
long *sc_kind;
long *sc_type;
long *sc_val;
long *sc_arr;
long nsc;

long nlabel;            // hex1 labels are numbered
long gsize;             // bytes of global variables
long frame;             // bytes of locals of the current function
long ret_label;
long brk_label;
long cont_label;
long ety;               // type of the expression just compiled
long lv;                // 1: x0 holds the address of the expression

char *obuf;
long olen;

// ---------------------------------------------------------------- output

void flush() {
    long n;
    long w;
    n = 0;
    while (n < olen) {
        w = rt_write(1, obuf + n, olen - n);
        if (w <= 0) rt_exit(2);
        n = n + w;
    }
    olen = 0;
}

void putch(long c) {
    obuf[olen] = c;
    olen = olen + 1;
    if (olen == 65536) flush();
}

void puts0(char *s) {
    while (*s) { putch(*s); s = s + 1; }
}

void putnum(long n) {
    if (n < 0) { putch('-'); n = -n; }
    if (n >= 10) putnum(n / 10);
    putch('0' + n % 10);
}

void puthex2(long b) {
    putch("0123456789abcdef"[(b >> 4) & 15]);
    putch("0123456789abcdef"[b & 15]);
}

long strlen0(char *s) {
    long n;
    n = 0;
    while (s[n]) n = n + 1;
    return n;
}

void error(char *msg) {
    flush();
    rt_write(2, "cc0: line ", 10);
    olen = 0;
    putnum(line);
    rt_write(2, obuf, olen);
    rt_write(2, ": ", 2);
    rt_write(2, msg, strlen0(msg));
    rt_write(2, "\n", 1);
    rt_exit(1);
}

// Emit one instruction: its 4 bytes and a comment.
void ins(long w, char *text) {
    puthex2(w & 255);
    putch(' ');
    puthex2((w >> 8) & 255);
    putch(' ');
    puthex2((w >> 16) & 255);
    putch(' ');
    puthex2((w >> 24) & 255);
    puts0("   ; ");
    puts0(text);
}

void insn(long w, char *text) { ins(w, text); putch('\n'); }

// An instruction with a number at the end of its comment.
void insv(long w, char *text, long v, char *tail) {
    ins(w, text);
    putnum(v);
    puts0(tail);
    putch('\n');
}

// A branch to label l: kind 'B', 'C' or 'A' (see hex1).
void insl(long w, char *text, long kind, long l) {
    ins(w, text);
    puts0("L");
    putnum(l);
    puts0("\n>");
    putch(kind);
    putnum(l);
    putch('\n');
}

void label(long l) {
    putch(':');
    putnum(l);
    puts0("   ; L");
    putnum(l);
    puts0(":\n");
}

long newlabel() {
    nlabel = nlabel + 1;
    return nlabel;
}

// The comment of a constant load: "<op> x<r>, #<v><tail>"
void constins(long w, char *op, long r, long v, char *tail) {
    ins(w, op);
    putch('x');
    putnum(r);
    puts0(", #");
    putnum(v);
    puts0(tail);
    putch('\n');
}

// x[r] = v
void ldconst(long r, long v) {
    long k;
    long c;
    if (v >= 0 && v < 65536) {
        constins(0xd2800000 | (v << 5) | r, "mov  ", r, v, "");
        return;
    }
    if (v < 0 && v > -65537) {
        constins(0x92800000 | ((-v - 1) << 5) | r, "mov  ", r, v, "");
        return;
    }
    constins(0xd2800000 | ((v & 65535) << 5) | r, "movz ", r, v & 65535, "");
    k = 1;
    while (k < 4) {
        c = (v >> (16 * k)) & 65535;
        if (c) {
            ins(0xf2800000 | (k << 21) | (c << 5) | r, "movk x");
            putnum(r);
            puts0(", #");
            putnum(c);
            puts0(", lsl #");
            putnum(16 * k);
            putch('\n');
        }
        k = k + 1;
    }
}

void push() { insn(0xf81f0fe0, "str  x0, [sp, #-16]!       push x0"); }
void pop1() { insn(0xf84107e1, "ldr  x1, [sp], #16         pop x1"); }

// ---------------------------------------------------------------- lexer

long hashstr(char *s, long n) {
    long h;
    long i;
    h = 0;
    i = 0;
    while (i < n) { h = (h * 31 + s[i]) & 8191; i = i + 1; }
    return h;
}

long memeq(char *a, char *b, long n) {
    long i;
    i = 0;
    while (i < n) {
        if (a[i] != b[i]) return 0;
        i = i + 1;
    }
    return 1;
}

struct Ident *intern(char *s, long n) {
    long h;
    struct Ident *id;
    h = hashstr(s, n);
    id = htab[h];
    while (id) {
        if (id->len == n && memeq(id->name, s, n)) return id;
        id = id->next;
    }
    id = (struct Ident *)rt_alloc(sizeof(struct Ident));
    id->name = s;
    id->len = n;
    id->tok = T_ID;
    id->next = htab[h];
    htab[h] = id;
    return id;
}

void keyword(char *s, long t) {
    intern(s, strlen0(s))->tok = t;
}

// Write the rest of the source line starting at q as a comment.
void echoline(char *q) {
    putch('#');
    putch(' ');
    while (*q && *q != '\n') { putch(*q); q = q + 1; }
    putch('\n');
}

long isdigit0(long c) { return c >= '0' && c <= '9'; }
long isalpha0(long c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

// One character of a character or string literal, handling escapes.
long litchar() {
    long c;
    c = *p;
    p = p + 1;
    if (c != '\\') return c;
    c = *p;
    p = p + 1;
    if (c == 'n') return 10;
    if (c == 't') return 9;
    if (c == 'r') return 13;
    if (c == '0') return 0;
    return c;
}

void next() {
    long c;
    char *q;
    long n;
    while (1) {
        c = *p;
        if (c == 0) { tk = T_EOF; return; }
        if (c == '\n') {
            line = line + 1;
            p = p + 1;
            echoline(p);
            // a '#' line is ignored
            q = p;
            while (*q == ' ' || *q == '\t') q = q + 1;
            if (*q == '#') { while (*q && *q != '\n') q = q + 1; p = q; }
        } else if (c == ' ' || c == '\t' || c == '\r') {
            p = p + 1;
        } else if (c == '/' && p[1] == '/') {
            while (*p && *p != '\n') p = p + 1;
        } else if (c == '/' && p[1] == '*') {
            p = p + 2;
            while (*p && !(*p == '*' && p[1] == '/')) {
                if (*p == '\n') line = line + 1;
                p = p + 1;
            }
            if (*p) p = p + 2;
        } else {
            break;
        }
    }
    if (isalpha0(c)) {
        q = p;
        while (isalpha0(*p) || isdigit0(*p)) p = p + 1;
        tkid = intern(q, p - q);
        tk = tkid->tok;
        return;
    }
    if (isdigit0(c)) {
        tkval = 0;
        if (c == '0' && (p[1] == 'x' || p[1] == 'X')) {
            p = p + 2;
            while (1) {
                c = *p;
                if (isdigit0(c)) tkval = tkval * 16 + c - '0';
                else if (c >= 'a' && c <= 'f') tkval = tkval * 16 + c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') tkval = tkval * 16 + c - 'A' + 10;
                else break;
                p = p + 1;
            }
        } else {
            while (isdigit0(*p)) { tkval = tkval * 10 + *p - '0'; p = p + 1; }
        }
        while (*p == 'L' || *p == 'l' || *p == 'U' || *p == 'u') p = p + 1;
        tk = T_NUM;
        return;
    }
    if (c == '\'') {
        p = p + 1;
        tkval = litchar();
        if (*p != '\'') error("bad character literal");
        p = p + 1;
        tk = T_NUM;
        return;
    }
    if (c == '"') {
        // adjacent string literals are concatenated
        tkstr = rt_alloc(4096);
        n = 0;
        while (*p == '"') {
            p = p + 1;
            while (*p != '"') {
                if (*p == 0 || *p == '\n') error("unterminated string");
                if (n >= 4095) error("string too long");
                tkstr[n] = litchar();
                n = n + 1;
            }
            p = p + 1;
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
                if (*p == '\n') { line = line + 1; echoline(p + 1); }
                p = p + 1;
            }
        }
        tkval = n;
        tk = T_STR;
        return;
    }
    p = p + 1;
    tk = c;
    n = *p;
    if (c == '=' && n == '=') { p = p + 1; tk = T_EQ; }
    else if (c == '!' && n == '=') { p = p + 1; tk = T_NE; }
    else if (c == '<' && n == '=') { p = p + 1; tk = T_LE; }
    else if (c == '>' && n == '=') { p = p + 1; tk = T_GE; }
    else if (c == '<' && n == '<') { p = p + 1; tk = T_SHL; if (*p == '=') { p = p + 1; tk = T_SHLA; } }
    else if (c == '>' && n == '>') { p = p + 1; tk = T_SHR; if (*p == '=') { p = p + 1; tk = T_SHRA; } }
    else if (c == '&' && n == '&') { p = p + 1; tk = T_ANDAND; }
    else if (c == '|' && n == '|') { p = p + 1; tk = T_OROR; }
    else if (c == '+' && n == '+') { p = p + 1; tk = T_INC; }
    else if (c == '-' && n == '-') { p = p + 1; tk = T_DEC; }
    else if (c == '-' && n == '>') { p = p + 1; tk = T_ARROW; }
    else if (n == '=') {
        if (c == '+') { p = p + 1; tk = T_ADDA; }
        else if (c == '-') { p = p + 1; tk = T_SUBA; }
        else if (c == '*') { p = p + 1; tk = T_MULA; }
        else if (c == '/') { p = p + 1; tk = T_DIVA; }
        else if (c == '%') { p = p + 1; tk = T_MODA; }
        else if (c == '&') { p = p + 1; tk = T_ANDA; }
        else if (c == '|') { p = p + 1; tk = T_ORA; }
        else if (c == '^') { p = p + 1; tk = T_XORA; }
    }
}

void expect(long t, char *msg) {
    if (tk != t) error(msg);
    next();
}

// ---------------------------------------------------------------- types

long tsize(long t) {
    if (t >= PTR) return 8;
    if (t == TY_CHAR || t == TY_VOID) return 1;
    if (t == TY_INT) return 4;
    if (t == TY_LONG) return 8;
    return structs[t - TY_STRUCT0]->size;
}

long talign(long t) {
    if (t >= PTR || t < TY_STRUCT0) return tsize(t);
    return structs[t - TY_STRUCT0]->align;
}

long istype() {
    return tk == T_CHAR || tk == T_INT || tk == T_LONG || tk == T_VOID ||
           tk == T_STRUCT || tk == T_STATIC || tk == T_CONST;
}

long parse_struct();

// type := [static|const]* (char|int|long|void|struct S|struct S {...}) '*'*
long basetype() {
    long t;
    while (tk == T_STATIC || tk == T_CONST) next();
    if (tk == T_CHAR) t = TY_CHAR;
    else if (tk == T_INT) t = TY_INT;
    else if (tk == T_LONG) t = TY_LONG;
    else if (tk == T_VOID) t = TY_VOID;
    else if (tk == T_STRUCT) return parse_struct();
    else error("type expected");
    next();
    while (tk == T_CONST || tk == T_INT || tk == T_LONG) next();   // long int, long long
    return t;
}

long ptrs(long t) {
    while (tk == '*') { t = t + PTR; next(); while (tk == T_CONST) next(); }
    return t;
}

long constexpr();

// struct S, or struct S { members } (just after the keyword struct)
long parse_struct() {
    struct Ident *id;
    struct Struct *s;
    struct Member *m;
    struct Member *last;
    long t;
    long mt;
    next();
    if (tk != T_ID) error("struct name expected");
    id = tkid;
    next();
    if (!id->tag) {
        s = (struct Struct *)rt_alloc(sizeof(struct Struct));
        s->id = id;
        s->align = 1;
        structs[nstructs] = s;
        nstructs = nstructs + 1;
        id->tag = nstructs;
    }
    s = structs[id->tag - 1];
    if (tk == '{') {
        next();
        last = 0;
        while (tk != '}') {
            t = basetype();
            while (1) {
                mt = ptrs(t);
                if (tk != T_ID) error("member name expected");
                m = (struct Member *)rt_alloc(sizeof(struct Member));
                m->id = tkid;
                m->type = mt;
                next();
                if (tk == '[') { next(); m->arr = constexpr(); expect(']', "] expected"); }
                s->size = (s->size + talign(mt) - 1) / talign(mt) * talign(mt);
                m->off = s->size;
                if (m->arr) s->size = s->size + m->arr * tsize(mt);
                else s->size = s->size + tsize(mt);
                if (talign(mt) > s->align) s->align = talign(mt);
                if (last) last->next = m; else s->mem = m;
                last = m;
                if (tk != ',') break;
                next();
            }
            expect(';', "; expected");
        }
        next();
        s->size = (s->size + s->align - 1) / s->align * s->align;
    }
    return TY_STRUCT0 + id->tag - 1;
}

// ---------------------------------------------------------------- expressions

void expr();
void assign();

// Turn an address in x0 into the value stored there.
void rvalue() {
    if (!lv) return;
    lv = 0;
    if (ety >= TY_STRUCT0 && ety < PTR) error("struct used as a value");
    if (ety == TY_CHAR) insn(0x39800000, "ldrsb x0, [x0]");
    else if (ety == TY_INT) insn(0xb9800000, "ldrsw x0, [x0]");
    else insn(0xf9400000, "ldr  x0, [x0]");
}

// *x1 = x0, then x0 = the stored value as read back
void store(long t) {
    if (t >= TY_STRUCT0 && t < PTR) error("struct assignment is not supported");
    if (t == TY_CHAR) { insn(0x39000020, "strb w0, [x1]"); insn(0x93401c00, "sxtb x0, w0"); }
    else if (t == TY_INT) { insn(0xb9000020, "str  w0, [x1]"); insn(0x93407c00, "sxtw x0, w0"); }
    else insn(0xf9000020, "str  x0, [x1]");
}

// The step of ++, --, += and -= for type t.
long stepsize(long t) {
    if (t >= PTR) return tsize(t - PTR);
    return 1;
}

// x0 = x1 op x0. t is the type of the left operand (pointer arithmetic).
void binop(long op, long t, long rt) {
    long sz;
    if (op == '+' || op == '-') {
        if (t >= PTR && rt >= PTR && op == '-') {
            insn(0xcb000020, "sub  x0, x1, x0");
            sz = tsize(t - PTR);
            if (sz > 1) { ldconst(2, sz); insn(0x9ac20c00, "sdiv x0, x0, x2"); }
            ety = TY_LONG;
            return;
        }
        if (t >= PTR) {
            sz = tsize(t - PTR);
            if (sz > 1) { ldconst(2, sz); insn(0x9b027c00, "mul  x0, x0, x2"); }
            ety = t;
        } else if (rt >= PTR && op == '+') {
            sz = tsize(rt - PTR);
            if (sz > 1) { ldconst(2, sz); insn(0x9b027c21, "mul  x1, x1, x2"); }
            ety = rt;
        } else {
            ety = TY_LONG;
        }
        if (op == '+') insn(0x8b000020, "add  x0, x1, x0");
        else insn(0xcb000020, "sub  x0, x1, x0");
        return;
    }
    ety = TY_LONG;
    if (op == '*') insn(0x9b007c20, "mul  x0, x1, x0");
    else if (op == '/') insn(0x9ac00c20, "sdiv x0, x1, x0");
    else if (op == '%') { insn(0x9ac00c22, "sdiv x2, x1, x0"); insn(0x9b008440, "msub x0, x2, x0, x1"); }
    else if (op == '&') insn(0x8a000020, "and  x0, x1, x0");
    else if (op == '|') insn(0xaa000020, "orr  x0, x1, x0");
    else if (op == '^') insn(0xca000020, "eor  x0, x1, x0");
    else if (op == T_SHL) insn(0x9ac02020, "lsl  x0, x1, x0");
    else if (op == T_SHR) insn(0x9ac02820, "asr  x0, x1, x0");
    else {
        insn(0xeb00003f, "cmp  x1, x0");
        if (op == T_EQ) insn(0x9a9f17e0, "cset x0, eq");
        else if (op == T_NE) insn(0x9a9f07e0, "cset x0, ne");
        else if (op == '<') insn(0x9a9fa7e0, "cset x0, lt");
        else if (op == '>') insn(0x9a9fd7e0, "cset x0, gt");
        else if (op == T_LE) insn(0x9a9fc7e0, "cset x0, le");
        else if (op == T_GE) insn(0x9a9fb7e0, "cset x0, ge");
        else error("bad operator");
    }
}

// Load the address (and type) of variable id into x0.
void varaddr(struct Ident *id) {
    long t;
    t = id->type;
    if (id->kind == K_LOCAL) {
        if (id->val < 0 && id->val > -4096) insv(0xd10003a0 | ((-id->val) << 10), "sub  x0, x29, #", -id->val, "");
        else if (id->val >= 0 && id->val < 4096) insv(0x910003a0 | (id->val << 10), "add  x0, x29, #", id->val, "");
        else { ldconst(1, id->val); insn(0x8b0103a0, "add  x0, x29, x1"); }
    } else {
        ldconst(0, id->val);
        insn(0x8b000380, "add  x0, x28, x0           global");
    }
    if (id->arr) { lv = 0; ety = t + PTR; }
    else { lv = 1; ety = t; }
}

void putname(struct Ident *id) {
    long i;
    i = 0;
    while (i < id->len) { putch(id->name[i]); i = i + 1; }
}

void call(struct Ident *id) {
    long n;
    long r;
    n = 0;
    next();
    while (tk != ')') {
        assign();
        rvalue();
        push();
        n = n + 1;
        if (tk != ',') break;
        next();
    }
    expect(')', ") expected");
    if (id->tok == T_SYSCALL) {
        if (n != 7) error("__syscall needs 7 arguments");
        r = 5;
        while (r >= 0) { insv(0xf84107e0 | r, "ldr  x", r, ", [sp], #16"); r = r - 1; }
        insn(0xf84107f0, "ldr  x16, [sp], #16");
        insn(0xd4001001, "svc  #0x80");
        insn(0x54000043, "b.cc .+8");
        insn(0xcb0003e0, "neg  x0, x0                 error: -errno");
        ety = TY_LONG;
        lv = 0;
        return;
    }
    if (id->kind == K_NONE) { id->kind = K_FUNC; id->type = TY_LONG; id->val = newlabel(); }
    if (id->kind != K_FUNC) error("not a function");
    ins(0x94000000, "bl   ");
    putch(' ');
    putname(id);
    puts0("\n>B");
    putnum(id->val);
    putch('\n');
    if (n) insv(0x910003ff | ((16 * n) << 10), "add  sp, sp, #", 16 * n, "");
    ety = id->type;
    lv = 0;
}

void primary() {
    struct Ident *id;
    long l;
    long i;
    if (tk == T_NUM) {
        ldconst(0, tkval);
        ety = TY_LONG;
        lv = 0;
        next();
    } else if (tk == T_STR) {
        l = newlabel();
        i = newlabel();
        insl(0x10000000, "adr  x0, ", 'A', l);
        insl(0x14000000, "b    ", 'B', i);
        label(l);
        puts0("# string\n");
        l = 0;
        while (l <= tkval) {
            if (l == tkval) puthex2(0); else puthex2(tkstr[l] & 255);
            putch(' ');
            l = l + 1;
            if (l % 16 == 0) putch('\n');
        }
        while (l % 4) { puthex2(0); putch(' '); l = l + 1; }
        putch('\n');
        label(i);
        ety = TY_CHAR + PTR;
        lv = 0;
        next();
    } else if (tk == T_ID || tk == T_SYSCALL) {
        id = tkid;
        next();
        if (tk == '(') { call(id); return; }
        if (id->kind == K_ENUM) { ldconst(0, id->val); ety = TY_LONG; lv = 0; return; }
        if (id->kind == K_LOCAL || id->kind == K_GLOBAL) { varaddr(id); return; }
        error("undeclared identifier");
    } else {
        error("expression expected");
    }
}

// Postfix operators: [] . -> ++ -- after a primary expression.
void postfix_rest() {
    long t;
    struct Member *m;
    long step;
    while (1) {
        if (tk == '[') {
            next();
            rvalue();
            t = ety;
            if (t < PTR) error("subscript of a non-pointer");
            push();
            expr();
            rvalue();
            pop1();
            if (tsize(t - PTR) > 1) { ldconst(2, tsize(t - PTR)); insn(0x9b027c00, "mul  x0, x0, x2"); }
            insn(0x8b000020, "add  x0, x1, x0");
            expect(']', "] expected");
            ety = t - PTR;
            lv = 1;
        } else if (tk == '.' || tk == T_ARROW) {
            if (tk == T_ARROW) {
                rvalue();
                if (ety < PTR) error("-> of a non-pointer");
                ety = ety - PTR;
            } else if (!lv) {
                error(". of a non-lvalue");
            }
            if (ety < TY_STRUCT0 || ety >= PTR) error("member of a non-struct");
            next();
            if (tk != T_ID) error("member name expected");
            m = structs[ety - TY_STRUCT0]->mem;
            while (m && m->id != tkid) m = m->next;
            if (!m) error("no such member");
            next();
            if (m->off) insv(0x91000000 | (m->off << 10), "add  x0, x0, #", m->off, "");
            if (m->arr) { ety = m->type + PTR; lv = 0; }
            else { ety = m->type; lv = 1; }
        } else if (tk == T_INC || tk == T_DEC) {
            if (!lv) error("lvalue expected");
            step = stepsize(ety);
            insn(0xaa0003e2, "mov  x2, x0");
            lv = 1;
            if (ety == TY_CHAR) insn(0x39800040, "ldrsb x0, [x2]");
            else if (ety == TY_INT) insn(0xb9800040, "ldrsw x0, [x2]");
            else insn(0xf9400040, "ldr  x0, [x2]");
            if (tk == T_INC) insv(0x91000001 | (step << 10), "add  x1, x0, #", step, "");
            else insv(0xd1000001 | (step << 10), "sub  x1, x0, #", step, "");
            if (ety == TY_CHAR) insn(0x39000041, "strb w1, [x2]");
            else if (ety == TY_INT) insn(0xb9000041, "str  w1, [x2]");
            else insn(0xf9000041, "str  x1, [x2]");
            lv = 0;
            next();
        } else {
            return;
        }
    }
}

void postfix() {
    primary();
    postfix_rest();
}

void unary() {
    long t;
    long op;
    long step;
    if (tk == '-' || tk == '!' || tk == '~' || tk == '+') {
        op = tk;
        next();
        unary();
        rvalue();
        if (op == '-') insn(0xcb0003e0, "neg  x0, x0");
        else if (op == '~') insn(0xaa2003e0, "mvn  x0, x0");
        else if (op == '!') { insn(0xf100001f, "cmp  x0, #0"); insn(0x9a9f17e0, "cset x0, eq"); }
        if (op != '+') ety = TY_LONG;
    } else if (tk == '*') {
        next();
        unary();
        rvalue();
        if (ety < PTR) error("* of a non-pointer");
        ety = ety - PTR;
        lv = 1;
    } else if (tk == '&') {
        next();
        unary();
        if (!lv) error("& of a non-lvalue");
        lv = 0;
        ety = ety + PTR;
    } else if (tk == T_INC || tk == T_DEC) {
        op = tk;
        next();
        unary();
        if (!lv) error("lvalue expected");
        step = stepsize(ety);
        insn(0xaa0003e2, "mov  x2, x0");
        if (ety == TY_CHAR) insn(0x39800040, "ldrsb x0, [x2]");
        else if (ety == TY_INT) insn(0xb9800040, "ldrsw x0, [x2]");
        else insn(0xf9400040, "ldr  x0, [x2]");
        if (op == T_INC) insv(0x91000000 | (step << 10), "add  x0, x0, #", step, "");
        else insv(0xd1000000 | (step << 10), "sub  x0, x0, #", step, "");
        if (ety == TY_CHAR) insn(0x39000040, "strb w0, [x2]");
        else if (ety == TY_INT) insn(0xb9000040, "str  w0, [x2]");
        else insn(0xf9000040, "str  x0, [x2]");
        lv = 0;
    } else if (tk == T_SIZEOF) {
        next();
        expect('(', "( expected");
        t = ptrs(basetype());
        expect(')', ") expected");
        ldconst(0, tsize(t));
        ety = TY_LONG;
        lv = 0;
    } else if (tk == '(') {
        // a cast, or a parenthesized expression
        next();
        if (istype()) {
            t = ptrs(basetype());
            expect(')', ") expected");
            unary();
            rvalue();
            if (t == TY_CHAR) insn(0x93401c00, "sxtb x0, w0");
            else if (t == TY_INT) insn(0x93407c00, "sxtw x0, w0");
            ety = t;
        } else {
            expr();
            expect(')', ") expected");
            postfix_rest();
        }
    } else {
        postfix();
    }
}

// Operator precedence: higher binds tighter, 0 means not a binary operator.
long prec(long t) {
    if (t == T_OROR) return 1;
    if (t == T_ANDAND) return 2;
    if (t == '|') return 3;
    if (t == '^') return 4;
    if (t == '&') return 5;
    if (t == T_EQ || t == T_NE) return 6;
    if (t == '<' || t == '>' || t == T_LE || t == T_GE) return 7;
    if (t == T_SHL || t == T_SHR) return 8;
    if (t == '+' || t == '-') return 9;
    if (t == '*' || t == '/' || t == '%') return 10;
    return 0;
}

void binary(long minprec) {
    long op;
    long t;
    long l;
    unary();
    while (prec(tk) >= minprec && prec(tk)) {
        op = tk;
        next();
        rvalue();
        if (op == T_ANDAND || op == T_OROR) {
            l = newlabel();
            insn(0xf100001f, "cmp  x0, #0");
            insn(0x9a9f07e0, "cset x0, ne");
            if (op == T_ANDAND) insl(0xb4000000, "cbz  x0, ", 'C', l);
            else insl(0xb5000000, "cbnz x0, ", 'C', l);
            binary(prec(op) + 1);
            rvalue();
            insn(0xf100001f, "cmp  x0, #0");
            insn(0x9a9f07e0, "cset x0, ne");
            label(l);
            ety = TY_LONG;
            continue;
        }
        t = ety;
        push();
        binary(prec(op) + 1);
        rvalue();
        pop1();
        binop(op, t, ety);
    }
}

void cond() {
    long l1;
    long l2;
    binary(1);
    if (tk != '?') return;
    next();
    rvalue();
    l1 = newlabel();
    l2 = newlabel();
    insl(0xb4000000, "cbz  x0, ", 'C', l1);
    expr();
    rvalue();
    expect(':', ": expected");
    insl(0x14000000, "b    ", 'B', l2);
    label(l1);
    cond();
    rvalue();
    label(l2);
}

void assign() {
    long op;
    long t;
    cond();
    if (tk == '=') {
        if (!lv) error("lvalue expected");
        t = ety;
        next();
        push();
        assign();
        rvalue();
        pop1();
        store(t);
        ety = t;
        return;
    }
    if (tk >= T_ADDA && tk <= T_SHRA) {
        if (!lv) error("lvalue expected");
        op = tk;
        t = ety;
        next();
        push();                              // the address
        rvalue();
        push();                              // the old value
        assign();
        rvalue();
        pop1();
        if (op == T_ADDA) binop('+', t, ety);
        else if (op == T_SUBA) binop('-', t, ety);
        else if (op == T_MULA) binop('*', t, ety);
        else if (op == T_DIVA) binop('/', t, ety);
        else if (op == T_MODA) binop('%', t, ety);
        else if (op == T_ANDA) binop('&', t, ety);
        else if (op == T_ORA) binop('|', t, ety);
        else if (op == T_XORA) binop('^', t, ety);
        else if (op == T_SHLA) binop(T_SHL, t, ety);
        else binop(T_SHR, t, ety);
        pop1();
        store(t);
        ety = t;
        lv = 0;
    }
}

void expr() { assign(); }

// ---------------------------------------------------------------- statements

void stmt();

void declare_local(struct Ident *id, long t, long arr) {
    long sz;
    sc_id[nsc] = id;
    sc_kind[nsc] = id->kind;
    sc_type[nsc] = id->type;
    sc_val[nsc] = id->val;
    sc_arr[nsc] = id->arr;
    nsc = nsc + 1;
    sz = tsize(t);
    if (arr) sz = sz * arr;
    frame = (frame + sz + 7) / 8 * 8;
    id->kind = K_LOCAL;
    id->type = t;
    id->val = -frame;
    id->arr = arr;
}

void unscope(long n) {
    struct Ident *id;
    while (nsc > n) {
        nsc = nsc - 1;
        id = sc_id[nsc];
        id->kind = sc_kind[nsc];
        id->type = sc_type[nsc];
        id->val = sc_val[nsc];
        id->arr = sc_arr[nsc];
    }
}

void localdecl() {
    long bt;
    long t;
    long arr;
    struct Ident *id;
    bt = basetype();
    if (tk == ';') { next(); return; }      // struct definition
    while (1) {
        t = ptrs(bt);
        if (tk != T_ID) error("variable name expected");
        id = tkid;
        next();
        arr = 0;
        if (tk == '[') { next(); arr = constexpr(); expect(']', "] expected"); }
        declare_local(id, t, arr);
        if (tk == '=') {
            next();
            varaddr(id);
            push();
            assign();
            rvalue();
            pop1();
            store(t);
        }
        if (tk != ',') break;
        next();
    }
    expect(';', "; expected");
}

void block() {
    long n;
    n = nsc;
    next();
    while (tk != '}') {
        if (tk == T_EOF) error("} expected");
        if (istype()) localdecl(); else stmt();
    }
    next();
    unscope(n);
}

void cond_branch_false(long l) {
    expect('(', "( expected");
    expr();
    rvalue();
    expect(')', ") expected");
    insl(0xb4000000, "cbz  x0, ", 'C', l);
}

void stmt() {
    long l1;
    long l2;
    long l3;
    long l4;
    long sb;
    long sc;
    if (tk == '{') {
        block();
    } else if (tk == T_IF) {
        next();
        l1 = newlabel();
        cond_branch_false(l1);
        stmt();
        if (tk == T_ELSE) {
            l2 = newlabel();
            insl(0x14000000, "b    ", 'B', l2);
            label(l1);
            next();
            stmt();
            label(l2);
        } else {
            label(l1);
        }
    } else if (tk == T_WHILE) {
        next();
        sb = brk_label;
        sc = cont_label;
        l1 = newlabel();
        l2 = newlabel();
        cont_label = l1;
        brk_label = l2;
        label(l1);
        cond_branch_false(l2);
        stmt();
        insl(0x14000000, "b    ", 'B', l1);
        label(l2);
        brk_label = sb;
        cont_label = sc;
    } else if (tk == T_DO) {
        next();
        sb = brk_label;
        sc = cont_label;
        l1 = newlabel();
        l2 = newlabel();
        l3 = newlabel();
        cont_label = l3;
        brk_label = l2;
        label(l1);
        stmt();
        label(l3);
        expect(T_WHILE, "while expected");
        expect('(', "( expected");
        expr();
        rvalue();
        expect(')', ") expected");
        insl(0xb5000000, "cbnz x0, ", 'C', l1);
        expect(';', "; expected");
        label(l2);
        brk_label = sb;
        cont_label = sc;
    } else if (tk == T_FOR) {
        // for (a; b; c) s   is compiled as   a; L1: if (!b) goto L2; s; L3: c; goto L1; L2:
        // with c compiled out of line: L1: b; cbz L2; b Ls; L3: c; b L1; Ls: s; b L3; L2:
        next();
        expect('(', "( expected");
        if (tk != ';') { expr(); rvalue(); }
        expect(';', "; expected");
        sb = brk_label;
        sc = cont_label;
        l1 = newlabel();
        l2 = newlabel();
        l3 = newlabel();
        label(l1);
        if (tk != ';') {
            expr();
            rvalue();
            insl(0xb4000000, "cbz  x0, ", 'C', l2);
        }
        expect(';', "; expected");
        l4 = newlabel();
        insl(0x14000000, "b    ", 'B', l4);
        label(l3);
        if (tk != ')') { expr(); rvalue(); }
        expect(')', ") expected");
        insl(0x14000000, "b    ", 'B', l1);
        label(l4);
        brk_label = l2;
        cont_label = l3;
        stmt();
        insl(0x14000000, "b    ", 'B', l3);
        label(l2);
        brk_label = sb;
        cont_label = sc;
    } else if (tk == T_RETURN) {
        next();
        if (tk != ';') { expr(); rvalue(); }
        expect(';', "; expected");
        insl(0x14000000, "b    ", 'B', ret_label);
    } else if (tk == T_BREAK) {
        next();
        if (!brk_label) error("break outside a loop");
        insl(0x14000000, "b    ", 'B', brk_label);
        expect(';', "; expected");
    } else if (tk == T_CONTINUE) {
        next();
        if (!cont_label) error("continue outside a loop");
        insl(0x14000000, "b    ", 'B', cont_label);
        expect(';', "; expected");
    } else if (tk == ';') {
        next();
    } else {
        expr();
        expect(';', "; expected");
    }
}

// ---------------------------------------------------------------- top level

// constant := ['-'] (number | character | enum constant)
long constexpr() {
    long neg;
    long v;
    neg = 0;
    if (tk == '-') { neg = 1; next(); }
    if (tk == T_NUM) v = tkval;
    else if (tk == T_ID && tkid->kind == K_ENUM) v = tkid->val;
    else error("constant expected");
    next();
    if (neg) return -v;
    return v;
}

void enumdecl() {
    long v;
    struct Ident *id;
    next();
    if (tk == T_ID) next();
    expect('{', "{ expected");
    v = 0;
    while (tk != '}') {
        if (tk != T_ID) error("enum constant expected");
        id = tkid;
        next();
        if (tk == '=') { next(); v = constexpr(); }
        id->kind = K_ENUM;
        id->val = v;
        v = v + 1;
        if (tk != ',') break;
        next();
    }
    expect('}', "} expected");
    expect(';', "; expected");
}

void function(struct Ident *id, long t) {
    long nparams;
    long i;
    long body;
    long frame_label;
    struct Ident *params[16];
    long ptypes[16];
    if (id->kind == K_NONE) { id->kind = K_FUNC; id->val = newlabel(); }
    if (id->kind != K_FUNC) error("not a function");
    id->type = t;
    next();
    nparams = 0;
    while (tk != ')') {
        if (tk == T_VOID && p[0] == ')') { next(); break; }
        t = ptrs(basetype());
        if (tk != T_ID) error("parameter name expected");
        if (nparams == 16) error("too many parameters");
        params[nparams] = tkid;
        ptypes[nparams] = t;
        nparams = nparams + 1;
        next();
        if (tk != ',') break;
        next();
    }
    expect(')', ") expected");
    if (tk == ';') { next(); return; }       // a prototype
    if (tk != '{') error("{ expected");
    if (id->defined) error("function defined twice");
    id->defined = 1;
    putch('\n');
    label(id->val);
    puts0("# function ");
    putname(id);
    putch('\n');
    frame = 0;
    i = 0;
    while (i < nparams) {
        sc_id[nsc] = params[i];
        sc_kind[nsc] = params[i]->kind;
        sc_type[nsc] = params[i]->type;
        sc_val[nsc] = params[i]->val;
        sc_arr[nsc] = params[i]->arr;
        nsc = nsc + 1;
        params[i]->kind = K_LOCAL;
        params[i]->type = ptypes[i];
        params[i]->val = 16 + 16 * (nparams - 1 - i);
        params[i]->arr = 0;
        i = i + 1;
    }
    body = newlabel();
    frame_label = newlabel();
    ret_label = newlabel();
    insn(0xa9bf7bfd, "stp  x29, x30, [sp, #-16]!");
    insn(0x910003fd, "mov  x29, sp");
    insl(0x14000000, "b    ", 'B', frame_label);
    label(body);
    block();
    label(ret_label);
    insn(0x910003bf, "mov  sp, x29");
    insn(0xa8c17bfd, "ldp  x29, x30, [sp], #16");
    insn(0xd65f03c0, "ret");
    label(frame_label);
    frame = (frame + 15) / 16 * 16;
    if (frame < 4096) insv(0xd10003ff | (frame << 10), "sub  sp, sp, #", frame, "");
    else { ldconst(16, frame); insn(0xcb3063ff, "sub  sp, sp, x16"); }
    insl(0x14000000, "b    ", 'B', body);
    unscope(0);
}

void global(struct Ident *id, long t) {
    long arr;
    long sz;
    arr = 0;
    if (tk == '[') { next(); arr = constexpr(); expect(']', "] expected"); }
    if (id->kind == K_GLOBAL) return;       // declared again
    if (id->kind != K_NONE) error("redefinition");
    sz = tsize(t);
    if (arr) sz = sz * arr;
    gsize = (gsize + 7) / 8 * 8;
    id->kind = K_GLOBAL;
    id->type = t;
    id->val = gsize;
    id->arr = arr;
    gsize = gsize + sz;
}

void toplevel() {
    long bt;
    long t;
    struct Ident *id;
    while (tk != T_EOF) {
        if (tk == T_ENUM) { enumdecl(); continue; }
        bt = basetype();
        if (tk == ';') { next(); continue; }
        while (1) {
            t = ptrs(bt);
            if (tk != T_ID) error("name expected");
            id = tkid;
            next();
            if (tk == '(') { function(id, t); break; }
            global(id, t);
            if (tk != ',') { expect(';', "; expected"); break; }
            next();
        }
    }
}

// The entry point: allocate globals and a stack, call main(argc, argv), exit.
void startup(struct Ident *main) {
    putch('\n');
    label(1);
    puts0("# start up: x0 = argc, x1 = argv (from seed0)\n");
    insn(0xaa0003f3, "mov  x19, x0");
    insn(0xaa0103f4, "mov  x20, x1");
    puts0("# x28 = mmap(globals), sp = mmap(256 MiB) + 256 MiB\n");
    ldconst(0, 0);
    ldconst(1, gsize + 16);
    ldconst(2, 3);
    ldconst(3, 4098);
    ldconst(4, -1);
    ldconst(5, 0);
    ldconst(16, 197);
    insn(0xd4001001, "svc  #0x80");
    insn(0xaa0003fc, "mov  x28, x0");
    ldconst(0, 0);
    ldconst(1, 268435456);
    ldconst(16, 197);
    insn(0xd4001001, "svc  #0x80");
    ldconst(1, 268435456);               // the kernel may change x1
    insn(0x8b010000, "add  x0, x0, x1");
    insn(0x9100001f, "mov  sp, x0");
    insn(0xaa1303e0, "mov  x0, x19");
    push();
    insn(0xaa1403e0, "mov  x0, x20");
    push();
    insl(0x94000000, "bl   main ", 'B', main->val);
    ldconst(16, 1);
    insn(0xd4001001, "svc  #0x80                 exit(x0)");
}

int main(int argc, char **argv) {
    long n;
    long cap;
    long r;
    struct Ident *id;
    long i;
    obuf = rt_alloc(65536);
    htab = (struct Ident **)rt_alloc(8192 * 8);
    structs = (struct Struct **)rt_alloc(4096 * 8);
    sc_id = (struct Ident **)rt_alloc(65536 * 8);
    sc_kind = (long *)rt_alloc(65536 * 8);
    sc_type = (long *)rt_alloc(65536 * 8);
    sc_val = (long *)rt_alloc(65536 * 8);
    sc_arr = (long *)rt_alloc(65536 * 8);
    cap = 16777216;
    src = rt_alloc(cap + 2);
    src[0] = '\n';                       // so that line 1 gets echoed too
    n = 1;
    while (1) {
        r = rt_read(0, src + n, cap - n);
        if (r < 0) error("read error");
        if (r == 0) break;
        n = n + r;
        if (n >= cap) error("input too large");
    }
    keyword("char", T_CHAR); keyword("int", T_INT); keyword("long", T_LONG);
    keyword("void", T_VOID); keyword("struct", T_STRUCT); keyword("enum", T_ENUM);
    keyword("if", T_IF); keyword("else", T_ELSE); keyword("while", T_WHILE);
    keyword("do", T_DO); keyword("for", T_FOR); keyword("return", T_RETURN);
    keyword("break", T_BREAK); keyword("continue", T_CONTINUE);
    keyword("sizeof", T_SIZEOF); keyword("static", T_STATIC); keyword("const", T_CONST);
    keyword("__syscall", T_SYSCALL);
    nlabel = 1;                          // label 1 is the start up code
    puts0("# generated by cc0 from C0 source; run `seed0 hex1` on it\n");
    insl(0x14000000, "b    start ", 'B', 1);
    p = src;
    line = 0;
    next();
    toplevel();
    id = intern("main", 4);
    if (id->kind != K_FUNC || !id->defined) error("no main function");
    startup(id);
    // every called function must have a body
    i = 0;
    while (i < 8192) {
        id = htab[i];
        while (id) {
            if (id->kind == K_FUNC && !id->defined) {
                rt_write(2, "cc0: undefined function ", 24);
                rt_write(2, id->name, id->len);
                rt_write(2, "\n", 1);
                rt_exit(1);
            }
            id = id->next;
        }
        i = i + 1;
    }
    flush();
    return 0;
}
