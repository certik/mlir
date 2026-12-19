// cc0.c -- compiles C0 to VM text (see VM.md). Written in L0 (see cc_s.c),
// so cc_s compiles it; vm2arm / vm2x64 then translates it to machine code:
//
//     cc0 < PROGRAM.c > PROGRAM.vm
//
// C0 is the C subset cc1 is written in:
//   * types: void, char (signed, 1 byte), int and long (8 bytes; use int only
//     for main), struct S, pointers to these, one-dimensional arrays;
//   * top level: struct definitions, enums, global variables (zero
//     initialized, no initializers), function prototypes and definitions;
//   * statements: { }, local declarations (optionally `= expr`), if/else,
//     while, do/while, for, break, continue, return, expression statements;
//   * expressions: all the C operators except the comma operator, plus casts,
//     sizeof(type), string (adjacent ones are joined) and character literals,
//     decimal and hexadecimal numbers;
//   * lines starting with '#' are skipped, `static` and `const` are ignored;
//   * there are no unsigned types, floats, unions, function pointers, struct
//     copies, or integer + pointer (write pointer + integer);
//   * host_exit, host_read, host_write, host_open, host_close, host_alloc
//     are the host functions.
// A C0 program has the same meaning when compiled by any C compiler, as long
// as it does not depend on the size of int or the signedness of char.
//
// Like cc_s, the output lists each source line followed by its VM code.

long host_exit(long code);
long host_read(long fd, char *buf, long n);
long host_write(long fd, char *buf, long n);
long host_open(char *path, long mode);
long host_close(long fd);
char *host_alloc(long n);

// Types: TY_VOID .. TY_LONG, struct number i is TY_STRUCT0 + i, and each
// level of pointer adds PTR.
enum { TY_VOID, TY_CHAR, TY_INT, TY_LONG, TY_STRUCT0, PTR = 256 };

// Tokens: characters stand for themselves, everything else is >= 128.
enum {
    T_EOF, T_NUM = 128, T_STR, T_ID,
    T_EQ, T_NE, T_LE, T_GE, T_SHL, T_SHR, T_ANDAND, T_OROR, T_INC, T_DEC,
    T_ARROW, T_ADDA, T_SUBA, T_MULA, T_DIVA, T_MODA, T_ANDA, T_ORA, T_XORA,
    T_SHLA, T_SHRA,
    T_CHAR, T_INT, T_LONG, T_VOID, T_STRUCT, T_ENUM, T_IF, T_ELSE, T_WHILE,
    T_DO, T_FOR, T_RETURN, T_BREAK, T_CONTINUE, T_SIZEOF, T_STATIC, T_CONST
};

// An identifier is an array of I_SIZE longs.
enum {
    I_NAME, I_LEN, I_NEXT, I_TOK,
    I_KIND,     // K_*: what the identifier currently names
    I_TYPE,
    I_VAL,      // enum value, local offset, label of a global or function,
                // host function number
    I_ARR,      // array length, or 0
    I_DEF,      // functions: has a body
    I_TAG,      // struct S: index + 1 of its definition
    I_SIZE
};

enum { K_NONE, K_ENUM, K_GLOBAL, K_LOCAL, K_FUNC, K_HOST };

// A struct definition, and a struct member.
enum { S_SIZE, S_ALIGN, S_MEM, S_NFIELDS };
enum { M_ID, M_TYPE, M_OFF, M_ARR, M_NEXT, M_NFIELDS };

char *src;          // the whole input, 0 terminated
char *p;            // the lexer position
long line;
long tk;            // the current token
long tkval;         // T_NUM: its value; T_STR: its length
char *tkstr;        // T_STR: its bytes
long *tkid;         // T_ID: its identifier

long *htab;         // identifier hash table: 8192 chains
long *structs;      // struct definitions
long nstructs;

// Block scoping: the old meaning of each identifier declared in a block.
long *sc_id;
long *sc_kind;
long *sc_type;
long *sc_val;
long *sc_arr;
long nsc;

long *params;       // the parameters of the function being compiled
long *ptypes;

long nlabel;
long frame;         // bytes of locals of the current function
long ret_type;      // return type of the current function
long brk_label;
long cont_label;
long ety;           // the type of the expression just compiled
long lv;            // 1: register a holds the address of the expression

char *obuf;
long olen;
long bol;           // the output is at the beginning of a line

// ---------------------------------------------------------------- output

void flush() {
    long n;
    long w;
    n = 0;
    while (n < olen) {
        w = host_write(1, obuf + n, olen - n);
        if (w <= 0) host_exit(2);
        n = n + w;
    }
    olen = 0;
}

void out(long c) {
    obuf[olen] = c;
    olen = olen + 1;
    bol = c == '\n';
    if (olen == 65536) flush();
}

void outs(char *s) {
    while (*s) {
        out(*s);
        s = s + 1;
    }
}

void outn(long n) {
    if (n < 0) {
        out('-');
        n = 0 - n;
    }
    if (n >= 10) outn(n / 10);
    out('0' + n % 10);
}

void error(char *msg) {
    flush();
    outs("cc0: line ");
    outn(line);
    outs(": ");
    outs(msg);
    out('\n');
    host_write(2, obuf, olen);
    host_exit(1);
}

char *heap;         // memory for alloc()
long heap_left;

// Zero-filled memory, never freed.
char *alloc(long n) {
    char *m;
    n = (n + 7) / 8 * 8;
    if (n > heap_left) {
        heap_left = 67108864;
        if (n > heap_left) heap_left = n;
        heap = host_alloc(heap_left);
        if (!heap) error("out of memory");
    }
    m = heap;
    heap = heap + n;
    heap_left = heap_left - n;
    return m;
}

void op(char *s) {
    outs(s);
    out(' ');
}

void opn(char *s, long n) {
    outs(s);
    out(' ');
    outn(n);
    out(' ');
}

void opl(char *s, long l) {
    outs(s);
    outs(" @");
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

// ---------------------------------------------------------------- lexer

long memeq(char *a, char *b, long n) {
    long i;
    i = 0;
    while (i < n) {
        if (a[i] != b[i]) return 0;
        i = i + 1;
    }
    return 1;
}

long *intern(char *s, long n) {
    long h;
    long i;
    long *id;
    h = 0;
    i = 0;
    while (i < n) {
        h = (h * 31 + s[i]) & 8191;
        i = i + 1;
    }
    id = (long *)htab[h];
    while (id) {
        if (id[I_LEN] == n && memeq((char *)id[I_NAME], s, n)) return id;
        id = (long *)id[I_NEXT];
    }
    id = (long *)alloc(8 * I_SIZE);
    id[I_NAME] = (long)s;
    id[I_LEN] = n;
    id[I_TOK] = T_ID;
    id[I_NEXT] = htab[h];
    htab[h] = (long)id;
    return id;
}

long strlen0(char *s) {
    long n;
    n = 0;
    while (s[n]) n = n + 1;
    return n;
}

void keyword(char *s, long t) {
    intern(s, strlen0(s))[I_TOK] = t;
}

// Copy the source line at q to the output as a comment.
void echo(char *q) {
    char *r;
    r = q;
    while (*r == ' ') r = r + 1;
    if (*r == '\n' || *r == 0) return;
    if (!bol) out('\n');
    outs("# ");
    while (*q != '\n' && *q != 0) {
        out(*q);
        q = q + 1;
    }
    out('\n');
}

long isdigit0(long c) {
    return c >= '0' && c <= '9';
}

long isletter0(long c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

// One character of a character or string literal.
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

// Skip white space, comments and '#' lines; echo each new line.
void skipspace() {
    long c;
    long more;
    char *q;
    more = 1;
    while (more) {
        c = *p;
        if (c == '\n') {
            line = line + 1;
            p = p + 1;
            echo(p);
            q = p;
            while (*q == ' ' || *q == '\t') q = q + 1;
            if (*q == '#') {
                while (*q && *q != '\n') q = q + 1;
                p = q;
            }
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
            more = 0;
        }
    }
}

long hexdigit(long c) {
    if (isdigit0(c)) return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0 - 1;
}

void next() {
    long c;
    long n;
    char *q;
    skipspace();
    c = *p;
    if (c == 0) {
        tk = T_EOF;
        return;
    }
    if (isletter0(c)) {
        q = p;
        while (isletter0(*p) || isdigit0(*p)) p = p + 1;
        tkid = intern(q, p - q);
        tk = tkid[I_TOK];
        return;
    }
    if (isdigit0(c)) {
        tkval = 0;
        if (c == '0' && (p[1] == 'x' || p[1] == 'X')) {
            p = p + 2;
            while (hexdigit(*p) >= 0) {
                tkval = tkval * 16 + hexdigit(*p);
                p = p + 1;
            }
        } else {
            while (isdigit0(*p)) {
                tkval = tkval * 10 + *p - '0';
                p = p + 1;
            }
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
            skipspace();
        }
        tkval = n;
        tk = T_STR;
        return;
    }
    p = p + 1;
    tk = c;
    n = *p;
    if (c == '=' && n == '=') tk = T_EQ;
    else if (c == '!' && n == '=') tk = T_NE;
    else if (c == '<' && n == '=') tk = T_LE;
    else if (c == '>' && n == '=') tk = T_GE;
    else if (c == '<' && n == '<') tk = T_SHL;
    else if (c == '>' && n == '>') tk = T_SHR;
    else if (c == '&' && n == '&') tk = T_ANDAND;
    else if (c == '|' && n == '|') tk = T_OROR;
    else if (c == '+' && n == '+') tk = T_INC;
    else if (c == '-' && n == '-') tk = T_DEC;
    else if (c == '-' && n == '>') tk = T_ARROW;
    else if (n == '=') {
        if (c == '+') tk = T_ADDA;
        else if (c == '-') tk = T_SUBA;
        else if (c == '*') tk = T_MULA;
        else if (c == '/') tk = T_DIVA;
        else if (c == '%') tk = T_MODA;
        else if (c == '&') tk = T_ANDA;
        else if (c == '|') tk = T_ORA;
        else if (c == '^') tk = T_XORA;
    }
    if (tk != c) p = p + 1;
    if ((tk == T_SHL || tk == T_SHR) && *p == '=') {
        p = p + 1;
        if (tk == T_SHL) tk = T_SHLA;
        else tk = T_SHRA;
    }
}

void expect(long t, char *msg) {
    if (tk != t) error(msg);
    next();
}

// ---------------------------------------------------------------- types

long *structdef(long t) {
    return (long *)structs[t - TY_STRUCT0];
}

long tsize(long t) {
    if (t >= PTR) return 8;
    if (t == TY_CHAR || t == TY_VOID) return 1;
    if (t == TY_INT || t == TY_LONG) return 8;
    return structdef(t)[S_SIZE];
}

long talign(long t) {
    if (t >= PTR || t < TY_STRUCT0) return tsize(t);
    return structdef(t)[S_ALIGN];
}

long roundup(long n, long a) {
    return (n + a - 1) / a * a;
}

long istype() {
    return tk == T_CHAR || tk == T_INT || tk == T_LONG || tk == T_VOID ||
           tk == T_STRUCT || tk == T_STATIC || tk == T_CONST;
}

long constexpr();
long parse_struct();

// [static|const]* (char|int|long|void|struct S|struct S {...})
long basetype() {
    long t;
    while (tk == T_STATIC || tk == T_CONST) next();
    if (tk == T_STRUCT) return parse_struct();
    if (tk == T_CHAR) t = TY_CHAR;
    else if (tk == T_INT || tk == T_LONG) t = TY_LONG;
    else if (tk == T_VOID) t = TY_VOID;
    else error("type expected");
    next();
    while (tk == T_CONST || tk == T_INT || tk == T_LONG) next();   // long int, long long
    return t;
}

long ptrs(long t) {
    while (tk == '*') {
        t = t + PTR;
        next();
        while (tk == T_CONST) next();
    }
    return t;
}

// [ N ] after a declarator, or 0.
long arraylen() {
    long n;
    n = 0;
    if (tk == '[') {
        next();
        n = constexpr();
        expect(']', "] expected");
    }
    return n;
}

// The members of struct s, after the '{'.
void members(long *s) {
    long t;
    long mt;
    long *m;
    long *last;
    long sz;
    last = 0;
    while (tk != '}') {
        t = basetype();
        mt = ptrs(t);
        while (tk != ';') {
            if (tk != T_ID) error("member name expected");
            m = (long *)alloc(8 * M_NFIELDS);
            m[M_ID] = (long)tkid;
            m[M_TYPE] = mt;
            next();
            m[M_ARR] = arraylen();
            s[S_SIZE] = roundup(s[S_SIZE], talign(mt));
            m[M_OFF] = s[S_SIZE];
            sz = tsize(mt);
            if (m[M_ARR]) sz = sz * m[M_ARR];
            s[S_SIZE] = s[S_SIZE] + sz;
            if (talign(mt) > s[S_ALIGN]) s[S_ALIGN] = talign(mt);
            if (last) last[M_NEXT] = (long)m;
            else s[S_MEM] = (long)m;
            last = m;
            if (tk == ',') {
                next();
                mt = ptrs(t);
            }
        }
        next();
    }
    next();
    s[S_SIZE] = roundup(s[S_SIZE], s[S_ALIGN]);
}

// struct S, or struct S { members }
long parse_struct() {
    long *id;
    long *s;
    next();
    if (tk != T_ID) error("struct name expected");
    id = tkid;
    next();
    if (!id[I_TAG]) {
        s = (long *)alloc(8 * S_NFIELDS);
        s[S_ALIGN] = 1;
        structs[nstructs] = (long)s;
        nstructs = nstructs + 1;
        id[I_TAG] = nstructs;
    }
    if (tk == '{') {
        next();
        members((long *)structs[id[I_TAG] - 1]);
    }
    return TY_STRUCT0 + id[I_TAG] - 1;
}

// ---------------------------------------------------------------- expressions

void expr();
void assign();

// Turn the address in register a into the value stored there.
void rvalue() {
    if (lv) {
        lv = 0;
        if (ety >= TY_STRUCT0 && ety < PTR) error("struct used as a value");
        if (ety == TY_CHAR) op("LC");
        else op("LI");
    }
}

void load(long t) {
    if (t == TY_CHAR) op("LC");
    else op("LI");
}

// Store a at the address on the stack.
void store(long t) {
    if (t >= TY_STRUCT0 && t < PTR) error("struct assignment is not supported");
    if (t == TY_CHAR) op("SC");
    else op("SI");
}

// Multiply a by the size of the element of pointer type t.
void scale(long t) {
    if (tsize(t - PTR) > 1) {
        op("PSH");
        opn("IMM", tsize(t - PTR));
        op("MUL");
    }
}

// The step of ++ and -- for type t.
long stepsize(long t) {
    if (t >= PTR) return tsize(t - PTR);
    return 1;
}

// a = (value on the stack) op a, where t and rt are the operand types.
void binop(long o, long t, long rt) {
    ety = TY_LONG;
    if (o == '+' || o == '-') {
        if (t >= PTR && rt >= PTR && o == '-') {
            op("SUB");
            if (tsize(t - PTR) > 1) {
                op("PSH");
                opn("IMM", tsize(t - PTR));
                op("DIV");
            }
            return;
        }
        if (t >= PTR) {
            scale(t);
            ety = t;
        } else if (rt >= PTR) {
            error("integer + pointer is not supported");
        }
        if (o == '+') op("ADD");
        else op("SUB");
    }
    else if (o == '*') op("MUL");
    else if (o == '/') op("DIV");
    else if (o == '%') op("MOD");
    else if (o == '&') op("AND");
    else if (o == '|') op("OR");
    else if (o == '^') op("XOR");
    else if (o == T_SHL) op("SHL");
    else if (o == T_SHR) op("SHR");
    else if (o == T_EQ) op("EQ");
    else if (o == T_NE) op("NE");
    else if (o == '<') op("LT");
    else if (o == '>') op("GT");
    else if (o == T_LE) op("LE");
    else if (o == T_GE) op("GE");
    else error("bad operator");
}

// The address (and type) of variable id.
void varaddr(long *id) {
    if (id[I_KIND] == K_LOCAL) opn("LEA", id[I_VAL]);
    else opl("IMM", id[I_VAL]);
    if (id[I_ARR]) {
        lv = 0;
        ety = id[I_TYPE] + PTR;
    } else {
        lv = 1;
        ety = id[I_TYPE];
    }
}

void call(long *id) {
    long n;
    n = 0;
    next();
    while (tk != ')') {
        assign();
        rvalue();
        op("PSH");
        n = n + 1;
        if (tk == ',') next();
    }
    next();
    if (id[I_KIND] == K_HOST) {
        while (n < 3) {
            op("IMM 0 PSH");
            n = n + 1;
        }
        opn("SYS", id[I_VAL]);
    } else {
        if (id[I_KIND] == K_NONE) {
            id[I_KIND] = K_FUNC;
            id[I_TYPE] = TY_LONG;
            id[I_VAL] = newlabel();
        }
        if (id[I_KIND] != K_FUNC) error("not a function");
        opl("JSR", id[I_VAL]);
        if (n) opn("ADJ", 8 * n);
    }
    ety = id[I_TYPE];
    lv = 0;
}

// A string literal: its bytes are placed in the code, behind a jump.
void string() {
    long l1;
    long l2;
    long i;
    long q;
    l1 = newlabel();
    l2 = newlabel();
    opl("JMP", l2);
    label(l1);
    i = 0;
    q = 0;
    while (i < tkval) {
        if (tkstr[i] >= ' ' && tkstr[i] <= '~' && tkstr[i] != '"') {
            if (!q) out('"');
            q = 1;
            out(tkstr[i]);
        } else {
            if (q) op("\"");
            q = 0;
            out('\'');
            outn(tkstr[i] & 255);
            out(' ');
        }
        i = i + 1;
    }
    if (q) op("\"");
    while (i % 8 != 7) {
        op("'0");
        i = i + 1;
    }
    op("'0");
    label(l2);
    opl("IMM", l1);
    ety = TY_CHAR + PTR;
    lv = 0;
}

void primary() {
    long *id;
    if (tk == T_NUM) {
        opn("IMM", tkval);
        ety = TY_LONG;
        lv = 0;
        next();
    } else if (tk == T_STR) {
        string();
        next();
    } else if (tk == T_ID) {
        id = tkid;
        next();
        if (tk == '(') call(id);
        else if (id[I_KIND] == K_ENUM) {
            opn("IMM", id[I_VAL]);
            ety = TY_LONG;
            lv = 0;
        } else if (id[I_KIND] == K_LOCAL || id[I_KIND] == K_GLOBAL) varaddr(id);
        else error("undeclared identifier");
    } else {
        error("expression expected");
    }
}

// The member named by the current token of struct type t (address in a).
void member(long t) {
    long *m;
    if (t < TY_STRUCT0 || t >= PTR) error("member of a non-struct");
    next();
    if (tk != T_ID) error("member name expected");
    m = (long *)structdef(t)[S_MEM];
    while (m && (long *)m[M_ID] != tkid) m = (long *)m[M_NEXT];
    if (!m) error("no such member");
    next();
    if (m[M_OFF]) {
        op("PSH");
        opn("IMM", m[M_OFF]);
        op("ADD");
    }
    if (m[M_ARR]) {
        ety = m[M_TYPE] + PTR;
        lv = 0;
    } else {
        ety = m[M_TYPE];
        lv = 1;
    }
}

// x++ or x-- (the address of x is in a): the old value.
void postincdec(long o) {
    long step;
    long t;
    if (!lv) error("lvalue expected");
    t = ety;
    step = stepsize(t);
    op("PSH");
    load(t);
    op("PSH");
    opn("IMM", step);
    if (o == T_INC) op("ADD");
    else op("SUB");
    store(t);
    op("PSH");
    opn("IMM", step);
    if (o == T_INC) op("SUB");
    else op("ADD");
    if (t == TY_CHAR) op("PSH IMM 56 SHL PSH IMM 56 SHR");
    ety = t;
    lv = 0;
}

// Postfix operators: [] . -> ++ -- after a primary expression.
void postfix_rest() {
    long t;
    long more;
    more = 1;
    while (more) {
        if (tk == '[') {
            next();
            rvalue();
            t = ety;
            if (t < PTR) error("subscript of a non-pointer");
            op("PSH");
            expr();
            rvalue();
            scale(t);
            op("ADD");
            expect(']', "] expected");
            ety = t - PTR;
            lv = 1;
        } else if (tk == '.') {
            if (!lv) error(". of a non-lvalue");
            member(ety);
        } else if (tk == T_ARROW) {
            rvalue();
            if (ety < PTR) error("-> of a non-pointer");
            member(ety - PTR);
        } else if (tk == T_INC || tk == T_DEC) {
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
        op("IMM 0 PSH");
        unary();
        rvalue();
        op("SUB");
        ety = TY_LONG;
    } else if (tk == '!') {
        next();
        unary();
        rvalue();
        op("PSH IMM 0 EQ");
        ety = TY_LONG;
    } else if (tk == '~') {
        next();
        unary();
        rvalue();
        op("PSH IMM -1 XOR");
        ety = TY_LONG;
    } else if (tk == '+') {
        next();
        unary();
        rvalue();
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
        o = tk;
        next();
        unary();
        if (!lv) error("lvalue expected");
        t = ety;
        op("PSH");
        load(t);
        op("PSH");
        opn("IMM", stepsize(t));
        if (o == T_INC) op("ADD");
        else op("SUB");
        store(t);
        ety = t;
        lv = 0;
    } else if (tk == T_SIZEOF) {
        next();
        expect('(', "( expected");
        t = ptrs(basetype());
        expect(')', ") expected");
        opn("IMM", tsize(t));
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
            if (t == TY_CHAR) op("PSH IMM 56 SHL PSH IMM 56 SHR");
            ety = t;
        } else {
            expr();
            expect(')', ") expected");
            postfix_rest();
        }
    } else {
        primary();
        postfix_rest();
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
    long o;
    long t;
    long l;
    unary();
    while (prec(tk) >= minprec && prec(tk)) {
        o = tk;
        next();
        rvalue();
        if (o == T_ANDAND || o == T_OROR) {
            l = newlabel();
            if (o == T_ANDAND) opl("BZ", l);
            else opl("BNZ", l);
            binary(prec(o) + 1);
            rvalue();
            label(l);
            op("PSH IMM 0 NE");
            ety = TY_LONG;
        } else {
            t = ety;
            op("PSH");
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
        opl("BZ", l1);
        expr();
        rvalue();
        expect(':', ": expected");
        opl("JMP", l2);
        label(l1);
        cond();
        rvalue();
        label(l2);
    }
}

// The operator of a compound assignment token.
long compound(long t) {
    if (t == T_ADDA) return '+';
    if (t == T_SUBA) return '-';
    if (t == T_MULA) return '*';
    if (t == T_DIVA) return '/';
    if (t == T_MODA) return '%';
    if (t == T_ANDA) return '&';
    if (t == T_ORA) return '|';
    if (t == T_XORA) return '^';
    if (t == T_SHLA) return T_SHL;
    if (t == T_SHRA) return T_SHR;
    return 0;
}

void assign() {
    long o;
    long t;
    cond();
    if (tk == '=') {
        if (!lv) error("lvalue expected");
        t = ety;
        next();
        op("PSH");
        assign();
        rvalue();
        store(t);
        ety = t;
        lv = 0;
    } else if (compound(tk)) {
        if (!lv) error("lvalue expected");
        o = compound(tk);
        t = ety;
        next();
        op("PSH");                  // the address
        load(t);
        op("PSH");                  // the old value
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

// ---------------------------------------------------------------- statements

void stmt();

// Remember the meaning of id, to be restored at the end of the block.
void shadow(long *id) {
    sc_id[nsc] = (long)id;
    sc_kind[nsc] = id[I_KIND];
    sc_type[nsc] = id[I_TYPE];
    sc_val[nsc] = id[I_VAL];
    sc_arr[nsc] = id[I_ARR];
    nsc = nsc + 1;
}

void unscope(long n) {
    long *id;
    while (nsc > n) {
        nsc = nsc - 1;
        id = (long *)sc_id[nsc];
        id[I_KIND] = sc_kind[nsc];
        id[I_TYPE] = sc_type[nsc];
        id[I_VAL] = sc_val[nsc];
        id[I_ARR] = sc_arr[nsc];
    }
}

void localdecl() {
    long bt;
    long t;
    long arr;
    long sz;
    long *id;
    bt = basetype();
    while (tk != ';') {
        t = ptrs(bt);
        if (tk != T_ID) error("variable name expected");
        id = tkid;
        next();
        arr = arraylen();
        shadow(id);
        sz = tsize(t);
        if (arr) sz = sz * arr;
        frame = roundup(frame + sz, 8);
        id[I_KIND] = K_LOCAL;
        id[I_TYPE] = t;
        id[I_VAL] = 0 - frame;
        id[I_ARR] = arr;
        if (tk == '=') {
            next();
            varaddr(id);
            op("PSH");
            assign();
            rvalue();
            store(t);
            lv = 0;
        }
        if (tk == ',') next();
    }
    next();
}

void block() {
    long n;
    n = nsc;
    next();
    while (tk != '}') {
        if (tk == T_EOF) error("} expected");
        if (istype()) localdecl();
        else stmt();
    }
    next();
    unscope(n);
}

// ( expr ) and a branch to l if it is false.
void condition(long l) {
    expect('(', "( expected");
    expr();
    rvalue();
    expect(')', ") expected");
    opl("BZ", l);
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
            opl("JMP", l2);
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
        opl("JMP", cont_label);
        label(brk_label);
    } else if (tk == T_DO) {
        next();
        l1 = newlabel();
        cont_label = newlabel();
        brk_label = newlabel();
        label(l1);
        stmt();
        label(cont_label);
        expect(T_WHILE, "while expected");
        expect('(', "( expected");
        expr();
        rvalue();
        expect(')', ") expected");
        opl("BNZ", l1);
        expect(';', "; expected");
        label(brk_label);
    } else if (tk == T_FOR) {
        // for (a; b; c) s  is  a; L1: b; BZ L2; JMP L4; L3: c; JMP L1; L4: s; JMP L3; L2:
        next();
        expect('(', "( expected");
        if (tk != ';') {
            expr();
            rvalue();
        }
        expect(';', "; expected");
        l1 = newlabel();
        l2 = newlabel();
        l3 = newlabel();
        l4 = newlabel();
        label(l1);
        if (tk != ';') {
            expr();
            rvalue();
            opl("BZ", l2);
        }
        expect(';', "; expected");
        opl("JMP", l4);
        label(l3);
        if (tk != ')') {
            expr();
            rvalue();
        }
        expect(')', ") expected");
        opl("JMP", l1);
        label(l4);
        brk_label = l2;
        cont_label = l3;
        stmt();
        opl("JMP", l3);
        label(l2);
    } else if (tk == T_RETURN) {
        next();
        if (tk != ';') {
            expr();
            rvalue();
            if (ret_type == TY_CHAR) op("PSH IMM 56 SHL PSH IMM 56 SHR");
        }
        expect(';', "; expected");
        op("LEV");
    } else if (tk == T_BREAK) {
        next();
        if (!brk_label) error("break outside a loop");
        opl("JMP", brk_label);
        expect(';', "; expected");
    } else if (tk == T_CONTINUE) {
        next();
        if (!cont_label) error("continue outside a loop");
        opl("JMP", cont_label);
        expect(';', "; expected");
    } else if (tk == ';') {
        next();
    } else {
        expr();
        lv = 0;
        expect(';', "; expected");
    }
    brk_label = sb;
    cont_label = sc;
}

// ---------------------------------------------------------------- top level

// ['-'] (number | character | enum constant)
long constexpr() {
    long neg;
    long v;
    neg = 0;
    if (tk == '-') {
        neg = 1;
        next();
    }
    v = 0;
    if (tk == T_NUM) v = tkval;
    else if (tk == T_ID && tkid[I_KIND] == K_ENUM) v = tkid[I_VAL];
    else error("constant expected");
    next();
    if (neg) return 0 - v;
    return v;
}

void enumdecl() {
    long v;
    long *id;
    next();
    if (tk == T_ID) next();
    expect('{', "{ expected");
    v = 0;
    while (tk != '}') {
        if (tk != T_ID) error("enum constant expected");
        id = tkid;
        next();
        if (tk == '=') {
            next();
            v = constexpr();
        }
        id[I_KIND] = K_ENUM;
        id[I_VAL] = v;
        v = v + 1;
        if (tk == ',') next();
    }
    expect('}', "} expected");
    expect(';', "; expected");
}

// The body is compiled first; the frame size is known at its end:
//   F: JMP Lf  Lb: body LEV  Lf: ENT frame JMP Lb
void function(long *id, long t) {
    long n;
    long i;
    long *q;
    long lb;
    long lf;
    if (id[I_KIND] == K_NONE) {
        id[I_KIND] = K_FUNC;
        id[I_VAL] = newlabel();
    }
    if (id[I_KIND] != K_FUNC && id[I_KIND] != K_HOST) error("not a function");
    id[I_TYPE] = t;
    next();
    n = 0;
    while (tk != ')') {
        if (tk == T_VOID && p[0] == ')') {
            next();
        } else {
            t = ptrs(basetype());
            if (tk != T_ID) error("parameter name expected");
            if (n == 16) error("too many parameters");
            params[n] = (long)tkid;
            ptypes[n] = t;
            n = n + 1;
            next();
            if (tk == ',') next();
        }
    }
    next();
    if (tk == ';') {                  // a prototype
        next();
        return;
    }
    if (tk != '{') error("{ expected");
    if (id[I_KIND] == K_HOST || id[I_DEF]) error("function defined twice");
    id[I_DEF] = 1;
    ret_type = id[I_TYPE];
    frame = 0;
    i = 0;
    while (i < n) {
        q = (long *)params[i];
        shadow(q);
        q[I_KIND] = K_LOCAL;
        q[I_TYPE] = ptypes[i];
        q[I_VAL] = 16 + 8 * (n - 1 - i);
        q[I_ARR] = 0;
        i = i + 1;
    }
    lb = newlabel();
    lf = newlabel();
    label(id[I_VAL]);
    opl("JMP", lf);
    label(lb);
    block();
    op("LEV");
    label(lf);
    opn("ENT", frame);
    opl("JMP", lb);
    unscope(0);
}

// A global variable: its zero bytes are placed in the code.
void global(long *id, long t) {
    long sz;
    long arr;
    arr = arraylen();
    if (id[I_KIND] == K_GLOBAL) return;       // declared again
    if (id[I_KIND] != K_NONE) error("redefinition");
    id[I_KIND] = K_GLOBAL;
    id[I_TYPE] = t;
    id[I_VAL] = newlabel();
    id[I_ARR] = arr;
    sz = tsize(t);
    if (arr) sz = sz * arr;
    label(id[I_VAL]);
    sz = roundup(sz, 8);
    while (sz > 0) {
        op("0");
        sz = sz - 8;
    }
}

void toplevel() {
    long bt;
    long t;
    long *id;
    long more;
    while (tk != T_EOF) {
        if (tk == T_ENUM) {
            enumdecl();
        } else {
            bt = basetype();
            more = tk != ';';
            if (!more) next();
            while (more) {
                t = ptrs(bt);
                if (tk != T_ID) error("name expected");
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
                        expect(';', "; expected");
                        more = 0;
                    }
                }
            }
        }
    }
}

void host(char *s, long n) {
    long *id;
    id = intern(s, strlen0(s));
    id[I_KIND] = K_HOST;
    id[I_TYPE] = TY_LONG;
    id[I_VAL] = n;
}

int main(int argc, char **argv) {
    long n;
    long r;
    long *id;
    long i;
    obuf = alloc(65536);
    htab = (long *)alloc(8192 * 8);
    structs = (long *)alloc(4096 * 8);
    sc_id = (long *)alloc(65536 * 8);
    sc_kind = (long *)alloc(65536 * 8);
    sc_type = (long *)alloc(65536 * 8);
    sc_val = (long *)alloc(65536 * 8);
    sc_arr = (long *)alloc(65536 * 8);
    params = (long *)alloc(16 * 8);
    tkstr = alloc(4096);
    ptypes = (long *)alloc(16 * 8);
    src = alloc(16777216);
    src[0] = '\n';                      // so that line 1 is echoed too
    n = 1;
    r = 1;
    while (r > 0) {
        r = host_read(0, src + n, 16777216 - 1 - n);
        if (r < 0) error("read error");
        n = n + r;
    }
    keyword("char", T_CHAR);
    keyword("int", T_INT);
    keyword("long", T_LONG);
    keyword("void", T_VOID);
    keyword("struct", T_STRUCT);
    keyword("enum", T_ENUM);
    keyword("if", T_IF);
    keyword("else", T_ELSE);
    keyword("while", T_WHILE);
    keyword("do", T_DO);
    keyword("for", T_FOR);
    keyword("return", T_RETURN);
    keyword("break", T_BREAK);
    keyword("continue", T_CONTINUE);
    keyword("sizeof", T_SIZEOF);
    keyword("static", T_STATIC);
    keyword("const", T_CONST);
    host("host_exit", 0);
    host("host_read", 1);
    host("host_write", 2);
    host("host_open", 3);
    host("host_close", 4);
    host("host_alloc", 5);
    id = intern("main", 4);
    id[I_KIND] = K_FUNC;
    id[I_VAL] = 1;
    nlabel = 1;
    outs("# generated by cc0; translate it with vm2arm or vm2x64\n");
    op("JSR @1 PSH IMM 0 PSH PSH SYS 0");
    p = src;
    line = 0;
    next();
    toplevel();
    // every called function must have a body
    i = 0;
    while (i < 8192) {
        id = (long *)htab[i];
        while (id) {
            if (id[I_KIND] == K_FUNC && !id[I_DEF]) {
                flush();
                host_write(2, "cc0: undefined function ", 24);
                host_write(2, (char *)id[I_NAME], id[I_LEN]);
                host_write(2, "\n", 1);
                host_exit(1);
            }
            id = (long *)id[I_NEXT];
        }
        i = i + 1;
    }
    out('\n');
    flush();
    return 0;
}
