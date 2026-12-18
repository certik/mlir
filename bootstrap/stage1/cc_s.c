// cc_s.c -- the seed C compiler: compiles L0, the C subset it is written in,
// to the bootstrap VM (see VM.md).
//
//     vm cc_s.vm < PROGRAM.c > PROGRAM.vm
//
// L0 (a subset of C; an L0 program means the same to any C compiler):
//   * types: long, int (treated as long; use it only for main), char (signed),
//     void (only as a function result) and pointers to these;
//   * top level: enum { A, B = 5, ... }; global variables (no initializers);
//     function prototypes and definitions; lines starting with '#' and
//     // comments are skipped;
//   * locals are declared at the start of a function body only;
//   * statements: { }, if, if/else, while, return, expression statements;
//   * expressions: = || && | ^ & == != < > <= >= << >> + - * / % [ ] and
//     the prefix operators * & ! ~ - plus casts, sizeof(type), function
//     calls, decimal numbers, character and string literals;
//   * a cast does not convert the value (only cast pointers, or numbers
//     that fit the type); there are no ++ --, compound assignments, ?:,
//     for, do, break, structs, arrays or initializers;
//   * host_exit, host_read, host_write, host_open, host_close, host_alloc
//     are the VM host functions (declare them with prototypes).
//
// The code generation follows Robert Swierczek's c4: the value of the
// expression being compiled is in the VM register a, the address of an
// lvalue is turned into its value only when needed (rvalue()). The output
// lists every source line as a comment followed by the VM code generated
// for it.

long host_exit(long code);
long host_read(long fd, char *buf, long n);
long host_write(long fd, char *buf, long n);
long host_open(char *path, long mode);
long host_close(long fd);
char *host_alloc(long n);

// Tokens: single characters stand for themselves, the rest is >= 128. The
// binary operators are in the order of increasing precedence.
enum {
    Num = 128, Str, Id,
    Char, Else, Enum, If, Int, Long, Return, Sizeof, Void, While,
    Assign, Lor, Lan, Or, Xor, And, Eq, Ne, Lt, Gt, Le, Ge, Shl, Shr,
    Add, Sub, Mul, Div, Mod, Brak
};

// Symbol table entries are arrays of NF longs.
enum { Tk, Hash, Name, Len, Class, Type, Val, HClass, HType, HVal, Def, NF };

// Symbol classes.
enum { Glo = 1, Loc, Fun, Sys, Cst };

// Types: CHAR, LONG, and pointers: type + PTR * (number of stars).
enum { CHAR, LONG, PTR };

char *src;          // the input
char *p;            // the lexer position
long line;
long tk;            // the current token
long ival;          // Num: its value
char *sbuf;         // Str: its bytes
long slen;          // Str: its length
long *syms;         // the symbol table
long *id;           // Id: its symbol
long ty;            // type of the current expression
long lv;            // 1: register a holds the address of the expression
long nlabel;
char *obuf;
long olen;
long bol;           // the output is at the beginning of a line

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
    outs("cc_s: line ");
    outn(line);
    outs(": ");
    outs(msg);
    out('\n');
    host_write(2, obuf, olen);
    host_exit(1);
}

// VM code: an operation, an operation with a number, with a label.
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

// Copy the source line starting at p to the output as a comment.
void echo() {
    char *q;
    q = p;
    while (*q == ' ') q = q + 1;
    if (*q == '\n' || *q == 0) return;
    if (!bol) out('\n');
    outs("# ");
    while (*p != '\n' && *p != 0) {
        out(*p);
        p = p + 1;
    }
    out('\n');
    p = q;
}

long isletter0(long c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

long isdigit0(long c) {
    return c >= '0' && c <= '9';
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

void next() {
    char *q;
    long h;
    long i;
    while (1) {
        tk = *p;
        if (tk == 0) return;
        p = p + 1;
        if (tk == '\n') {
            line = line + 1;
            echo();
        } else if (tk == '#' || (tk == '/' && *p == '/')) {
            while (*p != 0 && *p != '\n') p = p + 1;
        } else if (isletter0(tk)) {
            q = p - 1;
            h = tk;
            while (isletter0(*p) || isdigit0(*p)) {
                h = (h * 147 + *p) % 1000000007;
                p = p + 1;
            }
            id = syms;
            while (id[Tk]) {
                if (id[Hash] == h && id[Len] == p - q) {
                    i = 0;
                    while (i < id[Len] && ((char *)id[Name])[i] == q[i]) i = i + 1;
                    if (i == id[Len]) {
                        tk = id[Tk];
                        return;
                    }
                }
                id = id + NF;
            }
            id[Tk] = Id;
            id[Hash] = h;
            id[Name] = (long)q;
            id[Len] = p - q;
            tk = Id;
            return;
        } else if (isdigit0(tk)) {
            ival = tk - '0';
            while (isdigit0(*p)) {
                ival = ival * 10 + *p - '0';
                p = p + 1;
            }
            tk = Num;
            return;
        } else if (tk == '\'') {
            ival = litchar();
            p = p + 1;
            tk = Num;
            return;
        } else if (tk == '"') {
            slen = 0;
            while (*p != '"') {
                if (*p == 0) error("unterminated string");
                sbuf[slen] = litchar();
                slen = slen + 1;
            }
            p = p + 1;
            tk = Str;
            return;
        } else if (tk == '=') {
            tk = Assign;
            if (*p == '=') { p = p + 1; tk = Eq; }
            return;
        } else if (tk == '!') {
            if (*p == '=') { p = p + 1; tk = Ne; }
            return;
        } else if (tk == '<') {
            tk = Lt;
            if (*p == '=') { p = p + 1; tk = Le; }
            else if (*p == '<') { p = p + 1; tk = Shl; }
            return;
        } else if (tk == '>') {
            tk = Gt;
            if (*p == '=') { p = p + 1; tk = Ge; }
            else if (*p == '>') { p = p + 1; tk = Shr; }
            return;
        } else if (tk == '|') {
            tk = Or;
            if (*p == '|') { p = p + 1; tk = Lor; }
            return;
        } else if (tk == '&') {
            tk = And;
            if (*p == '&') { p = p + 1; tk = Lan; }
            return;
        } else if (tk == '^') { tk = Xor; return; }
        else if (tk == '+') { tk = Add; return; }
        else if (tk == '-') { tk = Sub; return; }
        else if (tk == '*') { tk = Mul; return; }
        else if (tk == '/') { tk = Div; return; }
        else if (tk == '%') { tk = Mod; return; }
        else if (tk == '[') { tk = Brak; return; }
        else if (tk != ' ' && tk != '\t' && tk != '\r') return;
    }
}

void expect(long t, char *msg) {
    if (tk != t) error(msg);
    next();
}

// ---------------------------------------------------------------- expressions

// char, int, long or void
long basetype() {
    long t;
    t = LONG;
    if (tk == Char) t = CHAR;
    else if (tk != Int && tk != Long && tk != Void) error("type expected");
    next();
    return t;
}

// the stars of a declarator
long stars(long t) {
    while (tk == Mul) {
        next();
        t = t + PTR;
    }
    return t;
}

long type() {
    return stars(basetype());
}

long istype() {
    return tk == Char || tk == Int || tk == Long || tk == Void;
}

// Load the value of the lvalue whose address is in a.
void rvalue() {
    if (lv) {
        if (ty == CHAR) op("LC");
        else op("LI");
        lv = 0;
    }
}

void expr(long lev);

// The right operand of a binary operator and the operation.
void binop(char *s, long lev) {
    next();
    rvalue();
    op("PSH");
    expr(lev);
    rvalue();
    op(s);
    ty = LONG;
}

void call(long *d) {
    long n;
    next();
    n = 0;
    while (tk != ')') {
        expr(Assign);
        rvalue();
        op("PSH");
        n = n + 1;
        if (tk == ',') next();
    }
    next();
    if (d[Class] == Sys) {
        while (n < 3) {
            op("IMM 0 PSH");
            n = n + 1;
        }
        opn("SYS", d[Val]);
    } else {
        if (d[Class] == 0) {
            d[Class] = Fun;
            d[Type] = LONG;
            d[Val] = newlabel();
        }
        if (d[Class] != Fun) error("not a function");
        opl("JSR", d[Val]);
        if (n) opn("ADJ", 8 * n);
    }
    ty = d[Type];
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
    while (i < slen) {
        if (sbuf[i] >= ' ' && sbuf[i] <= '~' && sbuf[i] != '"') {
            if (!q) out('"');
            q = 1;
            out(sbuf[i]);
        } else {
            if (q) op("\"");
            q = 0;
            out('\'');
            outn(sbuf[i] & 255);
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
    ty = CHAR + PTR;
}

void expr(long lev) {
    long t;
    long *d;
    lv = 0;
    if (tk == Num) {
        opn("IMM", ival);
        next();
        ty = LONG;
    } else if (tk == Str) {
        string();
        next();
    } else if (tk == Sizeof) {
        next();
        expect('(', "( expected");
        t = type();
        expect(')', ") expected");
        if (t == CHAR) opn("IMM", 1);
        else opn("IMM", 8);
        ty = LONG;
    } else if (tk == Id) {
        d = id;
        next();
        if (tk == '(') call(d);
        else if (d[Class] == Cst) {
            opn("IMM", d[Val]);
            ty = LONG;
        } else if (d[Class] == Loc) {
            opn("LEA", d[Val]);
            ty = d[Type];
            lv = 1;
        } else if (d[Class] == Glo) {
            opl("IMM", d[Val]);
            ty = d[Type];
            lv = 1;
        } else {
            error("undefined variable");
        }
    } else if (tk == '(') {
        next();
        if (istype()) {
            t = type();
            expect(')', ") expected");
            expr(Brak);
            rvalue();
            ty = t;
        } else {
            expr(Assign);
            expect(')', ") expected");
        }
    } else if (tk == Mul) {
        next();
        expr(Brak);
        rvalue();
        if (ty < PTR) error("bad dereference");
        ty = ty - PTR;
        lv = 1;
    } else if (tk == And) {
        next();
        expr(Brak);
        if (!lv) error("bad address-of");
        lv = 0;
        ty = ty + PTR;
    } else if (tk == '!') {
        next();
        expr(Brak);
        rvalue();
        op("PSH IMM 0 EQ");
        ty = LONG;
    } else if (tk == '~') {
        next();
        expr(Brak);
        rvalue();
        op("PSH IMM -1 XOR");
        ty = LONG;
    } else if (tk == Sub) {
        next();
        if (tk == Num) {
            opn("IMM", 0 - ival);
            next();
        } else {
            op("IMM 0 PSH");
            expr(Brak);
            rvalue();
            op("SUB");
        }
        ty = LONG;
    } else {
        error("bad expression");
    }
    // binary operators of precedence lev or higher ("precedence climbing")
    while (tk >= lev) {
        t = ty;
        if (tk == Assign) {
            next();
            if (!lv) error("bad lvalue in assignment");
            lv = 0;
            op("PSH");
            expr(Assign);
            rvalue();
            if (t == CHAR) op("SC");
            else op("SI");
            ty = t;
        } else {
            rvalue();
            if (tk == Lor) {
                next();
                t = newlabel();
                opl("BNZ", t);
                expr(Lan);
                rvalue();
                label(t);
                op("PSH IMM 0 NE");
                ty = LONG;
            } else if (tk == Lan) {
                next();
                t = newlabel();
                opl("BZ", t);
                expr(Or);
                rvalue();
                label(t);
                op("PSH IMM 0 NE");
                ty = LONG;
            } else if (tk == Or) binop("OR", Xor);
            else if (tk == Xor) binop("XOR", And);
            else if (tk == And) binop("AND", Eq);
            else if (tk == Eq) binop("EQ", Lt);
            else if (tk == Ne) binop("NE", Lt);
            else if (tk == Lt) binop("LT", Shl);
            else if (tk == Gt) binop("GT", Shl);
            else if (tk == Le) binop("LE", Shl);
            else if (tk == Ge) binop("GE", Shl);
            else if (tk == Shl) binop("SHL", Add);
            else if (tk == Shr) binop("SHR", Add);
            else if (tk == Add) {
                next();
                op("PSH");
                expr(Mul);
                rvalue();
                if (t > PTR) op("PSH IMM 8 MUL");
                op("ADD");
                ty = t;
            } else if (tk == Sub) {
                next();
                op("PSH");
                expr(Mul);
                rvalue();
                if (t >= PTR && t == ty) {
                    op("SUB");
                    if (t > PTR) op("PSH IMM 8 DIV");
                    ty = LONG;
                } else {
                    if (t > PTR) op("PSH IMM 8 MUL");
                    op("SUB");
                    ty = t;
                }
            } else if (tk == Mul) binop("MUL", Brak);
            else if (tk == Div) binop("DIV", Brak);
            else if (tk == Mod) binop("MOD", Brak);
            else {
                // tk == Brak: subscript
                next();
                op("PSH");
                expr(Assign);
                rvalue();
                expect(']', "] expected");
                if (t > PTR) op("PSH IMM 8 MUL");
                else if (t < PTR) error("bad subscript");
                op("ADD");
                ty = t - PTR;
                lv = 1;
            }
        }
    }
}

// ---------------------------------------------------------------- statements

void stmt() {
    long a;
    long b;
    if (tk == If) {
        next();
        expect('(', "( expected");
        expr(Assign);
        rvalue();
        expect(')', ") expected");
        a = newlabel();
        opl("BZ", a);
        stmt();
        if (tk == Else) {
            b = newlabel();
            opl("JMP", b);
            label(a);
            next();
            stmt();
            label(b);
        } else {
            label(a);
        }
    } else if (tk == While) {
        next();
        a = newlabel();
        b = newlabel();
        label(a);
        expect('(', "( expected");
        expr(Assign);
        rvalue();
        expect(')', ") expected");
        opl("BZ", b);
        stmt();
        opl("JMP", a);
        label(b);
    } else if (tk == Return) {
        next();
        if (tk != ';') {
            expr(Assign);
            rvalue();
        }
        op("LEV");
        expect(';', "; expected");
    } else if (tk == '{') {
        next();
        while (tk != '}') stmt();
        next();
    } else if (tk == ';') {
        next();
    } else {
        expr(Assign);
        lv = 0;
        expect(';', "; expected");
    }
}

// ---------------------------------------------------------------- declarations

// Make d a local (parameter or variable), hiding its global meaning.
void local(long *d, long t, long v) {
    d[HClass] = d[Class];
    d[HType] = d[Type];
    d[HVal] = d[Val];
    d[Class] = Loc;
    d[Type] = t;
    d[Val] = v;
}

// At the end of a function, restore the global meaning of the locals.
void unlocal() {
    long *d;
    d = syms;
    while (d[Tk]) {
        if (d[Class] == Loc) {
            d[Class] = d[HClass];
            d[Type] = d[HType];
            d[Val] = d[HVal];
        }
        d = d + NF;
    }
}

void function(long *d, long t) {
    long n;
    long b;
    long *e;
    if (d[Class] == 0) {
        d[Class] = Fun;
        d[Val] = newlabel();
    }
    if (d[Class] != Fun && d[Class] != Sys) error("not a function");
    d[Type] = t;
    next();
    n = 0;
    while (tk != ')') {
        t = type();
        if (tk == ')') {
            n = n - 1;            // f(void)
        } else {
            if (tk != Id) error("parameter name expected");
            local(id, t, n);
            next();
        }
        n = n + 1;
        if (tk == ',') next();
    }
    next();
    if (tk == ';') {              // a prototype
        next();
        unlocal();
        return;
    }
    if (d[Class] == Sys || d[Def]) error("function defined twice");
    d[Def] = 1;
    // parameter i of n is at bp + 16 + 8 * (n - 1 - i)
    e = syms;
    while (e[Tk]) {
        if (e[Class] == Loc) e[Val] = 16 + 8 * (n - 1 - e[Val]);
        e = e + NF;
    }
    expect('{', "{ expected");
    n = 0;
    while (istype()) {
        b = basetype();
        while (tk != ';') {
            t = stars(b);
            if (tk != Id) error("variable name expected");
            n = n + 1;
            local(id, t, 0 - 8 * n);
            next();
            if (tk == ',') next();
        }
        next();
    }
    label(d[Val]);
    opn("ENT", 8 * n);
    while (tk != '}') stmt();
    op("LEV");
    next();
    unlocal();
}

void enumdecl() {
    long v;
    long *d;
    next();
    expect('{', "{ expected");
    v = 0;
    while (tk != '}') {
        if (tk != Id) error("enum constant expected");
        d = id;
        next();
        if (tk == Assign) {
            next();
            if (tk != Num) error("number expected");
            v = ival;
            next();
        }
        d[Class] = Cst;
        d[Val] = v;
        v = v + 1;
        if (tk == ',') next();
    }
    next();
    expect(';', "; expected");
}

// A global variable: 8 bytes of data in the code.
void global(long *d, long t) {
    if (d[Class]) error("defined twice");
    d[Class] = Glo;
    d[Type] = t;
    d[Val] = newlabel();
    label(d[Val]);
    op("0");
}

void program() {
    long b;
    long t;
    long *d;
    while (tk) {
        if (tk == Enum) {
            enumdecl();
        } else {
            b = basetype();
            t = stars(b);
            if (tk != Id) error("name expected");
            d = id;
            next();
            if (tk == '(') {
                function(d, t);
            } else {
                global(d, t);
                while (tk == ',') {
                    next();
                    t = stars(b);
                    if (tk != Id) error("name expected");
                    global(id, t);
                    next();
                }
                expect(';', "; expected");
            }
        }
    }
}

// Define a keyword or a host function.
void keyword(char *s, long t, long c, long v) {
    p = s;
    next();
    id[Tk] = t;
    id[Class] = c;
    id[Type] = LONG;
    id[Val] = v;
}

int main(int argc, char **argv) {
    long n;
    long r;
    long *d;
    obuf = host_alloc(65536);
    sbuf = host_alloc(65536);
    syms = (long *)host_alloc(8 * NF * 65536);
    src = host_alloc(16777216);
    n = 0;
    r = 1;
    while (r > 0) {
        r = host_read(0, src + n, 16777216 - 1 - n);
        if (r < 0) error("read error");
        n = n + r;
    }
    keyword("char", Char, 0, 0);
    keyword("else", Else, 0, 0);
    keyword("enum", Enum, 0, 0);
    keyword("if", If, 0, 0);
    keyword("int", Int, 0, 0);
    keyword("long", Long, 0, 0);
    keyword("return", Return, 0, 0);
    keyword("sizeof", Sizeof, 0, 0);
    keyword("void", Void, 0, 0);
    keyword("while", While, 0, 0);
    keyword("host_exit", Id, Sys, 0);
    keyword("host_read", Id, Sys, 1);
    keyword("host_write", Id, Sys, 2);
    keyword("host_open", Id, Sys, 3);
    keyword("host_close", Id, Sys, 4);
    keyword("host_alloc", Id, Sys, 5);
    keyword("main", Id, Fun, 1);
    nlabel = 1;
    outs("# generated by cc_s; run it with the bootstrap VM\n");
    op("JSR @1 PSH IMM 0 PSH PSH SYS 0");
    p = src;
    line = 1;
    echo();
    next();
    program();
    d = syms;
    while (d[Tk]) {
        if (d[Class] == Fun && !d[Def]) {
            line = 0;
            error("undefined function");
        }
        d = d + NF;
    }
    out('\n');
    flush();
    return 0;
}
