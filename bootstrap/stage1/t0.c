// t0.c -- reference implementation of t0, the first compiler, in standard C.
//
//     t0 < PROGRAM.c > PROGRAM.hex1        then: hex1 < PROGRAM.hex1 > PROGRAM
//
// t0 compiles T (see T.md) to aarch64 machine code, written as hex1 text:
// hex1 resolves the labels. stage0/arm64/t0.s is the same program in
// assembly; the two must produce identical output.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { T_EOF, T_NUM, T_STR, T_ID };            // tokens; punctuation is its character(s)
enum { K_FUNC, K_GLOBAL, K_LOCAL };            // symbol kinds
// the first symbols (symbol i is hex1 label i)
enum { S_START, S_LD, S_ST, S_LDB, S_STB, S_SYS, S_LONG, S_VOID, S_IF, S_ELSE, S_WHILE, S_RETURN };

static char *p;                 // the input position
static long tk;                 // the token
static long tval;               // T_NUM: the value; T_STR: the length
static char *tstr;              // T_STR: the bytes
static long tsym;               // T_ID: the symbol
static char *sname[1 << 20];    // the symbols: name, length, kind, value
static long slen[1 << 20], skind[1 << 20], sval[1 << 20];
static long nsym;
static long nglobal;            // the next free global slot
static long nlabel = 1 << 19;   // the next free label for if and while

static void fail(void) {
    fprintf(stderr, "t0: error at: %.40s\n", p);
    exit(1);
}

static void out(int c) { putchar(c); }
static void hexbyte(long b) { out("0123456789abcdef"[(b >> 4) & 15]); out("0123456789abcdef"[b & 15]); }
static void word(long w) { for (int i = 0; i < 4; i++) hexbyte(w >> (8 * i)); out('\n'); }
static void num(long n) { if (n >= 10) num(n / 10); out('0' + n % 10); }
static void label(long l) { out(':'); num(l); out('\n'); }
static void fix(int kind, long l) { out('>'); out(kind); num(l); out('\n'); }

static long intern(char *s, long n) {
    for (long i = nsym - 1; i >= 0; i--)
        if (slen[i] == n && memcmp(sname[i], s, n) == 0) return i;
    sname[nsym] = s;
    slen[nsym] = n;
    skind[nsym] = K_FUNC;
    return nsym++;
}

static int isletter(int c) { return ((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_'; }
static int isdig(int c) { return c >= '0' && c <= '9'; }
static int isrel(int c) { return c >= '<' && c <= '>'; }

static void next(void) {
    int c;
    for (;;) {
        c = *p;
        if (c == 0) { tk = T_EOF; return; }
        if (c <= ' ') { p++; continue; }
        if (c == '#' || (c == '/' && p[1] == '/')) {
            while (*p != '\n') p++;
            continue;
        }
        break;
    }
    if (isdig(c)) {
        tval = 0;
        while (isdig(*p)) tval = tval * 10 + (*p++ - '0');
        tk = T_NUM;
    } else if (isletter(c)) {
        char *s = p;
        while (isletter(*p) || isdig(*p)) p++;
        tsym = intern(s, p - s);
        tk = T_ID;
    } else if (c == '\'') {
        tval = (unsigned char)p[1];
        p += 3;
        tk = T_NUM;
    } else if (c == '"') {
        tstr = ++p;
        while (*p != '"') p++;
        tval = p - tstr;
        p++;
        tk = T_STR;
    } else {
        tk = c;
        p++;
        if ((c == '!' || isrel(c)) && isrel(*p)) tk = c + 256 * *p++;   // == != << >> (and <= >=, not in T)
    }
}

static int is(long s) { return tk == T_ID && tsym == s; }

static void expect(long t) {
    if (tk != t) fail();
    next();
}

static void push(void) { word(0xf81f0fe0); }   // str x0, [sp, #-16]!

// the binary operators: x0 = x1 OP x0
static const long ops[] = {
    '+', 0x8b000020,                // add x0, x1, x0
    '-', 0xcb000020,                // sub
    '*', 0x9b007c20,                // mul
    '/', 0x9ac00c20,                // sdiv
    '&', 0x8a000020,                // and
    '|', 0xaa000020,                // orr
    '<' + 256 * '<', 0x9ac02020,    // lsl
    '>' + 256 * '>', 0x9ac02820,    // asr
    '=' + 256 * '=', 0x9a9f17e0,    // cset x0, eq   (after cmp x1, x0)
    '!' + 256 * '=', 0x9a9f07e0,    // cset x0, ne
    '<', 0x9a9fa7e0,                // cset x0, lt
    0
};

static void expr(void);

// the instruction that loads variable s into x0; minus 0x400000 it stores x0
static long access(long s) {
    if (skind[s] == K_GLOBAL) return 0xf9400380 | sval[s] << 10;        // ldr x0, [x28, #8 * val]
    return 0xf84003a0 | (sval[s] & 511) << 12;                         // ldur x0, [x29, #val]
}

static void call(long s) {
    long n = 0;
    next();
    while (tk != ')') {
        expr();
        push();
        n++;
        if (tk == ',') next();
    }
    next();
    word(0x94000000);           // bl s
    fix('B', s);
    if (n) word(0x910003ff | (16 * n) << 10);      // add sp, sp, #16 * n
}

static void unary(void) {
    if (tk == T_NUM) {
        word(0x58000040);       // ldr x0, #8
        word(0x14000003);       // b #12
        word(tval);
        word(tval >> 32);
        next();
    } else if (tk == T_STR) {
        long l = nlabel++;
        word(0x10000040);       // adr x0, #8
        word(0x14000000);       // b l
        fix('B', l);
        for (long i = 0; i < tval; i++) hexbyte(tstr[i]);
        for (long i = tval; i % 4 != 3; i++) hexbyte(0);
        hexbyte(0);
        out('\n');
        label(l);
        next();
    } else if (tk == '(') {
        next();
        if (is(S_LONG)) {       // (long) is a cast that does nothing
            next();
            expect(')');
            unary();
            return;
        }
        expr();
        expect(')');
    } else if (tk == T_ID) {
        long s = tsym;
        next();
        if (tk == '(') call(s);
        else word(access(s));
    } else {
        fail();
    }
}

static void expr(void) {
    unary();
    for (const long *o = ops; *o; o += 2) {
        if (*o == tk) {
            push();
            next();
            unary();
            word(0xf84107e1);                               // ldr x1, [sp], #16
            if ((o[1] >> 24) == 0x9a) word(0xeb00003f);     // cmp x1, x0
            word(o[1]);
            return;
        }
    }
}

static void leave(void) {
    word(0x910003bf);           // mov sp, x29
    word(0xa8c17bfd);           // ldp x29, x30, [sp], #16
    word(0xd65f03c0);           // ret
}

static void stmt(void) {
    if (tk == '{') {
        next();
        while (tk != '}') stmt();
        next();
    } else if (is(S_IF)) {
        long l1 = nlabel++;
        next();
        unary();
        word(0xb4000000);       // cbz x0, l1
        fix('C', l1);
        stmt();
        if (is(S_ELSE)) {
            long l2 = nlabel++;
            word(0x14000000);   // b l2
            fix('B', l2);
            label(l1);
            next();
            stmt();
            label(l2);
        } else {
            label(l1);
        }
    } else if (is(S_WHILE)) {
        long l1 = nlabel++;
        long l2 = nlabel++;
        label(l1);
        next();
        unary();
        word(0xb4000000);       // cbz x0, l2
        fix('C', l2);
        stmt();
        word(0x14000000);       // b l1
        fix('B', l1);
        label(l2);
    } else if (is(S_RETURN)) {
        next();
        if (tk != ';') expr();
        expect(';');
        leave();
    } else if (tk == T_ID) {
        long s = tsym;
        next();
        if (tk == '=') {
            next();
            expr();
            word(access(s) - 0x400000);
        } else {
            call(s);
        }
        expect(';');
    } else {
        fail();
    }
}

// After the type: NAME of a new local variable, with value v.
static void local(long v) {
    if (tk != T_ID) fail();
    sname[nsym] = sname[tsym];
    slen[nsym] = slen[tsym];
    skind[nsym] = K_LOCAL;
    sval[nsym] = v;
    nsym++;
    next();
}

// After the name: ( long NAME, ... ) followed by ; or the body.
static void function(long s) {
    long first = nsym;
    long n = 0;
    long nloc = 0;
    next();
    while (tk != ')') {
        next();
        local(n);
        n++;
        if (tk == ',') next();
    }
    next();
    // parameter i of n is at x29 + 16 + 16 * (n - 1 - i)
    for (long i = first; i < nsym; i++)
        if (skind[i] == K_LOCAL) sval[i] = 16 + 16 * (n - 1 - sval[i]);
    if (tk == '{') {
        label(s);
        next();
        while (is(S_LONG)) {
            next();
            nloc++;
            local(-8 * nloc);
            expect(';');
        }
        word(0xa9bf7bfd);       // stp x29, x30, [sp, #-16]!
        word(0x910003fd);       // mov x29, sp
        word(0xd10003ff | ((8 * nloc + 15) / 16 * 16) << 10);  // sub sp, sp, #frame
        while (tk != '}') stmt();
        leave();
    }
    next();                     // '}' or ';'
    for (long i = first; i < nsym; i++)
        if (skind[i] == K_LOCAL) slen[i] = 0;    // forget the locals
}

// The start up code and the built in functions (symbols 0 to 5).
static const char prelude[] =
    "fb0302aa f30300aa f40301aa 2000a0d2 70530091 00023fd6 fc0300aa f30f1ff8 f40f1ff8 00000094 >B0 60031fd6\n"
    ":1 e00340f9 000040f9 c0035fd6\n"
    ":2 e00340f9 e10b40f9 200000f9 c0035fd6\n"
    ":3 e00340f9 00004039 c0035fd6\n"
    ":4 e00340f9 e10b40f9 20000039 c0035fd6\n"
    ":5 f01b40f9 e01340f9 e10b40f9 e20340f9 700b108b 00021fd6\n";

static const char names[] = "start ld st ldb stb sys long void if else while return ";

int main(void) {
    static char src[1 << 26];
    fread(src, 1, sizeof(src) - 1, stdin);
    for (p = (char *)names; *p; p++) {
        char *s = p;
        while (*p != ' ') p++;
        intern(s, p - s);
    }
    fputs(prelude, stdout);
    p = src;
    next();
    while (tk != T_EOF) {       // long NAME ;   or   long NAME ( ... ) ...
        next();
        if (tk != T_ID) fail();
        long s = tsym;
        next();
        if (tk == '(') {
            function(s);
        } else {
            skind[s] = K_GLOBAL;
            sval[s] = nglobal++;
            expect(';');
        }
    }
    return 0;
}
