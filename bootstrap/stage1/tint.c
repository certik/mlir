// tint.c -- the T kernel of seed0, in standard C (for development).
//
//     tint PROGRAM.c [ARGS...] < INPUT
//
// Runs the T program (see T.md) directly from its tokens: there is no code
// generation. seed0's T kernel (stage0/arm64/t.s) is the same interpreter
// in assembly, and `seed0 PROGRAM.c` with it must behave the same, as must
// `seed0 t.fs PROGRAM.c` with the Forth kernel.
//
// The kernel checks almost nothing; this version checks the rules of T.md
// that it relies on, so that a program that runs here runs the same there:
//   * the T kernel knows a name only by its slot, picked by a hash of its
//     characters; two names of a program must not get the same slot;
//   * the body of an if, else (other than else if) and while is a { } block;
//   * a function is found from its name at the top level, so the definition
//     must be the last time its name appears at the top level;
//   * local variables start with no particular value (here: a poison value).
//
// The program is first split into tokens. Every name is a symbol with a
// value (a variable) and a position (a function: its name token). Variables
// use shallow binding: a call saves the values of the parameter and local
// symbols, sets them and restores them on return. That is why T forbids a
// local with the name of a global variable.

#define _DEFAULT_SOURCE
#include <fcntl.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { T_EOF, T_NUM, T_ID = 3 };
enum { S_START, S_LD, S_ST, S_LDB, S_STB, S_S, S_SYS, S_LONG, S_IF, S_ELSE, S_WHILE, S_RETURN, S_ARGV };
#define NBUILTIN 7                      // start and the built in functions
#define POISON 0x5eed5eed5eed5eedL      // the value of a new local variable

typedef struct { long tk, val; } Tok;   // T_NUM: the value (a string: its address), T_ID: the symbol
typedef struct { char *name; long len, value, pos; unsigned long slot; } Sym;

static Tok *toks, *t;                   // the tokens, the current one
static Sym syms[1 << 16];
static long nsym;
static jmp_buf *retjmp;                 // where `return` goes
static long retval;

static void fail(const char *msg) {
    fprintf(stderr, "tint: %s\n", msg);
    exit(1);
}

// seed0's slot of a name: h = h * K + c, starting with h = 0, then the top
// 24 bits of h * K, where K = 0x100000001b3.
static unsigned long slot(const char *s, long n) {
    unsigned long h = 0;
    for (long i = 0; i < n; i++) h = h * 0x100000001b3UL + (unsigned char)s[i];
    return (h * 0x100000001b3UL) >> 40;
}

static long intern(char *s, long n) {
    unsigned long k = slot(s, n);
    for (long i = 0; i < nsym; i++) {
        if (syms[i].len == n && memcmp(syms[i].name, s, n) == 0) return i;
        if (syms[i].slot == k) fail("two names have the same slot: rename one");
    }
    if (nsym == (1 << 16)) fail("too many names");
    syms[nsym].name = s;
    syms[nsym].len = n;
    syms[nsym].slot = k;
    return nsym++;
}

static int isletter(int c) { return ((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_'; }
static int isdig(int c) { return c >= '0' && c <= '9'; }

// Split the program into tokens.
static void lex(char *p, Tok *o) {
    int c;
    for (;;) {
        c = *p;
        if (c == 0) break;
        if (c <= ' ') { p++; continue; }
        if (c == '#' || (c == '/' && p[1] == '/')) {
            while (*p != '\n') {
                if (*p == 0) fail("a comment must end with a new line");
                p++;
            }
            continue;
        }
        if (isdig(c)) {
            o->val = 0;
            while (isdig(*p)) o->val = o->val * 10 + (*p++ - '0');
            o->tk = T_NUM;
        } else if (isletter(c)) {
            char *s = p;
            while (isletter(*p) || isdig(*p)) p++;
            o->tk = T_ID;
            o->val = intern(s, p - s);
        } else if (c == '\'') {
            o->tk = T_NUM;
            o->val = (unsigned char)p[1];
            p += 3;
        } else if (c == '"') {
            o->tk = T_NUM;
            o->val = (long)++p;
            while (*p != '"') p++;
            *p++ = 0;                   // the string ends here
        } else if (strchr("(){};,=+-*/&|<", c)) {
            o->tk = c;                  // == is two = tokens
            p++;
        } else {
            fail("a character that is not T (seed0 would take it for part of a name)");
        }
        o++;
    }
    o->tk = T_EOF;
}

static int is(long s) { return t->tk == T_ID && t->val == s; }

static void expect(long tk) {
    if (t->tk != tk) fail("syntax error");
    t++;
}

// Skip everything up to the next { and to its matching }.
static void skipgroup(void) {
    long depth = 0;
    while (t->tk != '{') {
        if (t->tk == T_EOF) fail("{ expected");
        t++;
    }
    do {
        if (t->tk == '{') depth++;
        if (t->tk == '}') depth--;
        if (t->tk == T_EOF) fail("unbalanced");
        t++;
    } while (depth);
}

static long expr(void);
static void stmt(void);
static void block(void);

// The parameters and local variables of the function whose name token is
// at pos: swap the symbols' values with vals[]. Returns their number; t is
// then at the first statement.
static long swap(long pos, long *vals, long n) {
    long i = 0;
    t = toks + pos + 1;
    expect('(');
    while (t->tk != ')') {              // ( long a , long b )
        if (!is(S_LONG)) fail("long expected");
        t++;
        if (t->tk != T_ID || i == n) fail("bad parameters");
        long v = syms[t->val].value;
        syms[t->val].value = vals[i];
        vals[i++] = v;
        t++;
        if (t->tk == ',') t++;
    }
    t++;
    expect('{');
    while (is(S_LONG)) {                // long x ;
        t++;
        if (t->tk != T_ID || i == n) fail("bad local variable");
        long v = syms[t->val].value;
        syms[t->val].value = vals[i];
        vals[i++] = v;
        t++;
        expect(';');
    }
    return i;
}

static long call(long s) {
    long args[64];
    long n = 0;
    t++;
    while (t->tk != ')') {
        if (n == 16) fail("too many arguments");
        args[n++] = expr();
        if (t->tk == ',') t++;
    }
    t++;
    switch (s) {                        // the built in functions
    case S_LD: return *(long *)args[0];
    case S_ST: *(long *)args[0] = args[1]; return POISON;
    case S_LDB: return *(unsigned char *)args[0];
    case S_STB: *(unsigned char *)args[0] = (unsigned char)args[1]; return POISON;
    case S_S: return args[0];
    case S_SYS:
        switch (args[0]) {
        case 0: exit((int)args[1]);
        case 1: return read((int)args[1], (void *)args[2], (size_t)args[3]);
        case 2: return write((int)args[1], (void *)args[2], (size_t)args[3]);
        case 3: return args[2] ? open((char *)args[1], O_WRONLY | O_CREAT | O_TRUNC, 0644) : open((char *)args[1], O_RDONLY);
        case 4: return close((int)args[1]);
        default: {
            void *m = mmap(0, (size_t)args[1], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (m == MAP_FAILED) exit(111);
            return (long)m;
        }
        }
    }
    if (!syms[s].pos) fail("undefined function");
    Tok *back = t;
    for (long i = n; i < 64; i++) args[i] = POISON;
    long nparams = 0;
    for (Tok *p = toks + syms[s].pos + 2; p->tk != ')'; p++)
        if (p->tk == T_ID && p->val != S_LONG) nparams++;
    if (nparams != n) fail("wrong number of arguments");
    long nvars = swap(syms[s].pos, args, 64);
    jmp_buf here, *outer = retjmp;
    retjmp = &here;
    retval = 0;
    if (!setjmp(here)) block();
    retjmp = outer;
    long r = retval;
    if (swap(syms[s].pos, args, 64) != nvars) fail("internal error");
    t = back;
    return r;
}

static long unary(void) {
    long v;
    if (t->tk == T_NUM) {
        v = t->val;
        t++;
    } else if (t->tk == '(') {
        t++;
        v = expr();
        expect(')');
    } else if (t->tk == T_ID) {
        long s = t->val;
        t++;
        if (t->tk == '(') v = call(s);
        else v = syms[s].value;
    } else {
        fail("bad expression");
        v = 0;
    }
    return v;
}

static long expr(void) {
    long a = unary();
    long op = t->tk;
    if (!strchr("+-*/&|<=", (int)op) || op == 0) return a;
    t++;
    if (op == '=') expect('=');         // ==
    long b = unary();
    switch (op) {
    case '+': return (long)((unsigned long)a + (unsigned long)b);
    case '-': return (long)((unsigned long)a - (unsigned long)b);
    case '*': return (long)((unsigned long)a * (unsigned long)b);
    case '/': return a / b;
    case '&': return a & b;
    case '|': return a | b;
    case '<': return a < b;
    default: return a == b;
    }
}

// Statements up to the }, then skip it.
static void block(void) {
    while (t->tk != '}') stmt();
    t++;
}

// The body of an if, else or while: a { } block.
static void body(void) {
    expect('{');
    block();
}

static void stmt(void) {
    if (t->tk == '{') {
        t++;
        block();
    } else if (is(S_IF)) {
        t++;
        if (unary()) {
            body();
            while (is(S_ELSE)) {        // skip else { ... } and else if ( ... ) { ... }
                t++;
                skipgroup();
            }
        } else {
            skipgroup();
            if (is(S_ELSE)) {
                t++;
                stmt();
            }
        }
    } else if (is(S_WHILE)) {
        t++;
        Tok *cond = t;
        while (unary()) {
            body();
            t = cond;
        }
        skipgroup();
    } else if (is(S_RETURN)) {
        t++;
        retval = 0;
        if (t->tk != ';') retval = expr();
        longjmp(*retjmp, 1);
    } else if (t->tk == T_ID) {
        long s = t->val;
        t++;
        if (t->tk == '=') {
            t++;
            syms[s].value = expr();
        } else {
            call(s);
        }
        expect(';');
    } else {
        fail("bad statement");
    }
}

// Check the statements of a function body before running anything: the
// body of an if, else (other than else if) and while must be a { } block,
// which is what lets seed0 skip a statement by skipping to the end of the
// next block.
static void check_group(long open, long close) {
    long depth = 0;
    do {
        if (t->tk == open) depth++;
        if (t->tk == close) depth--;
        if (t->tk == T_EOF) fail("unbalanced");
        t++;
    } while (depth);
}

static void check_stmt(void) {
    if (t->tk == '{') {
        t++;
        while (t->tk != '}') check_stmt();
        t++;
    } else if (is(S_IF) || is(S_WHILE)) {
        int isif = is(S_IF);
        t++;
        if (t->tk != '(') fail("( expected");
        check_group('(', ')');
        if (t->tk != '{') fail("the body of an if or while must be a { } block");
        check_stmt();
        if (isif && is(S_ELSE)) {
            t++;
            if (!is(S_IF) && t->tk != '{') fail("the body of an else must be a { } block");
            check_stmt();
        }
    } else {
        while (t->tk != ';') {
            if (t->tk == T_EOF || t->tk == '{' || t->tk == '}') fail("; expected");
            t++;
        }
        t++;
    }
}

int main(int argc, char **argv) {
    static char src[1 << 20];
    if (argc < 2) fail("usage: tint PROGRAM.c [ARGS...]");
    FILE *f = fopen(argv[1], "rb");
    if (!f) fail("cannot open the program");
    if (fread(src, 1, sizeof(src), f) == sizeof(src)) fail("the program must be smaller than 1 MiB");
    fclose(f);
    static const char names[] = "start ld st ldb stb S sys long if else while return argv ";
    for (const char *p = names; *p; p++) {
        const char *s = p;
        while (*p != ' ') p++;
        intern((char *)s, p - s);
    }
    toks = calloc(1 << 20, sizeof(Tok));
    lex(src, toks);
    // the top level: long NAME ;   or   long NAME ( ... ) ;   or   long NAME ( ... ) { ... }
    t = toks;
    while (t->tk != T_EOF) {
        if (t->tk == T_ID && syms[t->val].pos) fail("a name at the top level after its function");
        if (t->tk == T_ID && t->val < NBUILTIN && t->val != S_START) fail("a built in function at the top level");
        if (t->tk == '{') {
            if (t[-1].tk != ')') fail("syntax error");
            Tok *p = t - 1;
            while (p->tk != '(') p--;
            if (p[-1].tk != T_ID) fail("function name expected");
            syms[p[-1].val].pos = p - 1 - toks;
            t++;
            while (is(S_LONG)) t += 3;  // the local variables
            while (t->tk != '}') check_stmt();
            t++;
        } else {
            t++;
        }
    }
    (void)argc;
    syms[S_ARGV].value = (long)(argv + 1);  // argv[0] is the program
    Tok callt[] = {{'(', 0}, {')', 0}};
    t = callt;
    return (int)call(S_START);
}
