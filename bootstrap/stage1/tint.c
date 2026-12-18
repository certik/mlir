// tint.c -- the T interpreter of seed0, in standard C (for development).
//
//     tint PROGRAM.c [ARGS...] < INPUT
//
// Runs the T program (see T.md) directly from its tokens: there is no code
// generation. seed0 (stage0/macos-arm64/seed0.s) contains the same
// interpreter in assembly, and `seed0 PROGRAM.c` must behave the same.
//
// seed0 knows a name only by a 64-bit hash of its characters; this version
// computes the same hash and fails if two names of the program collide.
//
// The program is first split into tokens. Every name is a symbol with a
// value (a variable) and a position (a function: its '(' token). Variables
// use shallow binding: a call saves the values of the parameter and local
// symbols, sets them and restores them on return. That is why T forbids a
// local with the name of a global variable.

#include <fcntl.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { T_EOF, T_NUM, T_STR, T_ID };
enum { S_START, S_LD, S_ST, S_LDB, S_STB, S_SYS, S_LONG, S_IF, S_ELSE, S_WHILE, S_RETURN };

typedef struct { long tk, val; } Tok;   // T_NUM: the value, T_STR: the address, T_ID: the symbol
typedef struct { char *name; long len, value, pos; unsigned long hash; } Sym;

static Tok *toks, *t;                   // the tokens, the current one
static Sym syms[1 << 16];
static long nsym;
static jmp_buf *retjmp;                 // where `return` goes
static long retval;

static void fail(const char *msg) {
    fprintf(stderr, "tint: %s\n", msg);
    exit(1);
}

// seed0's hash of a name: h = h * 0x100000001b3 + c, starting with h = 0.
static unsigned long hash(const char *s, long n) {
    unsigned long h = 0;
    for (long i = 0; i < n; i++) h = h * 0x100000001b3UL + (unsigned char)s[i];
    return h;
}

static long intern(char *s, long n) {
    unsigned long h = hash(s, n);
    for (long i = 0; i < nsym; i++) {
        if (syms[i].len == n && memcmp(syms[i].name, s, n) == 0) return i;
        if (syms[i].hash == h) fail("two names have the same hash");
    }
    syms[nsym].name = s;
    syms[nsym].len = n;
    syms[nsym].hash = h;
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
            while (*p != '\n' && *p != 0) p++;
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
            o->tk = T_STR;
            o->val = (long)++p;
            while (*p != '"') p++;
            *p++ = 0;                   // the string ends here
        } else {
            o->tk = c;                  // == is two = tokens
            p++;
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

// Skip ( ... ) or { ... } at t.
static void skipgroup(void) {
    long depth = 0;
    do {
        if (t->tk == '(' || t->tk == '{') depth++;
        if (t->tk == ')' || t->tk == '}') depth--;
        if (t->tk == T_EOF) fail("unbalanced");
        t++;
    } while (depth);
}

// Skip a statement without running it.
static void skipstmt(void) {
    if (t->tk == '{') {
        skipgroup();
    } else if (is(S_IF)) {
        t++;
        skipgroup();
        skipstmt();
        if (is(S_ELSE)) {
            t++;
            skipstmt();
        }
    } else if (is(S_WHILE)) {
        t++;
        skipgroup();
        skipstmt();
    } else {
        while (t->tk != ';') t++;
        t++;
    }
}

static long expr(void);

static long call(long s) {
    long args[16];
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
    case S_ST: return *(long *)args[0] = args[1];
    case S_LDB: return *(unsigned char *)args[0];
    case S_STB: return *(unsigned char *)args[0] = (unsigned char)args[1];
    case S_SYS:
        switch (args[0]) {
        case 0: exit((int)args[1]);
        case 1: return read((int)args[1], (void *)args[2], (size_t)args[3]);
        case 2: return write((int)args[1], (void *)args[2], (size_t)args[3]);
        case 3: return args[2] ? open((char *)args[1], O_WRONLY | O_CREAT | O_TRUNC, 0644) : open((char *)args[1], O_RDONLY);
        case 4: return close((int)args[1]);
        default: {
            void *m = mmap(0, (size_t)args[1], PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            return m == MAP_FAILED ? 0 : (long)m;
        }
        }
    }
    if (!syms[s].pos) fail("undefined function");
    Tok *back = t;
    long saved[64];
    long nsaved = 0;
    // the parameters: ( long a , long b )
    t = toks + syms[s].pos + 1;
    for (long i = 0; t->tk != ')'; i++) {
        t++;
        if (t->tk != T_ID || i >= n) fail("bad parameters");
        saved[nsaved++] = syms[t->val].value;
        syms[t->val].value = args[i];
        t++;
        if (t->tk == ',') t++;
    }
    t += 2;                             // ) {
    // the local variables: long x ;
    Tok *locals = t;
    while (is(S_LONG)) {
        t++;
        if (nsaved == 64) fail("too many locals");
        saved[nsaved++] = syms[t->val].value;
        syms[t->val].value = 0;
        t += 2;
    }
    jmp_buf here, *outer = retjmp;
    retjmp = &here;
    retval = 0;
    if (!setjmp(here)) {
        while (t->tk != '}') {
            extern void stmt(void);
            stmt();
        }
    }
    retjmp = outer;
    long r = retval;
    // restore the saved values
    nsaved = 0;
    t = toks + syms[s].pos + 1;
    while (t->tk != ')') {
        t++;
        syms[t->val].value = saved[nsaved++];
        t++;
        if (t->tk == ',') t++;
    }
    t = locals;
    while (is(S_LONG)) {
        syms[t[1].val].value = saved[nsaved++];
        t += 3;
    }
    t = back;
    return r;
}

static long unary(void) {
    long v;
    if (t->tk == T_NUM || t->tk == T_STR) {
        v = t->val;
        t++;
    } else if (t->tk == '(') {
        t++;
        if (is(S_LONG)) {               // (long): a cast that does nothing
            t++;
            expect(')');
            return unary();
        }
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
    switch (op) {
    case '+': case '-': case '*': case '/': case '&': case '|': case '<': case '=':
        break;
    default:
        return a;
    }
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

void stmt(void) {
    if (t->tk == '{') {
        t++;
        while (t->tk != '}') stmt();
        t++;
    } else if (is(S_IF)) {
        t++;
        if (unary()) {
            stmt();
            if (is(S_ELSE)) {
                t++;
                skipstmt();
            }
        } else {
            skipstmt();
            if (is(S_ELSE)) {
                t++;
                stmt();
            }
        }
    } else if (is(S_WHILE)) {
        t++;
        Tok *cond = t;
        while (unary()) {
            stmt();
            t = cond;
        }
        skipstmt();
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

int main(int argc, char **argv) {
    static char src[1 << 24];
    if (argc < 2) fail("usage: tint PROGRAM.c [ARGS...]");
    FILE *f = fopen(argv[1], "rb");
    if (!f) fail("cannot open the program");
    fread(src, 1, sizeof(src) - 1, f);
    fclose(f);
    static const char names[] = "start ld st ldb stb sys long if else while return ";
    for (const char *p = names; *p; p++) {
        const char *s = p;
        while (*p != ' ') p++;
        intern((char *)s, p - s);
    }
    toks = calloc(1 << 22, sizeof(Tok));
    lex(src, toks);
    // the top level: long NAME ;   or   long NAME ( ... ) ;   or   long NAME ( ... ) { ... }
    t = toks;
    while (t->tk != T_EOF) {
        t++;
        long s = t->val;
        t++;
        if (t->tk == '(') {
            long pos = t - toks;
            skipgroup();
            if (t->tk == '{') {
                syms[s].pos = pos;
                skipgroup();
            } else {
                expect(';');
            }
        } else {
            expect(';');
        }
    }
    // start(argc, argv): argv[0] is the program
    long a[2] = {argc - 1, (long)(argv + 1)};
    Tok callt[] = {{'(', 0}, {T_NUM, a[0]}, {',', 0}, {T_NUM, a[1]}, {')', 0}};
    t = callt;
    return (int)call(S_START);
}
