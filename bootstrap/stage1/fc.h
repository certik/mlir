/* fc.h -- C runtime for Forth-C programs (stage1/t_cc.c).
 * Allows clang -fwrapv to compile and verify t_cc.c directly as standard C.
 */
#define _DEFAULT_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

static long fc_S[65536], *fc_sp = fc_S;
static long fc_R[65536], *fc_rp = fc_R;
static long fc_V[2097152];

static void push(unsigned long x) { *++fc_sp = (long)x; }
static long pop(void) { return *fc_sp--; }

#define dup fc_dup
static void drop(void) { fc_sp--; }
static void fc_dup(void) { long a = *fc_sp; *++fc_sp = a; }
static void ld(void) { *fc_sp = *(long *)(*fc_sp); }
static void st(void) { long a = pop(), v = pop(); *(long *)a = v; }
static void ldb(void) { *fc_sp = *(unsigned char *)(*fc_sp); }
static void stb(void) { long a = pop(), v = pop(); *(unsigned char *)a = (unsigned char)v; }
static void add(void) { long b = pop(); *fc_sp += b; }
static void and_(void) { long b = pop(); *fc_sp &= b; }
static void mul(void) { long b = pop(); *fc_sp *= b; }
static void div_(void) { long b = pop(); *fc_sp /= b; }
static void lt(void) { long b = pop(); *fc_sp = (*fc_sp < b) ? 1 : 0; }
static void tor(void) { *++fc_rp = pop(); }
static void rfr(void) { push(*fc_rp--); }
static void vars(void) { push((long)fc_V); }

static void sys(void) {
    long c = pop(), b = pop(), a = pop(), n = pop(), r = 0;
    if (n == 0) _exit((int)a);
    else if (n == 1) r = read((int)a, (void *)b, (size_t)c);
    else if (n == 2) r = write((int)a, (const void *)b, (size_t)c);
    else if (n == 3) r = open((const char *)a, O_RDONLY, 0);
    else if (n == 4) r = close((int)a);
    else if (n == 5) r = (long)mmap(0, (size_t)a, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANON, -1, 0);
    push(r);
}

/* Threaded-code execution tokens for compiled T code. */
enum { FC_CALL = 0, FC_DOCOL = 1, FC_RET = 2, FC_LIT = 3, FC_JZ = 4, FC_JMP = 5 };
static long _xt_docol[2] = { FC_DOCOL, 0 };
static long _xt_ret[2]   = { FC_RET, 0 };
static long _xt_lit[2]   = { FC_LIT, 0 };
static long _xt_jz[2]    = { FC_JZ, 0 };
static long _xt_jmp[2]   = { FC_JMP, 0 };

static void exec(void) {
    long *xt = (long *)pop();
    long *base_rp = fc_rp;
    long *ip = 0;
    if (xt[0] == FC_DOCOL) ip = (long *)xt[1];
    else { ((void (*)(void))xt[1])(); return; }
    for (;;) {
        long *w = (long *)(*ip++);
        long op = w[0];
        if (op == FC_CALL) ((void (*)(void))w[1])();
        else if (op == FC_DOCOL) { *++fc_rp = (long)ip; ip = (long *)w[1]; }
        else if (op == FC_RET) { if (fc_rp == base_rp) return; ip = (long *)(*fc_rp--); }
        else if (op == FC_LIT) { push(*ip++); }
        else if (op == FC_JZ) { long t = *ip++; if (!pop()) ip = (long *)t; }
        else if (op == FC_JMP) { ip = (long *)(*ip); }
    }
}

#define _XT_docol _xt_docol
#define _XT_ret   _xt_ret
#define _XT_lit   _xt_lit
#define _XT_jz    _xt_jz
#define _XT_jmp   _xt_jmp

#define XT_PRIM(name) static long _xt_##name[2] = { FC_CALL, (long)name };
#define XT(name) push((long)_xt_##name)

#define VAR(name) static long _v_##name; static void name(void) { push((long)&_v_##name); }
#define FWD(name) void name(void);
#define IF if (pop()) {
#define ELSE } else {
#define THEN }
#define BEGIN while (1) {
#define WHILE if (!pop()) break;
#define REPEAT }
#define ret() return
#define MAIN(fn) int main(int argc, char **argv) { \
    (void)argc; fc_V[0] = (long)&fc_V[16]; push((unsigned long)argv); fn(); return 0; }

void sub(void); void or_(void); void eq(void);
void st_t(void); void stb_t(void); void noop(void);
XT_PRIM(drop) XT_PRIM(ld) XT_PRIM(st) XT_PRIM(ldb) XT_PRIM(stb)
XT_PRIM(add) XT_PRIM(and_) XT_PRIM(mul) XT_PRIM(div_) XT_PRIM(lt)
XT_PRIM(tor) XT_PRIM(rfr) XT_PRIM(sys)
XT_PRIM(sub) XT_PRIM(or_) XT_PRIM(eq) XT_PRIM(st_t) XT_PRIM(stb_t) XT_PRIM(noop)
