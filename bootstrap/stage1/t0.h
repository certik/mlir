/* t0.h -- C runtime for T0 programs (stage1/t1_cc.c).
 * Allows clang -fwrapv to compile and verify t1_cc.c directly as standard C.
 */
#define _DEFAULT_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

static long t0_S[65536], *t0_sp = t0_S;
static long t0_R[65536], *t0_rp = t0_R;
static long t0_code[2097152], *t0_hp = t0_code;
long r0, r1, r2, r3, argv;

static void t0_push(long x) { *++t0_sp = x; }
static long t0_pop(void) { return *t0_sp--; }

static void op_drop(void) { t0_sp--; }
static void op_ld(void)   { *t0_sp = *(long *)(*t0_sp); }
static void op_st(void)   { long a = t0_pop(), v = t0_pop(); *(long *)a = v; }
static void op_add(void)  { long b = t0_pop(); *t0_sp += b; }
static void op_and(void)  { long b = t0_pop(); *t0_sp &= b; }
static void op_mul(void)  { long b = t0_pop(); *t0_sp *= b; }
static void op_lt(void)   { long b = t0_pop(); *t0_sp = (*t0_sp < b) ? 1 : 0; }
static void op_tor(void)  { *++t0_rp = t0_pop(); }
static void op_rfr(void)  { t0_push(*t0_rp--); }
static void op_sub(void)  { long b = t0_pop(); *t0_sp -= b; }
static void op_or(void)   { long b = t0_pop(); *t0_sp |= b; }
static void op_eq(void)   { long b = t0_pop(); *t0_sp = (*t0_sp == b) ? 1 : 0; }
static void op_ldb(void)  { *t0_sp = *(unsigned char *)(*t0_sp); }
static void op_div(void)  { long b = t0_pop(); *t0_sp /= b; }
static void op_st_t(void) { long v = t0_pop(), a = t0_pop(); *(long *)a = v; t0_push(v); }
static void op_stb_t(void){ long v = t0_pop(), a = t0_pop(); *(unsigned char *)a = (unsigned char)v; t0_push(v); }
static void op_noop(void) { }
static void op_sys(void) {
    long c = t0_pop(), b = t0_pop(), a = t0_pop(), n = t0_pop(), r = 0;
    if (n == 0) _exit((int)a);
    else if (n == 1) r = read((int)a, (void *)b, (size_t)c);
    else if (n == 2) r = write((int)a, (const void *)b, (size_t)c);
    else if (n == 3) r = open((const char *)a, O_RDONLY, 0);
    else if (n == 4) r = close((int)a);
    else if (n == 5) r = (long)mmap(0, (size_t)a, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANON, -1, 0);
    t0_push(r);
}

enum { T0_CALL = 0, T0_DOCOL = 1, T0_RET = 2, T0_LIT = 3, T0_JZ = 4 };
static long t0_xts[22][2] = {
    { T0_DOCOL, 0 }, { T0_RET, 0 }, { T0_LIT, 0 }, { T0_JZ, 0 },
    { T0_CALL, (long)op_drop }, { T0_CALL, (long)op_ld },   { T0_CALL, (long)op_st },
    { T0_CALL, (long)op_add },  { T0_CALL, (long)op_and },  { T0_CALL, (long)op_mul },
    { T0_CALL, (long)op_lt },   { T0_CALL, (long)op_tor },  { T0_CALL, (long)op_rfr },
    { T0_CALL, (long)op_sys },  { T0_CALL, (long)op_sub },  { T0_CALL, (long)op_or },
    { T0_CALL, (long)op_eq },   { T0_CALL, (long)op_ldb },  { T0_CALL, (long)op_div },
    { T0_CALL, (long)op_st_t }, { T0_CALL, (long)op_stb_t },{ T0_CALL, (long)op_noop },
};

void b_ld(void)   { r0 = *(long *)r0; }
void b_st(void)   { *(long *)r0 = r1; }
void b_here(void) { r0 = (long)t0_hp; }
void b_emit(void) { *t0_hp++ = r0; }
void b_xt(void)   { r0 = (r0 == 0) ? T0_DOCOL : (long)t0_xts[r0]; }
void b_sys(void) {
    long n = r0, a = r1, b = r2, c = r3, r = 0;
    if (n == 0) _exit((int)a);
    else if (n == 1) r = read((int)a, (void *)b, (size_t)c);
    else if (n == 2) r = write((int)a, (const void *)b, (size_t)c);
    else if (n == 3) r = open((const char *)a, O_RDONLY, 0);
    else if (n == 4) r = close((int)a);
    else if (n == 5) r = (long)mmap(0, (size_t)a, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANON, -1, 0);
    r0 = r;
}
void b_exec(void) {
    long *xt = (long *)r0;
    long *base_rp = t0_rp;
    long *ip = (long *)xt[1];
    for (;;) {
        long *w = (long *)(*ip++);
        long op = w[0];
        if (op == T0_CALL) ((void (*)(void))w[1])();
        else if (op == T0_DOCOL) { *++t0_rp = (long)ip; ip = (long *)w[1]; }
        else if (op == T0_RET) { if (t0_rp == base_rp) return; ip = (long *)(*t0_rp--); }
        else if (op == T0_LIT) { t0_push(*ip++); }
        else if (op == T0_JZ) { long tg = *ip++; if (!t0_pop()) ip = (long *)tg; }
    }
}

void start(void);
int main(int argc, char **av) { (void)argc; argv = (long)(av + 1); start(); return 0; }
