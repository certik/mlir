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

static void _(unsigned long x) { *++fc_sp = (long)x; }
static long pop(void) { return *fc_sp--; }

static void a(void) { fc_sp--; }
static void b(void) { long x_ = *fc_sp; *++fc_sp = x_; }
static void f(void) { *fc_sp = *(long *)(*fc_sp); }
static void g(void) { long a_ = pop(), v_ = pop(); *(long *)a_ = v_; }
static void h(void) { *fc_sp = *(unsigned char *)(*fc_sp); }
static void i(void) { long a_ = pop(), v_ = pop(); *(unsigned char *)a_ = (unsigned char)v_; }
static void j(void) { long b_ = pop(); *fc_sp += b_; }
static void k(void) { long b_ = pop(); *fc_sp &= b_; }
static void l(void) { long b_ = pop(); *fc_sp *= b_; }
static void m(void) { long b_ = pop(); *fc_sp /= b_; }
static void n(void) { long b_ = pop(); *fc_sp = (*fc_sp < b_) ? 1 : 0; }
static void o(void) { *++fc_rp = pop(); }
static void p(void) { _((unsigned long)*fc_rp--); }
static void r(void) { _((unsigned long)fc_V); }

static void q(void) {
    long c_ = pop(), b_ = pop(), a_ = pop(), n_ = pop(), r_ = 0;
    if (n_ == 0) _exit((int)a_);
    else if (n_ == 1) r_ = read((int)a_, (void *)b_, (size_t)c_);
    else if (n_ == 2) r_ = write((int)a_, (const void *)b_, (size_t)c_);
    else if (n_ == 3) r_ = open((const char *)a_, O_RDONLY, 0);
    else if (n_ == 4) r_ = close((int)a_);
    else if (n_ == 5) r_ = (long)mmap(0, (size_t)a_, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANON, -1, 0);
    _((unsigned long)r_);
}

enum { FC_CALL = 0, FC_DOCOL = 1, FC_RET = 2, FC_LIT = 3, FC_JZ = 4, FC_JMP = 5 };
static long _xt_docol[2] = { FC_DOCOL, 0 };
static long _xt_s[2]     = { FC_RET, 0 };
static long _xt_e[2]     = { FC_LIT, 0 };
static long _xt_c[2]     = { FC_JZ, 0 };
static long _xt_d[2]     = { FC_JMP, 0 };

static void t(void) {
    long *xt = (long *)pop();
    long *base_rp = fc_rp;
    long *ip = 0;
    if (xt[0] == FC_DOCOL) ip = (long *)xt[1];
    else { ((void (*)(void))xt[1])(); return; }
    for (;;) {
        long *w_ = (long *)(*ip++);
        long op = w_[0];
        if (op == FC_CALL) ((void (*)(void))w_[1])();
        else if (op == FC_DOCOL) { *++fc_rp = (long)ip; ip = (long *)w_[1]; }
        else if (op == FC_RET) { if (fc_rp == base_rp) return; ip = (long *)(*fc_rp--); }
        else if (op == FC_LIT) { _((unsigned long)*ip++); }
        else if (op == FC_JZ) { long tg = *ip++; if (!pop()) ip = (long *)tg; }
        else if (op == FC_JMP) { ip = (long *)(*ip); }
    }
}

#define dup fc_dup_w
#define u void
#define v(name) static long _v_##name; static void name(void) { _((unsigned long)&_v_##name); }
#define w(name) void name(void);
#define x(name) _((unsigned long)_xt_##name)
#define y if (pop()) {
#define z }
#define s() return

#define XT_PRIM(name) static long _xt_##name[2] = { FC_CALL, (long)name };
void drop(void); void ld(void); void st(void); void ldb(void); void stb(void);
void add(void); void and_(void); void mul(void); void div_(void); void lt(void);
void sys(void); void sub(void); void or_(void); void eq(void);
void st_t(void); void stb_t(void); void noop(void); void run(void);
XT_PRIM(drop) XT_PRIM(ld) XT_PRIM(st) XT_PRIM(ldb) XT_PRIM(stb)
XT_PRIM(add) XT_PRIM(and_) XT_PRIM(mul) XT_PRIM(div_) XT_PRIM(lt)
XT_PRIM(o) XT_PRIM(p) XT_PRIM(sys)
XT_PRIM(sub) XT_PRIM(or_) XT_PRIM(eq) XT_PRIM(st_t) XT_PRIM(stb_t) XT_PRIM(noop)

int main(int argc, char **argv) {
    (void)argc; fc_V[0] = (long)&fc_V[16]; _((unsigned long)argv); run(); return 0;
}
