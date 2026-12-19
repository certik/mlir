/* fc.h -- C11 runtime for stage1/t_cc.c (see stage1/FC.md).
 * Allows clang -fwrapv to compile and verify the exact same t_cc.c
 * (zero #ifdefs) that seed0 executes.
 *
 * Kernel 1-char primitives ('a'..'t', zero string table in stage0/kernel.s):
 *   a() vars    b() drop    c jz(0br)   d(x) lit/XT   e() ld(@)    f() st(!)
 *   g() +       h() &       i() *       j() <         k() >r       l() r>
 *   m() sys     n() return  o() exec    p void        q } (end)    r void (fwd)
 *   s IF        t THEN
 * Undefined non-digit words ('(', ')', ';', '{', 'LIT', 'MAIN', '#include')
 * are immediate no-ops in seed0.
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

static void LIT(unsigned long x) { *++fc_sp = (long)x; }
static long pop(void) { return *fc_sp--; }

static void a(void) { LIT((unsigned long)fc_V); }
static void b(void) { fc_sp--; }
static void e(void) { *fc_sp = *(long *)(*fc_sp); }
static void f(void) { long a_ = pop(), v_ = pop(); *(long *)a_ = v_; }
static void g(void) { long b_ = pop(); *fc_sp += b_; }
static void h(void) { long b_ = pop(); *fc_sp &= b_; }
static void i(void) { long b_ = pop(); *fc_sp *= b_; }
static void j(void) { long b_ = pop(); *fc_sp = (*fc_sp < b_) ? 1 : 0; }
static void k(void) { *++fc_rp = pop(); }
static void l(void) { LIT((unsigned long)*fc_rp--); }

static void m(void) {
    long c_ = pop(), b_ = pop(), a_ = pop(), n_ = pop(), r_ = 0;
    if (n_ == 0) _exit((int)a_);
    else if (n_ == 1) r_ = read((int)a_, (void *)b_, (size_t)c_);
    else if (n_ == 2) r_ = write((int)a_, (const void *)b_, (size_t)c_);
    else if (n_ == 3) r_ = b_ ? open((const char *)a_, O_WRONLY | O_CREAT | O_TRUNC, 0644)
                              : open((const char *)a_, O_RDONLY);
    else if (n_ == 4) r_ = close((int)a_);
    else if (n_ == 5) {
        void *p_ = mmap(0, (size_t)a_, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p_ == MAP_FAILED) _exit(111);
        r_ = (long)p_;
    }
    LIT((unsigned long)r_);
}

enum { FC_CALL = 0, FC_DOCOL = 1, FC_RET = 2, FC_LIT = 3, FC_JZ = 4 };
static long _xt_docol[2] = { FC_DOCOL, 0 };
static long _xt_n[2]     = { FC_RET, 0 };
static long _xt_d[2]     = { FC_LIT, 0 };
static long _xt_c[2]     = { FC_JZ, 0 };

static void o(void) {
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
        else if (op == FC_LIT) { LIT((unsigned long)*ip++); }
        else if (op == FC_JZ) { long tg = *ip++; if (!pop()) ip = (long *)tg; }
    }
}

#define dup fc_dup_w
#define p void
#define q }
#define r void
#define d(name) LIT((unsigned long)_xt_##name)
#define s if (pop()) {
#define t }
#define n() return
#define MAIN(fn) int main(int argc, char **argv) { \
    (void)argc; fc_V[0] = (long)&fc_V[20]; LIT((unsigned long)argv); fn(); return 0; }

#define XT_PRIM(name) static long _xt_##name[2] = { FC_CALL, (long)name };
void ldb(void); void div_(void); void sub(void); void or_(void); void eq(void);
void st_t(void); void stb_t(void); void noop(void);
XT_PRIM(b) XT_PRIM(e) XT_PRIM(f) XT_PRIM(g) XT_PRIM(h)
XT_PRIM(i) XT_PRIM(j) XT_PRIM(k) XT_PRIM(l) XT_PRIM(m)
XT_PRIM(ldb) XT_PRIM(div_) XT_PRIM(sub) XT_PRIM(or_) XT_PRIM(eq)
XT_PRIM(st_t) XT_PRIM(stb_t) XT_PRIM(noop)
