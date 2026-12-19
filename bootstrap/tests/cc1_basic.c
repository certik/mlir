#include "cc1_prelude.h"

struct P { int x; long y; char c; };
struct Q { struct P p; int arr[3]; };
union U { int i; char c[4]; long l; };
typedef struct { short a; unsigned char b; } T;
enum Color { RED, GREEN = 5, BLUE, NEG = -3 };

int gi = 7;
long gl[4] = {1, 2, 3};
char gs[] = "abc";
char *gp = "xyz";
int *gip = &gi;
struct P gpt = {.y = 10, .x = 3};
struct Q gq = {{1, 2, 3}, {4, 5}};
int garr2[2][3] = {{1, 2, 3}, {4, 5, 6}};
static int sfn(int x) { return x * 2; }
int (*gfp)(int) = sfn;
const char *names[] = {"zero", "one", "two"};
struct { int a; int b[]; } *flexp;
double gd = 1.5;
float gf = 2.25f;
unsigned long gul = 0xffffffffffffffffUL;
int gtent;
int gtent;

int add(int a, int b) { return a + b; }
long sum(int n, ...) {
    va_list ap;
    va_start(ap, n);
    long s = 0;
    for (int i = 0; i < n; i++) s += va_arg(ap, long);
    va_end(ap);
    return s;
}
struct P mkp(int x, long y) { struct P p = {x, y, 'q'}; return p; }
long takep(struct P p, int k) { return p.x + p.y + p.c + k; }
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
double dmul(double a, double b) { return a * b; }
float fadd(float a, float b) { return a + b; }
int sw(int x) {
    switch (x) {
    case 1: return 10;
    case 2:
    case 3: return 20;
    case 4 ... 6: return 30;
    default: return -1;
    }
}
int gotof(int n) {
    int s = 0;
again:
    s += n;
    n--;
    if (n > 0) goto again;
    return s;
}
static int counter(void) { static int c = 100; return c++; }
#define STR(x) #x
#define CAT(a, b) a##b
#define VA(fmt, ...) sum(3 __VA_OPT__(,) __VA_ARGS__)
#define GEN(x) _Generic((x), int: 1, long: 2, double: 3, char *: 4, default: 0)

long g_u1 = 0u - 1;
long g_u2 = 65536u * 65536u;
unsigned long g_u3 = -1u;
long g_u4 = 0xffffffffu + 1u;
_Bool g_b1 = 2;
_Bool g_b2 = 256;
int g_f2i = 3.7;
struct BigS { char pad[4200]; int tail; };
int take_big(struct BigS s) { return s.tail; }
__attribute__((weak)) int weak_overridden(void) { return 1; }
int weak_overridden(void) { return 2; }

int main(void) {
    ASSERT(3, add(1, 2));
    ASSERT(55, fib(10));
    ASSERT(7, gi);
    ASSERT(3, gl[2]);
    ASSERT(0, gl[3]);
    ASSERT(98, gs[1]);
    ASSERT(4, sizeof(gs));
    ASSERT('y', gp[1]);
    ASSERT(7, *gip);
    ASSERT(3, gpt.x);
    ASSERT(10, gpt.y);
    ASSERT(2, gq.p.y);
    ASSERT(5, gq.arr[1]);
    ASSERT(0, gq.arr[2]);
    ASSERT(6, garr2[1][2]);
    ASSERT(8, gfp(4));
    ASSERT('w', names[2][1]);
    ASSERT(24, sizeof(struct P));
    ASSERT(8, sizeof(union U));
    ASSERT(4, sizeof(T));
    ASSERT(6, BLUE);
    ASSERT(-3, NEG);
    ASSERT(60, sum(3, 10L, 20L, 30L));
    struct P p = mkp(4, 5);
    ASSERT(4, p.x);
    ASSERT(5, p.y);
    ASSERT('q', p.c);
    ASSERT(4 + 5 + 'q' + 1, takep(p, 1));
    ASSERT(4 + 5 + 'q' + 2, takep(mkp(4, 5), 2));
    ASSERT(10, sw(1));
    ASSERT(20, sw(3));
    ASSERT(30, sw(5));
    ASSERT(-1, sw(9));
    ASSERT(15, gotof(5));
    ASSERT(100, counter());
    ASSERT(101, counter());
    char c = 255;
    ASSERT(-1, c);
    unsigned char uc = 255;
    ASSERT(255, uc);
    short s = 65535;
    ASSERT(-1, s);
    unsigned u = -1;
    ASSERT(4294967295, u);
    ASSERT(1, u > 5);
    ASSERT(0, -1 < u);
    ASSERT(1, gul == -1);
    ASSERT(0x7fffffffffffffff, gul >> 1);
    ASSERT(-1, -8 >> 3);
    ASSERT(2, 17 % 5);
    ASSERT(-2, -17 % 5);
    ASSERT(-3, -17 / 5);
    ASSERT(1, (unsigned)-1 / 4294967295u);
    int a[10];
    for (int i = 0; i < 10; i++) a[i] = i * i;
    ASSERT(81, a[9]);
    int *ip = a + 3;
    ASSERT(9, *ip);
    ASSERT(16, ip[1]);
    ASSERT(6, &a[9] - ip);
    ip++;
    ASSERT(16, *ip);
    ASSERT(25, *++ip);
    ASSERT(25, *ip++);
    ASSERT(36, *ip);
    union U un;
    un.l = 0;
    un.i = 0x01020304;
    ASSERT(4, un.c[0]);
    T t = {.b = 200, .a = -2};
    ASSERT(200, t.b);
    ASSERT(-2, t.a);
    ASSERT(1, GEN(1));
    ASSERT(2, GEN(1L));
    ASSERT(3, GEN(1.0));
    ASSERT(4, GEN(gp));
    ASSERT(0, GEN('a' == 1 ? (short)1 : (short)2) == 0 ? 0 : 1 - 1);
    ASSERT(60, VA("x", 10L, 20L, 30L));
    ASSERT('b', STR(abc)[1]);
    int CAT(xy, z) = 5;
    ASSERT(5, xyz);
    double d = dmul(1.5, 4.0);
    ASSERT(6, (int)d);
    ASSERT(1, d == 6.0);
    ASSERT(1, d > 5.9 && d < 6.1);
    float f = fadd(1.25f, 2.5f);
    ASSERT(375, (int)(f * 100));
    ASSERT(150, (int)(gd * 100));
    ASSERT(225, (int)(gf * 100));
    ASSERT(-7, (int)-7.9);
    ASSERT(3, (long)(double)3L);
    double big = 18446744073709551615.0;
    ASSERT(1, big > 1e19);
    unsigned long ul = (unsigned long)1e19;
    ASSERT(1, ul == 10000000000000000000UL);
    ASSERT(1, (double)ul == 1e19);
    ASSERT(5, ({ int z = 2; z + 3; }));
    int x = 3, y = 4;
    x += y *= 2;
    ASSERT(11, x);
    ASSERT(8, y);
    x <<= 2;
    ASSERT(44, x);
    ASSERT(1, !0);
    ASSERT(0, !5);
    ASSERT(-6, ~5);
    ASSERT(1, 2 && 3);
    ASSERT(0, 0 && (1 / 0));
    ASSERT(1, 1 || (1 / 0));
    ASSERT(4, 1 ? 4 : 5);
    ASSERT(7, 0 ?: 7);
    struct P *pp = &p;
    pp->x = 99;
    ASSERT(99, p.x);
    ASSERT(8, __builtin_offsetof(struct P, y));
    ASSERT(3, __builtin_ctzll(8));
    ASSERT(3, (int)__builtin_sqrt(9.0));
    int cnt = 0;
    for (int i = 0; i < 100; i++) {
        if (i % 2) continue;
        if (i > 50) break;
        cnt++;
    }
    ASSERT(26, cnt);
    int k = 0;
    do { k++; } while (k < 10);
    ASSERT(10, k);
    while (k > 0) k -= 3;
    ASSERT(-2, k);
    struct P parr[3] = {[1] = {.x = 5}, [2].y = 7};
    ASSERT(5, parr[1].x);
    ASSERT(7, parr[2].y);
    ASSERT(0, parr[0].x);
    int *cl = (int[]){1, 2, 3};
    ASSERT(3, cl[2]);
    struct P cp = (struct P){.x = 1, .y = 2};
    ASSERT(2, cp.y);
    char str[10] = "hi";
    ASSERT('i', str[1]);
    ASSERT(0, str[5]);
    ASSERT(10, sizeof(str));
    long longs[] = {1, 2, 3, 4, 5};
    ASSERT(40, sizeof(longs));
    ASSERT(0x41, '\x41');
    ASSERT(10, '\n');
    ASSERT(5, 0b101);
    ASSERT(8, 010);
    ASSERT(2, sizeof("a"));
    ASSERT(1, "ab" "cd"[3] == 'd');
    // Issue #560 regression tests
    ASSERT(4294967295L, g_u1);
    ASSERT(0, g_u2);
    ASSERT(4294967295UL, g_u3);
    ASSERT(0, g_u4);
    ASSERT(1, g_b1 == 1);
    ASSERT(1, g_b2 == 1);
    ASSERT(3, g_f2i);
    {
        int sw1 = 0, sw2 = 0;
        switch ((unsigned)-1) { case -1: sw1 = 1; break; }
        switch ((int)-1) { case 0xffffffffu: sw2 = 1; break; }
        ASSERT(1, sw1);
        ASSERT(1, sw2);
    }
    {
        unsigned xu = 3000000000u;
        ASSERT(4, sizeof(3000000000u));
        ASSERT(1705032704u, xu + 3000000000u);
        ASSERT(1294967295u, ~3000000000u);
    }
    {
        struct BigS bs;
        bs.tail = 77;
        ASSERT(77, take_big(bs));
    }
    ASSERT(2, weak_overridden());
    {
        _Bool b = 1;
        ASSERT(1, b++);
        ASSERT(1, b);
        b = 0;
        ASSERT(0, b--);
        ASSERT(1, b);
    }
#if -1 > 0u
    ASSERT(1, 1);
#else
    ASSERT(1, 0);
#endif
#if 0 && (1 / 0)
    ASSERT(1, 0);
#endif
#if 1 || (1 / 0)
    ASSERT(1, 1);
#else
    ASSERT(1, 0);
#endif
#if (1 ? 7 : (1 / 0)) == 7
    ASSERT(1, 1);
#else
    ASSERT(1, 0);
#endif
    flush();
    return done();
}
