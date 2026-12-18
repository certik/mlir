// Minimal output support for the cc1 tests; works with cc1 and a host compiler.
#ifdef __CC1_BOOTSTRAP__
typedef __builtin_va_list va_list;
#define va_start(ap, x) __builtin_va_start(ap, x)
#define va_arg(ap, t) __builtin_va_arg(ap, t)
#define va_end(ap) __builtin_va_end(ap)
static long sys_write(int fd, const char *p, long n) { return __builtin_syscall6(4, fd, (long)p, n, 0, 0, 0); }
static void sys_exit(int c) { __builtin_syscall6(1, c, 0, 0, 0, 0, 0); }
#else
#include <stdarg.h>
#include <unistd.h>
#include <stdlib.h>
static long sys_write(int fd, const char *p, long n) { return write(fd, p, n); }
static void sys_exit(int c) { exit(c); }
#endif

static char outbuf[65536];
static int outlen;
static void flush(void) { sys_write(1, outbuf, outlen); outlen = 0; }
static void putch(char c) { if (outlen == sizeof(outbuf)) flush(); outbuf[outlen++] = c; }
static void puts0(const char *s) { while (*s) putch(*s++); }
static void putu(unsigned long v, int base) {
    char b[32]; int n = 0;
    do { b[n++] = "0123456789abcdef"[v % base]; v /= base; } while (v);
    while (n) putch(b[--n]);
}
static void putd(long v) { if (v < 0) { putch('-'); putu(-(unsigned long)v, 10); } else putu(v, 10); }
static void putf(double d) {
    // fixed 6 digits
    if (d < 0) { putch('-'); d = -d; }
    unsigned long ip = (unsigned long)d;
    putu(ip, 10);
    putch('.');
    double f = d - (double)ip;
    for (int i = 0; i < 6; i++) { f = f * 10; int dg = (int)f; putch('0' + dg); f -= dg; }
}
static void pf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    for (const char *p = fmt; *p; p++) {
        if (*p != '%') { putch(*p); continue; }
        p++;
        int is_long = 0;
        while (*p == 'l') { is_long = 1; p++; }
        switch (*p) {
        case 'd': if (is_long) putd(va_arg(ap, long)); else putd(va_arg(ap, int)); break;
        case 'u': if (is_long) putu(va_arg(ap, unsigned long), 10); else putu(va_arg(ap, unsigned), 10); break;
        case 'x': if (is_long) putu(va_arg(ap, unsigned long), 16); else putu(va_arg(ap, unsigned), 16); break;
        case 's': puts0(va_arg(ap, char *)); break;
        case 'c': putch(va_arg(ap, int)); break;
        case 'f': putf(va_arg(ap, double)); break;
        case '%': putch('%'); break;
        default: putch('?'); break;
        }
    }
    va_end(ap);
}
static int g_fail;
static int g_count;
#define ASSERT(expected, actual) do { long e_ = (expected), a_ = (actual); g_count++; \
    if (e_ != a_) { g_fail++; pf("FAIL %s:%d: %s => %ld, expected %ld\n", __FILE__, __LINE__, #actual, a_, e_); } } while (0)
static int done(void) { pf("%d tests, %d failures\n", g_count, g_fail); flush(); return g_fail != 0; }
