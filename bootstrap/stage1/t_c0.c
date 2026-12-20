// t_c0.c -- C0 shim for T builtins (ld, st, ldb, stb, sys, S, argv, main).
// Prepended before cc0.c + cc0_<arch>.c so cc0 (written in T) can compile
// itself into a native image run by seed0.
void host_exit(long code);
long host_read(long fd, char *buf, long n);
long host_write(long fd, char *buf, long n);
long host_open(char *path, long w);
long host_close(long fd);
char *host_alloc(long n);
long start();
long argv;
long S(char *s) { return (long)s; }
long ld(long a) { long *p; p = (long *)a; return *p; }
void st(long a, long v) { long *p; p = (long *)a; *p = v; }
long ldb(long a) { char *p; p = (char *)a; return *p & 255; }
void stb(long a, long v) { char *p; p = (char *)a; *p = v; }
long sys(long n, long a, long b, long c) {
    if (n == 0) { host_exit(a); return 0; }
    if (n == 1) return host_read(a, (char *)b, c);
    if (n == 2) return host_write(a, (char *)b, c);
    if (n == 3) return host_open((char *)a, b);
    if (n == 4) return host_close(a);
    return (long)host_alloc(a);
}
int main(int c, char **v) {
    argv = (long)v;
    return start();
}
