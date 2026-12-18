// t.h -- lets an ordinary C compiler build a T program (see T.md):
//     cc -fwrapv -o PROG PROG.c        (PROG.c starts with #include "t.h")
// seed0 itself ignores the #include line (top-level tokens mean nothing to
// it) and has these functions, S and argv built in.
#define _DEFAULT_SOURCE
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

long start();

// the arguments: argv[0] is the program, and the list ends with 0
long argv;

// a string as a number
#define S(s) ((long)(s))

// the word / the byte (0..255) at address a, and storing them
static long ld(long a) { return *(long *)a; }
static void st(long a, long v) { *(long *)a = v; }
static long ldb(long a) { return *(unsigned char *)a; }
static void stb(long a, long v) { *(unsigned char *)a = (unsigned char)v; }

// host function n (see stage0/macos-arm64/loader.s)
static long sys(long n, long a, long b, long c) {
    if (n == 0) exit((int)a);
    if (n == 1) return read((int)a, (void *)b, (size_t)c);
    if (n == 2) return write((int)a, (void *)b, (size_t)c);
    if (n == 3) return b ? open((char *)a, O_WRONLY | O_CREAT | O_TRUNC, 0644) : open((char *)a, O_RDONLY);
    if (n == 4) return close((int)a);
    void *m = mmap(0, (size_t)a, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m == MAP_FAILED) exit(111);
    return (long)m;
}

int main(int c, char **v) {
    argv = (long)v;
    return (int)start();
}
