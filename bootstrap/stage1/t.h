// t.h -- lets an ordinary C compiler build a T program (see T.md):
//     cc -fwrapv -o PROG PROG.c        (PROG.c starts with #include "t.h")
// seed0 itself skips the #include line and has these functions built in.
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

long start(long argc, long argv);

// the word / the byte (0..255) at address a, and storing them
static long ld(long a) { return *(long *)a; }
static long st(long a, long v) { *(long *)a = v; return v; }
static long ldb(long a) { return *(unsigned char *)a; }
static long stb(long a, long v) { *(unsigned char *)a = (unsigned char)v; return v; }

// host function n (see stage0/macos-arm64/seed0.s)
static long sys(long n, long a, long b, long c) {
    if (n == 0) exit((int)a);
    if (n == 1) return read((int)a, (void *)b, (size_t)c);
    if (n == 2) return write((int)a, (void *)b, (size_t)c);
    if (n == 3) return b ? open((char *)a, O_WRONLY | O_CREAT | O_TRUNC, 0644) : open((char *)a, O_RDONLY);
    if (n == 4) return close((int)a);
    void *m = mmap(0, (size_t)a, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return m == MAP_FAILED ? 0 : (long)m;
}

int main(int argc, char **argv) { return (int)start(argc, (long)argv); }
