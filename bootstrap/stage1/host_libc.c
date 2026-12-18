// host_libc.c -- the host functions on top of libc, so that cc0.c and cc1
// can also be built with an ordinary C compiler. Link it with the program:
//     cc -fwrapv -o cc0 cc0.c host_libc.c
// (T programs such as cc_s.c and vm2arm.c use t.h instead.)
#define _DEFAULT_SOURCE
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

long host_exit(long code) { exit((int)code); }
long host_read(long fd, char *buf, long n) { return read((int)fd, buf, (size_t)n); }
long host_write(long fd, char *buf, long n) { return write((int)fd, buf, (size_t)n); }
long host_open(char *path, long mode) {
    if (mode) return open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    return open(path, O_RDONLY);
}
long host_close(long fd) { return close((int)fd); }
char *host_alloc(long n) {
    void *p = mmap(0, (size_t)n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) exit(111);
    return (char *)p;
}
