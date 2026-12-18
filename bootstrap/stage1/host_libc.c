// host_libc.c -- the VM host functions on top of libc, so that the VM
// programs (cc_s.c, cc0.c, cc1) can also be built with an ordinary C
// compiler. Link it with the program:  cc -o cc_s cc_s.c host_libc.c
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
    return p == MAP_FAILED ? 0 : (char *)p;
}
