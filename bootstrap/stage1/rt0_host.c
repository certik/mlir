// rt0_host.c -- rt0.c for an ordinary C compiler (development and
// cross-checking only, not part of the bootstrap chain).
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
long rt_read(long fd, char *buf, long n) { return read(fd, buf, n); }
long rt_write(long fd, char *buf, long n) { return write(fd, buf, n); }
long rt_open(char *path, long flags, long mode) { return open(path, flags, mode); }
long rt_close(long fd) { return close(fd); }
void rt_exit(long code) { exit(code); }
char *rt_alloc(long n) { return calloc(1, n ? n : 1); }
