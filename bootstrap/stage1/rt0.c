// rt0.c -- the C0 run time: the only code that talks to the kernel.
//
// Prepended to every C0 program compiled by cc0. `__syscall(n, a..f)` is a
// cc0 builtin: x16 = n, x0..x5 = a..f, `svc #0x80`, and it returns -errno
// when the kernel reports an error. rt0_host.c implements the same functions
// with libc so that C0 programs can also be built with an ordinary compiler.

long rt_read(long fd, char *buf, long n) { return __syscall(3, fd, buf, n, 0, 0, 0); }
long rt_write(long fd, char *buf, long n) { return __syscall(4, fd, buf, n, 0, 0, 0); }
long rt_open(char *path, long flags, long mode) { return __syscall(5, path, flags, mode, 0, 0, 0); }
long rt_close(long fd) { return __syscall(6, fd, 0, 0, 0, 0, 0); }
void rt_exit(long code) { __syscall(1, code, 0, 0, 0, 0, 0); }

char *rt_heap;
long rt_heap_left;

// Zero-filled memory that is never freed.
char *rt_alloc(long n) {
    char *p;
    n = (n + 15) & ~15;
    if (n > rt_heap_left) {
        // mmap(0, 1 GiB or more, PROT_READ|PROT_WRITE, MAP_ANON|MAP_PRIVATE, -1, 0)
        rt_heap_left = 1073741824;
        if (n > rt_heap_left) rt_heap_left = n;
        rt_heap = (char *)__syscall(197, 0, rt_heap_left, 3, 4098, -1, 0);
        if ((long)rt_heap < 0) { rt_write(2, "rt_alloc: out of memory\n", 24); rt_exit(1); }
    }
    p = rt_heap;
    rt_heap = rt_heap + n;
    rt_heap_left = rt_heap_left - n;
    return p;
}
