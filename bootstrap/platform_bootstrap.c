// corec platform layer for the bootstrap: macOS arm64 raw system calls.
//
// The tinyc that cc1 builds (tinyc0) is a flat image run by seed0, so it
// cannot call libSystem. Everything goes through __builtin_syscall6, which
// cc1 compiles to `svc #0x80` (and negates the result on error, so failures
// come back as -errno). Otherwise this follows corec/platform/platform_macos.c.

#include <platform/platform.h>
#include <base/types.h>
#include <base/buddy.h>

#define SYS_exit      1
#define SYS_close     6
#define SYS_munmap    73
#define SYS_mprotect  74
#define SYS_fcntl     92
#define SYS_readv     120
#define SYS_writev    121
#define SYS_mmap      197
#define SYS_lseek     199
#define SYS_open      5

#define PROT_NONE     0
#define PROT_READ     1
#define PROT_WRITE    2
#define MAP_PRIVATE   0x0002
#define MAP_ANONYMOUS 0x1000

#define O_RDONLY 0x0000
#define O_WRONLY 0x0001
#define O_RDWR   0x0002
#define O_CREAT  0x0200
#define O_TRUNC  0x0400
#define F_DUPFD  0

static long sys6(long n, long a, long b, long c, long d, long e, long f) {
    return __builtin_syscall6(n, a, b, c, d, e, f);
}

static uint8_t *heap_base = NULL;
static size_t committed_pages = 0;
static const size_t RESERVED_SIZE = 32ULL << 30;   // 32 GiB, as platform_macos.c

static int stored_argc = 0;
static char **stored_argv = NULL;
static char **stored_envp = NULL;
static size_t stored_environ_count = 0;

typedef struct {
    void *addr;
    size_t size;
    bool in_use;
} MmapHandle;

#define MMAP_HANDLE_CAP 10
static MmapHandle g_mmap_handles[MMAP_HANDLE_CAP];

uint32_t platform_fd_write(int fd, const ciovec_t *iovs, size_t iovs_len, size_t *nwritten) {
    long r = sys6(SYS_writev, fd, (long)iovs, (long)iovs_len, 0, 0, 0);
    if (r < 0) {
        *nwritten = 0;
        return (uint32_t)-r;
    }
    *nwritten = (size_t)r;
    return 0;
}

void platform_exit(int status) {
    sys6(SYS_exit, status, 0, 0, 0, 0, 0);
}

uint64_t platform_clock_ns(void) {
    // Only used for timing reports; the bootstrap does not need a clock.
    return 0;
}

void *platform_heap_base(void) {
    return heap_base;
}

size_t platform_heap_size(void) {
    return committed_pages * PLATFORM_WASM_PAGE_SIZE;
}

void *platform_heap_grow(size_t num_bytes) {
    size_t num_pages = (num_bytes + PLATFORM_WASM_PAGE_SIZE - 1) / PLATFORM_WASM_PAGE_SIZE;
    if (heap_base == NULL) return NULL;
    size_t new_total_pages = committed_pages + num_pages;
    if (new_total_pages * PLATFORM_WASM_PAGE_SIZE > RESERVED_SIZE) return NULL;
    long r = sys6(SYS_mprotect, (long)(heap_base + committed_pages * PLATFORM_WASM_PAGE_SIZE),
                  (long)(num_pages * PLATFORM_WASM_PAGE_SIZE), PROT_READ | PROT_WRITE, 0, 0, 0);
    if (r != 0) return NULL;
    void *old_top = heap_base + committed_pages * PLATFORM_WASM_PAGE_SIZE;
    committed_pages = new_total_pages;
    return old_top;
}

double fast_sqrt(double x) {
    return __builtin_sqrt(x);
}

float fast_sqrtf(float x) {
    return __builtin_sqrtf(x);
}

void platform_init(int argc, char **argv, char **envp) {
    stored_argc = argc;
    stored_argv = argv;
    stored_envp = envp;
    stored_environ_count = 0;
    if (envp) {
        while (envp[stored_environ_count]) stored_environ_count++;
    }
    if (heap_base == NULL) {
        long r = sys6(SYS_mmap, 0, (long)RESERVED_SIZE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (r >= 0) heap_base = (uint8_t *)r;
    }
    buddy_init();
}

platform_fd_t platform_path_open(const char *path, size_t path_len, uint64_t rights, int oflags) {
    int os_flags = 0;
    int has_read = (rights & PLATFORM_RIGHT_FD_READ) != 0;
    int has_write = (rights & PLATFORM_RIGHT_FD_WRITE) != 0;
    (void)path_len;
    if (has_read && has_write) os_flags |= O_RDWR;
    else if (has_write) os_flags |= O_WRONLY;
    else os_flags |= O_RDONLY;
    if (oflags & PLATFORM_O_CREAT) os_flags |= O_CREAT;
    if (oflags & PLATFORM_O_TRUNC) os_flags |= O_TRUNC;
    long fd = sys6(SYS_open, (long)path, os_flags, 0644, 0, 0, 0);
    if (fd < 0) return -1;
    if (fd <= PLATFORM_STDERR_FD) {
        // keep 0, 1 and 2 for the standard streams
        long new_fd = sys6(SYS_fcntl, fd, F_DUPFD, 3, 0, 0, 0);
        sys6(SYS_close, fd, 0, 0, 0, 0, 0);
        if (new_fd < 0) return -1;
        fd = new_fd;
    }
    return (platform_fd_t)fd;
}

int platform_fd_close(platform_fd_t fd) {
    long r = sys6(SYS_close, fd, 0, 0, 0, 0, 0);
    return r < 0 ? (int)-r : 0;
}

int platform_fd_read(platform_fd_t fd, const iovec_t *iovs, size_t iovs_len, size_t *nread) {
    long r = sys6(SYS_readv, fd, (long)iovs, (long)iovs_len, 0, 0, 0);
    if (r < 0) {
        *nread = 0;
        return (int)-r;
    }
    *nread = (size_t)r;
    return 0;
}

int platform_fd_seek(platform_fd_t fd, int64_t offset, int whence, uint64_t *newoffset) {
    long r = sys6(SYS_lseek, fd, offset, whence, 0, 0, 0);
    if (r < 0) {
        *newoffset = 0;
        return (int)-r;
    }
    *newoffset = (uint64_t)r;
    return 0;
}

int platform_fd_tell(platform_fd_t fd, uint64_t *offset) {
    long r = sys6(SYS_lseek, fd, 0, PLATFORM_SEEK_CUR, 0, 0, 0);
    if (r < 0) {
        *offset = 0;
        return (int)-r;
    }
    *offset = (uint64_t)r;
    return 0;
}

int platform_args_sizes_get(size_t *argc, size_t *argv_buf_size) {
    *argc = (size_t)stored_argc;
    size_t total = 0;
    for (int i = 0; i < stored_argc; i++) {
        const char *a = stored_argv[i];
        while (*a++) total++;
        total++;
    }
    *argv_buf_size = total;
    return 0;
}

int platform_args_get(char **argv, char *argv_buf) {
    char *p = argv_buf;
    for (int i = 0; i < stored_argc; i++) {
        argv[i] = p;
        const char *s = stored_argv[i];
        while (*s) *p++ = *s++;
        *p++ = '\0';
    }
    return 0;
}

int platform_environ_sizes_get(size_t *environ_count, size_t *environ_buf_size) {
    *environ_count = stored_environ_count;
    size_t total = 0;
    for (size_t i = 0; i < stored_environ_count; i++) {
        const char *e = stored_envp[i];
        while (*e++) total++;
        total++;
    }
    *environ_buf_size = total;
    return 0;
}

int platform_environ_get(char **environ, char *environ_buf) {
    char *p = environ_buf;
    for (size_t i = 0; i < stored_environ_count; i++) {
        environ[i] = p;
        const char *s = stored_envp[i];
        while (*s) *p++ = *s++;
        *p++ = '\0';
    }
    return 0;
}

bool platform_read_file_mmap(const char *filename, uint64_t *out_handle, void **out_data, size_t *out_size) {
    if (!filename || !out_handle || !out_data || !out_size) return false;
    *out_handle = 0;
    *out_data = NULL;
    *out_size = 0;
    long fd = sys6(SYS_open, (long)filename, O_RDONLY, 0, 0, 0, 0);
    if (fd < 0) return false;
    long end = sys6(SYS_lseek, fd, 0, PLATFORM_SEEK_END, 0, 0, 0);
    if (end < 0 || sys6(SYS_lseek, fd, 0, PLATFORM_SEEK_SET, 0, 0, 0) < 0) {
        sys6(SYS_close, fd, 0, 0, 0, 0, 0);
        return false;
    }
    if (end == 0) {
        sys6(SYS_close, fd, 0, 0, 0, 0, 0);
        return true;
    }
    long addr = sys6(SYS_mmap, 0, end, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    sys6(SYS_close, fd, 0, 0, 0, 0, 0);
    if (addr < 0) return false;
    int slot = -1;
    for (int i = 0; i < MMAP_HANDLE_CAP; i++) {
        if (!g_mmap_handles[i].in_use) {
            slot = i;
            break;
        }
    }
    if (slot == -1) {
        sys6(SYS_munmap, addr, end, 0, 0, 0, 0);
        return false;
    }
    g_mmap_handles[slot].addr = (void *)addr;
    g_mmap_handles[slot].size = (size_t)end;
    g_mmap_handles[slot].in_use = true;
    *out_handle = (uint64_t)(slot + 1);
    *out_data = (void *)addr;
    *out_size = (size_t)end;
    return true;
}

void platform_file_unmap(uint64_t handle) {
    if (handle == 0) return;
    uint64_t idx = handle - 1;
    if (idx >= MMAP_HANDLE_CAP) return;
    MmapHandle *h = &g_mmap_handles[idx];
    if (!h->in_use) return;
    if (h->addr && h->size > 0) sys6(SYS_munmap, (long)h->addr, (long)h->size, 0, 0, 0, 0);
    h->addr = NULL;
    h->size = 0;
    h->in_use = false;
}

int app_main();

// cc1's start up code calls main(argc, argv, envp).
int main(int argc, char **argv, char **envp) {
    platform_init(argc, argv, envp);
    int status = app_main();
    platform_exit(status);
    return status;
}
