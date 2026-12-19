// corec platform layer for the bootstrap, on top of the host functions.
//
// The tinyc that cc1 builds (tinyc0) is a flat image run by seed0, which
// gives it only the six host functions (see stage0/README.md and stage0/*/loader.s):
// exit, read, write, open (read, or write+create+truncate), close and alloc.
// cc1 compiles calls to host_* into calls through the table. This file is
// the same on every operating system:
//   * the heap is one large zeroed host_alloc() block;
//   * a file opened for reading is read completely into memory, and reads,
//     seeks and "mmaps" are served from that copy (fds >= MEMFD_BASE);
//   * a file opened for writing is a host file (writes only);
//   * the environment is empty and the clock always reads 0.

#include <platform/platform.h>
#include <base/types.h>
#include <base/buddy.h>

long host_exit(long code);
long host_read(long fd, char *buf, long n);
long host_write(long fd, char *buf, long n);
long host_open(char *path, long mode);
long host_close(long fd);
char *host_alloc(long n);

#define EBADF  9
#define EIO    5
#define EINVAL 22
#define ESPIPE 29

static uint8_t *heap_base = NULL;
static size_t heap_reserved = 0;
static size_t committed_pages = 0;

static int stored_argc = 0;
static char **stored_argv = NULL;

// Files read into memory.
#define MEMFD_BASE 1000000
#define MEMFD_CAP 4096
typedef struct {
    char *data;
    size_t size;
    size_t pos;
    bool in_use;
} MemFile;
static MemFile g_memfiles[MEMFD_CAP];

static MemFile *memfile(platform_fd_t fd) {
    if (fd < MEMFD_BASE || fd >= MEMFD_BASE + MEMFD_CAP) return NULL;
    MemFile *m = &g_memfiles[fd - MEMFD_BASE];
    return m->in_use ? m : NULL;
}

// Read the whole file into memory: its index in g_memfiles, or -1.
static int memfile_load(const char *path) {
    int slot = -1;
    for (int i = 0; i < MEMFD_CAP; i++) {
        if (!g_memfiles[i].in_use) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return -1;
    long fd = host_open((char *)path, 0);
    if (fd < 0) return -1;
    size_t cap = 1 << 20;
    size_t size = 0;
    char *data = host_alloc((long)cap);
    for (;;) {
        if (data == NULL) {
            host_close(fd);
            return -1;
        }
        if (size == cap) {
            char *bigger = host_alloc((long)(2 * cap));
            if (bigger) {
                for (size_t i = 0; i < size; i++) bigger[i] = data[i];
            }
            data = bigger;
            cap = 2 * cap;
            continue;
        }
        long r = host_read(fd, data + size, (long)(cap - size));
        if (r < 0) {
            host_close(fd);
            return -1;
        }
        if (r == 0) break;
        size += (size_t)r;
    }
    host_close(fd);
    g_memfiles[slot].data = data;
    g_memfiles[slot].size = size;
    g_memfiles[slot].pos = 0;
    g_memfiles[slot].in_use = true;
    return slot;
}

uint32_t platform_fd_write(int fd, const ciovec_t *iovs, size_t iovs_len, size_t *nwritten) {
    *nwritten = 0;
    if (memfile(fd)) return EBADF;
    for (size_t i = 0; i < iovs_len; i++) {
        const char *p = (const char *)iovs[i].buf;
        size_t n = iovs[i].buf_len;
        while (n > 0) {
            long r = host_write(fd, (char *)p, (long)n);
            if (r <= 0) return r < 0 ? (uint32_t)-r : EIO;
            p += r;
            n -= (size_t)r;
            *nwritten += (size_t)r;
        }
    }
    return 0;
}

void platform_exit(int status) {
    host_exit(status);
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
    if (new_total_pages * PLATFORM_WASM_PAGE_SIZE > heap_reserved) return NULL;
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
    (void)envp;
    stored_argc = argc;
    stored_argv = argv;
    if (heap_base == NULL) {
        // The host memory is only touched when used: ask for a lot.
        heap_reserved = 32ULL << 30;
        while (heap_reserved >= (256ULL << 20)) {
            heap_base = (uint8_t *)host_alloc((long)heap_reserved);
            if (heap_base) break;
            heap_reserved /= 2;
        }
        if (heap_base == NULL) heap_reserved = 0;
    }
    buddy_init();
}

platform_fd_t platform_path_open(const char *path, size_t path_len, uint64_t rights, int oflags) {
    (void)path_len;
    if (rights & PLATFORM_RIGHT_FD_WRITE) {
        // only "create or truncate, then write" is supported
        if ((rights & PLATFORM_RIGHT_FD_READ) || !(oflags & PLATFORM_O_CREAT) || !(oflags & PLATFORM_O_TRUNC)) return -1;
        long fd = host_open((char *)path, 1);
        if (fd < 0 || fd >= MEMFD_BASE) return -1;
        return (platform_fd_t)fd;
    }
    int slot = memfile_load(path);
    if (slot < 0) return -1;
    return (platform_fd_t)(MEMFD_BASE + slot);
}

int platform_fd_close(platform_fd_t fd) {
    MemFile *m = memfile(fd);
    if (m) {
        m->in_use = false;     // the memory is not given back
        return 0;
    }
    long r = host_close(fd);
    return r < 0 ? (int)-r : 0;
}

int platform_fd_read(platform_fd_t fd, const iovec_t *iovs, size_t iovs_len, size_t *nread) {
    *nread = 0;
    MemFile *m = memfile(fd);
    for (size_t i = 0; i < iovs_len; i++) {
        char *p = (char *)iovs[i].iov_base;
        size_t n = iovs[i].iov_len;
        if (m) {
            size_t left = m->size - m->pos;
            if (n > left) n = left;
            for (size_t k = 0; k < n; k++) p[k] = m->data[m->pos + k];
            m->pos += n;
            *nread += n;
            continue;
        }
        long r = host_read(fd, p, (long)n);
        if (r < 0) return (int)-r;
        *nread += (size_t)r;
        if ((size_t)r < n) break;
    }
    return 0;
}

int platform_fd_seek(platform_fd_t fd, int64_t offset, int whence, uint64_t *newoffset) {
    *newoffset = 0;
    MemFile *m = memfile(fd);
    if (!m) return ESPIPE;
    int64_t base = 0;
    if (whence == PLATFORM_SEEK_CUR) base = (int64_t)m->pos;
    else if (whence == PLATFORM_SEEK_END) base = (int64_t)m->size;
    else if (whence != PLATFORM_SEEK_SET) return EINVAL;
    if (base + offset < 0) return EINVAL;
    m->pos = (size_t)(base + offset);
    if (m->pos > m->size) m->pos = m->size;
    *newoffset = (uint64_t)m->pos;
    return 0;
}

int platform_fd_tell(platform_fd_t fd, uint64_t *offset) {
    return platform_fd_seek(fd, 0, PLATFORM_SEEK_CUR, offset);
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
    *environ_count = 0;
    *environ_buf_size = 0;
    return 0;
}

int platform_environ_get(char **environ, char *environ_buf) {
    (void)environ;
    (void)environ_buf;
    return 0;
}

bool platform_read_file_mmap(const char *filename, uint64_t *out_handle, void **out_data, size_t *out_size) {
    if (!filename || !out_handle || !out_data || !out_size) return false;
    *out_handle = 0;
    *out_data = NULL;
    *out_size = 0;
    int slot = memfile_load(filename);
    if (slot < 0) return false;
    *out_handle = (uint64_t)(slot + 1);
    *out_data = g_memfiles[slot].data;
    *out_size = g_memfiles[slot].size;
    return true;
}

void platform_file_unmap(uint64_t handle) {
    if (handle == 0 || handle > MEMFD_CAP) return;
    g_memfiles[handle - 1].in_use = false;
}

int app_main();

// cc1's start up code calls main(argc, argv, 0).
int main(int argc, char **argv, char **envp) {
    platform_init(argc, argv, envp);
    int status = app_main();
    platform_exit(status);
    return status;
}
