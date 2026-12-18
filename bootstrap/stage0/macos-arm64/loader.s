// loader -- the macOS part of seed0: reads a file and runs it, and provides
// the host functions. A kernel (stage0/arm64/forth.s or t.s) follows it
// directly in seed0; see stage0/README.md.
//
//   seed0 FILE [ARGS...]
//
// Reads FILE into 1 GiB of freshly mmap'ed (zero) memory. If FILE starts
// with a `b` instruction (its byte 3 is 0x14), it is a flat, position
// independent aarch64 image: the loader makes the memory read+execute and
// jumps to its first byte. Otherwise it jumps to the kernel. Both are
// entered with
//     x0 = argc - 1,  x1 = &argv[1]   (so FILE sees itself as argv[0];
//                                      the list ends with a 0 pointer)
//     x2 = the host function table
//     x3 = FILE, followed by zero bytes, in the 1 GiB of memory
// and never return: they end by calling host function 0, exit.
//
// The host functions are everything that depends on the operating system;
// all code after the loader reaches the system only through them. Function
// n is called with `blr` to x2 + 4 * n, arguments in x0, x1, x2, result in
// x0 (negative on error). They change only x0-x5, x16, x30 and the flags.
//   0 exit(code)
//   1 read(fd, buf, n)
//   2 write(fd, buf, n)
//   3 open(path, mode)     mode 0: read, 1: write (create, truncate, 0644)
//   4 close(fd)
//   5 alloc(n)             n zero bytes of read+write memory (or exit 111)
//
// macOS BSD system calls (svc #0x80, number in x16, carry flag set on
// error, x0 = errno): 1 exit, 3 read, 4 write, 5 open, 6 close,
// 74 mprotect, 197 mmap. If FILE cannot be read or memory cannot be
// allocated, seed0 exits with status 111. FILE is read with a single read
// of at most 1 GiB, which is all of a regular file.
//
// dyld calls this entry point like main(argc, argv, ...).
_main:
    sub     x19, x0, #1         // x19 = argc - 1
    add     x20, x1, #8         // x20 = &argv[1]
    ldr     x0, [x20]           // open(argv[1], O_RDONLY); without FILE,
    mov     x1, #0              // argv[1] is 0 and open fails
    bl      Lopen
    tbnz    x0, #63, Lfail
    mov     x21, x0             // x21 = fd
    mov     x0, #0x40000000     // x22 = alloc(1 GiB)
    bl      Lalloc
    mov     x22, x0
    mov     x1, x0              // read(fd, x22, 1 GiB)
    mov     x0, x21
    mov     x2, #0x40000000
    bl      Lread_fd
    tbnz    x0, #63, Lfail
    add     x23, x22, x0        // x23 = the end of FILE
    adr     x9, Lkernel         // x9 = where to go: the kernel, or
    ldrb    w0, [x22, #3]       // the image if FILE starts with a b
    cmp     w0, #0x14           // instruction
    b.ne    Lrun
    mov     x0, x22             // mprotect(base, size, PROT_READ|PROT_EXEC)
    sub     x1, x23, x22        // (if it fails, the jump below crashes)
    mov     x2, #5
    mov     x16, #74
    svc     #0x80
Lflush:                             // make the instruction cache see the
    dc      cvau, x23           // image, 64 bytes at a time, from its
    ic      ivau, x23           // end down to its (page aligned) start
    sub     x23, x23, #64
    cmp     x23, x22
    b.hs    Lflush
    dsb     ish
    isb
    mov     x9, x22
Lrun:
    mov     x0, x19             // argc - 1
    mov     x1, x20             // &argv[1]
    adr     x2, Lhost           // the host function table
    mov     x3, x22             // FILE
    br      x9
Lfail:
    mov     x0, #111            // exit(111): falls into the table
Lhost:
    b       Lexit
    b       Lread_fd
    b       Lwrite_fd
    b       Lopen
    b       Lclose
    b       Lalloc
Lexit:
    mov     x16, #1
    svc     #0x80
Lread_fd:
    mov     x16, #3
    b       Lsyscall
Lwrite_fd:
    mov     x16, #4
    b       Lsyscall
Lclose:
    mov     x16, #6
    b       Lsyscall
Lopen:
    mov     x16, #5
    cbz     x1, Lsyscall        // mode 0: O_RDONLY (x1 = 0)
    mov     x1, #0x601          // O_WRONLY|O_CREAT|O_TRUNC
    mov     x2, #420            // 0644
Lsyscall:
    svc     #0x80
    b.cc    Lok
    neg     x0, x0              // error: -errno
Lok:
    ret
Lalloc:
    mov     x1, x0
    mov     x0, #0
    mov     x2, #3
    mov     x3, #0x1002
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #197
    svc     #0x80
    b.cs    Lfail
    ret
// The kernel follows.
Lkernel:
