// seed0 -- the only Mach-O binary in the bootstrap, written by hand.
//
//   seed0 PROG [ARGS...]
//
// Reads the file PROG (a flat, position independent aarch64 image) into
// freshly mmap'ed anonymous memory, makes that memory read+execute and jumps
// to its first byte with
//     x0 = argc - 1,  x1 = &argv[1]   (so PROG sees itself as argv[0])
// PROG never returns; it terminates with the exit system call.
//
// Only macOS BSD system calls are used (svc #0x80, number in x16, carry
// flag set on error):  1 exit, 3 read, 5 open, 74 mprotect, 197 mmap.
// On any error seed0 exits with status 111.
//
// dyld calls this entry point like main(argc, argv, ...).
_main:
    cmp     x0, #2              // need at least PROG
    b.lt    Lfail
    mov     x19, x0             // x19 = argc
    mov     x20, x1             // x20 = argv
    ldr     x0, [x20, #8]       // open(argv[1], O_RDONLY)
    mov     x1, #0
    mov     x16, #5
    svc     #0x80
    b.cs    Lfail
    mov     x21, x0             // x21 = fd
    mov     x0, #0              // mmap(0, 1 GiB, PROT_READ|PROT_WRITE,
    mov     x1, #0x40000000     //      MAP_ANON|MAP_PRIVATE, -1, 0)
    mov     x2, #3
    mov     x3, #0x1002
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #197
    svc     #0x80
    b.cs    Lfail
    mov     x22, x0             // x22 = image base
    mov     x23, x0             // x23 = end of data read so far
Lread:
    mov     x0, x21             // n = read(fd, x23, 1 MiB)
    mov     x1, x23
    mov     x2, #0x100000
    mov     x16, #3
    svc     #0x80
    b.cs    Lfail
    cbz     x0, Lloaded         // n == 0: end of file
    add     x23, x23, x0
    b       Lread
Lloaded:
    mov     x0, x22             // mprotect(base, size, PROT_READ|PROT_EXEC)
    sub     x1, x23, x22
    mov     x2, #5
    mov     x16, #74
    svc     #0x80
    b.cs    Lfail
    mov     x9, x22             // make the instruction cache see the image
Lflush:
    dc      cvau, x9
    ic      ivau, x9
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    Lflush
    dsb     ish
    isb
    sub     x0, x19, #1         // argc - 1
    add     x1, x20, #8         // &argv[1]
    br      x22                 // run the image
Lfail:
    mov     x0, #111            // exit(111)
    mov     x16, #1
    svc     #0x80
