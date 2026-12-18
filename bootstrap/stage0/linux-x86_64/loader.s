# loader -- the Linux x86_64 part of seed0: reads a file and runs it, and
# provides the host functions. A kernel (stage0/x86_64/forth.s or t.s)
# follows it directly in seed0; see stage0/README.md.
#
#   seed0 FILE [ARGS...]
#
# Reads FILE into 1 GiB of freshly mmap'ed (zero) memory. If FILE starts
# with a `jmp rel32` instruction (its first byte is 0xe9), it is a flat,
# position independent x86_64 image: the loader makes the memory
# read+execute and jumps to its first byte. Otherwise it jumps to the
# kernel. Both are entered with
#     rdi = argc - 1,  rsi = &argv[1]  (so FILE sees itself as argv[0];
#                                       the list ends with a 0 pointer)
#     rdx = the host function table
#     rcx = FILE, followed by zero bytes, in the 1 GiB of memory
# and never return: they end by calling host function 0, exit.
#
# Function n is called at rdx + 2 * n, arguments in rdi, rsi, rdx, result in
# rax (negative on error). They preserve rbx, rbp, rsp, r12-r15.
#   0 exit(code)    1 read(fd, buf, n)    2 write(fd, buf, n)
#   3 open(path, mode)  mode 0: read, 1: write (create, truncate, 0644)
#   4 close(fd)     5 alloc(n)  n zero bytes of RW memory (or exit 111)
.intel_syntax noprefix
_start:
    pop     r12                 # r12 = argc - 1
    dec     r12
    lea     r13, [rsp + 8]      # r13 = &argv[1]
    mov     rdi, [r13]          # open(argv[1], O_RDONLY); without FILE,
    xor     esi, esi            # argv[1] is 0 and open fails
    call    Lopen
    test    rax, rax
    js      Lfail
    mov     r14, rax            # r14 = fd
    mov     ebx, 0x40000000     # 1 GiB
    mov     rdi, rbx
    call    Lalloc
    mov     r15, rax            # r15 = alloc(1 GiB)
    mov     rdi, r14            # read(fd, r15, 1 GiB)
    mov     rsi, r15
    mov     rdx, rbx
    call    Lread_fd
    test    rax, rax
    js      Lfail
    lea     r9, [rip + Lkernel] # r9 = where to go: the kernel, or
    cmp     byte ptr [r15], 0xe9 # the image if FILE starts with jmp rel32
    jne     Lrun
    mov     rdi, r15            # mprotect(base, size, PROT_READ|PROT_EXEC)
    mov     rsi, rax
    push    5
    pop     rdx
    push    10
    pop     rax
    syscall
    mov     r9, r15
Lrun:
    mov     rdi, r12            # argc - 1
    mov     rsi, r13            # &argv[1]
    lea     rdx, [rip + Lhost]  # the host function table
    mov     rcx, r15            # FILE
    jmp     r9
Lfail:
    push    111                 # exit(111): falls into the table
    pop     rdi
Lhost:
    jmp     Lexit               # 0: exit(code)
    jmp     Lread_fd            # 1: read(fd, buf, n)
    jmp     Lwrite_fd           # 2: write(fd, buf, n)
    jmp     Lopen               # 3: open(path, mode)
    jmp     Lclose              # 4: close(fd)
    jmp     Lalloc              # 5: alloc(n)
Lexit:
    push    60
    pop     rax
    syscall
Lread_fd:
    xor     eax, eax
    jmp     Lsyscall
Lwrite_fd:
    push    1
    pop     rax
    jmp     Lsyscall
Lclose:
    push    3
    pop     rax
    jmp     Lsyscall
Lopen:
    push    2                   # sys_open
    pop     rax
    test    rsi, rsi            # mode 0: O_RDONLY (rsi = 0)
    jz      Lsyscall
    mov     esi, 0x241          # O_WRONLY|O_CREAT|O_TRUNC
    mov     edx, 420            # 0644
Lsyscall:
    syscall
    ret
Lalloc:
    mov     rsi, rdi
    xor     edi, edi
    push    3                   # PROT_READ|PROT_WRITE
    pop     rdx
    mov     r10d, 0x4022        # MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE
    push    -1
    pop     r8
    xor     r9d, r9d
    push    9                   # sys_mmap
    pop     rax
    syscall
    test    rax, rax
    js      Lfail
    ret
# The kernel follows.
Lkernel:
