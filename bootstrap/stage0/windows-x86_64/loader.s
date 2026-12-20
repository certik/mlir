# loader -- the Windows x86_64 part of seed0: reads a file and runs it, and
# provides the host functions. The kernel (stage0/x86_64/kernel.s)
# follows it directly in seed0.exe; see stage0/README.md.
#
#   seed0.exe FILE [ARGS...]
#
# Uses the exact same register and host-table ABI as Linux x86_64 so that
# x86_64/kernel.hex, cc0_x64.c, and cc1_x64.c are reused unchanged:
#     rdi = argc - 1,  rsi = &argv[1]  (NULL-terminated; FILE is argv[0])
#     rdx = the host function table (function n at rdx + 2*n, args in rdi/rsi/rdx)
#     rcx = FILE, followed by zero bytes, in 256 MiB of RWX memory
#
# IAT slots live at RVA 0x1070..0x10AF in the PE import block (RVA 0x1000..0x117F)
# immediately before _start (RVA 0x1180).
.intel_syntax noprefix
.set imp_ExitProcess,     _start - 0x110
.set imp_GetStdHandle,    _start - 0x108
.set imp_ReadFile,        _start - 0x100
.set imp_WriteFile,       _start - 0x0f8
.set imp_CreateFileA,     _start - 0x0f0
.set imp_CloseHandle,     _start - 0x0e8
.set imp_VirtualAlloc,    _start - 0x0e0
.set imp_GetCommandLineA, _start - 0x0d8

_start:
    and     rsp, -16
    sub     rsp, 32
    call    qword ptr [rip + imp_GetCommandLineA]
    mov     r12, rax            # r12 = command line cursor
    mov     edi, 0x10000        # 64 KiB for argv pointers + arg strings
    call    Lalloc
    mov     r13, rax            # r13 = &argv[0]
    lea     rdi, [rax + 0x1000] # rdi = string copy cursor
    mov     rsi, rax            # rsi = argv pointer cursor
    xor     ebp, ebp            # ebp = argc
Larg_skip:
    movzx   eax, byte ptr [r12]
    test    al, al
    jz      Larg_done
    cmp     al, ' '
    je      Larg_adv
    cmp     al, 9
    jne     Larg_tok
Larg_adv:
    inc     r12
    jmp     Larg_skip
Larg_tok:
    mov     [rsi], rdi          # argv[argc] = start of token
    add     rsi, 8
    inc     ebp
    cmp     al, '"'
    jne     Larg_unq
    inc     r12                 # skip opening '"'
Larg_q:
    movzx   eax, byte ptr [r12]
    test    al, al
    jz      Larg_endtok
    inc     r12
    cmp     al, '"'
    je      Larg_endtok
    stosb
    jmp     Larg_q
Larg_unq:
    movzx   eax, byte ptr [r12]
    test    al, al
    jz      Larg_endtok
    cmp     al, ' '
    je      Larg_endtok
    cmp     al, 9
    je      Larg_endtok
    inc     r12
    stosb
    jmp     Larg_unq
Larg_endtok:
    xor     eax, eax
    stosb                       # NUL-terminate token
    jmp     Larg_skip
Larg_done:
    mov     qword ptr [rsi], 0  # argv[argc] = NULL
    dec     ebp                 # argc - 1
    jle     Lfail               # no FILE argument -> exit 111
    mov     r12d, ebp           # r12 = argc - 1
    add     r13, 8              # r13 = &argv[1]
    mov     rdi, [r13]          # open(argv[1], 0)
    xor     esi, esi
    call    Lopen
    test    rax, rax
    js      Lfail
    mov     r14, rax            # r14 = file HANDLE
    mov     edi, 0x10000000     # 256 MiB RWX buffer for FILE + kernel heap
    call    Lalloc
    mov     r15, rax            # r15 = base of FILE buffer
    mov     rbx, r15            # write cursor
    mov     ebp, 0x10000000     # remaining bytes
Lload_loop:
    mov     rdi, r14
    mov     rsi, rbx
    mov     rdx, rbp
    call    Lread_fd
    test    rax, rax
    jle     Lload_done
    add     rbx, rax
    sub     rbp, rax
    jmp     Lload_loop
Lload_done:
    mov     rdi, r14
    call    Lclose
    lea     r9, [rip + Lkernel] # default: stage0 kernel
    cmp     byte ptr [r15], 0xe9 # native x86_64 image starts with jmp rel32
    jne     Lrun
    mov     r9, r15             # already PAGE_EXECUTE_READWRITE
Lrun:
    mov     rdi, r12            # argc - 1
    mov     rsi, r13            # &argv[1]
    lea     rdx, [rip + Lhost]  # host function table
    mov     rcx, r15            # FILE
    jmp     r9

# ---- Host functions (Lhost sits in the middle so all 6 entries are 2-byte jmp rel8)
Lfail:
    push    111
    pop     rdi
Lexit:
    mov     ecx, edi
    and     rsp, -16
    sub     rsp, 32
    call    qword ptr [rip + imp_ExitProcess]
Lclose:
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    sub     rsp, 32
    mov     rcx, rdi
    call    qword ptr [rip + imp_CloseHandle]
    xor     eax, eax
    leave
    ret
Lalloc:
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    sub     rsp, 32
    xor     ecx, ecx            # lpAddress = NULL
    mov     rdx, rdi            # dwSize = n
    mov     r8d, 0x3000         # MEM_COMMIT | MEM_RESERVE
    mov     r9d, 0x40           # PAGE_EXECUTE_READWRITE
    call    qword ptr [rip + imp_VirtualAlloc]
    test    rax, rax
    jz      Lfail
    leave
    ret
Lhost:
    jmp     Lexit               # 0: exit(code)
    jmp     Lread_fd            # 1: read(fd, buf, n)
    jmp     Lwrite_fd           # 2: write(fd, buf, n)
    jmp     Lopen               # 3: open(path, mode)
    jmp     Lclose              # 4: close(fd)
    jmp     Lalloc              # 5: alloc(n)
Lopen:
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    sub     rsp, 64
    mov     rcx, rdi            # lpFileName
    mov     edx, 0x80000000     # GENERIC_READ
    mov     eax, 3              # OPEN_EXISTING
    test    rsi, rsi
    jz      Lopen_go
    mov     edx, 0x40000000     # GENERIC_WRITE
    mov     eax, 2              # CREATE_ALWAYS
Lopen_go:
    mov     r8d, 3              # FILE_SHARE_READ | FILE_SHARE_WRITE
    xor     r9d, r9d            # lpSecurityAttributes = NULL
    mov     [rsp + 32], rax     # dwCreationDisposition
    mov     qword ptr [rsp + 40], 0x80 # FILE_ATTRIBUTE_NORMAL
    mov     qword ptr [rsp + 48], 0    # hTemplateFile = NULL
    call    qword ptr [rip + imp_CreateFileA]
    leave
    ret
Lread_fd:
    mov     rax, qword ptr [rip + imp_ReadFile]
    xor     r10d, r10d          # is_write = 0
    jmp     Lrw
Lwrite_fd:
    mov     rax, qword ptr [rip + imp_WriteFile]
    mov     r10d, 1             # is_write = 1
Lrw:
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    sub     rsp, 64
    mov     [rsp + 40], rax     # ReadFile / WriteFile ptr
    mov     [rsp + 48], edx     # count (DWORD)
    mov     [rsp + 52], r10d    # is_write
    mov     rcx, rdi            # hFile = fd
    cmp     rdi, 2
    ja      Lrw_h
    mov     ecx, -10
    sub     ecx, edi            # 0->-10 stdin, 1->-11 stdout, 2->-12 stderr
    call    qword ptr [rip + imp_GetStdHandle]
    mov     rcx, rax
Lrw_h:
    mov     dword ptr [rsp + 56], 0
    mov     rdx, rsi            # lpBuffer
    mov     r8d, [rsp + 48]     # nNumberOfBytes
    lea     r9, [rsp + 56]      # lpNumberOfBytesRead/Written
    mov     qword ptr [rsp + 32], 0 # lpOverlapped = NULL
    call    qword ptr [rsp + 40]
    test    eax, eax
    jnz     Lrw_ok
    cmp     dword ptr [rsp + 52], 0
    je      Lrw_ok              # ReadFile FALSE (pipe EOF) -> 0
    or      rax, -1             # WriteFile error -> -1
    leave
    ret
Lrw_ok:
    mov     eax, [rsp + 56]
    leave
    ret
# The kernel follows.
Lkernel:
