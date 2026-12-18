# forth.s -- minimal 11-word interpret-only 1-char Forth kernel (x86_64).
#
# Runs a Forth program (stage1/t.fs), which bootstraps 0branch, a compiler,
# a full multi-char Forth, and a T compiler. Entered by the loader with
# rdi = argc-1, rsi = &argv[1], rdx = host table (fn n at rdx + 2*n),
# rcx = FILE.
#
# Every word is a single byte c at dict + 16 * c ([0 code] [8 body]).
# The 11 primitives are 'a'..'k':
#   a drop  b dup  c @  d !  e +  f nand  g u2/  h >r  i r>  j sys  k exit
# Data stack starts with ( argv V ), where V = FILE + 8 MiB:
#   [V+8] src, [V+16] Ldocol, [V+24] &xt, [V+32] Linterp; dict = V + 4 MiB.
#
# Registers: rbx TOS, r14 data stack, rsp return stack, rsi ip (lodsq),
# r13 V, r15 dict, rbp host table.
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # host table
    lea     r13, [rcx + 0x800000]
    lea     r15, [r13 + 0x400000]
    lea     r14, [r13 + 0xc00000 - 8]
    mov     [r14], rsi          # push argv
    mov     rbx, r13            # TOS = V
    mov     [r13 + 8], rcx      # [V+8] = src = FILE
    lea     rcx, [rip + Ldocol]
    mov     [r13 + 16], rcx     # [V+16] = Ldocol
    lea     rdx, [r13 + 32]     # [V+24] = V+32, [V+32] = Linterp
    mov     [r13 + 24], rdx
    lea     rax, [rcx + Linterp - Ldocol]
    mov     [rdx], rax
    lea     rsi, [rcx + Soffsets - Ldocol]
    lea     rdi, [r15 + 'a' * 16]
Linit:
    xor     eax, eax
    lodsb
    test    al, al
    jz      Linterp
    add     rax, rcx
    stosq
    scasq                       # rdi += 8 (16-byte stride)
    jmp     Linit
Linterp:
    mov     rcx, [r13 + 8]      # read next byte from src (no whitespace skip)
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    mov     [r13 + 8], rcx
    shl     rax, 4
    add     rax, r15
    lea     rsi, [r13 + 24]
    jmp     qword ptr [rax]
Lbye:
    mov     rdi, rbx
    jmp     rbp

# ---------------------------------------------------------------- primitives
Ldocol:
    push    rsi
    mov     rsi, [rax + 8]
Lnext:
    lodsq
    jmp     qword ptr [rax]
Pdrop:                          # a: drop ( a -- )
    mov     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pdup:                           # b: dup ( a -- a a )
    sub     r14, 8
    mov     [r14], rbx
    jmp     Lnext
Pexit:                          # k: exit
    pop     rsi
    jmp     Lnext
Pfetch:                         # c: @ ( a -- n )
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:                         # d: ! ( n a -- )
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], rax
    jmp     Pdrop
Padd:                           # e: + ( a b -- a+b )
    add     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pnand:                          # f: nand ( a b -- ~(a&b) )
    and     rbx, [r14]
    not     rbx
    add     r14, 8
    jmp     Lnext
Pu2div:                         # g: u2/ ( a -- a>>1 )
    shr     rbx, 1
    jmp     Lnext
Ptor:                           # h: >r ( a -- )
    push    rbx
    jmp     Pdrop
Pfromr:                         # i: r> ( -- a )
    sub     r14, 8
    mov     [r14], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # j: sys ( n a b c -- r )
    push    rsi
    mov     rdx, rbx
    mov     rsi, [r14]
    mov     rdi, [r14 + 8]
    mov     rax, [r14 + 16]
    add     r14, 24
    lea     rax, [rbp + rax * 2]
    call    rax
    mov     rbx, rax
    pop     rsi
    jmp     Lnext

Soffsets:
    .byte   Pdrop-Ldocol, Pdup-Ldocol, Pfetch-Ldocol, Pstore-Ldocol
    .byte   Padd-Ldocol, Pnand-Ldocol, Pu2div-Ldocol, Ptor-Ldocol
    .byte   Pfromr-Ldocol, Psys-Ldocol, Pexit-Ldocol, 0
