# forth.s -- minimal 13-word interpret-only 1-char Forth kernel (x86_64).
#
# Runs a Forth program (stage1/t.fs), which bootstraps a compiler, a full
# multi-char Forth, and a T compiler. Entered by the loader with rdi = argc-1,
# rsi = &argv[1], rdx = host table, rcx = FILE.
#
# Every word is a single printable ASCII character c at dict + 16 * c
# (16-byte record: [0 code] [8 body]). The 13 primitives are 'a'..'m':
#   a drop  b 0branch  c @  d !  e +  f nand  g u2/
#   h >r  i r>  j sys  k vars  l next  m exit
#
# Registers: rbx TOS, r13 data stack, rsp return stack, rsi ip (lodsq),
# r14 vars (0 scratch, 8 src, 16 Ldocol, 32 thread), r15 dict (V + 4 MiB),
# rbp host table.
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # host table
    mov     rbx, rsi            # data stack starts with argv
    lea     r14, [rcx + 0x800000]
    lea     r15, [r14 + 0x400000]
    lea     r13, [r14 + 0xc00000]
    mov     [r14 + 8], rcx      # src = FILE
    lea     rcx, [rip + Ldocol]
    mov     [r14 + 16], rcx     # Ldocol
    lea     rdx, [r14 + 40]     # outer interpreter thread at +32:
    mov     [r14 + 32], rdx     # [V+32] = &xt, [V+40] = Linterp
    lea     r8, [rip + Linterp]
    mov     [rdx], r8
    lea     r9, [rip + Soffsets]
    lea     rdi, [r15 + 'a' * 16]
Linit:
    movzx   edx, byte ptr [r9]
    inc     r9
    test    edx, edx
    jz      Linterp
    lea     rax, [rcx + rdx]
    mov     [rdi], rax
    mov     [rdi + 8], r14
    add     rdi, 16
    jmp     Linit
Linterp:
    call    Lchar               # rax = xt of next char
    lea     rsi, [r14 + 32]
    jmp     qword ptr [rax]

Lbye:
    mov     rdi, rbx
    jmp     rbp

# Lchar: read next non-space byte from src; rax = dict + 16 * c. Preserves rsi.
Lchar:
    mov     rcx, [r14 + 8]
Lchar_skip:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, ' '
    jbe     Lchar_skip
    mov     [r14 + 8], rcx
    shl     rax, 4
    add     rax, r15
    ret

# ---------------------------------------------------------------- primitives
Ldocol:
    push    rsi
    mov     rsi, [rax + 8]
Lnext:
    lodsq
    jmp     qword ptr [rax]
Pdrop:                          # a: drop ( a -- )
    mov     rbx, [r13]
    add     r13, 8
    jmp     Lnext
Pexit:                          # m: exit
    pop     rsi
    jmp     Lnext
Pconst:                         # k: vars ( -- V )
    sub     r13, 8
    mov     [r13], rbx
    mov     rbx, [rax + 8]
    jmp     Lnext
Pnext:                          # l: next ( -- xt )
    sub     r13, 8
    mov     [r13], rbx
    call    Lchar
    mov     rbx, rax
    jmp     Lnext
P0branch:                       # b: 0branch ( f -- )
    lodsq
    test    rbx, rbx
    cmovz   rsi, rax
    jmp     Pdrop
Pfetch:                         # c: @ ( a -- n )
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:                         # d: ! ( n a -- )
    mov     rax, [r13]
    add     r13, 8
    mov     [rbx], rax
    jmp     Pdrop
Padd:                           # e: + ( a b -- a+b )
    add     rbx, [r13]
    add     r13, 8
    jmp     Lnext
Pnand:                          # f: nand ( a b -- ~(a&b) )
    and     rbx, [r13]
    not     rbx
    add     r13, 8
    jmp     Lnext
Pu2div:                         # g: u2/ ( a -- a>>1 )
    shr     rbx, 1
    jmp     Lnext
Ptor:                           # h: >r ( a -- )
    push    rbx
    jmp     Pdrop
Pfromr:                         # i: r> ( -- a )
    sub     r13, 8
    mov     [r13], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # j: sys ( n a b c -- r )
    push    rsi
    mov     rdx, rbx
    mov     rsi, [r13]
    mov     rdi, [r13 + 8]
    mov     rax, [r13 + 16]
    add     r13, 24
    lea     rax, [rbp + rax * 8]
    call    rax
    mov     rbx, rax
    pop     rsi
    jmp     Lnext

Soffsets:
    .byte   Pdrop-Ldocol, P0branch-Ldocol, Pfetch-Ldocol, Pstore-Ldocol
    .byte   Padd-Ldocol, Pnand-Ldocol, Pu2div-Ldocol, Ptor-Ldocol
    .byte   Pfromr-Ldocol, Psys-Ldocol, Pconst-Ldocol, Pnext-Ldocol
    .byte   Pexit-Ldocol, 0
