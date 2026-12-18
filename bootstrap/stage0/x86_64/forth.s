# forth.s -- minimal 15-word 1-char Forth kernel of seed0 (x86_64).
#
# Runs a Forth program (stage1/t.fs), which bootstraps a full multi-char
# Forth and compiles a T program. Entered by the loader with rdi = argc - 1,
# rsi = &argv[1], rdx = host table, rcx = FILE.
#
# Every word is a single printable ASCII character c, indexed directly at
# dict + 32 * c (32-byte record: [0 unused/hash] [8 code] [16 body] [24 flag]).
# The 15 primitives are consecutive letters 'a'..'o':
#   a drop  b 0branch  c @  d !  e +  f nand  g u2/  h <
#   i >r  j r>  k sys  l vars  m :  n exit  o ; (immediate)
#
# Registers: rbx TOS, r13 data stack, rsp return stack, rsi ip (lodsq),
# r14 vars (0 scratch, 8 here, 16 state, 24 latest, 32 src, 40 dict, 64 thread),
# r15 dict, r12 xt of exit, rbp host table.
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # host table
    mov     rbx, rsi            # data stack starts with argv
    lea     r14, [rcx + 0x800000]
    lea     r15, [r14 + 0x400000]
    lea     r13, [r14 + 0xc00000]
    lea     rdx, [r14 + 128]    # here
    mov     [r14 + 8], rdx
    mov     [r14 + 32], rcx     # src = FILE
    mov     [r14 + 40], r15     # dict
    lea     rdx, [r14 + 64]     # outer interpreter thread at +64
    mov     [rdx], rdx
    lea     r8, [rip + Linterp]
    mov     [rdx + 8], r8
    lea     r9, [rip + Soffsets]
    lea     rdi, [r15 + 'a' * 32]
Linit:
    movzx   edx, byte ptr [r9]
    inc     r9
    test    edx, edx
    jz      Linit_done
    lea     rcx, [rip + Ldocol]
    add     rcx, rdx
    mov     [rdi + 8], rcx
    mov     [rdi + 16], r14
    add     rdi, 32
    jmp     Linit
Linit_done:
    mov     qword ptr [rdi - 8], 10 # 'o' (;) is immediate
    lea     r12, [rdi - 64]     # 'n' (exit)
Linterp:
    call    Lchar               # rax = xt of next char
    mov     rdx, [r14 + 16]     # state
    cmp     rdx, [rax + 24]     # flag
    ja      Lcompile
    lea     rsi, [r14 + 64]
    jmp     qword ptr [rax + 8]
Lcompile:
    mov     rdx, [r14 + 8]      # here
    mov     [rdx], rax
    add     qword ptr [r14 + 8], 8
    jmp     Linterp

Lbye:
    mov     rdi, rbx
    jmp     rbp

# Lchar: read next non-space byte from src; rax = dict + 32 * c. Preserves rsi.
Lchar:
    mov     rcx, [r14 + 32]
Lchar_skip:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, ' '
    jbe     Lchar_skip
    mov     [r14 + 32], rcx
    shl     rax, 5
    add     rax, r15
    ret

# ---------------------------------------------------------------- primitives
Ldocol:
    push    rsi
    mov     rsi, [rax + 16]
Lnext:
    lodsq
    jmp     qword ptr [rax + 8]
Pdrop:                          # a: drop ( a -- )
    mov     rbx, [r13]
    add     r13, 8
    jmp     Lnext
Pexit:                          # n: exit
    pop     rsi
    jmp     Lnext
Pconst:                         # l: vars ( -- V )
    sub     r13, 8
    mov     [r13], rbx
    mov     rbx, [rax + 16]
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
Plt:                            # h: < ( a b -- a<b )
    cmp     [r13], rbx
    setl    bl
    movzx   ebx, bl
    add     r13, 8
    jmp     Lnext
Ptor:                           # i: >r ( a -- )
    push    rbx
    jmp     Pdrop
Pfromr:                         # j: r> ( -- a )
    sub     r13, 8
    mov     [r13], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # k: sys ( n a b c -- r )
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
Pcolon:                         # m: : C
    call    Lchar
    lea     rcx, [rip + Ldocol]
    mov     [rax + 8], rcx
    mov     rcx, [r14 + 8]
    mov     [rax + 16], rcx
    mov     [r14 + 24], rax
    mov     qword ptr [r14 + 16], 10
    jmp     Lnext
Psemi:                          # o: ; (immediate)
    mov     rcx, [r14 + 8]
    mov     [rcx], r12
    add     qword ptr [r14 + 8], 8
    mov     qword ptr [r14 + 16], 0
    jmp     Lnext

Soffsets:
    .byte   Pdrop-Ldocol, P0branch-Ldocol, Pfetch-Ldocol, Pstore-Ldocol
    .byte   Padd-Ldocol, Pnand-Ldocol, Pu2div-Ldocol, Plt-Ldocol
    .byte   Ptor-Ldocol, Pfromr-Ldocol, Psys-Ldocol, Pconst-Ldocol
    .byte   Pcolon-Ldocol, Pexit-Ldocol, Psemi-Ldocol, 0
