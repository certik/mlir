# forth.s -- minimal 1-char Forth kernel of seed0 (x86_64).
#
# Runs a Forth program (stage1/t.fs), which bootstraps a full multi-char
# Forth and compiles a T program. Entered by the loader with rdi = argc - 1,
# rsi = &argv[1], rdx = host table, rcx = FILE.
#
# Every word is a single printable ASCII character c, indexed directly at
# dict + 32 * c (32-byte record: [0 unused/hash] [8 code] [16 body] [24 flag]).
# The 17 primitives are consecutive letters 'a'..'q':
#   a drop  b 0branch  c @  d !  e c@  f c!  g +  h nand  i u2/
#   j <  k >r  l r>  m sys  n vars  o :  p exit  q ; (immediate)
#
# Registers: rax TOS, r13 data stack, rsp return stack, r12 ip,
# r14 vars (0 scratch, 8 here, 16 state, 24 latest, 32 src, 40 dict, 64 thread),
# r15 dict, rbx xt of exit, rbp host table.
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # host table
    mov     rax, rsi            # data stack starts with argv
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
    lea     r12, [rip + Soffsets]
    lea     rdi, [r15 + 'a' * 32]
Linit:
    movzx   edx, byte ptr [r12]
    inc     r12
    test    edx, edx
    jz      Linit_done
    lea     rcx, [rip + Ldocol]
    add     rcx, rdx
    mov     [rdi + 8], rcx
    mov     [rdi + 16], r14
    add     rdi, 32
    jmp     Linit
Linit_done:
    mov     qword ptr [rdi - 8], 10 # 'q' (;) is immediate
    lea     rbx, [rdi - 64]     # 'p' (exit)
Linterp:
    call    Lchar               # rdi = xt of next char
    mov     rdx, [r14 + 16]     # state
    cmp     rdx, [rdi + 24]     # flag
    ja      Lcompile
    lea     r12, [r14 + 64]
    jmp     qword ptr [rdi + 8]
Lcompile:
    mov     rdx, [r14 + 8]      # here
    mov     [rdx], rdi
    add     qword ptr [r14 + 8], 8
    jmp     Linterp

Lbye:
    mov     rdi, rax
    jmp     rbp

# Lchar: read next non-space byte from src; rdi = dict + 32 * c.
Lchar:
    mov     rsi, [r14 + 32]
Lchar_skip:
    movzx   edi, byte ptr [rsi]
    inc     rsi
    test    edi, edi
    jz      Lbye
    cmp     edi, ' '
    jbe     Lchar_skip
    mov     [r14 + 32], rsi
    shl     rdi, 5
    add     rdi, r15
    ret

# ---------------------------------------------------------------- primitives
Ldocol:
    push    r12
    mov     r12, [rdi + 16]
Lnext:
    mov     rdi, [r12]
    add     r12, 8
    jmp     qword ptr [rdi + 8]
Pdrop:                          # a: drop ( a -- )
    mov     rax, [r13]
    add     r13, 8
    jmp     Lnext
Pexit:                          # p: exit
    pop     r12
    jmp     Lnext
Pconst:                         # n: vars ( -- V )
    sub     r13, 8
    mov     [r13], rax
    mov     rax, [rdi + 16]
    jmp     Lnext
P0branch:                       # b: 0branch ( f -- )
    mov     rcx, [r12]
    add     r12, 8
    test    rax, rax
    cmovz   r12, rcx
    jmp     Pdrop
Pfetch:                         # c: @ ( a -- n )
    mov     rax, [rax]
    jmp     Lnext
Pstore:                         # d: ! ( n a -- )
    mov     rcx, [r13]
    add     r13, 8
    mov     [rax], rcx
    jmp     Pdrop
Pcfetch:                        # e: c@ ( a -- c )
    movzx   eax, byte ptr [rax]
    jmp     Lnext
Pcstore:                        # f: c! ( c a -- )
    mov     rcx, [r13]
    add     r13, 8
    mov     [rax], cl
    jmp     Pdrop
Padd:                           # g: + ( a b -- a+b )
    add     rax, [r13]
    add     r13, 8
    jmp     Lnext
Pnand:                          # h: nand ( a b -- ~(a&b) )
    and     rax, [r13]
    not     rax
    add     r13, 8
    jmp     Lnext
Pu2div:                         # i: u2/ ( a -- a>>1 )
    shr     rax, 1
    jmp     Lnext
Plt:                            # j: < ( a b -- a<b )
    cmp     [r13], rax
    setl    al
    movzx   eax, al
    add     r13, 8
    jmp     Lnext
Ptor:                           # k: >r ( a -- )
    push    rax
    jmp     Pdrop
Pfromr:                         # l: r> ( -- a )
    sub     r13, 8
    mov     [r13], rax
    pop     rax
    jmp     Lnext
Psys:                           # m: sys ( n a b c -- r )
    mov     rdx, rax
    mov     rsi, [r13]
    mov     rdi, [r13 + 8]
    mov     rcx, [r13 + 16]
    add     r13, 24
    lea     rcx, [rbp + rcx * 8]
    call    rcx
    jmp     Lnext
Pcolon:                         # o: : C
    call    Lchar
    lea     rcx, [rip + Ldocol]
    mov     [rdi + 8], rcx
    mov     rcx, [r14 + 8]
    mov     [rdi + 16], rcx
    mov     [r14 + 24], rdi
    mov     qword ptr [r14 + 16], 10
    jmp     Lnext
Psemi:                          # q: ; (immediate)
    mov     rcx, [r14 + 8]
    mov     [rcx], rbx
    add     qword ptr [r14 + 8], 8
    mov     qword ptr [r14 + 16], 0
    jmp     Lnext

Soffsets:
    .byte   Pdrop-Ldocol, P0branch-Ldocol, Pfetch-Ldocol, Pstore-Ldocol
    .byte   Pcfetch-Ldocol, Pcstore-Ldocol, Padd-Ldocol, Pnand-Ldocol
    .byte   Pu2div-Ldocol, Plt-Ldocol, Ptor-Ldocol, Pfromr-Ldocol
    .byte   Psys-Ldocol, Pconst-Ldocol, Pcolon-Ldocol, Pexit-Ldocol
    .byte   Psemi-Ldocol, 0
