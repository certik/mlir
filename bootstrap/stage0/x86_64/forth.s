# forth.s -- fast minimal multi-char Forth kernel of seed0 (x86_64).
#
# Runs a Forth program (stage1/t.fs), which aliases the 19 primitives and
# compiles a T program. Entered by the loader with rdi = argc-1,
# rsi = &argv[1], rdx = host table (fn n at rdx + 2*n), rcx = FILE.
#
# Words are 32-byte slots in a 65536-entry DJB2 hash table at dict (V + 4 MiB):
#   [0 code] [8 body] [16 hash] [24 flag]
# The 19 primitives are registered under 1-char names 'a'..'s' (whose DJB2
# hash is just the ASCII code, avoiding any string table):
#   a drop  b dup  c 0branch  d @  e !  f c@  g c!  h +  i and
#   j *  k /  l <  m >r  n r>  o sys  p vars  q :  r exit  s ; (immediate)
# Unknown tokens are treated as unsigned decimal numbers (Pconst).
#
# Registers: rbx TOS, r14 data stack, rsp return stack, rsi ip (lodsq),
# r13 vars (0 here, 8 state, 16 latest, 24 src, 32..63 free, 64 thread),
# r15 dict (V + 4 MiB), r12 xt of exit, rbp host table.
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # host table
    mov     rbx, rsi            # data stack starts with argv
    lea     r13, [rcx + 0x800000]
    lea     r15, [r13 + 0x400000]
    lea     r14, [r13 + 0xc00000]
    lea     rdx, [r13 + 128]    # here
    mov     [r13], rdx
    mov     [r13 + 24], rcx     # src = FILE
    lea     rdx, [r13 + 72]     # [V+64] = V+72, [V+72] = Linterp
    mov     [r13 + 64], rdx
    lea     rcx, [rip + Ldocol]
    lea     rax, [rcx + Linterp - Ldocol]
    mov     [rdx], rax
    lea     rsi, [rcx + Soffsets - Ldocol]
    lea     rdi, [r15 + 'a' * 32]
    mov     edx, 'a'
Linit:
    xor     eax, eax
    lodsb
    test    al, al
    jz      Linit_done
    add     rax, rcx
    stosq                       # [rdi+0] = code
    mov     [rdi], r13          # [rdi+8] = body (V, for vars)
    mov     [rdi + 8], rdx      # [rdi+16] = hash ('a'..'s')
    inc     edx
    add     rdi, 24
    jmp     Linit
Linit_done:
    mov     qword ptr [rdi - 8], 10 # 's' (;) is immediate (flag at +24)
    lea     r12, [rdi - 64]     # 'r' (exit)
Linterp:
    call    Lword               # rax = xt, r9 = decimal value
    cmp     qword ptr [rax], 0
    jnz     Linterp_def
    lea     rcx, [rip + Pconst]
    mov     [rax], rcx
    mov     [rax + 8], r9
Linterp_def:
    mov     rdx, [r13 + 8]      # state
    cmp     rdx, [rax + 24]     # flag
    ja      Lcompile
    lea     rsi, [r13 + 64]
    jmp     qword ptr [rax]
Lcompile:
    mov     rdx, [r13]          # here
    mov     [rdx], rax
    add     qword ptr [r13], 8
    jmp     Linterp

Lbye:
    mov     rdi, rbx
    jmp     rbp

# Lword: read next word from src; rax = xt in hash table, r9 = decimal value.
Lword:
    mov     rcx, [r13 + 24]
Lword_skip:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, ' '
    jbe     Lword_skip
    xor     r8d, r8d            # hash = 0
    xor     r9d, r9d            # val = 0
Lword_ch:
    imul    r8, r8, 33
    add     r8, rax
    imul    r9, r9, 10
    sub     eax, '0'
    add     r9, rax
    movzx   eax, byte ptr [rcx]
    inc     rcx
    cmp     eax, ' '
    ja      Lword_ch
    mov     [r13 + 24], rcx
    movzx   eax, r8w
    shl     rax, 5
    add     rax, r15
Lword_probe:
    mov     rdx, [rax + 16]
    cmp     rdx, r8
    je      Lword_ret
    test    rdx, rdx
    jz      Lword_new
    add     rax, 32
    jmp     Lword_probe
Lword_new:
    mov     [rax + 16], r8
Lword_ret:
    ret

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
Pexit:                          # r: exit
    pop     rsi
    jmp     Lnext
Pconst:                         # p: vars ( -- V ) / decimal literals
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [rax + 8]
    jmp     Lnext
P0branch:                       # c: 0branch ( f -- )
    lodsq
    test    rbx, rbx
    cmovz   rsi, rax
    jmp     Pdrop
Pfetch:                         # d: @ ( a -- n )
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:                         # e: ! ( n a -- )
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], rax
    jmp     Pdrop
Pcfetch:                        # f: c@ ( a -- c )
    movzx   ebx, byte ptr [rbx]
    jmp     Lnext
Pcstore:                        # g: c! ( c a -- )
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], al
    jmp     Pdrop
Padd:                           # h: + ( a b -- a+b )
    add     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pand:                           # i: and ( a b -- a&b )
    and     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pmul:                           # j: * ( a b -- a*b )
    imul    rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pdiv:                           # k: / ( a b -- a/b )
    mov     rax, [r14]
    add     r14, 8
    cqo
    idiv    rbx
    mov     rbx, rax
    jmp     Lnext
Plt:                            # l: < ( a b -- a<b )
    cmp     [r14], rbx
    setl    bl
    movzx   ebx, bl
    add     r14, 8
    jmp     Lnext
Ptor:                           # m: >r ( a -- )
    push    rbx
    jmp     Pdrop
Pfromr:                         # n: r> ( -- a )
    sub     r14, 8
    mov     [r14], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # o: sys ( n a b c -- r )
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
Pcolon:                         # q: : NAME
    call    Lword
    lea     rcx, [rip + Ldocol]
    mov     [rax], rcx
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    mov     [r13 + 16], rax
    mov     qword ptr [r13 + 8], 10
    jmp     Lnext
Psemi:                          # s: ; (immediate)
    mov     rcx, [r13]
    mov     [rcx], r12
    add     qword ptr [r13], 8
    mov     qword ptr [r13 + 8], 0
    jmp     Lnext

Soffsets:
    .byte   Pdrop-Ldocol, Pdup-Ldocol, P0branch-Ldocol, Pfetch-Ldocol, Pstore-Ldocol
    .byte   Pcfetch-Ldocol, Pcstore-Ldocol, Padd-Ldocol, Pand-Ldocol, Pmul-Ldocol
    .byte   Pdiv-Ldocol, Plt-Ldocol, Ptor-Ldocol, Pfromr-Ldocol, Psys-Ldocol
    .byte   Pconst-Ldocol, Pcolon-Ldocol, Pexit-Ldocol, Psemi-Ldocol, 0
