# forth.s -- minimal Forth-C kernel of seed0 (x86_64): zero Forth, zero string table.
#
# Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
# programs (cc_s.c, vm2x64.c) to threaded code and runs them.
# Undefined non-digit words (such as '(', ')', ';', '{', 'N', '#include', '"fc.h"')
# are ignored as immediate no-ops; undefined digit-starting words become Pconst.
#
# 21 primitives registered at 'a'..'u' (zero string table, 1-byte delta offsets)
# plus '}' (ASCII 125 = end function):
#   a drop  b dup  c jz  d @  e !  f c@  g c!  h +  i and  j *  k /  l <
#   m >r  n r>  o sys  p vars(Pconst)  q exit  r void(:)  s XT  t IF  u THEN  } end(;)
# Immediate flag = 1 for >= 's' (s t u }).
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # host table
    mov     rbx, rsi            # data stack starts with argv
    lea     r13, [rcx + 0x800000]
    lea     r15, [r13 + 0x400000]
    lea     r14, [r13 + 0xc00000]
    lea     rdx, [r13 + 160]    # here (V+80..V+159 free for globals)
    mov     [r13], rdx
    mov     [r13 + 24], rcx     # src = FILE
    lea     rdx, [r13 + 72]     # [V+64] = V+72, [V+72] = Linterp
    mov     [r13 + 64], rdx
    lea     r12, [rip + Ldocol]
    lea     rax, [rip + Linterp]
    mov     [rdx], rax
    lea     rsi, [rip + Soffsets]
    lea     rdi, [r15 + 'a' * 32]
    mov     rcx, r12
    mov     edx, 'a'
Linit:
    xor     eax, eax
    lodsb
    test    al, al
    jz      Linit_skip
    add     rcx, rax
    mov     [rdi], rcx          # [rdi+0] = code
    mov     [rdi + 8], r13      # [rdi+8] = body (V, for vars)
    mov     [rdi + 16], rdx     # [rdi+16] = hash ('a'..'}')
    cmp     dl, 's'
    setge   al
    mov     [rdi + 24], rax     # [rdi+24] = flag (1 for s t u })
Linit_skip:
    inc     edx
    add     rdi, 32
    cmp     dl, '}' + 1
    jne     Linit

Linterp:
    call    Lword               # rax = xt, r9 = decimal value, r10b = is_digit
    cmp     qword ptr [rax], 0
    jnz     Linterp_def
    test    r10d, r10d
    jz      Linterp             # undefined non-digit -> immediate no-op!
    lea     rcx, [r12 + Pconst - Ldocol]
    mov     [rax], rcx
    mov     [rax + 8], r9
Linterp_def:
    mov     rdx, [r13 + 8]      # state (0 or 1)
    cmp     rdx, [rax + 24]     # flag (0 or 1)
    ja      Lcompile
    lea     rsi, [r13 + 64]
    jmp     qword ptr [rax]
Lcompile:
    call    Lemit
    jmp     Linterp

Lbye:
    mov     rdi, rbx
    jmp     rbp

Lemit:
    mov     rdx, [r13]
    mov     [rdx], rax
    add     qword ptr [r13], 8
    ret

# Lword: read next whitespace-delimited word from src;
# returns rax = xt, r9 = decimal value, r10d = 1 if first char is '0'..'9'.
Lword:
    mov     rcx, [r13 + 24]
Lword_skip:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, ' '
    jbe     Lword_skip
    lea     edx, [rax - '0']
    xor     r10d, r10d
    cmp     edx, 9
    setbe   r10b
    xor     r8d, r8d
    xor     r9d, r9d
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
Lprobe_lp:
    mov     rdx, [rax + 16]
    cmp     rdx, r8
    je      Lprobe_ret
    test    rdx, rdx
    jz      Lprobe_new
    add     rax, 32
    jmp     Lprobe_lp
Lprobe_new:
    mov     [rax + 16], r8
Lprobe_ret:
    ret

# ---------------------------------------------------------------- primitives ('a'..'u' + '}')
Ldocol:
    push    rsi
    mov     rsi, [rax + 8]
Lnext:
    lodsq
    jmp     qword ptr [rax]
Pdrop:                          # a
    mov     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pdup:                           # b
    sub     r14, 8
    mov     [r14], rbx
    jmp     Lnext
P0branch:                       # c
    lodsq
    test    rbx, rbx
    cmovz   rsi, rax
    jmp     Pdrop
Pfetch:                         # d
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:                         # e
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], rax
    jmp     Pdrop
Pcfetch:                        # f
    movzx   ebx, byte ptr [rbx]
    jmp     Lnext
Pcstore:                        # g
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], al
    jmp     Pdrop
Padd:                           # h
    add     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pand:                           # i
    and     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pmul:                           # j
    imul    rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pdiv:                           # k
    mov     rax, [r14]
    add     r14, 8
    cqo
    idiv    rbx
    mov     rbx, rax
    jmp     Lnext
Plt:                            # l
    cmp     [r14], rbx
    setl    bl
    movzx   ebx, bl
    add     r14, 8
    jmp     Lnext
Ptor:                           # m
    push    rbx
    jmp     Pdrop
Pfromr:                         # n
    sub     r14, 8
    mov     [r14], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # o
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
Pconst:                         # p: vars / decimal literals
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [rax + 8]
    jmp     Lnext
Pexit:                          # q: ret
    pop     rsi
    jmp     Lnext
Pvoid:                          # r: void NAME ( ) {
    call    Lword
    mov     [rax], r12
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    mov     qword ptr [r13 + 8], 1
    jmp     Lnext
Pxt:                            # s: XT ( NAME ) (immediate; uses 'v' = lit defined in t_cc.c)
    lea     rax, [r15 + 'v' * 32]
    call    Lemit
    call    Lword               # skip '('
    call    Lword               # NAME
    call    Lemit
    jmp     Lnext
Pif:                            # t: IF (immediate)
    lea     rax, [r15 + 'c' * 32]
    call    Lemit
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [r13]
    xor     eax, eax
    call    Lemit
    jmp     Lnext
Pthen:                          # u: THEN (immediate)
    mov     rax, [r13]
    mov     [rbx], rax
    jmp     Pdrop
Pend:                           # }: end function (immediate)
    lea     rax, [r15 + 'q' * 32]
    call    Lemit
    mov     qword ptr [r13 + 8], 0
    jmp     Lnext

Soffsets:
    .byte   Pdrop-Ldocol, Pdup-Pdrop, P0branch-Pdup, Pfetch-P0branch, Pstore-Pfetch     # a b c d e
    .byte   Pcfetch-Pstore, Pcstore-Pcfetch, Padd-Pcstore, Pand-Padd, Pmul-Pand         # f g h i j
    .byte   Pdiv-Pmul, Plt-Pdiv, Ptor-Plt, Pfromr-Ptor, Psys-Pfromr                     # k l m n o
    .byte   Pconst-Psys, Pexit-Pconst, Pvoid-Pexit, Pxt-Pvoid, Pif-Pxt, Pthen-Pif       # p q r s t u
    .byte   0, 0, 0, 0, 0, 0, 0, Pend-Pthen                                             # v w x y z { | }
