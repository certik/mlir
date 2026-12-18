# forth.s -- zero-#ifdef Forth-C kernel of seed0 (x86_64): zero Forth, zero string table.
#
# Runs stage1/t_cc.c (100% identical C compiled by clang -fwrapv with fc.h and
# executed by seed0 — zero #ifdefs!).
# Undefined non-digit words ('(', ')', ';', '{', 'LIT', 'MAIN', '#include', '"fc.h"')
# are ignored as immediate no-ops; undefined digit-starting words become Pconst.
#
# 21 primitives registered at 'a'..'u' (zero string table, 1-byte delta offsets,
# direct-mapped 65536-slot DJB2 table at dict = V + 4 MiB):
#   a vars(Pconst)  b drop  c jz  d jmp  e lit(XT)  f @  g !  h +  i and  j *  k <
#   l >r  m r>  n sys  o exit  p exec  q void(:)
#   r end(;)  s FWD  t IF  u THEN   (immediate: flag = 1 for >= 'r')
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
    jz      Linterp
    add     rcx, rax
    mov     [rdi], rcx          # [rdi+0] = code
    mov     [rdi + 8], r13      # [rdi+8] = body (V, for vars)
    cmp     dl, 'r'
    setge   al
    mov     [rdi + 24], rax     # [rdi+24] = flag (1 for r s t u)
    inc     edx
    add     rdi, 32
    jmp     Linit

Linterp:
    call    Lword               # rax = xt, r9 = decimal value, r10b = is_digit
    cmp     qword ptr [rax], 0
    jnz     Linterp_def
    test    r10b, r10b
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
# returns rax = dict + (djb2 & 0xffff) * 32, r9 = decimal value, r10b = is_digit.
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
    cmp     edx, 9
    setbe   r10b
    xor     r8d, r8d
    xor     r9d, r9d
Lword_ch:
    imul    r8d, r8d, 33
    add     r8d, eax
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
    ret

# ---------------------------------------------------------------- primitives ('a'..'u')
Ldocol:
    push    rsi
    mov     rsi, [rax + 8]
Lnext:
    lodsq
    jmp     qword ptr [rax]
Pconst:                         # a: vars / decimal literals
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [rax + 8]
    jmp     Lnext
Pdrop:                          # b
    mov     rbx, [r14]
    add     r14, 8
    jmp     Lnext
P0branch:                       # c
    lodsq
    test    rbx, rbx
    cmovz   rsi, rax
    jmp     Pdrop
Pbranch:                        # d
    mov     rsi, [rsi]
    jmp     Lnext
Plit:                           # e: lit / XT ( NAME )
    sub     r14, 8
    mov     [r14], rbx
    lodsq
    mov     rbx, rax
    jmp     Lnext
Pfetch:                         # f
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:                         # g
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], rax
    jmp     Pdrop
Padd:                           # h
    add     rbx, [r14]
    jmp     Lpop1
Pand:                           # i
    and     rbx, [r14]
    jmp     Lpop1
Pmul:                           # j
    imul    rbx, [r14]
    jmp     Lpop1
Plt:                            # k
    cmp     [r14], rbx
    setl    bl
    movzx   ebx, bl
Lpop1:
    add     r14, 8
    jmp     Lnext
Ptor:                           # l
    push    rbx
    jmp     Pdrop
Pfromr:                         # m
    sub     r14, 8
    mov     [r14], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # n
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
Pexit:                          # o: ret
    pop     rsi
    jmp     Lnext
Pexec:                          # p: exec
    mov     rax, rbx
    mov     rbx, [r14]
    add     r14, 8
    jmp     qword ptr [rax]
Pvoid:                          # q: void NAME ( ) {
    call    Lword
    mov     [rax], r12
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    mov     byte ptr [r13 + 8], 1
    jmp     Lnext
Pend:                           # r: end function (immediate)
    lea     rax, [r15 + 'o' * 32]
    and     qword ptr [r13 + 8], 0
    jmp     Lcompile
Pfwd:                           # s: FWD ( NAME ) (immediate)
    call    Lword               # skip '('
    call    Lword               # NAME
    mov     [rax], r12          # mark defined (Ldocol)
    jmp     Lnext
Pif:                            # t: IF (immediate)
    lea     rax, [r15 + 'c' * 32]
    call    Lemit
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [r13]
    xor     eax, eax
    jmp     Lcompile
Pthen:                          # u: THEN (immediate)
    mov     rax, [r13]
    mov     [rbx], rax
    jmp     Pdrop

Soffsets:
    .byte   Pconst-Ldocol, Pdrop-Pconst, P0branch-Pdrop, Pbranch-P0branch, Plit-Pbranch # a b c d e
    .byte   Pfetch-Plit, Pstore-Pfetch, Padd-Pstore, Pand-Padd, Pmul-Pand               # f g h i j
    .byte   Plt-Pmul, Ptor-Plt, Pfromr-Ptor, Psys-Pfromr, Pexit-Psys                    # k l m n o
    .byte   Pexec-Pexit, Pvoid-Pexec, Pend-Pvoid, Pfwd-Pend, Pif-Pfwd, Pthen-Pif, 0     # p q r s t u end
