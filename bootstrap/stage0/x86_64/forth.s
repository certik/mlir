# forth.s -- minimal Forth-C kernel of seed0 (x86_64): zero Forth, zero string table.
#
# Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
# programs (cc_s.c, vm2x64.c) to threaded code and runs them.
# Undefined non-digit words (such as '(', ')', ';', '{', 'N', '#include', '"fc.h"')
# are ignored as immediate no-ops; undefined digit-starting words become Pconst.
#
# 15 primitives registered at 'a'..'o' (zero string table, 1-byte delta offsets,
# direct-mapped 65536-slot DJB2 table at dict = V + 4 MiB):
#   a vars(Pconst)  b drop  c jz  d @  e !  f +  g and  h *  i <
#   j >r  k r>  l sys  m exit  n void(:)  o end(;)
# Immediate flag = 1 for 'o' (end), 'p' (IF), 'q' (THEN).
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
Linit_skip:
    xor     eax, eax
    cmp     dl, 'o'
    setge   al
    mov     [rdi + 24], rax     # [rdi+24] = flag (1 for o p q)
    inc     edx
    add     rdi, 32
    cmp     dl, 'q' + 1
    jne     Linit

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
    mov     rdx, [r13]
    mov     [rdx], rax
    add     qword ptr [r13], 8
    jmp     Linterp

Lbye:
    mov     rdi, rbx
    jmp     rbp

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

# ---------------------------------------------------------------- primitives ('a'..'o')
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
Pfetch:                         # d
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:                         # e
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], rax
    jmp     Pdrop
Padd:                           # f
    add     rbx, [r14]
    jmp     Lpop1
Pand:                           # g
    and     rbx, [r14]
    jmp     Lpop1
Pmul:                           # h
    imul    rbx, [r14]
    jmp     Lpop1
Plt:                            # i
    cmp     [r14], rbx
    setl    bl
    movzx   ebx, bl
Lpop1:
    add     r14, 8
    jmp     Lnext
Ptor:                           # j
    push    rbx
    jmp     Pdrop
Pfromr:                         # k
    sub     r14, 8
    mov     [r14], rbx
    pop     rbx
    jmp     Lnext
Psys:                           # l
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
Pexit:                          # m: ret
    pop     rsi
    jmp     Lnext
Pvoid:                          # n: void NAME ( ) {
    call    Lword
    mov     [rax], r12
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    mov     qword ptr [r13 + 8], 1
    jmp     Lnext
Pend:                           # o: end function (immediate)
    lea     rax, [r15 + 'm' * 32]
    mov     qword ptr [r13 + 8], 0
    jmp     Lcompile

Soffsets:
    .byte   Pconst-Ldocol, Pdrop-Pconst, P0branch-Pdrop, Pfetch-P0branch, Pstore-Pfetch # a b c d e
    .byte   Padd-Pstore, Pand-Padd, Pmul-Pand, Plt-Pmul, Ptor-Plt                       # f g h i j
    .byte   Pfromr-Ptor, Psys-Pfromr, Pexit-Psys, Pvoid-Pexit, Pend-Pvoid, 0, 0         # k l m n o p q
