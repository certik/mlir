# forth.s -- minimal Forth-C kernel of seed0 (x86_64): zero Forth, zero string table.
#
# Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
# programs (cc_s.c, vm2x64.c) to threaded code and runs them.
# Delimiters: whitespace (<= ' '), '(', ')', ';', '{'. Comments: '#' and '//' to '\n'.
#
# 28 primitives registered at consecutive ASCII slots '_' (95) .. '}' (125),
# zero string table (for 1-char word c, DJB2 hash is c):
#   _ push(nop)  a drop  b dup  c jz  d jmp  e lit  f ld  g st  h ldb  i stb
#   j add  k and_  l mul  m div_  n lt  o tor  p rfr  q sys  r vars  s ret  t exec
#   u void(:)  v VAR  w FWD  x XT  y IF  z THEN  } end(;)
# Immediate flag = 10 on: _ w x y z } (encoded in bit 15 of Soffsets).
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
    lea     r12, [rip + Ldocol]
    lea     rax, [r12 + Linterp - Ldocol]
    mov     [rdx], rax
    lea     rsi, [r12 + Soffsets - Ldocol]
    lea     rdi, [r15 + '_' * 32]
    mov     edx, '_'
Linit:
    movzx   eax, word ptr [rsi]
    add     rsi, 2
    test    eax, eax
    jz      Linterp
    mov     ecx, eax
    shr     ecx, 15             # bit 15 = immediate flag (0 or 1)
    and     eax, 0x7fff
    add     rax, r12
    stosq                       # [rdi+0] = code
    mov     [rdi], r13          # [rdi+8] = body (V, for vars)
    mov     [rdi + 8], rdx      # [rdi+16] = hash ('_'..'}')
    mov     [rdi + 16], rcx     # [rdi+24] = flag (0 or 1)
    inc     edx
    add     rdi, 24
    jmp     Linit

Linterp:
    call    Lword               # rax = xt, r9 = decimal value
    cmp     qword ptr [rax], 0
    jnz     Linterp_def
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

Ldelim:
    cmp     eax, ' '
    jbe     Ldelim_yes
    cmp     eax, '('
    je      Ldelim_yes
    cmp     eax, ')'
    je      Ldelim_yes
    cmp     eax, ';'
    je      Ldelim_yes
    cmp     eax, '{'
    ret
Ldelim_yes:
    xor     edx, edx
    ret

Lword:
    mov     rcx, [r13 + 24]
Lword_skip:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, '#'
    je      Lword_eol
    cmp     eax, '/'
    jne     Lword_chk
    cmp     byte ptr [rcx], '/'
    je      Lword_eol
Lword_chk:
    call    Ldelim
    je      Lword_skip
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
    call    Ldelim
    jne     Lword_ch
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
Lword_eol:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, 10
    jne     Lword_eol
    jmp     Lword_skip

# ---------------------------------------------------------------- primitives
Ldocol:
    push    rsi
    mov     rsi, [rax + 8]
Lnext:
    lodsq
    jmp     qword ptr [rax]
Pdrop:
    mov     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pdup:
    sub     r14, 8
    mov     [r14], rbx
    jmp     Lnext
Pconst:
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [rax + 8]
    jmp     Lnext
Plit:
    sub     r14, 8
    mov     [r14], rbx
    lodsq
    mov     rbx, rax
    jmp     Lnext
P0branch:
    lodsq
    test    rbx, rbx
    cmovz   rsi, rax
    jmp     Pdrop
Pbranch:
    mov     rsi, [rsi]
    jmp     Lnext
Pfetch:
    mov     rbx, [rbx]
    jmp     Lnext
Pstore:
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], rax
    jmp     Pdrop
Pcfetch:
    movzx   ebx, byte ptr [rbx]
    jmp     Lnext
Pcstore:
    mov     rax, [r14]
    add     r14, 8
    mov     [rbx], al
    jmp     Pdrop
Padd:
    add     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pand:
    and     rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pmul:
    imul    rbx, [r14]
    add     r14, 8
    jmp     Lnext
Pdiv:
    mov     rax, [r14]
    add     r14, 8
    cqo
    idiv    rbx
    mov     rbx, rax
    jmp     Lnext
Plt:
    cmp     [r14], rbx
    setl    bl
    movzx   ebx, bl
    add     r14, 8
    jmp     Lnext
Ptor:
    push    rbx
    jmp     Pdrop
Pfromr:
    sub     r14, 8
    mov     [r14], rbx
    pop     rbx
    jmp     Lnext
Psys:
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
Pexit:
    pop     rsi
    jmp     Lnext
Pexec:
    mov     rax, rbx
    mov     rbx, [r14]
    add     r14, 8
    jmp     qword ptr [rax]
Pvoid:                          # u: void NAME() {
    call    Lword
    mov     [rax], r12
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    mov     [r13 + 16], rax
    mov     qword ptr [r13 + 8], 1
    jmp     Lnext
Pvar:                           # v: VAR(NAME);
    call    Lword
    lea     rcx, [r12 + Pconst - Ldocol]
    mov     [rax], rcx
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    add     qword ptr [r13], 8
    jmp     Lnext
Pfwd:                           # w: FWD(NAME); (immediate)
    call    Lword
    jmp     Lnext
Pxt:                            # x: XT(NAME) (immediate)
    lea     rax, [r15 + 'e' * 32]
    call    Lemit
    call    Lword
    call    Lemit
    jmp     Lnext
Pif:                            # y: IF (immediate)
    lea     rax, [r15 + 'c' * 32]
    call    Lemit
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [r13]
    xor     eax, eax
    call    Lemit
    jmp     Lnext
Pthen:                          # z: THEN (immediate)
    mov     rax, [r13]
    mov     [rbx], rax
    jmp     Pdrop
Pend:                           # }: end function (immediate)
    lea     rax, [r15 + 's' * 32]
    call    Lemit
    mov     qword ptr [r13 + 8], 0
    jmp     Lnext

Soffsets:
    .word   (Lnext-Ldocol)|0x8000, Lnext-Ldocol                                   # _ `
    .word   Pdrop-Ldocol, Pdup-Ldocol, P0branch-Ldocol, Pbranch-Ldocol, Plit-Ldocol # a b c d e
    .word   Pfetch-Ldocol, Pstore-Ldocol, Pcfetch-Ldocol, Pcstore-Ldocol          # f g h i
    .word   Padd-Ldocol, Pand-Ldocol, Pmul-Ldocol, Pdiv-Ldocol, Plt-Ldocol        # j k l m n
    .word   Ptor-Ldocol, Pfromr-Ldocol, Psys-Ldocol, Pconst-Ldocol, Pexit-Ldocol, Pexec-Ldocol # o p q r s t
    .word   Pvoid-Ldocol, Pvar-Ldocol                                             # u v
    .word   (Pfwd-Ldocol)|0x8000, (Pxt-Ldocol)|0x8000, (Pif-Ldocol)|0x8000, (Pthen-Ldocol)|0x8000 # w x y z
    .word   Lnext-Ldocol, Lnext-Ldocol, (Pend-Ldocol)|0x8000, 0                   # { | } end
