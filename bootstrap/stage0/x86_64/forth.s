# forth.s -- Forth-C kernel of seed0 (x86_64): zero Forth, compiles Forth-C directly.
#
# Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
# programs (cc_s.c, vm2x64.c) to threaded code and runs them.
# Entered by the loader with rdi = argc-1, rsi = &argv[1],
# rdx = host table (fn n at rdx + 2*n), rcx = FILE.
#
# Delimiters: whitespace (<= ' '), '(', ')', ';', '{'.
# Comments: '#' and '//' skip to '\n'.
# Words are 32-byte slots in a 65536-entry DJB2 hash table at dict (V + 4 MiB):
#   [0 code] [8 body] [16 hash] [24 flag]
# Unknown tokens are treated as unsigned decimal numbers (Pconst).
#
# Registers: rbx TOS, r14 data stack, rsp return stack, rsi ip (lodsq),
# r13 vars (0 here, 8 state, 16 latest, 24 src, 32..63 free, 64 thread),
# r15 dict (V + 4 MiB), r12 Ldocol, rbp host table.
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
    # Initialize dictionary from Snames (null-terminated) + Soffsets (word) + Sflags (byte).
    # Each entry in Snames: <flag byte> <name bytes> 0; terminated by 0xff.
    lea     rcx, [r12 + Snames - Ldocol]
    lea     rsi, [r12 + Soffsets - Ldocol]
Linit:
    movzx   edx, byte ptr [rcx] # flag byte (0 or 10; 0xff = end)
    cmp     dl, 0xff
    je      Linterp
    inc     rcx
    xor     r8d, r8d
Linit_h:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Linit_put
    imul    r8, r8, 33
    add     r8, rax
    jmp     Linit_h
Linit_put:
    push    rdx
    call    Lprobe              # rax = slot for hash r8
    pop     rdx
    movzx   edi, word ptr [rsi]
    add     rsi, 2
    add     rdi, r12
    mov     [rax], rdi          # code
    mov     [rax + 8], r13      # body (V, for vars)
    mov     [rax + 24], rdx     # flag
    jmp     Linit

Linterp:
    call    Lword               # rax = xt, r9 = decimal value
    cmp     qword ptr [rax], 0
    jnz     Linterp_def
    lea     rcx, [r12 + Pconst - Ldocol]
    mov     [rax], rcx
    mov     [rax + 8], r9
Linterp_def:
    mov     rdx, [r13 + 8]      # state
    cmp     rdx, [rax + 24]     # flag
    ja      Lcompile
    lea     rsi, [r13 + 64]
    jmp     qword ptr [rax]
Lcompile:
    call    Lemit
    jmp     Linterp

Lbye:
    mov     rdi, rbx
    jmp     rbp

# Lemit: append rax to [here], advance here by 8. Clobbers rdx.
Lemit:
    mov     rdx, [r13]
    mov     [rdx], rax
    add     qword ptr [r13], 8
    ret

# Ldelim: ZF=1 if eax is delimiter (<= ' ', '(', ')', ';', '{').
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
    xor     edx, edx            # set ZF=1
    ret

# Lword: read next word from src; rax = xt in hash table, r9 = decimal value.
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
    xor     r8d, r8d            # hash
    xor     r9d, r9d            # decimal value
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
    jmp     Lprobe
Lword_eol:
    movzx   eax, byte ptr [rcx]
    inc     rcx
    test    eax, eax
    jz      Lbye
    cmp     eax, 10
    jne     Lword_eol
    jmp     Lword_skip

# Lprobe: find or insert hash r8 in dict; returns rax = slot. Clobbers rdx.
Lprobe:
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
Pexit:
    pop     rsi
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
Pexec:
    mov     rax, rbx
    mov     rbx, [r14]
    add     r14, 8
    jmp     qword ptr [rax]
Pvoid:                          # void NAME() {
    call    Lword
    mov     [rax], r12
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    mov     [r13 + 16], rax
    mov     qword ptr [r13 + 8], 10
    jmp     Lnext
Pend:                           # } (immediate)
    mov     r8d, (('r'*33+'e')*33+'t')
    call    Lprobe
    call    Lemit
    mov     qword ptr [r13 + 8], 0
    jmp     Lnext
Pvar:                           # VAR(NAME);
    call    Lword
    lea     rcx, [r12 + Pconst - Ldocol]
    mov     [rax], rcx
    mov     rcx, [r13]
    mov     [rax + 8], rcx
    add     qword ptr [r13], 8
    jmp     Lnext
Pfwd:                           # FWD(NAME); (immediate)
    call    Lword
    jmp     Lnext
Pxt:                            # XT(NAME) (immediate)
    mov     r8d, (('l'*33+'i')*33+'t')
    call    Lprobe
    call    Lemit
    call    Lword
    call    Lemit
    jmp     Lnext
Pif:                            # IF (immediate)
    mov     r8d, ('j'*33+'z')
    call    Lprobe
    call    Lemit
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [r13]
    xor     eax, eax
    call    Lemit
    jmp     Lnext
Pelse:                          # ELSE (immediate)
    mov     r8d, (('j'*33+'m')*33+'p')
    call    Lprobe
    call    Lemit
    mov     rax, [r13]
    xchg    rbx, rax            # old patch in rax, new patch in rbx
    push    rax
    xor     eax, eax
    call    Lemit
    pop     rax
    mov     rdx, [r13]
    mov     [rax], rdx
    jmp     Lnext
Pthen:                          # THEN (immediate)
    mov     rax, [r13]
    mov     [rbx], rax
    jmp     Pdrop
Pbegin:                         # BEGIN (immediate)
    sub     r14, 8
    mov     [r14], rbx
    mov     rbx, [r13]
    jmp     Lnext
Pwhile:                         # WHILE (immediate)
    mov     r8d, ('j'*33+'z')
    call    Lprobe
    call    Lemit
    mov     rax, [r13]
    sub     r14, 8
    mov     [r14], rax          # push patch_addr under begin_addr (rbx)
    xor     eax, eax
    call    Lemit
    jmp     Lnext
Prepeat:                        # REPEAT (immediate)
    mov     r8d, (('j'*33+'m')*33+'p')
    call    Lprobe
    call    Lemit
    mov     rax, rbx            # begin_addr
    call    Lemit
    mov     rbx, [r14]          # patch_addr
    add     r14, 8
    jmp     Pthen

Soffsets:
    .word   Pdrop-Ldocol, Pdup-Ldocol, P0branch-Ldocol, Pbranch-Ldocol, Plit-Ldocol
    .word   Pfetch-Ldocol, Pstore-Ldocol, Pcfetch-Ldocol, Pcstore-Ldocol
    .word   Padd-Ldocol, Pand-Ldocol, Pmul-Ldocol, Pdiv-Ldocol, Plt-Ldocol
    .word   Ptor-Ldocol, Pfromr-Ldocol, Psys-Ldocol, Pconst-Ldocol, Pexit-Ldocol, Pexec-Ldocol
    .word   Pvoid-Ldocol, Pend-Ldocol, Pvar-Ldocol, Lnext-Ldocol, Lnext-Ldocol
    .word   Pfwd-Ldocol, Pxt-Ldocol, Pif-Ldocol, Pelse-Ldocol, Pthen-Ldocol
    .word   Pbegin-Ldocol, Pwhile-Ldocol, Prepeat-Ldocol

Snames:
    .byte   0;  .asciz "drop"
    .byte   0;  .asciz "dup"
    .byte   0;  .asciz "jz"
    .byte   0;  .asciz "jmp"
    .byte   0;  .asciz "lit"
    .byte   0;  .asciz "ld"
    .byte   0;  .asciz "st"
    .byte   0;  .asciz "ldb"
    .byte   0;  .asciz "stb"
    .byte   0;  .asciz "add"
    .byte   0;  .asciz "and_"
    .byte   0;  .asciz "mul"
    .byte   0;  .asciz "div_"
    .byte   0;  .asciz "lt"
    .byte   0;  .asciz "tor"
    .byte   0;  .asciz "rfr"
    .byte   0;  .asciz "sys"
    .byte   0;  .asciz "vars"
    .byte   0;  .asciz "ret"
    .byte   0;  .asciz "exec"
    .byte   0;  .asciz "void"
    .byte   10; .asciz "}"
    .byte   0;  .asciz "VAR"
    .byte   10; .asciz "push"
    .byte   10; .asciz "MAIN"
    .byte   10; .asciz "FWD"
    .byte   10; .asciz "XT"
    .byte   10; .asciz "IF"
    .byte   10; .asciz "ELSE"
    .byte   10; .asciz "THEN"
    .byte   10; .asciz "BEGIN"
    .byte   10; .asciz "WHILE"
    .byte   10; .asciz "REPEAT"
    .byte   0xff
