# forth.s -- the Forth kernel of seed0 (x86_64): runs a Forth program,
# such as stage1/t.fs. The loader (stage0/<os>/loader.s) jumps to its
# first byte when FILE is not an image, with rdi = argc - 1, rsi = &argv[1]
# (argv[0] is FILE), rdx = the host function table and rcx = FILE (see
# stage0/README.md). The Forth itself, which is the same on every CPU, is
# described in stage1/FORTH.md.
#
# This Forth is indirect threaded. Every word is a 32-byte slot of a hash
# table:
#     [hash of the name] [code] [body] [flag: 10 if immediate]
# and the slot's address is the word's execution token (xt). A word runs by
# jumping to its code with the xt in rdi; the code of a colon definition
# (Ldocol) runs the list of xts at its body.
#
# Registers: rax the top of the data stack, r13 the rest of it (8-byte
# cells, growing down), rsp the return stack (8-byte cells), r12 the
# instruction pointer, r14 the variables, r15 the hash table, rbx the xt of
# exit, rbp the host table.
# The variables, at r14:  0 here (where the next cell is compiled),
# 8 state (10: compiling), 16 latest (the last word defined by :),
# 24 src (where the outer interpreter reads); at 64 a thread that runs it.
#
# Memory, in the loader's 1 GiB after FILE (which must be less than 8 MiB):
# at r14 = FILE + 8 MiB the variables and the definitions, at r15 = r14 +
# 4 MiB the hash table, and at r14 + 12 MiB the top of the data stack,
# which starts with argv (so argv[0] is FILE).
.intel_syntax noprefix
Lforth:
    mov     rbp, rdx            # the host table
    mov     rax, rsi            # the data stack: argv
    lea     r14, [rcx + 0x800000]
    lea     r15, [r14 + 0x400000]
    lea     r13, [r14 + 0xc00000]
    lea     rdx, [r14 + 128]    # here
    mov     [r14], rdx
    lea     rdx, [r14 + 64]     # the thread at 64: [r14+64] is its own xt,
    mov     [rdx], rdx          # whose code (at +72) is Linterp
    lea     r8, [rip + Linterp]
    mov     [rdx + 8], r8
    push    rcx                 # save FILE
    lea     rdx, [rip + Snames] # define the primitives: read their names
    mov     [r14 + 24], rdx
    lea     r12, [rip + Soffsets]
Linit:
    movzx   edx, word ptr [r12] # its code: Ldocol + offset; its body r14
    add     r12, 2
    test    edx, edx
    jz      Linit_done
    mov     rbx, rdi            # the one before the last: exit
    push    rdx
    call    Lword
    pop     rdx
    lea     rcx, [rip + Ldocol]
    add     rcx, rdx
    mov     [rdi + 8], rcx
    mov     [rdi + 16], r14
    jmp     Linit
Linit_done:
    mov     qword ptr [rdi + 24], 10 # the last, ;, is immediate
    pop     rcx
    mov     [r14 + 24], rcx     # src = FILE
Linterp:
    call    Lword               # rdi = the word's slot
    mov     r9, [rdi + 8]
    test    r9, r9
    jnz     Lfound
    test    r8, r8              # a new word that is not a number
    jnz     Lfail
    lea     r9, [rip + Pconst]  # a number: a word that pushes it
    mov     [rdi + 8], r9
    mov     [rdi + 16], r11
Lfound:
    mov     rdx, [r14 + 8]      # compile it if state > immediate
    cmp     rdx, [rdi + 24]
    ja      Lcompile
    lea     r12, [r14 + 64]     # run it, then come back here
    jmp     r9
Lcompile:
    mov     rdx, [r14]
    mov     [rdx], rdi
    add     qword ptr [r14], 8
    jmp     Linterp

# Lfail: exit(111). Lbye: exit(rax).
Lfail:
    mov     eax, 111
Lbye:
    mov     rdi, rax
    jmp     rbp

# Lword: read the next word at src; rdi = its slot (a new one if the name is
# new), r11 = its value as a decimal number, r8 = 0 if it is one. Preserves
# rax. At the end of the source: exit(rax).
Lword:
    mov     rsi, [r14 + 24]
Lword_skip:
    movzx   edx, byte ptr [rsi]
    inc     rsi
    test    edx, edx
    jz      Lbye
    cmp     edx, ' '
    jbe     Lword_skip
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r8d, r8d
    mov     rcx, 0x100000001b3  # the hash: h = h * 0x100000001b3 + c
Lword_char:
    imul    r10, rcx
    add     r10, rdx
    sub     edx, '0'            # the number
    imul    r11, r11, 10
    add     r11, rdx
    cmp     edx, 10
    cmovae  r8, rcx             # not a digit
    movzx   edx, byte ptr [rsi]
    inc     rsi
    cmp     edx, ' '
    ja      Lword_char
    mov     [r14 + 24], rsi     # src: after the character that ended it
    movzx   edi, r10w           # the slot: number h & 0xffff, or the next
    shl     rdi, 5              # one that is free or has the same hash
    add     rdi, r15
Lword_find:
    mov     rdx, [rdi]
    cmp     rdx, r10
    je      Lword_ret
    test    rdx, rdx
    jz      Lword_new
    add     rdi, 32
    jmp     Lword_find
Lword_new:
    mov     [rdi], r10
Lword_ret:
    ret

# ---------------------------------------------------------------- primitives
# Each is listed with its stack effect. Lnext runs the next xt of the
# thread; Ldocol (the code of a colon definition) starts its body. Other
# common words (dup swap over lit - = or branch ...) are defined in Forth
# at the start of stage1/t.fs.
Ldocol:
    push    r12
    mov     r12, [rdi + 16]
Lnext:
    mov     rdi, [r12]
    add     r12, 8
    jmp     qword ptr [rdi + 8]
Pdrop:                          # drop ( a -- )
    mov     rax, [r13]
    add     r13, 8
    jmp     Lnext
Pexit:                          # exit: return from a colon definition
    pop     r12
    jmp     Lnext
Pconst:                         # vars, a number ( -- n ): its body
    sub     r13, 8
    mov     [r13], rax
    mov     rax, [rdi + 16]
    jmp     Lnext
P0branch:                       # 0branch ( f -- ): branch if f is 0
    mov     rcx, [r12]
    add     r12, 8
    test    rax, rax
    cmovz   r12, rcx
    jmp     Pdrop
Pfetch:                         # @ ( a -- n )
    mov     rax, [rax]
    jmp     Lnext
Pstore:                         # ! ( n a -- )
    mov     rcx, [r13]
    add     r13, 8
    mov     [rax], rcx
    jmp     Pdrop
Pcfetch:                        # c@ ( a -- c )
    movzx   eax, byte ptr [rax]
    jmp     Lnext
Pcstore:                        # c! ( c a -- )
    mov     rcx, [r13]
    add     r13, 8
    mov     [rax], cl
    jmp     Pdrop
Padd:                           # + ( a b -- a+b )
    add     rax, [r13]
    add     r13, 8
    jmp     Lnext
Pmul:                           # * ( a b -- a*b )
    imul    rax, [r13]
    add     r13, 8
    jmp     Lnext
Pdiv:                           # / ( a b -- a/b )
    mov     rcx, rax
    mov     rax, [r13]
    add     r13, 8
    cqo
    idiv    rcx
    jmp     Lnext
Pand:                           # and ( a b -- a&b )
    and     rax, [r13]
    add     r13, 8
    jmp     Lnext
Plt:                            # < ( a b -- a<b )
    cmp     [r13], rax
    setl    al
    movzx   eax, al
    add     r13, 8
    jmp     Lnext
Ptor:                           # >r ( a -- ) to the return stack
    push    rax
    jmp     Pdrop
Pfromr:                         # r> ( -- a ) from the return stack
    sub     r13, 8
    mov     [r13], rax
    pop     rax
    jmp     Lnext
Psys:                           # sys ( n a b c -- r ): host function n
    mov     rdx, rax
    mov     rsi, [r13]
    mov     rdi, [r13 + 8]
    mov     rcx, [r13 + 16]
    add     r13, 24
    lea     rcx, [rbp + rcx * 8]
    call    rcx
    jmp     Lnext
Pcolon:                         # : NAME  starts a definition
    call    Lword
    lea     rcx, [rip + Ldocol]
    mov     [rdi + 8], rcx
    mov     rcx, [r14]
    mov     [rdi + 16], rcx
    mov     [r14 + 16], rdi
    mov     qword ptr [r14 + 8], 10
    jmp     Lnext
Psemi:                          # ; (immediate) ends it: compiles exit
    mov     rcx, [r14]
    mov     [rcx], rbx
    add     qword ptr [r14], 8
    mov     qword ptr [r14 + 8], 0
    jmp     Lnext

# ---------------------------------------------------------------- data

# The names of the primitives, and their byte offsets from Ldocol.
# The last two are exit (rbx) and ; (immediate). vars is a constant: its
# body is r14.
Snames:
    .ascii  "drop 0branch @ ! c@ c! + * / and < >r r> "
    .ascii  "sys vars : exit ; "
Soffsets:
    .short  Pdrop-Ldocol, P0branch-Ldocol, Pfetch-Ldocol, Pstore-Ldocol, Pcfetch-Ldocol, Pcstore-Ldocol
    .short  Padd-Ldocol, Pmul-Ldocol, Pdiv-Ldocol, Pand-Ldocol, Plt-Ldocol, Ptor-Ldocol
    .short  Pfromr-Ldocol, Psys-Ldocol, Pconst-Ldocol, Pcolon-Ldocol, Pexit-Ldocol, Psemi-Ldocol
    .short  0
