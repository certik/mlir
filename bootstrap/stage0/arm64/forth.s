// forth.s -- Forth-C kernel of seed0 (aarch64): zero Forth, compiles Forth-C directly.
//
// Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
// programs (cc_s.c, vm2arm.c) to threaded code and runs them.
// Entered by the loader with x0 = argc-1, x1 = &argv[1], x2 = host table, x3 = FILE.
//
// Delimiters: whitespace (<= ' '), '(', ')', ';', '{'.
// Comments: '#' and '//' skip to '\n'.
// Words are 32-byte slots in a 65536-entry DJB2 hash table at dict (V + 4 MiB):
//   [0 code] [8 body] [16 hash] [24 flag]
// Unknown tokens are treated as unsigned decimal numbers (Pconst).
//
// Registers: x0 TOS, x20 data stack, sp return stack (16-byte slots),
// x19 ip, x23 vars (0 here, 8 state, 16 latest, 24 src, 32..63 free, 64 thread),
// x24 dict (V + 4 MiB), x27 Ldocol, x28 host table, x14 = 10.
Lforth:
    mov     x28, x2             // host table
    mov     x0, x1              // data stack starts with argv
    add     x23, x3, #0x800, lsl #12
    add     x24, x23, #1024, lsl #12
    add     x20, x23, #3072, lsl #12
    add     x1, x23, #128       // here
    str     x1, [x23]
    str     x3, [x23, #24]      // src = FILE
    add     x1, x23, #72        // [V+64] = V+72, [V+72] = Linterp
    adr     x2, Linterp
    stp     x1, x2, [x23, #64]
    mov     x14, #10
    adr     x27, Ldocol
    adr     x21, Snames
    adr     x22, Soffsets
Linit:
    ldrb    w6, [x21], #1       // flag byte (0 or 10; 0xff = end)
    cmp     w6, #0xff
    b.eq    Linterp
    mov     x10, #0
Linit_h:
    ldrb    w9, [x21], #1
    cbz     w9, Linit_put
    add     x10, x10, x10, lsl #5
    add     x10, x10, x9
    b       Linit_h
Linit_put:
    bl      Lprobe              // x8 = slot for hash x10
    ldrb    w5, [x22], #1
    add     x4, x27, x5, lsl #2
    stp     x4, x23, [x8]       // code, body (V for vars)
    str     x6, [x8, #24]       // flag
    b       Linit

Linterp:
    bl      Lword               // x8 = xt, x11 = decimal value
    ldr     x9, [x8]
    cbnz    x9, Linterp_def
    adr     x9, Pconst
    stp     x9, x11, [x8]
Linterp_def:
    ldr     x2, [x23, #8]       // state
    ldr     x3, [x8, #24]       // flag
    cmp     x2, x3
    b.hi    Lcompile
    add     x19, x23, #64
    br      x9
Lcompile:
    bl      Lemit
    b       Linterp

Lbye:
    br      x28

// Lemit: append x8 to [here], advance here by 8. Clobbers x2.
Lemit:
    ldr     x2, [x23]
    str     x8, [x2], #8
    str     x2, [x23]
    ret

// Ldelim: eq if w9 is delimiter (<= ' ', '(', ')', ';', '{').
Ldelim:
    cmp     w9, #' '
    b.ls    Ldelim_yes
    cmp     w9, #'('
    b.eq    Ldelim_yes
    cmp     w9, #')'
    b.eq    Ldelim_yes
    cmp     w9, #';'
    b.eq    Ldelim_yes
    cmp     w9, #'{'
    ret
Ldelim_yes:
    cmp     w9, w9              // set Z=1
    ret

// Lword: read next word from src; x8 = xt in hash table, x11 = decimal value.
Lword:
    mov     x17, x30
    ldr     x16, [x23, #24]
Lword_skip:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #'#'
    b.eq    Lword_eol
    cmp     w9, #'/'
    b.ne    Lword_chk
    ldrb    w12, [x16]
    cmp     w12, #'/'
    b.eq    Lword_eol
Lword_chk:
    bl      Ldelim
    b.eq    Lword_skip
    mov     x10, #0             // hash
    mov     x11, #0             // decimal value
Lword_ch:
    add     x10, x10, x10, lsl #5
    add     x10, x10, x9
    madd    x11, x11, x14, x9
    sub     x11, x11, #'0'
    ldrb    w9, [x16], #1
    bl      Ldelim
    b.ne    Lword_ch
    str     x16, [x23, #24]
    mov     x30, x17
    b       Lprobe
Lword_eol:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #10
    b.ne    Lword_eol
    b       Lword_skip

// Lprobe: find or insert hash x10 in dict; returns x8 = slot. Clobbers x12.
Lprobe:
    and     x8, x10, #0xffff
    add     x8, x24, x8, lsl #5
Lprobe_lp:
    ldr     x12, [x8, #16]
    cmp     x12, x10
    b.eq    Lprobe_ret
    cbz     x12, Lprobe_new
    add     x8, x8, #32
    b       Lprobe_lp
Lprobe_new:
    str     x10, [x8, #16]
Lprobe_ret:
    ret

// Lemit_h: probe hash x10 and emit its xt. Clobbers x2, x8, x12, x17.
Lemit_h:
    mov     x15, x30
    bl      Lprobe
    bl      Lemit
    ret     x15

// ---------------------------------------------------------------- primitives
Ldocol:
    str     x19, [sp, #-16]!
    ldr     x19, [x8, #8]
Lnext:
    ldr     x8, [x19], #8
    ldr     x9, [x8]
    br      x9
Pdrop:
    ldr     x0, [x20], #8
    b       Lnext
Pdup:
    str     x0, [x20, #-8]!
    b       Lnext
Pexit:
    ldr     x19, [sp], #16
    b       Lnext
Pconst:
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #8]
    b       Lnext
Plit:
    str     x0, [x20, #-8]!
    ldr     x0, [x19], #8
    b       Lnext
P0branch:
    ldr     x9, [x19], #8
    cmp     x0, #0
    csel    x19, x9, x19, eq
    b       Pdrop
Pbranch:
    ldr     x19, [x19]
    b       Lnext
Pfetch:
    ldr     x0, [x0]
    b       Lnext
Pstore:
    ldr     x1, [x20], #8
    str     x1, [x0]
    b       Pdrop
Pcfetch:
    ldrb    w0, [x0]
    b       Lnext
Pcstore:
    ldr     x1, [x20], #8
    strb    w1, [x0]
    b       Pdrop
Padd:
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pand:
    ldr     x1, [x20], #8
    and     x0, x1, x0
    b       Lnext
Pmul:
    ldr     x1, [x20], #8
    mul     x0, x1, x0
    b       Lnext
Pdiv:
    ldr     x1, [x20], #8
    sdiv    x0, x1, x0
    b       Lnext
Plt:
    ldr     x1, [x20], #8
    cmp     x1, x0
    cset    x0, lt
    b       Lnext
Ptor:
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext
Pexec:
    mov     x8, x0
    ldr     x0, [x20], #8
    ldr     x9, [x8]
    br      x9
Pvoid:                          // void NAME() {
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x8]
    str     x8, [x23, #16]
    str     x14, [x23, #8]
    b       Lnext
Pend:                           // } (immediate)
    movz    x10, #(('r'*33+'e')*33+'t') & 0xffff
    movk    x10, #(('r'*33+'e')*33+'t') >> 16, lsl #16
    bl      Lemit_h
    str     xzr, [x23, #8]
    b       Lnext
Pvar:                           // VAR(NAME);
    bl      Lword
    adr     x4, Pconst
    ldr     x2, [x23]
    stp     x4, x2, [x8]
    add     x2, x2, #8
    str     x2, [x23]
    b       Lnext
Pfwd:                           // FWD(NAME); (immediate)
    bl      Lword
    b       Lnext
Pxt:                            // XT(NAME) (immediate)
    movz    x10, #(('l'*33+'i')*33+'t') & 0xffff
    movk    x10, #(('l'*33+'i')*33+'t') >> 16, lsl #16
    bl      Lemit_h
    bl      Lword
    bl      Lemit
    b       Lnext
Pif:                            // IF (immediate)
    mov     x10, #('j'*33+'z')
    bl      Lemit_h
    str     x0, [x20, #-8]!
    ldr     x0, [x23]
    mov     x8, #0
    bl      Lemit
    b       Lnext
Pelse:                          // ELSE (immediate)
    movz    x10, #(('j'*33+'m')*33+'p') & 0xffff
    movk    x10, #(('j'*33+'m')*33+'p') >> 16, lsl #16
    bl      Lemit_h
    mov     x1, x0              // old patch
    ldr     x0, [x23]           // new patch
    mov     x8, #0
    bl      Lemit
    ldr     x2, [x23]
    str     x2, [x1]
    b       Lnext
Pthen:                          // THEN (immediate)
    ldr     x2, [x23]
    str     x2, [x0]
    b       Pdrop
Pbegin:                         // BEGIN (immediate)
    str     x0, [x20, #-8]!
    ldr     x0, [x23]
    b       Lnext
Pwhile:                         // WHILE (immediate)
    mov     x10, #('j'*33+'z')
    bl      Lemit_h
    ldr     x1, [x23]
    str     x1, [x20, #-8]!     // push patch_addr under begin_addr (x0)
    mov     x8, #0
    bl      Lemit
    b       Lnext
Prepeat:                        // REPEAT (immediate)
    movz    x10, #(('j'*33+'m')*33+'p') & 0xffff
    movk    x10, #(('j'*33+'m')*33+'p') >> 16, lsl #16
    bl      Lemit_h
    mov     x8, x0              // begin_addr
    bl      Lemit
    ldr     x0, [x20], #8       // patch_addr
    b       Pthen

Soffsets:
    .byte   (Pdrop-Ldocol)/4, (Pdup-Ldocol)/4, (P0branch-Ldocol)/4, (Pbranch-Ldocol)/4, (Plit-Ldocol)/4
    .byte   (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4, (Pcfetch-Ldocol)/4, (Pcstore-Ldocol)/4
    .byte   (Padd-Ldocol)/4, (Pand-Ldocol)/4, (Pmul-Ldocol)/4, (Pdiv-Ldocol)/4, (Plt-Ldocol)/4
    .byte   (Ptor-Ldocol)/4, (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pconst-Ldocol)/4, (Pexit-Ldocol)/4, (Pexec-Ldocol)/4
    .byte   (Pvoid-Ldocol)/4, (Pend-Ldocol)/4, (Pvar-Ldocol)/4, (Lnext-Ldocol)/4, (Lnext-Ldocol)/4
    .byte   (Pfwd-Ldocol)/4, (Pxt-Ldocol)/4, (Pif-Ldocol)/4, (Pelse-Ldocol)/4, (Pthen-Ldocol)/4
    .byte   (Pbegin-Ldocol)/4, (Pwhile-Ldocol)/4, (Prepeat-Ldocol)/4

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
