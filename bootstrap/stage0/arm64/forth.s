// forth.s -- minimal Forth-C kernel of seed0 (aarch64): zero Forth, zero string table.
//
// Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
// programs (cc_s.c, vm2arm.c) to threaded code and runs them.
// Delimiters: whitespace (<= ' '), '(', ')', ';', '{'. Comments: '#' and '//' to '\n'.
//
// 28 primitives registered at consecutive ASCII slots '_' (95) .. '}' (125),
// zero string table (for 1-char word c, DJB2 hash is c):
//   _ push(nop)  a drop  b dup  c jz  d jmp  e lit  f ld  g st  h ldb  i stb
//   j add  k and_  l mul  m div_  n lt  o tor  p rfr  q sys  r vars  s ret  t exec
//   u void(:)  v VAR  w FWD  x XT  y IF  z THEN  } end(;)
// Immediate flag = 1 on: _ w x y z } (encoded in bit 7 of Soffsets).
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
    adr     x22, Soffsets
    add     x1, x24, #('_' * 32)
    mov     x6, #'_'
Linit:
    ldrb    w5, [x22], #1
    cbz     w5, Linterp
    lsr     x7, x5, #7          // bit 7 = immediate flag (0 or 1)
    and     x5, x5, #0x7f
    add     x4, x27, x5, lsl #2
    stp     x4, x23, [x1]
    stp     x6, x7, [x1, #16]
    add     x6, x6, #1
    add     x1, x1, #32
    b       Linit

Linterp:
    bl      Lword               // x8 = xt, x11 = decimal value
    ldr     x9, [x8]
    cbnz    x9, Linterp_def
    adr     x9, Pconst
    stp     x9, x11, [x8]
Linterp_def:
    ldr     x2, [x23, #8]       // state (0 or 1)
    ldr     x3, [x8, #24]       // flag (0 or 1)
    cmp     x2, x3
    b.hi    Lcompile
    add     x19, x23, #64
    br      x9
Lcompile:
    bl      Lemit
    b       Linterp

Lbye:
    br      x28

Lemit:
    ldr     x2, [x23]
    str     x8, [x2], #8
    str     x2, [x23]
    ret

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
    cmp     w9, w9
    ret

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
    mov     x10, #0
    mov     x11, #0
Lword_ch:
    add     x10, x10, x10, lsl #5
    add     x10, x10, x9
    madd    x11, x11, x14, x9
    sub     x11, x11, #'0'
    ldrb    w9, [x16], #1
    bl      Ldelim
    b.ne    Lword_ch
    str     x16, [x23, #24]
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
    ret     x17
Lword_eol:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #10
    b.ne    Lword_eol
    b       Lword_skip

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
Pexit:
    ldr     x19, [sp], #16
    b       Lnext
Pexec:
    mov     x8, x0
    ldr     x0, [x20], #8
    ldr     x9, [x8]
    br      x9
Pvoid:                          // u: void NAME() {
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x8]
    str     x8, [x23, #16]
    mov     x2, #1
    str     x2, [x23, #8]
    b       Lnext
Pvar:                           // v: VAR(NAME);
    bl      Lword
    adr     x4, Pconst
    ldr     x2, [x23]
    stp     x4, x2, [x8]
    add     x2, x2, #8
    str     x2, [x23]
    b       Lnext
Pfwd:                           // w: FWD(NAME); (immediate)
    bl      Lword
    b       Lnext
Pxt:                            // x: XT(NAME) (immediate)
    add     x8, x24, #('e' * 32)
    bl      Lemit
    bl      Lword
    bl      Lemit
    b       Lnext
Pif:                            // y: IF (immediate)
    add     x8, x24, #('c' * 32)
    bl      Lemit
    str     x0, [x20, #-8]!
    ldr     x0, [x23]
    mov     x8, #0
    bl      Lemit
    b       Lnext
Pthen:                          // z: THEN (immediate)
    ldr     x2, [x23]
    str     x2, [x0]
    b       Pdrop
Pend:                           // }: end function (immediate)
    add     x8, x24, #('s' * 32)
    bl      Lemit
    str     xzr, [x23, #8]
    b       Lnext

Soffsets:
    .byte   ((Lnext-Ldocol)/4)|0x80, (Lnext-Ldocol)/4                                            // _ `
    .byte   (Pdrop-Ldocol)/4, (Pdup-Ldocol)/4, (P0branch-Ldocol)/4, (Pbranch-Ldocol)/4, (Plit-Ldocol)/4 // a b c d e
    .byte   (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4, (Pcfetch-Ldocol)/4, (Pcstore-Ldocol)/4         // f g h i
    .byte   (Padd-Ldocol)/4, (Pand-Ldocol)/4, (Pmul-Ldocol)/4, (Pdiv-Ldocol)/4, (Plt-Ldocol)/4   // j k l m n
    .byte   (Ptor-Ldocol)/4, (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pconst-Ldocol)/4, (Pexit-Ldocol)/4, (Pexec-Ldocol)/4 // o p q r s t
    .byte   (Pvoid-Ldocol)/4, (Pvar-Ldocol)/4                                                    // u v
    .byte   ((Pfwd-Ldocol)/4)|0x80, ((Pxt-Ldocol)/4)|0x80, ((Pif-Ldocol)/4)|0x80, ((Pthen-Ldocol)/4)|0x80 // w x y z
    .byte   (Lnext-Ldocol)/4, (Lnext-Ldocol)/4, ((Pend-Ldocol)/4)|0x80, 0                        // { | } end
