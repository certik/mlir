// forth.s -- minimal Forth-C kernel of seed0 (aarch64): zero Forth, zero string table.
//
// Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
// programs (cc_s.c, vm2arm.c) to threaded code and runs them.
// Undefined non-digit words (such as '(', ')', ';', '{', 'N', '#include', '"fc.h"')
// are ignored as immediate no-ops; undefined digit-starting words become Pconst.
//
// 21 primitives registered at 'a'..'u' (zero string table) plus '}' (ASCII 125):
//   a drop  b dup  c jz  d @  e !  f c@  g c!  h +  i and  j *  k /  l <
//   m >r  n r>  o sys  p vars(Pconst)  q exit  r void(:)  s XT  t IF  u THEN  } end(;)
// Immediate flag = 1 for >= 's' (s t u }).
Lforth:
    mov     x28, x2             // host table
    mov     x0, x1              // data stack starts with argv
    add     x23, x3, #0x800, lsl #12
    add     x24, x23, #1024, lsl #12
    add     x20, x23, #3072, lsl #12
    add     x1, x23, #160       // here (V+80..V+159 free for globals)
    str     x1, [x23]
    str     x3, [x23, #24]      // src = FILE
    add     x1, x23, #72        // [V+64] = V+72, [V+72] = Linterp
    adr     x2, Linterp
    stp     x1, x2, [x23, #64]
    mov     x14, #10
    adr     x27, Ldocol
    adr     x22, Soffsets
    add     x1, x24, #('a' * 32)
    mov     x6, #'a'
Linit:
    ldrb    w5, [x22], #1
    cbz     w5, Linit_skip
    add     x4, x27, x5, lsl #2
    cmp     x6, #'s'
    cset    x7, ge              // flag = 1 for s t u }
    stp     x4, x23, [x1]
    stp     x6, x7, [x1, #16]
Linit_skip:
    add     x6, x6, #1
    add     x1, x1, #32
    cmp     x6, #('}' + 1)
    b.ne    Linit

Linterp:
    bl      Lword               // x8 = xt, x11 = decimal value, x13 = is_digit
    ldr     x9, [x8]
    cbnz    x9, Linterp_def
    cbz     x13, Linterp        // undefined non-digit -> immediate no-op!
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

// Lword: read next whitespace-delimited word from src;
// returns x8 = xt, x11 = decimal value, x13 = 1 iff first char is '0'..'9'.
Lword:
    ldr     x16, [x23, #24]
Lword_skip:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #' '
    b.ls    Lword_skip
    sub     w12, w9, #'0'
    cmp     w12, #9
    cset    x13, ls
    mov     x10, #0
    mov     x11, #0
Lword_ch:
    add     x10, x10, x10, lsl #5
    add     x10, x10, x9
    madd    x11, x11, x14, x9
    sub     x11, x11, #'0'
    ldrb    w9, [x16], #1
    cmp     w9, #' '
    b.hi    Lword_ch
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
    ret

// ---------------------------------------------------------------- primitives ('a'..'u' + '}')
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
P0branch:
    ldr     x9, [x19], #8
    cmp     x0, #0
    csel    x19, x9, x19, eq
    b       Pdrop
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
Pconst:
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #8]
    b       Lnext
Pexit:
    ldr     x19, [sp], #16
    b       Lnext
Pvoid:                          // r: void NAME ( ) {
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x8]
    mov     x2, #1
    str     x2, [x23, #8]
    b       Lnext
Pxt:                            // s: XT ( NAME ) (immediate; uses 'v' = lit defined in t_cc.c)
    add     x8, x24, #('v' * 32)
    bl      Lemit
    bl      Lword               // skip '('
    bl      Lword               // NAME
    bl      Lemit
    b       Lnext
Pif:                            // t: IF (immediate)
    add     x8, x24, #('c' * 32)
    bl      Lemit
    str     x0, [x20, #-8]!
    ldr     x0, [x23]
    mov     x8, #0
    bl      Lemit
    b       Lnext
Pthen:                          // u: THEN (immediate)
    ldr     x2, [x23]
    str     x2, [x0]
    b       Pdrop
Pend:                           // }: end function (immediate)
    add     x8, x24, #('q' * 32)
    bl      Lemit
    str     xzr, [x23, #8]
    b       Lnext

Soffsets:
    .byte   (Pdrop-Ldocol)/4, (Pdup-Ldocol)/4, (P0branch-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4
    .byte   (Pcfetch-Ldocol)/4, (Pcstore-Ldocol)/4, (Padd-Ldocol)/4, (Pand-Ldocol)/4, (Pmul-Ldocol)/4
    .byte   (Pdiv-Ldocol)/4, (Plt-Ldocol)/4, (Ptor-Ldocol)/4, (Pfromr-Ldocol)/4, (Psys-Ldocol)/4
    .byte   (Pconst-Ldocol)/4, (Pexit-Ldocol)/4, (Pvoid-Ldocol)/4, (Pxt-Ldocol)/4, (Pif-Ldocol)/4, (Pthen-Ldocol)/4
    .byte   0, 0, 0, 0, 0, 0, 0, (Pend-Ldocol)/4
