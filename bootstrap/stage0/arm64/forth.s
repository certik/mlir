// forth.s -- minimal Forth-C kernel of seed0 (aarch64): zero Forth, zero string table.
//
// Runs a Forth-C program (stage1/t_cc.c, valid C with fc.h), which compiles T
// programs (cc_s.c, vm2arm.c) to threaded code and runs them.
// Undefined non-digit words (such as '(', ')', ';', '{', 'N', '#include', '"fc.h"')
// are ignored as immediate no-ops; undefined digit-starting words become Pconst.
//
// 15 primitives registered at 'a'..'o' (zero string table, direct-mapped 65536-slot
// DJB2 table at dict = V + 4 MiB):
//   a vars(Pconst)  b drop  c jz  d @  e !  f +  g and  h *  i <
//   j >r  k r>  l sys  m exit  n void(:)  o end(;)
// Immediate flag = 1 for 'o' (end), 'p' (IF), 'q' (THEN).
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
    stp     x4, x23, [x1]
Linit_skip:
    cmp     x6, #'o'
    cset    x7, ge              // flag = 1 for o p q
    str     x7, [x1, #24]
    add     x6, x6, #1
    add     x1, x1, #32
    cmp     x6, #('q' + 1)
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
    ldr     x2, [x23]
    str     x8, [x2], #8
    str     x2, [x23]
    b       Linterp

Lbye:
    br      x28

// Lword: read next whitespace-delimited word from src;
// returns x8 = dict + (djb2 & 0xffff) * 32, x11 = decimal value, x13 = is_digit.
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
    ret

// ---------------------------------------------------------------- primitives ('a'..'o')
Ldocol:
    str     x19, [sp, #-16]!
    ldr     x19, [x8, #8]
Lnext:
    ldr     x8, [x19], #8
    ldr     x9, [x8]
    br      x9
Pconst:                         // a
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #8]
    b       Lnext
Pdrop:                          // b
    ldr     x0, [x20], #8
    b       Lnext
P0branch:                       // c
    ldr     x9, [x19], #8
    cmp     x0, #0
    csel    x19, x9, x19, eq
    b       Pdrop
Pfetch:                         // d
    ldr     x0, [x0]
    b       Lnext
Pstore:                         // e
    ldr     x1, [x20], #8
    str     x1, [x0]
    b       Pdrop
Padd:                           // f
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pand:                           // g
    ldr     x1, [x20], #8
    and     x0, x1, x0
    b       Lnext
Pmul:                           // h
    ldr     x1, [x20], #8
    mul     x0, x1, x0
    b       Lnext
Plt:                            // i
    ldr     x1, [x20], #8
    cmp     x1, x0
    cset    x0, lt
    b       Lnext
Ptor:                           // j
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:                         // k
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:                           // l
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext
Pexit:                          // m
    ldr     x19, [sp], #16
    b       Lnext
Pvoid:                          // n: void NAME ( ) {
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x8]
    mov     x2, #1
    str     x2, [x23, #8]
    b       Lnext
Pend:                           // o: end function (immediate)
    add     x8, x24, #('m' * 32)
    str     xzr, [x23, #8]
    b       Lcompile

Soffsets:
    .byte   (Pconst-Ldocol)/4, (Pdrop-Ldocol)/4, (P0branch-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4
    .byte   (Padd-Ldocol)/4, (Pand-Ldocol)/4, (Pmul-Ldocol)/4, (Plt-Ldocol)/4, (Ptor-Ldocol)/4
    .byte   (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pexit-Ldocol)/4, (Pvoid-Ldocol)/4, (Pend-Ldocol)/4, 0, 0
