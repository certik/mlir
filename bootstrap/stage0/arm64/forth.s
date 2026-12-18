// forth.s -- zero-#ifdef Forth-C kernel of seed0 (aarch64): zero Forth, zero string table.
//
// Runs stage1/t_cc.c (100% identical C compiled by clang -fwrapv with fc.h and
// executed by seed0 — zero #ifdefs!).
// Undefined non-digit words ('(', ')', ';', '{', 'LIT', 'MAIN', '#include', '"fc.h"')
// are ignored as immediate no-ops; undefined digit-starting words become Pconst.
//
// 21 primitives registered at 'a'..'u' (zero string table, direct-mapped 65536-slot
// DJB2 table at dict = V + 4 MiB):
//   a vars(Pconst)  b drop  c jz  d jmp  e lit(XT)  f @  g !  h +  i and  j *  k <
//   l >r  m r>  n sys  o exit  p exec  q void(:)
//   r end(;)  s FWD  t IF  u THEN   (immediate: flag = 1 for >= 'r')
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
    cbz     w5, Linterp
    add     x4, x27, x5, lsl #2
    cmp     x6, #'r'
    cset    x7, ge              // flag = 1 for r s t u
    stp     x4, x23, [x1]
    str     x7, [x1, #24]
    add     x6, x6, #1
    add     x1, x1, #32
    b       Linit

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

// ---------------------------------------------------------------- primitives ('a'..'u')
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
Pbranch:                        // d
    ldr     x19, [x19]
    b       Lnext
Plit:                           // e: lit / XT ( NAME )
    str     x0, [x20, #-8]!
    ldr     x0, [x19], #8
    b       Lnext
Pfetch:                         // f
    ldr     x0, [x0]
    b       Lnext
Pstore:                         // g
    ldr     x1, [x20], #8
    str     x1, [x0]
    b       Pdrop
Padd:                           // h
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pand:                           // i
    ldr     x1, [x20], #8
    and     x0, x1, x0
    b       Lnext
Pmul:                           // j
    ldr     x1, [x20], #8
    mul     x0, x1, x0
    b       Lnext
Plt:                            // k
    ldr     x1, [x20], #8
    cmp     x1, x0
    cset    x0, lt
    b       Lnext
Ptor:                           // l
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:                         // m
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:                           // n
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext
Pexit:                          // o
    ldr     x19, [sp], #16
    b       Lnext
Pexec:                          // p
    mov     x8, x0
    ldr     x0, [x20], #8
    ldr     x9, [x8]
    br      x9
Pvoid:                          // q: void NAME ( ) {
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x8]
    mov     x2, #1
    str     x2, [x23, #8]
    b       Lnext
Pend:                           // r: end function (immediate)
    add     x8, x24, #('o' * 32)
    str     xzr, [x23, #8]
    b       Lcompile
Pfwd:                           // s: FWD ( NAME ) (immediate)
    bl      Lword               // skip '('
    bl      Lword               // NAME
    str     x27, [x8]           // mark defined (Ldocol)
    b       Lnext
Pif:                            // t: IF (immediate)
    add     x8, x24, #('c' * 32)
    bl      Lemit
    str     x0, [x20, #-8]!
    ldr     x0, [x23]
    mov     x8, #0
    b       Lcompile
Pthen:                          // u: THEN (immediate)
    ldr     x2, [x23]
    str     x2, [x0]
    b       Pdrop

Soffsets:
    .byte   (Pconst-Ldocol)/4, (Pdrop-Ldocol)/4, (P0branch-Ldocol)/4, (Pbranch-Ldocol)/4, (Plit-Ldocol)/4
    .byte   (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4, (Padd-Ldocol)/4, (Pand-Ldocol)/4, (Pmul-Ldocol)/4
    .byte   (Plt-Ldocol)/4, (Ptor-Ldocol)/4, (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pexit-Ldocol)/4
    .byte   (Pexec-Ldocol)/4, (Pvoid-Ldocol)/4, (Pend-Ldocol)/4, (Pfwd-Ldocol)/4, (Pif-Ldocol)/4, (Pthen-Ldocol)/4, 0
