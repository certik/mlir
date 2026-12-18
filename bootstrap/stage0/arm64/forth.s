// forth.s -- minimal 13-word interpret-only 1-char Forth kernel (aarch64).
//
// Runs a Forth program (stage1/t.fs), which bootstraps a compiler, a full
// multi-char Forth, and a T compiler. Entered by the loader with x0 = argc-1,
// x1 = &argv[1], x2 = host table, x3 = FILE.
//
// Every word is a single printable ASCII character c at dict + 16 * c
// (16-byte record: [0 code] [8 body]). The 13 primitives are 'a'..'m':
//   a drop  b 0branch  c @  d !  e +  f nand  g u2/
//   h >r  i r>  j sys  k vars  l next  m exit
//
// Registers: x0 TOS, x20 data stack, sp return stack (16-byte slots),
// x19 ip, x23 vars (0 scratch, 8 src, 16 Ldocol, 32 thread), x24 dict
// (V + 4 MiB), x28 host table.
Lforth:
    mov     x28, x2             // host table
    mov     x0, x1              // data stack starts with argv
    add     x23, x3, #0x800, lsl #12
    add     x24, x23, #1024, lsl #12
    add     x20, x23, #3072, lsl #12
    adr     x27, Ldocol
    stp     x3, x27, [x23, #8]  // [V+8] = src = FILE, [V+16] = Ldocol
    add     x1, x23, #40        // outer interpreter thread at +32:
    adr     x2, Linterp         // [V+32] = &xt, [V+40] = Linterp
    stp     x1, x2, [x23, #32]
    adr     x21, Soffsets
    add     x1, x24, #('a' * 16)
Linit:
    ldrb    w5, [x21], #1
    cbz     w5, Linterp
    add     x4, x27, x5, lsl #2
    stp     x4, x23, [x1], #16
    b       Linit
Linterp:
    bl      Lchar               // x8 = xt of next char
    add     x19, x23, #32
    ldr     x9, [x8]
    br      x9

Lbye:
    br      x28

// Lchar: read next non-space byte from src; x8 = dict + 16 * c.
Lchar:
    ldr     x16, [x23, #8]
Lchar_skip:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #' '
    b.ls    Lchar_skip
    str     x16, [x23, #8]
    add     x8, x24, x9, lsl #4
    ret

// ---------------------------------------------------------------- primitives
Ldocol:
    str     x19, [sp, #-16]!
    ldr     x19, [x8, #8]
Lnext:
    ldr     x8, [x19], #8
    ldr     x9, [x8]
    br      x9
Pdrop:                          // a: drop ( a -- )
    ldr     x0, [x20], #8
    b       Lnext
Pexit:                          // m: exit
    ldr     x19, [sp], #16
    b       Lnext
Pconst:                         // k: vars ( -- V )
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #8]
    b       Lnext
Pnext:                          // l: next ( -- xt )
    str     x0, [x20, #-8]!
    bl      Lchar
    mov     x0, x8
    b       Lnext
P0branch:                       // b: 0branch ( f -- )
    ldr     x9, [x19], #8
    cmp     x0, #0
    csel    x19, x9, x19, eq
    b       Pdrop
Pfetch:                         // c: @ ( a -- n )
    ldr     x0, [x0]
    b       Lnext
Pstore:                         // d: ! ( n a -- )
    ldr     x1, [x20], #8
    str     x1, [x0]
    b       Pdrop
Padd:                           // e: + ( a b -- a+b )
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pnand:                          // f: nand ( a b -- ~(a&b) )
    ldr     x1, [x20], #8
    and     x0, x1, x0
    mvn     x0, x0
    b       Lnext
Pu2div:                         // g: u2/ ( a -- a>>1 )
    lsr     x0, x0, #1
    b       Lnext
Ptor:                           // h: >r ( a -- )
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:                         // i: r> ( -- a )
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:                           // j: sys ( n a b c -- r )
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext

Soffsets:
    .byte   (Pdrop-Ldocol)/4, (P0branch-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4
    .byte   (Padd-Ldocol)/4, (Pnand-Ldocol)/4, (Pu2div-Ldocol)/4, (Ptor-Ldocol)/4
    .byte   (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pconst-Ldocol)/4, (Pnext-Ldocol)/4
    .byte   (Pexit-Ldocol)/4, 0
