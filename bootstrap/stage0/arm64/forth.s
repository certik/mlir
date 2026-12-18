// forth.s -- minimal 1-char Forth kernel of seed0 (aarch64).
//
// Runs a Forth program (stage1/t.fs), which bootstraps a full multi-char
// Forth and compiles a T program. Entered by the loader with x0 = argc - 1,
// x1 = &argv[1], x2 = host table, x3 = FILE.
//
// Every word is a single printable ASCII character c, indexed directly at
// dict + 32 * c (32-byte record: [0 unused/hash] [8 code] [16 body] [24 flag]).
// The 17 primitives are consecutive letters 'a'..'q':
//   a drop  b 0branch  c @  d !  e c@  f c!  g +  h nand  i u2/
//   j <  k >r  l r>  m sys  n vars  o :  p exit  q ; (immediate)
//
// Registers: x0 TOS, x20 data stack, sp return stack (16-byte slots),
// x19 ip, x23 vars (0 scratch, 8 here, 16 state, 24 latest, 32 src, 40 dict,
// 64 thread), x24 dict, x26 xt of exit, x27 Ldocol, x28 host table, x14 = 10.
Lforth:
    mov     x28, x2             // host table
    mov     x0, x1              // data stack starts with argv
    add     x23, x3, #0x800, lsl #12
    add     x24, x23, #1024, lsl #12
    add     x20, x23, #3072, lsl #12
    add     x1, x23, #128       // here
    str     x1, [x23, #8]
    str     x3, [x23, #32]      // src = FILE
    str     x24, [x23, #40]     // dict
    add     x1, x23, #64        // outer interpreter thread at +64
    adr     x2, Linterp
    stp     x1, x2, [x1]
    mov     x14, #10
    adr     x21, Soffsets
    adr     x27, Ldocol
    add     x1, x24, #('a' * 32)
Linit:
    ldrb    w5, [x21], #1
    cbz     w5, Linit_done
    add     x4, x27, x5, lsl #2
    stp     x4, x23, [x1, #8]
    add     x1, x1, #32
    b       Linit
Linit_done:
    str     x14, [x1, #-8]      // 'q' (;) is immediate
    sub     x26, x1, #64        // 'p' (exit)
Linterp:
    bl      Lchar               // x1 = xt of next char
    ldr     x2, [x23, #16]      // state
    ldr     x3, [x1, #24]       // flag
    cmp     x2, x3
    b.hi    Lcompile
    mov     x8, x1
    add     x19, x23, #64
    ldr     x9, [x1, #8]
    br      x9
Lcompile:
    ldr     x2, [x23, #8]
    str     x1, [x2], #8
    str     x2, [x23, #8]
    b       Linterp

Lbye:
    br      x28

// Lchar: read next non-space byte from src; x1 = dict + 32 * c.
Lchar:
    ldr     x16, [x23, #32]
Lchar_skip:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #' '
    b.ls    Lchar_skip
    str     x16, [x23, #32]
    add     x1, x24, x9, lsl #5
    ret

// ---------------------------------------------------------------- primitives
Ldocol:
    str     x19, [sp, #-16]!
    ldr     x19, [x8, #16]
Lnext:
    ldr     x8, [x19], #8
    ldr     x9, [x8, #8]
    br      x9
Pdrop:                          // a: drop ( a -- )
    ldr     x0, [x20], #8
    b       Lnext
Pexit:                          // p: exit
    ldr     x19, [sp], #16
    b       Lnext
Pconst:                         // n: vars ( -- V )
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #16]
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
Pcfetch:                        // e: c@ ( a -- c )
    ldrb    w0, [x0]
    b       Lnext
Pcstore:                        // f: c! ( c a -- )
    ldr     x1, [x20], #8
    strb    w1, [x0]
    b       Pdrop
Padd:                           // g: + ( a b -- a+b )
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pnand:                          // h: nand ( a b -- ~(a&b) )
    ldr     x1, [x20], #8
    and     x0, x1, x0
    mvn     x0, x0
    b       Lnext
Pu2div:                         // i: u2/ ( a -- a>>1 )
    lsr     x0, x0, #1
    b       Lnext
Plt:                            // j: < ( a b -- a<b )
    ldr     x1, [x20], #8
    cmp     x1, x0
    cset    x0, lt
    b       Lnext
Ptor:                           // k: >r ( a -- )
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:                         // l: r> ( -- a )
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:                           // m: sys ( n a b c -- r )
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext
Pcolon:                         // o: : C
    bl      Lchar
    ldr     x2, [x23, #8]
    stp     x27, x2, [x1, #8]
    str     x1, [x23, #24]
    str     x14, [x23, #16]
    b       Lnext
Psemi:                          // q: ; (immediate)
    ldr     x2, [x23, #8]
    str     x26, [x2], #8
    str     x2, [x23, #8]
    str     xzr, [x23, #16]
    b       Lnext

Soffsets:
    .byte   (Pdrop-Ldocol)/4, (P0branch-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4
    .byte   (Pcfetch-Ldocol)/4, (Pcstore-Ldocol)/4, (Padd-Ldocol)/4, (Pnand-Ldocol)/4
    .byte   (Pu2div-Ldocol)/4, (Plt-Ldocol)/4, (Ptor-Ldocol)/4, (Pfromr-Ldocol)/4
    .byte   (Psys-Ldocol)/4, (Pconst-Ldocol)/4, (Pcolon-Ldocol)/4, (Pexit-Ldocol)/4
    .byte   (Psemi-Ldocol)/4, 0
