// forth.s -- fast minimal multi-char Forth kernel of seed0 (aarch64).
//
// Runs a Forth program (stage1/t.fs), which aliases the 19 primitives and
// compiles a T program. Entered by the loader with x0 = argc-1,
// x1 = &argv[1], x2 = host table, x3 = FILE.
//
// Words are 32-byte slots in a 65536-entry DJB2 hash table at dict (V + 4 MiB):
//   [0 code] [8 body] [16 hash] [24 flag]
// The 19 primitives are registered under 1-char names 'a'..'s' (whose DJB2
// hash is just the ASCII code, avoiding any string table):
//   a drop  b dup  c 0branch  d @  e !  f c@  g c!  h +  i and
//   j *  k /  l <  m >r  n r>  o sys  p vars  q :  r exit  s ; (immediate)
// Unknown tokens are treated as unsigned decimal numbers (Pconst).
//
// Registers: x0 TOS, x20 data stack, sp return stack (16-byte slots),
// x19 ip, x23 vars (0 here, 8 state, 16 latest, 24 src, 32..63 free, 64 thread),
// x24 dict (V + 4 MiB), x26 xt of exit, x27 Ldocol, x28 host table, x14 = 10.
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
    adr     x21, Soffsets
    adr     x27, Ldocol
    add     x1, x24, #('a' * 32)
    mov     x6, #'a'
Linit:
    ldrb    w5, [x21], #1
    cbz     w5, Linit_done
    add     x4, x27, x5, lsl #2
    stp     x4, x23, [x1]
    str     x6, [x1, #16]
    add     x6, x6, #1
    add     x1, x1, #32
    b       Linit
Linit_done:
    str     x14, [x1, #-8]      // 's' (;) is immediate (flag at +24)
    sub     x26, x1, #64        // 'r' (exit)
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
    ldr     x2, [x23]
    str     x8, [x2], #8
    str     x2, [x23]
    b       Linterp

Lbye:
    br      x28

// Lword: read next word from src; x8 = xt in hash table, x11 = decimal value.
Lword:
    ldr     x16, [x23, #24]
Lword_skip:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #' '
    b.ls    Lword_skip
    mov     x10, #0             // hash
    mov     x11, #0             // val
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
Lword_probe:
    ldr     x12, [x8, #16]
    cmp     x12, x10
    b.eq    Lword_ret
    cbz     x12, Lword_new
    add     x8, x8, #32
    b       Lword_probe
Lword_new:
    str     x10, [x8, #16]
Lword_ret:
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
Pdup:                           // b: dup ( a -- a a )
    str     x0, [x20, #-8]!
    b       Lnext
Pexit:                          // r: exit
    ldr     x19, [sp], #16
    b       Lnext
Pconst:                         // p: vars ( -- V ) / decimal literals
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #8]
    b       Lnext
P0branch:                       // c: 0branch ( f -- )
    ldr     x9, [x19], #8
    cmp     x0, #0
    csel    x19, x9, x19, eq
    b       Pdrop
Pfetch:                         // d: @ ( a -- n )
    ldr     x0, [x0]
    b       Lnext
Pstore:                         // e: ! ( n a -- )
    ldr     x1, [x20], #8
    str     x1, [x0]
    b       Pdrop
Pcfetch:                        // f: c@ ( a -- c )
    ldrb    w0, [x0]
    b       Lnext
Pcstore:                        // g: c! ( c a -- )
    ldr     x1, [x20], #8
    strb    w1, [x0]
    b       Pdrop
Padd:                           // h: + ( a b -- a+b )
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pand:                           // i: and ( a b -- a&b )
    ldr     x1, [x20], #8
    and     x0, x1, x0
    b       Lnext
Pmul:                           // j: * ( a b -- a*b )
    ldr     x1, [x20], #8
    mul     x0, x1, x0
    b       Lnext
Pdiv:                           // k: / ( a b -- a/b )
    ldr     x1, [x20], #8
    sdiv    x0, x1, x0
    b       Lnext
Plt:                            // l: < ( a b -- a<b )
    ldr     x1, [x20], #8
    cmp     x1, x0
    cset    x0, lt
    b       Lnext
Ptor:                           // m: >r ( a -- )
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:                         // n: r> ( -- a )
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:                           // o: sys ( n a b c -- r )
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext
Pcolon:                         // q: : NAME
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x8]
    str     x8, [x23, #16]
    str     x14, [x23, #8]
    b       Lnext
Psemi:                          // s: ; (immediate)
    ldr     x2, [x23]
    str     x26, [x2], #8
    str     x2, [x23]
    str     xzr, [x23, #8]
    b       Lnext

Soffsets:
    .byte   (Pdrop-Ldocol)/4, (Pdup-Ldocol)/4, (P0branch-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4
    .byte   (Pcfetch-Ldocol)/4, (Pcstore-Ldocol)/4, (Padd-Ldocol)/4, (Pand-Ldocol)/4, (Pmul-Ldocol)/4
    .byte   (Pdiv-Ldocol)/4, (Plt-Ldocol)/4, (Ptor-Ldocol)/4, (Pfromr-Ldocol)/4, (Psys-Ldocol)/4
    .byte   (Pconst-Ldocol)/4, (Pcolon-Ldocol)/4, (Pexit-Ldocol)/4, (Psemi-Ldocol)/4, 0
