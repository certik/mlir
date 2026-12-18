// forth.s -- minimal 11-word interpret-only 1-char Forth kernel (aarch64).
//
// Runs a Forth program (stage1/t.fs), which bootstraps 0branch, a compiler,
// a full multi-char Forth, and a T compiler. Entered by the loader with
// x0 = argc-1, x1 = &argv[1], x2 = host table, x3 = FILE.
//
// Every word is a single byte c at dict + 16 * c ([0 code] [8 body]).
// The 11 primitives are 'a'..'k':
//   a drop  b dup  c @  d !  e +  f nand  g u2/  h >r  i r>  j sys  k exit
// Data stack starts with ( argv V ), where V = FILE + 8 MiB:
//   [V+8] src, [V+16] Ldocol, [V+24] &xt, [V+32] Linterp; dict = V + 4 MiB.
//
// Registers: x0 TOS, x20 data stack, sp return stack (16-byte slots),
// x19 ip, x23 V, x24 dict, x28 host table.
Lforth:
    mov     x28, x2             // host table
    add     x23, x3, #0x800, lsl #12
    add     x24, x23, #1024, lsl #12
    add     x20, x23, #3072, lsl #12
    str     x1, [x20, #-8]!     // push argv
    mov     x0, x23             // TOS = V
    adr     x27, Ldocol
    stp     x3, x27, [x23, #8]  // [V+8] = src = FILE, [V+16] = Ldocol
    add     x1, x23, #32        // [V+24] = V+32, [V+32] = Linterp
    adr     x2, Linterp
    stp     x1, x2, [x23, #24]
    adr     x21, Soffsets
    add     x1, x24, #('a' * 16)
Linit:
    ldrb    w5, [x21], #1
    cbz     w5, Linterp
    add     x4, x27, x5, lsl #2
    str     x4, [x1], #16
    b       Linit
Linterp:
    ldr     x16, [x23, #8]      // read next byte from src (no whitespace skip)
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    str     x16, [x23, #8]
    add     x8, x24, x9, lsl #4
    add     x19, x23, #24
    ldr     x9, [x8]
    br      x9
Lbye:
    br      x28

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
Pexit:                          // k: exit
    ldr     x19, [sp], #16
    b       Lnext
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
    .byte   (Pdrop-Ldocol)/4, (Pdup-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4
    .byte   (Padd-Ldocol)/4, (Pnand-Ldocol)/4, (Pu2div-Ldocol)/4, (Ptor-Ldocol)/4
    .byte   (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pexit-Ldocol)/4, 0
