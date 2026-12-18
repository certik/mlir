// forth.s -- the Forth kernel of seed0 (aarch64): runs a Forth program,
// such as stage1/t.fs. The loader (stage0/<os>/loader.s) jumps to its
// first byte when FILE is not an image, with x0 = argc - 1, x1 = &argv[1]
// (argv[0] is FILE), x2 = the host function table and x3 = FILE (see
// stage0/README.md). The Forth itself, which is the same on every CPU, is
// described in stage1/FORTH.md.
//
// This Forth is indirect threaded. Every word is a 32-byte slot of a hash
// table:
//     [hash of the name] [code] [body] [flag: 10 if immediate]
// and the slot's address is the word's execution token (xt). A word runs by
// jumping to its code with the xt in x8; the code of a colon definition
// (Ldocol) runs the list of xts at its body.
//
// Registers: x0 the top of the data stack, x20 the rest of it (8-byte cells,
// growing down), sp the return stack (16-byte slots), x19 the instruction
// pointer, x23 the variables, x24 the hash table, x26 the xt of exit, x28
// the host table, x12 and x14 constants of Lword.
// The variables, at x23:  0 here (where the next cell is compiled),
// 8 state (10: compiling), 16 latest (the last word defined by :),
// 24 src (where the outer interpreter reads); at 64 a thread that runs it.
//
// The outer interpreter (Linterp) reads a word: if it is in the hash table
// it is compiled (if state > the word's flag) or run. A new word must be a
// decimal number n: it becomes a word that pushes n. At the end of the
// source the kernel exits with the top of the stack as the status.
//
// Memory, in the loader's 1 GiB after FILE (which must be less than 8 MiB):
// at x23 = FILE + 8 MiB the variables and the definitions, at x24 = x23 +
// 4 MiB the hash table, and at x23 + 12 MiB the top of the data stack,
// which starts with argv (so argv[0] is FILE).
Lforth:
    mov     x28, x2             // the host table
    mov     x0, x1              // the data stack: argv
    add     x23, x3, #0x800, lsl #12
    add     x24, x23, #1024, lsl #12
    add     x20, x23, #3072, lsl #12
    add     x1, x23, #128       // here
    str     x1, [x23]
    add     x1, x23, #64        // the thread at 64: [x23+64] is its own xt,
    adr     x2, Linterp         // whose code (at +72) is Linterp
    stp     x1, x2, [x1]
    mov     x12, #0x1b3         // the hash: h = h * 0x100000001b3 + c
    movk    x12, #0x100, lsl #32
    mov     x14, #10
    adr     x2, Snames          // define the primitives: read their names
    str     x2, [x23, #24]
    adr     x21, Soffsets
    adr     x27, Ldocol
Linit:
    ldrb    w5, [x21], #1       // its code: Ldocol + 4 * offset; its body
    cbz     w5, Linit_done      // x23 (for vars)
    mov     x26, x1             // the one before the last: exit
    bl      Lword
    add     x4, x27, x5, lsl #2
    stp     x4, x23, [x1, #8]
    b       Linit
Linit_done:
    str     x14, [x1, #24]      // the last, ;, is immediate
    str     x3, [x23, #24]      // src = FILE
Linterp:
    bl      Lword               // x1 = the word's slot
    ldr     x9, [x1, #8]
    cbnz    x9, Lfound
    cbnz    x15, Lfail          // a new word that is not a number
    adr     x9, Pconst          // a number: a word that pushes it
    stp     x9, x11, [x1, #8]
Lfound:
    ldr     x2, [x23, #8]       // compile it if state > immediate
    ldr     x3, [x1, #24]
    cmp     x2, x3
    b.hi    Lcompile
    mov     x8, x1              // run it, then come back here
    add     x19, x23, #64
    br      x9
Lcompile:
    ldr     x2, [x23]
    str     x1, [x2], #8
    str     x2, [x23]
    b       Linterp

// Lfail: exit(111). Lbye: exit(x0).
Lfail:
    mov     x0, #111
Lbye:
    br      x28

// Lword: read the next word at src; x1 = its slot (a new one if the name is
// new), x11 = its value as a decimal number, x15 = 0 if it is one. At the
// end of the source: exit(x0).
Lword:
    ldr     x16, [x23, #24]
Lword_skip:
    ldrb    w9, [x16], #1
    cbz     w9, Lbye
    cmp     w9, #' '
    b.ls    Lword_skip
    mov     x10, #0
    mov     x11, #0
    mov     x15, #0
Lword_char:
    madd    x10, x10, x12, x9   // the hash
    sub     w13, w9, #'0'       // the number
    madd    x11, x11, x14, x13
    cmp     w13, #10
    csel    x15, x15, x9, lo    // not a digit
    ldrb    w9, [x16], #1
    cmp     w9, #' '
    b.hi    Lword_char
    str     x16, [x23, #24]     // src: after the character that ended it
    ubfiz   x1, x10, #5, #16    // the slot: number h & 0xffff, or the next
    add     x1, x24, x1         // one that is free or has the same hash
Lword_find:
    ldr     x2, [x1]
    cmp     x2, x10
    b.eq    Lword_ret
    add     x1, x1, #32
    cbnz    x2, Lword_find
    sub     x1, x1, #32
    str     x10, [x1]
Lword_ret:
    ret

// ---------------------------------------------------------------- primitives
// Each is listed with its stack effect. Lnext runs the next xt of the
// thread; Ldocol (the code of a colon definition) starts its body. Other
// common words (dup swap over lit - = or branch ...) are defined in Forth
// at the start of stage1/t.fs.
Ldocol:
    str     x19, [sp, #-16]!
    ldr     x19, [x8, #16]
Lnext:
    ldr     x8, [x19], #8
    ldr     x9, [x8, #8]
    br      x9
Pdrop:                              // drop ( a -- )
    ldr     x0, [x20], #8
    b       Lnext
Pexit:                              // exit: return from a colon definition
    ldr     x19, [sp], #16
    b       Lnext
Pconst:                             // vars, a number ( -- n ): its body
    str     x0, [x20, #-8]!
    ldr     x0, [x8, #16]
    b       Lnext
P0branch:                           // 0branch ( f -- ): branch if f is 0
    ldr     x9, [x19], #8
    cmp     x0, #0
    csel    x19, x9, x19, eq
    b       Pdrop
Pfetch:                             // @ ( a -- n )
    ldr     x0, [x0]
    b       Lnext
Pstore:                             // ! ( n a -- )
    ldr     x1, [x20], #8
    str     x1, [x0]
    b       Pdrop
Pcfetch:                            // c@ ( a -- c )
    ldrb    w0, [x0]
    b       Lnext
Pcstore:                            // c! ( c a -- )
    ldr     x1, [x20], #8
    strb    w1, [x0]
    b       Pdrop
Padd:                               // + ( a b -- a+b )
    ldr     x1, [x20], #8
    add     x0, x1, x0
    b       Lnext
Pmul:                               // * ( a b -- a*b )
    ldr     x1, [x20], #8
    mul     x0, x1, x0
    b       Lnext
Pdiv:                               // / ( a b -- a/b )
    ldr     x1, [x20], #8
    sdiv    x0, x1, x0
    b       Lnext
Pand:                               // and ( a b -- a&b )
    ldr     x1, [x20], #8
    and     x0, x1, x0
    b       Lnext
Plt:                                // < ( a b -- a<b )
    ldr     x1, [x20], #8
    cmp     x1, x0
    cset    x0, lt
    b       Lnext
Ptor:                               // >r ( a -- ) to the return stack
    str     x0, [sp, #-16]!
    b       Pdrop
Pfromr:                             // r> ( -- a ) from the return stack
    str     x0, [x20, #-8]!
    ldr     x0, [sp], #16
    b       Lnext
Psys:                               // sys ( n a b c -- r ): host function n
    mov     x2, x0
    ldp     x1, x0, [x20], #16
    ldr     x16, [x20], #8
    add     x16, x28, x16, lsl #2
    blr     x16
    b       Lnext
Pcolon:                             // : NAME  starts a definition
    bl      Lword
    ldr     x2, [x23]
    stp     x27, x2, [x1, #8]   // code Ldocol, body here
    str     x1, [x23, #16]      // latest
    str     x14, [x23, #8]      // state = 10: compiling
    b       Lnext
Psemi:                              // ; (immediate) ends it: compiles exit
    ldr     x2, [x23]
    str     x26, [x2], #8
    str     x2, [x23]
    str     xzr, [x23, #8]
    b       Lnext

// ---------------------------------------------------------------- data

// The names of the primitives, and their offsets from Ldocol in
// instructions. The last two are exit (x26) and ; (immediate). vars is a
// constant: its body is x23.
Snames:
    .ascii  "drop 0branch @ ! c@ c! + * / and < >r r> "
    .ascii  "sys vars : exit ;"
Soffsets:
    .byte   (Pdrop-Ldocol)/4, (P0branch-Ldocol)/4, (Pfetch-Ldocol)/4, (Pstore-Ldocol)/4, (Pcfetch-Ldocol)/4, (Pcstore-Ldocol)/4
    .byte   (Padd-Ldocol)/4, (Pmul-Ldocol)/4, (Pdiv-Ldocol)/4, (Pand-Ldocol)/4, (Plt-Ldocol)/4, (Ptor-Ldocol)/4
    .byte   (Pfromr-Ldocol)/4, (Psys-Ldocol)/4, (Pconst-Ldocol)/4, (Pcolon-Ldocol)/4, (Pexit-Ldocol)/4, (Psemi-Ldocol)/4
    .byte   0
