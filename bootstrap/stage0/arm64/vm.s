// vm -- the bootstrap virtual machine.     seed0 vm PROGRAM.vm [ARGS...]
//
// Flat image, run by seed0 (x2 = the host function table, see seed0.s).
// Reads PROGRAM.vm, a program in the VM text format, assembles it into
// memory and runs it with argc - 1 and argv + 1 (PROGRAM.vm is the
// program's argv[0]). See stage1/VM.md for the machine and the format;
// stage1/vm.c is the same machine in C.
//
// The assembler makes two passes over the text: pass 0 only records the
// labels, pass 1 writes the image. An operation is assembled into the
// address of its handler (direct threading): handler n is at Lops + 32 * n.
//
// Registers while assembling: x21 pass, x22 label table, x23 host table,
// x24 Lops, x25 input base, x26 input end, x27 output pointer, x28 image
// base, x11 input cursor, x19 argc, x20 argv.
// Registers while running: x19 pc, x20 a, x21 sp, x22 bp, x23 host table.
_start:
    mov     x23, x2
    mov     x19, x0
    mov     x20, x1
    adr     x24, Lops
    cmp     x19, #2             // need PROGRAM.vm
    b.lt    Lfail
    mov     x0, #0x4000000      // x25 = alloc(64 MiB) for the text
    add     x16, x23, #20
    blr     x16
    cbz     x0, Lfail
    mov     x25, x0
    mov     x0, #0x4000000      // x28 = alloc(64 MiB) for the image
    add     x16, x23, #20
    blr     x16
    cbz     x0, Lfail
    mov     x28, x0
    mov     x0, #0x800000       // x22 = alloc(8 MiB) for 2^20 labels
    add     x16, x23, #20
    blr     x16
    cbz     x0, Lfail
    mov     x22, x0
    ldr     x0, [x20, #8]       // x27 = open(argv[1], 0)
    mov     x1, #0
    add     x16, x23, #12
    blr     x16
    cmp     x0, #0
    b.lt    Lfail
    mov     x27, x0
    mov     x26, x25
Lread:
    mov     x0, x27             // n = read(fd, x26, 1 MiB)
    mov     x1, x26
    mov     x2, #0x100000
    add     x16, x23, #4
    blr     x16
    cmp     x0, #0
    b.lt    Lfail
    b.eq    Lread_done
    add     x26, x26, x0
    sub     x0, x26, x25        // fail before the 64 MiB are full
    cmp     x0, #0x3f0, lsl #12 // 63 MiB
    b.hi    Lfail
    b       Lread
Lread_done:
    mov     x21, #0             // pass 0
Lpass:
    mov     x11, x25
    mov     x27, x28
Ltok:
    cmp     x11, x26            // end of the text?
    b.hs    Lpass_end
    ldrb    w0, [x11], #1
    cmp     w0, #' '            // white space and control characters
    b.ls    Ltok
    cmp     w0, #'#'
    b.eq    Lcomment
    cmp     w0, #':'
    b.eq    Llabel
    cmp     w0, #'@'
    b.eq    Lref
    cmp     w0, #'\''
    b.eq    Lbyte
    cmp     w0, #'"'
    b.eq    Lstring
    cmp     w0, #'A'
    b.hs    Lop
    sub     x11, x11, #1        // a number: '-' or a digit
    bl      Lnum
Lword:
    cbz     x21, Lword_skip     // emit the word x0 (pass 1 only)
    str     x0, [x27]
Lword_skip:
    add     x27, x27, #8
    b       Ltok
Lcomment:
    cmp     x11, x26
    b.hs    Ltok
    ldrb    w0, [x11], #1
    cmp     w0, #10             // '\n'
    b.ne    Lcomment
    b       Ltok
Llabel:
    bl      Lnum                // :N  label N = the output pointer
    lsr     x1, x0, #20
    cbnz    x1, Lfail           // N >= 2^20 (or negative)
    str     x27, [x22, x0, lsl #3]
    b       Ltok
Lref:
    bl      Lnum                // @N  the word: label N
    lsr     x1, x0, #20
    cbnz    x1, Lfail
    ldr     x0, [x22, x0, lsl #3]
    b       Lword
Lbyte:
    bl      Lnum                // 'N  the byte N
    cbz     x21, Lbyte_skip
    strb    w0, [x27]
Lbyte_skip:
    add     x27, x27, #1
    b       Ltok
Lstring:
    cmp     x11, x26            // "text"  its bytes
    b.hs    Lfail
    ldrb    w0, [x11], #1
    cmp     w0, #'"'
    b.eq    Ltok
    cbz     x21, Lstring_skip
    strb    w0, [x27]
Lstring_skip:
    add     x27, x27, #1
    b       Lstring
Lop:
    mov     x1, x0              // x1 = the letters of the name, first one highest
Lop_letter:
    ldrb    w0, [x11]
    cmp     w0, #'A'
    b.lo    Lop_find
    add     x11, x11, #1
    orr     x1, x0, x1, lsl #8
    b       Lop_letter
Lop_find:
    adr     x3, Lnames          // x2 = index of x1 in Lnames
    mov     x2, #0
Lop_next:
    cmp     x2, #31
    b.hs    Lfail               // unknown operation
    ldr     w4, [x3, x2, lsl #2]
    cmp     x4, x1
    b.eq    Lop_found
    add     x2, x2, #1
    b       Lop_next
Lop_found:
    add     x0, x24, x2, lsl #5 // the handler address
    b       Lword
Lpass_end:
    cbnz    x21, Lrun
    mov     x21, #1             // start pass 1
    b       Lpass
Lrun:
    mov     x0, #0x10000000     // a 256 MiB stack
    add     x16, x23, #20
    blr     x16
    cbz     x0, Lfail
    mov     x1, #0x10000000
    add     x21, x0, x1         // sp = the top of the stack
    sub     x0, x19, #1         // push argc - 1
    str     x0, [x21, #-8]!
    add     x0, x20, #8         // push argv + 1
    str     x0, [x21, #-8]!
    mov     x22, #0
    mov     x20, #0
    mov     x19, x28            // pc = the start of the image
    ldr     x9, [x19], #8
    br      x9
Lfail:
    mov     x0, #111            // exit(111)
    br      x23
// Lnum: x0 = the decimal number (optionally negative) at x11, advancing x11.
Lnum:
    mov     x0, #0
    mov     x2, #10
    ldrb    w1, [x11]
    cmp     w1, #'-'
    cset    x3, eq              // x3 = 1: negative
    add     x11, x11, x3
Lnum_loop:
    ldrb    w1, [x11]
    sub     w1, w1, #'0'
    cmp     w1, #10
    b.hs    Lnum_done
    add     x11, x11, #1
    madd    x0, x0, x2, x1      // x0 = x0 * 10 + digit
    b       Lnum_loop
Lnum_done:
    cbz     x3, Lnum_ret
    neg     x0, x0
Lnum_ret:
    ret
// The names of the operations, in the order of their handlers.
Lnames:
    .word   0x4c4541            // LEA
    .word   0x494d4d            // IMM
    .word   0x4a4d50            // JMP
    .word   0x4a5352            // JSR
    .word   0x425a              // BZ
    .word   0x424e5a            // BNZ
    .word   0x454e54            // ENT
    .word   0x41444a            // ADJ
    .word   0x4c4556            // LEV
    .word   0x4c49              // LI
    .word   0x4c43              // LC
    .word   0x5349              // SI
    .word   0x5343              // SC
    .word   0x505348            // PSH
    .word   0x4f52              // OR
    .word   0x584f52            // XOR
    .word   0x414e44            // AND
    .word   0x4551              // EQ
    .word   0x4e45              // NE
    .word   0x4c54              // LT
    .word   0x4754              // GT
    .word   0x4c45              // LE
    .word   0x4745              // GE
    .word   0x53484c            // SHL
    .word   0x534852            // SHR
    .word   0x414444            // ADD
    .word   0x535542            // SUB
    .word   0x4d554c            // MUL
    .word   0x444956            // DIV
    .word   0x4d4f44            // MOD
    .word   0x535953            // SYS
// The handlers, 32 bytes each. Each one ends by fetching the next
// operation word and jumping to it. x9, x10: scratch; [x19] is the operand.
    .p2align 5
Lops:
    ldr     x9, [x19], #8       // LEA n: a = bp + n
    add     x20, x22, x9
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x20, [x19], #8      // IMM n: a = n
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x19, [x19]          // JMP l: pc = l
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    add     x9, x19, #8         // JSR l: push the return address; pc = l
    str     x9, [x21, #-8]!
    ldr     x19, [x19]
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x19], #8       // BZ l: if a == 0: pc = l
    cmp     x20, #0
    csel    x19, x9, x19, eq
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x19], #8       // BNZ l: if a != 0: pc = l
    cmp     x20, #0
    csel    x19, x9, x19, ne
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x19], #8       // ENT n: push bp; bp = sp; sp = sp - n
    str     x22, [x21, #-8]!
    mov     x22, x21
    sub     x21, x21, x9
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x19], #8       // ADJ n: sp = sp + n
    add     x21, x21, x9
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    mov     x21, x22            // LEV: sp = bp; bp = pop; pc = pop
    ldr     x22, [x21], #8
    ldr     x19, [x21], #8
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x20, [x20]          // LI: a = the word at a
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldrsb   x20, [x20]          // LC: a = the (signed) byte at a
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // SI: store the word a at pop
    str     x20, [x9]
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // SC: store the byte a at pop; a = that byte
    strb    w20, [x9]
    sxtb    x20, w20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    str     x20, [x21, #-8]!    // PSH: push a
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // OR: a = pop | a
    orr     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // XOR
    eor     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // AND
    and     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // EQ: a = pop == a
    cmp     x9, x20
    cset    x20, eq
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // NE
    cmp     x9, x20
    cset    x20, ne
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // LT (signed)
    cmp     x9, x20
    cset    x20, lt
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // GT
    cmp     x9, x20
    cset    x20, gt
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // LE
    cmp     x9, x20
    cset    x20, le
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // GE
    cmp     x9, x20
    cset    x20, ge
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // SHL: a = pop << (a & 63)
    lsl     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // SHR: a = pop >> (a & 63) (arithmetic)
    asr     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // ADD
    add     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // SUB: a = pop - a
    sub     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // MUL
    mul     x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // DIV: a = pop / a (signed, rounds toward 0)
    sdiv    x20, x9, x20
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x9, [x21], #8       // MOD: a = pop % a
    sdiv    x10, x9, x20
    msub    x20, x10, x20, x9   // a = pop - (pop / a) * a
    ldr     x9, [x19], #8
    br      x9
    .p2align 5
    ldr     x2, [x21], #8       // SYS n: z = pop; y = pop; x = pop;
    ldr     x1, [x21], #8       //        a = host function n (x, y, z)
    ldr     x0, [x21], #8
    ldr     x9, [x19], #8
    add     x16, x23, x9, lsl #2
    blr     x16
    mov     x20, x0
    ldr     x9, [x19], #8
    br      x9
