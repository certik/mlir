// hex1 -- hex0 plus numeric labels and aarch64 PC-relative fixups.
//                                              seed0 hex1 < IN > OUT
// Flat image, run by seed0 (x2 = the host function table, see seed0.s).
// Input language (a superset of hex0):
//   '#' or ';'   comment until end of line
//   hex digits   two digits make one output byte (high nibble first)
//   :N           define label N (decimal) = current output offset
//   >kN          patch the 32-bit little-endian word just emitted (at offset
//                P = current offset - 4) with the distance d = label N - P:
//                  k = B   26-bit word offset   (b, bl)        bits  0..25
//                  k = C   19-bit word offset   (b.cond, cbz)  bits  5..23
//                  k = A   21-bit byte offset   (adr)          bits 29..30
//                                                              and 5..23
// Labels may be used before they are defined: the whole input is read into
// memory and processed twice. Pass 0 only records label offsets, pass 1
// writes the bytes and applies the fixups. At most 1048576 labels, 64 MiB
// of input and 64 MiB of output.
//
// Registers: x19 input base, x20 input end, x21 output base,
// x22 label table (8 bytes per label), x23 pass (0 or 1), x24 input cursor,
// x25 output offset, x26 pending-nibble flag, x27 pending high nibble,
// x28 host table.
_start:
    mov     x28, x2
    mov     x0, #0x4000000      // x19 = alloc(64 MiB) for the input
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    mov     x19, x0
    mov     x0, #0x4000000      // x21 = alloc(64 MiB) for the output
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    mov     x21, x0
    mov     x0, #0x800000       // x22 = alloc(8 MiB) for the labels
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    mov     x22, x0
    mov     x20, x19
Lread:
    mov     x0, #0              // n = read(0, x20, 1 MiB)
    mov     x1, x20
    mov     x2, #0x100000
    add     x16, x28, #4
    blr     x16
    cmp     x0, #0
    b.lt    Lfail
    b.eq    Lread_done
    add     x20, x20, x0
    sub     x0, x20, x19        // fail before the 64 MiB are full
    cmp     x0, #0x3f0, lsl #12 // 63 MiB
    b.hi    Lfail
    b       Lread
Lread_done:
    mov     x23, #0             // pass 0
Lpass:
    mov     x24, x19
    mov     x25, #0
    mov     x26, #0
Ltok:
    cmp     x24, x20            // end of input?
    b.hs    Lpass_end
    ldrb    w0, [x24], #1
    cmp     w0, #'#'
    b.eq    Lcomment
    cmp     w0, #';'
    b.eq    Lcomment
    cmp     w0, #':'
    b.eq    Llabel
    cmp     w0, #'>'
    b.eq    Lref
    sub     w1, w0, #'0'        // '0'..'9' -> 0..9
    cmp     w1, #10
    b.lo    Ldigit
    orr     w0, w0, #0x20       // fold to lower case
    sub     w1, w0, #'a'        // 'a'..'f' -> 10..15
    cmp     w1, #6
    b.hs    Ltok                // anything else is ignored
    add     w1, w1, #10
Ldigit:
    cbnz    x26, Lsecond
    mov     x27, x1             // remember the high nibble
    mov     x26, #1
    b       Ltok
Lsecond:
    mov     x26, #0
    cbz     x23, Lskip_store    // pass 0 only counts bytes
    orr     w0, w1, w27, lsl #4
    strb    w0, [x21, x25]
Lskip_store:
    add     x25, x25, #1
    b       Ltok
Lcomment:
    cmp     x24, x20
    b.hs    Ltok
    ldrb    w0, [x24], #1
    cmp     w0, #10             // '\n'
    b.ne    Lcomment
    b       Ltok
Llabel:
    bl      Lnum                // x0 = label number
    cbnz    x23, Ltok           // pass 1: already recorded
    str     x25, [x22, x0, lsl #3]
    b       Ltok
Lref:
    ldrb    w9, [x24], #1       // w9 = fixup kind
    bl      Lnum                // x0 = label number
    cbz     x23, Ltok           // pass 0: nothing to do
    ldr     x1, [x22, x0, lsl #3]
    sub     x2, x25, #4         // x2 = P, offset of the patched word
    sub     x1, x1, x2          // x1 = d = target - P
    ldr     w3, [x21, x2]
    cmp     w9, #'B'
    b.eq    Lfix_b
    cmp     w9, #'C'
    b.eq    Lfix_c
    and     x4, x1, #3          // kind A: immlo = d & 3 -> bits 29..30
    orr     w3, w3, w4, lsl #29
Lfix_c:
    ubfx    x4, x1, #2, #19     // kinds A and C: 19 bits of d / 4 -> bits 5..23
    orr     w3, w3, w4, lsl #5
    b       Lfix_store
Lfix_b:
    ubfx    x4, x1, #2, #26     // kind B: 26 bits of d / 4 -> bits 0..25
    orr     w3, w3, w4
Lfix_store:
    str     w3, [x21, x2]
    b       Ltok
Lpass_end:
    cbnz    x23, Lwrite
    mov     x23, #1             // start pass 1
    b       Lpass
Lwrite:
    mov     x24, x21            // write(1, out, size) until all is written
    add     x25, x21, x25
Lwrite_loop:
    cmp     x24, x25
    b.hs    Lexit
    mov     x0, #1
    mov     x1, x24
    sub     x2, x25, x24
    add     x16, x28, #8
    blr     x16
    cmp     x0, #0
    b.le    Lfail
    add     x24, x24, x0
    b       Lwrite_loop
Lexit:
    mov     x0, #0              // exit(0)
    br      x28
Lfail:
    mov     x0, #1              // exit(1)
    br      x28
// Lnum: x0 = decimal number at x24, advancing x24 past it.
Lnum:
    mov     x0, #0
    mov     x2, #10
Lnum_loop:
    ldrb    w1, [x24]
    sub     w1, w1, #'0'
    cmp     w1, #10
    b.hs    Lnum_done
    add     x24, x24, #1
    madd    x0, x0, x2, x1      // x0 = x0 * 10 + digit
    b       Lnum_loop
Lnum_done:
    ret
