// hex0 -- convert hexadecimal text to bytes.   seed0 hex0 < IN > OUT
//
// Flat image, run by seed0 (x2 = the host function table, see seed0.s).
// Reads stdin one byte at a time:
//   '#' or ';'   comment until end of line
//   0-9 a-f A-F  hex digit; two digits make one output byte (high first)
//   anything else is ignored
// Writes the bytes to stdout one at a time, exits 0 at end of input.
//
// Registers: x19 = 1 when a high nibble is pending, x20 = pending high
// nibble, x21 = host table, x22 = return address of Lgetc. The single I/O
// byte lives at [sp].
_start:
    sub     sp, sp, #16
    mov     x19, #0
    mov     x21, x2
Lnext:
    bl      Lgetc               // w0 = next character
    cmp     w0, #'#'
    b.eq    Lcomment
    cmp     w0, #';'
    b.eq    Lcomment
    sub     w1, w0, #'0'        // '0'..'9' -> 0..9
    cmp     w1, #10
    b.lo    Ldigit
    orr     w0, w0, #0x20       // fold to lower case
    sub     w1, w0, #'a'        // 'a'..'f' -> 10..15
    cmp     w1, #6
    b.hs    Lnext               // not a hex digit: ignore
    add     w1, w1, #10
Ldigit:
    cbnz    x19, Lsecond
    mov     x20, x1             // remember the high nibble
    mov     x19, #1
    b       Lnext
Lsecond:
    orr     w0, w1, w20, lsl #4 // byte = high*16 + low
    strb    w0, [sp]
    mov     x0, #1              // write(1, sp, 1)
    mov     x1, sp
    mov     x2, #1
    add     x16, x21, #8
    blr     x16
    mov     x19, #0
    b       Lnext
Lcomment:
    bl      Lgetc
    cmp     w0, #10             // '\n'
    b.ne    Lcomment
    b       Lnext
// Lgetc: w0 = next byte of stdin; exits(0) at end of input.
Lgetc:
    mov     x22, x30
    mov     x0, #0              // read(0, sp, 1)
    mov     x1, sp
    mov     x2, #1
    add     x16, x21, #4
    blr     x16
    cmp     x0, #1
    b.ne    Lexit
    ldrb    w0, [sp]
    ret     x22
Lexit:
    mov     x0, #0              // exit(0)
    br      x21
