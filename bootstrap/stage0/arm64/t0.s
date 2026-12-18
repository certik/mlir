// t0 -- the first compiler: T to aarch64.     seed0 t0 < PROG.c > PROG.hex1
//
// Flat image, run by seed0 (x2 = the host function table, see seed0.s).
// Compiles the T program on stdin (see stage1/T.md) to machine code written
// as hex1 text: hex1 resolves the labels. stage1/t0.c is the same program
// in C; both must produce identical output.
//
// Registers: x19 input position, x20 output position, x21 token, x22 token
// value (number, or string length), x23 token symbol (or string address),
// x24 symbol table, x25 number of symbols, x26 next label, x27 next global,
// x28 host table. A symbol is 4 words: name, length, kind (0 function,
// 1 global, 2 local), value; symbol i is hex1 label i.
// Tokens: 0 end, 1 number, 2 string, 3 identifier, else the character(s).
_start:
    mov     x28, x2
    mov     x0, #0x4000000      // x19 = alloc(64 MiB) for the input
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    mov     x19, x0
    mov     x0, #0x4000000      // x20 = alloc(64 MiB) for the output
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    mov     x20, x0
    str     x0, [sp, #-16]!     // keep the start of the output
    mov     x0, #0x2000000      // x24 = alloc(32 MiB) for 2^20 symbols
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    mov     x24, x0
    mov     x25, #0
    mov     x26, #0x80000       // labels from 2^19 are for if and while
    mov     x27, #0
    mov     x21, x19
Lread:
    mov     x0, #0              // n = read(0, x21, 1 MiB)
    mov     x1, x21
    mov     x2, #0x100000
    add     x16, x28, #4
    blr     x16
    cmp     x0, #0
    b.lt    Lfail
    b.eq    Lread_done
    add     x21, x21, x0
    sub     x0, x21, x19        // fail before the 64 MiB are full
    cmp     x0, #0x3f0, lsl #12
    b.hi    Lfail
    b       Lread
Lread_done:
    adr     x9, Snames          // the first symbols
Lnames:
    mov     x10, #0
Lnames_len:
    ldrb    w0, [x9, x10]
    add     x10, x10, #1
    cmp     w0, #' '
    b.ne    Lnames_len
    sub     x10, x10, #1
    bl      Lintern
    add     x9, x9, x10
    ldrb    w0, [x9, #1]!
    cbnz    w0, Lnames
    adr     x0, Sprelude
    bl      Lputs
    bl      Lnext
Ltop:
    cbz     x21, Ldone          // long NAME ;  or  long NAME ( ... ) ...
    bl      Lnext               // skip the type
    cmp     x21, #3
    b.ne    Lfail
    str     x23, [sp, #-16]!
    bl      Lnext
    ldr     x0, [sp], #16
    cmp     x21, #'('
    b.ne    Lglobal
    bl      Lfunction
    b       Ltop
Lglobal:
    add     x1, x24, x0, lsl #5 // kind 1, value: the next global
    mov     x2, #1
    stp     x2, x27, [x1, #16]
    add     x27, x27, #1
    mov     x0, #';'
    bl      Lexpect
    b       Ltop
Ldone:
    ldr     x21, [sp]           // write(1, output, size) until all is written
Lwrite:
    cmp     x21, x20
    b.hs    Lexit
    mov     x0, #1
    mov     x1, x21
    sub     x2, x20, x21
    add     x16, x28, #8
    blr     x16
    cmp     x0, #0
    b.le    Lfail
    add     x21, x21, x0
    b       Lwrite
Lexit:
    mov     x0, #0              // exit(0)
    br      x28
Lfail:
    mov     x0, #1              // exit(1)
    br      x28

// ---------------------------------------------------------------- output

// Lputs: copy the 0-terminated string at x0 to the output.
Lputs:
    ldrb    w1, [x0], #1
    cbz     w1, Lret
    strb    w1, [x20], #1
    b       Lputs
// Lword: x0 as 4 bytes (little endian) in hex, then a newline.
Lword:
    mov     x4, x30
    mov     x5, #4
Lword_byte:
    bl      Lhexbyte
    lsr     x0, x0, #8
    subs    x5, x5, #1
    b.ne    Lword_byte
    mov     x30, x4
Lnl:
    mov     w0, #10
    strb    w0, [x20], #1
Lret:
    ret
// Lhexbyte: the low byte of x0 in hex (x0 is kept).
Lhexbyte:
    ubfx    x1, x0, #4, #4
    mov     x3, x30
    bl      Lnibble
    and     x1, x0, #15
    mov     x30, x3
Lnibble:
    add     w1, w1, #'0'
    cmp     w1, #'9'
    b.ls    Lnibble_put
    add     w1, w1, #39         // 'a' - '0' - 10
Lnibble_put:
    strb    w1, [x20], #1
    ret
// Llabel: ":x0" and a newline. Lnumnl: x0 in decimal and a newline.
Llabel:
    mov     w1, #':'
    strb    w1, [x20], #1
Lnumnl:
    mov     x6, x30
    bl      Lnum
    mov     x30, x6
    b       Lnl
Lnum:
    mov     x1, #10
    udiv    x2, x0, x1
    msub    x1, x2, x1, x0      // x1 = the last digit
    stp     x1, x30, [sp, #-16]!
    mov     x0, x2
    cbz     x0, Lnum_digit
    bl      Lnum                // the digits before it
Lnum_digit:
    ldp     x1, x30, [sp], #16
    add     w1, w1, #'0'
    strb    w1, [x20], #1
    ret
Lpush:
    adr     x0, Spush
    b       Lputs
Lleave:
    adr     x0, Sleave
    b       Lputs

// ---------------------------------------------------------------- lexer

Lnext:
    ldrb    w0, [x19]
    cbz     w0, Leof
    cmp     w0, #' '            // white space
    b.hi    Lnext_1
    add     x19, x19, #1
    b       Lnext
Lnext_1:
    cmp     w0, #'#'            // # and // comments
    b.eq    Lcomment
    cmp     w0, #'/'
    b.ne    Ltoken
    ldrb    w1, [x19, #1]
    cmp     w1, #'/'
    b.ne    Ltoken
Lcomment:
    ldrb    w0, [x19]
    cbz     w0, Lnext
    cmp     w0, #10
    b.eq    Lnext
    add     x19, x19, #1
    b       Lcomment
Leof:
    mov     x21, #0
    ret
Ltoken:
    sub     w1, w0, #'0'
    cmp     w1, #10
    b.lo    Lnumber
    orr     w1, w0, #32
    sub     w1, w1, #'a'
    cmp     w1, #26
    b.lo    Lident
    cmp     w0, #'_'
    b.eq    Lident
    cmp     w0, #39             // '
    b.eq    Lchar
    cmp     w0, #'"'
    b.eq    Lstring
    add     x19, x19, #1        // punctuation: == != << >> or one character
    mov     x21, x0
    ldrb    w1, [x19]
    sub     w2, w1, #'<'
    cmp     w2, #2
    b.hi    Lret
    cmp     w0, #'!'
    b.eq    Lpunct2
    sub     w2, w0, #'<'
    cmp     w2, #2
    b.hi    Lret
Lpunct2:
    add     x21, x0, x1, lsl #8
    add     x19, x19, #1
    ret
Lnumber:
    mov     x22, #0
    mov     x2, #10
Lnumber_digit:
    ldrb    w0, [x19]
    sub     w0, w0, #'0'
    cmp     w0, #10
    b.hs    Lnumber_end
    madd    x22, x22, x2, x0
    add     x19, x19, #1
    b       Lnumber_digit
Lnumber_end:
    mov     x21, #1
    ret
Lchar:
    ldrb    w22, [x19, #1]
    add     x19, x19, #3
    mov     x21, #1
    ret
Lstring:
    add     x19, x19, #1
    mov     x23, x19
Lstring_char:
    ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.ne    Lstring_char
    sub     x22, x19, x23
    sub     x22, x22, #1
    mov     x21, #2
    ret
Lident:
    mov     x9, x19
Lident_char:
    add     x19, x19, #1
    ldrb    w0, [x19]
    sub     w1, w0, #'0'
    cmp     w1, #10
    b.lo    Lident_char
    orr     w1, w0, #32
    sub     w1, w1, #'a'
    cmp     w1, #26
    b.lo    Lident_char
    cmp     w0, #'_'
    b.eq    Lident_char
    sub     x10, x19, x9
    mov     x8, x30
    bl      Lintern
    mov     x30, x8
    mov     x21, #3
    ret
// Lintern: x23 = the symbol named by the x10 bytes at x9 (the newest one
// with that name, or a new one).
Lintern:
    mov     x23, x25
Lintern_next:
    subs    x23, x23, #1
    b.lt    Lintern_new
    add     x11, x24, x23, lsl #5
    ldp     x12, x13, [x11]
    cmp     x13, x10
    b.ne    Lintern_next
    mov     x14, #0
Lintern_cmp:
    cmp     x14, x10
    b.eq    Lret
    ldrb    w15, [x12, x14]
    ldrb    w7, [x9, x14]
    add     x14, x14, #1
    cmp     w15, w7
    b.eq    Lintern_cmp
    b       Lintern_next
Lintern_new:
    add     x11, x24, x25, lsl #5
    stp     x9, x10, [x11]
    mov     x23, x25
    add     x25, x25, #1
    ret
// Lexpect: skip the token x0, or fail.
Lexpect:
    cmp     x21, x0
    b.ne    Lfail
    b       Lnext
// Lis: flag eq if the token is symbol x0.
Lis:
    cmp     x21, #3
    b.ne    Lret
    cmp     x23, x0
    ret

// ---------------------------------------------------------------- expressions

// Laccess: x0 = the instruction that loads variable x0 into x0;
// minus 0x400000 it stores x0.
Laccess:
    add     x1, x24, x0, lsl #5
    ldp     x2, x3, [x1, #16]
    cmp     x2, #1
    b.ne    Laccess_local
    mov     w0, #0x0380         // ldr x0, [x28, #8 * value]
    movk    w0, #0xf940, lsl #16
    orr     x0, x0, x3, lsl #10
    ret
Laccess_local:
    mov     w0, #0x03a0         // ldur x0, [x29, #value]
    movk    w0, #0xf840, lsl #16
    and     x3, x3, #511
    orr     x0, x0, x3, lsl #12
    ret
// Lcall: the call of function x0; the token is '('.
Lcall:
    stp     x29, x30, [sp, #-32]!
    stp     x0, xzr, [sp, #16]  // the function, the number of arguments
    bl      Lnext
Lcall_arg:
    cmp     x21, #')'
    b.eq    Lcall_end
    bl      Lexpr
    bl      Lpush
    ldr     x0, [sp, #24]
    add     x0, x0, #1
    str     x0, [sp, #24]
    cmp     x21, #','
    b.ne    Lcall_arg
    bl      Lnext
    b       Lcall_arg
Lcall_end:
    bl      Lnext
    adr     x0, Sbl
    bl      Lputs
    ldr     x0, [sp, #16]
    bl      Lnumnl
    ldr     x0, [sp, #24]
    cbz     x0, Lcall_ret
    lsl     x0, x0, #14         // add sp, sp, #16 * n
    mov     w1, #0x03ff
    movk    w1, #0x9100, lsl #16
    orr     x0, x0, x1
    bl      Lword
Lcall_ret:
    ldp     x29, x30, [sp], #32
    ret
Lunary:
    stp     x29, x30, [sp, #-32]!
    cmp     x21, #1
    b.ne    Lunary_str
    adr     x0, Snum            // a number
    bl      Lputs
    mov     x0, x22
    bl      Lword
    lsr     x0, x22, #32
    bl      Lword
    b       Lunary_next
Lunary_str:
    cmp     x21, #2
    b.ne    Lunary_paren
    str     x26, [sp, #16]      // a string, behind a branch to label l
    add     x26, x26, #1
    adr     x0, Sstr
    bl      Lputs
    ldr     x0, [sp, #16]
    bl      Lnumnl
    mov     x7, #0
Lunary_byte:
    cmp     x7, x22
    b.hs    Lunary_pad
    ldrb    w0, [x23, x7]
    bl      Lhexbyte
    add     x7, x7, #1
    b       Lunary_byte
Lunary_pad:
    mov     x0, #0              // zeros: at least one, up to a multiple of 4
    bl      Lhexbyte
    and     x1, x7, #3
    add     x7, x7, #1
    cmp     x1, #3
    b.ne    Lunary_pad
    bl      Lnl
    ldr     x0, [sp, #16]
    bl      Llabel
    b       Lunary_next
Lunary_paren:
    cmp     x21, #'('
    b.ne    Lunary_id
    bl      Lnext
    mov     x0, #6              // (long): a cast that does nothing
    bl      Lis
    b.ne    Lunary_expr
    bl      Lnext
    mov     x0, #')'
    bl      Lexpect
    ldp     x29, x30, [sp], #32
    b       Lunary
Lunary_expr:
    bl      Lexpr
    mov     x0, #')'
    bl      Lexpect
    b       Lunary_ret
Lunary_id:
    cmp     x21, #3
    b.ne    Lfail
    str     x23, [sp, #16]
    bl      Lnext
    ldr     x0, [sp, #16]
    cmp     x21, #'('
    b.ne    Lunary_var
    bl      Lcall
    b       Lunary_ret
Lunary_var:
    bl      Laccess
    bl      Lword
    b       Lunary_ret
Lunary_next:
    bl      Lnext
Lunary_ret:
    ldp     x29, x30, [sp], #32
    ret
// Lexpr: a unary expression, optionally followed by an operator and another.
Lexpr:
    stp     x29, x30, [sp, #-32]!
    bl      Lunary
    adr     x9, Lops
Lexpr_op:
    ldp     w10, w11, [x9], #8
    cbz     w10, Lexpr_ret
    cmp     x10, x21
    b.ne    Lexpr_op
    str     x11, [sp, #16]
    bl      Lpush
    bl      Lnext
    bl      Lunary
    adr     x0, Spop
    bl      Lputs
    ldr     x0, [sp, #16]
    lsr     x0, x0, #24
    cmp     x0, #0x9a           // cset: compare first
    b.ne    Lexpr_word
    adr     x0, Scmp
    bl      Lputs
Lexpr_word:
    ldr     x0, [sp, #16]
    bl      Lword
Lexpr_ret:
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------- statements

Lstmt:
    stp     x29, x30, [sp, #-32]!
    cmp     x21, #'{'
    b.ne    Lstmt_if
    bl      Lnext               // { statements }
Lstmt_block:
    cmp     x21, #'}'
    b.eq    Lstmt_next
    bl      Lstmt
    b       Lstmt_block
Lstmt_if:
    mov     x0, #8              // if (e) s [else s]
    bl      Lis
    b.ne    Lstmt_while
    str     x26, [sp, #16]      // l1
    add     x26, x26, #1
    bl      Lnext
    bl      Lunary
    adr     x0, Scbz
    bl      Lputs
    ldr     x0, [sp, #16]
    bl      Lnumnl
    bl      Lstmt
    mov     x0, #9
    bl      Lis
    b.ne    Lstmt_label
    adr     x0, Sb              // b l2
    bl      Lputs
    mov     x0, x26
    bl      Lnumnl
    ldr     x0, [sp, #16]
    bl      Llabel
    str     x26, [sp, #16]      // l2
    add     x26, x26, #1
    bl      Lnext
    bl      Lstmt
Lstmt_label:
    ldr     x0, [sp, #16]
    bl      Llabel
    b       Lstmt_ret
Lstmt_while:
    mov     x0, #10             // while (e) s
    bl      Lis
    b.ne    Lstmt_return
    str     x26, [sp, #16]      // l1, and l2 = l1 + 1
    mov     x0, x26
    add     x26, x26, #2
    bl      Llabel
    bl      Lnext
    bl      Lunary
    adr     x0, Scbz
    bl      Lputs
    ldr     x0, [sp, #16]
    add     x0, x0, #1
    bl      Lnumnl
    bl      Lstmt
    adr     x0, Sb
    bl      Lputs
    ldr     x0, [sp, #16]
    bl      Lnumnl
    ldr     x0, [sp, #16]
    add     x0, x0, #1
    bl      Llabel
    b       Lstmt_ret
Lstmt_return:
    mov     x0, #11             // return [e] ;
    bl      Lis
    b.ne    Lstmt_assign
    bl      Lnext
    cmp     x21, #';'
    b.eq    Lstmt_return_end
    bl      Lexpr
Lstmt_return_end:
    mov     x0, #';'
    bl      Lexpect
    bl      Lleave
    b       Lstmt_ret
Lstmt_assign:
    cmp     x21, #3             // NAME = e ;  or  NAME ( ... ) ;
    b.ne    Lfail
    str     x23, [sp, #16]
    bl      Lnext
    cmp     x21, #'='
    b.ne    Lstmt_call
    bl      Lnext
    bl      Lexpr
    ldr     x0, [sp, #16]
    bl      Laccess
    sub     x0, x0, #0x400, lsl #12
    bl      Lword
    b       Lstmt_semi
Lstmt_call:
    ldr     x0, [sp, #16]
    bl      Lcall
Lstmt_semi:
    mov     x0, #';'
    bl      Lexpect
    b       Lstmt_ret
Lstmt_next:
    bl      Lnext
Lstmt_ret:
    ldp     x29, x30, [sp], #32
    ret

// ---------------------------------------------------------------- functions

// Llocal: a new local variable named by the token, with value x0.
Llocal:
    cmp     x21, #3
    b.ne    Lfail
    add     x1, x24, x23, lsl #5
    ldp     x2, x3, [x1]
    add     x1, x24, x25, lsl #5
    mov     x4, #2
    stp     x2, x3, [x1]
    stp     x4, x0, [x1, #16]
    add     x25, x25, #1
    b       Lnext
// Lfunction: function x0, after its name: ( long NAME, ... ) ; or { body }
Lfunction:
    stp     x29, x30, [sp, #-48]!
    stp     x0, x25, [sp, #16]  // the function, its first local
    stp     xzr, xzr, [sp, #32] // the number of parameters, of locals
    bl      Lnext
Lfunction_param:
    cmp     x21, #')'
    b.eq    Lfunction_params
    bl      Lnext               // skip the type
    ldr     x0, [sp, #32]
    bl      Llocal
    ldr     x0, [sp, #32]
    add     x0, x0, #1
    str     x0, [sp, #32]
    cmp     x21, #','
    b.ne    Lfunction_param
    bl      Lnext
    b       Lfunction_param
Lfunction_params:
    bl      Lnext
    ldp     x9, x10, [sp, #24]  // parameter i of n is at x29 + 16 * (n - i)
Lfunction_offset:
    cmp     x9, x25
    b.hs    Lfunction_body
    add     x11, x24, x9, lsl #5
    ldp     x12, x13, [x11, #16]
    add     x9, x9, #1
    cmp     x12, #2
    b.ne    Lfunction_offset
    sub     x13, x10, x13
    lsl     x13, x13, #4
    str     x13, [x11, #24]
    b       Lfunction_offset
Lfunction_body:
    cmp     x21, #'{'
    b.ne    Lfunction_end
    ldr     x0, [sp, #16]
    bl      Llabel
    bl      Lnext
Lfunction_local:
    mov     x0, #6              // long NAME ;
    bl      Lis
    b.ne    Lfunction_frame
    bl      Lnext
    ldr     x0, [sp, #40]
    add     x0, x0, #1
    str     x0, [sp, #40]
    lsl     x0, x0, #3          // at x29 - 8 * (number of locals)
    neg     x0, x0
    bl      Llocal
    mov     x0, #';'
    bl      Lexpect
    b       Lfunction_local
Lfunction_frame:
    adr     x0, Senter
    bl      Lputs
    ldr     x0, [sp, #40]       // sub sp, sp, #(16 * ((locals + 1) / 2))
    add     x0, x0, #1
    lsr     x0, x0, #1
    lsl     x0, x0, #14
    mov     w1, #0x03ff
    movk    w1, #0xd100, lsl #16
    orr     x0, x0, x1
    bl      Lword
Lfunction_stmt:
    cmp     x21, #'}'
    b.eq    Lfunction_leave
    bl      Lstmt
    b       Lfunction_stmt
Lfunction_leave:
    bl      Lleave
Lfunction_end:
    bl      Lnext               // skip } or ;
    ldr     x9, [sp, #24]       // forget the locals
Lfunction_forget:
    cmp     x9, x25
    b.hs    Lfunction_ret
    add     x11, x24, x9, lsl #5
    ldr     x12, [x11, #16]
    add     x9, x9, #1
    cmp     x12, #2
    b.ne    Lfunction_forget
    str     xzr, [x11, #8]
    b       Lfunction_forget
Lfunction_ret:
    ldp     x29, x30, [sp], #48
    ret

// ---------------------------------------------------------------- data

// The binary operators: the token, the instruction (x0 = x1 OP x0).
Lops:
    .word   '+', 0x8b000020             // add x0, x1, x0
    .word   '-', 0xcb000020             // sub
    .word   '*', 0x9b007c20             // mul
    .word   '/', 0x9ac00c20             // sdiv
    .word   '&', 0x8a000020             // and
    .word   '|', 0xaa000020             // orr
    .word   0x3c3c, 0x9ac02020          // << lsl
    .word   0x3e3e, 0x9ac02820          // >> asr
    .word   0x3d3d, 0x9a9f17e0          // == cset x0, eq (after cmp x1, x0)
    .word   0x3d21, 0x9a9f07e0          // != cset x0, ne
    .word   '<', 0x9a9fa7e0             // <  cset x0, lt
    .word   0
// Code that is always the same, as hex1 text.
Spush:
    .asciz  "e00f1ff8\n"                // str x0, [sp, #-16]!
Spop:
    .asciz  "e10741f8\n"                // ldr x1, [sp], #16
Scmp:
    .asciz  "3f0000eb\n"                // cmp x1, x0
Snum:
    .asciz  "40000058\n03000014\n"      // ldr x0, #8; b #12; then the 8 bytes
Sstr:
    .asciz  "40000010\n00000014\n>B"    // adr x0, #8; b l; then the bytes
Sbl:
    .asciz  "00000094\n>B"              // bl
Sb:
    .asciz  "00000014\n>B"              // b
Scbz:
    .asciz  "000000b4\n>C"              // cbz x0
Senter:
    .asciz  "fd7bbfa9\nfd030091\n"      // stp x29, x30, [sp, #-16]!; mov x29, sp
Sleave:
    .asciz  "bf030091\nfd7bc1a8\nc0035fd6\n"    // mov sp, x29; ldp x29, x30, [sp], #16; ret
// The first symbols: start and the built in functions (labels 0 to 5),
// then the keywords (6 to 11).
Snames:
    .asciz  "start ld st ldb stb sys long void if else while return "
// The start up code and the built in functions, as hex1 text.
Sprelude:
    .ascii  "fb0302aa f30300aa f40301aa 2000a0d2 70530091 00023fd6 fc0300aa f30f1ff8 f40f1ff8 00000094 >B0 60031fd6\n"
    .ascii  ":1 e00340f9 000040f9 c0035fd6\n"
    .ascii  ":2 e00340f9 e10b40f9 200000f9 c0035fd6\n"
    .ascii  ":3 e00340f9 00004039 c0035fd6\n"
    .ascii  ":4 e00340f9 e10b40f9 20000039 c0035fd6\n"
    .asciz  ":5 f01b40f9 e01340f9 e10b40f9 e20340f9 700b108b 00021fd6\n"
