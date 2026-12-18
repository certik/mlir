// tint -- the T interpreter.        seed0 tint PROGRAM.c [ARGS...] < INPUT
//
// Flat image, run by seed0 (x2 = the host function table, see seed0.s).
// Runs the T program (see stage1/T.md) directly from its tokens; stage1/tint.c
// is the same program in C.
//
// The program is split into tokens of 16 bytes: the kind (0 end, 1 number,
// 2 string, 3 name, else the character(s) of the punctuation) and the value
// (the number, the address of the string, the symbol). A symbol is 32
// bytes: name, length, value (of the variable), position (of the function:
// the address of its '(' token). Variables use shallow binding: a call
// saves the values of the parameter and local symbols and restores them.
//
// Registers: x19 the current token, x24 the symbols, x25 their number,
// x27 the sp of the running function's body (where `return` goes back to),
// x28 the host table, x29 the frame of the running function:
//     [x29] the token after the call, [x29 + 16] the function,
//     [x29 + 24] the outer x27, [x29 + 32] the outer x29 and x30,
//     [x29 - 16 * (i + 1)] argument i, then the saved values of the locals.
_start:
    mov     x28, x2
    stp     x0, x1, [sp, #-16]!     // argc and argv, for start()
    mov     x0, #0x1000000          // x19 = alloc(16 MiB) for the program
    bl      Lalloc
    mov     x19, x0
    mov     x0, #0x4000000          // x20 = alloc(64 MiB) for the tokens
    bl      Lalloc
    mov     x20, x0
    mov     x23, x0
    mov     x0, #0x200000           // x24 = alloc(2 MiB) for 65536 symbols
    bl      Lalloc
    mov     x24, x0
    mov     x25, #0
    ldr     x0, [sp, #8]            // open(argv[1], read)
    ldr     x0, [x0, #8]
    mov     x1, #0
    add     x16, x28, #12
    blr     x16
    cmp     x0, #0
    b.lt    Lfail
    mov     x21, x0
    mov     x22, x19
Lread:
    mov     x0, x21                 // n = read(fd, x22, 1 MiB)
    mov     x1, x22
    mov     x2, #0x100000
    add     x16, x28, #4
    blr     x16
    cmp     x0, #0
    b.lt    Lfail
    add     x22, x22, x0
    sub     x1, x22, x19            // fail before the 16 MiB are full
    cmp     x1, #0xf00, lsl #12
    b.hi    Lfail
    cbnz    x0, Lread
    adr     x9, Snames              // the first symbols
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

// ---------------------------------------------------------------- lexer

Llex:
    ldrb    w0, [x19]
    cbz     w0, Ltop
    cmp     w0, #' '                // white space
    b.hi    Llex_1
    add     x19, x19, #1
    b       Llex
Llex_1:
    cmp     w0, #'#'                // # and // comments
    b.eq    Lcomment
    cmp     w0, #'/'
    b.ne    Ltoken
    ldrb    w1, [x19, #1]
    cmp     w1, #'/'
    b.ne    Ltoken
Lcomment:
    ldrb    w0, [x19]
    cbz     w0, Llex
    cmp     w0, #10
    b.eq    Llex
    add     x19, x19, #1
    b       Lcomment
Ltoken:
    mov     x21, #1
    sub     w1, w0, #'0'
    cmp     w1, #10
    b.lo    Lnumber
    bl      Lletter
    b.lo    Lident
    cmp     w0, #39                 // '
    b.eq    Lchar
    cmp     w0, #'"'
    b.eq    Lstring
    add     x19, x19, #1            // punctuation: == != << >> or one character
    mov     x21, x0
    ldrb    w1, [x19]
    sub     w2, w1, #'<'
    cmp     w2, #2
    b.hi    Lstore
    cmp     w0, #'!'
    b.eq    Lpunct2
    sub     w2, w0, #'<'
    cmp     w2, #2
    b.hi    Lstore
Lpunct2:
    add     x21, x0, x1, lsl #8
    add     x19, x19, #1
Lstore:
    stp     x21, x22, [x20], #16
    b       Llex
Lnumber:
    mov     x22, #0
    mov     x2, #10
Lnumber_digit:
    ldrb    w0, [x19]
    sub     w0, w0, #'0'
    cmp     w0, #10
    b.hs    Lstore
    madd    x22, x22, x2, x0
    add     x19, x19, #1
    b       Lnumber_digit
Lchar:
    ldrb    w22, [x19, #1]
    add     x19, x19, #3
    b       Lstore
Lstring:
    add     x19, x19, #1
    mov     x22, x19
Lstring_char:
    ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.ne    Lstring_char
    strb    wzr, [x19, #-1]         // the string ends here
    mov     x21, #2
    b       Lstore
Lident:
    mov     x9, x19
Lident_char:
    add     x19, x19, #1
    ldrb    w0, [x19]
    sub     w1, w0, #'0'
    cmp     w1, #10
    b.lo    Lident_char
    bl      Lletter
    b.lo    Lident_char
    sub     x10, x19, x9
    bl      Lintern
    mov     x21, #3
    b       Lstore
// Lletter: flag lo if w0 is a letter or _.
Lletter:
    orr     w1, w0, #32
    sub     w1, w1, #'a'
    cmp     w0, #'_'
    csel    w1, wzr, w1, eq
    cmp     w1, #26
    ret
// Lintern: x22 = the symbol named by the x10 bytes at x9.
Lintern:
    mov     x22, x25
Lintern_next:
    subs    x22, x22, #1
    b.lt    Lintern_new
    add     x11, x24, x22, lsl #5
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
    mov     x22, x25
    add     x25, x25, #1
Lret:
    ret

// ---------------------------------------------------------------- top level

// long NAME ;  or  long NAME ( ... ) ;  or  long NAME ( ... ) { ... }
Ltop:
    mov     x19, x23
Ltop_decl:
    ldr     x1, [x19]
    cbz     x1, Lrun
    ldr     x0, [x19, #24]          // the symbol
    add     x19, x19, #32
    ldr     x1, [x19]
    cmp     x1, #'('
    b.ne    Ltop_semi
    mov     x9, x19
    bl      Lskipgroup
    ldr     x1, [x19]
    cmp     x1, #'{'
    b.ne    Ltop_semi
    add     x1, x24, x0, lsl #5     // a function: its position
    str     x9, [x1, #24]
    bl      Lskipgroup
    b       Ltop_decl
Ltop_semi:
    add     x19, x19, #16
    b       Ltop_decl
// exit(start(argc - 1, argv + 1)): the call reads the tokens ( argc argv )
Lrun:
    ldp     x0, x1, [sp]
    sub     x0, x0, #1
    add     x1, x1, #8
    add     x19, x20, #16
    mov     x2, #'('
    mov     x3, #1
    mov     x4, #')'
    stp     x2, xzr, [x19]
    stp     x3, x0, [x19, #16]
    stp     x3, x1, [x19, #32]
    stp     x4, xzr, [x19, #48]
    mov     x0, #0
    bl      Lcall
    br      x28
Lfail:
    mov     x0, #1                  // exit(1)
    br      x28
// Lalloc: x0 = alloc(x0), or fail.
Lalloc:
    mov     x6, x30
    add     x16, x28, #20
    blr     x16
    cbz     x0, Lfail
    ret     x6

// ---------------------------------------------------------------- skipping

// Lskipgroup: skip ( ... ) or { ... }.
Lskipgroup:
    mov     x3, #0
Lskipgroup_tok:
    ldr     x1, [x19], #16
    cmp     x1, #'('
    b.eq    Lskipgroup_in
    cmp     x1, #'{'
    b.eq    Lskipgroup_in
    cmp     x1, #')'
    b.eq    Lskipgroup_out
    cmp     x1, #'}'
    b.ne    Lskipgroup_tok
Lskipgroup_out:
    subs    x3, x3, #1
    b.ne    Lskipgroup_tok
    ret
Lskipgroup_in:
    add     x3, x3, #1
    b       Lskipgroup_tok
// Lskip: skip a statement.
Lskip:
    ldp     x1, x2, [x19]
    cmp     x1, #'{'
    b.eq    Lskipgroup
    cmp     x2, #8                  // if or while (a statement does not
    ccmp    x2, #10, #4, ne         // start with a number)
    b.ne    Lskip_semi
    str     x30, [sp, #-16]!
    add     x19, x19, #16
    bl      Lskipgroup
    bl      Lskip
    bl      Lelse
    b.ne    Lskip_ret
    add     x19, x19, #16
    bl      Lskip
Lskip_ret:
    ldr     x30, [sp], #16
    ret
Lskip_semi:
    ldr     x1, [x19], #16
    cmp     x1, #';'
    b.ne    Lskip_semi
    ret
// Lelse: flag eq if the token is else.
Lelse:
    ldp     x1, x2, [x19]
    cmp     x1, #3
    ccmp    x2, #9, #0, eq
    ret

// ---------------------------------------------------------------- expressions

// Lunary: x0 = the value of a number, string, ( e ), (long) u, name or call.
Lunary:
    str     x30, [sp, #-16]!
    ldp     x1, x0, [x19], #16
    cmp     x1, #2                  // a number or a string
    b.ls    Lunary_ret
    cmp     x1, #'('
    b.ne    Lunary_name
    ldp     x1, x2, [x19]
    cmp     x1, #3                  // (long)
    ccmp    x2, #6, #0, eq
    b.ne    Lunary_paren
    add     x19, x19, #32
    ldr     x30, [sp], #16
    b       Lunary
Lunary_paren:
    bl      Lexpr
    add     x19, x19, #16           // )
    b       Lunary_ret
Lunary_name:
    ldr     x1, [x19]
    cmp     x1, #'('
    b.ne    Lunary_var
    bl      Lcall
    b       Lunary_ret
Lunary_var:
    add     x1, x24, x0, lsl #5
    ldr     x0, [x1, #16]
Lunary_ret:
    ldr     x30, [sp], #16
    ret
// Lexpr: x0 = the value of u, or of u OP u. The operation is run from the
// table: x0 = x1 OP x0.
Lexpr:
    str     x30, [sp, #-16]!
    bl      Lunary
    ldr     x1, [x19]
    adr     x9, Lops
Lexpr_op:
    ldr     w2, [x9], #16
    cbz     w2, Lexpr_ret
    cmp     x2, x1
    b.ne    Lexpr_op
    add     x19, x19, #16
    stp     x0, x9, [sp, #-16]!
    bl      Lunary
    ldp     x1, x9, [sp], #16
    sub     x9, x9, #12
    blr     x9
Lexpr_ret:
    ldr     x30, [sp], #16
    ret

// ---------------------------------------------------------------- calls

// Lcall: x0 = the result of calling function x0; the token is '('.
Lcall:
    stp     x29, x30, [sp, #-16]!
    stp     x0, x27, [sp, #-16]!
    sub     sp, sp, #16
    mov     x29, sp
    add     x19, x19, #16
Lcall_arg:
    ldr     x1, [x19]
    cmp     x1, #')'
    b.eq    Lcall_args
    bl      Lexpr
    str     x0, [sp, #-16]!
    ldr     x1, [x19]
    cmp     x1, #','
    cset    x1, eq
    add     x19, x19, x1, lsl #4
    b       Lcall_arg
Lcall_args:
    add     x19, x19, #16
    str     x19, [x29]
    ldr     x0, [x29, #16]
    sub     x1, x0, #1
    cmp     x1, #5
    b.lo    Lbuiltin
    add     x1, x24, x0, lsl #5
    ldr     x9, [x1, #24]
    cbz     x9, Lfail
    bl      Lswap                   // the parameters get the arguments
    add     sp, x10, #16
Lcall_local:
    bl      Llong                   // long NAME ; : save its value, set 0
    b.ne    Lcall_body
    ldr     x5, [x4, #16]
    str     x5, [sp, #-16]!
    str     xzr, [x4, #16]
    b       Lcall_local
Lcall_body:
    mov     x27, sp
Lcall_stmt:
    ldr     x1, [x19]
    mov     x0, #0
    cmp     x1, #'}'
    b.eq    Lreturned
    bl      Lstmt
    b       Lcall_stmt
Lreturned:                          // x0: the result
    ldr     x1, [x29, #16]
    add     x1, x24, x1, lsl #5
    ldr     x9, [x1, #24]
    bl      Lswap                   // restore the parameters
Lcall_unlocal:
    bl      Llong                   // and the locals
    b.ne    Lcall_ret
    ldr     x5, [x10], #-16
    str     x5, [x4, #16]
    b       Lcall_unlocal
Lcall_ret:
    mov     sp, x29
    ldr     x19, [sp]
    ldr     x27, [sp, #24]
    ldp     x29, x30, [sp, #32]
    add     sp, sp, #48
    ret
// The built in functions ld, st, ldb, stb, sys (x0 = 1 to 5).
Lbuiltin:
    ldur    x1, [x29, #-16]
    ldur    x2, [x29, #-32]
    cmp     x0, #2
    b.hs    Lbuiltin_st
    ldr     x0, [x1]
    b       Lcall_ret
Lbuiltin_st:
    b.ne    Lbuiltin_ldb
    str     x2, [x1]
    mov     x0, x2
    b       Lcall_ret
Lbuiltin_ldb:
    cmp     x0, #4
    b.hs    Lbuiltin_stb
    ldrb    w0, [x1]
    b       Lcall_ret
Lbuiltin_stb:
    b.ne    Lbuiltin_sys
    strb    w2, [x1]
    and     x0, x2, #255
    b       Lcall_ret
Lbuiltin_sys:
    add     x16, x28, x1, lsl #2
    mov     x0, x2
    ldur    x1, [x29, #-48]
    ldur    x2, [x29, #-64]
    blr     x16
    b       Lcall_ret
// Lswap: swap the values of the parameters of the function whose '(' token
// is at x9 with the arguments; then x19 is after its '{' and x10 is the
// slot after the arguments. Keeps x0.
Lswap:
    sub     x10, x29, #16
    add     x19, x9, #16
Lswap_param:
    ldr     x1, [x19]
    cmp     x1, #')'
    b.eq    Lswap_end
    ldr     x1, [x19, #24]
    add     x1, x24, x1, lsl #5
    ldr     x2, [x1, #16]
    ldr     x3, [x10]
    str     x3, [x1, #16]
    str     x2, [x10], #-16
    ldr     x1, [x19, #32]!
    cmp     x1, #','
    cset    x1, eq
    add     x19, x19, x1, lsl #4
    b       Lswap_param
Lswap_end:
    add     x19, x19, #32
    ret
// Llong: flag eq if the tokens are long NAME ;  then x4 is the symbol of
// NAME and x19 is after the ;.
Llong:
    ldp     x4, x5, [x19]
    cmp     x4, #3
    ccmp    x5, #6, #0, eq
    b.ne    Lret
    ldr     x4, [x19, #24]
    add     x4, x24, x4, lsl #5
    add     x19, x19, #48
    cmp     x4, x4
    ret

// ---------------------------------------------------------------- statements

Lstmt:
    str     x30, [sp, #-16]!
    ldp     x1, x2, [x19]
    cmp     x1, #'{'
    b.ne    Lstmt_if
    add     x19, x19, #16           // { statements }
Lstmt_block:
    ldr     x1, [x19]
    cmp     x1, #'}'
    b.eq    Lstmt_next
    bl      Lstmt
    b       Lstmt_block
Lstmt_if:
    cmp     x1, #3
    b.ne    Lfail
    cmp     x2, #8                  // if u s [else s]
    b.ne    Lstmt_while
    add     x19, x19, #16
    bl      Lunary
    cbz     x0, Lstmt_else
    bl      Lstmt
    bl      Lelse
    b.ne    Lstmt_ret
    add     x19, x19, #16
    bl      Lskip
    b       Lstmt_ret
Lstmt_else:
    bl      Lskip
    bl      Lelse
    b.ne    Lstmt_ret
    add     x19, x19, #16
    bl      Lstmt
    b       Lstmt_ret
Lstmt_while:
    cmp     x2, #10                 // while u s
    b.ne    Lstmt_return
    add     x19, x19, #16
    str     x19, [sp, #-16]!
Lstmt_loop:
    ldr     x19, [sp]
    bl      Lunary
    cbz     x0, Lstmt_done
    bl      Lstmt
    b       Lstmt_loop
Lstmt_done:
    add     sp, sp, #16
    bl      Lskip
    b       Lstmt_ret
Lstmt_return:
    cmp     x2, #11                 // return [e] ;
    b.ne    Lstmt_assign
    ldr     x1, [x19, #16]!
    mov     x0, #0
    cmp     x1, #';'
    b.eq    Lstmt_return_now
    bl      Lexpr
Lstmt_return_now:
    mov     sp, x27
    b       Lreturned
Lstmt_assign:
    ldr     x1, [x19, #16]!         // NAME = e ;  or  NAME ( ... ) ;
    cmp     x1, #'='
    b.ne    Lstmt_call
    add     x19, x19, #16
    stp     x2, xzr, [sp, #-16]!
    bl      Lexpr
    ldr     x2, [sp], #16
    add     x1, x24, x2, lsl #5
    str     x0, [x1, #16]
    b       Lstmt_next
Lstmt_call:
    mov     x0, x2
    bl      Lcall
Lstmt_next:
    add     x19, x19, #16           // ; or }
Lstmt_ret:
    ldr     x30, [sp], #16
    ret

// ---------------------------------------------------------------- data

// The binary operators: the token, then the code of x0 = x1 OP x0.
Lops:
    .word   '+'
    add     x0, x1, x0
    ret
    .word   0
    .word   '-'
    sub     x0, x1, x0
    ret
    .word   0
    .word   '*'
    mul     x0, x1, x0
    ret
    .word   0
    .word   '/'
    sdiv    x0, x1, x0
    ret
    .word   0
    .word   '&'
    and     x0, x1, x0
    ret
    .word   0
    .word   '|'
    orr     x0, x1, x0
    ret
    .word   0
    .word   0x3c3c                  // <<
    lsl     x0, x1, x0
    ret
    .word   0
    .word   0x3e3e                  // >>
    asr     x0, x1, x0
    ret
    .word   0
    .word   0x3d3d                  // ==
    cmp     x1, x0
    cset    x0, eq
    ret
    .word   0x3d21                  // !=
    cmp     x1, x0
    cset    x0, ne
    ret
    .word   '<'
    cmp     x1, x0
    cset    x0, lt
    ret
    .word   0
// The first symbols: start and the built in functions, then the keywords.
Snames:
    .asciz  "start ld st ldb stb sys long void if else while return "
