// t.s -- the T kernel of seed0 (aarch64): interprets a T program (see
// stage1/T.md). The loader (stage0/<os>/loader.s) jumps to its first byte
// when FILE is not an image, with x0 = argc - 1, x1 = &argv[1] (argv[0] is
// FILE), x2 = the host function table and x3 = FILE (see stage0/README.md).
// It calls start(), with argv set to x1, and exits with its result.
//
// The program is first split into tokens of 16 bytes: the kind (1 number
// or string, 3 name, else the character) and the value: the number, the
// address of the string, the symbol of the name, for { the address of the
// matching } token, and for other characters the token's own address. ==
// is two = tokens.
//
// A name is known only by a hash of its characters, which picks its
// symbol: a 16-byte slot (2^24 of them) holding the value (of a variable)
// and the position (of a function: its name token). The position of a name
// is set every time it appears at the top level, so it ends up at the
// function's definition. Variables use shallow binding: a call swaps the
// values of the parameter and local symbols with the arguments (and, for
// the locals, whatever is next on the stack), and swaps them back on return.
//
// The first tokens are the names start ld st ldb stb S sys long if else
// while return argv, then ( ): keyword k is recognized by comparing the
// symbol of a name with the value of token k, [x21 + 16 * k + 8], and the
// built in functions by their positions, tokens 1 to 6.
//
// Memory: the program at x3 (less than 1 MiB), the tokens from x3 + 1 MiB,
// the symbols from x3 + 160 MiB, all in the loader's 1 GiB.
//
// Registers: x19 the current token (the next character while splitting),
// x20 the end of the tokens, x21 the first token, x24 the symbols, x15 the
// symbol of long, x28 the host table, x29 the frame of the running
// function:
//     [x29] the function, [x29 + 8] the token after the call,
//     [x29 + 16] the outer x29 and x30,
//     [x29 - 16 * (i + 1)] argument i, then the local variables.
// `return` goes to Lreturned with the statements' frames still on the
// stack; Lcall_ret discards them.
Ltint:
    mov     x28, x2             // the host table
    mov     x14, x1             // for argv
    mov     x11, #10
    mov     x12, #0x1b3         // the hash: h = h * 0x100000001b3 + c
    movk    x12, #0x100, lsl #32
    add     x20, x3, #0x100, lsl #12    // the tokens: x3 + 1 MiB
    mov     x21, x20
    add     x24, x3, x11, lsl #24       // the symbols: x3 + 160 MiB
    adr     x19, Snames         // the first tokens
    bl      Llex
    ldr     x15, [x21, #120]    // long
    ldr     x0, [x21, #200]     // argv
    str     x14, [x0]
    mov     x19, x3             // the program
    bl      Llex
    add     x19, x21, #208      // exit(start ( ))
    ldr     x0, [x21, #8]
    bl      Lcall
    br      x28

// ---------------------------------------------------------------- tokens

// Llex: split the text at x19 (up to a 0 byte) into tokens at x20. The
// stack holds the open { tokens; x26 is sp at the top level.
Llex:
    str     x30, [sp, #-16]!
    mov     x26, sp
Llex_next:
    ldrb    w0, [x19]
    cbz     w0, Llex_end
    add     x19, x19, #1
    cmp     w0, #' '            // white space
    b.ls    Llex_next
    cmp     w0, #'/'            // a // comment, up to the new line
    b.ne    Ltoken
    ldrb    w1, [x19]
    cmp     w1, #'/'
    b.ne    Ltoken
Lcomment:
    ldrb    w0, [x19], #1
    cmp     w0, #10
    b.ne    Lcomment
    b       Llex_next
Ltoken:
    mov     x9, #1              // a number
    sub     w10, w0, #'0'
    cmp     w10, #10
    b.lo    Lnumber
    cmp     w0, #39             // 'c'
    b.eq    Lchar
    cmp     w0, #'"'
    b.eq    Lstring
    bl      Lidchar
    b.lo    Lname
    mov     x9, x0              // another character
    mov     x10, x20
    cmp     w0, #'{'
    b.ne    Ltoken_close
    str     x20, [sp, #-16]!
    b       Lstore
Ltoken_close:
    cmp     w0, #'}'            // the { token gets this token's address
    b.ne    Lstore
    ldr     x1, [sp], #16
    str     x20, [x1, #8]
Lstore:
    stp     x9, x10, [x20], #16
    b       Llex_next
Lnumber:
    ldrb    w0, [x19]
    sub     w0, w0, #'0'
    cmp     w0, #10
    b.hs    Lstore
    madd    x10, x10, x11, x0
    add     x19, x19, #1
    b       Lnumber
Lchar:
    ldrb    w10, [x19]
    add     x19, x19, #2
    b       Lstore
Lstring:
    mov     x10, x19
Lstring_char:
    ldrb    w0, [x19], #1
    cmp     w0, #'"'
    b.ne    Lstring_char
    strb    wzr, [x19, #-1]     // the string ends here
    b       Lstore
Lname:
    mov     x10, x0
Lname_char:
    ldrb    w0, [x19]
    bl      Lidchar
    b.hs    Lname_end
    madd    x10, x10, x12, x0
    add     x19, x19, #1
    b       Lname_char
Lname_end:
    mul     x1, x10, x12        // the symbol: slot (h * 0x100000001b3) >> 40
    lsr     x1, x1, #40
    add     x10, x24, x1, lsl #4
    mov     x9, #3
    cmp     sp, x26             // at the top level: this is its position
    b.ne    Lstore
    str     x20, [x10, #8]
    b       Lstore
Llex_end:
    ldr     x30, [sp], #16
    ret
// Lidchar: flag lo if w0 can be part of a name: 0-9 : and > to z (which
// includes A-Z and _).
Lidchar:
    sub     w1, w0, #'0'
    cmp     w1, #11
    b.lo    Lret
    sub     w1, w0, #'>'
    cmp     w1, #61
Lret:
    ret

// ---------------------------------------------------------------- skipping

// Lskipgroup: skip to the next { and past its matching }.
Lskipgroup:
    ldr     x1, [x19], #16
    cmp     x1, #'{'
    b.ne    Lskipgroup
    ldur    x19, [x19, #-8]
    add     x19, x19, #16
    ret
// Lelse: flag eq if the token is else.
Lelse:
    ldr     x1, [x19, #8]
    ldr     x2, [x21, #152]     // else
    cmp     x1, x2
    ret

// ---------------------------------------------------------------- expressions

// Lunary: x0 = the value of a number, string, ( e ), name or call. A
// leading = is skipped: it is the second = of ==. Lexpr also skips the
// token after the expression, ) , or ;, and leaves its kind in x1.
Lunary:
    ldp     x1, x0, [x19], #16
    cmp     x1, #1              // a number or a string
    b.eq    Lret
    cmp     x1, #'='
    b.eq    Lunary
    ldr     x2, [x19]
    cmp     x1, #'('            // ( e )
    b.eq    Lexpr
    cmp     x2, #'('            // NAME ( ... )
    b.eq    Lcall
    ldr     x0, [x0]            // NAME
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
    ldr     x1, [x19], #16
    ldr     x30, [sp], #16
    ret

// ---------------------------------------------------------------- calls

// Lcall: x0 = the result of calling function x0; the token is '('.
Lcall:
    stp     x29, x30, [sp, #-16]!
    str     x0, [sp, #-16]!
    mov     x29, sp
    ldr     x1, [x19, #16]!     // ( )
    cmp     x1, #')'
    b.ne    Lcall_arg
    add     x19, x19, #16
    b       Lcall_args
Lcall_arg:
    bl      Lexpr               // the arguments, up to and with )
    str     x0, [sp, #-16]!
    cmp     x1, #','
    b.eq    Lcall_arg
Lcall_args:
    str     x19, [x29, #8]
    ldr     x0, [x29]           // the function's position, relative to
    ldr     x9, [x0, #8]        // the first token
    sub     x9, x9, x21
    cmp     x9, #112            // tokens 1 to 6: a built in function
    b.lo    Lbuiltin
    bl      Lswap               // the parameters get the arguments
    mov     sp, x10
    bl      Lblock
Lreturned:                          // x0: the result
    bl      Lswap               // restore the parameters and locals
    b       Lcall_ret
// The built in functions ld, st, ldb, stb, S, sys (x9 = 16 to 96).
Lbuiltin:
    ldur    x1, [x29, #-16]
    ldur    x2, [x29, #-32]
    adr     x3, Lbuiltins - 8
    add     x3, x3, x9, lsr #1
    br      x3
Lbuiltins:
    ldr     x0, [x1]            // ld
    b       Lcall_ret
    str     x2, [x1]            // st
    b       Lcall_ret
    ldrb    w0, [x1]            // ldb
    b       Lcall_ret
    strb    w2, [x1]            // stb
    b       Lcall_ret
    mov     x0, x1              // S
    b       Lcall_ret
    add     x16, x28, x1, lsl #2    // sys
    mov     x0, x2
    ldur    x1, [x29, #-48]
    ldur    x2, [x29, #-64]
    blr     x16
Lcall_ret:
    ldr     x19, [x29, #8]
    add     sp, x29, #32
    ldp     x29, x30, [x29, #16]
    ret
// Lswap: swap the values of the parameters and local variables (the
// names after long, up to the first statement, which starts with a name)
// of the running function with the stack slots from x29 - 16 down; then
// x19 is at the first statement and x10 below the last slot. Keeps x0.
Lswap:
    ldr     x1, [x29]
    ldr     x19, [x1, #8]       // the function's name token
    sub     x10, x29, #16
Lswap_next:
    add     x19, x19, #16
Lswap_token:
    ldp     x1, x2, [x19]
    cmp     x2, x15             // long NAME , ) or ;
    b.ne    Lswap_other
    ldr     x1, [x19, #24]
    ldr     x2, [x1]
    ldr     x3, [x10]
    str     x3, [x1]
    str     x2, [x10], #-16
    add     x19, x19, #32
    b       Lswap_next
Lswap_other:
    cmp     x1, #3              // ( ) { are skipped; a name is the
    b.ne    Lswap_next          // first statement
    ret

// ---------------------------------------------------------------- statements

// Lstmt: run the statement at x19. Its frame keeps the statement's first
// token, for while. Lblock: run the statements up to }, then skip it.
Lblock:
    str     x30, [sp, #-16]!
    b       Lstmt_block
Lstmt:
    stp     x30, x19, [sp, #-16]!
    ldp     x1, x2, [x19]
    cmp     x1, #'{'
    b.ne    Lstmt_if
    add     x19, x19, #16       // { statements }
Lstmt_block:
    ldr     x1, [x19]
    cmp     x1, #'}'
    b.eq    Lstmt_next
    bl      Lstmt
    b       Lstmt_block
Lstmt_if:
    ldr     x3, [x21, #136]     // if ( e ) { } [else { } | else if ...]
    cmp     x2, x3
    b.ne    Lstmt_while
    add     x19, x19, #16
    bl      Lunary
    cbz     x0, Lstmt_false
    bl      Lstmt
Lstmt_elses:
    bl      Lelse               // skip else { } and else if ( ) { }
    b.ne    Lstmt_ret
    bl      Lskipgroup
    b       Lstmt_elses
Lstmt_false:
    bl      Lskipgroup
    bl      Lelse
    b.ne    Lstmt_ret
    add     x19, x19, #16
    bl      Lstmt
    b       Lstmt_ret
Lstmt_while:
    ldr     x3, [x21, #168]     // while ( e ) { }
    cmp     x2, x3
    b.ne    Lstmt_return
Lstmt_loop:
    ldr     x19, [sp, #8]
    add     x19, x19, #16
    bl      Lunary
    cbz     x0, Lstmt_done
    bl      Lstmt
    b       Lstmt_loop
Lstmt_done:
    bl      Lskipgroup
    b       Lstmt_ret
Lstmt_return:
    ldr     x3, [x21, #184]     // return e ;  or  return ;  (which reads
    cmp     x2, x3              // the ; token as a variable: no matter)
    b.ne    Lstmt_assign
    add     x19, x19, #16
    bl      Lexpr
    b       Lreturned
Lstmt_assign:
    ldr     x1, [x19, #16]      // NAME = e ;  or  NAME ( ... ) ;
    cmp     x1, #'='
    b.ne    Lstmt_call
    add     x19, x19, #32
    bl      Lexpr
    ldr     x2, [sp, #8]        // the NAME token
    ldr     x2, [x2, #8]
    str     x0, [x2]
    b       Lstmt_ret
Lstmt_call:
    bl      Lexpr
    b       Lstmt_ret
Lstmt_next:
    add     x19, x19, #16       // }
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
    .word   '<'
    cmp     x1, x0
    cset    x0, lt
    ret
    .word   '='                     // ==
    cmp     x1, x0
    cset    x0, eq
    ret
    .word   0
// The first tokens: start, the built in functions, the keywords, argv,
// and ( ) to call start.
Snames:
    .asciz  "start ld st ldb stb S sys long if else while return argv ( )"
