// seed0 -- the only hand-written code of the bootstrap: a Mach-O binary that
// runs an image or interprets a T program.
//
//   seed0 FILE [ARGS...]
//
// Reads FILE into freshly mmap'ed anonymous memory. If FILE starts with a
// `b` instruction (its byte 3 is 0x14), it is a flat, position independent
// aarch64 image: seed0 makes the memory read+execute and jumps to its first
// byte with
//     x0 = argc - 1,  x1 = &argv[1]   (so FILE sees itself as argv[0];
//                                      the list ends with a 0 pointer)
//     x2 = the host function table
// Otherwise FILE is a T program (see stage1/T.md), and seed0 interprets it:
// it calls start(argc - 1, &argv[1]) and exits with its result. Programs
// never return; they end by calling host function 0, exit.
//
// The host functions are everything that depends on the operating system;
// all code after seed0 reaches the system only through them. Function n is
// called with `blr` to x2 + 4 * n, arguments in x0, x1, x2, result in x0
// (negative on error). They change only x0-x5, x16, x30 and the flags.
//   0 exit(code)
//   1 read(fd, buf, n)
//   2 write(fd, buf, n)
//   3 open(path, mode)     mode 0: read, 1: write (create, truncate, 0644)
//   4 close(fd)
//   5 alloc(n)             n zero bytes of read+write memory, or 0
//
// macOS BSD system calls (svc #0x80, number in x16, carry flag set on
// error, x0 = errno): 1 exit, 3 read, 4 write, 5 open, 6 close,
// 74 mprotect, 197 mmap. On any error seed0 exits with status 111.
//
// dyld calls this entry point like main(argc, argv, ...).
_main:
    cmp     x0, #2              // need at least FILE
    b.lt    Lfail
    mov     x19, x0             // x19 = argc
    mov     x20, x1             // x20 = argv
    ldr     x0, [x20, #8]       // open(argv[1], O_RDONLY)
    mov     x1, #0
    mov     x16, #5
    svc     #0x80
    b.cs    Lfail
    mov     x21, x0             // x21 = fd
    mov     x0, #0x40000000     // x22 = mmap(1 GiB)
    bl      Lalloc
    cbz     x0, Lfail
    mov     x22, x0             // x22 = the start of FILE
    mov     x23, x0             // x23 = end of data read so far
Lread:
    mov     x0, x21             // n = read(fd, x23, 1 MiB)
    mov     x1, x23
    mov     x2, #0x100000
    mov     x16, #3
    svc     #0x80
    b.cs    Lfail
    cbz     x0, Lloaded         // n == 0: end of file
    add     x23, x23, x0
    b       Lread
Lloaded:
    adr     x28, Lhost          // x28 = the host function table
    ldrb    w0, [x22, #3]       // an image starts with a b instruction
    cmp     w0, #0x14
    b.ne    Ltint
    mov     x0, x22             // mprotect(base, size, PROT_READ|PROT_EXEC)
    sub     x1, x23, x22
    mov     x2, #5
    mov     x16, #74
    svc     #0x80
    b.cs    Lfail
    mov     x9, x22             // make the instruction cache see the image
Lflush:
    dc      cvau, x9
    ic      ivau, x9
    add     x9, x9, #64
    cmp     x9, x23
    b.lo    Lflush
    dsb     ish
    isb
    sub     x0, x19, #1         // argc - 1
    add     x1, x20, #8         // &argv[1]
    mov     x2, x28             // the host function table
    br      x22                 // run the image
Lfail:
    mov     x0, #111            // exit(111): falls into the table
Lhost:
    b       Lexit
    b       Lread_fd
    b       Lwrite_fd
    b       Lopen
    b       Lclose
    b       Lalloc
Lexit:
    mov     x16, #1
    svc     #0x80
Lread_fd:
    mov     x16, #3
    b       Lsyscall
Lwrite_fd:
    mov     x16, #4
    b       Lsyscall
Lclose:
    mov     x16, #6
    b       Lsyscall
Lopen:
    mov     x16, #5
    cbz     x1, Lsyscall        // mode 0: O_RDONLY (x1 = 0)
    mov     x1, #0x601          // O_WRONLY|O_CREAT|O_TRUNC
    mov     x2, #420            // 0644
Lsyscall:
    svc     #0x80
    b.cc    Lok
    neg     x0, x0              // error: -errno
Lok:
    ret
Lalloc:
    mov     x1, x0
    mov     x0, #0
    mov     x2, #3
    mov     x3, #0x1002
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #197
    svc     #0x80
    b.cc    Lok
    mov     x0, #0
    ret

// ================================================================ the T interpreter
//
// The program is first split into tokens of 16 bytes: the kind (0 end,
// 1 number, 2 string, 3 name, else the character) and the value: the
// number, the address of the string, the symbol of the name, and for ( and
// { the address of the matching ) or } token. == is two = tokens.
//
// A name is known by a 64-bit hash of its characters, which picks its
// symbol: a 32-byte slot of a table, holding the hash, the value (of a
// variable) and the position (of a function: the address of its ( token;
// 1 to 5 for the built in functions ld, st, ldb, stb, sys). Variables use
// shallow binding: a call saves the values of the parameter and local
// symbols, sets them and restores them on return.
//
// The first tokens are the names start ld st ldb stb sys long if else
// while return, so that a keyword is recognized by comparing the symbol of
// a name with the value of token k: [x21 + 16 * k + 8].
//
// Registers: x19 the current token (the next character while splitting),
// x20 the end of the tokens, x21 the first token, x24 the symbols, x27 the
// sp of the running function's body (where `return` goes back to), x28 the
// host table, x29 the frame of the running function:
//     [x29] the token after the call, [x29 + 16] the function,
//     [x29 + 24] the outer x27, [x29 + 32] the outer x29 and x30,
//     [x29 - 16 * (i + 1)] argument i, then the saved values of the locals.
Ltint:
    stp     x19, x20, [sp, #-16]!   // argc and argv, for start()
    mov     x0, #0x10000000     // x20 = x21 = alloc(256 MiB) for the tokens
    bl      Lalloc
    mov     x20, x0
    mov     x21, x0
    mov     x0, #0x400000       // x24 = alloc(4 MiB) for the symbols
    bl      Lalloc
    mov     x24, x0
    mov     x11, #10
    mov     x12, #0x1b3         // the hash: h = h * 0x100000001b3 + c
    movk    x12, #0x100, lsl #32
    adr     x19, Snames         // the first tokens
    bl      Llex
    mov     x19, x22            // the program
    bl      Llex
    mov     x1, #1              // the built in functions: positions 1 to 5
Lbuiltin_init:
    add     x2, x21, x1, lsl #4
    ldr     x2, [x2, #8]
    str     x1, [x2, #16]
    add     x1, x1, #1
    cmp     x1, #6
    b.lo    Lbuiltin_init
    ldp     x0, x1, [sp]        // exit(start(argc - 1, argv + 1)): the call
    sub     x0, x0, #1          // reads the tokens ( argc argv ) placed
    add     x1, x1, #8          // after the end of the program
    add     x19, x20, #16
    mov     x2, #'('
    mov     x3, #1
    mov     x4, #')'
    stp     x2, xzr, [x19]
    stp     x3, x0, [x19, #16]
    stp     x3, x1, [x19, #32]
    stp     x4, xzr, [x19, #48]
    ldr     x0, [x21, #8]       // start
    bl      Lcall
    b       Lexit

// ---------------------------------------------------------------- tokens

// Llex: split the text at x19 (up to a 0 byte) into tokens at x20. The
// stack holds the open ( and { tokens; x26 is sp at the top level and x25
// the last ( token at the top level, so that the { of a function body can
// give the function its position.
Llex:
    str     x30, [sp, #-16]!
    mov     x26, sp
Llex_next:
    ldrb    w0, [x19]
    cbz     w0, Llex_end
    add     x19, x19, #1
    cmp     w0, #' '            // white space
    b.ls    Llex_next
    cmp     w0, #'#'            // # and // comments
    b.eq    Lcomment
    cmp     w0, #'/'
    b.ne    Ltoken
    ldrb    w1, [x19]
    cmp     w1, #'/'
    b.ne    Ltoken
Lcomment:
    ldrb    w0, [x19]
    cbz     w0, Llex_next
    add     x19, x19, #1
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
    mov     x9, x0              // punctuation: the character
    mov     x10, #0
    mov     x1, sp
    cmp     w0, #'('
    b.ne    Ltoken_brace
    cmp     x1, x26             // a ( at the top level: remember it
    csel    x25, x20, x25, eq
    b       Lopen_tok
Ltoken_brace:
    cmp     w0, #'{'
    b.ne    Ltoken_close
    cmp     x1, x26             // a { at the top level: a function body;
    b.ne    Lopen_tok           // the function's name is before the last (
    ldur    x1, [x25, #-8]
    str     x25, [x1, #16]
Lopen_tok:
    str     x20, [sp, #-16]!
    b       Lstore
Ltoken_close:
    cmp     w0, #')'
    b.eq    Lclose_tok
    cmp     w0, #'}'
    b.ne    Lstore
Lclose_tok:
    ldr     x1, [sp], #16       // the opening token gets this token's address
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
    mov     x9, #2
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
    mul     x1, x10, x12        // the symbol: slot (h * K) >> 48, or the
    lsr     x1, x1, #48         // next slot that is free or has the same
    add     x1, x24, x1, lsl #5 // hash
Lname_find:
    ldr     x2, [x1]
    cbz     x2, Lname_new
    cmp     x2, x10
    b.eq    Lname_found
    add     x1, x1, #32
    b       Lname_find
Lname_new:
    str     x10, [x1]
Lname_found:
    mov     x10, x1
    mov     x9, #3
    b       Lstore
Llex_end:
    mov     sp, x26
    ldr     x30, [sp], #16
    ret
// Lidchar: flag lo if w0 is a letter, a digit or _.
Lidchar:
    sub     w1, w0, #'0'
    cmp     w1, #10
    b.lo    Lret
    orr     w1, w0, #32
    sub     w1, w1, #'a'
    cmp     w0, #'_'
    csel    w1, wzr, w1, eq
    cmp     w1, #26
Lret:
    ret

// ---------------------------------------------------------------- skipping

// Lskipgroup: skip ( ... ) or { ... }.
Lskipgroup:
    ldr     x19, [x19, #8]
    add     x19, x19, #16
    ret
// Lskip: skip a statement.
Lskip:
    ldp     x1, x2, [x19]
    cmp     x1, #'{'
    b.eq    Lskipgroup
    ldr     x3, [x21, #120]     // if
    cmp     x2, x3
    ldr     x3, [x21, #152]     // while
    ccmp    x2, x3, #4, ne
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
    ldr     x1, [x19, #8]
    ldr     x2, [x21, #136]     // else
    cmp     x1, x2
    ret

// ---------------------------------------------------------------- expressions

// Lunary: x0 = the value of a number, string, ( e ), (long) u, name or call.
Lunary:
    str     x30, [sp, #-16]!
    ldp     x1, x0, [x19], #16
    cmp     x1, #2              // a number or a string
    b.ls    Lunary_ret
    cmp     x1, #'('
    b.ne    Lunary_name
    ldr     x1, [x19, #8]
    ldr     x2, [x21, #104]     // (long)
    cmp     x1, x2
    b.ne    Lunary_paren
    add     x19, x19, #32
    ldr     x30, [sp], #16
    b       Lunary
Lunary_paren:
    bl      Lexpr
    add     x19, x19, #16       // )
    b       Lunary_ret
Lunary_name:
    ldr     x1, [x19]
    cmp     x1, #'('
    b.ne    Lunary_var
    bl      Lcall
    b       Lunary_ret
Lunary_var:
    ldr     x0, [x0, #8]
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
    cmp     x1, #'='            // == is two tokens
    cset    x3, eq
    add     x19, x19, x3, lsl #4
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
    ldr     x9, [x0, #16]       // the position
    sub     x1, x9, #1
    cmp     x1, #5
    b.lo    Lbuiltin
    bl      Lswap               // the parameters get the arguments
    add     sp, x10, #16
Lcall_local:
    bl      Llong               // long NAME ; : save its value, set 0
    b.ne    Lcall_body
    ldr     x5, [x4, #8]
    str     x5, [sp, #-16]!
    str     xzr, [x4, #8]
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
    ldr     x9, [x1, #16]
    bl      Lswap               // restore the parameters
Lcall_unlocal:
    bl      Llong               // and the locals
    b.ne    Lcall_ret
    ldr     x5, [x10], #-16
    str     x5, [x4, #8]
    b       Lcall_unlocal
Lcall_ret:
    mov     sp, x29
    ldr     x19, [sp]
    ldr     x27, [sp, #24]
    ldp     x29, x30, [sp, #32]
    add     sp, sp, #48
    ret
// The built in functions ld, st, ldb, stb, sys (x9 = 1 to 5).
Lbuiltin:
    ldur    x1, [x29, #-16]
    ldur    x2, [x29, #-32]
    cmp     x9, #2
    b.hs    Lbuiltin_st
    ldr     x0, [x1]
    b       Lcall_ret
Lbuiltin_st:
    b.ne    Lbuiltin_ldb
    str     x2, [x1]
    mov     x0, x2
    b       Lcall_ret
Lbuiltin_ldb:
    cmp     x9, #4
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
// Lswap: swap the values of the parameters of the function whose ( token
// is at x9 with the arguments; then x19 is after its { and x10 is the slot
// after the arguments. Keeps x0.
Lswap:
    sub     x10, x29, #16
    add     x19, x9, #16
Lswap_param:
    ldr     x1, [x19]
    cmp     x1, #')'
    b.eq    Lswap_end
    ldr     x1, [x19, #24]
    ldr     x2, [x1, #8]
    ldr     x3, [x10]
    str     x3, [x1, #8]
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
    ldr     x5, [x19, #8]
    ldr     x4, [x21, #104]     // long
    cmp     x5, x4
    b.ne    Lret
    ldr     x4, [x19, #24]
    add     x19, x19, #48
    cmp     x4, x4
    ret

// ---------------------------------------------------------------- statements

Lstmt:
    str     x30, [sp, #-16]!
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
    ldr     x3, [x21, #120]     // if u s [else s]
    cmp     x2, x3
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
    ldr     x3, [x21, #152]     // while u s
    cmp     x2, x3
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
    ldr     x3, [x21, #168]     // return [e] ;
    cmp     x2, x3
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
    ldr     x1, [x19, #16]!     // NAME = e ;  or  NAME ( ... ) ;
    cmp     x1, #'='
    b.ne    Lstmt_call
    add     x19, x19, #16
    str     x2, [sp, #-16]!
    bl      Lexpr
    ldr     x2, [sp], #16
    str     x0, [x2, #8]
    b       Lstmt_next
Lstmt_call:
    mov     x0, x2
    bl      Lcall
Lstmt_next:
    add     x19, x19, #16       // ; or }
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
// The first tokens: start, the built in functions and the keywords.
Snames:
    .asciz  "start ld st ldb stb sys long if else while return"
