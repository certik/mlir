# t.s -- the T kernel of seed0 (x86_64): interprets a T program (see
# stage1/T.md). The loader (stage0/<os>/loader.s) jumps to its first byte
# when FILE is not an image, with rdi = argc - 1, rsi = &argv[1] (argv[0]
# is FILE), rdx = the host function table and rcx = FILE (see
# stage0/README.md). It calls start(), with argv set to rsi, and exits with
# its result.
#
# The program is first split into tokens of 16 bytes: the kind (1 number
# or string, 3 name, else the character) and the value: the number, the
# address of the string, the symbol of the name, for { the address of the
# matching } token, and for other characters the token's own address. ==
# is two = tokens.
#
# A name is known only by a hash of its characters, which picks its
# symbol: a 16-byte slot (2^24 of them) holding the value (of a variable)
# and the position (of a function: its name token). The position of a name
# is set every time it appears at the top level, so it ends up at the
# function's definition. Variables use shallow binding: a call swaps the
# values of the parameter and local symbols with the arguments (and, for
# the locals, whatever is next on the stack), and swaps them back on return.
#
# Memory: the program at rcx (less than 1 MiB), the tokens from rcx + 1 MiB,
# the symbols from rcx + 160 MiB, all in the loader's 1 GiB.
#
# Registers: r12 the current token (the next character while splitting),
# r13 the end of the tokens, r14 the first token, r15 the symbols, rbx the
# host table, rbp the frame of the running function:
#     [rbp] the function, [rbp + 8] the token after the call,
#     [rbp + 16] the outer rbp, [rbp + 24] the return address,
#     [rbp - 8 * (i + 1)] argument i, then the local variables.
.intel_syntax noprefix
Ltint:
    mov     rbx, rdx            # the host table
    lea     r13, [rcx + 0x100000]   # the tokens: FILE + 1 MiB
    mov     r14, r13
    lea     r15, [rcx + 0xa000000]  # the symbols: FILE + 160 MiB
    push    rcx                 # save FILE
    push    rsi                 # save argv
    lea     r12, [rip + Snames] # the first tokens
    call    Llex
    pop     rsi
    mov     rax, [r14 + 200]    # argv
    mov     [rax], rsi
    pop     r12                 # the program
    call    Llex
    lea     r12, [r14 + 208]    # exit(start ( ))
    mov     rax, [r14 + 8]
    call    Lcall
    mov     rdi, rax
    jmp     rbx

# ---------------------------------------------------------------- tokens

# Llex: split the text at r12 (up to a 0 byte) into tokens at r13. The
# stack holds the open { tokens; rbp is rsp at the top level.
Llex:
    mov     rbp, rsp
Llex_next:
    movzx   eax, byte ptr [r12]
    test    eax, eax
    jz      Llex_end
    inc     r12
    cmp     eax, ' '            # white space
    jbe     Llex_next
    cmp     eax, '/'            # a // comment, up to the new line
    jne     Ltoken
    cmp     byte ptr [r12], '/'
    jne     Ltoken
Lcomment:
    movzx   eax, byte ptr [r12]
    inc     r12
    cmp     eax, 10
    jne     Lcomment
    jmp     Llex_next
Ltoken:
    mov     r9d, 1              # a number
    lea     r10d, [rax - '0']
    cmp     r10d, 10
    jb      Lnumber
    cmp     eax, 39             # 'c'
    je      Lchar
    cmp     eax, '"'
    je      Lstring
    call    Lidchar
    jb      Lname
    mov     r9, rax             # another character
    mov     r10, r13
    cmp     eax, '{'
    jne     Ltoken_close
    push    r13
    jmp     Lstore
Ltoken_close:
    cmp     eax, '}'            # the { token gets this token's address
    jne     Lstore
    pop     rdx
    mov     [rdx + 8], r13
Lstore:
    mov     [r13], r9
    mov     [r13 + 8], r10
    add     r13, 16
    jmp     Llex_next
Lnumber:
    movzx   eax, byte ptr [r12]
    sub     eax, '0'
    cmp     eax, 10
    jae     Lstore
    imul    r10, r10, 10
    add     r10, rax
    inc     r12
    jmp     Lnumber
Lchar:
    movzx   r10d, byte ptr [r12]
    add     r12, 2
    jmp     Lstore
Lstring:
    mov     r10, r12
Lstring_char:
    movzx   eax, byte ptr [r12]
    inc     r12
    cmp     eax, '"'
    jne     Lstring_char
    mov     byte ptr [r12 - 1], 0   # the string ends here
    jmp     Lstore
Lname:
    mov     r10, rax
    mov     r8, 0x100000001b3   # the hash: h = h * 0x100000001b3 + c
Lname_char:
    movzx   eax, byte ptr [r12]
    call    Lidchar
    jae     Lname_end
    imul    r10, r8
    add     r10, rax
    inc     r12
    jmp     Lname_char
Lname_end:
    imul    r10, r8             # the symbol: slot (h * 0x100000001b3) >> 40
    shr     r10, 40
    shl     r10, 4
    add     r10, r15
    mov     r9d, 3
    cmp     rsp, rbp            # at the top level: this is its position
    jne     Lstore
    mov     [r10 + 8], r13
    jmp     Lstore
Llex_end:
    ret
# Lidchar: CF=1 (below) if eax can be part of a name: 0-9 : and > to z.
Lidchar:
    lea     edx, [rax - '0']
    cmp     edx, 11
    jb      Lret
    lea     edx, [rax - '>']
    cmp     edx, 61
Lret:
    ret

# ---------------------------------------------------------------- skipping

# Lskipgroup: skip to the next { and past its matching }.
Lskipgroup:
    mov     rdx, [r12]
    add     r12, 16
    cmp     rdx, '{'
    jne     Lskipgroup
    mov     r12, [r12 - 8]
    add     r12, 16
    ret
# Lelse: ZF=1 if the token is else.
Lelse:
    mov     rdx, [r12 + 8]
    cmp     rdx, [r14 + 152]    # else
    ret

# ---------------------------------------------------------------- expressions

# Lunary: rax = the value of a number, string, ( e ), name or call. A
# leading = is skipped: it is the second = of ==. Lexpr also skips the
# token after the expression, ) , or ;, and leaves its kind in rcx.
Lunary:
    mov     rdx, [r12]
    mov     rax, [r12 + 8]
    add     r12, 16
    cmp     rdx, 1              # a number or a string
    je      Lret
    cmp     rdx, '='
    je      Lunary
    cmp     rdx, '('            # ( e )
    je      Lexpr
    cmp     qword ptr [r12], '(' # NAME ( ... )
    je      Lcall
    mov     rax, [rax]          # NAME
    ret
# Lexpr: rax = the value of u, or of u OP u; returns delimiter kind in rcx.
Lexpr:
    call    Lunary
    mov     rcx, [r12]
    cmp     rcx, '+'
    je      Lexpr_bin
    cmp     rcx, '-'
    je      Lexpr_bin
    cmp     rcx, '*'
    je      Lexpr_bin
    cmp     rcx, '/'
    je      Lexpr_bin
    cmp     rcx, '&'
    je      Lexpr_bin
    cmp     rcx, '|'
    je      Lexpr_bin
    cmp     rcx, '<'
    je      Lexpr_bin
    cmp     rcx, '='
    jne     Lexpr_ret
Lexpr_bin:
    add     r12, 16
    push    rax
    push    rcx
    call    Lunary
    pop     rcx
    pop     rdx
    cmp     rcx, '+'
    je      Lop_add
    cmp     rcx, '-'
    je      Lop_sub
    cmp     rcx, '*'
    je      Lop_mul
    cmp     rcx, '/'
    je      Lop_div
    cmp     rcx, '&'
    je      Lop_and
    cmp     rcx, '|'
    je      Lop_or
    cmp     rcx, '<'
    je      Lop_lt
    cmp     rdx, rax            # ==
    sete    al
    movzx   eax, al
    jmp     Lexpr_ret
Lop_add:
    add     rax, rdx
    jmp     Lexpr_ret
Lop_sub:
    sub     rdx, rax
    mov     rax, rdx
    jmp     Lexpr_ret
Lop_mul:
    imul    rax, rdx
    jmp     Lexpr_ret
Lop_div:
    mov     rcx, rax
    mov     rax, rdx
    cqo
    idiv    rcx
    jmp     Lexpr_ret
Lop_and:
    and     rax, rdx
    jmp     Lexpr_ret
Lop_or:
    or      rax, rdx
    jmp     Lexpr_ret
Lop_lt:
    cmp     rdx, rax
    setl    al
    movzx   eax, al
Lexpr_ret:
    mov     rcx, [r12]
    add     r12, 16
    ret

# ---------------------------------------------------------------- calls

# Lcall: rax = the result of calling function rax; the token is '('.
Lcall:
    push    rbp
    sub     rsp, 16
    mov     [rsp], rax
    mov     rbp, rsp
    add     r12, 16
    cmp     qword ptr [r12], ')' # ( )
    jne     Lcall_arg
    add     r12, 16
    jmp     Lcall_args
Lcall_arg:
    call    Lexpr               # the arguments, up to and with )
    push    rax
    cmp     rcx, ','
    je      Lcall_arg
Lcall_args:
    mov     [rbp + 8], r12
    mov     rax, [rbp]          # the function's position, relative to
    mov     r9, [rax + 8]       # the first token
    sub     r9, r14
    cmp     r9, 112             # tokens 1 to 6: a built in function
    jb      Lbuiltin
    call    Lswap               # the parameters get the arguments
    mov     rsp, r10
    call    Lblock
Lreturned:                      # rax: the result
    call    Lswap               # restore the parameters and locals
    jmp     Lcall_ret
# The built in functions ld, st, ldb, stb, S, sys (r9 = 16 to 96).
Lbuiltin:
    mov     rdi, [rbp - 8]
    mov     rsi, [rbp - 16]
    cmp     r9, 16
    je      Lbi_ld
    cmp     r9, 32
    je      Lbi_st
    cmp     r9, 48
    je      Lbi_ldb
    cmp     r9, 64
    je      Lbi_stb
    cmp     r9, 80
    je      Lbi_S
    mov     rcx, rdi            # sys
    mov     rdi, rsi
    mov     rsi, [rbp - 24]
    mov     rdx, [rbp - 32]
    lea     rcx, [rbx + rcx * 2]
    call    rcx
    jmp     Lcall_ret
Lbi_ld:
    mov     rax, [rdi]
    jmp     Lcall_ret
Lbi_st:
    mov     [rdi], rsi
    jmp     Lcall_ret
Lbi_ldb:
    movzx   eax, byte ptr [rdi]
    jmp     Lcall_ret
Lbi_stb:
    mov     [rdi], sil
    jmp     Lcall_ret
Lbi_S:
    mov     rax, rdi
Lcall_ret:
    mov     r12, [rbp + 8]
    lea     rsp, [rbp + 16]
    pop     rbp
    ret
# Lswap: swap the values of the parameters and local variables (the
# names after long, up to the first statement, which starts with a name)
# of the running function with the stack slots from rbp - 8 down; then
# r12 is at the first statement and r10 below the last slot. Keeps rax.
Lswap:
    pop     r11                 # keep return address out of local slots
    mov     rdx, [rbp]
    mov     r12, [rdx + 8]      # the function's name token
    lea     r10, [rbp - 8]
    mov     r8, [r14 + 120]     # long
Lswap_next:
    add     r12, 16
    mov     rdx, [r12]
    mov     rcx, [r12 + 8]
    cmp     rcx, r8             # long NAME , ) or ;
    jne     Lswap_other
    mov     rdx, [r12 + 24]
    mov     rcx, [rdx]
    mov     r9, [r10]
    mov     [rdx], r9
    mov     [r10], rcx
    sub     r10, 8
    add     r12, 32
    jmp     Lswap_next
Lswap_other:
    cmp     rdx, 3              # ( ) { are skipped; a name is the
    jne     Lswap_next          # first statement
    jmp     r11

# ---------------------------------------------------------------- statements

# Lstmt: run the statement at r12. Its frame keeps the statement's first
# token, for while. Lblock: run the statements up to }, then skip it.
Lblock:
    push    r12
    jmp     Lstmt_block
Lstmt:
    push    r12
    mov     rdx, [r12]
    mov     rcx, [r12 + 8]
    cmp     rdx, '{'
    jne     Lstmt_if
    add     r12, 16             # { statements }
Lstmt_block:
    cmp     qword ptr [r12], '}'
    je      Lstmt_next
    call    Lstmt
    jmp     Lstmt_block
Lstmt_if:
    cmp     rcx, [r14 + 136]    # if ( e ) { } [else { } | else if ...]
    jne     Lstmt_while
    add     r12, 16
    call    Lunary
    test    rax, rax
    jz      Lstmt_false
    call    Lstmt
Lstmt_elses:
    call    Lelse               # skip else { } and else if ( ) { }
    jne     Lstmt_ret
    call    Lskipgroup
    jmp     Lstmt_elses
Lstmt_false:
    call    Lskipgroup
    call    Lelse
    jne     Lstmt_ret
    add     r12, 16
    call    Lstmt
    jmp     Lstmt_ret
Lstmt_while:
    cmp     rcx, [r14 + 168]    # while ( e ) { }
    jne     Lstmt_return
Lstmt_loop:
    mov     r12, [rsp]
    add     r12, 16
    call    Lunary
    test    rax, rax
    jz      Lstmt_done
    call    Lstmt
    jmp     Lstmt_loop
Lstmt_done:
    call    Lskipgroup
    jmp     Lstmt_ret
Lstmt_return:
    cmp     rcx, [r14 + 184]    # return e ;  or  return ;
    jne     Lstmt_assign
    add     r12, 16
    call    Lexpr
    jmp     Lreturned
Lstmt_assign:
    cmp     qword ptr [r12 + 16], '=' # NAME = e ;  or  NAME ( ... ) ;
    jne     Lstmt_call
    add     r12, 32
    call    Lexpr
    mov     rdx, [rsp]          # the NAME token
    mov     rdx, [rdx + 8]
    mov     [rdx], rax
    jmp     Lstmt_ret
Lstmt_call:
    call    Lexpr
    jmp     Lstmt_ret
Lstmt_next:
    add     r12, 16             # }
Lstmt_ret:
    pop     rdx
    ret

# ---------------------------------------------------------------- data

# The first tokens: start, the built in functions, the keywords, argv,
# and ( ) to call start.
Snames:
    .asciz  "start ld st ldb stb S sys long if else while return argv ( )"
