// vm2x64.c -- translates a bootstrap VM program (see VM.md) to an x86_64
// image that seed0 runs. Written in T (see T.md).
//
// seed0 stage1/t.fs stage1/vm2x64.c < PROGRAM.vm > PROGRAM
// seed0 PROGRAM ...
//
// Every VM operation becomes a fixed sequence of instructions. The machine
// registers: a is rax, sp is rsp, bp is rbp; r14 holds the host function
// table (function n at r14 + 8 * n) and r15 the data. The VM's labels are
// resolved at the end: every branch/call/rip-relative reference to a label
// is recorded and patched once all labels are known.
//
// The data (the strings and the global variables: everything that is not an
// operation) cannot stay in the code, which is not writable. It is collected
// and placed after the code; at start up, the code at label 0 copies it to
// newly allocated memory at r15, and `IMM @N` of a data label N becomes
// r15 + (the offset of N in the data). A data label must be defined before
// its first use, which is what cc_s and cc0 do.
#include "t.h"

void emit ( long b ) ;
long hexdigit ( long c ) ;
void w ( long s ) ;
void fix ( long n ) ;
void fail ( long msg ) ;
void quad ( long n ) ;
void put4 ( long a , long v ) ;
void patch ( ) ;
void skip ( ) ;
long number ( ) ;
void operand ( ) ;
long opcode ( ) ;
void db ( long b ) ;
void datalabels ( ) ;
void codelabels ( ) ;
void op ( long k ) ;
void token ( ) ;

long src ; // the input
long pp ; // the position in the input
long code ; // the image
long clen ;
long data ; // the data
long dlen ;
long dlab ; // dlab[N]: 1 + the data offset of label N, or 0
long lab ; // lab[N]: 1 + the offset of code label N in the image
long fixes ; // the rel32 fixups to patch: offset, label
long nfix ;
long pend ; // the labels defined since the last operation or data
long npend ;
long arg ; // the operand of an operation
long isl ; // 1: the operand is a label
long tmp ; // 8 bytes

// A byte of the image.
void emit ( long b ) {
    stb ( code + clen , b ) ;
    clen = clen + 1 ;
 }

long hexdigit ( long c ) {
    if ( c < 97 ) { return c - 48 ; }
    return c - 87 ;
 }

// Bytes given in hex.
void w ( long s ) {
    while ( ldb ( s ) ) {
        emit ( ( 16 * hexdigit ( ldb ( s ) ) ) + hexdigit ( ldb ( s + 1 ) ) ) ;
        s = s + 2 ;
     }
 }

// The 4-byte rel32 just written refers to code label n.
void fix ( long n ) {
    long f ;
    f = fixes + ( 16 * nfix ) ;
    st ( f , clen - 4 ) ;
    st ( f + 8 , n ) ;
    nfix = nfix + 1 ;
 }

void fail ( long msg ) {
    long n ;
    n = 0 ;
    while ( ldb ( msg + n ) ) { n = n + 1 ; }
    sys ( 2 , 2 , S ( "vm2x64: " ) , 8 ) ;
    sys ( 2 , 2 , msg , n ) ;
    sys ( 0 , 1 , 0 , 0 ) ;
 }

// The 8 bytes of n.
void quad ( long n ) {
    long i ;
    st ( tmp , n ) ;
    i = 0 ;
    while ( i < 8 ) {
        emit ( ldb ( tmp + i ) ) ;
        i = i + 1 ;
     }
 }

void put4 ( long a , long v ) {
    long i ;
    st ( tmp , v ) ;
    i = 0 ;
    while ( i < 4 ) {
        stb ( a + i , ldb ( tmp + i ) ) ;
        i = i + 1 ;
     }
 }

// Patch all rel32 references: target - (at + 4).
void patch ( ) {
    long i ;
    long f ;
    long at ;
    long d ;
    i = 0 ;
    while ( i < nfix ) {
        f = fixes + ( 16 * i ) ;
        at = ld ( f ) ;
        d = ld ( lab + ( 8 * ld ( f + 8 ) ) ) ;
        if ( d == 0 ) { fail ( S ( "undefined label" ) ) ; }
        put4 ( code + at , ( d - 1 ) - ( at + 4 ) ) ;
        i = i + 1 ;
     }
 }

// ---------------------------------------------------------------- input

// Skip white space and comments.
void skip ( ) {
    long c ;
    while ( 1 ) {
        c = ldb ( pp ) ;
        if ( c == '#' ) {
            while ( ( ( ldb ( pp ) == 10 ) == 0 ) & ( ( ldb ( pp ) == 0 ) == 0 ) ) { pp = pp + 1 ; }
         } else if ( ( c < 33 ) & ( ( c == 0 ) == 0 ) ) {
            pp = pp + 1 ;
         } else {
            return ;
         }
     }
 }

// A decimal number, optionally negative.
long number ( ) {
    long v ;
    long neg ;
    neg = 0 ;
    if ( ldb ( pp ) == '-' ) {
        neg = 1 ;
        pp = pp + 1 ;
     }
    if ( ( ldb ( pp ) < '0' ) | ( '9' < ldb ( pp ) ) ) { fail ( S ( "number expected" ) ) ; }
    v = 0 ;
    while ( ( ( ldb ( pp ) < '0' ) | ( '9' < ldb ( pp ) ) ) == 0 ) {
        v = ( ( v * 10 ) + ldb ( pp ) ) - '0' ;
        pp = pp + 1 ;
     }
    if ( neg ) { v = 0 - v ; }
    return v ;
 }

// The operand of an operation: a number, or @N (then isl = 1).
void operand ( ) {
    skip ( ) ;
    isl = 0 ;
    if ( ldb ( pp ) == '@' ) {
        isl = 1 ;
        pp = pp + 1 ;
     }
    arg = number ( ) ;
 }

// The operation name at pp: its number (its position in the list).
long opcode ( ) {
    long t ;
    long i ;
    long k ;
    t = S ( "LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH OR XOR AND EQ NE LT GT LE GE SHL SHR ADD SUB MUL DIV MOD SYS " ) ;
    k = 0 ;
    while ( ldb ( t ) ) {
        i = 0 ;
        while ( ( ldb ( t + i ) == ldb ( pp + i ) ) & ( ( ldb ( t + i ) == ' ' ) == 0 ) ) { i = i + 1 ; }
        if ( ( ldb ( t + i ) == ' ' ) & ( ldb ( pp + i ) < 33 ) ) {
            pp = pp + i ;
            return k ;
         }
        while ( ( ldb ( t ) == ' ' ) == 0 ) { t = t + 1 ; }
        t = t + 1 ;
        k = k + 1 ;
     }
    fail ( S ( "unknown operation" ) ) ;
    return 0 ;
 }

// ---------------------------------------------------------------- output

// A byte of data.
void db ( long b ) {
    stb ( data + dlen , b ) ;
    dlen = dlen + 1 ;
 }

// The pending labels are followed by data.
void datalabels ( ) {
    long i ;
    i = 0 ;
    while ( i < npend ) {
        st ( dlab + ( 8 * ld ( pend + ( 8 * i ) ) ) , dlen + 1 ) ;
        i = i + 1 ;
     }
    npend = 0 ;
 }

// The pending labels are followed by code.
void codelabels ( ) {
    long i ;
    i = 0 ;
    while ( i < npend ) {
        st ( lab + ( 8 * ld ( pend + ( 8 * i ) ) ) , clen + 1 ) ;
        i = i + 1 ;
     }
    npend = 0 ;
 }

// The code of operation k.
void op ( long k ) {
    long d ;
    if ( k == 0 ) { // LEA n
        operand ( ) ;
        w ( S ( "48b8" ) ) ; // movabs rax, arg
        quad ( arg ) ;
        w ( S ( "4801e8" ) ) ; // add rax, rbp
     } else if ( k == 1 ) { // IMM n, IMM @N
        operand ( ) ;
        if ( isl ) {
            d = ld ( dlab + ( 8 * arg ) ) ;
            if ( d ) {
                w ( S ( "48b8" ) ) ; // movabs rax, d - 1
                quad ( d - 1 ) ;
                w ( S ( "4c01f8" ) ) ; // add rax, r15
             } else {
                w ( S ( "488d0500000000" ) ) ; // lea rax, [rip + N]
                fix ( arg ) ;
             }
         } else {
            w ( S ( "48b8" ) ) ; // movabs rax, arg
            quad ( arg ) ;
         }
     } else if ( k == 2 ) { // JMP @N
        operand ( ) ;
        w ( S ( "e900000000" ) ) ; // jmp N
        fix ( arg ) ;
     } else if ( k == 3 ) { // JSR @N
        operand ( ) ;
        w ( S ( "e800000000" ) ) ; // call N
        fix ( arg ) ;
     } else if ( k == 4 ) { // BZ @N
        operand ( ) ;
        w ( S ( "4885c00f8400000000" ) ) ; // test rax, rax; jz N
        fix ( arg ) ;
     } else if ( k == 5 ) { // BNZ @N
        operand ( ) ;
        w ( S ( "4885c00f8500000000" ) ) ; // test rax, rax; jnz N
        fix ( arg ) ;
     } else if ( k == 6 ) { // ENT n
        operand ( ) ;
        w ( S ( "554889e548b9" ) ) ; // push rbp; mov rbp, rsp; movabs rcx, arg
        quad ( arg ) ;
        w ( S ( "4829cc" ) ) ; // sub rsp, rcx
     } else if ( k == 7 ) { // ADJ n
        operand ( ) ;
        w ( S ( "48b9" ) ) ; // movabs rcx, arg
        quad ( arg ) ;
        w ( S ( "4801cc" ) ) ; // add rsp, rcx
     } else if ( k == 8 ) { // LEV
        w ( S ( "4889ec5dc3" ) ) ; // mov rsp, rbp; pop rbp; ret
     } else if ( k == 9 ) { // LI
        w ( S ( "488b00" ) ) ; // mov rax, [rax]
     } else if ( k == 10 ) { // LC
        w ( S ( "480fbe00" ) ) ; // movsx rax, byte ptr [rax]
     } else if ( k == 11 ) { // SI
        w ( S ( "59488901" ) ) ; // pop rcx; mov [rcx], rax
     } else if ( k == 12 ) { // SC
        w ( S ( "598801480fbec0" ) ) ; // pop rcx; mov [rcx], al; movsx rax, al
     } else if ( k == 13 ) { // PSH
        w ( S ( "50" ) ) ; // push rax
     } else if ( k == 30 ) { // SYS n
        operand ( ) ;
        w ( S ( "5a5e5f4d8d5e" ) ) ; // pop rdx; pop rsi; pop rdi; lea r11, [r14 + 2*n]
        emit ( 2 * arg ) ;
        w ( S ( "41ffd3" ) ) ; // call r11
     } else if ( k == 14 ) { // OR
        w ( S ( "594809c8" ) ) ; // pop rcx; or rax, rcx
     } else if ( k == 15 ) { // XOR
        w ( S ( "594831c8" ) ) ; // pop rcx; xor rax, rcx
     } else if ( k == 16 ) { // AND
        w ( S ( "594821c8" ) ) ; // pop rcx; and rax, rcx
     } else if ( k < 23 ) { // EQ NE LT GT LE GE
        w ( S ( "594839c1" ) ) ; // pop rcx; cmp rcx, rax
        if ( k == 17 ) { w ( S ( "0f94c0" ) ) ; } // sete al
        else if ( k == 18 ) { w ( S ( "0f95c0" ) ) ; } // setne al
        else if ( k == 19 ) { w ( S ( "0f9cc0" ) ) ; } // setl al
        else if ( k == 20 ) { w ( S ( "0f9fc0" ) ) ; } // setg al
        else if ( k == 21 ) { w ( S ( "0f9ec0" ) ) ; } // setle al
        else { w ( S ( "0f9dc0" ) ) ; } // setge al
        w ( S ( "480fb6c0" ) ) ; // movzx rax, al
     } else if ( k == 23 ) { // SHL
        w ( S ( "4889c15848d3e0" ) ) ; // mov rcx, rax; pop rax; shl rax, cl
     } else if ( k == 24 ) { // SHR
        w ( S ( "4889c15848d3f8" ) ) ; // mov rcx, rax; pop rax; sar rax, cl
     } else if ( k == 25 ) { // ADD
        w ( S ( "594801c8" ) ) ; // pop rcx; add rax, rcx
     } else if ( k == 26 ) { // SUB
        w ( S ( "594829c14889c8" ) ) ; // pop rcx; sub rcx, rax; mov rax, rcx
     } else if ( k == 27 ) { // MUL
        w ( S ( "59480fafc1" ) ) ; // pop rcx; imul rax, rcx
     } else if ( k == 28 ) { // DIV
        w ( S ( "4889c158489948f7f9" ) ) ; // mov rcx, rax; pop rax; cqo; idiv rcx
     } else { // MOD
        w ( S ( "4889c158489948f7f94889d0" ) ) ; // mov rcx, rax; pop rax; cqo; idiv rcx; mov rax, rdx
     }
 }

// One token of the program.
void token ( ) {
    long c ;
    long i ;
    long n ;
    c = ldb ( pp ) ;
    if ( c == ':' ) { // :N
        pp = pp + 1 ;
        n = number ( ) ;
        if ( n == 0 ) { fail ( S ( "label 0" ) ) ; }
        st ( pend + ( 8 * npend ) , n ) ;
        npend = npend + 1 ;
     } else if ( ( ( 64 < c ) & ( c < 91 ) ) == 1 ) {
        codelabels ( ) ;
        op ( opcode ( ) ) ;
     } else if ( c == 34 ) { // "text"
        datalabels ( ) ;
        pp = pp + 1 ;
        while ( ( ldb ( pp ) == 34 ) == 0 ) {
            if ( ldb ( pp ) == 0 ) { fail ( S ( "unterminated string" ) ) ; }
            db ( ldb ( pp ) ) ;
            pp = pp + 1 ;
         }
        pp = pp + 1 ;
     } else if ( c == 39 ) { // 'N
        datalabels ( ) ;
        pp = pp + 1 ;
        db ( number ( ) ) ;
     } else { // N: a word
        datalabels ( ) ;
        st ( tmp , number ( ) ) ;
        i = 0 ;
        while ( i < 8 ) {
            db ( ldb ( tmp + i ) ) ;
            i = i + 1 ;
         }
     }
 }

long start ( ) {
    long n ;
    long r ;
    src = sys ( 5 , 16777216 , 0 , 0 ) ;
    code = sys ( 5 , 268435456 , 0 , 0 ) ;
    data = sys ( 5 , 16777216 , 0 , 0 ) ;
    dlab = sys ( 5 , 8388608 , 0 , 0 ) ;
    lab = sys ( 5 , 8388608 , 0 , 0 ) ;
    fixes = sys ( 5 , 67108864 , 0 , 0 ) ;
    pend = sys ( 5 , 8388608 , 0 , 0 ) ;
    tmp = sys ( 5 , 8 , 0 , 0 ) ;
    n = 0 ;
    r = 1 ;
    while ( 0 < r ) {
        r = sys ( 1 , 0 , src + n , ( 16777216 - 1 ) - n ) ;
        if ( r < 0 ) { fail ( S ( "read error" ) ) ; }
        n = n + r ;
     }
    // start up: an image starts with jmp rel32 (0xe9; seed0 checks it);
    // r14 = the host table, the VM stack (256 MiB) at rsp, the data at r15
    // (label 0), then push argc and argv.
    w ( S ( "e900000000" ) ) ; // jmp +0
    w ( S ( "4989d6" ) ) ; // mov r14, rdx (host table)
    w ( S ( "4989fc" ) ) ; // mov r12, rdi (argc)
    w ( S ( "4989f5" ) ) ; // mov r13, rsi (argv)
    w ( S ( "bf00000010" ) ) ; // mov edi, 0x10000000 (256 MiB)
    w ( S ( "4d8d5e0a41ffd3" ) ) ; // lea r11, [r14 + 10]; call r11 (alloc)
    w ( S ( "488da000000010" ) ) ; // lea rsp, [rax + 0x10000000]
    w ( S ( "e800000000" ) ) ; // call label 0
    fix ( 0 ) ;
    w ( S ( "41544155" ) ) ; // push r12; push r13 (argc, argv)
    pp = src ;
    skip ( ) ;
    while ( ldb ( pp ) ) {
        token ( ) ;
        skip ( ) ;
     }
    codelabels ( ) ;
    // the data, at least 8 bytes and a multiple of 8
    db ( 0 ) ;
    while ( dlen & 7 ) { db ( 0 ) ; }
    n = 0 ;
    while ( n < dlen ) {
        emit ( ldb ( data + n ) ) ;
        n = n + 1 ;
     }
    // label 0: copy the data before it to r15 = alloc(dlen)
    st ( lab , clen + 1 ) ;
    w ( S ( "488d35f9ffffff" ) ) ; // lea rsi, [rip - 7] (address of label 0)
    w ( S ( "48b8" ) ) ; // movabs rax, dlen
    quad ( dlen ) ;
    w ( S ( "4829c6" ) ) ; // sub rsi, rax
    w ( S ( "4889f3" ) ) ; // mov rbx, rsi (save src)
    w ( S ( "4889c5" ) ) ; // mov rbp, rax (save dlen)
    w ( S ( "4889c7" ) ) ; // mov rdi, rax
    w ( S ( "4d8d5e0a41ffd3" ) ) ; // lea r11, [r14 + 10]; call r11 (alloc)
    w ( S ( "4989c7" ) ) ; // mov r15, rax
    w ( S ( "4889c74889de4889e9f3a4c3" ) ) ; // mov rdi, rax; mov rsi, rbx; mov rcx, rbp; rep movsb; ret
    patch ( ) ;
    n = 0 ;
    while ( n < clen ) {
        r = sys ( 2 , 1 , code + n , clen - n ) ;
        if ( ( 0 < r ) == 0 ) { fail ( S ( "write error" ) ) ; }
        n = n + r ;
     }
    return 0 ;
 }
