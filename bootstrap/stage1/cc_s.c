// cc_s.c -- the seed C compiler: compiles L0 to VM text (see VM.md).
// Written in T (see T.md), so seed0 runs it:
//
// seed0 cc_s.c < PROGRAM.c > PROGRAM.vm
//
// L0 (a subset of C; an L0 program means the same to any C compiler):
// * types: long, int (treated as long; use it only for main), char (signed),
// void (only as a function result) and pointers to these;
// * top level: enum { A, B = 5, ... }; global variables (no initializers);
// function prototypes and definitions; lines starting with '#' and
// // comments are skipped;
// * locals are declared at the start of a function body only;
// * statements: { }, if, if/else, while, return, expression statements;
// * expressions: = || && | ^ & == != < > <= >= << >> + - * / % [ ] and
// the prefix operators * & ! ~ - plus casts, sizeof(type), function
// calls, decimal numbers, character and string literals;
// * a cast does not convert the value (only cast pointers, or numbers
// that fit the type); there are no ++ --, compound assignments, ?:,
// for, do, break, structs, arrays or initializers;
// * host_exit, host_read, host_write, host_open, host_close, host_alloc
// are the host functions (declare them with prototypes).
// cc0.c is written in L0.
//
// The code generation follows Robert Swierczek's c4: the value of the
// expression being compiled is in the VM register a, the address of an
// lvalue is turned into its value only when needed (rvalue()). The output
// lists every source line as a comment followed by the VM code generated
// for it.
//
// T has no types (every value is a long), no operator precedence (every
// binary operation is parenthesized), no unary operators and no && or ||,
// so the code uses the helpers below: get/put for symbol fields, not, gt,
// le, ge, inr, mod.
#include "t.h"

void init ( ) ;
long not ( long x ) ;
long gt ( long a , long b ) ;
long le ( long a , long b ) ;
long ge ( long a , long b ) ;
long inr ( long c , long lo , long hi ) ;
long mod ( long a , long b ) ;
long get ( long d , long f ) ;
void put ( long d , long f , long v ) ;
void flush ( ) ;
void out ( long c ) ;
void outs ( long s ) ;
void outn ( long n ) ;
void error ( long msg ) ;
void op ( long s ) ;
void opn ( long s , long n ) ;
void opl ( long s , long l ) ;
void label ( long l ) ;
long newlabel ( ) ;
void echo ( ) ;
long isletter ( long c ) ;
long isdig ( long c ) ;
long litchar ( ) ;
void next ( ) ;
void expect ( long t , long msg ) ;
long basetype ( ) ;
long stars ( long t ) ;
long type ( ) ;
long istype ( ) ;
void rvalue ( ) ;
void binop ( long s , long lev ) ;
void call ( long d ) ;
void string ( ) ;
void expr ( long lev ) ;
void stmt ( ) ;
void local ( long d , long t , long v ) ;
void unlocal ( ) ;
void function ( long d , long t ) ;
void enumdecl ( ) ;
void global ( long d , long t ) ;
void program ( ) ;
void keyword ( long s , long t , long c , long v ) ;

long src ; // the input
long pp ; // the lexer position
long line ;
long tk ; // the current token
long ival ; // Num: its value
long sbuf ; // Str: its bytes
long slen ; // Str: its length
long syms ; // the symbol table
long id ; // Id: its symbol
long ty ; // type of the current expression
long lv ; // 1: register a holds the address of the expression
long nlabel ;
long obuf ;
long olen ;
long bol ; // the output is at the beginning of a line

// Tokens: single characters stand for themselves, the rest is >= 128. The
// binary operators are in the order of increasing precedence.
long Num ; long Str ; long Id ;
long Char ; long Else ; long Enum ; long If ; long Int ; long Long ; long Return ; long Sizeof ; long Void ; long While ;
long Assign ; long Lor ; long Lan ; long Or ; long Xor ; long And ; long Eq ; long Ne ; long Lt ; long Gt ; long Le ; long Ge ;
long Shl ; long Shr ; long Add ; long Sub ; long Mul ; long Div ; long Mod ; long Brak ;
// Symbol table entries are arrays of NF longs, with these fields.
long Tk ; long Hash ; long Name ; long Len ; long Class ; long Type ; long Val ; long HClass ; long HType ; long HVal ; long Def ; long NF ;
// Symbol classes.
long Glo ; long Loc ; long Fun ; long Sys ; long Cst ;
// Types: CHAR, LONG, and pointers: type + PTR * (number of stars).
long CHAR ; long LONG ; long PTR ;

void init ( ) {
    Num = 128 ; Str = 129 ; Id = 130 ;
    Char = 131 ; Else = 132 ; Enum = 133 ; If = 134 ; Int = 135 ; Long = 136 ; Return = 137 ; Sizeof = 138 ; Void = 139 ; While = 140 ;
    Assign = 141 ; Lor = 142 ; Lan = 143 ; Or = 144 ; Xor = 145 ; And = 146 ; Eq = 147 ; Ne = 148 ; Lt = 149 ; Gt = 150 ; Le = 151 ; Ge = 152 ;
    Shl = 153 ; Shr = 154 ; Add = 155 ; Sub = 156 ; Mul = 157 ; Div = 158 ; Mod = 159 ; Brak = 160 ;
    Tk = 0 ; Hash = 1 ; Name = 2 ; Len = 3 ; Class = 4 ; Type = 5 ; Val = 6 ; HClass = 7 ; HType = 8 ; HVal = 9 ; Def = 10 ; NF = 11 ;
    Glo = 1 ; Loc = 2 ; Fun = 3 ; Sys = 4 ; Cst = 5 ;
    CHAR = 0 ; LONG = 1 ; PTR = 2 ;
 }

long not ( long x ) { return x == 0 ; }
long gt ( long a , long b ) { return b < a ; }
long le ( long a , long b ) { return ( b < a ) == 0 ; }
long ge ( long a , long b ) { return ( a < b ) == 0 ; }
long inr ( long c , long lo , long hi ) { return ge ( c , lo ) & le ( c , hi ) ; }
long mod ( long a , long b ) { return a - ( ( a / b ) * b ) ; }
long get ( long d , long f ) { return ld ( d + ( 8 * f ) ) ; }
void put ( long d , long f , long v ) { st ( d + ( 8 * f ) , v ) ; }

void flush ( ) {
    long n ;
    long w ;
    n = 0 ;
    while ( n < olen ) {
        w = sys ( 2 , 1 , obuf + n , olen - n ) ;
        if ( le ( w , 0 ) ) { sys ( 0 , 2 , 0 , 0 ) ; }
        n = n + w ;
     }
    olen = 0 ;
 }

void out ( long c ) {
    stb ( obuf + olen , c ) ;
    olen = olen + 1 ;
    bol = c == 10 ;
    if ( olen == 65536 ) { flush ( ) ; }
 }

void outs ( long s ) {
    while ( ldb ( s ) ) {
        out ( ldb ( s ) ) ;
        s = s + 1 ;
     }
 }

void outn ( long n ) {
    if ( n < 0 ) {
        out ( '-' ) ;
        n = 0 - n ;
     }
    if ( ge ( n , 10 ) ) { outn ( n / 10 ) ; }
    out ( '0' + mod ( n , 10 ) ) ;
 }

void error ( long msg ) {
    flush ( ) ;
    outs ( S ( "cc_s: line " ) ) ;
    outn ( line ) ;
    outs ( S ( ": " ) ) ;
    outs ( msg ) ;
    out ( 10 ) ;
    sys ( 2 , 2 , obuf , olen ) ;
    sys ( 0 , 1 , 0 , 0 ) ;
 }

// VM code: an operation, an operation with a number, with a label.
void op ( long s ) {
    outs ( s ) ;
    out ( ' ' ) ;
 }

void opn ( long s , long n ) {
    outs ( s ) ;
    out ( ' ' ) ;
    outn ( n ) ;
    out ( ' ' ) ;
 }

void opl ( long s , long l ) {
    outs ( s ) ;
    outs ( S ( " @" ) ) ;
    outn ( l ) ;
    out ( ' ' ) ;
 }

void label ( long l ) {
    out ( ':' ) ;
    outn ( l ) ;
    out ( ' ' ) ;
 }

long newlabel ( ) {
    nlabel = nlabel + 1 ;
    return nlabel ;
 }

// ---------------------------------------------------------------- lexer

// Copy the source line starting at pp to the output as a comment.
void echo ( ) {
    long q ;
    q = pp ;
    while ( ldb ( q ) == ' ' ) { q = q + 1 ; }
    if ( ldb ( q ) == 10 ) { return ; }
    if ( ldb ( q ) == 0 ) { return ; }
    if ( not ( bol ) ) { out ( 10 ) ; }
    outs ( S ( "# " ) ) ;
    while ( ( ( ldb ( pp ) == 10 ) == 0 ) & ( ( ldb ( pp ) == 0 ) == 0 ) ) {
        out ( ldb ( pp ) ) ;
        pp = pp + 1 ;
     }
    out ( 10 ) ;
    pp = q ;
 }

long isletter ( long c ) {
    return ( inr ( c , 'a' , 'z' ) | inr ( c , 'A' , 'Z' ) ) | ( c == '_' ) ;
 }

long isdig ( long c ) {
    return inr ( c , '0' , '9' ) ;
 }

// One character of a character or string literal.
long litchar ( ) {
    long c ;
    c = ldb ( pp ) ;
    pp = pp + 1 ;
    if ( ( c == 92 ) == 0 ) { return c ; }
    c = ldb ( pp ) ;
    pp = pp + 1 ;
    if ( c == 'n' ) { return 10 ; }
    if ( c == 't' ) { return 9 ; }
    if ( c == 'r' ) { return 13 ; }
    if ( c == '0' ) { return 0 ; }
    return c ;
 }

void next ( ) {
    long q ;
    long h ;
    long i ;
    while ( 1 ) {
        tk = ldb ( pp ) ;
        if ( tk == 0 ) { return ; }
        pp = pp + 1 ;
        if ( tk == 10 ) {
            line = line + 1 ;
            echo ( ) ;
         } else if ( ( tk == '#' ) | ( ( tk == '/' ) & ( ldb ( pp ) == '/' ) ) ) {
            while ( ( ( ldb ( pp ) == 0 ) == 0 ) & ( ( ldb ( pp ) == 10 ) == 0 ) ) { pp = pp + 1 ; }
         } else if ( isletter ( tk ) ) {
            q = pp - 1 ;
            h = tk ;
            while ( isletter ( ldb ( pp ) ) | isdig ( ldb ( pp ) ) ) {
                h = mod ( ( h * 147 ) + ldb ( pp ) , 1000000007 ) ;
                pp = pp + 1 ;
             }
            id = syms ;
            while ( get ( id , Tk ) ) {
                if ( ( get ( id , Hash ) == h ) & ( get ( id , Len ) == ( pp - q ) ) ) {
                    i = 0 ;
                    while ( ( i < get ( id , Len ) ) & ( ldb ( get ( id , Name ) + i ) == ldb ( q + i ) ) ) { i = i + 1 ; }
                    if ( i == get ( id , Len ) ) {
                        tk = get ( id , Tk ) ;
                        return ;
                     }
                 }
                id = id + ( 8 * NF ) ;
             }
            put ( id , Tk , Id ) ;
            put ( id , Hash , h ) ;
            put ( id , Name , q ) ;
            put ( id , Len , pp - q ) ;
            tk = Id ;
            return ;
         } else if ( isdig ( tk ) ) {
            ival = tk - '0' ;
            while ( isdig ( ldb ( pp ) ) ) {
                ival = ( ( ival * 10 ) + ldb ( pp ) ) - '0' ;
                pp = pp + 1 ;
             }
            tk = Num ;
            return ;
         } else if ( tk == 39 ) {
            ival = litchar ( ) ;
            pp = pp + 1 ;
            tk = Num ;
            return ;
         } else if ( tk == 34 ) {
            slen = 0 ;
            while ( ( ldb ( pp ) == 34 ) == 0 ) {
                if ( ldb ( pp ) == 0 ) { error ( S ( "unterminated string" ) ) ; }
                stb ( sbuf + slen , litchar ( ) ) ;
                slen = slen + 1 ;
             }
            pp = pp + 1 ;
            tk = Str ;
            return ;
         } else if ( tk == '=' ) {
            tk = Assign ;
            if ( ldb ( pp ) == '=' ) { pp = pp + 1 ; tk = Eq ; }
            return ;
         } else if ( tk == '!' ) {
            if ( ldb ( pp ) == '=' ) { pp = pp + 1 ; tk = Ne ; }
            return ;
         } else if ( tk == '<' ) {
            tk = Lt ;
            if ( ldb ( pp ) == '=' ) { pp = pp + 1 ; tk = Le ; }
            else if ( ldb ( pp ) == '<' ) { pp = pp + 1 ; tk = Shl ; }
            return ;
         } else if ( tk == '>' ) {
            tk = Gt ;
            if ( ldb ( pp ) == '=' ) { pp = pp + 1 ; tk = Ge ; }
            else if ( ldb ( pp ) == '>' ) { pp = pp + 1 ; tk = Shr ; }
            return ;
         } else if ( tk == '|' ) {
            tk = Or ;
            if ( ldb ( pp ) == '|' ) { pp = pp + 1 ; tk = Lor ; }
            return ;
         } else if ( tk == '&' ) {
            tk = And ;
            if ( ldb ( pp ) == '&' ) { pp = pp + 1 ; tk = Lan ; }
            return ;
         } else if ( tk == '^' ) { tk = Xor ; return ; }
        else if ( tk == '+' ) { tk = Add ; return ; }
        else if ( tk == '-' ) { tk = Sub ; return ; }
        else if ( tk == '*' ) { tk = Mul ; return ; }
        else if ( tk == '/' ) { tk = Div ; return ; }
        else if ( tk == '%' ) { tk = Mod ; return ; }
        else if ( tk == '[' ) { tk = Brak ; return ; }
        else if ( ( ( ( tk == ' ' ) == 0 ) & ( ( tk == 9 ) == 0 ) ) & ( ( tk == 13 ) == 0 ) ) { return ; }
     }
 }

void expect ( long t , long msg ) {
    if ( ( tk == t ) == 0 ) { error ( msg ) ; }
    next ( ) ;
 }

// ---------------------------------------------------------------- expressions

// char, int, long or void
long basetype ( ) {
    long t ;
    t = LONG ;
    if ( tk == Char ) { t = CHAR ; }
    else if ( ( ( ( tk == Int ) == 0 ) & ( ( tk == Long ) == 0 ) ) & ( ( tk == Void ) == 0 ) ) { error ( S ( "type expected" ) ) ; }
    next ( ) ;
    return t ;
 }

// the stars of a declarator
long stars ( long t ) {
    while ( tk == Mul ) {
        next ( ) ;
        t = t + PTR ;
     }
    return t ;
 }

long type ( ) {
    return stars ( basetype ( ) ) ;
 }

long istype ( ) {
    return ( ( tk == Char ) | ( tk == Int ) ) | ( ( tk == Long ) | ( tk == Void ) ) ;
 }

// Load the value of the lvalue whose address is in a.
void rvalue ( ) {
    if ( lv ) {
        if ( ty == CHAR ) { op ( S ( "LC" ) ) ; }
        else { op ( S ( "LI" ) ) ; }
        lv = 0 ;
     }
 }

// The right operand of a binary operator and the operation.
void binop ( long s , long lev ) {
    next ( ) ;
    rvalue ( ) ;
    op ( S ( "PSH" ) ) ;
    expr ( lev ) ;
    rvalue ( ) ;
    op ( s ) ;
    ty = LONG ;
 }

void call ( long d ) {
    long n ;
    next ( ) ;
    n = 0 ;
    while ( ( tk == ')' ) == 0 ) {
        expr ( Assign ) ;
        rvalue ( ) ;
        op ( S ( "PSH" ) ) ;
        n = n + 1 ;
        if ( tk == ',' ) { next ( ) ; }
     }
    next ( ) ;
    if ( get ( d , Class ) == Sys ) {
        while ( n < 3 ) {
            op ( S ( "IMM 0 PSH" ) ) ;
            n = n + 1 ;
         }
        opn ( S ( "SYS" ) , get ( d , Val ) ) ;
     } else {
        if ( get ( d , Class ) == 0 ) {
            put ( d , Class , Fun ) ;
            put ( d , Type , LONG ) ;
            put ( d , Val , newlabel ( ) ) ;
         }
        if ( ( get ( d , Class ) == Fun ) == 0 ) { error ( S ( "not a function" ) ) ; }
        opl ( S ( "JSR" ) , get ( d , Val ) ) ;
        if ( n ) { opn ( S ( "ADJ" ) , 8 * n ) ; }
     }
    ty = get ( d , Type ) ;
 }

// A string literal: its bytes are placed in the code, behind a jump.
void string ( ) {
    long l1 ;
    long l2 ;
    long i ;
    long q ;
    long c ;
    l1 = newlabel ( ) ;
    l2 = newlabel ( ) ;
    opl ( S ( "JMP" ) , l2 ) ;
    label ( l1 ) ;
    i = 0 ;
    q = 0 ;
    while ( i < slen ) {
        c = ldb ( sbuf + i ) ;
        if ( inr ( c , ' ' , '~' ) & ( ( c == 34 ) == 0 ) ) {
            if ( not ( q ) ) { out ( 34 ) ; }
            q = 1 ;
            out ( c ) ;
         } else {
            if ( q ) {
                out ( 34 ) ;
                out ( ' ' ) ;
             }
            q = 0 ;
            out ( 39 ) ;
            outn ( c ) ;
            out ( ' ' ) ;
         }
        i = i + 1 ;
     }
    if ( q ) {
        out ( 34 ) ;
        out ( ' ' ) ;
     }
    while ( ( mod ( i , 8 ) == 7 ) == 0 ) {
        op ( S ( "'0" ) ) ;
        i = i + 1 ;
     }
    op ( S ( "'0" ) ) ;
    label ( l2 ) ;
    opl ( S ( "IMM" ) , l1 ) ;
    ty = CHAR + PTR ;
 }

void expr ( long lev ) {
    long t ;
    long d ;
    lv = 0 ;
    if ( tk == Num ) {
        opn ( S ( "IMM" ) , ival ) ;
        next ( ) ;
        ty = LONG ;
     } else if ( tk == Str ) {
        string ( ) ;
        next ( ) ;
     } else if ( tk == Sizeof ) {
        next ( ) ;
        expect ( '(' , S ( "( expected" ) ) ;
        t = type ( ) ;
        expect ( ')' , S ( ") expected" ) ) ;
        if ( t == CHAR ) { opn ( S ( "IMM" ) , 1 ) ; }
        else { opn ( S ( "IMM" ) , 8 ) ; }
        ty = LONG ;
     } else if ( tk == Id ) {
        d = id ;
        next ( ) ;
        if ( tk == '(' ) { call ( d ) ; }
        else if ( get ( d , Class ) == Cst ) {
            opn ( S ( "IMM" ) , get ( d , Val ) ) ;
            ty = LONG ;
         } else if ( get ( d , Class ) == Loc ) {
            opn ( S ( "LEA" ) , get ( d , Val ) ) ;
            ty = get ( d , Type ) ;
            lv = 1 ;
         } else if ( get ( d , Class ) == Glo ) {
            opl ( S ( "IMM" ) , get ( d , Val ) ) ;
            ty = get ( d , Type ) ;
            lv = 1 ;
         } else {
            error ( S ( "undefined variable" ) ) ;
         }
     } else if ( tk == '(' ) {
        next ( ) ;
        if ( istype ( ) ) {
            t = type ( ) ;
            expect ( ')' , S ( ") expected" ) ) ;
            expr ( Brak ) ;
            rvalue ( ) ;
            ty = t ;
         } else {
            expr ( Assign ) ;
            expect ( ')' , S ( ") expected" ) ) ;
         }
     } else if ( tk == Mul ) {
        next ( ) ;
        expr ( Brak ) ;
        rvalue ( ) ;
        if ( ty < PTR ) { error ( S ( "bad dereference" ) ) ; }
        ty = ty - PTR ;
        lv = 1 ;
     } else if ( tk == And ) {
        next ( ) ;
        expr ( Brak ) ;
        if ( not ( lv ) ) { error ( S ( "bad address-of" ) ) ; }
        lv = 0 ;
        ty = ty + PTR ;
     } else if ( tk == '!' ) {
        next ( ) ;
        expr ( Brak ) ;
        rvalue ( ) ;
        op ( S ( "PSH IMM 0 EQ" ) ) ;
        ty = LONG ;
     } else if ( tk == '~' ) {
        next ( ) ;
        expr ( Brak ) ;
        rvalue ( ) ;
        op ( S ( "PSH IMM -1 XOR" ) ) ;
        ty = LONG ;
     } else if ( tk == Sub ) {
        next ( ) ;
        if ( tk == Num ) {
            opn ( S ( "IMM" ) , 0 - ival ) ;
            next ( ) ;
         } else {
            op ( S ( "IMM 0 PSH" ) ) ;
            expr ( Brak ) ;
            rvalue ( ) ;
            op ( S ( "SUB" ) ) ;
         }
        ty = LONG ;
     } else {
        error ( S ( "bad expression" ) ) ;
     }
    // binary operators of precedence lev or higher ("precedence climbing")
    while ( ge ( tk , lev ) ) {
        t = ty ;
        if ( tk == Assign ) {
            next ( ) ;
            if ( not ( lv ) ) { error ( S ( "bad lvalue in assignment" ) ) ; }
            lv = 0 ;
            op ( S ( "PSH" ) ) ;
            expr ( Assign ) ;
            rvalue ( ) ;
            if ( t == CHAR ) { op ( S ( "SC" ) ) ; }
            else { op ( S ( "SI" ) ) ; }
            ty = t ;
         } else {
            rvalue ( ) ;
            if ( tk == Lor ) {
                next ( ) ;
                t = newlabel ( ) ;
                opl ( S ( "BNZ" ) , t ) ;
                expr ( Lan ) ;
                rvalue ( ) ;
                label ( t ) ;
                op ( S ( "PSH IMM 0 NE" ) ) ;
                ty = LONG ;
             } else if ( tk == Lan ) {
                next ( ) ;
                t = newlabel ( ) ;
                opl ( S ( "BZ" ) , t ) ;
                expr ( Or ) ;
                rvalue ( ) ;
                label ( t ) ;
                op ( S ( "PSH IMM 0 NE" ) ) ;
                ty = LONG ;
             } else if ( tk == Or ) { binop ( S ( "OR" ) , Xor ) ; }
            else if ( tk == Xor ) { binop ( S ( "XOR" ) , And ) ; }
            else if ( tk == And ) { binop ( S ( "AND" ) , Eq ) ; }
            else if ( tk == Eq ) { binop ( S ( "EQ" ) , Lt ) ; }
            else if ( tk == Ne ) { binop ( S ( "NE" ) , Lt ) ; }
            else if ( tk == Lt ) { binop ( S ( "LT" ) , Shl ) ; }
            else if ( tk == Gt ) { binop ( S ( "GT" ) , Shl ) ; }
            else if ( tk == Le ) { binop ( S ( "LE" ) , Shl ) ; }
            else if ( tk == Ge ) { binop ( S ( "GE" ) , Shl ) ; }
            else if ( tk == Shl ) { binop ( S ( "SHL" ) , Add ) ; }
            else if ( tk == Shr ) { binop ( S ( "SHR" ) , Add ) ; }
            else if ( tk == Add ) {
                next ( ) ;
                op ( S ( "PSH" ) ) ;
                expr ( Mul ) ;
                rvalue ( ) ;
                if ( gt ( t , PTR ) ) { op ( S ( "PSH IMM 8 MUL" ) ) ; }
                op ( S ( "ADD" ) ) ;
                ty = t ;
             } else if ( tk == Sub ) {
                next ( ) ;
                op ( S ( "PSH" ) ) ;
                expr ( Mul ) ;
                rvalue ( ) ;
                if ( ge ( t , PTR ) & ( t == ty ) ) {
                    op ( S ( "SUB" ) ) ;
                    if ( gt ( t , PTR ) ) { op ( S ( "PSH IMM 8 DIV" ) ) ; }
                    ty = LONG ;
                 } else {
                    if ( gt ( t , PTR ) ) { op ( S ( "PSH IMM 8 MUL" ) ) ; }
                    op ( S ( "SUB" ) ) ;
                    ty = t ;
                 }
             } else if ( tk == Mul ) { binop ( S ( "MUL" ) , Brak ) ; }
            else if ( tk == Div ) { binop ( S ( "DIV" ) , Brak ) ; }
            else if ( tk == Mod ) { binop ( S ( "MOD" ) , Brak ) ; }
            else {
                // tk == Brak: subscript
                next ( ) ;
                op ( S ( "PSH" ) ) ;
                expr ( Assign ) ;
                rvalue ( ) ;
                expect ( ']' , S ( "] expected" ) ) ;
                if ( gt ( t , PTR ) ) { op ( S ( "PSH IMM 8 MUL" ) ) ; }
                else if ( t < PTR ) { error ( S ( "bad subscript" ) ) ; }
                op ( S ( "ADD" ) ) ;
                ty = t - PTR ;
                lv = 1 ;
             }
         }
     }
 }

// ---------------------------------------------------------------- statements

void stmt ( ) {
    long a ;
    long b ;
    if ( tk == If ) {
        next ( ) ;
        expect ( '(' , S ( "( expected" ) ) ;
        expr ( Assign ) ;
        rvalue ( ) ;
        expect ( ')' , S ( ") expected" ) ) ;
        a = newlabel ( ) ;
        opl ( S ( "BZ" ) , a ) ;
        stmt ( ) ;
        if ( tk == Else ) {
            b = newlabel ( ) ;
            opl ( S ( "JMP" ) , b ) ;
            label ( a ) ;
            next ( ) ;
            stmt ( ) ;
            label ( b ) ;
         } else {
            label ( a ) ;
         }
     } else if ( tk == While ) {
        next ( ) ;
        a = newlabel ( ) ;
        b = newlabel ( ) ;
        label ( a ) ;
        expect ( '(' , S ( "( expected" ) ) ;
        expr ( Assign ) ;
        rvalue ( ) ;
        expect ( ')' , S ( ") expected" ) ) ;
        opl ( S ( "BZ" ) , b ) ;
        stmt ( ) ;
        opl ( S ( "JMP" ) , a ) ;
        label ( b ) ;
     } else if ( tk == Return ) {
        next ( ) ;
        if ( ( tk == ';' ) == 0 ) {
            expr ( Assign ) ;
            rvalue ( ) ;
         }
        op ( S ( "LEV" ) ) ;
        expect ( ';' , S ( "; expected" ) ) ;
     } else if ( tk == '{' ) {
        next ( ) ;
        while ( ( tk == '}' ) == 0 ) { stmt ( ) ; }
        next ( ) ;
     } else if ( tk == ';' ) {
        next ( ) ;
     } else {
        expr ( Assign ) ;
        lv = 0 ;
        expect ( ';' , S ( "; expected" ) ) ;
     }
 }

// ---------------------------------------------------------------- declarations

// Make d a local (parameter or variable), hiding its global meaning.
void local ( long d , long t , long v ) {
    put ( d , HClass , get ( d , Class ) ) ;
    put ( d , HType , get ( d , Type ) ) ;
    put ( d , HVal , get ( d , Val ) ) ;
    put ( d , Class , Loc ) ;
    put ( d , Type , t ) ;
    put ( d , Val , v ) ;
 }

// At the end of a function, restore the global meaning of the locals.
void unlocal ( ) {
    long d ;
    d = syms ;
    while ( get ( d , Tk ) ) {
        if ( get ( d , Class ) == Loc ) {
            put ( d , Class , get ( d , HClass ) ) ;
            put ( d , Type , get ( d , HType ) ) ;
            put ( d , Val , get ( d , HVal ) ) ;
         }
        d = d + ( 8 * NF ) ;
     }
 }

void function ( long d , long t ) {
    long n ;
    long b ;
    long e ;
    if ( get ( d , Class ) == 0 ) {
        put ( d , Class , Fun ) ;
        put ( d , Val , newlabel ( ) ) ;
     }
    if ( ( ( get ( d , Class ) == Fun ) == 0 ) & ( ( get ( d , Class ) == Sys ) == 0 ) ) { error ( S ( "not a function" ) ) ; }
    put ( d , Type , t ) ;
    next ( ) ;
    n = 0 ;
    while ( ( tk == ')' ) == 0 ) {
        t = type ( ) ;
        if ( tk == ')' ) {
            n = n - 1 ; // f(void)
         } else {
            if ( ( tk == Id ) == 0 ) { error ( S ( "parameter name expected" ) ) ; }
            local ( id , t , n ) ;
            next ( ) ;
         }
        n = n + 1 ;
        if ( tk == ',' ) { next ( ) ; }
     }
    next ( ) ;
    if ( tk == ';' ) { // a prototype
        next ( ) ;
        unlocal ( ) ;
        return ;
     }
    if ( ( get ( d , Class ) == Sys ) | get ( d , Def ) ) { error ( S ( "function defined twice" ) ) ; }
    put ( d , Def , 1 ) ;
    // parameter i of n is at bp + 16 + 8 * (n - 1 - i)
    e = syms ;
    while ( get ( e , Tk ) ) {
        if ( get ( e , Class ) == Loc ) { put ( e , Val , 16 + ( 8 * ( ( n - 1 ) - get ( e , Val ) ) ) ) ; }
        e = e + ( 8 * NF ) ;
     }
    expect ( '{' , S ( "{ expected" ) ) ;
    n = 0 ;
    while ( istype ( ) ) {
        b = basetype ( ) ;
        while ( ( tk == ';' ) == 0 ) {
            t = stars ( b ) ;
            if ( ( tk == Id ) == 0 ) { error ( S ( "variable name expected" ) ) ; }
            n = n + 1 ;
            local ( id , t , 0 - ( 8 * n ) ) ;
            next ( ) ;
            if ( tk == ',' ) { next ( ) ; }
         }
        next ( ) ;
     }
    label ( get ( d , Val ) ) ;
    opn ( S ( "ENT" ) , 8 * n ) ;
    while ( ( tk == '}' ) == 0 ) { stmt ( ) ; }
    op ( S ( "LEV" ) ) ;
    next ( ) ;
    unlocal ( ) ;
 }

void enumdecl ( ) {
    long v ;
    long d ;
    next ( ) ;
    expect ( '{' , S ( "{ expected" ) ) ;
    v = 0 ;
    while ( ( tk == '}' ) == 0 ) {
        if ( ( tk == Id ) == 0 ) { error ( S ( "enum constant expected" ) ) ; }
        d = id ;
        next ( ) ;
        if ( tk == Assign ) {
            next ( ) ;
            if ( ( tk == Num ) == 0 ) { error ( S ( "number expected" ) ) ; }
            v = ival ;
            next ( ) ;
         }
        put ( d , Class , Cst ) ;
        put ( d , Val , v ) ;
        v = v + 1 ;
        if ( tk == ',' ) { next ( ) ; }
     }
    next ( ) ;
    expect ( ';' , S ( "; expected" ) ) ;
 }

// A global variable: 8 bytes of data in the code.
void global ( long d , long t ) {
    if ( get ( d , Class ) ) { error ( S ( "defined twice" ) ) ; }
    put ( d , Class , Glo ) ;
    put ( d , Type , t ) ;
    put ( d , Val , newlabel ( ) ) ;
    label ( get ( d , Val ) ) ;
    op ( S ( "0" ) ) ;
 }

void program ( ) {
    long b ;
    long t ;
    long d ;
    while ( tk ) {
        if ( tk == Enum ) {
            enumdecl ( ) ;
         } else {
            b = basetype ( ) ;
            t = stars ( b ) ;
            if ( ( tk == Id ) == 0 ) { error ( S ( "name expected" ) ) ; }
            d = id ;
            next ( ) ;
            if ( tk == '(' ) {
                function ( d , t ) ;
             } else {
                global ( d , t ) ;
                while ( tk == ',' ) {
                    next ( ) ;
                    t = stars ( b ) ;
                    if ( ( tk == Id ) == 0 ) { error ( S ( "name expected" ) ) ; }
                    global ( id , t ) ;
                    next ( ) ;
                 }
                expect ( ';' , S ( "; expected" ) ) ;
             }
         }
     }
 }

// Define a keyword or a host function.
void keyword ( long s , long t , long c , long v ) {
    pp = s ;
    next ( ) ;
    put ( id , Tk , t ) ;
    put ( id , Class , c ) ;
    put ( id , Type , LONG ) ;
    put ( id , Val , v ) ;
 }

long start ( ) {
    long n ;
    long r ;
    long d ;
    init ( ) ;
    obuf = sys ( 5 , 65536 , 0 , 0 ) ;
    sbuf = sys ( 5 , 65536 , 0 , 0 ) ;
    syms = sys ( 5 , ( 8 * NF ) * 65536 , 0 , 0 ) ;
    src = sys ( 5 , 16777216 , 0 , 0 ) ;
    n = 0 ;
    r = 1 ;
    while ( gt ( r , 0 ) ) {
        r = sys ( 1 , 0 , src + n , ( 16777216 - 1 ) - n ) ;
        if ( r < 0 ) { error ( S ( "read error" ) ) ; }
        n = n + r ;
     }
    keyword ( S ( "char" ) , Char , 0 , 0 ) ;
    keyword ( S ( "else" ) , Else , 0 , 0 ) ;
    keyword ( S ( "enum" ) , Enum , 0 , 0 ) ;
    keyword ( S ( "if" ) , If , 0 , 0 ) ;
    keyword ( S ( "int" ) , Int , 0 , 0 ) ;
    keyword ( S ( "long" ) , Long , 0 , 0 ) ;
    keyword ( S ( "return" ) , Return , 0 , 0 ) ;
    keyword ( S ( "sizeof" ) , Sizeof , 0 , 0 ) ;
    keyword ( S ( "void" ) , Void , 0 , 0 ) ;
    keyword ( S ( "while" ) , While , 0 , 0 ) ;
    keyword ( S ( "host_exit" ) , Id , Sys , 0 ) ;
    keyword ( S ( "host_read" ) , Id , Sys , 1 ) ;
    keyword ( S ( "host_write" ) , Id , Sys , 2 ) ;
    keyword ( S ( "host_open" ) , Id , Sys , 3 ) ;
    keyword ( S ( "host_close" ) , Id , Sys , 4 ) ;
    keyword ( S ( "host_alloc" ) , Id , Sys , 5 ) ;
    keyword ( S ( "main" ) , Id , Fun , 1 ) ;
    nlabel = 1 ;
    outs ( S ( "# generated by cc_s; translate it with vm2arm" ) ) ;
    out ( 10 ) ;
    op ( S ( "JSR @1 PSH IMM 0 PSH PSH SYS 0" ) ) ;
    pp = src ;
    line = 1 ;
    echo ( ) ;
    next ( ) ;
    program ( ) ;
    d = syms ;
    while ( get ( d , Tk ) ) {
        if ( ( get ( d , Class ) == Fun ) & not ( get ( d , Def ) ) ) {
            line = 0 ;
            error ( S ( "undefined function" ) ) ;
         }
        d = d + ( 8 * NF ) ;
     }
    out ( 10 ) ;
    flush ( ) ;
    return 0 ;
 }
