m D l d l c l c o
m ~ D f o
m M l D ~ f o
m 0 M ~ o
m 1 M 0 h o
m 2 1 1 e o
m 4 2 2 e o
m 8 4 4 e o
m A 8 2 e o
m B 8 8 e o
m C B 8 e o
m E B B e o
m F E 8 e o
m G E B e o
m S l G e i l d j d l c l G e c o
m O i D j S o
m L j D 8 e i c o
m # m L l 8 e c l C e c 8 e d l C e c B e d 0 l B e d o
l C e # ?  l B e # @  8 # ^  B # "  0 # '
m L j D ^ e i c o
m # m L l ^ e c ? c ^ e d ? c " e d ' @ d o
0 # 0  1 # 1  2 # 2  4 # 4  8 # 8  A # A  B # B  C # C  E # E  F # F  G # G  M # M
m H l 8 e o
m , H c d H c 8 e H d o
m I A l C e c C e d o
m ( L b , H c 0 , o I
m ) H c S d o I
m J j c i o
m U L J , H c 0 , S H c S d o I
m { H c o I
m [ L b , H c 0 , S o I
m ] L J , , H c S d o I
m - ~ 1 e e o
m = - ( 0 n ) 1 o
m Z ( 0 n ) 1 o
m & f ~ o
m 5 D e D e D e D e D e o
m u g g g g g g g g o
8 1 - # 7
8 5 1 - # X
m r D 7 & S 7 ~ & c S { D [ 1 - S u S ] a X & o
m \ { l E e c D 1 e l E e d r A = Z [ ] o I

\ ------------------------------------------------------------ 1-char -> multi-char Forth
\ The lines above define the minimum 1-char Forth on top of the kernel's 15
\ primitives (a..o: drop 0branch @ ! + nand u2/ < >r r> sys vars : exit ;):
\   D dup  S swap  O over  L lit  , compile  I immediate  # constant
\   ( if  U else  ) then  { begin  [ while  ] repeat  - = Z(0=) & and
\   5 shl5  u shr8  r c@ (aligned @ + shift)  \ comment
\ Next we bootstrap a multi-character hash-table Forth (using DJB2 h*33+c and
\ shift-add decimal n*10+d, so no * or / is needed yet) and switch to it.

M M g - # K                                     \ K = 0x8000000000000000
m W S K e S K e h o                             \ u< ( a b -- a<u b )
m * D e D D e D e e o                           \ mul10 ( n -- n*10 )
m $ D 5 e o                                     \ mul33 ( h -- h*33 )
l E E e B e e # Y                               \ Y = V+80 (scratch cells)
m Q n o                                         \ 1-cell stub for execute
m ! L Q B e c d Q o                             \ execute ( xt -- )
l F e c 4 5 5 e # T                             \ T = dict + 4096 (65536-slot hash table)
2 5 5 5 1 - # %                                 \ % = 0xffff (hash mask)
m V Y F e c o                                   \ V = multi-char vars (V2)

\ w ( -- xt ): read next whitespace-delimited word from V+24 (src), hash with
\ DJB2 (h*33+c) into T, and parse decimal value into Y+8 (Y+16 = non-digit flag).
m w V C e c { D r D Z ( a a 0 S 0 0 k ) E 1 e W [ 1 e ]
    0 Y d 0 Y 8 e d 0 Y B e d
    { D r D E S h [ D Y c $ e Y d G - D Y 8 e c * e Y 8 e d A W Z ( 1 Y B e d ) 1 e ]
    a 1 e V C e d
    Y c % & 5 T e { D c D Y c = Z [ D Z ( a Y c O d n ) a E e ] a o

\ Multi-char : and ;, P (register 1-char word into hash table), and outer loop R.
m : w L D 8 e c O 8 e d V c O B e d D V B e d A V 8 e d a o
m ; L n V c d V c 8 e V d 0 V 8 e d o
m P w O 8 e c O 8 e d S B e c S B e d o
m R { 1 [ w D 8 e c Z ( Y B e c ( 0 E E e E e 8 e 4 e 2 e 1 e 0 0 k ) L l 8 e c O 8 e d Y 8 e c O B e d )
          V 8 e c O C e c S h ( V c d V c 8 e V d U ! ) ] o

\ Initialize V2 (128 bytes at here), register primitives, and enter multi-char Forth R.
m _ H c Y F e d H c 4 5 e H d H c V d 0 V 8 e d l E e c V C e d
    L a P L b P L c P L d P L r P L e P L f P L g P L & P L h P L i P L j P L k P L V P L : P L n P
    L ; w D i O 8 e c O 8 e d S B e c S B e d A j C e d R o

_ drop 0branch @ ! c@ + nand u2/ and < >r r> sys vars : exit ;

: dup vars 32 + ! vars 32 + @ vars 32 + @ ;
: swap vars 32 + ! vars 40 + ! vars 32 + @ vars 40 + @ ;
: over >r dup r> swap ;
: lit r> dup 8 + >r @ ;
: , vars @ ! vars @ 8 + vars ! ;
: immediate 10 vars 16 + @ 24 + ! ;
: if lit 0branch , vars @ 0 , ; immediate
: then vars @ swap ! ; immediate
: branch r> @ >r ;
: begin vars @ ; immediate
: while lit 0branch , vars @ 0 , swap ; immediate
: repeat lit branch , , vars @ swap ! ; immediate
: not dup nand ;
: negate not 1 + ;
: - negate + ;
: = - if 0 exit then 1 ;
: 0= if 0 exit then 1 ;
: or not swap not nand ;
: abs dup 0 < if negate then ;
: \ vars 24 + @ 1 - c@ 10 = if exit then vars 24 + @ 1 + vars 24 + ! \ ; immediate

\ ------------------------------------------------------------ software c!, * and /
\ Synthesized from @, !, +, nand, u2/ and < so the seed0 kernel stays at 15 words.

: 8shl dup + dup + dup + dup + dup + dup + dup + dup + ;

: c!                                            \ ( c a -- ) store low byte via aligned @/!
  dup 7 and >r                                  \ save byte lane (0..7)
  7 not and                                     \ aligned 8-byte address
  swap 255 and                                  \ ( addr byte )
  255 r>                                        \ ( addr byte mask lane )
  begin dup while
    1 - >r 8shl swap 8shl swap r>
  repeat
  drop                                          \ ( addr shifted_byte shifted_mask )
  not >r >r dup @ r> swap r> and or swap ! ;

: u<                                            \ ( a b -- a<u b )
  swap 9223372036854775808 + swap 9223372036854775808 + < ;

: *                                             \ ( a b -- a*b )
  dup 18446744073709551615 = if drop negate exit then
  0 swap                                        \ ( a acc b )
  begin dup while
    dup 1 and if >r over + r> then
    >r swap dup + swap r> u2/
  repeat
  drop swap drop ;

: /                                             \ ( a b -- a/b ) signed, rounding towards 0
  over 0 < over 0 < = 0= >r                     \ save sign on return stack
  abs vars 48 + !                               \ ub = |b|
  abs vars 56 + !                               \ ua = |a|
  0 vars 64 + !                                 \ q = 0
  0 vars 72 + !                                 \ r = 0
  64 vars 80 + !                                \ 64-bit restoring division
  begin vars 80 + @ while
    vars 80 + @ 1 - vars 80 + !
    vars 72 + @ dup + vars 56 + @ 0 < or vars 72 + !
    vars 56 + @ dup + vars 56 + !
    vars 64 + @ dup + vars 64 + !
    vars 72 + @ vars 48 + @ u< 0= if
      vars 72 + @ vars 48 + @ - vars 72 + !
      vars 64 + @ 1 + vars 64 + !
    then
  repeat
  vars 64 + @ r> if negate then ;

\ t.fs -- T (see T.md) in the Forth of seed0: compiles a T program into
\ threaded code, then runs it:
\
\     seed0 t.fs PROGRAM.c [ARGS...]
\
\ The lines above, which have to come before comments are possible,
\ define dup swap lit , (compile a cell) immediate if ... then - = branch
\ and \ (a comment).
\
\ ---------------------------------------------------------------- Forth
\ The kernel's words: drop 0branch @ ! c@ c! + * / and < >r r> sys vars
\ : exit ; and numbers (see FORTH.md). Stack effects are written
\ ( before -- after ).

: here vars @ ;                     \ the next free cell
: state vars 8 + ;                  \ 1: compiling
: src vars 24 + ;                   \ where the Forth source is read
: over >r dup r> swap ;
: or over over and >r + r> - ;
: ( src @ c@ 41 = src @ 1 + src ! if exit then ( ; immediate   \ ( comment )
: else lit branch , here 0 , swap here swap ! ; immediate
: begin here ; immediate            \ begin ... while ... repeat
: while lit 0branch , here 0 , swap ; immediate
: repeat lit branch , , here swap ! ; immediate
: 0= if 0 exit then 1 ;
: in ( c lo hi -- f ) >r over swap < 0= swap r> < and ;   \ lo <= c < hi
: variable : lit lit , here 16 + , lit exit , 0 , 0 state ! ;
: constant : lit lit , , lit exit , 0 state ! ;
: go exit ;                         \ execute runs xt from go's first cell
: execute ( xt -- ) lit go 16 + @ ! go ;
: alloc ( n -- a ) 5 swap 0 0 sys ;
: slurp ( path -- buf ) 3 swap 0 0 sys 16777216 alloc dup >r
  begin over over >r >r 1 r> r> 1048576 sys dup 0 swap < while + repeat
  drop drop drop r> ;

\ ---------------------------------------------------------------- tokens
\ next reads the next token of the T program at p: tk is 0 (the end),
\ 1 (a number or 'c', value tv), 2 (a string, tv its address: it is
\ 0-terminated in place), 3 (a name, tv the hash of it), else the
\ character (tv 0). A name is known only by its hash, as in seed0.

variable p
variable tk
variable tv
: ch p @ c@ ;
: adv p @ 1 + p ! ;
: idch ( c -- f ) dup 48 58 in over 65 91 in or over 97 123 in or swap 95 = or ;
: skipline begin ch dup 10 = swap 0= or 0= while adv repeat ;
: num 0 begin ch 48 58 in while 10 * ch 48 - + adv repeat tv ! 1 tk ! ;
: str adv p @ tv ! begin ch 34 = 0= while adv repeat 0 p @ c! adv 2 tk ! ;
: name 0 begin ch idch while 1099511628211 * ch + adv repeat tv ! 3 tk ! ;
: next
  ch 0= if 0 tk ! exit then
  ch 33 < if adv next exit then
  ch 35 = if skipline next exit then                     \ # ...
  ch 47 = p @ 1 + c@ 47 = and if skipline next exit then \ // ...
  ch 48 58 in if num exit then
  ch 39 = if p @ 1 + c@ tv ! p @ 3 + p ! 1 tk ! exit then
  ch 34 = if str exit then
  ch idch if name exit then
  ch tk ! 0 tv ! adv ;

\ hashof NAME: the hash of NAME (read from the Forth source)
: hashof ( -- h ) src @ p ! next p @ src ! tv @ ;
hashof start constant kstart
hashof ld constant kld
hashof st constant kst
hashof ldb constant kldb
hashof stb constant kstb
hashof sys constant ksys
hashof long constant klong
hashof if constant kif
hashof else constant kelse
hashof while constant kwhile
hashof return constant kreturn
hashof S constant kS
hashof argv constant kargv

\ The symbols: 32 bytes each, [hash] [value] [code] [body], found by the
\ hash. The value is the variable; [value] [code] [body] is the xt of the
\ function, so a call compiles e + 8 and a variable is at e + 8.
variable syms
: sym ( h -- e )
  dup 65535 and 32 * syms @ +
  begin dup @ 0= if over over ! then over over @ = 0= while 32 + repeat
  swap drop ;

\ ---------------------------------------------------------------- code
variable kp                         \ the constant words of lit,
: lit, ( n -- ) kp @ 16 + ! kp @ dup , lit 0 8 + @ swap 8 + ! kp @ 24 + kp ! ;
: mark ( -- a ) here 0 , ;          \ a cell to be patched
: resolve ( a -- ) here swap ! ;

: expr ;                            \ defined below (a redefinition
                                    \ changes the earlier uses too)
\ call: NAME ( e , e ) with tk at (; the arguments go on the stack
: call ( e -- ) next begin tk @ 41 = 0= while expr tk @ 44 = if next then repeat
  next 8 + , ;
\ unary: a number, 'c', a string, ( e ), a variable or a call
: unary
  tk @ 1 = tk @ 2 = or if tv @ lit, next exit then
  tk @ 40 = if next expr next exit then
  tv @ sym next tk @ 40 = if call exit then 8 + lit, lit @ , ;
\ op: the operator at tk, or 0 (== is two = tokens)
: op ( -- xt )
  tk @ 43 = if lit + exit then tk @ 45 = if lit - exit then
  tk @ 42 = if lit * exit then tk @ 47 = if lit / exit then
  tk @ 38 = if lit and exit then tk @ 124 = if lit or exit then
  tk @ 60 = if lit < exit then tk @ 61 = if next lit = exit then 0 ;
: expr unary op dup if next unary , exit then drop ;

\ A function returns by a branch to its end; rets chains these branches.
variable rets
: stmt
  tk @ 123 = if next begin tk @ 125 = 0= while stmt repeat next exit then
  tv @ kif = if next unary lit 0branch , mark stmt
    tv @ kelse = if next lit branch , mark swap resolve stmt then resolve exit then
  tv @ kwhile = if next here unary lit 0branch , mark stmt
    lit branch , swap , resolve exit then
  tv @ kreturn = if next tk @ 59 = if 0 lit, else expr then
    lit branch , here rets @ , rets ! next exit then
  tv @ sym next
  tk @ 61 = if next expr 8 + lit, lit ! , next exit then   \ NAME = e ;
  call lit drop , next ;                                    \ NAME ( ... ) ;

\ Shallow binding: a function saves the values of its parameters and
\ locals on the return stack, sets them (to the arguments, or 0) and
\ restores them at its end. sv lists the saved symbols, nsv counts them.
variable sv
variable nsv
variable fe
: save ( e local -- )
  over sv @ nsv @ 8 * + ! nsv @ 1 + nsv !
  swap 8 + dup lit, lit @ , lit >r , swap if 0 lit, then lit, lit ! , ;
: restore nsv @ begin dup while 1 - dup 8 * sv @ + @ 8 + lit r> , lit, lit ! , repeat drop ;
: fixrets rets @ begin dup while dup @ swap here swap ! repeat drop ;
: docol lit docol 8 + @ ;
\ fn: after TYPE NAME, with tk at ( : a prototype or a function
: fn ( e -- ) fe ! 0 nsv ! 0 rets ! next
  0 begin tk @ 41 = 0= while next tv @ sym swap 1 + next tk @ 44 = if next then repeat
  next tk @ 59 = if begin dup while swap drop 1 - repeat drop next exit then
  docol fe @ 16 + ! here fe @ 24 + !
  begin dup while swap 0 save 1 - repeat drop
  next begin tv @ klong = while next tv @ sym 1 save next next repeat
  begin tk @ 125 = 0= while stmt repeat
  0 lit, fixrets restore lit exit , next ;
\ top: the top level: TYPE NAME ; or a function
: top begin tk @ while next tv @ sym next tk @ 40 = if fn else drop next then repeat ;

\ The built in functions are Forth words. (st and stb give a result, which
\ a call statement drops.)
: st ( a v -- v ) dup >r swap ! r> ;
: stb ( a v -- v ) dup >r swap c! r> ;
: noop ;
: alias ( xt e -- ) over 8 + @ over 16 + ! swap 16 + @ swap 24 + ! ;
: builtins lit @ kld sym alias lit st kst sym alias lit c@ kldb sym alias
  lit stb kstb sym alias lit noop kS sym alias lit sys ksys sym alias ;

\ main: compile argv[1], set argv to &argv[1] (so the program is argv[0]),
\ then exit(start()).
: main ( argv -- )
  4194304 alloc syms ! 65536 alloc sv ! 4194304 alloc kp ! builtins
  8 + dup kargv sym 8 + ! @ slurp p ! next top
  kstart sym 8 + execute 0 swap 0 0 sys ;
main
