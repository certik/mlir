k k d k c k c k d k c k c f f g k d k c k c f g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g k d k c k c e k d k c k c e k d k c k c e k d l k c l 8 d k c l 8 k c e d
l k c k d l k c l P d k c l P 8 e d
k 8 e 8 e c k d P l L d k c l L 8 e d
k k d k c k c k d k c k c f f k d P l M d k c l M 8 e d
M M f k d P l 0 d k c l 0 8 e d
M g M g f k d P l K d k c l K 8 e d
K g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g g  k d P l 1 d k c l 1 8 e d
1 1 e k d P l 2 d k c l 2 8 e d
2 2 e k d P l 4 d k c l 4 8 e d
8 2 e k d P l A d k c l A 8 e d
8 8 e k d P l B d k c l B 8 e d
B 8 e k d P l C d k c l C 8 e d
B B e k d P l E d k c l E 8 e d
E 8 e k d P l F d k c l F 8 e d
E B e k d P l G d k c l G 8 e d
k E e E e k d P l H d k c l H 8 e d
H 8 e k d P l X d k c l X 8 e d
E E e k d k c k c e k d k c k c e k d k c k c e k d k c k c e k d k c k c e k d P l U d k c l U 8 e d
H E e E e H d
L l , d H c l , 8 e d l H H c d H c 8 e H d l c H c d H c 8 e H d l d H c d H c 8 e H d l H H c d H c 8 e H d l c H c d H c 8 e H d l 8 H c d H c 8 e H d l e H c d H c 8 e H d l H H c d H c 8 e H d l d H c d H c 8 e H d l m H c d H c 8 e H d
L l D d H c l D 8 e d l k , l d , l k , l c , l k , l c , l m ,
L l S d H c l S 8 e d l k , l G , l e , l h , l k , l d , l i , l d , l k , l c , l k , l G , l e , l c , l m ,
L l O d H c l O 8 e d l h , l D , l i , l S , l m ,
L l ~ d H c l ~ 8 e d l D , l f , l m ,
L l - d H c l - 8 e d l ~ , l 1 , l e , l e , l m ,
L l r d H c l r 8 e d l i , l D , l 8 , l e , l h , l c , l m ,
L l J d H c l J 8 e d l i , l c , l h , l m ,
L l Q d H c l Q 8 e d l m , l m ,
L l ! d H c l ! 8 e d l r , l Q , l 8 , l e , l c , l d , l Q , l m ,
L l = d H c l = 8 e d l - , l b , H c C e , l 0 , l m , l 1 , l m ,
L l o d H c l o 8 e d l l , l D , l X , l d , l L , l O , l d , l H , l c , l S , l 8 , l e , l d , H c l l , l D , l r , l q , l = , l b , H c 0 , l a , l r , l m , l , , l m , H c S d l D , l U , l e , l c , l b , H c 0 , l ! , l J , O , H c S d l , , l J , , 
o I 1 X c U e d q
o ( r b , H c 0 , q I
o ) H c S d q I
o N r J , H c 0 , S H c S d q I
o { H c q I
o [ r b , H c 0 , S q I
o ] r J , , H c S d q I
o Z ( 0 m ) 1 q
o & f ~ q
o 5 D e D e D e D e D e q
o u g g g g g g g g q
o 7 8 1 - q
o Y 8 5 1 - q
o v D 7 & S 7 ~ & c S { D [ 1 - S u S ] a Y & q
o \ { k 8 e c D 1 e k 8 e d v A = Z [ ] q I

\ ------------------------------------------------------------ 1-char -> multi-char Forth
\ The lines above bootstrapped a 1-char compiler (o : .. q ;, I immediate,
\ ( if N else ) then, { begin [ while ] repeat, \ comment, v c@) from the
\ kernel's 13 interpret-only primitives (a..m: drop 0branch @ ! + nand u2/
\ >r r> sys vars next exit).
\ Next we bootstrap a multi-character hash-table Forth (using DJB2 h*33+c and
\ shift-add decimal n*10+d) and switch to it.

o t u u u u q                                   \ shr32
o s u u q                                       \ shr16
o y t s u g g g g g g g q                       \ 0< ( x -- bit63 )
o * D e D D e D e e q                           \ mul10 ( n -- n*10 )
o $ D 5 e q                                     \ mul33 ( h -- h*33 )
k E E e B e e  k d P l W d k c l W 8 e d        \ W = V+80 (scratch cells for w)
k 4 5 5 5 5 e 4 5 5 e  k d P l T d k c l T 8 e d \ T = dict + 4096 (65536-slot hash table)
2 5 5 5 1 -  k d P l % d k c l % 8 e d          \ % = 0xffff (hash mask)
o V W F e c q                                   \ V = multi-char vars (V2)

\ w ( -- xt ): read next whitespace-delimited word from V+24 (src), hash with
\ DJB2 (h*33+c) into T (32-byte slots: [0 code][8 body][16 hash][24 flag]),
\ and parse decimal value into W+8 (W+16 = non-digit flag).
o w V C e c { D v D Z ( a a 0 S 0 0 j ) E 1 e - y [ 1 e ]
    0 W d 0 W 8 e d 0 W B e d
    { D v D E S - y [ D W c $ e W d G - D W 8 e c * e W 8 e d D y ( 1 W B e d ) A - y Z ( 1 W B e d ) 1 e ]
    a 1 e V C e d
    W c % & 5 T e { D B e c D W c = Z [ D Z ( a W c O B e d m ) a E e ] a q

\ Multi-char : and ;, p (register 1-char word into hash table), and outer loop R.
o : w L O d V c O 8 e d D V B e d A V 8 e d a q
o ; r m V c d V c 8 e V d 0 V 8 e d q
o p w O c O d S 8 e c S 8 e d q
o R { 1 [ w D c Z ( W B e c ( 0 E E e E e 8 e 4 e 2 e 1 e 0 0 j ) P O d W 8 e c O 8 e d )
          V 8 e c O C e c S - y ( V c d V c 8 e V d N ! ) ] q

\ Initialize V2 (128 bytes at here), register primitives, and enter multi-char Forth R.
o _ H c W F e d H c 4 5 e H d H c V d 0 V 8 e d k 8 e c V C e d
    r a p r b p r c p r d p r v p r e p r f p r g p r & p r y p r h p r i p r j p r V p r : p r m p
    r ; w D h O c O d S 8 e c S 8 e d A i C e d R q

_ drop 0branch @ ! c@ + nand u2/ and 0< >r r> sys vars : exit ;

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
: \ vars 24 + @ 1 - c@ 10 = if exit then vars 24 + @ 1 + vars 24 + ! \ ; immediate

\ ------------------------------------------------------------ software <, c!, * and /
\ Synthesized from @, !, +, nand, u2/ and 0< so the seed0 kernel stays at 13 words.

: <                                             \ ( a b -- a<b ) signed
  over 0< over 0< = if - 0< exit then
  drop 0< ;

: abs dup 0< if negate then ;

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
  over 0< over 0< = 0= >r                       \ save sign on return stack
  abs vars 48 + !                               \ ub = |b|
  abs vars 56 + !                               \ ua = |a|
  0 vars 64 + !                                 \ q = 0
  0 vars 72 + !                                 \ r = 0
  64 vars 80 + !                                \ 64-bit restoring division
  begin vars 80 + @ while
    vars 80 + @ 1 - vars 80 + !
    vars 72 + @ dup + vars 56 + @ 0< or vars 72 + !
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
: execute ( xt -- ) lit go 8 + @ ! go ;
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
: lit, ( n -- ) kp @ 8 + ! kp @ dup , lit 0 @ swap ! kp @ 16 + kp ! ;
: mark ( -- a ) here 0 , ;          \ a cell to be patched
: resolve ( a -- ) here swap ! ;

: expr ;                            \ defined below (a redefinition
                                    \ changes the earlier uses too)
\ call: NAME ( e , e ) with tk at (; the arguments go on the stack
: call ( e -- ) next begin tk @ 41 = 0= while expr tk @ 44 = if next then repeat
  next 16 + , ;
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
: docol lit docol @ ;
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
: alias ( xt e -- ) over @ over 16 + ! swap 8 + @ swap 24 + ! ;
: builtins lit @ kld sym alias lit st kst sym alias lit c@ kldb sym alias
  lit stb kstb sym alias lit noop kS sym alias lit sys ksys sym alias ;

\ main: compile argv[1], set argv to &argv[1] (so the program is argv[0]),
\ then exit(start()).
: main ( argv -- )
  4194304 alloc syms ! 65536 alloc sv ! 4194304 alloc kp ! builtins
  8 + dup kargv sym 8 + ! @ slurp p ! next top
  kstart sym 16 + execute 0 swap 0 0 sys ;
main
