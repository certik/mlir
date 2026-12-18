o D n d n c n c q
o ~ D h q
o M n D ~ h q
o 0 M ~ q
o 1 M 0 j q
o 2 1 1 g q
o 4 2 2 g q
o 8 4 4 g q
o A 8 2 g q
o B 8 8 g q
o C B 8 g q
o E B B g q
o F E 8 g q
o G E B g q
o S n G g k n d l d n c n G g c q
o O k D l S q
o L l D 8 g k c q
o # o L n 8 g c n C g c 8 g d n C g c B g d 0 n B g d q
n C g # ?  n B g # @  8 # ^  B # "  0 # '
o L l D ^ g k c q
o # o L n ^ g c ? c ^ g d ? c " g d ' @ d q
0 # 0  1 # 1  2 # 2  4 # 4  8 # 8  A # A  B # B  C # C  E # E  F # F  G # G  M # M
o H n 8 g q
o , H c d H c 8 g H d q
o I A n C g c C g d q
o ( L b , H c 0 , q I
o ) H c S d q I
o J l c k q
o U L J , H c 0 , S H c S d q I
o { H c q I
o [ L b , H c 0 , S q I
o ] L J , , H c S d q I
o - ~ 1 g g q
o = - ( 0 p ) 1 q
o & h ~ q
o | ~ S ~ h q
o Z ( 0 p ) 1 q
o N ~ 1 g q
o X D 0 j ( N ) q
o * D M = ( a N p ) 0 S { D [ D 1 & ( k O g l ) k S D g S l i ] a S a q
M M i - # K
o W S K g S K g j q
n E E g B g g # Y
o / O 0 j O 0 j = Z k X Y 8 g d X Y d 0 Y B g d 0 Y C g d E 2 * Y E g d { Y E g c [ Y E g c 1 - Y E g d Y C g c D g Y c 0 j | Y C g d Y c D g Y d Y B g c D g Y B g d Y C g c Y 8 g c W Z ( Y C g c Y 8 g c - Y C g d Y B g c 1 g Y B g d ) ] Y B g c l ( N ) q
o Q p q
o ! L Q B g c d Q q
n F g c E E * 4 * g # T
B B * D * D * B B * * B B * g B A 1 g * g 2 g 1 g # $
B B * D * 1 - # %
o V Y F g c q
o w V C g c { D e D Z ( a a 0 S 0 0 m ) E 1 g W [ 1 g ] 0 Y d 0 Y 8 g d 0 Y B g d { D e D E S j [ D Y c $ * g Y d G - D Y 8 g c A * g Y 8 g d A W Z ( 1 Y B g d ) 1 g ] a 1 g V C g d Y c % & E * T g { D c D Y c = Z [ D Z ( a Y c O d p ) a E g ] a q
o : w L D 8 g c O 8 g d V c O B g d D V B g d A V 8 g d a q
o ; L p V c d V c 8 g V d 0 V 8 g d q
o P w O 8 g c O 8 g d S B g c S B g d q
o R { 1 [ w D 8 g c Z ( Y B g c ( 0 8 8 * E g A g 4 g 1 g 0 0 m ) L n 8 g c O 8 g d Y 8 g c O B g d ) V 8 g c O C g c S j ( V c d V c 8 g V d U ! ) ] q
o _ H c Y F g d H c E 2 * g H d H c V d 0 V 8 g d n E g c V C g d L a P L b P L c P L d P L e P L f P L g P L * P L / P L & P L j P L k P L l P L m P L V P L : P L p P L ; w D k O 8 g c O 8 g d S B g c S B g d A l C g d R q
_ drop 0branch @ ! c@ c! + * / and < >r r> sys vars : exit ;
: dup vars 32 + ! vars 32 + @ vars 32 + @ ;
: swap vars 32 + ! vars 40 + ! vars 32 + @ vars 40 + @ ;
: lit r> dup 8 + >r @ ;
: , vars @ ! vars @ 8 + vars ! ;
: immediate 10 vars 16 + @ 24 + ! ;
: if lit 0branch , vars @ 0 , ; immediate
: then vars @ swap ! ; immediate
: - 18446744073709551615 * + ;
: = - if 0 exit then 1 ;
: branch r> @ >r ;
: \ vars 24 + @ 18446744073709551615 + c@ 10 = if exit then vars 24 + @ 1 + vars 24 + ! \ ; immediate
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
