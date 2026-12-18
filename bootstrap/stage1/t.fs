q ~ b i s
q M p b ~ i s
q 0 M ~ s
q 1 M 0 l s
q 2 1 1 h s
q 4 2 2 h s
q 8 4 4 h s
q A 8 2 h s
q B 8 8 h s
q C B 8 h s
q E B B h s
q F E 8 h s
q L n b 8 h m d s
q # q L p d p B h d e p B h d 8 h e 0 p 8 h e s
E # E  F # F
q S p E h e p F h e p E h d p F h d s
q O m b n S s
q , p d e p d 8 h p e s
q I A p B h d C h e s
q ( L c , p d 0 , s I
q ) p d S e s I
q J n d m s
q U L J , p d 0 , S p d S e s I
q { p d s I
q [ L c , p d 0 , S s I
q ] L J , , p d S e s I
q - ~ 1 h h s
q = - ( 0 r ) 1 s
q Z ( 0 r ) 1 s
q \ { p C h d b 1 h p C h e f A = Z [ ] s I

\ ------------------------------------------------------------ 1-char -> multi-char Forth
\ The 30 lines above define a minimal 1-char Forth on top of the kernel's 19
\ primitives (a..s: drop dup 0branch @ ! c@ c! + nand * / < >r r> sys vars : exit ;):
\   ~ not  M -1  0..F constants  S swap  O over  L lit  , compile  I immediate
\   ( if  U else  ) then  { begin  [ while  ] repeat  - = Z(0=)  \ comment
\ Next we build a 65536-slot multi-character hash-table Forth and switch to it.

q & i ~ s                                       \ and ( a b -- a&b )
q Q r s                                         \ 1-cell stub for execute
q ! L Q 8 h d e Q s                             \ execute ( xt -- )
p E E h B h h # Y                             \ Y = V+80 (scratch cells for w)
p B B j b j B j h B B j B j h # T             \ T = V + 4MiB + 4KiB (hash table)
B B j b j 1 - # %                             \ % = 0xffff (hash mask)
E 1 h # $                                     \ $ = 33 (DJB2 hash multiplier)

\ w ( -- xt ): read next whitespace-delimited word from V+24 (src), hash with
\ DJB2 (h*33+c) into T (32-byte slots: [0 code][8 body][16 hash][24 flag]),
\ and parse decimal value into Y+8 (Y+16 = non-digit flag).
q w p C h d { b f b Z ( a a 0 S 0 0 o ) E 1 h l [ 1 h ]
    0 Y e 0 Y 8 h e 0 Y B h e
    { b f b E S l [ b Y d $ j h Y e E B h - b Y 8 h d A j h Y 8 h e b 0 l ( 1 Y B h e ) A l Z ( 1 Y B h e ) 1 h ]
    a 1 h p C h e
    Y d % & E j T h { b B h d b Y d = Z [ b Z ( a Y d O B h e r ) a E h ] a s

\ Multi-char : and ;, P (register 1-char word into hash table), and outer loop R.
q : w L ~ d O e p d O 8 h e b p B h e A p 8 h e a s
q ; L r p d e p d 8 h p e 0 p 8 h e s
q P w O d O e S 8 h d S 8 h e s
q R { 1 [ w b d Z ( Y B h d ( 0 8 8 j E h A h 4 h 1 h 0 0 o ) L p d O e Y 8 h d O 8 h e )
          p 8 h d O C h d S l ( p d e p d 8 h p e U ! ) ] s

\ Register the 19 primitives (+ and) in the hash table and enter multi-char Forth R.
q _ L a P L b P L c P L d P L e P L f P L g P L h P L & P L j P L k P L l P L m P L n P L o P L p P L : P L r P
    L ; w b m O d O e S 8 h d S 8 h e A n C h e R s

_ drop dup 0branch @ ! c@ c! + and * / < >r r> sys vars : exit ;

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
