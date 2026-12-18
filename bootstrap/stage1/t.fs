q lit n b 8 h m d s
q alias q b d p 16 h d e 8 h d p 16 h d 8 h e 0 p 8 h e s
q _ lit a alias lit b alias lit c alias lit d alias lit e alias lit f alias
    lit g alias lit h alias lit i alias lit j alias lit k alias lit l alias
    lit m alias lit n alias lit o alias lit p alias lit q alias lit r alias
    lit r 32 h alias 10 p 16 h d 24 h e s
_ drop dup 0branch @ ! c@ c! + and * / < >r r> sys vars : exit ;

: swap vars 32 + ! vars 40 + ! vars 32 + @ vars 40 + @ ;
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
