#include "fc.h"

p vars ( ) { a ( ) ; q p drop ( ) { b ( ) ; q p ld ( ) { e ( ) ; q p st ( ) { f ( ) ; q
p add ( ) { g ( ) ; q p and_ ( ) { h ( ) ; q p mul ( ) { i ( ) ; q p lt ( ) { j ( ) ; q
p sys ( ) { m ( ) ; q p exec ( ) { o ( ) ; q
p dup ( ) { vars ( ) ; LIT ( 48 ) ; g ( ) ; f ( ) ; vars ( ) ; LIT ( 48 ) ; g ( ) ; e ( ) ; vars ( ) ; LIT ( 48 ) ; g ( ) ; e ( ) ; q
p swap ( ) { vars ( ) ; LIT ( 32 ) ; add ( ) ; st ( ) ; vars ( ) ; LIT ( 40 ) ; add ( ) ; st ( ) ; vars ( ) ; LIT ( 32 ) ; add ( ) ; ld ( ) ; vars ( ) ; LIT ( 40 ) ; add ( ) ; ld ( ) ; q
p over ( ) { k ( ) ; dup ( ) ; l ( ) ; swap ( ) ; q
p here ( ) { vars ( ) ; ld ( ) ; q
p emit ( ) { here ( ) ; st ( ) ; here ( ) ; LIT ( 8 ) ; add ( ) ; vars ( ) ; st ( ) ; q
p sub ( ) { LIT ( 18446744073709551615 ) ; mul ( ) ; add ( ) ; q
p zeq ( ) { s LIT ( 0 ) ; n ( ) ; t LIT ( 1 ) ; q
p eq ( ) { sub ( ) ; zeq ( ) ; q
p or_ ( ) { over ( ) ; over ( ) ; and_ ( ) ; k ( ) ; add ( ) ; l ( ) ; sub ( ) ; q
p ldb ( ) { e ( ) ; LIT ( 255 ) ; h ( ) ; q
p stb ( ) { dup ( ) ; e ( ) ; LIT ( 18446744073709551360 ) ; h ( ) ; swap ( ) ; k ( ) ; swap ( ) ; LIT ( 255 ) ; h ( ) ; g ( ) ; l ( ) ; f ( ) ; q
p abs_ ( ) { dup ( ) ; LIT ( 0 ) ; lt ( ) ; s LIT ( 0 ) ; swap ( ) ; sub ( ) ; t q
p udiv_rec ( ) {
    over ( ) ; over ( ) ; lt ( ) ; s drop ( ) ; LIT ( 0 ) ; n ( ) ; t
    dup ( ) ; k ( ) ; dup ( ) ; add ( ) ;
    dup ( ) ; LIT ( 0 ) ; lt ( ) ; s drop ( ) ; l ( ) ; sub ( ) ; LIT ( 1 ) ; n ( ) ; t
    udiv_rec ( ) ; dup ( ) ; add ( ) ; swap ( ) ; l ( ) ;
    over ( ) ; over ( ) ; lt ( ) ; s drop ( ) ; swap ( ) ; n ( ) ; t
    sub ( ) ; swap ( ) ; LIT ( 1 ) ; add ( ) ;
q
p div_ ( ) {
    over ( ) ; LIT ( 0 ) ; lt ( ) ; over ( ) ; LIT ( 0 ) ; lt ( ) ; eq ( ) ; zeq ( ) ; k ( ) ;
    abs_ ( ) ; swap ( ) ; abs_ ( ) ; swap ( ) ; udiv_rec ( ) ; swap ( ) ; drop ( ) ;
    l ( ) ; s LIT ( 0 ) ; swap ( ) ; sub ( ) ; t
q
p st_t ( ) { dup ( ) ; k ( ) ; swap ( ) ; st ( ) ; l ( ) ; q
p stb_t ( ) { dup ( ) ; k ( ) ; swap ( ) ; stb ( ) ; l ( ) ; q
p noop ( ) { q
p docol ( ) { q

p alloc ( ) { LIT ( 5 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ; q
p slurp_lp ( ) { over ( ) ; over ( ) ; k ( ) ; k ( ) ; LIT ( 1 ) ; l ( ) ; l ( ) ; LIT ( 1048576 ) ; sys ( ) ; dup ( ) ; LIT ( 0 ) ; swap ( ) ; lt ( ) ; s add ( ) ; slurp_lp ( ) ; n ( ) ; t q
p slurp ( ) { LIT ( 3 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ; LIT ( 16777216 ) ; alloc ( ) ; dup ( ) ; k ( ) ; slurp_lp ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; l ( ) ; q

p tp   ( ) { vars ( ) ; LIT ( 80 ) ;  add ( ) ; q
p tk   ( ) { vars ( ) ; LIT ( 88 ) ;  add ( ) ; q
p tv   ( ) { vars ( ) ; LIT ( 96 ) ;  add ( ) ; q
p syms ( ) { vars ( ) ; LIT ( 104 ) ; add ( ) ; q
p xtab ( ) { vars ( ) ; LIT ( 112 ) ; add ( ) ; q
p ch   ( ) { tp ( ) ; ld ( ) ; ldb ( ) ; q
p adv  ( ) { tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; tp ( ) ; st ( ) ; q
p skipl ( ) { ch ( ) ; dup ( ) ; LIT ( 10 ) ; eq ( ) ; swap ( ) ; zeq ( ) ; or_ ( ) ; zeq ( ) ; s adv ( ) ; skipl ( ) ; t q
p numl ( ) { LIT ( 32 ) ; ch ( ) ; lt ( ) ; s LIT ( 10 ) ; mul ( ) ; ch ( ) ; LIT ( 48 ) ; sub ( ) ; add ( ) ; adv ( ) ; numl ( ) ; t q
p wrdl ( ) { LIT ( 32 ) ; ch ( ) ; lt ( ) ; s LIT ( 33 ) ; mul ( ) ; ch ( ) ; add ( ) ; adv ( ) ; wrdl ( ) ; t q
p next ( ) {
    ch ( ) ; zeq ( ) ; s LIT ( 0 ) ; tk ( ) ; st ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 33 ) ; lt ( ) ; s adv ( ) ; next ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 35 ) ; eq ( ) ; s skipl ( ) ; next ( ) ; n ( ) ; t
    LIT ( 47 ) ; ch ( ) ; lt ( ) ; ch ( ) ; LIT ( 58 ) ; lt ( ) ; and_ ( ) ; s LIT ( 0 ) ; numl ( ) ; tv ( ) ; st ( ) ; LIT ( 1 ) ; tk ( ) ; st ( ) ; n ( ) ; t
    LIT ( 0 ) ; wrdl ( ) ; dup ( ) ; tv ( ) ; st ( ) ; tk ( ) ; st ( ) ;
q
p syml ( ) { dup ( ) ; ld ( ) ; zeq ( ) ; s over ( ) ; over ( ) ; st ( ) ; t over ( ) ; over ( ) ; ld ( ) ; eq ( ) ; zeq ( ) ; s LIT ( 32 ) ; add ( ) ; syml ( ) ; t q
p sym ( ) { dup ( ) ; LIT ( 65535 ) ; and_ ( ) ; LIT ( 32 ) ; mul ( ) ; syms ( ) ; ld ( ) ; add ( ) ; syml ( ) ; swap ( ) ; drop ( ) ; q

p emitlit ( ) { d ( d ) ; emit ( ) ; emit ( ) ; q
p atom ( ) {
    tk ( ) ; ld ( ) ; LIT ( 1 ) ; eq ( ) ; s tv ( ) ; ld ( ) ; emitlit ( ) ; next ( ) ; n ( ) ; t
    tv ( ) ; ld ( ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; emitlit ( ) ; d ( e ) ; emit ( ) ; next ( ) ;
q
p op ( ) {
    tk ( ) ; ld ( ) ; LIT ( 43 ) ;   eq ( ) ; s d ( g ) ;   n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 45 ) ;   eq ( ) ; s d ( sub ) ; n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 42 ) ;   eq ( ) ; s d ( i ) ;   n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 38 ) ;   eq ( ) ; s d ( h ) ;   n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 60 ) ;   eq ( ) ; s d ( j ) ;   n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 2074 ) ; eq ( ) ; s d ( eq ) ;  n ( ) ; t
    LIT ( 0 ) ;
q
p expr ( ) { atom ( ) ; op ( ) ; dup ( ) ; s next ( ) ; atom ( ) ; emit ( ) ; n ( ) ; t drop ( ) ; q

r stmts ( ) ;
p stmt ( ) {
    tk ( ) ; ld ( ) ; LIT ( 3567 ) ; eq ( ) ; s
        next ( ) ; next ( ) ; expr ( ) ; next ( ) ; next ( ) ;
        d ( c ) ; emit ( ) ; here ( ) ; LIT ( 0 ) ; emit ( ) ; stmts ( ) ; here ( ) ; swap ( ) ; st ( ) ; next ( ) ; n ( ) ;
    t
    tk ( ) ; ld ( ) ; LIT ( 4585512800 ) ; eq ( ) ; s d ( n ) ; emit ( ) ; next ( ) ; next ( ) ; n ( ) ; t
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 61 ) ; eq ( ) ; s next ( ) ; expr ( ) ; LIT ( 8 ) ; add ( ) ; emitlit ( ) ; d ( f ) ; emit ( ) ; next ( ) ; n ( ) ; t
    LIT ( 16 ) ; add ( ) ; emit ( ) ; next ( ) ; next ( ) ; next ( ) ;
q
p stmts ( ) { tk ( ) ; ld ( ) ; LIT ( 125 ) ; eq ( ) ; zeq ( ) ; s stmt ( ) ; stmts ( ) ; t q
p top ( ) {
    tk ( ) ; ld ( ) ; s
        next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
        tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; s
            next ( ) ; next ( ) ;
            tk ( ) ; ld ( ) ; LIT ( 123 ) ; eq ( ) ; s
                d ( docol ) ; ld ( ) ; over ( ) ; LIT ( 16 ) ; add ( ) ; st ( ) ;
                here ( ) ; swap ( ) ; LIT ( 24 ) ; add ( ) ; st ( ) ;
                next ( ) ; stmts ( ) ; d ( n ) ; emit ( ) ; next ( ) ; top ( ) ; n ( ) ;
            t
        t
        drop ( ) ; next ( ) ; top ( ) ;
    t
q

p r0a ( ) { LIT ( 3810 ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; q
p r1a ( ) { LIT ( 3811 ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; q
p r2a ( ) { LIT ( 3812 ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; q
p r3a ( ) { LIT ( 3813 ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; q
p b_ld   ( ) { r0a ( ) ; ld ( ) ; ld ( ) ; r0a ( ) ; st ( ) ; q
p b_st   ( ) { r1a ( ) ; ld ( ) ; r0a ( ) ; ld ( ) ; st ( ) ; q
p b_sys  ( ) { r0a ( ) ; ld ( ) ; r1a ( ) ; ld ( ) ; r2a ( ) ; ld ( ) ; r3a ( ) ; ld ( ) ; sys ( ) ; r0a ( ) ; st ( ) ; q
p b_here ( ) { here ( ) ; r0a ( ) ; st ( ) ; q
p b_emit ( ) { r0a ( ) ; ld ( ) ; emit ( ) ; q
p b_xt   ( ) { r0a ( ) ; ld ( ) ; LIT ( 8 ) ; mul ( ) ; xtab ( ) ; ld ( ) ; add ( ) ; ld ( ) ; r0a ( ) ; st ( ) ; q
p b_exec ( ) { r0a ( ) ; ld ( ) ; exec ( ) ; q

p alias ( ) { over ( ) ; ld ( ) ; over ( ) ; LIT ( 16 ) ; add ( ) ; st ( ) ; swap ( ) ; LIT ( 8 ) ; add ( ) ; ld ( ) ; swap ( ) ; LIT ( 24 ) ; add ( ) ; st ( ) ; q
p xput  ( ) { LIT ( 8 ) ; mul ( ) ; xtab ( ) ; ld ( ) ; add ( ) ; st ( ) ; q
p initx ( ) {
    d ( docol ) ; ld ( ) ; LIT ( 0 ) ;  xput ( ) ; d ( n ) ;     LIT ( 1 ) ;  xput ( ) ;
    d ( d ) ;              LIT ( 2 ) ;  xput ( ) ; d ( c ) ;     LIT ( 3 ) ;  xput ( ) ;
    d ( b ) ;              LIT ( 4 ) ;  xput ( ) ; d ( e ) ;     LIT ( 5 ) ;  xput ( ) ;
    d ( f ) ;              LIT ( 6 ) ;  xput ( ) ; d ( g ) ;     LIT ( 7 ) ;  xput ( ) ;
    d ( h ) ;              LIT ( 8 ) ;  xput ( ) ; d ( i ) ;     LIT ( 9 ) ;  xput ( ) ;
    d ( j ) ;              LIT ( 10 ) ; xput ( ) ; d ( k ) ;     LIT ( 11 ) ; xput ( ) ;
    d ( l ) ;              LIT ( 12 ) ; xput ( ) ; d ( m ) ;     LIT ( 13 ) ; xput ( ) ;
    d ( sub ) ;            LIT ( 14 ) ; xput ( ) ; d ( or_ ) ;   LIT ( 15 ) ; xput ( ) ;
    d ( eq ) ;             LIT ( 16 ) ; xput ( ) ; d ( ldb ) ;   LIT ( 17 ) ; xput ( ) ;
    d ( div_ ) ;           LIT ( 18 ) ; xput ( ) ; d ( st_t ) ;  LIT ( 19 ) ; xput ( ) ;
    d ( stb_t ) ;          LIT ( 20 ) ; xput ( ) ; d ( noop ) ;  LIT ( 21 ) ; xput ( ) ;
    d ( b_ld ) ;   LIT ( 3628945 ) ;    sym ( ) ; alias ( ) ;
    d ( b_st ) ;   LIT ( 3629192 ) ;    sym ( ) ; alias ( ) ;
    d ( b_sys ) ;  LIT ( 119763616 ) ;  sym ( ) ; alias ( ) ;
    d ( b_here ) ; LIT ( 3951782309 ) ; sym ( ) ; alias ( ) ;
    d ( b_emit ) ; LIT ( 3951682928 ) ; sym ( ) ; alias ( ) ;
    d ( b_xt ) ;   LIT ( 3629357 ) ;    sym ( ) ; alias ( ) ;
    d ( b_exec ) ; LIT ( 3951694758 ) ; sym ( ) ; alias ( ) ;
q

p run ( ) {
    LIT ( 4194304 ) ; alloc ( ) ; syms ( ) ; st ( ) ;
    LIT ( 256 ) ;     alloc ( ) ; xtab ( ) ; st ( ) ;
    initx ( ) ;
    LIT ( 8 ) ; add ( ) ; dup ( ) ; LIT ( 8 ) ; add ( ) ; LIT ( 3613552 ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; st ( ) ;
    ld ( ) ; slurp ( ) ; tp ( ) ; st ( ) ; next ( ) ; top ( ) ;
    LIT ( 140659118 ) ; sym ( ) ; LIT ( 16 ) ; add ( ) ; exec ( ) ;
    LIT ( 0 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ;
q

MAIN ( run ) ;
