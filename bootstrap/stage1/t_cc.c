#include "fc.h"

p vars ( ) { a ( ) ; q
p drop ( ) { b ( ) ; q
p ld   ( ) { e ( ) ; q
p st   ( ) { f ( ) ; q
p add  ( ) { g ( ) ; q
p and_ ( ) { h ( ) ; q
p mul  ( ) { i ( ) ; q
p lt   ( ) { j ( ) ; q
p sys  ( ) { m ( ) ; q
p exec ( ) { o ( ) ; q

p dup ( ) {
    vars ( ) ; LIT ( 48 ) ; g ( ) ; f ( ) ;
    vars ( ) ; LIT ( 48 ) ; g ( ) ; e ( ) ;
    vars ( ) ; LIT ( 48 ) ; g ( ) ; e ( ) ;
q
p swap ( ) {
    vars ( ) ; LIT ( 32 ) ; add ( ) ; st ( ) ;
    vars ( ) ; LIT ( 40 ) ; add ( ) ; st ( ) ;
    vars ( ) ; LIT ( 32 ) ; add ( ) ; ld ( ) ;
    vars ( ) ; LIT ( 40 ) ; add ( ) ; ld ( ) ;
q
p over ( ) { k ( ) ; dup ( ) ; l ( ) ; swap ( ) ; q
p here ( ) { vars ( ) ; ld ( ) ; q
p emit ( ) { here ( ) ; st ( ) ; here ( ) ; LIT ( 8 ) ; add ( ) ; vars ( ) ; st ( ) ; q

p sub  ( ) { LIT ( 18446744073709551615 ) ; mul ( ) ; add ( ) ; q
p zeq  ( ) { s LIT ( 0 ) ; n ( ) ; t LIT ( 1 ) ; q
p eq   ( ) { sub ( ) ; zeq ( ) ; q
p or_  ( ) { over ( ) ; over ( ) ; and_ ( ) ; k ( ) ; add ( ) ; l ( ) ; sub ( ) ; q
p in   ( ) { k ( ) ; over ( ) ; swap ( ) ; lt ( ) ; zeq ( ) ; swap ( ) ; l ( ) ; lt ( ) ; and_ ( ) ; q
p ldb  ( ) { e ( ) ; LIT ( 255 ) ; h ( ) ; q
p stb  ( ) {
    dup ( ) ; e ( ) ; LIT ( 18446744073709551360 ) ; h ( ) ;
    swap ( ) ; k ( ) ; swap ( ) ; LIT ( 255 ) ; h ( ) ; g ( ) ; l ( ) ; f ( ) ;
q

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

p alloc ( ) { LIT ( 5 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ; q
p slurp_lp ( ) {
    over ( ) ; over ( ) ; k ( ) ; k ( ) ; LIT ( 1 ) ; l ( ) ; l ( ) ; LIT ( 1048576 ) ; sys ( ) ;
    dup ( ) ; LIT ( 0 ) ; swap ( ) ; lt ( ) ; s add ( ) ; slurp_lp ( ) ; n ( ) ; t
q
p slurp ( ) {
    LIT ( 3 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ;
    LIT ( 16777216 ) ; alloc ( ) ; dup ( ) ; k ( ) ;
    slurp_lp ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; l ( ) ;
q

p tp   ( ) { vars ( ) ; LIT ( 80 ) ;  add ( ) ; q
p tk   ( ) { vars ( ) ; LIT ( 88 ) ;  add ( ) ; q
p tv   ( ) { vars ( ) ; LIT ( 96 ) ;  add ( ) ; q
p syms ( ) { vars ( ) ; LIT ( 104 ) ; add ( ) ; q
p rets ( ) { vars ( ) ; LIT ( 112 ) ; add ( ) ; q
p sv   ( ) { vars ( ) ; LIT ( 120 ) ; add ( ) ; q
p nsv  ( ) { vars ( ) ; LIT ( 128 ) ; add ( ) ; q
p fe   ( ) { vars ( ) ; LIT ( 136 ) ; add ( ) ; q
p tptr ( ) { vars ( ) ; LIT ( 144 ) ; add ( ) ; q
p tlen ( ) { vars ( ) ; LIT ( 152 ) ; add ( ) ; q

p k_start  ( ) { LIT ( 495873782388 ) ;    q
p k_ld     ( ) { LIT ( 27748 ) ;           q
p k_st     ( ) { LIT ( 29556 ) ;           q
p k_ldb    ( ) { LIT ( 7103586 ) ;         q
p k_stb    ( ) { LIT ( 7566434 ) ;         q
p k_sys    ( ) { LIT ( 7567731 ) ;         q
p k_long   ( ) { LIT ( 1819242087 ) ;      q
p k_if     ( ) { LIT ( 26982 ) ;           q
p k_else   ( ) { LIT ( 1701606245 ) ;      q
p k_while  ( ) { LIT ( 512852847717 ) ;    q
p k_return ( ) { LIT ( 125780071117422 ) ; q
p k_S      ( ) { LIT ( 83 ) ;              q
p k_argv   ( ) { LIT ( 1634887542 ) ;      q
p is_kw    ( ) { tv ( ) ; ld ( ) ; eq ( ) ; tlen ( ) ; ld ( ) ; LIT ( 9 ) ; lt ( ) ; and_ ( ) ; tk ( ) ; ld ( ) ; LIT ( 3 ) ; eq ( ) ; and_ ( ) ; q

p ch  ( ) { tp ( ) ; ld ( ) ; ldb ( ) ; q
p adv ( ) { tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; tp ( ) ; st ( ) ; q
p idch ( ) {
    dup ( ) ;  LIT ( 48 ) ; LIT ( 58 ) ;  in ( ) ;
    over ( ) ; LIT ( 65 ) ; LIT ( 91 ) ;  in ( ) ; or_ ( ) ;
    over ( ) ; LIT ( 97 ) ; LIT ( 123 ) ; in ( ) ; or_ ( ) ;
    swap ( ) ; LIT ( 95 ) ; eq ( ) ;      or_ ( ) ;
q
p skipline ( ) {
    ch ( ) ; dup ( ) ; LIT ( 10 ) ; eq ( ) ; swap ( ) ; zeq ( ) ; or_ ( ) ; zeq ( ) ;
    s adv ( ) ; skipline ( ) ; t
q
p num_lp ( ) {
    ch ( ) ; LIT ( 48 ) ; LIT ( 58 ) ; in ( ) ;
    s LIT ( 10 ) ; mul ( ) ; ch ( ) ; LIT ( 48 ) ; sub ( ) ; add ( ) ; adv ( ) ; num_lp ( ) ; t
q
p num ( ) { LIT ( 0 ) ; num_lp ( ) ; tv ( ) ; st ( ) ; LIT ( 1 ) ; tk ( ) ; st ( ) ; q
p str_lp ( ) { ch ( ) ; LIT ( 34 ) ; eq ( ) ; zeq ( ) ; s adv ( ) ; str_lp ( ) ; t q
p str ( ) {
    adv ( ) ; tp ( ) ; ld ( ) ; tv ( ) ; st ( ) ;
    str_lp ( ) ; LIT ( 0 ) ; tp ( ) ; ld ( ) ; stb ( ) ; adv ( ) ;
    LIT ( 2 ) ; tk ( ) ; st ( ) ;
q
p name_lp ( ) {
    ch ( ) ; idch ( ) ;
    s LIT ( 256 ) ; mul ( ) ; ch ( ) ; add ( ) ; adv ( ) ; name_lp ( ) ; t
q
p name ( ) {
    tp ( ) ; ld ( ) ; tptr ( ) ; st ( ) ;
    LIT ( 0 ) ; name_lp ( ) ; tv ( ) ; st ( ) ;
    tp ( ) ; ld ( ) ; tptr ( ) ; ld ( ) ; sub ( ) ; tlen ( ) ; st ( ) ;
    LIT ( 3 ) ; tk ( ) ; st ( ) ;
q

p next ( ) {
    ch ( ) ; zeq ( ) ; s LIT ( 0 ) ; tk ( ) ; st ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 33 ) ; lt ( ) ; s adv ( ) ; next ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 35 ) ; eq ( ) ; s skipline ( ) ; next ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 47 ) ; eq ( ) ; tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; ldb ( ) ; LIT ( 47 ) ; eq ( ) ; and_ ( ) ;
        s skipline ( ) ; next ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 48 ) ; LIT ( 58 ) ; in ( ) ; s num ( ) ; n ( ) ; t
    ch ( ) ; LIT ( 39 ) ; eq ( ) ; s
        tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; ldb ( ) ; tv ( ) ; st ( ) ;
        tp ( ) ; ld ( ) ; LIT ( 3 ) ; add ( ) ; tp ( ) ; st ( ) ;
        LIT ( 1 ) ; tk ( ) ; st ( ) ; n ( ) ;
    t
    ch ( ) ; LIT ( 34 ) ; eq ( ) ; s str ( ) ; n ( ) ; t
    ch ( ) ; idch ( ) ; s name ( ) ; n ( ) ; t
    ch ( ) ; tk ( ) ; st ( ) ; LIT ( 0 ) ; tv ( ) ; st ( ) ; adv ( ) ;
q

p streq_lp ( ) {
    dup ( ) ; zeq ( ) ; s drop ( ) ; drop ( ) ; drop ( ) ; LIT ( 1 ) ; n ( ) ; t
    k ( ) ; over ( ) ; ldb ( ) ; over ( ) ; ldb ( ) ; eq ( ) ; zeq ( ) ;
    s l ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; LIT ( 0 ) ; n ( ) ; t
    LIT ( 1 ) ; add ( ) ; swap ( ) ; LIT ( 1 ) ; add ( ) ; swap ( ) ;
    l ( ) ; LIT ( 1 ) ; sub ( ) ; streq_lp ( ) ;
q
p sym_eq ( ) {
    tlen ( ) ; ld ( ) ; LIT ( 9 ) ; lt ( ) ; s
        over ( ) ; over ( ) ; ld ( ) ; eq ( ) ;
        over ( ) ; LIT ( 40 ) ; add ( ) ; ld ( ) ; zeq ( ) ; and_ ( ) ; n ( ) ;
    t
    dup ( ) ; LIT ( 40 ) ; add ( ) ; ld ( ) ; tlen ( ) ; ld ( ) ; eq ( ) ; zeq ( ) ;
    s LIT ( 0 ) ; n ( ) ; t
    dup ( ) ; LIT ( 32 ) ; add ( ) ; ld ( ) ; tptr ( ) ; ld ( ) ; tlen ( ) ; ld ( ) ; streq_lp ( ) ;
q
p sym_lp ( ) {
    dup ( ) ; ld ( ) ; zeq ( ) ; s
        over ( ) ; over ( ) ; st ( ) ;
        LIT ( 8 ) ; tlen ( ) ; ld ( ) ; lt ( ) ; s
            tptr ( ) ; ld ( ) ; over ( ) ; LIT ( 32 ) ; add ( ) ; st ( ) ;
            tlen ( ) ; ld ( ) ; over ( ) ; LIT ( 40 ) ; add ( ) ; st ( ) ;
        t
        n ( ) ;
    t
    sym_eq ( ) ; zeq ( ) ; s LIT ( 64 ) ; add ( ) ; sym_lp ( ) ; t
q
p sym ( ) {
    dup ( ) ; LIT ( 65535 ) ; and_ ( ) ; LIT ( 64 ) ; mul ( ) ; syms ( ) ; ld ( ) ; add ( ) ;
    sym_lp ( ) ; swap ( ) ; drop ( ) ;
q

p emitlit ( ) { d ( d ) ; emit ( ) ; emit ( ) ; q
p emitjmp ( ) { LIT ( 0 ) ; emitlit ( ) ; d ( c ) ; emit ( ) ; q
p mark    ( ) { here ( ) ; LIT ( 0 ) ; emit ( ) ; q
p resolve ( ) { here ( ) ; swap ( ) ; st ( ) ; q

r expr ( ) ;
p call_lp ( ) {
    tk ( ) ; ld ( ) ; LIT ( 41 ) ; eq ( ) ; zeq ( ) ; s
        expr ( ) ; tk ( ) ; ld ( ) ; LIT ( 44 ) ; eq ( ) ; s next ( ) ; t call_lp ( ) ;
    t
q
p call ( ) { next ( ) ; call_lp ( ) ; next ( ) ; LIT ( 16 ) ; add ( ) ; emit ( ) ; q

p unary ( ) {
    tk ( ) ; ld ( ) ; LIT ( 1 ) ; eq ( ) ; tk ( ) ; ld ( ) ; LIT ( 2 ) ; eq ( ) ; or_ ( ) ;
        s tv ( ) ; ld ( ) ; emitlit ( ) ; next ( ) ; n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; s next ( ) ; expr ( ) ; next ( ) ; n ( ) ; t
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; s call ( ) ; n ( ) ; t
    LIT ( 8 ) ; add ( ) ; emitlit ( ) ; d ( e ) ; emit ( ) ;
q

p op ( ) {
    tk ( ) ; ld ( ) ; LIT ( 43 ) ;  eq ( ) ; s d ( g ) ;    n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 45 ) ;  eq ( ) ; s d ( sub ) ;  n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 42 ) ;  eq ( ) ; s d ( i ) ;    n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 47 ) ;  eq ( ) ; s d ( div_ ) ; n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 38 ) ;  eq ( ) ; s d ( h ) ;    n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 124 ) ; eq ( ) ; s d ( or_ ) ;  n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 60 ) ;  eq ( ) ; s d ( j ) ;    n ( ) ; t
    tk ( ) ; ld ( ) ; LIT ( 61 ) ;  eq ( ) ; s next ( ) ; d ( eq ) ; n ( ) ; t
    LIT ( 0 ) ;
q

p expr ( ) { unary ( ) ; op ( ) ; dup ( ) ; s next ( ) ; unary ( ) ; emit ( ) ; n ( ) ; t drop ( ) ; q

r stmt ( ) ;
p block_lp ( ) { tk ( ) ; ld ( ) ; LIT ( 125 ) ; eq ( ) ; zeq ( ) ; s stmt ( ) ; block_lp ( ) ; t q
p ret_val  ( ) { tk ( ) ; ld ( ) ; LIT ( 59 ) ;  eq ( ) ; s LIT ( 0 ) ; emitlit ( ) ; n ( ) ; t expr ( ) ; q

p stmt ( ) {
    tk ( ) ; ld ( ) ; LIT ( 123 ) ; eq ( ) ; s next ( ) ; block_lp ( ) ; next ( ) ; n ( ) ; t
    k_if ( ) ; is_kw ( ) ; s
        next ( ) ; unary ( ) ; d ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        k_else ( ) ; is_kw ( ) ; s
            next ( ) ; emitjmp ( ) ; mark ( ) ; swap ( ) ; resolve ( ) ; stmt ( ) ;
        t
        resolve ( ) ; n ( ) ;
    t
    k_while ( ) ; is_kw ( ) ; s
        next ( ) ; here ( ) ; unary ( ) ; d ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        emitjmp ( ) ; swap ( ) ; emit ( ) ; resolve ( ) ; n ( ) ;
    t
    k_return ( ) ; is_kw ( ) ; s
        next ( ) ; ret_val ( ) ;
        emitjmp ( ) ; here ( ) ; rets ( ) ; ld ( ) ; emit ( ) ; rets ( ) ; st ( ) ; next ( ) ; n ( ) ;
    t
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 61 ) ; eq ( ) ;
        s next ( ) ; expr ( ) ; LIT ( 8 ) ; add ( ) ; emitlit ( ) ; d ( f ) ; emit ( ) ; next ( ) ; n ( ) ; t
    call ( ) ; d ( b ) ; emit ( ) ; next ( ) ;
q

p save ( ) {
    over ( ) ; sv ( ) ; ld ( ) ; nsv ( ) ; ld ( ) ; LIT ( 8 ) ; mul ( ) ; add ( ) ; st ( ) ;
    nsv ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; nsv ( ) ; st ( ) ;
    swap ( ) ; LIT ( 8 ) ; add ( ) ; dup ( ) ; emitlit ( ) ; d ( e ) ; emit ( ) ; d ( k ) ; emit ( ) ;
    swap ( ) ; s LIT ( 0 ) ; emitlit ( ) ; t emitlit ( ) ; d ( f ) ; emit ( ) ;
q

p restore_lp ( ) {
    dup ( ) ; s
        LIT ( 1 ) ; sub ( ) ; dup ( ) ; LIT ( 8 ) ; mul ( ) ; sv ( ) ; ld ( ) ; add ( ) ; ld ( ) ;
        LIT ( 8 ) ; add ( ) ; d ( l ) ; emit ( ) ; emitlit ( ) ; d ( f ) ; emit ( ) ; restore_lp ( ) ;
    t
q
p restore    ( ) { nsv ( ) ; ld ( ) ; restore_lp ( ) ; drop ( ) ; q
p fixrets_lp ( ) { dup ( ) ; s dup ( ) ; ld ( ) ; swap ( ) ; here ( ) ; swap ( ) ; st ( ) ; fixrets_lp ( ) ; t q
p fixrets    ( ) { rets ( ) ; ld ( ) ; fixrets_lp ( ) ; drop ( ) ; q
p docol      ( ) { q

p args_lp ( ) {
    tk ( ) ; ld ( ) ; LIT ( 41 ) ; eq ( ) ; zeq ( ) ; s
        next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; swap ( ) ; LIT ( 1 ) ; add ( ) ; next ( ) ;
        tk ( ) ; ld ( ) ; LIT ( 44 ) ; eq ( ) ; s next ( ) ; t args_lp ( ) ;
    t
q
p drop_lp ( ) { dup ( ) ; s swap ( ) ; drop ( ) ; LIT ( 1 ) ; sub ( ) ; drop_lp ( ) ; t q
p save_lp ( ) { dup ( ) ; s swap ( ) ; LIT ( 0 ) ; save ( ) ; LIT ( 1 ) ; sub ( ) ; save_lp ( ) ; t q
p loc_lp  ( ) {
    k_long ( ) ; is_kw ( ) ; s
        next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; LIT ( 1 ) ; save ( ) ; next ( ) ; next ( ) ; loc_lp ( ) ;
    t
q

p fn ( ) {
    fe ( ) ; st ( ) ; LIT ( 0 ) ; nsv ( ) ; st ( ) ; LIT ( 0 ) ; rets ( ) ; st ( ) ; next ( ) ;
    LIT ( 0 ) ; args_lp ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 59 ) ; eq ( ) ; s drop_lp ( ) ; drop ( ) ; next ( ) ; n ( ) ; t
    d ( docol ) ; ld ( ) ; fe ( ) ; ld ( ) ; LIT ( 16 ) ; add ( ) ; st ( ) ;
    here ( ) ; fe ( ) ; ld ( ) ; LIT ( 24 ) ; add ( ) ; st ( ) ;
    save_lp ( ) ; drop ( ) ; next ( ) ;
    loc_lp ( ) ; block_lp ( ) ;
    LIT ( 0 ) ; emitlit ( ) ; fixrets ( ) ; restore ( ) ; d ( n ) ; emit ( ) ; next ( ) ;
q

p top_item ( ) { tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; s fn ( ) ; n ( ) ; t drop ( ) ; next ( ) ; q
p top      ( ) { tk ( ) ; ld ( ) ; s next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ; top_item ( ) ; top ( ) ; t q

p st_t  ( ) { dup ( ) ; k ( ) ; swap ( ) ; st ( ) ; l ( ) ; q
p stb_t ( ) { dup ( ) ; k ( ) ; swap ( ) ; stb ( ) ; l ( ) ; q
p noop  ( ) { q
p alias ( ) {
    over ( ) ; ld ( ) ; over ( ) ; LIT ( 16 ) ; add ( ) ; st ( ) ;
    swap ( ) ; LIT ( 8 ) ; add ( ) ; ld ( ) ; swap ( ) ; LIT ( 24 ) ; add ( ) ; st ( ) ;
q

p builtins ( ) {
    d ( e ) ;     k_ld  ( ) ; sym ( ) ; alias ( ) ;
    d ( st_t ) ;  k_st  ( ) ; sym ( ) ; alias ( ) ;
    d ( ldb ) ;   k_ldb ( ) ; sym ( ) ; alias ( ) ;
    d ( stb_t ) ; k_stb ( ) ; sym ( ) ; alias ( ) ;
    d ( noop ) ;  k_S   ( ) ; sym ( ) ; alias ( ) ;
    d ( m ) ;     k_sys ( ) ; sym ( ) ; alias ( ) ;
q

p run ( ) {
    LIT ( 4259840 ) ; alloc ( ) ; syms ( ) ; st ( ) ;
    LIT ( 65536 ) ;   alloc ( ) ; sv ( ) ;   st ( ) ;
    builtins ( ) ;
    LIT ( 8 ) ; add ( ) ; dup ( ) ; k_argv ( ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; st ( ) ;
    ld ( ) ; slurp ( ) ; tp ( ) ; st ( ) ; next ( ) ; top ( ) ;
    LIT ( 0 ) ; tlen ( ) ; st ( ) ; k_start ( ) ; sym ( ) ; LIT ( 16 ) ; add ( ) ; exec ( ) ;
    LIT ( 0 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ;
q

MAIN ( run ) ;
