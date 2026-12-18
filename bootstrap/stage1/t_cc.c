#include "fc.h"

n vars ( ) { a ( ) ; o n drop ( ) { b ( ) ; o n ld ( ) { d ( ) ; o n st ( ) { e ( ) ; o
n add ( ) { f ( ) ; o n and_ ( ) { g ( ) ; o n mul ( ) { h ( ) ; o n lt ( ) { i ( ) ; o n sys ( ) { l ( ) ; o
n dup ( ) { vars ( ) ; N ( 48 ) ; f ( ) ; e ( ) ; vars ( ) ; N ( 48 ) ; f ( ) ; d ( ) ; vars ( ) ; N ( 48 ) ; f ( ) ; d ( ) ; o

#ifdef SEED0
n r ( ) { k ( ) ; a ( ) ; N ( 48 ) ; f ( ) ; e ( ) ; a ( ) ; N ( 48 ) ; f ( ) ; d ( ) ; N ( 8 ) ; f ( ) ; j ( ) ; a ( ) ; N ( 48 ) ; f ( ) ; d ( ) ; d ( ) ; o
n jmp ( ) { k ( ) ; d ( ) ; j ( ) ; o
n go ( ) { m ( ) ; o
n exec ( ) { r ( go ) ; N ( 8 ) ; add ( ) ; ld ( ) ; st ( ) ; go ( ) ; o
#endif

n swap ( ) { vars ( ) ; N ( 32 ) ; add ( ) ; st ( ) ; vars ( ) ; N ( 40 ) ; add ( ) ; st ( ) ; vars ( ) ; N ( 32 ) ; add ( ) ; ld ( ) ; vars ( ) ; N ( 40 ) ; add ( ) ; ld ( ) ; o
n over ( ) { j ( ) ; dup ( ) ; k ( ) ; swap ( ) ; o
n here ( ) { vars ( ) ; ld ( ) ; o
n emit ( ) { here ( ) ; st ( ) ; here ( ) ; N ( 8 ) ; add ( ) ; vars ( ) ; st ( ) ; o
#ifdef SEED0
n p ( ) { r ( c ) ; emit ( ) ; here ( ) ; N ( 0 ) ; emit ( ) ; o
n q ( ) { here ( ) ; swap ( ) ; st ( ) ; o
N ( 10 ) ; a ( ) ; N ( 4197912 ) ; f ( ) ; e ( ) ;
N ( 10 ) ; a ( ) ; N ( 4197944 ) ; f ( ) ; e ( ) ;
#endif

n sub ( ) { N ( 18446744073709551615 ) ; mul ( ) ; add ( ) ; o
n zeq ( ) { p N ( 0 ) ; m ( ) ; q N ( 1 ) ; o
n eq ( ) { sub ( ) ; zeq ( ) ; o
n or_ ( ) { over ( ) ; over ( ) ; and_ ( ) ; j ( ) ; add ( ) ; k ( ) ; sub ( ) ; o
n in ( ) { j ( ) ; over ( ) ; swap ( ) ; lt ( ) ; zeq ( ) ; swap ( ) ; k ( ) ; lt ( ) ; and_ ( ) ; o
n ldb ( ) { d ( ) ; N ( 255 ) ; g ( ) ; o
n stb ( ) { dup ( ) ; d ( ) ; N ( 18446744073709551360 ) ; g ( ) ; swap ( ) ; j ( ) ; swap ( ) ; N ( 255 ) ; g ( ) ; f ( ) ; k ( ) ; e ( ) ; o

n abs_ ( ) { dup ( ) ; N ( 0 ) ; lt ( ) ; p N ( 0 ) ; swap ( ) ; sub ( ) ; q o
n udiv_rec ( ) {
    over ( ) ; over ( ) ; lt ( ) ; p drop ( ) ; N ( 0 ) ; m ( ) ; q
    dup ( ) ; j ( ) ; dup ( ) ; add ( ) ;
    dup ( ) ; N ( 0 ) ; lt ( ) ; p drop ( ) ; k ( ) ; sub ( ) ; N ( 1 ) ; m ( ) ; q
    udiv_rec ( ) ; dup ( ) ; add ( ) ; swap ( ) ; k ( ) ;
    over ( ) ; over ( ) ; lt ( ) ; p drop ( ) ; swap ( ) ; m ( ) ; q
    sub ( ) ; swap ( ) ; N ( 1 ) ; add ( ) ;
o
n div_ ( ) {
    over ( ) ; N ( 0 ) ; lt ( ) ; over ( ) ; N ( 0 ) ; lt ( ) ; eq ( ) ; zeq ( ) ; j ( ) ;
    abs_ ( ) ; swap ( ) ; abs_ ( ) ; swap ( ) ; udiv_rec ( ) ; swap ( ) ; drop ( ) ;
    k ( ) ; p N ( 0 ) ; swap ( ) ; sub ( ) ; q
o

n alloc ( ) { N ( 5 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ; o
n slurp_lp ( ) { over ( ) ; over ( ) ; j ( ) ; j ( ) ; N ( 1 ) ; k ( ) ; k ( ) ; N ( 1048576 ) ; sys ( ) ; dup ( ) ; N ( 0 ) ; swap ( ) ; lt ( ) ; p add ( ) ; slurp_lp ( ) ; m ( ) ; q o
n slurp ( ) { N ( 3 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ; N ( 16777216 ) ; alloc ( ) ; dup ( ) ; j ( ) ; slurp_lp ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; k ( ) ; o

n tp ( ) { vars ( ) ; N ( 80 ) ; add ( ) ; o
n tk ( ) { vars ( ) ; N ( 88 ) ; add ( ) ; o
n tv ( ) { vars ( ) ; N ( 96 ) ; add ( ) ; o
n syms ( ) { vars ( ) ; N ( 104 ) ; add ( ) ; o
n rets ( ) { vars ( ) ; N ( 112 ) ; add ( ) ; o
n sv ( ) { vars ( ) ; N ( 120 ) ; add ( ) ; o
n nsv ( ) { vars ( ) ; N ( 128 ) ; add ( ) ; o
n fe ( ) { vars ( ) ; N ( 136 ) ; add ( ) ; o

n ch ( ) { tp ( ) ; ld ( ) ; ldb ( ) ; o
n adv ( ) { tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; tp ( ) ; st ( ) ; o
n idch ( ) { dup ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; over ( ) ; N ( 65 ) ; N ( 91 ) ; in ( ) ; or_ ( ) ; over ( ) ; N ( 97 ) ; N ( 123 ) ; in ( ) ; or_ ( ) ; swap ( ) ; N ( 95 ) ; eq ( ) ; or_ ( ) ; o
n skipline ( ) { ch ( ) ; dup ( ) ; N ( 10 ) ; eq ( ) ; swap ( ) ; zeq ( ) ; or_ ( ) ; zeq ( ) ; p adv ( ) ; skipline ( ) ; q o
n num_lp ( ) { ch ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; p N ( 10 ) ; mul ( ) ; ch ( ) ; N ( 48 ) ; sub ( ) ; add ( ) ; adv ( ) ; num_lp ( ) ; q o
n num ( ) { N ( 0 ) ; num_lp ( ) ; tv ( ) ; st ( ) ; N ( 1 ) ; tk ( ) ; st ( ) ; o
n str_lp ( ) { ch ( ) ; N ( 34 ) ; eq ( ) ; zeq ( ) ; p adv ( ) ; str_lp ( ) ; q o
n str ( ) { adv ( ) ; tp ( ) ; ld ( ) ; tv ( ) ; st ( ) ; str_lp ( ) ; N ( 0 ) ; tp ( ) ; ld ( ) ; stb ( ) ; adv ( ) ; N ( 2 ) ; tk ( ) ; st ( ) ; o
n name_lp ( ) { ch ( ) ; idch ( ) ; p N ( 1099511628211 ) ; mul ( ) ; ch ( ) ; add ( ) ; adv ( ) ; name_lp ( ) ; q o
n name ( ) { N ( 0 ) ; name_lp ( ) ; tv ( ) ; st ( ) ; N ( 3 ) ; tk ( ) ; st ( ) ; o

n next ( ) {
    ch ( ) ; zeq ( ) ; p N ( 0 ) ; tk ( ) ; st ( ) ; m ( ) ; q
    ch ( ) ; N ( 33 ) ; lt ( ) ; p adv ( ) ; next ( ) ; m ( ) ; q
    ch ( ) ; N ( 35 ) ; eq ( ) ; p skipline ( ) ; next ( ) ; m ( ) ; q
    ch ( ) ; N ( 47 ) ; eq ( ) ; tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; ldb ( ) ; N ( 47 ) ; eq ( ) ; and_ ( ) ; p skipline ( ) ; next ( ) ; m ( ) ; q
    ch ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; p num ( ) ; m ( ) ; q
    ch ( ) ; N ( 39 ) ; eq ( ) ; p tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; ldb ( ) ; tv ( ) ; st ( ) ; tp ( ) ; ld ( ) ; N ( 3 ) ; add ( ) ; tp ( ) ; st ( ) ; N ( 1 ) ; tk ( ) ; st ( ) ; m ( ) ; q
    ch ( ) ; N ( 34 ) ; eq ( ) ; p str ( ) ; m ( ) ; q
    ch ( ) ; idch ( ) ; p name ( ) ; m ( ) ; q
    ch ( ) ; tk ( ) ; st ( ) ; N ( 0 ) ; tv ( ) ; st ( ) ; adv ( ) ;
o

n sym_lp ( ) { dup ( ) ; ld ( ) ; zeq ( ) ; p over ( ) ; over ( ) ; st ( ) ; q over ( ) ; over ( ) ; ld ( ) ; eq ( ) ; zeq ( ) ; p N ( 32 ) ; add ( ) ; sym_lp ( ) ; q o
n sym ( ) { dup ( ) ; N ( 65535 ) ; and_ ( ) ; N ( 32 ) ; mul ( ) ; syms ( ) ; ld ( ) ; add ( ) ; sym_lp ( ) ; swap ( ) ; drop ( ) ; o

n emitlit ( ) { r ( r ) ; emit ( ) ; emit ( ) ; o
n mark ( ) { here ( ) ; N ( 0 ) ; emit ( ) ; o
n resolve ( ) { here ( ) ; swap ( ) ; st ( ) ; o

#ifdef SEED0
n expr ( ) { o
#endif
n call_lp ( ) { tk ( ) ; ld ( ) ; N ( 41 ) ; eq ( ) ; zeq ( ) ; p expr ( ) ; tk ( ) ; ld ( ) ; N ( 44 ) ; eq ( ) ; p next ( ) ; q call_lp ( ) ; q o
n call ( ) { next ( ) ; call_lp ( ) ; next ( ) ; N ( 16 ) ; add ( ) ; emit ( ) ; o

n unary ( ) {
    tk ( ) ; ld ( ) ; N ( 1 ) ; eq ( ) ; tk ( ) ; ld ( ) ; N ( 2 ) ; eq ( ) ; or_ ( ) ; p tv ( ) ; ld ( ) ; emitlit ( ) ; next ( ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; p next ( ) ; expr ( ) ; next ( ) ; m ( ) ; q
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; p call ( ) ; m ( ) ; q
    N ( 8 ) ; add ( ) ; emitlit ( ) ; r ( d ) ; emit ( ) ;
o

n op ( ) {
    tk ( ) ; ld ( ) ; N ( 43 ) ; eq ( ) ; p r ( f ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 45 ) ; eq ( ) ; p r ( sub ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 42 ) ; eq ( ) ; p r ( h ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 47 ) ; eq ( ) ; p r ( div_ ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 38 ) ; eq ( ) ; p r ( g ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 124 ) ; eq ( ) ; p r ( or_ ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 60 ) ; eq ( ) ; p r ( i ) ; m ( ) ; q
    tk ( ) ; ld ( ) ; N ( 61 ) ; eq ( ) ; p next ( ) ; r ( eq ) ; m ( ) ; q
    N ( 0 ) ;
o

n expr ( ) { unary ( ) ; op ( ) ; dup ( ) ; p next ( ) ; unary ( ) ; emit ( ) ; m ( ) ; q drop ( ) ; o

#ifdef SEED0
n stmt ( ) { o
#endif
n block_lp ( ) { tk ( ) ; ld ( ) ; N ( 125 ) ; eq ( ) ; zeq ( ) ; p stmt ( ) ; block_lp ( ) ; q o
n ret_val ( ) { tk ( ) ; ld ( ) ; N ( 59 ) ; eq ( ) ; p N ( 0 ) ; emitlit ( ) ; m ( ) ; q expr ( ) ; o

n stmt ( ) {
    tk ( ) ; ld ( ) ; N ( 123 ) ; eq ( ) ; p next ( ) ; block_lp ( ) ; next ( ) ; m ( ) ; q
    tv ( ) ; ld ( ) ; N ( 115448720962257 ) ; eq ( ) ; p
        next ( ) ; unary ( ) ; r ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        tv ( ) ; ld ( ) ; N ( 7803895936660279953 ) ; eq ( ) ; p
            next ( ) ; r ( jmp ) ; emit ( ) ; mark ( ) ; swap ( ) ; resolve ( ) ; stmt ( ) ;
        q
        resolve ( ) ; m ( ) ;
    q
    tv ( ) ; ld ( ) ; N ( 16412579264062947481 ) ; eq ( ) ; p
        next ( ) ; here ( ) ; unary ( ) ; r ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        r ( jmp ) ; emit ( ) ; swap ( ) ; emit ( ) ; resolve ( ) ; m ( ) ;
    q
    tv ( ) ; ld ( ) ; N ( 12835492275173899944 ) ; eq ( ) ; p
        next ( ) ; ret_val ( ) ;
        r ( jmp ) ; emit ( ) ; here ( ) ; rets ( ) ; ld ( ) ; emit ( ) ; rets ( ) ; st ( ) ; next ( ) ; m ( ) ;
    q
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 61 ) ; eq ( ) ; p next ( ) ; expr ( ) ; N ( 8 ) ; add ( ) ; emitlit ( ) ; r ( e ) ; emit ( ) ; next ( ) ; m ( ) ; q
    call ( ) ; r ( b ) ; emit ( ) ; next ( ) ;
o

n save ( ) {
    over ( ) ; sv ( ) ; ld ( ) ; nsv ( ) ; ld ( ) ; N ( 8 ) ; mul ( ) ; add ( ) ; st ( ) ;
    nsv ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; nsv ( ) ; st ( ) ;
    swap ( ) ; N ( 8 ) ; add ( ) ; dup ( ) ; emitlit ( ) ; r ( d ) ; emit ( ) ; r ( j ) ; emit ( ) ;
    swap ( ) ; p N ( 0 ) ; emitlit ( ) ; q emitlit ( ) ; r ( e ) ; emit ( ) ;
o

n restore_lp ( ) { dup ( ) ; p N ( 1 ) ; sub ( ) ; dup ( ) ; N ( 8 ) ; mul ( ) ; sv ( ) ; ld ( ) ; add ( ) ; ld ( ) ; N ( 8 ) ; add ( ) ; r ( k ) ; emit ( ) ; emitlit ( ) ; r ( e ) ; emit ( ) ; restore_lp ( ) ; q o
n restore ( ) { nsv ( ) ; ld ( ) ; restore_lp ( ) ; drop ( ) ; o
n fixrets_lp ( ) { dup ( ) ; p dup ( ) ; ld ( ) ; swap ( ) ; here ( ) ; swap ( ) ; st ( ) ; fixrets_lp ( ) ; q o
n fixrets ( ) { rets ( ) ; ld ( ) ; fixrets_lp ( ) ; drop ( ) ; o
n docol ( ) { o

n args_lp ( ) { tk ( ) ; ld ( ) ; N ( 41 ) ; eq ( ) ; zeq ( ) ; p next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; swap ( ) ; N ( 1 ) ; add ( ) ; next ( ) ; tk ( ) ; ld ( ) ; N ( 44 ) ; eq ( ) ; p next ( ) ; q args_lp ( ) ; q o
n drop_lp ( ) { dup ( ) ; p swap ( ) ; drop ( ) ; N ( 1 ) ; sub ( ) ; drop_lp ( ) ; q o
n save_lp ( ) { dup ( ) ; p swap ( ) ; N ( 0 ) ; save ( ) ; N ( 1 ) ; sub ( ) ; save_lp ( ) ; q o
n loc_lp ( ) { tv ( ) ; ld ( ) ; N ( 12175917008111577660 ) ; eq ( ) ; p next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; N ( 1 ) ; save ( ) ; next ( ) ; next ( ) ; loc_lp ( ) ; q o

n fn ( ) {
    fe ( ) ; st ( ) ; N ( 0 ) ; nsv ( ) ; st ( ) ; N ( 0 ) ; rets ( ) ; st ( ) ; next ( ) ;
    N ( 0 ) ; args_lp ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 59 ) ; eq ( ) ; p drop_lp ( ) ; drop ( ) ; next ( ) ; m ( ) ; q
    r ( docol ) ; ld ( ) ; fe ( ) ; ld ( ) ; N ( 16 ) ; add ( ) ; st ( ) ;
    here ( ) ; fe ( ) ; ld ( ) ; N ( 24 ) ; add ( ) ; st ( ) ;
    save_lp ( ) ; drop ( ) ; next ( ) ;
    loc_lp ( ) ; block_lp ( ) ;
    N ( 0 ) ; emitlit ( ) ; fixrets ( ) ; restore ( ) ; r ( m ) ; emit ( ) ; next ( ) ;
o

n top_item ( ) { tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; p fn ( ) ; m ( ) ; q drop ( ) ; next ( ) ; o
n top ( ) { tk ( ) ; ld ( ) ; p next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ; top_item ( ) ; top ( ) ; q o

n st_t ( ) { dup ( ) ; j ( ) ; swap ( ) ; st ( ) ; k ( ) ; o
n stb_t ( ) { dup ( ) ; j ( ) ; swap ( ) ; stb ( ) ; k ( ) ; o
n noop ( ) { o
n alias ( ) { over ( ) ; ld ( ) ; over ( ) ; N ( 16 ) ; add ( ) ; st ( ) ; swap ( ) ; N ( 8 ) ; add ( ) ; ld ( ) ; swap ( ) ; N ( 24 ) ; add ( ) ; st ( ) ; o

n builtins ( ) {
    r ( d ) ; N ( 118747255846888 ) ; sym ( ) ; alias ( ) ;
    r ( st_t ) ; N ( 126443837244381 ) ; sym ( ) ; alias ( ) ;
    r ( ldb ) ; N ( 103420063729090458 ) ; sym ( ) ; alias ( ) ;
    r ( stb_t ) ; N ( 110133681729622249 ) ; sym ( ) ; alias ( ) ;
    r ( noop ) ; N ( 83 ) ; sym ( ) ; alias ( ) ;
    r ( l ) ; N ( 110139179287763321 ) ; sym ( ) ; alias ( ) ;
o

n run ( ) {
    N ( 4194304 ) ; alloc ( ) ; syms ( ) ; st ( ) ;
    N ( 65536 ) ; alloc ( ) ; sv ( ) ; st ( ) ;
    builtins ( ) ;
    N ( 8 ) ; add ( ) ; dup ( ) ; N ( 5312961139698652808 ) ; sym ( ) ; N ( 8 ) ; add ( ) ; st ( ) ;
    ld ( ) ; slurp ( ) ; tp ( ) ; st ( ) ; next ( ) ; top ( ) ;
    N ( 14677543176124493650 ) ; sym ( ) ; N ( 16 ) ; add ( ) ; exec ( ) ;
    N ( 0 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ;
o

#ifdef SEED0
run ( ) ;
#endif
