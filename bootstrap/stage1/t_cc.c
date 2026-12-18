#include "fc.h"

q vars ( ) { a ( ) ; r q drop ( ) { b ( ) ; r q ld ( ) { f ( ) ; r q st ( ) { g ( ) ; r
q add ( ) { h ( ) ; r q and_ ( ) { i ( ) ; r q mul ( ) { j ( ) ; r q lt ( ) { k ( ) ; r
q sys ( ) { n ( ) ; r q exec ( ) { p ( ) ; r
q dup ( ) { vars ( ) ; LIT ( 48 ) ; h ( ) ; g ( ) ; vars ( ) ; LIT ( 48 ) ; h ( ) ; f ( ) ; vars ( ) ; LIT ( 48 ) ; h ( ) ; f ( ) ; r

q swap ( ) { vars ( ) ; LIT ( 32 ) ; add ( ) ; st ( ) ; vars ( ) ; LIT ( 40 ) ; add ( ) ; st ( ) ; vars ( ) ; LIT ( 32 ) ; add ( ) ; ld ( ) ; vars ( ) ; LIT ( 40 ) ; add ( ) ; ld ( ) ; r
q over ( ) { l ( ) ; dup ( ) ; m ( ) ; swap ( ) ; r
q here ( ) { vars ( ) ; ld ( ) ; r
q emit ( ) { here ( ) ; st ( ) ; here ( ) ; LIT ( 8 ) ; add ( ) ; vars ( ) ; st ( ) ; r

q sub ( ) { LIT ( 18446744073709551615 ) ; mul ( ) ; add ( ) ; r
q zeq ( ) { t LIT ( 0 ) ; o ( ) ; u LIT ( 1 ) ; r
q eq ( ) { sub ( ) ; zeq ( ) ; r
q or_ ( ) { over ( ) ; over ( ) ; and_ ( ) ; l ( ) ; add ( ) ; m ( ) ; sub ( ) ; r
q in ( ) { l ( ) ; over ( ) ; swap ( ) ; lt ( ) ; zeq ( ) ; swap ( ) ; m ( ) ; lt ( ) ; and_ ( ) ; r
q ldb ( ) { f ( ) ; LIT ( 255 ) ; i ( ) ; r
q stb ( ) { dup ( ) ; f ( ) ; LIT ( 18446744073709551360 ) ; i ( ) ; swap ( ) ; l ( ) ; swap ( ) ; LIT ( 255 ) ; i ( ) ; h ( ) ; m ( ) ; g ( ) ; r

q abs_ ( ) { dup ( ) ; LIT ( 0 ) ; lt ( ) ; t LIT ( 0 ) ; swap ( ) ; sub ( ) ; u r
q udiv_rec ( ) {
    over ( ) ; over ( ) ; lt ( ) ; t drop ( ) ; LIT ( 0 ) ; o ( ) ; u
    dup ( ) ; l ( ) ; dup ( ) ; add ( ) ;
    dup ( ) ; LIT ( 0 ) ; lt ( ) ; t drop ( ) ; m ( ) ; sub ( ) ; LIT ( 1 ) ; o ( ) ; u
    udiv_rec ( ) ; dup ( ) ; add ( ) ; swap ( ) ; m ( ) ;
    over ( ) ; over ( ) ; lt ( ) ; t drop ( ) ; swap ( ) ; o ( ) ; u
    sub ( ) ; swap ( ) ; LIT ( 1 ) ; add ( ) ;
r
q div_ ( ) {
    over ( ) ; LIT ( 0 ) ; lt ( ) ; over ( ) ; LIT ( 0 ) ; lt ( ) ; eq ( ) ; zeq ( ) ; l ( ) ;
    abs_ ( ) ; swap ( ) ; abs_ ( ) ; swap ( ) ; udiv_rec ( ) ; swap ( ) ; drop ( ) ;
    m ( ) ; t LIT ( 0 ) ; swap ( ) ; sub ( ) ; u
r

q alloc ( ) { LIT ( 5 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ; r
q slurp_lp ( ) { over ( ) ; over ( ) ; l ( ) ; l ( ) ; LIT ( 1 ) ; m ( ) ; m ( ) ; LIT ( 1048576 ) ; sys ( ) ; dup ( ) ; LIT ( 0 ) ; swap ( ) ; lt ( ) ; t add ( ) ; slurp_lp ( ) ; o ( ) ; u r
q slurp ( ) { LIT ( 3 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ; LIT ( 16777216 ) ; alloc ( ) ; dup ( ) ; l ( ) ; slurp_lp ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; m ( ) ; r

q tp ( ) { vars ( ) ; LIT ( 80 ) ; add ( ) ; r
q tk ( ) { vars ( ) ; LIT ( 88 ) ; add ( ) ; r
q tv ( ) { vars ( ) ; LIT ( 96 ) ; add ( ) ; r
q syms ( ) { vars ( ) ; LIT ( 104 ) ; add ( ) ; r
q rets ( ) { vars ( ) ; LIT ( 112 ) ; add ( ) ; r
q sv ( ) { vars ( ) ; LIT ( 120 ) ; add ( ) ; r
q nsv ( ) { vars ( ) ; LIT ( 128 ) ; add ( ) ; r
q fe ( ) { vars ( ) ; LIT ( 136 ) ; add ( ) ; r

q ch ( ) { tp ( ) ; ld ( ) ; ldb ( ) ; r
q adv ( ) { tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; tp ( ) ; st ( ) ; r
q idch ( ) { dup ( ) ; LIT ( 48 ) ; LIT ( 58 ) ; in ( ) ; over ( ) ; LIT ( 65 ) ; LIT ( 91 ) ; in ( ) ; or_ ( ) ; over ( ) ; LIT ( 97 ) ; LIT ( 123 ) ; in ( ) ; or_ ( ) ; swap ( ) ; LIT ( 95 ) ; eq ( ) ; or_ ( ) ; r
q skipline ( ) { ch ( ) ; dup ( ) ; LIT ( 10 ) ; eq ( ) ; swap ( ) ; zeq ( ) ; or_ ( ) ; zeq ( ) ; t adv ( ) ; skipline ( ) ; u r
q num_lp ( ) { ch ( ) ; LIT ( 48 ) ; LIT ( 58 ) ; in ( ) ; t LIT ( 10 ) ; mul ( ) ; ch ( ) ; LIT ( 48 ) ; sub ( ) ; add ( ) ; adv ( ) ; num_lp ( ) ; u r
q num ( ) { LIT ( 0 ) ; num_lp ( ) ; tv ( ) ; st ( ) ; LIT ( 1 ) ; tk ( ) ; st ( ) ; r
q str_lp ( ) { ch ( ) ; LIT ( 34 ) ; eq ( ) ; zeq ( ) ; t adv ( ) ; str_lp ( ) ; u r
q str ( ) { adv ( ) ; tp ( ) ; ld ( ) ; tv ( ) ; st ( ) ; str_lp ( ) ; LIT ( 0 ) ; tp ( ) ; ld ( ) ; stb ( ) ; adv ( ) ; LIT ( 2 ) ; tk ( ) ; st ( ) ; r
q name_lp ( ) { ch ( ) ; idch ( ) ; t LIT ( 1099511628211 ) ; mul ( ) ; ch ( ) ; add ( ) ; adv ( ) ; name_lp ( ) ; u r
q name ( ) { LIT ( 0 ) ; name_lp ( ) ; tv ( ) ; st ( ) ; LIT ( 3 ) ; tk ( ) ; st ( ) ; r

q next ( ) {
    ch ( ) ; zeq ( ) ; t LIT ( 0 ) ; tk ( ) ; st ( ) ; o ( ) ; u
    ch ( ) ; LIT ( 33 ) ; lt ( ) ; t adv ( ) ; next ( ) ; o ( ) ; u
    ch ( ) ; LIT ( 35 ) ; eq ( ) ; t skipline ( ) ; next ( ) ; o ( ) ; u
    ch ( ) ; LIT ( 47 ) ; eq ( ) ; tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; ldb ( ) ; LIT ( 47 ) ; eq ( ) ; and_ ( ) ; t skipline ( ) ; next ( ) ; o ( ) ; u
    ch ( ) ; LIT ( 48 ) ; LIT ( 58 ) ; in ( ) ; t num ( ) ; o ( ) ; u
    ch ( ) ; LIT ( 39 ) ; eq ( ) ; t tp ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; ldb ( ) ; tv ( ) ; st ( ) ; tp ( ) ; ld ( ) ; LIT ( 3 ) ; add ( ) ; tp ( ) ; st ( ) ; LIT ( 1 ) ; tk ( ) ; st ( ) ; o ( ) ; u
    ch ( ) ; LIT ( 34 ) ; eq ( ) ; t str ( ) ; o ( ) ; u
    ch ( ) ; idch ( ) ; t name ( ) ; o ( ) ; u
    ch ( ) ; tk ( ) ; st ( ) ; LIT ( 0 ) ; tv ( ) ; st ( ) ; adv ( ) ;
r

q sym_lp ( ) { dup ( ) ; ld ( ) ; zeq ( ) ; t over ( ) ; over ( ) ; st ( ) ; u over ( ) ; over ( ) ; ld ( ) ; eq ( ) ; zeq ( ) ; t LIT ( 32 ) ; add ( ) ; sym_lp ( ) ; u r
q sym ( ) { dup ( ) ; LIT ( 65535 ) ; and_ ( ) ; LIT ( 32 ) ; mul ( ) ; syms ( ) ; ld ( ) ; add ( ) ; sym_lp ( ) ; swap ( ) ; drop ( ) ; r

q emitlit ( ) { e ( e ) ; emit ( ) ; emit ( ) ; r
q mark ( ) { here ( ) ; LIT ( 0 ) ; emit ( ) ; r
q resolve ( ) { here ( ) ; swap ( ) ; st ( ) ; r

s ( expr ) ;
q call_lp ( ) { tk ( ) ; ld ( ) ; LIT ( 41 ) ; eq ( ) ; zeq ( ) ; t expr ( ) ; tk ( ) ; ld ( ) ; LIT ( 44 ) ; eq ( ) ; t next ( ) ; u call_lp ( ) ; u r
q call ( ) { next ( ) ; call_lp ( ) ; next ( ) ; LIT ( 16 ) ; add ( ) ; emit ( ) ; r

q unary ( ) {
    tk ( ) ; ld ( ) ; LIT ( 1 ) ; eq ( ) ; tk ( ) ; ld ( ) ; LIT ( 2 ) ; eq ( ) ; or_ ( ) ; t tv ( ) ; ld ( ) ; emitlit ( ) ; next ( ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; t next ( ) ; expr ( ) ; next ( ) ; o ( ) ; u
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; t call ( ) ; o ( ) ; u
    LIT ( 8 ) ; add ( ) ; emitlit ( ) ; e ( f ) ; emit ( ) ;
r

q op ( ) {
    tk ( ) ; ld ( ) ; LIT ( 43 ) ; eq ( ) ; t e ( h ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 45 ) ; eq ( ) ; t e ( sub ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 42 ) ; eq ( ) ; t e ( j ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 47 ) ; eq ( ) ; t e ( div_ ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 38 ) ; eq ( ) ; t e ( i ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 124 ) ; eq ( ) ; t e ( or_ ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 60 ) ; eq ( ) ; t e ( k ) ; o ( ) ; u
    tk ( ) ; ld ( ) ; LIT ( 61 ) ; eq ( ) ; t next ( ) ; e ( eq ) ; o ( ) ; u
    LIT ( 0 ) ;
r

q expr ( ) { unary ( ) ; op ( ) ; dup ( ) ; t next ( ) ; unary ( ) ; emit ( ) ; o ( ) ; u drop ( ) ; r

s ( stmt ) ;
q block_lp ( ) { tk ( ) ; ld ( ) ; LIT ( 125 ) ; eq ( ) ; zeq ( ) ; t stmt ( ) ; block_lp ( ) ; u r
q ret_val ( ) { tk ( ) ; ld ( ) ; LIT ( 59 ) ; eq ( ) ; t LIT ( 0 ) ; emitlit ( ) ; o ( ) ; u expr ( ) ; r

q stmt ( ) {
    tk ( ) ; ld ( ) ; LIT ( 123 ) ; eq ( ) ; t next ( ) ; block_lp ( ) ; next ( ) ; o ( ) ; u
    tv ( ) ; ld ( ) ; LIT ( 115448720962257 ) ; eq ( ) ; t
        next ( ) ; unary ( ) ; e ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        tv ( ) ; ld ( ) ; LIT ( 7803895936660279953 ) ; eq ( ) ; t
            next ( ) ; e ( d ) ; emit ( ) ; mark ( ) ; swap ( ) ; resolve ( ) ; stmt ( ) ;
        u
        resolve ( ) ; o ( ) ;
    u
    tv ( ) ; ld ( ) ; LIT ( 16412579264062947481 ) ; eq ( ) ; t
        next ( ) ; here ( ) ; unary ( ) ; e ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        e ( d ) ; emit ( ) ; swap ( ) ; emit ( ) ; resolve ( ) ; o ( ) ;
    u
    tv ( ) ; ld ( ) ; LIT ( 12835492275173899944 ) ; eq ( ) ; t
        next ( ) ; ret_val ( ) ;
        e ( d ) ; emit ( ) ; here ( ) ; rets ( ) ; ld ( ) ; emit ( ) ; rets ( ) ; st ( ) ; next ( ) ; o ( ) ;
    u
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 61 ) ; eq ( ) ; t next ( ) ; expr ( ) ; LIT ( 8 ) ; add ( ) ; emitlit ( ) ; e ( g ) ; emit ( ) ; next ( ) ; o ( ) ; u
    call ( ) ; e ( b ) ; emit ( ) ; next ( ) ;
r

q save ( ) {
    over ( ) ; sv ( ) ; ld ( ) ; nsv ( ) ; ld ( ) ; LIT ( 8 ) ; mul ( ) ; add ( ) ; st ( ) ;
    nsv ( ) ; ld ( ) ; LIT ( 1 ) ; add ( ) ; nsv ( ) ; st ( ) ;
    swap ( ) ; LIT ( 8 ) ; add ( ) ; dup ( ) ; emitlit ( ) ; e ( f ) ; emit ( ) ; e ( l ) ; emit ( ) ;
    swap ( ) ; t LIT ( 0 ) ; emitlit ( ) ; u emitlit ( ) ; e ( g ) ; emit ( ) ;
r

q restore_lp ( ) { dup ( ) ; t LIT ( 1 ) ; sub ( ) ; dup ( ) ; LIT ( 8 ) ; mul ( ) ; sv ( ) ; ld ( ) ; add ( ) ; ld ( ) ; LIT ( 8 ) ; add ( ) ; e ( m ) ; emit ( ) ; emitlit ( ) ; e ( g ) ; emit ( ) ; restore_lp ( ) ; u r
q restore ( ) { nsv ( ) ; ld ( ) ; restore_lp ( ) ; drop ( ) ; r
q fixrets_lp ( ) { dup ( ) ; t dup ( ) ; ld ( ) ; swap ( ) ; here ( ) ; swap ( ) ; st ( ) ; fixrets_lp ( ) ; u r
q fixrets ( ) { rets ( ) ; ld ( ) ; fixrets_lp ( ) ; drop ( ) ; r
q docol ( ) { r

q args_lp ( ) { tk ( ) ; ld ( ) ; LIT ( 41 ) ; eq ( ) ; zeq ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; swap ( ) ; LIT ( 1 ) ; add ( ) ; next ( ) ; tk ( ) ; ld ( ) ; LIT ( 44 ) ; eq ( ) ; t next ( ) ; u args_lp ( ) ; u r
q drop_lp ( ) { dup ( ) ; t swap ( ) ; drop ( ) ; LIT ( 1 ) ; sub ( ) ; drop_lp ( ) ; u r
q save_lp ( ) { dup ( ) ; t swap ( ) ; LIT ( 0 ) ; save ( ) ; LIT ( 1 ) ; sub ( ) ; save_lp ( ) ; u r
q loc_lp ( ) { tv ( ) ; ld ( ) ; LIT ( 12175917008111577660 ) ; eq ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; LIT ( 1 ) ; save ( ) ; next ( ) ; next ( ) ; loc_lp ( ) ; u r

q fn ( ) {
    fe ( ) ; st ( ) ; LIT ( 0 ) ; nsv ( ) ; st ( ) ; LIT ( 0 ) ; rets ( ) ; st ( ) ; next ( ) ;
    LIT ( 0 ) ; args_lp ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; LIT ( 59 ) ; eq ( ) ; t drop_lp ( ) ; drop ( ) ; next ( ) ; o ( ) ; u
    e ( docol ) ; ld ( ) ; fe ( ) ; ld ( ) ; LIT ( 16 ) ; add ( ) ; st ( ) ;
    here ( ) ; fe ( ) ; ld ( ) ; LIT ( 24 ) ; add ( ) ; st ( ) ;
    save_lp ( ) ; drop ( ) ; next ( ) ;
    loc_lp ( ) ; block_lp ( ) ;
    LIT ( 0 ) ; emitlit ( ) ; fixrets ( ) ; restore ( ) ; e ( o ) ; emit ( ) ; next ( ) ;
r

q top_item ( ) { tk ( ) ; ld ( ) ; LIT ( 40 ) ; eq ( ) ; t fn ( ) ; o ( ) ; u drop ( ) ; next ( ) ; r
q top ( ) { tk ( ) ; ld ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ; top_item ( ) ; top ( ) ; u r

q st_t ( ) { dup ( ) ; l ( ) ; swap ( ) ; st ( ) ; m ( ) ; r
q stb_t ( ) { dup ( ) ; l ( ) ; swap ( ) ; stb ( ) ; m ( ) ; r
q noop ( ) { r
q alias ( ) { over ( ) ; ld ( ) ; over ( ) ; LIT ( 16 ) ; add ( ) ; st ( ) ; swap ( ) ; LIT ( 8 ) ; add ( ) ; ld ( ) ; swap ( ) ; LIT ( 24 ) ; add ( ) ; st ( ) ; r

q builtins ( ) {
    e ( f ) ; LIT ( 118747255846888 ) ; sym ( ) ; alias ( ) ;
    e ( st_t ) ; LIT ( 126443837244381 ) ; sym ( ) ; alias ( ) ;
    e ( ldb ) ; LIT ( 103420063729090458 ) ; sym ( ) ; alias ( ) ;
    e ( stb_t ) ; LIT ( 110133681729622249 ) ; sym ( ) ; alias ( ) ;
    e ( noop ) ; LIT ( 83 ) ; sym ( ) ; alias ( ) ;
    e ( n ) ; LIT ( 110139179287763321 ) ; sym ( ) ; alias ( ) ;
r

q run ( ) {
    LIT ( 4194304 ) ; alloc ( ) ; syms ( ) ; st ( ) ;
    LIT ( 65536 ) ; alloc ( ) ; sv ( ) ; st ( ) ;
    builtins ( ) ;
    LIT ( 8 ) ; add ( ) ; dup ( ) ; LIT ( 5312961139698652808 ) ; sym ( ) ; LIT ( 8 ) ; add ( ) ; st ( ) ;
    ld ( ) ; slurp ( ) ; tp ( ) ; st ( ) ; next ( ) ; top ( ) ;
    LIT ( 14677543176124493650 ) ; sym ( ) ; LIT ( 16 ) ; add ( ) ; exec ( ) ;
    LIT ( 0 ) ; swap ( ) ; LIT ( 0 ) ; LIT ( 0 ) ; sys ( ) ;
r

MAIN ( run ) ;
