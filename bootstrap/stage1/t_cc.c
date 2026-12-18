#include "fc.h"

o vars ( ) { a ( ) ; } o drop ( ) { b ( ) ; } o dup ( ) { c ( ) ; } o ld ( ) { e ( ) ; } o st ( ) { f ( ) ; }
o add ( ) { g ( ) ; } o and_ ( ) { h ( ) ; } o mul ( ) { i ( ) ; } o lt ( ) { j ( ) ; } o sys ( ) { m ( ) ; }

#ifdef SEED0
o s ( ) { l ( ) ; c ( ) ; N ( 8 ) ; g ( ) ; k ( ) ; e ( ) ; }
o jmp ( ) { l ( ) ; e ( ) ; k ( ) ; }
o go ( ) { n ( ) ; }
o exec ( ) { s ( go ) ; N ( 8 ) ; add ( ) ; ld ( ) ; st ( ) ; go ( ) ; }
#endif

o swap ( ) { vars ( ) ; N ( 32 ) ; add ( ) ; st ( ) ; vars ( ) ; N ( 40 ) ; add ( ) ; st ( ) ; vars ( ) ; N ( 32 ) ; add ( ) ; ld ( ) ; vars ( ) ; N ( 40 ) ; add ( ) ; ld ( ) ; }
o over ( ) { k ( ) ; dup ( ) ; l ( ) ; swap ( ) ; }
o here ( ) { vars ( ) ; ld ( ) ; }
o emit ( ) { here ( ) ; st ( ) ; here ( ) ; N ( 8 ) ; add ( ) ; vars ( ) ; st ( ) ; }
#ifdef SEED0
o t ( ) { s ( d ) ; emit ( ) ; here ( ) ; N ( 0 ) ; emit ( ) ; }
o u ( ) { here ( ) ; swap ( ) ; st ( ) ; }
#endif

o sub ( ) { N ( 18446744073709551615 ) ; mul ( ) ; add ( ) ; }
o zeq ( ) { t N ( 0 ) ; n ( ) ; u N ( 1 ) ; }
o eq ( ) { sub ( ) ; zeq ( ) ; }
o or_ ( ) { over ( ) ; over ( ) ; and_ ( ) ; k ( ) ; add ( ) ; l ( ) ; sub ( ) ; }
o in ( ) { k ( ) ; over ( ) ; swap ( ) ; lt ( ) ; zeq ( ) ; swap ( ) ; l ( ) ; lt ( ) ; and_ ( ) ; }
o ldb ( ) { e ( ) ; N ( 255 ) ; h ( ) ; }
o stb ( ) { c ( ) ; e ( ) ; N ( 18446744073709551360 ) ; h ( ) ; swap ( ) ; k ( ) ; swap ( ) ; N ( 255 ) ; h ( ) ; g ( ) ; l ( ) ; f ( ) ; }

o abs_ ( ) { dup ( ) ; N ( 0 ) ; lt ( ) ; t N ( 0 ) ; swap ( ) ; sub ( ) ; u }
o udiv_rec ( ) {
    over ( ) ; over ( ) ; lt ( ) ; t drop ( ) ; N ( 0 ) ; n ( ) ; u
    dup ( ) ; k ( ) ; dup ( ) ; add ( ) ;
    dup ( ) ; N ( 0 ) ; lt ( ) ; t drop ( ) ; l ( ) ; sub ( ) ; N ( 1 ) ; n ( ) ; u
    udiv_rec ( ) ; dup ( ) ; add ( ) ; swap ( ) ; l ( ) ;
    over ( ) ; over ( ) ; lt ( ) ; t drop ( ) ; swap ( ) ; n ( ) ; u
    sub ( ) ; swap ( ) ; N ( 1 ) ; add ( ) ;
}
o div_ ( ) {
    over ( ) ; N ( 0 ) ; lt ( ) ; over ( ) ; N ( 0 ) ; lt ( ) ; eq ( ) ; zeq ( ) ; k ( ) ;
    abs_ ( ) ; swap ( ) ; abs_ ( ) ; swap ( ) ; udiv_rec ( ) ; swap ( ) ; drop ( ) ;
    l ( ) ; t N ( 0 ) ; swap ( ) ; sub ( ) ; u
}

o alloc ( ) { N ( 5 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ; }
o slurp_lp ( ) { over ( ) ; over ( ) ; k ( ) ; k ( ) ; N ( 1 ) ; l ( ) ; l ( ) ; N ( 1048576 ) ; sys ( ) ; dup ( ) ; N ( 0 ) ; swap ( ) ; lt ( ) ; t add ( ) ; slurp_lp ( ) ; n ( ) ; u }
o slurp ( ) { N ( 3 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ; N ( 16777216 ) ; alloc ( ) ; dup ( ) ; k ( ) ; slurp_lp ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; l ( ) ; }

o tp ( ) { vars ( ) ; N ( 80 ) ; add ( ) ; }
o tk ( ) { vars ( ) ; N ( 88 ) ; add ( ) ; }
o tv ( ) { vars ( ) ; N ( 96 ) ; add ( ) ; }
o syms ( ) { vars ( ) ; N ( 104 ) ; add ( ) ; }
o rets ( ) { vars ( ) ; N ( 112 ) ; add ( ) ; }
o sv ( ) { vars ( ) ; N ( 120 ) ; add ( ) ; }
o nsv ( ) { vars ( ) ; N ( 128 ) ; add ( ) ; }
o fe ( ) { vars ( ) ; N ( 136 ) ; add ( ) ; }

o ch ( ) { tp ( ) ; ld ( ) ; ldb ( ) ; }
o adv ( ) { tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; tp ( ) ; st ( ) ; }
o idch ( ) { dup ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; over ( ) ; N ( 65 ) ; N ( 91 ) ; in ( ) ; or_ ( ) ; over ( ) ; N ( 97 ) ; N ( 123 ) ; in ( ) ; or_ ( ) ; swap ( ) ; N ( 95 ) ; eq ( ) ; or_ ( ) ; }
o skipline ( ) { ch ( ) ; dup ( ) ; N ( 10 ) ; eq ( ) ; swap ( ) ; zeq ( ) ; or_ ( ) ; zeq ( ) ; t adv ( ) ; skipline ( ) ; u }
o num_lp ( ) { ch ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; t N ( 10 ) ; mul ( ) ; ch ( ) ; N ( 48 ) ; sub ( ) ; add ( ) ; adv ( ) ; num_lp ( ) ; u }
o num ( ) { N ( 0 ) ; num_lp ( ) ; tv ( ) ; st ( ) ; N ( 1 ) ; tk ( ) ; st ( ) ; }
o str_lp ( ) { ch ( ) ; N ( 34 ) ; eq ( ) ; zeq ( ) ; t adv ( ) ; str_lp ( ) ; u }
o str ( ) { adv ( ) ; tp ( ) ; ld ( ) ; tv ( ) ; st ( ) ; str_lp ( ) ; N ( 0 ) ; tp ( ) ; ld ( ) ; stb ( ) ; adv ( ) ; N ( 2 ) ; tk ( ) ; st ( ) ; }
o name_lp ( ) { ch ( ) ; idch ( ) ; t N ( 1099511628211 ) ; mul ( ) ; ch ( ) ; add ( ) ; adv ( ) ; name_lp ( ) ; u }
o name ( ) { N ( 0 ) ; name_lp ( ) ; tv ( ) ; st ( ) ; N ( 3 ) ; tk ( ) ; st ( ) ; }

o next ( ) {
    ch ( ) ; zeq ( ) ; t N ( 0 ) ; tk ( ) ; st ( ) ; n ( ) ; u
    ch ( ) ; N ( 33 ) ; lt ( ) ; t adv ( ) ; next ( ) ; n ( ) ; u
    ch ( ) ; N ( 35 ) ; eq ( ) ; t skipline ( ) ; next ( ) ; n ( ) ; u
    ch ( ) ; N ( 47 ) ; eq ( ) ; tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; ldb ( ) ; N ( 47 ) ; eq ( ) ; and_ ( ) ; t skipline ( ) ; next ( ) ; n ( ) ; u
    ch ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; t num ( ) ; n ( ) ; u
    ch ( ) ; N ( 39 ) ; eq ( ) ; t tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; ldb ( ) ; tv ( ) ; st ( ) ; tp ( ) ; ld ( ) ; N ( 3 ) ; add ( ) ; tp ( ) ; st ( ) ; N ( 1 ) ; tk ( ) ; st ( ) ; n ( ) ; u
    ch ( ) ; N ( 34 ) ; eq ( ) ; t str ( ) ; n ( ) ; u
    ch ( ) ; idch ( ) ; t name ( ) ; n ( ) ; u
    ch ( ) ; tk ( ) ; st ( ) ; N ( 0 ) ; tv ( ) ; st ( ) ; adv ( ) ;
}

o sym_lp ( ) { dup ( ) ; ld ( ) ; zeq ( ) ; t over ( ) ; over ( ) ; st ( ) ; u over ( ) ; over ( ) ; ld ( ) ; eq ( ) ; zeq ( ) ; t N ( 32 ) ; add ( ) ; sym_lp ( ) ; u }
o sym ( ) { dup ( ) ; N ( 65535 ) ; and_ ( ) ; N ( 32 ) ; mul ( ) ; syms ( ) ; ld ( ) ; add ( ) ; sym_lp ( ) ; swap ( ) ; drop ( ) ; }

o lit_ ( ) { s ( s ) ; emit ( ) ; emit ( ) ; }
o mark ( ) { here ( ) ; N ( 0 ) ; emit ( ) ; }
o resolve ( ) { here ( ) ; swap ( ) ; st ( ) ; }

#ifdef SEED0
o expr ( ) { }
#endif
o call_lp ( ) { tk ( ) ; ld ( ) ; N ( 41 ) ; eq ( ) ; zeq ( ) ; t expr ( ) ; tk ( ) ; ld ( ) ; N ( 44 ) ; eq ( ) ; t next ( ) ; u call_lp ( ) ; u }
o call ( ) { next ( ) ; call_lp ( ) ; next ( ) ; N ( 16 ) ; add ( ) ; emit ( ) ; }

o unary ( ) {
    tk ( ) ; ld ( ) ; N ( 1 ) ; eq ( ) ; tk ( ) ; ld ( ) ; N ( 2 ) ; eq ( ) ; or_ ( ) ; t tv ( ) ; ld ( ) ; lit_ ( ) ; next ( ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; t next ( ) ; expr ( ) ; next ( ) ; n ( ) ; u
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; t call ( ) ; n ( ) ; u
    N ( 8 ) ; add ( ) ; lit_ ( ) ; s ( e ) ; emit ( ) ;
}

o op ( ) {
    tk ( ) ; ld ( ) ; N ( 43 ) ; eq ( ) ; t s ( g ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 45 ) ; eq ( ) ; t s ( sub ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 42 ) ; eq ( ) ; t s ( i ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 47 ) ; eq ( ) ; t s ( div_ ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 38 ) ; eq ( ) ; t s ( h ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 124 ) ; eq ( ) ; t s ( or_ ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 60 ) ; eq ( ) ; t s ( j ) ; n ( ) ; u
    tk ( ) ; ld ( ) ; N ( 61 ) ; eq ( ) ; t next ( ) ; s ( eq ) ; n ( ) ; u
    N ( 0 ) ;
}

o expr ( ) { unary ( ) ; op ( ) ; dup ( ) ; t next ( ) ; unary ( ) ; emit ( ) ; n ( ) ; u drop ( ) ; }

#ifdef SEED0
o stmt ( ) { }
#endif
o block_lp ( ) { tk ( ) ; ld ( ) ; N ( 125 ) ; eq ( ) ; zeq ( ) ; t stmt ( ) ; block_lp ( ) ; u }
o ret_val ( ) { tk ( ) ; ld ( ) ; N ( 59 ) ; eq ( ) ; t N ( 0 ) ; lit_ ( ) ; n ( ) ; u expr ( ) ; }

o stmt ( ) {
    tk ( ) ; ld ( ) ; N ( 123 ) ; eq ( ) ; t next ( ) ; block_lp ( ) ; next ( ) ; n ( ) ; u
    tv ( ) ; ld ( ) ; N ( 115448720962257 ) ; eq ( ) ; t
        next ( ) ; unary ( ) ; s ( d ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        tv ( ) ; ld ( ) ; N ( 7803895936660279953 ) ; eq ( ) ; t
            next ( ) ; s ( jmp ) ; emit ( ) ; mark ( ) ; swap ( ) ; resolve ( ) ; stmt ( ) ;
        u
        resolve ( ) ; n ( ) ;
    u
    tv ( ) ; ld ( ) ; N ( 16412579264062947481 ) ; eq ( ) ; t
        next ( ) ; here ( ) ; unary ( ) ; s ( d ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        s ( jmp ) ; emit ( ) ; swap ( ) ; emit ( ) ; resolve ( ) ; n ( ) ;
    u
    tv ( ) ; ld ( ) ; N ( 12835492275173899944 ) ; eq ( ) ; t
        next ( ) ; ret_val ( ) ;
        s ( jmp ) ; emit ( ) ; here ( ) ; rets ( ) ; ld ( ) ; emit ( ) ; rets ( ) ; st ( ) ; next ( ) ; n ( ) ;
    u
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 61 ) ; eq ( ) ; t next ( ) ; expr ( ) ; N ( 8 ) ; add ( ) ; lit_ ( ) ; s ( f ) ; emit ( ) ; next ( ) ; n ( ) ; u
    call ( ) ; s ( b ) ; emit ( ) ; next ( ) ;
}

o save ( ) {
    over ( ) ; sv ( ) ; ld ( ) ; nsv ( ) ; ld ( ) ; N ( 8 ) ; mul ( ) ; add ( ) ; st ( ) ;
    nsv ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; nsv ( ) ; st ( ) ;
    swap ( ) ; N ( 8 ) ; add ( ) ; dup ( ) ; lit_ ( ) ; s ( e ) ; emit ( ) ; s ( k ) ; emit ( ) ;
    swap ( ) ; t N ( 0 ) ; lit_ ( ) ; u lit_ ( ) ; s ( f ) ; emit ( ) ;
}

o restore_lp ( ) { dup ( ) ; t N ( 1 ) ; sub ( ) ; dup ( ) ; N ( 8 ) ; mul ( ) ; sv ( ) ; ld ( ) ; add ( ) ; ld ( ) ; N ( 8 ) ; add ( ) ; s ( l ) ; emit ( ) ; lit_ ( ) ; s ( f ) ; emit ( ) ; restore_lp ( ) ; u }
o restore ( ) { nsv ( ) ; ld ( ) ; restore_lp ( ) ; drop ( ) ; }
o fixrets_lp ( ) { dup ( ) ; t dup ( ) ; ld ( ) ; swap ( ) ; here ( ) ; swap ( ) ; st ( ) ; fixrets_lp ( ) ; u }
o fixrets ( ) { rets ( ) ; ld ( ) ; fixrets_lp ( ) ; drop ( ) ; }
o docol ( ) { }

o args_lp ( ) { tk ( ) ; ld ( ) ; N ( 41 ) ; eq ( ) ; zeq ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; swap ( ) ; N ( 1 ) ; add ( ) ; next ( ) ; tk ( ) ; ld ( ) ; N ( 44 ) ; eq ( ) ; t next ( ) ; u args_lp ( ) ; u }
o drop_lp ( ) { dup ( ) ; t swap ( ) ; drop ( ) ; N ( 1 ) ; sub ( ) ; drop_lp ( ) ; u }
o save_lp ( ) { dup ( ) ; t swap ( ) ; N ( 0 ) ; save ( ) ; N ( 1 ) ; sub ( ) ; save_lp ( ) ; u }
o loc_lp ( ) { tv ( ) ; ld ( ) ; N ( 12175917008111577660 ) ; eq ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; N ( 1 ) ; save ( ) ; next ( ) ; next ( ) ; loc_lp ( ) ; u }

o fn ( ) {
    fe ( ) ; st ( ) ; N ( 0 ) ; nsv ( ) ; st ( ) ; N ( 0 ) ; rets ( ) ; st ( ) ; next ( ) ;
    N ( 0 ) ; args_lp ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 59 ) ; eq ( ) ; t drop_lp ( ) ; drop ( ) ; next ( ) ; n ( ) ; u
    s ( docol ) ; ld ( ) ; fe ( ) ; ld ( ) ; N ( 16 ) ; add ( ) ; st ( ) ;
    here ( ) ; fe ( ) ; ld ( ) ; N ( 24 ) ; add ( ) ; st ( ) ;
    save_lp ( ) ; drop ( ) ; next ( ) ;
    loc_lp ( ) ; block_lp ( ) ;
    N ( 0 ) ; lit_ ( ) ; fixrets ( ) ; restore ( ) ; s ( n ) ; emit ( ) ; next ( ) ;
}

o top_item ( ) { tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; t fn ( ) ; n ( ) ; u drop ( ) ; next ( ) ; }
o top ( ) { tk ( ) ; ld ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ; top_item ( ) ; top ( ) ; u }

o st_t ( ) { dup ( ) ; k ( ) ; swap ( ) ; st ( ) ; l ( ) ; }
o stb_t ( ) { dup ( ) ; k ( ) ; swap ( ) ; stb ( ) ; l ( ) ; }
o noop ( ) { }
o alias ( ) { over ( ) ; ld ( ) ; over ( ) ; N ( 16 ) ; add ( ) ; st ( ) ; swap ( ) ; N ( 8 ) ; add ( ) ; ld ( ) ; swap ( ) ; N ( 24 ) ; add ( ) ; st ( ) ; }

o builtins ( ) {
    s ( e ) ; N ( 118747255846888 ) ; sym ( ) ; alias ( ) ;
    s ( st_t ) ; N ( 126443837244381 ) ; sym ( ) ; alias ( ) ;
    s ( ldb ) ; N ( 103420063729090458 ) ; sym ( ) ; alias ( ) ;
    s ( stb_t ) ; N ( 110133681729622249 ) ; sym ( ) ; alias ( ) ;
    s ( noop ) ; N ( 83 ) ; sym ( ) ; alias ( ) ;
    s ( m ) ; N ( 110139179287763321 ) ; sym ( ) ; alias ( ) ;
}

o run ( ) {
    N ( 4194304 ) ; alloc ( ) ; syms ( ) ; st ( ) ;
    N ( 65536 ) ; alloc ( ) ; sv ( ) ; st ( ) ;
    builtins ( ) ;
    N ( 8 ) ; add ( ) ; dup ( ) ; N ( 5312961139698652808 ) ; sym ( ) ; N ( 8 ) ; add ( ) ; st ( ) ;
    ld ( ) ; slurp ( ) ; tp ( ) ; st ( ) ; next ( ) ; top ( ) ;
    N ( 14677543176124493650 ) ; sym ( ) ; N ( 16 ) ; add ( ) ; exec ( ) ;
    N ( 0 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ;
}

#ifdef SEED0
run ( ) ;
#endif
