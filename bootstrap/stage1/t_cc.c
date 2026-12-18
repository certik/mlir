#include "fc.h"

r drop ( ) { a ( ) ; } r dup ( ) { b ( ) ; } r ld ( ) { d ( ) ; } r st ( ) { e ( ) ; } r ldb ( ) { f ( ) ; }
r stb ( ) { g ( ) ; } r add ( ) { h ( ) ; } r and_ ( ) { i ( ) ; } r mul ( ) { j ( ) ; } r div_ ( ) { k ( ) ; }
r lt ( ) { l ( ) ; } r sys ( ) { o ( ) ; } r vars ( ) { p ( ) ; }

#ifdef SEED0
r s ( ) { n ( ) ; b ( ) ; N ( 8 ) ; h ( ) ; m ( ) ; d ( ) ; }
r jmp ( ) { n ( ) ; d ( ) ; m ( ) ; }
r go ( ) { q ( ) ; }
r exec ( ) { s ( go ) ; N ( 8 ) ; add ( ) ; ld ( ) ; st ( ) ; go ( ) ; }
#endif

r swap ( ) { vars ( ) ; N ( 32 ) ; add ( ) ; st ( ) ; vars ( ) ; N ( 40 ) ; add ( ) ; st ( ) ; vars ( ) ; N ( 32 ) ; add ( ) ; ld ( ) ; vars ( ) ; N ( 40 ) ; add ( ) ; ld ( ) ; }
r over ( ) { m ( ) ; dup ( ) ; n ( ) ; swap ( ) ; }
r here ( ) { vars ( ) ; ld ( ) ; }
r emit ( ) { here ( ) ; st ( ) ; here ( ) ; N ( 8 ) ; add ( ) ; vars ( ) ; st ( ) ; }
#ifdef SEED0
r t ( ) { s ( c ) ; emit ( ) ; here ( ) ; N ( 0 ) ; emit ( ) ; }
r u ( ) { here ( ) ; swap ( ) ; st ( ) ; }
#endif
r sub ( ) { N ( 18446744073709551615 ) ; mul ( ) ; add ( ) ; }
r zeq ( ) { t N ( 0 ) ; q ( ) ; u N ( 1 ) ; }
r eq ( ) { sub ( ) ; zeq ( ) ; }
r or_ ( ) { over ( ) ; over ( ) ; and_ ( ) ; m ( ) ; add ( ) ; n ( ) ; sub ( ) ; }
r in ( ) { m ( ) ; over ( ) ; swap ( ) ; lt ( ) ; zeq ( ) ; swap ( ) ; n ( ) ; lt ( ) ; and_ ( ) ; }
r alloc ( ) { N ( 5 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ; }
r slurp_lp ( ) { over ( ) ; over ( ) ; m ( ) ; m ( ) ; N ( 1 ) ; n ( ) ; n ( ) ; N ( 1048576 ) ; sys ( ) ; dup ( ) ; N ( 0 ) ; swap ( ) ; lt ( ) ; t add ( ) ; slurp_lp ( ) ; q ( ) ; u }
r slurp ( ) { N ( 3 ) ; swap ( ) ; N ( 0 ) ; N ( 0 ) ; sys ( ) ; N ( 16777216 ) ; alloc ( ) ; dup ( ) ; m ( ) ; slurp_lp ( ) ; drop ( ) ; drop ( ) ; drop ( ) ; n ( ) ; }

r tp ( ) { vars ( ) ; N ( 80 ) ; add ( ) ; }
r tk ( ) { vars ( ) ; N ( 88 ) ; add ( ) ; }
r tv ( ) { vars ( ) ; N ( 96 ) ; add ( ) ; }
r syms ( ) { vars ( ) ; N ( 104 ) ; add ( ) ; }
r rets ( ) { vars ( ) ; N ( 112 ) ; add ( ) ; }
r sv ( ) { vars ( ) ; N ( 120 ) ; add ( ) ; }
r nsv ( ) { vars ( ) ; N ( 128 ) ; add ( ) ; }
r fe ( ) { vars ( ) ; N ( 136 ) ; add ( ) ; }

r ch ( ) { tp ( ) ; ld ( ) ; ldb ( ) ; }
r adv ( ) { tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; tp ( ) ; st ( ) ; }
r idch ( ) { dup ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; over ( ) ; N ( 65 ) ; N ( 91 ) ; in ( ) ; or_ ( ) ; over ( ) ; N ( 97 ) ; N ( 123 ) ; in ( ) ; or_ ( ) ; swap ( ) ; N ( 95 ) ; eq ( ) ; or_ ( ) ; }
r skipline ( ) { ch ( ) ; dup ( ) ; N ( 10 ) ; eq ( ) ; swap ( ) ; zeq ( ) ; or_ ( ) ; zeq ( ) ; t adv ( ) ; skipline ( ) ; u }
r num_lp ( ) { ch ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; t N ( 10 ) ; mul ( ) ; ch ( ) ; N ( 48 ) ; sub ( ) ; add ( ) ; adv ( ) ; num_lp ( ) ; u }
r num ( ) { N ( 0 ) ; num_lp ( ) ; tv ( ) ; st ( ) ; N ( 1 ) ; tk ( ) ; st ( ) ; }
r str_lp ( ) { ch ( ) ; N ( 34 ) ; eq ( ) ; zeq ( ) ; t adv ( ) ; str_lp ( ) ; u }
r str ( ) { adv ( ) ; tp ( ) ; ld ( ) ; tv ( ) ; st ( ) ; str_lp ( ) ; N ( 0 ) ; tp ( ) ; ld ( ) ; stb ( ) ; adv ( ) ; N ( 2 ) ; tk ( ) ; st ( ) ; }
r name_lp ( ) { ch ( ) ; idch ( ) ; t N ( 1099511628211 ) ; mul ( ) ; ch ( ) ; add ( ) ; adv ( ) ; name_lp ( ) ; u }
r name ( ) { N ( 0 ) ; name_lp ( ) ; tv ( ) ; st ( ) ; N ( 3 ) ; tk ( ) ; st ( ) ; }

r next ( ) {
    ch ( ) ; zeq ( ) ; t N ( 0 ) ; tk ( ) ; st ( ) ; q ( ) ; u
    ch ( ) ; N ( 33 ) ; lt ( ) ; t adv ( ) ; next ( ) ; q ( ) ; u
    ch ( ) ; N ( 35 ) ; eq ( ) ; t skipline ( ) ; next ( ) ; q ( ) ; u
    ch ( ) ; N ( 47 ) ; eq ( ) ; tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; ldb ( ) ; N ( 47 ) ; eq ( ) ; and_ ( ) ; t skipline ( ) ; next ( ) ; q ( ) ; u
    ch ( ) ; N ( 48 ) ; N ( 58 ) ; in ( ) ; t num ( ) ; q ( ) ; u
    ch ( ) ; N ( 39 ) ; eq ( ) ; t tp ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; ldb ( ) ; tv ( ) ; st ( ) ; tp ( ) ; ld ( ) ; N ( 3 ) ; add ( ) ; tp ( ) ; st ( ) ; N ( 1 ) ; tk ( ) ; st ( ) ; q ( ) ; u
    ch ( ) ; N ( 34 ) ; eq ( ) ; t str ( ) ; q ( ) ; u
    ch ( ) ; idch ( ) ; t name ( ) ; q ( ) ; u
    ch ( ) ; tk ( ) ; st ( ) ; N ( 0 ) ; tv ( ) ; st ( ) ; adv ( ) ;
}

r sym_lp ( ) { dup ( ) ; ld ( ) ; zeq ( ) ; t over ( ) ; over ( ) ; st ( ) ; u over ( ) ; over ( ) ; ld ( ) ; eq ( ) ; zeq ( ) ; t N ( 32 ) ; add ( ) ; sym_lp ( ) ; u }
r sym ( ) { dup ( ) ; N ( 65535 ) ; and_ ( ) ; N ( 32 ) ; mul ( ) ; syms ( ) ; ld ( ) ; add ( ) ; sym_lp ( ) ; swap ( ) ; drop ( ) ; }

r lit_ ( ) { s ( s ) ; emit ( ) ; emit ( ) ; }
r mark ( ) { here ( ) ; N ( 0 ) ; emit ( ) ; }
r resolve ( ) { here ( ) ; swap ( ) ; st ( ) ; }

#ifdef SEED0
r expr ( ) { }
#endif
r call_lp ( ) { tk ( ) ; ld ( ) ; N ( 41 ) ; eq ( ) ; zeq ( ) ; t expr ( ) ; tk ( ) ; ld ( ) ; N ( 44 ) ; eq ( ) ; t next ( ) ; u call_lp ( ) ; u }
r call ( ) { next ( ) ; call_lp ( ) ; next ( ) ; N ( 16 ) ; add ( ) ; emit ( ) ; }

r unary ( ) {
    tk ( ) ; ld ( ) ; N ( 1 ) ; eq ( ) ; tk ( ) ; ld ( ) ; N ( 2 ) ; eq ( ) ; or_ ( ) ; t tv ( ) ; ld ( ) ; lit_ ( ) ; next ( ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; t next ( ) ; expr ( ) ; next ( ) ; q ( ) ; u
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; t call ( ) ; q ( ) ; u
    N ( 8 ) ; add ( ) ; lit_ ( ) ; s ( d ) ; emit ( ) ;
}

r op ( ) {
    tk ( ) ; ld ( ) ; N ( 43 ) ; eq ( ) ; t s ( h ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 45 ) ; eq ( ) ; t s ( sub ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 42 ) ; eq ( ) ; t s ( j ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 47 ) ; eq ( ) ; t s ( k ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 38 ) ; eq ( ) ; t s ( i ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 124 ) ; eq ( ) ; t s ( or_ ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 60 ) ; eq ( ) ; t s ( l ) ; q ( ) ; u
    tk ( ) ; ld ( ) ; N ( 61 ) ; eq ( ) ; t next ( ) ; s ( eq ) ; q ( ) ; u
    N ( 0 ) ;
}

r expr ( ) { unary ( ) ; op ( ) ; dup ( ) ; t next ( ) ; unary ( ) ; emit ( ) ; q ( ) ; u drop ( ) ; }

#ifdef SEED0
r stmt ( ) { }
#endif
r block_lp ( ) { tk ( ) ; ld ( ) ; N ( 125 ) ; eq ( ) ; zeq ( ) ; t stmt ( ) ; block_lp ( ) ; u }
r ret_val ( ) { tk ( ) ; ld ( ) ; N ( 59 ) ; eq ( ) ; t N ( 0 ) ; lit_ ( ) ; q ( ) ; u expr ( ) ; }

r stmt ( ) {
    tk ( ) ; ld ( ) ; N ( 123 ) ; eq ( ) ; t next ( ) ; block_lp ( ) ; next ( ) ; q ( ) ; u
    tv ( ) ; ld ( ) ; N ( 115448720962257 ) ; eq ( ) ; t
        next ( ) ; unary ( ) ; s ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        tv ( ) ; ld ( ) ; N ( 7803895936660279953 ) ; eq ( ) ; t
            next ( ) ; s ( jmp ) ; emit ( ) ; mark ( ) ; swap ( ) ; resolve ( ) ; stmt ( ) ;
        u
        resolve ( ) ; q ( ) ;
    u
    tv ( ) ; ld ( ) ; N ( 16412579264062947481 ) ; eq ( ) ; t
        next ( ) ; here ( ) ; unary ( ) ; s ( c ) ; emit ( ) ; mark ( ) ; stmt ( ) ;
        s ( jmp ) ; emit ( ) ; swap ( ) ; emit ( ) ; resolve ( ) ; q ( ) ;
    u
    tv ( ) ; ld ( ) ; N ( 12835492275173899944 ) ; eq ( ) ; t
        next ( ) ; ret_val ( ) ;
        s ( jmp ) ; emit ( ) ; here ( ) ; rets ( ) ; ld ( ) ; emit ( ) ; rets ( ) ; st ( ) ; next ( ) ; q ( ) ;
    u
    tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 61 ) ; eq ( ) ; t next ( ) ; expr ( ) ; N ( 8 ) ; add ( ) ; lit_ ( ) ; s ( e ) ; emit ( ) ; next ( ) ; q ( ) ; u
    call ( ) ; s ( a ) ; emit ( ) ; next ( ) ;
}

r save ( ) {
    over ( ) ; sv ( ) ; ld ( ) ; nsv ( ) ; ld ( ) ; N ( 8 ) ; mul ( ) ; add ( ) ; st ( ) ;
    nsv ( ) ; ld ( ) ; N ( 1 ) ; add ( ) ; nsv ( ) ; st ( ) ;
    swap ( ) ; N ( 8 ) ; add ( ) ; dup ( ) ; lit_ ( ) ; s ( d ) ; emit ( ) ; s ( m ) ; emit ( ) ;
    swap ( ) ; t N ( 0 ) ; lit_ ( ) ; u lit_ ( ) ; s ( e ) ; emit ( ) ;
}

r restore_lp ( ) { dup ( ) ; t N ( 1 ) ; sub ( ) ; dup ( ) ; N ( 8 ) ; mul ( ) ; sv ( ) ; ld ( ) ; add ( ) ; ld ( ) ; N ( 8 ) ; add ( ) ; s ( n ) ; emit ( ) ; lit_ ( ) ; s ( e ) ; emit ( ) ; restore_lp ( ) ; u }
r restore ( ) { nsv ( ) ; ld ( ) ; restore_lp ( ) ; drop ( ) ; }
r fixrets_lp ( ) { dup ( ) ; t dup ( ) ; ld ( ) ; swap ( ) ; here ( ) ; swap ( ) ; st ( ) ; fixrets_lp ( ) ; u }
r fixrets ( ) { rets ( ) ; ld ( ) ; fixrets_lp ( ) ; drop ( ) ; }
r docol ( ) { }

r args_lp ( ) { tk ( ) ; ld ( ) ; N ( 41 ) ; eq ( ) ; zeq ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; swap ( ) ; N ( 1 ) ; add ( ) ; next ( ) ; tk ( ) ; ld ( ) ; N ( 44 ) ; eq ( ) ; t next ( ) ; u args_lp ( ) ; u }
r drop_lp ( ) { dup ( ) ; t swap ( ) ; drop ( ) ; N ( 1 ) ; sub ( ) ; drop_lp ( ) ; u }
r save_lp ( ) { dup ( ) ; t swap ( ) ; N ( 0 ) ; save ( ) ; N ( 1 ) ; sub ( ) ; save_lp ( ) ; u }
r loc_lp ( ) { tv ( ) ; ld ( ) ; N ( 12175917008111577660 ) ; eq ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; N ( 1 ) ; save ( ) ; next ( ) ; next ( ) ; loc_lp ( ) ; u }

r fn ( ) {
    fe ( ) ; st ( ) ; N ( 0 ) ; nsv ( ) ; st ( ) ; N ( 0 ) ; rets ( ) ; st ( ) ; next ( ) ;
    N ( 0 ) ; args_lp ( ) ; next ( ) ;
    tk ( ) ; ld ( ) ; N ( 59 ) ; eq ( ) ; t drop_lp ( ) ; drop ( ) ; next ( ) ; q ( ) ; u
    s ( docol ) ; ld ( ) ; fe ( ) ; ld ( ) ; N ( 16 ) ; add ( ) ; st ( ) ;
    here ( ) ; fe ( ) ; ld ( ) ; N ( 24 ) ; add ( ) ; st ( ) ;
    save_lp ( ) ; drop ( ) ; next ( ) ;
    loc_lp ( ) ; block_lp ( ) ;
    N ( 0 ) ; lit_ ( ) ; fixrets ( ) ; restore ( ) ; s ( q ) ; emit ( ) ; next ( ) ;
}

r top_item ( ) { tk ( ) ; ld ( ) ; N ( 40 ) ; eq ( ) ; t fn ( ) ; q ( ) ; u drop ( ) ; next ( ) ; }
r top ( ) { tk ( ) ; ld ( ) ; t next ( ) ; tv ( ) ; ld ( ) ; sym ( ) ; next ( ) ; top_item ( ) ; top ( ) ; u }

r st_t ( ) { dup ( ) ; m ( ) ; swap ( ) ; st ( ) ; n ( ) ; }
r stb_t ( ) { dup ( ) ; m ( ) ; swap ( ) ; stb ( ) ; n ( ) ; }
r noop ( ) { }
r alias ( ) { over ( ) ; ld ( ) ; over ( ) ; N ( 16 ) ; add ( ) ; st ( ) ; swap ( ) ; N ( 8 ) ; add ( ) ; ld ( ) ; swap ( ) ; N ( 24 ) ; add ( ) ; st ( ) ; }

r builtins ( ) {
    s ( d ) ; N ( 118747255846888 ) ; sym ( ) ; alias ( ) ;
    s ( st_t ) ; N ( 126443837244381 ) ; sym ( ) ; alias ( ) ;
    s ( f ) ; N ( 103420063729090458 ) ; sym ( ) ; alias ( ) ;
    s ( stb_t ) ; N ( 110133681729622249 ) ; sym ( ) ; alias ( ) ;
    s ( noop ) ; N ( 83 ) ; sym ( ) ; alias ( ) ;
    s ( o ) ; N ( 110139179287763321 ) ; sym ( ) ; alias ( ) ;
}

r run ( ) {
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
