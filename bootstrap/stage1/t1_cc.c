#include "t0.h"

long r0 ; long r1 ; long r2 ; long r3 ; long argv ;
long p ; long tk ; long tv ; long syms ; long sv ; long nsv ; long fe ; long rets ;
long stk ; long sp ; long tmp ; long tmp2 ; long cur ; long is_id ; long op_xt ;
long argn ; long s_e ; long s_loc ; long i ; long fd ; long buf ; long pos ;

void push_v ( ) { r0 = stk + sp ; r1 = tmp ; b_st ( ) ; sp = sp + 8 ; }
void pop_v  ( ) { sp = sp - 8 ; r0 = stk + sp ; b_ld ( ) ; tmp = r0 ; }
void emit_x ( ) { b_xt ( ) ; b_emit ( ) ; }
void emit_n ( ) { r0 = 2 ; emit_x ( ) ; r0 = tmp ; b_emit ( ) ; }
void emit_j ( ) { tmp = 0 ; emit_n ( ) ; r0 = 3 ; emit_x ( ) ; }
void mark   ( ) { b_here ( ) ; tmp = r0 ; r0 = 0 ; b_emit ( ) ; }
void resolve ( ) { b_here ( ) ; r1 = r0 ; r0 = tmp ; b_st ( ) ; }

void ch ( ) { r0 = p ; b_ld ( ) ; cur = r0 & 255 ; }
void is_idch ( ) {
    is_id = 0 ;
    if ( cur == 95 ) { is_id = 1 ; return ; }
    if ( 47 < cur ) { if ( cur < 58 ) { is_id = 1 ; return ; } }
    if ( 64 < cur ) { if ( cur < 91 ) { is_id = 1 ; return ; } }
    if ( 96 < cur ) { if ( cur < 123 ) { is_id = 1 ; return ; } }
}
void skipline ( ) {
    ch ( ) ;
    if ( cur == 0 ) { return ; }
    if ( cur == 10 ) { return ; }
    p = p + 1 ;
    skipline ( ) ;
}
void num_lp ( ) {
    ch ( ) ;
    if ( cur < 48 ) { return ; }
    if ( 57 < cur ) { return ; }
    tv = tv * 10 ;
    r1 = cur - 48 ;
    tv = tv + r1 ;
    p = p + 1 ;
    num_lp ( ) ;
}
void str_lp ( ) {
    ch ( ) ;
    if ( cur == 34 ) { return ; }
    p = p + 1 ;
    str_lp ( ) ;
}
void name_lp ( ) {
    ch ( ) ;
    is_idch ( ) ;
    if ( is_id == 0 ) { return ; }
    tv = tv * 33 ;
    tv = tv + cur ;
    p = p + 1 ;
    name_lp ( ) ;
}
void next ( ) {
    ch ( ) ;
    if ( cur == 0 ) { tk = 0 ; return ; }
    if ( cur < 33 ) { p = p + 1 ; next ( ) ; return ; }
    if ( cur == 35 ) { skipline ( ) ; next ( ) ; return ; }
    if ( cur == 47 ) {
        r0 = p + 1 ; b_ld ( ) ; r1 = r0 & 255 ;
        if ( r1 == 47 ) { skipline ( ) ; next ( ) ; return ; }
    }
    if ( 47 < cur ) {
        if ( cur < 58 ) { tv = 0 ; num_lp ( ) ; tk = 1 ; return ; }
    }
    if ( cur == 39 ) {
        r0 = p + 1 ; b_ld ( ) ; tv = r0 & 255 ;
        p = p + 3 ; tk = 1 ; return ;
    }
    if ( cur == 34 ) {
        p = p + 1 ; tv = p ; str_lp ( ) ;
        r0 = p ; b_ld ( ) ; r1 = r0 & 18446744073709551360 ; r0 = p ; b_st ( ) ;
        p = p + 1 ; tk = 2 ; return ;
    }
    is_idch ( ) ;
    if ( is_id ) { tv = 0 ; name_lp ( ) ; tk = 3 ; return ; }
    tk = cur ; tv = 0 ; p = p + 1 ;
}

void sym_lp ( ) {
    r0 = tmp ; b_ld ( ) ;
    if ( r0 == 0 ) { r0 = tmp ; r1 = tmp2 ; b_st ( ) ; return ; }
    if ( r0 == tmp2 ) { return ; }
    tmp = tmp + 32 ;
    sym_lp ( ) ;
}
void sym ( ) {
    tmp2 = r0 ;
    tmp = r0 & 65535 ;
    tmp = tmp * 32 ;
    tmp = syms + tmp ;
    sym_lp ( ) ;
    r0 = tmp ;
}

void expr ( ) ;
void call_lp ( ) {
    if ( tk == 41 ) { return ; }
    expr ( ) ;
    if ( tk == 44 ) { next ( ) ; }
    call_lp ( ) ;
}
void call ( ) {
    push_v ( ) ;
    next ( ) ;
    call_lp ( ) ;
    next ( ) ;
    pop_v ( ) ;
    r0 = tmp + 16 ; b_emit ( ) ;
}
void unary ( ) {
    if ( tk == 1 ) { tmp = tv ; emit_n ( ) ; next ( ) ; return ; }
    if ( tk == 2 ) { tmp = tv ; emit_n ( ) ; next ( ) ; return ; }
    if ( tk == 40 ) { next ( ) ; expr ( ) ; next ( ) ; return ; }
    r0 = tv ; sym ( ) ; tmp = r0 ; next ( ) ;
    if ( tk == 40 ) { call ( ) ; return ; }
    tmp = tmp + 8 ; emit_n ( ) ; r0 = 5 ; emit_x ( ) ;
}
void get_op ( ) {
    op_xt = 0 ;
    if ( tk == 43 )  { op_xt = 7 ;  return ; }
    if ( tk == 45 )  { op_xt = 14 ; return ; }
    if ( tk == 42 )  { op_xt = 9 ;  return ; }
    if ( tk == 47 )  { op_xt = 18 ; return ; }
    if ( tk == 38 )  { op_xt = 8 ;  return ; }
    if ( tk == 124 ) { op_xt = 15 ; return ; }
    if ( tk == 60 )  { op_xt = 10 ; return ; }
    if ( tk == 61 )  { next ( ) ; op_xt = 16 ; return ; }
}
void expr ( ) {
    unary ( ) ;
    get_op ( ) ;
    if ( op_xt ) {
        tmp = op_xt ; push_v ( ) ;
        next ( ) ; unary ( ) ;
        pop_v ( ) ; r0 = tmp ; emit_x ( ) ;
    }
}

void stmt ( ) ;
void block_lp ( ) {
    if ( tk == 125 ) { return ; }
    stmt ( ) ;
    block_lp ( ) ;
}
void stmt ( ) {
    if ( tk == 123 ) { next ( ) ; block_lp ( ) ; next ( ) ; return ; }
    if ( tv == 3567 ) {
        next ( ) ; unary ( ) ; r0 = 3 ; emit_x ( ) ; mark ( ) ; push_v ( ) ;
        stmt ( ) ;
        if ( tv == 3751145 ) {
            next ( ) ; emit_j ( ) ; mark ( ) ; tmp2 = tmp ;
            pop_v ( ) ; resolve ( ) ;
            tmp = tmp2 ; push_v ( ) ;
            stmt ( ) ;
        }
        pop_v ( ) ; resolve ( ) ; return ;
    }
    if ( tv == 144980057 ) {
        next ( ) ; b_here ( ) ; tmp = r0 ; push_v ( ) ;
        unary ( ) ; r0 = 3 ; emit_x ( ) ; mark ( ) ; push_v ( ) ;
        stmt ( ) ;
        pop_v ( ) ; tmp2 = tmp ; pop_v ( ) ; r3 = tmp ;
        emit_j ( ) ; r0 = r3 ; b_emit ( ) ;
        tmp = tmp2 ; resolve ( ) ; return ;
    }
    if ( tv == 4585512800 ) {
        next ( ) ;
        if ( tk == 59 ) { tmp = 0 ; emit_n ( ) ; }
        if ( tk == 59 ) {
            emit_j ( ) ; b_here ( ) ; tmp = r0 ; r0 = rets ; b_emit ( ) ; rets = tmp ;
            next ( ) ; return ;
        }
        expr ( ) ;
        emit_j ( ) ; b_here ( ) ; tmp = r0 ; r0 = rets ; b_emit ( ) ; rets = tmp ;
        next ( ) ; return ;
    }
    r0 = tv ; sym ( ) ; tmp = r0 ; next ( ) ;
    if ( tk == 61 ) {
        push_v ( ) ; next ( ) ; expr ( ) ;
        pop_v ( ) ; tmp = tmp + 8 ; emit_n ( ) ; r0 = 6 ; emit_x ( ) ;
        next ( ) ; return ;
    }
    call ( ) ; r0 = 4 ; emit_x ( ) ; next ( ) ;
}

void save ( ) {
    tmp = nsv * 8 ; r0 = sv + tmp ; r1 = s_e ; b_st ( ) ;
    nsv = nsv + 1 ;
    tmp = s_e + 8 ; emit_n ( ) ; r0 = 5 ; emit_x ( ) ; r0 = 11 ; emit_x ( ) ;
    if ( s_loc ) { tmp = 0 ; emit_n ( ) ; }
    tmp = s_e + 8 ; emit_n ( ) ; r0 = 6 ; emit_x ( ) ;
}
void restore_lp ( ) {
    if ( i == 0 ) { return ; }
    i = i - 1 ;
    tmp = i * 8 ; r0 = sv + tmp ; b_ld ( ) ; tmp = r0 + 8 ;
    r0 = 12 ; emit_x ( ) ; emit_n ( ) ; r0 = 6 ; emit_x ( ) ;
    restore_lp ( ) ;
}
void fixrets_lp ( ) {
    if ( rets == 0 ) { return ; }
    r0 = rets ; b_ld ( ) ; tmp2 = r0 ;
    tmp = rets ; resolve ( ) ;
    rets = tmp2 ;
    fixrets_lp ( ) ;
}
void args_lp ( ) {
    if ( tk == 41 ) { return ; }
    next ( ) ; r0 = tv ; sym ( ) ; tmp = r0 ; push_v ( ) ;
    argn = argn + 1 ;
    next ( ) ;
    if ( tk == 44 ) { next ( ) ; }
    args_lp ( ) ;
}
void drop_lp ( ) {
    if ( argn == 0 ) { return ; }
    pop_v ( ) ; argn = argn - 1 ; drop_lp ( ) ;
}
void save_lp ( ) {
    if ( argn == 0 ) { return ; }
    pop_v ( ) ; s_e = tmp ; s_loc = 0 ; save ( ) ;
    argn = argn - 1 ; save_lp ( ) ;
}
void loc_lp ( ) {
    if ( tv == 4005808 ) {
        next ( ) ; r0 = tv ; sym ( ) ; s_e = r0 ; s_loc = 1 ; save ( ) ;
        next ( ) ; next ( ) ; loc_lp ( ) ;
    }
}
void fn ( ) {
    nsv = 0 ; rets = 0 ; argn = 0 ;
    next ( ) ; args_lp ( ) ; next ( ) ;
    if ( tk == 59 ) { drop_lp ( ) ; next ( ) ; return ; }
    r0 = 0 ; b_xt ( ) ; r1 = r0 ; r0 = fe + 16 ; b_st ( ) ;
    b_here ( ) ; r1 = r0 ; r0 = fe + 24 ; b_st ( ) ;
    save_lp ( ) ; next ( ) ;
    loc_lp ( ) ; block_lp ( ) ;
    tmp = 0 ; emit_n ( ) ; fixrets_lp ( ) ;
    i = nsv ; restore_lp ( ) ;
    r0 = 1 ; emit_x ( ) ; next ( ) ;
}
void top ( ) {
    if ( tk == 0 ) { return ; }
    next ( ) ; r0 = tv ; sym ( ) ; fe = r0 ; next ( ) ;
    if ( tk == 40 ) { fn ( ) ; top ( ) ; return ; }
    next ( ) ; top ( ) ;
}

void bind_b ( ) {
    r0 = tmp ; sym ( ) ; tmp2 = r0 ;
    r0 = tmp2 ;
    r0 = cur ; b_xt ( ) ; tmp = r0 ;
    r0 = tmp ; b_ld ( ) ; r1 = r0 ; r0 = tmp2 + 16 ; b_st ( ) ;
    r0 = tmp + 8 ; b_ld ( ) ; r1 = r0 ; r0 = tmp2 + 24 ; b_st ( ) ;
}
void slurp_lp ( ) {
    r0 = 1 ; r1 = fd ; r2 = pos ; r3 = 1048576 ; b_sys ( ) ;
    if ( 0 < r0 ) { pos = pos + r0 ; slurp_lp ( ) ; }
}
void start ( ) {
    r0 = 5 ; r1 = 4194304 ; r2 = 0 ; r3 = 0 ; b_sys ( ) ; syms = r0 ;
    r0 = 5 ; r1 = 65536 ;   r2 = 0 ; r3 = 0 ; b_sys ( ) ; sv   = r0 ;
    r0 = 5 ; r1 = 65536 ;   r2 = 0 ; r3 = 0 ; b_sys ( ) ; stk  = r0 ;
    sp = 0 ;
    tmp = 3664 ;   cur = 5 ;  bind_b ( ) ;
    tmp = 3911 ;   cur = 19 ; bind_b ( ) ;
    tmp = 121010 ; cur = 17 ; bind_b ( ) ;
    tmp = 129161 ; cur = 20 ; bind_b ( ) ;
    tmp = 83 ;     cur = 21 ; bind_b ( ) ;
    tmp = 129343 ; cur = 13 ; bind_b ( ) ;
    r0 = 3613552 ; sym ( ) ; r0 = r0 + 8 ; r1 = argv ; b_st ( ) ;
    r0 = argv ; b_ld ( ) ; r1 = r0 ; r0 = 3 ; r2 = 0 ; r3 = 0 ; b_sys ( ) ; fd = r0 ;
    r0 = 5 ; r1 = 16777216 ; r2 = 0 ; r3 = 0 ; b_sys ( ) ; buf = r0 ; pos = r0 ;
    slurp_lp ( ) ;
    p = buf ; next ( ) ; top ( ) ;
    r0 = 140659118 ; sym ( ) ; r0 = r0 + 16 ; b_exec ( ) ;
    r0 = 0 ; r1 = 0 ; r2 = 0 ; r3 = 0 ; b_sys ( ) ;
}
