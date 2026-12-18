// t_cc.c -- T compiler (see T.md) written in Forth-C (valid C with fc.h).
// Runs directly on seed0 (zero Forth, 804/844 B HEX) OR compiles with clang -fwrapv:
//
//     seed0 stage1/t_cc.c PROGRAM.c [ARGS...]
//     clang -fwrapv stage1/t_cc.c -o t_cc && ./t_cc PROGRAM.c [ARGS...]
//
// Kernel 1-char syntax (macros in fc.h):
//   u void  } end  v(x) VAR  w(f) FWD  x(f) XT  y IF  z THEN  _(n) push  o() >r  p() r>  s() ret
#include "fc.h"

// ---------------------------------------------------------------- primitive names
u drop() { a(); }  u dup()  { b(); }  u ld()   { f(); }  u st()   { g(); }  u ldb()  { h(); }
u stb()  { i(); }  u add()  { j(); }  u and_() { k(); }  u mul()  { l(); }  u div_() { m(); }
u lt()   { n(); }  u sys()  { q(); }  u vars() { r(); }  u exec() { t(); }

// ---------------------------------------------------------------- helpers
u swap() { vars(); _(32); add(); st(); vars(); _(40); add(); st(); vars(); _(32); add(); ld(); vars(); _(40); add(); ld(); }
u over() { o(); dup(); p(); swap(); }
u here() { vars(); ld(); }
u emit() { here(); st(); here(); _(8); add(); vars(); st(); }
u sub()  { _(18446744073709551615); mul(); add(); }
u zeq()  { y _(0); s(); z _(1); }
u eq()   { sub(); zeq(); }
u or_()  { over(); over(); and_(); o(); add(); p(); sub(); }
u in()   { o(); over(); swap(); lt(); zeq(); swap(); p(); lt(); and_(); }
u alloc() { _(5); swap(); _(0); _(0); sys(); }
u slurp_lp() { over(); over(); o(); o(); _(1); p(); p(); _(1048576); sys(); dup(); _(0); swap(); lt(); y add(); slurp_lp(); s(); z }
u slurp() { _(3); swap(); _(0); _(0); sys(); _(16777216); alloc(); dup(); o(); slurp_lp(); drop(); drop(); drop(); p(); }

// ---------------------------------------------------------------- lexer
v(tp);
v(tk);
v(tv);

u ch()  { tp(); ld(); ldb(); }
u adv() { tp(); ld(); _(1); add(); tp(); st(); }
u idch() { dup(); _(48); _(58); in(); over(); _(65); _(91); in(); or_(); over(); _(97); _(123); in(); or_(); swap(); _(95); eq(); or_(); }
u skipline() { ch(); dup(); _(10); eq(); swap(); zeq(); or_(); zeq(); y adv(); skipline(); z }
u num_lp() { ch(); _(48); _(58); in(); y _(10); mul(); ch(); _(48); sub(); add(); adv(); num_lp(); z }
u num() { _(0); num_lp(); tv(); st(); _(1); tk(); st(); }
u str_lp() { ch(); _(34); eq(); zeq(); y adv(); str_lp(); z }
u str() { adv(); tp(); ld(); tv(); st(); str_lp(); _(0); tp(); ld(); stb(); adv(); _(2); tk(); st(); }
u name_lp() { ch(); idch(); y _(1099511628211); mul(); ch(); add(); adv(); name_lp(); z }
u name() { _(0); name_lp(); tv(); st(); _(3); tk(); st(); }

u next() {
    ch(); zeq(); y _(0); tk(); st(); s(); z
    ch(); _(33); lt(); y adv(); next(); s(); z
    ch(); _(35); eq(); y skipline(); next(); s(); z
    ch(); _(47); eq(); tp(); ld(); _(1); add(); ldb(); _(47); eq(); and_(); y skipline(); next(); s(); z
    ch(); _(48); _(58); in(); y num(); s(); z
    ch(); _(39); eq(); y tp(); ld(); _(1); add(); ldb(); tv(); st(); tp(); ld(); _(3); add(); tp(); st(); _(1); tk(); st(); s(); z
    ch(); _(34); eq(); y str(); s(); z
    ch(); idch(); y name(); s(); z
    ch(); tk(); st(); _(0); tv(); st(); adv();
}

// ---------------------------------------------------------------- symbols
v(syms);
u sym_lp() { dup(); ld(); zeq(); y over(); over(); st(); z over(); over(); ld(); eq(); zeq(); y _(32); add(); sym_lp(); z }
u sym() { dup(); _(65535); and_(); _(32); mul(); syms(); ld(); add(); sym_lp(); swap(); drop(); }

// ---------------------------------------------------------------- codegen
u lit_()   { x(e); emit(); emit(); }
u mark()   { here(); _(0); emit(); }
u resolve() { here(); swap(); st(); }

w(expr);

u call_lp() { tk(); ld(); _(41); eq(); zeq(); y expr(); tk(); ld(); _(44); eq(); y next(); z call_lp(); z }
u call() { next(); call_lp(); next(); _(16); add(); emit(); }

u unary() {
    tk(); ld(); _(1); eq(); tk(); ld(); _(2); eq(); or_(); y tv(); ld(); lit_(); next(); s(); z
    tk(); ld(); _(40); eq(); y next(); expr(); next(); s(); z
    tv(); ld(); sym(); next();
    tk(); ld(); _(40); eq(); y call(); s(); z
    _(8); add(); lit_(); x(ld); emit();
}

u op() {
    tk(); ld(); _(43);  eq(); y x(add);  s(); z
    tk(); ld(); _(45);  eq(); y x(sub);  s(); z
    tk(); ld(); _(42);  eq(); y x(mul);  s(); z
    tk(); ld(); _(47);  eq(); y x(div_); s(); z
    tk(); ld(); _(38);  eq(); y x(and_); s(); z
    tk(); ld(); _(124); eq(); y x(or_);  s(); z
    tk(); ld(); _(60);  eq(); y x(lt);   s(); z
    tk(); ld(); _(61);  eq(); y next(); x(eq); s(); z
    _(0);
}

u expr() { unary(); op(); dup(); y next(); unary(); emit(); s(); z drop(); }

v(rets);
w(stmt);
u block_lp() { tk(); ld(); _(125); eq(); zeq(); y stmt(); block_lp(); z }
u ret_val() { tk(); ld(); _(59); eq(); y _(0); lit_(); s(); z expr(); }

u stmt() {
    tk(); ld(); _(123); eq(); y next(); block_lp(); next(); s(); z
    tv(); ld(); _(115448720962257); eq(); y // if
        next(); unary(); x(c); emit(); mark(); stmt();
        tv(); ld(); _(7803895936660279953); eq(); y // else
            next(); x(d); emit(); mark(); swap(); resolve(); stmt();
        z
        resolve(); s();
    z
    tv(); ld(); _(16412579264062947481); eq(); y // while
        next(); here(); unary(); x(c); emit(); mark(); stmt();
        x(d); emit(); swap(); emit(); resolve(); s();
    z
    tv(); ld(); _(12835492275173899944); eq(); y // return
        next(); ret_val();
        x(d); emit(); here(); rets(); ld(); emit(); rets(); st(); next(); s();
    z
    tv(); ld(); sym(); next();
    tk(); ld(); _(61); eq(); y next(); expr(); _(8); add(); lit_(); x(st); emit(); next(); s(); z
    call(); x(drop); emit(); next();
}

v(sv);
v(nsv);
v(fe);

u save() {
    over(); sv(); ld(); nsv(); ld(); _(8); mul(); add(); st();
    nsv(); ld(); _(1); add(); nsv(); st();
    swap(); _(8); add(); dup(); lit_(); x(ld); emit(); x(o); emit();
    swap(); y _(0); lit_(); z lit_(); x(st); emit();
}

u restore_lp() { dup(); y _(1); sub(); dup(); _(8); mul(); sv(); ld(); add(); ld(); _(8); add(); x(p); emit(); lit_(); x(st); emit(); restore_lp(); z }
u restore() { nsv(); ld(); restore_lp(); drop(); }
u fixrets_lp() { dup(); y dup(); ld(); swap(); here(); swap(); st(); fixrets_lp(); z }
u fixrets() { rets(); ld(); fixrets_lp(); drop(); }
u docol() { }

u args_lp() { tk(); ld(); _(41); eq(); zeq(); y next(); tv(); ld(); sym(); swap(); _(1); add(); next(); tk(); ld(); _(44); eq(); y next(); z args_lp(); z }
u drop_lp() { dup(); y swap(); drop(); _(1); sub(); drop_lp(); z }
u save_lp() { dup(); y swap(); _(0); save(); _(1); sub(); save_lp(); z }
u loc_lp()  { tv(); ld(); _(12175917008111577660); eq(); y next(); tv(); ld(); sym(); _(1); save(); next(); next(); loc_lp(); z }

u fn() {
    fe(); st(); _(0); nsv(); st(); _(0); rets(); st(); next();
    _(0); args_lp(); next();
    tk(); ld(); _(59); eq(); y drop_lp(); drop(); next(); s(); z
    x(docol); ld(); fe(); ld(); _(16); add(); st();
    here(); fe(); ld(); _(24); add(); st();
    save_lp(); drop(); next();
    loc_lp(); block_lp();
    _(0); lit_(); fixrets(); restore(); x(s); emit(); next();
}

u top_item() { tk(); ld(); _(40); eq(); y fn(); s(); z drop(); next(); }
u top() { tk(); ld(); y next(); tv(); ld(); sym(); next(); top_item(); top(); z }

// ---------------------------------------------------------------- builtins
u st_t()  { dup(); o(); swap(); st(); p(); }
u stb_t() { dup(); o(); swap(); stb(); p(); }
u noop()  { }
u alias() { over(); ld(); over(); _(16); add(); st(); swap(); _(8); add(); ld(); swap(); _(24); add(); st(); }

u builtins() {
    x(ld);    _(118747255846888);    sym(); alias(); // ld
    x(st_t);  _(126443837244381);    sym(); alias(); // st
    x(ldb);   _(103420063729090458); sym(); alias(); // ldb
    x(stb_t); _(110133681729622249); sym(); alias(); // stb
    x(noop);  _(83);                 sym(); alias(); // S
    x(sys);   _(110139179287763321); sym(); alias(); // sys
}

u run() {
    _(4194304); alloc(); syms(); st();
    _(65536);   alloc(); sv();   st();
    builtins();
    _(8); add(); dup(); _(5312961139698652808); sym(); _(8); add(); st(); // argv
    ld(); slurp(); tp(); st(); next(); top();
    _(14677543176124493650); sym(); _(16); add(); exec(); // start
    _(0); swap(); _(0); _(0); sys();
}

#if 0
run();
#endif
