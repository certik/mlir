#include "fc.h"

u drop() { a(); }  u dup()  { b(); }  u ld()   { f(); }  u st()   { g(); }  u ldb()  { h(); }
u stb()  { i(); }  u add()  { j(); }  u and_() { k(); }  u mul()  { l(); }  u div_() { m(); }
u lt()   { n(); }  u sys()  { q(); }  u vars() { r(); }  u exec() { t(); }

u swap() { vars(); w(32); add(); st(); vars(); w(40); add(); st(); vars(); w(32); add(); ld(); vars(); w(40); add(); ld(); }
u over() { o(); dup(); p(); swap(); }
u here() { vars(); ld(); }
u emit() { here(); st(); here(); w(8); add(); vars(); st(); }
u sub()  { w(18446744073709551615); mul(); add(); }
u zeq()  { y w(0); s(); z w(1); }
u eq()   { sub(); zeq(); }
u or_()  { over(); over(); and_(); o(); add(); p(); sub(); }
u in()   { o(); over(); swap(); lt(); zeq(); swap(); p(); lt(); and_(); }
u alloc() { w(5); swap(); w(0); w(0); sys(); }
u slurp_lp() { over(); over(); o(); o(); w(1); p(); p(); w(1048576); sys(); dup(); w(0); swap(); lt(); y add(); slurp_lp(); s(); z }
u slurp() { w(3); swap(); w(0); w(0); sys(); w(16777216); alloc(); dup(); o(); slurp_lp(); drop(); drop(); drop(); p(); }

u tp()   { vars(); w(80);  add(); }
u tk()   { vars(); w(88);  add(); }
u tv()   { vars(); w(96);  add(); }
u syms() { vars(); w(104); add(); }
u rets() { vars(); w(112); add(); }
u sv()   { vars(); w(120); add(); }
u nsv()  { vars(); w(128); add(); }
u fe()   { vars(); w(136); add(); }

u ch()  { tp(); ld(); ldb(); }
u adv() { tp(); ld(); w(1); add(); tp(); st(); }
u idch() { dup(); w(48); w(58); in(); over(); w(65); w(91); in(); or_(); over(); w(97); w(123); in(); or_(); swap(); w(95); eq(); or_(); }
u skipline() { ch(); dup(); w(10); eq(); swap(); zeq(); or_(); zeq(); y adv(); skipline(); z }
u num_lp() { ch(); w(48); w(58); in(); y w(10); mul(); ch(); w(48); sub(); add(); adv(); num_lp(); z }
u num() { w(0); num_lp(); tv(); st(); w(1); tk(); st(); }
u str_lp() { ch(); w(34); eq(); zeq(); y adv(); str_lp(); z }
u str() { adv(); tp(); ld(); tv(); st(); str_lp(); w(0); tp(); ld(); stb(); adv(); w(2); tk(); st(); }
u name_lp() { ch(); idch(); y w(1099511628211); mul(); ch(); add(); adv(); name_lp(); z }
u name() { w(0); name_lp(); tv(); st(); w(3); tk(); st(); }

u next() {
    ch(); zeq(); y w(0); tk(); st(); s(); z
    ch(); w(33); lt(); y adv(); next(); s(); z
    ch(); w(35); eq(); y skipline(); next(); s(); z
    ch(); w(47); eq(); tp(); ld(); w(1); add(); ldb(); w(47); eq(); and_(); y skipline(); next(); s(); z
    ch(); w(48); w(58); in(); y num(); s(); z
    ch(); w(39); eq(); y tp(); ld(); w(1); add(); ldb(); tv(); st(); tp(); ld(); w(3); add(); tp(); st(); w(1); tk(); st(); s(); z
    ch(); w(34); eq(); y str(); s(); z
    ch(); idch(); y name(); s(); z
    ch(); tk(); st(); w(0); tv(); st(); adv();
}

u sym_lp() { dup(); ld(); zeq(); y over(); over(); st(); z over(); over(); ld(); eq(); zeq(); y w(32); add(); sym_lp(); z }
u sym() { dup(); w(65535); and_(); w(32); mul(); syms(); ld(); add(); sym_lp(); swap(); drop(); }

u lit_()   { x(e); emit(); emit(); }
u mark()   { here(); w(0); emit(); }
u resolve() { here(); swap(); st(); }

u call_lp() { tk(); ld(); w(41); eq(); zeq(); y expr(); tk(); ld(); w(44); eq(); y next(); z call_lp(); z }
u call() { next(); call_lp(); next(); w(16); add(); emit(); }

u unary() {
    tk(); ld(); w(1); eq(); tk(); ld(); w(2); eq(); or_(); y tv(); ld(); lit_(); next(); s(); z
    tk(); ld(); w(40); eq(); y next(); expr(); next(); s(); z
    tv(); ld(); sym(); next();
    tk(); ld(); w(40); eq(); y call(); s(); z
    w(8); add(); lit_(); x(ld); emit();
}

u op() {
    tk(); ld(); w(43);  eq(); y x(add);  s(); z
    tk(); ld(); w(45);  eq(); y x(sub);  s(); z
    tk(); ld(); w(42);  eq(); y x(mul);  s(); z
    tk(); ld(); w(47);  eq(); y x(div_); s(); z
    tk(); ld(); w(38);  eq(); y x(and_); s(); z
    tk(); ld(); w(124); eq(); y x(or_);  s(); z
    tk(); ld(); w(60);  eq(); y x(lt);   s(); z
    tk(); ld(); w(61);  eq(); y next(); x(eq); s(); z
    w(0);
}

u expr() { unary(); op(); dup(); y next(); unary(); emit(); s(); z drop(); }

u block_lp() { tk(); ld(); w(125); eq(); zeq(); y stmt(); block_lp(); z }
u ret_val() { tk(); ld(); w(59); eq(); y w(0); lit_(); s(); z expr(); }

u stmt() {
    tk(); ld(); w(123); eq(); y next(); block_lp(); next(); s(); z
    tv(); ld(); w(115448720962257); eq(); y
        next(); unary(); x(c); emit(); mark(); stmt();
        tv(); ld(); w(7803895936660279953); eq(); y
            next(); x(d); emit(); mark(); swap(); resolve(); stmt();
        z
        resolve(); s();
    z
    tv(); ld(); w(16412579264062947481); eq(); y
        next(); here(); unary(); x(c); emit(); mark(); stmt();
        x(d); emit(); swap(); emit(); resolve(); s();
    z
    tv(); ld(); w(12835492275173899944); eq(); y
        next(); ret_val();
        x(d); emit(); here(); rets(); ld(); emit(); rets(); st(); next(); s();
    z
    tv(); ld(); sym(); next();
    tk(); ld(); w(61); eq(); y next(); expr(); w(8); add(); lit_(); x(st); emit(); next(); s(); z
    call(); x(drop); emit(); next();
}

u save() {
    over(); sv(); ld(); nsv(); ld(); w(8); mul(); add(); st();
    nsv(); ld(); w(1); add(); nsv(); st();
    swap(); w(8); add(); dup(); lit_(); x(ld); emit(); x(o); emit();
    swap(); y w(0); lit_(); z lit_(); x(st); emit();
}

u restore_lp() { dup(); y w(1); sub(); dup(); w(8); mul(); sv(); ld(); add(); ld(); w(8); add(); x(p); emit(); lit_(); x(st); emit(); restore_lp(); z }
u restore() { nsv(); ld(); restore_lp(); drop(); }
u fixrets_lp() { dup(); y dup(); ld(); swap(); here(); swap(); st(); fixrets_lp(); z }
u fixrets() { rets(); ld(); fixrets_lp(); drop(); }
u docol() { }

u args_lp() { tk(); ld(); w(41); eq(); zeq(); y next(); tv(); ld(); sym(); swap(); w(1); add(); next(); tk(); ld(); w(44); eq(); y next(); z args_lp(); z }
u drop_lp() { dup(); y swap(); drop(); w(1); sub(); drop_lp(); z }
u save_lp() { dup(); y swap(); w(0); save(); w(1); sub(); save_lp(); z }
u loc_lp()  { tv(); ld(); w(12175917008111577660); eq(); y next(); tv(); ld(); sym(); w(1); save(); next(); next(); loc_lp(); z }

u fn() {
    fe(); st(); w(0); nsv(); st(); w(0); rets(); st(); next();
    w(0); args_lp(); next();
    tk(); ld(); w(59); eq(); y drop_lp(); drop(); next(); s(); z
    x(docol); ld(); fe(); ld(); w(16); add(); st();
    here(); fe(); ld(); w(24); add(); st();
    save_lp(); drop(); next();
    loc_lp(); block_lp();
    w(0); lit_(); fixrets(); restore(); x(s); emit(); next();
}

u top_item() { tk(); ld(); w(40); eq(); y fn(); s(); z drop(); next(); }
u top() { tk(); ld(); y next(); tv(); ld(); sym(); next(); top_item(); top(); z }

u st_t()  { dup(); o(); swap(); st(); p(); }
u stb_t() { dup(); o(); swap(); stb(); p(); }
u noop()  { }
u alias() { over(); ld(); over(); w(16); add(); st(); swap(); w(8); add(); ld(); swap(); w(24); add(); st(); }

u builtins() {
    x(ld);    w(118747255846888);    sym(); alias();
    x(st_t);  w(126443837244381);    sym(); alias();
    x(ldb);   w(103420063729090458); sym(); alias();
    x(stb_t); w(110133681729622249); sym(); alias();
    x(noop);  w(83);                 sym(); alias();
    x(sys);   w(110139179287763321); sym(); alias();
}

u run() {
    w(4194304); alloc(); syms(); st();
    w(65536);   alloc(); sv();   st();
    builtins();
    w(8); add(); dup(); w(5312961139698652808); sym(); w(8); add(); st();
    ld(); slurp(); tp(); st(); next(); top();
    w(14677543176124493650); sym(); w(16); add(); exec();
    w(0); swap(); w(0); w(0); sys();
}

#if 0
run();
#endif
