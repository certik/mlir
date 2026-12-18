// t_cc.c -- T compiler (see T.md) written in Forth-C (valid C with fc.h).
// Runs directly on seed0 (zero Forth!) OR compiles natively with clang -fwrapv:
//
//     seed0 stage1/t_cc.c PROGRAM.c [ARGS...]
//     clang -fwrapv stage1/t_cc.c -o t_cc && ./t_cc PROGRAM.c [ARGS...]
#include "fc.h"

// ---------------------------------------------------------------- helpers
void swap() { vars(); push(32); add(); st(); vars(); push(40); add(); st(); vars(); push(32); add(); ld(); vars(); push(40); add(); ld(); }
void over() { tor(); dup(); rfr(); swap(); }
void here() { vars(); ld(); }
void emit() { here(); st(); here(); push(8); add(); vars(); st(); }
void sub()  { push(18446744073709551615); mul(); add(); }
void zeq()  { IF push(0); ret(); THEN push(1); }
void eq()   { sub(); zeq(); }
void or_()  { over(); over(); and_(); tor(); add(); rfr(); sub(); }
void in()   { tor(); over(); swap(); lt(); zeq(); swap(); rfr(); lt(); and_(); }
void alloc() { push(5); swap(); push(0); push(0); sys(); }
void slurp() {
    push(3); swap(); push(0); push(0); sys();
    push(16777216); alloc(); dup(); tor();
    BEGIN over(); over(); tor(); tor(); push(1); rfr(); rfr(); push(1048576); sys(); dup(); push(0); swap(); lt(); WHILE add(); REPEAT
    drop(); drop(); drop(); rfr();
}

// ---------------------------------------------------------------- lexer
VAR(p);
VAR(tk);
VAR(tv);

void ch()  { p(); ld(); ldb(); }
void adv() { p(); ld(); push(1); add(); p(); st(); }
void idch() { dup(); push(48); push(58); in(); over(); push(65); push(91); in(); or_(); over(); push(97); push(123); in(); or_(); swap(); push(95); eq(); or_(); }
void skipline() { BEGIN ch(); dup(); push(10); eq(); swap(); zeq(); or_(); zeq(); WHILE adv(); REPEAT }
void num() { push(0); BEGIN ch(); push(48); push(58); in(); WHILE push(10); mul(); ch(); push(48); sub(); add(); adv(); REPEAT tv(); st(); push(1); tk(); st(); }
void str() { adv(); p(); ld(); tv(); st(); BEGIN ch(); push(34); eq(); zeq(); WHILE adv(); REPEAT push(0); p(); ld(); stb(); adv(); push(2); tk(); st(); }
void name() { push(0); BEGIN ch(); idch(); WHILE push(1099511628211); mul(); ch(); add(); adv(); REPEAT tv(); st(); push(3); tk(); st(); }

void next() {
    ch(); zeq(); IF push(0); tk(); st(); ret(); THEN
    ch(); push(33); lt(); IF adv(); next(); ret(); THEN
    ch(); push(35); eq(); IF skipline(); next(); ret(); THEN
    ch(); push(47); eq(); p(); ld(); push(1); add(); ldb(); push(47); eq(); and_(); IF skipline(); next(); ret(); THEN
    ch(); push(48); push(58); in(); IF num(); ret(); THEN
    ch(); push(39); eq(); IF p(); ld(); push(1); add(); ldb(); tv(); st(); p(); ld(); push(3); add(); p(); st(); push(1); tk(); st(); ret(); THEN
    ch(); push(34); eq(); IF str(); ret(); THEN
    ch(); idch(); IF name(); ret(); THEN
    ch(); tk(); st(); push(0); tv(); st(); adv();
}

// ---------------------------------------------------------------- symbols
VAR(syms);
void sym() {
    dup(); push(65535); and_(); push(32); mul(); syms(); ld(); add();
    BEGIN dup(); ld(); zeq(); IF over(); over(); st(); THEN over(); over(); ld(); eq(); zeq(); WHILE push(32); add(); REPEAT
    swap(); drop();
}

// ---------------------------------------------------------------- codegen
void lit_()   { XT(lit); emit(); emit(); }
void mark()   { here(); push(0); emit(); }
void resolve() { here(); swap(); st(); }

FWD(expr);

void call() {
    next();
    BEGIN tk(); ld(); push(41); eq(); zeq(); WHILE
        expr(); tk(); ld(); push(44); eq(); IF next(); THEN
    REPEAT
    next(); push(16); add(); emit();
}

void unary() {
    tk(); ld(); push(1); eq(); tk(); ld(); push(2); eq(); or_(); IF tv(); ld(); lit_(); next(); ret(); THEN
    tk(); ld(); push(40); eq(); IF next(); expr(); next(); ret(); THEN
    tv(); ld(); sym(); next();
    tk(); ld(); push(40); eq(); IF call(); ret(); THEN
    push(8); add(); lit_(); XT(ld); emit();
}

void op() {
    tk(); ld(); push(43);  eq(); IF XT(add);  ret(); THEN
    tk(); ld(); push(45);  eq(); IF XT(sub);  ret(); THEN
    tk(); ld(); push(42);  eq(); IF XT(mul);  ret(); THEN
    tk(); ld(); push(47);  eq(); IF XT(div_); ret(); THEN
    tk(); ld(); push(38);  eq(); IF XT(and_); ret(); THEN
    tk(); ld(); push(124); eq(); IF XT(or_);  ret(); THEN
    tk(); ld(); push(60);  eq(); IF XT(lt);   ret(); THEN
    tk(); ld(); push(61);  eq(); IF next(); XT(eq); ret(); THEN
    push(0);
}

void expr() {
    unary(); op(); dup(); IF next(); unary(); emit(); ret(); THEN drop();
}

VAR(rets);
void stmt() {
    tk(); ld(); push(123); eq(); IF next(); BEGIN tk(); ld(); push(125); eq(); zeq(); WHILE stmt(); REPEAT next(); ret(); THEN
    tv(); ld(); push(115448720962257); eq(); IF // if
        next(); unary(); XT(jz); emit(); mark(); stmt();
        tv(); ld(); push(7803895936660279953); eq(); IF // else
            next(); XT(jmp); emit(); mark(); swap(); resolve(); stmt();
        THEN
        resolve(); ret();
    THEN
    tv(); ld(); push(16412579264062947481); eq(); IF // while
        next(); here(); unary(); XT(jz); emit(); mark(); stmt();
        XT(jmp); emit(); swap(); emit(); resolve(); ret();
    THEN
    tv(); ld(); push(12835492275173899944); eq(); IF // return
        next(); tk(); ld(); push(59); eq(); IF push(0); lit_(); ELSE expr(); THEN
        XT(jmp); emit(); here(); rets(); ld(); emit(); rets(); st(); next(); ret();
    THEN
    tv(); ld(); sym(); next();
    tk(); ld(); push(61); eq(); IF next(); expr(); push(8); add(); lit_(); XT(st); emit(); next(); ret(); THEN
    call(); XT(drop); emit(); next();
}

VAR(sv);
VAR(nsv);
VAR(fe);

void save() {
    over(); sv(); ld(); nsv(); ld(); push(8); mul(); add(); st();
    nsv(); ld(); push(1); add(); nsv(); st();
    swap(); push(8); add(); dup(); lit_(); XT(ld); emit(); XT(tor); emit();
    swap(); IF push(0); lit_(); THEN lit_(); XT(st); emit();
}

void restore() {
    nsv(); ld();
    BEGIN dup(); WHILE
        push(1); sub(); dup(); push(8); mul(); sv(); ld(); add(); ld();
        push(8); add(); XT(rfr); emit(); lit_(); XT(st); emit();
    REPEAT
    drop();
}

void fixrets() {
    rets(); ld();
    BEGIN dup(); WHILE dup(); ld(); swap(); here(); swap(); st(); REPEAT
    drop();
}

void docol() { }

void fn() {
    fe(); st(); push(0); nsv(); st(); push(0); rets(); st(); next();
    push(0);
    BEGIN tk(); ld(); push(41); eq(); zeq(); WHILE
        next(); tv(); ld(); sym(); swap(); push(1); add(); next();
        tk(); ld(); push(44); eq(); IF next(); THEN
    REPEAT
    next();
    tk(); ld(); push(59); eq(); IF
        BEGIN dup(); WHILE swap(); drop(); push(1); sub(); REPEAT
        drop(); next(); ret();
    THEN
    XT(docol); ld(); fe(); ld(); push(16); add(); st();
    here(); fe(); ld(); push(24); add(); st();
    BEGIN dup(); WHILE swap(); push(0); save(); push(1); sub(); REPEAT
    drop(); next();
    BEGIN tv(); ld(); push(12175917008111577660); eq(); WHILE // long
        next(); tv(); ld(); sym(); push(1); save(); next(); next();
    REPEAT
    BEGIN tk(); ld(); push(125); eq(); zeq(); WHILE stmt(); REPEAT
    push(0); lit_(); fixrets(); restore(); XT(ret); emit(); next();
}

void top() {
    BEGIN tk(); ld(); WHILE
        next(); tv(); ld(); sym(); next();
        tk(); ld(); push(40); eq(); IF fn(); ELSE drop(); next(); THEN
    REPEAT
}

// ---------------------------------------------------------------- builtins
void st_t()  { dup(); tor(); swap(); st(); rfr(); }
void stb_t() { dup(); tor(); swap(); stb(); rfr(); }
void noop()  { }
void alias() { over(); ld(); over(); push(16); add(); st(); swap(); push(8); add(); ld(); swap(); push(24); add(); st(); }

void builtins() {
    XT(ld);    push(118747255846888);    sym(); alias(); // ld
    XT(st_t);  push(126443837244381);    sym(); alias(); // st
    XT(ldb);   push(103420063729090458); sym(); alias(); // ldb
    XT(stb_t); push(110133681729622249); sym(); alias(); // stb
    XT(noop);  push(83);                 sym(); alias(); // S
    XT(sys);   push(110139179287763321); sym(); alias(); // sys
}

void run() {
    push(4194304); alloc(); syms(); st();
    push(65536);   alloc(); sv();   st();
    builtins();
    push(8); add(); dup(); push(5312961139698652808); sym(); push(8); add(); st(); // argv
    ld(); slurp(); p(); st(); next(); top();
    push(14677543176124493650); sym(); push(16); add(); exec(); // start
    push(0); swap(); push(0); push(0); sys();
}

MAIN(run);
