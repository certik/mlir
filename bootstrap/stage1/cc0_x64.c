// cc0_x64.c -- x86_64 code generator for cc0.c. Written in T (see T.md).
// Concatenated before cc0.c: `cat cc0_x64.c cc0.c > cc0_all.c`.
//
// Registers: a is rax, sp is rsp, bp is rbp; r14 holds the host function
// table (function n at r14 + 2 * n) and r15 holds the writable data copy.
#include "t.h"

long cg_code;
long cg_clen;
long cg_data;
long cg_dlen;
long cg_dlab;
long cg_lab;
long cg_fixes;
long cg_nfix;
long cg_tmp;

void cg_emit(long b) { stb(cg_code + cg_clen, b); cg_clen = cg_clen + 1; }
long cg_hex(long c) { if (c < 97) { return c - 48; } return c - 87; }
void cg_w(long s) {
    while (ldb(s)) {
        cg_emit((16 * cg_hex(ldb(s))) + cg_hex(ldb(s + 1)));
        s = s + 2;
    }
}
void cg_fix(long n) {
    long f;
    f = cg_fixes + (16 * cg_nfix);
    st(f, cg_clen - 4);
    st(f + 8, n);
    cg_nfix = cg_nfix + 1;
}
void cg_fail(long msg) {
    long n;
    n = 0;
    while (ldb(msg + n)) { n = n + 1; }
    sys(2, 2, S("cc0_x64: "), 9);
    sys(2, 2, msg, n);
    sys(0, 1, 0, 0);
}
void cg_quad(long n) {
    long i;
    st(cg_tmp, n);
    i = 0;
    while (i < 8) { cg_emit(ldb(cg_tmp + i)); i = i + 1; }
}
void cg_put4(long a, long v) {
    long i;
    st(cg_tmp, v);
    i = 0;
    while (i < 4) { stb(a + i, ldb(cg_tmp + i)); i = i + 1; }
}
void cg_patch() {
    long i;
    long f;
    long at;
    long d;
    i = 0;
    while (i < cg_nfix) {
        f = cg_fixes + (16 * i);
        at = ld(f);
        d = ld(cg_lab + (8 * ld(f + 8)));
        if (d == 0) { cg_fail(S("undefined label")); }
        cg_put4(cg_code + at, (d - 1) - (at + 4));
        i = i + 1;
    }
}

void cg_label(long l) { st(cg_lab + (8 * l), cg_clen + 1); }
void cg_dlabel(long l) { st(cg_dlab + (8 * l), cg_dlen + 1); }
void cg_db(long b) { stb(cg_data + cg_dlen, b); cg_dlen = cg_dlen + 1; }
void cg_dzero(long n) { cg_dlen = cg_dlen + n; }

void cg_opn(long k, long v) {
    if (k == 0) {                       // LEA v
        cg_w(S("48b8")); cg_quad(v); cg_w(S("4801e8"));
    } else if (k == 1) {                // IMM v
        cg_w(S("48b8")); cg_quad(v);
    } else if (k == 6) {                // ENT v
        cg_w(S("554889e548b9")); cg_quad(v); cg_w(S("4829cc"));
    } else if (k == 7) {                // ADJ v
        cg_w(S("48b9")); cg_quad(v); cg_w(S("4801cc"));
    } else {                            // SYS v (k == 30)
        cg_w(S("5a5e5f4d8d5e")); cg_emit(2 * v); cg_w(S("41ffd3"));
    }
}

void cg_opl(long k, long l) {
    long d;
    if (k == 1) {                       // IMM @l
        d = ld(cg_dlab + (8 * l));
        if (d) {
            cg_w(S("48b8")); cg_quad(d - 1); cg_w(S("4c01f8"));
        } else {
            cg_w(S("488d0500000000")); cg_fix(l);
        }
    } else if (k == 2) {                // JMP @l
        cg_w(S("e900000000")); cg_fix(l);
    } else if (k == 3) {                // JSR @l
        cg_w(S("e800000000")); cg_fix(l);
    } else if (k == 4) {                // BZ @l
        cg_w(S("4885c00f8400000000")); cg_fix(l);
    } else {                            // BNZ @l (k == 5)
        cg_w(S("4885c00f8500000000")); cg_fix(l);
    }
}

void cg_op(long k) {
    if (k == 8) { cg_w(S("4889ec5dc3")); }
    else if (k == 9) { cg_w(S("488b00")); }
    else if (k == 10) { cg_w(S("480fbe00")); }
    else if (k == 11) { cg_w(S("59488901")); }
    else if (k == 12) { cg_w(S("598801480fbec0")); }
    else if (k == 13) { cg_w(S("50")); }
    else if (k == 14) { cg_w(S("594809c8")); }
    else if (k == 15) { cg_w(S("594831c8")); }
    else if (k == 16) { cg_w(S("594821c8")); }
    else if (k < 23) {
        cg_w(S("594839c1"));
        if (k == 17) { cg_w(S("0f94c0")); }
        else if (k == 18) { cg_w(S("0f95c0")); }
        else if (k == 19) { cg_w(S("0f9cc0")); }
        else if (k == 20) { cg_w(S("0f9fc0")); }
        else if (k == 21) { cg_w(S("0f9ec0")); }
        else { cg_w(S("0f9dc0")); }
        cg_w(S("480fb6c0"));
    } else if (k == 23) { cg_w(S("4889c15848d3e0")); }
    else if (k == 24) { cg_w(S("4889c15848d3f8")); }
    else if (k == 25) { cg_w(S("594801c8")); }
    else if (k == 26) { cg_w(S("594829c14889c8")); }
    else if (k == 27) { cg_w(S("59480fafc1")); }
    else if (k == 28) { cg_w(S("4889c158489948f7f9")); }
    else { cg_w(S("4889c158489948f7f94889d0")); }
}

void cg_init() {
    cg_code = sys(5, 268435456, 0, 0);
    cg_data = sys(5, 16777216, 0, 0);
    cg_dlab = sys(5, 8388608, 0, 0);
    cg_lab = sys(5, 8388608, 0, 0);
    cg_fixes = sys(5, 67108864, 0, 0);
    cg_tmp = sys(5, 16, 0, 0);
    // startup: jmp +0 (0xe9 marker for seed0), save host table & args,
    // alloc 256 MiB stack, call label 0 (copy data to r15), push argc/argv.
    cg_w(S("e900000000"));
    cg_w(S("4989d6"));
    cg_w(S("4989fc"));
    cg_w(S("4989f5"));
    cg_w(S("bf00000010"));
    cg_w(S("4d8d5e0a41ffd3"));
    cg_w(S("488da000000010"));
    cg_w(S("e800000000"));
    cg_fix(0);
    cg_w(S("41544155"));
}

void cg_finish() {
    long n;
    long r;
    cg_db(0);
    while (cg_dlen & 7) { cg_db(0); }
    n = 0;
    while (n < cg_dlen) { cg_emit(ldb(cg_data + n)); n = n + 1; }
    // label 0: copy data before it to r15 = alloc(dlen)
    st(cg_lab, cg_clen + 1);
    cg_w(S("488d35f9ffffff"));
    cg_w(S("48b8")); cg_quad(cg_dlen);
    cg_w(S("4829c6"));
    cg_w(S("4889f3"));
    cg_w(S("4889c5"));
    cg_w(S("4889c7"));
    cg_w(S("4d8d5e0a41ffd3"));
    cg_w(S("4989c7"));
    cg_w(S("4889c74889de4889e9f3a4c3"));
    cg_patch();
    n = 0;
    while (n < cg_clen) {
        r = sys(2, 1, cg_code + n, cg_clen - n);
        if ((0 < r) == 0) { cg_fail(S("write error")); }
        n = n + r;
    }
}
