// cc0_arm64.c -- aarch64 code generator for cc0.c. Written in T (see T.md).
// Concatenated before cc0.c: `cat cc0_arm64.c cc0.c > cc0_all.c`.
//
// Registers: a is x0, sp is x26 (8-byte slots), bp is x29; x27 holds the host
// function table (function n at x27 + 4 * n) and x28 holds the writable data.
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
void cg_fix(long kind, long n) {
    long f;
    f = cg_fixes + (24 * cg_nfix);
    st(f, cg_clen - 4);
    st(f + 8, kind);
    st(f + 16, n);
    cg_nfix = cg_nfix + 1;
}
void cg_fail(long msg) {
    long n;
    n = 0;
    while (ldb(msg + n)) { n = n + 1; }
    sys(2, 2, S("cc0_arm64: "), 11);
    sys(2, 2, msg, n);
    sys(0, 1, 0, 0);
}
void cg_quad(long n) {
    long i;
    st(cg_tmp, n);
    i = 0;
    while (i < 8) { cg_emit(ldb(cg_tmp + i)); i = i + 1; }
}
void cg_lit(long s, long n) { cg_w(s); cg_w(S("03000014")); cg_quad(n); }
long cg_get4(long a) {
    return ((ldb(a) + (256 * ldb(a + 1))) + (65536 * ldb(a + 2))) + (16777216 * ldb(a + 3));
}
void cg_put4(long a, long v) {
    long i;
    i = 0;
    while (i < 4) { stb(a + i, v); v = v / 256; i = i + 1; }
}
void cg_patch() {
    long i;
    long f;
    long d;
    long v;
    i = 0;
    while (i < cg_nfix) {
        f = cg_fixes + (24 * i);
        d = ld(cg_lab + (8 * ld(f + 16)));
        if (d == 0) { cg_fail(S("undefined label")); }
        d = (d - 1) - ld(f);
        v = cg_get4(cg_code + ld(f));
        if (ld(f + 8) == 'B') { v = v | ((d / 4) & 67108863); }
        else if (ld(f + 8) == 'C') { v = v | (((d / 4) & 524287) * 32); }
        else { v = (v | ((d & 3) * 536870912)) | (((d / 4) & 524287) * 32); }
        cg_put4(cg_code + ld(f), v);
        i = i + 1;
    }
}

void cg_label(long l) { st(cg_lab + (8 * l), cg_clen + 1); }
void cg_dlabel(long l) { st(cg_dlab + (8 * l), cg_dlen + 1); }
void cg_db(long b) { stb(cg_data + cg_dlen, b); cg_dlen = cg_dlen + 1; }
void cg_dzero(long n) { cg_dlen = cg_dlen + n; }
void cg_pop1() { cg_w(S("418740f8")); }

void cg_opn(long k, long v) {
    if (k == 0) {                       // LEA v
        cg_lit(S("40000058"), v); cg_w(S("a003008b"));
    } else if (k == 1) {                // IMM v
        cg_lit(S("40000058"), v);
    } else if (k == 6) {                // ENT v
        cg_w(S("5e8f1ff8")); cg_w(S("5d8f1ff8")); cg_w(S("fd031aaa"));
        cg_lit(S("50000058"), v); cg_w(S("5a0310cb"));
    } else if (k == 7) {                // ADJ v
        cg_lit(S("50000058"), v); cg_w(S("5a03108b"));
    } else {                            // SYS v (k == 30)
        cg_w(S("428740f8")); cg_w(S("418740f8")); cg_w(S("408740f8"));
        cg_emit(112); cg_emit(3 + (16 * v)); cg_emit(0); cg_emit(145);
        cg_w(S("00023fd6"));
    }
}

void cg_opl(long k, long l) {
    long d;
    if (k == 1) {                       // IMM @l
        d = ld(cg_dlab + (8 * l));
        if (d) {
            cg_lit(S("40000058"), d - 1); cg_w(S("00001c8b"));
        } else {
            cg_w(S("00000010")); cg_fix('A', l);
        }
    } else if (k == 2) {                // JMP @l
        cg_w(S("00000014")); cg_fix('B', l);
    } else if (k == 3) {                // JSR @l
        cg_w(S("00000094")); cg_fix('B', l);
    } else if (k == 4) {                // BZ @l
        cg_w(S("000000b4")); cg_fix('C', l);
    } else {                            // BNZ @l (k == 5)
        cg_w(S("000000b5")); cg_fix('C', l);
    }
}

void cg_op(long k) {
    if (k == 8) { cg_w(S("fa031daa")); cg_w(S("5d8740f8")); cg_w(S("5e8740f8")); cg_w(S("c0035fd6")); }
    else if (k == 9) { cg_w(S("000040f9")); }
    else if (k == 10) { cg_w(S("00008039")); }
    else if (k == 11) { cg_pop1(); cg_w(S("200000f9")); }
    else if (k == 12) { cg_pop1(); cg_w(S("20000039")); cg_w(S("001c4093")); }
    else if (k == 13) { cg_w(S("408f1ff8")); }
    else {
        cg_pop1();
        if (k == 14) { cg_w(S("200000aa")); }
        else if (k == 15) { cg_w(S("200000ca")); }
        else if (k == 16) { cg_w(S("2000008a")); }
        else if (k < 23) {
            cg_w(S("3f0000eb"));
            if (k == 17) { cg_w(S("e0179f9a")); }
            else if (k == 18) { cg_w(S("e0079f9a")); }
            else if (k == 19) { cg_w(S("e0a79f9a")); }
            else if (k == 20) { cg_w(S("e0d79f9a")); }
            else if (k == 21) { cg_w(S("e0c79f9a")); }
            else { cg_w(S("e0b79f9a")); }
        }
        else if (k == 23) { cg_w(S("2020c09a")); }
        else if (k == 24) { cg_w(S("2028c09a")); }
        else if (k == 25) { cg_w(S("2000008b")); }
        else if (k == 26) { cg_w(S("200000cb")); }
        else if (k == 27) { cg_w(S("207c009b")); }
        else if (k == 28) { cg_w(S("200cc09a")); }
        else { cg_w(S("300cc09a")); cg_w(S("0086009b")); }
    }
}

void cg_init() {
    cg_code = sys(5, 268435456, 0, 0);
    cg_data = sys(5, 16777216, 0, 0);
    cg_dlab = sys(5, 8388608, 0, 0);
    cg_lab = sys(5, 8388608, 0, 0);
    cg_fixes = sys(5, 67108864, 0, 0);
    cg_tmp = sys(5, 16, 0, 0);
    // startup: b #4 (0x14 marker for seed0), save host table & args,
    // alloc 256 MiB stack, bl label 0 (copy data to x28), push argc/argv.
    cg_w(S("01000014"));
    cg_w(S("fb0302aa"));
    cg_w(S("f30300aa"));
    cg_w(S("f40301aa"));
    cg_w(S("0000a2d2"));
    cg_w(S("70530091"));
    cg_w(S("00023fd6"));
    cg_w(S("1000a2d2"));
    cg_w(S("1a00108b"));
    cg_w(S("00000094"));
    cg_fix('B', 0);
    cg_w(S("538f1ff8"));
    cg_w(S("548f1ff8"));
}

void cg_finish() {
    long n;
    long r;
    cg_db(0);
    while (cg_dlen & 7) { cg_db(0); }
    n = 0;
    while (n < cg_dlen) { cg_emit(ldb(cg_data + n)); n = n + 1; }
    // label 0: copy data before it to x28 = alloc(dlen)
    st(cg_lab, cg_clen + 1);
    cg_w(S("09000010"));
    cg_lit(S("4a000058"), cg_dlen);
    cg_w(S("29010acb"));
    cg_w(S("f5031eaa"));
    cg_w(S("e0030aaa"));
    cg_w(S("70530091"));
    cg_w(S("00023fd6"));
    cg_w(S("fc0300aa"));
    cg_w(S("2b154038"));
    cg_w(S("0b140038"));
    cg_w(S("4a0500f1"));
    cg_w(S("a1ffff54"));
    cg_w(S("a0025fd6"));
    cg_patch();
    n = 0;
    while (n < cg_clen) {
        r = sys(2, 1, cg_code + n, cg_clen - n);
        if ((0 < r) == 0) { cg_fail(S("write error")); }
        n = n + r;
    }
}
