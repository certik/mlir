// cc0_arm64.c -- aarch64 code generator for cc0.c (concatenated after cc0.c).
// Registers: a is x0, sp is x26 (8-byte slots), bp is x29; x27 holds the host
// function table (function n at x27 + 4 * n) and x28 holds the writable data.

void cg_fix(long kind, long n) {
    long f;
    f = cg_fixes + (24 * cg_nfix);
    st(f, cg_clen - 4);
    st(f + 8, kind);
    st(f + 16, n);
    cg_nfix = cg_nfix + 1;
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
void cg_pop1() { cg_w(S("418740f8")); }

void cg_opn(long k, long v) {
    if (k == 0) { cg_lit(S("40000058"), v); cg_w(S("a003008b")); }
    else if (k == 1) { cg_lit(S("40000058"), v); }
    else if (k == 6) {
        cg_w(S("5e8f1ff85d8f1ff8fd031aaa"));
        cg_lit(S("50000058"), v); cg_w(S("5a0310cb"));
    } else if (k == 7) { cg_lit(S("50000058"), v); cg_w(S("5a03108b")); }
    else {
        cg_w(S("428740f8418740f8408740f8"));
        cg_emit(112); cg_emit(3 + (16 * v)); cg_emit(0); cg_emit(145);
        cg_w(S("00023fd6"));
    }
}

void cg_opl(long k, long l) {
    long d;
    if (k == 1) {
        d = ld(cg_dlab + (8 * l));
        if (d) { cg_lit(S("40000058"), d - 1); cg_w(S("00001c8b")); }
        else { cg_w(S("00000010")); cg_fix('A', l); }
    } else if (k == 2) { cg_w(S("00000014")); cg_fix('B', l); }
    else if (k == 3) { cg_w(S("00000094")); cg_fix('B', l); }
    else if (k == 4) { cg_w(S("000000b4")); cg_fix('C', l); }
    else { cg_w(S("000000b5")); cg_fix('C', l); }
}

void cg_op(long k) {
    if (k == 8) { cg_w(S("fa031daa5d8740f85e8740f8c0035fd6")); }
    else if (k == 9) { cg_w(S("000040f9")); }
    else if (k == 10) { cg_w(S("00008039")); }
    else if (k == 11) { cg_pop1(); cg_w(S("200000f9")); }
    else if (k == 12) { cg_pop1(); cg_w(S("20000039001c4093")); }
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
        else { cg_w(S("300cc09a0086009b")); }
    }
}

void cg_start() {
    cg_w(S("01000014fb0302aaf30300aaf40301aa0000a2d27053009100023fd61000a2d21a00108b"));
    cg_w(S("00000094"));
    cg_fix('B', 0);
    cg_w(S("538f1ff8548f1ff8"));
}

void cg_end() {
    st(cg_lab, cg_clen + 1);
    cg_w(S("09000010"));
    cg_lit(S("4a000058"), cg_dlen);
    cg_w(S("29010acbf5031eaae0030aaa7053009100023fd6fc0300aa2b1540380b1400384a0500f1a1ffff54a0025fd6"));
    cg_patch();
}
