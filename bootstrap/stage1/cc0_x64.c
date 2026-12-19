// cc0_x64.c -- x86_64 code generator for cc0.c (concatenated after cc0.c).
// Registers: a is rax, sp is rsp, bp is rbp; r14 holds the host function
// table (function n at r14 + 2 * n) and r15 holds the writable data copy.

void cg_fix(long n) {
    long f;
    f = cg_fixes + (16 * cg_nfix);
    st(f, cg_clen - 4);
    st(f + 8, n);
    cg_nfix = cg_nfix + 1;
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

void cg_opn(long k, long v) {
    if (k == 0) { cg_w(S("48b8")); cg_quad(v); cg_w(S("4801e8")); }
    else if (k == 1) { cg_w(S("48b8")); cg_quad(v); }
    else if (k == 6) { cg_w(S("554889e548b9")); cg_quad(v); cg_w(S("4829cc")); }
    else if (k == 7) { cg_w(S("48b9")); cg_quad(v); cg_w(S("4801cc")); }
    else { cg_w(S("5a5e5f4d8d5e")); cg_emit(2 * v); cg_w(S("41ffd3")); }
}

void cg_opl(long k, long l) {
    long d;
    if (k == 1) {
        d = ld(cg_dlab + (8 * l));
        if (d) { cg_w(S("48b8")); cg_quad(d - 1); cg_w(S("4c01f8")); }
        else { cg_w(S("488d0500000000")); cg_fix(l); }
    } else if (k == 2) { cg_w(S("e900000000")); cg_fix(l); }
    else if (k == 3) { cg_w(S("e800000000")); cg_fix(l); }
    else if (k == 4) { cg_w(S("4885c00f8400000000")); cg_fix(l); }
    else { cg_w(S("4885c00f8500000000")); cg_fix(l); }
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

void cg_start() {
    cg_w(S("e900000000"));
    cg_w(S("4989d64989fc4989f5bf000000104d8d5e0a41ffd3488da000000010"));
    cg_w(S("e800000000"));
    cg_fix(0);
    cg_w(S("41544155"));
}

void cg_end() {
    st(cg_lab, cg_clen + 1);
    cg_w(S("488d35f9ffffff48b8")); cg_quad(cg_dlen);
    cg_w(S("4829c64889f34889c54889c74d8d5e0a41ffd34989c74889c74889de4889e9f3a4c3"));
    cg_patch();
}
