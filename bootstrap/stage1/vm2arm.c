// vm2arm.c -- translates a bootstrap VM program (see VM.md) to an aarch64
// image that seed0 runs. Written in T (see T.md).
//
//     seed0 vm2arm.c < PROGRAM.vm > PROGRAM        then: seed0 PROGRAM ...
//
// Every VM operation becomes a fixed sequence of instructions. The machine
// registers: a is x0, sp is x26 (8-byte slots, so that the real sp stays
// 16-byte aligned for the host functions), bp is x29; x27 holds the host
// function table and x28 the data. The VM's labels are resolved at the end:
// every branch to a label is recorded and patched once all labels are known.
//
// The data (the strings and the global variables: everything that is not an
// operation) cannot stay in the code, which is not writable. It is collected
// and placed after the code; at start up, the code at label 0 copies it to
// newly allocated memory at x28, and `IMM @N` of a data label N becomes
// x28 + (the offset of N in the data). A data label must be defined before
// its first use, which is what cc_s and cc0 do.
//
// Each instruction is written as its 4 bytes in hex, in memory order (little
// endian): "408f1ff8" is the instruction 0xf81f8f40.
#include "t.h"

void emit(long b);
long hexdigit(long c);
void w(long s);
void fix(long kind, long n);
void fail(long msg);
void quad(long n);
void lit(long s, long n);
long get4(long a);
void put4(long a, long v);
void patch();
void skip();
long number();
void operand();
long opcode();
void db(long b);
void datalabels();
void codelabels();
void pop1();
void op(long k);
void token();

long src;           // the input
long pp;            // the position in the input
long code;          // the image
long clen;
long data;          // the data
long dlen;
long dlab;          // dlab[N]: 1 + the data offset of label N, or 0
long lab;           // lab[N]: the offset of code label N in the image
long fixes;         // the branches to patch: offset, kind, label
long nfix;
long pend;          // the labels defined since the last operation or data
long npend;
long arg;           // the operand of an operation
long isl;           // 1: the operand is a label
long tmp;           // 8 bytes

// A byte of the image.
void emit(long b) {
    stb(code + clen, b);
    clen = clen + 1;
}

long hexdigit(long c) {
    if (c < 97) return c - 48;
    return c - 87;
}

// Bytes given in hex: an instruction is 8 hex digits.
void w(long s) {
    while (ldb(s)) {
        emit((16 * hexdigit(ldb(s))) + hexdigit(ldb(s + 1)));
        s = s + 2;
    }
}

// The instruction just written branches to label n: B (b, bl: 26 bits),
// C (cbz, cbnz: 19 bits at bit 5) or A (adr).
void fix(long kind, long n) {
    long f;
    f = fixes + (24 * nfix);
    st(f, clen - 4);
    st(f + 8, kind);
    st(f + 16, n);
    nfix = nfix + 1;
}

void fail(long msg) {
    long n;
    n = 0;
    while (ldb(msg + n)) n = n + 1;
    sys(2, 2, (long)"vm2arm: ", 8);
    sys(2, 2, msg, n);
    sys(0, 1, 0, 0);
}

// The 8 bytes of n.
void quad(long n) {
    long i;
    st(tmp, n);
    i = 0;
    while (i < 8) {
        emit(ldb(tmp + i));
        i = i + 1;
    }
}

// ldr xR, #8 (given as s); b #12; the 8 bytes of n: xR = n.
void lit(long s, long n) {
    w(s);
    w((long)"03000014");
    quad(n);
}

// The 32-bit word at a, and storing one.
long get4(long a) {
    return ((ldb(a) + (256 * ldb(a + 1))) + (65536 * ldb(a + 2))) + (16777216 * ldb(a + 3));
}

void put4(long a, long v) {
    long i;
    i = 0;
    while (i < 4) {
        stb(a + i, v);
        v = v / 256;
        i = i + 1;
    }
}

// Patch the branches: the offset d (in bytes) from the instruction to its
// label, as a number of instructions in the bits of the instruction.
void patch() {
    long i;
    long f;
    long d;
    long v;
    i = 0;
    while (i < nfix) {
        f = fixes + (24 * i);
        d = ld(lab + (8 * ld(f + 16)));
        if (d == 0) fail((long)"undefined label");
        d = (d - 1) - ld(f);
        v = get4(code + ld(f));
        if (ld(f + 8) == 'B') v = v | ((d / 4) & 67108863);
        else if (ld(f + 8) == 'C') v = v | (((d / 4) & 524287) * 32);
        else v = (v | ((d & 3) * 536870912)) | (((d / 4) & 524287) * 32);
        put4(code + ld(f), v);
        i = i + 1;
    }
}

// ---------------------------------------------------------------- input

// Skip white space and comments.
void skip() {
    long c;
    while (1) {
        c = ldb(pp);
        if (c == '#') {
            while (((ldb(pp) == 10) == 0) & ((ldb(pp) == 0) == 0)) pp = pp + 1;
        } else if ((c < 33) & ((c == 0) == 0)) {
            pp = pp + 1;
        } else {
            return;
        }
    }
}

// A decimal number, optionally negative.
long number() {
    long v;
    long neg;
    neg = 0;
    if (ldb(pp) == '-') {
        neg = 1;
        pp = pp + 1;
    }
    if ((ldb(pp) < '0') | ('9' < ldb(pp))) fail((long)"number expected");
    v = 0;
    while (((ldb(pp) < '0') | ('9' < ldb(pp))) == 0) {
        v = ((v * 10) + ldb(pp)) - '0';
        pp = pp + 1;
    }
    if (neg) v = 0 - v;
    return v;
}

// The operand of an operation: a number, or @N (then isl = 1).
void operand() {
    skip();
    isl = 0;
    if (ldb(pp) == '@') {
        isl = 1;
        pp = pp + 1;
    }
    arg = number();
}

// The operation name at pp: its number (its position in the list).
long opcode() {
    long t;
    long i;
    long k;
    t = (long)"LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH OR XOR AND EQ NE LT GT LE GE SHL SHR ADD SUB MUL DIV MOD SYS ";
    k = 0;
    while (ldb(t)) {
        i = 0;
        while ((ldb(t + i) == ldb(pp + i)) & ((ldb(t + i) == ' ') == 0)) i = i + 1;
        if ((ldb(t + i) == ' ') & (ldb(pp + i) < 33)) {
            pp = pp + i;
            return k;
        }
        while ((ldb(t) == ' ') == 0) t = t + 1;
        t = t + 1;
        k = k + 1;
    }
    fail((long)"unknown operation");
    return 0;
}

// ---------------------------------------------------------------- output

// A byte of data.
void db(long b) {
    stb(data + dlen, b);
    dlen = dlen + 1;
}

// The pending labels are followed by data.
void datalabels() {
    long i;
    i = 0;
    while (i < npend) {
        st(dlab + (8 * ld(pend + (8 * i))), dlen + 1);
        i = i + 1;
    }
    npend = 0;
}

// The pending labels are followed by code.
void codelabels() {
    long i;
    i = 0;
    while (i < npend) {
        st(lab + (8 * ld(pend + (8 * i))), clen + 1);
        i = i + 1;
    }
    npend = 0;
}

// x1 = pop()
void pop1() {
    w((long)"418740f8");                // ldr x1, [x26], #8
}

// The code of operation k.
void op(long k) {
    long d;
    if (k == 0) {                       // LEA n
        operand();
        lit((long)"40000058", arg);     // x0 = n
        w((long)"a003008b");            // add x0, x29, x0
    } else if (k == 1) {                // IMM n, IMM @N
        operand();
        if (isl) {
            d = ld(dlab + (8 * arg));
            if (d) {
                lit((long)"40000058", d - 1);
                w((long)"00001c8b");    // add x0, x0, x28
            } else {
                w((long)"00000010");    // adr x0, N
                fix('A', arg);
            }
        } else {
            lit((long)"40000058", arg);
        }
    } else if (k == 2) {                // JMP @N
        operand();
        w((long)"00000014");            // b N
        fix('B', arg);
    } else if (k == 3) {                // JSR @N
        operand();
        w((long)"00000094");            // bl N
        fix('B', arg);
    } else if (k == 4) {                // BZ @N
        operand();
        w((long)"000000b4");            // cbz x0, N
        fix('C', arg);
    } else if (k == 5) {                // BNZ @N
        operand();
        w((long)"000000b5");            // cbnz x0, N
        fix('C', arg);
    } else if (k == 6) {                // ENT n
        operand();
        w((long)"5e8f1ff8");            // str x30, [x26, #-8]!
        w((long)"5d8f1ff8");            // str x29, [x26, #-8]!
        w((long)"fd031aaa");            // mov x29, x26
        lit((long)"50000058", arg);     // x16 = n
        w((long)"5a0310cb");            // sub x26, x26, x16
    } else if (k == 7) {                // ADJ n
        operand();
        lit((long)"50000058", arg);     // x16 = n
        w((long)"5a03108b");            // add x26, x26, x16
    } else if (k == 8) {                // LEV
        w((long)"fa031daa");            // mov x26, x29
        w((long)"5d8740f8");            // ldr x29, [x26], #8
        w((long)"5e8740f8");            // ldr x30, [x26], #8
        w((long)"c0035fd6");            // ret
    } else if (k == 9) {                // LI
        w((long)"000040f9");            // ldr x0, [x0]
    } else if (k == 10) {               // LC
        w((long)"00008039");            // ldrsb x0, [x0]
    } else if (k == 11) {               // SI
        pop1();
        w((long)"200000f9");            // str x0, [x1]
    } else if (k == 12) {               // SC
        pop1();
        w((long)"20000039");            // strb w0, [x1]
        w((long)"001c4093");            // sxtb x0, w0
    } else if (k == 13) {               // PSH
        w((long)"408f1ff8");            // str x0, [x26, #-8]!
    } else if (k == 30) {               // SYS n
        operand();
        w((long)"428740f8");            // ldr x2, [x26], #8
        w((long)"418740f8");            // ldr x1, [x26], #8
        w((long)"408740f8");            // ldr x0, [x26], #8
        emit(112);                      // add x16, x27, #4 * n: 70 (3 + 16 * n) 00 91
        emit(3 + (16 * arg));           // (the 3: the high bits of x27)
        emit(0);
        emit(145);
        w((long)"00023fd6");            // blr x16
    } else {                            // a = pop() OP a
        pop1();
        if (k == 14) w((long)"200000aa");               // OR: orr x0, x1, x0
        else if (k == 15) w((long)"200000ca");          // XOR: eor x0, x1, x0
        else if (k == 16) w((long)"2000008a");          // AND: and x0, x1, x0
        else if (k < 23) {
            w((long)"3f0000eb");                        // cmp x1, x0
            if (k == 17) w((long)"e0179f9a");           // EQ: cset x0, eq
            else if (k == 18) w((long)"e0079f9a");      // NE: cset x0, ne
            else if (k == 19) w((long)"e0a79f9a");      // LT: cset x0, lt
            else if (k == 20) w((long)"e0d79f9a");      // GT: cset x0, gt
            else if (k == 21) w((long)"e0c79f9a");      // LE: cset x0, le
            else w((long)"e0b79f9a");                   // GE: cset x0, ge
        }
        else if (k == 23) w((long)"2020c09a");          // SHL: lsl x0, x1, x0
        else if (k == 24) w((long)"2028c09a");          // SHR: asr x0, x1, x0
        else if (k == 25) w((long)"2000008b");          // ADD: add x0, x1, x0
        else if (k == 26) w((long)"200000cb");          // SUB: sub x0, x1, x0
        else if (k == 27) w((long)"207c009b");          // MUL: mul x0, x1, x0
        else if (k == 28) w((long)"200cc09a");          // DIV: sdiv x0, x1, x0
        else {
            w((long)"300cc09a");                        // MOD: sdiv x16, x1, x0
            w((long)"0086009b");                        //      msub x0, x16, x0, x1
        }
    }
}

// One token of the program.
void token() {
    long c;
    long i;
    long n;
    c = ldb(pp);
    if (c == ':') {                     // :N
        pp = pp + 1;
        n = number();
        if (n == 0) fail((long)"label 0");
        st(pend + (8 * npend), n);
        npend = npend + 1;
    } else if (((64 < c) & (c < 91)) == 1) {
        codelabels();
        op(opcode());
    } else if (c == 34) {               // "text"
        datalabels();
        pp = pp + 1;
        while ((ldb(pp) == 34) == 0) {
            if (ldb(pp) == 0) fail((long)"unterminated string");
            db(ldb(pp));
            pp = pp + 1;
        }
        pp = pp + 1;
    } else if (c == 39) {               // 'N
        datalabels();
        pp = pp + 1;
        db(number());
    } else {                            // N: a word
        datalabels();
        st(tmp, number());
        i = 0;
        while (i < 8) {
            db(ldb(tmp + i));
            i = i + 1;
        }
    }
}

long start(long argc, long argv) {
    long n;
    long r;
    src = sys(5, 16777216, 0, 0);
    code = sys(5, 268435456, 0, 0);
    data = sys(5, 16777216, 0, 0);
    dlab = sys(5, 8388608, 0, 0);
    lab = sys(5, 8388608, 0, 0);
    fixes = sys(5, 67108864, 0, 0);
    pend = sys(5, 8388608, 0, 0);
    tmp = sys(5, 8, 0, 0);
    if (((src == 0) | (code == 0)) | ((data == 0) | ((dlab == 0) | (lab == 0)))) fail((long)"out of memory");
    if (((fixes == 0) | (pend == 0)) | (tmp == 0)) fail((long)"out of memory");
    n = 0;
    r = 1;
    while (0 < r) {
        r = sys(1, 0, src + n, (16777216 - 1) - n);
        if (r < 0) fail((long)"read error");
        n = n + r;
    }
    // start up: an image starts with a b instruction (seed0 checks it);
    // x27 = the host table, the VM stack (256 MiB) at x26, the data at x28
    // (label 0), then push argc and argv.
    w((long)"01000014");                // b #4
    w((long)"fb0302aa");                // mov x27, x2
    w((long)"f30300aa");                // mov x19, x0
    w((long)"f40301aa");                // mov x20, x1
    w((long)"0000a2d2");                // mov x0, #0x10000000
    w((long)"70530091");                // add x16, x27, #20
    w((long)"00023fd6");                // blr x16: alloc
    w((long)"1000a2d2");                // mov x16, #0x10000000
    w((long)"1a00108b");                // add x26, x0, x16
    w((long)"00000094");                // bl 0
    fix('B', 0);
    w((long)"538f1ff8");                // str x19, [x26, #-8]!
    w((long)"548f1ff8");                // str x20, [x26, #-8]!
    pp = src;
    skip();
    while (ldb(pp)) {
        token();
        skip();
    }
    codelabels();
    // the data, at least 8 bytes and a multiple of 8
    db(0);
    while (dlen & 7) db(0);
    n = 0;
    while (n < dlen) {
        emit(ldb(data + n));
        n = n + 1;
    }
    // label 0: copy the data before it to x28 = alloc(size)
    st(lab, clen + 1);
    w((long)"09000010");                // adr x9, #0
    lit((long)"4a000058", dlen);        // x10 = the size of the data
    w((long)"29010acb");                // sub x9, x9, x10
    w((long)"f5031eaa");                // mov x21, x30
    w((long)"e0030aaa");                // mov x0, x10
    w((long)"70530091");                // add x16, x27, #20
    w((long)"00023fd6");                // blr x16: alloc
    w((long)"fc0300aa");                // mov x28, x0
    w((long)"2b154038");                // ldrb w11, [x9], #1
    w((long)"0b140038");                // strb w11, [x0], #1
    w((long)"4a0500f1");                // subs x10, x10, #1
    w((long)"a1ffff54");                // b.ne #-12
    w((long)"a0025fd6");                // ret x21
    patch();
    n = 0;
    while (n < clen) {
        r = sys(2, 1, code + n, clen - n);
        if ((0 < r) == 0) fail((long)"write error");
        n = n + r;
    }
    return 0;
}
