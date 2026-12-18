// vm2arm.c -- translates a bootstrap VM program (see VM.md) to aarch64
// machine code, written as hex1 text. Written in T (see T.md).
//
//     vm2arm < PROGRAM.vm > PROGRAM.hex1        then: hex1 < PROGRAM.hex1 > PROGRAM
//
// Every VM operation becomes a fixed sequence of instructions. The machine
// registers: a is x0, sp is x26 (8-byte slots, so that the real sp stays
// 16-byte aligned for the host functions), bp is x29; x27 holds the host
// function table and x28 the data. The VM's labels become hex1 labels.
//
// The data (the strings and the global variables: everything that is not an
// operation) cannot stay in the code, which is not writable. It is collected
// and placed after the code; at start up, the code at label 0 copies it to
// newly allocated memory at x28, and `IMM @N` of a data label N becomes
// x28 + (the offset of N in the data). A data label must be defined before
// its first use, which is what cc_s and cc0 do.
//
// Each instruction is written as its 4 bytes in hex, as hex1 reads them
// (little endian): "408f1ff8" is the instruction 0xf81f8f40.
#include "t.h"

void out(long c);
void outs(long s);
void w(long s);
void hexdigit(long d);
void hexbyte(long b);
void num(long n);
void fix(long kind, long n);
void fail(long msg);
void lit(long s, long n);
void quad(long n);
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
long obuf;          // the output
long olen;
long data;          // the data
long dlen;
long dlab;          // dlab[N]: 1 + the data offset of label N, or 0
long pend;          // the labels defined since the last operation or data
long npend;
long arg;           // the operand of an operation
long isl;           // 1: the operand is a label

void out(long c) {
    stb(obuf + olen, c);
    olen = olen + 1;
}

void outs(long s) {
    while (ldb(s)) {
        out(ldb(s));
        s = s + 1;
    }
}

// One instruction, given as 8 hex digits.
void w(long s) {
    outs(s);
    out(10);
}

void hexdigit(long d) {
    if (d < 10) out(48 + d);
    else out(87 + d);
}

void hexbyte(long b) {
    hexdigit((b >> 4) & 15);
    hexdigit(b & 15);
}

void num(long n) {
    if (9 < n) num(n / 10);
    out(48 + (n - ((n / 10) * 10)));
}

// A hex1 fixup: >B (b, bl), >C (cbz, cbnz), >A (adr) to label n.
void fix(long kind, long n) {
    out('>');
    out(kind);
    num(n);
    out(10);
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
    i = 0;
    while (i < 8) {
        hexbyte(n >> (8 * i));
        i = i + 1;
    }
    out(10);
}

// ldr xR, #8 (given as s); b #12; the 8 bytes of n: xR = n.
void lit(long s, long n) {
    w(s);
    w((long)"03000014");
    quad(n);
}

// ---------------------------------------------------------------- input

// Skip white space and comments.
void skip() {
    long c;
    while (1) {
        c = ldb(pp);
        if (c == '#') {
            while ((ldb(pp) != 10) & (ldb(pp) != 0)) pp = pp + 1;
        } else if ((c < 33) & (c != 0)) {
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
        while ((ldb(t + i) == ldb(pp + i)) & (ldb(t + i) != ' ')) i = i + 1;
        if ((ldb(t + i) == ' ') & (ldb(pp + i) < 33)) {
            pp = pp + i;
            return k;
        }
        while (ldb(t) != ' ') t = t + 1;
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
        out(':');
        num(ld(pend + (8 * i)));
        out(10);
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
        outs((long)"70");               // add x16, x27, #4 * n
        hexbyte(3 + (16 * arg));        // (the 3: the high bits of x27)
        w((long)"0091");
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
        while (ldb(pp) != 34) {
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
        n = number();
        i = 0;
        while (i < 8) {
            db(n >> (8 * i));
            i = i + 1;
        }
    }
}

long start(long argc, long argv) {
    long n;
    long r;
    long i;
    src = sys(5, 16777216, 0, 0);
    obuf = sys(5, 268435456, 0, 0);
    data = sys(5, 16777216, 0, 0);
    dlab = sys(5, 8388608, 0, 0);
    pend = sys(5, 8388608, 0, 0);
    if ((((src == 0) | (obuf == 0)) | ((data == 0) | (dlab == 0))) | (pend == 0)) fail((long)"out of memory");
    n = 0;
    r = 1;
    while (0 < r) {
        r = sys(1, 0, src + n, (16777216 - 1) - n);
        if (r < 0) fail((long)"read error");
        n = n + r;
    }
    // start up: x27 = the host table, the VM stack (256 MiB) at x26, the data
    // at x28 (label 0), then push argc and argv.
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
    i = 0;
    while (i < dlen) {
        hexbyte(ldb(data + i));
        i = i + 1;
        if ((i & 15) == 0) out(10);
    }
    out(10);
    // label 0: copy the data before it to x28 = alloc(size)
    outs((long)":0");
    out(10);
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
    n = 0;
    while (n < olen) {
        r = sys(2, 1, obuf + n, olen - n);
        if ((0 < r) == 0) fail((long)"write error");
        n = n + r;
    }
    return 0;
}
