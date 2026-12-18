// vm.c -- reference implementation of the bootstrap VM, in standard C.
//
//     vm PROGRAM.vm [ARGS...]
//
// This is the same machine as stage0/arm64/vm.s (which is what the
// bootstrap uses); this version exists so that the VM programs can be
// developed and checked with an ordinary C compiler. See VM.md for the
// definition of the machine and of the program text format.

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum {
    LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV, LI, LC, SI, SC, PSH,
    OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD,
    SYS, NOPS
};

static const char *names[NOPS] = {
    "LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI", "LC",
    "SI", "SC", "PSH", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE",
    "SHL", "SHR", "ADD", "SUB", "MUL", "DIV", "MOD", "SYS"
};

#define MAXLABEL (1 << 20)

static void fail(const char *msg) {
    fprintf(stderr, "vm: %s\n", msg);
    exit(111);
}

static long getword(const unsigned char *p) {
    long v;
    memcpy(&v, p, 8);
    return v;
}

static void putword(unsigned char *p, long v) {
    memcpy(p, &v, 8);
}

// Assemble the program text into image (pass 1: image == NULL, only sizes and
// labels). Returns the size in bytes.
static long load(const char *s, long n, unsigned char *image, long *labels) {
    long pos = 0;
    long i = 0;
    while (i < n) {
        char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { i++; continue; }
        if (c == '#') { while (i < n && s[i] != '\n') i++; continue; }
        if (c == '"') {
            i++;
            while (i < n && s[i] != '"') {
                if (image) image[pos] = (unsigned char)s[i];
                pos++;
                i++;
            }
            i++;
            continue;
        }
        long kind = 0;                  // 0 number, ':' label, '@' reference, '\'' byte
        if (c == ':' || c == '@' || c == '\'') { kind = c; i++; }
        if (kind || c == '-' || (c >= '0' && c <= '9')) {
            long neg = 0;
            long v = 0;
            if (s[i] == '-') { neg = 1; i++; }
            if (!(s[i] >= '0' && s[i] <= '9')) fail("bad number");
            while (i < n && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
            if (neg) v = -v;
            if (kind == ':' || kind == '@') {
                if (v < 0 || v >= MAXLABEL) fail("bad label number");
            }
            if (kind == ':') {
                if (!image) labels[v] = pos;
            } else if (kind == '\'') {
                if (image) image[pos] = (unsigned char)v;
                pos++;
            } else {
                if (image) {
                    if (kind == '@') {
                        if (labels[v] < 0) fail("undefined label");
                        v = (long)(image + labels[v]);
                    }
                    putword(image + pos, v);
                }
                pos += 8;
            }
            continue;
        }
        long j = i;
        while (j < n && s[j] >= 'A' && s[j] <= 'Z') j++;
        long op = 0;
        while (op < NOPS && !((long)strlen(names[op]) == j - i && memcmp(names[op], s + i, j - i) == 0)) op++;
        if (op == NOPS) fail("unknown operation");
        if (image) putword(image + pos, op);
        pos += 8;
        i = j;
    }
    return pos;
}

// The host functions (see VM.md).
static long host(long n, long x, long y, long z) {
    switch (n) {
    case 0: exit((int)x);
    case 1: return read((int)x, (void *)y, (size_t)z);
    case 2: return write((int)x, (void *)y, (size_t)z);
    case 3: return y ? open((char *)x, O_WRONLY | O_CREAT | O_TRUNC, 0644) : open((char *)x, O_RDONLY);
    case 4: return close((int)x);
    case 5: {
        void *p = mmap(0, (size_t)x, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        return p == MAP_FAILED ? 0 : (long)p;
    }
    }
    fail("bad host function");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) fail("usage: vm PROGRAM.vm [ARGS...]");
    FILE *f = fopen(argv[1], "rb");
    if (!f) fail("cannot open the program");
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = malloc(n + 1);
    if (fread(text, 1, n, f) != (size_t)n) fail("read error");
    fclose(f);
    long *labels = malloc(sizeof(long) * MAXLABEL);
    for (long i = 0; i < MAXLABEL; i++) labels[i] = -1;
    long size = load(text, n, NULL, labels);
    unsigned char *image = calloc(size + 8, 1);
    load(text, n, image, labels);

    long stack_size = 256 << 20;
    unsigned char *stack = malloc(stack_size);
    unsigned char *sp = stack + stack_size;
    unsigned char *bp = 0;
    unsigned char *pc = image;
    long a = 0;
#define PUSH(v) (sp -= 8, putword(sp, (long)(v)))
#define POP() (sp += 8, getword(sp - 8))
    PUSH(argc - 1);
    PUSH(argv + 1);
    for (;;) {
        long op = getword(pc);
        pc += 8;
        long x;
        switch (op) {
        case LEA: a = (long)(bp + getword(pc)); pc += 8; break;
        case IMM: a = getword(pc); pc += 8; break;
        case JMP: pc = (unsigned char *)getword(pc); break;
        case JSR: PUSH(pc + 8); pc = (unsigned char *)getword(pc); break;
        case BZ: pc = a == 0 ? (unsigned char *)getword(pc) : pc + 8; break;
        case BNZ: pc = a != 0 ? (unsigned char *)getword(pc) : pc + 8; break;
        case ENT: PUSH(bp); bp = sp; sp -= getword(pc); pc += 8; break;
        case ADJ: sp += getword(pc); pc += 8; break;
        case LEV: sp = bp; bp = (unsigned char *)POP(); pc = (unsigned char *)POP(); break;
        case LI: a = getword((unsigned char *)a); break;
        case LC: a = *(signed char *)a; break;
        case SI: x = POP(); putword((unsigned char *)x, a); break;
        case SC: x = POP(); *(signed char *)x = (signed char)a; a = (signed char)a; break;
        case PSH: PUSH(a); break;
        case OR: a = POP() | a; break;
        case XOR: a = POP() ^ a; break;
        case AND: a = POP() & a; break;
        case EQ: a = POP() == a; break;
        case NE: a = POP() != a; break;
        case LT: a = POP() < a; break;
        case GT: a = POP() > a; break;
        case LE: a = POP() <= a; break;
        case GE: a = POP() >= a; break;
        case SHL: x = POP(); a = (long)((unsigned long)x << (a & 63)); break;
        case SHR: x = POP(); a = x >> (a & 63); break;
        case ADD: a = (long)((unsigned long)POP() + (unsigned long)a); break;
        case SUB: x = POP(); a = (long)((unsigned long)x - (unsigned long)a); break;
        case MUL: a = (long)((unsigned long)POP() * (unsigned long)a); break;
        case DIV: x = POP(); if (a == 0) fail("division by zero"); a = (a == -1) ? (long)(0 - (unsigned long)x) : x / a; break;
        case MOD: x = POP(); if (a == 0) fail("division by zero"); a = (a == -1) ? 0 : x % a; break;
        case SYS: {
            long z = POP();
            long y = POP();
            x = POP();
            a = host(getword(pc), x, y, z);
            pc += 8;
            break;
        }
        default: fail("bad operation");
        }
    }
}
