// ------------------------------------------------------------ x86_64 backend
//
// Implements the ir_* instructions (see cc1_gen.c) for x86_64, and links
// the program into a flat image for seed0.
//
// Register use: rax the register a, rcx/rdx/rsi/rdi/r8-r11 scratch, r12 the
// address of the global data, rbp the frame pointer. Values are pushed on
// the stack 16 bytes at a time (matching cc1_gen.c's calling convention).
//
// The image starts with a jmp rel32 (0xe9) over a header, then the start up
// code:
//   0  jmp start (5 bytes) + 3 zero bytes
//   8  header: data size, init data offset, init data size, reloc offset,
//      reloc count (8 bytes each)
// seed0 enters it with rdi = argc, rsi = argv, rdx = the host function table
// (host function n is at rdx + 8 * n). The start up code allocates the data
// and a stack, keeps the table address in the first data word, and calls
// main(argc, argv, 0).

struct Buf *g_code;
long *g_label_pos;        // label id -> code offset
long g_label_cap;
struct Fixup *g_fixups;   // symbol references, resolved at link time
long *g_bfix_at;          // branch fixups of the current function (offset of rel32)
long *g_bfix_label;
long g_nbfix;
long g_header_off;

void e1(long b) { buf_put1(g_code, b); }
void e2(long a, long b) { e1(a); e1(b); }
void e3(long a, long b, long c) { e1(a); e1(b); e1(c); }
void e4(long a, long b, long c, long d) { e1(a); e1(b); e1(c); e1(d); }
void e32(long w) { buf_put4(g_code, w); }
void e64(long v) { buf_put8(g_code, v); }
long here() { return g_code->len; }

void ir_label(long id) {
    if (id >= g_label_cap) fatal("too many labels");
    g_label_pos[id] = here();
}

void emit_rel32_label(long label) {
    g_bfix_at[g_nbfix] = here();
    g_bfix_label[g_nbfix] = label;
    g_nbfix++;
    if (g_nbfix >= 4194304) fatal("too many branches in a function");
    e32(0);
}

void resolve_branches() {
    long i;
    long at;
    long d;
    i = 0;
    while (i < g_nbfix) {
        at = g_bfix_at[i];
        d = g_label_pos[g_bfix_label[i]] - (at + 4);
        set4(g_code->data + at, d);
        i++;
    }
    g_nbfix = 0;
}

void add_fixup(long kind, struct Sym *sym, long addend) {
    struct Fixup *f;
    f = (struct Fixup *)rt_alloc(sizeof(struct Fixup));
    f->at = here();
    f->kind = kind;
    f->sym = sym;
    f->addend = addend;
    f->next = g_fixups;
    g_fixups = f;
}

// rax = v (or rcx = v if reg == 1)
void xmov_imm(long reg, long v) {
    if (v == 0) {
        if (reg == 0) e2(0x31, 0xc0);           // xor eax, eax
        else e2(0x31, 0xc9);                    // xor ecx, ecx
        return;
    }
    if (v > 0 && v < 4294967296) {
        if (reg == 0) e1(0xb8);                 // mov eax, imm32
        else e1(0xb9);                          // mov ecx, imm32
        e32(v);
        return;
    }
    if (v >= -2147483648 && v < 0) {
        if (reg == 0) e3(0x48, 0xc7, 0xc0);     // mov rax, signext imm32
        else e3(0x48, 0xc7, 0xc1);              // mov rcx, signext imm32
        e32(v);
        return;
    }
    if (reg == 0) e2(0x48, 0xb8);               // movabs rax, imm64
    else e2(0x48, 0xb9);                        // movabs rcx, imm64
    e64(v);
}

void xpop_rcx() { e4(0x48, 0x8b, 0x0c, 0x24); e4(0x48, 0x83, 0xc4, 16); } // mov rcx, [rsp]; add rsp, 16
void xpop_rdx() { e4(0x48, 0x8b, 0x14, 0x24); e4(0x48, 0x83, 0xc4, 16); } // mov rdx, [rsp]; add rsp, 16
void xpop_rsi() { e4(0x48, 0x8b, 0x34, 0x24); e4(0x48, 0x83, 0xc4, 16); } // mov rsi, [rsp]; add rsp, 16
void xpop_rdi() { e4(0x48, 0x8b, 0x3c, 0x24); e4(0x48, 0x83, 0xc4, 16); } // mov rdi, [rsp]; add rsp, 16

void xsetcc(long cc) {
    e3(0x0f, cc, 0xc0);                         // setCC al
    e3(0x0f, 0xb6, 0xc0);                       // movzx eax, al
}

// copy n bytes from [rsi] to [rdi]; leaves rax = original rdi
void xcopy_bytes(long n) {
    e3(0x48, 0x89, 0xf8);                       // mov rax, rdi
    xmov_imm(1, n);                             // mov rcx, n
    e2(0xf3, 0xa4);                             // rep movsb
}

// ---------------------------------------------- the IR

void ir_imm(long v) { xmov_imm(0, v); }

void ir_lea(long off) {
    if (off >= -128 && off <= 127) {
        e4(0x48, 0x8d, 0x45, off & 255);        // lea rax, [rbp + disp8]
    } else if (off >= -2147483648 && off <= 2147483647) {
        e3(0x48, 0x8d, 0x85);                   // lea rax, [rbp + disp32]
        e32(off);
    } else {
        xmov_imm(0, off);
        e3(0x48, 0x01, 0xe8);                   // add rax, rbp
    }
}

void ir_data_addr(struct Sym *s) {
    e1(0xb8);                                   // mov eax, imm32
    add_fixup(FX_DATA_ADDR, s, 0);
    e32(0);
    e3(0x4c, 0x01, 0xe0);                       // add rax, r12
}

void ir_code_addr(struct Sym *s) {
    e3(0x48, 0x8d, 0x05);                       // lea rax, [rip + rel32]
    add_fixup(FX_ADRP_ADD_CODE, s, 0);
    e32(0);
}

void ir_push() {
    e4(0x48, 0x83, 0xec, 16);                   // sub rsp, 16
    e4(0x48, 0x89, 0x04, 0x24);                 // mov [rsp], rax
}

void ir_load(long size, long sgn) {
    if (size == 1) {
        if (sgn) e4(0x48, 0x0f, 0xbe, 0x00);    // movsx rax, byte ptr [rax]
        else e3(0x0f, 0xb6, 0x00);              // movzx eax, byte ptr [rax]
        return;
    }
    if (size == 2) {
        if (sgn) e4(0x48, 0x0f, 0xbf, 0x00);    // movsx rax, word ptr [rax]
        else e3(0x0f, 0xb7, 0x00);              // movzx eax, word ptr [rax]
        return;
    }
    if (size == 4) {
        if (sgn) e3(0x48, 0x63, 0x00);          // movsxd rax, dword ptr [rax]
        else e2(0x8b, 0x00);                    // mov eax, dword ptr [rax]
        return;
    }
    e3(0x48, 0x8b, 0x00);                       // mov rax, [rax]
}

void ir_store(long size) {
    xpop_rcx();
    if (size == 1) e2(0x88, 0x01);              // mov [rcx], al
    else if (size == 2) e3(0x66, 0x89, 0x01);   // mov [rcx], ax
    else if (size == 4) e2(0x89, 0x01);         // mov [rcx], eax
    else e3(0x48, 0x89, 0x01);                  // mov [rcx], rax
}

void ir_copy(long size) {
    xpop_rdi();
    e3(0x48, 0x89, 0xc6);                       // mov rsi, rax
    xcopy_bytes(size);
}

// rax = rcx OP rax (rcx is the popped left operand)
void ir_binop(long op, long fs) {
    xpop_rcx();
    if (op >= IR_FADD) {
        if (fs == 4) {
            e4(0x66, 0x0f, 0x6e, 0xc1);         // movd xmm0, ecx
            e4(0x66, 0x0f, 0x6e, 0xc8);         // movd xmm1, eax
        } else {
            e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc1); // movq xmm0, rcx
            e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc8); // movq xmm1, rax
        }
        if (op >= IR_FEQ) {
            if (op == IR_FEQ) {
                if (fs == 4) e3(0x0f, 0x2e, 0xc1); else e4(0x66, 0x0f, 0x2e, 0xc1); // ucomis{s,d} xmm0, xmm1
                e3(0x0f, 0x94, 0xc0);           // sete al
                e3(0x0f, 0x9b, 0xc1);           // setnp cl
                e2(0x20, 0xc8);                 // and al, cl
                e3(0x0f, 0xb6, 0xc0);           // movzx eax, al
                return;
            }
            if (op == IR_FNE) {
                if (fs == 4) e3(0x0f, 0x2e, 0xc1); else e4(0x66, 0x0f, 0x2e, 0xc1);
                e3(0x0f, 0x95, 0xc0);           // setne al
                e3(0x0f, 0x9a, 0xc1);           // setp cl
                e2(0x08, 0xc8);                 // or al, cl
                e3(0x0f, 0xb6, 0xc0);           // movzx eax, al
                return;
            }
            // IR_FLT / IR_FLE: compare xmm1 vs xmm0 so NaN gives 0 with seta/setae
            if (fs == 4) e3(0x0f, 0x2e, 0xc8); else e4(0x66, 0x0f, 0x2e, 0xc8); // ucomis{s,d} xmm1, xmm0
            if (op == IR_FLT) xsetcc(0x97);     // seta al
            else xsetcc(0x93);                  // setae al
            return;
        }
        if (fs == 4) e1(0xf3); else e1(0xf2);
        e1(0x0f);
        if (op == IR_FADD) e1(0x58);
        else if (op == IR_FSUB) e1(0x5c);
        else if (op == IR_FMUL) e1(0x59);
        else e1(0x5e);
        e1(0xc1);                               // op xmm0, xmm1
        if (fs == 4) e4(0x66, 0x0f, 0x7e, 0xc0); // movd eax, xmm0
        else { e1(0x66); e4(0x48, 0x0f, 0x7e, 0xc0); } // movq rax, xmm0
        return;
    }
    if (op == IR_ADD) e3(0x48, 0x01, 0xc8);     // add rax, rcx
    else if (op == IR_SUB) { e3(0x48, 0x29, 0xc1); e3(0x48, 0x89, 0xc8); } // sub rcx, rax; mov rax, rcx
    else if (op == IR_MUL) e4(0x48, 0x0f, 0xaf, 0xc1); // imul rax, rcx
    else if (op == IR_DIV || op == IR_MOD) {
        e3(0x49, 0x89, 0xc0);                   // mov r8, rax
        e3(0x48, 0x89, 0xc8);                   // mov rax, rcx
        e2(0x48, 0x99);                         // cqo
        e3(0x49, 0xf7, 0xf8);                   // idiv r8
        if (op == IR_MOD) e3(0x48, 0x89, 0xd0); // mov rax, rdx
    } else if (op == IR_DIVU || op == IR_MODU) {
        e3(0x49, 0x89, 0xc0);                   // mov r8, rax
        e3(0x48, 0x89, 0xc8);                   // mov rax, rcx
        e2(0x31, 0xd2);                         // xor edx, edx
        e3(0x49, 0xf7, 0xf0);                   // div r8
        if (op == IR_MODU) e3(0x48, 0x89, 0xd0); // mov rax, rdx
    }
    else if (op == IR_AND) e3(0x48, 0x21, 0xc8); // and rax, rcx
    else if (op == IR_OR) e3(0x48, 0x09, 0xc8);  // or rax, rcx
    else if (op == IR_XOR) e3(0x48, 0x31, 0xc8); // xor rax, rcx
    else if (op == IR_SHL) { e2(0x48, 0x91); e3(0x48, 0xd3, 0xe0); }  // xchg rax, rcx; shl rax, cl
    else if (op == IR_SHRU) { e2(0x48, 0x91); e3(0x48, 0xd3, 0xe8); } // xchg rax, rcx; shr rax, cl
    else if (op == IR_SHR) { e2(0x48, 0x91); e3(0x48, 0xd3, 0xf8); }  // xchg rax, rcx; sar rax, cl
    else {
        e3(0x48, 0x39, 0xc1);                   // cmp rcx, rax
        if (op == IR_EQ) xsetcc(0x94);          // sete
        else if (op == IR_NE) xsetcc(0x95);     // setne
        else if (op == IR_LT) xsetcc(0x9c);     // setl
        else if (op == IR_LTU) xsetcc(0x92);    // setb
        else if (op == IR_LE) xsetcc(0x9e);     // setle
        else xsetcc(0x96);                      // setbe
    }
}

void ir_neg(long fs) {
    if (fs == 4) { e1(0x35); e32(0x80000000); return; } // xor eax, 0x80000000
    if (fs == 8) {
        e2(0x48, 0xb9); e32(0); e32(0x80000000); // movabs rcx, 0x8000000000000000
        e3(0x48, 0x31, 0xc8);                    // xor rax, rcx
        return;
    }
    e3(0x48, 0xf7, 0xd8);                       // neg rax
}

void ir_not() {
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    xsetcc(0x94);                               // sete
}

void ir_bitnot() { e3(0x48, 0xf7, 0xd0); }      // not rax

void ir_ext(long size, long uns) {
    if (size == 1) {
        if (uns) e3(0x0f, 0xb6, 0xc0);          // movzx eax, al
        else e4(0x48, 0x0f, 0xbe, 0xc0);        // movsx rax, al
        return;
    }
    if (size == 2) {
        if (uns) e3(0x0f, 0xb7, 0xc0);          // movzx eax, ax
        else e4(0x48, 0x0f, 0xbf, 0xc0);        // movsx rax, ax
        return;
    }
    if (size == 4) {
        if (uns) e2(0x89, 0xc0);                // mov eax, eax
        else e3(0x48, 0x63, 0xc0);              // movsxd rax, eax
        return;
    }
}

void ir_tobool(long fs) {
    if (fs == 4) {
        e4(0x66, 0x0f, 0x6e, 0xc0);             // movd xmm0, eax
        e3(0x0f, 0x57, 0xc9);                   // xorps xmm1, xmm1
        e3(0x0f, 0x2e, 0xc1);                   // ucomiss xmm0, xmm1
        e3(0x0f, 0x95, 0xc0);                   // setne al
        e3(0x0f, 0x9a, 0xc1);                   // setp cl
        e2(0x08, 0xc8);                         // or al, cl
        e3(0x0f, 0xb6, 0xc0);                   // movzx eax, al
        return;
    }
    if (fs == 8) {
        e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc0);   // movq xmm0, rax
        e4(0x66, 0x0f, 0x57, 0xc9);             // xorpd xmm1, xmm1
        e4(0x66, 0x0f, 0x2e, 0xc1);             // ucomisd xmm0, xmm1
        e3(0x0f, 0x95, 0xc0);                   // setne al
        e3(0x0f, 0x9a, 0xc1);                   // setp cl
        e2(0x08, 0xc8);                         // or al, cl
        e3(0x0f, 0xb6, 0xc0);                   // movzx eax, al
        return;
    }
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    xsetcc(0x95);                               // setne
}

void ir_i2f(long fs, long uns) {
    long l_big;
    long l_done;
    if (!uns) {
        if (fs == 4) {
            e1(0xf3); e4(0x48, 0x0f, 0x2a, 0xc0); // cvtsi2ss xmm0, rax
            e4(0x66, 0x0f, 0x7e, 0xc0);           // movd eax, xmm0
        } else {
            e1(0xf2); e4(0x48, 0x0f, 0x2a, 0xc0); // cvtsi2sd xmm0, rax
            e1(0x66); e4(0x48, 0x0f, 0x7e, 0xc0); // movq rax, xmm0
        }
        return;
    }
    l_big = new_label_id();
    l_done = new_label_id();
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    e2(0x0f, 0x88); emit_rel32_label(l_big);    // js l_big
    if (fs == 4) e1(0xf3); else e1(0xf2);
    e4(0x48, 0x0f, 0x2a, 0xc0);                 // cvtsi2s{s,d} xmm0, rax
    e1(0xe9); emit_rel32_label(l_done);
    ir_label(l_big);
    e3(0x48, 0x89, 0xc1);                       // mov rcx, rax
    e3(0x48, 0x89, 0xc2);                       // mov rdx, rax
    e3(0x48, 0xd1, 0xe9);                       // shr rcx, 1
    e3(0x83, 0xe2, 0x01);                       // and edx, 1
    e3(0x48, 0x09, 0xd1);                       // or rcx, rdx
    if (fs == 4) {
        e1(0xf3); e4(0x48, 0x0f, 0x2a, 0xc1);   // cvtsi2ss xmm0, rcx
        e4(0xf3, 0x0f, 0x58, 0xc0);             // addss xmm0, xmm0
    } else {
        e1(0xf2); e4(0x48, 0x0f, 0x2a, 0xc1);   // cvtsi2sd xmm0, rcx
        e4(0xf2, 0x0f, 0x58, 0xc0);             // addsd xmm0, xmm0
    }
    ir_label(l_done);
    if (fs == 4) e4(0x66, 0x0f, 0x7e, 0xc0);    // movd eax, xmm0
    else { e1(0x66); e4(0x48, 0x0f, 0x7e, 0xc0); } // movq rax, xmm0
}

void ir_f2i(long fs, long uns) {
    long l_big;
    long l_done;
    if (fs == 4) e4(0x66, 0x0f, 0x6e, 0xc0);    // movd xmm0, eax
    else { e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc0); } // movq xmm0, rax
    if (!uns) {
        if (fs == 4) e1(0xf3); else e1(0xf2);
        e4(0x48, 0x0f, 0x2c, 0xc0);             // cvtts{s,d}2si rax, xmm0
        return;
    }
    l_big = new_label_id();
    l_done = new_label_id();
    if (fs == 4) {
        e1(0xb9); e32(0x5f000000);              // mov ecx, 0x5f000000 (2^63f)
        e4(0x66, 0x0f, 0x6e, 0xc9);             // movd xmm1, ecx
        e3(0x0f, 0x2e, 0xc1);                   // ucomiss xmm0, xmm1
    } else {
        e2(0x48, 0xb9); e32(0); e32(0x43e00000); // movabs rcx, 0x43e0000000000000 (2^63)
        e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc9);   // movq xmm1, rcx
        e4(0x66, 0x0f, 0x2e, 0xc1);             // ucomisd xmm0, xmm1
    }
    e2(0x0f, 0x83); emit_rel32_label(l_big);    // jae l_big
    if (fs == 4) e1(0xf3); else e1(0xf2);
    e4(0x48, 0x0f, 0x2c, 0xc0);                 // cvtts{s,d}2si rax, xmm0
    e1(0xe9); emit_rel32_label(l_done);
    ir_label(l_big);
    if (fs == 4) {
        e4(0xf3, 0x0f, 0x5c, 0xc1);             // subss xmm0, xmm1
        e1(0xf3); e4(0x48, 0x0f, 0x2c, 0xc0);   // cvttss2si rax, xmm0
    } else {
        e4(0xf2, 0x0f, 0x5c, 0xc1);             // subsd xmm0, xmm1
        e1(0xf2); e4(0x48, 0x0f, 0x2c, 0xc0);   // cvttsd2si rax, xmm0
    }
    e2(0x48, 0xb9); e32(0); e32(0x80000000);    // movabs rcx, 0x8000000000000000
    e3(0x48, 0x31, 0xc8);                       // xor rax, rcx
    ir_label(l_done);
}

void ir_f2f(long from, long to) {
    if (from == 8) {
        e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc0);   // movq xmm0, rax
        e4(0xf2, 0x0f, 0x5a, 0xc0);             // cvtsd2ss xmm0, xmm0
        e4(0x66, 0x0f, 0x7e, 0xc0);             // movd eax, xmm0
    } else {
        e4(0x66, 0x0f, 0x6e, 0xc0);             // movd xmm0, eax
        e4(0xf3, 0x0f, 0x5a, 0xc0);             // cvtss2sd xmm0, xmm0
        e1(0x66); e4(0x48, 0x0f, 0x7e, 0xc0);   // movq rax, xmm0
    }
}

void ir_jmp(long l) { e1(0xe9); emit_rel32_label(l); }

void ir_bz(long l) {
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    e2(0x0f, 0x84); emit_rel32_label(l);        // jz l
}

void ir_bnz(long l) {
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    e2(0x0f, 0x85); emit_rel32_label(l);        // jnz l
}

void ir_case(long v, long l) {
    xmov_imm(1, v);
    e3(0x48, 0x39, 0xc8);                       // cmp rax, rcx
    e2(0x0f, 0x84); emit_rel32_label(l);        // je l
}

void ir_case_range(long lo, long hi, long l, long uns) {
    long l1;
    l1 = new_label_id();
    xmov_imm(1, lo);
    e3(0x48, 0x39, 0xc8);                       // cmp rax, rcx
    if (uns) e2(0x0f, 0x82); else e2(0x0f, 0x8c); // jb / jl
    emit_rel32_label(l1);
    xmov_imm(1, hi);
    e3(0x48, 0x39, 0xc8);                       // cmp rax, rcx
    if (uns) e2(0x0f, 0x86); else e2(0x0f, 0x8e); // jbe / jle
    emit_rel32_label(l);
    ir_label(l1);
}

void ir_call(struct Sym *s) {
    e1(0xe8);                                   // call rel32
    add_fixup(FX_BL, s, 0);
    e32(0);
}

void ir_calli() { e2(0xff, 0xd0); }             // call rax

void ir_adj(long n) {
    if (n == 0) return;
    if (n >= -128 && n <= 127) {
        e4(0x48, 0x83, 0xc4, n & 255);          // add rsp, imm8
    } else if (n >= -2147483648 && n <= 2147483647) {
        e3(0x48, 0x81, 0xc4); e32(n);           // add rsp, imm32
    } else {
        xmov_imm(1, n);
        e3(0x48, 0x01, 0xcc);                   // add rsp, rcx
    }
}

void ir_push_struct(long size) {
    long r;
    r = round16(size);
    if (r <= 127) e4(0x48, 0x83, 0xec, r);      // sub rsp, imm8
    else { e3(0x48, 0x81, 0xec); e32(r); }      // sub rsp, imm32
    e3(0x48, 0x89, 0xe7);                       // mov rdi, rsp
    e3(0x48, 0x89, 0xc6);                       // mov rsi, rax
    xcopy_bytes(size);
}

void ir_ret_struct(long size) {
    e4(0x48, 0x8b, 0x7d, 16);                   // mov rdi, [rbp + 16]: hidden pointer
    e3(0x48, 0x89, 0xc6);                       // mov rsi, rax
    xcopy_bytes(size);
}

void ir_zero(long off, long size) {
    ir_lea(off);
    e3(0x48, 0x89, 0xc7);                       // mov rdi, rax
    e2(0x31, 0xc0);                             // xor eax, eax
    xmov_imm(1, size);                          // mov rcx, size
    e2(0xf3, 0xaa);                             // rep stosb
}

// Host functions take rdi, rsi, rdx, return rax, and preserve rbx, rbp, rsp, r12-r15.
void ir_host(long n) {
    xpop_rdx();
    xpop_rsi();
    xpop_rdi();
    e4(0x4d, 0x8b, 0x1c, 0x24);                 // mov r11, [r12]: the host table
    e4(0x4d, 0x8d, 0x5b, 8 * n);                // lea r11, [r11 + 8 * n]
    e3(0x41, 0xff, 0xd3);                       // call r11
}

void ir_builtin(long id) {
    long l_loop;
    long l_done;
    if (id == BI_TRAP) { e2(0x0f, 0x0b); return; } // ud2
    if (id == BI_SQRT) {
        e1(0x66); e4(0x48, 0x0f, 0x6e, 0xc0);   // movq xmm0, rax
        e4(0xf2, 0x0f, 0x51, 0xc0);             // sqrtsd xmm0, xmm0
        e1(0x66); e4(0x48, 0x0f, 0x7e, 0xc0);   // movq rax, xmm0
        return;
    }
    if (id == BI_SQRTF) {
        e4(0x66, 0x0f, 0x6e, 0xc0);             // movd xmm0, eax
        e4(0xf3, 0x0f, 0x51, 0xc0);             // sqrtss xmm0, xmm0
        e4(0x66, 0x0f, 0x7e, 0xc0);             // movd eax, xmm0
        return;
    }
    if (id == BI_FABS) {
        e2(0x48, 0xb9); e32(0xffffffff); e32(0x7fffffff); // movabs rcx, 0x7fffffffffffffff
        e3(0x48, 0x21, 0xc8);                   // and rax, rcx
        return;
    }
    if (id == BI_CTZLL) { e4(0x48, 0x0f, 0xbc, 0xc0); return; } // bsf rax, rax
    if (id == BI_CLZLL) {
        e4(0x48, 0x0f, 0xbd, 0xc0);             // bsr rax, rax
        e4(0x48, 0x83, 0xf0, 63);               // xor rax, 63
        return;
    }
    if (id == BI_POPCOUNTLL) {
        l_loop = new_label_id();
        l_done = new_label_id();
        e2(0x31, 0xc9);                         // xor ecx, ecx
        ir_label(l_loop);
        e3(0x48, 0x85, 0xc0);                   // test rax, rax
        e2(0x0f, 0x84); emit_rel32_label(l_done);
        e3(0x48, 0x89, 0xc2);                   // mov rdx, rax
        e3(0x83, 0xe2, 0x01);                   // and edx, 1
        e3(0x48, 0x01, 0xd1);                   // add rcx, rdx
        e3(0x48, 0xd1, 0xe8);                   // shr rax, 1
        ir_jmp(l_loop);
        ir_label(l_done);
        e3(0x48, 0x89, 0xc8);                   // mov rax, rcx
        return;
    }
    fatal("unsupported builtin");
}

void ir_enter(struct Sym *s, long frame) {
    while (here() % 16) e1(0x90);               // nop
    s->offset = here();
    e1(0x55);                                   // push rbp
    e3(0x48, 0x89, 0xe5);                       // mov rbp, rsp
    if (frame > 0) {
        e3(0x48, 0x81, 0xec); e32(frame);       // sub rsp, imm32
    }
}

void ir_leave() {
    e3(0x48, 0x89, 0xec);                       // mov rsp, rbp
    e1(0x5d);                                   // pop rbp
    e1(0xc3);                                   // ret
    resolve_branches();
}

// ---------------------------------------------- start up code and linking

// rax = host function n (rdi) (the table is in rbx)
void xstartup_host(long n) {
    e4(0x4c, 0x8d, 0x5b, 8 * n);                // lea r11, [rbx + 8 * n]
    e3(0x41, 0xff, 0xd3);                       // call r11
}

void arch_startup(struct Sym *main_sym) {
    long l_fail;
    long l_main;
    long l_rel;
    long l_rel_done;
    l_fail = new_label_id();
    l_main = new_label_id();
    l_rel = new_label_id();
    l_rel_done = new_label_id();
    // offset 0: jmp +43 (to offset 48); starts with 0xe9 so seed0 runs it as an image
    e1(0xe9); e32(43);
    e3(0, 0, 0);
    g_header_off = here();
    while (here() < 48) e1(0);
    // r14 = argc, r15 = argv, rbx = host table, r13 = image base
    e3(0x49, 0x89, 0xfe);                       // mov r14, rdi
    e3(0x49, 0x89, 0xf7);                       // mov r15, rsi
    e3(0x48, 0x89, 0xd3);                       // mov rbx, rdx
    e3(0x4c, 0x8d, 0x2d); e32(-(here() + 4));   // lea r13, [rip - ...] (image base 0)
    // r12 = alloc(data size)
    e4(0x49, 0x8b, 0x7d, 8);                    // mov rdi, [r13 + 8]
    xstartup_host(5);
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    e2(0x0f, 0x84); emit_rel32_label(l_fail);
    e3(0x49, 0x89, 0xc4);                       // mov r12, rax
    // copy initial data: rdi = r12, rsi = r13 + [r13+16], rcx = [r13+24]
    e3(0x4c, 0x89, 0xe7);                       // mov rdi, r12
    e4(0x49, 0x8b, 0x75, 16);                   // mov rsi, [r13 + 16]
    e3(0x4c, 0x01, 0xee);                       // add rsi, r13
    e4(0x49, 0x8b, 0x4d, 24);                   // mov rcx, [r13 + 24]
    e2(0xf3, 0xa4);                             // rep movsb
    // apply relocations: r8 = r13 + [r13+32], r9 = [r13+40]
    e4(0x4d, 0x8b, 0x45, 32);                   // mov r8, [r13 + 32]
    e3(0x4d, 0x01, 0xe8);                       // add r8, r13
    e4(0x4d, 0x8b, 0x4d, 40);                   // mov r9, [r13 + 40]
    ir_label(l_rel);
    e3(0x4d, 0x85, 0xc9);                       // test r9, r9
    e2(0x0f, 0x84); emit_rel32_label(l_rel_done);
    e3(0x49, 0x8b, 0x00);                       // mov rax, [r8]
    e4(0x49, 0x83, 0xc0, 8);                    // add r8, 8
    e3(0x48, 0x89, 0xc1);                       // mov rcx, rax
    e3(0x48, 0xd1, 0xe9);                       // shr rcx, 1 (data offset)
    e3(0x4c, 0x89, 0xe2);                       // mov rdx, r12 (data base)
    e2(0xa8, 0x01);                             // test al, 1
    e4(0x49, 0x0f, 0x45, 0xd5);                 // cmovnz rdx, r13 (code base)
    e4(0x49, 0x01, 0x14, 0x0c);                 // add [r12 + rcx], rdx
    e3(0x49, 0xff, 0xc9);                       // dec r9
    ir_jmp(l_rel);
    ir_label(l_rel_done);
    e4(0x49, 0x89, 0x1c, 0x24);                 // mov [r12], rbx: the host table
    // a 1 GiB stack
    e1(0xbf); e32(1073741824);                  // mov edi, 0x40000000
    xstartup_host(5);
    e3(0x48, 0x85, 0xc0);                       // test rax, rax
    e2(0x0f, 0x84); emit_rel32_label(l_fail);
    e3(0x48, 0x8d, 0xa0); e32(1073741824);      // lea rsp, [rax + 0x40000000]
    ir_jmp(l_main);
    ir_label(l_fail);                           // exit(111)
    e1(0xbf); e32(111);                         // mov edi, 111
    xstartup_host(0);
    e2(0x0f, 0x0b);                             // ud2
    ir_label(l_main);                           // main(argc, argv, 0)
    ir_imm(0);
    ir_push();
    e3(0x4c, 0x89, 0xf8);                       // mov rax, r15 (argv)
    ir_push();
    e3(0x4c, 0x89, 0xf0);                       // mov rax, r14 (argc)
    ir_push();
    ir_call(main_sym);
    e3(0x48, 0x89, 0xc7);                       // mov rdi, rax
    xstartup_host(0);                           // exit(rax)
    resolve_branches();
}

void link_and_write(char *out) {
    struct Fixup *f;
    struct Sym *s;
    long target;
    long d;
    long fd;
    long reloc_off;
    long nrel;
    struct Reloc *r;
    long init_off;
    long ok;
    long w;
    ok = 1;
    f = g_fixups;
    while (f) {
        s = f->sym;
        if (!s->defined) {
            eputs("cc1: undefined symbol: ");
            if (s->name) eputs(s->name->s);
            eputs("\n");
            ok = 0;
            f = f->next;
            continue;
        }
        target = s->offset + f->addend;
        if (f->kind == FX_BL) {
            if (!s->is_func) { eputs("cc1: call of a non-function: "); eputs(s->name->s); eputs("\n"); ok = 0; }
            set4(g_code->data + f->at, target - (f->at + 4));
        } else if (f->kind == FX_ADRP_ADD_CODE) {
            set4(g_code->data + f->at, target - (f->at + 4));
        } else {
            if (target >= 4294967296) fatal("data too large");
            set4(g_code->data + f->at, target);
        }
        f = f->next;
    }
    if (!ok) host_exit(1);
    // relocation table
    while (here() % 16) e1(0);
    reloc_off = here();
    nrel = 0;
    r = g_data_relocs;
    while (r) {
        s = r->sym;
        if (!s->defined) {
            eputs("cc1: undefined symbol in initializer: ");
            if (s->name) eputs(s->name->s);
            eputs("\n");
            host_exit(1);
        }
        set8(g_data->data + r->offset, s->offset + r->addend);
        buf_put8(g_code, r->offset * 2 + (s->is_func != 0));
        nrel++;
        r = r->next;
    }
    while (here() % 16) e1(0);
    init_off = here();
    buf_reserve(g_code, g_data->len + 16);
    memcpy0(g_code->data + g_code->len, g_data->data, g_data->len);
    g_code->len = g_code->len + g_data->len;
    set8(g_code->data + g_header_off, g_data->len + 16);
    set8(g_code->data + g_header_off + 8, init_off);
    set8(g_code->data + g_header_off + 16, g_data->len);
    set8(g_code->data + g_header_off + 24, reloc_off);
    set8(g_code->data + g_header_off + 32, nrel);
    fd = host_open(out, 1);
    if (fd < 0) fatal("cannot open the output file");
    d = 0;
    while (d < g_code->len) {
        w = host_write(fd, g_code->data + d, g_code->len - d);
        if (w <= 0) fatal("write error");
        d = d + w;
    }
    host_close(fd);
}

void arch_init() {
    g_code = buf_new(16777216);
    g_label_cap = 16777216;
    g_label_pos = (long *)rt_alloc(8 * g_label_cap);
    g_bfix_at = (long *)rt_alloc(8 * 4194304);
    g_bfix_label = (long *)rt_alloc(8 * 4194304);
}
