// cc1 -- a C compiler for the bootstrap, written in C0 (see stage1/cc0.c).
//
//     seed0 cc1 [-I DIR]... [-D NAME[=VALUE]]... -o OUT FILE.c...
//
// Compiles all FILE.c (each one a translation unit) and links them into OUT,
// a flat aarch64 image that seed0 runs. cc1 implements the part of C11 that
// tinyc, corec and corec-stdlib use: a full preprocessor (including
// __VA_OPT__), all integer and floating point types, structs and unions,
// enums, typedefs, function pointers, variadic functions, initializers with
// designators, compound literals, _Generic, switch and goto.
//
// The overall design (tokenizer, preprocessor with hide sets, recursive
// descent parser producing a typed AST, stack machine code generator)
// follows Rui Ueyama's chibicc. The code generator writes machine code
// directly into a buffer; cc1 is its own assembler and linker.
//
// Since cc1 compiles every function of the final program, it uses its own
// calling convention: arguments are pushed on the stack in 16 byte slots
// (the first argument at the lowest address), scalar results come back in
// x0 (floating point values as raw bits), and a struct result is written to
// a buffer whose address the caller passes as a hidden first argument.
// A va_list is simply a pointer to the next argument slot.
//
// The files cc1_*.c are concatenated in this order: defs, proto, util, lex,
// pp, type, parse, gen, main.

long rt_read(long fd, char *buf, long n);
long rt_write(long fd, char *buf, long n);
long rt_open(char *path, long flags, long mode);
long rt_close(long fd);
void rt_exit(long code);
char *rt_alloc(long n);

// ------------------------------------------------------------ tokens

enum {
    TK_IDENT, TK_PUNCT, TK_STR, TK_NUM, TK_PPNUM, TK_CHAR, TK_EOF
};

// Punctuators: single characters are their own code, others are >= 256.
enum {
    P_ELLIPSIS = 256, P_SHLA, P_SHRA, P_ARROW, P_INC, P_DEC, P_SHL, P_SHR,
    P_LE, P_GE, P_EQ, P_NE, P_ANDAND, P_OROR, P_ADDA, P_SUBA, P_MULA, P_DIVA,
    P_MODA, P_ANDA, P_ORA, P_XORA, P_HASHHASH
};

// Keywords (Name.kw).
enum {
    KW_NONE, KW_VOID, KW_BOOL, KW_CHAR, KW_SHORT, KW_INT, KW_LONG, KW_FLOAT,
    KW_DOUBLE, KW_SIGNED, KW_UNSIGNED, KW_STRUCT, KW_UNION, KW_ENUM,
    KW_TYPEDEF, KW_STATIC, KW_EXTERN, KW_INLINE, KW_CONST, KW_VOLATILE,
    KW_RESTRICT, KW_REGISTER, KW_AUTO, KW_NORETURN, KW_ALIGNAS, KW_ALIGNOF,
    KW_SIZEOF, KW_IF, KW_ELSE, KW_WHILE, KW_DO, KW_FOR, KW_RETURN, KW_BREAK,
    KW_CONTINUE, KW_SWITCH, KW_CASE, KW_DEFAULT, KW_GOTO, KW_ATTRIBUTE,
    KW_GENERIC, KW_STATIC_ASSERT, KW_THREAD_LOCAL, KW_EXTENSION, KW_ASM,
    KW_TYPEOF
};

struct File {
    char *name;
    char *dir;           // directory part, for #include "..."
    char *contents;
    long size;
    long id;
};

struct Name {            // an interned identifier
    char *s;
    long len;
    long hash;
    struct Name *next;   // hash chain
    long kw;             // KW_*
    struct Macro *macro; // current macro definition (per translation unit)
    long once;           // #pragma once: unused (see File)
    struct VarScope *vs; // innermost variable/typedef/enum binding
    struct TagScope *ts; // innermost struct/union/enum tag binding
    struct Sym *gsym;    // external linkage symbol
    long ppkw;           // directive keyword id
};

struct Hideset {
    struct Name *name;
    struct Hideset *next;
};

struct Token {
    long kind;           // TK_*
    struct Token *next;
    long val;            // TK_PUNCT: code; TK_NUM: integer value (bits)
    long fbits;          // floating literal bits
    struct Type *ty;     // TK_NUM, TK_STR, TK_CHAR: type
    char *loc;           // source text
    long len;
    struct Name *name;   // TK_IDENT
    char *str;           // TK_STR: contents, 0 terminated
    long strlen;         // TK_STR: length including the terminating 0
    struct File *file;
    long line;
    long at_bol;
    long has_space;
    struct Hideset *hs;
    struct Token *origin; // the macro use this token came from
};

struct MacroParam {
    struct Name *name;
    struct MacroParam *next;
};

struct MacroArg {
    struct Name *name;
    struct Token *tok;
    long is_va;
    struct MacroArg *next;
};

struct Macro {
    struct Name *name;
    long objlike;
    struct MacroParam *params;
    struct Name *va_name;  // name of the variadic parameter (__VA_ARGS__) or 0
    struct Token *body;
    long special;          // 1 __FILE__, 2 __LINE__, 3 __COUNTER__
    long deleted;
    struct Macro *tu_next; // all macros of the translation unit
};

// ------------------------------------------------------------ types

enum {
    TY_VOID, TY_BOOL, TY_CHAR, TY_SHORT, TY_INT, TY_LONG, TY_FLOAT,
    TY_DOUBLE, TY_ENUM, TY_PTR, TY_FUNC, TY_ARRAY, TY_STRUCT, TY_UNION
};

struct Type {
    long kind;
    long size;
    long align;
    long is_unsigned;
    struct Type *origin;   // for typedef'd and qualified copies
    struct Type *base;     // pointer, array: element type
    struct Token *name;    // declarator name
    long array_len;        // -1: unknown
    struct Member *members;
    long is_flexible;
    long is_complete;
    struct Type *return_ty;
    struct Type *params;   // linked by next
    long is_variadic;
    long has_proto;
    struct Type *next;
};

struct Member {
    struct Member *next;
    struct Type *ty;
    struct Token *tok;     // for error messages
    struct Name *name;     // 0 for an anonymous struct/union member
    long idx;
    long align;
    long offset;
};

// ------------------------------------------------------------ objects

struct Obj {
    struct Obj *next;
    struct Name *name;
    struct Type *ty;
    struct Token *tok;
    long is_local;
    long offset;           // locals: offset from x29 (negative or positive)
    long is_function;
    long is_definition;
    long is_static;
    long is_tentative;
    long is_inline;
    // global variables
    char *init_data;
    struct Reloc *rel;
    struct Sym *sym;       // link symbol
    // functions
    struct Obj *params;
    struct Node *body;
    struct Obj *locals;
    struct Obj *va_area;
    long stack_size;
    long nparam_bytes;     // bytes of argument slots (for va_start)
    long hidden_ret;       // struct return: offset of the hidden pointer slot
};

// A relocation inside a global variable's initial value.
struct Reloc {
    struct Reloc *next;
    long offset;
    struct Sym *sym;
    long addend;
};

// ------------------------------------------------------------ AST

enum {
    ND_NULL_EXPR, ND_ADD, ND_SUB, ND_MUL, ND_DIV, ND_NEG, ND_MOD, ND_BITAND,
    ND_BITOR, ND_BITXOR, ND_SHL, ND_SHR, ND_EQ, ND_NE, ND_LT, ND_LE,
    ND_ASSIGN, ND_COND, ND_COMMA, ND_MEMBER, ND_ADDR, ND_DEREF, ND_NOT,
    ND_BITNOT, ND_LOGAND, ND_LOGOR, ND_RETURN, ND_IF, ND_FOR, ND_DO,
    ND_SWITCH, ND_CASE, ND_BLOCK, ND_GOTO, ND_LABEL, ND_FUNCALL,
    ND_EXPR_STMT, ND_STMT_EXPR, ND_VAR, ND_NUM, ND_CAST, ND_MEMZERO,
    ND_VA_START, ND_VA_ARG, ND_BUILTIN, ND_BREAK, ND_CONTINUE
};

struct Node {
    long kind;
    struct Node *next;
    struct Type *ty;
    struct Token *tok;
    struct Node *lhs;
    struct Node *rhs;
    struct Node *cond;
    struct Node *then;
    struct Node *els;
    struct Node *init;
    struct Node *inc;
    struct Node *body;
    struct Member *member;
    struct Type *func_ty;
    struct Node *args;
    long nargs;
    struct Obj *ret_buf;   // struct-returning call: temporary
    struct Name *label;    // goto / label
    long label_id;
    long brk_id;
    long cont_id;
    struct Node *case_next;
    struct Node *default_case;
    long case_begin;
    long case_end;
    struct Obj *var;
    long val;              // ND_NUM integer value, ND_BUILTIN id
    long fbits;            // ND_NUM floating value (bits)
};

// ------------------------------------------------------------ scopes

struct VarScope {
    struct VarScope *next; // outer binding of the same name
    long depth;
    struct Obj *var;
    struct Type *type_def;
    struct Type *enum_ty;
    long enum_val;
};

struct TagScope {
    struct TagScope *next;
    long depth;
    struct Type *ty;
};

// ------------------------------------------------------------ parser

struct VarAttr {
    long is_typedef;
    long is_static;
    long is_extern;
    long is_inline;
    long is_weak;
    long align;
};

struct Initializer {
    struct Type *ty;
    struct Token *tok;
    long is_flexible;
    struct Node *expr;
    struct Initializer **children;
    struct Member *union_mem;     // the initialized member of a union
};

struct InitDesg {
    struct InitDesg *next;
    long idx;
    struct Member *member;
    struct Obj *var;
};

// ------------------------------------------------------------ linking

// A linker symbol: a function or a global variable.
struct Sym {
    struct Name *name;     // 0 for file-local (static) symbols
    long is_func;
    long defined;
    long weak;
    long offset;           // code offset (functions) or data offset
    long size;
    long align;
    long size_is_tentative;
    struct Sym *all_next;
};

// A code location that refers to a symbol or a label.
struct Fixup {
    struct Fixup *next;
    long at;               // code offset of the instruction
    long kind;             // FX_*
    struct Sym *sym;
    long addend;
};

enum { FX_BL, FX_ADRP_ADD_CODE, FX_DATA_ADDR };

enum { BI_SQRT, BI_SQRTF, BI_CTZLL, BI_UNREACHABLE, BI_SYSCALL6, BI_EXPECT,
       BI_FABS, BI_CLZLL, BI_POPCOUNTLL, BI_TRAP, BI_FRAME };

// ------------------------------------------------------------ globals

struct Type *ty_void;
struct Type *ty_bool;
struct Type *ty_char;
struct Type *ty_short;
struct Type *ty_int;
struct Type *ty_long;
struct Type *ty_uchar;
struct Type *ty_ushort;
struct Type *ty_uint;
struct Type *ty_ulong;
struct Type *ty_float;
struct Type *ty_double;

char **g_incdirs;          // -I directories
long g_nincdirs;
struct Name *g_names_defined_kw;
