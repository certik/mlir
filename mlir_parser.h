#pragma once

#include <base/arena.h>
#include <base/string.h>
#include <base/hashtable.h>
#include <base/vector.h>

#include "tokenizer.h"
#include "mlir_api.h"
#include "mlir_printer.h"


#ifdef __cplusplus
extern "C" {
#endif

// -----------------------------------------------------------------------------
// Public parser API
// -----------------------------------------------------------------------------

// Parse a top-level MLIR module from text with the in-tree parser
// (mlir_parser.c). Returns MLIR_INVALID_HANDLE on failure. The upstream
// parser, MLIR_ParseTextUpstream, is in mlir_api_upstream.h.
MLIR_OpHandle MLIR_ParseTextClassic(MLIR_Context *ctx, string text);

// The named-location map that the parser fills (MLIR_LocationMap) is
// declared in mlir_printer.h, which this header includes.

// -----------------------------------------------------------------------------
// Parser support
// -----------------------------------------------------------------------------
//
// Constructors and accessors that only the parser uses. Each backend
// implements them; they are not part of the core API.

// Placeholder type for a value whose type is not known yet.
MLIR_TypeHandle MLIR_CreateTypeUnknown(MLIR_Context *ctx);
// Triton `!tt.ptr<element_type>` (optionally with an address space).
MLIR_TypeHandle MLIR_CreateTypePointer(MLIR_Context *ctx, MLIR_TypeHandle element_type, bool has_address_space, uint32_t address_space);
// Opaque dialect type.
MLIR_TypeHandle MLIR_CreateTypeOpaque(MLIR_Context *ctx, string name);
// Reference to a named location `#loc<ref_id>`.
MLIR_LocationHandle MLIR_CreateLocationRef(MLIR_Context *ctx, int ref_id);
// Comment that followed the op in the source text, or an empty string.
string MLIR_GetOpTrailingComment(MLIR_Context *ctx, MLIR_OpHandle op);
void MLIR_SetOpTrailingComment(MLIR_Context *ctx, MLIR_OpHandle op, string comment);
// Sets the printed register name of an op result value (used by the in-tree parser).
void MLIR_SetValueRegisterName(MLIR_Context *ctx, MLIR_ValueHandle value, string name);

// Vector helpers used by the parser implementation
DEFINE_VECTOR_FOR_TYPE(MLIR_OpHandle, VecOp)
DEFINE_VECTOR_FOR_TYPE(MLIR_ValueHandle, VecValue)
DEFINE_VECTOR_FOR_TYPE(MLIR_BlockHandle, VecBlock)
DEFINE_VECTOR_FOR_TYPE(MLIR_AttributeHandle, VecAttribute)

// -----------------------------------------------------------------------------
// Parser internals
// -----------------------------------------------------------------------------


typedef struct OperationParserParams {
    MLIR_Context *ctx;
    Arena  *arena;
    MLIR_OpType  op_type;
    int          op_kind;  /* parser_op_kind(op_type), mlir_printer.h */

    MLIR_ValueHandle *lhs_results;
    string           *lhs_result_names;
    size_t            n_lhs_results;

    MLIR_LocationHandle unnumbered_loc_def;
    int64_t       source_line_start;
    string        trailing_comment;
} OperationParserParams;

typedef struct OperationParserResult {
    MLIR_OpHandle operation;
    MLIR_ValueHandle  *results;
    size_t         n_results;
} OperationParserResult;

// Hash function for strings
static inline size_t string_hash(string str) {
    size_t hash = 5381;
    for (size_t i = 0; i < str.size; i++) {
        hash = ((hash << 5) + hash) + str.str[i];
    }
    return hash;
}

// Equality function for strings
static inline bool string_equal(string a, string b) {
    return str_eq(a, b);
}

// Define hashtable for string -> MLIR_ValueHandle mapping
#define SymbolTable_HASH string_hash
#define SymbolTable_EQUAL string_equal
DEFINE_HASHTABLE_FOR_TYPES(string, MLIR_ValueHandle, SymbolTable)

// Scoped symbol table for SSA values
typedef struct ScopedSymbolTable {
    SymbolTable *scopes;
    size_t num_scopes;
    size_t scope_capacity;
} ScopedSymbolTable;

// Location map for named location references
#define LocationMap_HASH string_hash
#define LocationMap_EQUAL string_equal
DEFINE_HASHTABLE_FOR_TYPES(string, MLIR_LocationHandle, LocationMap)

// Per-region map from block label (e.g. "^bb1") to MLIR_BlockHandle
#define BlockLabelMap_HASH string_hash
#define BlockLabelMap_EQUAL string_equal
DEFINE_HASHTABLE_FOR_TYPES(string, MLIR_BlockHandle, BlockLabelMap)


typedef struct {
    MLIR_Context *ctx;
    Arena *arena;
    unsigned char *input;
    TokenType sym;
    uint64_t cur;
    uint64_t first, last;
    ScopedSymbolTable symbol_table;
    LocationMap location_map;  // For #locN -> Location mapping
    int next_loc_id;          // Counter for generating #locN IDs
    MLIR_LocationHandle unnumbered_loc_def; // Optional: definition of unnumbered '#loc' at file start
    // Parsing mode flag to enable robust trailing comment capture in special contexts
    bool capture_trailing_comments;
    // Stack of per-region block-by-label maps for forward-reference handling.
    // The dynamic op types of the parser-only ops (mlir_printer.h).
    ParserOpTypes op_types;
    BlockLabelMap *block_label_stack;
    size_t block_label_depth;
    size_t block_label_capacity;
} Parser;



// Symbol table functions
void symbol_table_init(Arena *arena, ScopedSymbolTable *st);
void symbol_table_push_scope(Arena *arena, ScopedSymbolTable *st);
void symbol_table_pop_scope(ScopedSymbolTable *st);
void symbol_table_add_value(Arena *arena, ScopedSymbolTable *st, string name, MLIR_ValueHandle value);
MLIR_ValueHandle symbol_table_lookup(ScopedSymbolTable *st, string name);

// Block-by-label helpers (used by branch parsers + parse_block).
void parser_push_region_blocks(Parser *parser);
void parser_pop_region_blocks(Parser *parser);
MLIR_BlockHandle parser_get_or_create_block(Parser *parser, string label);

// Forward declarations for core IR nodes (opaque here)
// Specialized parsing functions
void parse_gpu_launch(Parser *parser, MLIR_OpHandle op);

string tokentype_to_string(TokenType tt);
void parser_init(MLIR_Context *ctx, Parser *parser, string text);
void parser_next_token(Parser *parser);
bool parser_peek(Parser *parser, TokenType s);
void parser_expect(Parser *parser, TokenType s);
string parser_token_str(Parser *parser);
void parser_error(Parser *parser, string msg, uint64_t first, uint64_t last);
void parser_warning(Parser *parser, string msg, uint64_t first, uint64_t last);
MLIR_OpHandle parse_module(Parser *parser);
MLIR_LocationHandle parse_loc(Parser *parser);
MLIR_OpHandle parse_operation(Parser *parser);
MLIR_RegionHandle parse_region(Parser *parser);
MLIR_BlockHandle parse_block(Parser *parser);

// Parse a single MLIR type token into a string.
// Handles:
// - bare types like `i32`, `tensor`
// - dialect types starting with '!' like `!tt.ptr`
// - optional nested angle bracket payloads like `<...>` with proper depth
// On success, consumes the tokens that form the type and writes the
// concatenated textual form to `*out`. Returns true if a type was parsed.
bool parse_type_string(Parser *parser, string *out);
void consume_optional_hash_selector(Parser *parser);

const char *string_data_or_null(string s);

bool parse_register_operand(Parser *parser, VecValue *operands, bool allow_hash_selector);
MLIR_ValueHandle *finalize_results(const OperationParserParams *params,
                                    MLIR_OpHandle op,
                                    MLIR_TypeHandle *result_types,
                                    size_t n_result_types,
                                    size_t *out_n_results);
MLIR_NamedAttr create_string_attr(Parser *parser, string name, string value);
MLIR_NamedAttr create_integer_attr(Parser *parser, string name, int64_t value, MLIR_TypeHandle type);
MLIR_NamedAttr create_float_attr(Parser *parser, string name, double value, MLIR_TypeHandle type);
MLIR_NamedAttr create_bool_attr(Parser *parser, string name, bool value);
MLIR_NamedAttr create_payload_attr(Parser *parser, string name, string payload);
void operation_append_attribute(Parser *parser, MLIR_OpHandle op, MLIR_NamedAttr attr);
MLIR_ValueHandle lookup_or_create_value(Parser *parser, string reg, string default_type);
void append_attr(Parser *parser, MLIR_NamedAttr **attrs, size_t *n, size_t *cap, MLIR_NamedAttr attr);
void attr_list_init_from_op(Parser *parser, MLIR_OpHandle op, MLIR_NamedAttr **attrs, size_t *n, size_t *cap);
void parse_angle_brace_attributes(Parser *parser, MLIR_NamedAttr **attributes, size_t *n_attributes, size_t *attributes_capacity);
void parse_brace_attributes(Parser *parser, MLIR_NamedAttr **attributes, size_t *n_attributes, size_t *attributes_capacity);
void parse_result_types(Parser *parser, MLIR_TypeHandle **result_types, size_t *n_result_types,
                              MLIR_NamedAttr **attributes, size_t *n_attributes, size_t *attributes_capacity,
                              MLIR_OpType op_type, MLIR_OpHandle op_for_attributes);
MLIR_LocationHandle parse_optional_location(Parser *parser);
void parse_generic_attrs_and_result_type(Parser *parser,
                                          MLIR_NamedAttr **attributes,
                                          size_t *n_attributes,
                                          size_t *attributes_capacity,
                                          MLIR_TypeHandle **result_types,
                                          size_t *n_result_types,
                                          MLIR_OpType op_type);

void consume_optional_hash_selector(Parser *parser);


// TODO: use Type by value
MLIR_TypeHandle parse_type_from_string(MLIR_Context *ctx, string type_str);
string type_to_string(MLIR_Context *ctx, MLIR_TypeHandle type);

// Public parser facade
MLIR_OpHandle mlir_parse_module(MLIR_Context *ctx, const char *input, size_t input_len, MLIR_LocationMap **out_location_map);
const char *mlir_tokentype_to_string(int token_type);
MLIR_TypeHandle mlir_type_create_from_string(MLIR_Context *ctx, string type_str);

MLIR_OpHandle parser_create_op(
    Parser *parser, const OperationParserParams *params,
    MLIR_OpType type,
    const MLIR_NamedAttr *attributes, size_t n_attributes,
    const MLIR_TypeHandle *result_types, size_t n_result_types,
    MLIR_ValueHandle *out_results, size_t n_results,
    const MLIR_ValueHandle *operands, size_t n_operands,
    const MLIR_RegionHandle *regions, size_t n_regions,
    MLIR_LocationHandle location);

MLIR_OpHandle parser_create_op_with_successors(
    Parser *parser, const OperationParserParams *params,
    MLIR_OpType type,
    const MLIR_NamedAttr *attributes, size_t n_attributes,
    const MLIR_TypeHandle *result_types, size_t n_result_types,
    MLIR_ValueHandle *out_results, size_t n_results,
    const MLIR_ValueHandle *operands, size_t n_operands,
    const MLIR_RegionHandle *regions, size_t n_regions,
    const MLIR_BlockHandle *successors, size_t n_successors,
    MLIR_ValueHandle **successor_operands,
    const size_t *n_successor_operands,
    MLIR_LocationHandle location);

#ifdef __cplusplus
}
#endif
