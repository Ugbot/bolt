#pragma once
// ---------------------------------------------------------------------------
// bolt::ingest::Cell -- one value of a text file (CSV, JSON, lines) before it has a type. The splitters write a block of rows column by
// column; bolt_text_values.h turns a column of cells into a typed column.
// ---------------------------------------------------------------------------
#include <cstdint>

namespace bolt {
namespace ingest {

enum class CellKind : uint8_t {
    Null = 0,    // nothing there, or JSON null
    Text,        // a CSV field, a line, a JSON string
    Int,         // a JSON number without a point or an exponent
    Float,       // any other JSON number
    True,
    False,
    Nested,      // a JSON object or array, as written
};

namespace cell_flag {
inline constexpr uint8_t kScratch = 1;    // the bytes are in the block's scratch, not in the text
inline constexpr uint8_t kEscaped = 2;    // a JSON string with escapes still in it
}  // namespace cell_flag

struct Cell {
    uint32_t off;      // of the bytes, in the text (or in scratch)
    uint32_t len;
    uint32_t home;     // where in the text the value's own bytes begin: rebuilt text fits there, since it is never longer
    CellKind kind;
    uint8_t  flags;
    uint8_t  _pad[2];
};
static_assert(sizeof(Cell) == 16, "Cell is 16 bytes");

// A block of rows: column c of row r is at cells[c * stride + r].
struct CellBlock {
    Cell*    cells;
    uint32_t stride;   // rows the block has room for
    uint32_t cols;     // columns kept; the others of a record are counted only
};

}  // namespace ingest
}  // namespace bolt
