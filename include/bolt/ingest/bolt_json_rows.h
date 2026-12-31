#ifndef BOLT_JSON_ROWS_H
#define BOLT_JSON_ROWS_H

// JSON text into rows: one object at a time, each of its members a cell. Strings that hold escapes are rebuilt in scratch; nested values
// are left as their text. bolt_text_values.h turns columns of the cells into values.

#include <cstdint>

#include "bolt/ingest/bolt_csv_split.h"
#include "bolt/ingest/bolt_text_cells.h"

namespace bolt {
namespace ingest {
namespace jsonrows {

struct Format {
    bool lines = false;           // a record is a line and what follows its value is passed over; otherwise values follow one another
    bool elements = false;        // the text is an array's elements, a comma after each
    bool single_quotes = false;   // 'text'
    bool bare_names = false;      // {name: 1}
    bool comments = false;        // /* */ and //
    bool leading_zeros = false;   // 007
    bool any_escape = false;      // \x is x
    bool raw_controls = false;    // control characters inside strings
    bool nan = false;             // NaN, Infinity, -Infinity, +INF, -INF
    csvsplit::LineEnd line_end = csvsplit::LineEnd::Any;   // of `lines`
    char     newline[2] = {'\n', '\0'};
    uint32_t newline_len = 1;
};

struct Member {
    Cell        value;
    const char* name;       // in the text, or in scratch
    uint32_t    name_len;
    uint32_t    _pad;
};

enum class Status : uint8_t {
    Ok,        // an object
    End,       // no record is left
    Skipped,   // a blank line
    Array,     // `lines`: an array, whose elements lie at [at, end)
    NotObject, // a value of another kind
    Bad,       // not JSON, from `at` on
    Full       // scratch is too small
};

struct Record {
    Status   status;
    uint8_t  _pad[3];
    uint32_t members;   // may pass cap: the rest were not written
    uint64_t next;      // where to read on. Bad: the next line with `lines`, else where the record began
    uint64_t scratch;   // scratch used so far
    uint64_t at, end;   // the record's text
};

// Reads the record at `pos` of a valid UTF-8 text. A string's rebuilt text is never longer than what it was made from.
Record next_object(const Format& f, const char* text, uint64_t pos, uint64_t len, Member* out, uint32_t cap, char* scratch, uint64_t scratch_cap,
                   uint64_t scratch_used) noexcept;

// Cuts text whose values are not one to a line, by brackets and strings alone; what is between them is read later.
struct Cutter {
    uint64_t pos = 0;
    bool     in_array = false;    // inside a top-level array, whose elements are the records
    bool     first_only = false;  // stop after one value, or one array
    bool     bad = false;         // no JSON value begins at pos
    bool     done = false;
};

struct Span { uint64_t begin, end, values; bool elements; };

// The next run of whole values of at least `min_bytes`, or what is left. False: there is none, or `bad`.
bool cut(const Format& f, const char* text, uint64_t len, uint64_t min_bytes, Cutter* c, Span* out) noexcept;

}  // namespace jsonrows
}  // namespace ingest
}  // namespace bolt

#endif  // BOLT_JSON_ROWS_H
