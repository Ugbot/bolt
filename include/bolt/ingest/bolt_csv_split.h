#pragma once
// ---------------------------------------------------------------------------
// bolt::ingest::csvsplit -- CSV text into records and fields: a quote character, an escape character inside quotes, a character that
// escapes the escape, whitespace trimming, a separator of several bytes, comments, and the five ways to go on after an unescaped quote.
// Where writers disagree it follows univocity, the parser with the most written-down rules, so a reader that needs those can have them.
//
// plain_rows reads the rows that need none of this, 64 bytes at a time. next_record reads any record: a field without a quote is one scan
// and a quoted one with nothing escaped one search, both slices of the text; any other quoting is rebuilt in `scratch`. No allocation, no
// exceptions, no recursion.
// ---------------------------------------------------------------------------
#include <cstdint>

#include "bolt/bolt_kernel_limits.h"
#include "bolt/ingest/bolt_text_cells.h"

namespace bolt {
namespace ingest {
namespace csvsplit {

inline constexpr uint32_t kNoRecord = UINT32_MAX;

// What an unescaped quote inside a quoted field does.
enum class OnQuote : uint8_t { StopAtDelimiter, StopAtClosingQuote, BackToDelimiter, SkipValue, Raise };

// What ends a record.
enum class LineEnd : uint8_t {
    None,     // nothing: the buffer is one record, whatever it holds
    Any,      // "\n", "\r\n" or "\r", mixed as they come
    Given,    // Format::newline
};

struct Format {
    char     sep[kMaxSep] = {','};
    uint8_t  sep_len = 1;
    char     quote = '"';             // '\0': none
    char     escape = '\\';           // '\0': none
    char     escape_escape = '\\';    // '\0': none
    char     comment = '\0';          // '\0': none; else a record that starts with it is skipped
    bool     trim_left = false;
    bool     trim_right = false;
    OnQuote  on_quote = OnQuote::StopAtDelimiter;
    LineEnd  line_end = LineEnd::None;
    char     newline[2] = {'\0', '\0'};   // LineEnd::Given; one inside quotes is read as "\n"
    uint8_t  newline_len = 0;
    bool     quotes_span = false;         // a quoted field may hold line ends; else every line is a record of its own
    bool     blank_lines = false;         // a line of blanks alone is a record; one of no bytes never is
};

// A field's bytes, in the text or in scratch. Null: nothing between two separators. A quoted empty field is not null and has no bytes.
struct Field {
    const char* ptr;
    uint32_t    len;
    uint32_t    home;    // where its own bytes begin, from the record's start: what was rebuilt is never longer than they are
    bool        null;
};

enum class Status : uint8_t {
    Ok,
    End,          // no record left
    Skipped,      // a comment or a line with nothing on it
    BadQuote,     // an unescaped quote under OnQuote::Raise
    Full,         // scratch is too small: 2 * (bytes of the record) + kScratchSlack is always enough
};
inline constexpr uint32_t kScratchSlack = 16;

struct Record {
    Status   status;
    uint32_t fields;     // in the record; only the first `cap` are stored
    uint64_t next;       // where the next record starts
    uint32_t scratch;    // bytes of scratch used, `scratch_used` included
};

bool format_ok(const Format& f) noexcept;

// Reads the record at text[pos, len). Fields go to out[0, cap); `scratch_used` bytes of scratch hold earlier fields and are kept.
Record next_record(const Format& f, const char* text, uint64_t pos, uint64_t len, Field* out, uint32_t cap, char* scratch,
                   uint64_t scratch_cap, uint32_t scratch_used) noexcept;

struct Rows {
    uint32_t rows;     // read whole
    uint64_t next;     // where the first record that was not read starts
};

// Whether plain_rows can read anything under this format.
bool has_plain_rows(const Format& f) noexcept;

// Reads records from text[pos, len) while they hold exactly `fields` fields, none of them quoted, and are neither empty nor a comment, up
// to `max_rows`. Row k goes to row `row0 + k` of the block. The record it stops at is for next_record.
Rows plain_rows(const Format& f, const char* text, uint64_t pos, uint64_t len, uint32_t fields, const CellBlock& out, uint32_t row0,
                uint32_t max_rows) noexcept;

}  // namespace csvsplit
}  // namespace ingest
}  // namespace bolt
