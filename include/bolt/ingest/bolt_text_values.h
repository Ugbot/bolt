#pragma once
// ---------------------------------------------------------------------------
// bolt::ingest::textval -- a column of text cells into a typed column, and the type a column of text cells has.
//
// convert() reads every cell as one type and says, cell by cell, whether it was NULL, a value or a misfit; what a misfit means (refuse the
// file, NULL, drop the row) is the reader's business. classify() collects what a column's values look like; profiles of parts of a file
// merge in any order, so the answer does not depend on how the file was cut.
// No allocation, no exceptions.
// ---------------------------------------------------------------------------
#include <cstdint>

#include "bolt/bolt_types.h"
#include "bolt/datetime/bolt_datetime_fmt.h"
#include "bolt/datetime/bolt_tz.h"
#include "bolt/ingest/bolt_text_cells.h"

namespace bolt {
namespace ingest {
namespace textval {

struct Name {                 // a spelling an option gives
    const char* ptr = nullptr;
    uint32_t    len = 0;
};

struct Rules {
    Name  null_text{};                // a field that reads so is NULL, as a missing one always is
    Name  nan{}, pos_inf{}, neg_inf{};   // read besides NaN, Infinity, +Infinity and -Infinity
    bool  exact = false;              // digits a DECIMAL would have to round are a misfit
    bool  typed_text = false;         // text is not a number or a boolean (JSON strings)
    bool  empty_null = false;         // text of no bytes is NULL in a column of any type but text, and says nothing of the type
    bool  loose_dates = true;         // "2024-1-5", "2024-01"; else ISO alone
    tz::ZoneId zone = tz::kUtc;       // of a timestamp that names none
    const dtfmt::Pattern* date_pattern = nullptr;
    const dtfmt::Pattern* stamp_pattern = nullptr;
    const dtfmt::Pattern* ntz_pattern = nullptr;   // of a TIMESTAMP without a time zone
    bool  base64 = false;             // a BINARY is spelled in base64; else its bytes are the text's
};

enum class Nest : uint8_t { None = 0, Object, Array };   // the text of JSON objects, or of arrays, alone

struct Target {
    BoltType type = BoltType::Utf8;   // Int8..Int64, Float32, Float64, Decimal64, Decimal128, Date32, Timestamp, TimestampNtz, Bool, Utf8, Binary
    uint8_t  precision = 0;           // DECIMAL
    uint8_t  scale = 0;
    bool     boolean = false;         // a BOOLEAN in an Int64 lane (type is Int64)
    Nest     nested = Nest::None;     // type is Utf8
};

enum class Got : uint8_t { Null = 0, Value = 1, Misfit = 2 };

struct Bytes {
    char*       text;        // rebuilt strings are written back here, at Cell::home
    const char* scratch;
};

bool can_convert(const Target& to) noexcept;

// Whether text can fail to be such a value, of the types whose values are text.
bool text_can_misfit(const Target& to, const Rules& rules) noexcept;
// Of such a type: which cells will not convert. The text stays as it is, which convert() may write over.
uint32_t find_misfits(const Cell* cells, uint32_t n, const Bytes& bytes, const Target& to, const Rules& rules, Got* got) noexcept;

// One value by the same rules (`rules` is a Rules): a DATE in days or a TIMESTAMP in microseconds from text, or a TIMESTAMP from the whole
// number of seconds p spells. False: it is none.
bool read_time(const void* rules, BoltType to, bool number, const char* p, uint32_t n, int64_t* v) noexcept;

// Writes n values of `to` at `out` (zero where there is none) and what each cell was to `got`. Returns the misfits.
// A string longer than 12 bytes stays in the text: its view's offset counts from `bytes.text`.
uint32_t convert(const Cell* cells, uint32_t n, const Bytes& bytes, const Target& to, const Rules& rules, void* out, Got* got) noexcept;

// ---- inference ----------------------------------------------------------------------------------------------------------------------------

struct Guess {                // what a reader takes for what
    bool fraction_decimal = true;     // 1.50 is DECIMAL; else DOUBLE
    bool small_ints = false;          // INT where every value fits, else always BIGINT
    bool loose = false;               // blanks around a number, 1d, timestamps such as 2024-1-5
    bool tight = false;               // DECIMAL with no more digits than were seen; else 18 or 38
    bool as_text = false;             // numbers and booleans are text
    bool narrow_bool = false;         // a BOOLEAN is BoltType::Bool; else 0 and 1 in an Int64 lane
    bool dates = true;
    bool stamps = true;
    Rules rules{};
};

namespace looks {
inline constexpr uint16_t kInt32 = 1, kInt64 = 2, kBig = 4, kFraction = 8, kFloat = 16, kDate = 32, kStamp = 64, kBool = 128, kText = 256, kObject = 512, kArray = 1024;
inline constexpr uint16_t kNumber = kInt32 | kInt64 | kBig | kFraction | kFloat;
}  // namespace looks

struct Profile {
    uint16_t seen = 0;            // looks::, 0: no value yet
    uint16_t int_digits = 0;      // most before the point
    uint16_t scale = 0;           // most after it

    void merge(const Profile& o) noexcept {
        seen = static_cast<uint16_t>(seen | o.seen);
        if (o.int_digits > int_digits) int_digits = o.int_digits;
        if (o.scale > scale) scale = o.scale;
    }
};

void classify(const Cell* cells, uint32_t n, const Bytes& bytes, const Guess& guess, Profile* p) noexcept;

// The narrowest type that holds every value seen; Utf8 when there is no other, or no value at all.
Target resolve(const Profile& p, const Guess& guess) noexcept;

}  // namespace textval
}  // namespace ingest
}  // namespace bolt
