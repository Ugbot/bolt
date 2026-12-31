#include "bolt/ingest/bolt_csv_split.h"

#include <cassert>
#include <cstring>

#include "bolt/bolt_port.h"

namespace bolt {
namespace ingest {
namespace csvsplit {

namespace {

constexpr int kNone = -1;      // no previous character
constexpr int kEol = -2;       // the record's end, where a newline is known
constexpr int kDone = -3;      // an escape pair that was consumed

inline bool blank(int c) noexcept { return c >= 0 && c <= ' '; }

inline const char* find_byte(const char* p, const char* e, char want) noexcept {
    const uint8_t b = static_cast<uint8_t>(want);
    for (; e - p >= 8; p += 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        const int at = bolt_swar_find_byte_u64(w, b);
        if (at >= 0) return p + at;
    }
    for (; p < e; ++p) if (*p == want) return p;
    return e;
}

inline const char* find_line_end(const char* p, const char* e) noexcept {   // the first "\n" or "\r"
    for (; e - p >= 8; p += 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        const uint64_t hit = bolt_swar_has_byte_u64(w, '\n') | bolt_swar_has_byte_u64(w, '\r');
        if (hit != 0) return p + (bolt_ctz64(hit) >> 3);
    }
    for (; p < e; ++p) if (*p == '\n' || *p == '\r') return p;
    return e;
}
inline uint32_t line_end_len(const char* p, const char* e) noexcept { return *p == '\r' && e - p > 1 && p[1] == '\n' ? 2u : 1u; }

// Bytes of the line end at p, 0 when there is none.
inline uint32_t end_at(const Format& f, const char* p, const char* e) noexcept {
    if (f.line_end == LineEnd::Any) return *p == '\n' || *p == '\r' ? line_end_len(p, e) : 0u;
    return *p == f.newline[0] && (f.newline_len == 1 || (e - p > 1 && p[1] == f.newline[1])) ? f.newline_len : 0u;
}

// The state machine for one record. Every step that needs a character returns false when the text ends, and the caller
// unwinds to `finish`, which decides what the unfinished field is.
struct Machine {
    const Format& f;
    const char*   p;          // next unread byte
    const char*   e;
    const char*   b0;         // the record
    const char*   own;        // the field's own bytes
    Field*        out;
    uint32_t      cap;
    uint32_t      n = 0;      // fields so far
    char*         s;          // scratch
    uint64_t      s_cap;
    uint64_t      s_at;       // start of the field being rebuilt, after one byte kept free for a quote put in front
    uint64_t      s_len = 0;
    int           ch = kNone;
    int           prev = kNone;
    bool          trim = false;
    bool          unescaped = false;
    bool          full = false;
    bool          bad_quote = false;
    bool          skipping = false;
    uint32_t      match = 0;  // bytes of a longer separator matched when the text ended

    const int quote, escape, escape2;
    const bool wide;
    const LineEnd ends;       // None when the caller cut the line out
    const char*   eol = nullptr;   // the last line end read

    Machine(const Format& fm, const char* b, const char* end, Field* o, uint32_t c, char* scratch, uint64_t scap, uint64_t sused, LineEnd le) noexcept
        : f(fm), p(b), e(end), b0(b), own(b), out(o), cap(c), s(scratch), s_cap(scap), s_at(sused + 1u),
          quote(fm.quote != '\0' ? static_cast<uint8_t>(fm.quote) : kDone - 1), escape(fm.escape != '\0' ? static_cast<uint8_t>(fm.escape) : kDone - 2),
          escape2(fm.escape_escape != '\0' ? static_cast<uint8_t>(fm.escape_escape) : kDone - 3), wide(fm.sep_len > 1), ends(le) {}

    bool at_line_end() const noexcept {
        if (ends == LineEnd::Any) return *p == '\n' || *p == '\r';
        return ends == LineEnd::Given && *p == f.newline[0] && (f.newline_len == 1 || (e - p > 1 && p[1] == f.newline[1]));
    }
    uint32_t eol_len() const noexcept { return ends == LineEnd::Any ? line_end_len(p, e) : f.newline_len; }

    bool next() noexcept {
        if (p >= e) return false;
        if (at_line_end()) {
            eol = p;
            p += eol_len();
            ch = kEol;
            return true;
        }
        ch = static_cast<uint8_t>(*p++);
        return true;
    }

    void put(int c) noexcept {
        if (skipping) return;
        if (s_at + s_len >= s_cap) { full = true; return; }
        if (c == kEol && ends == LineEnd::Any) {   // kept as written
            if (line_end_len(eol, e) == 2u) s[s_at + s_len++] = '\r';
            if (s_at + s_len >= s_cap) { full = true; return; }
            c = line_end_len(eol, e) == 2u ? '\n' : *eol;
        }
        s[s_at + s_len++] = c == kEol ? '\n' : static_cast<char>(c);
    }

    void put_front(int c) noexcept {   // at most once a field
        assert(s_at > 0);
        if (skipping) return;
        if (s_at + s_len > s_cap) { full = true; return; }
        s[--s_at] = static_cast<char>(c);
        ++s_len;
    }

    void emit(const char* b, uint64_t len, bool null) noexcept {
        if (n < cap) out[n] = Field{b, static_cast<uint32_t>(len), static_cast<uint32_t>(own - b0), null};
        ++n;
    }
    void emit_null() noexcept { emit(p, 0, true); }

    void emit_scratch() noexcept {
        uint64_t len = s_len;
        if (trim) while (len > 0 && blank(static_cast<uint8_t>(s[s_at + len - 1]))) --len;
        emit(s + s_at, len, false);
        s_at += s_len + 1u;
        s_len = 0;
        skipping = false;
    }

    // Whether a separator starts at `ch`; if so `ch` is its last byte after. The bytes of one that only began are the field's.
    bool at_sep(bool keep = true) noexcept {
        if (!wide) return ch == static_cast<uint8_t>(f.sep[0]);
        while (ch == static_cast<uint8_t>(f.sep[match])) {
            if (++match == f.sep_len) { match = 0; return true; }
            if (!next()) { ended = true; return false; }
        }
        if (keep) save_match();
        return false;
    }
    bool ended = false;   // the text ended inside at_sep

    void save_match() noexcept {
        for (uint32_t k = 0; k < match; ++k) put(static_cast<uint8_t>(f.sep[k]));
        match = 0;
    }

    // The rest of the field as it stands, up to a separator.
    bool until_sep() noexcept {
        for (;;) {
            if (ch == kEol) { save_match(); return true; }
            if (at_sep()) return true;
            if (ended) return false;
            if (ch == kEol) return true;
            put(ch);
            if (!next()) return false;
        }
    }

    // An unescaped quote was met while `ch` is another character. True: the field goes on as `quoted` again.
    bool on_unescaped() noexcept {
        unescaped = true;
        switch (f.on_quote) {
            case OnQuote::BackToDelimiter: split_back(); put(ch); prev = kNone; return true;
            case OnQuote::StopAtClosingQuote: case OnQuote::StopAtDelimiter: put(quote); put(ch); prev = ch; return true;
            case OnQuote::SkipValue: return true;
            default: bad_quote = true; return false;
        }
    }

    // What was read so far had separators inside its quotes: they count after all.
    void split_back() noexcept {
        uint64_t from = 0;
        for (uint64_t i = 0; i + f.sep_len <= s_len;) {
            if (std::memcmp(s + s_at + i, f.sep, f.sep_len) != 0) { ++i; continue; }
            emit(s + s_at + from, i - from, false);
            i += f.sep_len;
            own += i - from;
            from = i;
        }
        s_at += from;
        s_len -= from;
    }

    bool skip_value() noexcept {
        s_len = 0;
        skipping = true;
        return until_sep();
    }

    // Text after an unescaped quote that is followed by an escape character: quotes and escapes still pair up, up to a separator. Each
    // further one of its kind opens a level that ends at the next separator, which is swallowed.
    bool escaped_text() noexcept {
        uint64_t depth = 0;
        for (;;) {
            const bool stop = ch == kEol || at_sep();
            if (ended) return false;
            if (stop || ch == kEol) {
                if (depth == 0) return true;
                --depth;
            } else if (ch != quote && ch != escape) {
                if (prev == quote) {
                    if (!quote_in_text()) return false;
                    if (skipping) { if (depth == 0) return true; --depth; } else continue;
                } else {
                    put(ch);
                }
            } else if (escape_pair()) {
                if (!quote_in_text()) return false;
                if (!skipping) { ++depth; continue; }
            }
            prev = ch;
            if (!next()) return false;
        }
    }

    bool quote_in_text() noexcept {
        if (f.on_quote == OnQuote::Raise) { bad_quote = true; return false; }
        if (f.on_quote == OnQuote::SkipValue) return skip_value();
        put(quote);
        prev = ch;
        return true;
    }

    // `ch` is a quote or an escape. True: it follows an unescaped quote.
    bool escape_pair() noexcept {
        if (ch == escape && prev == escape2) {
            put(escape);
            ch = kDone;
        } else if (prev == escape) {
            if (ch == quote) { put(quote); ch = kDone; } else { put(prev); }
        } else if (ch == quote && prev == quote) {
            put(quote);
        } else if (prev == quote) {
            return true;
        }
        return false;
    }

    // A quoted field, `ch` at its quote. False: the text ended.
    bool quoted() noexcept {
        const bool to_sep = f.on_quote == OnQuote::StopAtDelimiter || f.on_quote == OnQuote::SkipValue || f.on_quote == OnQuote::BackToDelimiter;
        for (;;) {   // once for each unescaped quote
            if (prev != kNone && to_sep) {
                if (f.on_quote == OnQuote::SkipValue) return skip_value();
                put_front(quote);
                if (!next()) return false;
                trim = f.trim_right;
                return until_sep();
            }
            if (!next()) return false;
            bool again = false;
            while (!again) {
                if (prev == quote) {
                    if (blank(ch) && !(!wide && at_sep())) break;
                    if (ch == kEol || at_sep(false)) return true;
                    if (ended) return false;
                    if (match > 0) save_match();
                }
                if (ch != quote && ch != escape) {
                    if (prev == quote) {
                        if (!on_unescaped()) return false;
                        if (f.on_quote == OnQuote::SkipValue) return skip_value();
                        again = true;
                        continue;
                    }
                    if (prev == escape) put(escape);
                    while (ch != quote && ch != escape && ch != escape2) {
                        put(ch);
                        if (!next()) return false;
                    }
                    prev = ch;
                    if (!next()) return false;
                } else {
                    if (escape_pair()) {
                        if (!quote_in_text()) return false;
                        if (!skipping && !escaped_text()) return false;
                    }
                    prev = ch;
                    if (!next()) return false;
                    if (unescaped && (ch == kEol || at_sep())) return true;
                    if (ended) return false;
                }
            }
            if (again) continue;
            // Blanks after the closing quote are dropped, unless more text follows them.
            const uint64_t mark = s_len;
            put(quote);
            do {
                put(ch);
                if (!next()) { s_len = mark; return false; }
                if (ch == kEol || at_sep(false)) { s_len = mark; return true; }
                if (ended) { s_len = mark; return false; }
            } while (blank(ch));
            if (to_sep || (ch != quote && ch != escape)) put(ch);
            prev = ch;
            if (wide && to_sep) return rest_of_line();
        }
    }

    // After blanks behind a closing quote the parser forgets a separator of several bytes and takes the rest of the record.
    bool rest_of_line() noexcept {
        if (f.on_quote == OnQuote::SkipValue) { s_len = 0; skipping = true; } else { put_front(quote); }
        while (next()) {
            if (ch == kEol) return true;
            put(ch);
        }
        return false;
    }

    // A quoted field that nothing but its closing quote and a separator ends. False: read it by the rules.
    bool quoted_slice() noexcept {
        if (wide) return false;
        const char* q = find_byte(p, e, f.quote);
        if (e - q < 2 || (q[-1] == f.escape && f.escape != '\0')) return false;
        const bool sep = q[1] == f.sep[0];
        if (!sep) return false;
        if (f.escape != '\0' && f.escape != f.quote) {   // an escape that pairs up, or a line end to normalise, needs a rebuild
            for (const char* x = find_byte(p, q, f.escape); x < q; x = find_byte(x + 1, q, f.escape)) {
                if (x[1] == f.quote || (f.escape_escape != '\0' && x[1] == f.escape_escape)) return false;
            }
        }
        if (ends == LineEnd::Given && !(f.newline_len == 1 && f.newline[0] == '\n') && find_byte(p, q, f.newline[0]) != q) return false;
        emit(p, static_cast<uint64_t>(q - p), false);
        p = q + 1;
        return true;
    }

    // The bytes of an unquoted field are a slice of the text. False: the text ended with it.
    bool plain() noexcept {
        const char* b = p - 1;
        const char* q = b;
        const char* end = ends == LineEnd::Any ? find_line_end(b, e) : e;
        if (ends == LineEnd::Given) {
            end = find_byte(b, e, f.newline[0]);
            while (f.newline_len == 2 && end < e && (e - end < 2 || end[1] != f.newline[1])) end = find_byte(end + 1, e, f.newline[0]);
        }
        q = wide ? find_wide(b, end) : find_byte(b, end, f.sep[0]);
        const char* t = q;
        if (f.trim_right) while (t > b && blank(static_cast<uint8_t>(t[-1]))) --t;
        emit(b, static_cast<uint64_t>(t - b), false);
        if (q == e) { p = e; return false; }
        if (q == end) { p = end; eol = end; p += eol_len(); ch = kEol; return true; }
        p = q + f.sep_len;
        ch = static_cast<uint8_t>(p[-1]);
        return true;
    }

    // As at_sep: a partial match is passed over whole, so "aab" is not found in "aaab".
    const char* find_wide(const char* b, const char* end) const noexcept {
        for (const char* q = find_byte(b, end, f.sep[0]); q < end; q = find_byte(q, end, f.sep[0])) {
            uint32_t k = 1;
            while (k < f.sep_len && q + k < end && q[k] == f.sep[k]) ++k;
            if (k == f.sep_len) return q;
            q += k;
        }
        return end;
    }

    // The text ended in the middle of a field.
    void finish(bool in_field) noexcept {
        bool take = false;
        if (in_field) {
            if (ch == quote && prev != quote && !unescaped) put(quote);
            take = (ch == quote && prev == quote) || (prev != kNone && ch != kEol && !(!wide && ch == static_cast<uint8_t>(f.sep[0])));
            if (match > 0) { save_match(); take = true; }
        }
        if (take || s_len > 0) emit_scratch(); else emit_null();
    }

    bool skip_blanks() noexcept {
        while (blank(ch) && !(ch == static_cast<uint8_t>(f.sep[0])) && ch != quote) if (!next()) return false;
        return true;
    }

    void run() noexcept {
        if (!next()) return;
        while (ch != kEol) {
            if (f.trim_left && blank(ch) && !skip_blanks()) return finish(false);
            if (ch == kEol) { emit_null(); break; }
            if (at_sep()) {
                emit_null();
            } else if (ended) {
                return finish(true);
            } else {
                unescaped = false;
                prev = kNone;
                trim = false;
                own = p - 1 - s_len;   // a longer separator that only began is the field's
                if (ch == quote && s_len == 0) {
                    if (quoted_slice()) {
                        if (!next()) return;
                    } else {
                        if (!quoted()) { if (!bad_quote) finish(true); return; }
                        if (!(unescaped && f.on_quote == OnQuote::BackToDelimiter && s_len == 0)) emit_scratch();
                    }
                } else if (s_len == 0) {
                    if (!plain()) return;
                } else {   // a longer separator that only began, at the start of the field
                    trim = f.trim_right;
                    if (!until_sep()) return finish(true);
                    emit_scratch();
                }
            }
            if (ch == kEol) break;
            if (!next()) return finish(false);
            if (ch == kEol) emit_null();
        }
    }
};

}  // namespace

bool format_ok(const Format& f) noexcept {
    if (f.sep_len == 0 || f.sep_len > kMaxSep || f.newline_len > 2) return false;
    if ((f.line_end == LineEnd::Given) != (f.newline_len != 0)) return false;
    for (uint32_t i = 0; i < f.sep_len; ++i) {
        const char c = f.sep[i];
        if (f.line_end != LineEnd::None && (c == '\n' || c == '\r')) return false;
        if (c == f.quote && f.quote != '\0') return false;
    }
    return true;
}

Record next_record(const Format& f, const char* text, uint64_t pos, uint64_t len, Field* out, uint32_t cap, char* scratch,
                   uint64_t scratch_cap, uint32_t scratch_used) noexcept {
    assert(format_ok(f));
    assert(text != nullptr && out != nullptr && scratch != nullptr && pos <= len);
    if (pos >= len) return Record{Status::End, 0, len, scratch_used};
    const char* const b = text + pos;
    const char* e = text + len;
    LineEnd ends = f.line_end;
    uint64_t next = len;
    const bool comment = ends != LineEnd::None && f.comment != '\0' && *b == f.comment;
    if (ends != LineEnd::None && (!f.quotes_span || comment)) {   // the line is the record
        const char* q = b;
        uint32_t n = 0;
        if (ends == LineEnd::Any) {
            q = find_line_end(b, e);
            n = q < e ? line_end_len(q, e) : 0u;
        } else {
            do q = find_byte(q + (n != 0 ? 1 : 0), e, f.newline[0]); while (n = f.newline_len, q < e && n == 2 && (e - q < 2 || q[1] != f.newline[1]));
            if (q >= e) n = 0;
        }
        next = static_cast<uint64_t>(q - text) + n;
        bool any = false;
        for (const char* x = b; x < q && !any; ++x) any = f.blank_lines || !blank(static_cast<uint8_t>(*x)) || *x == f.sep[0];   // separators make a row
        if (comment || !any) return Record{Status::Skipped, 0, next, scratch_used};
        e = q;
        ends = LineEnd::None;
    }
    if (ends != LineEnd::None && !f.blank_lines && blank(static_cast<uint8_t>(*b))) {
        const char* x = b;
        uint32_t n = 0;
        while (x < e && (n = end_at(f, x, e)) == 0 && blank(static_cast<uint8_t>(*x)) && *x != f.sep[0]) ++x;
        if (x == e || n != 0) return Record{Status::Skipped, 0, static_cast<uint64_t>(x - text) + n, scratch_used};
    }
    Machine m(f, b, e, out, cap, scratch, scratch_cap, scratch_used, ends);
    m.run();
    if (ends != LineEnd::None) next = static_cast<uint64_t>(m.p - text);
    if (m.bad_quote) return Record{Status::BadQuote, m.n, next, scratch_used};
    if (m.full) return Record{Status::Full, m.n, next, scratch_used};
    if (m.n == 0) return Record{Status::Skipped, 0, next, scratch_used};
    assert(m.s_at >= scratch_used);
    return Record{Status::Ok, m.n, next, static_cast<uint32_t>(m.s_at - 1u)};
}

// ---- plain rows ---------------------------------------------------------------------------------------------------------------------------

namespace {

// A bit for each of the 64 bytes at p that is one of four.
struct Marks {
    simd::bmm_vec_i8 a, b, c, d;
    Marks(char w, char x, char y, char z) noexcept
        : a(simd::bmm_set1_i8(static_cast<int8_t>(w))), b(simd::bmm_set1_i8(static_cast<int8_t>(x))), c(simd::bmm_set1_i8(static_cast<int8_t>(y))),
          d(simd::bmm_set1_i8(static_cast<int8_t>(z))) {}
    BOLT_FORCE_INLINE uint64_t at(const char* p) const noexcept {
        uint64_t m = 0;
        for (int i = 0; i < 64; i += simd::bmm_lanes_i8) {
            const simd::bmm_vec_i8 v = simd::bmm_loadu_i8(reinterpret_cast<const int8_t*>(p + i));
            const uint32_t k = static_cast<uint32_t>(simd::bmm_movemask_i8(simd::bmm_cmpeq_i8(v, a))) | static_cast<uint32_t>(simd::bmm_movemask_i8(simd::bmm_cmpeq_i8(v, b))) |
                               static_cast<uint32_t>(simd::bmm_movemask_i8(simd::bmm_cmpeq_i8(v, c))) | static_cast<uint32_t>(simd::bmm_movemask_i8(simd::bmm_cmpeq_i8(v, d)));
            m |= static_cast<uint64_t>(k) << i;
        }
        return m;
    }
};

inline void put_cell(const CellBlock& out, uint32_t col, uint32_t row, uint64_t b, uint64_t e) noexcept {
    if (col >= out.cols) return;
    const uint32_t len = static_cast<uint32_t>(e - b), off = static_cast<uint32_t>(b);
    out.cells[static_cast<size_t>(col) * out.stride + row] = Cell{off, len, off, len != 0 ? CellKind::Text : CellKind::Null, 0, {0, 0}};
}

}  // namespace

bool has_plain_rows(const Format& f) noexcept {
    return f.sep_len == 1 && !f.trim_left && !f.trim_right &&
           (f.line_end == LineEnd::Any || (f.line_end == LineEnd::Given && f.newline_len == 1));
}

Rows plain_rows(const Format& f, const char* text, uint64_t pos, uint64_t len, uint32_t fields, const CellBlock& out, uint32_t row0,
                uint32_t max_rows) noexcept {
    assert(has_plain_rows(f) && fields > 0 && len <= UINT32_MAX);
    assert(text != nullptr && pos <= len && row0 + static_cast<uint64_t>(max_rows) <= out.stride);
    const bool any = f.line_end == LineEnd::Any;
    const char sep = f.sep[0], nl = any ? '\n' : f.newline[0], cr = any ? '\r' : nl, quote = f.quote != '\0' ? f.quote : sep;
    const Marks marks(sep, nl, cr, quote);
    uint64_t row_at = pos, at = pos;   // where the record and the field start
    uint32_t col = 0, row = 0;
    char tail[64];
    if (max_rows == 0 || (pos < len && f.comment != '\0' && text[pos] == f.comment)) return Rows{0, pos};
    for (uint64_t block = pos; block < len; block += 64) {
        const char* p = text + block;
        uint64_t m;
        if (len - block >= 64) {
            m = marks.at(p);
        } else {
            std::memset(tail, 0, sizeof tail);
            std::memcpy(tail, p, len - block);
            m = marks.at(tail) & ((uint64_t{1} << (len - block)) - 1u);
        }
        for (; m != 0; m &= m - 1u) {
            const uint64_t i = block + static_cast<uint64_t>(bolt_ctz64(m));
            const char c = text[i];
            if (c == sep) {
                if (col + 1u >= fields) return Rows{row, row_at};
                put_cell(out, col++, row0 + row, at, i);
                at = i + 1;
            } else if (c == quote) {
                if (i == at) return Rows{row, row_at};
            } else {
                if (c == '\n' && any && i == row_at && i > pos && text[i - 1] == '\r') {   // the rest of a "\r\n"
                    row_at = at = i + 1;
                    if (at < len && f.comment != '\0' && text[at] == f.comment) return Rows{row, row_at};
                    continue;
                }
                if (col + 1u != fields || i == row_at) return Rows{row, row_at};
                if (fields == 1 && blank(static_cast<uint8_t>(text[row_at]))) return Rows{row, row_at};   // perhaps a blank line
                put_cell(out, col, row0 + row, at, i);
                ++row;
                col = 0;
                row_at = at = i + 1;
                if (row == max_rows || (at < len && f.comment != '\0' && text[at] == f.comment)) {
                    if (c == '\r' && any && at < len && text[at] == '\n') ++row_at;
                    return Rows{row, row_at};
                }
            }
        }
    }
    if (row_at < len && col + 1u == fields && !(fields == 1 && blank(static_cast<uint8_t>(text[row_at])))) {   // the last line has no end
        put_cell(out, col, row0 + row, at, len);
        return Rows{row + 1u, len};
    }
    return Rows{row, row_at};
}

}  // namespace csvsplit
}  // namespace ingest
}  // namespace bolt
