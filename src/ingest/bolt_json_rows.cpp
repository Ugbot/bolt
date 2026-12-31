#include "bolt/ingest/bolt_json_rows.h"

#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_json_spark.h"

namespace bolt {
namespace ingest {
namespace jsonrows {

namespace js = kernels::jsonspark;

namespace {

inline bool space(char c) noexcept { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
inline bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

BOLT_FORCE_INLINE const char* skip_space(const char* p, const char* e) noexcept {
    while (p < e && space(*p)) ++p;
    return p;
}

// The first quote, backslash or control character from p on.
BOLT_FORCE_INLINE const char* string_stop(const char* p, const char* e) noexcept {
    constexpr uint64_t ones = 0x0101010101010101ull, high = 0x8080808080808080ull;
    for (; e - p >= 8; p += 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        const uint64_t q = w ^ (ones * '"'), b = w ^ (ones * '\\');
        const uint64_t hit = (((w - ones * 0x20) & ~w) | ((q - ones) & ~q) | ((b - ones) & ~b)) & high;
        if (hit != 0) return p + (static_cast<uint32_t>(bolt_ctz64(hit)) >> 3);
    }
    for (; p < e; ++p) if (*p == '"' || *p == '\\' || static_cast<uint8_t>(*p) < 0x20) break;
    return p;
}

int hex4(const char* p) noexcept {
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        const int d = js::detail::hexv(static_cast<uint8_t>(p[i]));
        if (d < 0) return -1;
        v = v * 16 + d;
    }
    return v;
}

uint32_t put_char(char* to, uint32_t cp) noexcept {
    js::Out o{to, 4, 0, false};
    js::put_utf8(&o, cp);
    return static_cast<uint32_t>(o.n);
}

// The rest of a string from its first backslash, decoded to `to`. Null: something the careful reader has to see.
const char* unescape(const char* p, const char* e, char* to, uint32_t* n) noexcept {
    uint32_t w = 0;
    while (p < e && *p == '\\') {
        if (e - p < 2) return nullptr;
        const char c = p[1];
        if (c == 'u') {
            const int u = e - p >= 6 ? hex4(p + 2) : -1;
            if (u < 0) return nullptr;
            p += 6;
            uint32_t cp = static_cast<uint32_t>(u);
            if (u >= 0xD800 && u <= 0xDBFF && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                const int lo = hex4(p + 2);
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (static_cast<uint32_t>(lo) - 0xDC00u);
                    p += 6;
                }
            }
            if (cp >= 0xD800u && cp <= 0xDFFFu) to[w++] = '?';   // half a character
            else w += put_char(to + w, cp);
        } else {
            const char* const at = std::strchr("\"\\/bfnrt", c);
            if (c == '\0' || at == nullptr) return nullptr;
            to[w++] = "\"\\/\b\f\n\r\t"[at - "\"\\/bfnrt"];
            p += 2;
        }
        const char* q = string_stop(p, e);
        std::memmove(to + w, p, static_cast<size_t>(q - p));
        w += static_cast<uint32_t>(q - p);
        p = q;
    }
    if (p >= e || *p != '"') return nullptr;
    *n = w;
    return p + 1;
}

struct Text { const char* ptr; uint32_t len; bool rebuilt; const char* home; };

struct Scan {
    const char* text;
    const char* e;
    char*       scratch;
    uint64_t    cap, used;
    bool        full;
};

// A string from past its opening quote. Null: careful, or `full`.
BOLT_FORCE_INLINE const char* scan_text(Scan* s, const char* p, Text* t) noexcept {
    const char* q = string_stop(p, s->e);
    if (q < s->e && *q == '"') { *t = Text{p, static_cast<uint32_t>(q - p), false, p}; return q + 1; }
    if (q >= s->e || *q != '\\') return nullptr;
    const char* stop = q;   // the closing quote, or where the string goes wrong
    while (stop < s->e && *stop == '\\') stop = string_stop(stop + 2 < s->e ? stop + 2 : s->e, s->e);
    const uint64_t need = static_cast<uint64_t>(stop - p);
    if (s->cap - s->used < need) { s->full = true; return nullptr; }
    char* to = s->scratch + s->used;
    const uint32_t head = static_cast<uint32_t>(q - p);
    std::memcpy(to, p, head);
    uint32_t n = 0;
    const char* after = unescape(q, s->e, to + head, &n);
    if (after == nullptr) return nullptr;
    *t = Text{to, head + n, true, p};
    s->used += head + n;
    return after;
}

// A number by the JSON grammar.
BOLT_FORCE_INLINE const char* scan_number(const char* p, const char* e, CellKind* kind) noexcept {
    if (*p == '-') ++p;
    if (p >= e || !digit(*p)) return nullptr;
    if (*p == '0') { ++p; if (p < e && digit(*p)) return nullptr; }
    else while (p < e && digit(*p)) ++p;
    *kind = CellKind::Int;
    if (p < e && *p == '.') {
        if (++p >= e || !digit(*p)) return nullptr;
        while (p < e && digit(*p)) ++p;
        *kind = CellKind::Float;
    }
    if (p < e && (*p == 'e' || *p == 'E')) {
        ++p;
        if (p < e && (*p == '+' || *p == '-')) ++p;
        if (p >= e || !digit(*p)) return nullptr;
        while (p < e && digit(*p)) ++p;
        *kind = CellKind::Float;
    }
    return p;
}

js::Parser parser_at(const Format& f, const char* p, const char* e) noexcept {
    js::Parser ps;
    const uint64_t n = static_cast<uint64_t>(e - p);
    js::parser_init(&ps, reinterpret_cast<const uint8_t*>(p), n > UINT32_MAX - 8u ? UINT32_MAX - 8u : static_cast<uint32_t>(n), f.raw_controls, f.nan);
    ps.allow = static_cast<uint8_t>((f.single_quotes ? js::kAllowSingleQuotes : 0) | (f.bare_names ? js::kAllowBareNames : 0) |
                                    (f.comments ? js::kAllowComments : 0) | (f.leading_zeros ? js::kAllowLeadingZeros : 0) |
                                    (f.any_escape ? js::kAllowAnyEscape : 0));
    return ps;
}

const char* scan_nested(const Format& f, const char* p, const char* e) noexcept {
    js::Parser ps = parser_at(f, p, e);
    const js::Tok t = js::next(&ps);
    if ((t != js::Tok::StartObject && t != js::Tok::StartArray) || !js::skip_children(&ps)) return nullptr;
    return p + ps.i;
}

Cell cell_of(const Text& t, const Scan& s, CellKind kind) noexcept {
    const char* base = t.rebuilt ? s.scratch : s.text;
    return Cell{static_cast<uint32_t>(t.ptr - base), t.len, static_cast<uint32_t>(t.home - s.text), kind,
                static_cast<uint8_t>(t.rebuilt ? cell_flag::kScratch : 0), {0, 0}};
}

// The value at p. Null: careful, or full.
BOLT_FORCE_INLINE const char* scan_value(const Format& f, Scan* s, const char* p, Cell* out) noexcept {
    const char* const b = p;
    CellKind kind;
    switch (*p) {
        case '"': {
            Text t;
            p = scan_text(s, p + 1, &t);
            if (p != nullptr) *out = cell_of(t, *s, CellKind::Text);
            return p;
        }
        case '{': case '[': kind = CellKind::Nested; p = scan_nested(f, p, s->e); break;
        case 't': if (s->e - p < 4 || std::memcmp(p, "true", 4) != 0) return nullptr; kind = CellKind::True; p += 4; break;
        case 'n': if (s->e - p < 4 || std::memcmp(p, "null", 4) != 0) return nullptr; kind = CellKind::Null; p += 4; break;
        case 'f': if (s->e - p < 5 || std::memcmp(p, "false", 5) != 0) return nullptr; kind = CellKind::False; p += 5; break;
        default: p = scan_number(p, s->e, &kind); break;
    }
    if (p != nullptr) *out = cell_of(Text{b, static_cast<uint32_t>(p - b), false, b}, *s, kind);
    return p;
}

// An object with nothing unusual in it, from its brace. Null: careful, or full.
const char* plain_object(const Format& f, Scan* s, const char* p, Member* out, uint32_t cap, uint32_t* members) noexcept {
    const char* const e = s->e;
    uint32_t n = 0;
    p = skip_space(p + 1, e);
    if (p < e && *p == '}') { *members = 0; return p + 1; }
    for (;;) {   // each round takes a name
        Text name;
        Cell value;
        if (p >= e || *p != '"' || (p = scan_text(s, p + 1, &name)) == nullptr) return nullptr;
        p = skip_space(p, e);
        if (p >= e || *p != ':') return nullptr;
        p = skip_space(p + 1, e);
        if (p >= e || (p = scan_value(f, s, p, &value)) == nullptr) return nullptr;
        if (n < cap) out[n] = Member{value, name.ptr, name.len, 0};
        ++n;
        p = skip_space(p, e);
        if (p >= e) return nullptr;
        if (*p == '}') { *members = n; return p + 1; }
        if (*p != ',') return nullptr;
        p = skip_space(p + 1, e);
    }
}

bool token_text(const js::Parser& ps, const char* base, Scan* s, Text* t) noexcept {
    const char* at = base + ps.tb;
    const uint32_t n = ps.te - ps.tb;
    if (!ps.esc) { *t = Text{at, n, false, at}; return true; }
    if (s->cap - s->used < n) { s->full = true; return false; }
    js::Out o{s->scratch + s->used, n, 0, false};
    (void)js::token_utf8(ps, &o, false);
    assert(!o.over && "decoded text is never longer than its escapes");
    *t = Text{s->scratch + s->used, static_cast<uint32_t>(o.n), true, at};
    s->used += o.n;
    return true;
}

bool infinity_text(Scan* s, Text* t) noexcept {
    if (s->cap - s->used < 9u) { s->full = true; return false; }
    char* to = s->scratch + s->used;
    std::memcpy(to, t->ptr[0] == '-' ? "-Infinity" : "+Infinity", 9);
    *t = Text{to, 9, true, t->home};
    s->used += 9u;
    return true;
}

// Every record the fast path passed on, token by token.
Record careful(const Format& f, Scan* s, const char* p, Member* out, uint32_t cap) noexcept {
    js::Parser ps = parser_at(f, p, s->e);
    Record r{Status::Bad, {0, 0, 0}, 0, 0, 0, static_cast<uint64_t>(p - s->text), 0};
    const auto here = [&]() noexcept { return static_cast<uint64_t>(p - s->text) + ps.i; };
    js::Tok t = js::next(&ps);
    if (t == js::Tok::None) { r.status = Status::Skipped; r.end = here(); return r; }
    if (t == js::Tok::Error) { r.at = here(); return r; }
    if (t != js::Tok::StartObject) {
        r.status = t == js::Tok::StartArray && f.lines ? Status::Array : Status::NotObject;
        const uint64_t first = here();
        if (!js::skip_children(&ps)) { r.status = Status::Bad; r.at = here(); return r; }
        if (r.status == Status::Array) { r.at = first; r.end = here() - 1u; } else { r.end = here(); }
        return r;
    }
    uint32_t n = 0;
    for (;;) {   // each round takes a name
        t = js::next(&ps);
        if (t == js::Tok::EndObject) break;
        if (t != js::Tok::FieldName) { r.at = here(); return r; }
        Text name, value;
        if (!token_text(ps, p, s, &name)) { r.status = Status::Full; return r; }
        t = js::next(&ps);
        CellKind kind = CellKind::Nested;
        const uint32_t from = ps.i - 1u;   // of a bracket
        switch (t) {
            case js::Tok::String: kind = CellKind::Text; if (!token_text(ps, p, s, &value)) { r.status = Status::Full; return r; } break;
            case js::Tok::Int: case js::Tok::Float:
                kind = t == js::Tok::Int ? CellKind::Int : CellKind::Float;
                value = Text{p + ps.tb, ps.te - ps.tb, false, p + ps.tb};
                if (value.len == 4 && value.ptr[1] == 'I' && !infinity_text(s, &value)) { r.status = Status::Full; return r; }   // +INF, -INF
                break;
            case js::Tok::True: case js::Tok::False: case js::Tok::Null: {
                const uint32_t len = t == js::Tok::False ? 5u : 4u;
                kind = t == js::Tok::True ? CellKind::True : t == js::Tok::False ? CellKind::False : CellKind::Null;
                value = Text{p + ps.i - len, len, false, p + ps.i - len};
                break;
            }
            case js::Tok::StartObject: case js::Tok::StartArray:
                if (!js::skip_children(&ps)) { r.at = here(); return r; }
                value = Text{p + from, ps.i - from, false, p + from};
                break;
            default: r.at = here(); return r;
        }
        if (n < cap) out[n] = Member{cell_of(value, *s, kind), name.ptr, name.len, 0};
        ++n;
    }
    r.status = Status::Ok;
    r.members = n;
    r.end = here();
    return r;
}

// Where the line at p ends and the next begins.
const char* line_stop(const Format& f, const char* p, const char* e, const char** next) noexcept {
    const char* q = p;
    if (f.line_end == csvsplit::LineEnd::Given) {
        for (;; ++q) {
            q = static_cast<const char*>(std::memchr(q, f.newline[0], static_cast<size_t>(e - q)));
            if (q == nullptr) { *next = e; return e; }
            if (f.newline_len == 1 || (q + 1 < e && q[1] == f.newline[1])) { *next = q + f.newline_len; return q; }
        }
    }
    q = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(e - p)));
    const char* stop = q == nullptr ? e : q;
    *next = q == nullptr ? e : q + 1;
    const char* cr = static_cast<const char*>(std::memchr(p, '\r', static_cast<size_t>(stop - p)));
    if (cr == nullptr) return stop;
    if (cr + 1 != stop || q == nullptr) *next = cr + 1;
    return cr;
}

// Past white space, and comments where they are allowed.
const char* skip_gap(const Format& f, const char* p, const char* e) noexcept {
    for (p = skip_space(p, e); f.comments && e - p >= 2 && p[0] == '/'; p = skip_space(p, e)) {
        if (p[1] == '/') { while (p < e && *p != '\n') ++p; continue; }
        if (p[1] != '*') return p;
        for (p += 2; p < e && !(e - p >= 2 && p[0] == '*' && p[1] == '/'); ++p) {}
        p = e - p >= 2 ? p + 2 : e;
    }
    return p;
}

}  // namespace

Record next_object(const Format& f, const char* text, uint64_t pos, uint64_t len, Member* out, uint32_t cap, char* scratch, uint64_t scratch_cap,
                   uint64_t scratch_used) noexcept {
    assert(text != nullptr && pos <= len && scratch_used <= scratch_cap);
    assert(!(f.lines && f.elements));
    const char* e = text + len;
    const char* p = text + pos;
    Record r{Status::End, {0, 0, 0}, 0, len, scratch_used, pos, len};
    if (p == e) return r;
    const char* next = e;
    if (f.lines) e = line_stop(f, p, e, &next);
    p = skip_space(p, e);
    if (p == e) { r.status = f.lines ? Status::Skipped : Status::End; r.next = static_cast<uint64_t>(next - text); return r; }
    Scan s{text, e, scratch, scratch_cap, scratch_used, false};
    uint32_t members = 0;
    const char* after = *p == '{' ? plain_object(f, &s, p, out, cap, &members) : nullptr;
    if (after != nullptr) {
        r = Record{Status::Ok, {0, 0, 0}, members, 0, s.used, static_cast<uint64_t>(p - text), static_cast<uint64_t>(after - text)};
    } else if (!s.full) {
        s.used = scratch_used;
        r = careful(f, &s, p, out, cap);
        r.scratch = s.used;
    }
    if (s.full) return Record{Status::Full, {0, 0, 0}, 0, pos, scratch_used, pos, pos};
    if (f.lines) { r.next = static_cast<uint64_t>(next - text); return r; }
    if (r.status == Status::Bad) { r.next = pos; return r; }
    p = text + r.end;
    if (f.elements) {
        p = skip_gap(f, p, e);
        if (p < e && *p == ',') ++p;
        else if (p < e) { r.status = Status::Bad; r.at = static_cast<uint64_t>(p - text); r.next = pos; return r; }
    }
    r.next = static_cast<uint64_t>(p - text);
    return r;
}

// ---- cutting --------------------------------------------------------------

namespace {

// Past one value, going by brackets and strings. Null: it does not end, or none begins here.
const char* skip_value(const Format& f, const char* p, const char* e) noexcept {
    assert(p < e);
    if (f.single_quotes || f.comments || f.bare_names || f.raw_controls) {
        js::Parser ps = parser_at(f, p, e);
        const js::Tok t = js::next(&ps);
        return t == js::Tok::Error || t == js::Tok::None || !js::skip_children(&ps) ? nullptr : p + ps.i;
    }
    uint64_t depth = 0;
    do {
        const char c = *p;
        if (c == '"') {
            const char* q = string_stop(p + 1, e);
            while (q < e && *q != '"') q = string_stop(*q == '\\' ? (e - q > 2 ? q + 2 : e) : q + 1, e);
            if (q >= e) return nullptr;
            p = q + 1;
        } else if (c == '{' || c == '[') { ++depth; ++p; }
        else if (c == '}' || c == ']') { if (depth == 0) return nullptr; --depth; ++p; }
        else if (depth != 0) ++p;
        else {   // a number or a word
            const char* q = p;
            while (q < e && !space(*q) && *q != ',' && *q != ']' && *q != '}' && *q != '{' && *q != '[' && *q != '"') ++q;
            return q == p ? nullptr : q;
        }
    } while (depth != 0 && p < e);
    return depth == 0 ? p : nullptr;
}

}  // namespace

bool cut(const Format& f, const char* text, uint64_t len, uint64_t min_bytes, Cutter* c, Span* out) noexcept {
    assert(text != nullptr && c != nullptr && out != nullptr && c->pos <= len);
    assert(!f.lines);
    if (c->bad || c->done) return false;
    const char* const e = text + len;
    const char* p = skip_gap(f, text + c->pos, e);
    const auto fail = [&]() noexcept { c->bad = true; c->pos = static_cast<uint64_t>(p - text); return false; };
    if (!c->in_array) {
        while (p < e && *p == '[') {   // an array of records, or an empty one
            p = skip_gap(f, p + 1, e);
            if (p >= e) return fail();
            if (*p != ']') { c->in_array = true; break; }
            p = skip_gap(f, p + 1, e);
            if (c->first_only) { c->done = true; return false; }
        }
        if (p >= e) { c->done = true; c->pos = len; return false; }
    }
    const char* const b = p;
    const char* end = p;
    out->elements = c->in_array;
    out->values = 0;
    for (;;) {   // each round takes a value
        const char* q = p < e ? skip_value(f, p, e) : nullptr;
        if (q == nullptr) return fail();
        end = q;
        ++out->values;
        p = skip_gap(f, q, e);
        if (c->in_array) {
            if (p >= e || (*p != ',' && *p != ']')) return fail();
            const bool last = *p == ']';
            p = skip_gap(f, p + 1, e);
            if (last) { c->in_array = false; c->done = c->first_only || p >= e; break; }
        } else if (c->first_only || p >= e) { c->done = true; break; }
        else if (*p == '[') break;   // an array after a value: its elements are records of their own
        if (static_cast<uint64_t>(end - b) >= min_bytes) break;
    }
    c->pos = static_cast<uint64_t>(p - text);
    out->begin = static_cast<uint64_t>(b - text);
    out->end = static_cast<uint64_t>(end - text);
    return true;
}

}  // namespace jsonrows
}  // namespace ingest
}  // namespace bolt
