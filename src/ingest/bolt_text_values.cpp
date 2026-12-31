#include "bolt/ingest/bolt_text_values.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "bolt/bolt_port.h"
#include "bolt/kernels/bolt_date.h"
#include "bolt/kernels/bolt_encode_spark.h"
#include "bolt/kernels/bolt_float_parse.h"
#include "bolt/kernels/bolt_json_spark_nested.h"
#include "bolt/kernels/bolt_u128.h"
#include "bolt/kernels/bolt_utf8.h"

namespace bolt {
namespace ingest {
namespace textval {

namespace {

constexpr uint64_t kPow10[20] = {1ull, 10ull, 100ull, 1000ull, 10000ull, 100000ull, 1000000ull, 10000000ull, 100000000ull, 1000000000ull,
    10000000000ull, 100000000000ull, 1000000000000ull, 10000000000000ull, 100000000000000ull, 1000000000000000ull, 10000000000000000ull,
    100000000000000000ull, 1000000000000000000ull, 10000000000000000000ull};

inline bool blank(char c) noexcept { return static_cast<uint8_t>(c) <= ' '; }
inline void trim(const char*& p, uint32_t& n) noexcept {
    while (n > 0 && blank(*p)) { ++p; --n; }
    while (n > 0 && blank(p[n - 1])) --n;
}
inline bool same(const char* p, uint32_t n, Name w) noexcept { return n == w.len && n != 0 && std::memcmp(p, w.ptr, n) == 0; }
inline bool same_lit(const char* p, uint32_t n, const char* w) noexcept { return n == std::strlen(w) && std::memcmp(p, w, n) == 0; }

// ---- digits ---------------------------------------------------------------

inline bool eight_digits(uint64_t w) noexcept {
    return ((w & 0xF0F0F0F0F0F0F0F0ull) | (((w + 0x0606060606060606ull) & 0xF0F0F0F0F0F0F0F0ull) >> 4)) == 0x3333333333333333ull;
}
inline uint64_t fold_eight(uint64_t w) noexcept {
    w = ((w & 0x0F0F0F0F0F0F0F0Full) * 2561u) >> 8;
    w = ((w & 0x00FF00FF00FF00FFull) * 6553601u) >> 16;
    return ((w & 0x0000FFFF0000FFFFull) * 42949672960001ull) >> 32;
}

// Appends n digits to *v. The caller keeps the total to 19 digits. False: something else is there.
BOLT_FORCE_INLINE bool fold(const char* p, uint32_t n, uint64_t* v) noexcept {
    uint64_t x = *v;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        if (!eight_digits(w)) return false;
        x = x * 100000000u + fold_eight(w);
    }
    for (; n > 0; --n, ++p) {
        const uint32_t d = static_cast<uint8_t>(*p) - static_cast<uint32_t>('0');
        if (d > 9u) return false;
        x = x * 10u + d;
    }
    *v = x;
    return true;
}

// Digits of other scripts count too, one at a time.
bool slow_int(const char* p, uint32_t n, uint64_t* v) noexcept {
    uint64_t x = 0;
    for (uint32_t i = 0, w = 1; i < n; i += w) {
        const int d = kernels::jsonspark::fromd::text_digit(p, n, i, &w);
        if (d < 0 || x > (UINT64_MAX - static_cast<uint64_t>(d)) / 10u) return false;
        x = x * 10u + static_cast<uint64_t>(d);
    }
    *v = x;
    return true;
}

BOLT_FORCE_INLINE bool parse_int(const char* p, uint32_t n, int64_t* out) noexcept {
    if (n == 0) return false;
    const bool neg = *p == '-';
    if (neg || *p == '+') { ++p; --n; }
    if (n == 0) return false;
    uint64_t v = 0;
    if (n > 19 || !fold(p, n, &v)) {
        v = 0;
        if (!slow_int(p, n, &v)) return false;
    }
    if (v > (uint64_t{1} << 63) - (neg ? 0u : 1u)) return false;
    *out = neg ? static_cast<int64_t>(0u - v) : static_cast<int64_t>(v);
    return true;
}

// ---- DECIMAL --------------------------------------------------------------

// Whether nothing but zeros follows the scale'th digit after the point.
bool fits_scale(const char* p, uint32_t n, uint32_t scale) noexcept {
    const char* dot = static_cast<const char*>(std::memchr(p, '.', n));
    for (uint32_t i = 0; i < n; ++i) if (p[i] == 'e' || p[i] == 'E') return false;
    if (dot == nullptr) return true;
    for (const char* q = dot + 1 + scale; q < p + n; ++q) if (*q != '0') return false;
    return true;
}

bool slow_decimal(const char* p, uint32_t n, const Target& to, bool exact, uint8_t* out16) noexcept {
    char clean[1100];
    if (std::memchr(p, ',', n) != nullptr) {   // 1,234.5
        uint32_t w = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (p[i] == ',') continue;
            if (w == sizeof clean) return false;
            clean[w++] = p[i];
        }
        p = clean;
        n = w;
    }
    if (exact && !fits_scale(p, n, to.scale)) return false;
    return kernels::jsonspark::fromd::decimal_from_text(p, n, to.precision, to.scale, out16);
}

// Up to 18 digits: the mantissa at the column's scale. False: ask slow_decimal.
BOLT_FORCE_INLINE bool fast_decimal(const char* p, uint32_t n, const Target& to, int64_t* out) noexcept {
    if (n == 0) return false;
    const bool neg = *p == '-';
    if (neg || *p == '+') { ++p; --n; }
    uint32_t whole = 0;
    while (whole < n && p[whole] != '.') ++whole;
    const uint32_t frac = whole < n ? n - whole - 1u : 0u;
    if (whole + frac == 0 || frac > to.scale || whole + to.scale > 18u) return false;
    uint64_t v = 0;
    if (!fold(p, whole, &v) || (frac != 0 && !fold(p + whole + 1u, frac, &v))) return false;
    v *= kPow10[to.scale - frac];
    if (to.precision < 18u && v >= kPow10[to.precision]) return false;
    *out = neg ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
    return true;
}

struct Wide { uint64_t lo, hi; };

// v * 10^e, where the product has 38 digits or fewer.
BOLT_FORCE_INLINE kernels::u128::U128 shifted(uint64_t v, uint32_t e) noexcept {
    namespace u = kernels::u128;
    if (e <= 19u) return u::mul_u64(v, kPow10[e]);
    const u::U128 p = u::mul_u64(kPow10[19], kPow10[e - 19u]);
    u::U128 x = u::mul_u64(v, p.lo);
    x.hi += v * p.hi;
    return x;
}

// Up to 19 digits each side of the point, 38 in all. False: ask slow_decimal.
bool wide_decimal(const char* p, uint32_t n, const Target& to, Wide* out) noexcept {
    if (n == 0) return false;
    const bool neg = *p == '-';
    if (neg || *p == '+') { ++p; --n; }
    uint32_t whole = 0;
    while (whole < n && p[whole] != '.') ++whole;
    const uint32_t frac = whole < n ? n - whole - 1u : 0u;
    if (whole + frac == 0 || whole > 19u || frac > 19u || frac > to.scale || to.precision != 38u || whole + to.scale > 38u) return false;
    uint64_t w = 0, f = 0;
    if (!fold(p, whole, &w) || (frac != 0 && !fold(p + whole + 1u, frac, &f))) return false;
    const kernels::u128::U128 a = shifted(w, to.scale), b = shifted(f, to.scale - frac);
    Wide v{a.lo + b.lo, a.hi + b.hi + (a.lo + b.lo < a.lo ? 1u : 0u)};
    if (neg) v = Wide{0u - v.lo, ~v.hi + (v.lo == 0 ? 1u : 0u)};
    *out = v;
    return true;
}

// ---- DOUBLE ---------------------------------------------------------------

namespace fc = kernels::float_chars;

bool slow_double(const char* p, uint32_t n, const Rules& r, double* out) noexcept {
    trim(p, n);
    if (n == 0) return false;
    if (same(p, n, r.nan) || same_lit(p, n, "NaN") || (!r.typed_text && (same_lit(p, n, "+NaN") || same_lit(p, n, "-NaN")))) { *out = std::numeric_limits<double>::quiet_NaN(); return true; }
    if (same(p, n, r.pos_inf) || same_lit(p, n, "Infinity") || same_lit(p, n, "+Infinity")) {
        *out = std::numeric_limits<double>::infinity();
        return true;
    }
    if (same(p, n, r.neg_inf) || same_lit(p, n, "-Infinity")) {
        *out = -std::numeric_limits<double>::infinity();
        return true;
    }
    const bool neg = *p == '-';
    if (neg || *p == '+') { ++p; --n; }
    if (n > 1 && (p[n - 1] == 'd' || p[n - 1] == 'D' || p[n - 1] == 'f' || p[n - 1] == 'F')) --n;
    if (n == 0 || !((*p >= '0' && *p <= '9') || *p == '.')) return false;
    double v = 0;
    const fc::ParseResult q = fc::f64_from_chars(p, p + n, &v);
    if (q.ptr != p + n || q.status == fc::ParseStatus::invalid) return false;
    if (q.status == fc::ParseStatus::out_of_range) {   // past the range: infinity, or zero
        fc::pdetail::Decimal d;
        (void)fc::pdetail::scan_decimal(p, p + n, &d);
        v = d.exp10 + static_cast<int32_t>(d.nd) > 0 ? std::numeric_limits<double>::infinity() : 0.0;
    }
    *out = neg ? -v : v;
    return true;
}

BOLT_FORCE_INLINE bool parse_double(const char* p, uint32_t n, const Rules& r, double* out) noexcept {
    static constexpr double p10[20] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17,
                                       1e18, 1e19};
    const char* b = p;
    uint32_t m = n;
    const bool neg = m != 0 && *b == '-';
    if (neg) { ++b; --m; }
    if (m != 0 && m <= 20) {   // 53 bits of mantissa over an exact power of ten is one correctly rounded division
        uint32_t whole = 0;
        while (whole < m && b[whole] != '.') ++whole;
        const uint32_t frac = whole < m ? m - whole - 1u : 0u;
        uint64_t v = 0;
        if (whole + frac != 0 && whole + frac <= 19 && fold(b, whole, &v) && (frac == 0 || fold(b + whole + 1u, frac, &v)) &&
            v <= (uint64_t{1} << 53)) {
            const double x = static_cast<double>(v) / p10[frac];
            *out = neg ? -x : x;
            return true;
        }
    }
    return slow_double(p, n, r, out);
}

// ---- BOOLEAN, DATE, TIMESTAMP ---------------------------------------------

BOLT_FORCE_INLINE bool parse_bool(const char* p, uint32_t n, bool* out) noexcept {
    if (n != 4 && n != 5) return false;
    uint32_t w;
    std::memcpy(&w, p, 4);
    w |= 0x20202020u;
    uint32_t t, f;
    std::memcpy(&t, "true", 4);
    std::memcpy(&f, "fals", 4);
    *out = n == 4;
    return n == 4 ? w == t : w == f && (p[4] | 0x20) == 'e';
}

inline bool two(const char* p, uint32_t* v) noexcept {
    const uint32_t a = static_cast<uint8_t>(p[0]) - '0', b = static_cast<uint8_t>(p[1]) - '0';
    *v = a * 10u + b;
    return a <= 9u && b <= 9u;
}

// "YYYY-MM-DD"
BOLT_FORCE_INLINE bool iso_date(const char* p, int64_t* days) noexcept {
    uint32_t c, y, m, d;
    if (p[4] != '-' || p[7] != '-' || !two(p, &c) || !two(p + 2, &y) || !two(p + 5, &m) || !two(p + 8, &d)) return false;
    y += c * 100u;
    if (m - 1u > 11u || d - 1u > 30u) return false;
    static constexpr uint8_t kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const uint32_t leap = m == 2u && (y % 4u == 0u && (y % 100u != 0u || y % 400u == 0u)) ? 1u : 0u;
    if (d > kDays[m - 1u] + leap) return false;
    *days = kernels::date::days_from_civil(static_cast<int32_t>(y), m, d);
    return true;
}

// "YYYY-MM-DD[( |T)HH:MM:SS[.f{1,9}]]", as micros of a day in no zone. Digits past the sixth are dropped.
BOLT_FORCE_INLINE bool iso_stamp(const char* p, uint32_t n, int64_t* us) noexcept {
    int64_t days;
    if (n < 10 || n > 29 || !iso_date(p, &days)) return false;
    if (n == 10) { *us = days * 86400000000ll; return true; }
    uint32_t h, m, s;
    if (n < 19 || (p[10] != ' ' && p[10] != 'T') || p[13] != ':' || p[16] != ':' || !two(p + 11, &h) || !two(p + 14, &m) || !two(p + 17, &s) ||
        h > 23u || m > 59u || s > 59u) return false;
    uint32_t frac = 0, unit = 100000u;
    if (n > 19) {
        if (p[19] != '.' || n == 20) return false;
        for (uint32_t i = 20; i < n; ++i) {
            const uint32_t d = static_cast<uint8_t>(p[i]) - static_cast<uint32_t>('0');
            if (d > 9u) return false;
            frac += d * unit;
            unit /= 10u;
        }
    }
    *us = (days * 86400ll + h * 3600ll + m * 60ll + s) * 1000000ll + frac;
    return true;
}

bool parse_date(const char* p, uint32_t n, const Rules& r, int64_t* days) noexcept {
    if (r.date_pattern != nullptr) {
        int64_t us = 0;
        if (!dtfmt::parse_instant(*r.date_pattern, p, n, tz::kUtc, &us, true)) return false;
        *days = us >= 0 ? us / 86400000000ll : -((86400000000ll - 1 - us) / 86400000000ll);
        return true;
    }
    if (n == 10 && iso_date(p, days)) return true;
    return r.loose_dates && dtfmt::parse_date_text(p, n, days);
}

bool parse_stamp(const char* p, uint32_t n, const Rules& r, bool no_zone, int64_t* us) noexcept {
    const dtfmt::Pattern* f = no_zone ? r.ntz_pattern : r.stamp_pattern;
    bool zoned = false;   // a wall clock is not another zone's
    if (f != nullptr) return dtfmt::parse_instant(*f, p, n, r.zone, us, no_zone, &zoned) && !(no_zone && zoned);
    if ((no_zone || r.zone == tz::kUtc) && iso_stamp(p, n, us)) return true;
    if (!r.loose_dates && !(n >= 19 && p[4] == '-' && p[10] != '\0')) return false;
    return dtfmt::parse_timestamp_text(p, n, r.zone, us, no_zone, &zoned) && !(no_zone && zoned);
}

// A JSON integer counts seconds since an instant.
bool seconds(const char* p, uint32_t n, int64_t* us) noexcept {
    int64_t s;
    if (!parse_int(p, n, &s) || s > INT64_MAX / 1000000 || s < INT64_MIN / 1000000) return false;
    *us = s * 1000000;
    return true;
}

// ---- a column -------------------------------------------------------------

BOLT_FORCE_INLINE const char* bytes_of(const Cell& c, const Bytes& b) noexcept {
    return (c.flags & cell_flag::kScratch) != 0 ? b.scratch + c.off : b.text + c.off;
}

// Of typed text nothing is spelled NULL: null has its own kind.
BOLT_FORCE_INLINE bool reads_null(const Cell& c, const char* p, const Rules& r) noexcept {
    if (c.kind != CellKind::Text) return c.kind == CellKind::Null;
    return c.len == r.null_text.len && !r.typed_text && (c.len == 0 || std::memcmp(p, r.null_text.ptr, c.len) == 0);
}

BOLT_FORCE_INLINE bool says_nothing(const Cell& c, const Rules& r) noexcept { return r.empty_null && c.len == 0 && c.kind == CellKind::Text; }

template <class T, class Fn>
uint32_t each(const Cell* cells, uint32_t n, const Bytes& b, const Rules& r, T* BOLT_RESTRICT out, Got* BOLT_RESTRICT got, Fn&& fn) noexcept {
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Cell& c = cells[i];
        const char* p = bytes_of(c, b);
        T v{};
        Got g = Got::Null;
        if (!reads_null(c, p, r) && (std::is_same_v<T, StringView> || !says_nothing(c, r))) {
            g = fn(c.kind, p, c.len, &v) ? Got::Value : Got::Misfit;
            if (g == Got::Misfit) { v = T{}; ++bad; }
        }
        out[i] = v;
        got[i] = g;
    }
    return bad;
}

inline bool numeric(CellKind k, const Rules& r) noexcept { return k == CellKind::Int || k == CellKind::Float || (k == CellKind::Text && !r.typed_text); }

template <class T>
uint32_t ints(const Cell* cells, uint32_t n, const Bytes& b, const Rules& r, void* out, Got* got) noexcept {
    return each<T>(cells, n, b, r, static_cast<T*>(out), got, [&r](CellKind k, const char* p, uint32_t len, T* v) noexcept {
        int64_t x;
        if (k == CellKind::Float || !numeric(k, r) || !parse_int(p, len, &x) || x != static_cast<int64_t>(static_cast<T>(x))) return false;
        *v = static_cast<T>(x);
        return true;
    });
}

template <class T>
uint32_t floats(const Cell* cells, uint32_t n, const Bytes& b, const Rules& r, void* out, Got* got) noexcept {
    return each<T>(cells, n, b, r, static_cast<T*>(out), got, [&r](CellKind k, const char* p, uint32_t len, T* v) noexcept {
        double x;
        if (k == CellKind::Text && r.typed_text) {   // only the names of values a JSON number cannot be
            if (len == 0 || (p[0] >= '0' && p[0] <= '9') || p[0] == '.' || blank(p[0]) || !slow_double(p, len, r, &x) ||
                (x - x) == 0.0) return false;
        } else if (!numeric(k, r) || !parse_double(p, len, r, &x)) {
            return false;
        }
        *v = static_cast<T>(x);
        return true;
    });
}

BOLT_FORCE_INLINE bool view(const char* p, uint32_t len, const Bytes& b, StringView* v) noexcept {
    if (len <= 12) { *v = kernels::utf8::sv_make_inline(p, len); return true; }
    v->length = len;
    std::memcpy(v->prefix, p, 4);
    v->ref.buf_idx = 0;
    v->ref.offset = static_cast<uint32_t>(p - b.text);
    return true;
}

uint32_t strings(const Cell* cells, uint32_t n, const Bytes& b, const Rules& r, StringView* out, Got* got) noexcept {
    return each<StringView>(cells, n, b, r, out, got, [&b](CellKind, const char* p, uint32_t len, StringView* v) noexcept { return view(p, len, b, v); });
}

// Decodes to `out` when there is one, which may be p. False: it is no base64.
bool base64(const char* p, uint32_t n, char* out, uint32_t* len) noexcept {
    kernels::encx::B64Stream b;
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t three[3];
        const uint32_t k = b.put(static_cast<uint8_t>(p[i]), three);
        if (out != nullptr) std::memcpy(out + w, three, k);
        w += k;
    }
    *len = w;
    return b.whole();
}

// Rebuilt strings go back into the text, over the bytes they came from.
void settle(const Cell* cells, uint32_t n, const Bytes& b, StringView* out, const Got* got) noexcept {
    for (uint32_t i = 0; i < n; ++i) {
        const Cell& c = cells[i];
        if ((c.flags & cell_flag::kScratch) == 0 || got[i] != Got::Value || c.len <= 12) continue;
        std::memcpy(b.text + c.home, b.scratch + c.off, c.len);
        out[i].ref.offset = c.home;
    }
}

}  // namespace

bool can_convert(const Target& to) noexcept {
    switch (to.type) {
        case BoltType::Int8: case BoltType::Int16: case BoltType::Int32: case BoltType::Int64: case BoltType::Float32: case BoltType::Float64:
        case BoltType::Date32: case BoltType::Timestamp: case BoltType::TimestampNtz: case BoltType::Bool: case BoltType::Utf8: case BoltType::Binary:
            return true;
        case BoltType::Decimal64: return to.precision >= 1 && to.precision <= 18 && to.scale <= to.precision;
        case BoltType::Decimal128: return to.precision >= 1 && to.precision <= 38 && to.scale <= to.precision;
        default: return false;
    }
}

bool read_time(const void* rules, BoltType to, bool number, const char* p, uint32_t n, int64_t* v) noexcept {
    assert(rules != nullptr && v != nullptr);
    assert(to == BoltType::Date32 || to == BoltType::Timestamp || to == BoltType::TimestampNtz);
    const Rules& r = *static_cast<const Rules*>(rules);
    if (number) return to == BoltType::Timestamp && seconds(p, n, v);
    if (to != BoltType::Date32) return parse_stamp(p, n, r, to == BoltType::TimestampNtz, v);
    return parse_date(p, n, r, v) && *v >= INT32_MIN && *v <= INT32_MAX;
}

bool text_can_misfit(const Target& to, const Rules& r) noexcept { return to.nested != Nest::None || (to.type == BoltType::Binary && r.base64); }

uint32_t find_misfits(const Cell* cells, uint32_t n, const Bytes& bytes, const Target& to, const Rules& r, Got* got) noexcept {
    assert(cells != nullptr && got != nullptr);
    assert(text_can_misfit(to, r));
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Cell& c = cells[i];
        const char* p = bytes_of(c, bytes);
        uint32_t len;
        got[i] = Got::Null;
        if (reads_null(c, p, r) || says_nothing(c, r)) continue;
        const bool fits = to.nested != Nest::None ? c.kind == CellKind::Nested && p[0] == (to.nested == Nest::Object ? '{' : '[')
                                                  : c.kind == CellKind::Text && base64(p, c.len, nullptr, &len);
        got[i] = fits ? Got::Value : Got::Misfit;
        bad += fits ? 0u : 1u;
    }
    return bad;
}

uint32_t convert(const Cell* cells, uint32_t n, const Bytes& bytes, const Target& to, const Rules& r, void* out, Got* got) noexcept {
    assert(cells != nullptr && out != nullptr && got != nullptr);
    assert(can_convert(to));
    const auto boolean = [&r](CellKind k, const char* p, uint32_t len, auto* v) noexcept {
        bool b = k == CellKind::True;
        if (k != CellKind::True && k != CellKind::False && (k != CellKind::Text || r.typed_text || !parse_bool(p, len, &b))) return false;
        *v = b ? 1 : 0;
        return true;
    };
    const auto stamp = [&r, &to](CellKind k, const char* p, uint32_t len, int64_t* v) noexcept {
        if (k == CellKind::Text) return parse_stamp(p, len, r, to.type == BoltType::TimestampNtz, v);
        return k == CellKind::Int && to.type == BoltType::Timestamp && seconds(p, len, v);
    };
    switch (to.type) {
        case BoltType::Int8: return ints<int8_t>(cells, n, bytes, r, out, got);
        case BoltType::Int16: return ints<int16_t>(cells, n, bytes, r, out, got);
        case BoltType::Int32: return ints<int32_t>(cells, n, bytes, r, out, got);
        case BoltType::Int64:
            if (to.boolean) return each<int64_t>(cells, n, bytes, r, static_cast<int64_t*>(out), got, boolean);
            return ints<int64_t>(cells, n, bytes, r, out, got);
        case BoltType::Bool: return each<uint8_t>(cells, n, bytes, r, static_cast<uint8_t*>(out), got, boolean);
        case BoltType::Float32: return floats<float>(cells, n, bytes, r, out, got);
        case BoltType::Float64: return floats<double>(cells, n, bytes, r, out, got);
        case BoltType::Date32:
            return each<int32_t>(cells, n, bytes, r, static_cast<int32_t*>(out), got, [&r](CellKind k, const char* p, uint32_t len, int32_t* v) noexcept {
                int64_t d;
                if (k != CellKind::Text || !parse_date(p, len, r, &d) || d < INT32_MIN || d > INT32_MAX) return false;
                *v = static_cast<int32_t>(d);
                return true;
            });
        case BoltType::Timestamp: case BoltType::TimestampNtz: return each<int64_t>(cells, n, bytes, r, static_cast<int64_t*>(out), got, stamp);
        case BoltType::Decimal64:
            return each<int64_t>(cells, n, bytes, r, static_cast<int64_t*>(out), got, [&r, &to](CellKind k, const char* p, uint32_t len, int64_t* v) noexcept {
                if (k == CellKind::True || k == CellKind::False || k == CellKind::Nested) return false;
                if (fast_decimal(p, len, to, v)) return true;
                uint8_t wide[16];
                if (!slow_decimal(p, len, to, r.exact, wide)) return false;
                std::memcpy(v, wide, 8);   // 18 digits
                return true;
            });
        case BoltType::Decimal128:
            return each<Wide>(cells, n, bytes, r, static_cast<Wide*>(out), got, [&r, &to](CellKind k, const char* p, uint32_t len, Wide* v) noexcept {
                if (k == CellKind::True || k == CellKind::False || k == CellKind::Nested) return false;
                int64_t x;
                if (fast_decimal(p, len, to, &x)) { *v = Wide{static_cast<uint64_t>(x), x < 0 ? UINT64_MAX : 0u}; return true; }
                if (wide_decimal(p, len, to, v)) return true;
                uint8_t wide[16];
                if (!slow_decimal(p, len, to, r.exact, wide)) return false;
                std::memcpy(v, wide, 16);
                return true;
            });
        default: break;
    }
    auto* sv = static_cast<StringView*>(out);
    if (text_can_misfit(to, r)) {
        const uint32_t bad = find_misfits(cells, n, bytes, to, r, got);
        for (uint32_t i = 0; i < n; ++i) {
            const Cell& c = cells[i];
            const char* p = bytes_of(c, bytes);
            uint32_t len = c.len;
            sv[i] = StringView{};
            if (got[i] != Got::Value) continue;
            if (to.nested == Nest::None) {   // the bytes are fewer than the text's, and go over it
                char* home = bytes.text + ((c.flags & cell_flag::kScratch) != 0 ? c.home : c.off);
                (void)base64(p, c.len, home, &len);
                p = home;
            }
            (void)view(p, len, bytes, &sv[i]);
        }
        return bad;
    }
    const uint32_t bad = strings(cells, n, bytes, r, sv, got);
    settle(cells, n, bytes, sv, got);
    return bad;
}

// ---- inference ------------------------------------------------------------

namespace {

uint16_t look_at_date(const char* p, uint32_t n, const Guess& g) noexcept {
    const Rules& r = g.rules;
    int64_t t;
    if (r.date_pattern == nullptr && r.stamp_pattern == nullptr && n >= 10 && p[4] == '-') {   // the common dates first
        if (n == 10 && g.dates && iso_date(p, &t)) return looks::kDate;
        if (g.stamps && iso_stamp(p, n, &t)) return looks::kStamp;
    }
    if (g.dates && r.date_pattern != nullptr && std::memchr(p, ':', n) == nullptr && parse_date(p, n, r, &t)) return looks::kDate;
    if (g.stamps && (r.stamp_pattern != nullptr || g.loose) && parse_stamp(p, n, r, false, &t)) return looks::kStamp;
    return looks::kText;
}

uint16_t look_at_text(const char* p, uint32_t n, const Guess& g, Profile* prof) noexcept {
    bool b;
    if (parse_bool(p, n, &b)) return looks::kBool;
    int64_t v;
    const char c0 = p[0];
    const uint32_t sign = c0 == '-' || c0 == '+' ? 1u : 0u;
    uint32_t i = sign;
    while (i < n && p[i] >= '0' && p[i] <= '9') ++i;
    const uint32_t whole = i - sign;
    if (i == n && whole > 0) {
        if (whole > prof->int_digits) prof->int_digits = static_cast<uint16_t>(whole > UINT16_MAX ? UINT16_MAX : whole);
        if (!parse_int(p, n, &v)) return looks::kBig;
        return v >= INT32_MIN && v <= INT32_MAX ? looks::kInt32 : looks::kInt64;
    }
    if (i < n && p[i] == '.') {
        uint32_t j = i + 1;
        while (j < n && p[j] >= '0' && p[j] <= '9') ++j;
        const uint32_t frac = j - i - 1u;
        if (j == n && whole > 0 && frac == 0 && g.tight) {   // "1."
            if (whole > prof->int_digits) prof->int_digits = static_cast<uint16_t>(whole > UINT16_MAX ? UINT16_MAX : whole);
            return looks::kBig;
        }
        if (j == n && whole > 0 && frac > 0) {
            if (whole > prof->int_digits) prof->int_digits = static_cast<uint16_t>(whole > UINT16_MAX ? UINT16_MAX : whole);
            if (frac > prof->scale) prof->scale = static_cast<uint16_t>(frac > UINT16_MAX ? UINT16_MAX : frac);
            return looks::kFraction;
        }
    }
    if (g.loose && static_cast<uint8_t>(c0) >= 0x80 && parse_int(p, n, &v)) return v >= INT32_MIN && v <= INT32_MAX ? looks::kInt32 : looks::kInt64;
    const bool number_like = whole > 0 || (i < n && p[i] == '.') || c0 == 'N' || c0 == 'I' || c0 == '-' || c0 == '+' || (g.loose && blank(c0)) ||
                             (n == g.rules.nan.len) || (n == g.rules.pos_inf.len) || (n == g.rules.neg_inf.len);
    if (whole == 4 && i < n && p[i] == '-') {
        const uint16_t d = look_at_date(p, n, g);
        if (d != looks::kText) return d;
    }
    double d;
    if (number_like && slow_double(p, n, g.rules, &d)) {
        const char last = p[n - 1];
        const bool plain = !blank(c0) && !blank(last) && ((last >= '0' && last <= '9') || last == '.' || last == 'N' || last == 'y' || last == 'f');
        if (g.loose || (plain && !(last == 'f' && whole > 0))) return looks::kFloat;
    }
    return look_at_date(p, n, g);
}

uint16_t look_at(const Cell& c, const char* p, const Guess& g, Profile* prof) noexcept {
    if (c.kind == CellKind::Nested) return p[0] == '{' ? looks::kObject : looks::kArray;
    if (c.len == 0 || (g.as_text && c.kind != CellKind::Text)) return looks::kText;
    if (c.kind == CellKind::True || c.kind == CellKind::False) return looks::kBool;
    return c.kind == CellKind::Text && g.rules.typed_text ? look_at_date(p, c.len, g) : look_at_text(p, c.len, g, prof);
}

}  // namespace

void classify(const Cell* cells, uint32_t n, const Bytes& bytes, const Guess& g, Profile* prof) noexcept {
    assert(cells != nullptr && prof != nullptr);
    uint16_t seen = prof->seen;
    for (uint32_t i = 0; i < n && (seen & looks::kText) == 0; ++i) {   // text stays text
        const Cell& c = cells[i];
        const char* p = bytes_of(c, bytes);
        if (!reads_null(c, p, g.rules) && !says_nothing(c, g.rules)) seen = static_cast<uint16_t>(seen | look_at(c, p, g, prof));
    }
    prof->seen = seen;
}

Target resolve(const Profile& p, const Guess& g) noexcept {
    using namespace looks;
    Target t{};
    if (p.seen == 0 || (p.seen & kText) != 0) return t;
    if (p.seen == kBool) { t.type = g.narrow_bool ? BoltType::Bool : BoltType::Int64; t.boolean = !g.narrow_bool; return t; }
    if (p.seen == kObject || p.seen == kArray) { t.nested = p.seen == kObject ? Nest::Object : Nest::Array; return t; }
    if ((p.seen & ~kNumber) == 0) {
        const bool fraction = (p.seen & kFraction) != 0;
        const uint32_t digits = p.int_digits + static_cast<uint32_t>(fraction ? p.scale : 0u);
        if ((p.seen & kFloat) != 0 || (fraction && !g.fraction_decimal) || (((p.seen & kBig) != 0 || fraction) && digits > 38)) {
            t.type = BoltType::Float64;
        } else if (fraction || (p.seen & kBig) != 0) {
            t.type = digits <= 18 && !g.tight ? BoltType::Decimal64 : BoltType::Decimal128;
            t.precision = static_cast<uint8_t>(g.tight ? (digits != 0 ? digits : 1u) : digits <= 18 ? 18u : 38u);
            t.scale = static_cast<uint8_t>(fraction ? p.scale : 0u);
        } else {
            t.type = g.small_ints && (p.seen & kInt64) == 0 ? BoltType::Int32 : BoltType::Int64;
        }
        return t;
    }
    if ((p.seen & ~(kDate | kStamp)) == 0) t.type = p.seen == kDate ? BoltType::Date32 : BoltType::Timestamp;
    return t;
}

}  // namespace textval
}  // namespace ingest
}  // namespace bolt
