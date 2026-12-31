// bolt_nested_text.h: a nested value as text, the way a cast to STRING prints it: `[1, null, 3]`, `{k -> 7}`, `{1, x}`.
// Every value inside prints as its own cast does: text and bytes as they are, times in the caller's zone.
#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/datetime/bolt_datetime_fmt.h"
#include "bolt/kernels/bolt_json_spark_nested.h"

namespace bolt::kernels::jsonspark {

namespace totext {

inline int leaf(const Tree& c, uint32_t ni, const nrv::LeafView& lv, bool plain, Out* o) noexcept {
    const nrv::TypeNode& nd = c.t.nodes[ni];
    char b[80];
    switch (nd.type) {
        case BoltType::Utf8: case BoltType::Binary: o->put(reinterpret_cast<const char*>(lv.bytes), lv.len); return 1;
        case BoltType::Float64: { double d; std::memcpy(&d, lv.bytes, 8); tojd::put_double(o, d, true); return 1; }
        case BoltType::Float32: {
            float f;
            std::memcpy(&f, lv.bytes, 4);
            if (f != f || std::isinf(f)) tojd::put_double(o, static_cast<double>(f), true);
            else o->put(b, java_float_chars(b, sizeof b, f));
            return 1;
        }
        case BoltType::Decimal128: {
            bool neg = false;
            const u128::U128 mag = u128::from_le_signed(lv.bytes, 16, &neg);
            o->put(b, java_decimal_chars(b, sizeof b, neg, mag, nd.scale, plain));
            return 1;
        }
        case BoltType::Date32: { int32_t d; std::memcpy(&d, lv.bytes, 4); (void)tojd::put_date(o, d); return 1; }
        case BoltType::Timestamp: case BoltType::TimestampNtz: {
            int64_t us;
            std::memcpy(&us, lv.bytes, 8);
            if (nd.type == BoltType::Timestamp) us = bolt::tz::utc_micros_to_local(c.tz, us);
            const uint32_t n = bolt::dtfmt::format_timestamp_default(us, b, sizeof b);
            if (n == 0) return -2;
            o->put(b, n);
            return 1;
        }
        default: return tojd::put_leaf(c, ni, lv, o);
    }
}

inline int value(const Tree& c, uint32_t ni, nrv::Span v, bool plain, Out* o, uint32_t depth) noexcept;

// A list's elements, or a map's entries.
inline int items(const Tree& c, uint32_t ni, nrv::Span v, bool plain, Out* o, uint32_t depth) noexcept {
    assert(o != nullptr && ni < c.t.n);
    const bool map = c.t.nodes[ni].type == BoltType::Map;
    nrv::ListCursor cur{};
    if (nrv::list_open(c.t, ni, v, &cur) != 1) return -2;
    const uint32_t en = c.t.nodes[ni].first_child;
    o->put(map ? '{' : '[');
    nrv::Span e{};
    for (bool first = true; nrv::list_next(&cur, &e); first = false) {
        if (!first) o->put(", ", 2);
        int r = 1;
        if (map) {
            nrv::Span ks{}, vs{};
            if (nrv::struct_field(c.t, en, e, 0, &ks) != 1 || nrv::struct_field(c.t, en, e, 1, &vs) != 1) return -2;
            const uint32_t kn = c.t.nodes[en].first_child;
            r = value(c, kn, ks, plain, o, depth + 1);
            o->put(" -> ", 4);
            if (r == 1) r = value(c, kn + 1u, vs, plain, o, depth + 1);
        } else {
            r = value(c, en, e, plain, o, depth + 1);
        }
        if (r != 1) return r;
    }
    o->put(map ? '}' : ']');
    return 1;
}

inline int value(const Tree& c, uint32_t ni, nrv::Span v, bool plain, Out* o, uint32_t depth) noexcept {
    assert(o != nullptr && ni < c.t.n);
    if (depth > nrv::kMaxDepth + 1u) return -2;
    const nrv::TypeNode& nd = c.t.nodes[ni];
    if (tojd::is_null(nd, v)) { o->put("null", 4); return 1; }
    if (nd.type == BoltType::Struct && nd.logical == BoltLogical::Variant) return tojd::put_variant(c, ni, v, o);
    if (nd.type == BoltType::List || nd.type == BoltType::Map) return items(c, ni, v, plain, o, depth);
    if (nd.type == BoltType::Struct) {
        o->put('{');
        for (uint32_t k = 0; k < nd.n_children; ++k) {
            nrv::Span fs{};
            if (nrv::struct_field(c.t, ni, v, k, &fs) != 1) return -2;
            if (k != 0) o->put(", ", 2);
            const int r = value(c, nd.first_child + k, fs, plain, o, depth + 1);
            if (r != 1) return r;
        }
        o->put('}');
        return 1;
    }
    nrv::LeafView lv{};
    return nrv::leaf_view(c.t, ni, v, &lv) ? leaf(c, ni, lv, plain, o) : -2;
}

}  // namespace totext

// The text of value `v` of node `root`; `plain`: a small DECIMAL prints all its zeros, not an exponent.
// 1 ok, 0 the value is NULL, -1 output budget, -2 a value this kernel does not print.
inline int nested_text(const Tree& c, uint32_t root, nrv::Span v, bool plain, Out* o) noexcept {
    assert(o != nullptr && root < c.t.n);
    if (tojd::is_null(c.t.nodes[root], v)) return 0;
    const int r = totext::value(c, root, v, plain, o, 0);
    return o->over ? -1 : r;
}

}  // namespace bolt::kernels::jsonspark
