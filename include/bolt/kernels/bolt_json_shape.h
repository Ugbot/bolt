#pragma once
// ---------------------------------------------------------------------------
// The one type a column of JSON values has, from its values one at a time: numbers widen, structs take every field met, values with
// nothing in common are strings. The answer does not depend on the order of the values.
//
// The type lives in one of two pools; a value is read into the same pool behind it, and when it changes the type, the new one moves to
// the other pool. So a column of any length needs room for its type and its largest value. No allocation, no exceptions.
// ---------------------------------------------------------------------------
#include <cassert>
#include <cstdint>
#include <cstring>

#include "bolt/kernels/bolt_json_spark_nested.h"

namespace bolt {
namespace kernels {
namespace jsonspark {

struct Shape {
    InferPool* now;       // both with their arrays, caps and rules set, and the same rules
    InferPool* spare;
    ParseRules parse{};
    uint32_t   root = 0;
};

namespace shaped {

inline void clear(InferPool* p) noexcept {
    assert(p->cap_types > 0 && p->cap_fields > 0);
    p->ntypes = p->nfields = 1;
    p->nchars = 0;
    p->over = false;
    p->types[0] = IType{IK::Null, 0, 0, 0, 0};
}

inline bool same(const InferPool& p, uint32_t a, uint32_t b, uint32_t depth) noexcept {
    const IType &x = p.types[a], &y = p.types[b];
    if (a == b) return true;
    if (depth > kMaxNesting + 2u || x.kind != y.kind || x.prec != y.prec || x.scale != y.scale) return false;
    if (x.kind == IK::Array) return same(p, x.first, y.first, depth + 1);
    if (x.kind != IK::Struct) return true;
    uint32_t f = x.first, g = y.first;
    for (; f != 0 && g != 0; f = p.fields[f].next, g = p.fields[g].next) {
        const IField &u = p.fields[f], &v = p.fields[g];
        if (u.name_len != v.name_len || (u.name_len != 0 && std::memcmp(u.name, v.name, u.name_len) != 0) || !same(p, u.type, v.type, depth + 1)) return false;
    }
    return f == g;
}

inline uint32_t copy(const InferPool& from, uint32_t t, InferPool* to, uint32_t depth) noexcept {
    if (t == 0 || to->over) return 0;
    if (depth > kMaxNesting + 2u) { to->over = true; return 0; }
    const IType& x = from.types[t];
    uint32_t first = 0;
    if (x.kind == IK::Array) first = copy(from, x.first, to, depth + 1);
    uint32_t tail = 0;
    for (uint32_t f = x.kind == IK::Struct ? x.first : 0u; f != 0 && !to->over; f = from.fields[f].next) {
        const IField& u = from.fields[f];
        if (u.name_len > to->cap_chars - to->nchars) { to->over = true; return 0; }
        uint8_t* name = to->chars + to->nchars;
        if (u.name_len != 0) std::memcpy(name, u.name, u.name_len);
        to->nchars += u.name_len;
        const uint32_t type = copy(from, u.type, to, depth + 1);
        const uint32_t at = inferd::mkfield(to, name, u.name_len, type);
        if (at == 0) return 0;
        if (tail == 0) first = at; else to->fields[tail].next = at;
        tail = at;
    }
    return inferd::mk(to, x.kind, x.prec, x.scale, first);
}

}  // namespace shaped

inline void shape_begin(Shape* s) noexcept {
    assert(s != nullptr && s->now != nullptr && s->spare != nullptr && s->now != s->spare);
    shaped::clear(s->now);
    s->root = 0;
}

// False: a pool is too small. Text that is no JSON says nothing about the type.
inline bool shape_add(Shape* s, const uint8_t* json, uint32_t len) noexcept {
    assert(s != nullptr && s->now->ntypes > 0);
    InferPool* p = s->now;
    const uint32_t types = p->ntypes, fields = p->nfields, chars = p->nchars;
    Parser ps;
    parser_init(&ps, json, len, s->parse.ctrl_ok, s->parse.nan_ok);
    ps.allow = s->parse.allow;
    const Tok t = next(&ps);
    uint32_t type = 0;
    if (t != Tok::Error && t != Tok::None) type = inferd::infer(&ps, p, 0);
    if (p->over) return false;
    if (type == ~0u) type = 0;
    const uint32_t both = type == 0 ? s->root : inferd::compat(p, s->root, type, 0);
    if (p->over) return false;
    if (shaped::same(*p, both, s->root, 0)) {
        p->ntypes = types;
        p->nfields = fields;
        p->nchars = chars;
        return true;
    }
    shaped::clear(s->spare);
    s->root = shaped::copy(*p, both, s->spare, 0);
    s->now = s->spare;
    s->spare = p;
    return !s->now->over;
}

// The type as DDL; nothing when no value has a field. False: `o` is full.
inline bool shape_ddl(const Shape& s, Out* o) noexcept {
    assert(o != nullptr);
    if (!inferd::vanishes(s.now, s.root, 0)) inferd::render(s.now, s.root, o, 0);
    return !o->over;
}

}  // namespace jsonspark
}  // namespace kernels
}  // namespace bolt
