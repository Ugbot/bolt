// bolt_torch_pickle.cpp — the restricted pickle reader of
// bolt/io/bolt_torch_zip.h (MAXX-102). Read that header for the rules.

#include "bolt/io/bolt_torch_zip.h"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>

#include "bolt/bolt_port.h"

namespace bolt {
namespace io {

namespace {

enum class GlobalClass : uint8_t { OrderedDict, RebuildTensor, Storage, Fraction, Opaque };

struct GlobalRule {
    const char* name;  // "module name"
    GlobalClass cls;
    TorchDType dtype;  // Storage only
};

// The whole allowlist. Adding a name here never runs code: it only decides
// which inert node a REDUCE makes.
constexpr GlobalRule kGlobals[] = {
    {"collections OrderedDict", GlobalClass::OrderedDict, TorchDType::F32},
    {"torch._utils _rebuild_tensor_v2", GlobalClass::RebuildTensor, TorchDType::F32},
    {"torch HalfStorage", GlobalClass::Storage, TorchDType::F16},
    {"torch FloatStorage", GlobalClass::Storage, TorchDType::F32},
    {"torch BFloat16Storage", GlobalClass::Storage, TorchDType::BF16},
    {"torch DoubleStorage", GlobalClass::Storage, TorchDType::F64},
    {"torch LongStorage", GlobalClass::Storage, TorchDType::I64},
    {"torch IntStorage", GlobalClass::Storage, TorchDType::I32},
    {"torch ShortStorage", GlobalClass::Storage, TorchDType::I16},
    {"torch CharStorage", GlobalClass::Storage, TorchDType::I8},
    {"torch ByteStorage", GlobalClass::Storage, TorchDType::U8},
    {"torch BoolStorage", GlobalClass::Storage, TorchDType::Bool},
    {"fractions Fraction", GlobalClass::Fraction, TorchDType::F32},
    {"demucs.htdemucs HTDemucs", GlobalClass::Opaque, TorchDType::F32},
    {"demucs.hdemucs HDemucs", GlobalClass::Opaque, TorchDType::F32},
    {"demucs.demucs Demucs", GlobalClass::Opaque, TorchDType::F32},
    // The training log of the published checkpoints holds numpy scalars.
    {"numpy.core.multiarray scalar", GlobalClass::Opaque, TorchDType::F32},
    {"numpy dtype", GlobalClass::Opaque, TorchDType::F32},
    {"_codecs encode", GlobalClass::Opaque, TorchDType::F32},
};
constexpr uint32_t kGlobalCount = sizeof(kGlobals) / sizeof(kGlobals[0]);

struct Vm {
    PickleDoc doc;
    TorchError* err;
    uint64_t pc;
    uint64_t op_at;
    uint32_t* stack;
    uint32_t* memo;
    uint32_t node_cap, cell_cap, tensor_cap, stack_cap, memo_cap;
    uint32_t sp;
    uint32_t mark_count;
    uint32_t marks[kPickleMaxMarks];
};

bool fail(Vm* vm, const char* why) noexcept {
    return torch_fail(vm->err, TorchStatus::BadPickle, vm->op_at, "%s", why);
}

uint32_t floor_of(const Vm* vm) noexcept { return vm->mark_count > 0u ? vm->marks[vm->mark_count - 1u] : 0u; }

bool take(Vm* vm, uint64_t n, const uint8_t** out) noexcept {
    if (n > vm->doc.size - vm->pc) return fail(vm, "pickle is truncated");
    *out = vm->doc.bytes + vm->pc;
    vm->pc += n;
    return true;
}

uint64_t load_le(const uint8_t* p, uint32_t n) noexcept {
    uint64_t v = 0;
    for (uint32_t i = 0; i < n; ++i) v |= static_cast<uint64_t>(p[i]) << (8u * i);
    return v;
}

// ---- nodes and stack -------------------------------------------------------

bool new_node(Vm* vm, PickleKind kind, uint32_t* out) noexcept {
    // One opcode makes at most one node, and node_cap >= the byte count.
    if (vm->doc.node_count >= vm->node_cap) return fail(vm, "too many values");
    *out = vm->doc.node_count++;
    PickleNode& n = vm->doc.nodes[*out];
    n = PickleNode{};
    n.kind = kind;
    n.a = n.b = 0u;
    n.tail = kPickleNil;
    n.i = 0;
    n.den = 0;
    return true;
}

bool push(Vm* vm, uint32_t node) noexcept {
    if (vm->sp >= vm->stack_cap) return torch_fail(vm->err, TorchStatus::TooLarge, vm->op_at, "pickle stack is over its cap");
    vm->stack[vm->sp++] = node;
    return true;
}

bool push_new(Vm* vm, PickleKind kind, int64_t i = 0) noexcept {
    uint32_t n = 0;
    if (!new_node(vm, kind, &n)) return false;
    vm->doc.nodes[n].i = i;
    return push(vm, n);
}

bool pop(Vm* vm, uint32_t* out) noexcept {
    if (vm->sp <= floor_of(vm)) return fail(vm, "stack underflow");
    *out = vm->stack[--vm->sp];
    return true;
}

bool append_cell(Vm* vm, uint32_t container, uint32_t node) noexcept {
    // Every cell consumes a stack slot some opcode pushed.
    if (vm->doc.cell_count >= vm->cell_cap) return fail(vm, "too many items");
    const uint32_t c = vm->doc.cell_count++;
    vm->doc.cells[c] = PickleCell{node, kPickleNil};
    PickleNode& n = vm->doc.nodes[container];
    if (n.tail == kPickleNil) n.a = c;
    else vm->doc.cells[n.tail].next = c;
    n.tail = c;
    n.b++;
    return true;
}

// Moves stack[from, sp) into a container and drops them.
bool gather(Vm* vm, uint32_t container, uint32_t from) noexcept {
    assert(from <= vm->sp);
    for (uint32_t i = from; i < vm->sp; ++i) {
        if (!append_cell(vm, container, vm->stack[i])) return false;
    }
    vm->sp = from;
    return true;
}

bool pop_mark(Vm* vm, uint32_t* from) noexcept {
    if (vm->mark_count == 0u) return fail(vm, "no mark on the stack");
    *from = vm->marks[--vm->mark_count];
    assert(*from <= vm->sp);
    return true;
}

bool make_tuple(Vm* vm, uint32_t items) noexcept {
    if (vm->sp - floor_of(vm) < items) return fail(vm, "stack underflow");
    uint32_t t = 0;
    return new_node(vm, PickleKind::Tuple, &t) && gather(vm, t, vm->sp - items) && push(vm, t);
}

// Items of the tuple `node` into out[0, n); false when it is not a tuple of n.
bool tuple_items(const Vm* vm, uint32_t node, uint32_t* out, uint32_t n) noexcept {
    const PickleNode& t = vm->doc.nodes[node];
    if (t.kind != PickleKind::Tuple || t.b != n) return false;
    uint32_t c = t.a;
    for (uint32_t i = 0; i < n; ++i) {
        assert(c != kPickleNil);
        out[i] = vm->doc.cells[c].node;
        c = vm->doc.cells[c].next;
    }
    return true;
}

// ---- opcodes ---------------------------------------------------------------

bool op_global(Vm* vm) noexcept {
    char name[2u * kPickleMaxGlobalBytes + 2u];
    uint32_t n = 0;
    for (uint32_t part = 0; part < 2u; ++part) {
        const uint32_t limit = n + kPickleMaxGlobalBytes;
        const uint8_t* c = nullptr;
        for (;;) {  // bounded by `limit`
            if (!take(vm, 1, &c)) return false;
            if (*c == '\n') break;
            if (*c <= 0x20 || *c > 0x7E || n >= limit) {
                return torch_fail(vm->err, TorchStatus::ForbiddenGlobal, vm->op_at, "global name is not a plain identifier");
            }
            name[n++] = static_cast<char>(*c);
        }
        name[n++] = part == 0u ? ' ' : '\0';
    }
    for (uint32_t g = 0; g < kGlobalCount; ++g) {
        if (std::strcmp(kGlobals[g].name, name) != 0) continue;
        uint32_t node = 0;
        if (!new_node(vm, PickleKind::Global, &node)) return false;
        vm->doc.nodes[node].a = g;
        vm->doc.nodes[node].sub = static_cast<uint8_t>(kGlobals[g].cls);
        return push(vm, node);
    }
    return torch_fail(vm->err, TorchStatus::ForbiddenGlobal, vm->op_at, "global is not on the allowlist: %.200s", name);
}

bool op_unicode(Vm* vm) noexcept {
    const uint8_t* p = nullptr;
    if (!take(vm, 4, &p)) return false;
    const uint32_t len = static_cast<uint32_t>(load_le(p, 4));
    if (!take(vm, len, &p)) return false;
    uint32_t node = 0;
    if (!new_node(vm, PickleKind::Str, &node)) return false;
    vm->doc.nodes[node].a = static_cast<uint32_t>(p - vm->doc.bytes);
    vm->doc.nodes[node].b = len;
    return push(vm, node);
}

bool op_float(Vm* vm) noexcept {
    const uint8_t* p = nullptr;
    if (!take(vm, 8, &p)) return false;
    uint64_t be = 0;
    for (uint32_t i = 0; i < 8u; ++i) be = be << 8 | p[i];
    uint32_t node = 0;
    if (!new_node(vm, PickleKind::Float, &node)) return false;
    vm->doc.nodes[node].f = std::bit_cast<double>(be);
    return push(vm, node);
}

bool op_int(Vm* vm, uint32_t bytes) noexcept {
    const uint8_t* p = nullptr;
    if (!take(vm, bytes, &p)) return false;
    const uint32_t v = static_cast<uint32_t>(load_le(p, bytes));
    // BININT is signed, BININT1 / BININT2 are not.
    return push_new(vm, PickleKind::Int, bytes == 4u ? int64_t{static_cast<int32_t>(v)} : int64_t{v});
}

bool op_put(Vm* vm, uint32_t bytes) noexcept {
    const uint8_t* p = nullptr;
    if (!take(vm, bytes, &p)) return false;
    const uint64_t id = load_le(p, bytes);
    if (vm->sp <= floor_of(vm)) return fail(vm, "memo of an empty stack");
    if (id >= vm->memo_cap) return torch_fail(vm->err, TorchStatus::TooLarge, vm->op_at, "memo index is over its cap");
    if (vm->memo[id] != kPickleNil) return fail(vm, "memo index is written twice");
    vm->memo[id] = vm->stack[vm->sp - 1u];
    return true;
}

bool op_get(Vm* vm, uint32_t bytes) noexcept {
    const uint8_t* p = nullptr;
    if (!take(vm, bytes, &p)) return false;
    const uint64_t id = load_le(p, bytes);
    if (id >= vm->memo_cap || vm->memo[id] == kPickleNil) return fail(vm, "memo index was never written");
    return push(vm, vm->memo[id]);
}

// APPEND(S) / SETITEM(S): stack[from, sp) goes into the container below it.
bool op_extend(Vm* vm, PickleKind kind, uint32_t from) noexcept {
    if (from <= floor_of(vm)) return fail(vm, "no container to add to");
    const uint32_t items = vm->sp - from;
    const uint32_t container = vm->stack[from - 1u];
    if (vm->doc.nodes[container].kind != kind || (kind == PickleKind::Dict && items % 2u != 0u)) {
        return fail(vm, "items added to the wrong kind of value");
    }
    return gather(vm, container, from);
}

// ('storage', <StorageClass>, key, location, elements)
bool op_persid(Vm* vm) noexcept {
    uint32_t id = 0, it[5];
    if (!pop(vm, &id)) return false;
    if (!tuple_items(vm, id, it, 5)) return fail(vm, "persistent id is not a storage tuple");
    const PickleNode* n = vm->doc.nodes;
    const bool ok = pickle_str_equals(vm->doc, it[0], "storage") && n[it[1]].kind == PickleKind::Global &&
                    n[it[1]].sub == static_cast<uint8_t>(GlobalClass::Storage) && n[it[2]].kind == PickleKind::Str &&
                    n[it[3]].kind == PickleKind::Str && n[it[4]].kind == PickleKind::Int && n[it[4]].i >= 0;
    if (!ok) return fail(vm, "persistent id is not a storage tuple");
    uint32_t node = 0;
    if (!new_node(vm, PickleKind::Storage, &node)) return false;
    vm->doc.nodes[node].sub = static_cast<uint8_t>(kGlobals[n[it[1]].a].dtype);
    vm->doc.nodes[node].a = it[2];
    vm->doc.nodes[node].i = n[it[4]].i;
    return push(vm, node);
}

// ---- REDUCE ----------------------------------------------------------------

// "a/b" or "a" in decimal, as Fraction writes itself.
bool parse_fraction(const uint8_t* s, uint32_t n, int64_t* num, int64_t* den) noexcept {
    uint32_t i = 0;
    const bool neg = n > 0u && s[0] == '-';
    if (neg) ++i;
    int64_t v[2] = {0, 1};
    for (uint32_t part = 0; part < 2u; ++part) {
        const uint32_t start = i;
        v[part] = 0;
        for (; i < n && s[i] >= '0' && s[i] <= '9'; ++i) {
            if (i - start >= 18u) return false;
            v[part] = v[part] * 10 + (s[i] - '0');
        }
        if (i == start) return false;
        if (i == n) {
            if (part == 0u) v[1] = 1;
            break;
        }
        if (part == 1u || s[i] != '/') return false;
        ++i;
    }
    *num = neg ? -v[0] : v[0];
    *den = v[1];
    return i == n && *den > 0;
}

bool reduce_fraction(Vm* vm, uint32_t args) noexcept {
    uint32_t it[2];
    int64_t num = 0, den = 0;
    const PickleNode* n = vm->doc.nodes;
    if (tuple_items(vm, args, it, 1) && n[it[0]].kind == PickleKind::Str) {
        if (!parse_fraction(vm->doc.bytes + n[it[0]].a, n[it[0]].b, &num, &den)) return fail(vm, "bad Fraction text");
    } else if (tuple_items(vm, args, it, 2) && n[it[0]].kind == PickleKind::Int && n[it[1]].kind == PickleKind::Int) {
        num = n[it[0]].i;
        den = n[it[1]].i;
    }
    if (den <= 0) return fail(vm, "bad Fraction arguments");
    uint32_t node = 0;
    if (!new_node(vm, PickleKind::Fraction, &node)) return false;
    vm->doc.nodes[node].i = num;
    vm->doc.nodes[node].den = den;
    return push(vm, node);
}

// Non-negative ints of a tuple of at most kWeightsMaxRank; *rank its length.
bool int_tuple(const Vm* vm, uint32_t node, uint64_t* out, uint32_t* rank) noexcept {
    const PickleNode& t = vm->doc.nodes[node];
    uint32_t it[kWeightsMaxRank];
    if (t.kind != PickleKind::Tuple || t.b > kWeightsMaxRank || !tuple_items(vm, node, it, t.b)) return false;
    *rank = t.b;
    for (uint32_t d = 0; d < t.b; ++d) {
        const PickleNode& v = vm->doc.nodes[it[d]];
        if (v.kind != PickleKind::Int || v.i < 0) return false;
        out[d] = static_cast<uint64_t>(v.i);
    }
    return true;
}

// Every element the view can reach lies inside the storage. Dims, strides
// and the element count come from 32-bit ints, so 64-bit sums and products
// of two of them cannot overflow; each partial result is capped.
bool view_in_storage(TorchTensor* t) noexcept {
    uint64_t last = t->offset;
    t->elems = 1;
    for (uint32_t d = 0; d < t->rank; ++d) {
        if (t->dims[d] != 0u && t->elems > t->storage_elems / t->dims[d]) return false;
        t->elems *= t->dims[d];
        if (t->dims[d] > 1u) last += (t->dims[d] - 1u) * t->strides[d];
        if (last > t->storage_elems) return false;
    }
    if (t->elems == 0u) return t->offset <= t->storage_elems;
    return last < t->storage_elems;
}

// (storage, offset, size, stride, requires_grad, OrderedDict())
bool reduce_tensor(Vm* vm, uint32_t args) noexcept {
    uint32_t it[6];
    if (!tuple_items(vm, args, it, 6)) return fail(vm, "_rebuild_tensor_v2 needs six arguments");
    const PickleNode* n = vm->doc.nodes;
    if (n[it[0]].kind != PickleKind::Storage || n[it[1]].kind != PickleKind::Int || n[it[1]].i < 0 ||
        n[it[4]].kind != PickleKind::Bool || n[it[5]].kind != PickleKind::Dict) {
        return fail(vm, "_rebuild_tensor_v2 arguments have the wrong types");
    }
    TorchTensor t{};
    uint32_t stride_rank = 0;
    for (uint32_t d = 0; d < kWeightsMaxRank; ++d) t.dims[d] = 1u;
    if (!int_tuple(vm, it[2], t.dims, &t.rank) || !int_tuple(vm, it[3], t.strides, &stride_rank) || t.rank != stride_rank) {
        return fail(vm, "bad tensor size or stride (rank over 4, or not non-negative ints)");
    }
    t.dtype = static_cast<TorchDType>(n[it[0]].sub);
    t.key_node = n[it[0]].a;
    t.storage_elems = static_cast<uint64_t>(n[it[0]].i);
    t.offset = static_cast<uint64_t>(n[it[1]].i);
    if (!view_in_storage(&t)) return fail(vm, "tensor reaches outside its storage");
    if (vm->doc.tensor_count >= vm->tensor_cap) {
        return torch_fail(vm->err, TorchStatus::TooLarge, vm->op_at, "too many tensors");
    }
    uint32_t node = 0;
    if (!new_node(vm, PickleKind::Tensor, &node)) return false;
    vm->doc.nodes[node].a = vm->doc.tensor_count;
    vm->doc.tensors[vm->doc.tensor_count++] = t;
    return push(vm, node);
}

bool op_reduce(Vm* vm) noexcept {
    uint32_t args = 0, fn = 0;
    if (!pop(vm, &args) || !pop(vm, &fn)) return false;
    const PickleNode& f = vm->doc.nodes[fn];
    if (f.kind != PickleKind::Global || vm->doc.nodes[args].kind != PickleKind::Tuple) {
        return fail(vm, "REDUCE needs an allowed global and a tuple");
    }
    switch (static_cast<GlobalClass>(f.sub)) {
        case GlobalClass::OrderedDict:
            if (vm->doc.nodes[args].b != 0u) return fail(vm, "OrderedDict with arguments");
            return push_new(vm, PickleKind::Dict);
        case GlobalClass::RebuildTensor: return reduce_tensor(vm, args);
        case GlobalClass::Fraction: return reduce_fraction(vm, args);
        case GlobalClass::Opaque: return push_new(vm, PickleKind::Opaque);
        case GlobalClass::Storage: return fail(vm, "storage classes are not callable here");
    }
    return fail(vm, "unknown global class");
}

// Object state. An opaque value ignores it; a state dict's OrderedDict
// carries a `_metadata` attribute that holds nothing we read.
bool op_build(Vm* vm) noexcept {
    uint32_t state = 0;
    if (!pop(vm, &state)) return false;
    if (vm->sp <= floor_of(vm)) return fail(vm, "stack underflow");
    const PickleKind target = vm->doc.nodes[vm->stack[vm->sp - 1u]].kind;
    const bool dict = target == PickleKind::Dict && vm->doc.nodes[state].kind == PickleKind::Dict;
    if (target != PickleKind::Opaque && !dict) return fail(vm, "BUILD on a value that takes no state");
    return true;
}

bool op_stop(Vm* vm) noexcept {
    if (vm->mark_count != 0u || vm->sp != 1u) return fail(vm, "STOP without exactly one value");
    if (vm->pc != vm->doc.size) return fail(vm, "bytes after STOP");
    vm->doc.root = vm->stack[0];
    return true;
}

bool op_marked(Vm* vm, uint8_t op) noexcept {
    uint32_t from = 0;
    if (!pop_mark(vm, &from)) return false;
    if (op == 't') return make_tuple(vm, vm->sp - from);
    return op_extend(vm, op == 'e' ? PickleKind::List : PickleKind::Dict, from);
}

bool op_mark(Vm* vm) noexcept {
    if (vm->mark_count >= kPickleMaxMarks) return torch_fail(vm->err, TorchStatus::TooLarge, vm->op_at, "marks nest too deep");
    vm->marks[vm->mark_count++] = vm->sp;
    return true;
}

// The allowed opcodes. Everything else, protocol 4 and 5 included, is refused.
bool step(Vm* vm, uint8_t op) noexcept {
    switch (op) {
        case 'N': return push_new(vm, PickleKind::None);
        case 0x88: return push_new(vm, PickleKind::Bool, 1);   // NEWTRUE
        case 0x89: return push_new(vm, PickleKind::Bool, 0);   // NEWFALSE
        case 'K': return op_int(vm, 1);                        // BININT1
        case 'M': return op_int(vm, 2);                        // BININT2
        case 'J': return op_int(vm, 4);                        // BININT
        case 'G': return op_float(vm);                         // BINFLOAT
        case 'X': return op_unicode(vm);                       // BINUNICODE
        case '}': return push_new(vm, PickleKind::Dict);       // EMPTY_DICT
        case ']': return push_new(vm, PickleKind::List);       // EMPTY_LIST
        case ')': return push_new(vm, PickleKind::Tuple);      // EMPTY_TUPLE
        case '(': return op_mark(vm);                          // MARK
        case 't':                                              // TUPLE
        case 'e':                                              // APPENDS
        case 'u': return op_marked(vm, op);                    // SETITEMS
        case 0x85: return make_tuple(vm, 1);                   // TUPLE1
        case 0x86: return make_tuple(vm, 2);                   // TUPLE2
        case 0x87: return make_tuple(vm, 3);                   // TUPLE3
        case 'a':                                              // APPEND
            return vm->sp >= floor_of(vm) + 2u ? op_extend(vm, PickleKind::List, vm->sp - 1u) : fail(vm, "stack underflow");
        case 's':                                              // SETITEM
            return vm->sp >= floor_of(vm) + 3u ? op_extend(vm, PickleKind::Dict, vm->sp - 2u) : fail(vm, "stack underflow");
        case 'q': return op_put(vm, 1);                        // BINPUT
        case 'r': return op_put(vm, 4);                        // LONG_BINPUT
        case 'h': return op_get(vm, 1);                        // BINGET
        case 'j': return op_get(vm, 4);                        // LONG_BINGET
        case 'c': return op_global(vm);                        // GLOBAL
        case 'Q': return op_persid(vm);                        // BINPERSID
        case 'R': return op_reduce(vm);                        // REDUCE
        case 'b': return op_build(vm);                         // BUILD
        case '.': return op_stop(vm);                          // STOP
        default:
            return torch_fail(vm->err, TorchStatus::BadOpcode, vm->op_at, "opcode 0x%02x is not allowed", op);
    }
}

bool run(Vm* vm) noexcept {
    const uint8_t* p = nullptr;
    if (!take(vm, 2, &p)) return false;
    if (p[0] != 0x80 || p[1] != 2u) {
        return torch_fail(vm->err, TorchStatus::BadOpcode, 0, "not a protocol 2 pickle");
    }
    while (vm->pc < vm->doc.size) {  // every step consumes at least one byte
        vm->op_at = vm->pc;
        const uint8_t op = vm->doc.bytes[vm->pc++];
        if (!step(vm, op)) return false;
        if (op == '.') return true;
    }
    return fail(vm, "pickle has no STOP");
}

uint32_t min_u32(uint64_t a, uint64_t b) noexcept { return static_cast<uint32_t>(a < b ? a : b); }

// One block: nodes, cells, tensors, then the stack and memo. Sized from the
// byte count: an opcode is a byte and makes at most one node and one stack
// slot; a tensor needs at least the 20-odd bytes of its arguments.
bool vm_alloc(Vm* vm) noexcept {
    const uint64_t n = vm->doc.size;
    vm->node_cap = static_cast<uint32_t>(n);
    vm->cell_cap = static_cast<uint32_t>(n);
    vm->tensor_cap = min_u32(n / 8u + 1u, kPickleMaxTensors);
    vm->stack_cap = min_u32(n, kPickleMaxStack);
    vm->memo_cap = min_u32(n, kPickleMaxMemo);
    const uint64_t tensors = n * sizeof(PickleNode);
    const uint64_t cells = tensors + vm->tensor_cap * sizeof(TorchTensor);
    const uint64_t stack = cells + n * sizeof(PickleCell);
    const uint64_t memo = stack + uint64_t{vm->stack_cap} * 4u;
    const uint64_t bytes = (memo + uint64_t{vm->memo_cap} * 4u + 63u) / 64u * 64u;
    static_assert(alignof(PickleNode) >= alignof(TorchTensor) && alignof(TorchTensor) >= alignof(PickleCell));
    uint8_t* b = static_cast<uint8_t*>(bolt_aligned_alloc(64, static_cast<size_t>(bytes)));
    if (b == nullptr) return torch_fail(vm->err, TorchStatus::NoMemory, 0, "no memory for the pickle nodes");
    vm->doc.block = b;
    vm->doc.nodes = reinterpret_cast<PickleNode*>(b);
    vm->doc.tensors = reinterpret_cast<TorchTensor*>(b + tensors);
    vm->doc.cells = reinterpret_cast<PickleCell*>(b + cells);
    vm->stack = reinterpret_cast<uint32_t*>(b + stack);
    vm->memo = reinterpret_cast<uint32_t*>(b + memo);
    for (uint32_t i = 0; i < vm->memo_cap; ++i) vm->memo[i] = kPickleNil;
    return true;
}

}  // namespace

uint32_t torch_dtype_bytes(TorchDType dtype) noexcept {
    switch (dtype) {
        case TorchDType::F16: return 2;
        case TorchDType::F32: return 4;
        case TorchDType::BF16: return 2;
        case TorchDType::F64: return 8;
        case TorchDType::I64: return 8;
        case TorchDType::I32: return 4;
        case TorchDType::I16: return 2;
        case TorchDType::I8: return 1;
        case TorchDType::U8: return 1;
        case TorchDType::Bool: return 1;
    }
    return 1;
}

const char* torch_dtype_name(TorchDType dtype) noexcept {
    static constexpr const char* kNames[] = {"f16", "f32", "bf16", "f64", "i64", "i32", "i16", "i8", "u8", "bool"};
    const uint32_t i = static_cast<uint32_t>(dtype);
    return i < sizeof(kNames) / sizeof(kNames[0]) ? kNames[i] : "unknown";
}

bool pickle_parse(const uint8_t* bytes, uint64_t size, PickleDoc* out, TorchError* err) noexcept {
    assert(out != nullptr && out->block == nullptr);
    if (bytes == nullptr || size < 4u) return torch_fail(err, TorchStatus::BadPickle, 0, "pickle is empty");
    if (size > kPickleMaxBytes) return torch_fail(err, TorchStatus::TooLarge, 0, "pickle is over its size cap");
    Vm vm{};
    vm.doc.bytes = bytes;
    vm.doc.size = size;
    vm.err = err;
    if (!vm_alloc(&vm)) return false;
    if (!run(&vm)) {
        bolt_aligned_free(vm.doc.block);
        return false;
    }
    *out = vm.doc;
    return true;
}

void pickle_close(PickleDoc* doc) noexcept {
    if (doc == nullptr) return;
    if (doc->block != nullptr) bolt_aligned_free(doc->block);
    *doc = PickleDoc{};
}

const char* pickle_global_name(const PickleDoc& doc, uint32_t node) noexcept {
    assert(node < doc.node_count && doc.nodes[node].kind == PickleKind::Global);
    assert(doc.nodes[node].a < kGlobalCount);
    return kGlobals[doc.nodes[node].a].name;
}

bool pickle_str_equals(const PickleDoc& doc, uint32_t node, const char* text) noexcept {
    assert(node < doc.node_count && text != nullptr);
    const PickleNode& n = doc.nodes[node];
    return n.kind == PickleKind::Str && n.b == std::strlen(text) && std::memcmp(doc.bytes + n.a, text, n.b) == 0;
}

uint32_t pickle_dict_get(const PickleDoc& doc, uint32_t dict, const char* key) noexcept {
    assert(dict < doc.node_count && key != nullptr);
    const PickleNode& d = doc.nodes[dict];
    if (d.kind != PickleKind::Dict) return kPickleNil;
    uint32_t found = kPickleNil, c = d.a;
    for (uint32_t i = 0; i < d.b; i += 2u) {
        const uint32_t v = doc.cells[c].next;
        assert(v != kPickleNil);
        if (pickle_str_equals(doc, doc.cells[c].node, key)) found = doc.cells[v].node;
        c = doc.cells[v].next;
    }
    return found;
}

}  // namespace io
}  // namespace bolt
