#pragma once
// bolt_tls_scratch.h — per-thread scratch that does NOT live in static TLS.
//
// glibc carves every thread's static TLS block (all `thread_local` storage in
// the process image) out of that thread's stack mapping, so a large
// `static thread_local T x` is stack every thread gives up — including threads
// that never touch it. Only an 8-byte pointer lives in static TLS here; the
// table is heap-allocated on first use by a thread and freed at thread exit.
//
// tls_scratch<Tag, T, N>() returns a value-initialised T[N] owned by the
// calling thread, or nullptr if that one allocation fails (callers fail their
// operation). Tag keeps two call sites with the same T and N apart.
// chukonu::util::tls_scratch is this function (G2ICE-165 / G2CHK-143).
//
// A trivial T is zero pages the kernel commits as entries are first touched:
// a table sized for the largest plan costs a small one nothing.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <type_traits>

#include "bolt/io/bolt_vmem.h"

namespace bolt {

// A trivial table of at least this size is mapped from the OS, not calloc'd: calloc may hand out a freed block, which it
// has to clear, and the thread then holds every page of it for life (G2CHK-1514).
inline constexpr std::size_t k_tls_scratch_map_bytes = std::size_t{1} << 20;

inline void* tls_scratch_map(std::size_t bytes) noexcept {
    assert(bytes >= k_tls_scratch_map_bytes);
    const std::size_t page = io::vm_page_bytes();
    const std::size_t whole = (bytes + page - 1u) / page * page;
    assert(whole >= bytes);
    void* p = io::vm_reserve(whole);
    if (p != nullptr && !io::vm_commit(p, 0u, whole)) {
        io::vm_release(p, whole);
        return nullptr;
    }
    return p;
}

template <class Tag, class T, std::size_t N = 1>
T* tls_scratch() noexcept {
    static_assert(N > 0, "tls_scratch: empty table");
    static_assert(std::is_trivially_destructible_v<T>,
                  "tls_scratch: T is freed without running destructors");
    static_assert(alignof(T) <= alignof(std::max_align_t),
                  "tls_scratch: over-aligned T needs aligned_alloc");
    constexpr bool zero = std::is_trivially_default_constructible_v<T>;
    constexpr bool mapped = zero && sizeof(T) * N >= k_tls_scratch_map_bytes;
    struct Holder {
        T* p = nullptr;
        ~Holder() {
            if constexpr (mapped) io::vm_release(p, sizeof(T) * N);
            else std::free(p);
        }
    };
    thread_local Holder h;
    if (h.p != nullptr) return h.p;
    if constexpr (mapped) {
        h.p = static_cast<T*>(tls_scratch_map(sizeof(T) * N));
        if (h.p == nullptr) return nullptr;
    } else if constexpr (zero) {
        h.p = static_cast<T*>(std::calloc(N, sizeof(T)));
        if (h.p == nullptr) return nullptr;
    } else {
        void* mem = std::malloc(sizeof(T) * N);
        if (mem == nullptr) return nullptr;
        T* arr = static_cast<T*>(mem);
        for (std::size_t i = 0; i < N; ++i) ::new (static_cast<void*>(&arr[i])) T();
        h.p = arr;
    }
    assert(h.p != nullptr);
    assert(reinterpret_cast<std::uintptr_t>(h.p) % alignof(T) == 0u);
    return h.p;
}

// tls_grow<Tag, T>(n) returns a per-thread buffer of at least n T, growing
// x2 when a larger n arrives (contents are NOT preserved across growth: call
// it at a query boundary, then hand the span to the per-row loop). Freed at
// thread exit. nullptr when the allocation fails or n overflows size_t.
template <class Tag, class T>
T* tls_grow(std::size_t n) noexcept {
    static_assert(std::is_trivially_copyable_v<T>,
                  "tls_grow: T is reused without constructors");
    static_assert(alignof(T) <= alignof(std::max_align_t),
                  "tls_grow: over-aligned T needs aligned_alloc");
    struct Holder {
        T*          p   = nullptr;
        std::size_t cap = 0;
        ~Holder() { std::free(p); }
    };
    thread_local Holder h;
    if (n == 0) n = 1;
    if (n <= h.cap) return h.p;
    if (n > SIZE_MAX / sizeof(T) / 2) return nullptr;
    std::size_t want = h.cap * 2;
    if (want < n) want = n;
    void* mem = std::malloc(want * sizeof(T));
    if (mem == nullptr) return nullptr;
    std::free(h.p);
    h.p = static_cast<T*>(mem);
    h.cap = want;
    assert(h.cap >= n);
    assert(h.p != nullptr);
    return h.p;
}

}  // namespace bolt
