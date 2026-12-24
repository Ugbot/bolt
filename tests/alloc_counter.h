// alloc_counter.h — counts heap allocations of the whole process, on every
// thread, for "allocates nothing" tests. Include it in exactly one source of
// a test: it replaces the global allocation functions.
//
// alloc_calls() counts operator new, plain and aligned. Where the C library
// lets us see them it also counts malloc, calloc, realloc, aligned_alloc and
// posix_memalign (alloc_counter_sees_malloc()): macOS calls the malloc_logger
// hook for each, and on glibc the functions are defined here over __libc_*.
// A sanitiser owns malloc itself, so then only operator new counts.

#pragma once

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <thread>

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define BOLT_TEST_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define BOLT_TEST_SANITIZED 1
#endif

inline std::atomic<uint64_t> g_alloc_calls{0};
inline uint64_t alloc_calls() noexcept { return g_alloc_calls.load(std::memory_order_seq_cst); }

#if defined(__APPLE__) && !defined(BOLT_TEST_SANITIZED)
// libsystem_malloc's hook, the one MallocStackLogging uses. Bit 1 of `type`
// marks an allocation (a realloc sets it too), bit 2 a free.
extern "C" {
typedef void(bolt_malloc_logger_t)(uint32_t type, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t result, uint32_t skip);
extern bolt_malloc_logger_t* malloc_logger;
}
inline void alloc_counter_log(uint32_t type, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t) {
    if ((type & 2u) != 0u) g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
}
inline void alloc_counter_start() noexcept { malloc_logger = &alloc_counter_log; }
inline void alloc_counter_stop() noexcept { malloc_logger = nullptr; }
constexpr bool alloc_counter_sees_malloc() noexcept { return true; }
// operator new goes through malloc here; counting it again would only double.
#define BOLT_TEST_COUNT_NEW() ((void)0)

#elif defined(__GLIBC__) && !defined(BOLT_TEST_SANITIZED)
extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void* __libc_memalign(size_t, size_t);
void* malloc(size_t n) noexcept { g_alloc_calls.fetch_add(1, std::memory_order_relaxed); return __libc_malloc(n); }
void* calloc(size_t n, size_t m) noexcept { g_alloc_calls.fetch_add(1, std::memory_order_relaxed); return __libc_calloc(n, m); }
void* realloc(void* p, size_t n) noexcept { g_alloc_calls.fetch_add(1, std::memory_order_relaxed); return __libc_realloc(p, n); }
void* aligned_alloc(size_t a, size_t n) noexcept { g_alloc_calls.fetch_add(1, std::memory_order_relaxed); return __libc_memalign(a, n); }
int posix_memalign(void** out, size_t a, size_t n) noexcept {
    g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
    void* p = __libc_memalign(a, n);
    if (p == nullptr) return ENOMEM;
    *out = p;
    return 0;
}
}
inline void alloc_counter_start() noexcept {}
inline void alloc_counter_stop() noexcept {}
constexpr bool alloc_counter_sees_malloc() noexcept { return true; }
#define BOLT_TEST_COUNT_NEW() ((void)0)

#else
inline void alloc_counter_start() noexcept {}
inline void alloc_counter_stop() noexcept {}
constexpr bool alloc_counter_sees_malloc() noexcept { return false; }
#define BOLT_TEST_COUNT_NEW() ((void)g_alloc_calls.fetch_add(1, std::memory_order_relaxed))
#endif

// Threads allocate their thread_locals once, when they start or first submit.
// Returns when the caller and all `workers` threads of a bolt::Scheduler are
// past that, so that a count started now sees only the work's own calls.
template <class Scheduler>
inline void alloc_counter_settle(Scheduler* sched, uint32_t workers) {
    struct Gate {
        std::atomic<uint32_t> in{0};
        uint32_t all;
    } gate;
    gate.all = workers;
    sched->submit_range([](void* p, uint32_t, uint32_t, uint32_t) noexcept {
        Gate* g = static_cast<Gate*>(p);
        g->in.fetch_add(1u);
        while (g->in.load() < g->all) std::this_thread::yield();
    }, &gate, workers, 1u);
    sched->wait_all();
}

inline void* alloc_counter_aligned(std::size_t n, std::size_t align) {
    BOLT_TEST_COUNT_NEW();
    n = n == 0 ? 1 : n;
#if defined(_MSC_VER)
    void* p = _aligned_malloc(n, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align < sizeof(void*) ? sizeof(void*) : align, n) != 0) p = nullptr;
#endif
    if (p == nullptr) std::abort();
    return p;
}
inline void alloc_counter_aligned_free(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void* operator new(std::size_t n) {
    BOLT_TEST_COUNT_NEW();
    void* p = std::malloc(n == 0 ? 1 : n);
    if (p == nullptr) std::abort();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return ::operator new(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t a) { return alloc_counter_aligned(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return alloc_counter_aligned(n, static_cast<std::size_t>(a)); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return alloc_counter_aligned(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return alloc_counter_aligned(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { alloc_counter_aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { alloc_counter_aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { alloc_counter_aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { alloc_counter_aligned_free(p); }
