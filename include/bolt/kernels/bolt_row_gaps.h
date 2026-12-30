// bolt_row_gaps.h: close the gaps some rows leave in a column, and open them again.
//
// Row i is a gap when (mask[i] & bits) != 0: one word of NULL bits a row, `bits` the columns that matter. A kernel
// that must see only the rows with a value runs between the two calls. Both work in place.
#pragma once

#include <cassert>
#include <cstdint>

namespace bolt::kernels {

// Moves the kept rows of v[0, n) to its front, in order. Returns how many there are.
inline std::int64_t close_gaps_f64(double* v, const std::int64_t* mask, std::int64_t bits, std::int64_t n) noexcept {
    assert((v != nullptr && mask != nullptr) || n == 0);
    assert(n >= 0);
    std::int64_t at = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        v[at] = v[i];
        at += (mask[i] & bits) == 0;
    }
    assert(at <= n);
    return at;
}

// The reverse: v[0, kept) go back to their rows of [0, n), a gap becomes `fill`.
inline void open_gaps_f64(double* v, std::int64_t kept, const std::int64_t* mask, std::int64_t bits, std::int64_t n,
                          double fill) noexcept {
    assert((v != nullptr && mask != nullptr) || n == 0);
    assert(kept >= 0 && kept <= n);
    std::int64_t at = kept;
    for (std::int64_t i = n - 1; i >= 0; --i) {
        const bool keep = (mask[i] & bits) == 0;
        at -= keep;
        assert(at >= 0);
        v[i] = keep ? v[at] : fill;
    }
    assert(at == 0);
}

}  // namespace bolt::kernels
