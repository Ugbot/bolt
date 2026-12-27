// bolt_regex_limits.h — invariants of the backtracking regex engine
// (bolt_regex.h regex_compile / regex_search). Kind A: fixed by the compiled
// pattern layout and the matcher's stack frames, reported, never set.
#pragma once

#include <cstdint>

namespace bolt {
namespace kernels {
namespace regex {

// Largest m / n accepted in {m}, {m,}, {m,n}. RE2 (DuckDB's engine) refuses
// a count above 1000 with "invalid repetition size"; so does this one.
constexpr uint16_t kRegexMaxRepeat = 1000;

// Largest m of a repeated GROUP, (..){m} or (..){m,}: refused at compile above
// it. A group may match more often than this; kRegexMaxChoicePoints bounds it.
constexpr int32_t kRegexMaxGroupReps = 256;

// Nesting depth of groups; a deeper pattern is refused at compile.
constexpr int kRegexMaxGroupDepth = 8;

// Choice points and undo records of one search over a pattern with a repeated
// group (16 bytes each, in the matcher's frame, so 16 KiB: the largest stack
// array the limits lint allows). A repetition takes one, plus one per capture
// and one per backtrackable atom inside it: `(ab)+` matches 1022 repetitions,
// `((\w+)=(\w+)&?)+` 170. Past it the search is MatchResult::exhausted.
constexpr int32_t kRegexMaxChoicePoints = 1024;

// Bits a search has to remember what failed, which keeps nested repeats like
// `(\w+\s?)*$` polynomial. `(..)*` takes one bit per text byte, `(..){m,n}` n,
// an unbounded atom inside a repeated group 64 in all; a group inside `{m,n}`
// takes n times that. What does not fit is matched without, bounded by the step
// budget, except a lazy choice whose answer needs it (kLazyOnce): exhausted.
constexpr uint32_t kRegexMemoBits = 1u << 16;

// Floor of the per-search backtracking step budget (added to the
// per-byte budget), so short inputs with counted repeats are not starved.
constexpr int32_t kRegexMinStepBudget = 1 << 16;

}  // namespace regex
}  // namespace kernels
}  // namespace bolt
