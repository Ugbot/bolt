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

// The stack of choice points and undo records of one search over a pattern with
// a repeated group: 4-byte words, in the matcher's frame, so 16 KiB: the largest
// stack array the limits lint allows. A repetition takes three, plus two per
// capture inside it and three per atom in it with another length to try:
// `(ab)+` matches 1364 repetitions, `((\w+)=(\w+)&?)+` 409. Past it the
// search is MatchResult::exhausted.
constexpr int32_t kRegexStackWords = 4096;

// Bits a search has to remember what failed, which keeps nested repeats like
// `(\w+\s?)*$` polynomial. `(..)*` takes one bit per text byte, `(..){m,n}` n,
// an unbounded atom inside a repeated group 64 in all; a group inside `{m,n}`
// takes n times that. A group that does not fit uses kRegexSeenSlots; a lazy
// choice whose answer needs its bits (kLazyOnce) is exhausted without them.
constexpr uint32_t kRegexMemoBits = 1u << 16;

// Slots (8 bytes) for the fewest repetitions that failed at a position: the
// memo of a group whose bits do not fit, or with kRegexSeenMinCounts or more
// optional repetitions, where one slot does for all of them (unless the body
// can match "" and has a lazy quantifier or an anchor). Slots are reused, so
// states further apart than this are matched again within the step budget.
constexpr uint32_t kRegexSeenSlots = 2048;
constexpr int32_t kRegexSeenMinCounts = 16;

// Extra steps per text byte for each repetition number a pattern tells apart
// (states x counts x length), shared by all start positions; the most numbers
// counted and the most steps this can add.
constexpr int32_t kRegexStepsPerState = 128;
constexpr int32_t kRegexMaxStates = 1 << 10;
constexpr int64_t kRegexMaxCountedSteps = int64_t{1} << 26;

// Floor of the per-search backtracking step budget (added to the
// per-byte budget), so short inputs with counted repeats are not starved.
constexpr int32_t kRegexMinStepBudget = 1 << 16;

}  // namespace regex
}  // namespace kernels
}  // namespace bolt
