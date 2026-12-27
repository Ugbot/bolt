// bolt_regex_match.inc — the backtracking matcher behind regex_search
// (included by bolt_regex.h, inside namespace bolt::kernels::regex).
//
// One loop over the compiled nodes with an explicit stack of choice points:
// every way through every repetition of every group is tried in priority order
// (G2CHK-1487: a group used to keep only its first way through each
// repetition). No recursion, no allocation: the stack and the memo live in the
// caller's frame.
//
// Bounds; running out of steps or stack is MatchResult::exhausted:
//   steps   one per atom end and group repetition tried: per start position,
//           and more shared by all starts for the counts of (..){m,n};
//   stack   kRegexStackWords;
//   memo    kRegexMemoBits and kRegexSeenSlots, for what is known to fail: per
//           repeated group the (repetition number, position) pairs, per
//           unbounded atom the ends of its current run. Without it nested
//           repeats are exponential.

// What a stack entry does when the match fails back to it, and its words.
enum class BtKind : uint8_t {
    AtomGreedy = 0,   // try the next shorter end: current end, shortest end, longest end
    AtomLazy   = 1,   // try the next longer end: current end, repetitions, first end
    LoopExit   = 2,   // undo a repetition's start, leave the group: where, count and start before it
    LoopBody   = 3,   // take one more repetition of the group: where, repetitions so far, 0
    LoopUndo   = 4,   // undo a repetition's start, keep failing: as LoopExit
    Optional   = 5,   // go the other way at (..)?: where, the node to go on from
    CapUndo    = 6,   // restore the capture of group `node`, keep failing: start, end
};

// How a pattern is matched, decided when it is compiled; each is its own copy
// of the loop.
//   Direct    no choice point is ever needed: no stack (CompiledPattern::direct);
//   Choices   no group can match more than once: a small stack, no memo;
//   Repeats   everything.
enum class RegexWay : uint8_t { Direct, Choices, Repeats };

constexpr uint16_t regex_tag(BtKind kind, uint16_t node) noexcept {   // node < kMaxNodes, kind above it
    return static_cast<uint16_t>(static_cast<uint32_t>(kind) << 8 | node);
}
constexpr BtKind   regex_tag_kind(uint16_t tag) noexcept { return static_cast<BtKind>(tag >> 8); }
constexpr uint16_t regex_tag_node(uint16_t tag) noexcept { return static_cast<uint16_t>(tag & 0xFFu); }

constexpr int32_t kBtWords = 3;      // of an entry
constexpr int32_t kBtFewWords = 2;   // of an Optional or a CapUndo

// A slot of the `seen` memo: "the group in this state failed at `pos` with this
// many repetitions"; with more it fails too. pos + 1 (0: empty), state, count.
constexpr uint32_t kBtCountBits = 10;
static_assert(kRegexMaxRepeat < (1u << kBtCountBits));

constexpr uint64_t regex_seen_slot(int32_t pos, uint32_t state, uint32_t count) noexcept {
    return (static_cast<uint64_t>(pos) + 1u) << 32 | static_cast<uint64_t>(state) << kBtCountBits | count;
}

// A group that can repeat, or an atom with a share of the memo, resolved once per search.
struct BtLoop {
    uint32_t memo_base;    // first memo bit, or kRegexNoMemo; of an atom: its BtRun records
    uint32_t entry_base;   // kLazyOnce: first memo bit of the choice on entry
    uint32_t seen_base;    // first state number in MatchState::seen, or kRegexNoMemo
    uint32_t n_counts;     // repetition numbers told apart
    int32_t  count;        // repetitions entered
    int32_t  start;        // where the current one began
    uint8_t  parent;       // enclosing loop's GroupStart node, or kRegexNoLoop
};

constexpr uint32_t kRegexNoMemo = 0xFFFFFFFFu;
constexpr uint8_t  kRegexNoLoop = kRegexNoNode;

struct MatchState {
    const char*  text;
    int32_t      len;
    int32_t      steps_left;      // backtracking budget (Tiger Style bound)
    MatchResult* mr;
    int32_t*     words;           // the stack of choice points: their words
    uint16_t*    tags;            // and one tag for each
    int32_t      sp;              // words in use
    int32_t      n_tags;
    int32_t      cap;             // words there are; tags for all of them
    int32_t      states;          // repetition numbers told apart, over all nested groups
    uint32_t     seen_mask;       // slots of `seen` in use, minus 1
    bool         undo_caps;       // the match can go round a group: captures are put back on failing
    BtLoop*      loops;           // by node; null when no group can repeat, as `memo` and `seen`
    uint64_t*    memo;
    uint64_t*    seen;
};

// False (and the search exhausted) when the stack is full.
BOLT_FORCE_INLINE bool regex_push(MatchState* st, BtKind kind, uint16_t node,
                                  int32_t w0, int32_t w1, int32_t w2) noexcept {
    assert(st != nullptr && st->words != nullptr);
    assert(node < kMaxNodes);
    if (BOLT_UNLIKELY(st->sp > st->cap - kBtWords)) { st->steps_left = 0; return false; }
    int32_t* w = st->words + st->sp;
    w[0] = w0;
    w[1] = w1;
    w[2] = w2;
    st->sp += kind >= BtKind::Optional ? kBtFewWords : kBtWords;
    st->tags[st->n_tags++] = regex_tag(kind, node);
    return true;
}

// Can the match go on after an atom that ends at byte k?
BOLT_FORCE_INLINE bool regex_follows(const MatchState* st, const RegexNext& next, int32_t k) noexcept {
    assert(st != nullptr);
    assert(k >= 0 && k <= st->len);
    if (k >= st->len) return next.at_end != 0;
    const uint8_t b = static_cast<uint8_t>(st->text[k]);
    return b < 0x80u ? ((next.ascii[b >> 6] >> (b & 63u)) & 1u) != 0 : next.high != 0;
}

// Does the atom match the character at byte k?
BOLT_FORCE_INLINE bool regex_atom_at(const MatchState* st, const Node& n, uint32_t k) noexcept {
    assert(st != nullptr);
    assert(k <= static_cast<uint32_t>(st->len));
    const uint32_t len = static_cast<uint32_t>(st->len);
    if (k >= len || !regex_atom_matches(n, static_cast<uint8_t>(st->text[k]))) return false;
    return !(n.java != 0 && n.kind == NodeKind::Any && regex_is_wide_terminator(st->text, len, k));
}

BOLT_FORCE_INLINE uint32_t regex_atom_step(const MatchState* st, const Node& n, uint32_t k) noexcept {
    assert(st != nullptr);
    assert(k < static_cast<uint32_t>(st->len));
    return n.kind == NodeKind::Char ? 1u : utf8::utf8_unit_len(st->text, static_cast<uint32_t>(st->len), k);
}

BOLT_FORCE_INLINE bool regex_is_loop(const Node& gs) noexcept {
    assert(gs.kind == NodeKind::GroupStart);
    assert(gs.min_rep <= gs.max_rep);
    return gs.max_rep > 1;
}

// '(': open the capture. In a pattern with quantified groups the old bounds go on the
// stack, since the match may end with them after failing back; not from the
// second repetition of a loop on, where they are the repetition before
// (regex_loop_undo).
BOLT_FORCE_INLINE bool regex_group_open(MatchState* st, const Node& gs, int32_t pos,
                                        bool again) noexcept {
    assert(st != nullptr && gs.kind == NodeKind::GroupStart);
    assert(gs.group_id < kMaxGroups);
    if (gs.group_id == 0) return true;
    MatchResult* mr = st->mr;
    if (st->undo_caps && !again &&
        !regex_push(st, BtKind::CapUndo, gs.group_id, mr->g_start[gs.group_id], mr->g_end[gs.group_id], 0)) {
        return false;
    }
    mr->g_start[gs.group_id] = pos;
    return true;
}

// Begin repetition `count` of the group at `loop_i` from `pos`. `undo` says
// what failing back over it does: leave the group there (LoopExit) or not
// (LoopUndo).
inline bool regex_loop_enter(MatchState* st, uint16_t loop_i, int32_t count, int32_t pos,
                             BtKind undo) noexcept {
    assert(st != nullptr && st->loops != nullptr);
    assert(undo == BtKind::LoopExit || undo == BtKind::LoopUndo);
    if (--st->steps_left <= 0) return false;
    BtLoop* lp = &st->loops[loop_i];
    if (!regex_push(st, undo, loop_i, pos, lp->count, lp->start)) return false;
    lp->count = count;
    lp->start = pos;
    return true;
}

// `count` repetitions of the group at `loop_i` are done at `pos`: set *pc to
// the body for another one or to the node after the group, in priority order,
// leaving a choice point when both are open.
inline bool regex_loop_choose(const CompiledPattern* cp, MatchState* st, uint16_t loop_i,
                              int32_t count, int32_t pos, uint16_t* pc) noexcept {
    assert(cp != nullptr && st != nullptr && pc != nullptr);
    assert(count >= 0 && pos >= 0 && pos <= st->len);
    const Node& gs = cp->nodes[loop_i];
    const uint16_t body = static_cast<uint16_t>(loop_i + 1);
    const uint16_t after = static_cast<uint16_t>(gs.match_group_end + 1);
    if (count < gs.min_rep) {
        *pc = body;
        return regex_loop_enter(st, loop_i, count + 1, pos, BtKind::LoopUndo);
    }
    *pc = after;
    if (gs.max_rep != kUnbounded && count >= gs.max_rep) return true;
    if (gs.lazy != 0) return regex_push(st, BtKind::LoopBody, loop_i, pos, count, 0);
    *pc = body;
    return regex_loop_enter(st, loop_i, count + 1, pos, BtKind::LoopExit);
}

// Repetition number from which the repetitions of an unbounded group are all
// alike (x{m,} is m - 1 copies of x and then x+).
BOLT_FORCE_INLINE int32_t regex_loop_floor(const Node& gs) noexcept {
    assert(gs.kind == NodeKind::GroupStart);
    assert(gs.max_rep == kUnbounded);
    return gs.min_rep > 1 ? gs.min_rep : 1;
}

// The current repetition numbers of the loop `at` and those around it, as one
// index: positions reached under the same index have the same future.
inline uint32_t regex_loops_index(const CompiledPattern* cp, const MatchState* st, uint8_t at) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(st->loops != nullptr);
    uint32_t idx = 0;
    for (int d = 0; d < kRegexMaxGroupDepth && at != kRegexNoLoop; ++d) {
        const Node& gs = cp->nodes[at];
        const BtLoop& lp = st->loops[at];
        const int32_t top = gs.max_rep == kUnbounded ? regex_loop_floor(gs) : gs.max_rep;
        const int32_t c = lp.count < top ? lp.count : top;
        idx = idx * lp.n_counts + static_cast<uint32_t>(c - 1);
        at = lp.parent;
    }
    return idx;
}

// Set the memo bit of `pos` in the state at `base` under the current
// repetitions of the loops from `at` outward; false when it was set already.
inline bool regex_memo_mark(const CompiledPattern* cp, MatchState* st, uint32_t base,
                            uint8_t at, int32_t pos) noexcept {
    assert(st != nullptr && st->memo != nullptr);
    assert(base != kRegexNoMemo && pos >= 0 && pos <= st->len);
    const uint32_t idx = regex_loops_index(cp, st, at);
    const uint32_t bit = base + idx * ((static_cast<uint32_t>(st->len) + 64u) / 64u * 64u) + static_cast<uint32_t>(pos);
    assert(bit < kRegexMemoBits);
    const uint64_t mask = uint64_t{1} << (bit & 63u);
    if ((st->memo[bit >> 6] & mask) != 0) return false;
    st->memo[bit >> 6] |= mask;
    return true;
}

// regex_memo_first for a group whose share of the memo would not fit, or that
// has many interchangeable counts: `seen` keeps the fewest repetitions that
// failed at a position, since with more there are fewer ways on. It forgets
// (one entry per slot), which costs time, never an answer. An empty repetition
// is not looked up: the one before it is still being tried at this position.
inline bool regex_seen_first(const CompiledPattern* cp, MatchState* st, uint16_t loop_i,
                             int32_t pos) noexcept {
    assert(cp != nullptr && st != nullptr && st->seen != nullptr);
    assert(cp->lazy_once == 0);
    const Node& gs = cp->nodes[loop_i];
    const BtLoop& lp = st->loops[loop_i];
    const uint32_t floor = gs.min_rep > 1 ? gs.min_rep : 1u;
    uint32_t count = static_cast<uint32_t>(lp.count);
    if (count >= floor && pos == lp.start) return true;
    if (gs.max_rep == kUnbounded && count > floor) count = floor;
    const uint32_t state = lp.seen_base + regex_loops_index(cp, st, lp.parent) * floor +
                           (count < floor ? count : floor) - 1u;
    uint64_t* slot = &st->seen[(static_cast<uint32_t>(pos) + ((state * 0x9E3779B1u) >> 20)) & st->seen_mask];
    const uint64_t now = regex_seen_slot(pos, state, count);
    if (*slot <= now && *slot >= regex_seen_slot(pos, state, 0u)) return false;
    *slot = now;
    return true;
}

// First time "this repetition of the group at `loop_i` ends at `pos`"? A
// second time fails as the first did: what follows depends on the position and
// the repetition counts, never on the captures. In the Java flavor it also
// depends on whether an enclosing repetition is still empty, so the caller asks
// only about a repetition that consumed text.
inline bool regex_memo_first(const CompiledPattern* cp, MatchState* st, uint16_t loop_i,
                             int32_t pos) noexcept {
    assert(cp != nullptr && st != nullptr && st->loops != nullptr);
    assert(pos >= st->loops[loop_i].start);
    const uint32_t base = st->loops[loop_i].memo_base;
    if (st->loops[loop_i].seen_base != kRegexNoMemo) return regex_seen_first(cp, st, loop_i, pos);
    if (base == kRegexNoMemo) return true;
    return regex_memo_mark(cp, st, base, static_cast<uint8_t>(loop_i), pos);
}

// A lazy choice that a repeated group can come back to without consuming text
// (kLazyOnce): RE2 never takes the same choice twice at one position, or
// (a*?)+$ would split "aa" into two captures where RE2 has one. False on the
// second visit. Without room in the memo the search is exhausted: the answer
// would be a guess.
inline bool regex_lazy_first(const CompiledPattern* cp, MatchState* st, uint16_t node_i,
                             int32_t pos) noexcept {
    assert(cp != nullptr && st != nullptr && st->loops != nullptr);
    assert(cp->nodes[node_i].lazy == kLazyOnce);
    const BtLoop& lp = st->loops[node_i];
    if (lp.entry_base == kRegexNoMemo) { st->steps_left = 0; return false; }
    return regex_memo_mark(cp, st, lp.entry_base, lp.parent, pos);
}

// (..)? at `*pc`: into the body or round it, in priority order, leaving the
// other way as a choice point. (..){0} is never entered.
inline bool regex_optional_enter(const CompiledPattern* cp, MatchState* st, int32_t pos, uint16_t* pc) noexcept {
    assert(cp != nullptr && st != nullptr && pc != nullptr);
    const uint16_t gs_i = *pc;
    const Node& gs = cp->nodes[gs_i];
    assert(gs.kind == NodeKind::GroupStart && gs.min_rep == 0 && gs.max_rep <= 1);
    const uint16_t body = static_cast<uint16_t>(gs_i + 1);
    const uint16_t after = static_cast<uint16_t>(gs.match_group_end + 1);
    if (gs.lazy == kLazyOnce && !regex_lazy_first(cp, st, gs_i, pos)) return false;
    const Node& first = cp->nodes[body];
    const bool enter = gs.max_rep == 1 && gs.lazy == 0;
    if (enter && regex_is_atom(first) && first.min_rep > 0 &&
        !regex_atom_at(st, first, static_cast<uint32_t>(pos))) {   // the body fails at once
        *pc = after;
        return true;
    }
    *pc = enter ? body : after;
    if (gs.max_rep == 0) return true;
    return regex_push(st, BtKind::Optional, gs_i, pos, enter ? after : body, 0) &&
           (!enter || regex_group_open(st, gs, pos, false));
}

// ')' of a repeated group. An empty repetition cannot help a later one along,
// and the engines differ in the captures it leaves. Java: it is kept and ends
// the group. RE2: each of the counted copies may be empty, but past them x+
// drops an empty repetition ((a*)+ on "aa" captures "aa" in RE2, "" in Java).
// With kEmptyLast the copies after an empty one are empty too, with the same
// captures (whatever takes text here has failed with more copies to go, and
// copies still owed could be empty anywhere), so the group ends at once
// instead of passing each of up to max_rep copies.
inline bool regex_loop_end(const CompiledPattern* cp, MatchState* st, uint16_t loop_i,
                           int32_t pos, uint16_t* pc) noexcept {
    assert(cp != nullptr && st != nullptr && pc != nullptr);
    assert(st->loops != nullptr && loop_i < cp->n_nodes);
    const Node& gs = cp->nodes[loop_i];
    const int32_t count = st->loops[loop_i].count;
    const bool empty = pos == st->loops[loop_i].start;
    if ((gs.java == 0 || !empty) && !regex_memo_first(cp, st, loop_i, pos)) return false;
    if (!empty) return regex_loop_choose(cp, st, loop_i, count, pos, pc);
    const uint16_t after = static_cast<uint16_t>(gs.match_group_end + 1);
    *pc = after;
    if (gs.java != 0) return true;
    if (gs.max_rep == kUnbounded && count >= regex_loop_floor(gs)) return count == regex_loop_floor(gs);
    if (gs.nullable == kEmptyLast) return true;
    return regex_loop_choose(cp, st, loop_i, count, pos, pc);
}

// An unbounded atom inside a loop, (a+)* for one, reaches the same end of a run
// from every start in it. This record holds the ends already tried, always the
// [low, high] tail of one run; they fail again as they did before. Null for
// other atoms, and when the memo has no room.
struct BtRun {
    int32_t low;
    int32_t high;
};

template <RegexWay Way>
BOLT_FORCE_INLINE uint64_t* regex_run_record(const CompiledPattern* cp, MatchState* st,
                                             uint16_t node_i) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(node_i < cp->n_nodes);
    if (Way != RegexWay::Repeats || cp->nodes[node_i].max_rep != kUnbounded) return nullptr;
    const BtLoop& lp = st->loops[node_i];
    if (lp.memo_base == kRegexNoMemo) return nullptr;
    return &st->memo[lp.memo_base / 64u + regex_loops_index(cp, st, lp.parent)];
}

BOLT_FORCE_INLINE BtRun regex_run_load(const uint64_t* rec) noexcept {
    assert(rec != nullptr);
    BtRun run;
    static_assert(sizeof(run) == sizeof(*rec));
    std::memcpy(&run, rec, sizeof(run));
    assert(run.low >= 0 && run.low <= run.high);
    return run;
}

BOLT_FORCE_INLINE void regex_run_store(uint64_t* rec, int32_t low, int32_t high) noexcept {
    assert(rec != nullptr);
    assert(low > 0 && low <= high);
    const BtRun run{low, high};
    std::memcpy(rec, &run, sizeof(run));
}

// The longest end below `k` and not below `floor` that the match can go on
// from, or -1. *low (when asked for) ends up at the lowest end looked at.
inline int32_t regex_end_below(const MatchState* st, const RegexNext& next, int32_t floor, int32_t k,
                               int32_t* low) noexcept {
    assert(st != nullptr);
    assert(floor >= 0 && floor <= k && k <= st->len);
    const char* BOLT_RESTRICT text = st->text;
    if (low == nullptr && next.high == 0) {   // an ASCII byte is always a character of its own
        while (--k >= floor) {
            const uint8_t b = static_cast<uint8_t>(text[k]);
            if (b < 0x80u && ((next.ascii[b >> 6] >> (b & 63u)) & 1u) != 0) return k;
        }
        return -1;
    }
    while (k > floor) {
        const uint32_t before = static_cast<uint32_t>(k) - 1u;
        k = static_cast<uint8_t>(text[before]) < 0x80u
                ? static_cast<int32_t>(before)
                : static_cast<int32_t>(utf8::utf8_unit_start_before(text, static_cast<uint32_t>(floor), before + 1u));
        if (low != nullptr) *low = k;
        if (regex_follows(st, next, k)) return k;
    }
    return -1;
}

// Note [low, high] as tried ends of a run from `from`; taking nothing is not one.
BOLT_FORCE_INLINE void regex_run_tried(const MatchState* st, uint64_t* rec, int32_t from, int32_t low,
                                       int32_t high) noexcept {
    assert(st != nullptr && rec != nullptr);
    assert(from <= low && low <= high);
    if (high == from) return;
    if (low == from) low += static_cast<int32_t>(utf8::utf8_unit_len(st->text, static_cast<uint32_t>(st->len),
                                                                     static_cast<uint32_t>(from)));
    regex_run_store(rec, low, high);
}

// The longest run of at most `want` characters the atom matches from byte k:
// its end, with *reps characters in it (at least min_rep of them when the run
// has as many) and *k_min the end of the first min_rep.
// Stops at byte `stop` even when the run goes on.
template <NodeKind Kind>
BOLT_FORCE_INLINE uint32_t regex_atom_run(const MatchState* st, const Node& n, uint32_t k,
                                          uint32_t stop, int32_t want, int32_t* reps, uint32_t* k_min) noexcept {
    assert(st != nullptr && reps != nullptr && k_min != nullptr);
    assert(n.kind == Kind && k <= stop && stop <= static_cast<uint32_t>(st->len));
    const char* BOLT_RESTRICT text = st->text;
    const uint32_t len = static_cast<uint32_t>(st->len);
    const int32_t least = n.min_rep;
    if constexpr (Kind == NodeKind::Any) {
        if (want == INT32_MAX && least <= 1 && n.java == 0 && k < stop) {   // .* and .+: to the next newline
            const void* nl = std::memchr(text + k, '\n', stop - k);
            const uint32_t end = nl != nullptr ? static_cast<uint32_t>(static_cast<const char*>(nl) - text) : stop;
            *reps = end > k ? 1 : 0;   // one or more: all the caller asks
            *k_min = end > k && least == 1 ? k + utf8::utf8_unit_len(text, len, k) : k;
            return end;
        }
    }
    int32_t done = 0;
    uint32_t shortest = k;
    while (done < want && k < stop) {
        const uint8_t b = static_cast<uint8_t>(text[k]);
        if constexpr (Kind == NodeKind::Char) {
            if (b != n.ch) break;
            ++k;
        } else {
            if (Kind == NodeKind::Any ? b == '\n' : !regex_class_matches(n, b)) break;
            if (Kind == NodeKind::Any && n.java != 0 &&
                (b == '\r' || regex_is_wide_terminator(text, len, k))) break;
            k += b < 0x80u ? 1u : utf8::utf8_unit_len(text, len, k);
        }
        if (++done == least) shortest = k;
    }
    *reps = done;
    *k_min = shortest;
    return k;
}

// Take characters with a lazy atom from *k, *reps of them so far, up to the
// first end the match can go on from. False when there is none.
BOLT_FORCE_INLINE bool regex_lazy_extend(const MatchState* st, const Node& n, const RegexNext& next,
                                         int32_t* k, int32_t* reps) noexcept {
    assert(st != nullptr && k != nullptr && reps != nullptr);
    assert(n.lazy == 1);
    const int32_t most = n.max_rep == kUnbounded ? INT32_MAX : n.max_rep;
    while (*reps < most && regex_atom_at(st, n, static_cast<uint32_t>(*k))) {   // bounded: *k grows
        *k += static_cast<int32_t>(regex_atom_step(st, n, static_cast<uint32_t>(*k)));
        *reps += 1;
        if (regex_follows(st, next, *k)) return true;
    }
    return false;
}

// regex_atom_enter for an atom whose tried ends are on record: greedy, or lazy
// with one end to try.
template <NodeKind Kind>
inline bool regex_recorded_enter(const CompiledPattern* cp, MatchState* st, const Node& n, uint16_t node_i,
                                 uint64_t* rec, int32_t* pos) noexcept {
    assert(cp != nullptr && st != nullptr && rec != nullptr && pos != nullptr);
    assert(n.max_rep == kUnbounded && n.lazy != kLazyOnce);
    const RegexNext& next = cp->next[node_i];
    const int32_t from = *pos;
    const uint32_t len = static_cast<uint32_t>(st->len);
    const BtRun run = regex_run_load(rec);
    if (--st->steps_left <= 0) return false;
    if (from >= run.low && from < run.high) {   // inside the tried tail: every end past `from` fails
        return n.min_rep == 0 && regex_follows(st, next, from);
    }
    int32_t reps = 0;
    uint32_t k_min = 0;
    // A run that reaches the tried tail ends where the tail does.
    const uint32_t stop = from < run.low ? static_cast<uint32_t>(run.low) : len;
    uint32_t k = regex_atom_run<Kind>(st, n, static_cast<uint32_t>(from), stop, INT32_MAX, &reps, &k_min);
    if (k == stop && stop != len) {
        if (reps >= n.min_rep) k = static_cast<uint32_t>(run.high);
        else k = regex_atom_run<Kind>(st, n, static_cast<uint32_t>(from), len, INT32_MAX, &reps, &k_min);
    }
    if (reps < n.min_rep) return false;
    const int32_t high = static_cast<int32_t>(k);
    const int32_t floor = static_cast<int32_t>(k_min);
    const bool again = high > from && run.high == high;
    if (next.alone != 0) {
        regex_run_tried(st, rec, from, from, high);
        *pos = high;
        return !again && regex_follows(st, next, high);
    }
    int32_t end = high;
    if (again) {
        if (run.low <= floor) return floor == from && regex_follows(st, next, *pos = from);
        end = static_cast<int32_t>(utf8::utf8_unit_start_before(st->text, k_min, static_cast<uint32_t>(run.low)));
    }
    int32_t low = end;
    if (!regex_follows(st, next, end)) end = regex_end_below(st, next, floor, end, &low);
    regex_run_tried(st, rec, from, low, high);
    if (end < 0) return false;
    *pos = end;
    return end == floor || regex_push(st, BtKind::AtomGreedy, node_i, end, floor, high);
}

// Run an atom forward from *pos: to the longest end the match can go on from
// (the shortest when lazy), leaving a choice point when there may be another.
template <NodeKind Kind, RegexWay Way>
BOLT_FORCE_INLINE bool regex_atom_enter(const CompiledPattern* cp, MatchState* st, const Node& n,
                                        uint16_t node_i, int32_t* pos) noexcept {
    assert(cp != nullptr && st != nullptr && pos != nullptr);
    assert(*pos >= 0 && *pos <= st->len);
    const bool once = Way == RegexWay::Repeats && BOLT_UNLIKELY(n.lazy == kLazyOnce);
    if (once && !regex_lazy_first(cp, st, node_i, *pos)) return false;
    const bool fixed = n.min_rep == n.max_rep;
    const RegexNext& next = cp->next[node_i];
    const bool longest = n.lazy == 0 || fixed || (!once && next.alone != 0);
    uint64_t* rec = regex_run_record<Way>(cp, st, node_i);
    if (rec != nullptr) {
        if (longest) return regex_recorded_enter<Kind>(cp, st, n, node_i, rec, pos);
        const BtRun run = regex_run_load(rec);
        if (*pos >= run.low && *pos < run.high) return n.min_rep == 0 && --st->steps_left > 0;   // as there
    }
    int32_t reps = 0;
    uint32_t k_min = 0;
    const int32_t want = !longest ? n.min_rep : (n.max_rep == kUnbounded ? INT32_MAX : n.max_rep);
    int32_t end = static_cast<int32_t>(regex_atom_run<Kind>(
        st, n, static_cast<uint32_t>(*pos), static_cast<uint32_t>(st->len), want, &reps, &k_min));
    if (reps < n.min_rep || --st->steps_left <= 0) return false;
    const int32_t high = end;
    const int32_t floor = static_cast<int32_t>(k_min);
    if (longest) {
        *pos = end;
        if (fixed) return true;
        if (next.alone != 0) return regex_follows(st, next, end);
        if (!regex_follows(st, next, end)) end = regex_end_below(st, next, floor, end, nullptr);
        *pos = end;
        if (end <= floor) return end == floor;
        if (Way == RegexWay::Direct) return true;   // nothing after it can fail
        return regex_push(st, BtKind::AtomGreedy, node_i, end, floor, high);
    }
    if (!once && rec == nullptr && !regex_follows(st, next, end) && !regex_lazy_extend(st, n, next, &end, &reps)) return false;
    *pos = end;
    if (Way == RegexWay::Direct || end == st->len) return true;
    return regex_push(st, BtKind::AtomLazy, node_i, end, reps, high);
}

// Fail back to a greedy atom: its next shorter end, or -1; the last one takes
// the entry off the stack.
template <RegexWay Way>
inline int32_t regex_atom_shorter(const CompiledPattern* cp, MatchState* st, uint16_t node_i) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(st->sp >= kBtWords && st->words[st->sp - 3] > st->words[st->sp - 2]);
    int32_t* w = st->words + (st->sp - kBtWords);
    uint64_t* rec = regex_run_record<Way>(cp, st, node_i);
    int32_t low = w[0];
    const int32_t end = regex_end_below(st, cp->next[node_i], w[1], w[0], rec != nullptr ? &low : nullptr);
    if (rec != nullptr) {   // without a min_rep the shortest end takes nothing: not an end of the run
        const int32_t from = cp->nodes[node_i].min_rep == 0 ? w[1] : w[1] - 1;
        regex_run_tried(st, rec, from, low, w[2]);
    }
    w[0] = end;
    if (end <= w[1]) { st->sp -= kBtWords; --st->n_tags; }
    return end;
}

// Take one more character with the lazy atom on top of the stack. False when
// there is none, the quantifier is used up, or this end and the longer ones
// were tried before.
template <RegexWay Way>
inline bool regex_atom_longer(const CompiledPattern* cp, MatchState* st, uint16_t node_i) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(st->sp >= kBtWords && cp->nodes[node_i].lazy != 0);
    int32_t* w = st->words + (st->sp - kBtWords);   // end, repetitions, first end
    const Node& n = cp->nodes[node_i];
    uint64_t* rec = regex_run_record<Way>(cp, st, node_i);
    if (rec == nullptr && n.lazy == 1) return regex_lazy_extend(st, n, cp->next[node_i], &w[0], &w[1]);
    const uint32_t k = static_cast<uint32_t>(w[0]);
    if (n.max_rep != kUnbounded && w[1] >= n.max_rep) return false;
    const bool more = regex_atom_at(st, n, k);
    const int32_t next = more ? static_cast<int32_t>(k + regex_atom_step(st, n, k)) : w[0];
    if (rec != nullptr) {
        const int32_t first = n.min_rep > 0 ? w[2] : w[2] + 1;   // the first end itself takes nothing
        const BtRun run = regex_run_load(rec);
        const bool tried = more && next >= run.low && next <= run.high;
        if (tried || (!more && w[0] >= first)) {
            const int32_t high = tried ? run.high : w[0];
            regex_run_store(rec, first < next ? first : next, high);
            return false;
        }
    }
    if (!more) return false;
    if (n.lazy == kLazyOnce && n.max_rep == kUnbounded && !regex_lazy_first(cp, st, node_i, next)) return false;
    w[0] = next;
    w[1] += 1;
    return true;
}

// Take back the start of a repetition at `w`: the loop's state, and from the
// second repetition on the capture, which was the repetition that ended there.
BOLT_FORCE_INLINE void regex_loop_undo(MatchState* st, const Node& gs, uint16_t loop_i, const int32_t* w) noexcept {
    assert(st != nullptr && st->loops != nullptr && w != nullptr);
    assert(gs.kind == NodeKind::GroupStart);
    BtLoop* lp = &st->loops[loop_i];
    if (gs.group_id > 0 && lp->count > 1) {
        st->mr->g_start[gs.group_id] = w[2];
        st->mr->g_end[gs.group_id] = w[0];
    }
    lp->count = w[1];
    lp->start = w[2];
}

// Fail back to the newest choice point: undo what came after it and set
// *pc / *pos to its next alternative. False when none is left or the budget
// ran out.
template <RegexWay Way>
inline bool regex_backtrack(const CompiledPattern* cp, MatchState* st, uint16_t* pc,
                            int32_t* pos) noexcept {
    assert(cp != nullptr && st != nullptr && pc != nullptr && pos != nullptr);
    assert(st->sp >= 0 && st->sp <= st->cap);
    while (st->n_tags > 0) {   // bounded: every pass pops, or spends a step and returns
        if (st->steps_left <= 0) return false;
        const BtKind kind = regex_tag_kind(st->tags[st->n_tags - 1]);
        const uint16_t node = regex_tag_node(st->tags[st->n_tags - 1]);
        const Node& n = cp->nodes[node];
        *pc = static_cast<uint16_t>(node + 1);
        if (kind == BtKind::AtomGreedy) {
            *pos = regex_atom_shorter<Way>(cp, st, node);
            if (*pos < 0) continue;
            return --st->steps_left > 0;
        }
        if (kind == BtKind::AtomLazy) {
            const bool more = regex_atom_longer<Way>(cp, st, node);
            *pos = st->words[st->sp - kBtWords];
            if (more) return --st->steps_left > 0;
        }
        st->sp -= kind >= BtKind::Optional ? kBtFewWords : kBtWords;
        --st->n_tags;
        const int32_t* w = st->words + st->sp;
        switch (kind) {
            case BtKind::AtomGreedy:
            case BtKind::AtomLazy:
                continue;
            case BtKind::LoopExit:
            case BtKind::LoopUndo:
                regex_loop_undo(st, n, node, w);
                if (kind == BtKind::LoopUndo) continue;
                *pos = w[0];
                *pc = static_cast<uint16_t>(n.match_group_end + 1);
                return --st->steps_left > 0;
            case BtKind::LoopBody: {
                *pos = w[0];
                const int32_t count = w[1] + 1;
                return regex_loop_enter(st, node, count, *pos, BtKind::LoopUndo) &&
                       regex_group_open(st, n, *pos, count > 1);
            }
            case BtKind::Optional:
                *pos = w[0];
                if (w[1] != *pc) { *pc = static_cast<uint16_t>(w[1]); return --st->steps_left > 0; }
                return --st->steps_left > 0 && regex_group_open(st, n, *pos, false);
            case BtKind::CapUndo:
                st->mr->g_start[node] = w[0];
                st->mr->g_end[node] = w[1];
                continue;
        }
    }
    return false;
}

// Match the whole pattern at `pos`; on success *out_end is the match's end.
// Between two steps of the budget the loop moves forward through the nodes, so
// it makes at most steps * kMaxNodes passes.
template <RegexWay Way>
BOLT_FORCE_INLINE bool regex_match_at(const CompiledPattern* cp, MatchState* st, int32_t pos,
                           int32_t* out_end) noexcept {
    assert(cp != nullptr && st != nullptr && out_end != nullptr);
    assert(pos >= 0 && pos <= st->len);
    uint16_t pc = 0;
    if (Way != RegexWay::Direct) { st->sp = 0; st->n_tags = 0; }
    while (pc < cp->n_nodes) {
        const Node& n = cp->nodes[pc];
        bool ok = false;
        switch (n.kind) {
            case NodeKind::Char:
                if (n.min_rep == 1 && n.max_rep == 1) {   // a literal byte: no choice to leave
                    ok = pos < st->len && static_cast<uint8_t>(st->text[pos]) == n.ch &&
                         --st->steps_left > 0;
                    ++pos;
                    ++pc;
                    break;
                }
                ok = regex_atom_enter<NodeKind::Char, Way>(cp, st, n, pc, &pos);
                ++pc;
                break;
            case NodeKind::Any:
                ok = regex_atom_enter<NodeKind::Any, Way>(cp, st, n, pc, &pos);
                ++pc;
                break;
            case NodeKind::Class:
                ok = regex_atom_enter<NodeKind::Class, Way>(cp, st, n, pc, &pos);
                ++pc;
                break;
            case NodeKind::AnchorStart:
                ok = pos == 0;
                ++pc;
                break;
            case NodeKind::AnchorEnd:
                ok = pos == st->len ||
                     (n.java != 0 && regex_before_final_terminator(st->text, st->len, pos));
                ++pc;
                break;
            case NodeKind::GroupStart:
                if (n.min_rep == 1 && n.max_rep == 1) {
                    ok = regex_group_open(st, n, pos, false);
                    ++pc;
                } else if (Way == RegexWay::Direct) {
                    assert(false && "a quantified group in a direct pattern");
                } else if (Way != RegexWay::Repeats || !regex_is_loop(n)) {
                    ok = regex_optional_enter(cp, st, pos, &pc);
                } else {
                    const uint16_t loop_i = pc;
                    ok = (n.lazy != kLazyOnce || regex_lazy_first(cp, st, loop_i, pos)) &&
                         regex_loop_choose(cp, st, loop_i, 0, pos, &pc);
                    if (ok && pc == loop_i + 1) ok = regex_group_open(st, n, pos, false);
                }
                break;
            case NodeKind::GroupEnd: {
                if (n.group_id > 0) st->mr->g_end[n.group_id] = pos;
                const uint16_t loop_i = n.match_group_end;
                const Node& gs = cp->nodes[loop_i];
                if (Way != RegexWay::Repeats || !regex_is_loop(gs)) { ok = true; ++pc; break; }
                ok = regex_loop_end(cp, st, loop_i, pos, &pc);
                if (ok && pc == loop_i + 1) ok = regex_group_open(st, gs, pos, true);
                break;
            }
        }
        if (ok) continue;
        if (Way == RegexWay::Direct || !regex_backtrack<Way>(cp, st, &pc, &pos)) return false;
    }
    *out_end = pos;
    return true;
}

// `bits` of the memo (whole words) for each repetition of loop `at` and of the
// ones around it: the first bit, or kRegexNoMemo when they do not fit.
inline uint32_t regex_memo_take(const MatchState* st, uint8_t at, uint64_t bits,
                                uint64_t* used) noexcept {
    assert(st != nullptr && used != nullptr);
    assert(*used <= kRegexMemoBits);
    for (int d = 0; d < kRegexMaxGroupDepth && at != kRegexNoLoop && bits <= kRegexMemoBits; ++d) {
        bits *= st->loops[at].n_counts;
        at = st->loops[at].parent;
    }
    if (*used + bits > kRegexMemoBits) return kRegexNoMemo;
    const uint32_t base = static_cast<uint32_t>(*used);
    *used += bits;
    return base;
}

// st->states with the group at `i` counted in: no more numbers for a group
// than there are positions.
inline int32_t regex_states_max(const MatchState* st, uint8_t i) noexcept {
    assert(st != nullptr && st->loops != nullptr);
    assert(st->states >= 1);
    const uint64_t most = static_cast<uint64_t>(st->len) + 1u;
    uint64_t states = 1;
    for (int d = 0; d < kRegexMaxGroupDepth && i != kRegexNoLoop; ++d) {
        states *= st->loops[i].n_counts < most ? st->loops[i].n_counts : most;
        if (states >= kRegexMaxStates) return kRegexMaxStates;
        i = st->loops[i].parent;
    }
    return states > static_cast<uint64_t>(st->states) ? static_cast<int32_t>(states) : st->states;
}

// State numbers in `seen` for the group at `i`: one per repetition it must have
// and one for all others, for each repetition of the groups around it. The
// first, or kRegexNoMemo when a slot cannot hold them.
inline uint32_t regex_seen_take(const CompiledPattern* cp, const MatchState* st, uint8_t i,
                                uint64_t* used) noexcept {
    assert(cp != nullptr && st != nullptr && used != nullptr);
    assert(regex_is_loop(cp->nodes[i]));
    constexpr uint64_t kStates = uint64_t{1} << (32u - kBtCountBits);
    uint64_t states = cp->nodes[i].min_rep > 1 ? cp->nodes[i].min_rep : 1u;
    uint8_t at = st->loops[i].parent;
    for (int d = 0; d < kRegexMaxGroupDepth && at != kRegexNoLoop && states <= kStates; ++d) {
        states *= st->loops[at].n_counts;
        at = st->loops[at].parent;
    }
    if (*used + states > kStates) return kRegexNoMemo;
    const uint32_t base = static_cast<uint32_t>(*used);
    *used += states;
    return base;
}

// The memo of the repeated group at `i`: bits, or `seen` when they do not fit
// or most of its repetition numbers are interchangeable. Those of a body that
// may match "" before it takes text (nullable == 1) are not: repetition c + 1
// at the position of c starts while c is still being tried, so `seen` lets it
// pass, and inside another counted group those chains multiply. A bit per
// repetition number tries each once.
inline void regex_loop_share(const CompiledPattern* cp, MatchState* st, uint8_t i, uint64_t bits_per_state,
                             uint64_t* used, uint64_t* seen_used) noexcept {
    assert(cp != nullptr && st != nullptr && used != nullptr && seen_used != nullptr);
    assert(cp->nodes[i].max_rep > 1);
    const Node& n = cp->nodes[i];
    BtLoop* lp = &st->loops[i];
    // (x)*? is one choice, on entry and after each repetition, unless x can
    // be empty: then RE2 reads it as (x+?)??, whose entry is a choice of its own.
    if (n.lazy == kLazyOnce && n.max_rep == kUnbounded && n.nullable == 0) {
        lp->memo_base = lp->entry_base;
        return;
    }
    const bool may_forget = cp->lazy_once == 0;   // a kLazyOnce mark needs the exact memo of the groups around it
    const bool alike = n.max_rep != kUnbounded && n.max_rep - n.min_rep >= kRegexSeenMinCounts && n.nullable != 1;
    if (!may_forget || !alike) lp->memo_base = regex_memo_take(st, i, bits_per_state, used);
    if (may_forget && lp->memo_base == kRegexNoMemo) lp->seen_base = regex_seen_take(cp, st, i, seen_used);
}

// The loops of `cp`, without shares of the memo yet: outer groups come first.
inline void regex_loops_reset(const CompiledPattern* cp, MatchState* st) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(st->loops != nullptr && st->states == 1);
    for (uint64_t left = cp->memo_nodes; left != 0; left &= left - 1u) {
        const uint8_t i = static_cast<uint8_t>(bolt_ctz64(left));
        const Node& n = cp->nodes[i];
        BtLoop* lp = &st->loops[i];
        *lp = BtLoop{kRegexNoMemo, kRegexNoMemo, kRegexNoMemo, 1u, 0, 0, cp->outer[i]};
        if (n.kind != NodeKind::GroupStart || !regex_is_loop(n)) continue;
        lp->n_counts = static_cast<uint32_t>(n.max_rep == kUnbounded ? regex_loop_floor(n) : n.max_rep);
        st->states = regex_states_max(st, i);
    }
}

// Clear the slots of `seen` a text of this length can use.
inline void regex_seen_clear(MatchState* st, uint64_t states) noexcept {
    assert(st != nullptr && st->seen != nullptr);
    assert(states > 0);
    const uint64_t want = (static_cast<uint64_t>(st->len) + 1u) * (states < kRegexSeenSlots ? states : kRegexSeenSlots);
    uint32_t slots = 64u;
    while (slots < kRegexSeenSlots && slots < want) slots *= 2u;
    st->seen_mask = slots - 1u;
    std::memset(st->seen, 0, slots * sizeof(uint64_t));
}

// Hand out the memo for a text of n bytes and clear it. What does not fit goes
// without (its states are then only bounded by the step budget).
//
// With a kLazyOnce choice in the pattern, a group must take its share before
// the lazy atoms inside it: their marks are right only while a repetition that
// comes back to a position is refused, so shares may run out from the inside
// only. Without one, the small records of the runs go first, but for those of
// an atom with one end to try, which go last.
inline void regex_loops_init(const CompiledPattern* cp, MatchState* st) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(st->loops != nullptr && st->memo != nullptr);
    regex_loops_reset(cp, st);
    const uint64_t bits_per_state = (static_cast<uint64_t>(st->len) + 64u) / 64u * 64u;   // whole words
    uint64_t used = 0;
    uint64_t seen_used = 0;
    const bool ordered = cp->lazy_once != 0;
    const uint32_t passes = ordered ? 1u : 3u;
    uint64_t left = cp->memo_nodes;
    for (uint32_t pass = 0; pass < passes;) {   // bounded: takes one node a time, passes * kMaxNodes in all
        if (left == 0) { left = cp->memo_nodes; ++pass; continue; }
        const uint8_t i = static_cast<uint8_t>(bolt_ctz64(left));
        left &= left - 1u;
        const Node& n = cp->nodes[i];
        BtLoop* lp = &st->loops[i];
        const uint8_t outer = lp->parent;
        if (n.lazy == kLazyOnce) {
            lp->entry_base = regex_memo_take(st, outer, bits_per_state, &used);
            assert(lp->entry_base == kRegexNoMemo || outer == kRegexNoLoop || cp->nodes[outer].max_rep <= 1 ||
                   st->loops[outer].memo_base != kRegexNoMemo);
        }
        const bool run = regex_is_atom(n) && n.max_rep == kUnbounded && outer != kRegexNoLoop;
        if (run && (ordered || pass == (cp->next[i].alone != 0 ? 2u : 0u))) lp->memo_base = regex_memo_take(st, outer, 64u, &used);
        // (x)? repeats nothing: a failed end is only ever reached again through
        // an enclosing loop, which has its own share.
        const bool group = n.kind == NodeKind::GroupStart && n.max_rep > 1;
        if (group && (ordered || pass == 1u)) regex_loop_share(cp, st, i, bits_per_state, &used, &seen_used);
    }
    std::memset(st->memo, 0, static_cast<size_t>(used / 64u) * sizeof(uint64_t));
    if (seen_used > 0) regex_seen_clear(st, seen_used);
}

// Steps every start position may take.
BOLT_FORCE_INLINE int32_t regex_step_budget(const MatchState* st) noexcept {
    assert(st != nullptr && st->len >= 0);
    static_assert(kRegexMinStepBudget + kRegexMaxCountedSteps < INT32_MAX);
    constexpr int64_t kMost = INT32_MAX - kRegexMaxCountedSteps;
    const int64_t steps = kRegexMinStepBudget + (static_cast<int64_t>(st->len) + 1) * kMaxStepsPerByte;
    return static_cast<int32_t>(steps < kMost ? steps : kMost);
}

// Steps on top, shared by all starts, for the repetition numbers a pattern
// tells apart: states x counts x length.
inline int32_t regex_counted_steps(const MatchState* st) noexcept {
    assert(st != nullptr && st->len >= 0);
    assert(st->states >= 1 && st->states <= kRegexMaxStates);
    if (st->states == 1) return 0;
    const int64_t steps = (static_cast<int64_t>(st->len) + 1) * st->states * kRegexStepsPerState;
    return static_cast<int32_t>(steps < kRegexMaxCountedSteps ? steps : kRegexMaxCountedSteps);
}

// regex_next_start for a pattern that does not begin with an atom. One that
// begins with '$' has no start further from the end than the longest line
// terminator, which Java's '$' also matches before.
BOLT_FORCE_INLINE int32_t regex_next_start_any(const CompiledPattern* cp, const char* text, int32_t n,
                                               int32_t from) noexcept {
    assert(cp->first_atom == kRegexNoNode || cp->first_atom == kRegexEndFirst);
    assert(cp->anchored == 0 || from == 0);
    constexpr int32_t kTerminator = 3;   // bytes of U+2028
    if (cp->first_atom == kRegexEndFirst && n - from > kTerminator) {
        if (cp->anchored != 0) return -1;
        from = n - kTerminator;
    }
    while (from > 0 && from < n && utf8::utf8_is_cont(static_cast<uint8_t>(text[from]))) ++from;   // bounded: n
    return from <= n ? from : -1;
}

// The first start from `from` on where a match can begin, or -1.
BOLT_FORCE_INLINE int32_t regex_next_start(const CompiledPattern* cp, const char* text, int32_t n,
                                           int32_t from) noexcept {
    assert(cp != nullptr);
    assert(from >= 0);
    if (cp->anchored != 0 && from > 0) return -1;   // '^' can only match at position 0
    if (cp->first_atom >= kMaxNodes) return regex_next_start_any(cp, text, n, from);
    MatchState at{};
    at.text = text;
    at.len = n;
    const Node& first = cp->nodes[cp->first_atom];
    for (int32_t start = from; start <= n; ++start) {
        const bool inside = start > 0 && start < n && utf8::utf8_is_cont(static_cast<uint8_t>(text[start]));
        if (!inside && regex_atom_at(&at, first, static_cast<uint32_t>(start))) return start;
        if (cp->anchored != 0) return -1;
    }
    return -1;
}

// Try every start from `start` on, itself one a match can begin at; the first
// match is the leftmost one. Exhausting one start's step budget stops the
// search with out->exhausted set: a later start's match would not be the
// leftmost.
template <RegexWay Way>
BOLT_FORCE_INLINE bool regex_scan(const CompiledPattern* cp, MatchState* st, int32_t start) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(start >= 0 && start <= st->len);
    MatchResult* out = st->mr;
    static_assert(kRegexMinStepBudget > kMaxNodes);   // a direct match passes each node once
    const int32_t budget = Way == RegexWay::Direct ? kRegexMinStepBudget : regex_step_budget(st);
    int32_t counted = Way == RegexWay::Repeats ? regex_counted_steps(st) : 0;
    do {
        st->steps_left = budget + counted;
        int32_t end_pos = 0;
        if (regex_match_at<Way>(cp, st, start, &end_pos)) {
            assert(end_pos >= start && end_pos <= st->len);
            out->matched = true;
            out->g_start[0] = start;
            out->g_end[0]   = end_pos;
            return true;
        }
        for (int g = 1; g <= cp->n_groups; ++g) { out->g_start[g] = -1; out->g_end[g] = -1; }
        if (st->steps_left <= 0) { out->exhausted = true; return false; }
        if (st->steps_left < counted) counted = st->steps_left;   // this start used some of them
        start = regex_next_start(cp, st->text, st->len, start + 1);
    } while (start >= 0);
    return false;
}

// The working memory of a pattern with a group that can repeat, in its own
// frame so that other patterns do not carry it.
BOLT_NOINLINE inline bool regex_scan_repeats(const CompiledPattern* cp, MatchState* st,
                                           int32_t start) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(cp->n_repeats > 0 && cp->n_loops >= cp->n_repeats);
    int32_t  words[kRegexStackWords];
    uint16_t tags[kRegexStackWords / kBtFewWords];
    BtLoop   loops[kMaxNodes];
    uint64_t memo[kRegexMemoBits / 64u];
    uint64_t seen[kRegexSeenSlots];
    st->words = words;
    st->tags = tags;
    st->cap = kRegexStackWords;
    st->loops = loops;
    st->memo = memo;
    st->seen = seen;
    regex_loops_init(cp, st);
    return regex_scan<RegexWay::Repeats>(cp, st, start);
}

BOLT_NOINLINE inline bool regex_scan_direct(const CompiledPattern* cp, const char* text, int32_t n,
                                            int32_t start, MatchResult* out) noexcept {
    assert(cp != nullptr && out != nullptr);
    assert(cp->direct != 0 && cp->n_loops == 0);
    MatchState st;   // the stack and the memo stay unset: this way has none
    st.text = text;
    st.len = n;
    st.mr = out;
    st.undo_caps = false;
    return regex_scan<RegexWay::Direct>(cp, &st, start);
}

// Every node of a pattern without a repeated group is passed at most once: an atom leaves
// one entry, a group (two nodes) two, so the stack cannot fill.
BOLT_NOINLINE inline bool regex_scan_choices(const CompiledPattern* cp, MatchState* st, int32_t start) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(cp->n_repeats == 0 && cp->lazy_once == 0);
    int32_t  words[kMaxNodes * kBtWords];
    uint16_t tags[kMaxNodes];
    st->words = words;
    st->tags = tags;
    st->cap = kMaxNodes * kBtWords;
    return regex_scan<RegexWay::Choices>(cp, st, start);
}

// Find the leftmost match of `cp` that starts at or after byte `from` of
// text[0..n) (`^` holds at byte 0 only). Fills `*out`; false with
// out->exhausted set when the search ran out of its bounds.
inline bool regex_search_from(const CompiledPattern* cp, const char* text,
                              int32_t n, int32_t from, MatchResult* out) noexcept {
    assert(cp != nullptr && out != nullptr);
    assert(n >= 0 && from >= 0 && from <= n);
    out->matched = false;
    out->exhausted = false;
    std::memset(out->g_start, 0xFF, sizeof(out->g_start));   // all -1
    std::memset(out->g_end, 0xFF, sizeof(out->g_end));
    const int32_t start = regex_next_start(cp, text, n, from);
    if (start < 0) return false;
    if (cp->direct != 0) return regex_scan_direct(cp, text, n, start, out);
    MatchState st{};
    st.text = text;
    st.len = n;
    st.mr = out;
    st.states = 1;
    st.undo_caps = cp->n_loops > 0;
    return cp->n_repeats > 0 ? regex_scan_repeats(cp, &st, start) : regex_scan_choices(cp, &st, start);
}

inline bool regex_search(const CompiledPattern* cp, const char* text,
                         int32_t n, MatchResult* out) noexcept {
    return regex_search_from(cp, text, n, 0, out);
}
