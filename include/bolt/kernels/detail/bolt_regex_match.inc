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
//   steps   one per atom end and group repetition tried, per start position;
//   stack   kRegexMaxChoicePoints entries;
//   memo    kRegexMemoBits, for what is known to fail: per repeated group the
//           (repetition number, position) pairs, per unbounded atom the ends of
//           its current run. Without it nested repeats are exponential.

// What a stack entry does when the match fails back to it.
enum class BtKind : uint8_t {
    AtomGreedy = 0,   // give one repetition back: pos = current end, a = shortest end, b = longest
    AtomLazy   = 1,   // take one more repetition: pos = current end, a = repetitions, b = first end
    LoopExit   = 2,   // undo a repetition's start at pos (a = count, b = start before), leave the group
    LoopBody   = 3,   // take one more repetition of the group from pos, a = repetitions so far
    LoopUndo   = 4,   // undo a repetition's start, keep failing
    CapUndo    = 5,   // restore group `node` to [a, b), keep failing
};

struct BtEntry {
    int32_t pos;
    int32_t a;
    int32_t b;
    uint8_t node;
    BtKind  kind;
};

// A group with a quantifier, or an atom with a share of the memo, resolved once per search.
struct BtLoop {
    uint32_t memo_base;    // first memo bit, or kRegexNoMemo; of an atom: its BtRun records
    uint32_t entry_base;   // kLazyOnce: first memo bit of the choice on entry
    uint32_t n_counts;     // repetition numbers told apart
    int32_t  count;        // repetitions entered
    int32_t  start;        // where the current one began
    uint8_t  parent;       // enclosing loop's GroupStart node, or kRegexNoLoop
};

constexpr uint32_t kRegexNoMemo = 0xFFFFFFFFu;
constexpr uint8_t  kRegexNoLoop = 0xFFu;

// A loop of a pattern without repeats: no share of the memo, nothing around it.
constexpr BtLoop kRegexLoopAlone{kRegexNoMemo, kRegexNoMemo, 1u, 0, 0, kRegexNoLoop};

struct MatchState {
    const char*  text;
    int32_t      len;
    int32_t      steps_left;      // backtracking budget (Tiger Style bound)
    MatchResult* mr;
    BtEntry*     stack;
    int32_t      sp;
    int32_t      cap;
    BtLoop*      loops;           // by GroupStart node; null without a quantified group
    uint64_t*    memo;            // null when no group can repeat
};

// False (and the search exhausted) when the stack is full.
BOLT_FORCE_INLINE bool regex_push(MatchState* st, BtKind kind, uint16_t node,
                                  int32_t pos, int32_t a, int32_t b) noexcept {
    assert(st != nullptr && st->stack != nullptr);
    assert(node < kMaxNodes);
    if (BOLT_UNLIKELY(st->sp >= st->cap)) { st->steps_left = 0; return false; }
    st->stack[st->sp++] = BtEntry{pos, a, b, static_cast<uint8_t>(node), kind};
    return true;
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
    return gs.min_rep != 1 || gs.max_rep != 1;
}

// '(': open the capture. In a pattern with loops the old bounds go on the
// stack, since the match may end with them after failing back; not from the
// second repetition of a loop on, where they are the repetition before
// (regex_loop_undo).
BOLT_FORCE_INLINE bool regex_group_open(MatchState* st, const Node& gs, int32_t pos,
                                        bool again) noexcept {
    assert(st != nullptr && gs.kind == NodeKind::GroupStart);
    assert(gs.group_id < kMaxGroups);
    if (gs.group_id == 0) return true;
    MatchResult* mr = st->mr;
    if (st->loops != nullptr && !again &&
        !regex_push(st, BtKind::CapUndo, gs.group_id, 0, mr->g_start[gs.group_id], mr->g_end[gs.group_id])) {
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

// ')' of a repeated group. An empty repetition cannot help a later one along,
// and the engines differ in the captures it leaves. Java: it is kept and ends
// the group. RE2: each of the counted copies may be empty, but past them x+
// drops an empty repetition ((a*)+ on "aa" captures "aa" in RE2, "" in Java).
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
    if (gs.java != 0) { *pc = after; return true; }
    if (gs.max_rep == kUnbounded && count >= regex_loop_floor(gs)) {
        *pc = after;
        return count == regex_loop_floor(gs);
    }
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

BOLT_FORCE_INLINE uint64_t* regex_run_record(const CompiledPattern* cp, MatchState* st,
                                             uint16_t node_i) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(node_i < cp->n_nodes);
    if (st->memo == nullptr || cp->nodes[node_i].max_rep != kUnbounded) return nullptr;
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

// The longest end of a greedy run [pos, high) not tried yet, at least k_min, and
// note it as tried. -1 when none is left.
inline int32_t regex_run_untried(MatchState* st, uint64_t* rec, int32_t pos, int32_t k_min,
                                 int32_t high) noexcept {
    assert(st != nullptr && rec != nullptr);
    assert(pos <= k_min && k_min <= high && pos < high);
    const BtRun run = regex_run_load(rec);
    int32_t k = high;
    if (run.high == high) {
        if (run.low <= k_min) return k_min == pos ? pos : -1;   // taking nothing is not an end of the run
        k = static_cast<int32_t>(utf8::utf8_unit_start_before(st->text, static_cast<uint32_t>(k_min),
                                                              static_cast<uint32_t>(run.low)));
    }
    if (k > pos) regex_run_store(rec, k, high);
    return k;
}

// The longest run of at most `want` characters the atom matches from byte k:
// its end, with *reps characters in it and *k_min the end of the first min_rep.
template <NodeKind Kind>
BOLT_FORCE_INLINE uint32_t regex_atom_run(const MatchState* st, const Node& n, uint32_t k,
                                          int32_t want, int32_t* reps, uint32_t* k_min) noexcept {
    assert(st != nullptr && reps != nullptr && k_min != nullptr);
    assert(n.kind == Kind && k <= static_cast<uint32_t>(st->len));
    const char* BOLT_RESTRICT text = st->text;
    const uint32_t len = static_cast<uint32_t>(st->len);
    const int32_t least = n.min_rep;
    int32_t done = 0;
    uint32_t shortest = k;
    while (done < want && k < len) {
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

// Run an atom forward from *pos: to its longest repetition (its shortest when
// lazy), leaving a choice point when there is another length to try.
template <NodeKind Kind>
BOLT_FORCE_INLINE bool regex_atom_enter(const CompiledPattern* cp, MatchState* st, const Node& n,
                                        uint16_t node_i, int32_t* pos) noexcept {
    assert(cp != nullptr && st != nullptr && pos != nullptr);
    assert(*pos >= 0 && *pos <= st->len);
    if (BOLT_UNLIKELY(n.lazy == kLazyOnce) && !regex_lazy_first(cp, st, node_i, *pos)) return false;
    const int32_t from = *pos;
    uint64_t* rec = BOLT_UNLIKELY(st->memo != nullptr) ? regex_run_record(cp, st, node_i) : nullptr;
    if (rec != nullptr) {
        const BtRun run = regex_run_load(rec);
        if (from >= run.low && from < run.high) {   // inside the tried tail: every end past `from` fails
            return n.min_rep == 0 && --st->steps_left > 0;
        }
    }
    const int32_t want = n.lazy != 0 ? n.min_rep : (n.max_rep == kUnbounded ? INT32_MAX : n.max_rep);
    int32_t reps = 0;
    uint32_t k_min = 0;
    const int32_t high = static_cast<int32_t>(
        regex_atom_run<Kind>(st, n, static_cast<uint32_t>(from), want, &reps, &k_min));
    if (reps < n.min_rep) return false;
    if (--st->steps_left <= 0) return false;
    *pos = high;
    if (n.lazy != 0) {
        if (n.max_rep == n.min_rep) return true;
        return regex_push(st, BtKind::AtomLazy, node_i, high, reps, high);
    }
    if (high == from) return true;
    if (rec != nullptr) {
        *pos = regex_run_untried(st, rec, from, static_cast<int32_t>(k_min), high);
        if (*pos < 0) return false;
    }
    if (*pos == static_cast<int32_t>(k_min)) return true;
    return regex_push(st, BtKind::AtomGreedy, node_i, *pos, static_cast<int32_t>(k_min), high);
}

// The next end of a greedy atom, one character shorter; pops the entry with the
// last one.
BOLT_FORCE_INLINE int32_t regex_atom_shorter(const CompiledPattern* cp, MatchState* st, BtEntry* e) noexcept {
    assert(cp != nullptr && st != nullptr && e != nullptr);
    assert(e == &st->stack[st->sp - 1] && e->pos > e->a);
    uint32_t k = static_cast<uint32_t>(e->pos) - 1u;
    if (static_cast<uint8_t>(st->text[k]) >= 0x80u) {
        k = utf8::utf8_unit_start_before(st->text, static_cast<uint32_t>(e->a), k + 1u);
    }
    const int32_t end = static_cast<int32_t>(k);
    e->pos = end;
    if (BOLT_UNLIKELY(st->memo != nullptr) &&
        (end > e->a || cp->nodes[e->node].min_rep > 0)) {   // else it takes nothing: not an end of the run
        uint64_t* rec = regex_run_record(cp, st, e->node);
        if (rec != nullptr) regex_run_store(rec, end, e->b);
    }
    if (end <= e->a) --st->sp;
    return end;
}

// Take one more character with a lazy atom. False when there is none, the
// quantifier is used up, or this end and the longer ones were tried before.
inline bool regex_atom_longer(const CompiledPattern* cp, MatchState* st, BtEntry* e) noexcept {
    assert(cp != nullptr && st != nullptr && e != nullptr);
    assert(e == &st->stack[st->sp - 1]);
    const Node& n = cp->nodes[e->node];
    const uint32_t k = static_cast<uint32_t>(e->pos);
    if (n.max_rep != kUnbounded && e->a >= n.max_rep) return false;
    uint64_t* rec = regex_run_record(cp, st, e->node);
    const bool more = regex_atom_at(st, n, k);
    const int32_t next = more ? static_cast<int32_t>(k + regex_atom_step(st, n, k)) : e->pos;
    if (rec != nullptr) {
        const int32_t first = n.min_rep > 0 ? e->b : e->b + 1;   // b itself takes nothing
        const BtRun run = regex_run_load(rec);
        const bool tried = more && next >= run.low && next <= run.high;
        if (tried || (!more && e->pos >= first)) {
            const int32_t high = tried ? run.high : e->pos;
            regex_run_store(rec, first < next ? first : next, high);
            return false;
        }
    }
    if (!more) return false;
    if (n.lazy == kLazyOnce && n.max_rep == kUnbounded && !regex_lazy_first(cp, st, e->node, next)) return false;
    e->pos = next;
    e->a += 1;
    return true;
}

// Take back the start of a repetition: the loop's state, and from the second
// repetition on the capture, which was the repetition that ended at e.pos.
BOLT_FORCE_INLINE void regex_loop_undo(MatchState* st, const Node& gs, const BtEntry& e) noexcept {
    assert(st != nullptr && st->loops != nullptr);
    assert(gs.kind == NodeKind::GroupStart);
    BtLoop* lp = &st->loops[e.node];
    if (gs.group_id > 0 && lp->count > 1) {
        st->mr->g_start[gs.group_id] = e.b;
        st->mr->g_end[gs.group_id] = e.pos;
    }
    lp->count = e.a;
    lp->start = e.b;
}

// Fail back to the newest choice point: undo what came after it and set
// *pc / *pos to its next alternative. False when none is left or the budget
// ran out.
inline bool regex_backtrack(const CompiledPattern* cp, MatchState* st, uint16_t* pc,
                            int32_t* pos) noexcept {
    assert(cp != nullptr && st != nullptr && pc != nullptr && pos != nullptr);
    assert(st->sp >= 0 && st->sp <= st->cap);
    while (st->sp > 0) {   // bounded: every pass pops, or spends a step and returns
        if (st->steps_left <= 0) return false;
        BtEntry* e = &st->stack[st->sp - 1];
        const Node& n = cp->nodes[e->node];
        *pos = e->pos;
        *pc = static_cast<uint16_t>(e->node + 1);
        switch (e->kind) {
            case BtKind::AtomGreedy:
                *pos = regex_atom_shorter(cp, st, e);
                return --st->steps_left > 0;
            case BtKind::AtomLazy:
                if (!regex_atom_longer(cp, st, e)) { --st->sp; continue; }
                *pos = e->pos;
                return --st->steps_left > 0;
            case BtKind::LoopExit:
            case BtKind::LoopUndo:
                --st->sp;
                regex_loop_undo(st, n, *e);
                if (e->kind == BtKind::LoopUndo) continue;
                *pc = static_cast<uint16_t>(n.match_group_end + 1);
                return --st->steps_left > 0;
            case BtKind::LoopBody: {
                const uint16_t loop_i = e->node;
                const int32_t count = e->a + 1;
                --st->sp;
                return regex_loop_enter(st, loop_i, count, *pos, BtKind::LoopUndo) &&
                       regex_group_open(st, n, *pos, count > 1);
            }
            case BtKind::CapUndo:
                --st->sp;
                st->mr->g_start[e->node] = e->a;
                st->mr->g_end[e->node] = e->b;
                continue;
        }
    }
    return false;
}

// Match the whole pattern at `pos`; on success *out_end is the match's end.
// Between two steps of the budget the loop moves forward through the nodes, so
// it makes at most steps * kMaxNodes passes.
inline bool regex_match_at(const CompiledPattern* cp, MatchState* st, int32_t pos,
                           int32_t* out_end) noexcept {
    assert(cp != nullptr && st != nullptr && out_end != nullptr);
    assert(pos >= 0 && pos <= st->len);
    uint16_t pc = 0;
    st->sp = 0;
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
                ok = regex_atom_enter<NodeKind::Char>(cp, st, n, pc, &pos);
                ++pc;
                break;
            case NodeKind::Any:
                ok = regex_atom_enter<NodeKind::Any>(cp, st, n, pc, &pos);
                ++pc;
                break;
            case NodeKind::Class:
                ok = regex_atom_enter<NodeKind::Class>(cp, st, n, pc, &pos);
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
                if (regex_is_loop(n)) {
                    const uint16_t loop_i = pc;
                    if (st->memo == nullptr) st->loops[pc] = kRegexLoopAlone;
                    ok = (n.lazy != kLazyOnce || regex_lazy_first(cp, st, loop_i, pos)) &&
                         regex_loop_choose(cp, st, loop_i, 0, pos, &pc);
                    if (ok && pc == loop_i + 1) ok = regex_group_open(st, n, pos, false);
                } else {
                    ok = regex_group_open(st, n, pos, false);
                    ++pc;
                }
                break;
            case NodeKind::GroupEnd: {
                if (n.group_id > 0) st->mr->g_end[n.group_id] = pos;
                const uint16_t loop_i = n.match_group_end;
                const Node& gs = cp->nodes[loop_i];
                if (!regex_is_loop(gs)) { ok = true; ++pc; break; }
                ok = regex_loop_end(cp, st, loop_i, pos, &pc);
                if (ok && pc == loop_i + 1) ok = regex_group_open(st, gs, pos, true);
                break;
            }
        }
        if (!ok && !regex_backtrack(cp, st, &pc, &pos)) return false;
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

// Resolve the repeated groups of `cp` for a text of n bytes: their nesting and
// their share of the memo, which is cleared. A group whose share does not fit
// goes without (its states are then only bounded by the step budget).
inline void regex_loops_init(const CompiledPattern* cp, MatchState* st) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(st->loops != nullptr && st->memo != nullptr);
    const uint64_t bits_per_state = (static_cast<uint64_t>(st->len) + 64u) / 64u * 64u;   // whole words
    uint64_t used = 0;
    uint8_t  outer = kRegexNoLoop;
    for (uint8_t i = 0; i < cp->n_nodes; ++i) {
        const Node& n = cp->nodes[i];
        if (n.kind == NodeKind::GroupEnd) {
            if (regex_is_loop(cp->nodes[n.match_group_end])) outer = st->loops[n.match_group_end].parent;
            continue;
        }
        const bool loop = n.kind == NodeKind::GroupStart && regex_is_loop(n);
        const bool run = n.kind != NodeKind::GroupStart && n.max_rep == kUnbounded;
        if (!loop && !run && n.lazy != kLazyOnce) continue;
        BtLoop* lp = &st->loops[i];
        *lp = BtLoop{kRegexNoMemo, kRegexNoMemo, 1u, 0, 0, outer};
        if (n.lazy == kLazyOnce) lp->entry_base = regex_memo_take(st, outer, bits_per_state, &used);
        if (run && outer != kRegexNoLoop) lp->memo_base = regex_memo_take(st, outer, 64u, &used);
        if (!loop) continue;
        if (n.max_rep == kUnbounded) {
            lp->n_counts = static_cast<uint32_t>(regex_loop_floor(n));
        } else if (n.max_rep > 0) {
            lp->n_counts = n.max_rep;
        }
        // (x)*? is one choice, on entry and after each repetition, unless x can
        // be empty: then RE2 reads it as (x+?)??, whose entry is a choice of its own.
        const bool one_choice = n.lazy == kLazyOnce && n.max_rep == kUnbounded && n.nullable == 0;
        // (x)? repeats nothing: a failed end is only ever reached again through
        // an enclosing loop, which has its own share.
        if (n.max_rep > 1) lp->memo_base = one_choice ? lp->entry_base : regex_memo_take(st, i, bits_per_state, &used);
        outer = i;
    }
    std::memset(st->memo, 0, static_cast<size_t>(used / 64u) * sizeof(uint64_t));
}

// The atom every match begins with, or null when a match can begin otherwise.
inline const Node* regex_first_atom(const CompiledPattern* cp) noexcept {
    assert(cp != nullptr);
    assert(cp->n_nodes <= kMaxNodes);
    for (uint8_t i = 0; i < cp->n_nodes; ++i) {
        const Node& n = cp->nodes[i];
        if (n.kind == NodeKind::GroupStart && n.min_rep > 0) continue;
        const bool atom = n.kind == NodeKind::Char || n.kind == NodeKind::Any || n.kind == NodeKind::Class;
        return atom && n.min_rep > 0 ? &n : nullptr;
    }
    return nullptr;
}

// Try every start from `from` on; the first match is the leftmost one.
// Exhausting one start's step budget stops the search with out->exhausted set:
// a later start's match would not be the leftmost.
inline bool regex_scan(const CompiledPattern* cp, MatchState* st, int32_t from) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(from >= 0 && from <= st->len);
    MatchResult* out = st->mr;
    const int32_t n = st->len;
    const bool anchored = cp->n_nodes > 0 && cp->nodes[0].kind == NodeKind::AnchorStart;
    const int32_t budget = kRegexMinStepBudget +
        ((n < (INT32_MAX - kRegexMinStepBudget) / kMaxStepsPerByte - 1)
             ? kMaxStepsPerByte * (n + 1)
             : INT32_MAX - kRegexMinStepBudget);
    const Node* first = regex_first_atom(cp);
    for (int32_t start = from; start <= n; ++start) {
        if (start > 0 && start < n &&
            utf8::utf8_is_cont(static_cast<std::uint8_t>(st->text[start]))) {
            continue;   // never begin a match inside a character
        }
        if (first != nullptr && !regex_atom_at(st, *first, static_cast<uint32_t>(start))) continue;
        st->steps_left = budget;
        int32_t end_pos = 0;
        if (regex_match_at(cp, st, start, &end_pos)) {
            assert(end_pos >= start && end_pos <= n);
            out->matched = true;
            out->g_start[0] = start;
            out->g_end[0]   = end_pos;
            return true;
        }
        for (int g = 1; g < kMaxGroups; ++g) { out->g_start[g] = -1; out->g_end[g] = -1; }
        if (st->steps_left <= 0) { out->exhausted = true; return false; }
        if (anchored) break;   // '^' can only match at position 0
    }
    return false;
}

// The working memory of a pattern with a group that can repeat, in its own
// frame so that other patterns do not carry it.
BOLT_NOINLINE inline bool regex_scan_repeats(const CompiledPattern* cp, MatchState* st,
                                           int32_t from) noexcept {
    assert(cp != nullptr && st != nullptr);
    assert(cp->n_repeats > 0 && cp->n_loops >= cp->n_repeats);
    BtEntry  stack[kRegexMaxChoicePoints];
    BtLoop   loops[kMaxNodes];
    uint64_t memo[kRegexMemoBits / 64u];
    st->stack = stack;
    st->cap = kRegexMaxChoicePoints;
    st->loops = loops;
    st->memo = memo;
    regex_loops_init(cp, st);
    return regex_scan(cp, st, from);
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
    for (int g = 0; g < kMaxGroups; ++g) { out->g_start[g] = -1; out->g_end[g] = -1; }
    if (from > 0 && cp->n_nodes > 0 && cp->nodes[0].kind == NodeKind::AnchorStart) return false;
    MatchState st{};
    st.text = text;
    st.len = n;
    st.mr = out;
    if (cp->n_repeats > 0) return regex_scan_repeats(cp, &st, from);
    // Every node is passed at most once: an atom leaves one entry, a group
    // (two nodes) two, so the stack cannot fill.
    BtEntry stack[kMaxNodes];
    BtLoop  loops[kMaxNodes];
    st.stack = stack;
    st.cap = kMaxNodes;
    if (cp->n_loops > 0) st.loops = loops;   // each is set when the match gets to it
    return regex_scan(cp, &st, from);
}

inline bool regex_search(const CompiledPattern* cp, const char* text,
                         int32_t n, MatchResult* out) noexcept {
    return regex_search_from(cp, text, n, 0, out);
}
