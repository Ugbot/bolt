// bolt_regex_follow.inc — what can come after each node of a compiled pattern
// (included by bolt_regex.h, inside namespace bolt::kernels::regex).
//
// The matcher skips every end of an atom whose next byte cannot continue the
// match: `(\w+)=` never gives a character back, `(.*)/` gives back to the last
// '/' in one pass. Sets are supersets (counts and captures are ignored), so
// only ends that fail are skipped.

inline void regex_set_add(RegexNext* s, uint32_t lo, uint32_t hi) noexcept {
    assert(s != nullptr);
    assert(lo <= hi && hi < 128u);
    for (uint32_t w = 0; w < 2u; ++w) {
        const uint32_t first = w * 64u, last = first + 63u;
        if (hi < first || lo > last) continue;
        const uint32_t from = lo > first ? lo - first : 0u;
        const uint32_t to = hi < last ? hi - first : 63u;
        s->ascii[w] |= (~uint64_t{0} << from) & (~uint64_t{0} >> (63u - to));
    }
}

inline void regex_set_any(RegexNext* s) noexcept {
    assert(s != nullptr);
    assert(s->alone == 0);
    s->ascii[0] = s->ascii[1] = ~uint64_t{0};
    s->high = 1;
    s->at_end = 1;
}

// Add the first bytes of the characters atom `n` matches.
inline void regex_set_atom(RegexNext* s, const Node& n) noexcept {
    assert(s != nullptr);
    assert(regex_is_atom(n));
    if (n.kind == NodeKind::Char) {
        if (n.ch >= 0x80u) s->high = 1;
        else regex_set_add(s, n.ch, n.ch);
        return;
    }
    RegexNext own{};
    if (n.kind == NodeKind::Any) {
        regex_set_add(&own, '\n', '\n');
    } else {
        for (uint8_t r = 0; r < n.n_ranges; ++r) regex_set_add(&own, n.ranges[r].lo, n.ranges[r].hi);
    }
    const bool others = n.kind == NodeKind::Any || n.negate != 0;   // class members are ASCII
    s->ascii[0] |= others ? ~own.ascii[0] : own.ascii[0];
    s->ascii[1] |= others ? ~own.ascii[1] : own.ascii[1];
    if (others) s->high = 1;
}

// Add the nodes that come right after `j` without consuming text to *todo;
// false when the end of the pattern is one of them.
inline bool regex_next_nodes(const CompiledPattern* cp, uint16_t j, uint64_t* todo) noexcept {
    assert(cp != nullptr && todo != nullptr);
    assert(j < cp->n_nodes);
    static_assert(kMaxNodes <= 64);
    const Node& n = cp->nodes[j];
    uint32_t other = kMaxNodes;   // the way round the next node, if there is one
    if (n.kind == NodeKind::GroupStart && n.min_rep == 0) other = n.match_group_end + 1u;
    if (n.kind == NodeKind::GroupEnd && cp->nodes[n.match_group_end].max_rep > 1) other = n.match_group_end + 1u;
    const bool consumes = regex_is_atom(n) && n.min_rep > 0;
    if ((!consumes && j + 1u >= cp->n_nodes) || other == cp->n_nodes) return false;
    if (!consumes) *todo |= uint64_t{1} << (j + 1u);
    if (other < cp->n_nodes) *todo |= uint64_t{1} << other;
    return true;
}

// What can follow atom `i`: the first bytes of everything reachable after it.
// Bounded: each node is visited once.
inline RegexNext regex_next_of(const CompiledPattern* cp, uint16_t i) noexcept {
    assert(cp != nullptr);
    assert(i < cp->n_nodes && regex_is_atom(cp->nodes[i]));
    RegexNext s{};
    uint64_t seen = 0;
    uint64_t todo = 0;
    if (i + 1u < cp->n_nodes) todo = uint64_t{1} << (i + 1u);
    else regex_set_any(&s);
    while (todo != 0) {
        const uint16_t j = static_cast<uint16_t>(bolt_ctz64(todo));
        const Node& n = cp->nodes[j];
        seen |= uint64_t{1} << j;
        if (n.kind == NodeKind::AnchorEnd) {
            s.at_end = 1;
            if (n.java != 0) {   // before a final \n, \r, U+0085, U+2028 or U+2029
                regex_set_add(&s, '\n', '\n');
                regex_set_add(&s, '\r', '\r');
                s.high = 1;
            }
            todo &= ~seen;
            continue;
        }
        if (regex_is_atom(n)) regex_set_atom(&s, n);
        if (n.kind == NodeKind::AnchorStart || !regex_next_nodes(cp, j, &todo)) {
            regex_set_any(&s);
            break;
        }
        todo &= ~seen;
    }
    RegexNext own{};
    regex_set_atom(&own, cp->nodes[i]);
    s.alone = ((s.ascii[0] & own.ascii[0]) | (s.ascii[1] & own.ascii[1])) == 0 && (s.high & own.high) == 0;
    return s;
}

// True when nothing after node `i` can fail: only the ends of plain groups.
inline bool regex_is_last(const CompiledPattern* cp, uint16_t i) noexcept {
    assert(cp != nullptr);
    assert(i < cp->n_nodes);
    for (uint16_t j = static_cast<uint16_t>(i + 1); j < cp->n_nodes; ++j) {
        if (cp->nodes[j].kind != NodeKind::GroupEnd) return false;
    }
    return true;
}

// The nodes that can have a share of the matcher's memo (repeated groups,
// unbounded atoms, kLazyOnce choices) and the repeated group around each.
inline void regex_compile_loops(CompiledPattern* cp) noexcept {
    assert(cp != nullptr);
    assert(cp->n_repeats > 0 && cp->memo_nodes == 0);
    uint8_t outer = kRegexNoNode;
    for (uint8_t i = 0; i < cp->n_nodes; ++i) {
        const Node& n = cp->nodes[i];
        cp->outer[i] = outer;
        const bool loop = n.kind == NodeKind::GroupStart && n.max_rep > 1;
        const bool run = regex_is_atom(n) && n.max_rep == kUnbounded;
        if (loop || run || n.lazy == kLazyOnce) cp->memo_nodes |= uint64_t{1} << i;
        if (loop) outer = i;
        if (n.kind == NodeKind::GroupEnd && cp->nodes[n.match_group_end].max_rep > 1) {
            outer = cp->outer[n.match_group_end];
        }
    }
}

// Last pass of the compiler: next[] of each atom with a choice of lengths, the
// atom every match begins with (kRegexEndFirst for '$', kRegexNoNode when it
// can begin otherwise), and whether a match ever needs a choice point.
inline void regex_compile_next(CompiledPattern* cp) noexcept {
    assert(cp != nullptr);
    assert(cp->n_nodes <= kMaxNodes);
    cp->first_atom = kRegexNoNode;
    cp->anchored = cp->n_nodes > 0 && cp->nodes[0].kind == NodeKind::AnchorStart;
    cp->direct = cp->n_loops == 0;
    if (cp->n_repeats > 0) regex_compile_loops(cp);
    bool leading = true;
    for (uint8_t i = 0; i < cp->n_nodes; ++i) {
        const Node& n = cp->nodes[i];
        const bool atom = regex_is_atom(n);
        if (leading && atom && n.min_rep > 0) cp->first_atom = i;
        if (leading && n.kind == NodeKind::AnchorEnd) cp->first_atom = kRegexEndFirst;
        leading = leading && (n.kind == NodeKind::AnchorStart || (n.kind == NodeKind::GroupStart && n.min_rep > 0));
        if (!atom || n.min_rep == n.max_rep) continue;
        cp->next[i] = regex_next_of(cp, i);
        if (cp->next[i].alone == 0 && !regex_is_last(cp, i)) cp->direct = 0;
    }
}
