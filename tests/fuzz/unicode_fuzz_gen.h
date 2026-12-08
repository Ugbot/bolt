// unicode_fuzz_gen.h — adversarial UTF-8 input generator for the bolt::unicode
// fuzz checks (G2CHK-1363). Test code only.
//
// Builds strings from weighted pieces: random bytes, random scalars from every
// plane, every class of ill-formed sequence (overlongs, surrogates,
// > U+10FFFF, lone continuations, truncated leads), combining runs over 30
// (U+0301, U+0344, U+0345, mixed ccc), long ZWJ emoji chains, Regional
// Indicator runs, SB8 / WB6-7 / WB11-12 long-lookahead shapes, Hangul jamo,
// sigma / Turkic / ß / ligature case specials and long compatibility
// decompositions (U+FDFA).

#pragma once

#include <string>

#include "unicode_fuzz_checks.h"

namespace bolt_ufz {

inline void put_cp(std::string* s, uint32_t cp) {
    char b[4];
    s->append(b, uc::utf8_encode(cp, b));
}

inline void put_rep(std::string* s, uint32_t cp, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) put_cp(s, cp);
}

inline uint32_t random_scalar(Rng* r) {
    static const uint32_t kRanges[][2] = {
        {0x20, 0x7E},       {0x00, 0x1F},       {0xA0, 0x24F},     {0x300, 0x36F},   {0x370, 0x3FF},
        {0x400, 0x52F},     {0x590, 0x5FF},     {0x600, 0x6FF},    {0x900, 0x97F},   {0xE00, 0xE7F},
        {0x1100, 0x11FF},   {0x1AB0, 0x1AFF},   {0x1E00, 0x1FFF},  {0x2000, 0x206F}, {0x20D0, 0x20FF},
        {0x2100, 0x24FF},   {0x3000, 0x30FF},   {0x3130, 0x318F},  {0x4E00, 0x4E3F}, {0xAC00, 0xD7A3},
        {0xF900, 0xFAFF},   {0xFB00, 0xFB4F},   {0xFE00, 0xFE0F},  {0xFDF0, 0xFDFF}, {0xFE70, 0xFEFF},
        {0xFF00, 0xFFEF},   {0xFFF0, 0xFFFF},   {0x10400, 0x1044F}, {0x10D40, 0x10D8F}, {0x1D400, 0x1D7FF},
        {0x1F1E6, 0x1F1FF}, {0x1F300, 0x1FAFF}, {0xE0000, 0xE007F}, {0xE0100, 0xE01EF}, {0xF0000, 0xF00FF},
        {0x10FF00, 0x10FFFF}, {0x0, 0x10FFFF}};
    const uint32_t n = sizeof kRanges / sizeof kRanges[0];
    const uint32_t* rg = kRanges[r->below(n)];
    for (;;) {
        const uint32_t cp = rg[0] + r->below(rg[1] - rg[0] + 1);
        if (cp < 0xD800u || cp > 0xDFFFu) return cp;
    }
}

inline void put_invalid(std::string* s, Rng* r) {
    static const char* const kBad[] = {
        "\x80", "\xBF", "\xC0\x80", "\xC1\xBF", "\xE0\x80\x80", "\xE0\x9F\xBF", "\xF0\x80\x80\x80",
        "\xF0\x8F\xBF\xBF", "\xED\xA0\x80", "\xED\xBF\xBF", "\xF4\x90\x80\x80", "\xF5\x80\x80\x80",
        "\xFF", "\xFE", "\xC2", "\xE1\x80", "\xF1\x80\x80", "\xF4\x8F\xBF", "\xE1", "\xF0\x90",
        "\x61\xF1\x80\x80\xE1\x80\xC2\x62\x80\x63\x80\xBF\x64",   // Unicode ch. 3 Table 3-8
        "\xCC\x81\x80\xCC\x81", "\x80\xCC\x81"};
    const uint32_t n = sizeof kBad / sizeof kBad[0];
    if (r->below(4) == 0) {
        s->push_back(static_cast<char>(0x80 + r->below(0x80)));   // any high byte
        return;
    }
    s->append(kBad[r->below(n)]);
}

inline void put_piece(std::string* s, Rng* r, uint32_t budget) {
    const uint32_t long_n = 1 + r->below(budget > 64 ? budget / 2 : 32);
    switch (r->below(22)) {
        case 0: case 1: case 2:
            for (uint32_t i = 0, k = 1 + r->below(8); i < k; ++i) put_cp(s, random_scalar(r));
            break;
        case 3: case 4:
            for (uint32_t i = 0, k = 1 + r->below(12); i < k; ++i) s->push_back(static_cast<char>(' ' + r->below(95)));
            break;
        case 5:
            for (uint32_t i = 0, k = 1 + r->below(8); i < k; ++i) s->push_back(static_cast<char>(r->below(256)));
            break;
        case 6: case 7:
            put_invalid(s, r);
            break;
        case 8: {   // combining run over 30, mixed ccc
            static const uint32_t kMarks[] = {0x0301, 0x0300, 0x0323, 0x0308, 0x0345, 0x0344, 0x031B, 0x0327,
                                              0x05B0, 0x0E38, 0x1AB0, 0x20D0, 0x302A, 0x0F71, 0x0F72, 0x0F80};
            put_cp(s, r->below(2) ? 'a' : 0x03B1);
            for (uint32_t i = 0, k = 25 + r->below(r->below(4) == 0 ? long_n + 1 : 40); i < k; ++i)
                put_cp(s, kMarks[r->below(sizeof kMarks / sizeof kMarks[0])]);
            break;
        }
        case 9: {   // U+0344 runs (2 NFKD non-starters each), around the 30 limit
            put_cp(s, r->below(2) ? 'x' : 0x00A8);
            put_rep(s, 0x0344, 13 + r->below(6));
            if (r->below(2)) put_cp(s, 0x0301);
            break;
        }
        case 10: {   // ZWJ emoji chain
            for (uint32_t i = 0, k = 2 + r->below(r->below(4) == 0 ? long_n + 1 : 12); i < k; ++i) {
                put_cp(s, 0x1F468 + r->below(4));
                if (r->below(3) == 0) put_cp(s, 0x1F3FB + r->below(5));
                if (r->below(4) == 0) put_cp(s, 0xFE0F);
                put_cp(s, 0x200D);
            }
            put_cp(s, 0x1F466);
            break;
        }
        case 11:   // Regional Indicator run
            for (uint32_t i = 0, k = 1 + r->below(r->below(4) == 0 ? long_n + 1 : 9); i < k; ++i)
                put_cp(s, 0x1F1E6 + r->below(26));
            break;
        case 12: {   // SB8: ATerm, Close/Sp, long non-deciding run, then lower/upper
            s->append(r->below(2) ? "etc." : "U.S.A.");
            for (uint32_t i = 0, k = r->below(4); i < k; ++i) s->push_back(r->below(2) ? ')' : '"');
            for (uint32_t i = 0, k = r->below(4); i < k; ++i) s->push_back(' ');
            for (uint32_t i = 0, k = r->below(long_n + 1); i < k; ++i) put_cp(s, r->below(2) ? 0x0308 : 0x0031 + r->below(9));
            s->push_back(r->below(2) ? 'q' : 'Q');
            break;
        }
        case 13: {   // WB6/7 and WB11/12: letter/num, Mid*, long Extend/Format run, letter/num
            const bool num = r->below(2);
            s->push_back(num ? '3' : 'a');
            static const uint32_t kMid[] = {':', '.', '\'', ',', ';', 0x00B7, 0x2019, 0x05F4, '"', 0xFF0E};
            put_cp(s, kMid[r->below(sizeof kMid / sizeof kMid[0])]);
            for (uint32_t i = 0, k = r->below(long_n + 1); i < k; ++i) put_cp(s, r->below(3) ? 0x0308 : (r->below(2) ? 0x200D : 0x00AD));
            if (r->below(4)) s->push_back(num ? '1' : 'b');
            break;
        }
        case 14: {   // Hangul L V T sequences and precomposed syllables
            for (uint32_t i = 0, k = 1 + r->below(6); i < k; ++i) {
                switch (r->below(4)) {
                    case 0: put_cp(s, 0x1100 + r->below(19)); break;
                    case 1: put_cp(s, 0x1161 + r->below(21)); break;
                    case 2: put_cp(s, 0x11A8 + r->below(27)); break;
                    default: put_cp(s, 0xAC00 + r->below(11172)); break;
                }
            }
            break;
        }
        case 15: {   // case specials
            static const char* const kCase[] = {
                "\xCE\xA3", "\xCE\x91\xCE\xA3", "\xCE\x8C\xCE\xA3\xCE\x9F\xCE\xA3 \xCE\xA3\xCE\x91\xCE\xA3",
                "\xC4\xB0", "I", "i", "\xC4\xB1", "\xC3\x9F", "\xE1\xBA\x9E", "\xEF\xAC\x81", "\xC5\x89",
                "\xC7\x86", "\xC7\x85", "\xCE\x90", "\xE1\xBE\xBC", "\xCD\x85", "\xE2\x84\xAB", "\xE3\x8E\x92",
                "\xF0\x90\x90\x80", "\xE2\x80\x99", "'", "\xCE\xA3\xCD\x85", "\xCE\xA3\x80"};
            s->append(kCase[r->below(sizeof kCase / sizeof kCase[0])]);
            break;
        }
        case 16:   // long compatibility decompositions
            put_cp(s, r->below(2) ? 0xFDFA : (r->below(2) ? 0x3392 : 0x2474));
            break;
        case 17:   // a combining mark with no base, or after an invalid byte
            if (r->below(2)) put_invalid(s, r);
            put_cp(s, 0x0300 + r->below(0x70));
            break;
        case 18:   // CGJ itself, ZWJ/ZWNJ, variation selectors
            put_cp(s, r->below(3) == 0 ? 0x034F : (r->below(2) ? 0x200D : 0xFE0F));
            break;
        case 19:   // NFC_QC Maybe / composition exclusions / Indic conjuncts
            put_cp(s, r->below(2) ? 0x0958 : 0x0915);
            put_cp(s, r->below(2) ? 0x094D : 0x0CD5);
            put_cp(s, r->below(2) ? 0x0924 : 0x0CC6);
            break;
        case 20:   // truncate the string so far (cut inside a sequence)
            if (!s->empty()) s->resize(s->size() - 1 - r->below(s->size() < 3 ? uint32_t(s->size()) : 3u));
            break;
        default:
            s->push_back(r->below(2) ? ' ' : '\n');
            break;
    }
}

// A random adversarial string of roughly up to max_bytes bytes.
inline std::string gen_input(Rng* r, uint32_t max_bytes) {
    std::string s;
    const uint32_t target = r->below(max_bytes + 1);
    for (uint32_t g = 0; g < 4096 && s.size() < target; ++g) put_piece(&s, r, target);
    if (s.size() > max_bytes * 2u + 64u) s.resize(max_bytes * 2u + 64u);
    return s;
}

// A related string for the binary predicates: same text with case or
// spelling changes, or an unrelated one.
inline std::string gen_other(Rng* r, const std::string& s) {
    std::string o;
    switch (r->below(4)) {
        case 0: return gen_input(r, 64);
        case 1: o = s; if (!o.empty()) o[r->below(uint32_t(o.size()))] ^= 0x20; return o;
        case 2: {
            std::vector<char> b(uc::case_bound(u32(s)) + 1);
            const int64_t w = uc::to_upper(s.data(), u32(s), b.data(), uint32_t(uc::case_bound(u32(s))));
            return std::string(b.data(), w > 0 ? size_t(w) : 0u);
        }
        default: return s;
    }
}

}  // namespace bolt_ufz
