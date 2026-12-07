// test_bolt_unicode_normalize.cpp — UAX #15 normalisation (G2CHK-1360; contract §7, §12).
//
// Conformance: every line of the pinned NormalizationTest.txt (all of Parts 0-5,
// BOLT_UNICODE_DATA_DIR) for all four forms and all c1..c5 invariants, plus
// the Part 1 complement (every code point not listed normalises to itself).
// A missing data file fails the test; it never skips.
// Also: quick-check consistency, stream-safe CGJ insertion against an
// in-test reimplementation of the contract §7 pseudo-code, the fast-path
// restart point, overflow guards, measure == write, the three InvalidUtf8
// policies and nf_bound at the worst inputs; fast-path resumption against a
// piecewise oracle; detail::nf_decompose_ordered against nf_normalize.
// Test code may use std::string / std::vector / std::ifstream (contract §0).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bolt/unicode/bolt_unicode.h"

namespace {

using namespace bolt::unicode;

constexpr uint32_t kN = 0x110000;
constexpr NormForm kForms[4] = {NormForm::kNFC, NormForm::kNFD, NormForm::kNFKC, NormForm::kNFKD};
const char* const kFormNames[4] = {"NFC", "NFD", "NFKC", "NFKD"};

std::string enc(uint32_t cp) {
    char b[4];
    const uint32_t n = utf8_encode(cp, b);
    return std::string(b, n);
}

std::string enc(const std::vector<uint32_t>& cps) {
    std::string out;
    for (uint32_t cp : cps) out += enc(cp);
    return out;
}

std::vector<uint32_t> dec(const std::string& s) {
    std::vector<uint32_t> out;
    for (uint32_t pos = 0; pos < s.size();) {
        const Decoded d = utf8_decode(s.data(), static_cast<uint32_t>(s.size()), pos);
        out.push_back(d.cp);
        pos += d.len;
    }
    return out;
}

std::string hexs(const std::string& s) {
    std::string out;
    char b[12];
    for (uint32_t cp : dec(s)) {
        std::snprintf(b, sizeof b, "%s%04X", out.empty() ? "" : " ", cp);
        out += b;
    }
    return out;
}

// Normalises through the public API: measure first, write into exactly that
// size, and check both agree and fit nf_bound. *rc gets a negative result.
std::string nf(NormForm f, const std::string& s, InvalidUtf8 inv = InvalidUtf8::kReplace,
               NfOverlong ol = NfOverlong::kStreamSafe, int64_t* rc = nullptr) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    const int64_t m = nf_normalize(f, s.data(), len, nullptr, 0, inv, ol);
    if (rc != nullptr) *rc = m;
    if (m < 0) return std::string();
    EXPECT_LE(static_cast<uint64_t>(m), nf_bound(f, len));
    std::string out(static_cast<size_t>(m) + 8, '\xAA');
    const int64_t w = nf_normalize(f, s.data(), len, &out[0], static_cast<uint32_t>(m), inv, ol);
    EXPECT_EQ(w, m) << "measure != write for " << hexs(s);
    EXPECT_EQ(out.substr(static_cast<size_t>(m)), std::string(8, '\xAA')) << "wrote past cap";
    out.resize(w < 0 ? 0 : static_cast<size_t>(w));
    return out;
}

std::string data_path(const char* name) { return std::string(BOLT_UNICODE_DATA_DIR) + "/" + name; }

uint32_t hex(const std::string& s) { return static_cast<uint32_t>(std::stoul(s, nullptr, 16)); }

std::vector<uint32_t> hex_seq(const std::string& s) {
    std::vector<uint32_t> out;
    std::istringstream in(s);
    std::string tok;
    while (in >> tok) out.push_back(hex(tok));
    return out;
}

struct NtLine {
    int part;
    uint32_t lineno;
    std::string c[5];
};

std::vector<NtLine> load_normalization_test(std::vector<uint8_t>* part1) {
    std::ifstream in(data_path("NormalizationTest.txt"));
    EXPECT_TRUE(in.good()) << "missing " << data_path("NormalizationTest.txt");
    std::vector<NtLine> out;
    std::string line;
    int part = -1;
    uint32_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (line.rfind("@Part", 0) == 0) {
            part = line[5] - '0';
            continue;
        }
        const size_t hash = line.find('#');
        const std::string body = hash == std::string::npos ? line : line.substr(0, hash);
        if (body.find(';') == std::string::npos) continue;
        NtLine t{part, lineno, {}};
        std::istringstream fields(body);
        std::string field;
        for (int i = 0; i < 5; ++i) {
            std::getline(fields, field, ';');
            t.c[i] = enc(hex_seq(field));
        }
        if (part == 1) {
            const std::vector<uint32_t> cps = hex_seq(body.substr(0, body.find(';')));
            EXPECT_EQ(cps.size(), 1u) << "Part 1 line " << lineno;
            if (cps.size() == 1) (*part1)[cps[0]] = 1;
        }
        out.push_back(t);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Conformance
// ---------------------------------------------------------------------------

TEST(UnicodeNormalize, NormalizationTestAllParts) {
    std::vector<uint8_t> part1(kN, 0);
    const std::vector<NtLine> lines = load_normalization_test(&part1);
    ASSERT_GT(lines.size(), 19000u);
    uint32_t per_part[6] = {0, 0, 0, 0, 0, 0};   // 16.0.0 has Parts 0-5; all are checked
    uint32_t failures = 0;
    for (const NtLine& t : lines) {
        ASSERT_GE(t.part, 0);
        ASSERT_LE(t.part, 5);
        ++per_part[t.part];
        const std::string* c = t.c;
        // UAX #15 / NormalizationTest.txt header invariants.
        const std::string want[4][5] = {
            {c[1], c[1], c[1], c[3], c[3]},   // NFC:  c2 == NFC(c1..c3), c4 == NFC(c4..c5)
            {c[2], c[2], c[2], c[4], c[4]},   // NFD:  c3 == NFD(c1..c3), c5 == NFD(c4..c5)
            {c[3], c[3], c[3], c[3], c[3]},   // NFKC: c4 == NFKC(c1..c5)
            {c[4], c[4], c[4], c[4], c[4]},   // NFKD: c5 == NFKD(c1..c5)
        };
        for (int fi = 0; fi < 4; ++fi) {
            for (int col = 0; col < 5; ++col) {
                const std::string got = nf(kForms[fi], c[col]);
                const uint32_t len = static_cast<uint32_t>(c[col].size());
                const bool same = got == c[col];
                const bool isn = nf_is_normalized(kForms[fi], c[col].data(), len);
                const QcValue qc = nf_quick_check(kForms[fi], c[col].data(), len);
                const bool ok = got == want[fi][col] && isn == same && (qc != QcValue::Yes || same) &&
                                (qc != QcValue::No || !same);
                if (!ok && ++failures <= 20) {
                    ADD_FAILURE() << "line " << t.lineno << " " << kFormNames[fi] << "(c" << col + 1
                                  << " = " << hexs(c[col]) << ") = " << hexs(got) << ", want "
                                  << hexs(want[fi][col]) << " is_normalized " << isn << " qc "
                                  << static_cast<int>(qc);
                }
            }
        }
    }
    EXPECT_EQ(failures, 0u);
    std::printf("NormalizationTest.txt: %zu lines x 5 columns x 4 forms; per part %u %u %u %u %u %u\n", lines.size(),
                per_part[0], per_part[1], per_part[2], per_part[3], per_part[4], per_part[5]);
    for (int p = 0; p < 6; ++p) EXPECT_GT(per_part[p], 0u) << "Part " << p;
}

TEST(UnicodeNormalize, Part1Complement) {
    std::vector<uint8_t> part1(kN, 0);
    (void)load_normalization_test(&part1);
    uint32_t listed = 0, failures = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        if (part1[cp]) {
            ++listed;
            continue;
        }
        const std::string s = enc(cp);
        for (int fi = 0; fi < 4; ++fi) {
            const std::string got = nf(kForms[fi], s);
            const bool isn = nf_is_normalized(kForms[fi], s.data(), static_cast<uint32_t>(s.size()));
            if ((got != s || !isn) && ++failures <= 20) {
                ADD_FAILURE() << kFormNames[fi] << "(U+" << std::hex << cp << ") = " << hexs(got);
            }
        }
    }
    EXPECT_GT(listed, 10000u);
    EXPECT_EQ(failures, 0u);
}

// QC consistency over every code point alone: Yes implies normalise(x) == x,
// No implies normalise(x) != x, and is_normalized agrees with the output.
TEST(UnicodeNormalize, QuickCheckConsistencyEveryCodePoint) {
    uint32_t failures = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        const std::string s = enc(cp);
        const uint32_t len = static_cast<uint32_t>(s.size());
        for (int fi = 0; fi < 4; ++fi) {
            const QcValue qc = nf_quick_check(kForms[fi], s.data(), len);
            const bool same = nf(kForms[fi], s) == s;
            const bool ok = (qc != QcValue::Yes || same) && (qc != QcValue::No || !same) &&
                            nf_is_normalized(kForms[fi], s.data(), len) == same;
            if (!ok && ++failures <= 20) ADD_FAILURE() << kFormNames[fi] << " U+" << std::hex << cp;
        }
    }
    EXPECT_EQ(failures, 0u);
}

// The properties the implementation relies on (contract §7 proofs), checked
// over the tables: (1) a ccc 0 code point with QC Yes decomposes to a starter
// first, so it is a safe restart point; (2) the canonical decomposition never
// has more leading/trailing non-starters than the NFKD counts the stream-safe
// process uses, and is all non-starters only when NFKD is.
TEST(UnicodeNormalize, TablePropertiesBehindTheProofs) {
    uint32_t failures = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        uint32_t d[kNfDecompCp];
        for (int fi = 0; fi < 4; ++fi) {
            const bool compat = kForms[fi] == NormForm::kNFKC || kForms[fi] == NormForm::kNFKD;
            uint32_t n = decompose(cp, compat, d);
            if (n == 0) d[n++] = cp;
            const QcValue q = fi == 0 ? nfc_qc(cp) : fi == 1 ? nfd_qc(cp) : fi == 2 ? nfkc_qc(cp) : nfkd_qc(cp);
            if (combining_class(cp) == 0 && q == QcValue::Yes && combining_class(d[0]) != 0 && ++failures <= 20) {
                ADD_FAILURE() << "restart property " << kFormNames[fi] << " U+" << std::hex << cp;
            }
        }
        uint32_t n = decompose(cp, false, d);
        if (n == 0) d[n++] = cp;
        uint32_t lead = 0, trail = 0;
        while (lead < n && combining_class(d[lead]) != 0) ++lead;
        while (trail < n && combining_class(d[n - 1 - trail]) != 0) ++trail;
        const uint32_t kl = nfkd_leading_nonstarters(cp), kt = nfkd_trailing_nonstarters(cp);
        uint32_t k[kNfDecompCp];
        uint32_t kn = decompose(cp, true, k);
        if (kn == 0) kn = 1;
        const bool canon_all = lead == n, compat_all = kl == kn;
        if ((lead > kl || trail > kt || (canon_all && !compat_all)) && ++failures <= 20) {
            ADD_FAILURE() << "non-starter counts U+" << std::hex << cp;
        }
        // The one-read test behind detail::nf_stream_safe_step: "NFKD is only
        // non-starters" is exactly lead != 0 && lead == trail.
        uint32_t kd[kNfDecompCp];
        uint32_t kdn = decompose(cp, true, kd);
        if (kdn == 0) kd[kdn++] = cp;
        uint32_t k_lead = 0;
        while (k_lead < kdn && combining_class(kd[k_lead]) != 0) ++k_lead;
        const bool all_ns = k_lead == kdn;
        if (detail::nfkd_all_nonstarters(props(cp)) != all_ns && ++failures <= 20) {
            ADD_FAILURE() << "nfkd_all_nonstarters U+" << std::hex << cp;
        }
    }
    EXPECT_EQ(failures, 0u);
}

// ---------------------------------------------------------------------------
// Stream-safe text (UAX #15 §13)
// ---------------------------------------------------------------------------

// Contract §7 pseudo-code, reimplemented: returns the stream-safe code points.
std::vector<uint32_t> stream_safe_ref(const std::vector<uint32_t>& in) {
    std::vector<uint32_t> out;
    uint32_t count = 0;
    for (uint32_t c : in) {
        uint32_t d[kNfDecompCp];
        uint32_t n = decompose(c, true, d);
        if (n == 0) d[n++] = c;
        uint32_t lead = 0;
        while (lead < n && combining_class(d[lead]) != 0) ++lead;
        uint32_t trail = 0;
        while (trail < n && combining_class(d[n - 1 - trail]) != 0) ++trail;
        if (lead == n) {
            if (count + lead > 30) {
                out.push_back(0x034F);
                count = 0;
            }
            count += lead;
        } else {
            count = trail;
        }
        out.push_back(c);
    }
    return out;
}

// NF of stream-safe text == the NF of each CGJ-separated piece joined by CGJ
// (CGJ is a starter that composes with nothing).
std::string nf_by_pieces(NormForm f, const std::vector<uint32_t>& ss) {
    std::string out, piece;
    for (uint32_t c : ss) {
        if (c == 0x034F) {
            out += nf(f, piece) + enc(c);
            piece.clear();
        } else {
            piece += enc(c);
        }
    }
    return out + nf(f, piece);
}

void check_stream_safe(const std::vector<uint32_t>& in, uint32_t want_cgj) {
    const std::vector<uint32_t> ss = stream_safe_ref(in);
    uint32_t cgj = 0;
    for (uint32_t c : ss) cgj += c == 0x034F;
    ASSERT_EQ(cgj, want_cgj);
    const std::string s = enc(in);
    for (int fi = 0; fi < 4; ++fi) {
        const std::string got = nf(kForms[fi], s);
        EXPECT_EQ(hexs(got), hexs(nf_by_pieces(kForms[fi], ss))) << kFormNames[fi];
        int64_t rc = 0;
        const std::string rej = nf(kForms[fi], s, InvalidUtf8::kReplace, NfOverlong::kReject, &rc);
        if (want_cgj != 0) {
            EXPECT_EQ(rc, kUnicodeInvalid) << kFormNames[fi];
            EXPECT_FALSE(nf_is_normalized(kForms[fi], s.data(), static_cast<uint32_t>(s.size())));
            EXPECT_EQ(nf_quick_check(kForms[fi], s.data(), static_cast<uint32_t>(s.size())), QcValue::No);
        } else {
            EXPECT_GE(rc, 0) << kFormNames[fi];
            EXPECT_EQ(rej, got) << kFormNames[fi];
        }
    }
}

TEST(UnicodeNormalize, StreamSafe40AcuteAfterA) {
    std::vector<uint32_t> in{'a'};
    for (int i = 0; i < 40; ++i) in.push_back(0x0301);
    check_stream_safe(in, 1);
    // Exact positions: a, 30 x U+0301, CGJ, 10 x U+0301.
    const std::string nfd = nf(NormForm::kNFD, enc(in));
    std::vector<uint32_t> want{'a'};
    for (int i = 0; i < 30; ++i) want.push_back(0x0301);
    want.push_back(0x034F);
    for (int i = 0; i < 10; ++i) want.push_back(0x0301);
    EXPECT_EQ(hexs(nfd), hexs(enc(want)));
    want.erase(want.begin(), want.begin() + 2);
    want.insert(want.begin(), 0x00E1);
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc(in))), hexs(enc(want)));
}

TEST(UnicodeNormalize, StreamSafeU0344Runs) {
    std::vector<uint32_t> in{'a'};
    for (int i = 0; i < 15; ++i) in.push_back(0x0344);
    check_stream_safe(in, 0);   // 30 non-starters: no CGJ
    in.push_back(0x0344);
    check_stream_safe(in, 1);   // 32: CGJ before the 16th
    const std::vector<uint32_t> ss = stream_safe_ref(in);
    EXPECT_EQ(ss[16], 0x034Fu);
    // Long mixed runs: CGJs at the reference positions, many times over.
    std::vector<uint32_t> big{'x'};
    for (int i = 0; i < 500; ++i) big.push_back(i % 3 == 0 ? 0x0344 : (i % 3 == 1 ? 0x0316 : 0x0301));
    const std::vector<uint32_t> bss = stream_safe_ref(big);
    uint32_t cgj = 0;
    for (uint32_t c : bss) cgj += c == 0x034F;
    check_stream_safe(big, cgj);
    EXPECT_GT(cgj, 10u);
}

// A QC-Yes run (U+0305 is Yes in every form) that still needs a CGJ: the fast
// path must not copy it.
TEST(UnicodeNormalize, StreamSafeQcYesRun) {
    ASSERT_EQ(nfc_qc(0x0305), QcValue::Yes);
    std::vector<uint32_t> in{'b'};
    for (int i = 0; i < 31; ++i) in.push_back(0x0305);
    check_stream_safe(in, 1);
}

// ---------------------------------------------------------------------------
// Fast-path restart point
// ---------------------------------------------------------------------------

void check_with_padding(NormForm f, const std::vector<uint32_t>& in, const std::vector<uint32_t>& want) {
    for (uint32_t pre = 0; pre <= 40; ++pre) {
        for (uint32_t post = 0; post <= 20; post += 7) {
            const std::string p(pre, 'p'), q(post, 'q');
            EXPECT_EQ(hexs(nf(f, p + enc(in) + q)), hexs(p + enc(want) + q)) << "pre " << pre << " post " << post;
            const std::string e = enc(0x0142);   // QC-Yes in every form, no decomposition
            EXPECT_EQ(hexs(nf(f, e + p + enc(in) + q)), hexs(e + p + enc(want) + q));
        }
    }
}

TEST(UnicodeNormalize, FastPathRestartHangulLV) {
    ASSERT_EQ(nfc_qc(0x1100), QcValue::Yes);
    ASSERT_EQ(nfc_qc(0x1161), QcValue::Maybe);
    check_with_padding(NormForm::kNFC, {0x1100, 0x1161}, {0xAC00});
    check_with_padding(NormForm::kNFC, {'x', 0x1100, 0x1161, 0x11A8}, {'x', 0xAC01});
    check_with_padding(NormForm::kNFKC, {0x1100, 0x1161}, {0xAC00});
    check_with_padding(NormForm::kNFD, {0xAC01}, {0x1100, 0x1161, 0x11A8});
}

TEST(UnicodeNormalize, FastPathRestartKannadaU0CD5) {
    ASSERT_EQ(nfc_qc(0x0CD5), QcValue::Maybe);
    check_with_padding(NormForm::kNFC, {'x', 0x0CC6, 0x0CD5}, {'x', 0x0CC7});
    check_with_padding(NormForm::kNFC, {0x0CC6, 0x0CD5}, {0x0CC7});
    check_with_padding(NormForm::kNFC, {'e', 0x0301}, {0x00E9});
    check_with_padding(NormForm::kNFD, {0x00E9}, {'e', 0x0301});
    // Out-of-order marks behind a long QC-Yes prefix.
    check_with_padding(NormForm::kNFC, {'a', 0x0305, 0x0316}, {'a', 0x0316, 0x0305});
}

// ---------------------------------------------------------------------------
// Buffers, measure mode, overflow
// ---------------------------------------------------------------------------

TEST(UnicodeNormalize, OverflowKeepsGuardBytes) {
    const std::string inputs[] = {enc({0x00C5, 'x', 0xFDFA}), enc({'a', 0x0301, 0x0316}), "plain ascii text",
                                  enc({0xAC00, 0x1100, 0x1161}), std::string("a\x80\xCC\x81z")};
    for (const std::string& s : inputs) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        for (int fi = 0; fi < 4; ++fi) {
            const int64_t need = nf_normalize(kForms[fi], s.data(), len, nullptr, 0);
            ASSERT_GE(need, 0);
            for (uint32_t cap = 0; cap < need; ++cap) {
                std::string buf(cap + 16, '\x5A');
                EXPECT_EQ(nf_normalize(kForms[fi], s.data(), len, &buf[0], cap), kUnicodeOverflow);
                EXPECT_EQ(buf.substr(cap), std::string(16, '\x5A')) << kFormNames[fi] << " cap " << cap;
            }
            std::string buf(static_cast<size_t>(need), '\0');
            EXPECT_EQ(nf_normalize(kForms[fi], s.data(), len, &buf[0], static_cast<uint32_t>(need)), need);
        }
    }
}

TEST(UnicodeNormalize, EmptyAndAscii) {
    for (int fi = 0; fi < 4; ++fi) {
        EXPECT_EQ(nf_normalize(kForms[fi], "", 0, nullptr, 0), 0);
        EXPECT_EQ(nf_quick_check(kForms[fi], "", 0), QcValue::Yes);
        EXPECT_TRUE(nf_is_normalized(kForms[fi], "", 0));
        EXPECT_EQ(nf(kForms[fi], "Hello, world"), "Hello, world");
    }
}

// ---------------------------------------------------------------------------
// Invalid UTF-8 policies (contract §5): an invalid subpart is U+FFFD for context
// ---------------------------------------------------------------------------

TEST(UnicodeNormalize, InvalidUtf8Policies) {
    const std::string s("a\x80\xCC\x81 e\xCC\x81\xE0\xA0");   // a, bad, U+0301, ' ', e, U+0301, truncated
    const std::string fffd = enc(0xFFFD);
    for (int fi = 0; fi < 4; ++fi) {
        const bool compose = fi == 0 || fi == 2;
        const std::string e_acute = compose ? enc(0x00E9) : std::string("e\xCC\x81");
        EXPECT_EQ(hexs(nf(kForms[fi], s)), hexs("a" + fffd + "\xCC\x81 " + e_acute + fffd)) << kFormNames[fi];
        EXPECT_EQ(nf(kForms[fi], s, InvalidUtf8::kCopy), "a\x80\xCC\x81 " + e_acute + "\xE0\xA0");
        int64_t rc = 0;
        (void)nf(kForms[fi], s, InvalidUtf8::kReject, NfOverlong::kStreamSafe, &rc);
        EXPECT_EQ(rc, kUnicodeInvalid);
        EXPECT_EQ(nf_quick_check(kForms[fi], s.data(), static_cast<uint32_t>(s.size())), QcValue::No);
        EXPECT_FALSE(nf_is_normalized(kForms[fi], s.data(), static_cast<uint32_t>(s.size())));
    }
    // The invalid subpart blocks composition and reordering across it.
    EXPECT_EQ(nf(NormForm::kNFC, std::string("e\xFF\xCC\x81"), InvalidUtf8::kCopy), "e\xFF\xCC\x81");
    EXPECT_EQ(hexs(nf(NormForm::kNFD, std::string("a\xCC\x81\x80\xCC\x96"), InvalidUtf8::kReplace)),
              hexs("a\xCC\x81" + fffd + "\xCC\x96"));
    // A genuine U+FFFD behaves the same as an invalid subpart under kReplace.
    EXPECT_EQ(nf(NormForm::kNFC, "e" + fffd + "\xCC\x81"), "e" + fffd + "\xCC\x81");
}

// ---------------------------------------------------------------------------
// nf_bound at the worst inputs
// ---------------------------------------------------------------------------

void check_bound(const std::string& s, InvalidUtf8 inv = InvalidUtf8::kReplace) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    for (int fi = 0; fi < 4; ++fi) {
        const uint64_t b = nf_bound(kForms[fi], len);
        const int64_t m = nf_normalize(kForms[fi], s.data(), len, nullptr, 0, inv);
        ASSERT_GE(m, 0);
        EXPECT_LE(static_cast<uint64_t>(m), b) << kFormNames[fi];
        std::string buf(static_cast<size_t>(b), '\0');
        EXPECT_EQ(nf_normalize(kForms[fi], s.data(), len, &buf[0], static_cast<uint32_t>(b), inv), m);
    }
}

TEST(UnicodeNormalize, BoundAtWorstInputs) {
    std::string fdfa, u0390, u0344, bad, mix;
    for (int i = 0; i < 300; ++i) fdfa += enc(0xFDFA);
    for (int i = 0; i < 300; ++i) u0390 += enc(0x0390);
    for (int i = 0; i < 300; ++i) u0344 += enc(0x0344);
    for (int i = 0; i < 300; ++i) bad += '\x80';
    for (int i = 0; i < 100; ++i) mix += enc(0xFDFA) + "\xFF" + enc(0x0344) + enc(0x0390);
    // U+FDFA reaches the compatibility factor exactly: 3 bytes -> 33.
    EXPECT_EQ(nf_normalize(NormForm::kNFKD, fdfa.data(), 3, nullptr, 0), 33);
    EXPECT_EQ(nf_normalize(NormForm::kNFD, u0390.data(), 2, nullptr, 0), 6);   // 3x canonical
    for (const std::string* s : {&fdfa, &u0390, &u0344, &bad, &mix}) {
        check_bound(*s);
        for (uint32_t cut = 1; cut < 40; ++cut) check_bound(s->substr(0, cut));
    }
    check_bound(bad, InvalidUtf8::kCopy);
}

// Seeded random strings over code points that exercise every path (marks of
// several classes, Hangul jamo and syllables, compositions with QC Maybe
// seconds, exclusions, compatibility characters, U+0344, invalid bytes):
// idempotence, form relations (UAX #15 §1.2), is_normalized / quick check
// agreement, and measure == write (inside nf()).
TEST(UnicodeNormalize, RandomInvariants) {
    const uint32_t pool[] = {'a', 'e', 'A', 'x', ' ', 0x00C5, 0x00E9, 0x0142, 0x0300, 0x0301, 0x0305, 0x0316, 0x0323,
                             0x0327, 0x0344, 0x0345, 0x034F, 0x0390, 0x0958, 0x093C, 0x0B47, 0x0B3E, 0x0CC6, 0x0CD5,
                             0x1100, 0x1161, 0x11A8, 0xAC00, 0xAC01, 0x1E0B, 0x1E9B, 0x1F00, 0x212B, 0x2126, 0xFB01,
                             0xFDFA, 0xFF9E, 0x3099, 0x304B, 0x0F73, 0x0F71, 0x0F72, 0x05B0, 0x05BC, 0x1D15E, 0x1D165};
    const uint32_t npool = sizeof pool / sizeof pool[0];
    std::mt19937 rng(1360);
    uint32_t failures = 0;
    for (int iter = 0; iter < 20000; ++iter) {
        std::string s;
        const uint32_t n = 1 + rng() % 40;
        for (uint32_t i = 0; i < n; ++i) {
            if (rng() % 50 == 0) s += static_cast<char>(0x80 + rng() % 0x7F);   // invalid byte
            else s += enc(pool[rng() % npool]);
        }
        std::string out[4];
        for (int fi = 0; fi < 4; ++fi) out[fi] = nf(kForms[fi], s);
        const bool ok = out[0] == nf(NormForm::kNFC, out[1]) && out[1] == nf(NormForm::kNFD, out[0]) &&
                        out[2] == nf(NormForm::kNFKC, out[3]) && out[3] == nf(NormForm::kNFKD, out[2]) &&
                        out[3] == nf(NormForm::kNFKD, out[1]) && out[2] == nf(NormForm::kNFKC, out[0]);
        bool ok2 = true;
        for (int fi = 0; fi < 4; ++fi) {
            const uint32_t len = static_cast<uint32_t>(out[fi].size());
            ok2 = ok2 && nf(kForms[fi], out[fi]) == out[fi] && nf_is_normalized(kForms[fi], out[fi].data(), len) &&
                  nf_quick_check(kForms[fi], out[fi].data(), len) != QcValue::No;
            const QcValue q = nf_quick_check(kForms[fi], s.data(), static_cast<uint32_t>(s.size()));
            const bool same = out[fi] == s;
            ok2 = ok2 && (q != QcValue::Yes || same) &&
                  nf_is_normalized(kForms[fi], s.data(), static_cast<uint32_t>(s.size())) == same;
        }
        if ((!ok || !ok2) && ++failures <= 10) ADD_FAILURE() << "input " << hexs(s);
    }
    EXPECT_EQ(failures, 0u);
}

// Behind the buf_push shortcut: no primary composite has two starters where
// either one is ASCII.
TEST(UnicodeNormalize, AsciiNeverComposesWithAStarter) {
    // Every non-Hangul pair is a kCompKeys entry (Hangul pairs are jamo / syllables).
    uint32_t failures = 0;
    for (uint32_t i = 0; i < kCompCount; ++i) {
        const uint32_t a = static_cast<uint32_t>(kCompKeys[i] >> 21), b = static_cast<uint32_t>(kCompKeys[i] & 0x1FFFFF);
        ASSERT_EQ(compose_pair(a, b), kCompValues[i]);
        if (combining_class(b) == 0 && (a < 0x80 || b < 0x80) && ++failures <= 10) {
            ADD_FAILURE() << std::hex << "U+" << a << " U+" << b;
        }
    }
    EXPECT_EQ(failures, 0u);
    EXPECT_GT(kCompCount, 900u);
}

// Fast-path resumption (review of d78ba7a): after one character that needs
// work, the slow path hands back to the quick-check scan. Normalisation is
// local between restart points that end every interaction (ASCII space, or
// U+0142: ccc 0, QC Yes in every form, no decomposition, NFKD trail 0), so
// nf(A sep B sep ...) == nf(A) sep nf(B) sep ... is an exact oracle. Long
// inputs mix short dirty chunks with long clean runs, so resumptions with
// small and large gains (and the backoff) all happen.
TEST(UnicodeNormalize, ResumptionMatchesPiecewise) {
    const uint32_t pool[] = {'a', 'e', 'x', 0x00E9, 0x0142, 0x0300, 0x0301, 0x0305, 0x0316, 0x0344, 0x0345, 0x034F,
                             0x0958, 0x0B47, 0x0B3E, 0x0CC6, 0x0CD5, 0x1100, 0x1161, 0x11A8, 0xAC00, 0x1E9B, 0x212B,
                             0xFB01, 0xFF9E, 0x3099, 0x0F73, 0x1D15E};
    const uint32_t npool = sizeof pool / sizeof pool[0];
    const std::string sep_ascii = " ", sep_l = enc(0x0142);
    const std::string clean_long = "Kradzie\xC5\xBC cudzego mienia " + enc({0x0105, 0x0119, 0x00F3, 0x017A, 0x017C});
    std::mt19937 rng(13601);
    uint32_t failures = 0;
    for (int iter = 0; iter < 400; ++iter) {
        std::string whole, want[4];
        const uint32_t chunks = 2 + rng() % 60;
        for (uint32_t c = 0; c < chunks; ++c) {
            std::string chunk;
            const uint32_t kind = rng() % 4;
            if (kind == 0) {   // long clean run (a resumption with a large gain)
                const uint32_t reps = 1 + rng() % 40;
                for (uint32_t r = 0; r < reps; ++r) chunk += clean_long;
            } else {
                const uint32_t n = 1 + rng() % (kind == 1 ? 40 : 4);
                for (uint32_t i = 0; i < n; ++i) {
                    if (rng() % 60 == 0) chunk += static_cast<char>(0x80 + rng() % 0x40);   // invalid byte
                    else chunk += enc(pool[rng() % npool]);
                }
            }
            const std::string& sep = rng() % 2 ? sep_ascii : sep_l;
            if (c != 0) {
                whole += sep;
                for (auto& w : want) w += sep;
            }
            whole += chunk;
            for (int fi = 0; fi < 4; ++fi) want[fi] += nf(kForms[fi], chunk);
        }
        const uint32_t len = static_cast<uint32_t>(whole.size());
        for (int fi = 0; fi < 4; ++fi) {
            const std::string got = nf(kForms[fi], whole);
            const uint32_t wl = static_cast<uint32_t>(want[fi].size());
            const bool ok = got == want[fi] && nf_is_normalized(kForms[fi], want[fi].data(), wl) &&
                            nf_is_normalized(kForms[fi], whole.data(), len) == (got == whole);
            if (!ok && ++failures <= 5) ADD_FAILURE() << kFormNames[fi] << " input " << hexs(whole);
        }
    }
    EXPECT_EQ(failures, 0u);
}

// The review repro: one decomposed character at the start of 1 MiB of
// otherwise normalised text.
TEST(UnicodeNormalize, ResumptionAfterEarlyDecomposedChar) {
    const std::string body(1u << 20, 'a');
    const std::string in = "e\xCC\x81" + body;
    EXPECT_EQ(nf(NormForm::kNFC, in), "\xC3\xA9" + body);
    EXPECT_EQ(nf(NormForm::kNFD, "\xC3\xA9" + body), in);
    EXPECT_FALSE(nf_is_normalized(NormForm::kNFC, in.data(), static_cast<uint32_t>(in.size())));
    const std::string good = "\xC3\xA9" + body + "e\xCC\x81";
    EXPECT_FALSE(nf_is_normalized(NormForm::kNFC, good.data(), static_cast<uint32_t>(good.size())));
    EXPECT_TRUE(nf_is_normalized(NormForm::kNFD, in.data(), static_cast<uint32_t>(in.size())));
}

// The ASCII fast path hands over at the word holding the first non-ASCII
// byte and restarts at the ASCII byte before it, which may compose with what
// follows ('e' + U+0301). Positions cover the first 32-byte block, the short
// tail (overlapping 4/8-byte loads), the 4 KiB check points and beyond, with
// the output buffer at nf_bound (the copy-prefix path) and at the exact size.
TEST(UnicodeNormalize, AsciiPrefixHandover) {
    const uint32_t lens[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 4095, 4096, 4097, 4127,
                             4128, 4129, 8191, 8192, 8200, 9000};
    const std::string tails[] = {"e\xCC\x81", "\xC3\xA9", "\xCC\x81", "\x80", "\xC5\x82"};
    uint32_t failures = 0;
    for (uint32_t L : lens) {
        for (uint32_t at = 0; at <= L; at += (L < 70 ? 1 : (at + 40 < L && at > 40 ? (L - 80) / 7 + 1 : 1))) {
            for (const std::string& t : tails) {
                std::string in(L, 'x');
                in.insert(at, t);
                const uint32_t len = static_cast<uint32_t>(in.size());
                for (int fi = 0; fi < 4; ++fi) {
                    // Reference: the ASCII prefix is inert, so normalise the rest
                    // from the last ASCII byte and prepend.
                    const uint32_t cut = at == 0 ? 0 : at - 1;
                    const std::string want = in.substr(0, cut) + nf(kForms[fi], in.substr(cut));
                    const uint64_t bound = nf_bound(kForms[fi], len);
                    std::string out(static_cast<size_t>(bound) + 8, '\xAA');
                    const int64_t w = nf_normalize(kForms[fi], in.data(), len, &out[0], static_cast<uint32_t>(bound));
                    const bool ok = w >= 0 && out.substr(0, static_cast<size_t>(w)) == want &&
                                    out.substr(static_cast<size_t>(bound)) == std::string(8, '\xAA') &&
                                    nf(kForms[fi], in) == want;
                    if (!ok && ++failures <= 5) {
                        ADD_FAILURE() << kFormNames[fi] << " L=" << L << " at=" << at << " tail " << hexs(t);
                    }
                }
            }
        }
    }
    EXPECT_EQ(failures, 0u);
}

// The cp-level decoders in bolt_unicode_normalize.h (detail) read the same
// record bits as the props.h accessors, on every code point.
TEST(UnicodeNormalize, RecordDecodersMatchProps) {
    uint32_t failures = 0;
    for (uint32_t cp = 0; cp < kN; ++cp) {
        const CharProps& p = props(cp);
        const bool ok = detail::nf_record_qc(p, NormForm::kNFC) == nfc_qc(cp) &&
                        detail::nf_record_qc(p, NormForm::kNFD) == nfd_qc(cp) &&
                        detail::nf_record_qc(p, NormForm::kNFKC) == nfkc_qc(cp) &&
                        detail::nf_record_qc(p, NormForm::kNFKD) == nfkd_qc(cp) &&
                        detail::nf_record_lead_ns(p) == nfkd_leading_nonstarters(cp) &&
                        detail::nf_record_trail_ns(p) == nfkd_trailing_nonstarters(cp);
        if (!ok && ++failures <= 20) ADD_FAILURE() << "record decoders U+" << std::hex << cp;
    }
    EXPECT_EQ(failures, 0u);
}

// detail::nf_decompose_ordered (shared with caseless_equal_nf, G2CHK-1361)
// agrees with nf_normalize NFD / NFKD on stream-safe code point sequences.
TEST(UnicodeNormalize, DecomposeOrderedMatchesNormalize) {
    const uint32_t pool[] = {'a', 'A', 0x00C5, 0x00E9, 0x0300, 0x0301, 0x0305, 0x0316, 0x0323, 0x0344, 0x0345,
                             0x0390, 0x0F73, 0x0F71, 0x0F72, 0x1E0B, 0x1E9B, 0x1F00, 0x212B, 0xAC01, 0xFB01, 0xFDFA,
                             0xFF9E, 0x3099, 0x05B0, 0x05BC, 0x1D15E, 0x1D165};
    const uint32_t npool = sizeof pool / sizeof pool[0];
    std::mt19937 rng(13602);
    uint32_t failures = 0;
    for (int iter = 0; iter < 5000; ++iter) {
        std::vector<uint32_t> in;
        const uint32_t n = 1 + rng() % 12;
        for (uint32_t i = 0; i < n; ++i) in.push_back(pool[rng() % npool]);
        for (int compat = 0; compat < 2; ++compat) {
            uint32_t out[256];
            const int64_t m = detail::nf_decompose_ordered(compat != 0, in.data(), n, out, 256);
            const std::string want = nf(compat ? NormForm::kNFKD : NormForm::kNFD, enc(in));
            const bool ok = m >= 0 && enc(std::vector<uint32_t>(out, out + m)) == want;
            if (!ok && ++failures <= 5) ADD_FAILURE() << "compat " << compat << " input " << hexs(enc(in));
            if (m > 1) {
                EXPECT_EQ(detail::nf_decompose_ordered(compat != 0, in.data(), n, out, static_cast<uint32_t>(m - 1)),
                          kUnicodeOverflow);
            }
        }
    }
    EXPECT_EQ(failures, 0u);
}

TEST(UnicodeNormalize, SpotChecks) {
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc({'A', 0x030A}))), "00C5");
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc(0x212B))), "00C5");             // singleton
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc(0x0958))), "0915 093C");        // exclusion stays decomposed
    EXPECT_EQ(hexs(nf(NormForm::kNFKC, enc(0xFB01))), "0066 0069");       // fi ligature
    EXPECT_EQ(hexs(nf(NormForm::kNFKC, enc(0x1E9B))), "1E61");
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc(0x1E9B))), "1E9B");
    EXPECT_EQ(hexs(nf(NormForm::kNFD, enc({0x1E0B, 0x0323}))), "0064 0323 0307");
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc({0x1E0B, 0x0323}))), "1E0D 0307");
    EXPECT_EQ(hexs(nf(NormForm::kNFC, enc({0x0B47, 0x0B3E}))), "0B4B");   // starter + starter
    EXPECT_EQ(nf(NormForm::kNFC, "Kradzie\xC5\xBC"), "Kradzie\xC5\xBC");
}

}  // namespace
