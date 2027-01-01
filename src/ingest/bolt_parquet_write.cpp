// bolt_parquet_write.cpp — W-PQ-W: streaming Parquet writer.
// See include/bolt/ingest/bolt_parquet_write.h for scope + Tiger Style
// contract.
//
// File layout:
//   "PAR1"
//   <row group 0>
//     <column chunk 0: data page header (thrift) + data page bytes (codec)>
//     ...
//     <column chunk K-1: data page header + data page bytes>
//   <row group 1> ...
//   <thrift FileMetaData>
//   <u32 LE footer length>
//   "PAR1"
//
// Per data page bytes (PLAIN encoding):
//   [optional def-level stream prefix: u32 LE byte length + RLE/bitpack hybrid]
//     - present only when the column is OPTIONAL (max_def_level == 1).
//     - bw == 1; per row 0 = null, 1 = valid.
//   [PLAIN payload for the non-null values]
//
// Footer Thrift fields written (must match the reader's parser exactly —
// see src/ingest/bolt_parquet_meta.cpp):
//   FileMetaData {1 version i32, 2 schema list<SchemaElement>,
//                 3 num_rows i64, 4 row_groups list<RowGroup>,
//                 6 created_by binary}
//   SchemaElement (root)  {4 name "root", 5 num_children i32}
//   SchemaElement (col)   {1 type, 2 type_length (FLBA only),
//                          3 repetition, 4 name, 5 num_children=0,
//                          6 converted_type, 7 scale, 8 precision}
//   RowGroup              {1 columns list<ColumnChunk>, 2 total_byte_size,
//                          3 num_rows, 4 sorting_columns list<SortingColumn>
//                          (B6, verified -- see ParquetWriteOpts::sorting_
//                          columns), 5 file_offset, 6 total_compressed_size,
//                          7 ordinal}
//   SortingColumn          {1 column_idx i32, 2 descending bool,
//                           3 nulls_first bool}
//   ColumnChunk           {3 meta_data}
//   ColumnMetaData        {1 type, 2 encodings list<i32>, 3 path_in_schema
//                          list<binary>, 4 codec, 5 num_values,
//                          6 total_uncompressed_size,
//                          7 total_compressed_size,
//                          9 data_page_offset, 12 statistics}
//   Statistics            {3 null_count, 5 max_value, 6 min_value}

#include "bolt/ingest/bolt_parquet_write.h"
#include "bolt/kernels/bolt_wkb.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <fstream>
#include <type_traits>
#include <vector>

#include "bolt/bolt_arena.h"
#include "bolt/bolt_column.h"
#include "bolt/bolt_types.h"
#include "bolt/bolt_scheduler.h"
#include "bolt/bolt_tls_scratch.h"
#include "bolt/ingest/bolt_snappy.h"        // snappy_compress
#include "bolt/ingest/bolt_lz4_raw.h"      // lz4_raw_compress
#include "bolt/ingest/bolt_deflate.h"      // gzip_compress
#include "bolt/ingest/bolt_zstd.h"
#include "bolt/ingest/bolt_parquet_bloom.h"  // pq_xxh64 (dictionary hashing)
#include "bolt/ingest/bolt_parquet_pageindex.h"  // kPqMaxPagesPerChunk

namespace bolt {
namespace ingest {
namespace parquet {

namespace {

// ===== compile-time caps ===================================================

constexpr std::uint32_t kPwMaxRowGroupBytes = 64u * 1024u * 1024u;  // 64 MiB
constexpr std::uint32_t kPwMaxRowGroups     = 4096u;
// Ceiling on concurrent column encodes. Each slot holds a dictionary, a bloom
// builder and the DELTA scratch, so this bounds peak encode memory
// independently of how wide the pool or the schema is.
constexpr std::uint32_t kPwMaxEncodeWave    = 64u;
constexpr std::uint32_t kPwMaxColumns       = kMaxColumns;

// Parquet enum codes we emit (parquet.thrift).
constexpr std::int32_t kPtBoolean   = 0;
constexpr std::int32_t kPtInt32     = 1;
constexpr std::int32_t kPtInt64     = 2;
constexpr std::int32_t kPtFloat     = 4;
constexpr std::int32_t kPtDouble    = 5;
constexpr std::int32_t kPtByteArray = 6;
constexpr std::int32_t kPtFlba      = 7;

constexpr std::int32_t kRepRequired = 0;
constexpr std::int32_t kRepOptional = 1;
constexpr std::int32_t kRepRepeated = 2;
constexpr std::int32_t kConvList    = 3;   // ConvertedType LIST

constexpr std::int32_t kEncPlain    = 0;
constexpr std::int32_t kEncRle      = 3;   // for def-level hybrid
constexpr std::int32_t kEncRleDict  = 8;   // RLE_DICTIONARY data pages
constexpr std::int32_t kEncDeltaBinaryPacked = 5;
constexpr std::int32_t kEncDeltaLenByteArray = 6;
constexpr std::int32_t kEncDeltaByteArray    = 7;
constexpr std::int32_t kEncByteStreamSplit   = 9;

constexpr std::int32_t kCodecUncompressed = 0;
constexpr std::int32_t kCodecSnappy       = 1;
// parquet.thrift CompressionCodec: LZ4 (5) is the DEPRECATED Hadoop-framed
// variant; LZ4_RAW (7) is the bare block format, which is what bolt's
// self-contained codec speaks and what modern writers emit.
constexpr std::int32_t kCodecLz4Raw       = 7;
constexpr std::int32_t kCodecGzip         = 2;
constexpr std::int32_t kCodecZstd         = 6;

constexpr std::int32_t kConvUtf8    = 0;
constexpr std::int32_t kConvJson    = 24;
constexpr std::int32_t kConvBson    = 25;
constexpr std::int32_t kConvEnum    = 4;   // G2PQ-17: ConvertedType.ENUM
constexpr std::int32_t kConvDate    = 6;
constexpr std::int32_t kConvTsMicro = 10;
constexpr std::int32_t kConvDecimal = 5;
constexpr std::int32_t kConvUint64  = 14;  // ConvertedType.UINT_64

constexpr std::int32_t kPageData = 0;
constexpr std::int32_t kPageDict   = 2;
constexpr std::int32_t kPageDataV2 = 3;

// ===== thrift compact write codec ==========================================
//
// We emit into a std::vector<uint8_t>; the writer accumulates ~KB at a
// time and flushes through std::ofstream, so std::vector at the edge is
// well within the Tiger Style guideline (no hot per-row vector growth).

struct TcOut {
    std::vector<std::uint8_t>* buf;
};

inline void tc_put_u8(TcOut* o, std::uint8_t b) noexcept {
    assert(o != nullptr && o->buf != nullptr);
    o->buf->push_back(b);
}

inline void tc_put_varint(TcOut* o, std::uint64_t v) noexcept {
    assert(o != nullptr);
    // Bounded: <= 10 bytes for a u64.
    for (int i = 0; i < 10; ++i) {
        const std::uint8_t b = static_cast<std::uint8_t>(v & 0x7Fu);
        v >>= 7;
        if (v == 0) { tc_put_u8(o, b); return; }
        tc_put_u8(o, static_cast<std::uint8_t>(b | 0x80u));
    }
    assert(false && "varint overflow");
}

inline void tc_put_zigzag(TcOut* o, std::int64_t v) noexcept {
    assert(o != nullptr);
    const std::uint64_t u = (static_cast<std::uint64_t>(v) << 1) ^
                            static_cast<std::uint64_t>(v >> 63);
    tc_put_varint(o, u);
}

// Field header. Always uses long form (delta=0, then zigzag id) so we never
// have to track the previous field id across helpers. Cheap and trivially
// correct; readers tolerate both forms.
inline void tc_put_field(TcOut* o, std::int16_t fid, std::uint8_t type) noexcept {
    assert(o != nullptr);
    assert(type != 0u && type <= 12u);
    tc_put_u8(o, static_cast<std::uint8_t>(type & 0x0Fu));
    tc_put_zigzag(o, static_cast<std::int64_t>(fid));
}

inline void tc_put_stop(TcOut* o) noexcept {
    assert(o != nullptr);
    tc_put_u8(o, 0u);
}

inline void tc_put_list_hdr(TcOut* o, std::uint8_t elem_type,
                            std::uint32_t n) noexcept {
    assert(o != nullptr);
    if (n < 15u) {
        tc_put_u8(o, static_cast<std::uint8_t>((n << 4) | (elem_type & 0x0Fu)));
        return;
    }
    tc_put_u8(o, static_cast<std::uint8_t>(0xF0u | (elem_type & 0x0Fu)));
    tc_put_varint(o, n);
}

inline void tc_put_binary(TcOut* o, const std::uint8_t* p,
                          std::uint32_t n) noexcept {
    assert(o != nullptr);
    assert(p != nullptr || n == 0u);
    tc_put_varint(o, n);
    if (n > 0u) o->buf->insert(o->buf->end(), p, p + n);
}

inline void tc_put_string(TcOut* o, const char* s) noexcept {
    assert(o != nullptr && s != nullptr);
    const std::uint32_t n = static_cast<std::uint32_t>(std::strlen(s));
    tc_put_binary(o, reinterpret_cast<const std::uint8_t*>(s), n);
}

// Thrift compact element types we use.
constexpr std::uint8_t kFByte = 3, kFI16 = 4, kFI32 = 5, kFI64 = 6, kFBinary = 8,
                      kFList = 9, kFStruct = 12, kFTrue = 1, kFFalse = 2;
constexpr std::uint8_t kFDouble = 7;

// A compact-protocol double: 8 bytes, little-endian (G2ICE-327 BoundingBox).
inline void tc_put_double(TcOut* o, double v) noexcept {
    assert(o != nullptr && o->buf != nullptr);
    std::uint8_t b[8];
    std::memcpy(b, &v, 8u);
    o->buf->insert(o->buf->end(), b, b + 8);
}

// ===== bit / def-level encoding ===========================================
//
// We emit def levels as a single bit-packed run that covers all rows of
// the page. Parquet's hybrid says odd headers describe (n/8) groups of 8
// values bit-packed LE; we pad the last group with zeros. Plus a leading
// varint over the byte length of the hybrid stream itself, plus the
// data-page-level u32 LE byte length the reader expects in front.

inline std::uint64_t hybrid_varint_emit(std::vector<std::uint8_t>* dst,
                                        std::uint64_t v) noexcept {
    assert(dst != nullptr);
    std::uint64_t n = 0;
    for (int i = 0; i < 10; ++i) {
        const std::uint8_t b = static_cast<std::uint8_t>(v & 0x7Fu);
        v >>= 7;
        if (v == 0) { dst->push_back(b); ++n; return n; }
        dst->push_back(static_cast<std::uint8_t>(b | 0x80u));
        ++n;
    }
    assert(false && "hybrid varint overflow");
    return n;
}

// Encode `n` def-level bits (each 0 or 1) using one bit-packed-only run
// (header = odd: (groups<<1)|1). Pad to a multiple of 8 with zeros.
// Returns the hybrid byte length (not counting the outer u32 prefix).
bool def_levels_encode(const std::uint8_t* def_bits, std::uint32_t n,
                       std::vector<std::uint8_t>* dst) noexcept {
    assert(dst != nullptr);
    assert(def_bits != nullptr || n == 0u);
    if (n == 0u) return true;
    const std::uint32_t groups = (n + 7u) / 8u;
    if (groups > 0x7FFFFFFFu) return false;
    const std::uint64_t header =
        (static_cast<std::uint64_t>(groups) << 1) | 1ull;
    (void)hybrid_varint_emit(dst, header);
    // bw == 1: byte i packs bits for rows [i*8, i*8+8). LSB = row i*8.
    for (std::uint32_t g = 0; g < groups; ++g) {
        std::uint8_t b = 0;
        for (std::uint32_t k = 0; k < 8u; ++k) {
            const std::uint32_t row = g * 8u + k;
            if (row >= n) break;
            if (def_bits[row]) b = static_cast<std::uint8_t>(b | (1u << k));
        }
        dst->push_back(b);
    }
    return true;
}

// Read the validity bitmap one bit per row (Arrow shape, 1 = valid).
// Honors validity_offset. Returns 1 when the row is valid (or no bitmap).
inline std::uint8_t read_valid(const std::uint8_t* bm, std::int64_t off,
                               std::int64_t row) noexcept {
    if (bm == nullptr) return 1u;
    const std::int64_t bit = off + row;
    const std::uint8_t v = bm[bit >> 3];
    return static_cast<std::uint8_t>((v >> (bit & 7)) & 1u);
}

// Value encoders, page planning, the RLE/bit-packed hybrid and the
// dictionary builder. A size seam, not a public header -- see the file's
// own banner. It needs hybrid_varint_emit and the parquet constants above,
// so it is included here rather than at the top.
#include "bolt_parquet_write_enc.inc"
#include "bolt_parquet_write_bloom.inc"

// ===== writer state =======================================================

// Per-chunk record built up while writing the chunk; flushed into the
// footer at close.
// Min / max as raw little-endian (or BE for Decimal128, raw bytes for
// BYTE_ARRAY) payloads the reader can copy straight into
// PqChunk::min_bytes / max_bytes. Sized to the reader's kPqMaxStatBytes (64)
// so Utf8 stats round-trip; a range whose extreme string is longer than this
// simply omits stats (compute_stats). Shared by chunk Statistics and by the
// per-page bounds a ColumnIndex carries -- they are the same computation over
// a different row range, so they are the same code.
struct StatBuf {
    std::uint8_t  min_buf[64];
    std::uint8_t  max_buf[64];
    std::uint32_t min_len;
    std::uint32_t max_len;
    bool          have_stats;
};

// One data page, as the OffsetIndex / ColumnIndex need to describe it.
struct PageRec {
    std::int64_t  offset;       // file offset of the page header
    std::int32_t  comp_size;    // page header + compressed body
    std::int64_t  first_row;    // row index of the page within its row group
    std::int64_t  null_count;
    bool          all_null;
    StatBuf       st;
};

// G2PQ-25: SizeStatistics histogram bucket caps for what bolt's OWN writer
// ever emits (flat columns never get a histogram). G2PQ-27 widened this from
// a single LIST level (max_def 2 or 3, max_rep 1) to a chain of up to
// kPwMaxListDepth nested LIST levels: worst case (every level AND the leaf
// nullable) is max_def == 2*kPwMaxListDepth + 1, max_rep == kPwMaxListDepth.
// Not a general reader-side bound; that lives in bolt_parquet_meta.h as
// kPqMaxLevelHistBuckets.
// Nested columns (ParquetNestedNode) reach max_def <= depth + rep and
// max_rep <= kPwMaxNestedRep, which dominates the LIST-chain bound.
constexpr std::size_t kPqWMaxDefBuckets = kPwMaxNestedDepth + kPwMaxNestedRep + 1u;
constexpr std::size_t kPqWMaxRepBuckets = kPwMaxNestedRep + 1u;
static_assert(kPqWMaxDefBuckets >= 2u * kPwMaxListDepth + 2u, "list chain def");
static_assert(kPqWMaxRepBuckets >= kPwMaxListDepth + 1u, "list chain rep");

struct ChunkRec {
    std::int64_t num_values;
    std::int64_t total_unc;
    std::int64_t total_cmp;
    // RELATIVE to the chunk's buffer while encoding; absolute after the emit
    // pass adds the base. -1 means "no data page written yet" -- 0 cannot be
    // that sentinel any more, because the first page starts at relative 0.
    std::int64_t data_page_offset;
    std::int64_t dict_page_offset;   // -1 when the chunk is not dictionary-encoded
    std::int64_t null_count;
    bool         null_count_known;
    bool         dictionary;         // RLE_DICTIONARY data pages
    std::int32_t encoding;           // parquet Encoding code of the data pages
    std::int32_t data_page_written_count;   // G2PQ-24: unlike page_count, not gated on emit_page_index
    StatBuf      st;
    // Page index: [page_off, page_off + page_count) into ParquetWriter::pages,
    // and where the two index structs landed in the file (filled at close).
    std::uint32_t page_off;
    std::uint32_t page_count;
    std::int64_t  col_index_off;
    std::int32_t  col_index_len;
    std::int64_t  off_index_off;
    std::int32_t  off_index_len;
    // Bloom filter: written just after the row group, so the offset is
    // patched in after the chunk itself.
    std::int64_t  bloom_off;
    std::int32_t  bloom_len;
    // G2PQ-25: SizeStatistics (ColumnMetaData field 16). See the
    // emit_size_statistics comment in bolt_parquet_write.h for what is and
    // isn't populated.
    bool          byte_array_bytes_known;
    std::int64_t  byte_array_bytes;
    bool          level_hist_known;
    std::uint8_t  max_def;    // valid only when level_hist_known
    std::uint8_t  max_rep;
    std::int64_t  def_hist[kPqWMaxDefBuckets];
    std::int64_t  rep_hist[kPqWMaxRepBuckets];
    // G2ICE-327: GeospatialStatistics (ColumnMetaData field 17) of a GEOMETRY / GEOGRAPHY chunk.
    std::uint8_t  geo;                 // the column's ParquetWriteColumn::geo (0: none)
    kernels::wkb::Bounds geo_bounds;   // zero-initialized by the chunk's memset = an empty fold
};

// One column chunk, encoded but not yet placed in the file. Every offset in
// `rec` and `pages` is RELATIVE to the start of `bytes`; the serial emit pass
// adds the chunk's base file position exactly once.
//
// Encoding into a buffer rather than straight to the sink is what lets the
// per-column encode run off the write path at all -- and it is a better
// serial shape too, since a chunk becomes one sink append instead of two per
// page.
struct ChunkOut {
    std::vector<std::uint8_t> bytes;
    std::vector<PageRec>      pages;
    std::vector<std::uint8_t> bloom;    // serialized filter, empty if none
    ChunkRec                  rec;
    bool                      ok;
};

// All mutable scratch one column-chunk encode needs. One instance per
// concurrent encode slot, never per column: a 256-column schema would
// otherwise hold 256 dictionaries at once.
struct ChunkWorkspace {
    // Storage for a NESTED column's sliced offsets view. slice_column cannot
    // allocate, and a list's offsets live in a BoltColumn of their own, so the
    // caller lends this one per encode slot.
    BoltColumn                 off_slice;
    DictBuilder                dict;
    std::vector<std::uint32_t> dict_idx;
    // DELTA encoder scratch (length / prefix / suffix arrays, suffix bytes).
    std::vector<std::int64_t>  i64a;
    std::vector<std::int64_t>  i64b;
    std::vector<std::uint8_t>  bytes;
    BloomBuilder               bloom;
};

struct RowGroupRec {
    std::int64_t  num_rows;
    std::int64_t  total_byte_size;
    std::uint32_t chunk_off;     // index into ParquetWriter::chunks
    std::uint32_t chunk_count;
    // RowGroup fields 5/6/7 (G2PQ-19/B8: declared-but-unpopulated fields a
    // reader may use for planning -- file_offset lets it seek straight to
    // this row group's first page, total_compressed_size lets it budget an
    // I/O read without walking every ColumnChunk, ordinal is this row
    // group's 0-based position in the file).
    std::int64_t  file_offset;
    std::int64_t  total_compressed_size;
    std::int16_t  ordinal;
    // RowGroup field 4 (B6): sort claims that VERIFIED true against this row
    // group's own data -- see write_one_row_group. n==0 emits no field 4.
    ParquetSortingColumn sorting_columns[kPwMaxSortingColumns];
    std::uint32_t         n_sorting_columns;
};

// One physical column chunk of the schema. A flat or LIST column is one leaf
// (nested == false, encoded from ParquetWriter::cols[col]); a column declared
// by a ParquetNestedNode tree is one leaf per leaf node, its path given as
// indices into ParquetWriter::nodes.
struct PwLeaf {
    std::uint32_t      col;
    bool               nested;
    std::uint8_t       path_len;
    std::uint8_t       max_def;
    std::uint8_t       max_rep;
    std::uint32_t      node_base;   // the column's table in ParquetWriter::nodes
    std::uint32_t      path[kPwMaxNestedDepth];
    ParquetWriteColumn sch;         // nested only: the leaf's flat schema
};

}  // namespace

// Fully-defined writer state (opaque to callers).
// Longest path `parquet_write_open` accepts. Every supported platform's own
// limit is at or below this (1024 on macOS, 4096 on Linux, ~32k only via the
// \\?\ prefix on Windows). Bounded because the writer must be able to DELETE
// its own file when close fails -- see parquet_write_close.
constexpr std::size_t kPwMaxPathLen = 4096u;

struct ParquetWriter {
    std::ofstream     fout;
    // The file this writer streams to, kept so a failed close can remove the
    // partial file rather than leave a footerless one behind. Empty for the
    // memory sink.
    char              path[kPwMaxPathLen];
    ParquetWriteOpts  opts;
    // G2ICE-327: every GEOMETRY / GEOGRAPHY crs, copied at open (the caller's strings are borrowed for open only).
    // Reserved once at its final size, so the cols' / nodes' geo_crs pointers into it never move.
    std::vector<char> geo_text;
    // The column descriptors, copied out of whichever storage the caller's
    // opts used (inline or wide_columns). opts.columns is not read after open.
    std::vector<ParquetWriteColumn> cols;
    // Physical leaf chunks in schema order, the nested columns' copied node
    // tables, and each logical column's first leaf.
    std::vector<PwLeaf>             leaves;
    std::vector<ParquetNestedNode>  nodes;
    std::vector<std::uint32_t>      col_first_leaf;
    std::int64_t      file_pos;        // bytes written
    std::uint64_t     sink_bytes = 0;
    std::uint64_t     sink_limit = INT64_MAX;
    bool              failed;
    // Footer accumulators.
    std::vector<ChunkRec>    chunks;
    std::vector<RowGroupRec> row_groups;
    std::int64_t      total_rows;
    // MEMORY SINK. When set, bytes accumulate in `mem` and `fout` is never
    // opened. Everything else -- page layout, offsets, footer -- is identical,
    // because `file_pos` was already the single source of truth for every
    // offset written into the metadata; the sink only decides where the bytes
    // land. That is what makes a memory-written file byte-identical to the
    // file-written one.
    bool                     to_mem;
    std::vector<std::uint8_t> mem;
    // Page index accumulator: every data page of every chunk, in write
    // order. Only populated when opts.emit_page_index is set. ChunkRec
    // carries the [page_off, page_off + page_count) window into it.
    std::vector<PageRec>     pages;
    // Encode slots. `ws` is one workspace per CONCURRENT encode (a wave), so
    // its length is the pool width, not the column count. `outs` is one
    // encoded chunk per wave slot, placed into the file serially afterwards.
    // Both are grown once and reused for the writer's lifetime.
    std::vector<ChunkWorkspace> ws;
    std::vector<ChunkOut>       outs;
    // Bloom filters for the row group currently being written. Flushed and
    // cleared at the end of each row group so live filter memory is bounded
    // by one row group's columns, not the file's.
    std::vector<std::vector<std::uint8_t>> rg_blooms;   // serialized
    std::vector<std::uint32_t>             rg_bloom_chunk;  // chunk index
};

namespace {

// Append to whichever sink is active. The ONE place that knows the difference.
bool sink_write(ParquetWriter* w, const void* p, std::size_t n) noexcept {
    assert(w != nullptr);
    assert(p != nullptr || n == 0u);
    assert(w->sink_bytes <= w->sink_limit);
    if (w->failed) return false;
    if (n > w->sink_limit - w->sink_bytes) { w->failed = true; return false; }
    if (n == 0u) return true;
    if (w->to_mem) {
        const std::uint8_t* b = static_cast<const std::uint8_t*>(p);
        // Allocation failure terminates rather than returning false: bolt
        // builds -fno-exceptions, so there is no throw to catch. That is the
        // SAME exposure the file path already carries -- the footer and every
        // compressed page are accumulated in std::vector here too -- so the
        // memory sink adds no new failure mode, it just holds the bytes longer.
        w->mem.insert(w->mem.end(), b, b + n);
        w->sink_bytes += n;
        return true;
    }
    w->fout.write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
    if (!w->fout.good()) { w->failed = true; return false; }
    w->sink_bytes += n;
    return true;
}

bool sink_ok(const ParquetWriter* w) noexcept {
    assert(w != nullptr);
    return w->to_mem ? !w->failed : w->fout.good();
}

// ===== type validation ====================================================

bool type_supported_flat(const ParquetWriteColumn& c) noexcept;
bool nested_column_valid(const ParquetWriteColumn& c) noexcept;

// G2PQ-27: normalizes a LIST column's nesting chain to `out[0..depth)`.
// list_depth == 0 (every pre-G2PQ-27 caller) yields depth 1 built from the
// legacy element_type/element_nullable pair -- byte-for-byte the same chain
// this column always described, so centralizing the read here changes no
// existing caller's behavior. list_depth >= 1 uses list_levels verbatim.
// Returns 0 (invalid) if list_depth exceeds kPwMaxListDepth.
std::uint32_t list_chain(const ParquetWriteColumn& sch,
                         ParquetListLevel out[kPwMaxListDepth]) noexcept {
    assert(sch.type == BoltType::List);
    assert(out != nullptr);
    if (sch.list_depth == 0u) {
        out[0].type = sch.element_type;
        out[0].nullable = sch.element_nullable;
        return 1u;
    }
    if (sch.list_depth > kPwMaxListDepth) return 0u;
    for (std::uint32_t i = 0; i < sch.list_depth; ++i) out[i] = sch.list_levels[i];
    return sch.list_depth;
}

// G2ICE-327: a GEOMETRY / GEOGRAPHY annotation is a plain BYTE_ARRAY column (no other annotation, no fixed length).
bool geo_column_ok(const ParquetWriteColumn& c) noexcept {
    if (c.geo == 0u) return c.geo_crs_len == 0u;
    if (c.geo > 2u || c.geo_algorithm > 4u || c.type != BoltType::Binary || c.fixed_len != 0u || c.logical != 0u) return false;
    if (c.geo_crs_len > kPwMaxGeoCrsBytes || (c.geo_crs == nullptr && c.geo_crs_len != 0u)) return false;
    return c.geo == 2u || c.geo_algorithm == 0u;
}

bool type_supported(const ParquetWriteColumn& c) noexcept {
    if (c.nested != nullptr || c.n_nested != 0u) return nested_column_valid(c);
    if (!geo_column_ok(c)) return false;
    if(c.integer_bits && !((c.integer_bits==8 || c.integer_bits==16 || c.integer_bits==32) ? c.type==BoltType::Int32 : c.integer_bits==64 && c.type==BoltType::Int64)) return false;
    if(c.timestamp_unit>3 || (c.timestamp_unit && c.type!=BoltType::Timestamp)) return false;
    if(c.time_micros && c.type!=BoltType::Int64) return false;
    switch (c.type) {
        case BoltType::Bool:
        case BoltType::Int32:
        case BoltType::Int64:
        case BoltType::UInt64:     // INT64 annotated UINT_64, with unsigned min/max
        case BoltType::Float32:
        case BoltType::Float64:
        case BoltType::Utf8:
        case BoltType::Binary:
        case BoltType::Date32:
        case BoltType::Timestamp:
            return true;
        case BoltType::UUID:       // FIXED_LEN_BYTE_ARRAY(16) annotated UUID; the 16 bytes are written as given
            return true;
        case BoltType::Decimal128:
            // Tolerate p=0 (no statistics use scale) but require scale < 38.
            return c.scale <= 38u && c.precision <= 38u;
        case BoltType::List: {
            // G2PQ-27: every non-terminal chain level must continue as List;
            // the terminal level must be a flat leaf type -- STRUCT/MAP are
            // still refused (see the header's "out of scope" note), and a
            // list of lists is now WRITABLE up to kPwMaxListDepth rather
            // than refused outright.
            ParquetListLevel chain[kPwMaxListDepth];
            const std::uint32_t depth = list_chain(c, chain);
            if (depth == 0u) return false;
            for (std::uint32_t i = 0; i + 1u < depth; ++i) {
                if (chain[i].type != BoltType::List) return false;
            }
            const ParquetListLevel& leaf = chain[depth - 1u];
            if (leaf.type == BoltType::List || leaf.type == BoltType::Struct ||
                leaf.type == BoltType::Map) {
                return false;
            }
            ParquetWriteColumn e{};
            e.type = leaf.type;
            e.scale = c.scale;
            e.precision = c.precision;
            return type_supported_flat(e);
        }
        default:
            return false;
    }
}

// The flat subset, used to validate a LIST's element without recursing into
// another List arm.
bool type_supported_flat(const ParquetWriteColumn& c) noexcept {
    switch (c.type) {
        case BoltType::Bool:
        case BoltType::Int32:
        case BoltType::Int64:
        case BoltType::UInt64:
        case BoltType::Float32:
        case BoltType::Float64:
        case BoltType::Utf8:
        case BoltType::Binary:
        case BoltType::Date32:
        case BoltType::Timestamp:
            return true;
        case BoltType::UUID:
            return true;
        case BoltType::Decimal128:
            return c.scale <= 38u && c.precision <= 38u;
        default:
            return false;
    }
}

std::int32_t bolt_to_pq_physical(BoltType t) noexcept {
    switch (t) {
        case BoltType::Bool:       return kPtBoolean;
        case BoltType::Int32:
        case BoltType::Date32:     return kPtInt32;
        case BoltType::Int64:
        case BoltType::UInt64:
        case BoltType::Timestamp:  return kPtInt64;
        case BoltType::Float32:    return kPtFloat;
        case BoltType::Float64:    return kPtDouble;
        case BoltType::Utf8:
        case BoltType::Binary:     return kPtByteArray;
        case BoltType::UUID:
        case BoltType::Decimal128: return kPtFlba;
        default:                   return kPtInt32;   // unreachable
    }
}

std::int32_t bolt_to_pq_converted(BoltType t) noexcept {
    switch (t) {
        case BoltType::Utf8:       return kConvUtf8;
        case BoltType::Date32:     return kConvDate;
        case BoltType::UInt64:     return kConvUint64;
        case BoltType::Timestamp:  return kConvTsMicro;
        case BoltType::Decimal128: return kConvDecimal;
        default:                   return -1;
    }
}

bool has_converted(BoltType t) noexcept {
    return bolt_to_pq_converted(t) >= 0;
}

// key_value_metadata validation (G2PQ-23): every key/value must actually fit
// its NUL-terminated buffer and a key must be non-empty (thrift KeyValue.key
// is `required`). Called from both open paths before anything is written, so
// a bad pair fails loudly at open rather than silently truncating on write.
bool file_kv_valid(const ParquetWriteOpts& o) noexcept {
    if (o.n_file_kv > kPwFileKvMaxPairs) return false;
    for (std::uint32_t i = 0; i < o.n_file_kv; ++i) {
        const std::size_t klen = strnlen(o.file_kv[i].key, kPwFileKvKeyBytes);
        const std::size_t vlen = strnlen(o.file_kv[i].value, kPwFileKvValBytes);
        if (klen == 0u || klen >= kPwFileKvKeyBytes) return false;
        if (vlen >= kPwFileKvValBytes) return false;
    }
    return true;
}

bool column_kv_valid(const ParquetWriteColumn& c) noexcept {
    if (c.n_column_kv > kPwColKvMaxPairs) return false;
    for (std::uint32_t i = 0; i < c.n_column_kv; ++i) {
        const std::size_t klen = strnlen(c.column_kv[i].key, kPwColKvKeyBytes);
        const std::size_t vlen = strnlen(c.column_kv[i].value, kPwColKvValBytes);
        if (klen == 0u || klen >= kPwColKvKeyBytes) return false;
        if (vlen >= kPwColKvValBytes) return false;
    }
    return true;
}

// ===== PLAIN value encoders ===============================================

bool encode_plain_fixed(const BoltColumn& col, std::size_t elem,
                        std::int64_t r_begin, std::int64_t r_end,
                        const std::uint8_t* def_bits,
                        bool nullable,
                        std::vector<std::uint8_t>* dst) noexcept {
    assert(dst != nullptr);
    assert(r_begin <= r_end);
    assert(col.data != nullptr || r_begin == r_end);
    const std::uint8_t* src = static_cast<const std::uint8_t*>(col.data);
    for (std::int64_t r = r_begin; r < r_end; ++r) {
        const bool valid = (!nullable) || def_bits[r] != 0;
        if (!valid) continue;
        const std::uint8_t* p = src + static_cast<std::size_t>(r) * elem;
        dst->insert(dst->end(), p, p + elem);
    }
    return true;
}

bool encode_plain_bool(const BoltColumn& col, std::int64_t r_begin,
                       std::int64_t r_end,
                       const std::uint8_t* def_bits, bool nullable,
                       std::vector<std::uint8_t>* dst) noexcept {
    assert(dst != nullptr);
    assert(r_begin <= r_end);
    assert(col.data != nullptr || r_begin == r_end);
    // BoltColumn stores bool as one byte per row (see bolt_types.h line 53).
    const std::uint8_t* src = static_cast<const std::uint8_t*>(col.data);
    // Pack PLAIN bool: bit-packed LE, 8 values per byte.
    std::uint8_t pack = 0;
    std::uint32_t nb = 0;
    for (std::int64_t r = r_begin; r < r_end; ++r) {
        const bool valid = (!nullable) || def_bits[r] != 0;
        if (!valid) continue;
        if (src[r] != 0u) pack = static_cast<std::uint8_t>(pack | (1u << nb));
        ++nb;
        if (nb == 8u) { dst->push_back(pack); pack = 0; nb = 0; }
    }
    if (nb != 0u) dst->push_back(pack);
    return true;
}

bool encode_plain_byte_array(const BoltColumn& col, std::int64_t r_begin,
                             std::int64_t r_end,
                             const std::uint8_t* def_bits, bool nullable,
                             std::vector<std::uint8_t>* dst) noexcept {
    assert(dst != nullptr);
    assert(r_begin <= r_end);
    // G2COV-45: this used to additionally assert col.data != nullptr (unless
    // the range is empty), which is WRONG for ColumnFormat::VarBinary -- that
    // layout's bytes live in col.dict_child, and row_val_bytes below already
    // handles a null `col.data` pool for it gracefully (its own assert two
    // lines into row_val_bytes carries the exact `|| format == VarBinary`
    // exemption this one lacked). The stricter assert aborted the process
    // before the graceful "can't read" path a few lines down ever ran --
    // caught by ParquetWriteVarBinary.FailedCloseRemovesThePartialFile once
    // bolt's own suite started running under Gestalt2's CI. col.data must
    // still be non-null for the two other physical layouts row_val_bytes
    // reads directly (Flat/View StringView); that is asserted inside
    // row_val_bytes itself.
    // Both physical Utf8/Binary layouts (StringView+spill and VarBinary
    // offsets+pool) resolve through row_val_bytes -- see its comment. This
    // used to open-code the StringView case, which is why a VarBinary column
    // (every MarbleDB SST block's Utf8) took the "spilled with no base" exit
    // and failed the row group. G2ICE-87.
    for (std::int64_t r = r_begin; r < r_end; ++r) {
        const bool valid = (!nullable) || def_bits[r] != 0;
        if (!valid) continue;
        const RowVal v = row_val_bytes(col, r);
        if (v.n == 0xFFFFFFFFu) return false;
        const std::uint32_t len = v.n;
        const std::uint8_t lb[4] = {
            static_cast<std::uint8_t>(len & 0xFFu),
            static_cast<std::uint8_t>((len >> 8) & 0xFFu),
            static_cast<std::uint8_t>((len >> 16) & 0xFFu),
            static_cast<std::uint8_t>((len >> 24) & 0xFFu),
        };
        dst->insert(dst->end(), lb, lb + 4);
        if (len == 0u) continue;
        dst->insert(dst->end(), v.p, v.p + len);
    }
    return true;
}

// ===== def-level packing ==================================================

// Fill def_bits[0..n_rows) with 0/1 from the column's validity bitmap.
// Counts nulls into *null_count.
void fill_def_bits(const BoltColumn& col, std::int64_t n_rows,
                   std::uint8_t* def_bits,
                   std::int64_t* null_count) noexcept {
    assert(def_bits != nullptr);
    assert(null_count != nullptr);
    const std::uint8_t* bm = col.validity;
    const std::int64_t off = col.validity_offset;
    std::int64_t nulls = 0;
    for (std::int64_t r = 0; r < n_rows; ++r) {
        const std::uint8_t v = read_valid(bm, off, r);
        def_bits[r] = v;
        if (v == 0u) ++nulls;
    }
    *null_count = nulls;
}

// ===== statistics (PLAIN min/max bytes — what the reader will copy) =======

// Helpers that write little-endian fixed-width values into the dst buffer.
template <typename T>
void write_le(std::uint8_t* dst, T v) noexcept {
    std::memcpy(dst, &v, sizeof(T));
}

// Unsigned byte-wise lexicographic compare; shorter-prefix compares less.
// (The UTF8/BYTE_ARRAY sort order min_value/max_value are defined against.)
int stat_lex_cmp(const std::uint8_t* a, std::uint32_t a_len,
                 const std::uint8_t* b, std::uint32_t b_len) noexcept {
    const std::uint32_t n = (a_len < b_len) ? a_len : b_len;
    const int c = (n != 0) ? std::memcmp(a, b, n) : 0;
    if (c != 0) return c;
    return (a_len < b_len) ? -1 : (a_len > b_len ? 1 : 0);
}

// Utf8/Binary chunk stats (G2FEAT-21). Emits full min/max byte strings —
// never a truncated bound (a truncated max without the spec's
// increment-last-byte adjustment would be an INVALID upper bound). A chunk
// containing any value longer than the stat buffer (== the reader's
// kPqMaxStatBytes) therefore omits stats entirely; omission is always
// legal and the reader treats it as "cannot prune".
bool compute_stats_utf8(const BoltColumn& col, std::int64_t r_begin,
                        std::int64_t r_end,
                        const std::uint8_t* def_bits, bool nullable,
                        StatBuf* rec) noexcept {
    assert(rec != nullptr);
    assert(r_begin <= r_end);
    // G2COV-45: see encode_plain_byte_array above -- the same
    // format-unaware assert was wrong for ColumnFormat::VarBinary here too.
    // Layout-agnostic byte access (StringView+spill OR VarBinary
    // offsets+pool) -- see row_val_bytes. G2ICE-87.
    const std::uint8_t* mn_p = nullptr; std::uint32_t mn_n = 0;
    const std::uint8_t* mx_p = nullptr; std::uint32_t mx_n = 0;
    for (std::int64_t r = r_begin; r < r_end; ++r) {
        const bool valid = (!nullable) || def_bits[r] != 0;
        if (!valid) continue;
        const RowVal v = row_val_bytes(col, r);
        if (v.n == 0xFFFFFFFFu) return true;           // can't read: omit
        const std::uint32_t len = v.n;
        if (len > sizeof(rec->min_buf)) return true;   // omit stats (see above)
        // An empty value has no bytes; keep a non-null pointer so memcpy of
        // length 0 below stays defined.
        static const std::uint8_t kEmpty[1] = {0};
        const std::uint8_t* p = (v.p != nullptr) ? v.p : kEmpty;
        if (mn_p == nullptr || stat_lex_cmp(p, len, mn_p, mn_n) < 0) {
            mn_p = p; mn_n = len;
        }
        if (mx_p == nullptr || stat_lex_cmp(p, len, mx_p, mx_n) > 0) {
            mx_p = p; mx_n = len;
        }
    }
    if (mn_p == nullptr) return true;   // all null -> no min/max
    std::memcpy(rec->min_buf, mn_p, mn_n);
    std::memcpy(rec->max_buf, mx_p, mx_n);
    rec->min_len = mn_n;
    rec->max_len = mx_n;
    rec->have_stats = true;
    return true;
}

// G2ICE-327: a GEOMETRY / GEOGRAPHY chunk carries no min / max (its sort order is undefined); its values' WKB is folded
// into GeospatialStatistics instead. `def` (nullable only) marks defined rows; rows [r0, r1) of `col`.
void geo_chunk_stats(const BoltColumn& col, std::int64_t r0, std::int64_t r1, const std::uint8_t* def,
                     std::uint8_t geo, ChunkRec* rec) noexcept;

bool compute_stats(const BoltColumn& col, std::int64_t r_begin,
                   std::int64_t r_end,
                   const std::uint8_t* def_bits, bool nullable,
                   StatBuf* rec) noexcept {
    assert(rec != nullptr);
    assert(r_begin <= r_end);
    rec->have_stats = false;
    rec->min_len = rec->max_len = 0u;
    if (r_begin == r_end) return true;
    const auto valid_at = [&](std::int64_t r) noexcept {
        return (!nullable) || def_bits[r] != 0;
    };
    // Find first valid row in the range.
    std::int64_t r0 = -1;
    for (std::int64_t r = r_begin; r < r_end; ++r) {
        if (valid_at(r)) { r0 = r; break; }
    }
    if (r0 < 0) return true;   // all null -> no min/max
    switch (col.type) {
        case BoltType::Int32:
        case BoltType::Date32: {
            const auto* p = static_cast<const std::int32_t*>(col.data);
            std::int32_t mn = p[r0], mx = p[r0];
            for (std::int64_t r = r0 + 1; r < r_end; ++r) {
                if (!valid_at(r)) continue;
                if (p[r] < mn) mn = p[r];
                if (p[r] > mx) mx = p[r];
            }
            write_le<std::int32_t>(rec->min_buf, mn);
            write_le<std::int32_t>(rec->max_buf, mx);
            rec->min_len = rec->max_len = 4u;
            rec->have_stats = true;
            return true;
        }
        case BoltType::UInt64: {
            const auto* p = static_cast<const std::uint64_t*>(col.data);
            std::uint64_t mn = p[r0], mx = p[r0];
            for (std::int64_t r = r0 + 1; r < r_end; ++r) {
                if (!valid_at(r)) continue;
                if (p[r] < mn) mn = p[r];
                if (p[r] > mx) mx = p[r];
            }
            write_le<std::uint64_t>(rec->min_buf, mn);
            write_le<std::uint64_t>(rec->max_buf, mx);
            rec->min_len = rec->max_len = 8u;
            rec->have_stats = true;
            return true;
        }
        case BoltType::Int64:
        case BoltType::Timestamp: {
            const auto* p = static_cast<const std::int64_t*>(col.data);
            std::int64_t mn = p[r0], mx = p[r0];
            for (std::int64_t r = r0 + 1; r < r_end; ++r) {
                if (!valid_at(r)) continue;
                if (p[r] < mn) mn = p[r];
                if (p[r] > mx) mx = p[r];
            }
            write_le<std::int64_t>(rec->min_buf, mn);
            write_le<std::int64_t>(rec->max_buf, mx);
            rec->min_len = rec->max_len = 8u;
            rec->have_stats = true;
            return true;
        }
        case BoltType::Float32: {
            const auto* p = static_cast<const float*>(col.data);
            bool seen = false;
            float mn = 0.0f, mx = 0.0f;
            for (std::int64_t r = r0; r < r_end; ++r) {
                if (!valid_at(r)) continue;
                const float v = p[r];
                if (v != v) continue;               // NaN: never a bound
                if (!seen) { mn = mx = v; seen = true; continue; }
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (!seen) return true;                 // all NaN -> omit stats
            // Spec recommendation: a zero min is written as -0.0 and a zero
            // max as +0.0 so both signed zeros lie inside [min, max].
            if (mn == 0.0f) mn = -0.0f;
            if (mx == 0.0f) mx = +0.0f;
            write_le<float>(rec->min_buf, mn);
            write_le<float>(rec->max_buf, mx);
            rec->min_len = rec->max_len = 4u;
            rec->have_stats = true;
            return true;
        }
        case BoltType::Float64: {
            const auto* p = static_cast<const double*>(col.data);
            bool seen = false;
            double mn = 0.0, mx = 0.0;
            for (std::int64_t r = r0; r < r_end; ++r) {
                if (!valid_at(r)) continue;
                const double v = p[r];
                if (v != v) continue;               // NaN: never a bound
                if (!seen) { mn = mx = v; seen = true; continue; }
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (!seen) return true;                 // all NaN -> omit stats
            if (mn == 0.0) mn = -0.0;
            if (mx == 0.0) mx = +0.0;
            write_le<double>(rec->min_buf, mn);
            write_le<double>(rec->max_buf, mx);
            rec->min_len = rec->max_len = 8u;
            rec->have_stats = true;
            return true;
        }
        case BoltType::Bool: {
            // BoltColumn stores bool one byte per row; the Statistics
            // payload for BOOLEAN is a single PLAIN byte 0x00 / 0x01.
            const auto* p = static_cast<const std::uint8_t*>(col.data);
            std::uint8_t mn = 1u, mx = 0u;
            for (std::int64_t r = r0; r < r_end; ++r) {
                if (!valid_at(r)) continue;
                const std::uint8_t v = (p[r] != 0u) ? 1u : 0u;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (mn > mx) return true;   // unreachable (r0 valid) — safety
            rec->min_buf[0] = mn;
            rec->max_buf[0] = mx;
            rec->min_len = rec->max_len = 1u;
            rec->have_stats = true;
            return true;
        }
        case BoltType::Utf8:
        case BoltType::Binary:
            return compute_stats_utf8(col, r_begin, r_end, def_bits, nullable, rec);
        default:
            // Decimal128: min/max skipped (v1 gap, documented in the header).
            return true;
    }
}

void geo_chunk_stats(const BoltColumn& col, std::int64_t r0, std::int64_t r1, const std::uint8_t* def,
                     std::uint8_t geo, ChunkRec* rec) noexcept {
    assert(rec != nullptr && geo != 0u);
    assert(r0 >= 0 && r1 >= r0);
    rec->st.have_stats = false;
    rec->geo = geo;
    for (std::int64_t r = r0; r < r1 && !rec->geo_bounds.incomplete; ++r) {   // bounded: the chunk's rows
        if ((def != nullptr && def[r] == 0u) || col.is_null(r)) continue;
        const std::uint8_t* p = nullptr;
        std::int32_t n = 0;
        col.utf8_at(r, &p, &n);
        if (n < 0) { rec->geo_bounds.incomplete = true; break; }
        (void)kernels::wkb::bounds_add(&rec->geo_bounds, p, static_cast<std::size_t>(n));
    }
}

// G2PQ-25: SizeStatistics.unencoded_byte_array_data_bytes -- sum of each
// LOGICAL value's raw byte length (col/row_val_bytes resolves both the
// StringView+spill and VarBinary layouts, so this is correct whether or not
// the chunk ends up dictionary-encoded: it counts every row's value once,
// not once per distinct dictionary entry). Caller must only call this for a
// BYTE_ARRAY physical column (Utf8/Binary) -- the spec is explicit this
// field is not for FIXED_LEN_BYTE_ARRAY (Decimal128) or anything else.
// Returns false (byte count unusable) only when a value's bytes cannot be
// resolved at all -- same "omit rather than fail the chunk" stance as
// compute_stats_utf8's oversized-value skip.
bool sum_byte_array_data_bytes(const BoltColumn& col, std::int64_t r_begin,
                               std::int64_t r_end,
                               const std::uint8_t* def_bits, bool nullable,
                               std::int64_t* out) noexcept {
    assert(out != nullptr);
    assert(r_begin <= r_end);
    assert(col.data != nullptr || r_begin == r_end);
    std::int64_t total = 0;
    for (std::int64_t r = r_begin; r < r_end; ++r) {
        const bool valid = (!nullable) || def_bits[r] != 0;
        if (!valid) continue;
        const RowVal v = row_val_bytes(col, r);
        if (v.n == 0xFFFFFFFFu) return false;
        total += static_cast<std::int64_t>(v.n);
    }
    *out = total;
    return true;
}

// ===== compression =========================================================

// Writer codec ids (ParquetWriteOpts::compression) -> parquet CompressionCodec.
constexpr std::uint8_t kPwCodecNone   = 0;
constexpr std::uint8_t kPwCodecSnappy = 1;
constexpr std::uint8_t kPwCodecLz4Raw = 4;
constexpr std::uint8_t kPwCodecGzip   = 2;
constexpr std::uint8_t kPwCodecZstd   = 3;

std::int32_t pq_codec_code(std::uint8_t c) noexcept {
    switch (c) {
        case kPwCodecSnappy: return kCodecSnappy;
        case kPwCodecLz4Raw: return kCodecLz4Raw;
        case kPwCodecGzip:   return kCodecGzip;
        case kPwCodecZstd:   return kCodecZstd;
        default:             return kCodecUncompressed;
    }
}

bool pw_codec_supported(std::uint8_t c) noexcept {
    return c == kPwCodecNone || c == kPwCodecSnappy ||
           c == kPwCodecLz4Raw || c == kPwCodecGzip || c == kPwCodecZstd;
}


bool maybe_compress(const std::uint8_t* src, std::size_t src_len,
                    std::uint8_t codec, std::vector<std::uint8_t>* dst) noexcept {
    assert(dst != nullptr);
    if (codec == 0u) {
        dst->assign(src, src + src_len);
        return true;
    }
    if (codec == 1u) {
        const std::size_t cap = snappy_max_compressed_len(src_len);
        dst->resize(cap);
        std::uint64_t out_len = 0;
        if (!snappy_compress(src, src_len, dst->data(), cap, &out_len)) {
            return false;
        }
        dst->resize(static_cast<std::size_t>(out_len));
        return true;
    }
    if (codec == kPwCodecZstd) {
        // The encoder is the build's selection (BOLT_ZSTD_ENCODER); it keeps one context per
        // thread, which parallel column encoding needs.
        const std::uint64_t cap = zstd_max_compressed_len(src_len);
        if (cap == 0) return false;
        dst->resize(static_cast<std::size_t>(cap));
        std::uint64_t out_len = cap;
        if (zstd_compress(src, src_len, dst->data(), &out_len, kZstdDefaultLevel) != kCodecOk) {
            return false;
        }
        dst->resize(static_cast<std::size_t>(out_len));
        return true;
    }
    if (codec == kPwCodecGzip) {
        const std::size_t cap = static_cast<std::size_t>(gzip_bound(src_len));
        dst->resize(cap);
        std::uint64_t out_len = 0;
        // The DeflateState is 256 KiB: one per thread (parallel column
        // encoding runs this concurrently), heap-backed so it stays out of
        // every thread's static TLS.
        struct GzStateTag {};
        DeflateState* gz_state = bolt::tls_scratch<GzStateTag, DeflateState>();
        if (gz_state == nullptr) return false;
        if (!gzip_compress(src, src_len, dst->data(), cap, &out_len,
                           gz_state)) {
            return false;
        }
        dst->resize(static_cast<std::size_t>(out_len));
        return true;
    }
    if (codec == kPwCodecLz4Raw) {
        const std::size_t cap =
            static_cast<std::size_t>(lz4_raw_bound(src_len));
        dst->resize(cap);
        std::uint64_t out_len = 0;
        if (!lz4_raw_compress(src, src_len, dst->data(), cap, &out_len)) {
            return false;
        }
        dst->resize(static_cast<std::size_t>(out_len));
        return true;
    }
    return false;
}

// ColumnIndex / OffsetIndex emission. Needs the thrift codec, stat_lex_cmp,
// PageRec and ParquetWriter, so it is included here rather than at the top.
#include "bolt_parquet_write_index.inc"

// ===== page header writer =================================================

// PageHeader for a v1 DATA_PAGE. `num_values` counts rows INCLUDING nulls --
// it is the number of definition levels, which is what a reader advances the
// row cursor by.
void write_page_header(std::vector<std::uint8_t>* hdr,
                       std::int32_t unc, std::int32_t cmp,
                       std::int32_t num_values,
                       std::int32_t encoding) noexcept {
    assert(hdr != nullptr);
    assert(unc >= 0 && cmp >= 0);
    TcOut o{hdr};
    tc_put_field(&o, 1, kFI32);
    tc_put_zigzag(&o, kPageData);
    tc_put_field(&o, 2, kFI32);
    tc_put_zigzag(&o, unc);
    tc_put_field(&o, 3, kFI32);
    tc_put_zigzag(&o, cmp);
    // DataPageHeader (field 5)
    tc_put_field(&o, 5, kFStruct);
    {
        tc_put_field(&o, 1, kFI32);
        tc_put_zigzag(&o, num_values);
        tc_put_field(&o, 2, kFI32);
        tc_put_zigzag(&o, encoding);
        tc_put_field(&o, 3, kFI32);
        tc_put_zigzag(&o, kEncRle);     // def-level encoding
        tc_put_field(&o, 4, kFI32);
        tc_put_zigzag(&o, kEncRle);     // rep-level encoding (unused; flat)
        tc_put_stop(&o);
    }
    tc_put_stop(&o);
}

// PageHeader for a DATA_PAGE_V2. The level byte lengths are what make this
// format worth having: a reader knows exactly how many bytes to step over
// without decompressing anything, because v2 stores the levels RAW ahead of
// the (separately compressed) values.
//
// `unc` and `cmp` both INCLUDE the level bytes -- the levels are not
// compressed, so they contribute their own length to each. Getting that wrong
// makes a reader compute a negative values length.
void write_page_header_v2(std::vector<std::uint8_t>* hdr,
                          std::int32_t unc, std::int32_t cmp,
                          std::int32_t num_values, std::int32_t num_nulls,
                          std::int32_t num_rows, std::int32_t encoding,
                          std::int32_t def_len, std::int32_t rep_len,
                          bool is_compressed) noexcept {
    assert(hdr != nullptr);
    assert(unc >= 0 && cmp >= 0);
    assert(def_len >= 0 && rep_len >= 0);
    assert(num_nulls >= 0 && num_nulls <= num_values);
    TcOut o{hdr};
    tc_put_field(&o, 1, kFI32);
    tc_put_zigzag(&o, kPageDataV2);
    tc_put_field(&o, 2, kFI32);
    tc_put_zigzag(&o, unc);
    tc_put_field(&o, 3, kFI32);
    tc_put_zigzag(&o, cmp);
    // DataPageHeaderV2 (field 8)
    tc_put_field(&o, 8, kFStruct);
    {
        tc_put_field(&o, 1, kFI32);
        tc_put_zigzag(&o, num_values);
        tc_put_field(&o, 2, kFI32);
        tc_put_zigzag(&o, num_nulls);
        tc_put_field(&o, 3, kFI32);
        tc_put_zigzag(&o, num_rows);
        tc_put_field(&o, 4, kFI32);
        tc_put_zigzag(&o, encoding);
        tc_put_field(&o, 5, kFI32);
        tc_put_zigzag(&o, def_len);
        tc_put_field(&o, 6, kFI32);
        tc_put_zigzag(&o, rep_len);
        // 7 is_compressed: a thrift compact bool inside a struct is carried
        // BY the field header type, with no separate value byte.
        tc_put_field(&o, 7, is_compressed ? kFTrue : kFFalse);
        tc_put_stop(&o);
    }
    tc_put_stop(&o);
}

// PageHeader for a DICTIONARY_PAGE. The dictionary itself is PLAIN-encoded;
// the modern encoding code for that is PLAIN (0). parquet-mr historically
// wrote PLAIN_DICTIONARY (2) here and readers accept both -- bolt's reader
// ignores the field for dictionary pages entirely (decode_dict_page keys off
// the physical type), and pyarrow accepts PLAIN.
void write_dict_page_header(std::vector<std::uint8_t>* hdr,
                            std::int32_t unc, std::int32_t cmp,
                            std::int32_t num_values) noexcept {
    assert(hdr != nullptr);
    assert(unc >= 0 && cmp >= 0);
    TcOut o{hdr};
    tc_put_field(&o, 1, kFI32);
    tc_put_zigzag(&o, kPageDict);
    tc_put_field(&o, 2, kFI32);
    tc_put_zigzag(&o, unc);
    tc_put_field(&o, 3, kFI32);
    tc_put_zigzag(&o, cmp);
    // DictionaryPageHeader (field 7)
    tc_put_field(&o, 7, kFStruct);
    {
        tc_put_field(&o, 1, kFI32);
        tc_put_zigzag(&o, num_values);
        tc_put_field(&o, 2, kFI32);
        tc_put_zigzag(&o, kEncPlain);
        tc_put_field(&o, 3, kFFalse);   // is_sorted = false
        tc_put_stop(&o);
    }
    tc_put_stop(&o);
}

// ===== chunk writer (one column of one row group) ========================

// Effective, clamped page / dictionary budgets. 0 means "the default", never
// "unlimited" -- see the header: an unlimited page overflows the int32 size
// fields in the page header and emits a corrupt file.
std::uint32_t page_budget_bytes(const ParquetWriteOpts& o) noexcept {
    std::uint32_t b = (o.data_page_target_bytes != 0u) ? o.data_page_target_bytes
                                                       : kPwDefaultPageBytes;
    if (b < kPwMinPageBytes) b = kPwMinPageBytes;
    if (b > kPwMaxPageBytes) b = kPwMaxPageBytes;
    assert(b >= kPwMinPageBytes && b <= kPwMaxPageBytes);
    return b;
}

std::uint32_t dict_budget_bytes(const ParquetWriteOpts& o) noexcept {
    const std::uint32_t b = (o.dictionary_max_bytes != 0u)
        ? o.dictionary_max_bytes : kPwDefaultDictBytes;
    assert(b > 0u);
    return b;
}

// BOOLEAN is deliberately excluded: a two-entry dictionary plus an index
// stream is strictly larger than the one-bit-per-value PLAIN form, which is
// why parquet-mr and Arrow never dictionary-encode it either.
bool dict_eligible(BoltType t) noexcept {
    switch (t) {
        case BoltType::Int32:
        case BoltType::Date32:
        case BoltType::Float32:
        case BoltType::Int64:
        case BoltType::UInt64:
        case BoltType::Timestamp:
        case BoltType::Float64:
        case BoltType::Decimal128:
        case BoltType::UUID:
        case BoltType::Utf8:
        case BoltType::Binary:
            return true;
        default:
            return false;
    }
}

// Which encodings a type can carry. Consulted at open (to reject a caller's
// impossible request loudly) and when resolving Auto.
bool encoding_applies(PqWriteEncoding e, BoltType t) noexcept {
    switch (e) {
        case PqWriteEncoding::Auto:
        case PqWriteEncoding::Plain:
            return true;
        case PqWriteEncoding::Dictionary:
            return dict_eligible(t);
        case PqWriteEncoding::DeltaBinaryPacked:
            // INT32/INT64 physical only -- Date32 and Timestamp are those.
            return t == BoltType::Int32 || t == BoltType::Int64 || t == BoltType::UInt64 ||
                   t == BoltType::Date32 || t == BoltType::Timestamp;
        case PqWriteEncoding::DeltaLengthByteArray:
        case PqWriteEncoding::DeltaByteArray:
            return t == BoltType::Utf8 || t == BoltType::Binary;
        case PqWriteEncoding::ByteStreamSplit:
            // FLOAT/DOUBLE, plus the fixed-width integer and FLBA types the
            // spec added in 2.9 -- which is what bolt's reader accepts.
            return t == BoltType::Float32 || t == BoltType::Float64 ||
                   t == BoltType::Int32 || t == BoltType::Int64 || t == BoltType::UInt64 ||
                   t == BoltType::Date32 || t == BoltType::Timestamp ||
                   t == BoltType::Decimal128;
    }
    return false;
}

// Resolve a column's encoding. Auto is the ONLY value that consults
// use_dictionary; naming an encoding overrides it, matching Arrow.
PqWriteEncoding resolve_encoding(const ParquetWriteColumn& sch,
                                 const ParquetWriteOpts& o) noexcept {
    const PqWriteEncoding want = static_cast<PqWriteEncoding>(sch.encoding);
    if (sch.type == BoltType::Binary && sch.fixed_len != 0u) return PqWriteEncoding::Plain;   // FLBA: plain only
    if (want != PqWriteEncoding::Auto) return want;
    if (o.use_dictionary && dict_eligible(sch.type)) {
        return PqWriteEncoding::Dictionary;
    }
    return PqWriteEncoding::Plain;
}

// The parquet Encoding code a resolved encoding writes into its data pages.
std::int32_t pq_encoding_code(PqWriteEncoding e) noexcept {
    switch (e) {
        case PqWriteEncoding::Dictionary:           return kEncRleDict;
        case PqWriteEncoding::DeltaBinaryPacked:    return kEncDeltaBinaryPacked;
        case PqWriteEncoding::DeltaLengthByteArray: return kEncDeltaLenByteArray;
        case PqWriteEncoding::DeltaByteArray:       return kEncDeltaByteArray;
        case PqWriteEncoding::ByteStreamSplit:      return kEncByteStreamSplit;
        default:                                    return kEncPlain;
    }
}

// PLAIN-encode rows [r0, r1) of one column.
bool encode_plain_range(const BoltColumn& col, const ParquetWriteColumn& sch,
                        std::int64_t r0, std::int64_t r1,
                        const std::uint8_t* def_bits, bool nullable,
                        std::vector<std::uint8_t>* dst) noexcept {
    assert(dst != nullptr);
    assert(r0 <= r1);
    switch (sch.type) {
        case BoltType::Bool:
            return encode_plain_bool(col, r0, r1, def_bits, nullable, dst);
        case BoltType::Int32:
        case BoltType::Date32:
        case BoltType::Float32:
            return encode_plain_fixed(col, 4, r0, r1, def_bits, nullable, dst);
        case BoltType::Int64:
        case BoltType::UInt64:
        case BoltType::Timestamp:
        case BoltType::Float64:
            return encode_plain_fixed(col, 8, r0, r1, def_bits, nullable, dst);
        case BoltType::Utf8:
        case BoltType::Binary:
            if (sch.type == BoltType::Binary && sch.fixed_len != 0u) {    // FLBA: the bytes alone, each exactly fixed_len
                for (std::int64_t r = r0; r < r1; ++r) {
                    if (nullable && def_bits[r] == 0u) continue;
                    const RowVal v = row_val_bytes(col, r);
                    if (v.n != sch.fixed_len) return false;
                    dst->insert(dst->end(), v.p, v.p + v.n);
                }
                return true;
            }
            return encode_plain_byte_array(col, r0, r1, def_bits, nullable, dst);
        case BoltType::Decimal128: {
            const auto* p = static_cast<const std::uint8_t*>(col.data);
            if (p == nullptr && r0 != r1) return false;
            for (std::int64_t r = r0; r < r1; ++r) {
                if (nullable && def_bits[r] == 0u) continue;
                std::uint8_t be[16];
                decimal_to_be(p + r * 16, be);
                dst->insert(dst->end(), be, be + 16);
            }
            return true;
        }
        case BoltType::UUID: {                // canonical (big-endian) bytes, as the lane holds them
            const auto* p = static_cast<const std::uint8_t*>(col.data);
            if (p == nullptr && r0 != r1) return false;
            for (std::int64_t r = r0; r < r1; ++r) {
                if (nullable && def_bits[r] == 0u) continue;
                dst->insert(dst->end(), p + r * 16, p + r * 16 + 16);
            }
            return true;
        }
        default:
            return false;
    }
}

// Prepend the def-level stream to `values` to form the final page payload.
// Layout (v1): [u32 LE hybrid byte length][hybrid bytes][values]. A REQUIRED
// column has no def levels and the payload is the values verbatim.
// v1 prefixes the def-level stream with its own u32 byte length; v2 does not,
// because DataPageHeaderV2 carries definition_levels_byte_length instead.
// `*out_level_bytes` reports how many leading bytes of the payload are levels
// -- v2 needs that both for the header and to know what NOT to compress.
bool build_page_payload(const std::vector<std::uint8_t>& values,
                        const std::uint8_t* def_bits, bool nullable,
                        std::int64_t r0, std::int64_t r1, bool v2,
                        std::vector<std::uint8_t>* payload,
                        std::uint32_t* out_level_bytes) noexcept {
    assert(payload != nullptr && out_level_bytes != nullptr);
    assert(r0 <= r1);
    payload->clear();
    *out_level_bytes = 0;
    if (nullable) {
        assert(def_bits != nullptr);
        std::vector<std::uint8_t> def_hybrid;
        const std::uint32_t n = static_cast<std::uint32_t>(r1 - r0);
        if (!def_levels_encode(def_bits + r0, n, &def_hybrid)) return false;
        const std::uint32_t dlen = static_cast<std::uint32_t>(def_hybrid.size());
        if (!v2) {
            const std::uint8_t lb[4] = {
                static_cast<std::uint8_t>(dlen & 0xFFu),
                static_cast<std::uint8_t>((dlen >> 8) & 0xFFu),
                static_cast<std::uint8_t>((dlen >> 16) & 0xFFu),
                static_cast<std::uint8_t>((dlen >> 24) & 0xFFu),
            };
            payload->insert(payload->end(), lb, lb + 4);
        }
        payload->insert(payload->end(), def_hybrid.begin(), def_hybrid.end());
        if (v2) *out_level_bytes = dlen;
    }
    payload->insert(payload->end(), values.begin(), values.end());
    return true;
}

// Compress `payload`, write [header][body], and fold the page's sizes into
// `rec`. `dict_page` selects the dictionary page header. Fails closed if the
// page would overflow the int32 size fields rather than truncating them --
// the bug this page-splitting work exists to remove.
// How to write one page. Grouped into a struct because v2 needs five more
// facts than v1 and threading them as positional arguments was already at the
// limit of readable.
struct PageSpec {
    bool          dict_page;
    bool          v2;
    std::int64_t  num_values;    // rows in the page, INCLUDING nulls
    std::int64_t  num_nulls;
    std::int32_t  encoding;
    std::uint32_t level_bytes;   // v2: leading payload bytes that are levels
    std::uint32_t rep_bytes;     // v2: of those, the repetition levels
    std::int64_t  num_rows;      // v2: records in the page; 0 = num_values
};

bool emit_page(ParquetWriter* w, ChunkOut* out,
               const std::vector<std::uint8_t>& payload, const PageSpec& spec,
               ChunkRec* rec,
               std::int64_t* out_offset, std::int32_t* out_size) noexcept {
    assert(w != nullptr && rec != nullptr && out != nullptr);
    assert(spec.num_values >= 0 && spec.num_nulls >= 0);
    assert(spec.level_bytes <= payload.size());
    assert(spec.rep_bytes <= spec.level_bytes);
    if (payload.size() > 0x7FFFFFFFull) return false;
    if (spec.num_values > 0x7FFFFFFF) return false;
    const std::int32_t unc = static_cast<std::int32_t>(payload.size());

    // v2 compresses ONLY the values: the levels are stored raw so a reader can
    // step over them without inflating anything. So the codec is applied from
    // level_bytes onward and the level bytes are copied through verbatim.
    const std::uint32_t lv = spec.v2 ? spec.level_bytes : 0u;
    std::vector<std::uint8_t> compressed;
    if (!maybe_compress(payload.data() + lv, payload.size() - lv,
                        w->opts.compression, &compressed)) {
        return false;
    }
    if (compressed.size() + lv > 0x7FFFFFFFull) return false;
    const std::int32_t cmp =
        static_cast<std::int32_t>(compressed.size() + lv);

    std::vector<std::uint8_t> hdr;
    if (spec.dict_page) {
        write_dict_page_header(&hdr, unc, cmp,
                               static_cast<std::int32_t>(spec.num_values));
    } else if (spec.v2) {
        write_page_header_v2(
            &hdr, unc, cmp, static_cast<std::int32_t>(spec.num_values),
            static_cast<std::int32_t>(spec.num_nulls),
            static_cast<std::int32_t>(spec.num_rows > 0 ? spec.num_rows
                                                        : spec.num_values),
            spec.encoding, static_cast<std::int32_t>(lv - spec.rep_bytes),
            static_cast<std::int32_t>(spec.rep_bytes),
            w->opts.compression != 0u);
    } else {
        write_page_header(&hdr, unc, cmp,
                          static_cast<std::int32_t>(spec.num_values),
                          spec.encoding);
    }

    // Offsets are relative to the chunk buffer; the emit pass rebases them.
    const std::int64_t off = static_cast<std::int64_t>(out->bytes.size());
    out->bytes.insert(out->bytes.end(), hdr.begin(), hdr.end());
    if (lv != 0u) {
        out->bytes.insert(out->bytes.end(), payload.begin(),
                          payload.begin() + lv);
    }
    out->bytes.insert(out->bytes.end(), compressed.begin(), compressed.end());
    const std::size_t total = hdr.size() + compressed.size() + lv;
    rec->total_unc += static_cast<std::int64_t>(hdr.size()) + unc;
    rec->total_cmp += static_cast<std::int64_t>(hdr.size()) + cmp;
    if (out_offset != nullptr) *out_offset = off;
    if (out_size != nullptr) *out_size = static_cast<std::int32_t>(total);
    return true;
}

// Record one data page in the writer's page table (consumed at close by the
// ColumnIndex / OffsetIndex writers). Only populated when the caller asked
// for a page index; otherwise the table stays empty and costs nothing.
void note_page(ParquetWriter* w, ChunkOut* out, ChunkRec* rec,
               std::int64_t offset, std::int32_t size, std::int64_t first_row,
               std::int64_t nulls, std::int64_t n_vals,
               const StatBuf& st) noexcept {
    assert(w != nullptr && rec != nullptr && out != nullptr);
    assert(nulls >= 0 && n_vals >= 0);
    ++rec->data_page_written_count;   // G2PQ-24: correct even with page index off
    if (!w->opts.emit_page_index) return;
    PageRec pr;
    std::memset(&pr, 0, sizeof(pr));
    pr.offset = offset;
    pr.comp_size = size;
    pr.first_row = first_row;
    pr.null_count = nulls;
    pr.all_null = (n_vals > 0) && (nulls == n_vals);
    pr.st = st;
    out->pages.push_back(pr);
    ++rec->page_count;
}

// Count nulls in [r0, r1). Branch-free accumulate over the def bits.
std::int64_t count_nulls(const std::uint8_t* def_bits, bool nullable,
                         std::int64_t r0, std::int64_t r1) noexcept {
    assert(r0 <= r1);
    if (!nullable) return 0;
    assert(def_bits != nullptr);
    std::int64_t n = 0;
    for (std::int64_t r = r0; r < r1; ++r) n += (def_bits[r] == 0u);
    return n;
}

// Guard matching the reader's own per-chunk page ceiling
// (kPqMaxPagesPerChunk). At the 1 MiB default that is 64 GiB in one column
// chunk; a chunk that large should have been split into row groups. Fail
// closed rather than emit a file bolt itself cannot read back.
constexpr std::uint32_t kPwMaxPagesPerChunk = 1u << 16;

// Encode rows [r0, r1) with a non-dictionary encoding.
bool encode_direct_range(ParquetWriter* w, ChunkWorkspace* ws,
                         const BoltColumn& col,
                         const ParquetWriteColumn& sch, PqWriteEncoding enc,
                         std::int64_t r0, std::int64_t r1,
                         const std::uint8_t* def_bits, bool nullable,
                         std::vector<std::uint8_t>* dst) noexcept {
    assert(w != nullptr && dst != nullptr);
    assert(r0 <= r1);
    switch (enc) {
        case PqWriteEncoding::ByteStreamSplit:
            return encode_byte_stream_split(col, sch.type, r0, r1, def_bits,
                                            nullable, dst);
        case PqWriteEncoding::DeltaBinaryPacked: {
            if (gather_ints(col, sch.type, r0, r1, def_bits, nullable,
                            &ws->i64a) < 0) {
                return false;
            }
            return delta_encode_ints(
                ws->i64a.data(),
                static_cast<std::uint32_t>(ws->i64a.size()), dst);
        }
        case PqWriteEncoding::DeltaLengthByteArray:
            return encode_delta_length_byte_array(col, r0, r1, def_bits,
                                                  nullable, &ws->i64a,
                                                  dst);
        case PqWriteEncoding::DeltaByteArray:
            return encode_delta_byte_array(col, r0, r1, def_bits, nullable,
                                           &ws->i64a, &ws->i64b,
                                           &ws->bytes, dst);
        default:
            return encode_plain_range(col, sch, r0, r1, def_bits, nullable, dst);
    }
}

// Non-dictionary data pages for the whole chunk. Page planning uses the PLAIN
// size for every encoding: exact for PLAIN and BYTE_STREAM_SPLIT (a transpose
// does not change the byte count), and an UPPER bound for the DELTA family,
// whose whole purpose is to be smaller. So a delta page lands at or under the
// budget -- conservative, never over.
bool chunk_write_direct(ParquetWriter* w, ChunkWorkspace* ws, ChunkOut* out,
                        const BoltColumn& col,
                        const ParquetWriteColumn& sch, PqWriteEncoding enc,
                        std::int64_t n_rows,
                        const std::uint8_t* def_bits, bool nullable,
                        ChunkRec* rec) noexcept {
    assert(w != nullptr && rec != nullptr);
    assert(n_rows >= 0);
    const std::uint64_t budget = page_budget_bytes(w->opts);
    const std::int32_t enc_code = pq_encoding_code(enc);
    rec->encoding = enc_code;
    std::vector<std::uint8_t> vals, payload;
    std::int64_t r0 = 0;
    std::uint32_t pages = 0;
    for (;;) {
        if (++pages > kPwMaxPagesPerChunk) return false;
        const std::int64_t r1 = (r0 < n_rows)
            ? plan_page_rows(col, sch.type, r0, n_rows, def_bits, nullable,
                             budget, /*bits_per_value=*/0u)
            : r0;
        assert(r1 >= r0 && r1 <= n_rows);
        vals.clear();
        if (!encode_direct_range(w, ws, col, sch, enc, r0, r1, def_bits, nullable,
                                 &vals)) {
            return false;
        }
        std::uint32_t lv = 0;
        if (!build_page_payload(vals, def_bits, nullable, r0, r1,
                                w->opts.data_page_v2, &payload, &lv)) {
            return false;
        }
        StatBuf ps;
        std::memset(&ps, 0, sizeof(ps));
        if (w->opts.emit_page_index &&
            !compute_stats(col, r0, r1, def_bits, nullable, &ps)) {
            return false;
        }
        if (sch.geo != 0u) ps.have_stats = false;   // G2ICE-327
        const std::int64_t page_nulls = count_nulls(def_bits, nullable, r0, r1);
        std::int64_t off = 0;
        std::int32_t sz = 0;
        PageSpec spec{false, w->opts.data_page_v2, r1 - r0, page_nulls,
                      enc_code, lv, 0u, 0};
        if (!emit_page(w, out, payload, spec, rec, &off, &sz)) return false;
        if (rec->data_page_offset < 0) rec->data_page_offset = off;
        note_page(w, out, rec, off, sz, r0, page_nulls, r1 - r0, ps);
        r0 = r1;
        if (r0 >= n_rows) break;
    }
    return true;
}

// MEASURED NEGATIVE, recorded so it is not re-attempted. An early-abandon
// probe was built here: intern the first 4096 non-null values and, if >=90%
// of them are distinct, give up immediately instead of interning until the
// dictionary crosses its byte ceiling (1 MiB / 8 bytes = 131,072 entries for
// an int64 column, a third of a 400,000-row chunk, all of it discarded).
//
// It worked -- it fired on exactly the near-unique columns and never on the
// low-cardinality ones, and file bytes were identical -- and it bought
// NOTHING. On the 16-column vs-Arrow benchmark, 14 of whose columns are
// near-unique, encode with the probe was 87.9/88.2 ms against 85.7/89.6 ms
// without it. Disabling it cost nothing, which is the measurement that
// matters: interning is not where dictionary time goes. Dictionary encoding
// really does cost ~24 ms of an ~87 ms encode here (dict on vs off, same
// binary, same directory), but that cost belongs to the TWO columns that
// genuinely build and use a dictionary, not to the fourteen that abandon one.
//
// Anyone optimising this next should start by measuring chunk_write_dict --
// the 400,000 index values it RLE-encodes per real dictionary column -- and
// not the intern loop.

// Intern every non-null value of [0, n_rows) into `d`, appending each row's
// index to `idx` (one entry per NON-NULL row, in row order). Returns false
// when the dictionary exceeded its bounds -- the caller then writes PLAIN.
bool dict_build_chunk(const BoltColumn& col, const ParquetWriteColumn& sch,
                      std::int64_t n_rows, const std::uint8_t* def_bits,
                      bool nullable, std::uint32_t max_bytes,
                      DictBuilder* d, std::vector<std::uint32_t>* idx) noexcept {
    assert(d != nullptr && idx != nullptr);
    assert(n_rows >= 0);
    const bool var_len = (sch.type == BoltType::Utf8 ||
                          sch.type == BoltType::Binary);
    dict_init(d, max_bytes, var_len, n_rows);
    idx->clear();
    idx->reserve(static_cast<std::size_t>(n_rows));
    const std::size_t elem = plain_elem_width(sch.type);
    const bool is_dec = (sch.type == BoltType::Decimal128);
    const bool is_uuid = (sch.type == BoltType::UUID);
    for (std::int64_t r = 0; r < n_rows; ++r) {
        if (nullable && def_bits[r] == 0u) continue;
        std::uint32_t id;
        if (var_len) {
            const RowVal v = row_val_bytes(col, r);
            if (v.n == 0xFFFFFFFFu) return false;   // spilled with no base
            id = dict_intern(d, v.p, v.n);
        } else if (is_uuid) {
            id = dict_intern(d, static_cast<const std::uint8_t*>(col.data) + r * 16, 16u);
        } else if (is_dec) {
            std::uint8_t be[16];
            decimal_to_be(static_cast<const std::uint8_t*>(col.data) + r * 16,
                          be);
            id = dict_intern(d, be, 16u);
        } else {
            assert(elem != 0u);
            const RowVal v = row_val_fixed(col, elem, r);
            id = dict_intern(d, v.p, v.n);
        }
        if (id == 0xFFFFFFFFu) return false;        // overflow -> PLAIN
        idx->push_back(id);
    }
    assert(idx->size() <= static_cast<std::size_t>(n_rows));
    return true;
}

// DICTIONARY_PAGE + RLE_DICTIONARY data pages for the whole chunk.
bool chunk_write_dict(ParquetWriter* w, ChunkWorkspace* ws, ChunkOut* out,
                      const BoltColumn& col,
                      const ParquetWriteColumn& sch, std::int64_t n_rows,
                      const std::uint8_t* def_bits, bool nullable,
                      const DictBuilder& d,
                      const std::vector<std::uint32_t>& idx,
                      ChunkRec* rec) noexcept {
    assert(w != nullptr && rec != nullptr);
    assert(d.count > 0u);
    rec->dictionary = true;
    // Dictionary page first: its offset is the chunk's start, and the reader
    // requires it to precede the data pages that reference it.
    std::vector<std::uint8_t> dict_payload(d.plain.begin(), d.plain.end());
    std::int64_t doff = 0;
    // A dictionary page has no v2 variant -- the format defines only
    // DATA_PAGE_V2 -- so it is written the same way regardless.
    PageSpec dspec{true, false, d.count, 0, kEncPlain, 0u, 0u, 0};
    if (!emit_page(w, out, dict_payload, dspec, rec, &doff, nullptr)) {
        return false;
    }
    rec->dict_page_offset = doff;

    const std::uint32_t bw = bit_width_for(d.count - 1u);
    const std::uint64_t budget = page_budget_bytes(w->opts);
    // A zero-bit-width dictionary (one distinct value) still costs a run
    // header per page; size such pages by row count instead of by bits.
    const std::uint32_t bits = (bw != 0u) ? bw : 1u;

    std::vector<std::uint8_t> vals, payload;
    std::int64_t r0 = 0;
    std::size_t vi = 0;            // cursor into idx (non-null rows so far)
    std::uint32_t pages = 0;
    for (;;) {
        if (++pages > kPwMaxPagesPerChunk) return false;
        const std::int64_t r1 = (r0 < n_rows)
            ? plan_page_rows(col, sch.type, r0, n_rows, def_bits, nullable,
                             budget, bits)
            : r0;
        assert(r1 >= r0 && r1 <= n_rows);
        const std::int64_t nv = r1 - r0 - count_nulls(def_bits, nullable, r0, r1);
        assert(nv >= 0);
        assert(vi + static_cast<std::size_t>(nv) <= idx.size());
        vals.clear();
        vals.push_back(static_cast<std::uint8_t>(bw));
        rle_hybrid_encode(idx.data() + vi, static_cast<std::size_t>(nv), bw,
                          &vals);
        vi += static_cast<std::size_t>(nv);
        std::uint32_t lv = 0;
        if (!build_page_payload(vals, def_bits, nullable, r0, r1,
                                w->opts.data_page_v2, &payload, &lv)) {
            return false;
        }
        StatBuf ps;
        std::memset(&ps, 0, sizeof(ps));
        if (w->opts.emit_page_index &&
            !compute_stats(col, r0, r1, def_bits, nullable, &ps)) {
            return false;
        }
        if (sch.geo != 0u) ps.have_stats = false;   // G2ICE-327
        std::int64_t off = 0;
        std::int32_t sz = 0;
        PageSpec spec{false, w->opts.data_page_v2, r1 - r0, (r1 - r0) - nv,
                      kEncRleDict, lv, 0u, 0};
        if (!emit_page(w, out, payload, spec, rec, &off, &sz)) return false;
        if (rec->data_page_offset < 0) rec->data_page_offset = off;
        note_page(w, out, rec, off, sz, r0, (r1 - r0) - nv, r1 - r0, ps);
        r0 = r1;
        if (r0 >= n_rows) break;
    }
    assert(vi == idx.size());
    return true;
}

// Build this chunk's bloom filter and queue it for the flush that happens
// after the row group. `ndv_exact` says the dictionary count is the real
// distinct-value count; otherwise the non-null row count is used, which
// over-estimates and so over-SIZES the filter -- the safe direction, since
// an under-sized filter is over-full and its false-positive rate degrades.
bool chunk_build_bloom(ParquetWriter* w, ChunkWorkspace* ws, ChunkOut* out,
                       const BoltColumn& col,
                       const ParquetWriteColumn& sch, std::int64_t n_rows,
                       const std::uint8_t* def_bits, bool nullable,
                       bool ndv_exact, ChunkRec* rec) noexcept {
    assert(w != nullptr && rec != nullptr && out != nullptr);
    assert(n_rows >= 0);
    if (!w->opts.emit_bloom_filter) return true;
    if (!bloom_eligible(sch.type)) return true;
    const std::int64_t non_null = n_rows - rec->null_count;
    if (non_null <= 0) return true;               // nothing to assert absent
    const std::uint64_t ndv = ndv_exact
        ? static_cast<std::uint64_t>(ws->dict.count)
        : static_cast<std::uint64_t>(non_null);
    std::uint32_t cap = (w->opts.bloom_max_bytes != 0u)
        ? w->opts.bloom_max_bytes : kPwDefaultBloomBytes;
    if (cap < kPwBloomMinBytes) cap = kPwBloomMinBytes;
    const double fpp = (w->opts.bloom_fpp > 0.0 && w->opts.bloom_fpp < 1.0)
        ? w->opts.bloom_fpp : kPwDefaultBloomFpp;
    bloom_reset(&ws->bloom, bloom_optimal_bytes(ndv, fpp, cap));
    if (!bloom_build_chunk(col, sch.type, n_rows, def_bits, nullable,
                           &ws->bloom)) {
        return false;
    }
    bloom_serialize(ws->bloom, &out->bloom);
    return true;
}

// ---- LIST chunks ---------------------------------------------------------
//
// The inverse of the reader's Dremel assembly. For the 3-level shape the
// schema writer emits, list_def == 1 and rep_def == 2 and max_def == 2 or 3
// depending on element nullability, so per row:
//
//   NULL list   -> one slot, rep 0, def 0
//   EMPTY list  -> one slot, rep 0, def 1        (present, no elements)
//   n elements  -> n slots, rep 0 then 1..1,
//                  def 2 for a NULL element, 3 for a present one
//
// An empty list and a null list are different values that both occupy one
// leaf slot and carry no element; only the definition level separates them,
// which is why they are spelled out here rather than derived.
// G2PQ-27: rep/def levels for a chain of `depth` nested LIST levels
// (depth == 1 is the original single-level shape). One leaf slot per row for
// a NULL/EMPTY list at ANY level (the point where the path stops), or per
// LEAF value once the chain bottoms out -- generalizing the depth==1
// three-way NULL/EMPTY/value split to every level independently.
struct NestedListLevels {
    std::vector<std::uint8_t> rep;      // one per leaf slot
    std::vector<std::uint8_t> def;
    std::vector<std::int64_t> row_slot; // row -> first leaf slot (rows+1)
    std::int64_t n_leaves;              // slots that reached the terminal level
    // Absolute index of this slice's FIRST terminal-level (leaf) row in the
    // (unsliced) leaf column -- see build_nested_list_levels. Same role as
    // the depth==1 writer's old `elem_base`, generalized via chain_leaf_index
    // rather than a single offs[0] read.
    std::int64_t elem_base;
    std::uint8_t max_def;
    std::uint8_t max_rep;               // == depth
    std::uint32_t depth;
};

// Per-level definition-level accounting, precomputed once from the SCHEMA
// (never from data) so every row's walk reuses the same small table. Follows
// the Dremel rule bolt_parquet_meta.cpp's schema walk already uses on the
// read side: each level contributes (own OPTIONAL bit ? 1 : 0) + 1 (the
// ALWAYS-repeated "list" group), and the terminal level additionally adds its
// own OPTIONAL bit for the leaf value itself.
struct ChainDefBase {
    std::uint8_t base_def_null[kPwMaxListDepth];   // def when level k is NULL
    std::uint8_t base_def_empty[kPwMaxListDepth];  // def when level k is EMPTY (present, 0 children)
    std::uint8_t base_def_full[kPwMaxListDepth];   // def after fully entering level k's iteration
    std::uint8_t max_def;
};

void compute_chain_def_base(const ParquetWriteColumn& sch,
                            const ParquetListLevel chain[kPwMaxListDepth],
                            std::uint32_t depth, ChainDefBase* out) noexcept {
    assert(out != nullptr);
    assert(depth >= 1u && depth <= kPwMaxListDepth);
    std::uint8_t acc = 0u;
    bool level_nullable = sch.nullable;   // level 0's own group nullability
    for (std::uint32_t k = 0; k < depth; ++k) {
        out->base_def_null[k] = acc;
        out->base_def_empty[k] = static_cast<std::uint8_t>(acc + (level_nullable ? 1u : 0u));
        acc = static_cast<std::uint8_t>(acc + (level_nullable ? 1u : 0u) + 1u);
        out->base_def_full[k] = acc;
        level_nullable = chain[k].nullable;   // next level's (or the leaf's) own bit
    }
    out->max_def = static_cast<std::uint8_t>(acc + (chain[depth - 1u].nullable ? 1u : 0u));
}

// Chases `depth` list_offsets() dereferences from `idx` (an index into
// `start`'s own element space -- ROW space when start is the outer column)
// down to the flattened TERMINAL level's index space. Used both to locate
// the leaf-column slice for a row range and, generalizing the depth==1
// writer's `elem_base`, without any per-slot counting: nested BoltColumn
// arrays are contiguous at every level (Arrow's own flattening contract), so
// a row-index range maps to a contiguous terminal-index range in one O(depth)
// walk rather than an O(slots) scan.
std::int64_t chain_leaf_index(const BoltColumn* start, std::int64_t idx,
                              std::uint32_t depth) noexcept {
    assert(start != nullptr);
    assert(depth >= 1u && depth <= kPwMaxListDepth);
    const BoltColumn* cur = start;
    for (std::uint32_t k = 0; k < depth; ++k) {
        const std::int32_t* offs = cur->list_offsets();
        assert(offs != nullptr);
        idx = static_cast<std::int64_t>(offs[idx]);
        cur = cur->list_element();
        assert(cur != nullptr);
    }
    return idx;
}

const BoltColumn* chain_leaf_column(const BoltColumn* start,
                                    std::uint32_t depth) noexcept {
    assert(start != nullptr);
    const BoltColumn* cur = start;
    for (std::uint32_t k = 0; k < depth; ++k) cur = cur->list_element();
    return cur;
}

// Recursively emits one occurrence of level `k`'s own list value (indexed by
// `idx` into level_col's own offsets) -- the inverse of Dremel record
// assembly, one nesting level at a time. `rep_in` is the repetition value
// for the FIRST slot this call produces; `rep_level` is level k's own
// (1-indexed) repetition level, used for every slot after the first.
void walk_nested_list_level(const BoltColumn* level_col, std::int64_t idx,
                            std::uint8_t rep_level, std::uint8_t rep_in,
                            std::uint32_t k, const ParquetListLevel chain[kPwMaxListDepth],
                            const ChainDefBase& base, NestedListLevels* out) noexcept {
    assert(level_col != nullptr && out != nullptr);
    assert(k < kPwMaxListDepth);
    const bool present = read_valid(level_col->validity, level_col->validity_offset, idx) != 0u;
    if (!present) {
        out->rep.push_back(rep_in);
        out->def.push_back(base.base_def_null[k]);
        return;
    }
    const std::int32_t* offs = level_col->list_offsets();
    const std::int32_t lo = offs[idx];
    const std::int32_t hi = offs[idx + 1];
    if (hi <= lo) {
        out->rep.push_back(rep_in);
        out->def.push_back(base.base_def_empty[k]);
        return;
    }
    const bool terminal = (chain[k].type != BoltType::List);
    const BoltColumn* child = level_col->list_element();
    for (std::int32_t e = lo; e < hi; ++e) {
        const std::uint8_t r = (e == lo) ? rep_in : rep_level;
        if (!terminal) {
            walk_nested_list_level(child, e, static_cast<std::uint8_t>(rep_level + 1u),
                                   r, k + 1u, chain, base, out);
            continue;
        }
        bool valid = true;
        if (chain[k].nullable) {
            valid = read_valid(child->validity, child->validity_offset, e) != 0u;
        }
        out->rep.push_back(r);
        out->def.push_back(valid ? base.max_def : base.base_def_full[k]);
        // n_leaves counts PHYSICAL leaf-array slots (present-null included --
        // a null element still occupies a row in the child array, only its
        // value is unencoded), not just valid values, matching the depth==1
        // writer's n_elems. Miscounting this undercounts whenever any leaf
        // is null, corrupting the e0/e1 range chain_leaf_index derives below
        // -- found via the leaf_nullable=true pyarrow fixture ("Unexpected
        // end of stream"); the leaf_nullable=false fixture couldn't catch it
        // because `valid` is then unconditionally true.
        ++out->n_leaves;
    }
}

bool build_nested_list_levels(const BoltColumn& col, const ParquetWriteColumn& sch,
                              std::int64_t n_rows, const ParquetListLevel chain[kPwMaxListDepth],
                              std::uint32_t depth, const ChainDefBase& base,
                              NestedListLevels* out) noexcept {
    assert(out != nullptr);
    if (col.format != ColumnFormat::Nested) return false;
    if (col.type != BoltType::List && col.type != BoltType::Map) return false;
    if (col.list_offsets() == nullptr || col.list_element() == nullptr) return false;
    out->rep.clear();
    out->def.clear();
    out->row_slot.assign(static_cast<std::size_t>(n_rows) + 1u, 0);
    out->n_leaves = 0;
    out->max_def = base.max_def;
    out->max_rep = static_cast<std::uint8_t>(depth);
    out->depth = depth;
    out->elem_base = (n_rows > 0)
        ? chain_leaf_index(&col, 0, depth)
        : 0;
    for (std::int64_t r = 0; r < n_rows; ++r) {
        out->row_slot[static_cast<std::size_t>(r)] =
            static_cast<std::int64_t>(out->rep.size());
        walk_nested_list_level(&col, r, 1u, 0u, 0u, chain, base, out);
    }
    out->row_slot[static_cast<std::size_t>(n_rows)] =
        static_cast<std::int64_t>(out->rep.size());
    return true;
}

// RLE/bit-packed hybrid for a level stream, prefixed with its u32 byte length
// (the v1 layout). Levels use the minimum bit width for their max.
bool encode_level_stream(const std::uint8_t* lv, std::size_t n,
                         std::uint32_t max_lvl,
                         std::vector<std::uint8_t>* out) noexcept {
    assert(out != nullptr);
    std::vector<std::uint32_t> tmp(n);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = lv[i];
    std::vector<std::uint8_t> body;
    rle_hybrid_encode(tmp.data(), n, bit_width_for(max_lvl), &body);
    const std::uint32_t blen = static_cast<std::uint32_t>(body.size());
    const std::uint8_t pfx[4] = {
        static_cast<std::uint8_t>(blen & 0xFFu),
        static_cast<std::uint8_t>((blen >> 8) & 0xFFu),
        static_cast<std::uint8_t>((blen >> 16) & 0xFFu),
        static_cast<std::uint8_t>((blen >> 24) & 0xFFu),
    };
    out->insert(out->end(), pfx, pfx + 4);
    out->insert(out->end(), body.begin(), body.end());
    return true;
}

// One LIST column chunk (any nesting depth -- G2PQ-27 generalizes the
// original single-level writer in place). Pages are cut on ROW boundaries --
// a data page must contain whole records, so a page may never start mid-list
// at any nesting level.
bool chunk_write_list(ParquetWriter* w, ChunkWorkspace* ws, ChunkOut* out,
                      const BoltColumn& col, const ParquetWriteColumn& sch,
                      std::int64_t n_rows, ChunkRec* rec) noexcept {
    assert(w != nullptr && rec != nullptr && out != nullptr);
    ParquetListLevel chain[kPwMaxListDepth];
    const std::uint32_t depth = list_chain(sch, chain);
    if (depth == 0u) return false;
    ChainDefBase base;
    compute_chain_def_base(sch, chain, depth, &base);

    NestedListLevels lv;
    if (!build_nested_list_levels(col, sch, n_rows, chain, depth, base, &lv)) {
        return false;
    }
    // Slice the LEAF column to this row group's element range, once, so
    // every index below stays slice-relative. The alternative -- absolute
    // indices -- has to be applied to the value range, the leaf validity
    // bytes and the statistics range in step, and missing any one of them
    // writes a page whose declared value count disagrees with its payload.
    const BoltColumn* elem_full = chain_leaf_column(&col, depth);
    if (elem_full == nullptr) return false;
    BoltColumn elem_sliced = *elem_full;
    if (lv.elem_base > 0) {
        if (elem_full->data == nullptr) return false;
        elem_sliced.data = static_cast<std::uint8_t*>(elem_full->data) +
            static_cast<std::size_t>(lv.elem_base) *
            static_cast<std::size_t>(elem_full->type_size_bytes);
        elem_sliced.validity_offset = elem_full->validity_offset + lv.elem_base;
        elem_sliced.length = elem_full->length - lv.elem_base;
    }
    const BoltColumn* elem = &elem_sliced;
    const std::uint8_t max_def = lv.max_def;
    const BoltType leaf_type = chain[depth - 1u].type;
    const bool leaf_nullable = chain[depth - 1u].nullable;

    // The chunk describes LEAF slots, so num_values counts slots and
    // null_count counts slots carrying no present terminal value.
    rec->num_values = static_cast<std::int64_t>(lv.rep.size());
    rec->null_count = 0;
    for (std::size_t i = 0; i < lv.def.size(); ++i) {
        rec->null_count += (lv.def[i] < max_def) ? 1 : 0;
    }
    rec->null_count_known = true;
    rec->encoding = kEncPlain;

    // Leaf validity as the flat encoders expect: one byte per leaf slot.
    std::vector<std::uint8_t> ebits;
    const bool enullable = leaf_nullable && elem->validity != nullptr;
    if (enullable) {
        ebits.resize(static_cast<std::size_t>(lv.n_leaves), 1u);
        for (std::int64_t e = 0; e < lv.n_leaves; ++e) {
            const std::int64_t bit = elem->validity_offset + e;
            ebits[static_cast<std::size_t>(e)] =
                ((elem->validity[bit >> 3] >> (bit & 7)) & 1u) ? 1u : 0u;
        }
    }
    ParquetWriteColumn eschema = sch;
    eschema.type = leaf_type;
    eschema.list_depth = 0;   // eschema describes the LEAF's own flat type
    if (w->opts.emit_statistics) {
        (void)compute_stats(*elem, 0, lv.n_leaves,
                            enullable ? ebits.data() : nullptr, enullable,
                            &rec->st);
    }
    // G2PQ-25: a nested LIST leaf's max_def/max_rep exceed a flat column's
    // 0/1, so both are outside the spec's "may omit without loss of
    // information" carve-out -- lv.rep/lv.def are already fully materialized
    // by build_nested_list_levels, so this is one cheap counting pass, not a
    // second levels computation.
    if (w->opts.emit_size_statistics) {
        assert(max_def < kPqWMaxDefBuckets);
        assert(lv.max_rep < kPqWMaxRepBuckets);
        rec->level_hist_known = true;
        rec->max_def = max_def;
        rec->max_rep = lv.max_rep;
        std::memset(rec->def_hist, 0, sizeof(rec->def_hist));
        std::memset(rec->rep_hist, 0, sizeof(rec->rep_hist));
        for (std::size_t i = 0; i < lv.def.size(); ++i) {
            assert(lv.def[i] < kPqWMaxDefBuckets);
            assert(lv.rep[i] < kPqWMaxRepBuckets);
            rec->def_hist[lv.def[i]] += 1;
            rec->rep_hist[lv.rep[i]] += 1;
        }
        if (leaf_type == BoltType::Utf8 || leaf_type == BoltType::Binary) {
            std::int64_t bytes = 0;
            if (sum_byte_array_data_bytes(*elem, 0, lv.n_leaves,
                                          enullable ? ebits.data() : nullptr,
                                          enullable, &bytes)) {
                rec->byte_array_bytes_known = true;
                rec->byte_array_bytes = bytes;
            }
        }
    }

    const std::uint64_t budget = page_budget_bytes(w->opts);
    std::vector<std::uint8_t> vals, payload;
    std::int64_t r0 = 0;
    std::uint32_t pages = 0;
    for (;;) {
        if (++pages > kPwMaxPagesPerChunk) return false;
        // Grow the page a row at a time until the slot budget is met. Cutting
        // anywhere else would split a record across pages, which parquet
        // forbids.
        std::int64_t r1 = r0;
        while (r1 < n_rows) {
            const std::int64_t slots = lv.row_slot[static_cast<std::size_t>(r1 + 1)] -
                                       lv.row_slot[static_cast<std::size_t>(r0)];
            if (r1 > r0 && static_cast<std::uint64_t>(slots) * 8u > budget) break;
            ++r1;
        }
        const std::int64_t s0 = lv.row_slot[static_cast<std::size_t>(r0)];
        const std::int64_t s1 = lv.row_slot[static_cast<std::size_t>(r1)];
        // Leaf-array range for these rows: chase the SAME depth dereferences
        // used for elem_base, relative to that base -- contiguous by
        // construction, so no per-slot counting is needed.
        const std::int64_t e0 = chain_leaf_index(&col, r0, depth) - lv.elem_base;
        const std::int64_t e1 = chain_leaf_index(&col, r1, depth) - lv.elem_base;

        vals.clear();
        if (!encode_plain_range(*elem, eschema, e0, e1,
                                enullable ? ebits.data() : nullptr, enullable,
                                &vals)) {
            return false;
        }
        payload.clear();
        // v1 order: repetition levels first, then definition levels.
        if (!encode_level_stream(lv.rep.data() + s0,
                                 static_cast<std::size_t>(s1 - s0), lv.max_rep,
                                 &payload)) {
            return false;
        }
        if (!encode_level_stream(lv.def.data() + s0,
                                 static_cast<std::size_t>(s1 - s0), max_def,
                                 &payload)) {
            return false;
        }
        payload.insert(payload.end(), vals.begin(), vals.end());

        std::int64_t off = 0;
        std::int32_t sz = 0;
        std::int64_t page_nulls = 0;
        for (std::int64_t i = s0; i < s1; ++i) {
            page_nulls += (lv.def[i] < max_def) ? 1 : 0;
        }
        PageSpec spec{false, false, s1 - s0, page_nulls, kEncPlain, 0u, 0u, 0};
        if (!emit_page(w, out, payload, spec, rec, &off, &sz)) return false;
        if (rec->data_page_offset < 0) rec->data_page_offset = off;
        StatBuf ps;
        std::memset(&ps, 0, sizeof(ps));
        note_page(w, out, rec, off, sz, r0, page_nulls, s1 - s0, ps);
        r0 = r1;
        if (r0 >= n_rows) break;
    }
    (void)ws;
    return true;
}

// Build the def levels + statistics that both encodings need, choose the
// encoding, and delegate. Fallback from dictionary to PLAIN happens here and
// only here, so a chunk's data pages never disagree about their encoding.
bool write_column_chunk(ParquetWriter* w, ChunkWorkspace* ws, ChunkOut* out,
                        const BoltColumn& col,
                        const ParquetWriteColumn& sch,
                        std::int64_t n_rows) noexcept {
    assert(w != nullptr && out != nullptr);
    assert(n_rows >= 0);
    out->bytes.clear();
    out->pages.clear();
    out->bloom.clear();
    out->ok = false;
    ChunkRec* rec = &out->rec;
    std::memset(rec, 0, sizeof(*rec));
    rec->num_values = n_rows;
    rec->data_page_offset = -1;      // relative-0 is a real offset now
    rec->dict_page_offset = -1;

    if (col.type != sch.type) return false;
    if (col.length < n_rows) return false;
    if (sch.type == BoltType::List) {
        out->ok = chunk_write_list(w, ws, out, col, sch, n_rows, rec);
        return out->ok;
    }

    std::vector<std::uint8_t> def_bits;
    const bool nullable = sch.nullable;
    if (nullable) {
        def_bits.resize(static_cast<std::size_t>(n_rows));
        fill_def_bits(col, n_rows, def_bits.data(), &rec->null_count);
    }
    // G2FEAT-24: null_count is always known -- counted for OPTIONAL columns,
    // structurally 0 for REQUIRED ones -- so the footer always carries it.
    rec->null_count_known = true;
    const std::uint8_t* db = nullable ? def_bits.data() : nullptr;

    if (w->opts.emit_statistics &&
        !compute_stats(col, 0, n_rows, db, nullable, &rec->st)) {
        return false;
    }
    if (sch.geo != 0u) geo_chunk_stats(col, 0, n_rows, db, sch.geo, rec);
    // G2PQ-25: byte_array_data_bytes only -- a flat column's level histogram
    // is legal to omit per spec (see ChunkRec's comment) and is never set
    // here. LIST-of-BYTE_ARRAY is handled separately in chunk_write_list.
    if (w->opts.emit_size_statistics && sch.fixed_len == 0u &&
        (sch.type == BoltType::Utf8 || sch.type == BoltType::Binary)) {
        std::int64_t bytes = 0;
        if (sum_byte_array_data_bytes(col, 0, n_rows, db, nullable, &bytes)) {
            rec->byte_array_bytes_known = true;
            rec->byte_array_bytes = bytes;
        }
    }

    const PqWriteEncoding enc = resolve_encoding(sch, w->opts);
    bool ok;
    bool dict_ndv_exact = false;
    if (enc == PqWriteEncoding::Dictionary && n_rows > 0 &&
        dict_build_chunk(col, sch, n_rows, db, nullable,
                         dict_budget_bytes(w->opts), &ws->dict, &ws->dict_idx) &&
        ws->dict.count > 0u) {
        dict_ndv_exact = true;
        ok = chunk_write_dict(w, ws, out, col, sch, n_rows, db, nullable, ws->dict,
                              ws->dict_idx, rec);
    } else if (enc == PqWriteEncoding::Dictionary) {
        // Dictionary overflowed its ceiling (or the chunk is all-null):
        // PLAIN for the whole chunk. Nothing has been written yet, so this
        // costs only the abandoned build.
        ok = chunk_write_direct(w, ws, out, col, sch, PqWriteEncoding::Plain,
                                n_rows, db, nullable, rec);
    } else {
        ok = chunk_write_direct(w, ws, out, col, sch, enc, n_rows, db, nullable,
                                rec);
    }
    if (!ok) return false;
    if (!chunk_build_bloom(w, ws, out, col, sch, n_rows, db, nullable,
                           dict_ndv_exact, rec)) {
        return false;
    }
    out->ok = true;
    return true;
}

// ===== footer (FileMetaData) =============================================

void write_schema_element_root(TcOut* o, std::uint32_t n_children) noexcept {
    tc_put_field(o, 4, kFBinary);
    tc_put_string(o, "schema");
    tc_put_field(o, 5, kFI32);
    tc_put_zigzag(o, static_cast<std::int64_t>(n_children));
    tc_put_stop(o);
}

void write_schema_element_col(TcOut* o,
                              const ParquetWriteColumn& c) noexcept {
    const bool fixed = c.type == BoltType::Binary && c.fixed_len != 0u;
    tc_put_field(o, 1, kFI32);
    tc_put_zigzag(o, fixed ? kPtFlba : bolt_to_pq_physical(c.type));
    if (c.type == BoltType::Decimal128 || c.type == BoltType::UUID) {
        tc_put_field(o, 2, kFI32);
        tc_put_zigzag(o, 16);                // FLBA length
    } else if (fixed) {
        tc_put_field(o, 2, kFI32);
        tc_put_zigzag(o, static_cast<std::int32_t>(c.fixed_len));
    }
    tc_put_field(o, 3, kFI32);
    tc_put_zigzag(o, c.nullable ? kRepOptional : kRepRequired);
    tc_put_field(o, 4, kFBinary);
    tc_put_string(o, c.name);
    tc_put_field(o, 5, kFI32);
    tc_put_zigzag(o, 0);                     // num_children
    // 6 converted_type. A JSON/BSON annotation REPLACES the type's default
    // (a JSON column is not additionally UTF8-annotated -- parquet allows one
    // ConvertedType, and JSON already implies the bytes are a string).
    const BoltLogical lg = static_cast<BoltLogical>(c.logical);
    // G2PQ-17: ENUM also replaces the default (it's a BYTE_ARRAY annotation,
    // same slot as JSON/BSON). UNKNOWN has no ConvertedType at all -- the
    // spec's LogicalType table lists it as "no compatible ConvertedType" --
    // so it deliberately falls to the has_converted branch below, which is a
    // no-op for the physical types UNKNOWN annotates.
    if (lg == BoltLogical::Json || lg == BoltLogical::Bson ||
        lg == BoltLogical::Enum) {
        tc_put_field(o, 6, kFI32);
        tc_put_zigzag(o, (lg == BoltLogical::Json)
                             ? kConvJson
                             : (lg == BoltLogical::Bson) ? kConvBson
                                                          : kConvEnum);
    } else if (has_converted(c.type) &&
               !(c.type == BoltType::Timestamp && (c.ts_local || c.timestamp_unit))) {
        tc_put_field(o, 6, kFI32);
        tc_put_zigzag(o, bolt_to_pq_converted(c.type));
    }
    if (c.type == BoltType::Decimal128) {
        tc_put_field(o, 7, kFI32);
        tc_put_zigzag(o, c.scale);
        tc_put_field(o, 8, kFI32);
        tc_put_zigzag(o, c.precision);
    }
    // 10 logicalType. Modern readers prefer this over the legacy
    // ConvertedType; both are written so old and new readers agree. The union
    // arm is an empty struct -- JSON is 12, BSON is 13, ENUM is 4, UNKNOWN
    // (NullType) is 11 in parquet.thrift.
    if (lg == BoltLogical::Json || lg == BoltLogical::Bson) {
        tc_put_field(o, 10, kFStruct);
        tc_put_field(o, (lg == BoltLogical::Json) ? 12 : 13, kFStruct);
        tc_put_stop(o);                      // empty JsonType / BsonType
        tc_put_stop(o);                      // end LogicalType union
    } else if (lg == BoltLogical::Enum || lg == BoltLogical::Unknown) {
        tc_put_field(o, 10, kFStruct);
        tc_put_field(o, (lg == BoltLogical::Enum) ? 4 : 11, kFStruct);
        tc_put_stop(o);                      // empty EnumType / NullType
        tc_put_stop(o);                      // end LogicalType union
    }
    if (c.geo != 0u) {                       // G2ICE-327: LogicalType GEOMETRY (17) / GEOGRAPHY (18)
        tc_put_field(o, 10, kFStruct);
        tc_put_field(o, c.geo == 1u ? 17 : 18, kFStruct);
        if (c.geo_crs != nullptr) {
            tc_put_field(o, 1, kFBinary);
            tc_put_binary(o, reinterpret_cast<const std::uint8_t*>(c.geo_crs), c.geo_crs_len);
        }
        if (c.geo == 2u) {
            tc_put_field(o, 2, kFI32);       // EdgeInterpolationAlgorithm
            tc_put_zigzag(o, c.geo_algorithm);
        }
        tc_put_stop(o);
        tc_put_stop(o);
    }
    if (c.type == BoltType::UUID) {
        tc_put_field(o, 10, kFStruct);
        tc_put_field(o, 14, kFStruct);       // LogicalType.UUID (empty UUIDType)
        tc_put_stop(o);
        tc_put_stop(o);
    }
    if (c.time_micros) {
        tc_put_field(o, 10, kFStruct);
        tc_put_field(o, 7, kFStruct);        // LogicalType.TIME
        tc_put_field(o, 1, kFFalse);         // isAdjustedToUTC
        tc_put_field(o, 2, kFStruct);        // unit
        tc_put_field(o, 2, kFStruct);        // MICROS
        tc_put_stop(o);                      // empty MicroSeconds
        tc_put_stop(o);                      // end TimeUnit union
        tc_put_stop(o);                      // end TimeType
        tc_put_stop(o);                      // end LogicalType union
    }
    if (c.type == BoltType::Timestamp && (c.ts_local || c.timestamp_unit)) {
        tc_put_field(o, 10, kFStruct);
        tc_put_field(o, 8, kFStruct);        // TIMESTAMP
        tc_put_field(o, 1, c.ts_local?kFFalse:kFTrue); // isAdjustedToUTC
        tc_put_field(o, 2, kFStruct);        // unit
        tc_put_field(o, c.timestamp_unit?c.timestamp_unit:2, kFStruct); // MILLIS/MICROS/NANOS
        tc_put_stop(o);                      // empty MicroSeconds
        tc_put_stop(o);                      // end TimeUnit union
        tc_put_stop(o);                      // end TimestampType
        tc_put_stop(o);                      // end LogicalType union
    }
    if (c.integer_bits != 0u || c.type == BoltType::UInt64) {
        tc_put_field(o,10,kFStruct);
        tc_put_field(o,10,kFStruct);         // LogicalType.INTEGER
        tc_put_field(o,1,kFByte);tc_put_u8(o, c.integer_bits != 0u ? c.integer_bits : std::uint8_t{64});
        tc_put_field(o, 2, c.integer_bits != 0u && c.integer_signed ? kFTrue : kFFalse);
        tc_put_stop(o);tc_put_stop(o);
    }
    // 9 field_id — see ParquetWriteColumn::has_field_id's doc comment
    // (G2ICE-117). Omitted entirely unless a caller explicitly set it, so
    // every existing writer output is byte-identical.
    if (c.has_field_id) {
        tc_put_field(o, 9, kFI32);
        tc_put_zigzag(o, c.field_id);
    }
    tc_put_stop(o);
}

// A single-level LIST column is three SchemaElements, not one:
//
//   optional group <name> (LIST) {        // num_children = 1
//     repeated group list {               // num_children = 1
//       <optional|required> <element>;    // the leaf
//     }
//   }
//
// G2PQ-27 generalizes this to a chain of `depth` nested LIST levels by
// recursing: each level after the first is named "element" and reopens as
// another LIST group, per the canonical convention (parquet-format
// LogicalTypes.md "List<List<Integer>>" example) --
//
//   optional group <name> (LIST) {
//     repeated group list {
//       <optional|required> group element (LIST) {
//         repeated group list {
//           ...
//         }
//       }
//     }
//   }
//
// depth == 1 emits byte-for-byte the same three elements as before this
// ticket. That exact shape is what makes bolt's own reader derive list_def/
// rep_def correctly (and pyarrow name the leaf "<name>.list.element[...]").
// Emitting a 2-level legacy list instead would still parse, but every
// consumer would compute different levels.
void write_schema_elements_list(TcOut* o,
                                const ParquetWriteColumn& c) noexcept {
    assert(c.type == BoltType::List);
    ParquetListLevel chain[kPwMaxListDepth];
    const std::uint32_t depth = list_chain(c, chain);
    assert(depth >= 1u && depth <= kPwMaxListDepth);
    bool group_nullable = c.nullable;
    const char* group_name = c.name;
    for (std::uint32_t k = 0; k < depth; ++k) {
        // The outer LIST group for this level.
        tc_put_field(o, 3, kFI32);
        tc_put_zigzag(o, group_nullable ? kRepOptional : kRepRequired);
        tc_put_field(o, 4, kFBinary);
        tc_put_string(o, group_name);
        tc_put_field(o, 5, kFI32);
        tc_put_zigzag(o, 1);                       // num_children
        tc_put_field(o, 6, kFI32);
        tc_put_zigzag(o, kConvList);
        tc_put_stop(o);
        // The repeated group. Named "list" because that is what parquet-mr,
        // Arrow and pyarrow all emit; the name is not load-bearing for
        // correctness but it is what tools display.
        tc_put_field(o, 3, kFI32);
        tc_put_zigzag(o, kRepRepeated);
        tc_put_field(o, 4, kFBinary);
        tc_put_string(o, "list");
        tc_put_field(o, 5, kFI32);
        tc_put_zigzag(o, 1);
        tc_put_stop(o);
        if (chain[k].type == BoltType::List) {
            // Continue nesting: the next level's own outer group is named
            // "element", per the canonical convention.
            group_nullable = chain[k].nullable;
            group_name = "element";
            continue;
        }
        // The terminal leaf.
        ParquetWriteColumn leaf{};
        leaf.type = chain[k].type;
        leaf.nullable = chain[k].nullable;
        leaf.precision = c.precision;
        leaf.scale = c.scale;
        leaf.logical = c.logical;
        std::strncpy(leaf.name, "element", sizeof(leaf.name) - 1);
        write_schema_element_col(o, leaf);
    }
}

// How many SchemaElements a column contributes to the footer: 1 for a flat
// column, 2*depth + 1 for a LIST chain (each level is an outer-group
// SchemaElement + a "list"-repeated SchemaElement, plus one terminal leaf).
std::uint32_t schema_element_count(const ParquetWriteColumn& c) noexcept {
    if (c.type != BoltType::List) return 1u;
    ParquetListLevel chain[kPwMaxListDepth];
    const std::uint32_t depth = list_chain(c, chain);
    return 2u * depth + 1u;
}

// STRUCT / LIST / MAP columns declared by a ParquetNestedNode tree.
#include "bolt_parquet_write_nested.inc"

// list<KeyValue>: KV::key/value must be NUL-terminated char arrays --
// satisfied by both ParquetFileKeyValue and ParquetColumnKeyValue. Value is
// thrift-optional but always written here (bolt never records a key without
// a value once past kv_valid).
template <typename KV>
void write_kv_list(TcOut* o, const KV* kvs, std::uint32_t n) noexcept {
    tc_put_list_hdr(o, kFStruct, n);
    for (std::uint32_t i = 0; i < n; ++i) {
        tc_put_field(o, 1, kFBinary);
        tc_put_string(o, kvs[i].key);
        tc_put_field(o, 2, kFBinary);
        tc_put_string(o, kvs[i].value);
        tc_put_stop(o);
    }
}

void write_statistics(TcOut* o, const ChunkRec& rec) noexcept {
    if (rec.null_count_known) {
        tc_put_field(o, 3, kFI64);
        tc_put_zigzag(o, rec.null_count);
    }
    if (rec.st.have_stats) {
        tc_put_field(o, 5, kFBinary);
        tc_put_binary(o, rec.st.max_buf, rec.st.max_len);
        tc_put_field(o, 6, kFBinary);
        tc_put_binary(o, rec.st.min_buf, rec.st.min_len);
    }
    tc_put_stop(o);
}

// G2PQ-25: SizeStatistics (ColumnMetaData field 16). Sub-fields are omitted
// individually when not populated -- e.g. a flat BYTE_ARRAY column carries
// byte_array_bytes_known but never level_hist_known, and only sets field 1.
void write_size_statistics(TcOut* o, const ChunkRec& rec) noexcept {
    if (rec.byte_array_bytes_known) {
        tc_put_field(o, 1, kFI64);
        tc_put_zigzag(o, rec.byte_array_bytes);
    }
    if (rec.level_hist_known) {
        assert(rec.max_rep + 1u <= kPqWMaxRepBuckets);
        tc_put_field(o, 2, kFList);
        tc_put_list_hdr(o, kFI64, rec.max_rep + 1u);
        for (std::uint8_t i = 0; i <= rec.max_rep; ++i) {
            tc_put_zigzag(o, rec.rep_hist[i]);
        }
        assert(rec.max_def + 1u <= kPqWMaxDefBuckets);
        tc_put_field(o, 3, kFList);
        tc_put_list_hdr(o, kFI64, rec.max_def + 1u);
        for (std::uint8_t i = 0; i <= rec.max_def; ++i) {
            tc_put_zigzag(o, rec.def_hist[i]);
        }
    }
    tc_put_stop(o);
}

// `nl` is the chunk's nested leaf, or nullptr for a flat / LIST column.
// G2ICE-327: GeospatialStatistics {1: BoundingBox bbox, 2: list<i32> geospatial_types} of a GEOMETRY chunk, as parquet-java
// writes it (checked against Iceberg-Java 1.12's files): z / m ranges when any value had them. A GEOGRAPHY chunk gets none,
// as parquet-java writes (a geography box would also have to cover curved edges).
void write_geospatial_statistics(TcOut* o, const ChunkRec& rec) noexcept {
    assert(o != nullptr && rec.geo != 0u);
    const kernels::wkb::Bounds& b = rec.geo_bounds;
    if (rec.geo == 1u && b.x.have && b.y.have) {
        tc_put_field(o, 1, kFStruct);
        tc_put_field(o, 1, kFDouble); tc_put_double(o, b.x.lo);
        tc_put_field(o, 2, kFDouble); tc_put_double(o, b.x.hi);
        tc_put_field(o, 3, kFDouble); tc_put_double(o, b.y.lo);
        tc_put_field(o, 4, kFDouble); tc_put_double(o, b.y.hi);
        if (b.z.have) { tc_put_field(o, 5, kFDouble); tc_put_double(o, b.z.lo); tc_put_field(o, 6, kFDouble); tc_put_double(o, b.z.hi); }
        if (b.m.have) { tc_put_field(o, 7, kFDouble); tc_put_double(o, b.m.lo); tc_put_field(o, 8, kFDouble); tc_put_double(o, b.m.hi); }
        tc_put_stop(o);
    }
    tc_put_field(o, 2, kFList);
    tc_put_list_hdr(o, kFI32, b.n_types);
    for (std::uint32_t i = 0; i < b.n_types; ++i) tc_put_zigzag(o, static_cast<std::int64_t>(b.types[i]));   // bounded: k_max_types
    tc_put_stop(o);
}

void write_column_meta(TcOut* o, const ParquetWriter* w,
                       const ParquetWriteColumn& sch,
                       const ChunkRec& rec, const PwLeaf* nl) noexcept {
    ParquetListLevel meta_chain[kPwMaxListDepth];
    const bool legacy_list = nl == nullptr && sch.type == BoltType::List;
    const std::uint32_t meta_depth = legacy_list ? list_chain(sch, meta_chain) : 0u;
    tc_put_field(o, 1, kFI32);
    if (nl != nullptr) {
        tc_put_zigzag(o, nested_leaf_physical(nl->sch));
    } else {
        tc_put_zigzag(o, bolt_to_pq_physical(
            legacy_list ? meta_chain[meta_depth - 1u].type : sch.type));
    }
    // encodings: the set actually used by this chunk. RLE always appears --
    // it encodes the definition levels even for a REQUIRED column's absent
    // stream, and parquet-mr lists it unconditionally. A dictionary chunk
    // adds RLE_DICTIONARY for the data pages and keeps PLAIN for the
    // dictionary page itself.
    tc_put_field(o, 2, kFList);
    if (rec.dictionary) {
        tc_put_list_hdr(o, kFI32, 3);
        tc_put_zigzag(o, kEncPlain);      // the dictionary page itself
        tc_put_zigzag(o, kEncRle);
        tc_put_zigzag(o, kEncRleDict);
    } else if (rec.encoding != kEncPlain) {
        tc_put_list_hdr(o, kFI32, 2);
        tc_put_zigzag(o, kEncRle);
        tc_put_zigzag(o, rec.encoding);
    } else {
        tc_put_list_hdr(o, kFI32, 2);
        tc_put_zigzag(o, kEncPlain);
        tc_put_zigzag(o, kEncRle);
    }
    // path_in_schema. A LIST's chunk describes its LEAF, so the path walks
    // every SchemaElement name from root to leaf -- [name, "list", "element"]
    // repeated once per nesting level (G2PQ-27), 3 segments for depth == 1
    // exactly as before.
    tc_put_field(o, 3, kFList);
    if (nl != nullptr) {
        write_nested_path(o, w, *nl);
    } else if (legacy_list) {
        tc_put_list_hdr(o, kFBinary, 1u + 2u * meta_depth);
        tc_put_string(o, sch.name);
        for (std::uint32_t k = 0; k < meta_depth; ++k) {
            tc_put_string(o, "list");
            tc_put_string(o, "element");
        }
    } else {
        tc_put_list_hdr(o, kFBinary, 1);
        tc_put_string(o, sch.name);
    }
    // codec
    tc_put_field(o, 4, kFI32);
    tc_put_zigzag(o, pq_codec_code(w->opts.compression));
    tc_put_field(o, 5, kFI64);
    tc_put_zigzag(o, rec.num_values);
    tc_put_field(o, 6, kFI64);
    tc_put_zigzag(o, rec.total_unc);
    tc_put_field(o, 7, kFI64);
    tc_put_zigzag(o, rec.total_cmp);
    // 8 key_value_metadata (G2PQ-23). Same declared set on every row group's
    // chunk for this column -- see ParquetWriteColumn::column_kv.
    if (sch.n_column_kv > 0) {
        tc_put_field(o, 8, kFList);
        write_kv_list(o, sch.column_kv, sch.n_column_kv);
    }
    tc_put_field(o, 9, kFI64);
    tc_put_zigzag(o, rec.data_page_offset);
    // 11 dictionary_page_offset. Readers (bolt's own included) take the
    // chunk's byte region to start at the dictionary page when this is set,
    // so it must be the FIRST page of the chunk and total_compressed_size
    // must span from it -- which is why emit_page folds the dictionary page
    // into the same running totals.
    if (rec.dictionary && rec.dict_page_offset > 0) {
        tc_put_field(o, 11, kFI64);
        tc_put_zigzag(o, rec.dict_page_offset);
    }
    if (w->opts.emit_statistics && (rec.st.have_stats || rec.null_count_known)) {
        tc_put_field(o, 12, kFStruct);
        write_statistics(o, rec);
    }
    // 13 = encoding_stats (G2PQ-24): a chunk's data pages share one encoding
    // by construction, so this is derivable from already-tracked state.
    if (rec.data_page_written_count > 0) {
        const std::int32_t data_page_type =
            w->opts.data_page_v2 ? kPageDataV2 : kPageData;
        tc_put_field(o, 13, kFList);
        if (rec.dictionary) {
            tc_put_list_hdr(o, kFStruct, 2);
            tc_put_field(o, 1, kFI32);
            tc_put_zigzag(o, kPageDict);
            tc_put_field(o, 2, kFI32);
            tc_put_zigzag(o, kEncPlain);
            tc_put_field(o, 3, kFI32);
            tc_put_zigzag(o, 1);
            tc_put_stop(o);
            tc_put_field(o, 1, kFI32);
            tc_put_zigzag(o, data_page_type);
            tc_put_field(o, 2, kFI32);
            tc_put_zigzag(o, kEncRleDict);
            tc_put_field(o, 3, kFI32);
            tc_put_zigzag(o, rec.data_page_written_count);
            tc_put_stop(o);
        } else {
            tc_put_list_hdr(o, kFStruct, 1);
            tc_put_field(o, 1, kFI32);
            tc_put_zigzag(o, data_page_type);
            tc_put_field(o, 2, kFI32);
            tc_put_zigzag(o, rec.encoding);
            tc_put_field(o, 3, kFI32);
            tc_put_zigzag(o, rec.data_page_written_count);
            tc_put_stop(o);
        }
    }
    // 14/15 = bloom_filter_offset / bloom_filter_length. Length is the
    // header PLUS the bitset, which is what bolt's pq_read_bloom and
    // parquet-cpp both expect to bound the slice by.
    if (rec.bloom_len > 0) {
        tc_put_field(o, 14, kFI64);
        tc_put_zigzag(o, rec.bloom_off);
        tc_put_field(o, 15, kFI32);
        tc_put_zigzag(o, rec.bloom_len);
    }
    if (rec.byte_array_bytes_known || rec.level_hist_known) {
        tc_put_field(o, 16, kFStruct);
        write_size_statistics(o, rec);
    }
    if (rec.geo == 1u && !rec.geo_bounds.incomplete && rec.geo_bounds.n_types > 0u) {
        tc_put_field(o, 17, kFStruct);
        write_geospatial_statistics(o, rec);
    }
    tc_put_stop(o);
}

void write_column_chunk_struct(TcOut* o, const ParquetWriter* w,
                               const ParquetWriteColumn& sch,
                               const ChunkRec& rec, const PwLeaf* nl) noexcept {
    // ColumnChunk: 2 = file_offset (i64, REQUIRED in parquet.thrift).
    // Deprecated by the spec ("writers should write 0") but thrift-generated
    // readers (pyarrow, DuckDB) throw INVALID_DATA when a required field is
    // absent — omitting it made every bolt-written file unreadable by them
    // (G2FEAT-24 audit find; bolt's own reader never consulted it, which is
    // why the gap was invisible to round-trip tests).
    tc_put_field(o, 2, kFI64);
    tc_put_zigzag(o, 0);
    // ColumnChunk: 3 = meta_data (struct)
    tc_put_field(o, 3, kFStruct);
    write_column_meta(o, w, sch, rec, nl);
    // 4/5 = offset_index_offset/length, 6/7 = column_index_offset/length.
    // These live on ColumnChunk, NOT on ColumnMetaData -- a reader looks
    // here to find the index region without parsing any page.
    if (rec.off_index_len > 0) {
        tc_put_field(o, 4, kFI64);
        tc_put_zigzag(o, rec.off_index_off);
        tc_put_field(o, 5, kFI32);
        tc_put_zigzag(o, rec.off_index_len);
    }
    if (rec.col_index_len > 0) {
        tc_put_field(o, 6, kFI64);
        tc_put_zigzag(o, rec.col_index_off);
        tc_put_field(o, 7, kFI32);
        tc_put_zigzag(o, rec.col_index_len);
    }
    tc_put_stop(o);
}

void write_row_group(TcOut* o, const ParquetWriter* w,
                     const RowGroupRec& rg) noexcept {
    // columns list<struct>
    tc_put_field(o, 1, kFList);
    tc_put_list_hdr(o, kFStruct, rg.chunk_count);
    for (std::uint32_t i = 0; i < rg.chunk_count; ++i) {
        const std::uint32_t ci = rg.chunk_off + i;
        const PwLeaf& lf = w->leaves[i];
        write_column_chunk_struct(o, w, w->cols[lf.col], w->chunks[ci],
                                  lf.nested ? &lf : nullptr);
    }
    tc_put_field(o, 2, kFI64);
    tc_put_zigzag(o, rg.total_byte_size);
    tc_put_field(o, 3, kFI64);
    tc_put_zigzag(o, rg.num_rows);
    // 4 sorting_columns (B6): list<SortingColumn>, present only for claims
    // write_one_row_group already verified true against this row group.
    if (rg.n_sorting_columns > 0) {
        tc_put_field(o, 4, kFList);
        tc_put_list_hdr(o, kFStruct, rg.n_sorting_columns);
        for (std::uint32_t i = 0; i < rg.n_sorting_columns; ++i) {
            const ParquetSortingColumn& sc = rg.sorting_columns[i];
            tc_put_field(o, 1, kFI32);   // a LEAF index in parquet
            tc_put_zigzag(o, static_cast<std::int64_t>(w->col_first_leaf[sc.column_idx]));
            // compact bools carry their value in the field type -- no
            // separate value byte, same as is_compressed/is_sorted above.
            tc_put_field(o, 2, sc.descending ? kFTrue : kFFalse);
            tc_put_field(o, 3, sc.nulls_first ? kFTrue : kFFalse);
            tc_put_stop(o);
        }
    }
    // 5/6/7 (G2PQ-19/B8): file_offset, total_compressed_size, ordinal --
    // all optional in the spec, all unconditionally populated here (unlike
    // the sparse fields on ColumnChunk above, there's no "nothing to say"
    // case for a row group that was actually written).
    tc_put_field(o, 5, kFI64);
    tc_put_zigzag(o, rg.file_offset);
    tc_put_field(o, 6, kFI64);
    tc_put_zigzag(o, rg.total_compressed_size);
    tc_put_field(o, 7, kFI16);
    tc_put_zigzag(o, rg.ordinal);
    tc_put_stop(o);
}

void write_file_metadata(std::vector<std::uint8_t>* dst,
                         const ParquetWriter* w) noexcept {
    assert(dst != nullptr && w != nullptr);
    TcOut o{dst};
    // 1 version
    tc_put_field(&o, 1, kFI32);
    tc_put_zigzag(&o, 1);
    // 2 schema: list<SchemaElement>: root + N cols
    const std::uint32_t n = w->opts.n_columns;
    tc_put_field(&o, 2, kFList);
    std::uint32_t n_elems = 1u;                // the root
    for (std::uint32_t i = 0; i < n; ++i) {
        const PwLeaf& lf = w->leaves[w->col_first_leaf[i]];
        n_elems += lf.nested ? nested_element_count(w, lf.node_base, w->cols[i].n_nested)
                             : schema_element_count(w->cols[i]);
    }
    tc_put_list_hdr(&o, kFStruct, n_elems);
    write_schema_element_root(&o, n);
    for (std::uint32_t i = 0; i < n; ++i) {
        const PwLeaf& lf = w->leaves[w->col_first_leaf[i]];
        if (lf.nested) {
            write_nested_elements(&o, w, lf.node_base, 0u,
                                  w->nodes[lf.node_base].name, 0u);
        } else if (w->cols[i].type == BoltType::List) {
            write_schema_elements_list(&o, w->cols[i]);
        } else {
            write_schema_element_col(&o, w->cols[i]);
        }
    }
    // 3 num_rows
    tc_put_field(&o, 3, kFI64);
    tc_put_zigzag(&o, w->total_rows);
    // 4 row_groups: list<RowGroup>
    const std::uint32_t g = static_cast<std::uint32_t>(w->row_groups.size());
    tc_put_field(&o, 4, kFList);
    tc_put_list_hdr(&o, kFStruct, g);
    for (std::uint32_t i = 0; i < g; ++i) {
        write_row_group(&o, w, w->row_groups[i]);
    }
    // 5 key_value_metadata (G2PQ-23), e.g. Arrow's ARROW:schema.
    if (w->opts.n_file_kv > 0) {
        tc_put_field(&o, 5, kFList);
        write_kv_list(&o, w->opts.file_kv, w->opts.n_file_kv);
    }
    // 6 created_by
    tc_put_field(&o, 6, kFBinary);
    tc_put_string(&o, "bolt-parquet-writer v1");
    // 7 column_orders: list<ColumnOrder>, one TYPE_ORDER (TypeDefinedOrder,
    // an empty struct inside the ColumnOrder union) per column. Without
    // this, parquet-cpp / pyarrow refuses to trust the modern
    // min_value/max_value statistics (`has_min_max == false`) even though
    // the bytes are present (G2FEAT-24 audit find). Declaring TYPE_ORDER is
    // correct for everything we emit stats for: signed order for
    // INT32/INT64, IEEE order with NaN skipped + signed-zero normalization
    // for FLOAT/DOUBLE, false < true for BOOLEAN, unsigned lexicographic
    // bytes for BYTE_ARRAY (compute_stats/compute_stats_utf8 above).
    // Decimal128 chunks emit no min/max, so the declaration is vacuous there.
    // One per LEAF column.
    const std::uint32_t n_leaves = static_cast<std::uint32_t>(w->leaves.size());
    tc_put_field(&o, 7, kFList);
    tc_put_list_hdr(&o, kFStruct, n_leaves);
    for (std::uint32_t i = 0; i < n_leaves; ++i) {
        tc_put_field(&o, 1, kFStruct);   // ColumnOrder.TYPE_ORDER
        tc_put_stop(&o);                 // empty TypeDefinedOrder struct
        tc_put_stop(&o);                 // end ColumnOrder union
    }
    tc_put_stop(&o);
}

// B6: every declared sorting_columns entry must name a real column whose
// type verify_sort_claim actually knows how to check, or open refuses the
// whole options struct -- the same "reject the caller's bug at open" policy
// PqWriteEncoding validation applies just above (as opposed to catching it
// only when the caller finally appends a row group). Duplicate column_idx
// entries are legal (parquet.thrift allows more than one SortingColumn), so
// nothing here requires distinct keys.
bool sorting_columns_valid(const ParquetWriteOpts* opts) noexcept {
    assert(opts != nullptr);
    if (opts->n_sorting_columns > kPwMaxSortingColumns) return false;
    for (std::uint32_t i = 0; i < opts->n_sorting_columns; ++i) {
        const ParquetSortingColumn& sc = opts->sorting_columns[i];
        if (sc.column_idx >= opts->n_columns) return false;
        switch (pw_opts_column(*opts, sc.column_idx).type) {
            case BoltType::Int32:
            case BoltType::Int64:
            case BoltType::UInt64:
            case BoltType::Float32:
            case BoltType::Float64:
            case BoltType::Bool:
            case BoltType::Date32:
            case BoltType::Timestamp:
            case BoltType::Utf8:
            case BoltType::Binary:
                break;
            default:
                return false;   // Decimal128/List/...: no verifier for it yet
        }
    }
    return true;
}

}  // namespace

namespace {

// A borrowed crs string into the writer's own storage (capacity reserved by pw_copy_columns).
const char* pw_own_text(ParquetWriter* w, const char* p, std::uint32_t n) noexcept {
    if (p == nullptr) return nullptr;
    assert(w->geo_text.size() + n <= w->geo_text.capacity());
    const std::size_t at = w->geo_text.size();
    w->geo_text.insert(w->geo_text.end(), p, p + n);
    return w->geo_text.data() + at;
}

void pw_copy_columns(ParquetWriter* w, const ParquetWriteOpts* opts) noexcept {
    assert(w != nullptr && opts != nullptr);
    assert(opts->n_columns >= 1u && opts->n_columns <= kPwMaxColumns);
    w->cols.resize(opts->n_columns);
    std::size_t text = 0;
    for (std::uint32_t i = 0; i < opts->n_columns; ++i) {   // bounded: kPwMaxColumns
        w->cols[i] = pw_opts_column(*opts, i);
        text += w->cols[i].geo_crs_len;
        for (std::uint32_t k = 0; w->cols[i].nested != nullptr && k < w->cols[i].n_nested; ++k) text += w->cols[i].nested[k].geo_crs_len;
    }
    w->geo_text.reserve(text);
    for (std::uint32_t i = 0; i < opts->n_columns; ++i) {   // bounded: kPwMaxColumns
        w->cols[i].geo_crs = pw_own_text(w, w->cols[i].geo_crs, w->cols[i].geo_crs_len);
    }
    w->opts.wide_columns = nullptr;
}

// One leaf per flat / LIST column, one per leaf node of a nested column. The
// nested tables are copied (the caller's pointer was borrowed for open only)
// and the root node becomes the column's name / nullability / field id.
bool pw_plan_leaves(ParquetWriter* w) noexcept {
    assert(w != nullptr);
    assert(w->cols.size() == w->opts.n_columns);
    w->col_first_leaf.resize(w->cols.size());
    for (std::uint32_t i = 0; i < w->opts.n_columns; ++i) {   // bounded: kPwMaxColumns
        ParquetWriteColumn& c = w->cols[i];
        w->col_first_leaf[i] = static_cast<std::uint32_t>(w->leaves.size());
        if (c.nested == nullptr) {
            PwLeaf L{};
            L.col = i;
            w->leaves.push_back(L);
            continue;
        }
        const std::uint32_t nb = static_cast<std::uint32_t>(w->nodes.size());
        w->nodes.insert(w->nodes.end(), c.nested, c.nested + c.n_nested);
        c.nested = nullptr;
        for (std::uint32_t k = nb; k < w->nodes.size(); ++k) {   // bounded: kPwMaxNestedNodes
            w->nodes[k].geo_crs = pw_own_text(w, w->nodes[k].geo_crs, w->nodes[k].geo_crs_len);
        }
        const ParquetNestedNode& root = w->nodes[nb];
        std::memcpy(c.name, root.name, sizeof(c.name));
        c.nullable = root.nullable;
        c.has_field_id = root.has_field_id;
        c.field_id = root.field_id;
        if (!plan_nested_leaves(w, i, nb, c.n_nested)) return false;
        if (w->leaves.size() > kPwMaxColumns) return false;
    }
    for (const PwLeaf& L : w->leaves) {
        if (L.nested && L.sch.integer_bits && !L.sch.integer_signed) {
            w->opts.emit_statistics = false;
        }
    }
    return w->leaves.size() <= kPwMaxColumns;
}

}  // namespace

// ===== public API =========================================================

ParquetWriter* parquet_write_open(const char* path,
                                  const ParquetWriteOpts* opts) noexcept {
    assert(path != nullptr);
    assert(opts != nullptr);
    if (path == nullptr || opts == nullptr) return nullptr;
    if (opts->n_columns == 0u || opts->n_columns > kPwMaxColumns) return nullptr;
    if (opts->wide_columns == nullptr && opts->n_columns > kPwInlineColumns) {
        return nullptr;   // wider than the inline array: caller must use wide_columns
    }
    // Reject unsupported codecs up-front.
    if (!pw_codec_supported(opts->compression)) return nullptr;
    if (!file_kv_valid(*opts)) return nullptr;
    for (std::uint32_t i = 0; i < opts->n_columns; ++i) {
        if (!type_supported(pw_opts_column(*opts, i))) return nullptr;
        if (!column_kv_valid(pw_opts_column(*opts, i))) return nullptr;
        // Reject an encoding the column's type cannot carry, loudly. Quietly
        // writing PLAIN instead would hide the caller's bug in a file that
        // reads back fine.
        if (pw_opts_column(*opts, i).encoding > static_cast<std::uint8_t>(
                PqWriteEncoding::ByteStreamSplit)) {
            return nullptr;
        }
        // A JSON annotation on an integer column is a caller bug; refuse it
        // rather than writing a file whose schema lies about its bytes.
        {
            const BoltLogical lg =
                static_cast<BoltLogical>(pw_opts_column(*opts, i).logical);
            const BoltType ct = pw_opts_column(*opts, i).type;
            if (lg == BoltLogical::Json && ct != BoltType::Utf8) return nullptr;
            if (lg == BoltLogical::Bson && ct != BoltType::Binary &&
                ct != BoltType::Utf8) {
                return nullptr;
            }
            // G2PQ-17: ENUM is a BYTE_ARRAY annotation, same requirement as
            // String. UNKNOWN's whole point is "every value is null", which
            // a REQUIRED (non-nullable) column can never satisfy.
            if (lg == BoltLogical::Enum && ct != BoltType::Utf8) return nullptr;
            if (lg == BoltLogical::Unknown && !pw_opts_column(*opts, i).nullable) {
                return nullptr;
            }
            if (pw_opts_column(*opts, i).logical >
                static_cast<std::uint8_t>(BoltLogical::Unknown)) {
                return nullptr;
            }
        }
        {
            const ParquetWriteColumn& pc = pw_opts_column(*opts, i);
            BoltType et = pc.type;
            if (pc.type == BoltType::List) {
                // G2PQ-27: validate against the CHAIN's terminal leaf type,
                // not the (possibly List-continuing) legacy element_type
                // field -- a nested list's requested encoding still names
                // what the leaf physically is.
                ParquetListLevel chain[kPwMaxListDepth];
                const std::uint32_t depth = list_chain(pc, chain);
                if (depth == 0u) return nullptr;
                et = chain[depth - 1u].type;
            }
            if (!encoding_applies(
                    static_cast<PqWriteEncoding>(pc.encoding), et)) {
                return nullptr;
            }
        }
    }
    // B6: refuse an unverifiable sort claim up-front (bad column_idx, or a
    // type with no sortedness verifier) rather than at the first row group.
    if (!sorting_columns_valid(opts)) return nullptr;
    // Bounded, and rejected rather than truncated: a truncated path would name
    // a DIFFERENT file for the failure-cleanup unlink.
    const std::size_t path_len = std::strlen(path);
    if (path_len == 0u || path_len >= kPwMaxPathLen) return nullptr;
    ParquetWriter* w = new (std::nothrow) ParquetWriter();
    if (w == nullptr) return nullptr;
    w->opts = *opts;
    pw_copy_columns(w, opts);
    if (!pw_plan_leaves(w)) {
        delete w;
        return nullptr;
    }
    // Raw signed lanes with unsigned logical annotations must not acquire
    // signed min/max certificates. Value encoding still preserves every bit.
    for(std::uint32_t c=0;c<w->opts.n_columns;++c)
        if(w->cols[c].integer_bits && !w->cols[c].integer_signed) w->opts.emit_statistics=false;
    if (w->opts.row_group_target_bytes == 0u ||
        w->opts.row_group_target_bytes > kPwMaxRowGroupBytes) {
        w->opts.row_group_target_bytes = kPwMaxRowGroupBytes;
    }
    w->file_pos = 0;
    w->failed = false;
    w->total_rows = 0;
    w->to_mem = false;
    std::memcpy(w->path, path, path_len + 1u);
    assert(w->path[path_len] == '\0');
    w->fout.open(path, std::ios::binary | std::ios::trunc);
    if (!w->fout.is_open()) {
        delete w;
        return nullptr;
    }
    static const char kMagic[4] = {'P', 'A', 'R', '1'};
    if (!sink_write(w, kMagic, 4) || !sink_ok(w)) {
        delete w;
        return nullptr;
    }
    w->file_pos = 4;
    return w;
}

ParquetWriter* parquet_write_open_bounded(const char* path, const ParquetWriteOpts* opts,
                                         uint64_t max_file_bytes) noexcept {
    assert(path != nullptr && opts != nullptr);
    if (max_file_bytes < 4u || max_file_bytes > INT64_MAX || max_file_bytes > SIZE_MAX) return nullptr;
    auto* writer = parquet_write_open(path, opts);
    if (writer != nullptr) {
        assert(writer->sink_bytes == 4u);
        writer->sink_limit = max_file_bytes;
    }
    return writer;
}

ParquetWriter* parquet_write_open_mem(const ParquetWriteOpts* opts,
                                      std::uint64_t reserve_bytes) noexcept {
    assert(opts != nullptr);
    if (opts == nullptr) return nullptr;
    if (opts->n_columns == 0u || opts->n_columns > kPwMaxColumns) return nullptr;
    if (opts->wide_columns == nullptr && opts->n_columns > kPwInlineColumns) {
        return nullptr;   // wider than the inline array: caller must use wide_columns
    }
    if (!pw_codec_supported(opts->compression)) return nullptr;
    if (!file_kv_valid(*opts)) return nullptr;
    for (std::uint32_t i = 0; i < opts->n_columns; ++i) {
        if (!type_supported(pw_opts_column(*opts, i))) return nullptr;
        if (!column_kv_valid(pw_opts_column(*opts, i))) return nullptr;
        // Reject an encoding the column's type cannot carry, loudly. Quietly
        // writing PLAIN instead would hide the caller's bug in a file that
        // reads back fine.
        if (pw_opts_column(*opts, i).encoding > static_cast<std::uint8_t>(
                PqWriteEncoding::ByteStreamSplit)) {
            return nullptr;
        }
        // A JSON annotation on an integer column is a caller bug; refuse it
        // rather than writing a file whose schema lies about its bytes.
        {
            const BoltLogical lg =
                static_cast<BoltLogical>(pw_opts_column(*opts, i).logical);
            const BoltType ct = pw_opts_column(*opts, i).type;
            if (lg == BoltLogical::Json && ct != BoltType::Utf8) return nullptr;
            if (lg == BoltLogical::Bson && ct != BoltType::Binary &&
                ct != BoltType::Utf8) {
                return nullptr;
            }
            // G2PQ-17: ENUM is a BYTE_ARRAY annotation, same requirement as
            // String. UNKNOWN's whole point is "every value is null", which
            // a REQUIRED (non-nullable) column can never satisfy.
            if (lg == BoltLogical::Enum && ct != BoltType::Utf8) return nullptr;
            if (lg == BoltLogical::Unknown && !pw_opts_column(*opts, i).nullable) {
                return nullptr;
            }
            if (pw_opts_column(*opts, i).logical >
                static_cast<std::uint8_t>(BoltLogical::Unknown)) {
                return nullptr;
            }
        }
        {
            const ParquetWriteColumn& pc = pw_opts_column(*opts, i);
            BoltType et = pc.type;
            if (pc.type == BoltType::List) {
                ParquetListLevel chain[kPwMaxListDepth];
                const std::uint32_t depth = list_chain(pc, chain);
                if (depth == 0u) return nullptr;
                et = chain[depth - 1u].type;
            }
            if (!encoding_applies(
                    static_cast<PqWriteEncoding>(pc.encoding), et)) {
                return nullptr;
            }
        }
    }
    // B6: same up-front refusal as parquet_write_open.
    if (!sorting_columns_valid(opts)) return nullptr;
    ParquetWriter* w = new (std::nothrow) ParquetWriter();
    if (w == nullptr) return nullptr;
    w->opts = *opts;
    pw_copy_columns(w, opts);
    if (!pw_plan_leaves(w)) {
        delete w;
        return nullptr;
    }
    // Raw signed lanes with unsigned logical annotations must not acquire
    // signed min/max certificates. Value encoding still preserves every bit.
    for(std::uint32_t c=0;c<w->opts.n_columns;++c)
        if(w->cols[c].integer_bits && !w->cols[c].integer_signed) w->opts.emit_statistics=false;
    if (w->opts.row_group_target_bytes == 0u ||
        w->opts.row_group_target_bytes > kPwMaxRowGroupBytes) {
        w->opts.row_group_target_bytes = kPwMaxRowGroupBytes;
    }
    w->file_pos = 0;
    w->failed = false;
    w->total_rows = 0;
    w->to_mem = true;
    w->path[0] = '\0';   // no file to unlink on failure
    // One allocation up front instead of a growth curve. Capped so a bad
    // estimate cannot commit an unbounded reservation.
    constexpr std::uint64_t kMaxReserve = 1ull << 31;   // 2 GiB
    if (reserve_bytes != 0u) {
        w->mem.reserve(static_cast<std::size_t>(
            reserve_bytes < kMaxReserve ? reserve_bytes : kMaxReserve));
    }
    static const char kMagic[4] = {'P', 'A', 'R', '1'};
    if (!sink_write(w, kMagic, 4)) {
        delete w;
        return nullptr;
    }
    w->file_pos = 4;
    return w;
}

namespace {

// Per-row byte stride of the writer-side in-memory representation, used to
// slice a column at a row offset (G2FEAT-24 rowgroup splitting). Utf8 /
// Binary columns are arrays of StringView whose spill offsets are absolute
// into str_overflow_base, so advancing the view array alone is a valid
// slice. Returns 0 for unsupported types (rejected at open anyway).
std::size_t slice_stride(BoltType t) noexcept {
    switch (t) {
        case BoltType::Bool:       return 1u;   // byte-packed in BoltColumn
        case BoltType::Int32:
        case BoltType::Date32:
        case BoltType::Float32:    return 4u;
        case BoltType::Int64:
        case BoltType::UInt64:
        case BoltType::Timestamp:
        case BoltType::Float64:    return 8u;
        case BoltType::Utf8:
        case BoltType::Binary:     return sizeof(StringView);
        case BoltType::UUID:
        case BoltType::Decimal128: return 16u;
        default:                   return 0u;
    }
}

// A shallow row-window view of `c` starting at `start` for `rows` rows.
// Data pointer advances by the type stride; the validity bitmap pointer is
// left alone and validity_offset absorbs the shift (read_valid honors it).
// Slice rows [start, start+rows) of a column for one row group.
//
// A NESTED column cannot be advanced the flat way. Its `data` is a pointer to
// the CHILD column, not a row-indexed buffer, so `data + start * stride` walks
// off the child entirely; and its row->element mapping lives in the offsets
// array, which the flat path never touches. Doing the flat thing to a list
// produced a file that bolt wrote happily and PYARROW REJECTED outright
// ("Unexpected end of stream") -- silent for as long as every list fixture
// used a single row group.
//
// The offsets are advanced instead, and the element column is left ALONE: the
// values in `offsets` are absolute indices into it, so re-basing them would
// mean rewriting the array. Slicing the offsets pointer keeps
// offsets[i] - offsets[0] as this group's element range with no copy.
BoltColumn slice_column(const BoltColumn& c, BoltType t,
                        std::int64_t start, std::int64_t rows,
                        BoltColumn* off_scratch = nullptr) noexcept {
    assert(start >= 0);
    assert(rows >= 0);
    BoltColumn s = c;
    s.length = rows;
    if (start == 0) return s;
    if (c.format == ColumnFormat::Nested) {
        // Offsets live in dict_child as a Flat Int32 column of length+1.
        if (off_scratch == nullptr) return s;          // cannot slice safely
        if (c.dict_child == nullptr || c.dict_child->data == nullptr) return s;
        *off_scratch = *c.dict_child;
        off_scratch->data = static_cast<std::int32_t*>(c.dict_child->data) + start;
        off_scratch->length = rows + 1;
        s.dict_child = off_scratch;
        s.validity_offset = c.validity_offset + start;
        return s;
    }
    // A VARBINARY column cannot be advanced the flat way either: `data` is a
    // packed byte POOL, not a row-indexed buffer, and the row -> byte mapping
    // lives in the dict_child offsets. Advance the OFFSETS (they are absolute
    // into the pool, so leaving `data` alone keeps every row resolvable with
    // no copy) exactly as the Nested branch above does. Without this, a
    // multi-row-group VarBinary Utf8 column would silently emit row group 1's
    // strings from row 0 onwards. G2ICE-87.
    if (c.format == ColumnFormat::VarBinary) {
        if (off_scratch == nullptr) return s;          // cannot slice safely
        if (c.dict_child == nullptr || c.dict_child->data == nullptr) return s;
        *off_scratch = *c.dict_child;
        off_scratch->data = static_cast<std::int32_t*>(c.dict_child->data) + start;
        off_scratch->length = rows + 1;
        s.dict_child = off_scratch;
        s.validity_offset = c.validity_offset + start;
        return s;
    }
    if (c.data != nullptr) {
        const std::size_t stride = slice_stride(t);
        s.data = static_cast<std::uint8_t*>(c.data) +
                 static_cast<std::size_t>(start) * stride;
        s.validity_offset = c.validity_offset + start;
    }
    return s;
}

// Append exactly one row group covering rows [start, start + rows) of the
// batch's columns. Bookkeeping mirrors the pre-split writer verbatim.
// One wave of concurrent column encodes. `base` is the first column, `n` the
// wave width; slot i encodes column base + i using workspace i and output i.
struct EncodeWave {
    ParquetWriter*    w;
    const BoltColumn* cols;
    std::int64_t      start;
    std::int64_t      rows;
    std::uint32_t     base;
};

// Runs on a pool worker. Touches only opts (read-only for the duration of the
// write), its own column's input, and the workspace/output at its own slot --
// so no two tasks share mutable state and none of them touches file_pos, the
// chunk list or the page list. Placement does all of that, serially, after.
// Encode leaf chunk `leaf` into wave slot `slot`. A nested leaf walks the
// unsliced batch column itself; everything else is sliced to the row group.
bool encode_leaf(ParquetWriter* w, std::uint32_t slot, const BoltColumn* cols,
                 std::int64_t start, std::int64_t rows, std::uint32_t leaf) noexcept {
    assert(w != nullptr && cols != nullptr);
    assert(leaf < w->leaves.size() && slot < w->outs.size());
    const PwLeaf& L = w->leaves[leaf];
    if (L.nested) {
        return chunk_write_nested(w, &w->outs[slot], cols[L.col], L, start, rows);
    }
    const BoltColumn sc = slice_column(cols[L.col], w->cols[L.col].type, start,
                                       rows, &w->ws[slot].off_slice);
    return write_column_chunk(w, &w->ws[slot], &w->outs[slot], sc,
                              w->cols[L.col], rows);
}

void encode_wave_task(void* user, std::uint32_t lo, std::uint32_t hi,
                      std::uint32_t /*thread_id*/) noexcept {
    EncodeWave* e = static_cast<EncodeWave*>(user);
    assert(e != nullptr);
    assert(lo <= hi);
    for (std::uint32_t i = lo; i < hi; ++i) {
        // Failure is recorded on the output (ChunkOut::ok) rather than
        // returned: a pool task has nowhere to return a status to, and the
        // placement pass checks every slot before writing anything.
        (void)encode_leaf(e->w, i, e->cols, e->start, e->rows, e->base + i);
    }
}

// How many columns to encode at once. One workspace per concurrent encode,
// so this is also the scratch bound. Serial (1) unless a pool was supplied.
std::uint32_t encode_wave_width(const ParquetWriter* w) noexcept {
    assert(w != nullptr);
    const std::uint32_t n_leaves = static_cast<std::uint32_t>(w->leaves.size());
    if (w->opts.encode_pool == nullptr) return 1u;
    if (n_leaves <= 1u) return 1u;
    const std::uint32_t threads = w->opts.encode_pool->thread_count();
    std::uint32_t width = (threads > 0u) ? threads : 1u;
    if (width > n_leaves) width = n_leaves;
    if (width > kPwMaxEncodeWave) width = kPwMaxEncodeWave;
    assert(width >= 1u);
    return width;
}

// Place one encoded chunk into the file: append its bytes, then rebase every
// offset it recorded by the position they landed at. This is the ONLY place
// that turns a relative offset into an absolute one, which is what keeps the
// encode side ignorant of where in the file it will end up -- and therefore
// safe to run off the write path.
bool place_chunk(ParquetWriter* w, ChunkOut* out) noexcept {
    assert(w != nullptr && out != nullptr);
    if (!out->ok) return false;
    const std::int64_t base = w->file_pos;
    if (!sink_write(w, out->bytes.data(), out->bytes.size())) return false;
    if (!sink_ok(w)) return false;
    w->file_pos += static_cast<std::int64_t>(out->bytes.size());

    ChunkRec rec = out->rec;
    assert(rec.data_page_offset >= 0);
    rec.data_page_offset += base;
    if (rec.dictionary) {
        assert(rec.dict_page_offset >= 0);
        rec.dict_page_offset += base;
    } else {
        rec.dict_page_offset = 0;      // 0 = absent, per the footer contract
    }
    rec.page_off = static_cast<std::uint32_t>(w->pages.size());
    assert(rec.page_count == out->pages.size());
    for (std::size_t i = 0; i < out->pages.size(); ++i) {
        PageRec pr = out->pages[i];
        pr.offset += base;
        w->pages.push_back(pr);
    }
    w->chunks.push_back(rec);
    if (!out->bloom.empty()) {
        w->rg_blooms.push_back(out->bloom);
        w->rg_bloom_chunk.push_back(
            static_cast<std::uint32_t>(w->chunks.size() - 1u));
    }
    return true;
}

// ===== B6: sort-claim verification =========================================
//
// "Only legal to write when actually sorted" (the spec's own words on
// sorting_columns) -- these are the bounded passes that make a claim legal.
// A pass runs over exactly the rows this row group is about to write
// ([start, start+rows) of the ORIGINAL unsliced column, same window
// write_one_row_group hands to slice_column below) and returns false the
// moment the claim is disproved. Ties are fine (a sorted column may repeat
// a value); nulls are fine too, but only in the declared zone -- a prefix
// when nulls_first, a suffix otherwise, per the spec's null-placement rule.
//
// Fixed-width numeric compare, shared by every type compute_stats also
// handles as raw little-endian words. A NaN disproves the claim outright
// (there is no IEEE754TotalOrder request here, so NaN has no defined
// position in a "sorted" run) rather than being silently skipped the way
// compute_stats skips it for min/max purposes -- omitting it from the check
// would let a NaN-containing column pass a claim about an order NaN cannot
// participate in.
template <typename T>
bool sort_claim_holds_fixed(const T* p, const std::uint8_t* validity,
                            std::int64_t voff, std::int64_t start,
                            std::int64_t rows, bool descending,
                            bool nulls_first) noexcept {
    assert(p != nullptr);
    assert(rows > 1);
    bool have_prev = false, seen_non_null = false, seen_null = false;
    T prev{};
    for (std::int64_t i = 0; i < rows; ++i) {
        const std::int64_t r = start + i;
        if (read_valid(validity, voff, r) == 0u) {
            if (nulls_first && seen_non_null) return false;
            seen_null = true;
            continue;
        }
        if (!nulls_first && seen_null) return false;
        seen_non_null = true;
        const T v = p[r];
        if constexpr (std::is_floating_point_v<T>) {
            if (v != v) return false;   // NaN: undefined order, refuse
        }
        if (have_prev && (descending ? (prev < v) : (v < prev))) return false;
        prev = v;
        have_prev = true;
    }
    return true;
}

// BOOLEAN is stored one byte per row but its two-valued domain is {0,1}, not
// raw byte identity -- normalize before comparing so e.g. a stray 2-vs-1
// "true" encoding can't manufacture a false rejection.
bool sort_claim_holds_bool(const BoltColumn& col, std::int64_t start,
                           std::int64_t rows, bool descending,
                           bool nulls_first) noexcept {
    assert(col.data != nullptr);
    assert(rows > 1);
    const auto* p = static_cast<const std::uint8_t*>(col.data);
    bool have_prev = false, seen_non_null = false, seen_null = false;
    std::uint8_t prev = 0u;
    for (std::int64_t i = 0; i < rows; ++i) {
        const std::int64_t r = start + i;
        if (read_valid(col.validity, col.validity_offset, r) == 0u) {
            if (nulls_first && seen_non_null) return false;
            seen_null = true;
            continue;
        }
        if (!nulls_first && seen_null) return false;
        seen_non_null = true;
        const std::uint8_t v = (p[r] != 0u) ? 1u : 0u;
        if (have_prev && (descending ? (prev < v) : (v < prev))) return false;
        prev = v;
        have_prev = true;
    }
    return true;
}

// Utf8/Binary lexicographic compare via the same layout-agnostic
// row_val_bytes + stat_lex_cmp compute_stats_utf8 already uses.
bool sort_claim_holds_bytes(const BoltColumn& col, std::int64_t start,
                            std::int64_t rows, bool descending,
                            bool nulls_first) noexcept {
    assert(rows > 1);
    bool have_prev = false, seen_non_null = false, seen_null = false;
    const std::uint8_t* prev_p = nullptr;
    std::uint32_t prev_n = 0;
    static const std::uint8_t kEmpty[1] = {0};
    for (std::int64_t i = 0; i < rows; ++i) {
        const std::int64_t r = start + i;
        if (read_valid(col.validity, col.validity_offset, r) == 0u) {
            if (nulls_first && seen_non_null) return false;
            seen_null = true;
            continue;
        }
        if (!nulls_first && seen_null) return false;
        seen_non_null = true;
        const RowVal v = row_val_bytes(col, r);
        if (v.n == 0xFFFFFFFFu) return false;   // malformed column: can't verify
        const std::uint8_t* p = (v.p != nullptr) ? v.p : kEmpty;
        if (have_prev) {
            const int c = stat_lex_cmp(p, v.n, prev_p, prev_n);
            if (descending ? (c > 0) : (c < 0)) return false;
        }
        prev_p = p;
        prev_n = v.n;
        have_prev = true;
    }
    return true;
}

// Dispatches on the column's declared type. Types with no case here
// (Decimal128, List, ...) are rejected up-front at parquet_write_open (see
// sorting_columns_valid) so every claim reaching this function has a type
// this function knows how to check -- the default arm is unreachable, not a
// silent pass.
bool verify_sort_claim(const BoltColumn& col, BoltType type,
                       std::int64_t start, std::int64_t rows,
                       bool descending, bool nulls_first) noexcept {
    assert(rows >= 0);
    if (rows <= 1) return true;   // 0 or 1 row is trivially sorted
    switch (type) {
        case BoltType::Int32:
        case BoltType::Date32:
            return sort_claim_holds_fixed<std::int32_t>(
                static_cast<const std::int32_t*>(col.data), col.validity,
                col.validity_offset, start, rows, descending, nulls_first);
        case BoltType::UInt64:
            return sort_claim_holds_fixed<std::uint64_t>(
                static_cast<const std::uint64_t*>(col.data), col.validity,
                col.validity_offset, start, rows, descending, nulls_first);
        case BoltType::Int64:
        case BoltType::Timestamp:
            return sort_claim_holds_fixed<std::int64_t>(
                static_cast<const std::int64_t*>(col.data), col.validity,
                col.validity_offset, start, rows, descending, nulls_first);
        case BoltType::Float32:
            return sort_claim_holds_fixed<float>(
                static_cast<const float*>(col.data), col.validity,
                col.validity_offset, start, rows, descending, nulls_first);
        case BoltType::Float64:
            return sort_claim_holds_fixed<double>(
                static_cast<const double*>(col.data), col.validity,
                col.validity_offset, start, rows, descending, nulls_first);
        case BoltType::Bool:
            return sort_claim_holds_bool(col, start, rows, descending,
                                         nulls_first);
        case BoltType::Utf8:
        case BoltType::Binary:
            return sort_claim_holds_bytes(col, start, rows, descending,
                                          nulls_first);
        default:
            return false;
    }
}

bool write_one_row_group(ParquetWriter* w, const BoltColumn* cols,
                         std::int64_t start, std::int64_t rows) noexcept {
    assert(w != nullptr && cols != nullptr);
    assert(rows >= 0);
    if (w->row_groups.size() >= kPwMaxRowGroups) return false;

    // B6: verify every caller-declared sort claim against THIS row group's
    // actual data BEFORE writing a single byte of it. A claim that doesn't
    // hold fails the whole call -- see ParquetWriteOpts::sorting_columns --
    // rather than being silently dropped and the row group written anyway.
    RowGroupRec rg{};
    for (std::uint32_t i = 0; i < w->opts.n_sorting_columns; ++i) {
        const ParquetSortingColumn& sc = w->opts.sorting_columns[i];
        assert(sc.column_idx < w->opts.n_columns);   // enforced at open
        const BoltType t = w->cols[sc.column_idx].type;
        if (!verify_sort_claim(cols[sc.column_idx], t, start, rows,
                               sc.descending, sc.nulls_first)) {
            return false;
        }
        rg.sorting_columns[rg.n_sorting_columns++] = sc;
    }

    const std::int64_t rg_start = w->file_pos;
    rg.num_rows = rows;
    rg.chunk_off = static_cast<std::uint32_t>(w->chunks.size());
    rg.chunk_count = static_cast<std::uint32_t>(w->leaves.size());
    // RowGroup.file_offset (field 5): byte offset to this row group's first
    // page. rg_start is exactly that -- nothing has been written for this
    // row group yet.
    rg.file_offset = rg_start;
    // RowGroup.ordinal (field 7): 0-based position in the file. row_groups
    // hasn't had this one appended yet, so its current size IS the index.
    assert(w->row_groups.size() <= 0x7FFF);   // i16 field; kPwMaxRowGroups enforces this
    rg.ordinal = static_cast<std::int16_t>(w->row_groups.size());

    const std::uint32_t width = encode_wave_width(w);
    if (w->ws.size() < width) w->ws.resize(width);
    if (w->outs.size() < width) w->outs.resize(width);

    // Encode a wave of columns, then place that wave IN COLUMN ORDER. The
    // placement order is what makes the bytes independent of the pool size:
    // whatever order the workers finished in, column c always lands before
    // column c+1.
    for (std::uint32_t base = 0; base < rg.chunk_count; base += width) {
        std::uint32_t n = rg.chunk_count - base;
        if (n > width) n = width;
        if (n == 1u || w->opts.encode_pool == nullptr) {
            for (std::uint32_t i = 0; i < n; ++i) {
                if (!encode_leaf(w, i, cols, start, rows, base + i)) return false;
            }
        } else {
            // Invalidate every slot BEFORE dispatching. The slots are reused
            // across waves, and submit_range drops a task silently if its
            // payload pool is exhausted -- a slot still carrying the previous
            // wave's ok=true would then be placed into the file as that
            // column's chunk. Clearing here turns a dropped task into a clean
            // write failure instead of silently wrong bytes.
            for (std::uint32_t i = 0; i < n; ++i) w->outs[i].ok = false;
            EncodeWave e{w, cols, start, rows, base};
            // grain 1: one task per column, so a slow column cannot hold a
            // fast one hostage behind it in the same task.
            w->opts.encode_pool->submit_range(&encode_wave_task, &e, n, 1u);
            w->opts.encode_pool->wait_all();
        }
        for (std::uint32_t i = 0; i < n; ++i) {
            if (!place_chunk(w, &w->outs[i])) return false;
        }
    }

    rg.total_byte_size = w->file_pos - rg_start;
    // RowGroup.total_compressed_size (field 6): sum of every chunk's own
    // ColumnMetaData.total_compressed_size (field 7 there) -- same number a
    // reader would get by walking the chunks and adding them up itself.
    {
        std::int64_t total_cmp = 0;
        for (std::uint32_t i = 0; i < rg.chunk_count; ++i) {
            const std::uint32_t ci = rg.chunk_off + i;
            assert(ci < w->chunks.size());
            total_cmp += w->chunks[ci].total_cmp;
        }
        rg.total_compressed_size = total_cmp;
    }
    // Flush this row group's bloom filters now (parquet-mr's AFTER_ROWGROUP
    // placement). Doing it here rather than at close is what keeps live
    // filter memory to one row group; at 256 columns the difference is real.
    // The bytes deliberately do NOT count toward any chunk's
    // total_compressed_size -- that field bounds the chunk's PAGE region,
    // and a reader walking pages past its end would fail.
    for (std::size_t i = 0; i < w->rg_blooms.size(); ++i) {
        const std::vector<std::uint8_t>& bf = w->rg_blooms[i];
        if (bf.size() > 0x7FFFFFFFull) return false;
        const std::uint32_t ci = w->rg_bloom_chunk[i];
        assert(ci < w->chunks.size());
        w->chunks[ci].bloom_off = w->file_pos;
        w->chunks[ci].bloom_len = static_cast<std::int32_t>(bf.size());
        if (!sink_write(w, bf.data(), bf.size())) return false;
        w->file_pos += static_cast<std::int64_t>(bf.size());
    }
    w->rg_blooms.clear();
    w->rg_bloom_chunk.clear();
    if (!sink_ok(w)) return false;
    w->row_groups.push_back(rg);
    w->total_rows += rows;
    return true;
}

}  // namespace

bool parquet_write_row_group(ParquetWriter* w,
                             const BoltBatch* batch) noexcept {
    assert(w != nullptr);
    assert(batch != nullptr);
    if (w == nullptr || batch == nullptr || w->failed) return false;
    // A REJECTED row group is a failed write, not a no-op: its rows never
    // land, so finishing the file would silently produce one missing them.
    // Latch `failed` on every rejection below (write_one_row_group's own
    // failure already did) so close cannot hand back a short file to a caller
    // that ignored this return value.
    if (batch->num_cols != w->opts.n_columns) { w->failed = true; return false; }
    const std::int64_t n_rows = batch->num_rows;
    if (n_rows < 0) { w->failed = true; return false; }

    const BoltColumn* cols = batch->columns[batch->read_epoch];
    // Reject a BYTE_ARRAY column in a layout this writer cannot read BEFORE
    // any bytes go to the sink. The encoders resolve Flat/View (StringView +
    // spill) and VarBinary (offsets + packed pool); anything else would be
    // reinterpreted as a StringView array -- a silent garbage read, which is
    // strictly worse than a refusal. Failing here also means the file never
    // gains a half-written row group. G2ICE-87.
    for (std::uint32_t c = 0; c < w->opts.n_columns; ++c) {
        const BoltType t = w->cols[c].type;
        if (t != BoltType::Utf8 && t != BoltType::Binary) continue;
        const ColumnFormat f = cols[c].format;
        if (f == ColumnFormat::VarBinary) {
            if (cols[c].dict_child == nullptr && n_rows > 0) {
                w->failed = true;
                return false;
            }
            continue;
        }
        if (f != ColumnFormat::Flat && f != ColumnFormat::View) {
            w->failed = true;
            return false;
        }
    }
    // G2FEAT-24: 0 keeps the legacy one-call-one-rowgroup contract; > 0
    // splits into consecutive row groups of at most that many rows.
    const std::int64_t cap =
        (w->opts.row_group_max_rows > 0u)
            ? static_cast<std::int64_t>(w->opts.row_group_max_rows)
            : (n_rows > 0 ? n_rows : 1);
    std::int64_t start = 0;
    do {
        const std::int64_t remain = n_rows - start;
        const std::int64_t rows = (remain < cap) ? remain : cap;
        if (!write_one_row_group(w, cols, start, rows)) {
            w->failed = true;
            return false;
        }
        start += rows;
    } while (start < n_rows);
    return true;
}

namespace {

// Footer + length + trailing magic. Shared by both close paths so a
// memory-written file cannot drift from a file-written one.
bool finish_footer(ParquetWriter* w) noexcept {
    assert(w != nullptr);
    assert(!w->failed);
    // The page index sits between the last row group and the footer, and
    // writing it fills in the ColumnChunk locators the footer then emits --
    // so it must run BEFORE write_file_metadata, not after.
    if (!write_page_index(w)) return false;
    std::vector<std::uint8_t> footer;
    write_file_metadata(&footer, w);
    if (footer.size() > UINT32_MAX) return false;
    const std::uint32_t flen = static_cast<std::uint32_t>(footer.size());
    if (!sink_write(w, footer.data(), footer.size())) return false;
    const std::uint8_t lb[4] = {
        static_cast<std::uint8_t>(flen & 0xFFu),
        static_cast<std::uint8_t>((flen >> 8) & 0xFFu),
        static_cast<std::uint8_t>((flen >> 16) & 0xFFu),
        static_cast<std::uint8_t>((flen >> 24) & 0xFFu),
    };
    if (!sink_write(w, lb, 4)) return false;
    static const char kMagic[4] = {'P', 'A', 'R', '1'};
    if (!sink_write(w, kMagic, 4)) return false;
    return sink_ok(w);
}

}  // namespace

bool parquet_write_close(ParquetWriter* w) noexcept {
    assert(w != nullptr);
    if (w == nullptr) return false;
    bool ok = !w->failed && sink_ok(w);
    if (ok) ok = finish_footer(w);
    if (ok) { w->fout.flush(); ok = w->fout.good(); }
    w->fout.close();
    ok = ok && !w->fout.fail();
    // A file WITHOUT a footer is not a parquet file, and leaving one on disk
    // is worse than leaving nothing: it has the right name and the right
    // extension, an Iceberg/Delta manifest can end up pointing at it, and the
    // only tool that says so is whatever tries to read it much later
    // ("Parquet magic bytes not found in footer"). Every failure exit above
    // leaves exactly that -- the leading "PAR1" plus however many pages the
    // row groups managed -- so the partial file is removed here. The caller
    // still sees false; this only makes the failure LOOK like a failure on
    // disk too. G2ICE-87.
    if (!ok && w->path[0] != '\0') {
        (void)std::remove(w->path);
    }
    delete w;
    return ok;
}

bool parquet_write_close_mem(ParquetWriter* w, Arena* arena,
                             const std::uint8_t** out,
                             std::uint64_t* out_len) noexcept {
    assert(w != nullptr);
    assert(arena != nullptr);
    assert(out != nullptr && out_len != nullptr);
    if (w == nullptr) return false;
    if (arena == nullptr || out == nullptr || out_len == nullptr) {
        delete w;
        return false;
    }
    // A writer opened on a PATH has already streamed its bytes to disk; there
    // is nothing in `mem` to hand back, and returning an empty buffer would
    // look like a valid zero-row file. Its partial, footerless file is
    // removed for the same reason parquet_write_close removes one.
    if (!w->to_mem) {
        w->fout.close();
        if (w->path[0] != '\0') (void)std::remove(w->path);
        delete w;
        return false;
    }
    bool ok = !w->failed && finish_footer(w);
    if (ok) {
        const std::uint64_t n = w->mem.size();
        std::uint8_t* dst = arena->allocate_array<std::uint8_t>(n);
        if (dst != nullptr) {
            std::memcpy(dst, w->mem.data(), n);
            *out     = dst;
            *out_len = n;
        } else {
            ok = false;
        }
    }
    delete w;
    return ok;
}

}  // namespace parquet
}  // namespace ingest
}  // namespace bolt
