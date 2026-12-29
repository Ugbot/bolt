#pragma once
// Owned Arrow IPC reader, format pin apache-arrow-21.0.0. No Arrow or
// FlatBuffers runtime dependency. A bounded subset: flat types plus
// List / Struct / Map.
#include <cstddef>
#include <cstdint>
#include "bolt/bolt_types.h"
#include "bolt/io/bolt_file_io.h"
namespace bolt { struct BoltBatch; }
namespace bolt::nested_row { struct NamedType; }
namespace bolt::ingest {
struct IpcReadString { const char* data = nullptr; std::uint32_t size = 0; };
struct IpcReadKeyValue { IpcReadString key, value; };
// Exact Arrow logical metadata accompanies the physical Bolt column. In
// particular Time/Timestamp/Duration use raw Int32/Int64 lanes, never an
// implicit conversion to Bolt's microsecond Timestamp/Duration convention.
struct IpcReadField {
    IpcReadString name, timezone;
    const IpcReadKeyValue* metadata = nullptr;
    std::uint32_t metadata_count = 0;
    // List (12) / Struct_ (13) / FixedSizeList (16, byte_width = list size) /
    // Map (17) / LargeList (21): children are
    // schema.fields[first_child .. first_child + child_count), slots past
    // field_count in the same array. A Map's child is its non-null
    // entries struct of {key (non-null), value}.
    std::uint32_t first_child = 0, child_count = 0;
    std::int32_t precision = 0, scale = 0, byte_width = 0;
    std::int16_t unit = 0; // Arrow DateUnit / TimeUnit according to arrow_type
    std::uint8_t arrow_type = 0;
    BoltType physical_type = BoltType::NA;
    bool nullable = false;
};
struct IpcReadSchema {
    const IpcReadField* fields = nullptr;
    std::uint32_t field_count = 0;
    const IpcReadKeyValue* metadata = nullptr;
    std::uint32_t metadata_count = 0;
    const IpcReadKeyValue* file_metadata = nullptr;
    std::uint32_t file_metadata_count = 0;
};
struct IpcReadLimits {
    std::uint32_t max_fields = 256;
    std::uint32_t max_key_values = 1024;
    std::uint32_t max_metadata_bytes = 1024 * 1024;
    std::uint32_t max_batch_rows = 65536;
    std::uint32_t max_file_batches = 1048576;
    std::uint64_t max_body_bytes = 64ull * 1024 * 1024;
    std::uint64_t output_bytes = 64ull * 1024 * 1024;
};
enum class IpcReadStatus : std::uint8_t {
    Ok, End, InvalidArgument, WorkspaceSmall, Truncated, BadInput,
    Unsupported, Limit, IoError, Closed
};
// Zero initialize; lexical ownership, not copyable ownership. Do not copy an
// open reader. No concurrent calls. Borrowed input must remain immutable and
// alive until close; mapped files must not be concurrently changed/truncated.
struct ArrowIpcReader {
    void* state = nullptr;
    io::MappedFile mapping{};
    bool owns_mapping = false;
};
inline constexpr std::size_t kIpcReaderAlignment = 64;
// Checked exact workspace bound, including reusable output and descriptors.
// A zero limit is allowed for row/field/key-value/file-batch counts.
IpcReadStatus arrow_ipc_reader_workspace_size(const IpcReadLimits&, std::uint64_t& bytes) noexcept;
// Startup only. Refusal preserves reader; workspace may be scratch-written
// after alias/size admission. The input/workspace/limits/reader objects must be disjoint.
IpcReadStatus arrow_ipc_reader_open(const void* input, std::uint64_t input_bytes,
    const IpcReadLimits&, void* workspace, std::uint64_t workspace_bytes,
    ArrowIpcReader&) noexcept;
IpcReadStatus arrow_ipc_reader_open_file(const char* path, const IpcReadLimits&,
    void* workspace, std::uint64_t workspace_bytes, ArrowIpcReader&) noexcept;
// The named nested type of top-level field `field` (a List / Struct / Map),
// the tree a batch column of that field has (bolt::nested_row encode/decode
// take it). InvalidArgument for a flat field; Unsupported past the
// nested_row node/name bounds. `max_fields` counts nested children too.
IpcReadStatus arrow_ipc_field_named_type(const IpcReadSchema&, std::uint32_t field,
                                         nested_row::NamedType& out) noexcept;
// Returned schema borrows input+workspace; valid until close. Exact signed
// decimal scale is retained, but this subset admits Decimal128 only with
// precision 1..38 and scale 0..38; other widths/scales return Unsupported.
IpcReadStatus arrow_ipc_reader_schema(const ArrowIpcReader&, IpcReadSchema& out) noexcept;
// No allocation, I/O or arena growth. Entire next batch validates before any
// previous payload is overwritten. On failure/End: out, prior batch payload,
// and batch cursor unchanged. On Ok: out is reader-owned, read-only, valid
// until next successful next or close. It may be copied before then.
// End accepts optional EOS or clean span exhaustion. Extra bytes after EOS
// are BadInput. Dictionary/compressed/view/large-binary arrays, lists whose
// offsets do not start at 0 and big-endian bodies are explicitly
// Unsupported. List / LargeList / FixedSizeList / Struct / Map columns are
// published as ColumnFormat::Nested trees (every list kind as a List with
// int32 element offsets; a LargeList past INT32_MAX elements is a Limit).
// V4/V5 metadata admitted.
IpcReadStatus arrow_ipc_reader_next(ArrowIpcReader&, const BoltBatch*& out) noexcept;
// Every batch that is left, as one batch with contiguous columns. _rest_bytes validates them all and gives the exact
// output size (End: none left; max_batch_rows applies to each batch, output_bytes not at all, so a reader opened with
// output_bytes = 0 can do this for any input; Limit past 4 GiB of text or INT32_MAX binary bytes / list elements in one
// column). _read_rest, next on the same reader, decodes them into `output` (64-byte aligned, the caller's, kept as long
// as the batch) and leaves the reader at its end. The batch's descriptors live in the reader's workspace.
IpcReadStatus arrow_ipc_reader_rest_bytes(ArrowIpcReader&, std::uint64_t& bytes) noexcept;
IpcReadStatus arrow_ipc_reader_read_rest(ArrowIpcReader&, void* output, std::uint64_t output_bytes,
                                         const BoltBatch*& out) noexcept;
void arrow_ipc_reader_close(ArrowIpcReader&) noexcept;
} // namespace bolt::ingest
