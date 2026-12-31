#include "bolt/bolt_arrow_import.h"
#include "bolt/bolt_column.h"
#include <gtest/gtest.h>
#include <cstring>
#include <string>
#include <limits>
namespace {
namespace ar=bolt::arrow;
void release_schema(ArrowSchema* s) { s->release=nullptr; }
void release_array(ArrowArray* a) { a->release=nullptr; }
struct Fixture {
    ArrowSchema schema{},leaf{};ArrowSchema* schemas[1]{&leaf};
    ArrowArray array{},column{};ArrowArray* arrays[1]{&column};
    const void* root_buffers[1]{};const void* buffers[3]{};
    explicit Fixture(const char* format,const void* data,std::int64_t rows) {
        schema.format="+s";schema.n_children=1;schema.children=schemas;schema.release=release_schema;
        leaf.format=format;leaf.name="value";leaf.flags=2;leaf.release=release_schema;
        array.length=rows;array.n_buffers=1;array.buffers=root_buffers;array.n_children=1;array.children=arrays;array.release=release_array;
        column.length=rows;column.n_buffers=2;column.buffers=buffers;column.release=release_array;buffers[1]=data;
    }
};
template<class T> void integer(const char* code,bolt::BoltType type) {
    const T values[]{std::numeric_limits<T>::min(),std::numeric_limits<T>::max(),static_cast<T>(1)};
    Fixture fixture{code,values,3};bolt::Arena scratch,destination;ar::ImportState state{};
    ASSERT_EQ(ar::import_begin(&fixture.schema,{},&scratch,state),ar::ImportError::Ok);
    ASSERT_EQ(ar::import_append(state,&fixture.array),ar::ImportError::Ok);
    bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
    ASSERT_EQ(batch.col(0).type,type);EXPECT_EQ(std::memcmp(batch.col(0).data,values,sizeof(values)),0);
    EXPECT_NE(fixture.array.release,nullptr);EXPECT_NE(fixture.schema.release,nullptr); // generic API borrows
    EXPECT_EQ(ar::import_append(state,&fixture.array),ar::ImportError::Invalid);
}
TEST(ArrowImport, ExactIntegerWidthsAndUnsignedExtrema) {
    integer<std::int8_t>("c",bolt::BoltType::Int8);integer<std::int16_t>("s",bolt::BoltType::Int16);
    integer<std::int32_t>("i",bolt::BoltType::Int32);integer<std::int64_t>("l",bolt::BoltType::Int64);
    integer<std::uint8_t>("C",bolt::BoltType::UInt8);integer<std::uint16_t>("S",bolt::BoltType::UInt16);
    integer<std::uint32_t>("I",bolt::BoltType::UInt32);integer<std::uint64_t>("L",bolt::BoltType::UInt64);
}
TEST(ArrowImport, ParentChildOffsetsNullBitsAndCopiedMultibatchLifetime) {
    std::uint64_t values[]{0,1,2,UINT64_MAX,4,5,6,7,8,9};std::uint8_t valid[]{239,254};
    Fixture f{"L",values,6};f.array.offset=1;f.column.offset=2;f.column.length=8;
    f.column.null_count=-1;f.buffers[0]=valid;
    bolt::Arena scratch,destination;ar::ImportState state{};
    ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
    ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
    values[3]=123; // Native chunk must retain UINT64_MAX after producer mutation.
    f.array.offset=0;f.array.length=3;f.column.offset=0;f.column.length=3;f.column.null_count=0;f.buffers[0]=nullptr;
    ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
    bolt::BoltBatch out{};ASSERT_EQ(ar::import_finish(state,&destination,out),ar::ImportError::Ok);
    EXPECT_EQ(out.num_rows,9);const auto* got=static_cast<const std::uint64_t*>(out.col(0).data);
    EXPECT_EQ(got[0],UINT64_MAX);EXPECT_TRUE(out.col(0).is_null(1));EXPECT_TRUE(out.col(0).is_null(5));
    EXPECT_EQ(got[2],5u);EXPECT_EQ(got[6],0u);EXPECT_EQ(got[8],2u);EXPECT_FALSE(out.col(0).is_null(8));
}
TEST(ArrowImport, BinaryLargeOffsetsFlatUtf8AndEmptyTypedStream) {
    const std::uint8_t data[]{9,0,255,'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o'};
    std::int64_t offsets[]{0,1,3,18};Fixture f{"Z",nullptr,2};f.column.offset=1;
    f.column.n_buffers=3;f.buffers[1]=offsets;f.buffers[2]=data;
    for (const char* format:{"Z","U"}) {
        f.leaf.format=format;bolt::Arena scratch,destination;ar::ImportState state{};
        ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
        ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
        bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
        EXPECT_EQ(batch.col(0).format,format[0]=='U'?bolt::ColumnFormat::Flat:bolt::ColumnFormat::VarBinary);
        EXPECT_EQ(batch.col(0).stats.total_string_bytes,17u);
        const std::uint8_t* bytes=nullptr;std::int32_t n=0;batch.col(0).utf8_at(0,&bytes,&n);
        ASSERT_EQ(n,2);EXPECT_EQ(bytes[0],0);EXPECT_EQ(bytes[1],255);
        batch.col(0).utf8_at(1,&bytes,&n);ASSERT_EQ(n,15);EXPECT_EQ(std::memcmp(bytes,data+3,15),0);
    }
    for (const char* format:{"u","z","L","b"}) {
        f.leaf.format=format;bolt::Arena scratch,destination;ar::ImportState state{};
        ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
        bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
        EXPECT_EQ(batch.num_rows,0);EXPECT_EQ(batch.num_cols,1u);
    }
}
// polars and pyarrow's string_view: views over any number of data buffers.
struct View { std::int32_t length; char text[4]; std::int32_t buffer,offset; };
View short_view(const char* s) {
    View v{};v.length=static_cast<std::int32_t>(std::strlen(s));EXPECT_LE(v.length,12);
    std::memcpy(reinterpret_cast<char*>(&v)+4,s,static_cast<std::size_t>(v.length));return v;
}
struct Views {
    const std::string a="a value of more than twelve bytes",b="xx and this one in the second buffer";
    std::int64_t sizes[2]{static_cast<std::int64_t>(a.size()),static_cast<std::int64_t>(b.size())};
    View views[7]{short_view("skipped"),short_view(""),short_view("twelve bytes"),
        {static_cast<std::int32_t>(a.size()),{'a',' ','v','a'},0,0},{999,{},7,-5},{33,{'a','n','d',' '},1,3},short_view("last")};
    std::uint8_t valid[1]{0x6f};   // row 4 is null: what its view says is never read
    const void* buffers[5]{valid,views,a.data(),b.data(),sizes};
    Fixture f{"vu",nullptr,6};
    Views() { f.column.offset=1;f.column.length=6;f.column.null_count=1;f.column.n_buffers=5;f.column.buffers=buffers; }
    ar::ImportError run(bolt::Arena* scratch,bolt::Arena* to,bolt::BoltBatch& out) {
        ar::ImportState state{};
        const auto e=ar::import_begin(&f.schema,{},scratch,state);if (e!=ar::ImportError::Ok) return e;
        const auto d=ar::import_append(state,&f.array);if (d!=ar::ImportError::Ok) return d;
        return ar::import_finish(state,to,out);
    }
};
TEST(ArrowImport, ViewsInlineAndInSeveralBuffers) {
    for (const char* format:{"vz"}) {
        Views w;w.f.leaf.format=format;bolt::Arena scratch,destination;bolt::BoltBatch out{};
        ASSERT_EQ(w.run(&scratch,&destination,out),ar::ImportError::Ok);
        ASSERT_EQ(out.num_rows,6);
        EXPECT_EQ(out.col(0).type,format[1]=='u'?bolt::BoltType::Utf8:bolt::BoltType::Binary);
        const std::string want[6]{"","twelve bytes",w.a,"",w.b.substr(3),"last"};
        for (std::int64_t r=0;r<6;++r) {
            EXPECT_EQ(out.col(0).is_null(r),r==3);if (r==3) continue;
            const std::uint8_t* p=nullptr;std::int32_t n=0;out.col(0).utf8_at(r,&p,&n);
            EXPECT_EQ(std::string(reinterpret_cast<const char*>(p),static_cast<std::size_t>(n)),want[r]) << r;
        }
    }
}
TEST(ArrowImport, ViewsOutsideTheirBuffersAreRefused) {
    const auto refused=[](auto&& change) {
        Views w;change(w);bolt::Arena scratch,destination;bolt::BoltBatch out{};
        return w.run(&scratch,&destination,out)==ar::ImportError::Invalid;
    };
    EXPECT_FALSE(refused([](Views&) {}));
    EXPECT_TRUE(refused([](Views& w) { w.views[3].length+=1; }));     // one byte past its buffer
    EXPECT_TRUE(refused([](Views& w) { w.views[5].offset+=1; }));
    EXPECT_TRUE(refused([](Views& w) { w.views[3].offset=-1; }));
    EXPECT_TRUE(refused([](Views& w) { w.views[5].buffer=2; }));
    EXPECT_TRUE(refused([](Views& w) { w.views[5].buffer=-1; }));
    EXPECT_TRUE(refused([](Views& w) { w.views[1].length=-1; }));
    EXPECT_TRUE(refused([](Views& w) { w.buffers[3]=nullptr; }));
    EXPECT_TRUE(refused([](Views& w) { w.buffers[4]=nullptr; }));
    EXPECT_TRUE(refused([](Views& w) { w.f.column.n_buffers=2; }));
}
TEST(ArrowImport, BooleanFloatDecimalAndTemporalMetadata) {
    std::uint8_t bits[]{177,1};Fixture f{"b",bits,3};f.column.offset=4;
    bolt::Arena scratch,destination;ar::ImportState state{};
    ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
    ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
    bolt::BoltBatch out{};ASSERT_EQ(ar::import_finish(state,&destination,out),ar::ImportError::Ok);
    const std::uint8_t expected[]{1,1,0};EXPECT_EQ(std::memcmp(out.col(0).data,expected,3),0);EXPECT_EQ(out.col(0).type,bolt::BoltType::Bool);
    std::uint64_t decimal[]{UINT64_MAX,UINT64_MAX,123,0};
    for (const char* format:{"d:38,7","tss:","tsm:","tsu:","tsn:","tDs","tDm","tDu","tDn","tdD","tdm","f","g"}) {
        Fixture item{format,decimal,2};bolt::Arena a,b;ar::ImportState next{};
        ASSERT_EQ(ar::import_begin(&item.schema,{},&a,next),ar::ImportError::Ok);
        ASSERT_EQ(ar::import_append(next,&item.array),ar::ImportError::Ok);
        bolt::BoltBatch result{};ASSERT_EQ(ar::import_finish(next,&b,result),ar::ImportError::Ok);
        if (format[0]=='d') { EXPECT_EQ(next.fields[0].precision,38);EXPECT_EQ(result.col(0).decimal_scale,7);EXPECT_EQ(std::memcmp(result.col(0).data,decimal,32),0); }
        if (format[0]=='f' || format[0]=='g') EXPECT_EQ(std::memcmp(result.col(0).data,decimal,format[0]=='f'?8:16),0);
        if (format[0]=='t' && (format[1]=='s' || format[1]=='D')) {
            const auto unit=format[2]=='s'?1:format[2]=='m'?2:format[2]=='u'?3:4;
            EXPECT_EQ(next.fields[0].unit,unit);EXPECT_EQ(next.fields[0].temporal_kind,format[1]=='s'?1:2);
            if (unit!=3) EXPECT_EQ(result.col(0).type,bolt::BoltType::Int64);
        }
    }
}
TEST(ArrowImport, UnsupportedAndMalformedShapesPreserveOutput) {
    std::int64_t value=1;Fixture f{"l",&value,1};
    for (const char* format:{"+l","tsx:UTC","d:0,0","d:39,0","d:3,-1","d:3,4","d:3,1,256","v","vx","w:0","w:","w:4x"}) {
        f.leaf.format=format;bolt::Arena scratch;ar::ImportState state{};
        EXPECT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Unsupported);
    }
    f.leaf.format="l";f.leaf.dictionary=&f.leaf;bolt::Arena scratch,destination;ar::ImportState state{};
    EXPECT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Unsupported);f.leaf.dictionary=nullptr;
    ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
    f.column.offset=INT64_MAX;EXPECT_EQ(ar::import_append(state,&f.array),ar::ImportError::Invalid);
    bolt::BoltBatch out{};out.num_rows=99;EXPECT_EQ(ar::import_finish(state,&destination,out),ar::ImportError::Invalid);EXPECT_EQ(out.num_rows,99);
}
TEST(ArrowImport, BoundsAndCombinedAllocationBudget) {
    std::uint64_t values[]{1,2};Fixture f{"L",values,2};ar::ImportLimits limits{};limits.max_rows=1;
    bolt::Arena scratch;ar::ImportState state{};
    ASSERT_EQ(ar::import_begin(&f.schema,limits,&scratch,state),ar::ImportError::Ok);
    EXPECT_EQ(ar::import_append(state,&f.array),ar::ImportError::Limit);
    limits={};limits.max_bytes=1;EXPECT_EQ(ar::import_begin(&f.schema,limits,&scratch,state),ar::ImportError::Limit);
    limits={};limits.max_batches=1;ASSERT_EQ(ar::import_begin(&f.schema,limits,&scratch,state),ar::ImportError::Ok);
    ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);EXPECT_EQ(ar::import_append(state,&f.array),ar::ImportError::Limit);
    limits={};ASSERT_EQ(ar::import_begin(&f.schema,limits,&scratch,state),ar::ImportError::Ok);
    f.buffers[1]=reinterpret_cast<void*>(UINTPTR_MAX-3);
    EXPECT_EQ(ar::import_append(state,&f.array),ar::ImportError::Invalid);
    f.buffers[1]=values;f.column.dictionary=&f.column;
    ASSERT_EQ(ar::import_begin(&f.schema,limits,&scratch,state),ar::ImportError::Ok);
    EXPECT_EQ(ar::import_append(state,&f.array),ar::ImportError::Unsupported);
    const std::int32_t descending[]{2,1};Fixture binary{"z",nullptr,1};
    binary.column.n_buffers=3;binary.buffers[1]=descending;binary.buffers[2]=values;
    ASSERT_EQ(ar::import_begin(&binary.schema,limits,&scratch,state),ar::ImportError::Ok);
    EXPECT_EQ(ar::import_append(state,&binary.array),ar::ImportError::Invalid);
}
TEST(ArrowImport, RootMetadataRefusesAndZeroBatchFinalBuffersAreBudgeted) {
    Fixture f{"u",nullptr,0};f.schema.metadata="unsupported";
    bolt::Arena scratch;ar::ImportState state{};
    EXPECT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Unsupported);
    f.schema.metadata=nullptr;
    ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
    const auto bound=state.charged_bytes;
    ar::ImportLimits limits{};limits.max_bytes=bound-1;bolt::Arena small;
    EXPECT_EQ(ar::import_begin(&f.schema,limits,&small,state),ar::ImportError::Limit);
    limits.max_bytes=bound;bolt::Arena exact,destination;
    ASSERT_EQ(ar::import_begin(&f.schema,limits,&exact,state),ar::ImportError::Ok);
    bolt::BoltBatch out{};ASSERT_EQ(ar::import_finish(state,&destination,out),ar::ImportError::Ok);
    EXPECT_EQ(out.num_rows,0);EXPECT_LE(exact.total_allocated()+destination.total_allocated(),bound);
}
TEST(ArrowImport, UnsupportedArenaAlignmentRefusesBeforeBudgetedAllocations) {
    const std::int64_t value=42;Fixture f{"l",&value,1};
    bolt::ArenaConfig config{};config.alignment=128;
    bolt::Arena wide{config},scratch;ar::ImportState state{};
    EXPECT_EQ(ar::import_begin(&f.schema,{},&wide,state),ar::ImportError::Unsupported);
    EXPECT_EQ(wide.total_allocated(),0u);EXPECT_EQ(state.fields,nullptr);
    ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
    ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
    bolt::BoltBatch out{};out.num_rows=777;
    EXPECT_EQ(ar::import_finish(state,&wide,out),ar::ImportError::Unsupported);
    EXPECT_EQ(out.num_rows,777);EXPECT_EQ(wide.total_allocated(),0u);
    EXPECT_FALSE(state.finished);
}
} // namespace

// G2CHK-966: fixed_size_binary imports as Binary values of its width, nulls
// kept; the arrow.uuid extension over w:16 as canonical UUID text.
TEST(ArrowImport, FixedSizeBinaryAndUuidExtension) {
    const std::uint8_t data[]{0,1,2,3, 9,9,9,9, 0xff,0xfe,0xfd,0xfc};std::uint8_t valid[]{0b101};
    Fixture f{"w:4",data,3};f.buffers[0]=valid;f.column.null_count=1;
    {
        bolt::Arena scratch,destination;ar::ImportState state{};
        ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
        ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
        bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
        ASSERT_EQ(batch.col(0).type,bolt::BoltType::Binary);EXPECT_TRUE(batch.col(0).is_null(1));
        const std::uint8_t* bytes=nullptr;std::int32_t n=0;
        batch.col(0).utf8_at(0,&bytes,&n);ASSERT_EQ(n,4);EXPECT_EQ(std::memcmp(bytes,data,4),0);
        batch.col(0).utf8_at(2,&bytes,&n);ASSERT_EQ(n,4);EXPECT_EQ(std::memcmp(bytes,data+8,4),0);
    }
    const std::uint8_t id[16]{0x12,0x34,0x56,0x78,0x9a,0xbc,0xde,0xf0,0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef};
    char meta[4+4+20+4+10];std::int32_t v=1;std::memcpy(meta,&v,4);v=20;std::memcpy(meta+4,&v,4);
    std::memcpy(meta+8,"ARROW:extension:name",20);v=10;std::memcpy(meta+28,&v,4);std::memcpy(meta+32,"arrow.uuid",10);
    Fixture u{"w:16",id,1};u.leaf.metadata=meta;
    {
        bolt::Arena scratch,destination;ar::ImportState state{};
        ASSERT_EQ(ar::import_begin(&u.schema,{},&scratch,state),ar::ImportError::Ok);
        ASSERT_EQ(ar::import_append(state,&u.array),ar::ImportError::Ok);
        bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
        ASSERT_EQ(batch.col(0).type,bolt::BoltType::Utf8);
        const std::uint8_t* bytes=nullptr;std::int32_t n=0;batch.col(0).utf8_at(0,&bytes,&n);
        ASSERT_EQ(n,36);EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes),36),"12345678-9abc-def0-0123-456789abcdef");
    }
    std::memcpy(meta+32,"arrow.json",10);   // any other extension stays refused
    bolt::Arena scratch;ar::ImportState state{};
    EXPECT_EQ(ar::import_begin(&u.schema,{},&scratch,state),ar::ImportError::Unsupported);
}

// G2CHK-974: a zoned Arrow timestamp ("tsu:UTC", "tsn:Europe/Paris") imports
// on the same lane as the naive one -- the values are UTC instants.
TEST(ArrowImport, ZonedTimestampsImportAsTheirInstants) {
    const std::int64_t micros[]{1373892000123456, -5};
    for (const char* format:{"tsu:UTC","tsu:Europe/Paris"}) {
        Fixture f{format,micros,2};bolt::Arena scratch,destination;ar::ImportState state{};
        ASSERT_EQ(ar::import_begin(&f.schema,{},&scratch,state),ar::ImportError::Ok);
        ASSERT_EQ(ar::import_append(state,&f.array),ar::ImportError::Ok);
        bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
        ASSERT_EQ(batch.col(0).type,bolt::BoltType::Timestamp);
        EXPECT_EQ(std::memcmp(batch.col(0).data,micros,sizeof(micros)),0);
    }
    const std::int64_t nanos[]{1373892000123456789};
    Fixture n{"tsn:UTC",nanos,1};bolt::Arena scratch,destination;ar::ImportState state{};
    ASSERT_EQ(ar::import_begin(&n.schema,{},&scratch,state),ar::ImportError::Ok);
    ASSERT_EQ(ar::import_append(state,&n.array),ar::ImportError::Ok);
    bolt::BoltBatch batch{};ASSERT_EQ(ar::import_finish(state,&destination,batch),ar::ImportError::Ok);
    EXPECT_EQ(batch.col(0).type,bolt::BoltType::Int64);
    EXPECT_EQ(static_cast<const std::int64_t*>(batch.col(0).data)[0],nanos[0]);
}
