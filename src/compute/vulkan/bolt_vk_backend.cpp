// bolt_vk_backend.cpp — the Vulkan backend of the bolt::compute device
// layer (MAXX-106 layer, MAXX-109 NN ops). See
// bolt/compute/vulkan_backend.h for the design; this file reuses
// bolt::vulkan::Context (bolt_vulkan.h) for the instance, device, queue and
// buffer allocations, and owns everything else it creates.

#include "bolt/compute/vulkan_backend.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <new>

#include <vulkan/vulkan.h>

#include "bolt/bolt_port.h"
#include "bolt/bolt_vulkan.h"
#include "bolt/compute/nn_ops.h"
#include "bolt/vulkan_shaders/device_basic.h"
#include "bolt/vulkan_shaders/nn_attention.h"
#include "bolt/vulkan_shaders/nn_conv.h"
#include "bolt/vulkan_shaders/nn_conv_pack.h"
#include "bolt/vulkan_shaders/nn_copy.h"
#include "bolt/vulkan_shaders/nn_gemm.h"
#include "bolt/vulkan_shaders/nn_glu.h"
#include "bolt/vulkan_shaders/nn_layer_norm.h"
#include "bolt/vulkan_shaders/nn_norm_apply.h"
#include "bolt/vulkan_shaders/nn_norm_part.h"
#include "bolt/vulkan_shaders/nn_norm_stats.h"
#include "bolt/vulkan_shaders/nn_permute.h"
#include "bolt/vulkan_shaders/nn_rows.h"
#include "bolt/vulkan_shaders/nn_softmax.h"
#include "bolt/vulkan_shaders/nn_unary.h"

#include "../device/gpu_nn_plan.h"

namespace bolt {
namespace compute {

namespace {

// Kernel ids; the pipeline cache is indexed by these.
enum VkKernel : uint32_t {
    kVkBasic = 0,  // device_basic.comp: fill / axpy / add / mul
    kVkNn = 1,     // + GpuNnKernel: shaders/nn/
    kVkKernelCount = kVkNn + kGpuNnKernelCount,
};
static_assert(kVkKernelCount <= kDeviceMaxKernels, "Vulkan kernel table");

// Every device-layer kernel shares one descriptor set layout: one storage
// buffer per op buffer argument, and one push-constant range.
constexpr uint32_t kVkBindings = kDeviceMaxOpBufs;

// Mirrors the push-constant block of device_basic.comp. Offsets are in
// elements from the start of each binding (bind_range), not of the buffer.
struct BasicParams {
    uint32_t op;
    uint32_t n;
    uint32_t off0;
    uint32_t off1;
    uint32_t off2;
    float a;
};
static_assert(sizeof(BasicParams) <= kDeviceMaxParamBytes, "push constants");

// Push constants of every NN kernel: each argument's first element inside its
// binding, then the plan's parameter block.
struct NnPush {
    uint32_t off[kVkBindings];
    uint32_t params[kGpuParamWords];
};
static_assert(sizeof(NnPush) <= kDeviceMaxParamBytes, "push constants");

struct SpirvWords {
    const uint32_t* words;
    size_t bytes;
};
// In GpuNnKernel order.
constexpr SpirvWords kNnShaders[kGpuNnKernelCount] = {
    {vulkan::shaders::knn_gemm_spv, vulkan::shaders::knn_gemm_spv_size},
    {vulkan::shaders::knn_conv_pack_spv, vulkan::shaders::knn_conv_pack_spv_size},
    {vulkan::shaders::knn_conv_spv, vulkan::shaders::knn_conv_spv_size},
    {vulkan::shaders::knn_norm_part_spv, vulkan::shaders::knn_norm_part_spv_size},
    {vulkan::shaders::knn_norm_stats_spv, vulkan::shaders::knn_norm_stats_spv_size},
    {vulkan::shaders::knn_norm_apply_spv, vulkan::shaders::knn_norm_apply_spv_size},
    {vulkan::shaders::knn_layer_norm_spv, vulkan::shaders::knn_layer_norm_spv_size},
    {vulkan::shaders::knn_unary_spv, vulkan::shaders::knn_unary_spv_size},
    {vulkan::shaders::knn_glu_spv, vulkan::shaders::knn_glu_spv_size},
    {vulkan::shaders::knn_rows_spv, vulkan::shaders::knn_rows_spv_size},
    {vulkan::shaders::knn_softmax_spv, vulkan::shaders::knn_softmax_spv_size},
    {vulkan::shaders::knn_attention_spv, vulkan::shaders::knn_attention_spv_size},
    {vulkan::shaders::knn_copy_spv, vulkan::shaders::knn_copy_spv_size},
    {vulkan::shaders::knn_permute_spv, vulkan::shaders::knn_permute_spv_size},
};

struct VkStream {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool in_flight = false;
};

struct VkImpl {
    vulkan::Context vk;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkShaderModule modules[kDeviceMaxKernels] = {};
    VkPipeline pipelines[kDeviceMaxKernels] = {};
    uint32_t group_threads = 0;
    vulkan::BufferHandle nn_stats;  // GroupNorm working buffer, kGpuNormStatsFloats
    vulkan::BufferHandle staging;
    uint8_t* staging_map = nullptr;
    VkCommandPool xfer_pool = VK_NULL_HANDLE;
    VkCommandBuffer xfer_cb = VK_NULL_HANDLE;
    VkFence xfer_fence = VK_NULL_HANDLE;
    // A staging copy whose wait timed out: xfer_cb, xfer_fence and the
    // staging buffer are still the device's until the fence signals.
    bool xfer_in_flight = false;
    // Streams destroyed while the device still ran them. Nothing says which
    // buffers they read, so a buffer freed from then on is kept as well, until
    // close, which waits for the device. More than fit are leaked.
    VkStream left[kDeviceMaxLeftStreams];
    vulkan::BufferHandle kept[kDeviceMaxKeptBufs];
    uint32_t left_count = 0, kept_count = 0;
    // Storage-buffer binding: descriptor offsets are multiples of this
    // (minStorageBufferOffsetAlignment, at least 4), and one binding covers
    // at most max_range bytes (maxStorageBufferRange).
    uint64_t bind_align = 4;
    uint64_t max_range = 0;
};

VkImpl* impl_of(DeviceCtx* ctx) noexcept {
    assert(ctx != nullptr && ctx->impl != nullptr);
    return static_cast<VkImpl*>(ctx->impl);
}

DevStatus vk_fail(DeviceCtx* ctx, const char* what, VkResult r) noexcept {
    const DevStatus st = r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY
                             ? DevStatus::OutOfMemory
                             : (r == VK_TIMEOUT ? DevStatus::Timeout : DevStatus::BackendError);
    return device_fail(ctx, st, "vulkan: %s failed (VkResult %d)", what, static_cast<int>(r));
}

// ---- open: layouts, pipelines, staging --------------------------------------

DevStatus create_layouts(DeviceCtx* ctx, VkImpl* impl) noexcept {
    VkDescriptorSetLayoutBinding bindings[kVkBindings] = {};
    for (uint32_t b = 0; b < kVkBindings; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = kVkBindings;
    dsl.pBindings = bindings;
    VkResult r = vkCreateDescriptorSetLayout(impl->device, &dsl, nullptr, &impl->set_layout);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateDescriptorSetLayout", r);

    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = kDeviceMaxParamBytes;
    VkPipelineLayoutCreateInfo pl{};
    pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &impl->set_layout;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    r = vkCreatePipelineLayout(impl->device, &pl, nullptr, &impl->pipe_layout);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreatePipelineLayout", r);
    return DevStatus::Ok;
}

DevStatus create_pipeline(DeviceCtx* ctx, VkImpl* impl, uint32_t kernel, const uint32_t* words,
                          size_t bytes) noexcept {
    assert(kernel < kVkKernelCount && words != nullptr);
    VkShaderModuleCreateInfo sm{};
    sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm.codeSize = bytes;
    sm.pCode = words;
    VkResult r = vkCreateShaderModule(impl->device, &sm, nullptr, &impl->modules[kernel]);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateShaderModule", r);

    VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
    VkSpecializationInfo spec{1, &entry, sizeof(uint32_t), &impl->group_threads};
    VkComputePipelineCreateInfo cp{};
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = impl->modules[kernel];
    cp.stage.pName = "main";
    cp.stage.pSpecializationInfo = &spec;
    cp.layout = impl->pipe_layout;
    r = vkCreateComputePipelines(impl->device, VK_NULL_HANDLE, 1, &cp, nullptr, &impl->pipelines[kernel]);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateComputePipelines", r);
    return DevStatus::Ok;
}

DevStatus create_transfer(DeviceCtx* ctx, VkImpl* impl) noexcept {
    if (!impl->vk.allocate_buffer(kDeviceStagingBytes, true, &impl->staging) || !impl->staging.host_visible) {
        return device_fail(ctx, DevStatus::OutOfMemory, "vulkan: no host-visible staging buffer");
    }
    impl->staging_map = static_cast<uint8_t*>(impl->vk.map_buffer(impl->staging));
    if (impl->staging_map == nullptr) return device_fail(ctx, DevStatus::BackendError, "vulkan: map staging");
    VkCommandPoolCreateInfo cp{};
    cp.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = impl->vk.queue_family_index();
    VkResult r = vkCreateCommandPool(impl->device, &cp, nullptr, &impl->xfer_pool);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateCommandPool", r);
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = impl->xfer_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    r = vkAllocateCommandBuffers(impl->device, &ai, &impl->xfer_cb);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkAllocateCommandBuffers", r);
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    r = vkCreateFence(impl->device, &fi, nullptr, &impl->xfer_fence);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateFence", r);
    return DevStatus::Ok;
}

// ---- synchronisation helpers -------------------------------------------------

void memory_barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                    VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) noexcept {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// Waits for the staging copy in flight, if any. On Timeout the copy stays
// in flight and nothing may touch xfer_cb, xfer_fence or the staging
// buffer; the next staging call waits again (device.h, "Timeouts").
DevStatus drain_staging(DeviceCtx* ctx, VkImpl* impl) noexcept {
    if (!impl->xfer_in_flight) return DevStatus::Ok;
    VkResult r = vkWaitForFences(impl->device, 1, &impl->xfer_fence, VK_TRUE, ctx->wait_timeout_ns);
    if (r == VK_ERROR_DEVICE_LOST) impl->xfer_in_flight = false;  // the device dropped it
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkWaitForFences (staging)", r);
    impl->xfer_in_flight = false;
    r = vkResetFences(impl->device, 1, &impl->xfer_fence);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkResetFences", r);
    assert(!impl->xfer_in_flight);
    return DevStatus::Ok;
}

DevStatus submit_staging(DeviceCtx* ctx, VkImpl* impl) noexcept {
    assert(!impl->xfer_in_flight);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &impl->xfer_cb;
    const VkResult r = vkQueueSubmit(impl->queue, 1, &si, impl->xfer_fence);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkQueueSubmit", r);
    impl->xfer_in_flight = true;
    return drain_staging(ctx, impl);
}

// One staging copy (either direction), recorded, submitted and waited on.
DevStatus staging_copy(DeviceCtx* ctx, VkBuffer src, uint64_t src_off, VkBuffer dst, uint64_t dst_off,
                       uint64_t bytes, bool to_host) noexcept {
    VkImpl* impl = impl_of(ctx);
    const DevStatus drained = drain_staging(ctx, impl);
    if (drained != DevStatus::Ok) return drained;
    VkCommandBuffer cb = impl->xfer_cb;
    VkResult r = vkResetCommandBuffer(cb, 0);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkResetCommandBuffer", r);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(cb, &bi);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkBeginCommandBuffer", r);
    // Earlier compute writes (a finished stream) must land before the copy reads.
    memory_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy region{src_off, dst_off, bytes};
    vkCmdCopyBuffer(cb, src, dst, 1, &region);
    if (to_host) {
        memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }
    r = vkEndCommandBuffer(cb);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkEndCommandBuffer", r);
    return submit_staging(ctx, impl);
}

// ---- buffers ---------------------------------------------------------------

vulkan::BufferHandle handle_of(const Buf* buf) noexcept {
    vulkan::BufferHandle h;
    h.buffer = buf->handle;
    h.memory = buf->aux;
    h.size_bytes = buf->bytes;
    h.host_visible = buf->host != nullptr;
    return h;
}

DevStatus vk_buf_alloc(DeviceCtx* ctx, uint64_t bytes, BufMode mode, Buf* out) noexcept {
    VkImpl* impl = impl_of(ctx);
    vulkan::BufferHandle h;
    // Whole words, so that a binding of F16 elements can end on one.
    if (!impl->vk.allocate_buffer((bytes + 3u) / 4u * 4u, mode == BufMode::Shared, &h)) {
        return device_fail(ctx, DevStatus::OutOfMemory, "vulkan buf_alloc: %llu bytes",
                           static_cast<unsigned long long>(bytes));
    }
    void* host = nullptr;
    if (mode == BufMode::Shared) {
        host = h.host_visible ? impl->vk.map_buffer(h) : nullptr;
        if (host == nullptr) {
            impl->vk.free_buffer(&h);
            return device_fail(ctx, DevStatus::Unsupported, "vulkan buf_alloc: no host-visible memory");
        }
    }
    out->device = Device::Vulkan;
    out->mode = mode;
    out->flags = kBufOwned;
    out->host = host;
    out->handle = h.buffer;
    out->aux = h.memory;
    out->bytes = bytes;
    return DevStatus::Ok;
}

void vk_buf_free(DeviceCtx* ctx, Buf* buf) noexcept {
    assert(buf != nullptr && buf->handle != nullptr);
    VkImpl* impl = impl_of(ctx);
    vulkan::BufferHandle h = handle_of(buf);
    if (impl->left_count != 0) {
        if (impl->kept_count < kDeviceMaxKeptBufs) impl->kept[impl->kept_count++] = h;
        return;
    }
    impl->vk.free_buffer(&h);  // vkFreeMemory also unmaps
}

DevStatus vk_buf_write(DeviceCtx* ctx, const Buf* dst, uint64_t offset, const void* src,
                       uint64_t bytes) noexcept {
    if (dst->host != nullptr) {
        std::memcpy(static_cast<uint8_t*>(dst->host) + offset, src, static_cast<size_t>(bytes));
        return DevStatus::Ok;
    }
    VkImpl* impl = impl_of(ctx);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t chunk = bytes - done < kDeviceStagingBytes ? bytes - done : kDeviceStagingBytes;
        // A timed-out copy may still be reading the staging buffer.
        const DevStatus drained = drain_staging(ctx, impl);
        if (drained != DevStatus::Ok) return drained;
        std::memcpy(impl->staging_map, static_cast<const uint8_t*>(src) + done, static_cast<size_t>(chunk));
        const DevStatus st = staging_copy(ctx, static_cast<VkBuffer>(impl->staging.buffer), 0,
                                          static_cast<VkBuffer>(dst->handle), offset + done, chunk, false);
        if (st != DevStatus::Ok) return st;
        done += chunk;
    }
    return DevStatus::Ok;
}

DevStatus vk_buf_read(DeviceCtx* ctx, const Buf* src, uint64_t offset, void* dst,
                      uint64_t bytes) noexcept {
    if (src->host != nullptr) {
        std::memcpy(dst, static_cast<const uint8_t*>(src->host) + offset, static_cast<size_t>(bytes));
        return DevStatus::Ok;
    }
    VkImpl* impl = impl_of(ctx);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t chunk = bytes - done < kDeviceStagingBytes ? bytes - done : kDeviceStagingBytes;
        const DevStatus st = staging_copy(ctx, static_cast<VkBuffer>(src->handle), offset + done,
                                          static_cast<VkBuffer>(impl->staging.buffer), 0, chunk, true);
        if (st != DevStatus::Ok) return st;
        std::memcpy(static_cast<uint8_t*>(dst) + done, impl->staging_map, static_cast<size_t>(chunk));
        done += chunk;
    }
    return DevStatus::Ok;
}

// ---- encoding ----------------------------------------------------------------

// The sub-range of one argument that an op binds: from its first
// element, aligned down to bind_align, to one past its last element, in whole words. The
// shader indexes from `base`, so its element offset is `elem`. Never
// VK_WHOLE_SIZE: a buffer larger than maxStorageBufferRange stays usable as
// long as each op's range fits, which the recorder checked against
// caps.max_binding_bytes (ops.cpp).
struct BindRange {
    uint64_t base = 0;   // bytes
    uint64_t range = 0;  // bytes
    uint32_t elem = 0;   // element offset inside the binding, in the argument's dtype
};

BindRange bind_range(const VkImpl* impl, const OpRecord* op, uint32_t arg) noexcept {
    const BufArg& a = op->bufs[arg];
    const uint64_t esize = a.dtype == DType::F16 ? 2u : 4u;
    const uint64_t first = a.offset * esize;
    const uint64_t elems = a.elems != 0u ? a.elems : op->n;
    const uint64_t end = (first + elems * esize + 3u) / 4u * 4u;
    BindRange br;
    br.base = first - first % impl->bind_align;
    br.range = end - br.base;
    br.elem = static_cast<uint32_t>((first - br.base) / esize);
    assert(end <= (a.buf->bytes + 3u) / 4u * 4u);
    assert(br.range <= impl->max_range);
    return br;
}

DevStatus bind_buffers(DeviceCtx* ctx, VkImpl* impl, VkStream* vs, const OpRecord* op,
                       VkDescriptorSet* out) noexcept {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = vs->dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &impl->set_layout;
    const VkResult r = vkAllocateDescriptorSets(impl->device, &ai, out);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkAllocateDescriptorSets", r);
    // Bindings without an argument get the NN statistics buffer, which the
    // GroupNorm passes use: every binding stays valid.
    VkDescriptorBufferInfo infos[kVkBindings] = {};
    VkWriteDescriptorSet writes[kVkBindings] = {};
    for (uint32_t b = 0; b < kVkBindings; ++b) {
        if (b < op->nbufs && op->bufs[b].buf != nullptr) {
            const BindRange br = bind_range(impl, op, b);
            infos[b] = {static_cast<VkBuffer>(op->bufs[b].buf->handle), br.base, br.range};
        } else {
            infos[b] = {static_cast<VkBuffer>(impl->nn_stats.buffer), 0, kGpuNormStatsFloats * sizeof(float)};
        }
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = *out;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo = &infos[b];
    }
    vkUpdateDescriptorSets(impl->device, kVkBindings, writes, 0, nullptr);
    return DevStatus::Ok;
}

// `encoder` is the VkStream being recorded.
DevStatus vk_encode_basic(DeviceCtx* ctx, void* encoder, const OpRecord* op) noexcept {
    assert(encoder != nullptr && op != nullptr && op->nbufs >= 1);
    VkImpl* impl = impl_of(ctx);
    VkStream* vs = static_cast<VkStream*>(encoder);
    VkDescriptorSet set = VK_NULL_HANDLE;
    const DevStatus st = bind_buffers(ctx, impl, vs, op, &set);
    if (st != DevStatus::Ok) return st;
    BasicParams p{};
    p.op = static_cast<uint32_t>(op->kind);
    p.n = static_cast<uint32_t>(op->n);
    p.off0 = bind_range(impl, op, 0).elem;
    p.off1 = op->nbufs > 1 ? bind_range(impl, op, 1).elem : 0u;
    p.off2 = op->nbufs > 2 ? bind_range(impl, op, 2).elem : 0u;
    p.a = op->f[0];
    vkCmdBindPipeline(vs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, impl->pipelines[kVkBasic]);
    vkCmdBindDescriptorSets(vs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, impl->pipe_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(vs->cb, impl->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
    uint64_t groups = (op->n + impl->group_threads - 1) / impl->group_threads;
    if (groups > kDeviceMaxGroupsX) groups = kDeviceMaxGroupsX;
    vkCmdDispatch(vs->cb, static_cast<uint32_t>(groups), 1, 1);
    // The next op sees this one's writes.
    memory_barrier(vs->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    return DevStatus::Ok;
}

struct NnEncoding {
    VkImpl* impl;
    VkCommandBuffer cb;
    NnPush push;
};

DevStatus encode_nn_dispatch(void* user, const GpuDispatch& d) noexcept {
    NnEncoding* e = static_cast<NnEncoding*>(user);
    const uint32_t k = kVkNn + static_cast<uint32_t>(d.kernel);
    assert(k < kVkKernelCount && d.param_bytes <= sizeof(e->push.params));
    std::memcpy(e->push.params, d.params, d.param_bytes);
    vkCmdBindPipeline(e->cb, VK_PIPELINE_BIND_POINT_COMPUTE, e->impl->pipelines[k]);
    vkCmdPushConstants(e->cb, e->impl->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       static_cast<uint32_t>(sizeof(e->push.off)) + d.param_bytes, &e->push);
    vkCmdDispatch(e->cb, d.groups, 1, 1);
    // The next dispatch, of this op or another, sees this one's writes.
    memory_barrier(e->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    return DevStatus::Ok;
}

DevStatus vk_encode_nn(DeviceCtx* ctx, void* encoder, const OpRecord* op) noexcept {
    assert(encoder != nullptr && op != nullptr && op->nbufs >= 1);
    VkImpl* impl = impl_of(ctx);
    VkStream* vs = static_cast<VkStream*>(encoder);
    VkDescriptorSet set = VK_NULL_HANDLE;
    const DevStatus st = bind_buffers(ctx, impl, vs, op, &set);
    if (st != DevStatus::Ok) return st;
    NnEncoding e{impl, vs->cb, {}};
    for (uint32_t b = 0; b < op->nbufs; ++b) {
        if (op->bufs[b].buf != nullptr) e.push.off[b] = bind_range(impl, op, b).elem;
    }
    vkCmdBindDescriptorSets(vs->cb, VK_PIPELINE_BIND_POINT_COMPUTE, impl->pipe_layout, 0, 1, &set, 0, nullptr);
    return gpu_nn_plan(*op, &encode_nn_dispatch, &e);
}

// ---- streams ---------------------------------------------------------------

DevStatus create_stream_objects(DeviceCtx* ctx, VkImpl* impl, VkStream* vs) noexcept {
    VkCommandPoolCreateInfo cp{};
    cp.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = impl->vk.queue_family_index();
    VkResult r = vkCreateCommandPool(impl->device, &cp, nullptr, &vs->pool);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateCommandPool", r);
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = vs->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    r = vkAllocateCommandBuffers(impl->device, &ai, &vs->cb);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkAllocateCommandBuffers", r);
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kDeviceMaxStreamOps * kVkBindings};
    VkDescriptorPoolCreateInfo dp{};
    dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp.maxSets = kDeviceMaxStreamOps;
    dp.poolSizeCount = 1;
    dp.pPoolSizes = &size;
    r = vkCreateDescriptorPool(impl->device, &dp, nullptr, &vs->dpool);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateDescriptorPool", r);
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    r = vkCreateFence(impl->device, &fi, nullptr, &vs->fence);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkCreateFence", r);
    return DevStatus::Ok;
}

void free_stream_objects(VkDevice device, const VkStream& vs) noexcept {
    if (vs.fence != VK_NULL_HANDLE) vkDestroyFence(device, vs.fence, nullptr);
    if (vs.dpool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, vs.dpool, nullptr);
    if (vs.pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, vs.pool, nullptr);
}

// Frees the stream's device objects. One still in flight (a wait that
// timed out) is waited for once more; if the device still holds it, the
// objects are kept until close rather than destroyed under the device.
void destroy_stream_objects(DeviceCtx* ctx, VkImpl* impl, VkStream* vs) noexcept {
    if (vs->in_flight) {
        const VkResult r = vkWaitForFences(impl->device, 1, &vs->fence, VK_TRUE, ctx->wait_timeout_ns);
        if (r != VK_SUCCESS && r != VK_ERROR_DEVICE_LOST) {
            (void)vk_fail(ctx, "stream_destroy: still running, kept until close", r);
            if (impl->left_count < kDeviceMaxLeftStreams) impl->left[impl->left_count] = *vs;
            ++impl->left_count;
            *vs = VkStream{};
            return;
        }
    }
    free_stream_objects(impl->device, *vs);
    *vs = VkStream{};
}

void vk_stream_release(DeviceCtx* ctx, Stream* s) noexcept {
    VkStream* vs = static_cast<VkStream*>(s->impl);
    if (vs == nullptr) return;
    destroy_stream_objects(ctx, impl_of(ctx), vs);
    vs->~VkStream();
    bolt_aligned_free(vs);
    s->impl = nullptr;
}

DevStatus vk_stream_init(DeviceCtx* ctx, Stream* s) noexcept {
    void* mem = bolt_aligned_alloc(64, sizeof(VkStream));
    if (mem == nullptr) return device_fail(ctx, DevStatus::OutOfMemory, "vulkan stream_init");
    s->impl = new (mem) VkStream();
    const DevStatus st = create_stream_objects(ctx, impl_of(ctx), static_cast<VkStream*>(s->impl));
    if (st != DevStatus::Ok) vk_stream_release(ctx, s);
    return st;
}

DevStatus record_stream(DeviceCtx* ctx, VkImpl* impl, VkStream* vs, const Stream* s) noexcept {
    VkResult r = vkResetDescriptorPool(impl->device, vs->dpool, 0);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkResetDescriptorPool", r);
    r = vkResetCommandBuffer(vs->cb, 0);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkResetCommandBuffer", r);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(vs->cb, &bi);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkBeginCommandBuffer", r);
    // Host writes and earlier transfers / streams become visible to this one.
    memory_barrier(vs->cb, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    for (uint32_t i = 0; i < s->count; ++i) {
        const OpRecord* op = &s->ops[i];
        const DevStatus st = ctx->ops.op[static_cast<uint32_t>(op->kind)](ctx, vs, op);
        if (st != DevStatus::Ok) {
            (void)vkEndCommandBuffer(vs->cb);
            return st;
        }
    }
    memory_barrier(vs->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    r = vkEndCommandBuffer(vs->cb);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkEndCommandBuffer", r);
    return DevStatus::Ok;
}

DevStatus vk_stream_submit(DeviceCtx* ctx, Stream* s) noexcept {
    VkImpl* impl = impl_of(ctx);
    VkStream* vs = static_cast<VkStream*>(s->impl);
    assert(vs != nullptr && !vs->in_flight);
    const DevStatus st = record_stream(ctx, impl, vs, s);
    if (st != DevStatus::Ok) return st;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &vs->cb;
    const VkResult r = vkQueueSubmit(impl->queue, 1, &si, vs->fence);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkQueueSubmit", r);
    vs->in_flight = true;
    return DevStatus::Ok;
}

DevStatus vk_stream_wait(DeviceCtx* ctx, Stream* s) noexcept {
    VkImpl* impl = impl_of(ctx);
    VkStream* vs = static_cast<VkStream*>(s->impl);
    assert(vs != nullptr);
    if (!vs->in_flight) return DevStatus::Ok;  // nothing in flight (device.h backend contract)
    VkResult r = vkWaitForFences(impl->device, 1, &vs->fence, VK_TRUE, ctx->wait_timeout_ns);
    // Timeout (and any error but device loss) keeps the stream in flight: its
    // command buffer, descriptor pool and fence stay untouched until a later
    // wait sees the fence signal.
    if (r == VK_ERROR_DEVICE_LOST) vs->in_flight = false;
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkWaitForFences", r);
    vs->in_flight = false;
    r = vkResetFences(impl->device, 1, &vs->fence);
    if (r != VK_SUCCESS) return vk_fail(ctx, "vkResetFences", r);
    return DevStatus::Ok;
}

void vk_close(DeviceCtx* ctx) noexcept {
    VkImpl* impl = impl_of(ctx);
    if (impl->device != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(impl->device);
        if (impl->xfer_fence != VK_NULL_HANDLE) vkDestroyFence(impl->device, impl->xfer_fence, nullptr);
        if (impl->xfer_pool != VK_NULL_HANDLE) vkDestroyCommandPool(impl->device, impl->xfer_pool, nullptr);
        for (uint32_t k = 0; k < kDeviceMaxKernels; ++k) {
            if (impl->pipelines[k] != VK_NULL_HANDLE) vkDestroyPipeline(impl->device, impl->pipelines[k], nullptr);
            if (impl->modules[k] != VK_NULL_HANDLE) vkDestroyShaderModule(impl->device, impl->modules[k], nullptr);
        }
        if (impl->pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl->device, impl->pipe_layout, nullptr);
        if (impl->set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(impl->device, impl->set_layout, nullptr);
        for (uint32_t i = 0; i < impl->left_count && i < kDeviceMaxLeftStreams; ++i) free_stream_objects(impl->device, impl->left[i]);
        for (uint32_t i = 0; i < impl->kept_count; ++i) impl->vk.free_buffer(&impl->kept[i]);
        impl->vk.free_buffer(&impl->nn_stats);
        impl->vk.free_buffer(&impl->staging);
    }
    impl->vk.destroy();
    impl->~VkImpl();
    bolt_aligned_free(impl);
    ctx->impl = nullptr;
}

void fill_table(DeviceCtx* ctx) noexcept {
    ctx->ops.buf_alloc = &vk_buf_alloc;
    ctx->ops.buf_wrap_host = nullptr;  // see vulkan_backend.h
    ctx->ops.buf_free = &vk_buf_free;
    ctx->ops.buf_write = &vk_buf_write;
    ctx->ops.buf_read = &vk_buf_read;
    ctx->ops.stream_init = &vk_stream_init;
    ctx->ops.stream_release = &vk_stream_release;
    ctx->ops.stream_submit = &vk_stream_submit;
    ctx->ops.stream_wait = &vk_stream_wait;
    ctx->ops.close = &vk_close;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Fill)] = &vk_encode_basic;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Axpy)] = &vk_encode_basic;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Add)] = &vk_encode_basic;
    ctx->ops.op[static_cast<uint32_t>(OpKind::Mul)] = &vk_encode_basic;
    for (uint32_t k = static_cast<uint32_t>(OpKind::Gemm); k < kOpKindCount; ++k) ctx->ops.op[k] = &vk_encode_nn;
    ctx->ops.scratch_floats = &gpu_nn_scratch_floats;
}

void fill_caps(DeviceCtx* ctx, VkImpl* impl) noexcept {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(static_cast<VkPhysicalDevice>(impl->vk.native_physical_device()), &props);
    std::snprintf(ctx->caps.name, sizeof(ctx->caps.name), "%s", impl->vk.device_name());
    ctx->caps.memory_bytes = impl->vk.device_local_heap_bytes();
    ctx->caps.max_group_threads = props.limits.maxComputeWorkGroupInvocations;
    ctx->caps.unified_memory = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    ctx->caps.host_visible_device_local = impl->staging.device_local;
    ctx->caps.wrap_host = false;
    ctx->caps.fp16 = false;
    // An op's binding is its byte range plus, for alignment, at most
    // bind_align - 2 bytes in front and 2 behind (F16; bind_range).
    ctx->caps.max_binding_bytes = impl->max_range - impl->bind_align;
}

DevStatus open_objects(DeviceCtx* ctx, VkImpl* impl) noexcept {
    impl->device = static_cast<VkDevice>(impl->vk.native_device());
    impl->queue = static_cast<VkQueue>(impl->vk.native_queue());
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(static_cast<VkPhysicalDevice>(impl->vk.native_physical_device()), &props);
    const uint32_t width = props.limits.maxComputeWorkGroupSize[0];
    const uint32_t invocations = props.limits.maxComputeWorkGroupInvocations;
    uint32_t threads = kDeviceGroupThreads;
    if (width < threads) threads = width;
    if (invocations < threads) threads = invocations;
    impl->group_threads = threads;
    const uint64_t align = props.limits.minStorageBufferOffsetAlignment;
    impl->bind_align = align > 4u ? align : 4u;  // a power of two (spec)
    impl->max_range = props.limits.maxStorageBufferRange;
    if (impl->max_range < impl->bind_align * 2u) {
        return device_fail(ctx, DevStatus::Unavailable, "vulkan: maxStorageBufferRange %llu is too small",
                           static_cast<unsigned long long>(impl->max_range));
    }
    if (props.limits.maxPerStageDescriptorStorageBuffers < kVkBindings) {  // the spec promises only 4
        return device_fail(ctx, DevStatus::Unavailable, "vulkan: %u storage buffers per stage, %u needed",
                           props.limits.maxPerStageDescriptorStorageBuffers, kVkBindings);
    }
    DevStatus st = create_layouts(ctx, impl);
    if (st == DevStatus::Ok) {
        st = create_pipeline(ctx, impl, kVkBasic, vulkan::shaders::kdevice_basic_spv,
                             vulkan::shaders::kdevice_basic_spv_size);
    }
    for (uint32_t k = 0; st == DevStatus::Ok && k < kGpuNnKernelCount; ++k) {
        st = create_pipeline(ctx, impl, kVkNn + k, kNnShaders[k].words, kNnShaders[k].bytes);
    }
    if (st == DevStatus::Ok && !impl->vk.allocate_buffer(kGpuNormStatsFloats * sizeof(float), false, &impl->nn_stats)) {
        st = device_fail(ctx, DevStatus::OutOfMemory, "vulkan: norm buffer");
    }
    if (st == DevStatus::Ok) st = create_transfer(ctx, impl);
    return st;
}

}  // namespace

bool vulkan_backend_probe(char* name, uint32_t cap) noexcept {
    vulkan::Context vk;
    if (!vk.create()) return false;
    if (name != nullptr && cap > 0) std::snprintf(name, cap, "%s", vk.device_name());
    vk.destroy();
    return true;
}

DevStatus vulkan_backend_open(const DeviceOpenOptions* options, DeviceCtx* ctx) noexcept {
    assert(options != nullptr && ctx != nullptr);
    void* mem = bolt_aligned_alloc(64, sizeof(VkImpl));
    if (mem == nullptr) return device_fail(ctx, DevStatus::OutOfMemory, "vulkan: open");
    VkImpl* impl = new (mem) VkImpl();
    ctx->impl = impl;
    ctx->device = Device::Vulkan;
    ctx->scheduler = options->scheduler;  // for the caller's host-side work
    fill_table(ctx);  // close() is valid from here on
    if (!impl->vk.create()) {
        vk_close(ctx);
        return device_fail(ctx, DevStatus::Unavailable, "vulkan: no device with a compute queue");
    }
    const DevStatus st = open_objects(ctx, impl);
    if (st != DevStatus::Ok) {
        vk_close(ctx);
        return st;
    }
    fill_caps(ctx, impl);
    return DevStatus::Ok;
}

}  // namespace compute
}  // namespace bolt
