#pragma once

#include <cstdint>

/*
 * Portable binary format for Vulkan-layer frame capture & cross-ICD replay (.vkfc).
 *
 * File layout:
 *   [VkfcFileHeader]
 *   [VkfcRecordHeader + payload] * N
 *
 * Every Vulkan object handle is serialized as a raw uint64_t capture ID.
 * During replay, vk_frame_replay maps each capture ID to a freshly created
 * handle on the target ICD (panvk, RADV, Lavapipe, etc.).
 */

static constexpr uint32_t kVkfcMagic = 0x43464B56u; /* 'VKFC' LE */
static constexpr uint32_t kVkfcVersion = 1u;

struct VkfcFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t reserved;
};

struct VkfcRecordHeader {
    uint32_t type;
    uint32_t size; /* payload bytes following this header */
};

enum VkfcRecordType : uint32_t {
    VKFC_REC_NONE = 0,

    /* Lifecycle & creation */
    VKFC_REC_CREATE_SHADER_MODULE = 1,
    VKFC_REC_CREATE_DESC_SET_LAYOUT = 2,
    VKFC_REC_CREATE_PIPELINE_LAYOUT = 3,
    VKFC_REC_CREATE_RENDER_PASS = 4,
    VKFC_REC_CREATE_FRAMEBUFFER = 5,
    VKFC_REC_CREATE_GRAPHICS_PIPELINE = 6,
    VKFC_REC_CREATE_COMPUTE_PIPELINE = 7,
    VKFC_REC_CREATE_BUFFER = 8,
    VKFC_REC_CREATE_IMAGE = 9,
    VKFC_REC_CREATE_IMAGE_VIEW = 10,
    VKFC_REC_CREATE_SAMPLER = 11,
    VKFC_REC_ALLOC_MEMORY = 12,
    VKFC_REC_BIND_BUFFER_MEMORY = 13,
    VKFC_REC_BIND_IMAGE_MEMORY = 14,
    VKFC_REC_ALLOC_DESC_SETS = 15,
    VKFC_REC_UPDATE_DESC_SETS = 16,
    VKFC_REC_SWAPCHAIN_IMAGE = 17,

    /* Memory snapshots */
    VKFC_REC_MEM_SNAPSHOT = 20,

    /* Command buffer recording & submission */
    VKFC_REC_BEGIN_CMD = 30,
    VKFC_REC_END_CMD = 31,
    VKFC_REC_CMD_BEGIN_RENDER_PASS = 32,
    VKFC_REC_CMD_END_RENDER_PASS = 33,
    VKFC_REC_CMD_BEGIN_RENDERING = 34,
    VKFC_REC_CMD_END_RENDERING = 35,
    VKFC_REC_CMD_BIND_PIPELINE = 36,
    VKFC_REC_CMD_BIND_DESC_SETS = 37,
    VKFC_REC_CMD_BIND_VERTEX_BUFFERS = 38,
    VKFC_REC_CMD_BIND_INDEX_BUFFER = 39,
    VKFC_REC_CMD_PUSH_CONSTANTS = 40,
    VKFC_REC_CMD_SET_VIEWPORT = 41,
    VKFC_REC_CMD_SET_SCISSOR = 42,
    VKFC_REC_CMD_DRAW = 43,
    VKFC_REC_CMD_DRAW_INDEXED = 44,
    VKFC_REC_CMD_DISPATCH = 45,
    VKFC_REC_CMD_COPY_BUFFER = 46,
    VKFC_REC_CMD_COPY_BUFFER_TO_IMAGE = 47,
    VKFC_REC_CMD_COPY_IMAGE_TO_BUFFER = 48,
    VKFC_REC_CMD_COPY_IMAGE = 49,
    VKFC_REC_CMD_BLIT_IMAGE = 50,
    VKFC_REC_CMD_PIPELINE_BARRIER = 51,
    VKFC_REC_CMD_CLEAR_COLOR_IMAGE = 52,
    VKFC_REC_CMD_UPDATE_BUFFER = 53,
    VKFC_REC_CMD_FILL_BUFFER = 54,

    VKFC_REC_QUEUE_SUBMIT = 60,
    VKFC_REC_FRAME_PRESENT = 61,
};

/* Helper: simple binary append cursor */
#include <cstring>
#include <vector>

struct VkfcWriter {
    std::vector<uint8_t> buf;

    void clear() { buf.clear(); }

    void write_bytes(const void *p, size_t n) {
        if (n == 0) return;
        const auto *b = static_cast<const uint8_t *>(p);
        buf.insert(buf.end(), b, b + n);
    }

    template <typename T>
    void write_pod(const T &v) {
        write_bytes(&v, sizeof(T));
    }

    void write_u32(uint32_t v) { write_pod(v); }
    void write_u64(uint64_t v) { write_pod(v); }
    void write_i32(int32_t v) { write_pod(v); }
    void write_f32(float v) { write_pod(v); }
};

struct VkfcReader {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    bool error = false;

    VkfcReader(const uint8_t *d, size_t s) : data(d), size(s) {}

    bool read_bytes(void *out, size_t n) {
        if (n > size - pos) {
            error = true;
            return false;
        }
        if (n > 0) std::memcpy(out, data + pos, n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_pod(T &out) {
        return read_bytes(&out, sizeof(T));
    }

    bool read_u32(uint32_t &out) { return read_pod(out); }
    bool read_u64(uint64_t &out) { return read_pod(out); }
    bool read_i32(int32_t &out) { return read_pod(out); }
    bool read_f32(float &out) { return read_pod(out); }
};
