#include "vkfc_format.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

namespace {

#define VK_CHECK(expr)                                                                  \
    do {                                                                                \
        VkResult _r = (expr);                                                           \
        if (_r != VK_SUCCESS) {                                                         \
            std::fprintf(stderr, "[vk_frame_replay] FAIL %s:%d: %s returned %d\n",      \
                         __FILE__, __LINE__, #expr, static_cast<int>(_r));              \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

struct ImgMeta {
    VkImage img = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool is_swapchain = false;
};

struct ReplayState {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;

    PFN_vkCmdBeginRendering pfn_begin_rendering = nullptr;
    PFN_vkCmdEndRendering pfn_end_rendering = nullptr;

    std::unordered_map<uint64_t, VkShaderModule> shaders;
    std::unordered_map<uint64_t, VkDescriptorSetLayout> set_layouts;
    std::unordered_map<uint64_t, VkPipelineLayout> pipe_layouts;
    std::unordered_map<uint64_t, VkRenderPass> render_passes;
    std::unordered_map<uint64_t, VkFramebuffer> framebuffers;
    std::unordered_map<uint64_t, VkPipeline> pipelines;
    std::unordered_map<uint64_t, VkBuffer> buffers;
    std::unordered_map<uint64_t, ImgMeta> images;
    std::unordered_map<uint64_t, VkImageView> views;
    std::unordered_map<uint64_t, VkSampler> samplers;
    std::unordered_map<uint64_t, VkDeviceMemory> memories;
    std::unordered_map<uint64_t, VkDeviceSize> mem_sizes;
    std::unordered_map<uint64_t, VkDescriptorSet> desc_sets;
    std::unordered_map<uint64_t, VkCommandBuffer> cmds;

    std::vector<uint64_t> swapchain_img_ids;
    uint64_t last_color_img_id = 0;

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    std::string read_str(VkfcReader &r) {
        uint32_t len = 0;
        if (!r.read_u32(len)) return {};
        if (len == 0) return {};
        std::string s(len, '\0');
        r.read_bytes(s.data(), len);
        return s;
    }

    VkImage lookup_image(uint64_t id) const {
        auto it = images.find(id);
        return (it != images.end()) ? it->second.img : VK_NULL_HANDLE;
    }
};

static bool write_ppm(const std::string &path, uint32_t w, uint32_t h,
                      const uint8_t *rgba, VkFormat fmt, uint64_t *out_nz, uint64_t *out_fnv) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs << "P6\n" << w << " " << h << "\n255\n";
    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    uint64_t nz = 0;
    uint64_t fnv = 14695981039346656037ULL;
    std::vector<uint8_t> row(static_cast<size_t>(w) * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t *src = rgba + static_cast<size_t>(y) * w * 4u;
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t r = src[x * 4u + (is_bgra ? 2u : 0u)];
            uint8_t g = src[x * 4u + 1u];
            uint8_t b = src[x * 4u + (is_bgra ? 0u : 2u)];
            row[x * 3u + 0u] = r;
            row[x * 3u + 1u] = g;
            row[x * 3u + 2u] = b;
            if (r | g | b) ++nz;
            fnv = (fnv ^ r) * 1099511628211ULL;
            fnv = (fnv ^ g) * 1099511628211ULL;
            fnv = (fnv ^ b) * 1099511628211ULL;
        }
        ofs.write(reinterpret_cast<const char *>(row.data()), static_cast<std::streamsize>(row.size()));
    }
    if (out_nz) *out_nz = nz;
    if (out_fnv) *out_fnv = fnv;
    return true;
}

static bool init_vk(ReplayState &st) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "vk_frame_replay";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &st.instance) != VK_SUCCESS) {
        std::fprintf(stderr, "[vk_frame_replay] vkCreateInstance failed\n");
        return false;
    }

    uint32_t pcnt = 0;
    vkEnumeratePhysicalDevices(st.instance, &pcnt, nullptr);
    if (pcnt == 0) {
        std::fprintf(stderr, "[vk_frame_replay] no Vulkan physical devices found\n");
        return false;
    }
    std::vector<VkPhysicalDevice> pds(pcnt);
    vkEnumeratePhysicalDevices(st.instance, &pcnt, pds.data());
    st.phys = pds[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(st.phys, &props);
    std::fprintf(stderr, "[vk_frame_replay] target ICD device: %s (API %u.%u.%u)\n",
                 props.deviceName,
                 VK_API_VERSION_MAJOR(props.apiVersion),
                 VK_API_VERSION_MINOR(props.apiVersion),
                 VK_API_VERSION_PATCH(props.apiVersion));
    vkGetPhysicalDeviceMemoryProperties(st.phys, &st.mem_props);

    uint32_t qcnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(st.phys, &qcnt, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qcnt);
    vkGetPhysicalDeviceQueueFamilyProperties(st.phys, &qcnt, qs.data());
    st.queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qcnt; ++i) {
        if ((qs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            st.queue_family = i;
            break;
        }
    }
    if (st.queue_family == UINT32_MAX) st.queue_family = 0;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = st.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceDynamicRenderingFeatures drf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    drf.dynamicRendering = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &drf;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(st.phys, &dci, nullptr, &st.device) != VK_SUCCESS) {
        dci.pNext = nullptr;
        if (vkCreateDevice(st.phys, &dci, nullptr, &st.device) != VK_SUCCESS) {
            std::fprintf(stderr, "[vk_frame_replay] vkCreateDevice failed\n");
            return false;
        }
    }
    vkGetDeviceQueue(st.device, st.queue_family, 0, &st.queue);

    st.pfn_begin_rendering = reinterpret_cast<PFN_vkCmdBeginRendering>(
        vkGetDeviceProcAddr(st.device, "vkCmdBeginRendering"));
    st.pfn_end_rendering = reinterpret_cast<PFN_vkCmdEndRendering>(
        vkGetDeviceProcAddr(st.device, "vkCmdEndRendering"));

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = st.queue_family;
    if (vkCreateCommandPool(st.device, &cpci, nullptr, &st.cmd_pool) != VK_SUCCESS) return false;

    VkDescriptorPoolSize psizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, 2048},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2048},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2048},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2048},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1024},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1024},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 4096;
    dpci.poolSizeCount = static_cast<uint32_t>(sizeof(psizes) / sizeof(psizes[0]));
    dpci.pPoolSizes = psizes;
    if (vkCreateDescriptorPool(st.device, &dpci, nullptr, &st.desc_pool) != VK_SUCCESS) return false;
    return true;
}

static int readback_image(ReplayState &st, uint64_t img_id, const std::string &out_ppm) {
    auto it = st.images.find(img_id);
    if (it == st.images.end() || it->second.img == VK_NULL_HANDLE) {
        std::fprintf(stderr, "[vk_frame_replay] target image id 0x%llx not found\n",
                     static_cast<unsigned long long>(img_id));
        return 1;
    }
    const ImgMeta &im = it->second;
    const VkDeviceSize byte_sz = static_cast<VkDeviceSize>(im.width) * im.height * 4u;

    VkBuffer rb_buf = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = byte_sz;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK_CHECK(vkCreateBuffer(st.device, &bci, nullptr, &rb_buf));

    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(st.device, rb_buf, &mr);
    uint32_t mt = st.find_mem_type(mr.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) return 1;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(st.device, &mai, nullptr, &rb_mem));
    VK_CHECK(vkBindBufferMemory(st.device, rb_buf, rb_mem, 0));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = st.cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(st.device, &cbai, &cb));

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));

    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.image = im.img;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &bar);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {im.width, im.height, 1};
    vkCmdCopyImageToBuffer(cb, im.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);

    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(st.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(st.queue));

    void *ptr = nullptr;
    VK_CHECK(vkMapMemory(st.device, rb_mem, 0, byte_sz, 0, &ptr));
    uint64_t nz = 0, fnv = 0;
    if (!write_ppm(out_ppm, im.width, im.height, static_cast<const uint8_t *>(ptr), im.format, &nz, &fnv)) {
        std::fprintf(stderr, "[vk_frame_replay] failed to write %s\n", out_ppm.c_str());
        return 1;
    }
    vkUnmapMemory(st.device, rb_mem);
    vkDestroyBuffer(st.device, rb_buf, nullptr);
    vkFreeMemory(st.device, rb_mem, nullptr);
    std::fprintf(stderr, "[vk_frame_replay] wrote %s (%ux%u fmt=%u nz=%llu fnv64=0x%016llx)\n",
                 out_ppm.c_str(), im.width, im.height, static_cast<unsigned>(im.format),
                 static_cast<unsigned long long>(nz), static_cast<unsigned long long>(fnv));
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    std::string in_path;
    std::string out_path = "replay.ppm";
    std::string icd_path;
    uint64_t target_img_override = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) in_path = argv[++i];
        else if ((a == "--out" || a == "-o") && i + 1 < argc) out_path = argv[++i];
        else if (a == "--icd" && i + 1 < argc) icd_path = argv[++i];
        else if (a == "--target-image" && i + 1 < argc) target_img_override = std::strtoull(argv[++i], nullptr, 0);
        else if (in_path.empty()) in_path = a;
    }
    if (in_path.empty()) {
        std::fprintf(stderr, "Usage: %s --input <capture.vkfc> --out <frame.ppm> [--icd <manifest.json>] [--target-image <id>]\n", argv[0]);
        return 2;
    }
    if (!icd_path.empty()) {
        setenv("VK_ICD_FILENAMES", icd_path.c_str(), 1);
    }

    std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "[vk_frame_replay] failed to open %s\n", in_path.c_str());
        return 1;
    }
    const size_t fsz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> data(fsz);
    if (fsz > 0) ifs.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(fsz));

    VkfcReader file_r(data.data(), data.size());
    VkfcFileHeader fh{};
    if (!file_r.read_pod(fh) || fh.magic != kVkfcMagic || fh.version != kVkfcVersion) {
        std::fprintf(stderr, "[vk_frame_replay] invalid .vkfc header in %s\n", in_path.c_str());
        return 1;
    }

    ReplayState st{};
    if (!init_vk(st)) return 1;

    uint32_t rec_count = 0;
    while (file_r.pos < file_r.size) {
        VkfcRecordHeader rh{};
        if (!file_r.read_pod(rh) || rh.size > file_r.size - file_r.pos) {
            std::fprintf(stderr, "[vk_frame_replay] truncated record #%u\n", rec_count);
            return 1;
        }
        VkfcReader r(file_r.data + file_r.pos, rh.size);
        file_r.pos += rh.size;
        ++rec_count;

        switch (static_cast<VkfcRecordType>(rh.type)) {
            case VKFC_REC_CREATE_SHADER_MODULE: {
                uint64_t id = 0; uint32_t flags = 0, code_sz = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u32(code_sz);
                std::vector<uint32_t> code((code_sz + 3u) / 4u);
                if (code_sz > 0) r.read_bytes(code.data(), code_sz);
                VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                ci.flags = flags;
                ci.codeSize = code_sz;
                ci.pCode = code.data();
                VkShaderModule sm = VK_NULL_HANDLE;
                VK_CHECK(vkCreateShaderModule(st.device, &ci, nullptr, &sm));
                st.shaders[id] = sm;
                break;
            }
            case VKFC_REC_CREATE_DESC_SET_LAYOUT: {
                uint64_t id = 0; uint32_t flags = 0, cnt = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u32(cnt);
                std::vector<VkDescriptorSetLayoutBinding> binds(cnt);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t dt = 0;
                    r.read_u32(binds[i].binding);
                    r.read_u32(dt);
                    binds[i].descriptorType = static_cast<VkDescriptorType>(dt);
                    r.read_u32(binds[i].descriptorCount);
                    r.read_u32(binds[i].stageFlags);
                }
                VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
                ci.flags = flags;
                ci.bindingCount = cnt;
                ci.pBindings = binds.data();
                VkDescriptorSetLayout l = VK_NULL_HANDLE;
                VK_CHECK(vkCreateDescriptorSetLayout(st.device, &ci, nullptr, &l));
                st.set_layouts[id] = l;
                break;
            }
            case VKFC_REC_CREATE_PIPELINE_LAYOUT: {
                uint64_t id = 0; uint32_t flags = 0, scnt = 0, pcnt = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u32(scnt);
                std::vector<VkDescriptorSetLayout> sls(scnt);
                for (uint32_t i = 0; i < scnt; ++i) { uint64_t sid = 0; r.read_u64(sid); sls[i] = st.set_layouts[sid]; }
                r.read_u32(pcnt);
                std::vector<VkPushConstantRange> pcs(pcnt);
                for (uint32_t i = 0; i < pcnt; ++i) r.read_pod(pcs[i]);
                VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
                ci.flags = flags;
                ci.setLayoutCount = scnt;
                ci.pSetLayouts = sls.data();
                ci.pushConstantRangeCount = pcnt;
                ci.pPushConstantRanges = pcs.data();
                VkPipelineLayout pl = VK_NULL_HANDLE;
                VK_CHECK(vkCreatePipelineLayout(st.device, &ci, nullptr, &pl));
                st.pipe_layouts[id] = pl;
                break;
            }
            case VKFC_REC_CREATE_RENDER_PASS: {
                uint64_t id = 0; uint32_t flags = 0, acnt = 0, spcnt = 0, dcnt = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u32(acnt);
                std::vector<VkAttachmentDescription> atts(acnt);
                for (uint32_t i = 0; i < acnt; ++i) r.read_pod(atts[i]);
                r.read_u32(spcnt);
                struct SubStorage {
                    std::vector<VkAttachmentReference> inputs, colors;
                    bool has_ds = false;
                    VkAttachmentReference ds{};
                };
                std::vector<SubStorage> sst(spcnt);
                std::vector<VkSubpassDescription> sps(spcnt);
                for (uint32_t i = 0; i < spcnt; ++i) {
                    uint32_t bp = 0, ic = 0, cc = 0, hd = 0;
                    r.read_u32(sps[i].flags); r.read_u32(bp);
                    sps[i].pipelineBindPoint = static_cast<VkPipelineBindPoint>(bp);
                    r.read_u32(ic); sst[i].inputs.resize(ic);
                    for (uint32_t k = 0; k < ic; ++k) r.read_pod(sst[i].inputs[k]);
                    r.read_u32(cc); sst[i].colors.resize(cc);
                    for (uint32_t k = 0; k < cc; ++k) r.read_pod(sst[i].colors[k]);
                    r.read_u32(hd); sst[i].has_ds = (hd != 0);
                    if (hd) r.read_pod(sst[i].ds);
                    sps[i].inputAttachmentCount = ic;
                    sps[i].pInputAttachments = ic ? sst[i].inputs.data() : nullptr;
                    sps[i].colorAttachmentCount = cc;
                    sps[i].pColorAttachments = cc ? sst[i].colors.data() : nullptr;
                    sps[i].pDepthStencilAttachment = hd ? &sst[i].ds : nullptr;
                }
                r.read_u32(dcnt);
                std::vector<VkSubpassDependency> deps(dcnt);
                for (uint32_t i = 0; i < dcnt; ++i) r.read_pod(deps[i]);
                VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
                ci.flags = flags;
                ci.attachmentCount = acnt; ci.pAttachments = atts.data();
                ci.subpassCount = spcnt; ci.pSubpasses = sps.data();
                ci.dependencyCount = dcnt; ci.pDependencies = deps.data();
                VkRenderPass rp = VK_NULL_HANDLE;
                VK_CHECK(vkCreateRenderPass(st.device, &ci, nullptr, &rp));
                st.render_passes[id] = rp;
                break;
            }
            case VKFC_REC_CREATE_FRAMEBUFFER: {
                uint64_t id = 0, rpid = 0; uint32_t flags = 0, acnt = 0, w = 0, h = 0, l = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u64(rpid); r.read_u32(acnt);
                std::vector<VkImageView> vs(acnt);
                for (uint32_t i = 0; i < acnt; ++i) { uint64_t vid = 0; r.read_u64(vid); vs[i] = st.views[vid]; }
                r.read_u32(w); r.read_u32(h); r.read_u32(l);
                VkFramebufferCreateInfo ci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
                ci.flags = flags;
                ci.renderPass = st.render_passes[rpid];
                ci.attachmentCount = acnt; ci.pAttachments = vs.data();
                ci.width = w; ci.height = h; ci.layers = l;
                VkFramebuffer fb = VK_NULL_HANDLE;
                VK_CHECK(vkCreateFramebuffer(st.device, &ci, nullptr, &fb));
                st.framebuffers[id] = fb;
                break;
            }
            case VKFC_REC_CREATE_GRAPHICS_PIPELINE: {
                uint64_t id = 0, plid = 0, rpid = 0; uint32_t flags = 0, sub = 0, stcnt = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u64(plid); r.read_u64(rpid); r.read_u32(sub); r.read_u32(stcnt);
                std::vector<std::string> names(stcnt);
                std::vector<VkPipelineShaderStageCreateInfo> stages(stcnt);
                for (uint32_t s = 0; s < stcnt; ++s) {
                    uint32_t sf = 0; uint64_t mod = 0;
                    r.read_u32(sf); r.read_u64(mod);
                    names[s] = st.read_str(r);
                    stages[s].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    stages[s].stage = static_cast<VkShaderStageFlagBits>(sf);
                    stages[s].module = st.shaders[mod];
                    stages[s].pName = names[s].c_str();
                }
                uint32_t vbc = 0, vac = 0;
                r.read_u32(vbc);
                std::vector<VkVertexInputBindingDescription> vbs(vbc);
                for (uint32_t k = 0; k < vbc; ++k) r.read_pod(vbs[k]);
                r.read_u32(vac);
                std::vector<VkVertexInputAttributeDescription> vas(vac);
                for (uint32_t k = 0; k < vac; ++k) r.read_pod(vas[k]);
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                vi.vertexBindingDescriptionCount = vbc; vi.pVertexBindingDescriptions = vbs.data();
                vi.vertexAttributeDescriptionCount = vac; vi.pVertexAttributeDescriptions = vas.data();

                uint32_t topo = 0, prim_rest = 0;
                r.read_u32(topo); r.read_u32(prim_rest);
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
                ia.topology = static_cast<VkPrimitiveTopology>(topo);
                ia.primitiveRestartEnable = prim_rest;

                uint32_t vpc = 0, scc = 0;
                r.read_u32(vpc);
                std::vector<VkViewport> vps(vpc);
                for (uint32_t k = 0; k < vpc; ++k) r.read_pod(vps[k]);
                r.read_u32(scc);
                std::vector<VkRect2D> scs(scc);
                for (uint32_t k = 0; k < scc; ++k) r.read_pod(scs[k]);
                VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
                vp.viewportCount = vpc; vp.pViewports = vpc ? vps.data() : nullptr;
                vp.scissorCount = scc; vp.pScissors = scc ? scs.data() : nullptr;

                VkPipelineRasterizationStateCreateInfo rs{}; r.read_pod(rs); rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO; rs.pNext = nullptr;
                VkPipelineMultisampleStateCreateInfo ms{}; r.read_pod(ms); ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO; ms.pNext = nullptr; ms.pSampleMask = nullptr;
                uint32_t has_ds = 0; r.read_u32(has_ds);
                VkPipelineDepthStencilStateCreateInfo ds{};
                if (has_ds) { r.read_pod(ds); ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO; ds.pNext = nullptr; }

                uint32_t cbc = 0; r.read_u32(cbc);
                std::vector<VkPipelineColorBlendAttachmentState> cbas(cbc);
                VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                cb.attachmentCount = cbc; cb.pAttachments = cbc ? cbas.data() : nullptr;
                if (cbc) {
                    for (uint32_t k = 0; k < cbc; ++k) r.read_pod(cbas[k]);
                    r.read_bytes(cb.blendConstants, sizeof(cb.blendConstants));
                }

                uint32_t dsc = 0; r.read_u32(dsc);
                std::vector<VkDynamicState> dss(dsc);
                for (uint32_t k = 0; k < dsc; ++k) { uint32_t v = 0; r.read_u32(v); dss[k] = static_cast<VkDynamicState>(v); }
                VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
                dyn.dynamicStateCount = dsc; dyn.pDynamicStates = dsc ? dss.data() : nullptr;

                uint32_t has_pr = 0; r.read_u32(has_pr);
                VkPipelineRenderingCreateInfo pr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
                std::vector<VkFormat> pr_fmts;
                if (has_pr) {
                    uint32_t vm = 0, fc = 0, df = 0, sf = 0;
                    r.read_u32(vm); r.read_u32(fc);
                    pr_fmts.resize(fc);
                    for (uint32_t k = 0; k < fc; ++k) { uint32_t fv = 0; r.read_u32(fv); pr_fmts[k] = static_cast<VkFormat>(fv); }
                    r.read_u32(df); r.read_u32(sf);
                    pr.viewMask = vm; pr.colorAttachmentCount = fc; pr.pColorAttachmentFormats = fc ? pr_fmts.data() : nullptr;
                    pr.depthAttachmentFormat = static_cast<VkFormat>(df);
                    pr.stencilAttachmentFormat = static_cast<VkFormat>(sf);
                }

                VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
                ci.pNext = has_pr ? &pr : nullptr;
                ci.flags = flags;
                ci.stageCount = stcnt; ci.pStages = stages.data();
                ci.pVertexInputState = &vi; ci.pInputAssemblyState = &ia;
                ci.pViewportState = &vp; ci.pRasterizationState = &rs;
                ci.pMultisampleState = &ms; ci.pDepthStencilState = has_ds ? &ds : nullptr;
                ci.pColorBlendState = &cb; ci.pDynamicState = dsc ? &dyn : nullptr;
                ci.layout = st.pipe_layouts[plid];
                ci.renderPass = rpid ? st.render_passes[rpid] : VK_NULL_HANDLE;
                ci.subpass = sub;
                VkPipeline p = VK_NULL_HANDLE;
                VK_CHECK(vkCreateGraphicsPipelines(st.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
                st.pipelines[id] = p;
                break;
            }
            case VKFC_REC_CREATE_COMPUTE_PIPELINE: {
                uint64_t id = 0, plid = 0, mod = 0; uint32_t flags = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u64(plid); r.read_u64(mod);
                std::string name = st.read_str(r);
                VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                ci.flags = flags;
                ci.layout = st.pipe_layouts[plid];
                ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                ci.stage.module = st.shaders[mod];
                ci.stage.pName = name.c_str();
                VkPipeline p = VK_NULL_HANDLE;
                VK_CHECK(vkCreateComputePipelines(st.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
                st.pipelines[id] = p;
                break;
            }
            case VKFC_REC_CREATE_BUFFER: {
                uint64_t id = 0, sz = 0; uint32_t flags = 0, usage = 0;
                r.read_u64(id); r.read_u32(flags); r.read_u64(sz); r.read_u32(usage);
                VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                ci.flags = flags; ci.size = sz;
                ci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                VkBuffer b = VK_NULL_HANDLE;
                VK_CHECK(vkCreateBuffer(st.device, &ci, nullptr, &b));
                st.buffers[id] = b;
                break;
            }
            case VKFC_REC_CREATE_IMAGE: {
                uint64_t id = 0; VkImageCreateInfo ci{};
                r.read_u64(id); r.read_pod(ci);
                ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ci.pNext = nullptr; ci.queueFamilyIndexCount = 0; ci.pQueueFamilyIndices = nullptr;
                ci.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VkImage img = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImage(st.device, &ci, nullptr, &img));
                st.images[id] = {img, ci.extent.width, ci.extent.height, ci.format, false};
                if (ci.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) st.last_color_img_id = id;
                break;
            }
            case VKFC_REC_SWAPCHAIN_IMAGE: {
                uint64_t id = 0; uint32_t w = 0, h = 0, fmt = 0;
                r.read_u64(id); r.read_u32(w); r.read_u32(h); r.read_u32(fmt);
                VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                ci.imageType = VK_IMAGE_TYPE_2D;
                ci.format = static_cast<VkFormat>(fmt);
                ci.extent = {w, h, 1};
                ci.mipLevels = 1; ci.arrayLayers = 1;
                ci.samples = VK_SAMPLE_COUNT_1_BIT;
                ci.tiling = VK_IMAGE_TILING_OPTIMAL;
                ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                VkImage img = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImage(st.device, &ci, nullptr, &img));
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(st.device, img, &mr);
                uint32_t mt = st.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (mt == UINT32_MAX) mt = st.find_mem_type(mr.memoryTypeBits, 0);
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VK_CHECK(vkAllocateMemory(st.device, &mai, nullptr, &mem));
                VK_CHECK(vkBindImageMemory(st.device, img, mem, 0));
                st.images[id] = {img, w, h, static_cast<VkFormat>(fmt), true};
                st.swapchain_img_ids.push_back(id);
                st.last_color_img_id = id;
                break;
            }
            case VKFC_REC_CREATE_IMAGE_VIEW: {
                uint64_t id = 0, iid = 0; VkImageViewCreateInfo ci{};
                r.read_u64(id); r.read_u64(iid); r.read_pod(ci);
                ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                ci.pNext = nullptr; ci.image = st.lookup_image(iid);
                VkImageView v = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImageView(st.device, &ci, nullptr, &v));
                st.views[id] = v;
                break;
            }
            case VKFC_REC_CREATE_SAMPLER: {
                uint64_t id = 0; VkSamplerCreateInfo ci{};
                r.read_u64(id); r.read_pod(ci);
                ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO; ci.pNext = nullptr;
                VkSampler s = VK_NULL_HANDLE;
                VK_CHECK(vkCreateSampler(st.device, &ci, nullptr, &s));
                st.samplers[id] = s;
                break;
            }
            case VKFC_REC_ALLOC_MEMORY: {
                uint64_t id = 0, sz = 0; uint32_t mti = 0, props = 0;
                r.read_u64(id); r.read_u64(sz); r.read_u32(mti); r.read_u32(props);
                uint32_t host_req = (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                                        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                        : 0u;
                uint32_t mapped_mt = st.find_mem_type(0xFFFFFFFFu, host_req);
                if (mapped_mt == UINT32_MAX) mapped_mt = st.find_mem_type(0xFFFFFFFFu, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                if (mapped_mt == UINT32_MAX) mapped_mt = 0;
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = sz;
                mai.memoryTypeIndex = mapped_mt;
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VK_CHECK(vkAllocateMemory(st.device, &mai, nullptr, &mem));
                st.memories[id] = mem;
                st.mem_sizes[id] = sz;
                break;
            }
            case VKFC_REC_BIND_BUFFER_MEMORY: {
                uint64_t bid = 0, mid = 0, off = 0;
                r.read_u64(bid); r.read_u64(mid); r.read_u64(off);
                VK_CHECK(vkBindBufferMemory(st.device, st.buffers[bid], st.memories[mid], off));
                break;
            }
            case VKFC_REC_BIND_IMAGE_MEMORY: {
                uint64_t iid = 0, mid = 0, off = 0;
                r.read_u64(iid); r.read_u64(mid); r.read_u64(off);
                VK_CHECK(vkBindImageMemory(st.device, st.lookup_image(iid), st.memories[mid], off));
                break;
            }
            case VKFC_REC_MEM_SNAPSHOT: {
                uint64_t mid = 0, off = 0, sz = 0;
                r.read_u64(mid); r.read_u64(off); r.read_u64(sz);
                auto mit = st.memories.find(mid);
                if (mit != st.memories.end() && sz > 0) {
                    void *p = nullptr;
                    if (vkMapMemory(st.device, mit->second, off, sz, 0, &p) == VK_SUCCESS && p) {
                        r.read_bytes(p, static_cast<size_t>(sz));
                        vkUnmapMemory(st.device, mit->second);
                    }
                }
                break;
            }
            case VKFC_REC_ALLOC_DESC_SETS: {
                uint32_t cnt = 0; r.read_u32(cnt);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint64_t dsid = 0, lid = 0;
                    r.read_u64(dsid); r.read_u64(lid);
                    VkDescriptorSetLayout l = st.set_layouts[lid];
                    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
                    ai.descriptorPool = st.desc_pool;
                    ai.descriptorSetCount = 1; ai.pSetLayouts = &l;
                    VkDescriptorSet ds = VK_NULL_HANDLE;
                    VK_CHECK(vkAllocateDescriptorSets(st.device, &ai, &ds));
                    st.desc_sets[dsid] = ds;
                }
                break;
            }
            case VKFC_REC_UPDATE_DESC_SETS: {
                uint32_t cnt = 0; r.read_u32(cnt);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint64_t dsid = 0; uint32_t b = 0, ae = 0, dc = 0, dt = 0, kind = 0;
                    r.read_u64(dsid); r.read_u32(b); r.read_u32(ae); r.read_u32(dc); r.read_u32(dt); r.read_u32(kind);
                    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                    w.dstSet = st.desc_sets[dsid];
                    w.dstBinding = b; w.dstArrayElement = ae; w.descriptorCount = dc;
                    w.descriptorType = static_cast<VkDescriptorType>(dt);
                    std::vector<VkDescriptorImageInfo> iis;
                    std::vector<VkDescriptorBufferInfo> bis;
                    if (kind == 1u) {
                        iis.resize(dc);
                        for (uint32_t k = 0; k < dc; ++k) {
                            uint64_t sid = 0, vid = 0; uint32_t ly = 0;
                            r.read_u64(sid); r.read_u64(vid); r.read_u32(ly);
                            iis[k] = {st.samplers[sid], st.views[vid], static_cast<VkImageLayout>(ly)};
                        }
                        w.pImageInfo = iis.data();
                    } else if (kind == 2u) {
                        bis.resize(dc);
                        for (uint32_t k = 0; k < dc; ++k) {
                            uint64_t bid = 0, off = 0, rng = 0;
                            r.read_u64(bid); r.read_u64(off); r.read_u64(rng);
                            bis[k] = {st.buffers[bid], off, rng};
                        }
                        w.pBufferInfo = bis.data();
                    }
                    vkUpdateDescriptorSets(st.device, 1, &w, 0, nullptr);
                }
                break;
            }
            case VKFC_REC_BEGIN_CMD: {
                uint64_t cbid = 0; uint32_t flags = 0;
                r.read_u64(cbid); r.read_u32(flags);
                VkCommandBuffer cb = st.cmds[cbid];
                if (cb == VK_NULL_HANDLE) {
                    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                    ai.commandPool = st.cmd_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
                    VK_CHECK(vkAllocateCommandBuffers(st.device, &ai, &cb));
                    st.cmds[cbid] = cb;
                }
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = flags;
                VK_CHECK(vkBeginCommandBuffer(cb, &bi));
                break;
            }
            case VKFC_REC_END_CMD: {
                uint64_t cbid = 0; r.read_u64(cbid);
                VK_CHECK(vkEndCommandBuffer(st.cmds[cbid]));
                break;
            }
            case VKFC_REC_CMD_BEGIN_RENDER_PASS: {
                uint64_t cbid = 0, rpid = 0, fbid = 0; VkRect2D ra{}; uint32_t ccnt = 0, cont = 0;
                r.read_u64(cbid); r.read_u64(rpid); r.read_u64(fbid); r.read_pod(ra); r.read_u32(ccnt);
                std::vector<VkClearValue> cvs(ccnt);
                for (uint32_t i = 0; i < ccnt; ++i) r.read_pod(cvs[i]);
                r.read_u32(cont);
                VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                bi.renderPass = st.render_passes[rpid];
                bi.framebuffer = st.framebuffers[fbid];
                bi.renderArea = ra;
                bi.clearValueCount = ccnt; bi.pClearValues = cvs.data();
                vkCmdBeginRenderPass(st.cmds[cbid], &bi, static_cast<VkSubpassContents>(cont));
                break;
            }
            case VKFC_REC_CMD_END_RENDER_PASS: {
                uint64_t cbid = 0; r.read_u64(cbid);
                vkCmdEndRenderPass(st.cmds[cbid]);
                break;
            }
            case VKFC_REC_CMD_BEGIN_RENDERING: {
                uint64_t cbid = 0; uint32_t flags = 0, lc = 0, vm = 0, cc = 0; VkRect2D ra{};
                r.read_u64(cbid); r.read_u32(flags); r.read_pod(ra); r.read_u32(lc); r.read_u32(vm); r.read_u32(cc);
                std::vector<VkRenderingAttachmentInfo> cas(cc);
                for (uint32_t i = 0; i < cc; ++i) {
                    uint64_t iv = 0, rv = 0; r.read_u64(iv); r.read_u64(rv); r.read_pod(cas[i]);
                    cas[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO; cas[i].pNext = nullptr;
                    cas[i].imageView = st.views[iv]; cas[i].resolveImageView = rv ? st.views[rv] : VK_NULL_HANDLE;
                }
                uint32_t hd = 0, hs = 0;
                VkRenderingAttachmentInfo da{}, sa{};
                r.read_u32(hd);
                if (hd) { uint64_t iv = 0; r.read_u64(iv); r.read_pod(da); da.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO; da.pNext = nullptr; da.imageView = st.views[iv]; }
                r.read_u32(hs);
                if (hs) { uint64_t iv = 0; r.read_u64(iv); r.read_pod(sa); sa.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO; sa.pNext = nullptr; sa.imageView = st.views[iv]; }
                VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                ri.flags = flags; ri.renderArea = ra; ri.layerCount = lc; ri.viewMask = vm;
                ri.colorAttachmentCount = cc; ri.pColorAttachments = cc ? cas.data() : nullptr;
                ri.pDepthAttachment = hd ? &da : nullptr;
                ri.pStencilAttachment = hs ? &sa : nullptr;
                if (st.pfn_begin_rendering) st.pfn_begin_rendering(st.cmds[cbid], &ri);
                break;
            }
            case VKFC_REC_CMD_END_RENDERING: {
                uint64_t cbid = 0; r.read_u64(cbid);
                if (st.pfn_end_rendering) st.pfn_end_rendering(st.cmds[cbid]);
                break;
            }
            case VKFC_REC_CMD_BIND_PIPELINE: {
                uint64_t cbid = 0, pid = 0; uint32_t bp = 0;
                r.read_u64(cbid); r.read_u32(bp); r.read_u64(pid);
                vkCmdBindPipeline(st.cmds[cbid], static_cast<VkPipelineBindPoint>(bp), st.pipelines[pid]);
                break;
            }
            case VKFC_REC_CMD_BIND_DESC_SETS: {
                uint64_t cbid = 0, plid = 0; uint32_t bp = 0, fs = 0, sc = 0, dc = 0;
                r.read_u64(cbid); r.read_u32(bp); r.read_u64(plid); r.read_u32(fs); r.read_u32(sc);
                std::vector<VkDescriptorSet> dss(sc);
                for (uint32_t i = 0; i < sc; ++i) { uint64_t did = 0; r.read_u64(did); dss[i] = st.desc_sets[did]; }
                r.read_u32(dc);
                std::vector<uint32_t> doffs(dc);
                for (uint32_t i = 0; i < dc; ++i) r.read_u32(doffs[i]);
                vkCmdBindDescriptorSets(st.cmds[cbid], static_cast<VkPipelineBindPoint>(bp),
                                        st.pipe_layouts[plid], fs, sc, dss.data(), dc, doffs.data());
                break;
            }
            case VKFC_REC_CMD_BIND_VERTEX_BUFFERS: {
                uint64_t cbid = 0; uint32_t fb = 0, bc = 0;
                r.read_u64(cbid); r.read_u32(fb); r.read_u32(bc);
                std::vector<VkBuffer> bs(bc);
                std::vector<VkDeviceSize> offs(bc);
                for (uint32_t i = 0; i < bc; ++i) { uint64_t bid = 0; r.read_u64(bid); bs[i] = st.buffers[bid]; }
                for (uint32_t i = 0; i < bc; ++i) { uint64_t o = 0; r.read_u64(o); offs[i] = o; }
                vkCmdBindVertexBuffers(st.cmds[cbid], fb, bc, bs.data(), offs.data());
                break;
            }
            case VKFC_REC_CMD_BIND_INDEX_BUFFER: {
                uint64_t cbid = 0, bid = 0, off = 0; uint32_t it = 0;
                r.read_u64(cbid); r.read_u64(bid); r.read_u64(off); r.read_u32(it);
                vkCmdBindIndexBuffer(st.cmds[cbid], st.buffers[bid], off, static_cast<VkIndexType>(it));
                break;
            }
            case VKFC_REC_CMD_PUSH_CONSTANTS: {
                uint64_t cbid = 0, plid = 0; uint32_t sf = 0, off = 0, sz = 0;
                r.read_u64(cbid); r.read_u64(plid); r.read_u32(sf); r.read_u32(off); r.read_u32(sz);
                std::vector<uint8_t> bytes(sz);
                r.read_bytes(bytes.data(), sz);
                vkCmdPushConstants(st.cmds[cbid], st.pipe_layouts[plid], sf, off, sz, bytes.data());
                break;
            }
            case VKFC_REC_CMD_SET_VIEWPORT: {
                uint64_t cbid = 0; uint32_t first = 0, cnt = 0;
                r.read_u64(cbid); r.read_u32(first); r.read_u32(cnt);
                std::vector<VkViewport> vps(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(vps[i]);
                vkCmdSetViewport(st.cmds[cbid], first, cnt, vps.data());
                break;
            }
            case VKFC_REC_CMD_SET_SCISSOR: {
                uint64_t cbid = 0; uint32_t first = 0, cnt = 0;
                r.read_u64(cbid); r.read_u32(first); r.read_u32(cnt);
                std::vector<VkRect2D> scs(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(scs[i]);
                vkCmdSetScissor(st.cmds[cbid], first, cnt, scs.data());
                break;
            }
            case VKFC_REC_CMD_DRAW: {
                uint64_t cbid = 0; uint32_t vc = 0, ic = 0, fv = 0, fi = 0;
                r.read_u64(cbid); r.read_u32(vc); r.read_u32(ic); r.read_u32(fv); r.read_u32(fi);
                vkCmdDraw(st.cmds[cbid], vc, ic, fv, fi);
                break;
            }
            case VKFC_REC_CMD_DRAW_INDEXED: {
                uint64_t cbid = 0; uint32_t ic = 0, instc = 0, fi = 0, finst = 0; int32_t vo = 0;
                r.read_u64(cbid); r.read_u32(ic); r.read_u32(instc); r.read_u32(fi); r.read_i32(vo); r.read_u32(finst);
                vkCmdDrawIndexed(st.cmds[cbid], ic, instc, fi, vo, finst);
                break;
            }
            case VKFC_REC_CMD_DISPATCH: {
                uint64_t cbid = 0; uint32_t gx = 0, gy = 0, gz = 0;
                r.read_u64(cbid); r.read_u32(gx); r.read_u32(gy); r.read_u32(gz);
                vkCmdDispatch(st.cmds[cbid], gx, gy, gz);
                break;
            }
            case VKFC_REC_CMD_COPY_BUFFER: {
                uint64_t cbid = 0, sid = 0, did = 0; uint32_t cnt = 0;
                r.read_u64(cbid); r.read_u64(sid); r.read_u64(did); r.read_u32(cnt);
                std::vector<VkBufferCopy> regs(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(regs[i]);
                vkCmdCopyBuffer(st.cmds[cbid], st.buffers[sid], st.buffers[did], cnt, regs.data());
                break;
            }
            case VKFC_REC_CMD_COPY_BUFFER_TO_IMAGE: {
                uint64_t cbid = 0, sid = 0, did = 0; uint32_t ly = 0, cnt = 0;
                r.read_u64(cbid); r.read_u64(sid); r.read_u64(did); r.read_u32(ly); r.read_u32(cnt);
                std::vector<VkBufferImageCopy> regs(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(regs[i]);
                vkCmdCopyBufferToImage(st.cmds[cbid], st.buffers[sid], st.lookup_image(did),
                                       static_cast<VkImageLayout>(ly), cnt, regs.data());
                break;
            }
            case VKFC_REC_CMD_COPY_IMAGE_TO_BUFFER: {
                uint64_t cbid = 0, sid = 0, did = 0; uint32_t ly = 0, cnt = 0;
                r.read_u64(cbid); r.read_u64(sid); r.read_u32(ly); r.read_u64(did); r.read_u32(cnt);
                std::vector<VkBufferImageCopy> regs(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(regs[i]);
                vkCmdCopyImageToBuffer(st.cmds[cbid], st.lookup_image(sid), static_cast<VkImageLayout>(ly),
                                       st.buffers[did], cnt, regs.data());
                break;
            }
            case VKFC_REC_CMD_COPY_IMAGE: {
                uint64_t cbid = 0, sid = 0, did = 0; uint32_t sl = 0, dl = 0, cnt = 0;
                r.read_u64(cbid); r.read_u64(sid); r.read_u32(sl); r.read_u64(did); r.read_u32(dl); r.read_u32(cnt);
                std::vector<VkImageCopy> regs(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(regs[i]);
                vkCmdCopyImage(st.cmds[cbid], st.lookup_image(sid), static_cast<VkImageLayout>(sl),
                               st.lookup_image(did), static_cast<VkImageLayout>(dl), cnt, regs.data());
                break;
            }
            case VKFC_REC_CMD_BLIT_IMAGE: {
                uint64_t cbid = 0, sid = 0, did = 0; uint32_t sl = 0, dl = 0, cnt = 0, flt = 0;
                r.read_u64(cbid); r.read_u64(sid); r.read_u32(sl); r.read_u64(did); r.read_u32(dl); r.read_u32(cnt);
                std::vector<VkImageBlit> regs(cnt);
                for (uint32_t i = 0; i < cnt; ++i) r.read_pod(regs[i]);
                r.read_u32(flt);
                vkCmdBlitImage(st.cmds[cbid], st.lookup_image(sid), static_cast<VkImageLayout>(sl),
                               st.lookup_image(did), static_cast<VkImageLayout>(dl), cnt, regs.data(),
                               static_cast<VkFilter>(flt));
                break;
            }
            case VKFC_REC_CMD_PIPELINE_BARRIER: {
                uint64_t cbid = 0; uint32_t ss = 0, ds = 0, df = 0, mc = 0, bc = 0, ic = 0;
                r.read_u64(cbid); r.read_u32(ss); r.read_u32(ds); r.read_u32(df);
                r.read_u32(mc); std::vector<VkMemoryBarrier> mbs(mc);
                for (uint32_t i = 0; i < mc; ++i) { r.read_pod(mbs[i]); mbs[i].sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER; mbs[i].pNext = nullptr; }
                r.read_u32(bc); std::vector<VkBufferMemoryBarrier> bmbs(bc);
                for (uint32_t i = 0; i < bc; ++i) { r.read_pod(bmbs[i]); bmbs[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER; bmbs[i].pNext = nullptr; bmbs[i].buffer = st.buffers[reinterpret_cast<uint64_t>(bmbs[i].buffer)]; }
                r.read_u32(ic); std::vector<VkImageMemoryBarrier> imbs(ic);
                for (uint32_t i = 0; i < ic; ++i) { r.read_pod(imbs[i]); imbs[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER; imbs[i].pNext = nullptr; imbs[i].image = st.lookup_image(reinterpret_cast<uint64_t>(imbs[i].image)); }
                vkCmdPipelineBarrier(st.cmds[cbid], ss, ds, df, mc, mbs.data(), bc, bmbs.data(), ic, imbs.data());
                break;
            }
            case VKFC_REC_CMD_CLEAR_COLOR_IMAGE: {
                uint64_t cbid = 0, iid = 0; uint32_t ly = 0, rc = 0; VkClearColorValue col{};
                r.read_u64(cbid); r.read_u64(iid); r.read_u32(ly); r.read_pod(col); r.read_u32(rc);
                std::vector<VkImageSubresourceRange> rs(rc);
                for (uint32_t i = 0; i < rc; ++i) r.read_pod(rs[i]);
                vkCmdClearColorImage(st.cmds[cbid], st.lookup_image(iid), static_cast<VkImageLayout>(ly), &col, rc, rs.data());
                break;
            }
            case VKFC_REC_CMD_UPDATE_BUFFER: {
                uint64_t cbid = 0, bid = 0, off = 0, sz = 0;
                r.read_u64(cbid); r.read_u64(bid); r.read_u64(off); r.read_u64(sz);
                std::vector<uint8_t> bytes(static_cast<size_t>(sz));
                r.read_bytes(bytes.data(), bytes.size());
                vkCmdUpdateBuffer(st.cmds[cbid], st.buffers[bid], off, sz, bytes.data());
                break;
            }
            case VKFC_REC_CMD_FILL_BUFFER: {
                uint64_t cbid = 0, bid = 0, off = 0, sz = 0; uint32_t val = 0;
                r.read_u64(cbid); r.read_u64(bid); r.read_u64(off); r.read_u64(sz); r.read_u32(val);
                vkCmdFillBuffer(st.cmds[cbid], st.buffers[bid], off, sz, val);
                break;
            }
            case VKFC_REC_QUEUE_SUBMIT: {
                uint32_t cbc = 0; r.read_u32(cbc);
                std::vector<VkCommandBuffer> cbs(cbc);
                for (uint32_t i = 0; i < cbc; ++i) { uint64_t cid = 0; r.read_u64(cid); cbs[i] = st.cmds[cid]; }
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = cbc; si.pCommandBuffers = cbs.data();
                VK_CHECK(vkQueueSubmit(st.queue, 1, &si, VK_NULL_HANDLE));
                VK_CHECK(vkQueueWaitIdle(st.queue));
                break;
            }
            case VKFC_REC_FRAME_PRESENT: {
                break;
            }
            default:
                std::fprintf(stderr, "[vk_frame_replay] WARN: unknown record type %u (size=%u)\n", rh.type, rh.size);
                break;
        }
        if (r.error) {
            std::fprintf(stderr, "[vk_frame_replay] ERROR: truncated payload in record type %u\n", rh.type);
            return 1;
        }
    }

    uint64_t target_img = target_img_override;
    if (target_img == 0) {
        target_img = !st.swapchain_img_ids.empty() ? st.swapchain_img_ids.back() : st.last_color_img_id;
    }
    if (target_img == 0) {
        std::fprintf(stderr, "[vk_frame_replay] ERROR: no color/swapchain image found to read back\n");
        return 1;
    }
    std::fprintf(stderr, "[vk_frame_replay] replayed %u records\n", rec_count);
    int rc = readback_image(st, target_img, out_path);
    vkDeviceWaitIdle(st.device);
    vkDestroyDevice(st.device, nullptr);
    vkDestroyInstance(st.instance, nullptr);
    return rc;
}
