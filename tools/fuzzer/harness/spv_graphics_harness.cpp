/* SPDX-License-Identifier: MIT */
/*
 * Standardized Vulkan 1.3 Graphics SPIR-V Harness (Milestone F3.1).
 *
 * Loads VS + FS SPIR-V modules, renders a deterministic 6-vertex fullscreen
 * quad (2 triangles, no vertex inputs required; VS reads gl_VertexIndex) into
 * a 64x64 RGBA8_UNORM offscreen render target, and writes raw RGBA8 pixels
 * (16384 bytes) to --out-bin.
 */

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDefaultWidth = 64;
constexpr uint32_t kDefaultHeight = 64;

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) ifs.read(reinterpret_cast<char *>(out.data()), sz);
    return ifs.good() || ifs.eof();
}

bool write_file(const std::string &path, const uint8_t *data, size_t len) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    if (len > 0) ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(len));
    return ofs.good();
}

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties &props,
                       uint32_t type_bits,
                       VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((props.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return UINT32_MAX;
}

void print_usage(const char *argv0) {
    std::fprintf(stderr,
                 "Usage: %s --vs=<vert.spv> --fs=<frag.spv> [--out-bin=<fb.rgba>]\n"
                 "          [--width=64] [--height=64] [--vertices=6] [--vertex-attrs] [--compile-only]\n",
                 argv0);
}

}  // namespace

int main(int argc, char **argv) {
    std::string vs_path;
    std::string fs_path;
    std::string out_bin_path;
    uint32_t width = kDefaultWidth;
    uint32_t height = kDefaultHeight;
    uint32_t vertex_count = 6;
    bool compile_only = false;
    bool vertex_attrs = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto starts = [&](const char *p) { return arg.rfind(p, 0) == 0; };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (starts("--vs=")) {
            vs_path = arg.substr(5);
        } else if (starts("--fs=")) {
            fs_path = arg.substr(5);
        } else if (starts("--out-bin=")) {
            out_bin_path = arg.substr(10);
        } else if (starts("--width=")) {
            width = static_cast<uint32_t>(std::strtoul(arg.substr(8).c_str(), nullptr, 10));
        } else if (starts("--height=")) {
            height = static_cast<uint32_t>(std::strtoul(arg.substr(9).c_str(), nullptr, 10));
        } else if (starts("--vertices=")) {
            vertex_count = static_cast<uint32_t>(std::strtoul(arg.substr(11).c_str(), nullptr, 10));
        } else if (arg == "--compile-only") {
            compile_only = true;
        } else if (arg == "--vertex-attrs") {
            vertex_attrs = true;
        } else {
            std::fprintf(stderr, "spv_graphics_harness: unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (vs_path.empty() || fs_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    std::vector<uint8_t> vs_spv, fs_spv;
    if (!read_file(vs_path, vs_spv) || vs_spv.size() < 20 || (vs_spv.size() % 4) != 0 ||
        !read_file(fs_path, fs_spv) || fs_spv.size() < 20 || (fs_spv.size() % 4) != 0) {
        std::fprintf(stderr, "spv_graphics_harness: invalid VS/FS SPIR-V files\n");
        return 2;
    }

    void *vk_lib = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk_lib) return 1;
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(vk_lib, "vkGetInstanceProcAddr"));
    if (!gipa) return 1;
    auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!create_inst) return 1;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "panthor_spv_graphics_harness";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) return 1;
    }

    auto load_i = [&](const char *n) { return gipa(inst, n); };
    auto destroy_inst = reinterpret_cast<PFN_vkDestroyInstance>(load_i("vkDestroyInstance"));
    auto enum_pds = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load_i("vkEnumeratePhysicalDevices"));
    auto get_qfps = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        load_i("vkGetPhysicalDeviceQueueFamilyProperties"));
    auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        load_i("vkGetPhysicalDeviceMemoryProperties"));
    auto create_dev = reinterpret_cast<PFN_vkCreateDevice>(load_i("vkCreateDevice"));
    auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(load_i("vkGetDeviceProcAddr"));

    uint32_t pd_count = 0;
    enum_pds(inst, &pd_count, nullptr);
    if (pd_count == 0) return 1;
    std::vector<VkPhysicalDevice> pds(pd_count);
    enum_pds(inst, &pd_count, pds.data());
    VkPhysicalDevice pd = pds[0];

    uint32_t qf_count = 0;
    get_qfps(pd, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfps(qf_count);
    get_qfps(pd, &qf_count, qfps.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qf = i;
            break;
        }
    }
    if (qf == UINT32_MAX) return 1;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    VkDevice dev = VK_NULL_HANDLE;
    if (create_dev(pd, &dci, nullptr, &dev) != VK_SUCCESS) return 1;

    auto load_d = [&](const char *n) { return gdpa(dev, n); };
    auto destroy_dev = reinterpret_cast<PFN_vkDestroyDevice>(load_d("vkDestroyDevice"));
    auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(load_d("vkGetDeviceQueue"));
    auto create_sm = reinterpret_cast<PFN_vkCreateShaderModule>(load_d("vkCreateShaderModule"));
    auto destroy_sm = reinterpret_cast<PFN_vkDestroyShaderModule>(load_d("vkDestroyShaderModule"));
    auto create_rp = reinterpret_cast<PFN_vkCreateRenderPass>(load_d("vkCreateRenderPass"));
    auto destroy_rp = reinterpret_cast<PFN_vkDestroyRenderPass>(load_d("vkDestroyRenderPass"));
    auto create_pl = reinterpret_cast<PFN_vkCreatePipelineLayout>(load_d("vkCreatePipelineLayout"));
    auto destroy_pl = reinterpret_cast<PFN_vkDestroyPipelineLayout>(load_d("vkDestroyPipelineLayout"));
    auto create_gp = reinterpret_cast<PFN_vkCreateGraphicsPipelines>(load_d("vkCreateGraphicsPipelines"));
    auto destroy_p = reinterpret_cast<PFN_vkDestroyPipeline>(load_d("vkDestroyPipeline"));
    auto create_img = reinterpret_cast<PFN_vkCreateImage>(load_d("vkCreateImage"));
    auto destroy_img = reinterpret_cast<PFN_vkDestroyImage>(load_d("vkDestroyImage"));
    auto get_ireq = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(load_d("vkGetImageMemoryRequirements"));
    auto bind_img = reinterpret_cast<PFN_vkBindImageMemory>(load_d("vkBindImageMemory"));
    auto create_iv = reinterpret_cast<PFN_vkCreateImageView>(load_d("vkCreateImageView"));
    auto destroy_iv = reinterpret_cast<PFN_vkDestroyImageView>(load_d("vkDestroyImageView"));
    auto create_fb = reinterpret_cast<PFN_vkCreateFramebuffer>(load_d("vkCreateFramebuffer"));
    auto destroy_fb = reinterpret_cast<PFN_vkDestroyFramebuffer>(load_d("vkDestroyFramebuffer"));
    auto create_buf = reinterpret_cast<PFN_vkCreateBuffer>(load_d("vkCreateBuffer"));
    auto destroy_buf = reinterpret_cast<PFN_vkDestroyBuffer>(load_d("vkDestroyBuffer"));
    auto get_breq = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(load_d("vkGetBufferMemoryRequirements"));
    auto bind_buf = reinterpret_cast<PFN_vkBindBufferMemory>(load_d("vkBindBufferMemory"));
    auto alloc_mem = reinterpret_cast<PFN_vkAllocateMemory>(load_d("vkAllocateMemory"));
    auto free_mem = reinterpret_cast<PFN_vkFreeMemory>(load_d("vkFreeMemory"));
    auto map_mem = reinterpret_cast<PFN_vkMapMemory>(load_d("vkMapMemory"));
    auto unmap_mem = reinterpret_cast<PFN_vkUnmapMemory>(load_d("vkUnmapMemory"));
    auto create_cmdp = reinterpret_cast<PFN_vkCreateCommandPool>(load_d("vkCreateCommandPool"));
    auto destroy_cmdp = reinterpret_cast<PFN_vkDestroyCommandPool>(load_d("vkDestroyCommandPool"));
    auto alloc_cb = reinterpret_cast<PFN_vkAllocateCommandBuffers>(load_d("vkAllocateCommandBuffers"));
    auto begin_cb = reinterpret_cast<PFN_vkBeginCommandBuffer>(load_d("vkBeginCommandBuffer"));
    auto end_cb = reinterpret_cast<PFN_vkEndCommandBuffer>(load_d("vkEndCommandBuffer"));
    auto cmd_begin_rp = reinterpret_cast<PFN_vkCmdBeginRenderPass>(load_d("vkCmdBeginRenderPass"));
    auto cmd_end_rp = reinterpret_cast<PFN_vkCmdEndRenderPass>(load_d("vkCmdEndRenderPass"));
    auto cmd_bind_p = reinterpret_cast<PFN_vkCmdBindPipeline>(load_d("vkCmdBindPipeline"));
    auto cmd_bind_vb = reinterpret_cast<PFN_vkCmdBindVertexBuffers>(load_d("vkCmdBindVertexBuffers"));
    auto cmd_draw = reinterpret_cast<PFN_vkCmdDraw>(load_d("vkCmdDraw"));
    auto cmd_copy_i2b = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(load_d("vkCmdCopyImageToBuffer"));
    auto q_submit = reinterpret_cast<PFN_vkQueueSubmit>(load_d("vkQueueSubmit"));
    auto q_wait = reinterpret_cast<PFN_vkQueueWaitIdle>(load_d("vkQueueWaitIdle"));

    VkShaderModuleCreateInfo vs_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                   vs_spv.size(), reinterpret_cast<const uint32_t *>(vs_spv.data())};
    VkShaderModuleCreateInfo fs_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                   fs_spv.size(), reinterpret_cast<const uint32_t *>(fs_spv.data())};
    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    if (create_sm(dev, &vs_ci, nullptr, &vs_mod) != VK_SUCCESS ||
        create_sm(dev, &fs_ci, nullptr, &fs_mod) != VK_SUCCESS) {
        return 1;
    }

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (create_rp(dev, &rpci, nullptr, &rp) != VK_SUCCESS) return 1;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (create_pl(dev, &plci, nullptr, &pl) != VK_SUCCESS) return 1;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vb_desc{};
    vb_desc.binding = 0;
    vb_desc.stride = 8u * 4u * sizeof(float);
    vb_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription va_descs[8]{};
    for (uint32_t loc = 0; loc < 8u; ++loc) {
        va_descs[loc].location = loc;
        va_descs[loc].binding = 0;
        va_descs[loc].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        va_descs[loc].offset = loc * 4u * sizeof(float);
    }

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    if (vertex_attrs) {
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &vb_desc;
        vi.vertexAttributeDescriptionCount = 8;
        vi.pVertexAttributeDescriptions = va_descs;
    }

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkViewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {width, height}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb_state{};
    cb_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_state.attachmentCount = 1;
    cb_state.pAttachments = &cba;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb_state;
    gpci.layout = pl;
    gpci.renderPass = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_gp(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_graphics_harness: vkCreateGraphicsPipelines failed\n");
        return 1;
    }

    if (compile_only) {
        destroy_p(dev, pipe, nullptr);
        destroy_pl(dev, pl, nullptr);
        destroy_rp(dev, rp, nullptr);
        destroy_sm(dev, fs_mod, nullptr);
        destroy_sm(dev, vs_mod, nullptr);
        destroy_dev(dev, nullptr);
        destroy_inst(inst, nullptr);
        return 0;
    }

    VkPhysicalDeviceMemoryProperties mem_props{};
    get_mem(pd, &mem_props);

    VkImageCreateInfo img_ci{};
    img_ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.imageType = VK_IMAGE_TYPE_2D;
    img_ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    img_ci.extent = {width, height, 1};
    img_ci.mipLevels = 1;
    img_ci.arrayLayers = 1;
    img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img = VK_NULL_HANDLE;
    if (create_img(dev, &img_ci, nullptr, &img) != VK_SUCCESS) return 1;

    VkMemoryRequirements ireq{};
    get_ireq(dev, img, &ireq);
    uint32_t imt = find_mem_type(mem_props, ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (imt == UINT32_MAX) imt = find_mem_type(mem_props, ireq.memoryTypeBits, 0);
    VkMemoryAllocateInfo imai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, ireq.size, imt};
    VkDeviceMemory img_mem = VK_NULL_HANDLE;
    if (alloc_mem(dev, &imai, nullptr, &img_mem) != VK_SUCCESS) return 1;
    if (bind_img(dev, img, img_mem, 0) != VK_SUCCESS) return 1;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView iv = VK_NULL_HANDLE;
    if (create_iv(dev, &ivci, nullptr, &iv) != VK_SUCCESS) return 1;

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = rp;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &iv;
    fbci.width = width;
    fbci.height = height;
    fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (create_fb(dev, &fbci, nullptr, &fb) != VK_SUCCESS) return 1;

    const size_t fb_bytes = static_cast<size_t>(width) * height * 4;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = fb_bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer readback_buf = VK_NULL_HANDLE;
    if (create_buf(dev, &bci, nullptr, &readback_buf) != VK_SUCCESS) return 1;

    VkMemoryRequirements breq{};
    get_breq(dev, readback_buf, &breq);
    uint32_t bmt = find_mem_type(mem_props, breq.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (bmt == UINT32_MAX) bmt = find_mem_type(mem_props, breq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, breq.size, bmt};
    VkDeviceMemory buf_mem = VK_NULL_HANDLE;
    if (alloc_mem(dev, &bmai, nullptr, &buf_mem) != VK_SUCCESS) return 1;
    if (bind_buf(dev, readback_buf, buf_mem, 0) != VK_SUCCESS) return 1;

    VkCommandPoolCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, qf};
    VkCommandPool cmdp = VK_NULL_HANDLE;
    if (create_cmdp(dev, &cp_ci, nullptr, &cmdp) != VK_SUCCESS) return 1;

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdp,
                                     VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (alloc_cb(dev, &cbai, &cb) != VK_SUCCESS) return 1;

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    begin_cb(cb, &cbbi);

    VkClearValue clear_val{};
    clear_val.color.float32[0] = 0.0f;
    clear_val.color.float32[1] = 0.0f;
    clear_val.color.float32[2] = 0.0f;
    clear_val.color.float32[3] = 1.0f;

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = rp;
    rpbi.framebuffer = fb;
    rpbi.renderArea = {{0, 0}, {width, height}};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear_val;

    VkBuffer vb_buf = VK_NULL_HANDLE;
    VkDeviceMemory vb_mem = VK_NULL_HANDLE;
    if (vertex_attrs) {
        const uint32_t nverts = vertex_count < 6u ? 6u : vertex_count;
        const size_t vb_bytes = static_cast<size_t>(nverts) * 8u * 4u * sizeof(float);
        VkBufferCreateInfo vbci{};
        vbci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        vbci.size = vb_bytes;
        vbci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        if (create_buf(dev, &vbci, nullptr, &vb_buf) != VK_SUCCESS) return 1;
        VkMemoryRequirements vreq{};
        get_breq(dev, vb_buf, &vreq);
        uint32_t vmt = find_mem_type(mem_props, vreq.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vmt == UINT32_MAX) vmt = find_mem_type(mem_props, vreq.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VkMemoryAllocateInfo vmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, vreq.size, vmt};
        if (alloc_mem(dev, &vmai, nullptr, &vb_mem) != VK_SUCCESS) return 1;
        if (bind_buf(dev, vb_buf, vb_mem, 0) != VK_SUCCESS) return 1;
        std::vector<float> vdata(static_cast<size_t>(nverts) * 32u, 0.0f);
        static const float kQuad[6][4] = {
            {-1.0f, -1.0f, 0.0f, 1.0f}, {1.0f, -1.0f, 0.0f, 1.0f}, {-1.0f, 1.0f, 0.0f, 1.0f},
            {1.0f, -1.0f, 0.0f, 1.0f},  {1.0f, 1.0f, 0.0f, 1.0f},  {-1.0f, 1.0f, 0.0f, 1.0f},
        };
        for (uint32_t v = 0; v < nverts; ++v) {
            float *dst = vdata.data() + static_cast<size_t>(v) * 32u;
            const float *q = kQuad[v % 6u];
            dst[0] = q[0]; dst[1] = q[1]; dst[2] = q[2]; dst[3] = q[3];
            for (uint32_t loc = 1; loc < 8u; ++loc) {
                dst[loc * 4 + 0] = 0.25f + 0.1f * static_cast<float>((v + loc) % 5u);
                dst[loc * 4 + 1] = 0.50f + 0.08f * static_cast<float>((v + loc * 2u) % 5u);
                dst[loc * 4 + 2] = 0.75f - 0.1f * static_cast<float>(loc % 4u);
                dst[loc * 4 + 3] = 1.0f;
            }
        }
        void *vptr = nullptr;
        if (map_mem(dev, vb_mem, 0, vb_bytes, 0, &vptr) != VK_SUCCESS || !vptr) return 1;
        std::memcpy(vptr, vdata.data(), vb_bytes);
        unmap_mem(dev, vb_mem);
    }

    cmd_begin_rp(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    cmd_bind_p(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    if (vertex_attrs && cmd_bind_vb && vb_buf != VK_NULL_HANDLE) {
        VkDeviceSize vb_off = 0;
        cmd_bind_vb(cb, 0, 1, &vb_buf, &vb_off);
    }
    cmd_draw(cb, vertex_count, 1, 0, 0);
    cmd_end_rp(cb);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, 1};
    cmd_copy_i2b(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf, 1, &region);
    end_cb(cb);

    VkQueue q = VK_NULL_HANDLE;
    get_queue(dev, qf, 0, &q);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
    if (q_submit(q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || q_wait(q) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_graphics_harness: vkQueueSubmit/WaitIdle failed\n");
        return 1;
    }

    std::vector<uint8_t> pixels(fb_bytes, 0);
    void *ptr = nullptr;
    if (map_mem(dev, buf_mem, 0, fb_bytes, 0, &ptr) != VK_SUCCESS || !ptr) return 1;
    std::memcpy(pixels.data(), ptr, fb_bytes);
    unmap_mem(dev, buf_mem);
    if (!out_bin_path.empty()) {
        if (!write_file(out_bin_path, pixels.data(), pixels.size())) {
            return 2;
        }
    }

    destroy_cmdp(dev, cmdp, nullptr);
    if (vb_buf != VK_NULL_HANDLE) destroy_buf(dev, vb_buf, nullptr);
    if (vb_mem != VK_NULL_HANDLE) free_mem(dev, vb_mem, nullptr);
    destroy_buf(dev, readback_buf, nullptr);
    free_mem(dev, buf_mem, nullptr);
    destroy_fb(dev, fb, nullptr);
    destroy_iv(dev, iv, nullptr);
    destroy_img(dev, img, nullptr);
    free_mem(dev, img_mem, nullptr);
    destroy_p(dev, pipe, nullptr);
    destroy_pl(dev, pl, nullptr);
    destroy_rp(dev, rp, nullptr);
    destroy_sm(dev, fs_mod, nullptr);
    destroy_sm(dev, vs_mod, nullptr);
    destroy_dev(dev, nullptr);
    destroy_inst(inst, nullptr);
    return 0;
}
