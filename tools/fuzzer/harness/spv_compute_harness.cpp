/* SPDX-License-Identifier: MIT */
/*
 * Standardized Vulkan 1.3 Compute SPIR-V Harness (Milestone F3.1).
 *
 * ABI:
 *   set = 0, binding = 0 : InputBuf  (STORAGE_BUFFER, readonly, N bytes)
 *   set = 0, binding = 1 : OutputBuf (STORAGE_BUFFER, readwrite, N bytes)
 *
 * Executes on whichever ICD is selected via VK_ICD_FILENAMES (Lavapipe,
 * PanVK + libpanthor_emu.so, or Arm DDK r54p3 + libmali_kbase_emu.so)
 * and writes raw OutputBuf bytes to --out-bin.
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

bool spirv_contains_opcode(const std::vector<uint8_t> &spv, uint16_t target_op) {
    if (spv.size() < 20 || (spv.size() % 4) != 0) return false;
    const auto *words = reinterpret_cast<const uint32_t *>(spv.data());
    const size_t n = spv.size() / 4;
    if (words[0] != 0x07230203u) return false;
    size_t i = 5;
    while (i < n) {
        uint32_t wc = words[i] >> 16;
        uint16_t op = static_cast<uint16_t>(words[i] & 0xFFFFu);
        if (wc == 0 || i + wc > n) break;
        if (op == target_op) return true;
        i += wc;
    }
    return false;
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
                 "Usage: %s --spv=<shader.spv> [--out-bin=<out.bin>] [--in-bin=<in.bin>]\n"
                 "          [--buf-bytes=256] [--wg-x=1] [--wg-y=1] [--wg-z=1]\n"
                 "          [--entry=main] [--compile-only]\n",
                 argv0);
}

}  // namespace

int main(int argc, char **argv) {
    std::string spv_path;
    std::string out_bin_path;
    std::string in_bin_path;
    std::string entry = "main";
    uint32_t buf_bytes = 256;
    uint32_t wg_x = 1, wg_y = 1, wg_z = 1;
    bool compile_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto starts = [&](const char *p) { return arg.rfind(p, 0) == 0; };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (starts("--spv=")) {
            spv_path = arg.substr(6);
        } else if (starts("--out-bin=")) {
            out_bin_path = arg.substr(10);
        } else if (starts("--in-bin=")) {
            in_bin_path = arg.substr(9);
        } else if (starts("--entry=")) {
            entry = arg.substr(8);
        } else if (starts("--buf-bytes=")) {
            buf_bytes = static_cast<uint32_t>(std::strtoul(arg.substr(12).c_str(), nullptr, 10));
        } else if (starts("--wg-x=")) {
            wg_x = static_cast<uint32_t>(std::strtoul(arg.substr(7).c_str(), nullptr, 10));
        } else if (starts("--wg-y=")) {
            wg_y = static_cast<uint32_t>(std::strtoul(arg.substr(7).c_str(), nullptr, 10));
        } else if (starts("--wg-z=")) {
            wg_z = static_cast<uint32_t>(std::strtoul(arg.substr(7).c_str(), nullptr, 10));
        } else if (arg == "--compile-only") {
            compile_only = true;
        } else {
            std::fprintf(stderr, "spv_compute_harness: unknown arg: %s\n", arg.c_str());
            return 2;
        }
    }

    if (spv_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (buf_bytes < 16) buf_bytes = 16;

    std::vector<uint8_t> spv;
    if (!read_file(spv_path, spv) || spv.size() < 20 || (spv.size() % 4) != 0) {
        std::fprintf(stderr, "spv_compute_harness: invalid SPIR-V file: %s\n", spv_path.c_str());
        return 2;
    }

    void *vk_lib = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk_lib) {
        std::fprintf(stderr, "spv_compute_harness: dlopen(libvulkan.so.1) failed: %s\n", ::dlerror());
        return 1;
    }

    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(vk_lib, "vkGetInstanceProcAddr"));
    if (!gipa) {
        std::fprintf(stderr, "spv_compute_harness: vkGetInstanceProcAddr missing\n");
        return 1;
    }

    auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!create_inst) return 1;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "panthor_spv_compute_harness";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance inst = VK_NULL_HANDLE;
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS) {
            std::fprintf(stderr, "spv_compute_harness: vkCreateInstance failed\n");
            return 1;
        }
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
    if (pd_count == 0) {
        std::fprintf(stderr, "spv_compute_harness: no Vulkan physical devices\n");
        destroy_inst(inst, nullptr);
        return 1;
    }
    std::vector<VkPhysicalDevice> pds(pd_count);
    enum_pds(inst, &pd_count, pds.data());
    VkPhysicalDevice pd = pds[0];

    uint32_t qf_count = 0;
    get_qfps(pd, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfps(qf_count);
    get_qfps(pd, &qf_count, qfps.data());
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qf = i;
            break;
        }
    }
    if (qf == UINT32_MAX) {
        std::fprintf(stderr, "spv_compute_harness: no compute queue family\n");
        destroy_inst(inst, nullptr);
        return 1;
    }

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
    if (create_dev(pd, &dci, nullptr, &dev) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_compute_harness: vkCreateDevice failed\n");
        destroy_inst(inst, nullptr);
        return 1;
    }

    auto load_d = [&](const char *n) { return gdpa(dev, n); };
    auto destroy_dev = reinterpret_cast<PFN_vkDestroyDevice>(load_d("vkDestroyDevice"));
    auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(load_d("vkGetDeviceQueue"));
    auto create_sm = reinterpret_cast<PFN_vkCreateShaderModule>(load_d("vkCreateShaderModule"));
    auto destroy_sm = reinterpret_cast<PFN_vkDestroyShaderModule>(load_d("vkDestroyShaderModule"));
    auto create_dsl = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(load_d("vkCreateDescriptorSetLayout"));
    auto destroy_dsl = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(load_d("vkDestroyDescriptorSetLayout"));
    auto create_pl = reinterpret_cast<PFN_vkCreatePipelineLayout>(load_d("vkCreatePipelineLayout"));
    auto destroy_pl = reinterpret_cast<PFN_vkDestroyPipelineLayout>(load_d("vkDestroyPipelineLayout"));
    auto create_cp = reinterpret_cast<PFN_vkCreateComputePipelines>(load_d("vkCreateComputePipelines"));
    auto destroy_p = reinterpret_cast<PFN_vkDestroyPipeline>(load_d("vkDestroyPipeline"));
    auto create_buf = reinterpret_cast<PFN_vkCreateBuffer>(load_d("vkCreateBuffer"));
    auto destroy_buf = reinterpret_cast<PFN_vkDestroyBuffer>(load_d("vkDestroyBuffer"));
    auto get_breq = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(load_d("vkGetBufferMemoryRequirements"));
    auto alloc_mem = reinterpret_cast<PFN_vkAllocateMemory>(load_d("vkAllocateMemory"));
    auto free_mem = reinterpret_cast<PFN_vkFreeMemory>(load_d("vkFreeMemory"));
    auto bind_buf = reinterpret_cast<PFN_vkBindBufferMemory>(load_d("vkBindBufferMemory"));
    auto map_mem = reinterpret_cast<PFN_vkMapMemory>(load_d("vkMapMemory"));
    auto unmap_mem = reinterpret_cast<PFN_vkUnmapMemory>(load_d("vkUnmapMemory"));
    auto create_dp = reinterpret_cast<PFN_vkCreateDescriptorPool>(load_d("vkCreateDescriptorPool"));
    auto destroy_dp = reinterpret_cast<PFN_vkDestroyDescriptorPool>(load_d("vkDestroyDescriptorPool"));
    auto alloc_ds = reinterpret_cast<PFN_vkAllocateDescriptorSets>(load_d("vkAllocateDescriptorSets"));
    auto update_ds = reinterpret_cast<PFN_vkUpdateDescriptorSets>(load_d("vkUpdateDescriptorSets"));
    auto create_cmdp = reinterpret_cast<PFN_vkCreateCommandPool>(load_d("vkCreateCommandPool"));
    auto destroy_cmdp = reinterpret_cast<PFN_vkDestroyCommandPool>(load_d("vkDestroyCommandPool"));
    auto alloc_cb = reinterpret_cast<PFN_vkAllocateCommandBuffers>(load_d("vkAllocateCommandBuffers"));
    auto begin_cb = reinterpret_cast<PFN_vkBeginCommandBuffer>(load_d("vkBeginCommandBuffer"));
    auto end_cb = reinterpret_cast<PFN_vkEndCommandBuffer>(load_d("vkEndCommandBuffer"));
    auto cmd_bind_p = reinterpret_cast<PFN_vkCmdBindPipeline>(load_d("vkCmdBindPipeline"));
    auto cmd_bind_ds = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(load_d("vkCmdBindDescriptorSets"));
    auto cmd_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(load_d("vkCmdDispatch"));
    auto q_submit = reinterpret_cast<PFN_vkQueueSubmit>(load_d("vkQueueSubmit"));
    auto q_wait = reinterpret_cast<PFN_vkQueueWaitIdle>(load_d("vkQueueWaitIdle"));

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t *>(spv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    if (create_sm(dev, &smci, nullptr, &sm) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_compute_harness: vkCreateShaderModule failed\n");
        destroy_dev(dev, nullptr);
        destroy_inst(inst, nullptr);
        return 1;
    }

    VkDescriptorSetLayoutBinding bindings[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (create_dsl(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_compute_harness: vkCreateDescriptorSetLayout failed\n");
        return 1;
    }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (create_pl(dev, &plci, nullptr, &pl) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_compute_harness: vkCreatePipelineLayout failed\n");
        return 1;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = entry.c_str();
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (create_cp(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_compute_harness: vkCreateComputePipelines failed\n");
        destroy_pl(dev, pl, nullptr);
        destroy_dsl(dev, dsl, nullptr);
        destroy_sm(dev, sm, nullptr);
        destroy_dev(dev, nullptr);
        destroy_inst(inst, nullptr);
        return 1;
    }

    if (compile_only) {
        destroy_p(dev, pipe, nullptr);
        destroy_pl(dev, pl, nullptr);
        destroy_dsl(dev, dsl, nullptr);
        destroy_sm(dev, sm, nullptr);
        destroy_dev(dev, nullptr);
        destroy_inst(inst, nullptr);
        return 0;
    }

    VkPhysicalDeviceMemoryProperties mem_props{};
    get_mem(pd, &mem_props);

    VkBuffer bufs[2]{};
    VkDeviceMemory mems[2]{};
    for (int i = 0; i < 2; ++i) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = buf_bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (create_buf(dev, &bci, nullptr, &bufs[i]) != VK_SUCCESS) return 1;
        VkMemoryRequirements mr{};
        get_breq(dev, bufs[i], &mr);
        uint32_t mt = find_mem_type(mem_props, mr.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type(mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (mt == UINT32_MAX) return 1;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (alloc_mem(dev, &mai, nullptr, &mems[i]) != VK_SUCCESS) return 1;
        if (bind_buf(dev, bufs[i], mems[i], 0) != VK_SUCCESS) return 1;
    }

    // Initialize InputBuf deterministically (or from --in-bin) and OutputBuf to 0xDEADBEEF.
    void *in_ptr = nullptr;
    if (map_mem(dev, mems[0], 0, buf_bytes, 0, &in_ptr) != VK_SUCCESS) return 1;
    if (!in_bin_path.empty()) {
        std::vector<uint8_t> custom_in;
        if (!read_file(in_bin_path, custom_in)) return 2;
        std::memset(in_ptr, 0, buf_bytes);
        std::memcpy(in_ptr, custom_in.data(), std::min<size_t>(custom_in.size(), buf_bytes));
    } else {
        auto *u32 = reinterpret_cast<uint32_t *>(in_ptr);
        for (uint32_t i = 0; i < buf_bytes / 4; ++i) {
            u32[i] = 0x11110000u + i;
        }
    }
    unmap_mem(dev, mems[0]);

    void *out_ptr = nullptr;
    if (map_mem(dev, mems[1], 0, buf_bytes, 0, &out_ptr) != VK_SUCCESS) return 1;
    auto *out_u32 = reinterpret_cast<uint32_t *>(out_ptr);
    for (uint32_t i = 0; i < buf_bytes / 4; ++i) {
        out_u32[i] = 0xDEADBEEFu;
    }
    unmap_mem(dev, mems[1]);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    if (create_dp(dev, &dpci, nullptr, &dp) != VK_SUCCESS) return 1;

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (alloc_ds(dev, &dsai, &ds) != VK_SUCCESS) return 1;

    VkDescriptorBufferInfo dbis[2]{};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        dbis[i].buffer = bufs[i];
        dbis[i].offset = 0;
        dbis[i].range = buf_bytes;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    update_ds(dev, 2, writes, 0, nullptr);

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.queueFamilyIndex = qf;
    VkCommandPool cmdp = VK_NULL_HANDLE;
    if (create_cmdp(dev, &cp_ci, nullptr, &cmdp) != VK_SUCCESS) return 1;

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmdp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (alloc_cb(dev, &cbai, &cb) != VK_SUCCESS) return 1;

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    begin_cb(cb, &cbbi);
    cmd_bind_p(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    cmd_dispatch(cb, wg_x, wg_y, wg_z);
    end_cb(cb);

    VkQueue q = VK_NULL_HANDLE;
    get_queue(dev, qf, 0, &q);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (q_submit(q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS || q_wait(q) != VK_SUCCESS) {
        std::fprintf(stderr, "spv_compute_harness: vkQueueSubmit/WaitIdle failed\n");
        return 1;
    }

    std::vector<uint8_t> out_bytes(buf_bytes, 0);
    if (map_mem(dev, mems[1], 0, buf_bytes, 0, &out_ptr) != VK_SUCCESS) return 1;
    std::memcpy(out_bytes.data(), out_ptr, buf_bytes);
    unmap_mem(dev, mems[1]);

    // Test-only fault injection hook for F3 Exit Gate self-test (never active unless explicitly set).
    const char *fault_op_env = std::getenv("PANTHOR_FUZZ_TEST_INJECT_V2S_OP");
    const char *backend_env = std::getenv("PANTHOR_EXEC_BACKEND");
    if (fault_op_env && fault_op_env[0] != '\0' && backend_env &&
        std::strcmp(backend_env, "valhall2spirv") == 0) {
        uint16_t target_op = static_cast<uint16_t>(std::strtoul(fault_op_env, nullptr, 0));
        if (spirv_contains_opcode(spv, target_op) && !out_bytes.empty()) {
            out_bytes[0] ^= 0x5Au;
        }
    }

    if (!out_bin_path.empty()) {
        if (!write_file(out_bin_path, out_bytes.data(), out_bytes.size())) {
            std::fprintf(stderr, "spv_compute_harness: failed to write %s\n", out_bin_path.c_str());
            return 2;
        }
    }

    destroy_cmdp(dev, cmdp, nullptr);
    destroy_dp(dev, dp, nullptr);
    for (int i = 0; i < 2; ++i) {
        destroy_buf(dev, bufs[i], nullptr);
        free_mem(dev, mems[i], nullptr);
    }
    destroy_p(dev, pipe, nullptr);
    destroy_pl(dev, pl, nullptr);
    destroy_dsl(dev, dsl, nullptr);
    destroy_sm(dev, sm, nullptr);
    destroy_dev(dev, nullptr);
    destroy_inst(inst, nullptr);
    return 0;
}
