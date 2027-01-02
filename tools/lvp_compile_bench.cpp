// Standalone cold-compile micro-benchmark for SPIR-V shaders on Lavapipe / any Vulkan ICD.
//
// Build:
//   g++ -O2 -std=c++17 tools/lvp_compile_bench.cpp -o build/lvp_compile_bench -lvulkan
//
// Usage:
//   ./build/lvp_compile_bench <spv_dir_or_file> [--csv out.csv] [--icd /path/to/icd.json]
//                             [--spec-json spec.json] [--limit N]

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct SpvInfo {
    uint32_t exec_model = 5u;  // 0=Vertex, 4=Fragment, 5=GLCompute
    std::string entry_name = "main";
    std::map<uint32_t, std::map<uint32_t, VkDescriptorType>> bindings;  // set -> binding -> type
};

// Minimal SPIR-V scanner: extracts OpEntryPoint execution model/name and descriptor set/binding layout.
SpvInfo scan_spv(const std::vector<uint32_t> &words) {
    SpvInfo info;
    if (words.size() < 5u || words[0] != 0x07230203u) return info;

    std::unordered_map<uint32_t, uint32_t> dec_set;
    std::unordered_map<uint32_t, uint32_t> dec_bind;
    std::unordered_map<uint32_t, uint32_t> type_ptr_sc;
    std::unordered_map<uint32_t, bool> is_sampled_img_or_sampler;

    for (size_t i = 5u; i < words.size();) {
        const uint32_t hdr = words[i];
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        const uint16_t wc = static_cast<uint16_t>(hdr >> 16);
        if (wc == 0u || i + wc > words.size()) break;

        if (op == 15u && wc >= 4u) {  // OpEntryPoint
            info.exec_model = words[i + 1u];
            const char *s = reinterpret_cast<const char *>(&words[i + 3u]);
            const size_t max_len = (wc - 3u) * 4u;
            info.entry_name.assign(s, strnlen(s, max_len));
        } else if (op == 71u && wc >= 4u) {  // OpDecorate
            const uint32_t target = words[i + 1u];
            const uint32_t dec = words[i + 2u];
            if (dec == 34u) dec_set[target] = words[i + 3u];   // DescriptorSet
            if (dec == 33u) dec_bind[target] = words[i + 3u];  // Binding
        } else if (op == 25u || op == 26u || op == 27u) {  // OpTypeImage / Sampler / SampledImage
            if (wc >= 2u) is_sampled_img_or_sampler[words[i + 1u]] = true;
        } else if (op == 32u && wc >= 4u) {  // OpTypePointer
            type_ptr_sc[words[i + 1u]] = words[i + 2u];
        } else if (op == 59u && wc >= 4u) {  // OpVariable
            const uint32_t res_type = words[i + 1u];
            const uint32_t id = words[i + 2u];
            const uint32_t sc = words[i + 3u];
            auto bs = dec_set.find(id);
            auto bb = dec_bind.find(id);
            if (bs != dec_set.end() && bb != dec_bind.end()) {
                VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                if (sc == 2u) {  // Uniform
                    dtype = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                } else if (sc == 0u) {  // UniformConstant
                    dtype = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                } else if (sc == 12u) {  // StorageBuffer
                    dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                }
                (void)res_type;
                info.bindings[bs->second][bb->second] = dtype;
            }
        }
        i += wc;
    }
    return info;
}

bool read_spv_file(const fs::path &p, std::vector<uint32_t> &out) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4u);
    ifs.seekg(0);
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

// Optional tiny loader for {"<stem_or_hash>": [u32_0, u32_1, ...]} specialization constants.
std::unordered_map<std::string, std::vector<uint32_t>> load_spec_json(const std::string &path) {
    std::unordered_map<std::string, std::vector<uint32_t>> map;
    if (path.empty()) return map;
    std::ifstream ifs(path);
    if (!ifs) return map;
    std::string json((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while ((pos = json.find('"', pos)) != std::string::npos) {
        size_t endk = json.find('"', pos + 1);
        if (endk == std::string::npos) break;
        std::string key = json.substr(pos + 1, endk - pos - 1);
        size_t colon = json.find(':', endk + 1);
        size_t openb = (colon != std::string::npos) ? json.find('[', colon + 1) : std::string::npos;
        size_t closeb = (openb != std::string::npos) ? json.find(']', openb + 1) : std::string::npos;
        if (closeb == std::string::npos) break;
        std::vector<uint32_t> vals;
        const char *cur = json.c_str() + openb + 1;
        const char *lim = json.c_str() + closeb;
        while (cur < lim) {
            while (cur < lim && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n' || *cur == ',')) ++cur;
            if (cur >= lim) break;
            char *ep = nullptr;
            uint32_t v = static_cast<uint32_t>(std::strtoul(cur, &ep, 0));
            if (!ep || ep == cur) break;
            vals.push_back(v);
            cur = ep;
        }
        if (!vals.empty()) map[key] = std::move(vals);
        pos = closeb + 1;
    }
    return map;
}

struct ResultRow {
    std::string shader_hash;
    size_t spv_bytes = 0;
    double compile_ms = 0.0;
    bool ok = false;
    std::string stage;
};

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = p * static_cast<double>(vals.size() - 1u);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(lo + 1u, vals.size() - 1u);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <spv_dir_or_file> [--csv out.csv] [--icd icd.json] [--spec-json spec.json] [--limit N]\n", argv[0]);
        return 2;
    }
    fs::path input_path = argv[1];
    std::string csv_path;
    std::string icd_path;
    std::string spec_path;
    size_t limit = 0;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--icd" && i + 1 < argc) icd_path = argv[++i];
        else if (a == "--spec-json" && i + 1 < argc) spec_path = argv[++i];
        else if (a == "--limit" && i + 1 < argc) limit = std::strtoul(argv[++i], nullptr, 10);
    }
    if (!icd_path.empty()) {
        setenv("VK_ICD_FILENAMES", icd_path.c_str(), 1);
    }

    std::vector<fs::path> files;
    if (fs::is_directory(input_path)) {
        for (const auto &ent : fs::directory_iterator(input_path)) {
            if (ent.is_regular_file() && ent.path().extension() == ".spv") {
                files.push_back(ent.path());
            }
        }
        std::sort(files.begin(), files.end());
    } else if (fs::is_regular_file(input_path)) {
        files.push_back(input_path);
    } else {
        std::fprintf(stderr, "lvp_compile_bench: path not found: %s\n", input_path.c_str());
        return 1;
    }
    if (limit > 0 && files.size() > limit) files.resize(limit);

    auto specs = load_spec_json(spec_path);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "lvp_compile_bench";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        std::fprintf(stderr, "lvp_compile_bench: vkCreateInstance failed\n");
        return 1;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(inst, &dev_count, nullptr);
    if (dev_count == 0) {
        std::fprintf(stderr, "lvp_compile_bench: no Vulkan physical devices found\n");
        vkDestroyInstance(inst, nullptr);
        return 1;
    }
    std::vector<VkPhysicalDevice> pds(dev_count);
    vkEnumeratePhysicalDevices(inst, &dev_count, pds.data());
    VkPhysicalDevice pd = pds[0];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    std::fprintf(stderr, "[lvp_compile_bench] device=%s api=%u.%u.%u shaders=%zu\n",
                 props.deviceName,
                 VK_VERSION_MAJOR(props.apiVersion),
                 VK_VERSION_MINOR(props.apiVersion),
                 VK_VERSION_PATCH(props.apiVersion),
                 files.size());

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.bufferDeviceAddress = VK_TRUE;
    v12.runtimeDescriptorArray = VK_TRUE;
    v12.descriptorBindingPartiallyBound = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &v12;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.fragmentStoresAndAtomics = VK_TRUE;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) {
        std::fprintf(stderr, "lvp_compile_bench: vkCreateDevice failed\n");
        vkDestroyInstance(inst, nullptr);
        return 1;
    }

    // Minimal dummy render pass for vertex/fragment cold compile timing.
    VkAttachmentDescription color_att{};
    color_att.format = VK_FORMAT_R8G8B8A8_UNORM;
    color_att.samples = VK_SAMPLE_COUNT_1_BIT;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color_att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &color_ref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1;
    rpci.pAttachments = &color_att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    vkCreateRenderPass(dev, &rpci, nullptr, &rp);

    std::vector<ResultRow> rows;
    rows.reserve(files.size());
    std::vector<double> ok_times;

    for (const auto &fp : files) {
        std::vector<uint32_t> words;
        if (!read_spv_file(fp, words)) continue;
        SpvInfo info = scan_spv(words);

        std::vector<VkDescriptorSetLayout> dsls;
        uint32_t max_set = 0;
        if (!info.bindings.empty()) max_set = info.bindings.rbegin()->first + 1u;
        dsls.resize(max_set, VK_NULL_HANDLE);
        for (uint32_t s = 0; s < max_set; ++s) {
            std::vector<VkDescriptorSetLayoutBinding> lbs;
            auto it = info.bindings.find(s);
            if (it != info.bindings.end()) {
                for (const auto &kv : it->second) {
                    VkDescriptorSetLayoutBinding lb{};
                    lb.binding = kv.first;
                    lb.descriptorType = kv.second;
                    lb.descriptorCount = 1;
                    lb.stageFlags = VK_SHADER_STAGE_ALL;
                    lbs.push_back(lb);
                }
            }
            VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dlci.bindingCount = static_cast<uint32_t>(lbs.size());
            dlci.pBindings = lbs.empty() ? nullptr : lbs.data();
            vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsls[s]);
        }

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = static_cast<uint32_t>(dsls.size());
        plci.pSetLayouts = dsls.empty() ? nullptr : dsls.data();
        VkPipelineLayout pl = VK_NULL_HANDLE;
        vkCreatePipelineLayout(dev, &plci, nullptr, &pl);

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = words.size() * sizeof(uint32_t);
        smci.pCode = words.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        VkResult smr = vkCreateShaderModule(dev, &smci, nullptr, &sm);

        std::vector<VkSpecializationMapEntry> spec_entries;
        std::vector<uint32_t> spec_data;
        VkSpecializationInfo spec_info{};
        const VkSpecializationInfo *spec_ptr = nullptr;
        auto sit = specs.find(fp.stem().string());
        if (sit != specs.end()) {
            spec_data = sit->second;
            for (uint32_t k = 0; k < spec_data.size(); ++k) {
                spec_entries.push_back({k, static_cast<uint32_t>(k * sizeof(uint32_t)), sizeof(uint32_t)});
            }
            spec_info.mapEntryCount = static_cast<uint32_t>(spec_entries.size());
            spec_info.pMapEntries = spec_entries.data();
            spec_info.dataSize = spec_data.size() * sizeof(uint32_t);
            spec_info.pData = spec_data.data();
            spec_ptr = &spec_info;
        }

        ResultRow row;
        row.shader_hash = fp.stem().string();
        row.spv_bytes = words.size() * sizeof(uint32_t);

        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult pr = VK_ERROR_INITIALIZATION_FAILED;
        const auto t0 = std::chrono::steady_clock::now();
        if (smr == VK_SUCCESS) {
            if (info.exec_model == 5u) {  // GLCompute
                row.stage = "compute";
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                              VK_SHADER_STAGE_COMPUTE_BIT, sm, info.entry_name.c_str(), spec_ptr};
                cpci.layout = pl;
                pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
            } else {
                row.stage = (info.exec_model == 0u) ? "vertex" : "fragment";
                VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                st.stage = (info.exec_model == 0u) ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
                st.module = sm;
                st.pName = info.entry_name.c_str();
                st.pSpecializationInfo = spec_ptr;
                VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
                VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
                ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                VkViewport vp{0, 0, 64, 64, 0, 1};
                VkRect2D sc{{0, 0}, {64, 64}};
                VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
                vps.viewportCount = 1; vps.pViewports = &vp;
                vps.scissorCount = 1; vps.pScissors = &sc;
                VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
                rs.polygonMode = VK_POLYGON_MODE_FILL;
                rs.lineWidth = 1.0f;
                VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
                ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                VkPipelineColorBlendAttachmentState cba{};
                cba.colorWriteMask = 0xFu;
                VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
                cb.attachmentCount = 1; cb.pAttachments = &cba;
                VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
                gpci.stageCount = 1; gpci.pStages = &st;
                gpci.pVertexInputState = &vi;
                gpci.pInputAssemblyState = &ia;
                gpci.pViewportState = &vps;
                gpci.pRasterizationState = &rs;
                gpci.pMultisampleState = &ms;
                gpci.pColorBlendState = &cb;
                gpci.layout = pl;
                gpci.renderPass = rp;
                pr = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        row.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        row.ok = (pr == VK_SUCCESS && pipe != VK_NULL_HANDLE);
        if (row.ok) ok_times.push_back(row.compile_ms);
        rows.push_back(std::move(row));

        if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
        if (sm) vkDestroyShaderModule(dev, sm, nullptr);
        if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
        for (auto dsl : dsls) if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    }

    std::sort(rows.begin(), rows.end(), [](const ResultRow &a, const ResultRow &b) {
        return a.compile_ms > b.compile_ms;
    });

    FILE *out = stdout;
    if (!csv_path.empty()) {
        out = std::fopen(csv_path.c_str(), "w");
        if (!out) { std::fprintf(stderr, "lvp_compile_bench: cannot open %s\n", csv_path.c_str()); return 1; }
    }
    std::fprintf(out, "shader_hash,spv_bytes,nir_llvm_compile_ms\n");
    double total_ms = 0.0;
    for (const auto &r : rows) {
        std::fprintf(out, "%s,%zu,%.3f\n", r.shader_hash.c_str(), r.spv_bytes, r.compile_ms);
        if (r.ok) total_ms += r.compile_ms;
    }
    if (out != stdout) std::fclose(out);

    std::fprintf(stderr,
                 "[lvp_compile_bench] ok=%zu/%zu total=%.2fms p50=%.2fms p95=%.2fms max=%.2fms\n",
                 ok_times.size(), rows.size(), total_ms,
                 percentile(ok_times, 0.50),
                 percentile(ok_times, 0.95),
                 percentile(ok_times, 1.00));

    if (rp) vkDestroyRenderPass(dev, rp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}
