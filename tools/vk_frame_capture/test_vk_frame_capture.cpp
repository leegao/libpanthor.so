#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main() {
    const std::string cap_path = "/tmp/test_vk_frame_capture.vkfc";
    const std::string ppm_path = "/tmp/test_vk_frame_capture.ppm";
    std::remove(cap_path.c_str());
    std::remove(ppm_path.c_str());

    setenv("VULKEND_VK_CAPTURE", "1", 1);
    setenv("VULKEND_VK_CAPTURE_FRAME", "0", 1);
    setenv("VULKEND_VK_CAPTURE_OUT", cap_path.c_str(), 1);
    setenv("VK_ADD_IMPLICIT_LAYER_PATH", VKFC_LAYER_DIR, 1);

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "test_vk_frame_capture";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    CHECK(vkCreateInstance(&ici, nullptr, &inst) == VK_SUCCESS);

    uint32_t pcnt = 0;
    vkEnumeratePhysicalDevices(inst, &pcnt, nullptr);
    CHECK(pcnt > 0);
    std::vector<VkPhysicalDevice> pds(pcnt);
    vkEnumeratePhysicalDevices(inst, &pcnt, pds.data());
    VkPhysicalDevice phys = pds[0];
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    CHECK(vkCreateDevice(phys, &dci, nullptr, &dev) == VK_SUCCESS);
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &q);

    constexpr uint32_t kW = 16, kH = 16;
    VkImageCreateInfo img_ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    img_ci.imageType = VK_IMAGE_TYPE_2D;
    img_ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    img_ci.extent = {kW, kH, 1};
    img_ci.mipLevels = 1;
    img_ci.arrayLayers = 1;
    img_ci.samples = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImage img = VK_NULL_HANDLE;
    CHECK(vkCreateImage(dev, &img_ci, nullptr, &img) == VK_SUCCESS);

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(dev, img, &mr);
    uint32_t mt = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i))) { mt = i; break; }
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mt;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem) == VK_SUCCESS);
    CHECK(vkBindImageMemory(dev, img, mem, 0) == VK_SUCCESS);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = 0;
    VkCommandPool cp = VK_NULL_HANDLE;
    CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cp) == VK_SUCCESS);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);

    VkImageMemoryBarrier to_gen{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_gen.srcAccessMask = 0;
    to_gen.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_gen.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_gen.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_gen.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_gen.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_gen.image = img;
    to_gen.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &to_gen);

    VkClearColorValue color{};
    color.float32[0] = 1.0f;
    color.float32[1] = 0.0f;
    color.float32[2] = 0.5f;
    color.float32[3] = 1.0f;
    VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, img, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &rng);

    CHECK(vkEndCommandBuffer(cb) == VK_SUCCESS);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    CHECK(vkQueueWaitIdle(q) == VK_SUCCESS);

    /* Destroy device triggers flush of the captured .vkfc file when no swapchain present occurred. */
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);

    std::ifstream cap_check(cap_path, std::ios::binary | std::ios::ate);
    CHECK(cap_check.good());
    CHECK(static_cast<size_t>(cap_check.tellg()) > 16u);
    cap_check.close();

    /* Replay the captured .vkfc cleanly WITHOUT the capture layer enabled. */
    unsetenv("VULKEND_VK_CAPTURE");
    std::string cmd = std::string(VKFC_REPLAY_BIN) + " --input " + cap_path + " --out " + ppm_path;
    CHECK(std::system(cmd.c_str()) == 0);

    std::ifstream pf(ppm_path, std::ios::binary);
    CHECK(pf.good());
    std::string magic;
    uint32_t w = 0, h = 0, maxv = 0;
    pf >> magic >> w >> h >> maxv;
    pf.get();
    CHECK(magic == "P6" && w == kW && h == kH && maxv == 255);
    uint8_t rgb[3] = {};
    pf.read(reinterpret_cast<char *>(rgb), 3);
    CHECK(rgb[0] == 255u && rgb[1] == 0u && (rgb[2] == 127u || rgb[2] == 128u));

    std::remove(cap_path.c_str());
    std::remove(ppm_path.c_str());
    std::printf("PASS: test_vk_frame_capture round-trip (%ux%u rgb=%u,%u,%u)\n",
                w, h, rgb[0], rgb[1], rgb[2]);
    return 0;
}
