#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "haven/haven_vulkan.h"
#include "haven/haven_vulkan_shaders.h"
#include "haven/haven_avx2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace haven {

namespace {

// ============================================================================
// Dynamic Vulkan 1.1+ Runtime Loader (Zero link-time Vulkan SDK dependency!)
// ============================================================================

struct VkGlobalApi {
#ifdef _WIN32
    HMODULE lib = nullptr;
#else
    void* lib = nullptr;
#endif
    bool attempted = false;
    bool loaded = false;

    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
};

static std::mutex g_vk_loader_mtx;
static VkGlobalApi g_vk_global;

static bool ensure_vulkan_loaded() {
    std::lock_guard<std::mutex> lk(g_vk_loader_mtx);
    if (g_vk_global.attempted) return g_vk_global.loaded;
    g_vk_global.attempted = true;

#ifdef _WIN32
    g_vk_global.lib = LoadLibraryA("vulkan-1.dll");
    if (!g_vk_global.lib) return false;
    g_vk_global.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<void (*)()>(GetProcAddress(g_vk_global.lib, "vkGetInstanceProcAddr")));
#elif defined(__APPLE__)
    g_vk_global.lib = dlopen("libMoltenVK.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!g_vk_global.lib) g_vk_global.lib = dlopen("libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!g_vk_global.lib) return false;
    g_vk_global.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(g_vk_global.lib, "vkGetInstanceProcAddr"));
#else
    g_vk_global.lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_vk_global.lib) g_vk_global.lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_vk_global.lib) return false;
    g_vk_global.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(g_vk_global.lib, "vkGetInstanceProcAddr"));
#endif

    if (!g_vk_global.vkGetInstanceProcAddr) return false;
    g_vk_global.vkEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        g_vk_global.vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    g_vk_global.vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
        g_vk_global.vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));

    g_vk_global.loaded = (g_vk_global.vkCreateInstance != nullptr);
    return g_vk_global.loaded;
}

struct VkInstFns {
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;

    bool load(VkInstance inst) {
        auto get = [&](const char* name) { return g_vk_global.vkGetInstanceProcAddr(inst, name); };
        vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(get("vkDestroyInstance"));
        vkEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get("vkEnumeratePhysicalDevices"));
        vkGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get("vkGetPhysicalDeviceProperties"));
        vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(get("vkGetPhysicalDeviceMemoryProperties"));
        vkGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(get("vkGetPhysicalDeviceQueueFamilyProperties"));
        vkCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(get("vkCreateDevice"));
        vkGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(get("vkGetDeviceProcAddr"));
        return vkDestroyInstance && vkEnumeratePhysicalDevices && vkGetPhysicalDeviceProperties &&
               vkGetPhysicalDeviceMemoryProperties && vkGetPhysicalDeviceQueueFamilyProperties &&
               vkCreateDevice && vkGetDeviceProcAddr;
    }
};

struct VkDevFns {
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
    PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkCmdFillBuffer vkCmdFillBuffer = nullptr;
    PFN_vkCreateFence vkCreateFence = nullptr;
    PFN_vkDestroyFence vkDestroyFence = nullptr;
    PFN_vkResetFences vkResetFences = nullptr;
    PFN_vkWaitForFences vkWaitForFences = nullptr;

    bool load(const VkInstFns& ifn, VkDevice dev) {
        auto get = [&](const char* name) { return ifn.vkGetDeviceProcAddr(dev, name); };
#define LOAD_DEV(fn) fn = reinterpret_cast<PFN_##fn>(get(#fn)); if (!fn) return false
        LOAD_DEV(vkDestroyDevice);
        LOAD_DEV(vkGetDeviceQueue);
        LOAD_DEV(vkQueueSubmit);
        LOAD_DEV(vkQueueWaitIdle);
        LOAD_DEV(vkDeviceWaitIdle);
        LOAD_DEV(vkCreateBuffer);
        LOAD_DEV(vkDestroyBuffer);
        LOAD_DEV(vkGetBufferMemoryRequirements);
        LOAD_DEV(vkAllocateMemory);
        LOAD_DEV(vkFreeMemory);
        LOAD_DEV(vkBindBufferMemory);
        LOAD_DEV(vkMapMemory);
        LOAD_DEV(vkUnmapMemory);
        LOAD_DEV(vkCreateShaderModule);
        LOAD_DEV(vkDestroyShaderModule);
        LOAD_DEV(vkCreateDescriptorSetLayout);
        LOAD_DEV(vkDestroyDescriptorSetLayout);
        LOAD_DEV(vkCreatePipelineLayout);
        LOAD_DEV(vkDestroyPipelineLayout);
        LOAD_DEV(vkCreateComputePipelines);
        LOAD_DEV(vkDestroyPipeline);
        LOAD_DEV(vkCreateDescriptorPool);
        LOAD_DEV(vkDestroyDescriptorPool);
        LOAD_DEV(vkAllocateDescriptorSets);
        LOAD_DEV(vkResetDescriptorPool);
        LOAD_DEV(vkUpdateDescriptorSets);
        LOAD_DEV(vkCreateCommandPool);
        LOAD_DEV(vkDestroyCommandPool);
        LOAD_DEV(vkAllocateCommandBuffers);
        LOAD_DEV(vkResetCommandBuffer);
        LOAD_DEV(vkBeginCommandBuffer);
        LOAD_DEV(vkEndCommandBuffer);
        LOAD_DEV(vkCmdBindPipeline);
        LOAD_DEV(vkCmdBindDescriptorSets);
        LOAD_DEV(vkCmdPushConstants);
        LOAD_DEV(vkCmdDispatch);
        LOAD_DEV(vkCmdPipelineBarrier);
        LOAD_DEV(vkCmdCopyBuffer);
        LOAD_DEV(vkCmdFillBuffer);
        LOAD_DEV(vkCreateFence);
        LOAD_DEV(vkDestroyFence);
        LOAD_DEV(vkResetFences);
        LOAD_DEV(vkWaitForFences);
#undef LOAD_DEV
        return true;
    }
};

static const char* vendor_name_from_id(uint32_t vid) {
    switch (vid) {
        case 0x1002: return "AMD";
        case 0x10DE: return "NVIDIA";
        case 0x8086: return "Intel";
        case 0x106B: return "Apple";
        case 0x5143: return "Qualcomm";
        case 0x13B5: return "ARM";
        default:     return "VulkanGPU";
    }
}

struct ProbedVkDevice {
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    uint32_t compute_queue_family = UINT32_MAX;
    uint64_t device_local_vram = 0;
    int priority = 0; // 3=Discrete, 2=Integrated, 1=Virtual, 0=Other
};

static bool create_probe_instance(VkInstance& out_inst, VkInstFns& out_ifn) {
    if (!ensure_vulkan_loaded()) return false;
    uint32_t api_ver = VK_API_VERSION_1_1;
    if (g_vk_global.vkEnumerateInstanceVersion) {
        uint32_t v = 0;
        if (g_vk_global.vkEnumerateInstanceVersion(&v) == VK_SUCCESS) {
            api_ver = std::min(v, static_cast<uint32_t>(VK_API_VERSION_1_3));
        }
    }
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "haven.cpp";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "HavenVulkanCompute";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = api_ver;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (g_vk_global.vkCreateInstance(&ici, nullptr, &out_inst) != VK_SUCCESS || out_inst == VK_NULL_HANDLE) {
        return false;
    }
    if (!out_ifn.load(out_inst)) {
        if (out_ifn.vkDestroyInstance) out_ifn.vkDestroyInstance(out_inst, nullptr);
        out_inst = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static std::vector<ProbedVkDevice> enumerate_compute_devices(VkInstance inst, const VkInstFns& ifn) {
    std::vector<ProbedVkDevice> out;
    uint32_t count = 0;
    if (ifn.vkEnumeratePhysicalDevices(inst, &count, nullptr) != VK_SUCCESS || count == 0) return out;
    std::vector<VkPhysicalDevice> phys(count);
    if (ifn.vkEnumeratePhysicalDevices(inst, &count, phys.data()) != VK_SUCCESS) return out;

    for (VkPhysicalDevice pd : phys) {
        ProbedVkDevice info;
        info.phys = pd;
        ifn.vkGetPhysicalDeviceProperties(pd, &info.props);
        ifn.vkGetPhysicalDeviceMemoryProperties(pd, &info.mem);

        uint32_t qf_cnt = 0;
        ifn.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        ifn.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());

        // Prefer dedicated compute queue or graphics+compute queue
        uint32_t fallback_qf = UINT32_MAX;
        for (uint32_t q = 0; q < qf_cnt; ++q) {
            if (qfs[q].queueCount == 0) continue;
            if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                if ((qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    info.compute_queue_family = q;
                    break;
                }
                if (fallback_qf == UINT32_MAX) fallback_qf = q;
            }
        }
        if (info.compute_queue_family == UINT32_MAX) info.compute_queue_family = fallback_qf;
        if (info.compute_queue_family == UINT32_MAX) continue;

        for (uint32_t h = 0; h < info.mem.memoryHeapCount; ++h) {
            if ((info.mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                info.device_local_vram += info.mem.memoryHeaps[h].size;
            }
        }
        if (info.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) info.priority = 3;
        else if (info.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) info.priority = 2;
        else if (info.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) info.priority = 1;
        else info.priority = 0;

        out.push_back(info);
    }

    // Sort discrete GPUs first, then by largest VRAM so RX 9070 XT is always device 0!
    std::stable_sort(out.begin(), out.end(), [](const ProbedVkDevice& a, const ProbedVkDevice& b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.device_local_vram > b.device_local_vram;
    });
    return out;
}

// ============================================================================
// Push Constant Structs (Exact 1:1 Match with shaders/vulkan/*.comp)
// ============================================================================

struct PcGemv {
    uint32_t N;
    uint32_t K;
    uint32_t S;
    uint32_t row_bytes;
    uint32_t w_byte_off;
    uint32_t has_bias;
    float    out_scale;
    uint32_t _pad;
};
static_assert(sizeof(PcGemv) == 32);

struct PcEmbed {
    uint32_t qtype;
    uint32_t K;
    uint32_t vocab_size;
    uint32_t row_bytes;
    uint32_t ids_offset;
    float    scale;
};
static_assert(sizeof(PcEmbed) == 24);

struct PcRmsNorm {
    uint32_t D;
    uint32_t has_weight;
    uint32_t x_offset;
    uint32_t out_offset;
    float    eps;
    float    extra_scale;
};
static_assert(sizeof(PcRmsNorm) == 24);

struct PcFwht {
    uint32_t block_size;
};
static_assert(sizeof(PcFwht) == 4);

struct PcRopeKv {
    uint32_t S;
    uint32_t use_dev_pos;
    int32_t  start_pos_val;
    int32_t  max_seq_len;
    uint32_t H;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t rope_dim;
    uint32_t neox_style;
    float    freq_base;
    float    freq_scale;
    uint32_t freq_factors_len;
    uint32_t has_kv;
    uint32_t k_eq_v;
};
static_assert(sizeof(PcRopeKv) == 56);

struct PcGqaAttn {
    uint32_t S;
    uint32_t use_dev_pos;
    int32_t  start_pos_val;
    int32_t  max_seq_len;
    uint32_t H;
    uint32_t Hkv;
    uint32_t HD;
    int32_t  swa_win;
    uint32_t is_swa;
    float    attn_scale;
    float    attn_softcap;
    uint32_t has_bidir;
};
static_assert(sizeof(PcGqaAttn) == 48);

struct PcElem {
    uint32_t op;
    uint32_t N;
    uint32_t L;
    uint32_t layer;
    float    p0;
    uint32_t a_off;
    uint32_t b_off;
};
static_assert(sizeof(PcElem) == 28);

struct PcArgmax {
    uint32_t count;
    uint32_t stage;
};
static_assert(sizeof(PcArgmax) == 8);

// ============================================================================
// GPU Buffer, Pipeline & Layer Descriptors
// ============================================================================

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory dedicated_mem = VK_NULL_HANDLE; // non-null only for host-visible buffers
    void* mapped = nullptr;
    size_t size = 0;
    bool valid() const { return buffer != VK_NULL_HANDLE && size > 0; }
};

struct VkSlab {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t mem_type = 0;
    size_t capacity = 0;
    size_t offset = 0;
};

struct VkPipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t binding_count = 0;
};

struct VkTensor {
    VkBuf buf;
    QuantType type = QuantType::F32;
    int rows = 0;
    int cols = 0;
    size_t row_bytes = 0;
    size_t size_bytes = 0;
    bool valid() const { return buf.valid() && rows > 0 && cols > 0; }
};

struct VkLayer {
    int F_hid = 0;
    int q_dim = 0;
    int kv_dim = 0;
    int head_dim = 0;
    int n_kv_heads = 0;
    bool is_swa = false;
    bool has_kv = true;
    bool k_eq_v = false;
    int kv_source_layer = 0;
    float layer_output_scale = 1.0f;

    VkTensor attn_q, attn_k, attn_v, attn_output;
    VkBuf d_attn_q_bias, d_attn_k_bias, d_attn_v_bias;
    VkBuf d_attn_norm, d_attn_q_norm, d_attn_k_norm, d_post_attn_norm;

    VkTensor ffn_gate, ffn_up, ffn_down;
    VkBuf d_ffn_norm, d_post_ffn_norm;

    VkTensor inp_gate, proj;
    VkBuf d_post_norm;

    VkBuf d_k_cache, d_v_cache;
    size_t kv_bytes = 0;
};

static size_t align_up(size_t v, size_t a) {
    if (a <= 1) return v;
    return (v + a - 1) & ~(a - 1);
}

static bool get_gemv_spv(QuantType qt, const uint32_t*& out_words, size_t& out_count) {
    using namespace vk_spv;
    switch (qt) {
        case QuantType::IQ4_XS: out_words = k_gemv_iq4_xs; out_count = sizeof(k_gemv_iq4_xs) / 4; return true;
        case QuantType::Q6_K:   out_words = k_gemv_q6_k;   out_count = sizeof(k_gemv_q6_k) / 4;   return true;
        case QuantType::Q5_K:   out_words = k_gemv_q5_k;   out_count = sizeof(k_gemv_q5_k) / 4;   return true;
        case QuantType::Q4_K:   out_words = k_gemv_q4_k;   out_count = sizeof(k_gemv_q4_k) / 4;   return true;
        case QuantType::IQ4_NL: out_words = k_gemv_iq4_nl; out_count = sizeof(k_gemv_iq4_nl) / 4; return true;
        case QuantType::Q8_0:   out_words = k_gemv_q8_0;   out_count = sizeof(k_gemv_q8_0) / 4;   return true;
        case QuantType::Q5_1:   out_words = k_gemv_q5_1;   out_count = sizeof(k_gemv_q5_1) / 4;   return true;
        case QuantType::Q5_0:   out_words = k_gemv_q5_0;   out_count = sizeof(k_gemv_q5_0) / 4;   return true;
        case QuantType::Q4_0:   out_words = k_gemv_q4_0;   out_count = sizeof(k_gemv_q4_0) / 4;   return true;
        case QuantType::BF16:   out_words = k_gemv_bf16;   out_count = sizeof(k_gemv_bf16) / 4;   return true;
        case QuantType::F16:    out_words = k_gemv_f16;    out_count = sizeof(k_gemv_f16) / 4;    return true;
        case QuantType::F32:    out_words = k_gemv_f32;    out_count = sizeof(k_gemv_f32) / 4;    return true;
        default: return false;
    }
}

} // namespace

// ============================================================================
// HavenVulkanEngine::Impl
// ============================================================================

struct HavenVulkanEngine::Impl {
    VkInstance inst = VK_NULL_HANDLE;
    VkInstFns ifn{};
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint32_t qf_idx = 0;

    VkDevice dev = VK_NULL_HANDLE;
    VkDevFns dfn{};
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkCommandBuffer transfer_cb = VK_NULL_HANDLE;
    VkCommandBuffer prefill_cb = VK_NULL_HANDLE;
    VkCommandBuffer decode_cb_argmax = VK_NULL_HANDLE;
    VkCommandBuffer decode_cb_logits = VK_NULL_HANDLE;
    bool decode_cb_argmax_ready = false;
    bool decode_cb_logits_ready = false;

    VkDescriptorPool decode_desc_pool = VK_NULL_HANDLE;
    VkDescriptorPool prefill_desc_pool = VK_NULL_HANDLE;

    // Compute pipelines
    std::unordered_map<uint32_t, VkPipe> gemv_pipes;
    VkPipe p_embed{};
    VkPipe p_rmsnorm{};
    VkPipe p_fwht{};
    VkPipe p_rope{};
    VkPipe p_gqa{};
    VkPipe p_elem{};
    VkPipe p_argmax{};

    // Memory & buffers
    std::vector<VkSlab> vram_slabs;
    std::vector<VkBuffer> all_device_buffers;
    std::vector<VkBuf> all_host_buffers;

    // Reusable 64 MiB host-visible staging buffer for weight uploads & multimodal embeddings
    VkBuf staging_buf;
    size_t staging_cap = 64ULL * 1024ULL * 1024ULL;

    // Model state
    ModelConfig mc{};
    std::vector<VkLayer> layers;
    VkTensor tok_emb;
    VkTensor lm_head;
    VkTensor pl_tok_emb;
    const TensorDesc* h_pl_tok_emb = nullptr;
    VkTensor pl_model_proj;
    VkBuf d_pl_proj_norm;
    VkBuf d_out_norm;
    VkBuf d_rope_freqs;
    int rope_freqs_len = 0;

    bool has_pleias = false;
    bool tied_emb = true;
    bool host_resident_pleias = false;
    bool reuse_decode_cb = true;
    int max_F = 0;
    int max_q_dim = 0;
    int max_kv_dim = 0;
    int max_S = 128;
    int max_seq_len_runtime = 2048;

    // Device scratch buffers
    VkBuf d_dummy;
    VkBuf d_x, d_norm, d_q, d_k, d_v, d_attn_h, d_attn_o;
    VkBuf d_ffn_g, d_ffn_u, d_ffn_d;
    VkBuf d_pl_emb, d_pl_proj, d_pl_gate, d_pl_out;
    VkBuf d_logits, d_am_vals, d_am_idx, d_am_out;

    // Host-visible coherent I/O buffers (zero staging overhead on S=1 decode!)
    VkBuf h_step_args;   // uint32[2] = {token, pos}
    VkBuf h_tok_ids;     // uint32[max_S]
    VkBuf h_pl_tok_ids;  // uint32[max_S]
    VkBuf h_bidir_end;   // int32[max_S]
    VkBuf h_pl_stage;    // float[max_S * L * 256] (only when host_resident_pleias)
    VkBuf h_am_out;      // uint32[1]
    VkBuf h_logits;      // float[vocab_size]

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags prefer = 0) const {
        if (prefer != 0) {
            for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
                if ((type_bits & (1u << i)) != 0 && (mem_props.memoryTypes[i].propertyFlags & (req | prefer)) == (req | prefer)) {
                    return i;
                }
            }
        }
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) != 0 && (mem_props.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool alloc_device_buf(size_t bytes, VkBufferUsageFlags usage, VkBuf& out, size_t& counter, std::string& err) {
        const size_t padded = align_up(std::max<size_t>(bytes, 16), 16);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = padded;
        bci.usage = usage | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        if (dfn.vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) {
            err = "vkCreateBuffer failed (" + std::to_string(padded) + " bytes)";
            return false;
        }
        VkMemoryRequirements req{};
        dfn.vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) {
            dfn.vkDestroyBuffer(dev, buf, nullptr);
            err = "No DEVICE_LOCAL Vulkan memory type available";
            return false;
        }

        // Sub-allocate from 256 MiB slabs (or dedicated slab for huge buffers > 256 MiB)
        VkDeviceMemory chosen_mem = VK_NULL_HANDLE;
        size_t chosen_off = 0;
        const size_t kSlabSize = 256ULL * 1024ULL * 1024ULL;

        if (req.size <= kSlabSize) {
            for (auto& sl : vram_slabs) {
                if (sl.mem_type != mt) continue;
                size_t aligned = align_up(sl.offset, static_cast<size_t>(req.alignment));
                if (aligned + static_cast<size_t>(req.size) <= sl.capacity) {
                    chosen_mem = sl.mem;
                    chosen_off = aligned;
                    sl.offset = aligned + static_cast<size_t>(req.size);
                    break;
                }
            }
        }

        if (chosen_mem == VK_NULL_HANDLE) {
            size_t cap = std::max(kSlabSize, static_cast<size_t>(req.size));
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = cap;
            mai.memoryTypeIndex = mt;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            if (dfn.vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
                // Retry with exact size if 256 MiB slab was slightly over remaining VRAM
                mai.allocationSize = req.size;
                cap = static_cast<size_t>(req.size);
                if (dfn.vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
                    dfn.vkDestroyBuffer(dev, buf, nullptr);
                    err = "vkAllocateMemory failed for " + std::to_string(cap / (1024 * 1024)) + " MiB DEVICE_LOCAL VRAM";
                    return false;
                }
            }
            VkSlab sl{};
            sl.mem = mem;
            sl.mem_type = mt;
            sl.capacity = cap;
            sl.offset = static_cast<size_t>(req.size);
            vram_slabs.push_back(sl);
            chosen_mem = mem;
            chosen_off = 0;
        }

        if (dfn.vkBindBufferMemory(dev, buf, chosen_mem, chosen_off) != VK_SUCCESS) {
            dfn.vkDestroyBuffer(dev, buf, nullptr);
            err = "vkBindBufferMemory failed";
            return false;
        }
        all_device_buffers.push_back(buf);
        out.buffer = buf;
        out.dedicated_mem = VK_NULL_HANDLE;
        out.mapped = nullptr;
        out.size = padded;
        counter += padded;
        return true;
    }

    bool alloc_host_buf(size_t bytes, VkBufferUsageFlags usage, VkBuf& out, std::string& err, bool prefer_cached = false) {
        const size_t padded = align_up(std::max<size_t>(bytes, 16), 16);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = padded;
        bci.usage = usage | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        if (dfn.vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) {
            err = "vkCreateBuffer (host) failed";
            return false;
        }
        VkMemoryRequirements req{};
        dfn.vkGetBufferMemoryRequirements(dev, buf, &req);
        VkMemoryPropertyFlags req_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryPropertyFlags pref_flags = prefer_cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
        uint32_t mt = find_mem_type(req.memoryTypeBits, req_flags, pref_flags);
        if (mt == UINT32_MAX) {
            dfn.vkDestroyBuffer(dev, buf, nullptr);
            err = "No HOST_VISIBLE|HOST_COHERENT Vulkan memory type available";
            return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (dfn.vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
            dfn.vkDestroyBuffer(dev, buf, nullptr);
            err = "vkAllocateMemory (host) failed";
            return false;
        }
        if (dfn.vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) {
            dfn.vkFreeMemory(dev, mem, nullptr);
            dfn.vkDestroyBuffer(dev, buf, nullptr);
            err = "vkBindBufferMemory (host) failed";
            return false;
        }
        void* ptr = nullptr;
        if (dfn.vkMapMemory(dev, mem, 0, padded, 0, &ptr) != VK_SUCCESS || !ptr) {
            dfn.vkFreeMemory(dev, mem, nullptr);
            dfn.vkDestroyBuffer(dev, buf, nullptr);
            err = "vkMapMemory failed";
            return false;
        }
        out.buffer = buf;
        out.dedicated_mem = mem;
        out.mapped = ptr;
        out.size = padded;
        all_host_buffers.push_back(out);
        return true;
    }

    bool submit_and_wait(VkCommandBuffer cb, std::string& err) {
        if (dfn.vkResetFences(dev, 1, &fence) != VK_SUCCESS) {
            err = "vkResetFences failed";
            return false;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if (dfn.vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) {
            err = "vkQueueSubmit failed";
            return false;
        }
        VkResult wr = dfn.vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        if (wr != VK_SUCCESS) {
            err = "vkWaitForFences failed (VkResult=" + std::to_string(static_cast<int>(wr)) + ")";
            return false;
        }
        return true;
    }

    bool upload_bytes_to_device(const void* src, size_t bytes, const VkBuf& dst, std::string& err) {
        const auto* p = static_cast<const uint8_t*>(src);
        size_t off = 0;
        while (off < bytes) {
            const size_t chunk = std::min(staging_cap, bytes - off);
            std::memcpy(staging_buf.mapped, p + off, chunk);

            dfn.vkResetCommandBuffer(transfer_cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            dfn.vkBeginCommandBuffer(transfer_cb, &bi);

            VkBufferCopy copy{};
            copy.srcOffset = 0;
            copy.dstOffset = off;
            copy.size = chunk;
            dfn.vkCmdCopyBuffer(transfer_cb, staging_buf.buffer, dst.buffer, 1, &copy);

            dfn.vkEndCommandBuffer(transfer_cb);
            if (!submit_and_wait(transfer_cb, err)) return false;
            off += chunk;
        }
        return true;
    }

    bool upload_raw_tensor(const TensorDesc* td, int rows, int cols, VkTensor& out, size_t& weight_bytes, std::string& err) {
        if (!td || !td->data || rows <= 0 || cols <= 0) {
            out = {};
            return true;
        }
        const uint32_t* dummy_spv = nullptr;
        size_t dummy_cnt = 0;
        if (!get_gemv_spv(td->type, dummy_spv, dummy_cnt)) {
            err = "Unsupported GGUF QuantType=" + std::to_string(static_cast<int>(td->type)) + " in Vulkan backend for " + td->name;
            return false;
        }
        const size_t rb = Avx2Math::row_bytes(td->type, cols);
        if (rb == 0) {
            err = "Invalid row_bytes for tensor " + td->name;
            return false;
        }
        const size_t need_bytes = static_cast<size_t>(rows) * rb;
        if (td->size_bytes > 0 && need_bytes > td->size_bytes) {
            err = "Tensor " + td->name + " byte size mismatch";
            return false;
        }
        if (need_bytes + 16 > props.limits.maxStorageBufferRange) {
            err = "Tensor " + td->name + " (" + std::to_string(need_bytes / (1024 * 1024)) +
                  " MiB) exceeds Vulkan maxStorageBufferRange (" +
                  std::to_string(props.limits.maxStorageBufferRange / (1024 * 1024)) + " MiB)";
            return false;
        }
        // Ensure we have a compiled compute pipeline for this QuantType
        if (gemv_pipes.find(static_cast<uint32_t>(td->type)) == gemv_pipes.end()) {
            const uint32_t* spv = nullptr;
            size_t spv_cnt = 0;
            get_gemv_spv(td->type, spv, spv_cnt);
            VkPipe pipe{};
            if (!create_compute_pipeline(spv, spv_cnt, 4, sizeof(PcGemv), pipe, err)) return false;
            gemv_pipes[static_cast<uint32_t>(td->type)] = pipe;
        }

        if (!alloc_device_buf(need_bytes + 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out.buf, weight_bytes, err)) {
            err = "VRAM alloc failed for " + td->name + ": " + err;
            return false;
        }
        if (!upload_bytes_to_device(td->data, need_bytes, out.buf, err)) {
            err = "VRAM upload failed for " + td->name + ": " + err;
            return false;
        }
        out.type = td->type;
        out.rows = rows;
        out.cols = cols;
        out.row_bytes = rb;
        out.size_bytes = need_bytes;
        return true;
    }

    bool upload_f32_1d(const TensorDesc* td, int count, float fallback, VkBuf& out, size_t& weight_bytes, std::string& err) {
        std::vector<float> host(static_cast<size_t>(count), fallback);
        if (td && td->data) {
            if (td->type == QuantType::F32 && (td->size_bytes == 0 || td->size_bytes >= static_cast<size_t>(count) * sizeof(float))) {
                std::memcpy(host.data(), td->data, static_cast<size_t>(count) * sizeof(float));
            } else {
                Avx2Math::dequantize_row(host.data(), *td, 0, count);
            }
        }
        const size_t bytes = static_cast<size_t>(count) * sizeof(float);
        if (!alloc_device_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, out, weight_bytes, err)) return false;
        return upload_bytes_to_device(host.data(), bytes, out, err);
    }

    bool create_compute_pipeline(const uint32_t* spv_words, size_t word_count,
                                 uint32_t num_bindings, uint32_t push_const_size,
                                 VkPipe& out, std::string& err) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[i].pImmutableSamplers = nullptr;
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = num_bindings;
        dsl_ci.pBindings = bindings.data();
        if (dfn.vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &out.dsl) != VK_SUCCESS) {
            err = "vkCreateDescriptorSetLayout failed";
            return false;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = push_const_size;

        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &out.dsl;
        pl_ci.pushConstantRangeCount = push_const_size > 0 ? 1 : 0;
        pl_ci.pPushConstantRanges = push_const_size > 0 ? &pcr : nullptr;
        if (dfn.vkCreatePipelineLayout(dev, &pl_ci, nullptr, &out.layout) != VK_SUCCESS) {
            err = "vkCreatePipelineLayout failed";
            return false;
        }

        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = word_count * sizeof(uint32_t);
        sm_ci.pCode = spv_words;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (dfn.vkCreateShaderModule(dev, &sm_ci, nullptr, &sm) != VK_SUCCESS) {
            err = "vkCreateShaderModule failed";
            return false;
        }

        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = sm;
        cp_ci.stage.pName = "main";
        cp_ci.layout = out.layout;

        VkResult pr = dfn.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out.pipe);
        dfn.vkDestroyShaderModule(dev, sm, nullptr);
        if (pr != VK_SUCCESS) {
            err = "vkCreateComputePipelines failed (VkResult=" + std::to_string(static_cast<int>(pr)) + ")";
            return false;
        }
        out.binding_count = num_bindings;
        return true;
    }

    void destroy_pipeline(VkPipe& p) {
        if (p.pipe) { dfn.vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.layout) { dfn.vkDestroyPipelineLayout(dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dsl) { dfn.vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    }

    // Command buffer recording helpers
    void cmd_barrier_compute(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_barrier_transfer_to_compute(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_barrier_compute_to_transfer(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_barrier_transfer_to_host(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        dfn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    VkDescriptorSet alloc_and_update_ds(VkDescriptorPool pool, const VkPipe& pipe, const VkBuffer* bufs, uint32_t count) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &pipe.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (dfn.vkAllocateDescriptorSets(dev, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;

        VkDescriptorBufferInfo bis[8]{};
        VkWriteDescriptorSet ws[8]{};
        for (uint32_t i = 0; i < count; ++i) {
            bis[i].buffer = (bufs[i] != VK_NULL_HANDLE) ? bufs[i] : d_dummy.buffer;
            bis[i].offset = 0;
            bis[i].range = VK_WHOLE_SIZE;

            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds;
            ws[i].dstBinding = i;
            ws[i].descriptorCount = 1;
            ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bis[i];
        }
        dfn.vkUpdateDescriptorSets(dev, count, ws, 0, nullptr);
        return ds;
    }

    template <typename PushT>
    void cmd_dispatch_op(VkCommandBuffer cb, VkDescriptorPool pool, const VkPipe& pipe,
                         const VkBuffer* bufs, uint32_t nbufs,
                         const PushT& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        VkDescriptorSet ds = alloc_and_update_ds(pool, pipe, bufs, nbufs);
        dfn.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
        dfn.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
        dfn.vkCmdPushConstants(cb, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushT), &pc);
        dfn.vkCmdDispatch(cb, gx, gy, gz);
    }

    void cmd_linear(VkCommandBuffer cb, VkDescriptorPool pool, const VkTensor& W, const VkBuf& bias,
                    const VkBuf& X, const VkBuf& Y, int S, float out_scale = 1.0f) {
        const auto& pipe = gemv_pipes.at(static_cast<uint32_t>(W.type));
        VkBuffer bufs[4] = { W.buf.buffer, X.buffer, bias.valid() ? bias.buffer : d_dummy.buffer, Y.buffer };
        PcGemv pc{};
        pc.N = static_cast<uint32_t>(W.rows);
        pc.K = static_cast<uint32_t>(W.cols);
        pc.S = static_cast<uint32_t>(S);
        pc.row_bytes = static_cast<uint32_t>(W.row_bytes);
        pc.w_byte_off = 0;
        pc.has_bias = bias.valid() ? 1u : 0u;
        pc.out_scale = out_scale;
        pc._pad = 0;
        cmd_dispatch_op(cb, pool, pipe, bufs, 4, pc, (pc.N + 3u) >> 2u, (pc.S + 3u) >> 2u, 1u);
    }

    void cmd_embed(VkCommandBuffer cb, VkDescriptorPool pool, const VkTensor& tbl,
                   const VkBuf& ids_buf, int S, int vocab_size, const VkBuf& out_buf, float scale) {
        VkBuffer bufs[3] = { tbl.buf.buffer, ids_buf.buffer, out_buf.buffer };
        PcEmbed pc{};
        pc.qtype = static_cast<uint32_t>(tbl.type);
        pc.K = static_cast<uint32_t>(tbl.cols);
        pc.vocab_size = static_cast<uint32_t>(vocab_size);
        pc.row_bytes = static_cast<uint32_t>(tbl.row_bytes);
        pc.ids_offset = 0;
        pc.scale = scale;
        cmd_dispatch_op(cb, pool, p_embed, bufs, 3, pc, (pc.K + 255u) >> 8u, static_cast<uint32_t>(S), 1u);
    }

    void cmd_rmsnorm(VkCommandBuffer cb, VkDescriptorPool pool, const VkBuf& X, const VkBuf& W,
                     const VkBuf& Out, int num_rows, int D, float eps, uint32_t x_off = 0, float extra_scale = 1.0f) {
        VkBuffer bufs[3] = { X.buffer, W.valid() ? W.buffer : d_dummy.buffer, Out.buffer };
        PcRmsNorm pc{};
        pc.D = static_cast<uint32_t>(D);
        pc.has_weight = W.valid() ? 1u : 0u;
        pc.x_offset = x_off;
        pc.out_offset = 0;
        pc.eps = eps;
        pc.extra_scale = extra_scale;
        cmd_dispatch_op(cb, pool, p_rmsnorm, bufs, 3, pc, static_cast<uint32_t>(num_rows), 1u, 1u);
    }

    void cmd_fwht(VkCommandBuffer cb, VkDescriptorPool pool, const VkBuf& buf, int total_elems, int block_size) {
        if (block_size <= 1 || block_size > 512 || (block_size & (block_size - 1)) != 0 || (total_elems % block_size) != 0) return;
        VkBuffer bufs[1] = { buf.buffer };
        PcFwht pc{ static_cast<uint32_t>(block_size) };
        cmd_dispatch_op(cb, pool, p_fwht, bufs, 1, pc, static_cast<uint32_t>(total_elems / block_size), 1u, 1u);
    }

    void cmd_elem(VkCommandBuffer cb, VkDescriptorPool pool, uint32_t op, const VkBuf& A, const VkBuf& B,
                  uint32_t N, uint32_t L = 0, uint32_t layer = 0, float p0 = 0.0f) {
        VkBuffer bufs[2] = { A.buffer, B.valid() ? B.buffer : d_dummy.buffer };
        PcElem pc{ op, N, L, layer, p0, 0, 0 };
        cmd_dispatch_op(cb, pool, p_elem, bufs, 2, pc, (N + 255u) >> 8u, 1u, 1u);
    }

    // Core Transformer Graph Recorder (100% identical math order to haven_cuda.cu!)
    void record_transformer_body(VkCommandBuffer cb, VkDescriptorPool pool,
                                 const VkBuf& ids_buf, int S,
                                 bool use_dev_pos, int start_pos_val,
                                 bool compute_lm_head, bool compute_argmax, bool copy_logits_to_host,
                                 const std::vector<MultimodalEmbeddingSlice>* chunk_mm_slices = nullptr,
                                 const VkBuf* pleias_ids_buf = nullptr,
                                 bool has_bidir = false) {
        const int D = static_cast<int>(mc.embedding_dim);
        const int L = static_cast<int>(mc.num_layers);
        const int H = static_cast<int>(mc.num_heads);
        const int V = static_cast<int>(mc.vocab_size);
        const bool use_gelu = (mc.ffn_activation == FfnActivation::GELU);
        const int swa_win = (mc.sliding_window > 0) ? static_cast<int>(mc.sliding_window) : 512;

        // 0. If host-resident Pleias, copy staged Pleias rows from host_buf -> d_pl_emb
        if (has_pleias && host_resident_pleias) {
            VkBufferCopy cp{};
            cp.srcOffset = 0;
            cp.dstOffset = 0;
            cp.size = static_cast<size_t>(S) * static_cast<size_t>(L) * 256ULL * sizeof(float);
            dfn.vkCmdCopyBuffer(cb, h_pl_stage.buffer, d_pl_emb.buffer, 1, &cp);
            cmd_barrier_transfer_to_compute(cb);
        }

        // 1. Gather Token Embeddings on GPU
        const float emb_scale = mc.is_gemma ? static_cast<float>(std::sqrt(static_cast<double>(D))) : 1.0f;
        cmd_embed(cb, pool, tok_emb, ids_buf, S, V, d_x, emb_scale);

        // 1a. Optional SigLIP visual embedding overlay (copies already staged in staging_buf before calling record)
        if (chunk_mm_slices && !chunk_mm_slices->empty()) {
            cmd_barrier_compute_to_transfer(cb);
            size_t stg_off = 0;
            for (const auto& sl : *chunk_mm_slices) {
                if (!sl.embeddings || sl.num_tokens <= 0 || sl.token_offset < 0 || sl.token_offset + sl.num_tokens > S) continue;
                const size_t nbytes = static_cast<size_t>(sl.num_tokens) * static_cast<size_t>(D) * sizeof(float);
                VkBufferCopy cp{};
                cp.srcOffset = stg_off;
                cp.dstOffset = static_cast<size_t>(sl.token_offset) * static_cast<size_t>(D) * sizeof(float);
                cp.size = nbytes;
                dfn.vkCmdCopyBuffer(cb, staging_buf.buffer, d_x.buffer, 1, &cp);
                stg_off += nbytes;
            }
            cmd_barrier_transfer_to_compute(cb);
        } else {
            cmd_barrier_compute(cb);
        }

        // 1b. Optional Pleias Per-Layer Embeddings (Gemma 4.5 E2B / E4B)
        if (has_pleias) {
            if (!host_resident_pleias) {
                const VkBuf& pl_ids = pleias_ids_buf ? *pleias_ids_buf : ids_buf;
                cmd_embed(cb, pool, pl_tok_emb, pl_ids, S, V, d_pl_emb, 16.0f);
            }
            if (pl_model_proj.valid()) {
                cmd_linear(cb, pool, pl_model_proj, VkBuf{}, d_x, d_pl_proj, S,
                           static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))));
                cmd_barrier_compute(cb);
                cmd_rmsnorm(cb, pool, d_pl_proj, d_pl_proj_norm, d_pl_proj, S * L, 256, mc.rms_norm_eps);
                cmd_barrier_compute(cb);
                cmd_elem(cb, pool, 5u, d_pl_emb, d_pl_proj, static_cast<uint32_t>(S * L * 256));
                cmd_barrier_compute(cb);
            } else if (!host_resident_pleias) {
                cmd_barrier_compute(cb);
            }
        }

        // 2. Transformer Layer Loop
        for (int l = 0; l < L; ++l) {
            const auto& gl = layers[static_cast<size_t>(l)];
            const int HD = gl.head_dim;
            const int Hkv = gl.n_kv_heads;
            const int F_hid = gl.F_hid;
            const float attn_scale = mc.is_gemma4
                ? 1.0f
                : (mc.query_pre_attn_scalar > 0.0f
                    ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(mc.query_pre_attn_scalar)))
                    : static_cast<float>(1.0 / std::sqrt(static_cast<double>(HD))));

            // 2a. Pre-Attention RMSNorm + optional Turbo Block-FWHT
            cmd_rmsnorm(cb, pool, d_x, mc.turbo_folded_norms ? VkBuf{} : gl.d_attn_norm, d_norm, S, D, mc.rms_norm_eps);
            cmd_barrier_compute(cb);
            if (mc.turbo_hadamard_qkv > 0) {
                cmd_fwht(cb, pool, d_norm, S * D, static_cast<int>(mc.turbo_hadamard_qkv));
                cmd_barrier_compute(cb);
            }

            // 2b. Q, K, V Projections (independent reads from d_norm -> overlap on GPU!)
            cmd_linear(cb, pool, gl.attn_q, gl.d_attn_q_bias, d_norm, d_q, S);
            if (gl.has_kv) {
                cmd_linear(cb, pool, gl.attn_k, gl.d_attn_k_bias, d_norm, d_k, S);
                if (!gl.k_eq_v && gl.attn_v.valid()) {
                    cmd_linear(cb, pool, gl.attn_v, gl.d_attn_v_bias, d_norm, d_v, S);
                }
            }
            cmd_barrier_compute(cb);

            // Handle k_eq_v copy before norms if V-norm needs to run separately on d_v!
            if (gl.has_kv && gl.k_eq_v) {
                cmd_elem(cb, pool, 7u, d_v, d_k, static_cast<uint32_t>(S * gl.kv_dim));
                cmd_barrier_compute(cb);
            }

            // 2c. Per-Head Q-Norm, K-Norm, Parameter-Free V-Norm (disjoint buffers -> overlap!)
            bool any_qkv_norm = false;
            if (gl.d_attn_q_norm.valid()) {
                cmd_rmsnorm(cb, pool, d_q, gl.d_attn_q_norm, d_q, S * H, HD, mc.rms_norm_eps);
                any_qkv_norm = true;
            }
            if (gl.has_kv && gl.d_attn_k_norm.valid()) {
                cmd_rmsnorm(cb, pool, d_k, gl.d_attn_k_norm, d_k, S * Hkv, HD, mc.rms_norm_eps);
                any_qkv_norm = true;
            }
            if (gl.has_kv && mc.is_gemma4 && gl.d_attn_q_norm.valid() && gl.d_attn_k_norm.valid()) {
                cmd_rmsnorm(cb, pool, d_v, VkBuf{}, d_v, S * Hkv, HD, mc.rms_norm_eps);
                any_qkv_norm = true;
            }
            if (any_qkv_norm) cmd_barrier_compute(cb);

            // 2d. RoPE + FP32 KV Cache Write
            const float freq_base = (gl.is_swa && (mc.has_rope_freq_base_swa || mc.is_gemma))
                ? mc.rope_freq_base_swa : mc.rope_freq_base;
            const uint32_t cfg_rope_dim = gl.is_swa ? mc.rope_dimension_count_swa : mc.rope_dimension_count;
            const int rope_dim = (!mc.is_gemma4 && cfg_rope_dim > 0 && static_cast<int>(cfg_rope_dim) <= HD)
                ? static_cast<int>(cfg_rope_dim) : HD;
            const bool use_rf = (!gl.is_swa && d_rope_freqs.valid() && rope_freqs_len > 0);
            const int max_h = std::max(H, gl.has_kv ? Hkv : 0);
            {
                VkBuffer bufs[7] = {
                    d_q.buffer, d_k.buffer, d_v.buffer,
                    gl.has_kv ? gl.d_k_cache.buffer : d_dummy.buffer,
                    gl.has_kv ? gl.d_v_cache.buffer : d_dummy.buffer,
                    use_rf ? d_rope_freqs.buffer : d_dummy.buffer,
                    h_step_args.buffer
                };
                PcRopeKv pc{};
                pc.S = static_cast<uint32_t>(S);
                pc.use_dev_pos = use_dev_pos ? 1u : 0u;
                pc.start_pos_val = start_pos_val;
                pc.max_seq_len = max_seq_len_runtime;
                pc.H = static_cast<uint32_t>(H);
                pc.Hkv = static_cast<uint32_t>(Hkv);
                pc.HD = static_cast<uint32_t>(HD);
                pc.rope_dim = static_cast<uint32_t>(rope_dim);
                pc.neox_style = mc.is_neox_rope ? 1u : 0u;
                pc.freq_base = freq_base;
                pc.freq_scale = mc.rope_freq_scale;
                pc.freq_factors_len = use_rf ? static_cast<uint32_t>(rope_freqs_len) : 0u;
                pc.has_kv = gl.has_kv ? 1u : 0u;
                // NOTE: Because we already copied K -> V and ran parameter-free V-norm on d_v above,
                // d_v ALWAYS holds the exact final V (even when k_eq_v == true)! So pass k_eq_v = 0!
                pc.k_eq_v = 0u;
                cmd_dispatch_op(cb, pool, p_rope, bufs, 7, pc, static_cast<uint32_t>(max_h), static_cast<uint32_t>(S), 1u);
                cmd_barrier_compute(cb);
            }

            // 2e. Online-Softmax GQA Attention (SWA + 4-Sink + Global + Softcap + Multimodal Bidir)
            const auto& kv_src = layers[static_cast<size_t>(gl.kv_source_layer)];
            {
                VkBuffer bufs[6] = {
                    d_q.buffer,
                    kv_src.d_k_cache.buffer,
                    kv_src.d_v_cache.buffer,
                    d_attn_h.buffer,
                    h_step_args.buffer,
                    (gl.is_swa && has_bidir) ? h_bidir_end.buffer : d_dummy.buffer
                };
                PcGqaAttn pc{};
                pc.S = static_cast<uint32_t>(S);
                pc.use_dev_pos = use_dev_pos ? 1u : 0u;
                pc.start_pos_val = start_pos_val;
                pc.max_seq_len = max_seq_len_runtime;
                pc.H = static_cast<uint32_t>(H);
                pc.Hkv = static_cast<uint32_t>(kv_src.n_kv_heads);
                pc.HD = static_cast<uint32_t>(HD);
                pc.swa_win = swa_win;
                pc.is_swa = gl.is_swa ? 1u : 0u;
                pc.attn_scale = attn_scale;
                pc.attn_softcap = mc.attn_logit_softcapping;
                pc.has_bidir = (gl.is_swa && has_bidir) ? 1u : 0u;
                cmd_dispatch_op(cb, pool, p_gqa, bufs, 6, pc, static_cast<uint32_t>(H), static_cast<uint32_t>(S), 1u);
                cmd_barrier_compute(cb);
            }

            // 2f. Attention Output Projection + Optional Post-Attn Norm + Residual 1
            cmd_linear(cb, pool, gl.attn_output, VkBuf{}, d_attn_h, d_attn_o, S);
            cmd_barrier_compute(cb);
            if (gl.d_post_attn_norm.valid()) {
                cmd_rmsnorm(cb, pool, d_attn_o, gl.d_post_attn_norm, d_attn_o, S, D, mc.rms_norm_eps);
                cmd_barrier_compute(cb);
            }
            cmd_elem(cb, pool, 0u, d_x, d_attn_o, static_cast<uint32_t>(S * D));
            cmd_barrier_compute(cb);

            // 2g. Pre-FFN RMSNorm + Optional Turbo Block-FWHT
            cmd_rmsnorm(cb, pool, d_x, mc.turbo_folded_norms ? VkBuf{} : gl.d_ffn_norm, d_norm, S, D, mc.rms_norm_eps);
            cmd_barrier_compute(cb);
            if (mc.turbo_hadamard_ffn > 0) {
                cmd_fwht(cb, pool, d_norm, S * D, static_cast<int>(mc.turbo_hadamard_ffn));
                cmd_barrier_compute(cb);
            }

            // 2h. Dense FFN Gate & Up (overlap!) + Activation*Mul + Optional FWHT + Down + Post-Norm + Residual 2
            cmd_linear(cb, pool, gl.ffn_gate, VkBuf{}, d_norm, d_ffn_g, S);
            cmd_linear(cb, pool, gl.ffn_up,   VkBuf{}, d_norm, d_ffn_u, S);
            cmd_barrier_compute(cb);
            cmd_elem(cb, pool, use_gelu ? 2u : 3u, d_ffn_g, d_ffn_u, static_cast<uint32_t>(S * F_hid));
            cmd_barrier_compute(cb);
            if (mc.turbo_hadamard_ffn_down > 0 && (F_hid % static_cast<int>(mc.turbo_hadamard_ffn_down)) == 0) {
                cmd_fwht(cb, pool, d_ffn_g, S * F_hid, static_cast<int>(mc.turbo_hadamard_ffn_down));
                cmd_barrier_compute(cb);
            }
            cmd_linear(cb, pool, gl.ffn_down, VkBuf{}, d_ffn_g, d_ffn_d, S);
            cmd_barrier_compute(cb);
            if (gl.d_post_ffn_norm.valid()) {
                cmd_rmsnorm(cb, pool, d_ffn_d, gl.d_post_ffn_norm, d_ffn_d, S, D, mc.rms_norm_eps);
                cmd_barrier_compute(cb);
            }
            cmd_elem(cb, pool, 0u, d_x, d_ffn_d, static_cast<uint32_t>(S * D));
            cmd_barrier_compute(cb);

            // 2j. Optional Pleias Per-Layer Token Injection
            if (has_pleias && gl.inp_gate.valid() && gl.proj.valid()) {
                cmd_linear(cb, pool, gl.inp_gate, VkBuf{}, d_x, d_pl_gate, S);
                cmd_barrier_compute(cb);
                cmd_elem(cb, pool, 6u, d_pl_gate, d_pl_emb, static_cast<uint32_t>(S * 256),
                         static_cast<uint32_t>(L), static_cast<uint32_t>(l));
                cmd_barrier_compute(cb);
                cmd_linear(cb, pool, gl.proj, VkBuf{}, d_pl_gate, d_pl_out, S);
                cmd_barrier_compute(cb);
                if (gl.d_post_norm.valid()) {
                    cmd_rmsnorm(cb, pool, d_pl_out, gl.d_post_norm, d_pl_out, S, D, mc.rms_norm_eps);
                    cmd_barrier_compute(cb);
                }
                cmd_elem(cb, pool, 0u, d_x, d_pl_out, static_cast<uint32_t>(S * D));
                cmd_barrier_compute(cb);
            } else if (gl.d_post_norm.valid()) {
                cmd_rmsnorm(cb, pool, d_x, gl.d_post_norm, d_x, S, D, mc.rms_norm_eps);
                cmd_barrier_compute(cb);
            }

            if (std::fabs(gl.layer_output_scale - 1.0f) > 1e-6f) {
                cmd_elem(cb, pool, 1u, d_x, VkBuf{}, static_cast<uint32_t>(S * D), 0, 0, gl.layer_output_scale);
                cmd_barrier_compute(cb);
            }
        }

        // 3. Final Output RMSNorm + LM Head + Optional Softcap + Optional 2-Stage On-GPU Argmax + Host Readback
        if (compute_lm_head) {
            const uint32_t x_last_off = static_cast<uint32_t>((S - 1) * D);
            cmd_rmsnorm(cb, pool, d_x, d_out_norm, d_norm, 1, D, mc.rms_norm_eps, x_last_off);
            cmd_barrier_compute(cb);
            cmd_linear(cb, pool, lm_head, VkBuf{}, d_norm, d_logits, 1);
            cmd_barrier_compute(cb);
            if (mc.final_logit_softcapping > 0.0f) {
                cmd_elem(cb, pool, 4u, d_logits, VkBuf{}, static_cast<uint32_t>(V), 0, 0, mc.final_logit_softcapping);
                cmd_barrier_compute(cb);
            }
            if (compute_argmax) {
                VkBuffer b1[4] = { d_logits.buffer, d_dummy.buffer, d_am_vals.buffer, d_am_idx.buffer };
                PcArgmax pc1{ static_cast<uint32_t>(V), 0u };
                cmd_dispatch_op(cb, pool, p_argmax, b1, 4, pc1, 256u, 1u, 1u);
                cmd_barrier_compute(cb);

                VkBuffer b2[4] = { d_am_vals.buffer, d_am_idx.buffer, d_dummy.buffer, d_am_out.buffer };
                PcArgmax pc2{ 256u, 1u };
                cmd_dispatch_op(cb, pool, p_argmax, b2, 4, pc2, 1u, 1u, 1u);
            }
            if (compute_argmax || copy_logits_to_host) {
                cmd_barrier_compute_to_transfer(cb);
                if (compute_argmax) {
                    VkBufferCopy cp{};
                    cp.size = sizeof(uint32_t);
                    dfn.vkCmdCopyBuffer(cb, d_am_out.buffer, h_am_out.buffer, 1, &cp);
                }
                if (copy_logits_to_host) {
                    VkBufferCopy cp{};
                    cp.size = static_cast<size_t>(V) * sizeof(float);
                    dfn.vkCmdCopyBuffer(cb, d_logits.buffer, h_logits.buffer, 1, &cp);
                }
                cmd_barrier_transfer_to_host(cb);
            }
        }
    }

    void stage_host_pleias_rows(const uint32_t* h_ids, int S) {
        if (!has_pleias || !host_resident_pleias || !h_pl_tok_emb || !h_pl_stage.mapped || S <= 0) return;
        const int L = static_cast<int>(mc.num_layers);
        const int V = static_cast<int>(mc.vocab_size);
        const int cols = L * 256;
        auto* dst_base = static_cast<float*>(h_pl_stage.mapped);
        for (int s = 0; s < S; ++s) {
            const uint32_t tok = (h_ids[s] < static_cast<uint32_t>(V)) ? h_ids[s] : 0u;
            float* dst = dst_base + static_cast<size_t>(s) * static_cast<size_t>(cols);
            Avx2Math::dequantize_row(dst, *h_pl_tok_emb, static_cast<int>(tok), cols);
            for (int i = 0; i < cols; ++i) dst[i] *= 16.0f;
        }
    }

    bool ensure_decode_cbs_recorded(std::string& err) {
        if (decode_cb_argmax_ready && decode_cb_logits_ready) return true;
        dfn.vkResetDescriptorPool(dev, decode_desc_pool, 0);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

        // 1. Reusable B=1 Decode CB (Argmax only — 4-byte readback!)
        dfn.vkResetCommandBuffer(decode_cb_argmax, 0);
        if (dfn.vkBeginCommandBuffer(decode_cb_argmax, &bi) != VK_SUCCESS) {
            err = "vkBeginCommandBuffer (decode_argmax) failed";
            return false;
        }
        record_transformer_body(decode_cb_argmax, decode_desc_pool, h_step_args, 1, true, 0, true, true, false);
        if (dfn.vkEndCommandBuffer(decode_cb_argmax) != VK_SUCCESS) {
            err = "vkEndCommandBuffer (decode_argmax) failed";
            return false;
        }
        decode_cb_argmax_ready = true;

        // 2. Reusable B=1 Decode CB (Full FP32 Logits + Argmax — 1 single submission for haven-server!)
        dfn.vkResetCommandBuffer(decode_cb_logits, 0);
        if (dfn.vkBeginCommandBuffer(decode_cb_logits, &bi) != VK_SUCCESS) {
            err = "vkBeginCommandBuffer (decode_logits) failed";
            return false;
        }
        record_transformer_body(decode_cb_logits, decode_desc_pool, h_step_args, 1, true, 0, true, true, true);
        if (dfn.vkEndCommandBuffer(decode_cb_logits) != VK_SUCCESS) {
            err = "vkEndCommandBuffer (decode_logits) failed";
            return false;
        }
        decode_cb_logits_ready = true;
        return true;
    }

    bool run_decode_step(uint32_t token, int pos, float* out_logits, uint32_t* out_next_token, std::string& err) {
        const int V = static_cast<int>(mc.vocab_size);
        auto* args = static_cast<uint32_t*>(h_step_args.mapped);
        args[0] = token;
        args[1] = static_cast<uint32_t>(pos);
        if (host_resident_pleias) {
            stage_host_pleias_rows(&token, 1);
        }

        const bool want_logits = (out_logits != nullptr);
        if (reuse_decode_cb) {
            if (!ensure_decode_cbs_recorded(err)) return false;
            VkCommandBuffer cb = want_logits ? decode_cb_logits : decode_cb_argmax;
            if (!submit_and_wait(cb, err)) return false;
        } else {
            dfn.vkResetDescriptorPool(dev, prefill_desc_pool, 0);
            dfn.vkResetCommandBuffer(prefill_cb, 0);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            dfn.vkBeginCommandBuffer(prefill_cb, &bi);
            record_transformer_body(prefill_cb, prefill_desc_pool, h_step_args, 1, true, 0,
                                    (want_logits || out_next_token != nullptr),
                                    (out_next_token != nullptr), want_logits);
            dfn.vkEndCommandBuffer(prefill_cb);
            if (!submit_and_wait(prefill_cb, err)) return false;
        }

        if (out_next_token) {
            *out_next_token = *static_cast<const uint32_t*>(h_am_out.mapped);
        }
        if (out_logits) {
            std::memcpy(out_logits, h_logits.mapped, static_cast<size_t>(V) * sizeof(float));
        }
        return true;
    }

    bool run_prefill_chunk(const uint32_t* h_tokens, int S, int start_pos,
                           float* out_last_logits, uint32_t* out_next_token, std::string& err,
                           const std::vector<MultimodalEmbeddingSlice>* chunk_mm_slices = nullptr) {
        const int D = static_cast<int>(mc.embedding_dim);
        const int V = static_cast<int>(mc.vocab_size);
        std::memcpy(h_tok_ids.mapped, h_tokens, static_cast<size_t>(S) * sizeof(uint32_t));

        const VkBuf* pl_ids_ptr = nullptr;
        bool has_bidir = false;

        if (chunk_mm_slices && !chunk_mm_slices->empty()) {
            // Stage multimodal embeddings contiguously into staging_buf
            size_t stg_off = 0;
            for (const auto& sl : *chunk_mm_slices) {
                if (!sl.embeddings || sl.num_tokens <= 0 || sl.token_offset < 0 || sl.token_offset + sl.num_tokens > S) continue;
                const size_t nbytes = static_cast<size_t>(sl.num_tokens) * static_cast<size_t>(D) * sizeof(float);
                if (stg_off + nbytes > staging_cap) {
                    err = "Multimodal slice chunk exceeds 64 MiB staging capacity";
                    return false;
                }
                std::memcpy(static_cast<uint8_t*>(staging_buf.mapped) + stg_off, sl.embeddings, nbytes);
                stg_off += nbytes;
            }

            std::vector<uint32_t> h_pl_ids(h_tokens, h_tokens + S);
            std::vector<int32_t> h_bidir(static_cast<size_t>(S), -1);
            for (const auto& sl : *chunk_mm_slices) {
                if (!sl.embeddings || sl.num_tokens <= 0) continue;
                const int lo = std::max(0, sl.token_offset);
                const int hi = std::min(S, sl.token_offset + sl.num_tokens);
                const int abs_end = start_pos + sl.token_offset + sl.num_tokens;
                for (int i = lo; i < hi; ++i) {
                    h_pl_ids[static_cast<size_t>(i)] = mc.pad_token_id;
                    if (sl.bidirectional) {
                        h_bidir[static_cast<size_t>(i)] = abs_end;
                        has_bidir = true;
                    }
                }
            }
            if (has_pleias) {
                if (host_resident_pleias) {
                    stage_host_pleias_rows(h_pl_ids.data(), S);
                } else {
                    std::memcpy(h_pl_tok_ids.mapped, h_pl_ids.data(), static_cast<size_t>(S) * sizeof(uint32_t));
                    pl_ids_ptr = &h_pl_tok_ids;
                }
            }
            if (has_bidir) {
                std::memcpy(h_bidir_end.mapped, h_bidir.data(), static_cast<size_t>(S) * sizeof(int32_t));
            }
        } else if (host_resident_pleias) {
            stage_host_pleias_rows(h_tokens, S);
        }

        dfn.vkResetDescriptorPool(dev, prefill_desc_pool, 0);
        dfn.vkResetCommandBuffer(prefill_cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (dfn.vkBeginCommandBuffer(prefill_cb, &bi) != VK_SUCCESS) {
            err = "vkBeginCommandBuffer (prefill) failed";
            return false;
        }
        const bool want_logits = (out_last_logits != nullptr);
        const bool want_am = (out_next_token != nullptr);
        record_transformer_body(prefill_cb, prefill_desc_pool, h_tok_ids, S, false, start_pos,
                                (want_logits || want_am), want_am, want_logits,
                                chunk_mm_slices, pl_ids_ptr, has_bidir);
        if (dfn.vkEndCommandBuffer(prefill_cb) != VK_SUCCESS) {
            err = "vkEndCommandBuffer (prefill) failed";
            return false;
        }
        if (!submit_and_wait(prefill_cb, err)) return false;

        if (out_next_token) {
            *out_next_token = *static_cast<const uint32_t*>(h_am_out.mapped);
        }
        if (out_last_logits) {
            std::memcpy(out_last_logits, h_logits.mapped, static_cast<size_t>(V) * sizeof(float));
        }
        return true;
    }

    void free_all() {
        if (dev != VK_NULL_HANDLE) {
            if (dfn.vkDeviceWaitIdle) dfn.vkDeviceWaitIdle(dev);

            for (auto& [_, p] : gemv_pipes) destroy_pipeline(p);
            gemv_pipes.clear();
            destroy_pipeline(p_embed);
            destroy_pipeline(p_rmsnorm);
            destroy_pipeline(p_fwht);
            destroy_pipeline(p_rope);
            destroy_pipeline(p_gqa);
            destroy_pipeline(p_elem);
            destroy_pipeline(p_argmax);

            if (decode_desc_pool) { dfn.vkDestroyDescriptorPool(dev, decode_desc_pool, nullptr); decode_desc_pool = VK_NULL_HANDLE; }
            if (prefill_desc_pool) { dfn.vkDestroyDescriptorPool(dev, prefill_desc_pool, nullptr); prefill_desc_pool = VK_NULL_HANDLE; }
            if (fence) { dfn.vkDestroyFence(dev, fence, nullptr); fence = VK_NULL_HANDLE; }
            if (cmd_pool) { dfn.vkDestroyCommandPool(dev, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }

            for (VkBuffer b : all_device_buffers) {
                if (b != VK_NULL_HANDLE) dfn.vkDestroyBuffer(dev, b, nullptr);
            }
            all_device_buffers.clear();
            for (auto& sl : vram_slabs) {
                if (sl.mem != VK_NULL_HANDLE) dfn.vkFreeMemory(dev, sl.mem, nullptr);
            }
            vram_slabs.clear();

            for (auto& hb : all_host_buffers) {
                if (hb.mapped && hb.dedicated_mem != VK_NULL_HANDLE) dfn.vkUnmapMemory(dev, hb.dedicated_mem);
                if (hb.buffer != VK_NULL_HANDLE) dfn.vkDestroyBuffer(dev, hb.buffer, nullptr);
                if (hb.dedicated_mem != VK_NULL_HANDLE) dfn.vkFreeMemory(dev, hb.dedicated_mem, nullptr);
            }
            all_host_buffers.clear();
            layers.clear();

            dfn.vkDestroyDevice(dev, nullptr);
            dev = VK_NULL_HANDLE;
        }
        if (inst != VK_NULL_HANDLE) {
            if (ifn.vkDestroyInstance) ifn.vkDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
        }
        decode_cb_argmax_ready = false;
        decode_cb_logits_ready = false;
    }
};

// ============================================================================
// Public HavenVulkanEngine Interface
// ============================================================================

HavenVulkanEngine::HavenVulkanEngine() = default;
HavenVulkanEngine::~HavenVulkanEngine() { shutdown(); }

bool HavenVulkanEngine::is_vulkan_compiled() { return true; }

int HavenVulkanEngine::get_device_count() {
    VkInstance inst = VK_NULL_HANDLE;
    VkInstFns ifn{};
    if (!create_probe_instance(inst, ifn)) return 0;
    auto devs = enumerate_compute_devices(inst, ifn);
    ifn.vkDestroyInstance(inst, nullptr);
    return static_cast<int>(devs.size());
}

std::string HavenVulkanEngine::get_device_summary(int device_id) {
    VkInstance inst = VK_NULL_HANDLE;
    VkInstFns ifn{};
    if (!create_probe_instance(inst, ifn)) return "No Vulkan driver detected";
    auto devs = enumerate_compute_devices(inst, ifn);
    ifn.vkDestroyInstance(inst, nullptr);
    if (devs.empty() || device_id < 0 || device_id >= static_cast<int>(devs.size())) {
        return "No Vulkan compute GPU detected";
    }
    const auto& d = devs[static_cast<size_t>(device_id)];
    std::ostringstream ss;
    ss << d.props.deviceName << " (Vulkan "
       << VK_API_VERSION_MAJOR(d.props.apiVersion) << "."
       << VK_API_VERSION_MINOR(d.props.apiVersion) << "."
       << VK_API_VERSION_PATCH(d.props.apiVersion) << ", "
       << (d.device_local_vram / (1024ULL * 1024ULL)) << " MiB VRAM, "
       << vendor_name_from_id(d.props.vendorID) << ")";
    return ss.str();
}

uint64_t HavenVulkanEngine::get_device_vram_bytes(int device_id) {
    VkInstance inst = VK_NULL_HANDLE;
    VkInstFns ifn{};
    if (!create_probe_instance(inst, ifn)) return 0;
    auto devs = enumerate_compute_devices(inst, ifn);
    ifn.vkDestroyInstance(inst, nullptr);
    if (devs.empty() || device_id < 0 || device_id >= static_cast<int>(devs.size())) return 0;
    return devs[static_cast<size_t>(device_id)].device_local_vram;
}

void HavenVulkanEngine::shutdown() {
    if (impl_) {
        impl_->free_all();
        impl_.reset();
    }
    initialized_ = false;
}

bool HavenVulkanEngine::initialize(const HavenEngine& host_engine, const VulkanEngineConfig& cfg) {
    shutdown();
    last_error_.clear();

    const auto& mc = host_engine.get_config();
    if (mc.expert_count > 0) {
        last_error_ = "Sparse MoE models are not yet supported in HavenVulkanEngine v1 (falling back to AVX2 CPU).";
        return false;
    }
    const int L = static_cast<int>(mc.num_layers);
    const int D = static_cast<int>(mc.embedding_dim);
    const int V = static_cast<int>(mc.vocab_size);
    if (L <= 0 || D <= 0 || V <= 0) {
        last_error_ = "Host model config is empty or invalid.";
        return false;
    }

    impl_ = std::make_unique<Impl>();
    if (!create_probe_instance(impl_->inst, impl_->ifn)) {
        last_error_ = "Failed to load vulkan-1.dll / libvulkan.so.1 or create VkInstance.";
        shutdown();
        return false;
    }
    auto devs = enumerate_compute_devices(impl_->inst, impl_->ifn);
    if (devs.empty() || cfg.device_id < 0 || cfg.device_id >= static_cast<int>(devs.size())) {
        last_error_ = "No usable Vulkan compute GPU found (device_count=" + std::to_string(devs.size()) + ").";
        shutdown();
        return false;
    }

    const auto& sel = devs[static_cast<size_t>(cfg.device_id)];
    impl_->phys = sel.phys;
    impl_->props = sel.props;
    impl_->mem_props = sel.mem;
    impl_->qf_idx = sel.compute_queue_family;

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = impl_->qf_idx;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (impl_->ifn.vkCreateDevice(impl_->phys, &dci, nullptr, &impl_->dev) != VK_SUCCESS || impl_->dev == VK_NULL_HANDLE) {
        last_error_ = "vkCreateDevice failed on " + std::string(sel.props.deviceName);
        shutdown();
        return false;
    }
    if (!impl_->dfn.load(impl_->ifn, impl_->dev)) {
        last_error_ = "Failed resolving Vulkan device function pointers.";
        shutdown();
        return false;
    }
    impl_->dfn.vkGetDeviceQueue(impl_->dev, impl_->qf_idx, 0, &impl_->queue);

    // Command pool, command buffers, fence
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = impl_->qf_idx;
    if (impl_->dfn.vkCreateCommandPool(impl_->dev, &cpci, nullptr, &impl_->cmd_pool) != VK_SUCCESS) {
        last_error_ = "vkCreateCommandPool failed.";
        shutdown();
        return false;
    }

    VkCommandBuffer cbs[4]{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = impl_->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 4;
    if (impl_->dfn.vkAllocateCommandBuffers(impl_->dev, &cbai, cbs) != VK_SUCCESS) {
        last_error_ = "vkAllocateCommandBuffers failed.";
        shutdown();
        return false;
    }
    impl_->transfer_cb = cbs[0];
    impl_->prefill_cb = cbs[1];
    impl_->decode_cb_argmax = cbs[2];
    impl_->decode_cb_logits = cbs[3];

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (impl_->dfn.vkCreateFence(impl_->dev, &fci, nullptr, &impl_->fence) != VK_SUCCESS) {
        last_error_ = "vkCreateFence failed.";
        shutdown();
        return false;
    }

    // Descriptor pools (decode_desc_pool holds 2 pre-recorded CBs -> ~2 * (L * 36 + 32) sets!)
    auto make_desc_pool = [&](uint32_t max_sets, VkDescriptorPool& out_pool) -> bool {
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = max_sets * 7u;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = max_sets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        return impl_->dfn.vkCreateDescriptorPool(impl_->dev, &dpci, nullptr, &out_pool) == VK_SUCCESS;
    };
    const uint32_t sets_per_pass = static_cast<uint32_t>(L * 40 + 64);
    if (!make_desc_pool(sets_per_pass * 2u, impl_->decode_desc_pool) ||
        !make_desc_pool(sets_per_pass, impl_->prefill_desc_pool)) {
        last_error_ = "vkCreateDescriptorPool failed.";
        shutdown();
        return false;
    }

    // Core compute pipelines
    using namespace vk_spv;
    if (!impl_->create_compute_pipeline(k_embed_dequant, sizeof(k_embed_dequant) / 4, 3, sizeof(PcEmbed), impl_->p_embed, last_error_) ||
        !impl_->create_compute_pipeline(k_rmsnorm,       sizeof(k_rmsnorm) / 4,       3, sizeof(PcRmsNorm), impl_->p_rmsnorm, last_error_) ||
        !impl_->create_compute_pipeline(k_fwht_block,    sizeof(k_fwht_block) / 4,    1, sizeof(PcFwht), impl_->p_fwht, last_error_) ||
        !impl_->create_compute_pipeline(k_rope_kv_write, sizeof(k_rope_kv_write) / 4, 7, sizeof(PcRopeKv), impl_->p_rope, last_error_) ||
        !impl_->create_compute_pipeline(k_gqa_attention, sizeof(k_gqa_attention) / 4, 6, sizeof(PcGqaAttn), impl_->p_gqa, last_error_) ||
        !impl_->create_compute_pipeline(k_elementwise,   sizeof(k_elementwise) / 4,   2, sizeof(PcElem), impl_->p_elem, last_error_) ||
        !impl_->create_compute_pipeline(k_argmax,        sizeof(k_argmax) / 4,        4, sizeof(PcArgmax), impl_->p_argmax, last_error_)) {
        shutdown();
        return false;
    }

    cfg_ = cfg;
    metrics_ = {};
    metrics_.device_name = sel.props.deviceName;
    metrics_.vendor_name = vendor_name_from_id(sel.props.vendorID);
    metrics_.api_version_major = VK_API_VERSION_MAJOR(sel.props.apiVersion);
    metrics_.api_version_minor = VK_API_VERSION_MINOR(sel.props.apiVersion);
    metrics_.api_version_patch = VK_API_VERSION_PATCH(sel.props.apiVersion);
    metrics_.total_vram_bytes = static_cast<size_t>(sel.device_local_vram);

    impl_->mc = mc;
    impl_->max_seq_len_runtime = std::max(64, cfg.max_seq_len);
    impl_->max_S = std::clamp(cfg.max_prefill_chunk, 1, 512);
    impl_->host_resident_pleias = cfg.host_resident_pleias;
    impl_->reuse_decode_cb = cfg.reuse_decode_cb;

    // Staging buffer + dummy buffer
    if (!impl_->alloc_host_buf(impl_->staging_cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, impl_->staging_buf, last_error_)) {
        shutdown();
        return false;
    }
    size_t weight_bytes = 0, kv_bytes = 0, scratch_bytes = 0;
    if (!impl_->alloc_device_buf(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->d_dummy, scratch_bytes, last_error_)) {
        shutdown();
        return false;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Upload Token Embedding, LM Head, Output Norm, RoPE Freqs & Optional Pleias
    const TensorDesc* te_td = host_engine.get_token_embd_tensor();
    const TensorDesc* lm_td = host_engine.get_output_tensor();
    if (!lm_td) lm_td = te_td;
    impl_->tied_emb = (lm_td == te_td);
    if (!impl_->upload_raw_tensor(te_td, V, D, impl_->tok_emb, weight_bytes, last_error_)) { shutdown(); return false; }
    if (impl_->tied_emb) {
        impl_->lm_head = impl_->tok_emb;
    } else {
        if (!impl_->upload_raw_tensor(lm_td, V, D, impl_->lm_head, weight_bytes, last_error_)) { shutdown(); return false; }
    }
    if (!impl_->upload_f32_1d(host_engine.get_output_norm_tensor(), D, 1.0f, impl_->d_out_norm, weight_bytes, last_error_)) {
        shutdown();
        return false;
    }

    if (const TensorDesc* rf = host_engine.get_rope_freqs_tensor()) {
        int rf_cnt = (rf->shape.size() > 0 && rf->shape[0] > 0) ? static_cast<int>(rf->shape[0]) : static_cast<int>(mc.head_dim / 2);
        if (!impl_->upload_f32_1d(rf, rf_cnt, 1.0f, impl_->d_rope_freqs, weight_bytes, last_error_)) {
            shutdown();
            return false;
        }
        impl_->rope_freqs_len = rf_cnt;
    }

    if (const TensorDesc* pl_tok = host_engine.get_per_layer_token_embd_tensor()) {
        impl_->has_pleias = true;
        // Auto-fallback to host_resident_pleias if per_layer_token_embd exceeds maxStorageBufferRange!
        const size_t pl_rb = Avx2Math::row_bytes(pl_tok->type, L * 256);
        const size_t pl_bytes = static_cast<size_t>(V) * pl_rb;
        if (!impl_->host_resident_pleias && (pl_bytes + 16 > impl_->props.limits.maxStorageBufferRange)) {
            impl_->host_resident_pleias = true;
        }
        if (impl_->host_resident_pleias) {
            impl_->h_pl_tok_emb = pl_tok;
            if (!impl_->alloc_host_buf(static_cast<size_t>(impl_->max_S) * static_cast<size_t>(L) * 256ULL * sizeof(float),
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT, impl_->h_pl_stage, last_error_)) {
                shutdown();
                return false;
            }
        } else {
            if (!impl_->upload_raw_tensor(pl_tok, V, L * 256, impl_->pl_tok_emb, weight_bytes, last_error_)) {
                shutdown();
                return false;
            }
        }
        if (const TensorDesc* pl_mp = host_engine.get_per_layer_model_proj_tensor()) {
            if (!impl_->upload_raw_tensor(pl_mp, L * 256, D, impl_->pl_model_proj, weight_bytes, last_error_)) {
                shutdown();
                return false;
            }
        }
        if (!impl_->upload_f32_1d(host_engine.get_per_layer_proj_norm_tensor(), 256, 1.0f, impl_->d_pl_proj_norm, weight_bytes, last_error_)) {
            shutdown();
            return false;
        }
    }

    // 2. Upload All L Transformer Layers
    impl_->layers.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const auto& lt = host_engine.get_layer_tensors(static_cast<uint32_t>(l));
        auto& gl = impl_->layers[static_cast<size_t>(l)];

        gl.F_hid = (lt.ffn_gate && lt.ffn_gate->shape.size() > 1)
            ? static_cast<int>(lt.ffn_gate->shape[1])
            : ((static_cast<size_t>(l) < mc.hidden_dim_per_layer.size() && mc.hidden_dim_per_layer[static_cast<size_t>(l)] > 0)
                ? static_cast<int>(mc.hidden_dim_per_layer[static_cast<size_t>(l)])
                : static_cast<int>(mc.hidden_dim));
        gl.q_dim = (lt.attn_q && lt.attn_q->shape.size() > 1)
            ? static_cast<int>(lt.attn_q->shape[1])
            : static_cast<int>(mc.num_heads * mc.head_dim);
        gl.head_dim = std::max(1, gl.q_dim / static_cast<int>(mc.num_heads));
        gl.n_kv_heads = (static_cast<size_t>(l) < mc.head_count_kv_per_layer.size() && mc.head_count_kv_per_layer[static_cast<size_t>(l)] > 0)
            ? static_cast<int>(mc.head_count_kv_per_layer[static_cast<size_t>(l)])
            : ((lt.attn_k && lt.attn_k->shape.size() > 1)
                ? std::max(1, static_cast<int>(lt.attn_k->shape[1]) / gl.head_dim)
                : static_cast<int>(mc.num_kv_heads));
        gl.kv_dim = (lt.attn_k && lt.attn_k->shape.size() > 1)
            ? static_cast<int>(lt.attn_k->shape[1])
            : (gl.n_kv_heads * gl.head_dim);

        const bool has_swa_model = (mc.sliding_window > 0) && (mc.is_gemma || mc.architecture == "mistral");
        gl.is_swa = (static_cast<size_t>(l) < mc.sliding_window_pattern.size())
            ? mc.sliding_window_pattern[static_cast<size_t>(l)]
            : (has_swa_model && (mc.architecture == "mistral" || (l % 6 != 5)));
        const bool is_shared_kv = (mc.shared_kv_layers > 0 && mc.shared_kv_layers < mc.num_layers &&
            static_cast<uint32_t>(l) >= (mc.num_layers - mc.shared_kv_layers));
        gl.has_kv = !is_shared_kv && (lt.attn_k != nullptr);
        gl.k_eq_v = gl.has_kv && (lt.attn_v == nullptr);

        if (gl.head_dim > 512) {
            last_error_ = "Vulkan shader limit exceeded: head_dim > 512 at layer " + std::to_string(l);
            shutdown();
            return false;
        }
        if (gl.has_kv) {
            gl.kv_source_layer = l;
        } else {
            int found = -1;
            for (int p = l - 1; p >= 0; --p) {
                if (impl_->layers[static_cast<size_t>(p)].has_kv &&
                    impl_->layers[static_cast<size_t>(p)].is_swa == gl.is_swa) {
                    found = p;
                    break;
                }
            }
            if (found < 0) {
                for (int p = l - 1; p >= 0; --p) {
                    if (impl_->layers[static_cast<size_t>(p)].has_kv) { found = p; break; }
                }
            }
            if (found < 0) {
                last_error_ = "No valid KV source layer found for shared-KV layer " + std::to_string(l);
                shutdown();
                return false;
            }
            gl.kv_source_layer = found;
        }

        impl_->max_F = std::max(impl_->max_F, gl.F_hid);
        impl_->max_q_dim = std::max(impl_->max_q_dim, gl.q_dim);
        impl_->max_kv_dim = std::max(impl_->max_kv_dim, gl.kv_dim);

        if (!impl_->upload_raw_tensor(lt.attn_q, gl.q_dim, D, gl.attn_q, weight_bytes, last_error_)) { shutdown(); return false; }
        if (gl.has_kv) {
            if (!impl_->upload_raw_tensor(lt.attn_k, gl.kv_dim, D, gl.attn_k, weight_bytes, last_error_)) { shutdown(); return false; }
            if (!gl.k_eq_v) {
                if (!impl_->upload_raw_tensor(lt.attn_v, gl.kv_dim, D, gl.attn_v, weight_bytes, last_error_)) { shutdown(); return false; }
            }
        }
        if (!impl_->upload_raw_tensor(lt.attn_output, D, gl.q_dim, gl.attn_output, weight_bytes, last_error_)) { shutdown(); return false; }

        if (lt.attn_q_bias && !impl_->upload_f32_1d(lt.attn_q_bias, gl.q_dim, 0.0f, gl.d_attn_q_bias, weight_bytes, last_error_)) { shutdown(); return false; }
        if (gl.has_kv && lt.attn_k_bias && !impl_->upload_f32_1d(lt.attn_k_bias, gl.kv_dim, 0.0f, gl.d_attn_k_bias, weight_bytes, last_error_)) { shutdown(); return false; }
        if (gl.has_kv && !gl.k_eq_v && lt.attn_v_bias && !impl_->upload_f32_1d(lt.attn_v_bias, gl.kv_dim, 0.0f, gl.d_attn_v_bias, weight_bytes, last_error_)) { shutdown(); return false; }

        if (!mc.turbo_folded_norms && !impl_->upload_f32_1d(lt.attn_norm, D, 1.0f, gl.d_attn_norm, weight_bytes, last_error_)) { shutdown(); return false; }
        if (lt.attn_q_norm && !impl_->upload_f32_1d(lt.attn_q_norm, gl.head_dim, 1.0f, gl.d_attn_q_norm, weight_bytes, last_error_)) { shutdown(); return false; }
        if (gl.has_kv && lt.attn_k_norm && !impl_->upload_f32_1d(lt.attn_k_norm, gl.head_dim, 1.0f, gl.d_attn_k_norm, weight_bytes, last_error_)) { shutdown(); return false; }
        if (lt.post_attention_norm && !impl_->upload_f32_1d(lt.post_attention_norm, D, 1.0f, gl.d_post_attn_norm, weight_bytes, last_error_)) { shutdown(); return false; }

        if (!impl_->upload_raw_tensor(lt.ffn_gate, gl.F_hid, D, gl.ffn_gate, weight_bytes, last_error_)) { shutdown(); return false; }
        if (!impl_->upload_raw_tensor(lt.ffn_up,   gl.F_hid, D, gl.ffn_up,   weight_bytes, last_error_)) { shutdown(); return false; }
        if (!impl_->upload_raw_tensor(lt.ffn_down, D, gl.F_hid, gl.ffn_down, weight_bytes, last_error_)) { shutdown(); return false; }
        if (!mc.turbo_folded_norms && !impl_->upload_f32_1d(lt.ffn_norm, D, 1.0f, gl.d_ffn_norm, weight_bytes, last_error_)) { shutdown(); return false; }
        if (lt.post_ffw_norm && !impl_->upload_f32_1d(lt.post_ffw_norm, D, 1.0f, gl.d_post_ffn_norm, weight_bytes, last_error_)) { shutdown(); return false; }

        if (impl_->has_pleias && lt.inp_gate && lt.proj) {
            if (!impl_->upload_raw_tensor(lt.inp_gate, 256, D, gl.inp_gate, weight_bytes, last_error_)) { shutdown(); return false; }
            if (!impl_->upload_raw_tensor(lt.proj,     D, 256, gl.proj,     weight_bytes, last_error_)) { shutdown(); return false; }
        }
        if (lt.post_norm && !impl_->upload_f32_1d(lt.post_norm, D, 1.0f, gl.d_post_norm, weight_bytes, last_error_)) { shutdown(); return false; }
        if (lt.layer_output_scale && lt.layer_output_scale->data && lt.layer_output_scale->type == QuantType::F32) {
            gl.layer_output_scale = *reinterpret_cast<const float*>(lt.layer_output_scale->data);
        }

        if (gl.has_kv) {
            gl.kv_bytes = static_cast<size_t>(impl_->max_seq_len_runtime) * static_cast<size_t>(gl.kv_dim) * sizeof(float);
            if (!impl_->alloc_device_buf(gl.kv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gl.d_k_cache, kv_bytes, last_error_) ||
                !impl_->alloc_device_buf(gl.kv_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, gl.d_v_cache, kv_bytes, last_error_)) {
                shutdown();
                return false;
            }
        }
    }

    // 3. Allocate Device Scratch + Coherent Host I/O Buffers
    const size_t Smax = static_cast<size_t>(impl_->max_S);
    auto alloc_f32 = [&](size_t elems, VkBuf& dst) -> bool {
        return impl_->alloc_device_buf(elems * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dst, scratch_bytes, last_error_);
    };

    if (!alloc_f32(Smax * static_cast<size_t>(D), impl_->d_x) ||
        !alloc_f32(Smax * static_cast<size_t>(D), impl_->d_norm) ||
        !alloc_f32(Smax * static_cast<size_t>(impl_->max_q_dim), impl_->d_q) ||
        !alloc_f32(Smax * static_cast<size_t>(impl_->max_kv_dim), impl_->d_k) ||
        !alloc_f32(Smax * static_cast<size_t>(impl_->max_kv_dim), impl_->d_v) ||
        !alloc_f32(Smax * static_cast<size_t>(impl_->max_q_dim), impl_->d_attn_h) ||
        !alloc_f32(Smax * static_cast<size_t>(D), impl_->d_attn_o) ||
        !alloc_f32(Smax * static_cast<size_t>(impl_->max_F), impl_->d_ffn_g) ||
        !alloc_f32(Smax * static_cast<size_t>(impl_->max_F), impl_->d_ffn_u) ||
        !alloc_f32(Smax * static_cast<size_t>(D), impl_->d_ffn_d) ||
        !alloc_f32(static_cast<size_t>(V), impl_->d_logits) ||
        !alloc_f32(256, impl_->d_am_vals) ||
        !impl_->alloc_device_buf(256 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->d_am_idx, scratch_bytes, last_error_) ||
        !impl_->alloc_device_buf(sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->d_am_out, scratch_bytes, last_error_)) {
        shutdown();
        return false;
    }

    if (impl_->has_pleias) {
        if (!alloc_f32(Smax * static_cast<size_t>(L) * 256ULL, impl_->d_pl_emb) ||
            !alloc_f32(Smax * static_cast<size_t>(L) * 256ULL, impl_->d_pl_proj) ||
            !alloc_f32(Smax * 256ULL, impl_->d_pl_gate) ||
            !alloc_f32(Smax * static_cast<size_t>(D), impl_->d_pl_out)) {
            shutdown();
            return false;
        }
    }

    if (!impl_->alloc_host_buf(2 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->h_step_args, last_error_) ||
        !impl_->alloc_host_buf(Smax * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->h_tok_ids, last_error_) ||
        !impl_->alloc_host_buf(Smax * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->h_pl_tok_ids, last_error_) ||
        !impl_->alloc_host_buf(Smax * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, impl_->h_bidir_end, last_error_) ||
        !impl_->alloc_host_buf(sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, impl_->h_am_out, last_error_, true) ||
        !impl_->alloc_host_buf(static_cast<size_t>(V) * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT, impl_->h_logits, last_error_, true)) {
        shutdown();
        return false;
    }

    // Zero KV caches on GPU
    initialized_ = true;
    if (!reset_kv_cache()) {
        shutdown();
        return false;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    metrics_.weight_vram_bytes = weight_bytes;
    metrics_.kv_vram_bytes = kv_bytes;
    metrics_.scratch_vram_bytes = scratch_bytes;
    metrics_.upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool HavenVulkanEngine::reset_kv_cache() {
    if (!initialized_ || !impl_) return false;
    impl_->dfn.vkResetCommandBuffer(impl_->transfer_cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    impl_->dfn.vkBeginCommandBuffer(impl_->transfer_cb, &bi);
    for (auto& gl : impl_->layers) {
        if (gl.has_kv && gl.kv_bytes > 0) {
            impl_->dfn.vkCmdFillBuffer(impl_->transfer_cb, gl.d_k_cache.buffer, 0, gl.d_k_cache.size, 0u);
            impl_->dfn.vkCmdFillBuffer(impl_->transfer_cb, gl.d_v_cache.buffer, 0, gl.d_v_cache.size, 0u);
        }
    }
    impl_->dfn.vkEndCommandBuffer(impl_->transfer_cb);
    return impl_->submit_and_wait(impl_->transfer_cb, last_error_);
}

bool HavenVulkanEngine::forward_decode(uint32_t token, int pos, float* out_logits, uint32_t* out_next_token) {
    if (!initialized_ || !impl_) {
        last_error_ = "HavenVulkanEngine is not initialized.";
        return false;
    }
    if (pos < 0 || pos >= impl_->max_seq_len_runtime) {
        last_error_ = "Vulkan decode position " + std::to_string(pos) + " out of KV cache bounds [0, " +
                      std::to_string(impl_->max_seq_len_runtime) + ").";
        return false;
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = impl_->run_decode_step(token, pos, out_logits, out_next_token, last_error_);
    auto t1 = std::chrono::high_resolution_clock::now();
    metrics_.last_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ok;
}

bool HavenVulkanEngine::forward_prefill(const std::vector<uint32_t>& tokens,
                                        int start_pos,
                                        float* out_last_logits,
                                        uint32_t* out_next_token) {
    static const std::vector<MultimodalEmbeddingSlice> kEmptySlices;
    return forward_prefill_multimodal(tokens, start_pos, kEmptySlices, out_last_logits, out_next_token);
}

bool HavenVulkanEngine::forward_prefill_multimodal(const std::vector<uint32_t>& tokens,
                                                   int start_pos,
                                                   const std::vector<MultimodalEmbeddingSlice>& mm_slices,
                                                   float* out_last_logits,
                                                   uint32_t* out_next_token) {
    if (!initialized_ || !impl_ || tokens.empty()) {
        last_error_ = "HavenVulkanEngine not initialized or empty prompt.";
        return false;
    }
    const int total = static_cast<int>(tokens.size());
    if (start_pos < 0 || start_pos + total > impl_->max_seq_len_runtime) {
        last_error_ = "Vulkan prefill range [" + std::to_string(start_pos) + ", " +
                      std::to_string(start_pos + total) + ") exceeds KV cache capacity " +
                      std::to_string(impl_->max_seq_len_runtime) + ".";
        return false;
    }
    const int D = static_cast<int>(impl_->mc.embedding_dim);
    auto t0 = std::chrono::high_resolution_clock::now();
    int offset = 0;
    while (offset < total) {
        int chunk = std::min(impl_->max_S, total - offset);
        if (!mm_slices.empty()) {
            for (const auto& sl : mm_slices) {
                if (!sl.bidirectional || sl.num_tokens <= 0) continue;
                const int sl_start = sl.token_offset;
                const int sl_end   = sl.token_offset + sl.num_tokens;
                if (sl_start > offset && sl_start < offset + chunk && sl_end > offset + chunk && sl.num_tokens <= impl_->max_S) {
                    chunk = sl_start - offset;
                }
            }
        }
        std::vector<MultimodalEmbeddingSlice> local_slices;
        for (const auto& sl : mm_slices) {
            if (!sl.embeddings || sl.num_tokens <= 0) continue;
            const int ov_start = std::max(offset, sl.token_offset);
            const int ov_end   = std::min(offset + chunk, sl.token_offset + sl.num_tokens);
            if (ov_end > ov_start) {
                MultimodalEmbeddingSlice loc;
                loc.token_offset  = ov_start - offset;
                loc.num_tokens    = ov_end - ov_start;
                loc.embeddings    = sl.embeddings + static_cast<size_t>(ov_start - sl.token_offset) * static_cast<size_t>(D);
                loc.bidirectional = sl.bidirectional;
                local_slices.push_back(loc);
            }
        }
        const bool is_last = (offset + chunk == total);
        if (!impl_->run_prefill_chunk(tokens.data() + offset, chunk, start_pos + offset,
                                      is_last ? out_last_logits : nullptr,
                                      is_last ? out_next_token : nullptr,
                                      last_error_,
                                      local_slices.empty() ? nullptr : &local_slices)) {
            return false;
        }
        offset += chunk;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    metrics_.last_prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

} // namespace haven
