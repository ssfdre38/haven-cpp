#include "haven/haven_vulkan.h"

namespace haven {

struct HavenVulkanEngine::Impl {};

HavenVulkanEngine::HavenVulkanEngine() = default;
HavenVulkanEngine::~HavenVulkanEngine() = default;

bool HavenVulkanEngine::is_vulkan_compiled() { return false; }
int HavenVulkanEngine::get_device_count() { return 0; }
std::string HavenVulkanEngine::get_device_summary(int) {
    return "Vulkan backend not compiled (rebuild with -DHAVEN_ENABLE_VULKAN=ON)";
}
uint64_t HavenVulkanEngine::get_device_vram_bytes(int) { return 0; }

bool HavenVulkanEngine::initialize(const HavenEngine&, const VulkanEngineConfig&) {
    last_error_ = "Native Vulkan backend not compiled into this binary (rebuild with -DHAVEN_ENABLE_VULKAN=ON).";
    return false;
}

void HavenVulkanEngine::shutdown() { initialized_ = false; }
bool HavenVulkanEngine::reset_kv_cache() { return false; }

bool HavenVulkanEngine::forward_decode(uint32_t, int, float*, uint32_t*) {
    last_error_ = "Native Vulkan backend not compiled.";
    return false;
}

bool HavenVulkanEngine::forward_prefill(const std::vector<uint32_t>&, int, float*, uint32_t*) {
    last_error_ = "Native Vulkan backend not compiled.";
    return false;
}

bool HavenVulkanEngine::forward_prefill_multimodal(const std::vector<uint32_t>&, int,
                                                   const std::vector<MultimodalEmbeddingSlice>&,
                                                   float*, uint32_t*) {
    last_error_ = "Native Vulkan backend not compiled.";
    return false;
}

} // namespace haven
