#pragma once

#include "haven_engine.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace haven {

struct VulkanEngineConfig {
    int  device_id = 0;                 // Index into Vulkan GPU list (discrete GPUs sorted first!)
    int  max_seq_len = 2048;            // Static FP32 KV cache capacity per KV-owning layer
    int  max_prefill_chunk = 128;       // Max tokens per batched prefill submission
    bool host_resident_pleias = false;  // Keep Pleias per_layer_token_embd on host RAM (~2.15 GiB VRAM saved on E4B!)
    bool reuse_decode_cb = true;        // Pre-record reusable B=1 decode command buffer (1 vkQueueSubmit per token!)
    bool verbose = false;
};

struct VulkanEngineMetrics {
    std::string device_name;
    std::string vendor_name;
    uint32_t    api_version_major = 0;
    uint32_t    api_version_minor = 0;
    uint32_t    api_version_patch = 0;
    size_t      total_vram_bytes = 0;
    size_t      weight_vram_bytes = 0;
    size_t      kv_vram_bytes = 0;
    size_t      scratch_vram_bytes = 0;
    double      upload_ms = 0.0;
    double      last_prefill_ms = 0.0;
    double      last_decode_ms = 0.0;
};

// Native Zero-SDK-Link Cross-Vendor Vulkan 1.3 Compute GPU Backend for haven.cpp
// Supports AMD Radeon (RDNA 2/3/4 RX 6000/7000/9000), NVIDIA GeForce/RTX, Intel Arc/Xe, and Apple MoltenVK.
// Loads vulkan-1.dll / libvulkan.so.1 dynamically at runtime (no link-time Vulkan SDK dependency!),
// uploads raw GGUF quantized blocks directly to DEVICE_LOCAL VRAM (IQ4_XS, IQ4_NL, Q6_K, Q5_K, Q4_K,
// Q8_0, Q5_1, Q5_0, Q4_0, BF16, F16, F32), executes exact-FP32-activation quantized compute shaders,
// Block-FWHT for Gemma 4.5 Turbo, Hybrid SWA+Global GQA attention with FP32 KV cache, Pleias per-layer
// injection, and single-submission reusable decode command buffers!
class HavenVulkanEngine {
public:
    HavenVulkanEngine();
    ~HavenVulkanEngine();

    HavenVulkanEngine(const HavenVulkanEngine&) = delete;
    HavenVulkanEngine& operator=(const HavenVulkanEngine&) = delete;

    // Runtime & compile-time capability probes (safe on non-Vulkan builds & systems without GPU drivers)
    static bool is_vulkan_compiled();
    static int get_device_count();
    static std::string get_device_summary(int device_id = 0);
    static uint64_t get_device_vram_bytes(int device_id = 0);

    bool initialize(const HavenEngine& host_engine, const VulkanEngineConfig& cfg = {});
    void shutdown();

    bool is_initialized() const { return initialized_; }
    const VulkanEngineConfig& get_config() const { return cfg_; }
    const VulkanEngineMetrics& get_metrics() const { return metrics_; }
    std::string get_last_error() const { return last_error_; }

    bool reset_kv_cache();

    // Single-token forward step at sequence position `pos`.
    // - If out_logits != nullptr: copies [vocab_size] F32 logits to host and optionally writes argmax into out_next_token.
    // - If out_logits == nullptr: runs 2-stage on-GPU argmax and transfers only 4 bytes (uint32_t) D2H!
    bool forward_decode(uint32_t token, int pos, float* out_logits, uint32_t* out_next_token);

    // Multi-token prompt prefill starting at `start_pos` (4-token register-tiled quantized shaders).
    bool forward_prefill(const std::vector<uint32_t>& tokens,
                         int start_pos,
                         float* out_last_logits,
                         uint32_t* out_next_token);

    // Multimodal prompt prefill injecting projected SigLIP vision embeddings at image soft-token
    // spans, with Pleias pad_token_id routing and Gemma 4 bidirectional SWA image masking on GPU.
    bool forward_prefill_multimodal(const std::vector<uint32_t>& tokens,
                                    int start_pos,
                                    const std::vector<MultimodalEmbeddingSlice>& mm_slices,
                                    float* out_last_logits,
                                    uint32_t* out_next_token);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool initialized_ = false;
    VulkanEngineConfig cfg_{};
    VulkanEngineMetrics metrics_{};
    std::string last_error_;
};

} // namespace haven
