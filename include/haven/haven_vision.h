#pragma once

#include "haven_types.h"
#include "haven_gguf.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace haven {

// Interleaved 8-bit RGB image buffer (width * height * 3 bytes: R, G, B)
struct VisionImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;

    bool valid() const {
        return width > 0 && height > 0 &&
               rgb.size() == static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL;
    }
};

// Describes a contiguous span of projected visual soft tokens to inject during prefill
struct MultimodalEmbeddingSlice {
    int token_offset = 0;            // Index within the `tokens` array passed to forward_batch_multimodal
    int num_tokens = 0;              // Number of contiguous soft-token slots replaced by `embeddings`
    const float* embeddings = nullptr; // [num_tokens * llm_dim] row-major FP32 (already in LLM hidden space)
    bool bidirectional = false;      // True on Gemma 4 26B/31B (SWA bidirectional attention within image span)
};

// Output of HavenVisionEncoder::encode_image()
struct EncodedVisionImage {
    int orig_width = 0;
    int orig_height = 0;
    int resized_width = 0;
    int resized_height = 0;
    int patch_grid_w = 0;
    int patch_grid_h = 0;
    int soft_grid_w = 0;
    int soft_grid_h = 0;
    int num_soft_tokens = 0;
    int llm_dim = 0;
    bool use_bidirectional_swa = false;
    double encode_ms = 0.0;
    std::vector<float> embeddings;   // [num_soft_tokens * llm_dim] FP32
};

// Parsed Gemma 4 SigLIP Vision Tower Configuration
struct VisionEncoderConfig {
    uint32_t num_layers = 0;
    uint32_t embedding_dim = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_heads = 0;
    uint32_t head_dim = 0;
    uint32_t patch_size = 16;
    uint32_t num_channels = 3;
    uint32_t pooling_kernel_size = 3;
    uint32_t llm_dim = 0;
    uint32_t pos_table_size = 0;
    float    rms_norm_eps = 1e-6f;
    float    rope_theta = 100.0f;
    bool     use_clipped_linears = false;   // E2B / E4B ClippableLinear input/output clamps
    bool     standardize = false;           // 26B / 31B post-pool (h - std_bias) * std_scale
    bool     use_bidirectional_swa = false; // 26B / 31B Gemma 4 use_bidirectional_attention == "vision"
    uint32_t boi_token_id = 255999;         // <|image>
    uint32_t image_token_id = 258880;       // <|image|>
    uint32_t eoi_token_id = 258882;         // <image|>
};

// ============================================================================
// Native Single-File Gemma 4 SigLIP Multimodal Vision Encoder
// ============================================================================
// Directly consumes embedded `v.*` and `mm.input_projection.weight` tensors
// from single-file Gemma 4 / 4.5 Turbo & Ava 4.5 `*-mmproj.gguf` archives
// (zero external mmproj sidecar needed, zero Python/PyTorch runtime).
//
// Supports BOTH Gemma 4 Vision families bit-faithfully:
//   - E2B / E4B : 16L, D_v=768,  F_v=3072, 12H (HD=64), ClippableLinear
//   - 26B / 31B : 27L, D_v=1152, F_v=4304, 16H (HD=72), std_bias/std_scale + SWA bidir
// ============================================================================
class HavenVisionEncoder {
public:
    HavenVisionEncoder() = default;
    ~HavenVisionEncoder() = default;

    // Loads embedded vision tensors from an already-opened GGUF loader (zero copy).
    // Returns false cleanly if the GGUF is text-only (no `v.patch_embd.weight` / `mm.input_projection.weight`).
    bool load_from_gguf(const GgufLoader& loader);
    void clear();

    bool is_loaded() const { return loaded_; }
    const VisionEncoderConfig& get_config() const { return cfg_; }

    // ------------------------------------------------------------------------
    // Image I/O, Base64, & Gemma 4 Image Processor Utilities (public for tests)
    // ------------------------------------------------------------------------
    static std::vector<uint8_t> base64_decode(const std::string& b64);
    static bool decode_image_bytes(const uint8_t* data, size_t len, VisionImageRGB& out, std::string& err);
    static bool load_image_file(const std::string& path, VisionImageRGB& out, std::string& err);

    // Parses OpenAI `image_url` (`data:image/...;base64,...`) or (when `allow_local_paths == true`)
    // a local filesystem image path. HTTP servers MUST keep `allow_local_paths == false`.
    static bool decode_data_uri_or_path(const std::string& url,
                                        VisionImageRGB& out,
                                        std::string& err,
                                        bool allow_local_paths = false);

    // Exact port of transformers Gemma4 `get_aspect_ratio_preserving_size`
    static bool compute_target_size(int src_h, int src_w,
                                    int patch_size,
                                    int max_soft_tokens,
                                    int pooling_kernel_size,
                                    int& out_h, int& out_w);

    // Separable 2-pass Catmull-Rom (a=-0.5) anti-aliased bicubic resizer matching PIL.Image.BICUBIC
    static VisionImageRGB resize_bicubic(const VisionImageRGB& src, int target_w, int target_h);

    // Exact Gemma 4 2D Axial RoPE (first half rotated by x, second half rotated by y, NeoX split-half)
    static void apply_axial_rope_2d(float* x,
                                    int n_patches,
                                    int num_heads,
                                    int head_dim,
                                    const int* pos_xy,
                                    float rope_theta = 100.0f);

    // Exact Gemma 4 k x k 2D spatial average pooling + sqrt(dim) scaling in FP32
    static void pool_spatial_2d(const float* patch_states,
                                int patch_h, int patch_w,
                                int dim, int k,
                                float* out_soft);

    // ------------------------------------------------------------------------
    // Full Vision Encoding Pipeline -> Projected LLM Soft-Token Embeddings
    // ------------------------------------------------------------------------
    bool encode_image(const VisionImageRGB& img,
                      EncodedVisionImage& out,
                      std::string& err,
                      int max_soft_tokens = 280) const;

    bool encode_image_file(const std::string& path,
                           EncodedVisionImage& out,
                           std::string& err,
                           int max_soft_tokens = 280) const;

    bool encode_image_bytes(const uint8_t* data, size_t len,
                            EncodedVisionImage& out,
                            std::string& err,
                            int max_soft_tokens = 280) const;

    // Raw pre-patchified CHW entry point (`patches_chw`: [n_patches, 3 * P * P] in [-1, 1],
    // `pos_xy`: [n_patches * 2] as (x, y) pairs) — enables exact numerical parity tests vs Python!
    bool encode_patches_raw(const float* patches_chw,
                            const int* pos_xy,
                            int patch_h,
                            int patch_w,
                            EncodedVisionImage& out,
                            std::string& err) const;

private:
    struct ClippableLinearDesc {
        const TensorDesc* weight = nullptr;
        const TensorDesc* bias = nullptr;
        bool  has_in_clip = false;
        float in_min = 0.0f;
        float in_max = 0.0f;
        bool  has_out_clip = false;
        float out_min = 0.0f;
        float out_max = 0.0f;
    };

    struct VisionLayerTensors {
        const TensorDesc* ln1_w = nullptr;
        ClippableLinearDesc attn_q;
        ClippableLinearDesc attn_k;
        ClippableLinearDesc attn_v;
        const TensorDesc* attn_q_norm = nullptr;
        const TensorDesc* attn_k_norm = nullptr;
        ClippableLinearDesc attn_out;
        const TensorDesc* attn_post_norm = nullptr;
        const TensorDesc* ln2_w = nullptr;
        ClippableLinearDesc ffn_gate;
        ClippableLinearDesc ffn_up;
        ClippableLinearDesc ffn_down;
        const TensorDesc* ffn_post_norm = nullptr;
    };

    static bool read_scalar_f32(const TensorDesc* t, float& out_val);
    static void load_clip_linear(const GgufLoader& loader, const std::string& base, ClippableLinearDesc& dst);
    static void run_clip_linear(float* out,
                                const ClippableLinearDesc& lin,
                                const float* in,
                                std::vector<float>& clip_scratch,
                                int n_tokens,
                                int rows,
                                int cols);

    bool loaded_ = false;
    VisionEncoderConfig cfg_{};

    const TensorDesc* patch_embd_w_ = nullptr;
    const TensorDesc* patch_embd_b_ = nullptr;
    const TensorDesc* position_embd_w_ = nullptr;
    const TensorDesc* std_bias_ = nullptr;
    const TensorDesc* std_scale_ = nullptr;
    const TensorDesc* mm_input_proj_w_ = nullptr;
    const TensorDesc* mm_input_proj_b_ = nullptr;
    std::vector<VisionLayerTensors> layers_;

    // Cached FP32 1D vectors for norms & standardization (tiny: <200 KB total)
    std::vector<float> ones_buf_;
    std::vector<float> std_bias_f32_;
    std::vector<float> std_scale_f32_;
};

} // namespace haven
