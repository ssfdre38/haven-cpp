#include "haven/haven_vision.h"
#include "haven/haven_avx2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>

// Suppress third-party warnings strictly inside stb_image.h while keeping /W4 -Wall -Wextra at 0 warnings
#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "haven/third_party/stb_image.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace haven {

namespace {

static constexpr size_t kMaxImageFileBytes = 32ULL * 1024ULL * 1024ULL;
static constexpr int    kMaxImageDimension = 16384;

static void extract_f32_vec(const TensorDesc* t, int expected_len, std::vector<float>& out, float default_val = 1.0f) {
    out.assign(static_cast<size_t>(expected_len), default_val);
    if (!t || !t->data || expected_len <= 0) return;
    if (t->type == QuantType::F32) {
        const size_t avail = (t->size_bytes > 0) ? (t->size_bytes / sizeof(float)) : static_cast<size_t>(expected_len);
        const size_t n = std::min(static_cast<size_t>(expected_len), avail);
        std::memcpy(out.data(), t->data, n * sizeof(float));
    } else if (t->type == QuantType::F16) {
        const size_t avail = (t->size_bytes > 0) ? (t->size_bytes / sizeof(uint16_t)) : static_cast<size_t>(expected_len);
        const size_t n = std::min(static_cast<size_t>(expected_len), avail);
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        for (size_t i = 0; i < n; ++i) out[i] = Avx2Math::fp16_to_fp32(src[i]);
    } else if (t->type == QuantType::BF16) {
        const size_t avail = (t->size_bytes > 0) ? (t->size_bytes / sizeof(uint16_t)) : static_cast<size_t>(expected_len);
        const size_t n = std::min(static_cast<size_t>(expected_len), avail);
        const auto* src = reinterpret_cast<const uint16_t*>(t->data);
        for (size_t i = 0; i < n; ++i) out[i] = Avx2Math::bf16_to_fp32(src[i]);
    }
}

// Catmull-Rom cubic kernel (a = -0.5, identical to PIL.Image.Resampling.BICUBIC)
static inline double bicubic_kernel(double x) {
    x = std::abs(x);
    if (x < 1.0) {
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    }
    if (x < 2.0) {
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    }
    return 0.0;
}

struct ResampleTap {
    int start = 0;
    int count = 0;
    std::vector<double> weights;
};

static std::vector<ResampleTap> build_bicubic_taps(int src_len, int dst_len) {
    std::vector<ResampleTap> taps(static_cast<size_t>(dst_len));
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filter_scale = (scale > 1.0) ? scale : 1.0;
    const double support = 2.0 * filter_scale;

    for (int i = 0; i < dst_len; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        int xmin = static_cast<int>(std::floor(center - support + 0.5));
        int xmax = static_cast<int>(std::ceil(center + support - 0.5));
        xmin = std::max(0, xmin);
        xmax = std::min(src_len, xmax);
        if (xmax <= xmin) {
            xmin = std::clamp(static_cast<int>(std::floor(center)), 0, src_len - 1);
            xmax = xmin + 1;
        }
        ResampleTap& tap = taps[static_cast<size_t>(i)];
        tap.start = xmin;
        tap.count = xmax - xmin;
        tap.weights.resize(static_cast<size_t>(tap.count));

        double wsum = 0.0;
        const double inv_fs = 1.0 / filter_scale;
        for (int k = 0; k < tap.count; ++k) {
            const double dx = ((static_cast<double>(xmin + k) + 0.5) - center) * inv_fs;
            const double w = bicubic_kernel(dx);
            tap.weights[static_cast<size_t>(k)] = w;
            wsum += w;
        }
        if (wsum != 0.0) {
            const double inv_sum = 1.0 / wsum;
            for (double& w : tap.weights) w *= inv_sum;
        } else {
            tap.weights[0] = 1.0;
        }
    }
    return taps;
}

static inline uint8_t clamp_u8(double v) {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return static_cast<uint8_t>(std::lround(v));
}

static int snap_supported_soft_tokens(int requested) {
    static constexpr int kSupported[] = {70, 140, 280, 560, 1120};
    if (requested <= kSupported[0]) return kSupported[0];
    for (int s : kSupported) {
        if (requested <= s) return s;
    }
    return kSupported[4];
}

} // namespace

// ============================================================================
// Static Utilities: Base64, Image Decode, Gemma 4 Resize, 2D RoPE, Pooling
// ============================================================================

std::vector<uint8_t> HavenVisionEncoder::base64_decode(const std::string& b64) {
    static const int8_t kDecTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : b64) {
        if (c == '=') break;
        const int8_t d = kDecTable[c];
        if (d < 0) continue; // Ignore whitespace/newlines inside base64 stream
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

bool HavenVisionEncoder::decode_image_bytes(const uint8_t* data, size_t len, VisionImageRGB& out, std::string& err) {
    out = {};
    if (!data || len == 0) {
        err = "Empty image byte buffer";
        return false;
    }
    if (len > kMaxImageFileBytes || len > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "Image payload exceeds 32 MiB safety limit";
        return false;
    }

    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(len), &w, &h, &comp)) {
        err = std::string("Unsupported or corrupt image format: ") +
              (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }
    if (w <= 0 || h <= 0 || w > kMaxImageDimension || h > kMaxImageDimension) {
        err = "Image dimensions out of safe bounds (" + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }

    // Decode directly to 3-channel RGB (matches Gemma4ImageProcessorPil do_convert_rgb=True)
    unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
    if (!pixels) {
        err = std::string("Image decode failed: ") +
              (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        return false;
    }

    out.width = w;
    out.height = h;
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
    out.rgb.assign(pixels, pixels + nbytes);
    stbi_image_free(pixels);
    return true;
}

bool HavenVisionEncoder::load_image_file(const std::string& path, VisionImageRGB& out, std::string& err) {
    out = {};
    if (path.empty()) {
        err = "Empty image file path";
        return false;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        err = "Cannot open image file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || static_cast<size_t>(sz) > kMaxImageFileBytes) {
        err = "Image file size invalid or exceeds 32 MiB limit: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err = "Failed reading image file: " + path;
        return false;
    }
    return decode_image_bytes(buf.data(), buf.size(), out, err);
}

bool HavenVisionEncoder::decode_data_uri_or_path(const std::string& url,
                                                 VisionImageRGB& out,
                                                 std::string& err,
                                                 bool allow_local_paths) {
    out = {};
    if (url.empty()) {
        err = "Empty image_url";
        return false;
    }
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) {
            err = "Malformed data: URI (missing comma separator)";
            return false;
        }
        const std::string meta = url.substr(0, comma);
        if (meta.find(";base64") == std::string::npos) {
            err = "Only base64-encoded data:image/*;base64,... URIs are supported";
            return false;
        }
        auto bytes = base64_decode(url.substr(comma + 1));
        if (bytes.empty()) {
            err = "Base64 image payload decoded to 0 bytes";
            return false;
        }
        return decode_image_bytes(bytes.data(), bytes.size(), out, err);
    }
    if (!allow_local_paths) {
        err = "Remote/local image URLs are disabled over HTTP for security; send a base64 data:image/...;base64,... URI";
        return false;
    }
    return load_image_file(url, out, err);
}

bool HavenVisionEncoder::compute_target_size(int src_h, int src_w,
                                             int patch_size,
                                             int max_soft_tokens,
                                             int pooling_kernel_size,
                                             int& out_h, int& out_w) {
    if (src_h <= 0 || src_w <= 0 || patch_size <= 0 || pooling_kernel_size <= 0) {
        return false;
    }
    const int snapped_soft = snap_supported_soft_tokens(max_soft_tokens);
    const int k2 = pooling_kernel_size * pooling_kernel_size;
    const int max_patches = snapped_soft * k2;
    const double target_px = static_cast<double>(max_patches) * static_cast<double>(patch_size) * static_cast<double>(patch_size);
    const double factor = std::sqrt(target_px / (static_cast<double>(src_h) * static_cast<double>(src_w)));
    const double ideal_h = factor * static_cast<double>(src_h);
    const double ideal_w = factor * static_cast<double>(src_w);
    const int side_mult = pooling_kernel_size * patch_size;

    int target_h = static_cast<int>(std::floor(ideal_h / static_cast<double>(side_mult))) * side_mult;
    int target_w = static_cast<int>(std::floor(ideal_w / static_cast<double>(side_mult))) * side_mult;

    if (target_h == 0 && target_w == 0) {
        target_h = side_mult;
        target_w = side_mult;
    } else {
        const int max_side_length = (max_patches / k2) * side_mult;
        if (target_h == 0) {
            target_h = side_mult;
            const int ratio = std::max(1, static_cast<int>(std::floor(static_cast<double>(src_w) / static_cast<double>(src_h))));
            target_w = std::min(ratio * side_mult, max_side_length);
        } else if (target_w == 0) {
            target_w = side_mult;
            const int ratio = std::max(1, static_cast<int>(std::floor(static_cast<double>(src_h) / static_cast<double>(src_w))));
            target_h = std::min(ratio * side_mult, max_side_length);
        }
    }

    if (target_h <= 0 || target_w <= 0 ||
        static_cast<double>(target_h) * static_cast<double>(target_w) > target_px + 1e-6) {
        return false;
    }
    out_h = target_h;
    out_w = target_w;
    return true;
}

VisionImageRGB HavenVisionEncoder::resize_bicubic(const VisionImageRGB& src, int target_w, int target_h) {
    VisionImageRGB dst;
    if (!src.valid() || target_w <= 0 || target_h <= 0) return dst;
    if (src.width == target_w && src.height == target_h) {
        return src;
    }

    const int sw = src.width;
    const int sh = src.height;

    // Pass 1: Horizontal resample [sh, sw, 3] -> [sh, target_w, 3] in FP64/FP32
    const auto x_taps = build_bicubic_taps(sw, target_w);
    std::vector<float> tmp(static_cast<size_t>(sh) * static_cast<size_t>(target_w) * 3ULL, 0.0f);

    #pragma omp parallel for if(sh >= 32) schedule(static)
    for (int y = 0; y < sh; ++y) {
        const uint8_t* src_row = src.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3ULL;
        float* tmp_row = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(target_w) * 3ULL;
        for (int x = 0; x < target_w; ++x) {
            const auto& tap = x_taps[static_cast<size_t>(x)];
            double r = 0.0, g = 0.0, b = 0.0;
            for (int k = 0; k < tap.count; ++k) {
                const uint8_t* px = src_row + static_cast<size_t>(tap.start + k) * 3ULL;
                const double w = tap.weights[static_cast<size_t>(k)];
                r += w * static_cast<double>(px[0]);
                g += w * static_cast<double>(px[1]);
                b += w * static_cast<double>(px[2]);
            }
            tmp_row[static_cast<size_t>(x) * 3ULL + 0] = static_cast<float>(r);
            tmp_row[static_cast<size_t>(x) * 3ULL + 1] = static_cast<float>(g);
            tmp_row[static_cast<size_t>(x) * 3ULL + 2] = static_cast<float>(b);
        }
    }

    // Pass 2: Vertical resample [sh, target_w, 3] -> [target_h, target_w, 3]
    const auto y_taps = build_bicubic_taps(sh, target_h);
    dst.width = target_w;
    dst.height = target_h;
    dst.rgb.resize(static_cast<size_t>(target_h) * static_cast<size_t>(target_w) * 3ULL);

    #pragma omp parallel for if(target_h >= 32) schedule(static)
    for (int y = 0; y < target_h; ++y) {
        const auto& tap = y_taps[static_cast<size_t>(y)];
        uint8_t* dst_row = dst.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(target_w) * 3ULL;
        for (int x = 0; x < target_w; ++x) {
            double r = 0.0, g = 0.0, b = 0.0;
            for (int k = 0; k < tap.count; ++k) {
                const float* tp = tmp.data() + (static_cast<size_t>(tap.start + k) * static_cast<size_t>(target_w) + static_cast<size_t>(x)) * 3ULL;
                const double w = tap.weights[static_cast<size_t>(k)];
                r += w * static_cast<double>(tp[0]);
                g += w * static_cast<double>(tp[1]);
                b += w * static_cast<double>(tp[2]);
            }
            dst_row[static_cast<size_t>(x) * 3ULL + 0] = clamp_u8(r);
            dst_row[static_cast<size_t>(x) * 3ULL + 1] = clamp_u8(g);
            dst_row[static_cast<size_t>(x) * 3ULL + 2] = clamp_u8(b);
        }
    }
    return dst;
}

void HavenVisionEncoder::apply_axial_rope_2d(float* x,
                                             int n_patches,
                                             int num_heads,
                                             int head_dim,
                                             const int* pos_xy,
                                             float rope_theta) {
    if (!x || !pos_xy || n_patches <= 0 || num_heads <= 0 || head_dim < 4 || (head_dim % 4) != 0) {
        return;
    }
    const int spatial_dim = head_dim / 2;
    const int pairs = spatial_dim / 2;
    const double base = static_cast<double>(rope_theta > 0.0f ? rope_theta : 100.0f);

    std::vector<double> inv_freq(static_cast<size_t>(pairs));
    for (int i = 0; i < pairs; ++i) {
        inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(spatial_dim));
    }

    const int stride = num_heads * head_dim;
    #pragma omp parallel
    {
        std::vector<double> cos_x(static_cast<size_t>(pairs));
        std::vector<double> sin_x(static_cast<size_t>(pairs));
        std::vector<double> cos_y(static_cast<size_t>(pairs));
        std::vector<double> sin_y(static_cast<size_t>(pairs));

        #pragma omp for schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            const double px = static_cast<double>(pos_xy[static_cast<size_t>(p) * 2ULL + 0]);
            const double py = static_cast<double>(pos_xy[static_cast<size_t>(p) * 2ULL + 1]);

            for (int i = 0; i < pairs; ++i) {
                const double ax = px * inv_freq[static_cast<size_t>(i)];
                const double ay = py * inv_freq[static_cast<size_t>(i)];
                cos_x[static_cast<size_t>(i)] = std::cos(ax);
                sin_x[static_cast<size_t>(i)] = std::sin(ax);
                cos_y[static_cast<size_t>(i)] = std::cos(ay);
                sin_y[static_cast<size_t>(i)] = std::sin(ay);
            }

            float* xp = x + static_cast<size_t>(p) * static_cast<size_t>(stride);
            for (int h = 0; h < num_heads; ++h) {
                float* xh = xp + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
                // First half [0 .. spatial_dim-1]: X coordinate NeoX split-half rotation
                for (int i = 0; i < pairs; ++i) {
                    const double x0 = static_cast<double>(xh[i]);
                    const double x1 = static_cast<double>(xh[i + pairs]);
                    const double cx = cos_x[static_cast<size_t>(i)];
                    const double sx = sin_x[static_cast<size_t>(i)];
                    xh[i]         = static_cast<float>(x0 * cx - x1 * sx);
                    xh[i + pairs] = static_cast<float>(x1 * cx + x0 * sx);
                }
                // Second half [spatial_dim .. head_dim-1]: Y coordinate NeoX split-half rotation
                float* yh = xh + spatial_dim;
                for (int i = 0; i < pairs; ++i) {
                    const double y0 = static_cast<double>(yh[i]);
                    const double y1 = static_cast<double>(yh[i + pairs]);
                    const double cy = cos_y[static_cast<size_t>(i)];
                    const double sy = sin_y[static_cast<size_t>(i)];
                    yh[i]         = static_cast<float>(y0 * cy - y1 * sy);
                    yh[i + pairs] = static_cast<float>(y1 * cy + y0 * sy);
                }
            }
        }
    }
}

void HavenVisionEncoder::pool_spatial_2d(const float* patch_states,
                                         int patch_h, int patch_w,
                                         int dim, int k,
                                         float* out_soft) {
    if (!patch_states || !out_soft || patch_h <= 0 || patch_w <= 0 || dim <= 0 || k <= 0) return;
    if ((patch_h % k) != 0 || (patch_w % k) != 0) return;

    const int soft_h = patch_h / k;
    const int soft_w = patch_w / k;
    const double inv_k2 = 1.0 / static_cast<double>(k * k);
    const double scale = std::sqrt(static_cast<double>(dim)) * inv_k2;

    #pragma omp parallel for if(soft_h * soft_w >= 16) schedule(static)
    for (int gy = 0; gy < soft_h; ++gy) {
        for (int gx = 0; gx < soft_w; ++gx) {
            float* dst = out_soft + static_cast<size_t>(gy * soft_w + gx) * static_cast<size_t>(dim);
            std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
            for (int dy = 0; dy < k; ++dy) {
                const int py = gy * k + dy;
                for (int dx = 0; dx < k; ++dx) {
                    const int px = gx * k + dx;
                    const float* src = patch_states + static_cast<size_t>(py * patch_w + px) * static_cast<size_t>(dim);
                    for (int d = 0; d < dim; ++d) {
                        dst[d] += src[d];
                    }
                }
            }
            const float fscale = static_cast<float>(scale);
            for (int d = 0; d < dim; ++d) {
                dst[d] *= fscale;
            }
        }
    }
}

// ============================================================================
// GGUF Loading & ClippableLinear Execution
// ============================================================================

bool HavenVisionEncoder::read_scalar_f32(const TensorDesc* t, float& out_val) {
    if (!t || !t->data) return false;
    if (t->type == QuantType::F32) {
        std::memcpy(&out_val, t->data, sizeof(float));
        return true;
    }
    if (t->type == QuantType::F16) {
        uint16_t h = 0;
        std::memcpy(&h, t->data, sizeof(uint16_t));
        out_val = Avx2Math::fp16_to_fp32(h);
        return true;
    }
    if (t->type == QuantType::BF16) {
        uint16_t b = 0;
        std::memcpy(&b, t->data, sizeof(uint16_t));
        out_val = Avx2Math::bf16_to_fp32(b);
        return true;
    }
    return false;
}

void HavenVisionEncoder::load_clip_linear(const GgufLoader& loader, const std::string& base, ClippableLinearDesc& dst) {
    dst = {};
    dst.weight = loader.get_tensor(base + ".weight");
    dst.bias   = loader.get_tensor(base + ".bias");
    float imin = 0.0f, imax = 0.0f, omin = 0.0f, omax = 0.0f;
    if (read_scalar_f32(loader.get_tensor(base + ".input_min"), imin) &&
        read_scalar_f32(loader.get_tensor(base + ".input_max"), imax)) {
        dst.has_in_clip = true;
        dst.in_min = imin;
        dst.in_max = imax;
    }
    if (read_scalar_f32(loader.get_tensor(base + ".output_min"), omin) &&
        read_scalar_f32(loader.get_tensor(base + ".output_max"), omax)) {
        dst.has_out_clip = true;
        dst.out_min = omin;
        dst.out_max = omax;
    }
}

void HavenVisionEncoder::run_clip_linear(float* out,
                                         const ClippableLinearDesc& lin,
                                         const float* in,
                                         std::vector<float>& clip_scratch,
                                         int n_tokens,
                                         int rows,
                                         int cols) {
    if (!out || !lin.weight || !in || n_tokens <= 0 || rows <= 0 || cols <= 0) return;

    const float* src = in;
    if (lin.has_in_clip) {
        const size_t total_in = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols);
        if (clip_scratch.size() < total_in) clip_scratch.resize(total_in);
        const float lo = lin.in_min;
        const float hi = lin.in_max;
        #pragma omp parallel for if(total_in >= 16384) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(total_in); ++i) {
            clip_scratch[static_cast<size_t>(i)] = std::clamp(in[i], lo, hi);
        }
        src = clip_scratch.data();
    }

    Avx2Math::gemm_f32(out, rows, *lin.weight, src, cols, n_tokens, rows, cols);

    if (lin.bias) {
        for (int t = 0; t < n_tokens; ++t) {
            Avx2Math::add_bias(out + static_cast<size_t>(t) * static_cast<size_t>(rows), *lin.bias, rows);
        }
    }

    if (lin.has_out_clip) {
        const size_t total_out = static_cast<size_t>(n_tokens) * static_cast<size_t>(rows);
        const float lo = lin.out_min;
        const float hi = lin.out_max;
        #pragma omp parallel for if(total_out >= 16384) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(total_out); ++i) {
            out[i] = std::clamp(out[i], lo, hi);
        }
    }
}

void HavenVisionEncoder::clear() {
    loaded_ = false;
    cfg_ = {};
    patch_embd_w_ = nullptr;
    patch_embd_b_ = nullptr;
    position_embd_w_ = nullptr;
    std_bias_ = nullptr;
    std_scale_ = nullptr;
    mm_input_proj_w_ = nullptr;
    mm_input_proj_b_ = nullptr;
    layers_.clear();
    ones_buf_.clear();
    std_bias_f32_.clear();
    std_scale_f32_.clear();
}

bool HavenVisionEncoder::load_from_gguf(const GgufLoader& loader) {
    clear();

    const TensorDesc* pe = loader.get_tensor("v.patch_embd.weight");
    const TensorDesc* pos = loader.get_tensor("v.position_embd.weight");
    const TensorDesc* proj = loader.get_tensor("mm.input_projection.weight");
    if (!pe || !pos || !proj) {
        return false; // Text-only GGUF
    }

    const auto& mc = loader.get_config();
    cfg_.num_layers          = mc.vision_num_layers;
    cfg_.embedding_dim       = mc.vision_embedding_dim;
    cfg_.hidden_dim          = mc.vision_hidden_dim;
    cfg_.num_heads           = mc.vision_num_heads;
    cfg_.patch_size          = mc.vision_patch_size > 0 ? mc.vision_patch_size : 16u;
    cfg_.num_channels        = mc.vision_num_channels > 0 ? mc.vision_num_channels : 3u;
    cfg_.pooling_kernel_size = mc.vision_pooling_kernel_size > 0 ? mc.vision_pooling_kernel_size : 3u;
    cfg_.rms_norm_eps        = mc.vision_rms_norm_eps > 0.0f ? mc.vision_rms_norm_eps : 1e-6f;
    cfg_.rope_theta          = mc.vision_rope_theta > 0.0f ? mc.vision_rope_theta : 100.0f;
    cfg_.llm_dim             = mc.embedding_dim;

    // Infer missing geometry from tensor shapes if GGUF omitted optional KVs
    if (cfg_.embedding_dim == 0 && !pe->shape.empty()) {
        cfg_.embedding_dim = static_cast<uint32_t>(pe->shape.back());
    }
    if (cfg_.llm_dim == 0 && proj->shape.size() >= 2) {
        cfg_.llm_dim = static_cast<uint32_t>(proj->shape[1]);
    }
    if (cfg_.num_layers == 0) {
        for (uint32_t l = 0; l < 128; ++l) {
            if (!loader.get_tensor("v.blk." + std::to_string(l) + ".attn_q.weight")) break;
            cfg_.num_layers = l + 1;
        }
    }
    if (cfg_.num_layers == 0 || cfg_.embedding_dim == 0 || cfg_.llm_dim == 0) {
        return false;
    }

    if (const TensorDesc* fg0 = loader.get_tensor("v.blk.0.ffn_gate.weight");
        cfg_.hidden_dim == 0 && fg0 && fg0->shape.size() >= 2) {
        cfg_.hidden_dim = static_cast<uint32_t>(fg0->shape[1]);
    }
    if (const TensorDesc* qn0 = loader.get_tensor("v.blk.0.attn_q_norm.weight");
        qn0 && !qn0->shape.empty()) {
        cfg_.head_dim = static_cast<uint32_t>(qn0->shape[0]);
    }
    if (cfg_.num_heads == 0 && cfg_.head_dim > 0) {
        cfg_.num_heads = cfg_.embedding_dim / cfg_.head_dim;
    }
    if (cfg_.head_dim == 0 && cfg_.num_heads > 0) {
        cfg_.head_dim = cfg_.embedding_dim / cfg_.num_heads;
    }
    if (cfg_.num_heads == 0 || cfg_.head_dim == 0 || cfg_.hidden_dim == 0 ||
        cfg_.num_heads * cfg_.head_dim != cfg_.embedding_dim) {
        return false;
    }

    // Position table size: v.position_embd.weight has GGUF shape [D_v, pos_table_size, 2]
    if (pos->shape.size() >= 3 && pos->shape[0] == cfg_.embedding_dim && pos->shape[2] == 2) {
        cfg_.pos_table_size = static_cast<uint32_t>(pos->shape[1]);
    } else {
        return false;
    }

    patch_embd_w_    = pe;
    patch_embd_b_    = loader.get_tensor("v.patch_embd.bias");
    position_embd_w_ = pos;
    mm_input_proj_w_ = proj;
    mm_input_proj_b_ = loader.get_tensor("mm.input_projection.bias");

    std_bias_  = loader.get_tensor("v.std_bias");
    std_scale_ = loader.get_tensor("v.std_scale");
    cfg_.standardize = (std_bias_ != nullptr && std_scale_ != nullptr);
    if (cfg_.standardize) {
        extract_f32_vec(std_bias_,  static_cast<int>(cfg_.embedding_dim), std_bias_f32_,  0.0f);
        extract_f32_vec(std_scale_, static_cast<int>(cfg_.embedding_dim), std_scale_f32_, 1.0f);
    }

    layers_.resize(cfg_.num_layers);
    bool any_clipped = false;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        VisionLayerTensors& vl = layers_[l];
        vl.ln1_w = loader.get_tensor(p + "ln1.weight");
        load_clip_linear(loader, p + "attn_q", vl.attn_q);
        load_clip_linear(loader, p + "attn_k", vl.attn_k);
        load_clip_linear(loader, p + "attn_v", vl.attn_v);
        vl.attn_q_norm = loader.get_tensor(p + "attn_q_norm.weight");
        vl.attn_k_norm = loader.get_tensor(p + "attn_k_norm.weight");
        load_clip_linear(loader, p + "attn_out", vl.attn_out);
        vl.attn_post_norm = loader.get_tensor(p + "attn_post_norm.weight");
        vl.ln2_w = loader.get_tensor(p + "ln2.weight");
        load_clip_linear(loader, p + "ffn_gate", vl.ffn_gate);
        load_clip_linear(loader, p + "ffn_up", vl.ffn_up);
        load_clip_linear(loader, p + "ffn_down", vl.ffn_down);
        vl.ffn_post_norm = loader.get_tensor(p + "ffn_post_norm.weight");

        if (!vl.attn_q.weight || !vl.attn_k.weight || !vl.attn_v.weight || !vl.attn_out.weight ||
            !vl.ffn_gate.weight || !vl.ffn_up.weight || !vl.ffn_down.weight) {
            clear();
            return false;
        }
        if (vl.attn_q.has_in_clip || vl.attn_q.has_out_clip || vl.ffn_down.has_in_clip) {
            any_clipped = true;
        }
    }
    cfg_.use_clipped_linears = any_clipped;

    // Gemma 4 official config: 26B/31B (standardize=true, 27L) uses use_bidirectional_attention="vision"
    // on SWA layers; E2B/E4B (16L, ClippableLinear) uses standard causal masking.
    cfg_.use_bidirectional_swa = cfg_.standardize;

    // Resolve special multimodal token IDs from vocabulary if present
    const auto& vocab = loader.get_vocabulary();
    for (uint32_t i = 0; i < static_cast<uint32_t>(vocab.size()); ++i) {
        if (vocab[i] == "<|image>")       cfg_.boi_token_id   = i;
        else if (vocab[i] == "<|image|>") cfg_.image_token_id = i;
        else if (vocab[i] == "<image|>")  cfg_.eoi_token_id   = i;
    }

    ones_buf_.assign(std::max<size_t>(cfg_.embedding_dim, cfg_.head_dim), 1.0f);
    loaded_ = true;
    return true;
}

// ============================================================================
// Core Native SigLIP Vision Forward Pass (AVX2+F16C+OpenMP)
// ============================================================================

bool HavenVisionEncoder::encode_patches_raw(const float* patches_chw,
                                            const int* pos_xy,
                                            int patch_h,
                                            int patch_w,
                                            EncodedVisionImage& out,
                                            std::string& err) const {
    if (!loaded_) {
        err = "HavenVisionEncoder is not loaded (model has no embedded vision tower)";
        return false;
    }
    const int k = static_cast<int>(cfg_.pooling_kernel_size);
    if (!patches_chw || !pos_xy || patch_h <= 0 || patch_w <= 0 || (patch_h % k) != 0 || (patch_w % k) != 0) {
        err = "Invalid vision patch grid dimensions";
        return false;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    const int n_patches = patch_h * patch_w;
    const int D_v       = static_cast<int>(cfg_.embedding_dim);
    const int F_v       = static_cast<int>(cfg_.hidden_dim);
    const int H_v       = static_cast<int>(cfg_.num_heads);
    const int HD        = static_cast<int>(cfg_.head_dim);
    const int D_llm     = static_cast<int>(cfg_.llm_dim);
    const int P         = static_cast<int>(cfg_.patch_size);
    const int patch_dim = static_cast<int>(cfg_.num_channels) * P * P;
    const float eps     = cfg_.rms_norm_eps;

    // 1. Patch Embedding Projection (v.patch_embd.weight is [P, P, C, D_v] -> row-major (D_v, C*P*P))
    std::vector<float> X(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v), 0.0f);
    Avx2Math::gemm_f32(X.data(), D_v, *patch_embd_w_, patches_chw, patch_dim, n_patches, D_v, patch_dim);
    if (patch_embd_b_) {
        for (int p = 0; p < n_patches; ++p) {
            Avx2Math::add_bias(X.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v), *patch_embd_b_, D_v);
        }
    }

    // 2. Separable 2D Learned Position Embedding: table[0][x] + table[1][y]
    const uint32_t tbl_sz = cfg_.pos_table_size;
    if (position_embd_w_->type == QuantType::F32) {
        const float* pos_data = reinterpret_cast<const float*>(position_embd_w_->data);
        const float* x_table  = pos_data;
        const float* y_table  = pos_data + static_cast<size_t>(tbl_sz) * static_cast<size_t>(D_v);
        #pragma omp parallel for if(n_patches >= 32) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            const uint32_t px = std::min<uint32_t>(static_cast<uint32_t>(std::max(0, pos_xy[2 * p + 0])), tbl_sz - 1);
            const uint32_t py = std::min<uint32_t>(static_cast<uint32_t>(std::max(0, pos_xy[2 * p + 1])), tbl_sz - 1);
            const float* xe = x_table + static_cast<size_t>(px) * static_cast<size_t>(D_v);
            const float* ye = y_table + static_cast<size_t>(py) * static_cast<size_t>(D_v);
            float* dst = X.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            for (int d = 0; d < D_v; ++d) {
                dst[d] += xe[d] + ye[d];
            }
        }
    } else {
        std::vector<float> tmp_x(static_cast<size_t>(D_v));
        std::vector<float> tmp_y(static_cast<size_t>(D_v));
        for (int p = 0; p < n_patches; ++p) {
            const uint32_t px = std::min<uint32_t>(static_cast<uint32_t>(std::max(0, pos_xy[2 * p + 0])), tbl_sz - 1);
            const uint32_t py = std::min<uint32_t>(static_cast<uint32_t>(std::max(0, pos_xy[2 * p + 1])), tbl_sz - 1);
            Avx2Math::dequantize_row(tmp_x.data(), *position_embd_w_, static_cast<int>(px), D_v);
            Avx2Math::dequantize_row(tmp_y.data(), *position_embd_w_, static_cast<int>(tbl_sz + py), D_v);
            float* dst = X.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            for (int d = 0; d < D_v; ++d) {
                dst[d] += tmp_x[static_cast<size_t>(d)] + tmp_y[static_cast<size_t>(d)];
            }
        }
    }

    // Pre-allocate reusable scratch buffers for the Vision Transformer encoder
    std::vector<float> norm_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v));
    std::vector<float> q_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v));
    std::vector<float> k_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v));
    std::vector<float> v_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v));
    std::vector<float> kh_buf(static_cast<size_t>(H_v) * static_cast<size_t>(n_patches) * static_cast<size_t>(HD));
    std::vector<float> vh_buf(static_cast<size_t>(H_v) * static_cast<size_t>(n_patches) * static_cast<size_t>(HD));
    std::vector<float> attn_h_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v));
    std::vector<float> attn_o_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(D_v));
    std::vector<float> ffn_gate_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(F_v));
    std::vector<float> ffn_up_buf(static_cast<size_t>(n_patches) * static_cast<size_t>(F_v));
    std::vector<float> clip_scratch;
    if (cfg_.use_clipped_linears) {
        clip_scratch.resize(static_cast<size_t>(n_patches) * static_cast<size_t>(std::max(D_v, F_v)));
    }

    std::vector<float> ln1_w_f32, qn_w_f32, kn_w_f32, attn_post_w_f32, ln2_w_f32, ffn_post_w_f32;

    // 3. 16L / 27L Bidirectional Vision Transformer Layers
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& vl = layers_[l];
        extract_f32_vec(vl.ln1_w,          D_v, ln1_w_f32,       1.0f);
        extract_f32_vec(vl.attn_q_norm,    HD,  qn_w_f32,        1.0f);
        extract_f32_vec(vl.attn_k_norm,    HD,  kn_w_f32,        1.0f);
        extract_f32_vec(vl.attn_post_norm, D_v, attn_post_w_f32, 1.0f);
        extract_f32_vec(vl.ln2_w,          D_v, ln2_w_f32,       1.0f);
        extract_f32_vec(vl.ffn_post_norm,  D_v, ffn_post_w_f32,  1.0f);

        // 3a. Pre-Attention RMSNorm
        #pragma omp parallel for if(n_patches >= 16) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            Avx2Math::rms_norm(norm_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v),
                               X.data()        + static_cast<size_t>(p) * static_cast<size_t>(D_v),
                               ln1_w_f32.data(), D_v, eps);
        }

        // 3b. Q, K, V Projections (with optional ClippableLinear bounds)
        run_clip_linear(q_buf.data(), vl.attn_q, norm_buf.data(), clip_scratch, n_patches, D_v, D_v);
        run_clip_linear(k_buf.data(), vl.attn_k, norm_buf.data(), clip_scratch, n_patches, D_v, D_v);
        run_clip_linear(v_buf.data(), vl.attn_v, norm_buf.data(), clip_scratch, n_patches, D_v, D_v);

        // 3c. Per-Head Q-Norm, K-Norm, Parameter-Free V-Norm
        #pragma omp parallel for if(n_patches >= 16) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            float* qp = q_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            float* kp = k_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            float* vp = v_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            for (int h = 0; h < H_v; ++h) {
                float* qh = qp + static_cast<size_t>(h) * static_cast<size_t>(HD);
                float* kh = kp + static_cast<size_t>(h) * static_cast<size_t>(HD);
                float* vh = vp + static_cast<size_t>(h) * static_cast<size_t>(HD);
                if (vl.attn_q_norm) Avx2Math::rms_norm(qh, qh, qn_w_f32.data(),  HD, eps);
                if (vl.attn_k_norm) Avx2Math::rms_norm(kh, kh, kn_w_f32.data(),  HD, eps);
                Avx2Math::rms_norm(vh, vh, ones_buf_.data(), HD, eps);
            }
        }

        // 3d. 2D Axial RoPE on Q and K (theta = 100.0)
        apply_axial_rope_2d(q_buf.data(), n_patches, H_v, HD, pos_xy, cfg_.rope_theta);
        apply_axial_rope_2d(k_buf.data(), n_patches, H_v, HD, pos_xy, cfg_.rope_theta);

        // 3e. Transpose K and V into L2-cache-friendly head-major [H_v, n_patches, HD]
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < H_v; ++h) {
            float* kh_dst = kh_buf.data() + static_cast<size_t>(h) * static_cast<size_t>(n_patches) * static_cast<size_t>(HD);
            float* vh_dst = vh_buf.data() + static_cast<size_t>(h) * static_cast<size_t>(n_patches) * static_cast<size_t>(HD);
            for (int p = 0; p < n_patches; ++p) {
                const float* k_src = k_buf.data() + (static_cast<size_t>(p) * static_cast<size_t>(H_v) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                const float* v_src = v_buf.data() + (static_cast<size_t>(p) * static_cast<size_t>(H_v) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                std::memcpy(kh_dst + static_cast<size_t>(p) * static_cast<size_t>(HD), k_src, static_cast<size_t>(HD) * sizeof(float));
                std::memcpy(vh_dst + static_cast<size_t>(p) * static_cast<size_t>(HD), v_src, static_cast<size_t>(HD) * sizeof(float));
            }
        }

        // 3f. Full Bidirectional Multi-Head Self-Attention (scale = 1.0, NO causal mask!)
        const int total_hq = H_v * n_patches;
        #pragma omp parallel
        {
            std::vector<float> scores(static_cast<size_t>(n_patches));
            #pragma omp for schedule(static)
            for (int hq = 0; hq < total_hq; ++hq) {
                const int h = hq / n_patches;
                const int q_idx = hq % n_patches;
                const float* qh = q_buf.data() + (static_cast<size_t>(q_idx) * static_cast<size_t>(H_v) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                const float* kh_base = kh_buf.data() + static_cast<size_t>(h) * static_cast<size_t>(n_patches) * static_cast<size_t>(HD);
                const float* vh_base = vh_buf.data() + static_cast<size_t>(h) * static_cast<size_t>(n_patches) * static_cast<size_t>(HD);

                float max_s = -std::numeric_limits<float>::infinity();
                for (int k_idx = 0; k_idx < n_patches; ++k_idx) {
                    const float s = Avx2Math::vec_dot_f32(HD, qh, kh_base + static_cast<size_t>(k_idx) * static_cast<size_t>(HD));
                    scores[static_cast<size_t>(k_idx)] = s;
                    if (s > max_s) max_s = s;
                }

                double sum_exp = 0.0;
                for (int k_idx = 0; k_idx < n_patches; ++k_idx) {
                    const float e = std::exp(scores[static_cast<size_t>(k_idx)] - max_s);
                    scores[static_cast<size_t>(k_idx)] = e;
                    sum_exp += static_cast<double>(e);
                }
                const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;

                float* out_h = attn_h_buf.data() + (static_cast<size_t>(q_idx) * static_cast<size_t>(H_v) + static_cast<size_t>(h)) * static_cast<size_t>(HD);
                std::memset(out_h, 0, static_cast<size_t>(HD) * sizeof(float));

                for (int k_idx = 0; k_idx < n_patches; ++k_idx) {
                    const float w = scores[static_cast<size_t>(k_idx)] * inv_sum;
                    const float* vk = vh_base + static_cast<size_t>(k_idx) * static_cast<size_t>(HD);
                    int d = 0;
#if defined(__AVX2__)
                    const __m256 vw = _mm256_set1_ps(w);
                    for (; d + 8 <= HD; d += 8) {
                        __m256 acc = _mm256_loadu_ps(out_h + d);
                        __m256 vv  = _mm256_loadu_ps(vk + d);
                        _mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(vw, vv, acc));
                    }
#endif
                    for (; d < HD; ++d) out_h[d] += w * vk[d];
                }
            }
        }

        // 3g. Output Projection + Post-Attention RMSNorm + Residual 1
        run_clip_linear(attn_o_buf.data(), vl.attn_out, attn_h_buf.data(), clip_scratch, n_patches, D_v, D_v);
        #pragma omp parallel for if(n_patches >= 16) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            float* ao = attn_o_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            float* xp = X.data()          + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            if (vl.attn_post_norm) Avx2Math::rms_norm(ao, ao, attn_post_w_f32.data(), D_v, eps);
            for (int d = 0; d < D_v; ++d) xp[d] += ao[d];
        }

        // 3h. Pre-FFN RMSNorm + GeGLU MLP + Post-FFN RMSNorm + Residual 2
        #pragma omp parallel for if(n_patches >= 16) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            Avx2Math::rms_norm(norm_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v),
                               X.data()        + static_cast<size_t>(p) * static_cast<size_t>(D_v),
                               ln2_w_f32.data(), D_v, eps);
        }

        run_clip_linear(ffn_gate_buf.data(), vl.ffn_gate, norm_buf.data(), clip_scratch, n_patches, F_v, D_v);
        run_clip_linear(ffn_up_buf.data(),   vl.ffn_up,   norm_buf.data(), clip_scratch, n_patches, F_v, D_v);

        const size_t total_ffn = static_cast<size_t>(n_patches) * static_cast<size_t>(F_v);
        #pragma omp parallel for if(n_patches >= 8) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            float* g = ffn_gate_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(F_v);
            const float* u = ffn_up_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(F_v);
            Avx2Math::gelu(g, F_v);
            for (int i = 0; i < F_v; ++i) g[i] *= u[i];
        }
        (void)total_ffn;

        run_clip_linear(attn_o_buf.data(), vl.ffn_down, ffn_gate_buf.data(), clip_scratch, n_patches, D_v, F_v);
        #pragma omp parallel for if(n_patches >= 16) schedule(static)
        for (int p = 0; p < n_patches; ++p) {
            float* fo = attn_o_buf.data() + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            float* xp = X.data()          + static_cast<size_t>(p) * static_cast<size_t>(D_v);
            if (vl.ffn_post_norm) Avx2Math::rms_norm(fo, fo, ffn_post_w_f32.data(), D_v, eps);
            for (int d = 0; d < D_v; ++d) xp[d] += fo[d];
        }
    }

    // 4. 3x3 Spatial Average Pooling + sqrt(D_v) FP32 Scaling
    const int soft_h = patch_h / k;
    const int soft_w = patch_w / k;
    const int n_soft = soft_h * soft_w;
    std::vector<float> pooled(static_cast<size_t>(n_soft) * static_cast<size_t>(D_v), 0.0f);
    pool_spatial_2d(X.data(), patch_h, patch_w, D_v, k, pooled.data());

    // 5. Optional Post-Pool Standardization (Gemma 4 26B / 31B): (h - std_bias) * std_scale in FP32
    if (cfg_.standardize) {
        #pragma omp parallel for if(n_soft >= 16) schedule(static)
        for (int s = 0; s < n_soft; ++s) {
            float* hs = pooled.data() + static_cast<size_t>(s) * static_cast<size_t>(D_v);
            for (int d = 0; d < D_v; ++d) {
                hs[d] = (hs[d] - std_bias_f32_[static_cast<size_t>(d)]) * std_scale_f32_[static_cast<size_t>(d)];
            }
        }
    }

    // 6. Gemma4MultimodalEmbedder: Parameter-Free RMSNorm (with_scale=False) + mm.input_projection.weight
    #pragma omp parallel for if(n_soft >= 16) schedule(static)
    for (int s = 0; s < n_soft; ++s) {
        float* hs = pooled.data() + static_cast<size_t>(s) * static_cast<size_t>(D_v);
        Avx2Math::rms_norm(hs, hs, ones_buf_.data(), D_v, eps);
    }

    out.patch_grid_w = patch_w;
    out.patch_grid_h = patch_h;
    out.soft_grid_w  = soft_w;
    out.soft_grid_h  = soft_h;
    out.num_soft_tokens = n_soft;
    out.llm_dim = D_llm;
    out.use_bidirectional_swa = cfg_.use_bidirectional_swa;
    out.embeddings.assign(static_cast<size_t>(n_soft) * static_cast<size_t>(D_llm), 0.0f);

    Avx2Math::gemm_f32(out.embeddings.data(), D_llm, *mm_input_proj_w_, pooled.data(), D_v, n_soft, D_llm, D_v);
    if (mm_input_proj_b_) {
        for (int s = 0; s < n_soft; ++s) {
            Avx2Math::add_bias(out.embeddings.data() + static_cast<size_t>(s) * static_cast<size_t>(D_llm), *mm_input_proj_b_, D_llm);
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    out.encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool HavenVisionEncoder::encode_image(const VisionImageRGB& img,
                                      EncodedVisionImage& out,
                                      std::string& err,
                                      int max_soft_tokens) const {
    out = {};
    if (!loaded_) {
        err = "Loaded GGUF model does not include an embedded Gemma 4 SigLIP vision tower";
        return false;
    }
    if (!img.valid()) {
        err = "Invalid RGB image input";
        return false;
    }

    const int P = static_cast<int>(cfg_.patch_size);
    const int k = static_cast<int>(cfg_.pooling_kernel_size);
    int target_h = 0, target_w = 0;
    if (!compute_target_size(img.height, img.width, P, max_soft_tokens, k, target_h, target_w)) {
        err = "Failed to compute Gemma 4 aspect-ratio-preserving image size";
        return false;
    }

    VisionImageRGB resized = resize_bicubic(img, target_w, target_h);
    if (!resized.valid()) {
        err = "Bicubic image resize failed";
        return false;
    }

    const int patch_h = target_h / P;
    const int patch_w = target_w / P;
    const int n_patches = patch_h * patch_w;
    const int patch_dim = 3 * P * P;

    std::vector<float> patches_chw(static_cast<size_t>(n_patches) * static_cast<size_t>(patch_dim));
    std::vector<int>   pos_xy(static_cast<size_t>(n_patches) * 2ULL);

    // Pack patches in planar CHW order [ch][dy][dx] matching GGUF v.patch_embd.weight [P, P, 3, D_v]
    // Gemma 4 normalization: 2.0 * (pixel / 255.0 - 0.5) in [-1.0, +1.0]
    constexpr float kScale = 2.0f / 255.0f;
    #pragma omp parallel for if(n_patches >= 32) schedule(static)
    for (int py = 0; py < patch_h; ++py) {
        for (int px = 0; px < patch_w; ++px) {
            const int p = py * patch_w + px;
            pos_xy[static_cast<size_t>(p) * 2ULL + 0] = px;
            pos_xy[static_cast<size_t>(p) * 2ULL + 1] = py;

            float* dst = patches_chw.data() + static_cast<size_t>(p) * static_cast<size_t>(patch_dim);
            const int y0 = py * P;
            const int x0 = px * P;
            for (int dy = 0; dy < P; ++dy) {
                const uint8_t* row = resized.rgb.data() + (static_cast<size_t>(y0 + dy) * static_cast<size_t>(target_w) + static_cast<size_t>(x0)) * 3ULL;
                for (int dx = 0; dx < P; ++dx) {
                    const int idx_hw = dy * P + dx;
                    dst[0 * P * P + idx_hw] = static_cast<float>(row[dx * 3 + 0]) * kScale - 1.0f;
                    dst[1 * P * P + idx_hw] = static_cast<float>(row[dx * 3 + 1]) * kScale - 1.0f;
                    dst[2 * P * P + idx_hw] = static_cast<float>(row[dx * 3 + 2]) * kScale - 1.0f;
                }
            }
        }
    }

    out.orig_width     = img.width;
    out.orig_height    = img.height;
    out.resized_width  = target_w;
    out.resized_height = target_h;
    return encode_patches_raw(patches_chw.data(), pos_xy.data(), patch_h, patch_w, out, err);
}

bool HavenVisionEncoder::encode_image_file(const std::string& path,
                                           EncodedVisionImage& out,
                                           std::string& err,
                                           int max_soft_tokens) const {
    VisionImageRGB img;
    if (!load_image_file(path, img, err)) return false;
    return encode_image(img, out, err, max_soft_tokens);
}

bool HavenVisionEncoder::encode_image_bytes(const uint8_t* data, size_t len,
                                            EncodedVisionImage& out,
                                            std::string& err,
                                            int max_soft_tokens) const {
    VisionImageRGB img;
    if (!decode_image_bytes(data, len, img, err)) return false;
    return encode_image(img, out, err, max_soft_tokens);
}

} // namespace haven
